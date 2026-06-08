# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import functools
import json
from copy import copy

import torch

from vllm.config import (
    CacheConfig,
    PoolerConfig,
    get_current_vllm_config_or_none,
)
from vllm.config.vllm import VllmConfig
from vllm.forward_context import ForwardContext, get_forward_context
from vllm.kernels.triton.qkv_padded_fp8_quant import (
    quantize_fp8_pad_head_dim_triton,
    quantize_fp8_maybe_pad_head_dim,
)
from vllm.logger import init_logger
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.quantization.input_quant_fp8 import QuantFP8
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    GroupShape,
    get_fp8_min_max,
)
from vllm.utils.torch_utils import direct_register_custom_op
from vllm.utils.flashinfer import (
    is_flashinfer_cudnn_fp8_prefill_attn_supported,
)
from vllm.utils.math_utils import round_up
from vllm.v1.attention.backend import (
    AttentionBackend,
    AttentionMetadata,
    AttentionType,
    CommonAttentionMetadata,
    subclass_attention_backend,
)
from vllm.v1.attention.selector import get_attn_backend
from vllm.v1.kv_cache_interface import KVCacheSpec

logger = init_logger(__name__)

_, _FP8_MAX = get_fp8_min_max()
_FP8_AMAX_HISTORY_LEN = 16

# Module-level state for auto-saving dynamic scales. The save is a one-shot
# triggered by the first layer whose amax buffer wraps. Path and margin are
# captured during layer init (set_current_vllm_config context only lives
# across model init, not forward passes).  Mirrors the ViT encoder path;
# see ``mm_encoder_attention.py`` for the reference.
_fp8_scale_save_path: str | None = None
_fp8_scale_save_margin: float = PoolerConfig.fp8_scale_save_margin
_fp8_saved_scale_refs: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}

# Batch buckets for cuDNN graph caching.
# Graphs use batch size and max sequence length as cache key.
# This avoids creating a new graph for each unique set of
# batch size and max sequence length at runtime.
# From the cuDNN team's performance measurements, there
# is no significant kernel performance difference between padding
# to a smaller batch size/seq length and padding to larger
# ones. The bucketing here is solely used to avoid memory
# operation overhead, which won't be needed if we have CUDA
# graph support in the future.
# TODO: Remove buckets after issue #34763
# (cuda graph support) is addressed.
FLASHINFER_BATCH_BUCKETS = [8, 16, 32, 64]
FLASHINFER_MAX_SEQLEN_BUCKETS = [
    1 * 1024,
    2 * 1024,
    4 * 1024,
    8 * 1024,
    16 * 1024,
    32 * 1024,
    64 * 1024,
]

FLASHINFER_CUDNN_WORKSPACE_SIZE_BYTES = 128 * 1024 * 1024
_flashinfer_workspace_buffer: torch.Tensor | None = None

def _get_flashinfer_workspace_buffer() -> torch.Tensor:
    global _flashinfer_workspace_buffer
    if _flashinfer_workspace_buffer is None:
        _flashinfer_workspace_buffer = torch.zeros(
            FLASHINFER_CUDNN_WORKSPACE_SIZE_BYTES,
            dtype=torch.uint8,
            device="cuda",
        )
    return _flashinfer_workspace_buffer

def bucket_flashinfer_max_seqlen(
    real_max_seqlen: int,
) -> int:
    if real_max_seqlen <= 0:
        return FLASHINFER_MAX_SEQLEN_BUCKETS[0]
    return next(
        (s for s in FLASHINFER_MAX_SEQLEN_BUCKETS if s >= real_max_seqlen),
        round_up(real_max_seqlen, FLASHINFER_MAX_SEQLEN_BUCKETS[-1]),
    )


def bucket_flashinfer_batch_size(batch_size: int) -> int:
    return next(
        (b for b in FLASHINFER_BATCH_BUCKETS if b >= batch_size),
        round_up(batch_size, FLASHINFER_BATCH_BUCKETS[0]),
    )


def fp8_encoder_only_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    query_start_loc: torch.Tensor,
    q_scale: torch.Tensor,
    k_scale: torch.Tensor,
    v_scale: torch.Tensor,
    softmax_scale: float,
    max_query_len: int,
    num_actual_tokens: int,
    num_heads: int,
    num_kv_heads: int,
    head_size: int,
    skip_scale_q: bool,
    skip_scale_k: bool,
    skip_scale_v: bool,
) -> torch.Tensor:
    """Opaque FP8 encoder-only attention op for piecewise graph splitting.

    The op owns FP8 Q/K/V quantization, cuDNN ragged metadata construction,
    and the FlashInfer cuDNN prefill call. Keeping this as a registered
    ``torch.ops.vllm`` op gives vLLM a concrete split point for piecewise CUDA
    graphs instead of hiding the cuDNN call inside arbitrary Python.
    """
    from flashinfer.prefill import cudnn_batch_prefill_with_kv_cache

    query = query[:num_actual_tokens].view(-1, num_heads, head_size)
    key = key[:num_actual_tokens].view(-1, num_kv_heads, head_size)
    value = value[:num_actual_tokens].view(-1, num_kv_heads, head_size)

    # Do not instantiate QuantFP8 here. This function is registered as a
    # torch custom op and may run outside ``set_current_vllm_config`` during
    # compiled/piecewise execution. The Triton path is self-contained and also
    # handles already-aligned head dimensions without extra padding.
    q_fp8 = quantize_fp8_pad_head_dim_triton(
        query,
        q_scale,
        skip_scale=skip_scale_q,
    )
    k_fp8 = quantize_fp8_pad_head_dim_triton(
        key,
        k_scale,
        skip_scale=skip_scale_k,
    )
    v_fp8 = quantize_fp8_pad_head_dim_triton(
        value,
        v_scale,
        skip_scale=skip_scale_v,
    )
    padded_head_size = q_fp8.shape[-1]

    max_seqlen_bucketed = bucket_flashinfer_max_seqlen(int(max_query_len))

    cu_tokens = query_start_loc.to(torch.int64)
    seq_lens_t = (cu_tokens[1:] - cu_tokens[:-1]).to(torch.int32)
    cu_tokens_padded = cu_tokens

    batch_size = int(seq_lens_t.shape[0])
    batch_size_bucketed = bucket_flashinfer_batch_size(batch_size)
    pad = batch_size_bucketed - batch_size
    if pad > 0:
        device = query.device
        zeros_pad = torch.zeros(pad, dtype=torch.int32, device=device)
        last_token = cu_tokens[-1:].expand(pad)
        seq_lens_t = torch.cat([seq_lens_t, zeros_pad], dim=0)
        cu_tokens_padded = torch.cat([cu_tokens_padded, last_token], dim=0)

    seq_lens_t = seq_lens_t.view(-1, 1, 1, 1)

    q_stride = num_heads * padded_head_size
    kv_stride = num_kv_heads * padded_head_size
    batch_offsets_q = (cu_tokens_padded * q_stride).view(-1, 1, 1, 1)
    batch_offsets_kv = (cu_tokens_padded * kv_stride).view(-1, 1, 1, 1)

    output, _ = cudnn_batch_prefill_with_kv_cache(
        q_fp8,
        k_fp8,
        v_fp8,
        softmax_scale,
        _get_flashinfer_workspace_buffer(),
        max_token_per_sequence=max_seqlen_bucketed,
        max_sequence_kv=max_seqlen_bucketed,
        actual_seq_lens_q=seq_lens_t,
        actual_seq_lens_kv=seq_lens_t,
        causal=False,
        return_lse=False,
        batch_offsets_q=batch_offsets_q,
        batch_offsets_k=batch_offsets_kv,
        batch_offsets_v=batch_offsets_kv,
        batch_offsets_o=batch_offsets_q,
        q_scale=q_scale,
        k_scale=k_scale,
        v_scale=v_scale,
        o_data_type=query.dtype,
    )

    if output.shape[-1] != head_size:
        output = output[..., :head_size].contiguous()

    return output.view(-1, num_heads * head_size)


def fp8_encoder_only_attention_fake(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    query_start_loc: torch.Tensor,
    q_scale: torch.Tensor,
    k_scale: torch.Tensor,
    v_scale: torch.Tensor,
    softmax_scale: float,
    max_query_len: int,
    num_actual_tokens: int,
    num_heads: int,
    num_kv_heads: int,
    head_size: int,
    skip_scale_q: bool,
    skip_scale_k: bool,
    skip_scale_v: bool,
) -> torch.Tensor:
    return query.new_empty((num_actual_tokens, num_heads * head_size))


direct_register_custom_op(
    op_name="fp8_encoder_only_attention",
    op_func=fp8_encoder_only_attention,
    fake_impl=fp8_encoder_only_attention_fake,
)


@functools.cache
def _load_fp8_scales_file(path: str | None) -> dict[str, dict[str, float]]:
    """Load per-layer FP8 Q/K/V scales from a JSON file. Cached.

    Expected format (keys ``q_scale`` / ``k_scale`` / ``v_scale`` also accepted)::

        {
            "model.layers.0.self_attn.attn": {"q": 224.0, "k": 198.0, "v": 210.0},
            "model.layers.1.self_attn.attn": {"q": 218.0, "k": 195.0, "v": 207.0},
        }
    """
    if path is None:
        return {}

    with open(path, encoding="utf-8") as f:
        data = json.load(f)

    if "layers" in data and isinstance(data["layers"], dict):
        data = data["layers"]

    scales: dict[str, dict[str, float]] = {}
    for layer_name, layer_scales in data.items():
        if not isinstance(layer_scales, dict):
            continue
        q = layer_scales.get("q", layer_scales.get("q_scale"))
        k = layer_scales.get("k", layer_scales.get("k_scale"))
        v = layer_scales.get("v", layer_scales.get("v_scale"))
        if q is not None and k is not None and v is not None:
            q_f, k_f, v_f = float(q), float(k), float(v)
            if q_f <= 0 or k_f <= 0 or v_f <= 0:
                raise ValueError(
                    f"FP8 scales must be positive, got q={q_f}, "
                    f"k={k_f}, v={v_f} for layer '{layer_name}'"
                )
            scales[layer_name] = {"q": q_f, "k": k_f, "v": v_f}

    logger.info_once(
        "Loaded FP8 encoder-only attention scales from %s (%d layers)",
        path,
        len(scales),
    )
    return scales


def _maybe_save_fp8_scales(
    layer_name: str,
    q_scale: torch.Tensor,
    k_scale: torch.Tensor,
    v_scale: torch.Tensor,
    buffer_wrapped: bool,
) -> None:
    """Accumulate a layer's scale tensors; on the first amax buffer wrap,
    dump all accumulated scales to ``fp8_scale_save_path``.

    No-op unless auto-save is configured.  Tensor refs are stored on every
    call (no GPU->CPU sync); ``.item()`` is only called at the save point.
    """
    global _fp8_scale_save_path
    if _fp8_scale_save_path is None:
        return

    _fp8_saved_scale_refs[layer_name] = (q_scale, k_scale, v_scale)
    if not buffer_wrapped:
        return

    path, margin = _fp8_scale_save_path, _fp8_scale_save_margin
    scales = {
        name: {
            "q": q.item() * margin,
            "k": k.item() * margin,
            "v": v.item() * margin,
        }
        for name, (q, k, v) in _fp8_saved_scale_refs.items()
    }
    _fp8_scale_save_path = None
    _fp8_saved_scale_refs.clear()
    with open(path, "w", encoding="utf-8") as f:
        json.dump(scales, f, indent=2)
    logger.info(
        "Saved FP8 encoder-only attention scales (%d layers) to %s",
        len(scales),
        path,
    )


@functools.lru_cache
def create_encoder_only_attention_backend(
    underlying_attn_backend: type[AttentionBackend],
) -> type[AttentionBackend]:
    prefix = "EncoderOnlyAttention_"
    underlying_builder = underlying_attn_backend.get_builder_cls()

    class EncoderOnlyAttentionBuilder(underlying_builder):  # type: ignore
        def build(
            self,
            common_prefix_len: int,
            common_attn_metadata: CommonAttentionMetadata,
            fast_build: bool = False,
        ) -> AttentionMetadata:
            new_common_attn_metadata = copy(common_attn_metadata)
            new_common_attn_metadata.causal = False
            return super().build(
                common_prefix_len, new_common_attn_metadata, fast_build
            )

    attn_backend = subclass_attention_backend(
        name_prefix=prefix,
        attention_backend_cls=underlying_attn_backend,
        builder_cls=EncoderOnlyAttentionBuilder,
    )

    return attn_backend


class EncoderOnlyAttention(Attention):
    """
    Encoder attention is a special case that doesn't need a KV Cache.

    Supports an optional FP8 cuDNN prefill fast path for pooling models.
    See module docstring for usage.
    """

    def __init__(
        self,
        num_heads: int,
        head_size: int,
        scale: float,
        cache_config: CacheConfig | None = None,
        attn_type: str | None = None,
        **kwargs,
    ):
        dtype = torch.get_default_dtype()

        if cache_config is not None:
            kv_cache_dtype = cache_config.cache_dtype
        else:
            kv_cache_dtype = "auto"

        underlying_attn_backend = get_attn_backend(
            head_size,
            dtype,
            kv_cache_dtype,
            attn_type=AttentionType.ENCODER_ONLY,
        )

        attn_backend = create_encoder_only_attention_backend(underlying_attn_backend)

        if attn_type is not None:
            assert attn_type == AttentionType.ENCODER_ONLY, (
                "EncoderOnlyAttention only supports AttentionType.ENCODER_ONLY"
            )

        super().__init__(
            num_heads=num_heads,
            head_size=head_size,
            scale=scale,
            cache_config=cache_config,
            attn_backend=attn_backend,
            attn_type=AttentionType.ENCODER_ONLY,
            **kwargs,
        )

        self._init_fp8_state()

    @staticmethod
    def _get_pooler_config() -> PoolerConfig | None:
        """Return the active :class:`PoolerConfig`, or ``None`` when no
        engine config context is active (e.g. during unit tests) or when
        the current ``model_config`` does not carry one."""
        vllm_config = get_current_vllm_config_or_none()
        if vllm_config is None or vllm_config.model_config is None:
            return None
        return getattr(vllm_config.model_config, "pooler_config", None)

    def _init_fp8_state(self) -> None:
        """Initialize FP8 attention state from pooler config.

        No-op if FP8 is not requested. Raises ``ValueError`` if FP8 is
        requested but the platform does not support it.
        """
        # Populate defaults so ``_forward_flashinfer`` can check
        # ``self.fp8_enabled`` and others without AttributeError.
        self.fp8_enabled = False
        self._fp8_dynamic_scale = False
        self.fp8_quant: QuantFP8 | None = None
        self.skip_scale_q = False
        self.skip_scale_k = False
        self.skip_scale_v = False

        pooler_cfg = self._get_pooler_config()
        if pooler_cfg is None or pooler_cfg.attn_dtype != "fp8":
            return

        # FP8 path
        if not is_flashinfer_cudnn_fp8_prefill_attn_supported():
            raise ValueError(
                "PoolerConfig.attn_dtype='fp8' requires the FlashInfer "
                "cuDNN backend with cuDNN >= 9.17.1 on a GPU with native "
                "FP8 support."
            )

        self.fp8_enabled = True
        self._fp8_dynamic_scale = pooler_cfg.fp8_scale_path is None
        self.fp8_quant = QuantFP8(static=True, group_shape=GroupShape.PER_TENSOR)

        # Allocate workspace buffer up front (cuDNN graph caching benefits).
        _get_flashinfer_workspace_buffer()

        # Register buffers pre-device-move; values populated in
        # process_weights_after_loading. Shape (1, 1, 1, 1) is required by cuDNN.
        for attr in ("_fp8_q_scale", "_fp8_k_scale", "_fp8_v_scale"):
            self.register_buffer(
                attr, torch.ones(1, dtype=torch.float32).view(1, 1, 1, 1)
            )
        if self._fp8_dynamic_scale:
            for attr in ("_fp8_q_amax", "_fp8_k_amax", "_fp8_v_amax"):
                self.register_buffer(
                    attr,
                    torch.zeros(_FP8_AMAX_HISTORY_LEN, dtype=torch.float32),
                    persistent=False,
                )
            self._fp8_amax_pos = 0

        # Capture auto-save config now: the VllmConfig context only lives
        # across model init, not forward passes, so ``_maybe_save_fp8_scales``
        # reads these globals instead of re-querying the pooler config.
        if pooler_cfg.fp8_scale_save_path is not None and self._fp8_dynamic_scale:
            global _fp8_scale_save_path, _fp8_scale_save_margin
            _fp8_scale_save_path = pooler_cfg.fp8_scale_save_path
            _fp8_scale_save_margin = pooler_cfg.fp8_scale_save_margin

    def process_weights_after_loading(self, act_dtype: torch.dtype) -> None:
        """Populate FP8 scale buffers after weights are loaded.

        ``act_dtype`` matches the signature used by :class:`Attention` and
        :class:`MLAAttention` for the loader auto-scan but is unused for
        the FP8 scales themselves: FP8 scales are always float32.  We still
        defer to ``super()`` so that the V1 backend's own scale handling
        runs for the BF16 fallback path.
        """
        super().process_weights_after_loading(act_dtype)

        if not self.fp8_enabled:
            return

        pooler_cfg = self._get_pooler_config()
        scale_path = pooler_cfg.fp8_scale_path if pooler_cfg is not None else None
        if scale_path is None:
            logger.info_once(
                "FP8 encoder-only attention enabled with dynamic scaling "
                "(no scale file provided). Scales will adapt from "
                "observed Q/K/V amax values (history_len=%d).",
                _FP8_AMAX_HISTORY_LEN,
            )
            return

        all_scales = _load_fp8_scales_file(scale_path)
        layer_scales = all_scales.get(self.layer_name)
        if layer_scales is None:
            raise ValueError(
                "FP8 encoder-only attention enabled but scales not found "
                f"for layer '{self.layer_name}' in {scale_path}. "
                f"Available layers: {list(all_scales.keys())}"
            )

        for attr, key in (
            ("_fp8_q_scale", "q"),
            ("_fp8_k_scale", "k"),
            ("_fp8_v_scale", "v"),
        ):
            getattr(self, attr).fill_(layer_scales[key])
        self.skip_scale_q = layer_scales["q"] == 1.0
        self.skip_scale_k = layer_scales["k"] == 1.0
        self.skip_scale_v = layer_scales["v"] == 1.0

        logger.debug(
            "FP8 encoder-only attention enabled for %s: q=%.4f, k=%.4f, v=%.4f",
            self.layer_name if self.layer_name else "EncoderOnlyAttention",
            layer_scales["q"],
            layer_scales["k"],
            layer_scales["v"],
        )

    @torch.no_grad()
    def _record_amax_and_update_scales(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
    ) -> None:
        """Record Q/K/V amax into circular history and recompute scales.

        All work stays on GPU with no device-to-host sync. The Python-side
        history position counter is mutated, so this method must NOT be
        called inside CUDA graph capture/replay. When CUDA graphs are
        used for the encoder, dynamic scaling should be disabled by
        providing a static scale file via ``PoolerConfig.fp8_scale_path``.
        """
        pos = self._fp8_amax_pos
        self._fp8_amax_pos = (pos + 1) % _FP8_AMAX_HISTORY_LEN

        for tensor, amax_buf, scale_buf in (
            (query, self._fp8_q_amax, self._fp8_q_scale),
            (key, self._fp8_k_amax, self._fp8_k_scale),
            (value, self._fp8_v_amax, self._fp8_v_scale),
        ):
            amax_buf[pos] = tensor.amax()
            max_amax = amax_buf.max()
            scale_buf.fill_(
                torch.clamp(max_amax, min=torch.finfo(torch.float32).tiny) / _FP8_MAX
            )

        buffer_wrapped = self._fp8_amax_pos == 0 and pos == _FP8_AMAX_HISTORY_LEN - 1
        _maybe_save_fp8_scales(
            self.layer_name,
            self._fp8_q_scale,
            self._fp8_k_scale,
            self._fp8_v_scale,
            buffer_wrapped,
        )

    def _forward_flashinfer(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        output_shape: torch.Size | None,
    ) -> torch.Tensor:
        """FP8 cuDNN variable-length prefill for encoder-only attention.

        Bypasses the V1 attention backend entirely and calls FlashInfer's
        ``cudnn_batch_prefill_with_kv_cache`` directly with FP8 Q/K/V.
        Mirrors :meth:`MMEncoderAttention._forward_flashinfer`.
        """
        forward_context: ForwardContext = get_forward_context()
        attn_metadata_raw = forward_context.attn_metadata
        if isinstance(attn_metadata_raw, dict):
            attn_metadata = attn_metadata_raw[self.layer_name]
        else:
            attn_metadata = attn_metadata_raw
        if attn_metadata is None:
            # Profiling/dummy runs can arrive without attention metadata.
            # Execute a real single-sequence FP8 attention op instead of
            # returning zeros, otherwise piecewise CUDA graph setup can hide
            # the attention kernel entirely.
            num_actual_tokens = int(query.shape[0])
            # Avoid torch.tensor([...], device="cuda") here: during CUDA graph
            # capture that can lower to an unpinned CPU->GPU copy. Build the
            # tiny metadata tensor directly on device instead.
            query_start_loc = torch.empty(2, dtype=torch.int32, device=query.device)
            query_start_loc[0] = 0
            query_start_loc[1] = num_actual_tokens
            max_query_len = num_actual_tokens
        else:
            num_actual_tokens = int(attn_metadata.num_actual_tokens)
            query_start_loc = attn_metadata.query_start_loc
            max_query_len = int(attn_metadata.max_query_len)

        if self.fp8_enabled and self._fp8_dynamic_scale and attn_metadata is not None:
            query_for_scale = query[:num_actual_tokens].view(
                -1, self.num_heads, self.head_size
            )
            key_for_scale = key[:num_actual_tokens].view(
                -1, self.num_kv_heads, self.head_size
            )
            value_for_scale = value[:num_actual_tokens].view(
                -1, self.num_kv_heads, self.head_size
            )
            self._record_amax_and_update_scales(
                query_for_scale,
                key_for_scale,
                value_for_scale,
            )

        return torch.ops.vllm.fp8_encoder_only_attention(
            query,
            key,
            value,
            query_start_loc,
            self._fp8_q_scale,
            self._fp8_k_scale,
            self._fp8_v_scale,
            self.impl.scale,
            max_query_len,
            num_actual_tokens,
            self.num_heads,
            self.num_kv_heads,
            self.head_size,
            self.skip_scale_q,
            self.skip_scale_k,
            self.skip_scale_v,
        )

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        output_shape: torch.Size | None = None,
    ) -> torch.Tensor:
        if not self.fp8_enabled:
            return super().forward(query, key, value, output_shape=output_shape)
        return self._forward_flashinfer(query, key, value, output_shape)

    def get_kv_cache_spec(self, vllm_config: VllmConfig) -> KVCacheSpec | None:
        # Does not need KV cache
        return None
