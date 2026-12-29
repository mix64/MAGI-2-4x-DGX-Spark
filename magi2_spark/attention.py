"""Runtime-selectable Attention backends for MAGI-2 on 4x DGX Spark (GB10, sm_121a).

Environment variables:
  MAGI2_ATTN_BACKEND            : sage2++ | flash (default: flash if unset; run_magi2.sh defaults to sage2++)
  MAGI2_ATTN_FULL_PREC_LAYERS   : comma-separated layer indices forced to BF16 flash (default: "0,1,38,39")
  MAGI2_ATTN_Q_CHUNK            : Q chunk size (tokens) for memory-bounded attention (default: 32768, 0 = no chunk)
  MAGI2_LOG_MIN_LSE             : 1 to log min LSE and min sigmoid(lse - sink) per layer on rank 0 (flash backend)
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional

import torch

from .chunked_ops import triton_sinks_gate_inplace


@dataclass
class AttnRuntimeConfig:
    backend: str = "flash"
    full_prec_layers: frozenset[int] = frozenset({0, 1, 38, 39})
    q_chunk: int = 32768
    log_min_lse: bool = False

    @classmethod
    def from_env(cls) -> "AttnRuntimeConfig":
        backend = os.environ.get("MAGI2_ATTN_BACKEND", "flash").strip().lower()
        if backend not in ("flash", "sage2++", "sage2"):
            raise ValueError(f"Unknown MAGI2_ATTN_BACKEND={backend!r}; expected sage2++|flash")
        raw_layers = os.environ.get("MAGI2_ATTN_FULL_PREC_LAYERS", "0,1,38,39").strip()
        full_layers = frozenset(int(x) for x in raw_layers.split(",") if x.strip()) if raw_layers else frozenset()
        return cls(
            backend=backend,
            full_prec_layers=full_layers,
            q_chunk=int(os.environ.get("MAGI2_ATTN_Q_CHUNK", "32768")),
            log_min_lse=os.environ.get("MAGI2_LOG_MIN_LSE", "0") == "1",
        )


def _flash_sdpa_with_lse(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    sinks: torch.Tensor,
    q_chunk: int = 0,
    record_lse: bool = False,
) -> tuple[torch.Tensor, Optional[float], Optional[float]]:
    """Exact BF16 FlashAttention via PyTorch aten._scaled_dot_product_flash_attention with sink rescaling.

    Args:
        q: [valid, Hq, D] bf16
        k, v: [valid, Hkv, D] bf16
        sinks: [Hq] fp32
    Returns:
        out [valid, Hq, D] bf16, optional min_lse, optional min_gate
    """
    valid, Hq, D = q.shape
    Hkv = k.shape[1]
    scale = D ** -0.5

    k_t = k.transpose(0, 1).unsqueeze(0)  # [1, Hkv, valid, D]
    v_t = v.transpose(0, 1).unsqueeze(0)
    if Hq != Hkv:
        rep = Hq // Hkv
        k_t = k_t.repeat_interleave(rep, dim=1).contiguous()
        v_t = v_t.repeat_interleave(rep, dim=1).contiguous()
    else:
        k_t = k_t.contiguous()
        v_t = v_t.contiguous()

    sinks_f = sinks.float()
    step = q_chunk if q_chunk > 0 else valid
    out = torch.empty((valid, Hq, D), dtype=q.dtype, device=q.device)
    min_lse_val: Optional[float] = None
    min_gate_val: Optional[float] = None

    for start in range(0, valid, step):
        end = min(start + step, valid)
        q_t = q[start:end].transpose(0, 1).unsqueeze(0).contiguous()  # [1, Hq, qc, D]
        o_t, lse, *_ = torch.ops.aten._scaled_dot_product_flash_attention(
            q_t, k_t, v_t, dropout_p=0.0, is_causal=False, return_debug_mask=False, scale=scale
        )
        lse_qh = lse[0].transpose(0, 1)  # [qc, Hq]
        gate = torch.sigmoid(lse_qh - sinks_f)
        if record_lse:
            l_min = float(lse_qh.amin().item())
            g_min = float(gate.amin().item())
            if min_lse_val is None:
                min_lse_val = l_min
                min_gate_val = g_min
            else:
                min_lse_val = min(min_lse_val, l_min)
                min_gate_val = min(min_gate_val, g_min)
        out[start:end] = (o_t[0].transpose(0, 1).float() * gate[..., None]).to(q.dtype)

    return out, min_lse_val, min_gate_val


def _sage2_attn_with_lse(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    sinks: torch.Tensor,
    q_chunk: int = 0,
) -> torch.Tensor:
    """Official SageAttention 2++ with return_lse=True (preserves learned sinks gating)."""
    try:
        from sageattention import sageattn
    except ImportError as exc:
        raise RuntimeError(
            "MAGI2_ATTN_BACKEND=sage2++ requested, but `sageattention` is not installed "
            "(use MAGI2_ATTN_BACKEND=flash or install SageAttention)"
        ) from exc

    valid, Hq, D = q.shape
    scale = D ** -0.5
    sinks_f = sinks.float()
    step = q_chunk if q_chunk > 0 else valid
    if step >= valid:
        o_b, lse = sageattn(
            q[None, :valid],
            k[None, :valid],
            v[None, :valid],
            tensor_layout="NHD",
            is_causal=False,
            sm_scale=scale,
            return_lse=True,
        )
        return triton_sinks_gate_inplace(o_b[0], lse[0], sinks_f)

    out = torch.empty((valid, Hq, D), dtype=q.dtype, device=q.device)
    for start in range(0, valid, step):
        end = min(start + step, valid)
        o_b, lse = sageattn(
            q[None, start:end],
            k[None, :valid],
            v[None, :valid],
            tensor_layout="NHD",
            is_causal=False,
            sm_scale=scale,
            return_lse=True,
        )
        out[start:end] = triton_sinks_gate_inplace(o_b[0], lse[0], sinks_f)
    return out


def dispatch_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    sinks: torch.Tensor,
    valid: int,
    layer_idx: int,
    cfg: AttnRuntimeConfig,
    video_tokens: Optional[int] = None,
    audio_end_token: Optional[int] = None,
    lse_stats: Optional[dict] = None,
) -> torch.Tensor:
    """Drop-in replacement for MAGI-2's `attention_with_sinks` with runtime backend selection."""
    del video_tokens, audio_end_token
    S, H, D = q.shape
    if valid == 0:
        return q.new_zeros((S, H, D))
    backend = "flash" if layer_idx in cfg.full_prec_layers else cfg.backend
    qv, kv, vv = q[:valid], k[:valid], v[:valid]

    if backend == "flash":
        out_v, min_lse, min_gate = _flash_sdpa_with_lse(
            qv, kv, vv, sinks, q_chunk=cfg.q_chunk, record_lse=cfg.log_min_lse
        )
        if cfg.log_min_lse and lse_stats is not None and min_lse is not None:
            prev = lse_stats.get(layer_idx)
            if prev is None:
                lse_stats[layer_idx] = (min_lse, min_gate)
            else:
                lse_stats[layer_idx] = (min(prev[0], min_lse), min(prev[1], min_gate))
    elif backend in ("sage2", "sage2++"):
        out_v = _sage2_attn_with_lse(qv, kv, vv, sinks, q_chunk=cfg.q_chunk)
    else:
        raise ValueError(f"Unknown MAGI2_ATTN_BACKEND={backend!r}; expected sage2++|flash")

    if valid == S:
        return out_v
    return torch.cat([out_v, out_v.new_zeros(S - valid, H, D)], dim=0)
