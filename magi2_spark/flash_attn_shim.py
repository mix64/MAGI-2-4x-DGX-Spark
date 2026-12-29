"""Lightweight flash_attn fallback shim using PyTorch SDPA (for EAR_VAE and environments without flash-attn wheel)."""

from __future__ import annotations

import importlib.machinery
import sys
import types
import torch
import torch.nn.functional as F


def _sdpa_flash_attn_func(q, k, v, dropout_p=0.0, softmax_scale=None, causal=False, return_attn_probs=False, **kwargs):
    # Input layout: (B, S, H, D)
    q_t = q.transpose(1, 2)
    k_t = k.transpose(1, 2)
    v_t = v.transpose(1, 2)
    gqa = q_t.shape[1] != k_t.shape[1]
    if return_attn_probs:
        # Compute LSE accurately via PyTorch's internal _scaled_dot_product_flash_attention if available
        if gqa:
            rep = q_t.shape[1] // k_t.shape[1]
            k_t = k_t.repeat_interleave(rep, dim=1)
            v_t = v_t.repeat_interleave(rep, dim=1)
        out_t, lse, *_ = torch.ops.aten._scaled_dot_product_flash_attention(
            q_t.contiguous(),
            k_t.contiguous(),
            v_t.contiguous(),
            dropout_p=dropout_p,
            is_causal=causal,
            return_debug_mask=False,
            scale=softmax_scale,
        )
        return out_t.transpose(1, 2), lse, None
    out_t = F.scaled_dot_product_attention(
        q_t, k_t, v_t, dropout_p=dropout_p, is_causal=causal, scale=softmax_scale, enable_gqa=gqa
    )
    return out_t.transpose(1, 2)


def ensure_flash_attn_installed() -> None:
    if "flash_attn" in sys.modules:
        return
    try:
        import flash_attn  # noqa: F401
        return
    except ImportError:
        pass
    mod = types.ModuleType("flash_attn")
    mod.__spec__ = importlib.machinery.ModuleSpec("flash_attn", None)
    mod.__version__ = "2.7.4"
    mod.flash_attn_func = _sdpa_flash_attn_func
    sys.modules["flash_attn"] = mod
