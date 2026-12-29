"""EXL3 mixed-precision MultiHeadMoE for MAGI-2 on 4x DGX Spark (GB10, sm_121a).

Portions adapted from SandAI-org/MAGI-2. Copyright © 2026 SANDAI PTE. LIMITED. All rights reserved. Modified.

Key design points:
- Supports per-layer AND per-matrix (W_gate_up / W_down) integer bitrates K in {5, 6, 7, 8}.
  No hardcoded K=6 anywhere.
- Stores each layer's local experts (4 heads x 256 experts = 1024 experts/rank) as contiguous packed tensors
  plus prebuilt int64 device pointer tables for zero-overhead batched Hadamard reconstruction.
- Uses `ext.reconstruct_had_batch` + `ext.hgemm_ragged` + Triton fused `swiglu7` in batches of up to
  `max_batch=32` active experts (~672 MiB shared scratch across all 36 layers), cutting Python dispatch
  by ~32x and collapsing per-head bincount syncs from 144/step to 36/step.
- Automatically caps token batch size (`max_batch_tokens=32768` by default) and falls back to single-expert
  sub-chunking if an individual expert exceeds the batch token cap.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from exllamav3.ext import exllamav3_ext as ext

from .chunked_ops import swiglu7_pair, triton_swiglu7_fused, triton_weighted_scatter_add


@dataclass(frozen=True)
class MatrixQuantSpec:
    k: int  # integer EXL3 bitrate in (5, 6, 7, 8)
    mcg: bool = False
    mul1: bool = False

    def __post_init__(self) -> None:
        if self.mcg and self.mul1:
            raise ValueError("MatrixQuantSpec: mcg and mul1 cannot both be True")
        if isinstance(self.k, bool) or not float(self.k).is_integer() or int(self.k) not in (5, 6, 7, 8):
            raise ValueError(f"Unsupported EXL3 bitrate K={self.k}; supported integers are 5, 6, 7, 8")

    @property
    def k_kernel(self) -> int:
        return int(self.k)


class SharedExpertScratch:
    """Pre-allocated FP16/FP32 scratch buffers shared across all 36 MoE layers (~672 MiB total).

    Eliminates variable-sized per-batch `torch.empty` allocations inside the MoE loop so PyTorch's
    CUDA caching allocator never fragments or triggers synchronous `cudaFree`/`cudaMalloc` stalls.
    """

    def __init__(
        self,
        d_head: int,
        d_expert: int,
        device: torch.device,
        max_batch: int = 32,
        max_batch_tokens: int = 32768,
    ) -> None:
        self.max_batch = max_batch
        self.max_batch_tokens = max_batch_tokens
        self.gu_fp16 = torch.empty((max_batch, d_head, 2 * d_expert), dtype=torch.float16, device=device)
        self.dn_fp16 = torch.empty((max_batch, d_expert, d_head), dtype=torch.float16, device=device)
        self.rows_f16 = torch.empty((max_batch_tokens, d_head), dtype=torch.float16, device=device)
        self.gu_out_f16 = torch.empty((max_batch_tokens, 2 * d_expert), dtype=torch.float16, device=device)
        self.hid_f16 = torch.empty((max_batch_tokens, d_expert), dtype=torch.float16, device=device)


def _make_ptr_table(t: torch.Tensor) -> torch.Tensor:
    base = t.data_ptr()
    stride_bytes = t.stride(0) * t.element_size()
    return torch.tensor([base + i * stride_bytes for i in range(t.shape[0])], dtype=torch.int64, device=t.device)


class EXL3MultiHeadMoE(nn.Module):
    """Drop-in replacement for MAGI-2 `MultiHeadMoE` backed by per-matrix variable-bit EXL3 tensors."""

    def __init__(
        self,
        hidden: int,
        num_heads: int,
        num_experts: int,
        top_k: int,
        route_scale: float,
        d_expert: int,
        rank: int,
        world_size: int,
        gu_spec: MatrixQuantSpec,
        dn_spec: MatrixQuantSpec,
        scratch: SharedExpertScratch,
        swiglu_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] = swiglu7_pair,
    ) -> None:
        super().__init__()
        assert hidden % num_heads == 0
        assert num_heads % world_size == 0
        self.num_heads = num_heads
        self.num_experts = num_experts
        self.top_k = top_k
        self.route_scale = route_scale
        self.d_head = hidden // num_heads
        self.d_expert = d_expert
        self.local_heads = num_heads // world_size
        self.head_start = rank * self.local_heads
        self.local_experts = self.local_heads * num_experts
        self.gu_spec = gu_spec
        self.dn_spec = dn_spec
        self.scratch = scratch
        self.swiglu_fn = swiglu_fn

        # Router weights stored transposed [lH, d_head, E] for direct matmul without per-step transpose
        self.register_buffer(
            "router_weight_t",
            torch.empty((self.local_heads, self.d_head, num_experts), dtype=torch.float32),
        )
        self.register_buffer(
            "router_bias",
            torch.zeros((self.local_heads, num_experts), dtype=torch.float32),
        )

        # Packed EXL3 tensors & prebuilt pointer tables assigned during rank-local shard loading
        self.gu_trellis: Optional[torch.Tensor] = None
        self.gu_suh: Optional[torch.Tensor] = None
        self.gu_svh: Optional[torch.Tensor] = None
        self.dn_trellis: Optional[torch.Tensor] = None
        self.dn_suh: Optional[torch.Tensor] = None
        self.dn_svh: Optional[torch.Tensor] = None

        self._gu_tr_ptrs: Optional[torch.Tensor] = None
        self._gu_suh_ptrs: Optional[torch.Tensor] = None
        self._gu_svh_ptrs: Optional[torch.Tensor] = None
        self._dn_tr_ptrs: Optional[torch.Tensor] = None
        self._dn_suh_ptrs: Optional[torch.Tensor] = None
        self._dn_svh_ptrs: Optional[torch.Tensor] = None

    def load_packed_weights(
        self,
        router_weight_local: torch.Tensor,
        router_bias_local: torch.Tensor,
        gu_trellis: torch.Tensor,
        gu_suh: torch.Tensor,
        gu_svh: torch.Tensor,
        dn_trellis: torch.Tensor,
        dn_suh: torch.Tensor,
        dn_svh: torch.Tensor,
    ) -> None:
        # Validate shapes & dtypes at load time so corrupt/mismatched shards fail immediately
        assert gu_trellis.dtype == torch.int16 and dn_trellis.dtype == torch.int16
        assert gu_suh.dtype == torch.float16 and gu_svh.dtype == torch.float16
        assert dn_suh.dtype == torch.float16 and dn_svh.dtype == torch.float16
        assert gu_trellis.shape == (
            self.local_experts,
            self.d_head // 16,
            (2 * self.d_expert) // 16,
            16 * self.gu_spec.k_kernel,
        ), f"Unexpected gu_trellis shape {tuple(gu_trellis.shape)} for K={self.gu_spec.k_kernel}"
        assert dn_trellis.shape == (
            self.local_experts,
            self.d_expert // 16,
            self.d_head // 16,
            16 * self.dn_spec.k_kernel,
        ), f"Unexpected dn_trellis shape {tuple(dn_trellis.shape)} for K={self.dn_spec.k_kernel}"
        assert gu_suh.shape == (self.local_experts, self.d_head) and gu_svh.shape == (
            self.local_experts,
            2 * self.d_expert,
        )
        assert dn_suh.shape == (self.local_experts, self.d_expert) and dn_svh.shape == (
            self.local_experts,
            self.d_head,
        )

        self.router_weight_t = router_weight_local.to(dtype=torch.float32).transpose(1, 2).contiguous()
        self.router_bias = router_bias_local.to(dtype=torch.float32).contiguous()
        self.gu_trellis = gu_trellis.contiguous()
        self.gu_suh = gu_suh.contiguous()
        self.gu_svh = gu_svh.contiguous()
        self.dn_trellis = dn_trellis.contiguous()
        self.dn_suh = dn_suh.contiguous()
        self.dn_svh = dn_svh.contiguous()

        self._gu_tr_ptrs = _make_ptr_table(self.gu_trellis)
        self._gu_suh_ptrs = _make_ptr_table(self.gu_suh)
        self._gu_svh_ptrs = _make_ptr_table(self.gu_svh)
        self._dn_tr_ptrs = _make_ptr_table(self.dn_trellis)
        self._dn_suh_ptrs = _make_ptr_table(self.dn_suh)
        self._dn_svh_ptrs = _make_ptr_table(self.dn_svh)

    def _route_heads_bmm(
        self, heads: torch.Tensor, head_offset: int = 0, chunk_size: int = 32768
    ) -> tuple[list[torch.Tensor], list[torch.Tensor], list[list[int]]]:
        """Batched routing across `lH_sub` local heads `[head_offset : head_offset + lH_sub]` + ONE bincount sync."""
        S, lH_sub, d = heads.shape
        dev = heads.device
        rw_sub = self.router_weight_t[head_offset : head_offset + lH_sub]
        rb_sub = self.router_bias[head_offset : head_offset + lH_sub]
        probs_all = torch.empty((lH_sub, S, self.top_k), dtype=torch.float32, device=dev)
        ids_all = torch.empty((lH_sub, S, self.top_k), dtype=torch.int64, device=dev)
        for start in range(0, S, chunk_size):
            end = min(start + chunk_size, S)
            xh = heads[start:end].transpose(0, 1).float()
            scores = torch.sigmoid(torch.bmm(xh, rw_sub))
            biased = scores + rb_sub[:, None, :]
            top_ids = biased.topk(self.top_k, dim=-1).indices
            top_probs = F.normalize(scores.gather(-1, top_ids), p=1, dim=-1, eps=1e-12) * self.route_scale
            ids_all[:, start:end] = top_ids
            probs_all[:, start:end] = top_probs

        all_tokens: list[torch.Tensor] = []
        all_weights: list[torch.Tensor] = []
        all_counts_t: list[torch.Tensor] = []
        for h in range(lH_sub):
            flat = ids_all[h].flatten()
            order = torch.argsort(flat, stable=True)
            all_tokens.append(order // self.top_k)
            all_weights.append(probs_all[h].flatten()[order])
            all_counts_t.append(torch.bincount(flat, minlength=self.num_experts))
        del probs_all, ids_all
        all_counts = torch.stack(all_counts_t, dim=0).cpu().tolist()
        return all_tokens, all_weights, all_counts

    def _reconstruct_contiguous_range(self, start_idx: int, end_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Reconstruct a contiguous range [start_idx, end_idx) with ZERO H2D pointer sync."""
        nb = end_idx - start_idx
        gu_w = self.scratch.gu_fp16[:nb]
        dn_w = self.scratch.dn_fp16[:nb]
        ext.reconstruct_had_batch(
            gu_w,
            self._gu_tr_ptrs[start_idx:end_idx],
            self._gu_suh_ptrs[start_idx:end_idx],
            self._gu_svh_ptrs[start_idx:end_idx],
            self.gu_spec.k_kernel,
            self.gu_spec.mcg,
            self.gu_spec.mul1,
        )
        ext.reconstruct_had_batch(
            dn_w,
            self._dn_tr_ptrs[start_idx:end_idx],
            self._dn_suh_ptrs[start_idx:end_idx],
            self._dn_svh_ptrs[start_idx:end_idx],
            self.dn_spec.k_kernel,
            self.dn_spec.mcg,
            self.dn_spec.mul1,
        )
        return gu_w, dn_w

    def _run_contiguous_group(
        self,
        x_h_f16: torch.Tensor,
        out_h: torch.Tensor,
        tokens: torch.Tensor,
        weights: torch.Tensor,
        tok_start: int,
        e_start_global: int,
        e_end_global: int,
        sub_counts: list[int],
        sub_total: int,
        cap_tokens: int,
        token_subchunk: int,
    ) -> None:
        dev = x_h_f16.device
        gu_w, dn_w = self._reconstruct_contiguous_range(e_start_global, e_end_global)

        if (e_end_global - e_start_global) == 1 and sub_total > cap_tokens:
            w_gu_2d = gu_w[0]
            w_dn_2d = dn_w[0]
            step_sub = min(token_subchunk, cap_tokens)
            for sub in range(0, sub_total, step_sub):
                sub_end = min(sub + step_sub, sub_total)
                m = sub_end - sub
                tok_idx = tokens[tok_start + sub : tok_start + sub_end]
                w_tok = weights[tok_start + sub : tok_start + sub_end]
                rows = self.scratch.rows_f16[:m]
                torch.index_select(x_h_f16, 0, tok_idx, out=rows)
                gu_out = self.scratch.gu_out_f16[:m]
                torch.mm(rows, w_gu_2d, out=gu_out)
                hid = self.scratch.hid_f16[:m]
                triton_swiglu7_fused(gu_out, out=hid)
                y_f16 = self.scratch.rows_f16[:m]
                torch.mm(hid, w_dn_2d, out=y_f16)
                triton_weighted_scatter_add(out_h, tok_idx, y_f16, w_tok)
            return

        tok_idx = tokens[tok_start : tok_start + sub_total]
        w_tok = weights[tok_start : tok_start + sub_total]
        rows = self.scratch.rows_f16[:sub_total]
        torch.index_select(x_h_f16, 0, tok_idx, out=rows)
        gu_out = self.scratch.gu_out_f16[:sub_total]
        ext.hgemm_ragged(rows, gu_w, gu_out, sub_counts)
        hid = self.scratch.hid_f16[:sub_total]
        triton_swiglu7_fused(gu_out, out=hid)
        y_f16 = self.scratch.rows_f16[:sub_total]
        ext.hgemm_ragged(hid, dn_w, y_f16, sub_counts)
        triton_weighted_scatter_add(out_h, tok_idx, y_f16, w_tok)

    def forward_local_heads(
        self,
        heads: torch.Tensor,
        head_offset: int = 0,
        max_batch_tokens: Optional[int] = None,
        token_subchunk: int = 16384,
    ) -> torch.Tensor:
        """Process local heads `[head_offset : head_offset + lH_sub]` via pre-allocated batched EXL3 + ragged HGEMM."""
        S, lH_sub, d = heads.shape
        dev = heads.device
        out = torch.empty((S, lH_sub, d), dtype=heads.dtype, device=dev)
        cap_tokens = min(max_batch_tokens, self.scratch.max_batch_tokens) if max_batch_tokens else self.scratch.max_batch_tokens

        all_tokens, all_weights, all_counts = self._route_heads_bmm(heads, head_offset=head_offset)

        max_batch = self.scratch.max_batch
        x_h_f16 = torch.empty((S, d), dtype=torch.float16, device=dev)
        out_h = torch.empty((S, d), dtype=torch.float32, device=dev)
        for h in range(lH_sub):
            x_h_f16.copy_(heads[:, h])
            out_h.zero_()
            tokens = all_tokens[h]
            weights = all_weights[h]
            counts = all_counts[h]
            h_off = (head_offset + h) * self.num_experts

            tok_start = 0
            e = 0
            E = self.num_experts
            while e < E:
                while e < E and counts[e] == 0:
                    e += 1
                if e >= E:
                    break
                b0 = e
                b1 = e + 1
                sub_total = counts[e]
                e += 1
                # Pack contiguous experts up to max_batch & cap_tokens (zeros inside are free in hgemm_ragged)
                while e < E and (e - b0) < max_batch and (sub_total + counts[e]) <= cap_tokens:
                    sub_total += counts[e]
                    e += 1
                    b1 = e
                # Trim trailing zero-count experts from reconstruction range
                while b1 > b0 and counts[b1 - 1] == 0:
                    b1 -= 1
                self._run_contiguous_group(
                    x_h_f16,
                    out_h,
                    tokens,
                    weights,
                    tok_start,
                    h_off + b0,
                    h_off + b1,
                    counts[b0:b1],
                    sub_total,
                    cap_tokens,
                    token_subchunk,
                )
                tok_start += sub_total

            out[:, h].copy_(out_h)

        del x_h_f16, out_h, all_tokens, all_weights
        return out

    def forward(self, x: torch.Tensor, parallel_group, on_local_start=None, on_local_end=None) -> torch.Tensor:
        s = x.shape[0]
        heads = x.view(s, self.num_heads, self.d_head)
        heads = parallel_group.seq_to_head(heads)
        if on_local_start is not None:
            on_local_start()
        try:
            out = self.forward_local_heads(heads)
        finally:
            if on_local_end is not None:
                on_local_end()
        out = parallel_group.head_to_seq(out)
        return out.reshape(s, -1)
