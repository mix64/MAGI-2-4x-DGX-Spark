"""NVFP4 W4A16 MultiHeadMoE for MAGI-2 on 4x DGX Spark (GB10, sm_121a).

Portions adapted from SandAI-org/MAGI-2. Copyright © 2026 SANDAI PTE. LIMITED. All rights reserved. Modified.

Native consumer for `DAGroup-PKU/RBA-MAGI-2-NVFP4` (`format='rba_sm120_nvfp4_v1'`):
- Each rank holds 4 heads x 256 experts = 1,024 experts per MoE layer (`part_{2*rank}`, `part_{2*rank+1}`),
  totaling 60.75 GiB across all 36 MoE layers (~20.75 GiB lighter than EXL3 6.13 bpw).
- Uses a bit-exact (`max_diff=0`) Triton batched NVFP4 dequantization kernel (`E2M1` + `E4M3FN` CuTe 32x4x4
  swizzled block-16 scales, `global_gain=1024.0`) directly into BF16 + PyTorch native `torch._grouped_mm`
  (zero ExLlamaV3 dependency, zero activation quantization error, ~96 ms/layer on GB10).
- Preserves the exact `forward_local_heads` interface used by `SparkMagi2Transformer`'s 2-way head-split
  RDMA pipeline and double-buffered async `dense_ag`.
"""

from __future__ import annotations

from typing import Callable, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl

from .chunked_ops import swiglu7_pair, triton_swiglu7_fused, triton_weighted_scatter_add


@triton.jit
def _nvfp4_dequant_batch_t_kernel(
    qw_ptrs_ptr,
    sw_ptrs_ptr,
    out_ptr,
    N: tl.constexpr,
    K: tl.constexpr,
    out_stride_b,
    out_stride_k,
    out_stride_n,
):
    """Dequantize `B` NVFP4 experts (`[N, K//2]` u8 + CuTe 32x4x4 swizzled fp8 scales) -> `[B, K, N]` BF16."""
    pid = tl.program_id(0)
    num_k_tiles = K // 64
    num_n_tiles = N // 128
    tiles_per_exp = num_n_tiles * num_k_tiles
    b = pid // tiles_per_exp
    rem = pid % tiles_per_exp
    n_tile = rem // num_k_tiles
    k_tile = rem % num_k_tiles

    qw_base = tl.load(qw_ptrs_ptr + b).to(tl.pointer_type(tl.uint8))
    sw_base = tl.load(sw_ptrs_ptr + b).to(tl.pointer_type(tl.float8e4nv))

    r = tl.arange(0, 128)
    r32 = r % 32
    g4 = r // 32
    byte_k = tl.arange(0, 32)
    sw_tile_off = (n_tile * num_k_tiles + k_tile) * 512
    kb_for_byte = byte_k // 8

    # CuTe 32x4x4 swizzle: [N//128, (K//16)//4, 32, 4, 4] with global_gain=1024.0
    s_byte = (
        tl.load(sw_base + sw_tile_off + r32[:, None] * 16 + g4[:, None] * 4 + kb_for_byte[None, :]).to(tl.float32)
        * (1.0 / 1024.0)
    )

    n_idx = n_tile * 128 + r
    qw_off = n_idx[:, None] * (K // 2) + (k_tile * 32 + byte_k[None, :])
    b_u8 = tl.load(qw_base + qw_off)

    lo_u = (b_u8 & 0x0F).to(tl.int32)
    hi_u = ((b_u8 >> 4) & 0x0F).to(tl.int32)

    lo_m = lo_u & 7
    lo_s = tl.where((lo_u & 8) != 0, -1.0, 1.0)
    lo_v = tl.where(
        lo_m == 0, 0.0,
        tl.where(lo_m == 1, 0.5,
        tl.where(lo_m == 2, 1.0,
        tl.where(lo_m == 3, 1.5,
        tl.where(lo_m == 4, 2.0,
        tl.where(lo_m == 5, 3.0,
        tl.where(lo_m == 6, 4.0, 6.0)))))))

    hi_m = hi_u & 7
    hi_s = tl.where((hi_u & 8) != 0, -1.0, 1.0)
    hi_v = tl.where(
        hi_m == 0, 0.0,
        tl.where(hi_m == 1, 0.5,
        tl.where(hi_m == 2, 1.0,
        tl.where(hi_m == 3, 1.5,
        tl.where(hi_m == 4, 2.0,
        tl.where(hi_m == 5, 3.0,
        tl.where(hi_m == 6, 4.0, 6.0)))))))

    lo_w = (lo_s * lo_v * s_byte).to(out_ptr.dtype.element_ty)
    hi_w = (hi_s * hi_v * s_byte).to(out_ptr.dtype.element_ty)

    k_even = k_tile * 64 + byte_k * 2
    k_odd = k_even + 1
    out_b = out_ptr + b * out_stride_b
    tl.store(out_b + k_even[None, :] * out_stride_k + n_idx[:, None] * out_stride_n, lo_w)
    tl.store(out_b + k_odd[None, :] * out_stride_k + n_idx[:, None] * out_stride_n, hi_w)


def _make_ptr_table(t: torch.Tensor) -> torch.Tensor:
    """Create a 1D int64 GPU tensor of byte addresses for each expert slice `t[i]`."""
    base = t.data_ptr()
    stride_b = t.stride(0) * t.element_size()
    return torch.arange(t.shape[0], dtype=torch.int64, device=t.device) * stride_b + base


class SharedNVFP4Scratch:
    """Pre-allocated BF16 scratch buffers shared across all 36 NVFP4 MoE layers (~352 MiB total)."""

    def __init__(
        self,
        d_head: int,
        d_expert: int,
        device: torch.device,
        max_batch: int = 32,
        max_batch_tokens: int = 32768,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        self.d_head = d_head
        self.d_expert = d_expert
        self.max_batch = max_batch
        self.max_batch_tokens = max_batch_tokens
        self.dtype = dtype
        self.gu_w = torch.empty((max_batch, d_head, 2 * d_expert), dtype=dtype, device=device)
        self.dn_w = torch.empty((max_batch, d_expert, d_head), dtype=dtype, device=device)
        self.rows = torch.empty((max_batch_tokens, d_head), dtype=dtype, device=device)
        self.hid = torch.empty((max_batch_tokens, d_expert), dtype=dtype, device=device)


class NVFP4MultiHeadMoE(nn.Module):
    """Drop-in replacement for MAGI-2 `MultiHeadMoE` using RBA-MAGI-2-NVFP4 weights + Triton W4A16 + `_grouped_mm`."""

    def __init__(
        self,
        num_heads: int,
        d_head: int,
        d_expert: int,
        num_experts: int,
        top_k: int,
        route_scale: float,
        rank: int,
        world_size: int,
        scratch: SharedNVFP4Scratch,
        swiglu_fn: Optional[Callable] = None,
    ) -> None:
        super().__init__()
        assert num_heads % world_size == 0
        self.num_heads = num_heads
        self.local_heads = num_heads // world_size
        self.head_start = rank * self.local_heads
        self.d_head = d_head
        self.d_expert = d_expert
        self.num_experts = num_experts
        self.local_experts = self.local_heads * num_experts
        self.top_k = top_k
        self.route_scale = route_scale
        self.rank = rank
        self.world_size = world_size
        self.scratch = scratch
        self.swiglu_fn = swiglu_fn or swiglu7_pair

        self.router_weight_t: Optional[torch.Tensor] = None
        self.router_bias: Optional[torch.Tensor] = None
        self.gu_qweight: Optional[torch.Tensor] = None
        self.gu_scales: Optional[torch.Tensor] = None
        self.dn_qweight: Optional[torch.Tensor] = None
        self.dn_scales: Optional[torch.Tensor] = None

        self._gu_q_ptrs: Optional[torch.Tensor] = None
        self._gu_s_ptrs: Optional[torch.Tensor] = None
        self._dn_q_ptrs: Optional[torch.Tensor] = None
        self._dn_s_ptrs: Optional[torch.Tensor] = None

    def load_nvfp4_weights(
        self,
        router_weight_local: torch.Tensor,
        router_bias_local: torch.Tensor,
        gu_qweight: torch.Tensor,
        gu_scales: torch.Tensor,
        dn_qweight: torch.Tensor,
        dn_scales: torch.Tensor,
    ) -> None:
        expected_gu_q = (self.local_experts, 2 * self.d_expert, self.d_head // 2)
        expected_gu_s = (self.local_experts, (2 * self.d_expert * self.d_head) // 16)
        expected_dn_q = (self.local_experts, self.d_head, self.d_expert // 2)
        expected_dn_s = (self.local_experts, (self.d_head * self.d_expert) // 16)

        assert gu_qweight.dtype == torch.uint8 and gu_qweight.shape == expected_gu_q, (
            f"Unexpected gu_qweight {tuple(gu_qweight.shape)} {gu_qweight.dtype}, expected {expected_gu_q} uint8"
        )
        assert gu_scales.dtype == torch.uint8 and gu_scales.shape == expected_gu_s, (
            f"Unexpected gu_scales {tuple(gu_scales.shape)} {gu_scales.dtype}, expected {expected_gu_s} uint8"
        )
        assert dn_qweight.dtype == torch.uint8 and dn_qweight.shape == expected_dn_q, (
            f"Unexpected dn_qweight {tuple(dn_qweight.shape)} {dn_qweight.dtype}, expected {expected_dn_q} uint8"
        )
        assert dn_scales.dtype == torch.uint8 and dn_scales.shape == expected_dn_s, (
            f"Unexpected dn_scales {tuple(dn_scales.shape)} {dn_scales.dtype}, expected {expected_dn_s} uint8"
        )

        self.router_weight_t = router_weight_local.to(dtype=torch.float32).transpose(1, 2).contiguous()
        self.router_bias = router_bias_local.to(dtype=torch.float32).contiguous()
        self.gu_qweight = gu_qweight.contiguous()
        self.gu_scales = gu_scales.contiguous()
        self.dn_qweight = dn_qweight.contiguous()
        self.dn_scales = dn_scales.contiguous()

        self._gu_q_ptrs = _make_ptr_table(self.gu_qweight)
        self._gu_s_ptrs = _make_ptr_table(self.gu_scales)
        self._dn_q_ptrs = _make_ptr_table(self.dn_qweight)
        self._dn_s_ptrs = _make_ptr_table(self.dn_scales)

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

    def _dequant_contiguous_range(self, start_idx: int, end_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Bit-exact Triton NVFP4 -> BF16 dequantization for `[start_idx, end_idx)` with zero H2D pointer sync."""
        nb = end_idx - start_idx
        gu_w = self.scratch.gu_w[:nb]
        dn_w = self.scratch.dn_w[:nb]
        n_gu = 2 * self.d_expert
        k_gu = self.d_head
        n_dn = self.d_head
        k_dn = self.d_expert

        _nvfp4_dequant_batch_t_kernel[(nb * (n_gu // 128) * (k_gu // 64),)](
            self._gu_q_ptrs[start_idx:end_idx],
            self._gu_s_ptrs[start_idx:end_idx],
            gu_w,
            N=n_gu,
            K=k_gu,
            out_stride_b=gu_w.stride(0),
            out_stride_k=gu_w.stride(1),
            out_stride_n=gu_w.stride(2),
        )
        _nvfp4_dequant_batch_t_kernel[(nb * (n_dn // 128) * (k_dn // 64),)](
            self._dn_q_ptrs[start_idx:end_idx],
            self._dn_s_ptrs[start_idx:end_idx],
            dn_w,
            N=n_dn,
            K=k_dn,
            out_stride_b=dn_w.stride(0),
            out_stride_k=dn_w.stride(1),
            out_stride_n=dn_w.stride(2),
        )
        return gu_w, dn_w

    def _run_contiguous_group(
        self,
        x_h: torch.Tensor,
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
        dev = x_h.device
        gu_w, dn_w = self._dequant_contiguous_range(e_start_global, e_end_global)

        if (e_end_global - e_start_global) == 1 and sub_total > cap_tokens:
            w_gu_2d = gu_w[0]
            w_dn_2d = dn_w[0]
            step_sub = min(token_subchunk, cap_tokens)
            for sub in range(0, sub_total, step_sub):
                sub_end = min(sub + step_sub, sub_total)
                m = sub_end - sub
                tok_idx = tokens[tok_start + sub : tok_start + sub_end]
                w_tok = weights[tok_start + sub : tok_start + sub_end]
                rows = self.scratch.rows[:m]
                torch.index_select(x_h, 0, tok_idx, out=rows)
                gu_out = torch.mm(rows, w_gu_2d)
                hid = self.scratch.hid[:m]
                triton_swiglu7_fused(gu_out, out=hid)
                del gu_out
                y_out = self.scratch.rows[:m]
                torch.mm(hid, w_dn_2d, out=y_out)
                triton_weighted_scatter_add(out_h, tok_idx, y_out, w_tok)
            return

        tok_idx = tokens[tok_start : tok_start + sub_total]
        w_tok = weights[tok_start : tok_start + sub_total]
        rows = self.scratch.rows[:sub_total]
        torch.index_select(x_h, 0, tok_idx, out=rows)
        offs = torch.tensor(sub_counts, dtype=torch.int32, device=dev).cumsum(0, dtype=torch.int32)
        gu_out = torch._grouped_mm(rows, gu_w, offs=offs)
        hid = self.scratch.hid[:sub_total]
        triton_swiglu7_fused(gu_out, out=hid)
        del gu_out
        y_out = torch._grouped_mm(hid, dn_w, offs=offs)
        if not y_out.is_contiguous():
            y_out = y_out.contiguous()
        triton_weighted_scatter_add(out_h, tok_idx, y_out, w_tok)

    def forward_local_heads(
        self,
        heads: torch.Tensor,
        head_offset: int = 0,
        max_batch_tokens: Optional[int] = None,
        token_subchunk: int = 16384,
    ) -> torch.Tensor:
        """Process local heads `[head_offset : head_offset + lH_sub]` via Triton NVFP4 dequant + `torch._grouped_mm`."""
        S, lH_sub, d = heads.shape
        dev = heads.device
        out = torch.empty((S, lH_sub, d), dtype=heads.dtype, device=dev)
        cap_tokens = min(max_batch_tokens, self.scratch.max_batch_tokens) if max_batch_tokens else self.scratch.max_batch_tokens

        all_tokens, all_weights, all_counts = self._route_heads_bmm(heads, head_offset=head_offset)

        max_batch = self.scratch.max_batch
        work_dtype = self.scratch.dtype
        x_h = torch.empty((S, d), dtype=work_dtype, device=dev)
        out_h = torch.empty((S, d), dtype=torch.float32, device=dev)
        for h in range(lH_sub):
            x_h.copy_(heads[:, h])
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
                while e < E and (e - b0) < max_batch and (sub_total + counts[e]) <= cap_tokens:
                    sub_total += counts[e]
                    e += 1
                    b1 = e
                while b1 > b0 and counts[b1 - 1] == 0:
                    b1 -= 1
                self._run_contiguous_group(
                    x_h,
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

        del x_h, out_h, all_tokens, all_weights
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
