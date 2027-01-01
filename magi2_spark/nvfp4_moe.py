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

import ctypes
import os
from pathlib import Path
from typing import Callable, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl

from .chunked_ops import (
    swiglu7_pair,
    triton_gather_reduce_topk,
    triton_swiglu7_fused,
    triton_weighted_scatter_add,
)

_W4A4_LIB_CACHE: Optional[ctypes.CDLL] = None
_DEFAULT_W4A4_LIB_PATHS = (
    "/srv/local/magi2/attn_backends/libw4a4_moe.so",
    str(Path(__file__).resolve().parent / "csrc" / "libw4a4_moe.so"),
    "/srv/local/tmp/nvfp4_w4a4/libw4a4_moe_v2b.so",
)


def _get_w4a4_lib() -> ctypes.CDLL:
    global _W4A4_LIB_CACHE
    if _W4A4_LIB_CACHE is not None:
        return _W4A4_LIB_CACHE
    env_p = os.environ.get("MAGI2_MOE_W4A4_LIB", "").strip()
    candidates = [env_p] if env_p else list(_DEFAULT_W4A4_LIB_PATHS)
    lib_path = None
    for p in candidates:
        if p and os.path.isfile(p):
            lib_path = p
            break
    if lib_path is None:
        raise FileNotFoundError(
            f"Native sm_121a W4A4 MoE library not found in {candidates}. "
            "Build magi2_spark/csrc/w4a4_moe_sm121.cu to libw4a4_moe.so first."
        )
    lib = ctypes.CDLL(lib_path)
    lib.launch_w4a4_moe_group_512_2048.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.launch_w4a4_moe_group_512_2048.restype = ctypes.c_int
    _W4A4_LIB_CACHE = lib
    return lib


@triton.jit
def _decode_e2m1_arith(u_u8):
    """Branch-minimal bitcast decode of NVFP4 E2M1 nibbles -> float32 (bit-exact)."""
    u = u_u8.to(tl.uint32)
    m = u & 7
    sign = (u & 8) << 28
    norm = ((126 + (m >> 1)) << 23) | ((m & 1) << 22)
    mag_bits = tl.where(m >= 2, norm, tl.where(m == 1, 0x3F000000, 0))
    return (sign | mag_bits).to(tl.float32, bitcast=True)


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

    lo_w = (_decode_e2m1_arith(b_u8 & 0x0F) * s_byte).to(out_ptr.dtype.element_ty)
    hi_w = (_decode_e2m1_arith((b_u8 >> 4) & 0x0F) * s_byte).to(out_ptr.dtype.element_ty)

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
        # Lazily-sized buffers for atomic-free gather-reduce (1 head at a time)
        self._x_h: Optional[torch.Tensor] = None
        self._y_all: Optional[torch.Tensor] = None
        self._arange_sk: Optional[torch.Tensor] = None
        # Lazily-sized NVFP4 W4A4 scratch buffers (~44 MiB only when W4A4 enabled)
        self._w4a4_x_q: Optional[torch.Tensor] = None
        self._w4a4_x_s: Optional[torch.Tensor] = None
        self._w4a4_hid_q: Optional[torch.Tensor] = None
        self._w4a4_hid_s: Optional[torch.Tensor] = None
        self._w4a4_task_buf: Optional[torch.Tensor] = None
        self._w4a4_max_tasks: int = 0

    def get_w4a4_scratch(
        self, max_m: int, max_b: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
        dev = self.rows.device
        cap_m = max(max_m, self.max_batch_tokens)
        if self._w4a4_x_q is None or self._w4a4_x_q.shape[0] < cap_m:
            self._w4a4_x_q = torch.empty((cap_m, self.d_head // 2), dtype=torch.uint8, device=dev)
            self._w4a4_x_s = torch.empty((cap_m, self.d_head // 16), dtype=torch.uint8, device=dev)
            self._w4a4_hid_q = torch.empty((cap_m, self.d_expert // 2), dtype=torch.uint8, device=dev)
            self._w4a4_hid_s = torch.empty((cap_m, self.d_expert // 16), dtype=torch.uint8, device=dev)
        need_tasks = (cap_m + 127) // 128 + max_b + 16
        if self._w4a4_task_buf is None or self._w4a4_max_tasks < need_tasks:
            self._w4a4_max_tasks = need_tasks
            self._w4a4_task_buf = torch.empty(3 * need_tasks + 1, dtype=torch.int32, device=dev)
        return (
            self._w4a4_x_q,
            self._w4a4_x_s,
            self._w4a4_hid_q,
            self._w4a4_hid_s,
            self._w4a4_task_buf,
            self._w4a4_max_tasks,
        )

    def get_head_scratch(self, S: int, top_k: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        dev = self.rows.device
        if self._x_h is None or self._x_h.shape[0] < S:
            self._x_h = torch.empty((S, self.d_head), dtype=self.dtype, device=dev)
        sk = S * top_k
        if self._y_all is None or self._y_all.shape[0] < sk:
            self._y_all = torch.empty((sk, self.d_head), dtype=self.dtype, device=dev)
        if self._arange_sk is None or self._arange_sk.shape[0] < sk:
            self._arange_sk = torch.arange(sk, dtype=torch.int32, device=dev)
        return self._x_h[:S], self._y_all[:sk], self._arange_sk[:sk]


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
    ) -> tuple[list[torch.Tensor], list[torch.Tensor], torch.Tensor, list[list[int]], torch.Tensor]:
        """Batched routing across `lH_sub` local heads with fast int16 sort + zero-H2D GPU cumsum offs."""
        S, lH_sub, d = heads.shape
        dev = heads.device
        rw_sub = self.router_weight_t[head_offset : head_offset + lH_sub]
        rb_sub = self.router_bias[head_offset : head_offset + lH_sub]
        probs_all = torch.empty((lH_sub, S, self.top_k), dtype=torch.float32, device=dev)
        ids_all = torch.empty((lH_sub, S, self.top_k), dtype=torch.int16, device=dev)
        for start in range(0, S, chunk_size):
            end = min(start + chunk_size, S)
            xh = heads[start:end].transpose(0, 1).float()
            scores = torch.sigmoid(torch.bmm(xh, rw_sub))
            biased = scores + rb_sub[:, None, :]
            top_ids = biased.topk(self.top_k, dim=-1).indices
            top_probs = F.normalize(scores.gather(-1, top_ids), p=1, dim=-1, eps=1e-12) * self.route_scale
            ids_all[:, start:end] = top_ids.to(torch.int16)
            probs_all[:, start:end] = top_probs

        _, _, arange_sk = self.scratch.get_head_scratch(S, self.top_k)
        all_tokens: list[torch.Tensor] = []
        all_inv: list[torch.Tensor] = []
        all_counts_t: list[torch.Tensor] = []
        for h in range(lH_sub):
            flat = ids_all[h].flatten()
            _, order = torch.sort(flat, stable=False)
            all_tokens.append(order // self.top_k)
            inv = torch.empty(S * self.top_k, dtype=torch.int32, device=dev)
            inv.scatter_(0, order, arange_sk)
            all_inv.append(inv.view(S, self.top_k))
            all_counts_t.append(torch.bincount(flat.to(torch.int32), minlength=self.num_experts))
        del ids_all
        counts_gpu = torch.stack(all_counts_t, dim=0)
        all_counts = counts_gpu.cpu().tolist()
        counts_cumsum_gpu = counts_gpu.to(torch.int32).cumsum(dim=1, dtype=torch.int32)
        return all_tokens, all_inv, probs_all, all_counts, counts_cumsum_gpu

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
        y_all_dst: torch.Tensor,
        tokens: torch.Tensor,
        tok_start: int,
        e_start_global: int,
        e_end_global: int,
        offs: torch.Tensor,
        sub_total: int,
        cap_tokens: int,
        token_subchunk: int,
        use_w4a4: bool = False,
    ) -> None:
        if use_w4a4 and self.d_head == 512 and self.d_expert == 2048 and x_h.dtype == torch.bfloat16:
            lib = _get_w4a4_lib()
            stream = torch.cuda.current_stream(x_h.device).cuda_stream
            nb = e_end_global - e_start_global
            x_q, x_s, hid_q, hid_s, task_buf, max_tasks = self.scratch.get_w4a4_scratch(
                min(sub_total, cap_tokens), nb
            )
            if nb == 1 and sub_total > cap_tokens:
                step_sub = min(token_subchunk, cap_tokens)
                for sub in range(0, sub_total, step_sub):
                    sub_end = min(sub + step_sub, sub_total)
                    m = sub_end - sub
                    tok_idx = tokens[tok_start + sub : tok_start + sub_end]
                    offs_1 = torch.tensor([m], dtype=torch.int32, device=x_h.device)
                    rc = lib.launch_w4a4_moe_group_512_2048(
                        x_h.data_ptr(),
                        tok_idx.data_ptr(),
                        offs_1.data_ptr(),
                        1,
                        m,
                        self._gu_q_ptrs[e_start_global:e_end_global].data_ptr(),
                        self._gu_s_ptrs[e_start_global:e_end_global].data_ptr(),
                        self._dn_q_ptrs[e_start_global:e_end_global].data_ptr(),
                        self._dn_s_ptrs[e_start_global:e_end_global].data_ptr(),
                        x_q.data_ptr(),
                        x_s.data_ptr(),
                        hid_q.data_ptr(),
                        hid_s.data_ptr(),
                        task_buf.data_ptr(),
                        max_tasks,
                        y_all_dst[tok_start + sub : tok_start + sub_end].data_ptr(),
                        stream,
                    )
                    if rc != 0:
                        raise RuntimeError(f"W4A4 MoE kernel failed with CUDA error {rc}")
                return

            tok_idx = tokens[tok_start : tok_start + sub_total]
            rc = lib.launch_w4a4_moe_group_512_2048(
                x_h.data_ptr(),
                tok_idx.data_ptr(),
                offs.data_ptr(),
                nb,
                sub_total,
                self._gu_q_ptrs[e_start_global:e_end_global].data_ptr(),
                self._gu_s_ptrs[e_start_global:e_end_global].data_ptr(),
                self._dn_q_ptrs[e_start_global:e_end_global].data_ptr(),
                self._dn_s_ptrs[e_start_global:e_end_global].data_ptr(),
                x_q.data_ptr(),
                x_s.data_ptr(),
                hid_q.data_ptr(),
                hid_s.data_ptr(),
                task_buf.data_ptr(),
                max_tasks,
                y_all_dst[tok_start : tok_start + sub_total].data_ptr(),
                stream,
            )
            if rc != 0:
                raise RuntimeError(f"W4A4 MoE kernel failed with CUDA error {rc}")
            return

        gu_w, dn_w = self._dequant_contiguous_range(e_start_global, e_end_global)

        if (e_end_global - e_start_global) == 1 and sub_total > cap_tokens:
            w_gu_2d = gu_w[0]
            w_dn_2d = dn_w[0]
            step_sub = min(token_subchunk, cap_tokens)
            for sub in range(0, sub_total, step_sub):
                sub_end = min(sub + step_sub, sub_total)
                m = sub_end - sub
                tok_idx = tokens[tok_start + sub : tok_start + sub_end]
                rows = self.scratch.rows[:m]
                torch.index_select(x_h, 0, tok_idx, out=rows)
                gu_out = torch.mm(rows, w_gu_2d)
                hid = self.scratch.hid[:m]
                triton_swiglu7_fused(gu_out, out=hid)
                del gu_out
                torch.mm(hid, w_dn_2d, out=y_all_dst[tok_start + sub : tok_start + sub_end])
            return

        tok_idx = tokens[tok_start : tok_start + sub_total]
        rows = self.scratch.rows[:sub_total]
        torch.index_select(x_h, 0, tok_idx, out=rows)
        gu_out = torch._grouped_mm(rows, gu_w, offs=offs)
        hid = self.scratch.hid[:sub_total]
        triton_swiglu7_fused(gu_out, out=hid)
        del gu_out
        y_out = torch._grouped_mm(hid, dn_w, offs=offs)
        y_all_dst[tok_start : tok_start + sub_total].copy_(y_out)

    def forward_local_heads(
        self,
        heads: torch.Tensor,
        head_offset: int = 0,
        max_batch_tokens: Optional[int] = None,
        token_subchunk: int = 16384,
        use_w4a4: Optional[bool] = None,
    ) -> torch.Tensor:
        """Process local heads `[head_offset : head_offset + lH_sub]` via W4A16 Triton or W4A4 sm_121a NVFP4."""
        S, lH_sub, d = heads.shape
        dev = heads.device
        out = torch.empty((S, lH_sub, d), dtype=heads.dtype, device=dev)
        cap_tokens = min(max_batch_tokens, self.scratch.max_batch_tokens) if max_batch_tokens else self.scratch.max_batch_tokens
        w4a4_enabled = (os.environ.get("MAGI2_MOE_W4A4", "1") == "1") if use_w4a4 is None else bool(use_w4a4)

        all_tokens, all_inv, probs_all, all_counts, counts_cumsum_gpu = self._route_heads_bmm(
            heads, head_offset=head_offset
        )

        max_batch = self.scratch.max_batch
        x_h, y_all, _ = self.scratch.get_head_scratch(S, self.top_k)
        for h in range(lH_sub):
            x_h.copy_(heads[:, h])
            tokens = all_tokens[h]
            counts = all_counts[h]
            cs_h = counts_cumsum_gpu[h]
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
                offs = cs_h[b0:b1] - (cs_h[b0 - 1] if b0 > 0 else 0)
                self._run_contiguous_group(
                    x_h,
                    y_all,
                    tokens,
                    tok_start,
                    h_off + b0,
                    h_off + b1,
                    offs,
                    sub_total,
                    cap_tokens,
                    token_subchunk,
                    use_w4a4=w4a4_enabled,
                )
                tok_start += sub_total

            triton_gather_reduce_topk(y_all, all_inv[h], probs_all[h], out[:, h])

        del all_tokens, all_inv, probs_all
        return out

    def forward(
        self, x: torch.Tensor, parallel_group, on_local_start=None, on_local_end=None, use_w4a4: Optional[bool] = None
    ) -> torch.Tensor:
        s = x.shape[0]
        heads = x.view(s, self.num_heads, self.d_head)
        heads = parallel_group.seq_to_head(heads)
        if on_local_start is not None:
            on_local_start()
        try:
            out = self.forward_local_heads(heads, use_w4a4=use_w4a4)
        finally:
            if on_local_end is not None:
                on_local_end()
        out = parallel_group.head_to_seq(out)
        return out.reshape(s, -1)
