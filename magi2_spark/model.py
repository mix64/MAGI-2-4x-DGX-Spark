"""4-node DGX Spark MAGI-2 Transformer (NVFP4 MoE + Sharded BF16 Dense).

Portions adapted from SandAI-org/MAGI-2. Copyright © 2026 SANDAI PTE. LIMITED. All rights reserved. Modified.

- Native NVFP4 W4A16 MoE experts (`DAGroup-PKU/RBA-MAGI-2-NVFP4`, 60.75 GiB/rank, zero ExLlamaV3 dep)
- Layer-wise sharded BF16 Dense & Attention weights (double-buffered for async prefetch)
- Collective communication via `RoCEParallelGroup` (`spark_ring` zero-copy RoCE or standard PyTorch NCCL)
- Chunked mHC / PreAdapter / PostAdapter / Dense MLP + identity-perm fast path
- Runtime env-switchable Attention (`spark_attn` default | `sage2++` | `sol_attn2` | `flash`)
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import os
import sys
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open

MAGI2_SRC = os.environ.get("MAGI2_SRC", "./third_party/MAGI-2")
if MAGI2_SRC not in sys.path:
    sys.path.insert(0, MAGI2_SRC)

from .attention import AttnRuntimeConfig, dispatch_attention
from .chunked_ops import (
    chunked_mhc_post_inplace,
    chunked_mhc_pre,
    chunked_post_adapter,
    chunked_pre_adapter,
    is_identity_perm,
    slice_modality_sizes,
    swiglu7_pair,
    triton_attn_gate,
    triton_fused_qkv_norm_rope_pack,
    triton_rmsnorm,
    triton_swiglu7_pair,
)
from .nvfp4_moe import NVFP4MultiHeadMoE, SharedNVFP4Scratch
from .flash_attn_shim import ensure_flash_attn_installed
from .sharded_dense import LayerWeightShard, bind_layer_weights

ensure_flash_attn_installed()

from inference.common.magi2_config import ModelConfig  # noqa: E402
from inference.model.magi2 import (  # noqa: E402
    AUDIO,
    NUM_MODALITY,
    TEXT,
    VIDEO,
    Attention,
    ForwardContext,
    GroupedLinear,
    HyperConnection,
    MLP,
    PostAdapter,
    PreAdapter,
    RMSNorm,
    apply_rope,
    rms_norm,
)


def _chunked_mlp_forward(mlp: MLP, x: torch.Tensor, sizes: list[int], swiglu_fn=swiglu7_pair, chunk_size: int = 16384) -> torch.Tensor:
    T = x.shape[0]
    out = torch.empty_like(x)
    for start in range(0, T, chunk_size):
        end = min(start + chunk_size, T)
        cs = slice_modality_sizes(sizes, start, end)
        xc = mlp.pre_norm(x[start:end], cs)
        gu = mlp.gate_up_proj(xc, cs)
        g, u = gu.chunk(2, dim=-1)
        h = swiglu_fn(g, u)
        out[start:end] = mlp.down_proj(h, cs)
    return out


class SparkAttention(nn.Module):
    """Attention wrapper using RoCE parallel group + runtime env-switchable attention backend."""

    def __init__(self, config: ModelConfig, num_modality: int, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        hidden, D = config.hidden_size, config.head_dim
        self.num_heads_q, self.num_heads_kv, self.head_dim = config.num_heads_q, config.num_heads_kv, D
        self.q_size, self.kv_size = self.num_heads_q * D, self.num_heads_kv * D
        self.pre_norm = RMSNorm(hidden, num_modality)
        self.linear_g = GroupedLinear(hidden, self.num_heads_q, num_modality, dtype=torch.float32)
        self.linear_qkv = GroupedLinear(hidden, self.q_size + 2 * self.kv_size, num_modality)
        self.linear_proj = GroupedLinear(self.q_size, hidden, num_modality)
        self.sinks = nn.Parameter(torch.empty(self.num_heads_q, dtype=torch.float32))
        self.q_norm = RMSNorm(D, num_modality, out_dtype=torch.float32)
        self.k_norm = RMSNorm(D, num_modality, out_dtype=torch.float32)

    def forward(
        self,
        x: torch.Tensor,
        rope_mod: torch.Tensor,
        ctx: ForwardContext,
        identity_perm: bool,
        parallel_group,
        attn_cfg: AttnRuntimeConfig,
        video_tokens: Optional[int],
        audio_end_token: Optional[int],
        lse_stats: Optional[dict],
        chunk_size: int = 16384,
        step_idx: int = 0,
    ) -> torch.Tensor:
        rows, H, G, D = x.shape[0], self.num_heads_q, self.num_heads_kv, self.head_dim
        ws = parallel_group.world_size
        if H % ws != 0 or G % ws != 0:
            raise ValueError(f"num_heads_q={H} and num_heads_kv={G} must be divisible by world_size={ws}")
        h_loc, g_loc = H // ws, G // ws

        g_out = torch.empty((rows, H), dtype=torch.float32, device=x.device)
        use_fused_qkv = x.is_cuda and D == 128 and rope_mod.shape[-1] <= 128
        if use_fused_qkv:
            # Zero-copy direct staging into RDMA send buffer when available!
            pack_shape = (ws, rows, h_loc + 2 * g_loc, D)
            direct_stage = parallel_group.get_a2a_send_view_4way(pack_shape, torch.bfloat16)
            if direct_stage is not None:
                qkv_pack_4, pb_qkv, st_qkv = direct_stage
            else:
                qkv_pack_4 = torch.empty(pack_shape, dtype=torch.bfloat16, device=x.device)
            for start in range(0, rows, chunk_size):
                end = min(start + chunk_size, rows)
                cs = slice_modality_sizes(ctx.sizes, start, end)
                xn = triton_rmsnorm(self.pre_norm, x[start:end], cs)
                g_out[start:end] = self.linear_g(xn.float(), cs)
                qkv = self.linear_qkv(xn, cs)
                del xn
                triton_fused_qkv_norm_rope_pack(
                    qkv,
                    self.q_norm,
                    self.k_norm,
                    rope_mod[start:end],
                    ctx.perm[start:end],
                    identity_perm,
                    cs,
                    H,
                    G,
                    D,
                    ws,
                    out=qkv_pack_4,
                    row_offset=start,
                    T_total=rows,
                )
                del qkv
            if direct_stage is not None:
                q_h, k_h, v_h = parallel_group.a2a_in_split_qkv_direct(
                    pb_qkv, st_qkv, rows, h_loc, g_loc, D, torch.bfloat16
                )
            else:
                qkv_h = parallel_group.a2a_prepacked_4way(qkv_pack_4)
                del qkv_pack_4
                q_h = qkv_h[:, :h_loc].contiguous()
                k_h = qkv_h[:, h_loc : h_loc + g_loc].contiguous()
                v_h = qkv_h[:, h_loc + g_loc :].contiguous()
                del qkv_h
        else:
            qkv_pack = torch.empty((rows, ws, h_loc + 2 * g_loc, D), dtype=torch.bfloat16, device=x.device)
            for start in range(0, rows, chunk_size):
                end = min(start + chunk_size, rows)
                cs = slice_modality_sizes(ctx.sizes, start, end)
                rc = rope_mod[start:end]
                xn = triton_rmsnorm(self.pre_norm, x[start:end], cs)
                g_out[start:end] = self.linear_g(xn.float(), cs)
                qkv = self.linear_qkv(xn, cs)
                qc, kc, vc = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=1)
                q_bf = apply_rope(self.q_norm(qc.reshape(-1, H, D), cs), rc)
                k_bf = apply_rope(self.k_norm(kc.reshape(-1, G, D), cs), rc)
                v_bf = vc.reshape(-1, G, D)
                qkv_pack[start:end, :, :h_loc] = q_bf.view(-1, ws, h_loc, D)
                qkv_pack[start:end, :, h_loc : h_loc + g_loc] = k_bf.view(-1, ws, g_loc, D)
                qkv_pack[start:end, :, h_loc + g_loc :] = v_bf.view(-1, ws, g_loc, D)
            if not identity_perm:
                qkv_pack = qkv_pack[ctx.inv_perm]
            qkv_h = parallel_group.seq_to_head(qkv_pack.view(rows, ws * (h_loc + 2 * g_loc), D))
            del qkv_pack
            q_h = qkv_h[:, :h_loc].contiguous()
            k_h = qkv_h[:, h_loc : h_loc + g_loc].contiguous()
            v_h = qkv_h[:, h_loc + g_loc :].contiguous()
            del qkv_h

        sinks_local = self.sinks.chunk(parallel_group.world_size, dim=-1)[parallel_group.rank]
        attn_h = dispatch_attention(
            q_h,
            k_h,
            v_h,
            sinks_local,
            ctx.valid,
            layer_idx=self.layer_idx,
            cfg=attn_cfg,
            video_tokens=video_tokens,
            audio_end_token=audio_end_token,
            lse_stats=lse_stats,
            step_idx=step_idx,
        )
        del q_h, k_h, v_h

        out_seq = parallel_group.head_to_seq(attn_h)
        del attn_h
        if not identity_perm:
            out_seq = out_seq[ctx.perm]

        # Chunked fused Triton gate + linear_proj (0 FP32 intermediate)
        proj_out = torch.empty((rows, x.shape[1]), dtype=x.dtype, device=x.device)
        for start in range(0, rows, chunk_size):
            end = min(start + chunk_size, rows)
            cs = slice_modality_sizes(ctx.sizes, start, end)
            gated = triton_attn_gate(out_seq[start:end], g_out[start:end])
            proj_out[start:end] = self.linear_proj(gated, cs)
        return proj_out


class SparkMoELayer(nn.Module):
    """MoELayer with NVFP4 routed experts + chunked shared/modality/split/merge MLPs."""

    def __init__(
        self,
        config: ModelConfig,
        rank: int,
        world_size: int,
        scratch: SharedNVFP4Scratch,
        swiglu_fn=swiglu7_pair,
    ) -> None:
        super().__init__()
        hidden, moe = config.hidden_size, config.moe_config
        mid = moe.split_merge_intermediate_size or hidden
        self.pre_norm = RMSNorm(hidden, NUM_MODALITY)
        self.split_linear = GroupedLinear(hidden, mid)
        self.merge_linear = GroupedLinear(mid, hidden)
        self.moe_mlp = NVFP4MultiHeadMoE(
            num_heads=moe.num_heads,
            d_head=mid // moe.num_heads,
            d_expert=moe.expert_intermediate_size,
            num_experts=moe.num_experts,
            top_k=moe.top_k,
            route_scale=moe.route_scale,
            rank=rank,
            world_size=world_size,
            scratch=scratch,
            swiglu_fn=swiglu_fn,
        )
        self.swiglu_fn = swiglu_fn
        shared, specific = moe.shared_expert_intermediate_size, moe.modality_specific_expert_intermediate_size
        self.shared_gate_up_proj = GroupedLinear(hidden, 2 * shared)
        self.shared_down_proj = GroupedLinear(shared, hidden)
        self.modality_gate_up_proj = GroupedLinear(hidden, 2 * specific, NUM_MODALITY)
        self.modality_down_proj = GroupedLinear(specific, hidden, NUM_MODALITY)

    def forward(
        self,
        x: torch.Tensor,
        ctx: ForwardContext,
        parallel_group,
        chunk_size: int = 16384,
        on_local_start=None,
        on_local_end=None,
        rdma_pool: Optional[ThreadPoolExecutor] = None,
        prefetch_fn=None,
        use_w4a4: Optional[bool] = None,
    ) -> torch.Tensor:
        T = x.shape[0]
        # 1. Chunked Triton pre_norm (13.8x faster) + split_linear -> [T, mid]
        xn = torch.empty_like(x)
        split_out = torch.empty((T, self.split_linear.out_features), dtype=x.dtype, device=x.device)
        for start in range(0, T, chunk_size):
            end = min(start + chunk_size, T)
            cs = slice_modality_sizes(ctx.sizes, start, end)
            xc = triton_rmsnorm(self.pre_norm, x[start:end], cs)
            xn[start:end] = xc
            split_out[start:end] = self.split_linear(xc)

        # 2. Lossless 2-way Head-Split MoE Pipeline:
        #    Stage send buffers on main stream BEFORE launching pure NIC-only RDMA on background thread,
        #    so there is ZERO GPU SM contention while hiding half of moe_a2a + 100% of next dense_ag!
        moe = self.moe_mlp
        ws = parallel_group.world_size
        lH = moe.local_heads
        half_h = lH // 2
        peer_bytes_half = T * half_h * moe.d_head * split_out.element_size()
        use_pipe = (
            rdma_pool is not None
            and half_h > 0
            and lH == 2 * half_h
            and parallel_group.can_fit_a2a_single(peer_bytes_half)
            and os.environ.get("MAGI2_MOE_PIPELINE", "1") == "1"
        )

        if use_pipe:
            s4 = split_out.view(T, ws, lH, moe.d_head)

            # (a) Chunk A a2a_in (direct 1-pass copy into RDMA send buffer — zero send_A temp!)
            pb, st = parallel_group.stage_a2a_send_4way_t_ws(s4[:, :, :half_h, :])
            torch.cuda.current_stream(x.device).synchronize()
            parallel_group.run_a2a_rdma_only(pb, st)
            heads_A = parallel_group.read_a2a_recv_as((ws * T, half_h, moe.d_head), x.dtype, pb, st)

            # (b) Stage Chunk B directly from s4 on main stream, then run B's NIC-only a2a_in behind A's moe_local!
            parallel_group.stage_a2a_send_4way_t_ws(s4[:, :, half_h:, :])
            del split_out, s4
            torch.cuda.current_stream(x.device).synchronize()
            fut_b_in = rdma_pool.submit(parallel_group.run_a2a_rdma_only, pb, st)
            try:
                moe_h_A = moe.forward_local_heads(heads_A, head_offset=0, use_w4a4=use_w4a4)
            finally:
                fut_b_in.result()
            del heads_A
            heads_B = parallel_group.read_a2a_recv_as((ws * T, half_h, moe.d_head), x.dtype, pb, st)

            # (c) Stage Chunk A output on main stream, then run A's NIC-only a2a_out (+ next dense_ag!) behind B's moe_local!
            parallel_group.stage_a2a_send_4way(moe_h_A.view(ws, T, half_h, moe.d_head))
            del moe_h_A
            torch.cuda.current_stream(x.device).synchronize()

            def _a_out_and_prefetch():
                parallel_group.run_a2a_rdma_only(pb, st)
                if prefetch_fn is not None:
                    prefetch_fn()

            fut_a_out = rdma_pool.submit(_a_out_and_prefetch)
            try:
                moe_h_B = moe.forward_local_heads(heads_B, head_offset=half_h, use_w4a4=use_w4a4)
            finally:
                fut_a_out.result()
            del heads_B
            moe_out_4 = torch.empty((T, ws, lH, moe.d_head), dtype=x.dtype, device=x.device)
            parallel_group.read_a2a_recv_into_t_ws(moe_out_4[:, :, :half_h, :], pb, st)

            # (d) Chunk B a2a_out (sync, direct 1-pass copy into moe_out_4 — zero out_B temp!)
            parallel_group.stage_a2a_send_4way(moe_h_B.view(ws, T, half_h, moe.d_head))
            del moe_h_B
            torch.cuda.current_stream(x.device).synchronize()
            parallel_group.run_a2a_rdma_only(pb, st)
            parallel_group.read_a2a_recv_into_t_ws(moe_out_4[:, :, half_h:, :], pb, st)

            moe_out = moe_out_4.reshape(T, -1)
            del moe_out_4
        else:
            moe_out = moe(
                split_out, parallel_group, on_local_start=on_local_start, on_local_end=on_local_end, use_w4a4=use_w4a4
            )
            del split_out

        # 3. Chunked merge_linear + shared + modality (exact BF16 order: routed + (shared + specific))
        out = torch.empty_like(x)
        for start in range(0, T, chunk_size):
            end = min(start + chunk_size, T)
            cs = slice_modality_sizes(ctx.sizes, start, end)
            xc = xn[start:end]
            routed = self.merge_linear(moe_out[start:end])

            sg, su = self.shared_gate_up_proj(xc).chunk(2, dim=-1)
            shared = self.shared_down_proj(self.swiglu_fn(sg, su))

            mg, mu = self.modality_gate_up_proj(xc, cs).chunk(2, dim=-1)
            specific = self.modality_down_proj(self.swiglu_fn(mg, mu), cs)

            out[start:end] = routed + (shared + specific)

        return out


class SparkTransformerLayer(nn.Module):
    def __init__(
        self,
        config: ModelConfig,
        layer_idx: int,
        rank: int,
        world_size: int,
        scratch: SharedNVFP4Scratch,
        swiglu_fn=swiglu7_pair,
    ) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.is_moe = layer_idx in config.moe_config.moe_layers
        self.swiglu_fn = swiglu_fn
        num_modality = NUM_MODALITY if layer_idx in config.mm_layers else 1
        self.n = config.mhc_config.num_stream
        c = config.hidden_size

        self.attention = SparkAttention(config, num_modality, layer_idx)
        if self.is_moe:
            self.mlp = SparkMoELayer(config, rank, world_size, scratch, swiglu_fn=swiglu_fn)
        else:
            self.mlp = MLP(c, config.intermediate_size, num_modality)
        self.mhc_attn = HyperConnection(self.n, c, num_modality)
        self.mhc_mlp = HyperConnection(self.n, c, num_modality)

    def forward(
        self,
        x: torch.Tensor,
        rope: torch.Tensor,
        ctx: ForwardContext,
        identity_perm: bool,
        parallel_group,
        attn_cfg: AttnRuntimeConfig,
        video_tokens: Optional[int],
        audio_end_token: Optional[int],
        lse_stats: Optional[dict],
        on_moe_local_start=None,
        on_moe_local_end=None,
        rdma_pool: Optional[ThreadPoolExecutor] = None,
        prefetch_fn=None,
        step_idx: int = 0,
        use_w4a4: Optional[bool] = None,
    ) -> torch.Tensor:
        s = x.view(x.shape[0], self.n, -1)

        h_post, h_res, inp = chunked_mhc_pre(self.mhc_attn, s, ctx.sizes)
        attn_out = self.attention(
            inp,
            rope,
            ctx,
            identity_perm,
            parallel_group,
            attn_cfg,
            video_tokens,
            audio_end_token,
            lse_stats,
            step_idx=step_idx,
        )
        del inp
        chunked_mhc_post_inplace(s, attn_out, h_post, h_res)
        del attn_out, h_post, h_res

        h_post, h_res, inp = chunked_mhc_pre(self.mhc_mlp, s, ctx.sizes)
        if self.is_moe:
            mlp_out = self.mlp(
                inp,
                ctx,
                parallel_group,
                on_local_start=on_moe_local_start,
                on_local_end=on_moe_local_end,
                rdma_pool=rdma_pool,
                prefetch_fn=prefetch_fn,
                use_w4a4=use_w4a4,
            )
        else:
            if on_moe_local_start is not None:
                on_moe_local_start()
            try:
                mlp_out = _chunked_mlp_forward(self.mlp, inp, ctx.sizes, swiglu_fn=self.swiglu_fn)
            finally:
                if on_moe_local_end is not None:
                    on_moe_local_end()
        del inp
        chunked_mhc_post_inplace(s, mlp_out, h_post, h_res)
        del mlp_out, h_post, h_res

        return s.reshape(x.shape[0], -1)


def _is_sharded_dense_key(rel_key: str, tensor: torch.Tensor) -> bool:
    """Only shard BF16 Dense/Attention 2D weights (~33.75 GiB total). Keep tiny F32 norms/routers replicated."""
    if tensor.dtype != torch.bfloat16:
        return False
    if "moe_mlp.W_" in rel_key:
        return False
    return True


class SparkMagi2Transformer(nn.Module):
    """Full 40-layer MAGI-2 Transformer engineered for 4x DGX Spark UMA."""

    def __init__(
        self,
        config: ModelConfig,
        ckpt_dir: Path,
        parallel_group,
        device: torch.device,
        attn_cfg: Optional[AttnRuntimeConfig] = None,
        compile_swiglu: bool = False,
    ) -> None:
        super().__init__()
        self.config = config
        self.parallel_group = parallel_group
        self.device = device
        self.attn_cfg = attn_cfg or AttnRuntimeConfig.from_env()
        self.moe_w4a4 = os.environ.get("MAGI2_MOE_W4A4", "1") == "1"
        self.moe_w4a4_warmup_steps = int(os.environ.get("MAGI2_MOE_W4A4_WARMUP_STEPS", "2"))
        raw_skip = os.environ.get("MAGI2_MOE_W4A4_SKIP_LAYERS", "").strip()
        self.moe_w4a4_skip_layers = frozenset(int(x) for x in raw_skip.split(",") if x.strip()) if raw_skip else frozenset()
        self.lse_stats: dict = {}

        swiglu_fn = triton_swiglu7_pair if compile_swiglu else swiglu7_pair
        moe_cfg = config.moe_config
        mid = moe_cfg.split_merge_intermediate_size or config.hidden_size
        self.scratch = SharedNVFP4Scratch(mid // moe_cfg.num_heads, moe_cfg.expert_intermediate_size, device)

        # Build skeleton on meta device first (never allocate full BF16 weights!)
        with torch.device("meta"):
            self.pre_adapter = PreAdapter(config)
            self.post_adapter = PostAdapter(config)
            layers = [
                SparkTransformerLayer(
                    config, i, parallel_group.rank, parallel_group.world_size, self.scratch, swiglu_fn
                )
                for i in range(config.num_layers)
            ]
            self.layers = nn.ModuleList(layers)

        self.layer_shards: list[LayerWeightShard] = []
        self._load_checkpoint(ckpt_dir)

        # Allocate primary shared work buffer (mm_layer ~2.49 GB) + optional secondary buffer (~760 MiB)
        # for overlapping next MoE layer's dense_ag behind current layer's moe_local GPU compute.
        max_layer_bytes = max(s.total_padded_bytes for s in self.layer_shards)
        self.dense_work_buf = torch.empty(max_layer_bytes, dtype=torch.uint8, device=device)
        self.async_dense_ag = (
            os.environ.get("MAGI2_ASYNC_DENSE_AG", "1") == "1"
            and device.type == "cuda"
            and getattr(parallel_group, "supports_async_ag", True)
        )
        if self.async_dense_ag:
            max_moe_bytes = max(
                (self.layer_shards[i].total_padded_bytes for i, ly in enumerate(self.layers) if ly.is_moe),
                default=max_layer_bytes,
            )
            self.dense_work_bufs = [self.dense_work_buf, torch.empty(max_moe_bytes, dtype=torch.uint8, device=device)]
            self._prefetch_stream = torch.cuda.Stream(device=device)
            self._prefetch_event = torch.cuda.Event()
            self._prefetch_pool = ThreadPoolExecutor(max_workers=1)
        else:
            self.dense_work_bufs = [self.dense_work_buf]
            self._prefetch_stream = None
            self._prefetch_event = None
            self._prefetch_pool = None

    def _load_checkpoint(self, ckpt_dir: Path) -> None:
        rank = self.parallel_group.rank
        ws = self.parallel_group.world_size
        dev = self.device
        dev_str = f"cuda:{dev.index if dev.index is not None else 0}" if dev.type == "cuda" else str(dev)

        self.pre_adapter.to_empty(device=dev)
        self.post_adapter.to_empty(device=dev)
        self.pre_adapter.rope.reset_buffers()

        prepacked_dense = ckpt_dir / f"dense_non_moe_rank{rank}.safetensors"
        rba_non_moe = ckpt_dir / "model-00001-of-00037.safetensors"

        routers: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

        if prepacked_dense.is_file():
            # Fast per-rank local NVMe layout (~9.2 GiB packed dense+F32+adapters)
            with safe_open(str(prepacked_dense), framework="pt", device=dev_str) as f:
                meta = f.metadata() or {}
                if meta.get("rank") != str(rank) or meta.get("world_size") != str(ws):
                    raise RuntimeError(
                        f"Metadata mismatch in {prepacked_dense.name}: "
                        f"got rank={meta.get('rank')}, world_size={meta.get('world_size')}; expected {rank}/{ws}"
                    )
                shard_metas = json.loads(meta["layer_shards_json"])
                all_keys = list(f.keys())

                pre_sd = {k[len("pre_adapter.") :]: f.get_tensor(k) for k in all_keys if k.startswith("pre_adapter.")}
                post_sd = {k[len("post_adapter.") :]: f.get_tensor(k) for k in all_keys if k.startswith("post_adapter.")}
                missing, unexpected = self.pre_adapter.load_state_dict(pre_sd, strict=False)
                if missing or unexpected:
                    raise RuntimeError(f"pre_adapter key mismatch: missing={missing}, unexpected={unexpected}")
                self.post_adapter.load_state_dict(post_sd, strict=True)
                del pre_sd, post_sd

                by_layer: dict[int, list[str]] = {L: [] for L in range(self.config.num_layers)}
                for k in all_keys:
                    if k.startswith("block.layers."):
                        L = int(k.split(".")[2])
                        by_layer[L].append(k)

                for L in range(self.config.num_layers):
                    layer = self.layers[L]
                    prefix = f"block.layers.{L}."
                    rw = rb = None
                    for full_k in by_layer[L]:
                        rel_k = full_k[len(prefix) :]
                        t = f.get_tensor(full_k)
                        if rel_k == "mlp.moe_mlp.router.weight":
                            rw = t
                        elif rel_k == "mlp.moe_mlp.router.expert_bias":
                            rb = t
                        else:
                            parts = rel_k.split(".")
                            obj = layer
                            for p in parts[:-1]:
                                obj = getattr(obj, p)
                            attr = parts[-1]
                            cur = getattr(obj, attr)
                            if isinstance(cur, nn.Parameter):
                                setattr(obj, attr, nn.Parameter(t, requires_grad=False))
                            else:
                                obj.register_buffer(attr, t)
                    if layer.is_moe:
                        assert rw is not None and rb is not None, f"Missing router in layer {L}"
                        routers[L] = (rw, rb)
                    packed_u8 = f.get_tensor(f"packed_shard.layer_{L:02d}")
                    self.layer_shards.append(LayerWeightShard.from_prepacked(packed_u8, shard_metas[str(L)], world_size=ws))
        elif rba_non_moe.is_file():
            # Direct load from unsplit DAGroup-PKU/RBA-MAGI-2-NVFP4 (37 shards)
            with safe_open(str(rba_non_moe), framework="pt", device=dev_str) as f:
                all_keys = list(f.keys())
                pre_sd = {k[len("pre_adapter.") :]: f.get_tensor(k) for k in all_keys if k.startswith("pre_adapter.")}
                post_sd = {k[len("post_adapter.") :]: f.get_tensor(k) for k in all_keys if k.startswith("post_adapter.")}
                missing, unexpected = self.pre_adapter.load_state_dict(pre_sd, strict=False)
                if missing or unexpected:
                    raise RuntimeError(f"pre_adapter key mismatch: missing={missing}, unexpected={unexpected}")
                self.post_adapter.load_state_dict(post_sd, strict=True)
                del pre_sd, post_sd

                by_layer: dict[int, list[str]] = {L: [] for L in range(self.config.num_layers)}
                for k in all_keys:
                    if k.startswith("block.layers."):
                        L = int(k.split(".")[2])
                        by_layer[L].append(k)

                for L in range(self.config.num_layers):
                    layer = self.layers[L]
                    prefix = f"block.layers.{L}."
                    sharded_dict: dict[str, torch.Tensor] = {}
                    rw = rb = None
                    for full_k in by_layer[L]:
                        rel_k = full_k[len(prefix) :]
                        t = f.get_tensor(full_k)
                        if rel_k == "mlp.moe_mlp.router.weight":
                            rw = t
                        elif rel_k == "mlp.moe_mlp.router.expert_bias":
                            rb = t
                        elif _is_sharded_dense_key(rel_k, t):
                            sharded_dict[rel_k] = t
                        else:
                            parts = rel_k.split(".")
                            obj = layer
                            for p in parts[:-1]:
                                obj = getattr(obj, p)
                            attr = parts[-1]
                            cur = getattr(obj, attr)
                            if isinstance(cur, nn.Parameter):
                                setattr(obj, attr, nn.Parameter(t, requires_grad=False))
                            else:
                                obj.register_buffer(attr, t)
                    shard = LayerWeightShard.pack_from_state_dict(L, sharded_dict, rank=rank, world_size=ws, device=dev)
                    self.layer_shards.append(shard)
                    del sharded_dict
                    if layer.is_moe:
                        assert rw is not None and rb is not None, f"Missing router in layer {L}"
                        routers[L] = (rw, rb)
        else:
            raise FileNotFoundError(
                f"Expected either {prepacked_dense.name} or {rba_non_moe.name} in {ckpt_dir}"
            )

        # Load rank-local NVFP4 MoE weights (60.75 GiB/rank across 36 layers)
        for L in range(self.config.num_layers):
            layer = self.layers[L]
            if not layer.is_moe:
                continue
            moe = layer.mlp.moe_mlp
            lH, E = moe.local_heads, moe.num_experts
            h0 = moe.head_start
            rw, rb = routers.pop(L)
            if rw.shape[0] == lH * E:
                rw_loc = rw.view(lH, E, moe.d_head).contiguous()
                rb_loc = rb.view(lH, E).contiguous()
            else:
                rw_loc = rw[h0 * E : (h0 + lH) * E].view(lH, E, moe.d_head).contiguous()
                rb_loc = rb[h0 * E : (h0 + lH) * E].view(lH, E).contiguous()
            del rw, rb

            local_moe = ckpt_dir / f"nvfp4_layer_{L:02d}_rank{rank}.safetensors"
            rba_moe = ckpt_dir / f"model-{L:05d}-of-00037.safetensors"
            if local_moe.is_file():
                with safe_open(str(local_moe), framework="pt", device=dev_str) as f:
                    meta = f.metadata() or {}
                    expected_meta = {
                        "layer": str(L),
                        "rank": str(rank),
                        "world_size": str(ws),
                        "format": "rba_sm120_nvfp4_v1",
                    }
                    mismatches = {k: (meta.get(k), v) for k, v in expected_meta.items() if meta.get(k) != v}
                    if mismatches:
                        raise RuntimeError(f"Metadata mismatch in {local_moe.name}: {mismatches}")
                    moe.load_nvfp4_weights(
                        router_weight_local=rw_loc,
                        router_bias_local=rb_loc,
                        gu_qweight=f.get_tensor("W_gate_up.qweight"),
                        gu_scales=f.get_tensor("W_gate_up.scales_swizzled"),
                        dn_qweight=f.get_tensor("W_down.qweight"),
                        dn_scales=f.get_tensor("W_down.scales_swizzled"),
                    )
            elif rba_moe.is_file():
                p0, p1 = 2 * rank, 2 * rank + 1
                pfx = f"block.layers.{L}.mlp.moe_mlp."
                with safe_open(str(rba_moe), framework="pt", device=dev_str) as f:
                    gu_q = torch.cat(
                        [f.get_tensor(f"{pfx}W_gate_up.part_{p0}.qweight"), f.get_tensor(f"{pfx}W_gate_up.part_{p1}.qweight")],
                        dim=0,
                    )
                    gu_s = torch.cat(
                        [f.get_tensor(f"{pfx}W_gate_up.part_{p0}.scales_swizzled"), f.get_tensor(f"{pfx}W_gate_up.part_{p1}.scales_swizzled")],
                        dim=0,
                    )
                    dn_q = torch.cat(
                        [f.get_tensor(f"{pfx}W_down.part_{p0}.qweight"), f.get_tensor(f"{pfx}W_down.part_{p1}.qweight")],
                        dim=0,
                    )
                    dn_s = torch.cat(
                        [f.get_tensor(f"{pfx}W_down.part_{p0}.scales_swizzled"), f.get_tensor(f"{pfx}W_down.part_{p1}.scales_swizzled")],
                        dim=0,
                    )
                moe.load_nvfp4_weights(
                    router_weight_local=rw_loc,
                    router_bias_local=rb_loc,
                    gu_qweight=gu_q,
                    gu_scales=gu_s,
                    dn_qweight=dn_q,
                    dn_scales=dn_s,
                )
            else:
                raise FileNotFoundError(
                    f"Missing NVFP4 MoE shard for layer {L}: expected {local_moe.name} or {rba_moe.name} in {ckpt_dir}"
                )

        # Verify no uninitialized meta tensors remain on non-sharded parameters/buffers
        for L, layer in enumerate(self.layers):
            sharded_names = {m.name for m in self.layer_shards[L].metas}
            for pname, p in list(layer.named_parameters()) + list(layer.named_buffers()):
                if pname in sharded_names:
                    continue
                if p.is_meta:
                    raise RuntimeError(f"Layer {L} parameter/buffer {pname!r} remained on meta device after load")
        torch.cuda.empty_cache()

    @torch.no_grad()
    def forward(
        self,
        x: torch.Tensor,
        text: torch.Tensor,
        coords: torch.Tensor,
        modality: torch.Tensor,
        time_features: torch.Tensor,
        valid: int,
        video_tokens: Optional[int] = None,
        audio_end_token: Optional[int] = None,
        step_idx: int = 0,
    ) -> torch.Tensor:
        start, end = self.parallel_group.row_range(x.shape[0])
        is_text = modality == TEXT
        text = text[int(is_text[:start].sum()) : int(is_text[:end].sum())]
        x_loc, coords_loc, mod_loc, tf_loc = (t[start:end] for t in (x, coords, modality, time_features))

        rope = self.pre_adapter.rope(coords_loc)
        hidden = chunked_pre_adapter(self.pre_adapter, x_loc, text, mod_loc, VIDEO, AUDIO, TEXT)
        hidden[:, : tf_loc.shape[-1]] = tf_loc.to(hidden.dtype)

        ctx = ForwardContext(mod_loc, valid)
        id_perm = is_identity_perm(ctx.perm)
        if not id_perm:
            hidden = hidden[ctx.perm]
            rope_mod = rope[ctx.perm]
        else:
            rope_mod = rope
        del rope

        profile = os.environ.get("MAGI2_PROFILE", "0") == "1"
        prof = {
            "dense_ag": 0.0,
            "mhc_pre1": 0.0,
            "attn_qkv": 0.0,
            "attn_a2a_in": 0.0,
            "attn_core": 0.0,
            "attn_a2a_out": 0.0,
            "attn_proj": 0.0,
            "mhc_post1": 0.0,
            "mhc_pre2": 0.0,
            "moe_split": 0.0,
            "moe_a2a_in": 0.0,
            "moe_local": 0.0,
            "moe_a2a_out": 0.0,
            "moe_pipelined": 0.0,
            "moe_merge_sh": 0.0,
            "mm_mlp": 0.0,
            "mhc_post2": 0.0,
        } if profile else None

        prefetched_layer: Optional[int] = None
        prefetched_views: Optional[dict[str, torch.Tensor]] = None
        cur_buf_idx = 0

        for L, layer in enumerate(self.layers):
            if profile:
                import time as _time
                torch.cuda.synchronize()
                t0 = _time.perf_counter()
            if prefetched_layer == L and prefetched_views is not None:
                torch.cuda.current_stream(self.device).wait_event(self._prefetch_event)
                views = prefetched_views
                prefetched_layer = None
                prefetched_views = None
            else:
                cur_buf_idx = 0
                views = self.layer_shards[L].materialize_into(self.parallel_group, self.dense_work_bufs[0])
            bind_layer_weights(layer, views)
            if profile:
                torch.cuda.synchronize()
                prof["dense_ag"] += _time.perf_counter() - t0

            # Overlap next layer's dense_ag behind this layer's MLP/MoE compute whenever it fits in the alternate buffer
            # (covers L1 -> L2, L2..36 -> L3..37, AND L37 -> L38 mm_layer 2.49 GB with zero extra VRAM!)
            on_start = None
            on_end = None
            prefetch_fn = None
            if (
                self.async_dense_ag
                and (L + 1) < len(self.layers)
                and self.layer_shards[L + 1].total_padded_bytes <= self.dense_work_bufs[1 - cur_buf_idx].numel()
            ):
                nxt_L = L + 1
                nxt_buf_idx = 1 - cur_buf_idx
                fut_holder: list = [None]

                def _do_prefetch_sync(nL=nxt_L, nb=nxt_buf_idx):
                    nonlocal prefetched_layer, prefetched_views, cur_buf_idx
                    prefetched_views = self.layer_shards[nL].materialize_into(
                        self.parallel_group,
                        self.dense_work_bufs[nb],
                        self._prefetch_stream,
                    )
                    self._prefetch_event.record(self._prefetch_stream)
                    prefetched_layer = nL
                    cur_buf_idx = nb

                def _start_prefetch(nL=nxt_L, nb=nxt_buf_idx, fh=fut_holder):
                    fh[0] = self._prefetch_pool.submit(
                        self.layer_shards[nL].materialize_into,
                        self.parallel_group,
                        self.dense_work_bufs[nb],
                        self._prefetch_stream,
                    )

                def _wait_prefetch(nL=nxt_L, nb=nxt_buf_idx, fh=fut_holder):
                    nonlocal prefetched_layer, prefetched_views, cur_buf_idx
                    if fh[0] is not None:
                        prefetched_views = fh[0].result()
                        self._prefetch_event.record(self._prefetch_stream)
                        prefetched_layer = nL
                        cur_buf_idx = nb
                        fh[0] = None

                on_start = _start_prefetch
                on_end = _wait_prefetch
                prefetch_fn = _do_prefetch_sync

            if profile:
                hidden = self._forward_layer_profiled(
                    layer,
                    hidden,
                    rope_mod,
                    ctx,
                    id_perm,
                    video_tokens,
                    audio_end_token,
                    prof,
                    on_moe_local_start=on_start,
                    on_moe_local_end=on_end,
                    rdma_pool=self._prefetch_pool,
                    prefetch_fn=prefetch_fn,
                    step_idx=step_idx,
                    use_w4a4=(
                        self.moe_w4a4
                        and step_idx >= self.moe_w4a4_warmup_steps
                        and L not in self.moe_w4a4_skip_layers
                    ),
                )
            else:
                hidden = layer(
                    hidden,
                    rope_mod,
                    ctx,
                    id_perm,
                    self.parallel_group,
                    self.attn_cfg,
                    video_tokens,
                    audio_end_token,
                    self.lse_stats,
                    on_moe_local_start=on_start,
                    on_moe_local_end=on_end,
                    rdma_pool=self._prefetch_pool,
                    prefetch_fn=prefetch_fn,
                    step_idx=step_idx,
                    use_w4a4=(
                        self.moe_w4a4
                        and step_idx >= self.moe_w4a4_warmup_steps
                        and L not in self.moe_w4a4_skip_layers
                    ),
                )

        if profile and self.parallel_group.rank == 0:
            tot = sum(prof.values())
            parts = " | ".join(f"{k}={v:.2f}s" for k, v in sorted(prof.items(), key=lambda kv: -kv[1]) if v > 0.005)
            print(f"[PROFILE 40L sum={tot:.2f}s] {parts}", flush=True)

        if not id_perm:
            hidden = hidden[ctx.inv_perm]
        out_loc = chunked_post_adapter(self.post_adapter, hidden, mod_loc, VIDEO, AUDIO)
        return self.parallel_group.gather_rows(out_loc)

    def _forward_layer_profiled(
        self,
        layer,
        x,
        rope_mod,
        ctx,
        id_perm,
        video_tokens,
        audio_end_token,
        prof,
        on_moe_local_start=None,
        on_moe_local_end=None,
        rdma_pool: Optional[ThreadPoolExecutor] = None,
        prefetch_fn=None,
        step_idx: int = 0,
        use_w4a4: Optional[bool] = None,
    ) -> torch.Tensor:
        import time as _time

        def _tick():
            torch.cuda.synchronize()
            return _time.perf_counter()

        s = x.view(x.shape[0], layer.n, -1)
        t0 = _tick()
        h_post, h_res, inp = chunked_mhc_pre(layer.mhc_attn, s, ctx.sizes)
        prof["mhc_pre1"] += _tick() - t0

        # Attention breakdown (matches optimized fused QKV + prepacked A2A path)
        attn = layer.attention
        rows, H, G, D = inp.shape[0], attn.num_heads_q, attn.num_heads_kv, attn.head_dim
        ws = self.parallel_group.world_size
        h_loc, g_loc = H // ws, G // ws
        use_fused_qkv = inp.is_cuda and D == 128 and rope_mod.shape[-1] <= 128
        t0 = _tick()
        g_out = torch.empty((rows, H), dtype=torch.float32, device=inp.device)
        if use_fused_qkv:
            pack_shape = (ws, rows, h_loc + 2 * g_loc, D)
            direct_stage = self.parallel_group.get_a2a_send_view_4way(pack_shape, torch.bfloat16)
            if direct_stage is not None:
                qkv_pack_4, pb_qkv, st_qkv = direct_stage
            else:
                qkv_pack_4 = torch.empty(pack_shape, dtype=torch.bfloat16, device=inp.device)
            for st in range(0, rows, 16384):
                en = min(st + 16384, rows)
                cs = slice_modality_sizes(ctx.sizes, st, en)
                xn = triton_rmsnorm(attn.pre_norm, inp[st:en], cs)
                g_out[st:en] = attn.linear_g(xn.float(), cs)
                qkv = attn.linear_qkv(xn, cs)
                del xn
                triton_fused_qkv_norm_rope_pack(
                    qkv,
                    attn.q_norm,
                    attn.k_norm,
                    rope_mod[st:en],
                    ctx.perm[st:en],
                    id_perm,
                    cs,
                    H,
                    G,
                    D,
                    ws,
                    out=qkv_pack_4,
                    row_offset=st,
                    T_total=rows,
                )
                del qkv
            prof["attn_qkv"] += _tick() - t0

            t0 = _tick()
            if direct_stage is not None:
                q_h, k_h, v_h = self.parallel_group.a2a_in_split_qkv_direct(
                    pb_qkv, st_qkv, rows, h_loc, g_loc, D, torch.bfloat16
                )
            else:
                qkv_h = self.parallel_group.a2a_prepacked_4way(qkv_pack_4)
                del qkv_pack_4
                q_h = qkv_h[:, :h_loc].contiguous()
                k_h = qkv_h[:, h_loc : h_loc + g_loc].contiguous()
                v_h = qkv_h[:, h_loc + g_loc :].contiguous()
                del qkv_h
        else:
            qkv_pack = torch.empty((rows, ws, h_loc + 2 * g_loc, D), dtype=torch.bfloat16, device=inp.device)
            for st in range(0, rows, 16384):
                en = min(st + 16384, rows)
                cs = slice_modality_sizes(ctx.sizes, st, en)
                rc = rope_mod[st:en]
                xn = triton_rmsnorm(attn.pre_norm, inp[st:en], cs)
                g_out[st:en] = attn.linear_g(xn.float(), cs)
                qkv = attn.linear_qkv(xn, cs)
                qc, kc, vc = qkv.split([attn.q_size, attn.kv_size, attn.kv_size], dim=1)
                q_bf = apply_rope(attn.q_norm(qc.reshape(-1, H, D), cs), rc)
                k_bf = apply_rope(attn.k_norm(kc.reshape(-1, G, D), cs), rc)
                v_bf = vc.reshape(-1, G, D)
                qkv_pack[st:en, :, :h_loc] = q_bf.view(-1, ws, h_loc, D)
                qkv_pack[st:en, :, h_loc : h_loc + g_loc] = k_bf.view(-1, ws, g_loc, D)
                qkv_pack[st:en, :, h_loc + g_loc :] = v_bf.view(-1, ws, g_loc, D)
            if not id_perm:
                qkv_pack = qkv_pack[ctx.inv_perm]
            prof["attn_qkv"] += _tick() - t0

            t0 = _tick()
            qkv_h = self.parallel_group.seq_to_head(qkv_pack.view(rows, ws * (h_loc + 2 * g_loc), D))
            del qkv_pack
            q_h = qkv_h[:, :h_loc].contiguous()
            k_h = qkv_h[:, h_loc : h_loc + g_loc].contiguous()
            v_h = qkv_h[:, h_loc + g_loc :].contiguous()
            del qkv_h
        prof["attn_a2a_in"] += _tick() - t0

        t0 = _tick()
        sinks_local = attn.sinks.chunk(self.parallel_group.world_size, dim=-1)[self.parallel_group.rank]
        attn_h = dispatch_attention(
            q_h, k_h, v_h, sinks_local, ctx.valid,
            layer_idx=attn.layer_idx, cfg=self.attn_cfg,
            video_tokens=video_tokens, audio_end_token=audio_end_token, lse_stats=self.lse_stats,
            step_idx=step_idx,
        )
        del q_h, k_h, v_h
        prof["attn_core"] += _tick() - t0

        t0 = _tick()
        out_seq = self.parallel_group.head_to_seq(attn_h)
        del attn_h
        if not id_perm:
            out_seq = out_seq[ctx.perm]
        prof["attn_a2a_out"] += _tick() - t0

        t0 = _tick()
        attn_out = torch.empty((rows, inp.shape[1]), dtype=inp.dtype, device=inp.device)
        for st in range(0, rows, 16384):
            en = min(st + 16384, rows)
            cs = slice_modality_sizes(ctx.sizes, st, en)
            gated = triton_attn_gate(out_seq[st:en], g_out[st:en])
            attn_out[st:en] = attn.linear_proj(gated, cs)
        del inp, g_out, out_seq
        prof["attn_proj"] += _tick() - t0

        t0 = _tick()
        chunked_mhc_post_inplace(s, attn_out, h_post, h_res)
        del attn_out, h_post, h_res
        prof["mhc_post1"] += _tick() - t0

        t0 = _tick()
        h_post, h_res, inp = chunked_mhc_pre(layer.mhc_mlp, s, ctx.sizes)
        prof["mhc_pre2"] += _tick() - t0

        if layer.is_moe:
            mlp = layer.mlp
            T = inp.shape[0]
            t0 = _tick()
            xn = torch.empty_like(inp)
            split_out = torch.empty((T, mlp.split_linear.out_features), dtype=inp.dtype, device=inp.device)
            for st in range(0, T, 16384):
                en = min(st + 16384, T)
                cs = slice_modality_sizes(ctx.sizes, st, en)
                xc = triton_rmsnorm(mlp.pre_norm, inp[st:en], cs)
                xn[st:en] = xc
                split_out[st:en] = mlp.split_linear(xc)
            prof["moe_split"] += _tick() - t0

            moe = mlp.moe_mlp
            lH = moe.local_heads
            half_h = lH // 2
            peer_bytes_half = T * half_h * moe.d_head * split_out.element_size()
            use_pipe = (
                rdma_pool is not None
                and half_h > 0
                and lH == 2 * half_h
                and self.parallel_group.can_fit_a2a_single(peer_bytes_half)
                and os.environ.get("MAGI2_MOE_PIPELINE", "1") == "1"
            )
            if use_pipe:
                t0 = _tick()
                s4 = split_out.view(T, ws, lH, moe.d_head)

                pb, st = self.parallel_group.stage_a2a_send_4way_t_ws(s4[:, :, :half_h, :])
                torch.cuda.current_stream(inp.device).synchronize()
                self.parallel_group.run_a2a_rdma_only(pb, st)
                heads_A = self.parallel_group.read_a2a_recv_as((ws * T, half_h, moe.d_head), inp.dtype, pb, st)

                self.parallel_group.stage_a2a_send_4way_t_ws(s4[:, :, half_h:, :])
                del split_out, s4
                torch.cuda.current_stream(inp.device).synchronize()
                fut_b_in = rdma_pool.submit(self.parallel_group.run_a2a_rdma_only, pb, st)
                use_w4a4_L = (
                    self.moe_w4a4
                    and step_idx >= self.moe_w4a4_warmup_steps
                    and layer.layer_idx not in self.moe_w4a4_skip_layers
                )
                try:
                    moe_h_A = moe.forward_local_heads(heads_A, head_offset=0, use_w4a4=use_w4a4_L)
                finally:
                    fut_b_in.result()
                del heads_A
                heads_B = self.parallel_group.read_a2a_recv_as((ws * T, half_h, moe.d_head), inp.dtype, pb, st)

                self.parallel_group.stage_a2a_send_4way(moe_h_A.view(ws, T, half_h, moe.d_head))
                del moe_h_A
                torch.cuda.current_stream(inp.device).synchronize()

                def _a_out_and_prefetch():
                    self.parallel_group.run_a2a_rdma_only(pb, st)
                    if prefetch_fn is not None:
                        prefetch_fn()

                fut_a_out = rdma_pool.submit(_a_out_and_prefetch)
                try:
                    moe_h_B = moe.forward_local_heads(heads_B, head_offset=half_h, use_w4a4=use_w4a4_L)
                finally:
                    fut_a_out.result()
                del heads_B
                moe_out_4 = torch.empty((T, ws, lH, moe.d_head), dtype=inp.dtype, device=inp.device)
                self.parallel_group.read_a2a_recv_into_t_ws(moe_out_4[:, :, :half_h, :], pb, st)

                self.parallel_group.stage_a2a_send_4way(moe_h_B.view(ws, T, half_h, moe.d_head))
                del moe_h_B
                torch.cuda.current_stream(inp.device).synchronize()
                self.parallel_group.run_a2a_rdma_only(pb, st)
                self.parallel_group.read_a2a_recv_into_t_ws(moe_out_4[:, :, half_h:, :], pb, st)

                moe_out = moe_out_4.reshape(T, -1)
                del moe_out_4
                prof["moe_pipelined"] += _tick() - t0
            else:
                t0 = _tick()
                heads = self.parallel_group.seq_to_head(split_out.view(T, moe.num_heads, moe.d_head))
                del split_out
                prof["moe_a2a_in"] += _tick() - t0

                t0 = _tick()
                use_w4a4_L = (
                    self.moe_w4a4
                    and step_idx >= self.moe_w4a4_warmup_steps
                    and layer.layer_idx not in self.moe_w4a4_skip_layers
                )
                if on_moe_local_start is not None:
                    on_moe_local_start()
                try:
                    moe_h = moe.forward_local_heads(heads, use_w4a4=use_w4a4_L)
                finally:
                    if on_moe_local_end is not None:
                        on_moe_local_end()
                del heads
                prof["moe_local"] += _tick() - t0

                t0 = _tick()
                moe_out = self.parallel_group.head_to_seq(moe_h).reshape(T, -1)
                del moe_h
                prof["moe_a2a_out"] += _tick() - t0

            t0 = _tick()
            mlp_out = torch.empty_like(inp)
            for st in range(0, T, 16384):
                en = min(st + 16384, T)
                cs = slice_modality_sizes(ctx.sizes, st, en)
                xc = xn[st:en]
                routed = mlp.merge_linear(moe_out[st:en])
                sg, su = mlp.shared_gate_up_proj(xc).chunk(2, dim=-1)
                shared = mlp.shared_down_proj(mlp.swiglu_fn(sg, su))
                mg, mu = mlp.modality_gate_up_proj(xc, cs).chunk(2, dim=-1)
                specific = mlp.modality_down_proj(mlp.swiglu_fn(mg, mu), cs)
                mlp_out[st:en] = routed + (shared + specific)
            del xn, moe_out
            prof["moe_merge_sh"] += _tick() - t0
        else:
            t0 = _tick()
            if on_moe_local_start is not None:
                on_moe_local_start()
            try:
                mlp_out = _chunked_mlp_forward(layer.mlp, inp, ctx.sizes, swiglu_fn=layer.swiglu_fn)
            finally:
                if on_moe_local_end is not None:
                    on_moe_local_end()
            prof["mm_mlp"] += _tick() - t0
        del inp

        t0 = _tick()
        chunked_mhc_post_inplace(s, mlp_out, h_post, h_res)
        del mlp_out, h_post, h_res
        prof["mhc_post2"] += _tick() - t0
        return s.reshape(x.shape[0], -1)
