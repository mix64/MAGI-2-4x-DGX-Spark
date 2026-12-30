"""Tensor-Parallel (TP=4) Qwen3.5-27B Joint Text + Reference Encoder for MAGI-2 on 4x DGX Spark.

Portions adapted from SandAI-org/MAGI-2. Copyright © 2026 SANDAI PTE. LIMITED. All rights reserved. Modified.

Splits Qwen3.5-27B (~48.6 GiB BF16) cleanly across 4 ranks (~12.8 GiB/rank) so it can stay
memory-resident alongside the 4-node NVFP4 MAGI-2 DiT (~72.4 GiB/rank) within 128 GB UMA/node:
  - `embed_tokens` [248320, 5120] -> VocabParallel [62080, 5120] + all_reduce_sum (0.59 GiB/rank)
  - 48x `Qwen3_5GatedDeltaNet`    -> k_heads 16->4, v_heads 48->12, `out_proj` row-parallel + all_reduce_sum
  - 16x `Qwen3_5Attention`        -> q_heads 24->6, kv_heads 4->1, `o_proj` row-parallel + all_reduce_sum
  - 64x `Qwen3_5MLP`              -> intermediate_size 17408->4352, `down_proj` row-parallel + all_reduce_sum
  - `visual` (0.85 GiB)           -> replicated so official Ref2VA image/video forward runs unmodified

Supports loading directly from either:
  1) Pre-sharded per-rank local checkpoint (`qwen35_tp4_rank{r}.safetensors`, ~12.8 GiB -> ~3-4s NVMe load), OR
  2) Unsharded upstream `Qwen/Qwen3.5-27B` directory (`model.safetensors.index.json`, sliced on the fly).
"""

from __future__ import annotations

import copy
import io
import json
import os
import sys
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
from safetensors import safe_open

MAGI2_SRC = os.environ.get("MAGI2_SRC", "./third_party/MAGI-2")
if MAGI2_SRC not in sys.path:
    sys.path.insert(0, MAGI2_SRC)

from inference.model.text_encoder import FEATURE_DIM, FEATURE_LAYER, JointTextEncoder  # noqa: E402


class VocabParallelEmbedding(nn.Module):
    """Sharded embedding over vocab rows `[rank*chunk : (rank+1)*chunk]` with all_reduce_sum."""

    def __init__(self, weight: torch.Tensor, vocab_start: int, parallel_group) -> None:
        super().__init__()
        self.weight = nn.Parameter(weight, requires_grad=False)
        self.vocab_start = int(vocab_start)
        self.vocab_end = self.vocab_start + int(weight.shape[0])
        self.pg = parallel_group

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        mask = (input_ids >= self.vocab_start) & (input_ids < self.vocab_end)
        local_ids = torch.where(mask, input_ids - self.vocab_start, 0)
        out = nn.functional.embedding(local_ids, self.weight)
        out = out * mask.unsqueeze(-1).to(out.dtype)
        return self.pg.all_reduce_sum(out)


def slice_qwen35_param_for_rank(
    rel_key: str,
    tensor: torch.Tensor,
    rank: int,
    world_size: int,
    text_cfg,
) -> torch.Tensor:
    """Return rank `r`'s exact TP slice for a Qwen3_5Model parameter (`rel_key` without `model.` prefix)."""
    assert world_size == 4, f"TP4JointTextEncoder requires world_size=4, got {world_size}"

    # 1. Vocab-parallel embedding: [vocab, hidden] -> [vocab//4, hidden]
    if rel_key == "language_model.embed_tokens.weight":
        v = tensor.shape[0]
        assert v % world_size == 0
        chunk = v // world_size
        return tensor[rank * chunk : (rank + 1) * chunk].contiguous()

    # 2. Gated DeltaNet (linear_attn) layers
    if ".linear_attn." in rel_key:
        k_dim = text_cfg.linear_num_key_heads * text_cfg.linear_key_head_dim  # 2048
        v_dim = text_cfg.linear_num_value_heads * text_cfg.linear_value_head_dim  # 6144
        k_loc = k_dim // world_size  # 512
        v_loc = v_dim // world_size  # 1536
        if rel_key.endswith(".in_proj_qkv.weight") or rel_key.endswith(".conv1d.weight"):
            # Layout along dim 0: [Q (k_dim), K (k_dim), V (v_dim)]
            q_part = tensor[rank * k_loc : (rank + 1) * k_loc]
            k_part = tensor[k_dim + rank * k_loc : k_dim + (rank + 1) * k_loc]
            v_part = tensor[2 * k_dim + rank * v_loc : 2 * k_dim + (rank + 1) * v_loc]
            return torch.cat([q_part, k_part, v_part], dim=0).contiguous()
        if (
            rel_key.endswith(".in_proj_z.weight")
            or rel_key.endswith(".in_proj_b.weight")
            or rel_key.endswith(".in_proj_a.weight")
            or rel_key.endswith(".A_log")
            or rel_key.endswith(".dt_bias")
        ):
            n0 = tensor.shape[0]
            assert n0 % world_size == 0
            c0 = n0 // world_size
            return tensor[rank * c0 : (rank + 1) * c0].contiguous()
        if rel_key.endswith(".out_proj.weight"):
            # Row-parallel: [hidden, value_dim] -> [hidden, value_dim//4]
            n1 = tensor.shape[1]
            assert n1 % world_size == 0
            c1 = n1 // world_size
            return tensor[:, rank * c1 : (rank + 1) * c1].contiguous()
        # linear_attn.norm.weight ([128]) is per-head -> replicated
        return tensor.contiguous()

    # 3. Full Self-Attention layers
    if ".self_attn." in rel_key:
        if (
            rel_key.endswith(".q_proj.weight")
            or rel_key.endswith(".k_proj.weight")
            or rel_key.endswith(".v_proj.weight")
        ):
            n0 = tensor.shape[0]
            assert n0 % world_size == 0
            c0 = n0 // world_size
            return tensor[rank * c0 : (rank + 1) * c0].contiguous()
        if rel_key.endswith(".o_proj.weight"):
            n1 = tensor.shape[1]
            assert n1 % world_size == 0
            c1 = n1 // world_size
            return tensor[:, rank * c1 : (rank + 1) * c1].contiguous()
        # q_norm, k_norm ([256]) -> replicated
        return tensor.contiguous()

    # 4. MLP layers
    if ".mlp." in rel_key and rel_key.startswith("language_model."):
        if rel_key.endswith(".gate_proj.weight") or rel_key.endswith(".up_proj.weight"):
            n0 = tensor.shape[0]
            assert n0 % world_size == 0
            c0 = n0 // world_size
            return tensor[rank * c0 : (rank + 1) * c0].contiguous()
        if rel_key.endswith(".down_proj.weight"):
            n1 = tensor.shape[1]
            assert n1 % world_size == 0
            c1 = n1 // world_size
            return tensor[:, rank * c1 : (rank + 1) * c1].contiguous()

    # 5. Replicated norms, vision tower, etc.
    return tensor.contiguous()


def build_tp_qwen35_config(orig_cfg, world_size: int = 4):
    """Return a deep-copied Qwen3_5Config whose text_config head/MLP dims are divided by `world_size`."""
    tp_cfg = copy.deepcopy(orig_cfg)
    tc = tp_cfg.text_config
    assert tc.linear_num_key_heads % world_size == 0
    assert tc.linear_num_value_heads % world_size == 0
    assert tc.num_attention_heads % world_size == 0
    assert tc.num_key_value_heads % world_size == 0
    assert tc.intermediate_size % world_size == 0

    tc.linear_num_key_heads //= world_size
    tc.linear_num_value_heads //= world_size
    tc.num_attention_heads //= world_size
    tc.num_key_value_heads //= world_size
    tc.intermediate_size //= world_size

    tp_cfg._attn_implementation = "sdpa"
    tc._attn_implementation = "sdpa"
    if hasattr(tp_cfg, "vision_config"):
        tp_cfg.vision_config._attn_implementation = "sdpa"
    return tp_cfg


class TP4JointTextEncoder(JointTextEncoder):
    """4-node Tensor-Parallel Qwen3.5-27B text+media encoder (~12.9 GiB/rank, BF16 weights)."""

    def __init__(self, model_path: str, parallel_group, device: torch.device | str) -> None:
        from transformers import AutoConfig, AutoProcessor, Qwen3_5Model

        self.device = torch.device(device)
        self.pg = parallel_group
        self.rank = parallel_group.rank
        self.world_size = parallel_group.world_size
        self.offload = False
        self._host = {}

        # Only rank 0 needs AutoProcessor for tokenization & image/video preprocessing
        self.processor = (
            AutoProcessor.from_pretrained(model_path, local_files_only=True) if self.rank == 0 else None
        )
        self.model = self._load_tp4_cuda(model_path, AutoConfig, Qwen3_5Model)
        text = self.model.config.text_config
        if text.num_hidden_layers != 64 or text.hidden_size != FEATURE_DIM:
            raise ValueError("the text encoder must be Qwen3.5-27B: 64 decoder layers of width 5120")
        self.model = self.model.eval().requires_grad_(False)

    def _load_tp4_cuda(self, model_path: str, AutoConfig, Qwen3_5Model):
        root = Path(model_path)
        orig_cfg = AutoConfig.from_pretrained(model_path, local_files_only=True)
        tp_cfg = build_tp_qwen35_config(orig_cfg, self.world_size)

        with torch.device("meta"):
            model = Qwen3_5Model(tp_cfg)

        # Materialize tiny RoPE inv_freq buffers directly on GPU
        model.language_model.rotary_emb = type(model.language_model.rotary_emb)(
            config=tp_cfg.text_config
        ).to(self.device)
        model.visual.rotary_pos_emb = type(model.visual.rotary_pos_emb)(
            config=tp_cfg.vision_config
        ).to(self.device)

        dev_str = f"cuda:{self.device.index if self.device.index is not None else 0}" if self.device.type == "cuda" else str(self.device)
        presharded = root / f"qwen35_tp4_rank{self.rank}.safetensors"

        expected_params = {name: p.shape for name, p in model.named_parameters()}
        vocab_chunk = orig_cfg.text_config.vocab_size // self.world_size
        embed_weight: Optional[torch.Tensor] = None
        loaded = 0

        def _assign(rel_k: str, t: torch.Tensor) -> None:
            nonlocal embed_weight, loaded
            if t.dtype != torch.bfloat16:
                t = t.to(dtype=torch.bfloat16)
            if rel_k == "language_model.embed_tokens.weight":
                assert t.shape == (vocab_chunk, orig_cfg.text_config.hidden_size), (
                    f"Bad embed slice {tuple(t.shape)}, expected {(vocab_chunk, orig_cfg.text_config.hidden_size)}"
                )
                embed_weight = t.contiguous()
                loaded += 1
                return
            exp = expected_params[rel_k]
            if t.shape != exp:
                raise RuntimeError(f"TP4 shape mismatch for {rel_k!r}: got {tuple(t.shape)}, expected {tuple(exp)}")
            parts = rel_k.split(".")
            obj = model
            for p in parts[:-1]:
                obj = getattr(obj, p)
            setattr(obj, parts[-1], nn.Parameter(t.contiguous(), requires_grad=False))
            loaded += 1

        if presharded.is_file():
            with safe_open(str(presharded), framework="pt", device=dev_str) as f:
                meta = f.metadata() or {}
                if meta.get("rank") != str(self.rank) or meta.get("world_size") != str(self.world_size):
                    raise RuntimeError(
                        f"Metadata mismatch in {presharded.name}: "
                        f"got rank={meta.get('rank')}, world_size={meta.get('world_size')}; "
                        f"expected {self.rank}/{self.world_size}"
                    )
                for rel_k in f.keys():
                    if rel_k not in expected_params:
                        continue
                    _assign(rel_k, f.get_tensor(rel_k))
        else:
            index_path = root / "model.safetensors.index.json"
            if not index_path.is_file():
                raise FileNotFoundError(
                    f"Neither {presharded.name} nor model.safetensors.index.json found in {root}"
                )
            weight_map: dict[str, str] = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
            by_shard: dict[str, list[str]] = {}
            for k, shard in weight_map.items():
                by_shard.setdefault(shard, []).append(k)
            for shard_name, keys in by_shard.items():
                with safe_open(str(root / shard_name), framework="pt", device="cpu") as f:
                    for raw_k in keys:
                        rel_k = raw_k[6:] if raw_k.startswith("model.") else raw_k
                        if rel_k not in expected_params:
                            continue
                        t_cpu = f.get_tensor(raw_k)
                        t_slice = slice_qwen35_param_for_rank(
                            rel_k, t_cpu, self.rank, self.world_size, orig_cfg.text_config
                        )
                        _assign(rel_k, t_slice.to(self.device))
                        del t_cpu, t_slice

        if embed_weight is None or loaded != len(expected_params):
            raise RuntimeError(f"Expected {len(expected_params)} params, loaded {loaded}")

        # Swap embed_tokens with VocabParallelEmbedding
        model.language_model.embed_tokens = VocabParallelEmbedding(
            embed_weight, vocab_start=self.rank * vocab_chunk, parallel_group=self.pg
        )

        # Verify no meta tensors remain
        for name, p in list(model.named_parameters()) + list(model.named_buffers()):
            if p.is_meta:
                raise RuntimeError(f"Qwen3.5-27B TP4 tensor {name!r} remained on meta device")

        # Install all_reduce_sum hooks on every row-parallel projection
        def _ar_hook(_mod, _inp, output):
            return self.pg.all_reduce_sum(output)

        for layer in model.language_model.layers:
            if getattr(layer, "block_type", None) == "linear_attention":
                layer.linear_attn.out_proj.register_forward_hook(_ar_hook)
            elif getattr(layer, "block_type", None) == "full_attention":
                layer.self_attn.o_proj.register_forward_hook(_ar_hook)
            layer.mlp.down_proj.register_forward_hook(_ar_hook)

        return model

    @torch.inference_mode()
    def encode(self, prompt: Optional[str], groups: Optional[list[dict]]) -> torch.Tensor:
        """Synchronized 4-rank TP=4 encode. Rank 0 tokenizes & broadcasts inputs; all ranks return `[L, 5120]` BF16 on CPU."""
        if self.rank == 0:
            assert prompt is not None
            inputs_cpu, prompt_start = self._inputs(prompt, groups or [])
            tensors_cpu = {k: v.cpu() for k, v in inputs_cpu.items() if isinstance(v, torch.Tensor)}
            buf = io.BytesIO()
            torch.save({"inputs": tensors_cpu, "prompt_start": int(prompt_start)}, buf)
            raw = buf.getvalue()
        else:
            raw = None

        raw = self.pg.broadcast_bytes_from_rank0(raw, self.device)
        pkt = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
        inputs_cpu = pkt["inputs"]
        prompt_start = int(pkt["prompt_start"])
        del raw, pkt

        inputs = {
            k: v if k.startswith("pixel_values") else v.to(self.device)
            for k, v in inputs_cpu.items()
        }
        embeds, positions = self._embed(inputs)
        result = self.model(
            inputs_embeds=embeds,
            position_ids=positions,
            attention_mask=inputs["attention_mask"],
            use_cache=False,
            output_hidden_states=[FEATURE_LAYER],
        )
        feature = result.hidden_states[-3][0, prompt_start:].to(device="cpu", dtype=torch.bfloat16)
        if not torch.isfinite(feature).all():
            raise ValueError("the text encoder returned nonfinite features")
        return feature
