#!/usr/bin/env python3
"""Pre-shard RBA-MAGI-2-NVFP4 + Qwen3.5-27B (TP=4) for fast local NVMe loading on 4x DGX Spark.

Creates rank-local checkpoints so each node loads ONLY its own slice directly from local NVMe
(~70 GiB MAGI-2 NVFP4 + ~12.8 GiB Qwen3.5-27B TP=4 = ~83 GiB/node, ~25-30s cold load):
  - `<dst-magi2>/dense_non_moe_rank{r}.safetensors` (~9.2 GiB): adapters + F32 + pre-packed 1/4 BF16 dense shards
  - `<dst-magi2>/nvfp4_layer_{02..37}_rank{r}.safetensors` (36 x 1.69 GiB = 60.75 GiB): rank's 2 NVFP4 parts merged
  - `<dst-qwen>/qwen35_tp4_rank{r}.safetensors` (~12.8 GiB): exact TP=4 slice of Qwen3.5-27B BF16
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import sys
import time
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

REPO_ROOT = str(Path(__file__).resolve().parents[1])
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from magi2_spark.model import _is_sharded_dense_key  # noqa: E402
from magi2_spark.qwen35_tp import slice_qwen35_param_for_rank  # noqa: E402
from magi2_spark.sharded_dense import LayerWeightShard  # noqa: E402


def prepare_magi2_rank(src_dir: Path, dst_dir: Path, rank: int, world_size: int = 4, overwrite: bool = False) -> None:
    dst_dir.mkdir(parents=True, exist_ok=True)
    for static_name in ("LICENSE", "NOTICE", "config.json", "configs.json", "audio_latent_stats.safetensors"):
        sp = src_dir / static_name
        dp = dst_dir / static_name
        if sp.is_file() and (overwrite or not dp.exists()):
            tmp = dp.with_suffix(dp.suffix + ".tmp")
            shutil.copy2(sp, tmp)
            tmp.replace(dp)

    # 1. Pre-pack dense/non-MoE weights for this rank (~9.2 GiB)
    out_dense = dst_dir / f"dense_non_moe_rank{rank}.safetensors"
    if overwrite or not out_dense.is_file():
        t0 = time.perf_counter()
        print(f"[rank {rank}] Packing dense_non_moe_rank{rank}.safetensors from model-00001-of-00037 ...", flush=True)
        src_non_moe = src_dir / "model-00001-of-00037.safetensors"
        out_tensors: dict[str, torch.Tensor] = {}
        shard_metas: dict[str, dict] = {}
        with safe_open(str(src_non_moe), framework="pt", device="cpu") as f:
            all_keys = list(f.keys())
            for k in all_keys:
                if k.startswith("pre_adapter.") or k.startswith("post_adapter."):
                    out_tensors[k] = f.get_tensor(k)

            by_layer: dict[int, list[str]] = {L: [] for L in range(40)}
            for k in all_keys:
                if k.startswith("block.layers."):
                    by_layer[int(k.split(".")[2])].append(k)

            for L in range(40):
                prefix = f"block.layers.{L}."
                sharded_dict: dict[str, torch.Tensor] = {}
                for full_k in by_layer[L]:
                    rel_k = full_k[len(prefix) :]
                    t = f.get_tensor(full_k)
                    if rel_k == "mlp.moe_mlp.router.weight":
                        # Slice to local 4 heads x 256 experts = 1024 rows
                        chunk = t.shape[0] // world_size
                        out_tensors[full_k] = t[rank * chunk : (rank + 1) * chunk].contiguous()
                    elif rel_k == "mlp.moe_mlp.router.expert_bias":
                        chunk = t.shape[0] // world_size
                        out_tensors[full_k] = t[rank * chunk : (rank + 1) * chunk].contiguous()
                    elif _is_sharded_dense_key(rel_k, t):
                        sharded_dict[rel_k] = t
                    else:
                        out_tensors[full_k] = t
                shard = LayerWeightShard.pack_from_state_dict(L, sharded_dict, rank=rank, world_size=world_size, device="cpu")
                out_tensors[f"packed_shard.layer_{L:02d}"] = shard.local_shard_u8
                shard_metas[str(L)] = shard.to_meta_dict()
                del sharded_dict

        tmp = out_dense.with_suffix(".safetensors.tmp")
        save_file(out_tensors, str(tmp), metadata={"rank": str(rank), "world_size": str(world_size), "layer_shards_json": json.dumps(shard_metas)})
        tmp.replace(out_dense)
        del out_tensors
        gc.collect()
        print(f"[rank {rank}] Saved {out_dense.name} ({out_dense.stat().st_size/1024**3:.2f} GiB) in {time.perf_counter()-t0:.1f}s", flush=True)
    else:
        print(f"[rank {rank}] Skipping existing {out_dense.name}", flush=True)

    # 2. Extract rank's 2 NVFP4 parts per MoE layer (36 x 1.69 GiB = 60.75 GiB)
    p0, p1 = 2 * rank, 2 * rank + 1
    t_moe = time.perf_counter()
    for L in range(2, 38):
        out_moe = dst_dir / f"nvfp4_layer_{L:02d}_rank{rank}.safetensors"
        if not overwrite and out_moe.is_file():
            continue
        src_moe = src_dir / f"model-{L:05d}-of-00037.safetensors"
        pfx = f"block.layers.{L}.mlp.moe_mlp."
        with safe_open(str(src_moe), framework="pt", device="cpu") as f:
            tensors = {
                "W_gate_up.qweight": torch.cat(
                    [f.get_tensor(f"{pfx}W_gate_up.part_{p0}.qweight"), f.get_tensor(f"{pfx}W_gate_up.part_{p1}.qweight")],
                    dim=0,
                ).contiguous(),
                "W_gate_up.scales_swizzled": torch.cat(
                    [f.get_tensor(f"{pfx}W_gate_up.part_{p0}.scales_swizzled"), f.get_tensor(f"{pfx}W_gate_up.part_{p1}.scales_swizzled")],
                    dim=0,
                ).contiguous(),
                "W_down.qweight": torch.cat(
                    [f.get_tensor(f"{pfx}W_down.part_{p0}.qweight"), f.get_tensor(f"{pfx}W_down.part_{p1}.qweight")],
                    dim=0,
                ).contiguous(),
                "W_down.scales_swizzled": torch.cat(
                    [f.get_tensor(f"{pfx}W_down.part_{p0}.scales_swizzled"), f.get_tensor(f"{pfx}W_down.part_{p1}.scales_swizzled")],
                    dim=0,
                ).contiguous(),
            }
        tmp = out_moe.with_suffix(".safetensors.tmp")
        save_file(tensors, str(tmp), metadata={"layer": str(L), "rank": str(rank), "world_size": str(world_size), "format": "rba_sm120_nvfp4_v1", "gain": "1024.0"})
        tmp.replace(out_moe)
        del tensors
        if L in (2, 10, 20, 30, 37):
            print(f"[rank {rank}] NVFP4 MoE layer {L:02d}/37 ready ({time.perf_counter()-t_moe:.1f}s)", flush=True)


def prepare_qwen35_tp4_rank(src_dir: Path, dst_dir: Path, rank: int, world_size: int = 4, overwrite: bool = False) -> None:
    from transformers import AutoConfig, Qwen3_5Model

    dst_dir.mkdir(parents=True, exist_ok=True)
    # Copy tokenizer / processor / config files (all small non-safetensors files)
    for p in src_dir.iterdir():
        if p.is_file() and not p.name.endswith(".safetensors") and p.name != "model.safetensors.index.json":
            dp = dst_dir / p.name
            if overwrite or not dp.exists():
                tmp = dp.with_suffix(dp.suffix + ".tmp")
                shutil.copy2(p, tmp)
                tmp.replace(dp)

    out_path = dst_dir / f"qwen35_tp4_rank{rank}.safetensors"
    if not overwrite and out_path.is_file():
        print(f"[rank {rank}] Skipping existing {out_path.name}", flush=True)
        return

    t0 = time.perf_counter()
    print(f"[rank {rank}] Slicing Qwen3.5-27B TP={world_size} -> {out_path} ...", flush=True)
    orig_cfg = AutoConfig.from_pretrained(str(src_dir), local_files_only=True)
    with torch.device("meta"):
        ref_model = Qwen3_5Model(orig_cfg)
    keep_keys = set(dict(ref_model.named_parameters()).keys())
    del ref_model

    index_path = src_dir / "model.safetensors.index.json"
    weight_map: dict[str, str] = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
    by_shard: dict[str, list[str]] = {}
    for k, s in weight_map.items():
        by_shard.setdefault(s, []).append(k)

    out_tensors: dict[str, torch.Tensor] = {}
    for shard_name, keys in sorted(by_shard.items()):
        with safe_open(str(src_dir / shard_name), framework="pt", device="cpu") as f:
            for raw_k in keys:
                rel_k = raw_k[6:] if raw_k.startswith("model.") else raw_k
                if rel_k not in keep_keys:
                    continue
                t = f.get_tensor(raw_k)
                if t.dtype != torch.bfloat16:
                    t = t.to(dtype=torch.bfloat16)
                out_tensors[rel_k] = slice_qwen35_param_for_rank(rel_k, t, rank, world_size, orig_cfg.text_config)
                del t

    assert len(out_tensors) == len(keep_keys), f"Missing params: {len(keep_keys) - len(out_tensors)}"
    tmp = out_path.with_suffix(".safetensors.tmp")
    save_file(out_tensors, str(tmp), metadata={"rank": str(rank), "world_size": str(world_size), "model": "Qwen3.5-27B-TP4"})
    tmp.replace(out_path)
    del out_tensors
    gc.collect()
    print(f"[rank {rank}] Saved {out_path.name} ({out_path.stat().st_size/1024**3:.2f} GiB) in {time.perf_counter()-t0:.1f}s", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Pre-shard RBA-MAGI-2-NVFP4 + Qwen3.5-27B TP=4 per rank for local NVMe")
    parser.add_argument("--magi2-src", default="./models/RBA-MAGI-2-NVFP4")
    parser.add_argument("--magi2-dst", default="./models/MAGI-2-NVFP4-local")
    parser.add_argument("--qwen-src", default="./models/Qwen3.5-27B")
    parser.add_argument("--qwen-dst", default="./models/Qwen3.5-27B-TP4")
    parser.add_argument("--rank", type=int, required=True, choices=[0, 1, 2, 3])
    parser.add_argument("--world-size", type=int, default=4)
    parser.add_argument("--skip-magi2", action="store_true")
    parser.add_argument("--skip-qwen", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if not args.skip_magi2:
        prepare_magi2_rank(Path(args.magi2_src), Path(args.magi2_dst), args.rank, args.world_size, args.overwrite)
    if not args.skip_qwen:
        prepare_qwen35_tp4_rank(Path(args.qwen_src), Path(args.qwen_dst), args.rank, args.world_size, args.overwrite)
    print(f"[rank {args.rank}] Preparation complete.", flush=True)


if __name__ == "__main__":
    main()
