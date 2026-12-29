#!/usr/bin/env python3
"""Layer-streaming EXL3 mixed-precision converter for MAGI-2 -> MAGI-2-EXL3-6.13bpw.

Design:
- Reads per-layer, per-matrix (W_gate_up / W_down) bitrates `K` from `--plan` JSON (no hardcoded K=6).
- Preserves mm_layers (0, 1, 38, 39), Dense/Attention weights (BF16), F32 router/norm/mHC/adapters,
  and audio_latent_stats unquantized.
- Processes 1 layer at a time so peak RAM stays ~15-20 GiB per node (UMA-safe).
- Supports 4-node parallel conversion via `--rank 0..3 --world-size 4`: each rank converts ONLY its
  own 4 MoE heads (1,024 experts/layer) and writes `moe_layer_{L:02d}_rank{r}.safetensors`.
- Idempotent & resumable: skips already-written safetensors shards unless `--overwrite`.
- Supports `--dry-run` to print exact shard plan and estimated output size without writing.
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from exllamav3.modules.quant.exl3_lib import quantize as exl3_q

MOE_LAYERS = list(range(2, 38))
MM_LAYERS = [0, 1, 38, 39]
EXPERTS_PER_HEAD = 256
NUM_HEADS = 16


def layer_shard_path(model_dir: Path, layer_idx: int) -> Path:
    return model_dir / f"model-{layer_idx + 2:05d}-of-00041.safetensors"


def validate_quant_spec(k, mcg: bool, mul1: bool, label: str) -> int:
    if mcg and mul1:
        raise ValueError(f"{label}: mcg and mul1 cannot both be True")
    if isinstance(k, bool) or not float(k).is_integer():
        raise ValueError(f"{label}: non-integer K={k} is unsupported for EXL3 K=5..8")
    ki = int(k)
    if ki not in (5, 6, 7, 8):
        raise ValueError(f"{label}: K={ki} out of supported range (5, 6, 7, 8)")
    return ki


def _existing_shard_matches(out_path: Path, expected_meta: dict[str, str]) -> bool:
    if not out_path.exists():
        return False
    try:
        with safe_open(str(out_path), framework="pt", device="cpu") as f:
            meta = f.metadata() or {}
        for k, v in expected_meta.items():
            actual = meta.get(k, "True" if k == "refit" else None)
            if actual != v:
                return False
        return True
    except Exception:
        return False


def quantize_expert_matrix(
    w_stack_bf16: torch.Tensor,
    k: int,
    mcg: bool,
    mul1: bool,
    device: torch.device,
    batch_size: int = 64,
    use_eye_refit: bool = True,
    seed_base: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize [local_E, out_f, in_f] BF16 expert weights to packed (trellis, suh, svh) tensors."""
    local_e, out_f, in_f = w_stack_bf16.shape
    trellises = []
    suhs = []
    svhs = []

    if use_eye_refit:
        H_shared = {
            "H": torch.eye(in_f, dtype=torch.float32, device=device),
            "count": 1000,
            "finalized": False,
            "device": device,
        }
    else:
        H_shared = {
            "H": torch.empty((in_f, in_f), device="meta"),
            "count": 1,
            "finalized": False,
            "device": device,
        }

    for start in range(0, local_e, batch_size):
        end = min(start + batch_size, local_e)
        bs = end - start
        # Checkpoint stores [out_f, in_f]; EXL3 expects [in_f, out_f] float32
        weights = [w_stack_bf16[i].t().contiguous().to(device=device, dtype=torch.float32) for i in range(start, end)]
        qargs = []
        for j in range(bs):
            qa = {
                "K": k,
                "mcg": mcg,
                "mul1": mul1,
                "devices": [device],
                "seed": seed_base + start + j,
                "apply_out_scales": None,
            }
            if not use_eye_refit:
                qa["no_refit"] = True
            qargs.append(qa)
        res = exl3_q.quantize_exl3_batch(weights, [H_shared] * bs, qargs, verbose=False)
        for _, tensors in res:
            trellises.append(tensors["trellis"].cpu())
            suhs.append(tensors["suh"].cpu())
            svhs.append(tensors["svh"].cpu())
        del weights, res
        torch.cuda.empty_cache()

    return torch.stack(trellises, dim=0), torch.stack(suhs, dim=0), torch.stack(svhs, dim=0)


def copy_unquantized_files(src_dir: Path, dst_dir: Path, overwrite: bool = False) -> None:
    """Rank 0 copies unquantized adapters, mm_layers (0,1,38,39), dense parts of MoE layers, and metadata."""
    # 1. Static files (LICENSE, NOTICE, audio_latent_stats, adapters shard 1, mm_layers shards 2,3,40,41)
    static_files = [
        "LICENSE",
        "NOTICE",
        "audio_latent_stats.safetensors",
        "model-00001-of-00041.safetensors",
        "model-00002-of-00041.safetensors",
        "model-00003-of-00041.safetensors",
        "model-00040-of-00041.safetensors",
        "model-00041-of-00041.safetensors",
    ]
    for fname in static_files:
        src = src_dir / fname
        dst = dst_dir / fname
        if src.exists() and (overwrite or not dst.exists()):
            print(f"[rank 0] Copying {fname} ...", flush=True)
            tmp = dst.with_name(dst.name + ".tmp")
            shutil.copy2(src, tmp)
            tmp.replace(dst)

    # 2. Extract Dense/Attention/Router/F32 tensors from each MoE layer (excluding W_gate_up & W_down)
    for L in MOE_LAYERS:
        out_dense = dst_dir / f"dense_layer_{L:02d}.safetensors"
        if out_dense.exists() and not overwrite:
            continue
        shard = layer_shard_path(src_dir, L)
        if not shard.exists():
            print(f"[rank 0] Missing shard for dense extract: {shard}", flush=True)
            continue
        keep = {}
        with safe_open(str(shard), framework="pt", device="cpu") as f:
            for k in f.keys():
                if k.endswith(".moe_mlp.W_gate_up") or k.endswith(".moe_mlp.W_down"):
                    continue
                keep[k] = f.get_tensor(k)
        tmp = out_dense.with_suffix(".safetensors.tmp")
        save_file(keep, str(tmp))
        tmp.replace(out_dense)
        print(f"[rank 0] Extracted dense_layer_{L:02d}.safetensors ({len(keep)} tensors)", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert MAGI-2 MoE experts to mixed-bit EXL3 checkpoint")
    parser.add_argument("--src-dir", default="./models/MAGI-2")
    parser.add_argument(
        "--dst-dir",
        default="./models/MAGI-2-EXL3-6.13bpw",
        help="Per-node local output dir (aggregate into shared storage from rank 0 after conversion)",
    )
    parser.add_argument("--plan", required=True, help="Path to quant_plan.json")
    parser.add_argument("--rank", type=int, default=0, help="Rank 0..world_size-1")
    parser.add_argument("--world-size", type=int, default=4)
    parser.add_argument("--layers", default="2-37")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--no-refit", action="store_true")
    parser.add_argument("--skip-unquantized", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    src_dir = Path(args.src_dir)
    dst_dir = Path(args.dst_dir)
    plan = json.loads(Path(args.plan).read_text(encoding="utf-8"))

    if "-" in args.layers and "," not in args.layers:
        a, b = args.layers.split("-")
        layer_list = list(range(int(a), int(b) + 1))
    else:
        layer_list = [int(x) for x in args.layers.split(",")]

    assert NUM_HEADS % args.world_size == 0
    local_heads = NUM_HEADS // args.world_size
    e_start = args.rank * local_heads * EXPERTS_PER_HEAD
    e_end = (args.rank + 1) * local_heads * EXPERTS_PER_HEAD

    # Validate every layer's quant spec up front before writing anything
    est_bytes = 0
    for L in layer_list:
        lp = plan["layers"][str(L)]
        k_gu = validate_quant_spec(lp["W_gate_up"]["K"], bool(lp["W_gate_up"].get("mcg", False)), bool(lp["W_gate_up"].get("mul1", False)), f"L{L}.W_gate_up")
        k_dn = validate_quant_spec(lp["W_down"]["K"], bool(lp["W_down"].get("mcg", False)), bool(lp["W_down"].get("mul1", False)), f"L{L}.W_down")
        est_bytes += (e_end - e_start) * (4096 * 512 * k_gu + 512 * 2048 * k_dn) // 8

    print(
        f"[rank {args.rank}/{args.world_size}] layers={layer_list[0]}..{layer_list[-1]} "
        f"experts=[{e_start}..{e_end}) target_avg_bpw={plan.get('actual_avg_bpw')} "
        f"est_rank_moe_size={est_bytes / (1024**3):.2f} GiB -> {dst_dir}",
        flush=True,
    )
    if args.dry_run:
        for L in layer_list:
            lp = plan["layers"][str(L)]
            print(f"  layer {L:02d}: W_gate_up K={lp['W_gate_up']['K']} | W_down K={lp['W_down']['K']}")
        return

    exl3_q.NO_SWAP = True
    device = torch.device("cuda:0")
    torch.cuda.set_per_process_memory_fraction(0.85, device)
    dst_dir.mkdir(parents=True, exist_ok=True)

    # Save plan metadata atomically on rank 0
    if args.rank == 0:
        plan_dst = dst_dir / "quant_plan.json"
        plan_tmp = plan_dst.with_suffix(".json.tmp")
        plan_tmp.write_text(json.dumps(plan, indent=2), encoding="utf-8")
        plan_tmp.replace(plan_dst)
        if not args.skip_unquantized:
            copy_unquantized_files(src_dir, dst_dir, overwrite=args.overwrite)

    t_start = time.perf_counter()
    for L in layer_list:
        lp = plan["layers"][str(L)]
        gu_cfg = lp["W_gate_up"]
        dn_cfg = lp["W_down"]
        k_gu = validate_quant_spec(gu_cfg["K"], bool(gu_cfg.get("mcg", False)), bool(gu_cfg.get("mul1", False)), f"L{L}.W_gate_up")
        k_dn = validate_quant_spec(dn_cfg["K"], bool(dn_cfg.get("mcg", False)), bool(dn_cfg.get("mul1", False)), f"L{L}.W_down")
        meta = {
            "layer": str(L),
            "rank": str(args.rank),
            "world_size": str(args.world_size),
            "W_gate_up_K": str(k_gu),
            "W_gate_up_mcg": str(bool(gu_cfg.get("mcg", False))),
            "W_gate_up_mul1": str(bool(gu_cfg.get("mul1", False))),
            "W_down_K": str(k_dn),
            "W_down_mcg": str(bool(dn_cfg.get("mcg", False))),
            "W_down_mul1": str(bool(dn_cfg.get("mul1", False))),
            "refit": str(not args.no_refit),
        }

        out_path = dst_dir / f"moe_layer_{L:02d}_rank{args.rank}.safetensors"
        if not args.overwrite and _existing_shard_matches(out_path, meta):
            print(f"[rank {args.rank}] layer {L:02d} verified & matches plan, skipping", flush=True)
            continue

        shard = layer_shard_path(src_dir, L)
        if not shard.exists():
            raise FileNotFoundError(f"Missing source shard: {shard}")

        t0 = time.perf_counter()
        with safe_open(str(shard), framework="pt", device="cpu") as f:
            w_gu = f.get_slice(f"block.layers.{L}.mlp.moe_mlp.W_gate_up")[e_start:e_end]

        gu_tr, gu_suh, gu_svh = quantize_expert_matrix(
            w_gu,
            k=k_gu,
            mcg=bool(gu_cfg.get("mcg", False)),
            mul1=bool(gu_cfg.get("mul1", False)),
            device=device,
            batch_size=args.batch_size,
            use_eye_refit=not args.no_refit,
            seed_base=L * 10000 + e_start,
        )
        del w_gu
        torch.cuda.empty_cache()

        with safe_open(str(shard), framework="pt", device="cpu") as f:
            w_dn = f.get_slice(f"block.layers.{L}.mlp.moe_mlp.W_down")[e_start:e_end]

        dn_tr, dn_suh, dn_svh = quantize_expert_matrix(
            w_dn,
            k=k_dn,
            mcg=bool(dn_cfg.get("mcg", False)),
            mul1=bool(dn_cfg.get("mul1", False)),
            device=device,
            batch_size=args.batch_size,
            use_eye_refit=not args.no_refit,
            seed_base=L * 10000 + 5000 + e_start,
        )
        del w_dn
        torch.cuda.empty_cache()

        tmp = out_path.with_suffix(".safetensors.tmp")
        save_file(
            {
                "W_gate_up.trellis": gu_tr,
                "W_gate_up.suh": gu_suh,
                "W_gate_up.svh": gu_svh,
                "W_down.trellis": dn_tr,
                "W_down.suh": dn_suh,
                "W_down.svh": dn_svh,
            },
            str(tmp),
            metadata=meta,
        )
        tmp.replace(out_path)
        sz_gib = out_path.stat().st_size / (1024**3)
        print(
            f"[rank {args.rank}] layer {L:02d} (K_gu={gu_cfg['K']}, K_dn={dn_cfg['K']}) -> "
            f"{out_path.name} ({sz_gib:.2f} GiB) in {time.perf_counter() - t0:.1f}s",
            flush=True,
        )

    print(
        f"[rank {args.rank}] Completed {len(layer_list)} layers in {(time.perf_counter() - t_start) / 60:.1f} min",
        flush=True,
    )


if __name__ == "__main__":
    main()
