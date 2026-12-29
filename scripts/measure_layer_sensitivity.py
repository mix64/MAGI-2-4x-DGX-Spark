#!/usr/bin/env python3
"""Measure per-layer & per-matrix (W_gate_up / W_down) EXL3 quantization sensitivity across
all 36 MoE layers (layers 2..37) of MAGI-2 and solve an optimal mixed-bit plan for target avg bpw.

Supports multi-node sharding via --layer-start / --layer-end (or --rank / --world-size) so all
4 DGX Sparks can profile 9 layers each in parallel and then merge into a single quant_plan.json.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch
from safetensors import safe_open

from exllamav3.ext import exllamav3_ext as ext
from exllamav3.modules.quant.exl3_lib import quantize as exl3_q


def layer_shard_path(model_dir: Path, layer_idx: int) -> Path:
    # model-00002 = layer 0, model-00003 = layer 1, model-00004 = layer 2 ... model-00039 = layer 37
    shard_num = layer_idx + 2
    return model_dir / f"model-{shard_num:05d}-of-00041.safetensors"


def sample_expert_indices(num_heads: int = 16, experts_per_head: int = 256, n_samples: int = 16) -> list[int]:
    """Deterministically sample diverse experts evenly across all 16 heads."""
    out = []
    per_head = max(1, n_samples // num_heads)
    step = max(1, experts_per_head // per_head)
    for h in range(num_heads):
        for j in range(per_head):
            # Offset by head index so n_samples=16 does not only pick expert 0 on every head
            idx = h * experts_per_head + (h * 37 + j * step) % experts_per_head
            out.append(idx)
            if len(out) >= n_samples:
                return out
    return out


def measure_matrix(
    w_samples_bf16: torch.Tensor,
    ks: list[int],
    device: torch.device,
    use_eye_refit: bool = True,
) -> dict:
    """Quantize sampled experts at each K in `ks` and measure SQNR, rel_mse, and weight stats."""
    n = w_samples_bf16.shape[0]
    w_f32_list = [w_samples_bf16[i].t().contiguous().float() for i in range(n)]
    in_f, out_f = w_f32_list[0].shape

    # Weight distribution stats (kurtosis & max/rms ratio indicate outlier sensitivity)
    flat = w_samples_bf16.float().reshape(-1)
    rms = float(torch.sqrt((flat * flat).mean()).item())
    max_abs = float(flat.abs().max().item())
    kurt = float((((flat / max(rms, 1e-12)) ** 4).mean()).item())
    del flat

    per_k = {}
    buf = torch.empty((in_f, out_f), dtype=torch.float16, device=device)

    for k in ks:
        if k not in (5, 6, 7, 8):
            raise ValueError(f"Unsupported integer EXL3 bitrate K={k}; supported for MAGI-2 are 5, 6, 7, 8")
        if use_eye_refit:
            H_shared = {
                "H": torch.eye(in_f, dtype=torch.float32, device=device),
                "count": 1000,
                "finalized": False,
                "device": device,
            }
            qargs = [
                {"K": k, "devices": [device], "seed": 1000 + i, "apply_out_scales": None}
                for i in range(n)
            ]
        else:
            H_shared = {
                "H": torch.empty((in_f, in_f), device="meta"),
                "count": 1,
                "finalized": False,
                "device": device,
            }
            qargs = [
                {"K": k, "devices": [device], "seed": 1000 + i, "no_refit": True, "apply_out_scales": None}
                for i in range(n)
            ]

        # Pass fresh clones because quantize_exl3_batch mutates and clears the input list in-place
        res = exl3_q.quantize_exl3_batch([w.clone() for w in w_f32_list], [H_shared] * n, qargs, verbose=False)
        sig_sum = 0.0
        err_sum = 0.0
        sqnrs = []
        for i, (_, tensors) in enumerate(res):
            tr = tensors["trellis"].to(device)
            suh = tensors["suh"].to(device)
            svh = tensors["svh"].to(device)
            ext.reconstruct_had_slice(buf, tr, suh, svh, k, False, False, 0)
            ref = w_f32_list[i]
            est = buf.float()
            s = float((ref * ref).sum().item())
            e = float(((ref - est) ** 2).sum().item())
            sig_sum += s
            err_sum += e
            sqnrs.append(10.0 * math.log10(max(s, 1e-30) / max(e, 1e-30)))

        rel_mse = err_sum / max(sig_sum, 1e-30)
        sqnr = 10.0 * math.log10(1.0 / max(rel_mse, 1e-30))
        per_k[str(k)] = {
            "sqnr_db": round(sqnr, 4),
            "min_expert_sqnr_db": round(min(sqnrs), 4),
            "rel_mse": rel_mse,
        }

    return {
        "shape_in_out": [in_f, out_f],
        "rms": rms,
        "max_abs": max_abs,
        "max_over_rms": round(max_abs / max(rms, 1e-12), 2),
        "kurtosis": round(kurt, 2),
        "metrics_by_k": per_k,
    }


def solve_mixed_bit_plan(
    measurements: dict,
    target_avg_bpw: float = 6.0,
    allowed_ks: list[int] = (5, 6, 7, 8),
    objective: str = "sensitivity_weighted",
) -> dict:
    """Exact multiple-choice knapsack DP to assign K per (layer, matrix) within target avg bpw.

    Objectives:
      - sensitivity_weighted (default): weights `rel_mse` by weight energy (`rms^2`),
        outlier heaviness (`max/rms`, `kurtosis`), and U-shaped depth prior (protecting early/late MoE layers)
        so Hadamard-smoothed layers with near-identical weight-only SQNR still allocate bits meaningfully.
      - equal_matrix_rel_mse: unweighted per-matrix rel_mse
      - total_rel_mse: parameter-count weighted rel_mse
    """
    layer_ids = sorted(int(k) for k in measurements.keys())
    l_min, l_max = min(layer_ids), max(layer_ids)
    l_mid = 0.5 * (l_min + l_max)
    l_half = max(1.0, 0.5 * (l_max - l_min))

    items = []
    for L in layer_ids:
        layer_str = str(L)
        # U-shaped depth weight: 1.0 at middle layers, up to 1.35 at first/last MoE layers
        depth_norm = abs(L - l_mid) / l_half
        depth_w = 1.0 + 0.35 * (depth_norm ** 2)

        for mat, units in (("W_gate_up", 2), ("W_down", 1)):
            info = measurements[layer_str][mat]
            m = info["metrics_by_k"]
            rms2 = max(float(info.get("rms", 0.018)) ** 2, 1e-12)
            # Mild outlier boost for layers with extreme max/rms (>15) or kurtosis (>5)
            max_rms = float(info.get("max_over_rms", 10.0))
            kurt = float(info.get("kurtosis", 4.0))
            outlier_w = 1.0 + 0.015 * max(0.0, max_rms - 12.0) + 0.08 * max(0.0, kurt - 4.5)
            # W_down writes directly into residual/merge stream and costs half the bits of W_gate_up
            mat_w = 1.15 if mat == "W_down" else 1.0

            opts = []
            for k in allowed_ks:
                if str(k) in m:
                    rel_mse = m[str(k)]["rel_mse"]
                    if objective == "sensitivity_weighted":
                        loss = rel_mse * rms2 * depth_w * outlier_w * mat_w
                    elif objective == "equal_matrix_rel_mse":
                        loss = rel_mse
                    else:
                        loss = rel_mse * units
                    opts.append((k, units * k, loss))
            items.append((L, mat, units, opts))

    total_units = sum(u for _, _, u, _ in items)
    budget = int(math.floor(total_units * target_avg_bpw + 1e-9))

    INF = float("inf")
    dp = [INF] * (budget + 1)
    dp[0] = 0.0
    choice = [[None] * (budget + 1) for _ in range(len(items))]

    for idx, (L, mat, units, opts) in enumerate(items):
        new_dp = [INF] * (budget + 1)
        for b in range(budget + 1):
            if dp[b] == INF:
                continue
            for k, cost, loss in opts:
                nb = b + cost
                if nb <= budget and dp[b] + loss < new_dp[nb]:
                    new_dp[nb] = dp[b] + loss
                    choice[idx][nb] = (k, b)
        dp = new_dp

    best_b = min(range(budget + 1), key=lambda b: dp[b])
    if dp[best_b] == INF:
        raise RuntimeError(f"No feasible bit allocation for target_avg_bpw={target_avg_bpw}")

    # Backtrack
    plan_layers = {}
    cur_b = best_b
    k_hist = {}
    sqnr_mixed = []
    sqnr_uniform6 = []
    for idx in range(len(items) - 1, -1, -1):
        L, mat, units, _ = items[idx]
        k, prev_b = choice[idx][cur_b]
        cur_b = prev_b
        plan_layers.setdefault(str(L), {})[mat] = {"K": k, "mcg": False, "mul1": False}
        k_hist[f"{mat}:K{k}"] = k_hist.get(f"{mat}:K{k}", 0) + 1
        sqnr_mixed.append(measurements[str(L)][mat]["metrics_by_k"][str(k)]["sqnr_db"])
        if "6" in measurements[str(L)][mat]["metrics_by_k"]:
            sqnr_uniform6.append(measurements[str(L)][mat]["metrics_by_k"]["6"]["sqnr_db"])

    actual_avg_bpw = best_b / total_units
    est_moe_trellis_gib_per_node = 216.0 * (actual_avg_bpw / 16.0)
    est_moe_scales_gib_per_node = 0.49
    return {
        "version": 1,
        "target_avg_bpw": target_avg_bpw,
        "actual_avg_bpw": round(actual_avg_bpw, 4),
        "est_moe_gib_per_node": round(est_moe_trellis_gib_per_node + est_moe_scales_gib_per_node, 2),
        "est_moe_trellis_gib_per_node": round(est_moe_trellis_gib_per_node, 2),
        "est_moe_scales_gib_per_node": est_moe_scales_gib_per_node,
        "objective": objective,
        "histogram": dict(sorted(k_hist.items())),
        "summary": {
            "mixed_min_sqnr_db": round(min(sqnr_mixed), 3),
            "mixed_mean_sqnr_db": round(sum(sqnr_mixed) / len(sqnr_mixed), 3),
            "uniform6_min_sqnr_db": round(min(sqnr_uniform6), 3) if sqnr_uniform6 else None,
            "uniform6_mean_sqnr_db": round(sum(sqnr_uniform6) / len(sqnr_uniform6), 3) if sqnr_uniform6 else None,
        },
        "layers": dict(sorted(plan_layers.items(), key=lambda kv: int(kv[0]))),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Profile MAGI-2 MoE layer quantization sensitivity")
    parser.add_argument("--model-dir", default="./models/MAGI-2")
    parser.add_argument("--layers", default="2-37", help="Layer range e.g. 2-37 or comma list")
    parser.add_argument("--ks", default="5,6,7,8")
    parser.add_argument("--n-samples", type=int, default=16, help="Sampled experts per layer (multiple of 16)")
    parser.add_argument("--no-refit", action="store_true", help="Use H=meta (faster) instead of H=eye with refit")
    parser.add_argument("--target-bpw", type=float, default=6.13)
    parser.add_argument(
        "--objective",
        choices=["sensitivity_weighted", "total_rel_mse", "equal_matrix_rel_mse"],
        default="sensitivity_weighted",
    )
    parser.add_argument("--out-metrics", required=True, help="Output JSON path for raw sensitivity metrics")
    parser.add_argument("--out-plan", default=None, help="Output JSON path for solved mixed-bit quant plan")
    parser.add_argument("--merge-metrics", nargs="*", default=None, help="Merge partial metric JSONs and solve plan")
    args = parser.parse_args()

    if args.merge_metrics:
        merged = {}
        for p in args.merge_metrics:
            part = json.loads(Path(p).read_text(encoding="utf-8"))
            overlap = set(merged.keys()) & set(part.keys())
            if overlap:
                print(f"[warn] overlapping layers while merging {p}: {sorted(overlap, key=int)}")
            merged.update(part)
        expected = {str(L) for L in range(2, 38)}
        missing = sorted(expected - set(merged.keys()), key=int)
        if missing:
            raise RuntimeError(f"Incomplete merge: missing layers {missing}")
        Path(args.out_metrics).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_metrics).write_text(json.dumps(merged, indent=2), encoding="utf-8")
        if args.out_plan:
            ks = [int(x) for x in args.ks.split(",")]
            plan = solve_mixed_bit_plan(merged, target_avg_bpw=args.target_bpw, allowed_ks=ks, objective=args.objective)
            Path(args.out_plan).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out_plan).write_text(json.dumps(plan, indent=2), encoding="utf-8")
            print(json.dumps({k: v for k, v in plan.items() if k != "layers"}, indent=2))
        return

    exl3_q.NO_SWAP = True
    device = torch.device("cuda:0")
    model_dir = Path(args.model_dir)
    ks = [int(x) for x in args.ks.split(",")]

    if "-" in args.layers and "," not in args.layers:
        a, b = args.layers.split("-")
        layer_list = list(range(int(a), int(b) + 1))
    else:
        layer_list = [int(x) for x in args.layers.split(",")]

    idx_list = sample_expert_indices(n_samples=args.n_samples)
    out_path = Path(args.out_metrics)
    metrics = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}

    t_all = time.perf_counter()
    for L in layer_list:
        if str(L) in metrics:
            print(f"[layer {L:02d}] already measured, skipping", flush=True)
            continue
        shard = layer_shard_path(model_dir, L)
        if not shard.exists():
            print(f"[layer {L:02d}] shard missing: {shard}, skipping", flush=True)
            continue
        t0 = time.perf_counter()
        with safe_open(str(shard), framework="pt", device="cpu") as f:
            gu_slice = f.get_slice(f"block.layers.{L}.mlp.moe_mlp.W_gate_up")
            dn_slice = f.get_slice(f"block.layers.{L}.mlp.moe_mlp.W_down")
            gu_samples = torch.stack([gu_slice[i] for i in idx_list], dim=0).to(device)
            dn_samples = torch.stack([dn_slice[i] for i in idx_list], dim=0).to(device)

        gu_m = measure_matrix(gu_samples, ks, device, use_eye_refit=not args.no_refit)
        dn_m = measure_matrix(dn_samples, ks, device, use_eye_refit=not args.no_refit)
        del gu_samples, dn_samples
        torch.cuda.empty_cache()

        metrics[str(L)] = {"W_gate_up": gu_m, "W_down": dn_m}
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_m = out_path.with_suffix(".json.tmp")
        tmp_m.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        tmp_m.replace(out_path)

        gu_s6 = gu_m["metrics_by_k"].get("6", {}).get("sqnr_db", 0.0)
        dn_s6 = dn_m["metrics_by_k"].get("6", {}).get("sqnr_db", 0.0)
        print(
            f"[layer {L:02d}] {time.perf_counter() - t0:5.1f}s | "
            f"W_gate_up K6={gu_s6:5.2f}dB (kurt={gu_m['kurtosis']:5.1f}, max/rms={gu_m['max_over_rms']:5.1f}) | "
            f"W_down K6={dn_s6:5.2f}dB (kurt={dn_m['kurtosis']:5.1f}, max/rms={dn_m['max_over_rms']:5.1f})",
            flush=True,
        )

    print(f"Done measuring {len(metrics)} layers in {time.perf_counter() - t_all:.1f}s", flush=True)
    if args.out_plan and len(metrics) == 36:
        plan = solve_mixed_bit_plan(metrics, target_avg_bpw=args.target_bpw, allowed_ks=ks, objective=args.objective)
        Path(args.out_plan).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_plan).write_text(json.dumps(plan, indent=2), encoding="utf-8")
        print("=== Solved Mixed-Bit Plan ===")
        print(json.dumps({k: v for k, v in plan.items() if k != "layers"}, indent=2))


if __name__ == "__main__":
    main()
