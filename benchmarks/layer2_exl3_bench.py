#!/usr/bin/env python3
"""Step 1 benchmark on real MAGI-2 Layer 2 (model-00004-of-00041.safetensors):
1. EXL3 6.0 bpw quantization time & SQNR (data-free H=eye with refit vs H=meta)
2. reconstruct_had_slice + GEMM speed and numerical parity vs BF16 (with MAGI-2 swiglu7_pair)
3. Profile eager vs torch.compile for MAGI-2 swiglu7_pair & mHC HyperConnection on GB10
"""

import math
import time
import torch
import torch.nn.functional as F
from safetensors import safe_open

from exllamav3.ext import exllamav3_ext as ext
from exllamav3.modules.quant.exl3_lib import quantize as exl3_q

import os
SHARD = os.environ.get("MAGI2_LAYER2_SHARD", "./models/MAGI-2/model-00004-of-00041.safetensors")


def swiglu7_pair(gate: torch.Tensor, linear: torch.Tensor) -> torch.Tensor:
    gate = gate.float().clamp(max=7.0)
    linear = linear.float().clamp(-7.0, 7.0)
    return gate * torch.sigmoid(1.702 * gate) * (linear + 1.0)


def sqnr_db(ref: torch.Tensor, est: torch.Tensor) -> float:
    r = ref.float()
    e = est.float()
    sig = (r * r).sum().item()
    err = ((r - e) ** 2).sum().item()
    return 10.0 * math.log10(max(sig, 1e-30) / max(err, 1e-30))


def bench_exl3(device: torch.device, n_experts: int = 32):
    exl3_q.NO_SWAP = True
    print(f"=== Loading {n_experts} experts from Layer 2 ({SHARD}) ===", flush=True)
    with safe_open(SHARD, framework="pt", device="cpu") as f:
        # Shapes in checkpoint: W_gate_up [4096, 4096, 512], W_down [4096, 512, 2048]
        # Note: magi2.py uses W_gate_up[i].t() -> [512, 4096], W_down[i].t() -> [2048, 512]
        w_gu_bf16 = f.get_slice("block.layers.2.mlp.moe_mlp.W_gate_up")[:n_experts].to(device)
        w_dn_bf16 = f.get_slice("block.layers.2.mlp.moe_mlp.W_down")[:n_experts].to(device)

    print(f"Loaded W_gate_up {tuple(w_gu_bf16.shape)}, W_down {tuple(w_dn_bf16.shape)}", flush=True)

    for mode in ["eye_refit", "meta_fast"]:
        print(f"\n--- EXL3 6.0 bpw quantization test: mode={mode} (n={n_experts}) ---", flush=True)
        for name, w_stack in [("W_gate_up [512->4096]", w_gu_bf16), ("W_down [2048->512]", w_dn_bf16)]:
            # exl3 expects (in_features, out_features) float32
            weights = [w_stack[i].t().contiguous().float() for i in range(n_experts)]
            in_f, out_f = weights[0].shape
            if mode == "eye_refit":
                H_shared = {
                    "H": torch.eye(in_f, dtype=torch.float32, device=device),
                    "count": 1000,
                    "finalized": False,
                    "device": device,
                }
                qargs = [
                    {"K": 6, "devices": [device], "seed": 42 + i, "apply_out_scales": None}
                    for i in range(n_experts)
                ]
            else:
                H_shared = {
                    "H": torch.empty((in_f, in_f), device="meta"),
                    "count": 1,
                    "finalized": False,
                    "device": device,
                }
                qargs = [
                    {"K": 6, "devices": [device], "seed": 42 + i, "no_refit": True, "apply_out_scales": None}
                    for i in range(n_experts)
                ]

            H_datas = [H_shared] * n_experts
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            res = exl3_q.quantize_exl3_batch([w.clone() for w in weights], H_datas, qargs, verbose=False)
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0

            # Verify reconstruct_had_slice accuracy & speed
            sqnrs = []
            max_abs_w = 0.0
            trellises, suhs, svhs = [], [], []
            buf = torch.empty((in_f, out_f), dtype=torch.float16, device=device)
            for i, (perr, tensors) in enumerate(res):
                tr = tensors["trellis"].to(device)
                suh = tensors["suh"].to(device)
                svh = tensors["svh"].to(device)
                trellises.append(tr)
                suhs.append(suh)
                svhs.append(svh)
                ext.reconstruct_had_slice(buf, tr, suh, svh, 6, False, False, 0)
                sqnrs.append(sqnr_db(w_stack[i].t(), buf))
                max_abs_w = max(max_abs_w, buf.abs().max().item())

            # Measure reconstruct speed
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            for i in range(n_experts):
                ext.reconstruct_had_slice(buf, trellises[i], suhs[i], svhs[i], 6, False, False, 0)
            torch.cuda.synchronize()
            dt_recon = time.perf_counter() - t1

            # Project to full 1024 experts/layer/node and 36 layers/node
            est_layer_q_s = dt * (1024 / n_experts)
            est_all36_q_min = est_layer_q_s * 36 / 60.0
            est_layer_recon_ms = dt_recon * (1024 / n_experts) * 1e3
            est_step_recon_s = (est_layer_recon_ms / 1e3) * 36
            print(
                f"  {name:22s}: quant={dt:.2f}s (est 36L/4nodes={est_all36_q_min:.1f}m) | "
                f"SQNR={sum(sqnrs)/len(sqnrs):.2f} dB (min {min(sqnrs):.2f}) | "
                f"recon={est_layer_recon_ms:.1f}ms/L ({est_step_recon_s:.2f}s/step) | max|w|={max_abs_w:.3f}",
                flush=True,
            )

            # End-to-end single-expert GEMM speed (BF16 vs EXL3 recon + BF16 GEMM) at 3500 and 7100 rows
            if mode == "eye_refit" and name.startswith("W_gate_up"):
                gu_pack = (trellises, suhs, svhs)
            elif mode == "eye_refit" and name.startswith("W_down"):
                dn_pack = (trellises, suhs, svhs)

    # Benchmark full expert pass (gate_up + swiglu7_pair + down) for 7100 rows/expert (720p 10s average)
    print("\n=== Single-expert forward benchmark (rows=7100, 720p 10s avg) ===", flush=True)
    rows = torch.randn(7100, 512, device=device, dtype=torch.bfloat16)
    w_gu_t = w_gu_bf16[0].t().contiguous()
    w_dn_t = w_dn_bf16[0].t().contiguous()

    # Ref BF16
    def run_bf16():
        gu = rows @ w_gu_t
        h = swiglu7_pair(gu[:, :2048], gu[:, 2048:]).to(torch.bfloat16)
        return h @ w_dn_t

    ref_out = run_bf16()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(10):
        ref_out = run_bf16()
    torch.cuda.synchronize()
    ms_bf16 = (time.perf_counter() - t0) / 10 * 1e3

    # EXL3 recon -> BF16 GEMM
    buf_gu = torch.empty((512, 4096), dtype=torch.float16, device=device)
    buf_dn = torch.empty((2048, 512), dtype=torch.float16, device=device)
    tr_gu, su_gu, sv_gu = gu_pack[0][0], gu_pack[1][0], gu_pack[2][0]
    tr_dn, su_dn, sv_dn = dn_pack[0][0], dn_pack[1][0], dn_pack[2][0]

    def run_exl3_bf16():
        ext.reconstruct_had_slice(buf_gu, tr_gu, su_gu, sv_gu, 6, False, False, 0)
        gu = rows @ buf_gu.to(torch.bfloat16)
        h = swiglu7_pair(gu[:, :2048], gu[:, 2048:]).to(torch.bfloat16)
        ext.reconstruct_had_slice(buf_dn, tr_dn, su_dn, sv_dn, 6, False, False, 0)
        return h @ buf_dn.to(torch.bfloat16)

    exl3_out = run_exl3_bf16()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(10):
        exl3_out = run_exl3_bf16()
    torch.cuda.synchronize()
    ms_exl3 = (time.perf_counter() - t0) / 10 * 1e3

    # Compiled swiglu7_pair
    swiglu_c = torch.compile(swiglu7_pair)
    _ = swiglu_c(torch.randn(7100, 2048, device=device, dtype=torch.bfloat16), torch.randn(7100, 2048, device=device, dtype=torch.bfloat16))
    torch.cuda.synchronize()

    def run_exl3_compiled():
        ext.reconstruct_had_slice(buf_gu, tr_gu, su_gu, sv_gu, 6, False, False, 0)
        gu = rows @ buf_gu.to(torch.bfloat16)
        h = swiglu_c(gu[:, :2048], gu[:, 2048:]).to(torch.bfloat16)
        ext.reconstruct_had_slice(buf_dn, tr_dn, su_dn, sv_dn, 6, False, False, 0)
        return h @ buf_dn.to(torch.bfloat16)

    _ = run_exl3_compiled()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(10):
        _ = run_exl3_compiled()
    torch.cuda.synchronize()
    ms_exl3_c = (time.perf_counter() - t0) / 10 * 1e3

    out_sqnr = sqnr_db(ref_out, exl3_out)
    print(f"  BF16 eager    : {ms_bf16:.3f} ms/expert -> {ms_bf16*1024*36/1e3:.1f} s/step (36L, 1024 exp/L)")
    print(f"  EXL3 eager    : {ms_exl3:.3f} ms/expert -> {ms_exl3*1024*36/1e3:.1f} s/step | out SQNR={out_sqnr:.2f} dB")
    print(f"  EXL3 compiled : {ms_exl3_c:.3f} ms/expert -> {ms_exl3_c*1024*36/1e3:.1f} s/step (swiglu7 fused)")

    # Separate swiglu7_pair timing (eager vs compiled)
    g_in = torch.randn(7100, 2048, device=device, dtype=torch.bfloat16)
    u_in = torch.randn(7100, 2048, device=device, dtype=torch.bfloat16)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(20):
        _ = swiglu7_pair(g_in, u_in).to(torch.bfloat16)
    torch.cuda.synchronize()
    ms_sw_e = (time.perf_counter() - t0) / 20 * 1e3
    t0 = time.perf_counter()
    for _ in range(20):
        _ = swiglu_c(g_in, u_in).to(torch.bfloat16)
    torch.cuda.synchronize()
    ms_sw_c = (time.perf_counter() - t0) / 20 * 1e3
    print(f"  swiglu7_pair alone (7100x2048): eager={ms_sw_e:.3f} ms ({ms_sw_e*1024*36/1e3:.1f} s/step) vs compiled={ms_sw_c:.3f} ms ({ms_sw_c*1024*36/1e3:.1f} s/step)")


if __name__ == "__main__":
    bench_exl3(torch.device("cuda:0"))
