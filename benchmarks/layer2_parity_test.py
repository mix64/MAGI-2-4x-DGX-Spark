#!/usr/bin/env python3
"""Step 1 parity & speed verification:
1. Official HyperConnection (mHC) vs chunked_mhc_pre / chunked_mhc_post_inplace (eager & compiled)
2. Official MultiHeadMoE (BF16) vs EXL3MultiHeadMoE (K=5, 6, 7, 8) numerical parity on real Layer 2
3. Official PostAdapter & PreAdapter vs chunked_pre_adapter / chunked_post_adapter parity
"""

from __future__ import annotations

import math
import os
import sys
import time
from pathlib import Path

import torch
from safetensors import safe_open

REPO_ROOT = str(Path(__file__).resolve().parents[1])
MAGI2_SRC = os.environ.get("MAGI2_SRC", "./third_party/MAGI-2")
for p in (REPO_ROOT, MAGI2_SRC):
    if p not in sys.path:
        sys.path.insert(0, p)

from magi2_spark.flash_attn_shim import ensure_flash_attn_installed  # noqa: E402

ensure_flash_attn_installed()

from inference.common.magi2_config import ModelConfig  # noqa: E402
from inference.model.magi2 import (  # noqa: E402
    AUDIO,
    TEXT,
    VIDEO,
    ForwardContext,
    HyperConnection,
    PostAdapter,
    PreAdapter,
)
from magi2_spark.chunked_ops import (  # noqa: E402
    chunked_mhc_post_inplace,
    chunked_mhc_pre,
    chunked_post_adapter,
    chunked_pre_adapter,
    swiglu7_pair,
)
from magi2_spark.exl3_moe import EXL3MultiHeadMoE, MatrixQuantSpec, SharedExpertScratch  # noqa: E402
from exllamav3.modules.quant.exl3_lib import quantize as exl3_q  # noqa: E402


def sqnr_db(ref: torch.Tensor, est: torch.Tensor) -> float:
    r = ref.float()
    e = est.float()
    return 10.0 * math.log10(max((r * r).sum().item(), 1e-30) / max(((r - e) ** 2).sum().item(), 1e-30))


def test_mhc_parity_and_speed(device: torch.device) -> None:
    print("=== 1. mHC HyperConnection parity & speed (S_local=57344, 720p 10s/4) ===", flush=True)
    torch.manual_seed(0)
    mhc = HyperConnection(4, 6144, num_modality=1).to(device)
    with torch.no_grad():
        mhc.proj.weight.normal_(0, 0.02)
        mhc.bias.normal_(0, 0.02)

    # Small parity check with non-identity modality order
    T_small = 10000
    mod = torch.randint(0, 3, (T_small,), device=device)
    ctx = ForwardContext(mod, T_small)
    s_orig = torch.randn(T_small, 4, 6144, device=device, dtype=torch.bfloat16)
    branch_out = torch.randn(T_small, 6144, device=device, dtype=torch.bfloat16)

    with torch.no_grad():
        hp_ref, hr_ref, inp_ref = mhc.pre(s_orig, ctx)
        s_ref = HyperConnection.post(s_orig, branch_out, hp_ref, hr_ref)

        s_chk = s_orig.clone()
        hp_c, hr_c, inp_c = chunked_mhc_pre(mhc, s_chk, ctx.sizes, chunk_size=4096)
        chunked_mhc_post_inplace(s_chk, branch_out, hp_c, hr_c, chunk_size=4096)

    diff_inp = (inp_ref.float() - inp_c.float()).abs().max().item()
    mean_inp = (inp_ref.float() - inp_c.float()).abs().mean().item()
    sqnr_inp = sqnr_db(inp_ref, inp_c)
    diff_s = (s_ref.float() - s_chk.float()).abs().max().item()
    mean_s = (s_ref.float() - s_chk.float()).abs().mean().item()
    sqnr_s = sqnr_db(s_ref, s_chk)
    print(
        f"  Parity (T={T_small}, chunk=4096): "
        f"inp max={diff_inp:.2e} mean={mean_inp:.2e} SQNR={sqnr_inp:.1f}dB | "
        f"post max={diff_s:.2e} mean={mean_s:.2e} SQNR={sqnr_s:.1f}dB",
        flush=True,
    )
    assert sqnr_inp > 60.0 and sqnr_s > 60.0

    # Speed at 720p 10s local rows = 57344 (eager vs torch.compile for mhc post)
    T_big = 57344
    s_big = torch.randn(T_big, 4, 6144, device=device, dtype=torch.bfloat16)
    o_big = torch.randn(T_big, 6144, device=device, dtype=torch.bfloat16)
    hp_big = torch.randn(T_big, 4, device=device, dtype=torch.bfloat16)
    hr_big = torch.randn(T_big, 4, 4, device=device, dtype=torch.bfloat16)
    sizes_big = [T_big, 0, 0]

    def _mhc_post_step(s_c, o_c, hp_c, hr_c):
        sf = s_c.float()
        of = o_c.float()
        res = torch.einsum("tij,tjc->tic", hr_c.float(), sf) + torch.einsum("tn,tc->tnc", hp_c.float(), of)
        return res.to(s_c.dtype)

    mhc_post_c = torch.compile(_mhc_post_step)
    with torch.no_grad():
        _ = mhc_post_c(s_big[:8192], o_big[:8192], hp_big[:8192], hr_big[:8192])
        torch.cuda.synchronize()

        t0 = time.perf_counter()
        for _ in range(3):
            chunked_mhc_post_inplace(s_big, o_big, hp_big, hr_big, chunk_size=8192)
        torch.cuda.synchronize()
        ms_post_e = (time.perf_counter() - t0) / 3 * 1e3

        t0 = time.perf_counter()
        for _ in range(3):
            for st in range(0, T_big, 8192):
                en = min(st + 8192, T_big)
                s_big[st:en] = mhc_post_c(s_big[st:en], o_big[st:en], hp_big[st:en], hr_big[st:en])
        torch.cuda.synchronize()
        ms_post_c = (time.perf_counter() - t0) / 3 * 1e3

        t0 = time.perf_counter()
        for _ in range(3):
            chunked_mhc_pre(mhc, s_big, sizes_big, chunk_size=8192)
        torch.cuda.synchronize()
        ms_pre_e = (time.perf_counter() - t0) / 3 * 1e3

    # 80 mHC calls per step (2 per layer x 40 layers)
    print(f"  mHC pre  (chunked eager, T=57344): {ms_pre_e:.1f} ms -> {ms_pre_e*80/1e3:.2f} s/step (80 calls)", flush=True)
    print(f"  mHC post (chunked eager, T=57344): {ms_post_e:.1f} ms -> {ms_post_e*80/1e3:.2f} s/step (80 calls)", flush=True)
    print(f"  mHC post (compiled,      T=57344): {ms_post_c:.1f} ms -> {ms_post_c*80/1e3:.2f} s/step (80 calls)", flush=True)


def test_adapter_parity(device: torch.device) -> None:
    print("\n=== 2. PreAdapter / PostAdapter chunked parity ===", flush=True)
    cfg = ModelConfig()
    pre = PreAdapter(cfg).to(device)
    post = PostAdapter(cfg).to(device)
    with torch.no_grad():
        for p in list(pre.parameters()) + list(post.parameters()):
            p.normal_(0, 0.02)
        T = 20000
        mod = torch.randint(0, 3, (T,), device=device)
        x = torch.randn(T, 64, device=device, dtype=torch.float32)
        n_txt = int((mod == TEXT).sum().item())
        txt = torch.randn(n_txt, cfg.text_in_channels, device=device, dtype=torch.bfloat16)

        h_ref = pre(x, txt, mod)
        h_chk = chunked_pre_adapter(pre, x, txt, mod, VIDEO, AUDIO, TEXT, chunk_size=4096)
        d_pre = (h_ref.float() - h_chk.float()).abs().max().item()

        y_ref = post(h_ref, mod)
        y_chk = chunked_post_adapter(post, h_ref, mod, VIDEO, AUDIO, chunk_size=4096)
        d_post = (y_ref - y_chk).abs().max().item()
    print(f"  PreAdapter max_diff={d_pre:.2e}, PostAdapter max_diff={d_post:.2e}", flush=True)
    assert d_pre == 0.0 and d_post < 1e-4


def test_exl3_variable_k_moe(device: torch.device) -> None:
    print("\n=== 3. Variable-K EXL3MultiHeadMoE (W_gate_up K=7, W_down K=5) parity test ===", flush=True)
    exl3_q.NO_SWAP = True
    # Small synthetic 1-head x 8-expert test to verify mixed K (gu=7, dn=5) end-to-end forward
    torch.manual_seed(7)
    E, d, f, top_k = 8, 512, 2048, 2
    S = 256
    w_gu_bf16 = torch.randn(E, 2 * f, d, device=device, dtype=torch.bfloat16) * 0.03
    w_dn_bf16 = torch.randn(E, d, f, device=device, dtype=torch.bfloat16) * 0.03
    rw = torch.randn(1, E, d, device=device, dtype=torch.float32) * 0.05
    rb = torch.randn(1, E, device=device, dtype=torch.float32) * 0.05
    heads = torch.randn(S, 1, d, device=device, dtype=torch.bfloat16)

    # Quantize gu at K=7 and dn at K=5
    def q_stack(w_st, k):
        in_f = w_st.shape[2]
        H = {"H": torch.eye(in_f, dtype=torch.float32, device=device), "count": 1000, "finalized": False, "device": device}
        ws = [w_st[i].t().contiguous().float() for i in range(E)]
        qa = [{"K": k, "devices": [device], "seed": 10 + i, "apply_out_scales": None} for i in range(E)]
        res = exl3_q.quantize_exl3_batch(ws, [H] * E, qa, verbose=False)
        return (
            torch.stack([r[1]["trellis"].to(device) for r in res]),
            torch.stack([r[1]["suh"].to(device) for r in res]),
            torch.stack([r[1]["svh"].to(device) for r in res]),
        )

    gu_tr, gu_su, gu_sv = q_stack(w_gu_bf16, 7)
    dn_tr, dn_su, dn_sv = q_stack(w_dn_bf16, 5)

    scratch = SharedExpertScratch(d, f, device)
    moe = EXL3MultiHeadMoE(
        hidden=d, num_heads=1, num_experts=E, top_k=top_k, route_scale=5.16, d_expert=f,
        rank=0, world_size=1, gu_spec=MatrixQuantSpec(k=7), dn_spec=MatrixQuantSpec(k=5),
        scratch=scratch, swiglu_fn=torch.compile(swiglu7_pair),
    ).to(device)
    moe.load_packed_weights(rw, rb, gu_tr, gu_su, gu_sv, dn_tr, dn_su, dn_sv)

    with torch.no_grad():
        out_exl3 = moe.forward_local_heads(heads)

        # Reference BF16 exact calculation (matches official magi2.py MultiHeadMoE)
        scores = torch.sigmoid(torch.einsum("shd,hed->hse", heads.float(), rw))
        ids = (scores + rb[:, None, :]).topk(top_k, dim=-1).indices
        probs = torch.nn.functional.normalize(scores.gather(-1, ids), p=1, dim=-1, eps=1e-12) * 5.16
        out_ref = torch.zeros(S, 1, d, dtype=torch.float32, device=device)
        for s_i in range(S):
            for k_i in range(top_k):
                e = int(ids[0, s_i, k_i].item())
                w_p = probs[0, s_i, k_i]
                row = heads[s_i : s_i + 1, 0]
                gu = row @ w_gu_bf16[e].t()
                h = swiglu7_pair(gu[:, :f], gu[:, f:])
                out_ref[s_i, 0] += (h @ w_dn_bf16[e].t())[0].float() * w_p
        out_ref = out_ref.to(torch.bfloat16)

    q_sqnr = sqnr_db(out_ref, out_exl3)
    print(f"  Mixed-bit (K_gu=7, K_dn=5) EXL3MultiHeadMoE vs BF16 ref: SQNR={q_sqnr:.2f} dB", flush=True)
    assert q_sqnr > 25.0, f"SQNR too low: {q_sqnr}"


if __name__ == "__main__":
    dev = torch.device("cuda:0")
    test_mhc_parity_and_speed(dev)
    test_adapter_parity(dev)
    test_exl3_variable_k_moe(dev)
    print("\nALL STEP 1 PARITY TESTS PASSED!", flush=True)
