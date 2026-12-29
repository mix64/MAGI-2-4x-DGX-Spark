#!/usr/bin/env python3
"""Stage B: 4-node MAGI-2 DiT Denoising on 4x DGX Spark (RoCE + EXL3 mixed-bit + Layer-Sharded BF16).

Portions adapted from SandAI-org/MAGI-2. Copyright © 2026 SANDAI PTE. LIMITED. All rights reserved. Modified.

Reads encoded conditions `.pt` from Stage A, runs denoising steps (Euler or variable-step AB2)
across 4 DGX Spark nodes, logs memory headroom & optional min-LSE stats, saves video/audio
latents `.pt` on rank 0, and exits.
"""

from __future__ import annotations

import argparse
import io
import os
import sys
import time
from pathlib import Path

import torch

REPO_ROOT = str(Path(__file__).resolve().parents[1])
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from magi2_spark.attention import AttnRuntimeConfig  # noqa: E402
from magi2_spark.flash_attn_shim import ensure_flash_attn_installed  # noqa: E402
from magi2_spark.model import SparkMagi2Transformer  # noqa: E402
from magi2_spark.roce_parallel import RoCEParallelGroup  # noqa: E402

ensure_flash_attn_installed()

MAGI2_SRC = os.environ.get("MAGI2_SRC", "./third_party/MAGI-2")
if MAGI2_SRC not in sys.path:
    sys.path.insert(0, MAGI2_SRC)

from inference.common.magi2_config import load_config  # noqa: E402
from inference.pipeline.data_proxy import References, Sequence  # noqa: E402
from inference.pipeline.pipeline import _shift, latent_lengths, sample_noise  # noqa: E402


def mem_available_gib() -> float:
    with open("/proc/meminfo", encoding="utf-8") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / (1024 * 1024)
    return -1.0


def main() -> None:
    parser = argparse.ArgumentParser(description="MAGI-2 Stage B: 4-node DiT denoiser")
    parser.add_argument("--config", default=f"{MAGI2_SRC}/configs/magi2.json")
    parser.add_argument("--ckpt-dir", default="./models/MAGI-2-EXL3-6.13bpw")
    parser.add_argument("--cond", required=True, help="Stage A conditions .pt (read on rank 0)")
    parser.add_argument("--output", required=True, help="Output latents .pt (written on rank 0)")
    parser.add_argument(
        "--steps",
        type=int,
        default=int(os.environ["MAGI2_STEPS"]) if os.environ.get("MAGI2_STEPS", "").strip() else None,
        help="Override inference steps (default: MAGI2_STEPS env var or config 16)",
    )
    parser.add_argument(
        "--solver",
        choices=["euler", "ab2"],
        default=os.environ.get("MAGI2_SOLVER", "euler").lower(),
        help="ODE solver: euler (1st-order) or ab2 (variable-step 2nd-order Adams-Bashforth)",
    )
    parser.add_argument("--no-compile", action="store_true", help="Disable Triton SwiGLU7 kernel for dense/shared MLPs (enabled by default)")
    parser.add_argument("--mem-fraction", type=float, default=0.88)
    args = parser.parse_args()
    if args.steps is not None and args.steps <= 0:
        raise ValueError(f"--steps must be a positive integer (got {args.steps})")

    rank = int(os.environ["RANK"])
    master = os.environ.get("MASTER_ADDR")
    if not master:
        raise RuntimeError("MASTER_ADDR environment variable must be set (see configs/cluster.env.example)")
    port = int(os.environ.get("MASTER_PORT", "29580"))
    device = torch.device("cuda:0")
    torch.cuda.set_per_process_memory_fraction(args.mem_fraction, device)

    cfg = load_config(args.config)
    ec = cfg.evaluation_config
    attn_cfg = AttnRuntimeConfig.from_env()

    t0 = time.perf_counter()
    pg = RoCEParallelGroup(rank=rank, master_addr=master, master_port=port)
    try:
        _run_stage_b(args, cfg, ec, attn_cfg, pg, rank, device, t0)
    finally:
        pg.close()


def _run_stage_b(args, cfg, ec, attn_cfg, pg, rank: int, device: torch.device, t0: float) -> None:
    if rank == 0:
        print(
            f"[Stage B] Comm ready (comm={pg.backend}) | attn={attn_cfg.backend} solver={args.solver} "
            f"full_prec={sorted(attn_cfg.full_prec_layers)} | MemAvail={mem_available_gib():.1f} GiB",
            flush=True,
        )

    # Load encoded conditions on rank 0 and broadcast over RoCE
    if rank == 0 and not Path(args.cond).is_file():
        raise FileNotFoundError(f"Stage A condition file not found on rank 0: {args.cond}")
    raw_cond = Path(args.cond).read_bytes() if rank == 0 else None
    raw_cond = pg.broadcast_bytes_from_rank0(raw_cond, device)
    cond = torch.load(io.BytesIO(raw_cond), map_location="cpu", weights_only=True)
    del raw_cond
    meta = cond["meta"]

    # Load model weights
    t_load = time.perf_counter()
    model = SparkMagi2Transformer(
        cfg.arch_config,
        ckpt_dir=Path(args.ckpt_dir),
        parallel_group=pg,
        device=device,
        attn_cfg=attn_cfg,
        compile_swiglu=not args.no_compile,
    )
    model.eval()
    pg.barrier()
    if rank == 0:
        alloc_gib = torch.cuda.memory_allocated(device) / (1024**3)
        resv_gib = torch.cuda.memory_reserved(device) / (1024**3)
        print(
            f"[Stage B] Model loaded in {time.perf_counter() - t_load:.1f}s | "
            f"CUDA alloc={alloc_gib:.2f} GiB, reserved={resv_gib:.2f} GiB, MemAvail={mem_available_gib():.1f} GiB",
            flush=True,
        )

    width, height = int(meta["width"]), int(meta["height"])
    fps = float(meta["fps"])
    seconds = float(meta["seconds"])
    seed = int(meta["seed"])
    T, A = latent_lengths(seconds, fps, ec.vae_stride[0])
    grid = (T, height // ec.vae_stride[1], width // ec.vae_stride[2])
    video_tokens = grid[0] * grid[1] * grid[2]
    audio_end_token = video_tokens + A

    # Build Sequence (note: Sequence pads to parallel.world_size(); patch world_size to 4)
    import inference.infra.parallel as magi_par
    magi_par.world_size = lambda: pg.world_size
    magi_par.rank = lambda: pg.rank

    refs = References(
        audios=[t.to(device) for t in cond["ref_audios"]],
        images=[t.to(device) for t in cond["ref_images"]],
        videos=[t.to(device) for t in cond["ref_videos"]],
        audio_parents=cond["audio_parents"],
    )
    seq = Sequence(
        ec.data_proxy_config,
        grid=grid,
        fps=fps,
        stride=ec.vae_stride[0],
        audio_len=A,
        text=cond["text"].to(device),
        refs=refs,
        device=device,
    )
    if rank == 0:
        print(
            f"[Stage B] {width}x{height} @ {fps:g}fps ({seconds}s) | grid={grid} | "
            f"video_toks={video_tokens}, audio_toks={A}, total_valid={seq.valid}",
            flush=True,
        )

    video = sample_noise((1, ec.z_dim, *grid), seed=seed, stream="base_video", device=device)[0]
    audio = sample_noise((1, A, 64), seed=seed, stream="base_audio", device=device)[0]
    first_frame = None if cond["first_frame"] is None else cond["first_frame"].to(device)
    # Free duplicate host condition/reference tensors immediately after Sequence construction
    del cond, refs
    steps = args.steps if args.steps is not None else ec.num_inference_steps

    schedule = torch.linspace(1.0, 0.0, steps + 1, dtype=torch.float32)
    video_ts, audio_ts = _shift(schedule, ec.shift), _shift(schedule, ec.audio_shift)

    def hold(v: torch.Tensor) -> torch.Tensor:
        return v if first_frame is None else torch.cat([first_frame.to(v), v[:, 1:]], dim=1)

    def model_forward(*fargs):
        return model(
            *fargs,
            video_tokens=video_tokens,
            audio_end_token=audio_end_token,
        )

    t_den = time.perf_counter()
    prev_v_video: torch.Tensor | None = None
    prev_v_audio: torch.Tensor | None = None
    prev_dt_v: float = 0.0
    prev_dt_a: float = 0.0
    with torch.no_grad():
        for i in range(steps):
            ts_step = time.perf_counter()
            video = hold(video)
            video_t = video_ts[i].repeat(T)
            if first_frame is not None:
                video_t[0] = 0

            v_video, v_audio = seq.forward(model_forward, video, video_t, audio, audio_t=float(audio_ts[i]))

            dt_v = float(video_ts[i] - video_ts[i + 1])
            dt_a = float(audio_ts[i] - audio_ts[i + 1])
            if args.solver == "ab2" and prev_v_video is not None and prev_dt_v > 0.0 and prev_dt_a > 0.0:
                r_v = dt_v / prev_dt_v
                r_a = dt_a / prev_dt_a
                step_v = (1.0 + 0.5 * r_v) * v_video - (0.5 * r_v) * prev_v_video
                step_a = (1.0 + 0.5 * r_a) * v_audio - (0.5 * r_a) * prev_v_audio
            else:
                step_v = v_video
                step_a = v_audio

            video = hold(video - step_v * dt_v)
            audio = audio - step_a * dt_a
            if args.solver == "ab2":
                prev_v_video = v_video
                prev_v_audio = v_audio
                prev_dt_v = dt_v
                prev_dt_a = dt_a
            pg.barrier()
            if rank == 0:
                print(
                    f"[Stage B] step {i + 1:2d}/{steps} ({args.solver}) done in {time.perf_counter() - ts_step:.2f}s | "
                    f"peak_alloc={torch.cuda.max_memory_allocated(device)/(1024**3):.2f} GiB | "
                    f"MemAvail={mem_available_gib():.1f} GiB",
                    flush=True,
                )

    if rank == 0:
        print(f"[Stage B] Denoising finished in {time.perf_counter() - t_den:.1f}s (total {time.perf_counter() - t0:.1f}s)", flush=True)
        if attn_cfg.log_min_lse and model.lse_stats:
            worst_lse = min(v[0] for v in model.lse_stats.values())
            worst_gate = min(v[1] for v in model.lse_stats.values())
            print(f"[Stage B] LSE summary across {len(model.lse_stats)} layers: min_lse={worst_lse:.3f}, min_sink_gate={worst_gate:.6f}", flush=True)
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_out = out_path.with_suffix(".pt.tmp")
        torch.save({"video": video.cpu(), "audio": audio.cpu(), "meta": meta}, tmp_out)
        tmp_out.replace(out_path)
        print(f"[Stage B] Saved latents to {out_path}", flush=True)

    pg.barrier()


if __name__ == "__main__":
    main()
