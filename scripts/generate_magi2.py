#!/usr/bin/env python3
"""Unified 4-node MAGI-2 NVFP4 + Qwen3.5-27B (TP=4) Memory-Resident Generator.

Portions adapted from SandAI-org/MAGI-2. Copyright © 2026 SANDAI PTE. LIMITED. All rights reserved. Modified.

Co-locates BOTH models in 4x DGX Spark unified memory (~86.3 GiB/node total):
  - MAGI-2 NVFP4 DiT (4-rank MoE + sharded BF16 Dense): ~73.4 GiB/node
  - Qwen3.5-27B Text Encoder (TP=4 BF16 weights)      : ~12.9 GiB/node

Runs full T2V / I2V / Ref2VA end-to-end (Text+Media encode -> 4-node DiT denoise -> VAE decode)
in a single 4-node invocation without unloading or reloading between stages.
"""

from __future__ import annotations

import argparse
import gc
import io
import json
import os
import sys
import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch

# Avoid PyTorch 2.14 torch.compile guard crash in upstream Wan2.2 VAE encoder
torch._dynamo.config.disable = True
from PIL import Image

REPO_ROOT = str(Path(__file__).resolve().parents[1])
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from magi2_spark.attention import AttnRuntimeConfig  # noqa: E402
from magi2_spark.flash_attn_shim import ensure_flash_attn_installed  # noqa: E402
from magi2_spark.model import SparkMagi2Transformer  # noqa: E402
from magi2_spark.qwen35_tp import TP4JointTextEncoder  # noqa: E402
from magi2_spark.roce_parallel import RoCEParallelGroup  # noqa: E402

ensure_flash_attn_installed()

MAGI2_SRC = os.environ.get("MAGI2_SRC", "./third_party/MAGI-2")
if MAGI2_SRC not in sys.path:
    sys.path.insert(0, MAGI2_SRC)

from inference.common.magi2_config import load_config  # noqa: E402
from inference.model.ear_vae import AudioVAE  # noqa: E402
from inference.model.turbo_vaed import get_turbo_vaed  # noqa: E402
from inference.model.vae2_2 import get_vae2_2  # noqa: E402
from inference.pipeline.data_proxy import References, Sequence  # noqa: E402
from inference.pipeline.pipeline import (  # noqa: E402
    ASPECT_RATIOS,
    FRAME_RATES,
    SIZES,
    _DECODE_CHUNK,
    _shift,
    _vae_input,
    latent_lengths,
    resizecrop,
    sample_noise,
    save_video,
    tail_frames,
)
from inference.pipeline.references import (  # noqa: E402
    load_image,
    load_reference_audio,
    parse_groups,
    prepare_reference_image,
    prepare_reference_video,
    split_groups,
)

EXTRA_SIZES = {
    "480p": {
        "16:9": (832, 480),
        "9:16": (480, 832),
        "4:3": (736, 544),
        "3:4": (544, 736),
        "1:1": (640, 640),
        "21:9": (1024, 432),
    },
}


def _resolve_size(resolution: str, aspect_ratio: str) -> tuple[int, int]:
    if resolution in SIZES:
        return SIZES[resolution][aspect_ratio]
    return EXTRA_SIZES[resolution][aspect_ratio]


def mem_available_gib() -> float:
    with open("/proc/meminfo", encoding="utf-8") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / (1024 * 1024)
    return -1.0


def _encode_media_rank0(
    args,
    groups: list[dict],
    width: int,
    height: int,
    device: torch.device,
) -> dict:
    images, videos, audios, parents = split_groups(groups)
    first_frame = None
    ref_images = []
    ref_videos = []
    ref_audios = []

    if args.image is not None or images or videos:
        vae = get_vae2_2(args.vae_model_path, device, weight_dtype=torch.float32)
        with torch.no_grad():
            if args.image is not None:
                img = resizecrop(load_image(args.image), height, width).resize((width, height), Image.Resampling.LANCZOS)
                pixels = torch.from_numpy(np.asarray(img).astype(np.float32) / 255.0).permute(2, 0, 1)
                pixels = (2.0 * pixels - 1.0).to(device, torch.bfloat16)
                first_frame = vae.encode(pixels[None, :, None].float())[0].cpu()
            for p in images:
                ref_images.append(vae.encode(_vae_input(prepare_reference_image(p), device))[0].cpu())
            for p in videos:
                ref_videos.append(vae.encode(_vae_input(prepare_reference_video(p), device))[0].cpu())
        del vae
        gc.collect()
        torch.cuda.empty_cache()

    if audios:
        audio_vae = AudioVAE(args.audio_vae_path, args.audio_stats_path, device)
        own_track = [p >= 0 and path == videos[p] for path, p in zip(audios, parents)]
        with torch.no_grad():
            for path, own in zip(audios, own_track):
                wav = torch.from_numpy(load_reference_audio(path, own_track=own))
                ref_audios.append(audio_vae.encode(wav).cpu())
        del audio_vae
        gc.collect()
        torch.cuda.empty_cache()

    return {
        "audio_parents": parents,
        "first_frame": first_frame,
        "ref_images": ref_images,
        "ref_videos": ref_videos,
        "ref_audios": ref_audios,
    }


def _decode_rank0(
    video_latent: torch.Tensor,
    audio_latent: torch.Tensor,
    fps: float,
    args,
    device: torch.device,
) -> None:
    t0 = time.perf_counter()
    tail = tail_frames(fps)
    with torch.no_grad():
        if args.decoder == "turbo":
            print(f"[Decode] Video via TurboVAED {tuple(video_latent.shape)} ...", flush=True)
            turbo_vae = get_turbo_vaed(args.turbo_vae_path, device, torch.bfloat16)
            video = turbo_vae.decode(video_latent[None].to(device, torch.bfloat16))[0]
            del turbo_vae
        else:
            print(f"[Decode] Video via Wan2.2 VAE {tuple(video_latent.shape)} ...", flush=True)
            vae = get_vae2_2(args.vae_model_path, device, weight_dtype=torch.float32)
            video = vae.decode(video_latent[None].to(device, torch.float32))[0]
            del vae

        chunks = []
        for start in range(0, video.shape[1], _DECODE_CHUNK):
            chunk = video[:, start : start + _DECODE_CHUNK].float().mul(0.5).add(0.5).clamp(0, 1).mul(255)
            chunks.append(chunk.permute(1, 2, 3, 0).to(torch.uint8).cpu())
        del video
        gc.collect()
        torch.cuda.empty_cache()
        frames = torch.cat(chunks + [chunks[-1][-1:]] * tail).numpy()

        print(f"[Decode] Audio via EAR_VAE {tuple(audio_latent.shape)} ...", flush=True)
        audio_vae = AudioVAE(args.audio_vae_path, args.audio_stats_path, device)
        waveform = audio_vae.decode(audio_latent.to(device)).T.float().cpu().numpy()
        sr = audio_vae.sample_rate
        del audio_vae
        gc.collect()
        torch.cuda.empty_cache()

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_video(str(out_path), frames, fps, waveform, sr)
    print(f"[Decode] Saved {out_path} in {time.perf_counter() - t0:.1f}s", flush=True)


def run_generation(
    args,
    cfg,
    model: SparkMagi2Transformer,
    te: TP4JointTextEncoder,
    pg: RoCEParallelGroup,
    attn_cfg: AttnRuntimeConfig,
    device: torch.device,
    prompt: Optional[str],
    groups: list[dict],
    media: dict,
) -> Optional[tuple[torch.Tensor, torch.Tensor, float]]:
    rank = pg.rank
    ec = cfg.evaluation_config
    width, height = _resolve_size(args.resolution, args.aspect_ratio)

    # 1. 4-node TP=4 Qwen3.5-27B text+reference encoding (all ranks get identical text_feat)
    t_enc = time.perf_counter()
    text_feat = te.encode(prompt, groups)
    pg.barrier()
    if rank == 0:
        print(f"[Encode] Qwen3.5-27B TP=4 encoded {tuple(text_feat.shape)} in {time.perf_counter() - t_enc:.2f}s", flush=True)

    # 2. 4-node MAGI-2 NVFP4 DiT denoising
    seconds = float(args.seconds)
    fps = float(args.fps)
    seed = int(args.seed)
    steps = args.steps if args.steps is not None else ec.num_inference_steps

    T, A = latent_lengths(seconds, fps, ec.vae_stride[0])
    grid_shape = (T, height // ec.vae_stride[1], width // ec.vae_stride[2])
    video_tokens = grid_shape[0] * grid_shape[1] * grid_shape[2]
    audio_end_token = video_tokens + A

    # Patch upstream parallel helpers so Sequence pads to our 4-rank world_size
    import inference.infra.parallel as magi_par
    magi_par.world_size = lambda: pg.world_size
    magi_par.rank = lambda: pg.rank

    refs = References(
        audios=[t.to(device) for t in media["ref_audios"]],
        images=[t.to(device) for t in media["ref_images"]],
        videos=[t.to(device) for t in media["ref_videos"]],
        audio_parents=media["audio_parents"],
    )
    seq = Sequence(
        ec.data_proxy_config,
        grid=grid_shape,
        fps=fps,
        stride=ec.vae_stride[0],
        audio_len=A,
        text=text_feat.to(device),
        refs=refs,
        device=device,
    )
    video = sample_noise((1, ec.z_dim, *grid_shape), seed=seed, stream="base_video", device=device)[0]
    audio = sample_noise((1, A, 64), seed=seed, stream="base_audio", device=device)[0]
    first_frame = None if media["first_frame"] is None else media["first_frame"].to(device)
    del media, refs

    def hold(v: torch.Tensor) -> torch.Tensor:
        return v if first_frame is None else torch.cat([first_frame.to(v), v[:, 1:]], dim=1)

    video = hold(video)

    schedule = torch.linspace(1.0, 0.0, steps + 1, dtype=torch.float32)
    video_ts, audio_ts = _shift(schedule, ec.shift), _shift(schedule, ec.audio_shift)

    if rank == 0:
        print(
            f"[Denoise] {width}x{height} {fps}fps {seconds}s | grid={grid_shape} | steps={steps} solver={args.solver} attn={attn_cfg.backend} | "
            f"video_tok={video_tokens}, audio_tok={A}, total_valid={seq.valid} | "
            f"MemAvail={mem_available_gib():.1f} GiB",
            flush=True,
        )

    cur_step = [0]

    def _model_forward(*fwd_args):
        return model(
            *fwd_args,
            video_tokens=video_tokens,
            audio_end_token=audio_end_token,
            step_idx=cur_step[0],
        )

    torch.cuda.reset_peak_memory_stats(device)
    t_den = time.perf_counter()
    prev_v_video: Optional[torch.Tensor] = None
    prev_v_audio: Optional[torch.Tensor] = None
    prev_dt_v: float = 0.0
    prev_dt_a: float = 0.0
    with torch.no_grad():
        for i in range(steps):
            cur_step[0] = i
            ts_step = time.perf_counter()
            video_t_arg = torch.full((T,), float(video_ts[i]), device=device, dtype=torch.float32)
            if first_frame is not None:
                video_t_arg[0] = 0.0

            v_video, v_audio = seq.forward(
                _model_forward,
                video,
                video_t_arg,
                audio,
                audio_t=float(audio_ts[i]),
            )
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
                    f"[Denoise] step {i + 1:2d}/{steps} ({args.solver}) done in {time.perf_counter() - ts_step:.2f}s | "
                    f"peak_alloc={torch.cuda.max_memory_allocated(device)/(1024**3):.2f} GiB | "
                    f"MemAvail={mem_available_gib():.1f} GiB",
                    flush=True,
                )

    result: Optional[tuple[torch.Tensor, torch.Tensor, float]] = None
    if rank == 0:
        print(f"[Denoise] Finished in {time.perf_counter() - t_den:.1f}s", flush=True)
        if attn_cfg.log_min_lse and model.lse_stats:
            worst_lse = min(v[0] for v in model.lse_stats.values())
            worst_gate = min(v[1] for v in model.lse_stats.values())
            print(
                f"[Denoise] LSE summary across {len(model.lse_stats)} layers: "
                f"min_lse={worst_lse:.3f}, min_sink_gate={worst_gate:.6f}",
                flush=True,
            )
        video_cpu = video.cpu()
        audio_cpu = audio.cpu()
        if args.save_latents:
            lp = Path(args.save_latents)
            lp.parent.mkdir(parents=True, exist_ok=True)
            tmp_l = lp.with_suffix(".pt.tmp")
            torch.save({"video": video_cpu, "audio": audio_cpu, "meta": {"fps": fps, "seed": seed}}, tmp_l)
            tmp_l.replace(lp)
            print(f"[Denoise] Saved latents to {lp}", flush=True)
        result = (video_cpu, audio_cpu, fps)

    pg.barrier()
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="MAGI-2 Unified 4-Node NVFP4 + Qwen3.5-27B TP=4 Generator")
    parser.add_argument("--config", default=f"{MAGI2_SRC}/configs/magi2.json")
    parser.add_argument("--ckpt-dir", default="./models/MAGI-2-NVFP4-local")
    parser.add_argument("--txt-model-path", default="./models/Qwen3.5-27B-TP4")
    parser.add_argument("--turbo-vae-path", default="./models/MAGI-2-TurboVAED")
    parser.add_argument("--vae-model-path", default="./models/Wan2.2-TI2V-5B/Wan2.2_VAE.pth")
    parser.add_argument("--audio-vae-path", default="./models/EAR_VAE")
    parser.add_argument("--audio-stats-path", default=None)
    parser.add_argument("--decoder", choices=["turbo", "wan"], default="turbo")
    parser.add_argument("--prompt", default=None)
    parser.add_argument("--prompt-file", default=None)
    parser.add_argument("--prompt-stdin", action="store_true")
    parser.add_argument("--image", default=None)
    parser.add_argument("--reference-groups", default="[]")
    parser.add_argument("--seconds", type=float, default=5.0)
    parser.add_argument(
        "--resolution",
        choices=[*EXTRA_SIZES, *SIZES],
        default=os.environ.get("MAGI2_RESOLUTION", "720p"),
    )
    parser.add_argument("--aspect-ratio", choices=list(ASPECT_RATIOS), default="16:9")
    parser.add_argument("--fps", type=float, choices=list(FRAME_RATES), default=12.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--steps",
        type=int,
        default=int(os.environ["MAGI2_STEPS"]) if os.environ.get("MAGI2_STEPS", "").strip() else None,
    )
    parser.add_argument(
        "--solver",
        choices=["euler", "ab2"],
        default=os.environ.get("MAGI2_SOLVER", "euler").lower(),
    )
    parser.add_argument("--output", default=None, help="Optional direct output .mp4 path (prefer --save-latents + isolated stage_c_decode.py on UMA)")
    parser.add_argument("--save-latents", default=None, help="Path to save latents .pt on rank 0")
    parser.add_argument("--no-compile", action="store_true")
    parser.add_argument("--mem-fraction", type=float, default=0.86)
    args = parser.parse_args()

    if args.steps is not None and args.steps <= 0:
        raise ValueError(f"--steps must be a positive integer (got {args.steps})")
    if not args.output and not args.save_latents:
        raise ValueError("Provide --save-latents and/or --output")
    if args.audio_stats_path is None:
        args.audio_stats_path = str(Path(args.ckpt_dir) / "audio_latent_stats.safetensors")

    rank = int(os.environ["RANK"])
    master = os.environ.get("MASTER_ADDR")
    if not master:
        raise RuntimeError("MASTER_ADDR environment variable must be set (see configs/cluster.env.example)")
    port = int(os.environ.get("MASTER_PORT", "29580"))
    device = torch.device("cuda:0")
    torch.cuda.set_per_process_memory_fraction(args.mem_fraction, device)

    cfg = load_config(args.config)
    attn_cfg = AttnRuntimeConfig.from_env()
    width, height = _resolve_size(args.resolution, args.aspect_ratio)

    t0 = time.perf_counter()

    # Resolve prompt & encode any optional I2V/Ref2VA media BEFORE loading 86 GiB co-resident models (UMA-safe)
    prompt: Optional[str] = None
    groups: list[dict] = []
    raw_media: Optional[bytes] = None
    if rank == 0:
        if args.prompt_stdin:
            prompt = sys.stdin.read().strip()
        elif args.prompt is not None:
            prompt = args.prompt
        elif args.prompt_file is not None:
            prompt = Path(args.prompt_file).read_text(encoding="utf-8").strip()
        else:
            raise ValueError("Provide --prompt, --prompt-file, or --prompt-stdin")
        if not prompt:
            raise ValueError("Prompt must not be empty")
        raw_groups = args.reference_groups
        if isinstance(raw_groups, str) and os.path.isfile(raw_groups):
            groups = parse_groups(json.loads(Path(raw_groups).read_text(encoding="utf-8")))
        else:
            groups = parse_groups(json.loads(raw_groups) if isinstance(raw_groups, str) else raw_groups)
        media_r0 = _encode_media_rank0(args, groups, width, height, device)
        buf = io.BytesIO()
        torch.save(media_r0, buf)
        raw_media = buf.getvalue()
        del media_r0, buf

    pg = RoCEParallelGroup(rank=rank, master_addr=master, master_port=port)
    latents_out: Optional[tuple[torch.Tensor, torch.Tensor, float]] = None
    te = None
    model = None
    try:
        if rank == 0:
            moe_mode = (
                f"w4a4(warmup={os.environ.get('MAGI2_MOE_W4A4_WARMUP_STEPS', '2')})"
                if os.environ.get("MAGI2_MOE_W4A4", "1") == "1"
                else "w4a16"
            )
            print(
                f"[Init] Comm ready (comm={pg.backend}) | res={args.resolution} ({width}x{height}) "
                f"attn={attn_cfg.backend} moe={moe_mode} solver={args.solver} | "
                f"MemAvail={mem_available_gib():.1f} GiB",
                flush=True,
            )

        raw_media = pg.broadcast_bytes_from_rank0(raw_media, device)
        media = torch.load(io.BytesIO(raw_media), map_location="cpu", weights_only=True)
        del raw_media

        # Load Qwen3.5-27B TP=4 (~12.8 GiB/rank) + MAGI-2 NVFP4 DiT (~72.4 GiB/rank) co-resident
        t_q = time.perf_counter()
        te = TP4JointTextEncoder(args.txt_model_path, pg, device)
        pg.barrier()
        if rank == 0:
            print(
                f"[Init] Loaded Qwen3.5-27B TP=4 in {time.perf_counter() - t_q:.1f}s | "
                f"CUDA alloc={torch.cuda.memory_allocated(device)/(1024**3):.2f} GiB",
                flush=True,
            )

        t_m = time.perf_counter()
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
            print(
                f"[Init] Loaded MAGI-2 NVFP4 DiT in {time.perf_counter() - t_m:.1f}s | "
                f"Co-resident CUDA alloc={torch.cuda.memory_allocated(device)/(1024**3):.2f} GiB, "
                f"MemAvail={mem_available_gib():.1f} GiB",
                flush=True,
            )

        latents_out = run_generation(args, cfg, model, te, pg, attn_cfg, device, prompt, groups, media)
    finally:
        # Release all co-resident weights & RoCE buffers before optional in-process decode
        del model, te
        pg.close()
        gc.collect()
        torch.cuda.empty_cache()

    if rank == 0 and args.output and latents_out is not None:
        v_cpu, a_cpu, fps = latents_out
        _decode_rank0(v_cpu, a_cpu, fps, args, device)
    if rank == 0:
        print(f"[Done] Total end-to-end time: {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
