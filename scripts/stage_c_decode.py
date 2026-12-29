#!/usr/bin/env python3
"""Stage C: Isolated Video + Audio VAE Decoder for MAGI-2 on DGX Spark (UMA-safe).

Portions adapted from SandAI-org/MAGI-2. Copyright © 2026 SANDAI PTE. LIMITED. All rights reserved. Modified.

Loads latents produced by Stage B (4-node DiT), decodes video with TurboVAED (or Wan2.2 VAE)
and audio with EAR_VAE, writes MP4 (H.264 + AAC 44.1 kHz), and exits cleanly.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import torch

REPO_ROOT = str(Path(__file__).resolve().parents[1])
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
from magi2_spark.flash_attn_shim import ensure_flash_attn_installed  # noqa: E402

ensure_flash_attn_installed()

MAGI2_SRC = os.environ.get("MAGI2_SRC", "./third_party/MAGI-2")
if MAGI2_SRC not in sys.path:
    sys.path.insert(0, MAGI2_SRC)

from inference.model.ear_vae import AudioVAE  # noqa: E402
from inference.model.turbo_vaed import get_turbo_vaed  # noqa: E402
from inference.model.vae2_2 import get_vae2_2  # noqa: E402
from inference.pipeline.pipeline import _DECODE_CHUNK, save_video, tail_frames  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="MAGI-2 Stage C: Isolated VAE decoder")
    parser.add_argument("--latents", required=True, help="Path to Stage B output latents .pt")
    parser.add_argument("--output", required=True, help="Output .mp4 path")
    parser.add_argument("--decoder", choices=["turbo", "wan"], default="turbo")
    parser.add_argument("--turbo-vae-path", default="./models/MAGI-2-TurboVAED")
    parser.add_argument("--vae-model-path", default="./models/Wan2.2-TI2V-5B/Wan2.2_VAE.pth")
    parser.add_argument("--audio-vae-path", default="./models/EAR_VAE")
    parser.add_argument(
        "--audio-stats-path",
        default="./models/MAGI-2-EXL3-6.13bpw/audio_latent_stats.safetensors",
    )
    args = parser.parse_args()

    t0 = time.perf_counter()
    device = torch.device("cuda:0")
    torch.cuda.set_per_process_memory_fraction(0.85, device)

    data = torch.load(args.latents, map_location="cpu", weights_only=False)
    video_latent = data["video"]
    audio_latent = data["audio"]
    fps = float(data["meta"]["fps"])
    tail = tail_frames(fps)

    with torch.no_grad():
        if args.decoder == "turbo":
            print(f"[Stage C] Decoding video with TurboVAED {tuple(video_latent.shape)} ...", flush=True)
            turbo_vae = get_turbo_vaed(args.turbo_vae_path, device, torch.bfloat16)
            video = turbo_vae.decode(video_latent[None].to(device, torch.bfloat16))[0]
            del turbo_vae
        else:
            torch._dynamo.config.disable = True
            print(f"[Stage C] Decoding video with Wan2.2 VAE {tuple(video_latent.shape)} ...", flush=True)
            vae = get_vae2_2(args.vae_model_path, device, weight_dtype=torch.float32)
            video = vae.decode(video_latent[None].to(device, torch.float32))[0]
            del vae

        chunks = []
        for start in range(0, video.shape[1], _DECODE_CHUNK):
            chunk = video[:, start : start + _DECODE_CHUNK].float().mul(0.5).add(0.5).clamp(0, 1).mul(255)
            chunks.append(chunk.permute(1, 2, 3, 0).to(torch.uint8).cpu())
        del video
        torch.cuda.empty_cache()
        frames = torch.cat(chunks + [chunks[-1][-1:]] * tail).numpy()
        print(f"[Stage C] Video decoded: {frames.shape} in {time.perf_counter() - t0:.1f}s", flush=True)

        t1 = time.perf_counter()
        print(f"[Stage C] Decoding audio with EAR_VAE {tuple(audio_latent.shape)} ...", flush=True)
        audio_vae = AudioVAE(args.audio_vae_path, args.audio_stats_path, device)
        waveform = audio_vae.decode(audio_latent.to(device)).T.float().cpu().numpy()
        sr = audio_vae.sample_rate
        del audio_vae
        print(f"[Stage C] Audio decoded: {waveform.shape} @ {sr}Hz in {time.perf_counter() - t1:.1f}s", flush=True)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_video(str(out_path), frames, fps, waveform, sr)
    print(f"[Stage C] Saved {out_path} in total {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
