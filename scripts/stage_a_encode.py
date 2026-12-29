#!/usr/bin/env python3
"""Stage A: Isolated Text + Media Condition Encoder for MAGI-2 on DGX Spark (UMA-safe).

Portions adapted from SandAI-org/MAGI-2. Copyright © 2026 SANDAI PTE. LIMITED. All rights reserved. Modified.

Runs in its own process (with transformers==5.17.0), encodes prompt + optional first-frame /
reference media into a standalone `.pt` condition file, and exits so unified memory
is returned to the OS before Stage B (4-node DiT) starts.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

# Avoid PyTorch 2.14 torch.compile guard crash in upstream Wan2.2 VAE encoder
torch._dynamo.config.disable = True
from PIL import Image

REPO_ROOT = str(Path(__file__).resolve().parents[1])
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
from magi2_spark.flash_attn_shim import ensure_flash_attn_installed  # noqa: E402

ensure_flash_attn_installed()

MAGI2_SRC = os.environ.get("MAGI2_SRC", "./third_party/MAGI-2")
if MAGI2_SRC not in sys.path:
    sys.path.insert(0, MAGI2_SRC)

from inference.common.magi2_config import Magi2Config, load_config  # noqa: E402
from inference.model.ear_vae import AudioVAE  # noqa: E402
from inference.model.text_encoder import (  # noqa: E402
    FEATURE_DIM,
    TRANSFORMERS_VERSION,
    JointTextEncoder,
)
from inference.model.vae2_2 import get_vae2_2  # noqa: E402
from inference.pipeline.pipeline import ASPECT_RATIOS, FRAME_RATES, SIZES, _vae_input, resizecrop  # noqa: E402
from inference.pipeline.references import (  # noqa: E402
    load_image,
    load_reference_audio,
    parse_groups,
    prepare_reference_image,
    prepare_reference_video,
    split_groups,
)


class UMASafeJointTextEncoder(JointTextEncoder):
    """Fast direct-CUDA safetensors loader for Qwen3.5-27B on unified memory (GB10).

    Avoids both the duplicate 52 GB `_host` CPU copy and slow `from_pretrained` per-tensor CPU staging,
    loading shards directly onto CUDA via `safe_open(..., device=str(device))`.
    """

    def __init__(self, model_path: str, device: torch.device | str) -> None:
        import transformers
        from safetensors import safe_open
        from transformers import AutoConfig, AutoProcessor, Qwen3_5Model

        if transformers.__version__ != TRANSFORMERS_VERSION:
            raise RuntimeError(
                f"the text encoder needs transformers=={TRANSFORMERS_VERSION}, found {transformers.__version__}"
            )
        self.device = torch.device(device)
        self.offload = False
        self._host = {}
        self.processor = AutoProcessor.from_pretrained(model_path, local_files_only=True)
        self.model = self._load_fast_cuda(model_path, AutoConfig, Qwen3_5Model, safe_open)
        text = self.model.config.text_config
        if text.num_hidden_layers != 64 or text.hidden_size != FEATURE_DIM:
            raise ValueError("the text encoder must be Qwen3.5-27B: 64 decoder layers of width 5120")
        self.model = self.model.eval().requires_grad_(False)

    def _load_fast_cuda(self, model_path: str, AutoConfig, Qwen3_5Model, safe_open):
        root = Path(model_path)
        index_path = root / "model.safetensors.index.json"
        if not index_path.is_file():
            return Qwen3_5Model.from_pretrained(
                model_path,
                dtype=torch.bfloat16,
                attn_implementation="sdpa",
                local_files_only=True,
            ).to(self.device)

        cfg = AutoConfig.from_pretrained(model_path, local_files_only=True)
        cfg._attn_implementation = "sdpa"
        if hasattr(cfg, "text_config"):
            cfg.text_config._attn_implementation = "sdpa"
        if hasattr(cfg, "vision_config"):
            cfg.vision_config._attn_implementation = "sdpa"

        with torch.device("meta"):
            model = Qwen3_5Model(cfg)

        # Materialize the tiny RoPE inv_freq buffers directly on device
        model.language_model.rotary_emb = type(model.language_model.rotary_emb)(
            config=cfg.text_config
        ).to(self.device)
        model.visual.rotary_pos_emb = type(model.visual.rotary_pos_emb)(
            config=cfg.vision_config
        ).to(self.device)

        weight_map: dict[str, str] = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
        by_shard: dict[str, list[str]] = {}
        for k, shard in weight_map.items():
            by_shard.setdefault(shard, []).append(k)

        param_shapes = {name: p.shape for name, p in model.named_parameters()}
        dev_str = str(self.device)
        loaded = 0
        for shard_name, keys in by_shard.items():
            with safe_open(str(root / shard_name), framework="pt", device=dev_str) as f:
                for raw_k in keys:
                    rel_k = raw_k[6:] if raw_k.startswith("model.") else raw_k
                    expected_shape = param_shapes.get(rel_k)
                    if expected_shape is None:
                        continue
                    t = f.get_tensor(raw_k)
                    if t.shape != expected_shape:
                        raise RuntimeError(
                            f"Shape mismatch for Qwen3.5-27B tensor {rel_k!r}: got {tuple(t.shape)}, expected {tuple(expected_shape)}"
                        )
                    if t.dtype != torch.bfloat16:
                        t = t.to(dtype=torch.bfloat16)
                    parts = rel_k.split(".")
                    obj = model
                    for p in parts[:-1]:
                        obj = getattr(obj, p)
                    setattr(obj, parts[-1], torch.nn.Parameter(t, requires_grad=False))
                    loaded += 1

        # Verify no meta parameters or buffers remain
        for name, p in list(model.named_parameters()) + list(model.named_buffers()):
            if p.is_meta:
                raise RuntimeError(f"Qwen3.5-27B tensor {name!r} remained on meta device after fast load")
        if loaded != len(param_shapes):
            raise RuntimeError(f"Expected {len(param_shapes)} params, loaded {loaded}")
        return model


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


def main() -> None:
    parser = argparse.ArgumentParser(description="MAGI-2 Stage A: UMA-safe condition encoder")
    parser.add_argument("--config", default=f"{MAGI2_SRC}/configs/magi2.json")
    parser.add_argument("--prompt", default=None)
    parser.add_argument("--prompt-file", default=None)
    parser.add_argument("--prompt-stdin", action="store_true", help="Read prompt from stdin (leaves no trace in ps/cmdline)")
    parser.add_argument("--no-save-prompt", action="store_true", help="Omit prompt text from saved .pt metadata")
    parser.add_argument("--image", default=None)
    parser.add_argument("--reference-groups", default="[]")
    parser.add_argument("--seconds", type=float, default=5.0)
    parser.add_argument("--resolution", choices=[*EXTRA_SIZES, *SIZES], default="540p")
    parser.add_argument("--aspect-ratio", choices=list(ASPECT_RATIOS), default="16:9")
    parser.add_argument("--fps", type=float, choices=list(FRAME_RATES), default=12.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", required=True, help="Path to save encoded conditions .pt")
    parser.add_argument("--txt-model-path", default="./models/Qwen3.5-27B")
    parser.add_argument("--vae-model-path", default="./models/Wan2.2-TI2V-5B/Wan2.2_VAE.pth")
    parser.add_argument("--audio-vae-path", default="./models/EAR_VAE")
    parser.add_argument(
        "--audio-stats-path",
        default="./models/MAGI-2-EXL3-6.13bpw/audio_latent_stats.safetensors",
    )
    args = parser.parse_args()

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
    images, videos, audios, parents = split_groups(groups)
    width, height = _resolve_size(args.resolution, args.aspect_ratio)

    device = torch.device("cuda:0")
    # Guard against UMA freeze on GB10
    torch.cuda.set_per_process_memory_fraction(0.85, device)

    t0 = time.perf_counter()
    print(f"[Stage A] Loading Qwen3.5-27B from {args.txt_model_path} ...", flush=True)
    te = UMASafeJointTextEncoder(args.txt_model_path, device)
    print(f"[Stage A] Loaded Qwen3.5-27B in {time.perf_counter() - t0:.1f}s", flush=True)

    t1 = time.perf_counter()
    text_feat = te.encode(prompt, groups).cpu()
    print(f"[Stage A] Encoded text features {tuple(text_feat.shape)} in {time.perf_counter() - t1:.2f}s", flush=True)

    # Free Qwen3.5-27B completely before optional VAE encoding
    del te
    gc.collect()
    torch.cuda.empty_cache()

    first_frame = None
    ref_images = []
    ref_videos = []
    ref_audios = []

    if args.image is not None or images or videos:
        print(f"[Stage A] Loading Wan2.2 VAE from {args.vae_model_path} ...", flush=True)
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
        print(f"[Stage A] Loading EAR_VAE from {args.audio_vae_path} ...", flush=True)
        audio_vae = AudioVAE(args.audio_vae_path, args.audio_stats_path, device)
        own_track = [p >= 0 and path == videos[p] for path, p in zip(audios, parents)]
        with torch.no_grad():
            for path, own in zip(audios, own_track):
                wav = torch.from_numpy(load_reference_audio(path, own_track=own))
                ref_audios.append(audio_vae.encode(wav).cpu())
        del audio_vae
        gc.collect()
        torch.cuda.empty_cache()

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "text": text_feat,
        "audio_parents": parents,
        "first_frame": first_frame,
        "ref_images": ref_images,
        "ref_videos": ref_videos,
        "ref_audios": ref_audios,
        "meta": {
            "prompt": "" if args.no_save_prompt else prompt,
            "seconds": args.seconds,
            "resolution": args.resolution,
            "aspect_ratio": args.aspect_ratio,
            "fps": args.fps,
            "seed": args.seed,
            "width": width,
            "height": height,
        },
    }
    tmp_out = out_path.with_suffix(".pt.tmp")
    torch.save(payload, tmp_out)
    tmp_out.replace(out_path)
    print(f"[Stage A] Saved conditions to {out_path} ({out_path.stat().st_size / 1e6:.2f} MB), total {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
