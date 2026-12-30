"""Layer-wise BF16 weight sharding for MAGI-2 Dense & Attention parameters.

Each rank keeps only 1/4 of every layer's BF16 Dense/Attention weights packed into a flat uint8 shard.
Right before running layer `L`, all 4 ranks run a single zero-copy RoCE `all_gather`
(~24 ms for a 730 MiB BF16 MoE layer) into a shared reusable work buffer (double-buffered for
async prefetch) and bind layer parameter views directly into that buffer.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import torch
import torch.nn as nn


@dataclass(frozen=True)
class TensorSliceMeta:
    name: str
    shape: tuple[int, ...]
    dtype: torch.dtype
    offset_bytes: int
    nbytes: int


_DTYPE_TO_STR = {
    torch.bfloat16: "bfloat16",
    torch.float16: "float16",
    torch.float32: "float32",
    torch.uint8: "uint8",
}
_STR_TO_DTYPE = {v: k for k, v in _DTYPE_TO_STR.items()}


class LayerWeightShard:
    """Holds one layer's 1/4 shard of flat-packed Dense/Attention weights."""

    def __init__(
        self,
        layer_idx: int,
        local_shard_u8: torch.Tensor,
        total_padded_bytes: int,
        metas: list[TensorSliceMeta],
    ) -> None:
        self.layer_idx = layer_idx
        self.local_shard_u8 = local_shard_u8  # 1D uint8 on CUDA, length = total_padded_bytes // 4
        self.total_padded_bytes = total_padded_bytes
        self.metas = metas

    def to_meta_dict(self) -> dict:
        return {
            "layer_idx": self.layer_idx,
            "total_padded_bytes": self.total_padded_bytes,
            "metas": [
                {
                    "name": m.name,
                    "shape": list(m.shape),
                    "dtype": _DTYPE_TO_STR[m.dtype],
                    "offset_bytes": m.offset_bytes,
                    "nbytes": m.nbytes,
                }
                for m in self.metas
            ],
        }

    @staticmethod
    def from_prepacked(local_shard_u8: torch.Tensor, meta_dict: dict, world_size: int = 4) -> "LayerWeightShard":
        total_padded = int(meta_dict["total_padded_bytes"])
        if local_shard_u8.dtype != torch.uint8 or local_shard_u8.ndim != 1:
            raise RuntimeError(f"Invalid prepacked shard tensor: {local_shard_u8.dtype} {tuple(local_shard_u8.shape)}")
        if local_shard_u8.numel() * world_size != total_padded:
            raise RuntimeError(
                f"Prepacked shard size mismatch for layer {meta_dict['layer_idx']}: "
                f"{local_shard_u8.numel()} * {world_size} != {total_padded}"
            )
        metas = [
            TensorSliceMeta(
                name=m["name"],
                shape=tuple(m["shape"]),
                dtype=_STR_TO_DTYPE[m["dtype"]],
                offset_bytes=int(m["offset_bytes"]),
                nbytes=int(m["nbytes"]),
            )
            for m in meta_dict["metas"]
        ]
        return LayerWeightShard(
            layer_idx=int(meta_dict["layer_idx"]),
            local_shard_u8=local_shard_u8.contiguous(),
            total_padded_bytes=total_padded,
            metas=metas,
        )

    @staticmethod
    def pack_from_state_dict(
        layer_idx: int,
        tensors: dict[str, torch.Tensor],
        rank: int,
        world_size: int = 4,
        device: torch.device | str = "cuda",
    ) -> "LayerWeightShard":
        """Pack a layer's Dense/Attention tensors into a flat 4-way shard and keep only `rank`'s slice."""
        metas: list[TensorSliceMeta] = []
        offset = 0
        ordered_items = sorted(tensors.items(), key=lambda kv: kv[0])
        for name, t in ordered_items:
            t_c = t.contiguous()
            # 64-byte align each tensor start so CUDA tensor views are aligned
            offset = (offset + 63) & ~63
            nb = t_c.numel() * t_c.element_size()
            metas.append(TensorSliceMeta(name=name, shape=tuple(t_c.shape), dtype=t_c.dtype, offset_bytes=offset, nbytes=nb))
            offset += nb

        # Pad total to multiple of (world_size * 64) bytes so each rank's shard is 64B-aligned
        align_unit = world_size * 64
        total_padded = ((offset + align_unit - 1) // align_unit) * align_unit
        shard_bytes = total_padded // world_size

        # Materialize only this rank's slice [r_start, r_end) directly on target device
        r_start = rank * shard_bytes
        r_end = r_start + shard_bytes
        target_dev = torch.device(device)
        local_u8 = torch.zeros(shard_bytes, dtype=torch.uint8, device=target_dev)

        for meta in metas:
            t_s = meta.offset_bytes
            t_e = t_s + meta.nbytes
            ov_s = max(t_s, r_start)
            ov_e = min(t_e, r_end)
            if ov_e > ov_s:
                t_src = tensors[meta.name]
                if not t_src.is_contiguous():
                    t_src = t_src.contiguous()
                src_u8 = t_src.view(torch.uint8).reshape(-1)
                slice_u8 = src_u8[ov_s - t_s : ov_e - t_s]
                if slice_u8.device != target_dev:
                    slice_u8 = slice_u8.to(device=target_dev)
                local_u8[ov_s - r_start : ov_e - r_start].copy_(slice_u8)

        return LayerWeightShard(
            layer_idx=layer_idx,
            local_shard_u8=local_u8,
            total_padded_bytes=total_padded,
            metas=metas,
        )

    def materialize_into(
        self,
        parallel_group,
        work_buf_u8: torch.Tensor,
        copy_stream: torch.cuda.Stream | None = None,
    ) -> dict[str, torch.Tensor]:
        """All-gather this layer's shard into `work_buf_u8` and return zero-copy tensor views."""
        shard_bytes = self.local_shard_u8.numel()
        ws = parallel_group.world_size
        total = shard_bytes * ws
        assert work_buf_u8.numel() >= total, (
            f"Shared work buffer too small ({work_buf_u8.numel()} B < {total} B for layer {self.layer_idx})"
        )
        out_2d = work_buf_u8[:total].view(ws, shard_bytes)
        parallel_group.all_gather_flat_into(self.local_shard_u8, out_2d, copy_stream=copy_stream)
        flat = work_buf_u8[:total]

        views: dict[str, torch.Tensor] = {}
        for m in self.metas:
            views[m.name] = flat[m.offset_bytes : m.offset_bytes + m.nbytes].view(m.dtype).view(m.shape)
        return views


def bind_layer_weights(module: nn.Module, views: dict[str, torch.Tensor], prefix: str = "") -> None:
    """Point module parameters/buffers directly at gathered zero-copy views."""
    for full_name, view in views.items():
        rel = full_name[len(prefix) :] if prefix and full_name.startswith(prefix) else full_name
        parts = rel.split(".")
        obj = module
        for p in parts[:-1]:
            obj = getattr(obj, p)
        attr = parts[-1]
        cur = getattr(obj, attr)
        if isinstance(cur, nn.Parameter):
            setattr(obj, attr, nn.Parameter(view, requires_grad=False))
        else:
            setattr(obj, attr, view)
