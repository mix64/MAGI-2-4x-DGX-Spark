"""4-node collective communication backend for MAGI-2 on 4x DGX Spark (or any 4-GPU setup).

Supports two backends controlled by `MAGI2_COMM_BACKEND` (default: `auto`):
  - `spark_ring`: External direct `libibverbs` zero-copy RoCE ring (`SparkRing` from `SPARK_RING_DIR`)
    with RDMA double-buffered async weight All-Gather and 2-way NIC-only MoE pipelining.
  - `nccl`: Standard PyTorch `torch.distributed` (NCCL) fallback — works out of the box on any
    4-GPU / 4-node PyTorch environment without external RoCE libraries.

When `MAGI2_COMM_BACKEND=auto`, uses `SparkRing` if `SPARK_RING_DIR` is set and importable,
otherwise falls back cleanly to `torch.distributed` (NCCL).

Provides drop-in equivalents for MAGI-2's `inference.infra.parallel`:
  - `seq_to_head(x)`              : [s, H, ...] -> [4*s, H/4, ...]
  - `head_to_seq(x)`              : [4*s, h, ...] -> [s, 4*h, ...]
  - `gather_rows(x)`              : [s, ...] -> [4*s, ...]
  - `all_gather_flat_into(s, out)`: layer-wise Dense/Attention weight All-Gather
"""

from __future__ import annotations

import os
import sys
from typing import Optional

import torch
import torch.distributed as dist


def _align64(n: int) -> int:
    return (n + 63) & ~63


class RoCEParallelGroup:
    """4-rank collective engine (`SparkRing` zero-copy RoCE with `torch.distributed` NCCL fallback)."""

    WORLD_SIZE = 4

    def __init__(
        self,
        rank: int,
        master_addr: str,
        master_port: int = 29580,
        hcas_prev: tuple[str, str] = ("rocep1s0f0", "roceP2p1s0f0"),
        hcas_next: tuple[str, str] = ("rocep1s0f1", "roceP2p1s0f1"),
        ag_mb: int = 1400,
        a2a_mb: int = 512,
        spark_ring_dir: Optional[str] = None,
        backend: Optional[str] = None,
    ) -> None:
        self.rank = rank
        self.world_size = self.WORLD_SIZE
        self._native = None
        self.ring = None
        self._owns_pg = False

        mode = (backend or os.environ.get("MAGI2_COMM_BACKEND", "auto")).strip().lower()
        ring_dir = (spark_ring_dir if spark_ring_dir is not None else os.environ.get("SPARK_RING_DIR", "")).strip()

        use_spark_ring = False
        native_mod = None
        if mode == "spark_ring":
            if not ring_dir:
                raise RuntimeError("MAGI2_COMM_BACKEND=spark_ring requested, but SPARK_RING_DIR is not set")
            if ring_dir not in sys.path:
                sys.path.insert(0, ring_dir)
            import native as native_mod  # noqa: E402
            use_spark_ring = True
        elif mode == "nccl":
            use_spark_ring = False
        elif mode == "auto":
            if ring_dir and os.path.isdir(ring_dir):
                if ring_dir not in sys.path:
                    sys.path.insert(0, ring_dir)
                try:
                    import native as native_mod  # noqa: E402
                    use_spark_ring = True
                except ImportError:
                    use_spark_ring = False
        else:
            raise ValueError(f"Unknown MAGI2_COMM_BACKEND={mode!r}; expected auto|spark_ring|nccl")

        if use_spark_ring:
            self.backend = "spark_ring"
            self._native = native_mod
            self.ring = native_mod.SparkRing(
                rank=rank,
                master_addr=master_addr,
                master_port=master_port,
                hcas_prev=hcas_prev,
                hcas_next=hcas_next,
                ag_mb=ag_mb,
                a2a_mb=a2a_mb,
            )
            self._ag_buf = self.ring.cuda_buf(native_mod.BUF_AG)
            self._a2a_snd = self.ring.cuda_buf(native_mod.BUF_A2A_SEND)
            self._a2a_rcv = self.ring.cuda_buf(native_mod.BUF_A2A_RECV)
            self._ag_cap = self._ag_buf.numel()
            self._a2a_cap = self._a2a_snd.numel()
            self.ring.barrier()
        else:
            self.backend = "nccl"
            self._ag_buf = None
            self._a2a_snd = None
            self._a2a_rcv = None
            self._ag_cap = 0
            self._a2a_cap = 0
            if not dist.is_initialized():
                dist.init_process_group(
                    backend="nccl",
                    init_method=f"tcp://{master_addr}:{master_port}",
                    rank=rank,
                    world_size=self.WORLD_SIZE,
                )
                self._owns_pg = True
            dist.barrier()

    @property
    def supports_async_ag(self) -> bool:
        """Whether background-thread async weight All-Gather is supported safely."""
        return self.backend == "spark_ring"

    def barrier(self) -> None:
        if self.backend == "spark_ring":
            self.ring.barrier()
        else:
            dist.barrier()

    def close(self) -> None:
        if self.ring is not None:
            self.ring.close()
            self.ring = None
        if self._owns_pg and dist.is_initialized():
            dist.destroy_process_group()
            self._owns_pg = False

    def row_range(self, num_rows: int) -> tuple[int, int]:
        if num_rows % self.world_size:
            raise ValueError(f"{num_rows} rows do not split evenly over {self.world_size} ranks")
        share = num_rows // self.world_size
        return self.rank * share, (self.rank + 1) * share

    def _a2a_raw_4way(self, send_4: torch.Tensor) -> torch.Tensor:
        """All-to-all on a contiguous tensor of shape [4, chunk_elems] (arbitrary dtype)."""
        assert send_4.ndim == 2 and send_4.shape[0] == 4
        if self.backend == "nccl":
            send_c = send_4.contiguous()
            out = torch.empty_like(send_c)
            dist.all_to_all_single(out, send_c)
            return out

        n_elems = send_4.shape[1]
        elem_size = send_4.element_size()
        out = torch.empty_like(send_4)

        max_peer_bytes = (self._a2a_cap // 4) & ~63
        max_elems_per_call = max_peer_bytes // elem_size
        assert max_elems_per_call > 0

        send_u8 = send_4.contiguous().view(torch.uint8).view(4, n_elems * elem_size)
        out_u8 = out.view(torch.uint8).view(4, n_elems * elem_size)
        total_bytes = n_elems * elem_size
        step_bytes = max_elems_per_call * elem_size

        for off in range(0, total_bytes, step_bytes):
            end = min(off + step_bytes, total_bytes)
            chunk_b = end - off
            stride = _align64(chunk_b)
            snd_2d = self._a2a_snd[: 4 * stride].view(4, stride)
            snd_2d[:, :chunk_b].copy_(send_u8[:, off:end])
            self.ring.all_to_all(chunk_b, stride, sync_cuda=True)
            rcv_2d = self._a2a_rcv[: 4 * stride].view(4, stride)
            out_u8[:, off:end].copy_(rcv_2d[:, :chunk_b])
        return out

    def a2a_prepacked_4way(self, send_4: torch.Tensor) -> torch.Tensor:
        """All-to-all on a tensor already packed as `[4, s, h, D]` (skips transpose copy!)."""
        assert send_4.shape[0] == self.world_size and send_4.is_contiguous()
        s = send_4.shape[1]
        rest = send_4.shape[2:]
        if self.backend == "nccl":
            out = torch.empty_like(send_4)
            dist.all_to_all_single(out, send_4)
            return out.reshape(self.world_size * s, *rest)

        peer_elems = send_4[0].numel()
        peer_bytes = peer_elems * send_4.element_size()
        stride = _align64(peer_bytes)
        if 4 * stride <= self._a2a_cap:
            snd_typed = self._a2a_snd[: 4 * stride].view(4, stride)[:, :peer_bytes].view(send_4.dtype).view(
                send_4.shape
            )
            snd_typed.copy_(send_4)
            self.ring.all_to_all(peer_bytes, stride, sync_cuda=True)
            rcv_typed = self._a2a_rcv[: 4 * stride].view(4, stride)[:, :peer_bytes].view(send_4.dtype).view(
                self.world_size * s, *rest
            )
            out = torch.empty((self.world_size * s, *rest), dtype=send_4.dtype, device=send_4.device)
            out.copy_(rcv_typed)
            return out
        recv = self._a2a_raw_4way(send_4.reshape(self.world_size, -1))
        return recv.reshape(self.world_size * s, *rest)

    def can_fit_a2a_single(self, peer_bytes: int) -> bool:
        if self.backend != "spark_ring":
            return False
        return 4 * _align64(peer_bytes) <= self._a2a_cap

    def stage_a2a_send_4way_t_ws(self, src_t_ws: torch.Tensor) -> tuple[int, int]:
        """Directly copy `[T, 4, ...]` slice (transposing dims 0,1) into RDMA send buffer in 1 pass (zero temp!)."""
        if self.backend != "spark_ring":
            raise RuntimeError("stage_a2a_send_4way_t_ws is only available on spark_ring backend")
        assert src_t_ws.shape[1] == self.world_size
        t = src_t_ws.shape[0]
        rest = src_t_ws.shape[2:]
        peer_elems = t
        for d in rest:
            peer_elems *= d
        peer_bytes = peer_elems * src_t_ws.element_size()
        stride = _align64(peer_bytes)
        assert 4 * stride <= self._a2a_cap
        snd_typed = self._a2a_snd[: 4 * stride].view(4, stride)[:, :peer_bytes].view(src_t_ws.dtype).view(
            self.world_size, t, *rest
        )
        snd_typed.copy_(src_t_ws.transpose(0, 1))
        return peer_bytes, stride

    def read_a2a_recv_into_t_ws(
        self,
        dst_t_ws: torch.Tensor,
        peer_bytes: int,
        stride: int,
    ) -> None:
        """Directly copy received `[4, T, ...]` RDMA buffer into `[T, 4, ...]` slice in 1 pass (zero temp!)."""
        if self.backend != "spark_ring":
            raise RuntimeError("read_a2a_recv_into_t_ws is only available on spark_ring backend")
        t = dst_t_ws.shape[0]
        rest = dst_t_ws.shape[2:]
        rcv_typed = self._a2a_rcv[: 4 * stride].view(4, stride)[:, :peer_bytes].view(dst_t_ws.dtype).view(
            self.world_size, t, *rest
        )
        dst_t_ws.copy_(rcv_typed.transpose(0, 1))

    def get_a2a_send_view_4way(
        self, shape: tuple[int, ...], dtype: torch.dtype
    ) -> Optional[tuple[torch.Tensor, int, int]]:
        """Return a contiguous `[4, ...]` view directly inside `_a2a_snd` if it fits (zero-copy staging!)."""
        if self.backend != "spark_ring" or shape[0] != self.world_size:
            return None
        peer_elems = 1
        for d in shape[1:]:
            peer_elems *= d
        elem_size = torch.empty((), dtype=dtype).element_size()
        peer_bytes = peer_elems * elem_size
        stride = _align64(peer_bytes)
        if 4 * stride > self._a2a_cap:
            return None
        if stride == peer_bytes:
            view = self._a2a_snd[: 4 * stride].view(dtype).view(shape)
            return view, peer_bytes, stride
        return None

    def a2a_in_split_qkv_direct(
        self,
        peer_bytes: int,
        stride: int,
        rows: int,
        h_loc: int,
        g_loc: int,
        D: int,
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run RDMA A2A on pre-staged `_a2a_snd` and split directly from `_a2a_rcv` into `(q_h, k_h, v_h)`."""
        self.ring.all_to_all(peer_bytes, stride, sync_cuda=True)
        tot_s = self.world_size * rows
        pack_h = h_loc + 2 * g_loc
        rcv = self._a2a_rcv[: 4 * stride].view(4, stride)[:, :peer_bytes].view(dtype).view(tot_s, pack_h, D)
        dev = self._a2a_rcv.device
        q_h = torch.empty((tot_s, h_loc, D), dtype=dtype, device=dev)
        k_h = torch.empty((tot_s, g_loc, D), dtype=dtype, device=dev)
        v_h = torch.empty((tot_s, g_loc, D), dtype=dtype, device=dev)
        q_h.copy_(rcv[:, :h_loc])
        k_h.copy_(rcv[:, h_loc : h_loc + g_loc])
        v_h.copy_(rcv[:, h_loc + g_loc :])
        return q_h, k_h, v_h

    def stage_a2a_send_4way(self, send_4: torch.Tensor) -> tuple[int, int]:
        """Copy pre-packed `[4, ...]` tensor into RDMA send buffer on caller's CUDA stream."""
        if self.backend != "spark_ring":
            raise RuntimeError("stage_a2a_send_4way is only available on spark_ring backend")
        peer_bytes = send_4[0].numel() * send_4.element_size()
        stride = _align64(peer_bytes)
        assert 4 * stride <= self._a2a_cap
        snd_u8 = self._a2a_snd[: 4 * stride].view(4, stride)[:, :peer_bytes]
        snd_u8.copy_(send_4.reshape(4, -1).view(torch.uint8).reshape(4, peer_bytes))
        return peer_bytes, stride

    def run_a2a_rdma_only(self, peer_bytes: int, stride: int) -> None:
        """Pure NIC-only RDMA all-to-all (caller guarantees send buffer is already synced)."""
        if self.backend != "spark_ring":
            raise RuntimeError("run_a2a_rdma_only is only available on spark_ring backend")
        self.ring.all_to_all(peer_bytes, stride, sync_cuda=False)

    def read_a2a_recv_as(
        self,
        shape: tuple[int, ...],
        dtype: torch.dtype,
        peer_bytes: int,
        stride: int,
        transpose_01: bool = False,
    ) -> torch.Tensor:
        """Copy received RDMA buffer out into L2-cached VRAM tensor on current CUDA stream."""
        if self.backend != "spark_ring":
            raise RuntimeError("read_a2a_recv_as is only available on spark_ring backend")
        rcv_typed = self._a2a_rcv[: 4 * stride].view(4, stride)[:, :peer_bytes].view(dtype).view(shape)
        if transpose_01:
            out = torch.empty((shape[1], shape[0], *shape[2:]), dtype=dtype, device=self._a2a_rcv.device)
            out.copy_(rcv_typed.transpose(0, 1))
            return out
        out = torch.empty(shape, dtype=dtype, device=self._a2a_rcv.device)
        out.copy_(rcv_typed)
        return out

    def seq_to_head(self, x: torch.Tensor) -> torch.Tensor:
        """[s, H, ...] -> [4*s, H/4, ...]"""
        s = x.shape[0]
        h = x.shape[1] // self.world_size
        rest = x.shape[2:]
        if self.backend == "nccl":
            send = x.reshape(s, self.world_size, h, *rest).transpose(0, 1).contiguous()
            recv = torch.empty_like(send)
            dist.all_to_all_single(recv, send)
            return recv.reshape(self.world_size * s, h, *rest)

        elem_size = x.element_size()
        peer_elems = s * h
        for d in rest:
            peer_elems *= d
        peer_bytes = peer_elems * elem_size
        stride = _align64(peer_bytes)
        if 4 * stride <= self._a2a_cap:
            snd_typed = self._a2a_snd[: 4 * stride].view(4, stride)[:, :peer_bytes].view(x.dtype).view(
                self.world_size, s, h, *rest
            )
            snd_typed.copy_(x.reshape(s, self.world_size, h, *rest).transpose(0, 1))
            self.ring.all_to_all(peer_bytes, stride, sync_cuda=True)
            rcv_typed = self._a2a_rcv[: 4 * stride].view(4, stride)[:, :peer_bytes].view(x.dtype).view(
                self.world_size * s, h, *rest
            )
            out = torch.empty((self.world_size * s, h, *rest), dtype=x.dtype, device=x.device)
            out.copy_(rcv_typed)
            return out

        send = x.reshape(s, self.world_size, h, *rest).transpose(0, 1).contiguous()
        recv = self._a2a_raw_4way(send.reshape(self.world_size, -1))
        return recv.reshape(self.world_size * s, h, *rest)

    def head_to_seq(self, x: torch.Tensor) -> torch.Tensor:
        """[4*s, h, ...] -> [s, 4*h, ...]"""
        s = x.shape[0] // self.world_size
        h = x.shape[1]
        rest = x.shape[2:]
        if self.backend == "nccl":
            send = x.reshape(self.world_size, s, h, *rest).contiguous()
            recv = torch.empty_like(send)
            dist.all_to_all_single(recv, send)
            return recv.transpose(0, 1).contiguous().reshape(s, self.world_size * h, *rest)

        elem_size = x.element_size()
        peer_elems = s * h
        for d in rest:
            peer_elems *= d
        peer_bytes = peer_elems * elem_size
        stride = _align64(peer_bytes)
        if 4 * stride <= self._a2a_cap:
            snd_typed = self._a2a_snd[: 4 * stride].view(4, stride)[:, :peer_bytes].view(x.dtype).view(
                self.world_size * s, h, *rest
            )
            snd_typed.copy_(x)
            self.ring.all_to_all(peer_bytes, stride, sync_cuda=True)
            rcv_typed = self._a2a_rcv[: 4 * stride].view(4, stride)[:, :peer_bytes].view(x.dtype).view(
                self.world_size, s, h, *rest
            )
            out = torch.empty((s, self.world_size, h, *rest), dtype=x.dtype, device=x.device)
            out.copy_(rcv_typed.transpose(0, 1))
            return out.reshape(s, self.world_size * h, *rest)

        send = x.reshape(self.world_size, s, h, *rest).contiguous()
        recv = self._a2a_raw_4way(send.reshape(self.world_size, -1))
        return recv.reshape(self.world_size, s, h, *rest).transpose(0, 1).reshape(s, self.world_size * h, *rest)

    def gather_rows(self, x: torch.Tensor) -> torch.Tensor:
        """[s, ...] -> [4*s, ...]"""
        x_c = x.contiguous()
        out = torch.empty((self.world_size * x_c.shape[0], *x_c.shape[1:]), dtype=x_c.dtype, device=x_c.device)
        self.all_gather_flat_into(x_c.view(torch.uint8).reshape(-1), out.view(torch.uint8).reshape(self.world_size, -1))
        return out

    def all_reduce_sum(self, x: torch.Tensor) -> torch.Tensor:
        """Exact 4-rank sum all-reduce (used by Qwen3.5-27B TP=4 text encoder)."""
        if self.backend == "nccl":
            out = x.contiguous()
            dist.all_reduce(out, op=dist.ReduceOp.SUM)
            return out
        # SparkRing: gather [4, *x.shape] and sum in FP32 for deterministic accuracy
        gathered = self.gather_rows(x.contiguous().unsqueeze(0))
        return gathered.float().sum(dim=0).to(x.dtype)

    def all_gather_flat_into(
        self,
        local_u8: torch.Tensor,
        out_4_u8: torch.Tensor,
        copy_stream: Optional[torch.cuda.Stream] = None,
    ) -> None:
        """All-gather a 1D uint8 shard into `out_4_u8` of shape [4, shard_bytes]."""
        assert local_u8.dtype == torch.uint8 and local_u8.ndim == 1
        assert out_4_u8.dtype == torch.uint8 and out_4_u8.shape == (self.world_size, local_u8.numel())
        if self.backend == "nccl":
            if copy_stream is not None:
                raise RuntimeError("copy_stream async all_gather_flat_into is only supported on spark_ring backend")
            dist.all_gather_into_tensor(out_4_u8, local_u8.contiguous())
            return

        total_b = local_u8.numel()
        max_slot = (self._ag_cap // self.world_size) & ~63

        if copy_stream is None:
            for off in range(0, total_b, max_slot):
                end = min(off + max_slot, total_b)
                chunk_b = end - off
                stride = _align64(chunk_b)
                ag_2d = self._ag_buf[: self.world_size * stride].view(self.world_size, stride)
                ag_2d[self.rank, :chunk_b].copy_(local_u8[off:end])
                self.ring.all_gather(self._native.BUF_AG, chunk_b, stride, sync_cuda=True)
                out_4_u8[:, off:end].copy_(ag_2d[:, :chunk_b])
        else:
            for off in range(0, total_b, max_slot):
                end = min(off + max_slot, total_b)
                chunk_b = end - off
                stride = _align64(chunk_b)
                ag_2d = self._ag_buf[: self.world_size * stride].view(self.world_size, stride)
                with torch.cuda.stream(copy_stream):
                    ag_2d[self.rank, :chunk_b].copy_(local_u8[off:end], non_blocking=True)
                copy_stream.synchronize()
                self.ring.all_gather(self._native.BUF_AG, chunk_b, stride, sync_cuda=False)
                with torch.cuda.stream(copy_stream):
                    out_4_u8[:, off:end].copy_(ag_2d[:, :chunk_b], non_blocking=True)

    def broadcast_bytes_from_rank0(self, data: Optional[bytes], device: torch.device) -> bytes:
        """Broadcast arbitrary serialized bytes (e.g. encoded prompt/ref conditions) from rank 0."""
        if self.backend == "nccl":
            len_t = torch.zeros(1, dtype=torch.int64, device=device)
            if self.rank == 0:
                assert data is not None
                len_t.fill_(len(data))
            dist.broadcast(len_t, src=0)
            n = int(len_t.item())
            if n == 0:
                return b""
            if self.rank == 0:
                buf = torch.frombuffer(bytearray(data), dtype=torch.uint8).to(device)
            else:
                buf = torch.empty(n, dtype=torch.uint8, device=device)
            dist.broadcast(buf, src=0)
            return data if self.rank == 0 else bytes(buf.cpu().numpy().tobytes())

        # SparkRing path: Step 1: 8-byte length header
        ag = self._ag_buf
        if self.rank == 0:
            assert data is not None
            n = len(data)
            hdr = n.to_bytes(8, "little")
            ag[:8].copy_(torch.frombuffer(bytearray(hdr), dtype=torch.uint8).to(device))
        self.ring.broadcast_from_rank0(64, sync_cuda=True)
        n = int.from_bytes(bytes(ag[:8].cpu().numpy().tobytes()), "little")

        # Step 2: payload in chunks up to _ag_cap
        out = bytearray(n)
        max_b = self._ag_cap & ~63
        for off in range(0, n, max_b):
            end = min(off + max_b, n)
            chunk_b = end - off
            aligned_b = _align64(chunk_b)
            if self.rank == 0:
                ag[:chunk_b].copy_(torch.frombuffer(bytearray(data[off:end]), dtype=torch.uint8).to(device))
            self.ring.broadcast_from_rank0(aligned_b, sync_cuda=True)
            if self.rank != 0:
                out[off:end] = ag[:chunk_b].cpu().numpy().tobytes()
        return data if self.rank == 0 else bytes(out)
