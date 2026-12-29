#!/usr/bin/env python3
"""4-node Direct libibverbs RoCE ring benchmark for MAGI-2 collective sizes."""

import os
import sys
import time
import torch

ring_dir = os.environ.get("SPARK_RING_DIR", "").strip()
if not ring_dir:
    raise RuntimeError("Set SPARK_RING_DIR to the directory containing native.SparkRing")
sys.path.insert(0, ring_dir)
import native  # noqa: E402


def main():
    rank = int(os.environ["RANK"])
    master = os.environ.get("MASTER_ADDR")
    if not master:
        raise RuntimeError("Set MASTER_ADDR environment variable (rank 0 bootstrap IP)")
    port = int(os.environ.get("MASTER_PORT", "29580"))

    ring = native.SparkRing(
        rank=rank,
        master_addr=master,
        master_port=port,
        hcas_prev=("rocep1s0f0", "roceP2p1s0f0"),
        hcas_next=("rocep1s0f1", "roceP2p1s0f1"),
        ag_mb=1400,
        a2a_mb=512,
    )
    ring.barrier()

    # 1. Dense weight All-Gather sizes
    for label, total_mib in [
        ("MoE-layer INT8 AG (365 MiB)", 365),
        ("MoE-layer BF16 AG (730 MiB)", 730),
        ("MM-layer INT8 AG (1250 MiB)", 1250),
    ]:
        c_bytes = (total_mib * 1024 * 1024 // 4) & ~63
        stride = c_bytes
        ag = ring.cuda_buf(native.BUF_AG)
        ag[rank * stride : rank * stride + c_bytes].fill_((rank + 31) & 0xFF)
        torch.cuda.synchronize()
        for _ in range(2):
            ring.all_gather(native.BUF_AG, c_bytes, stride, sync_cuda=False)
        ts = []
        for _ in range(10):
            t0 = time.perf_counter()
            ring.all_gather(native.BUF_AG, c_bytes, stride, sync_cuda=False)
            ts.append((time.perf_counter() - t0) * 1e3)
        ok = all(
            int(ag[r * stride].item()) == ((r + 31) & 0xFF)
            and int(ag[r * stride + c_bytes - 1].item()) == ((r + 31) & 0xFF)
            for r in range(4)
        )
        if rank == 0:
            mean_ms = sum(ts) / len(ts)
            gb_s = (3 * c_bytes / 1e9) / (mean_ms / 1e3)
            st = "OK" if ok else "FAIL"
            print(f"  {label:32s}: mean {mean_ms:6.2f} ms (best {min(ts):6.2f} ms) eff_rx={gb_s:5.1f} GB/s  {st}", flush=True)

    # 2. Ulysses / MoE All-to-All sizes
    for label, total_mib in [
        ("A2A 64 MiB/rank (540p 5s)", 64),
        ("A2A 256 MiB/rank (720p chunk)", 256),
        ("A2A 480 MiB/rank (720p half)", 480),
    ]:
        peer_bytes = (total_mib * 1024 * 1024 // 4) & ~63
        peer_stride = peer_bytes
        snd = ring.cuda_buf(native.BUF_A2A_SEND)
        rcv = ring.cuda_buf(native.BUF_A2A_RECV)
        for p in range(4):
            val = (rank * 17 + p + 3) & 0xFF
            snd[p * peer_stride : p * peer_stride + peer_bytes].fill_(val)
        rcv.zero_()
        torch.cuda.synchronize()
        for _ in range(2):
            ring.all_to_all(peer_bytes, peer_stride, sync_cuda=False)
        ts = []
        for _ in range(10):
            t0 = time.perf_counter()
            ring.all_to_all(peer_bytes, peer_stride, sync_cuda=False)
            ts.append((time.perf_counter() - t0) * 1e3)
        ok = True
        for src in range(4):
            val = (src * 17 + rank + 3) & 0xFF
            if int(rcv[src * peer_stride].item()) != val or int(rcv[src * peer_stride + peer_bytes - 1].item()) != val:
                ok = False
        if rank == 0:
            mean_ms = sum(ts) / len(ts)
            gb_s = (3 * peer_bytes / 1e9) / (mean_ms / 1e3)
            st = "OK" if ok else "FAIL"
            print(f"  {label:32s}: mean {mean_ms:6.2f} ms (best {min(ts):6.2f} ms) eff_rx={gb_s:5.1f} GB/s  {st}", flush=True)

    ring.barrier()
    ring.close()


if __name__ == "__main__":
    main()
