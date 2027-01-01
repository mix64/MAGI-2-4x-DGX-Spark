"""Runtime-selectable Attention backends for MAGI-2 on 4x DGX Spark (GB10, sm_121a).

Environment variables:
  MAGI2_ATTN_BACKEND            : spark_attn (default) | sage2++ | sol_attn2 | flash | sol_attn1 | sol_attn2_dense | sage3
  MAGI2_ATTN_FULL_PREC_LAYERS   : comma-separated layer indices forced to BF16 flash (default: "0,1,38,39")
  MAGI2_ATTN_Q_CHUNK            : Q chunk size (tokens) for memory-bounded attention (default: 32768, 0 = no chunk)
  MAGI2_ATTN_WARMUP_STEPS       : initial denoising steps forced to MAGI2_ATTN_WARMUP_BACKEND (default: auto: 2 for sparse backends, 0 otherwise)
  MAGI2_ATTN_WARMUP_BACKEND     : backend during warmup steps (default: "flash")
  MAGI2_SOL1_TAU                : Sol-Attn1 threshold tau (default: 1.0)
  MAGI2_SOL2_BETA               : Sol-Attn2 sparsity beta (default: 1.2)
  MAGI2_SOL2_LSE_OFFSET         : Sol-Attn2 empirical LSE offset calibration (default: 1.18)
  MAGI2_SOL2_LIB_DIR            : path to compiled sm_121a Sol-Attn2 .so dir
  MAGI2_SPARK_MODE              : Spark-Attn mode: reweight_only | full | topk_only (default: reweight_only)
  MAGI2_SPARK_TOPK              : Spark-Attn topk ratio (default: 0.20)
  MAGI2_ATTN_EXTRA_PYTHONPATH   : colon-separated extra sys.path entries for optional backends
  MAGI2_LOG_MIN_LSE             : 1 to log min LSE and min sigmoid(lse - sink) per layer on rank 0 (flash backend)
"""

from __future__ import annotations

import ctypes
import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import torch

from .chunked_ops import triton_sinks_gate_inplace

VALID_BACKENDS = (
    "spark_attn",
    "sage2++",
    "sage2",
    "sol_attn2",
    "sol_attn2_dense",
    "sol_attn1",
    "flash",
    "sage3",
)

SPARSE_BACKENDS = frozenset({"spark_attn", "sol_attn1", "sol_attn2"})

_DEFAULT_EXTRA_PYPATHS = (
    "/srv/local/magi2/attn_backends/pydeps",
    "/srv/local/magi2/attn_backends/pydeps/nvidia_cutlass_dsl/dsl_packages",
    "/srv/local/magi2/attn_backends/Spark-H3",
    "/srv/local/tmp/attn_eval/pydeps",
    "/srv/local/tmp/attn_eval/pydeps/nvidia_cutlass_dsl/dsl_packages",
    "/srv/local/tmp/attn_eval/Spark-H3",
)

_DEFAULT_SOL2_DIRS = (
    "/srv/local/magi2/attn_backends/sol_attn2_sm121",
    "/srv/local/tmp/attn_eval/sol_attn2_sm121",
)

_EXTRA_PATHS_ADDED = False


def _default_sol2_lib_dir() -> str:
    for d in _DEFAULT_SOL2_DIRS:
        if os.path.isdir(d):
            return d
    return _DEFAULT_SOL2_DIRS[0]


def _ensure_extra_paths() -> None:
    global _EXTRA_PATHS_ADDED
    if _EXTRA_PATHS_ADDED:
        return
    _EXTRA_PATHS_ADDED = True
    env_raw = os.environ.get("MAGI2_ATTN_EXTRA_PYTHONPATH", "").strip()
    candidates = [p.strip() for p in env_raw.split(":") if p.strip()] if env_raw else list(_DEFAULT_EXTRA_PYPATHS)
    for p in candidates:
        if os.path.isdir(p) and p not in sys.path:
            sys.path.insert(0, p)


@dataclass
class AttnRuntimeConfig:
    backend: str = "spark_attn"
    full_prec_layers: frozenset[int] = frozenset({0, 1, 38, 39})
    q_chunk: int = 32768
    log_min_lse: bool = False
    warmup_steps: int = 2
    warmup_backend: str = "flash"
    sol1_tau: float = 1.0
    sol2_beta: float = 1.2
    sol2_lse_offset: float = 1.18
    sol2_lib_dir: str = ""
    spark_mode: str = "reweight_only"
    spark_topk: float = 0.20

    def __post_init__(self) -> None:
        if not self.sol2_lib_dir:
            self.sol2_lib_dir = _default_sol2_lib_dir()

    @classmethod
    def from_env(cls) -> "AttnRuntimeConfig":
        backend = os.environ.get("MAGI2_ATTN_BACKEND", "spark_attn").strip().lower()
        if backend not in VALID_BACKENDS:
            raise ValueError(f"Unknown MAGI2_ATTN_BACKEND={backend!r}; expected one of {VALID_BACKENDS}")
        raw_layers = os.environ.get("MAGI2_ATTN_FULL_PREC_LAYERS", "0,1,38,39").strip()
        full_layers = frozenset(int(x) for x in raw_layers.split(",") if x.strip()) if raw_layers else frozenset()
        raw_warmup = os.environ.get("MAGI2_ATTN_WARMUP_STEPS", "").strip()
        warmup_steps = int(raw_warmup) if raw_warmup != "" else (2 if backend in SPARSE_BACKENDS else 0)
        sol2_dir = os.environ.get("MAGI2_SOL2_LIB_DIR", "").strip() or _default_sol2_lib_dir()
        return cls(
            backend=backend,
            full_prec_layers=full_layers,
            q_chunk=int(os.environ.get("MAGI2_ATTN_Q_CHUNK", "32768")),
            log_min_lse=os.environ.get("MAGI2_LOG_MIN_LSE", "0") == "1",
            warmup_steps=warmup_steps,
            warmup_backend=os.environ.get("MAGI2_ATTN_WARMUP_BACKEND", "flash").strip().lower(),
            sol1_tau=float(os.environ.get("MAGI2_SOL1_TAU", "1.0")),
            sol2_beta=float(os.environ.get("MAGI2_SOL2_BETA", "1.2")),
            sol2_lse_offset=float(os.environ.get("MAGI2_SOL2_LSE_OFFSET", "1.18")),
            sol2_lib_dir=sol2_dir,
            spark_mode=os.environ.get("MAGI2_SPARK_MODE", "reweight_only").strip().lower(),
            spark_topk=float(os.environ.get("MAGI2_SPARK_TOPK", "0.20")),
        )


def _flash_sdpa_with_lse(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    sinks: torch.Tensor,
    q_chunk: int = 0,
    record_lse: bool = False,
) -> tuple[torch.Tensor, Optional[float], Optional[float]]:
    """Exact BF16 FlashAttention via PyTorch aten._scaled_dot_product_flash_attention with sink rescaling."""
    valid, Hq, D = q.shape
    Hkv = k.shape[1]
    scale = D ** -0.5

    k_t = k.transpose(0, 1).unsqueeze(0)
    v_t = v.transpose(0, 1).unsqueeze(0)
    if Hq != Hkv:
        rep = Hq // Hkv
        k_t = k_t.repeat_interleave(rep, dim=1).contiguous()
        v_t = v_t.repeat_interleave(rep, dim=1).contiguous()
    else:
        k_t = k_t.contiguous()
        v_t = v_t.contiguous()

    sinks_f = sinks.float()
    step = q_chunk if q_chunk > 0 else valid
    out = torch.empty((valid, Hq, D), dtype=q.dtype, device=q.device)
    min_lse_val: Optional[float] = None
    min_gate_val: Optional[float] = None

    for start in range(0, valid, step):
        end = min(start + step, valid)
        q_t = q[start:end].transpose(0, 1).unsqueeze(0).contiguous()
        o_t, lse, *_ = torch.ops.aten._scaled_dot_product_flash_attention(
            q_t, k_t, v_t, dropout_p=0.0, is_causal=False, return_debug_mask=False, scale=scale
        )
        lse_qh = lse[0].transpose(0, 1)
        gate = torch.sigmoid(lse_qh - sinks_f)
        if record_lse:
            l_min = float(lse_qh.amin().item())
            g_min = float(gate.amin().item())
            if min_lse_val is None:
                min_lse_val = l_min
                min_gate_val = g_min
            else:
                min_lse_val = min(min_lse_val, l_min)
                min_gate_val = min(min_gate_val, g_min)
        out[start:end] = (o_t[0].transpose(0, 1).float() * gate[..., None]).to(q.dtype)

    return out, min_lse_val, min_gate_val


def _sage2_attn_with_lse(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    sinks: torch.Tensor,
    q_chunk: int = 0,
) -> torch.Tensor:
    """Official SageAttention 2++ with return_lse=True (preserves learned sinks gating)."""
    try:
        from sageattention import sageattn
    except ImportError as exc:
        raise RuntimeError(
            "MAGI2_ATTN_BACKEND=sage2++ requested, but `sageattention` is not installed "
            "(use MAGI2_ATTN_BACKEND=flash or install SageAttention)"
        ) from exc

    valid, Hq, D = q.shape
    scale = D ** -0.5
    sinks_f = sinks.float()
    step = q_chunk if q_chunk > 0 else valid
    if step >= valid:
        o_b, lse = sageattn(
            q[None, :valid],
            k[None, :valid],
            v[None, :valid],
            tensor_layout="NHD",
            is_causal=False,
            sm_scale=scale,
            return_lse=True,
        )
        return triton_sinks_gate_inplace(o_b[0], lse[0], sinks_f)

    out = torch.empty((valid, Hq, D), dtype=q.dtype, device=q.device)
    for start in range(0, valid, step):
        end = min(start + step, valid)
        o_b, lse = sageattn(
            q[None, start:end],
            k[None, :valid],
            v[None, :valid],
            tensor_layout="NHD",
            is_causal=False,
            sm_scale=scale,
            return_lse=True,
        )
        out[start:end] = triton_sinks_gate_inplace(o_b[0], lse[0], sinks_f)
    return out


def _sage3_attn(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """SageAttention 3 (Blackwell FP4 microscaling; note: upstream kernel does not populate LSE)."""
    _ensure_extra_paths()
    from sageattn3.api import (
        blockscaled_fp4_attn,
        preprocess_qkv,
        scale_and_quant_fp4,
        scale_and_quant_fp4_permute,
        scale_and_quant_fp4_transpose,
    )

    valid, Hq, D = q.shape
    Hkv = k.shape[1]
    qh = q.transpose(0, 1).unsqueeze(0).contiguous()
    if Hq != Hkv:
        rep = Hq // Hkv
        kh = k.repeat_interleave(rep, dim=1).transpose(0, 1).unsqueeze(0).contiguous()
        vh = v.repeat_interleave(rep, dim=1).transpose(0, 1).unsqueeze(0).contiguous()
    else:
        kh = k.transpose(0, 1).unsqueeze(0).contiguous()
        vh = v.transpose(0, 1).unsqueeze(0).contiguous()
    qp, kp, vp, ds = preprocess_qkv(qh, kh, vh, per_block_mean=True)
    ql = scale_and_quant_fp4(qp)
    kl = scale_and_quant_fp4_permute(kp)
    vl = scale_and_quant_fp4_transpose(vp)
    out_p, _ = blockscaled_fp4_attn(ql, kl, vl, ds, valid, False, True, q.dtype == torch.bfloat16)
    return out_p[0, :, :valid, :].transpose(0, 1).contiguous()


def _sol_attn1_with_lse(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    sinks: torch.Tensor,
    tau: float,
    video_tokens: Optional[int],
) -> torch.Tensor:
    """Sol-Attn1 (CuTe SM120/SM121 BF16 online sparse attention with tail correction + exact LSE sinks)."""
    _ensure_extra_paths()
    import sol_attn.interface as si

    valid, Hq, D = q.shape
    Hkv = k.shape[1]
    qb = q.unsqueeze(0).contiguous()
    if Hq != Hkv:
        rep = Hq // Hkv
        kb = k.repeat_interleave(rep, dim=1).unsqueeze(0).contiguous()
        vb = v.repeat_interleave(rep, dim=1).unsqueeze(0).contiguous()
    else:
        kb = k.unsqueeze(0).contiguous()
        vb = v.unsqueeze(0).contiguous()

    if video_tokens is not None and 0 < video_tokens < valid:
        sink_start = int(video_tokens)
        sink_tokens = valid - sink_start
    else:
        sink_start = 0
        sink_tokens = 0

    o_b, lse_b = si.sol_attn(
        qb,
        kb,
        vb,
        tau=tau,
        sink_tokens=sink_tokens,
        sink_start=sink_start,
        return_lse=True,
    )
    o = o_b[0]
    lse = lse_b[0].transpose(0, 1).contiguous() if lse_b.shape[1] == valid else lse_b[0].contiguous()
    return triton_sinks_gate_inplace(o, lse, sinks.float())


_SOL2_LIBS: Optional[tuple] = None


def _get_sol2_libs(lib_dir: str):
    global _SOL2_LIBS
    if _SOL2_LIBS is not None:
        return _SOL2_LIBS
    d = Path(lib_dir)
    lib_prep = ctypes.CDLL(str(d / "prep.so"))
    lib_core = ctypes.CDLL(str(d / "core.so"))
    lib_dense = ctypes.CDLL(str(d / "dense_core_lse.so"))
    ptr, ci = ctypes.c_void_p, ctypes.c_int
    lib_prep.prepare.argtypes = [ptr] * 12 + [ci] * 3 + [ptr]
    lib_prep.prepare.restype = ci
    lib_core.configure.argtypes = []
    lib_core.configure.restype = ci
    lib_core.run_core.argtypes = [ptr] * 11 + [ci] * 4 + [ctypes.c_float, ptr]
    lib_core.run_core.restype = ci
    lib_dense.configure_dense.argtypes = []
    lib_dense.configure_dense.restype = ci
    lib_dense.run_dense_core.argtypes = [ptr] * 7 + [ci] * 3 + [ptr]
    lib_dense.run_dense_core.restype = ci
    if lib_core.configure() != 0 or lib_dense.configure_dense() != 0:
        raise RuntimeError("Failed to configure Sol-Attn2 SM121a shared memory")
    _SOL2_LIBS = (lib_prep, lib_core, lib_dense)
    return _SOL2_LIBS


def _sol_attn2_with_lse(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    sinks: torch.Tensor,
    cfg: AttnRuntimeConfig,
    video_tokens: Optional[int],
    dense: bool = False,
) -> torch.Tensor:
    """Sol-Attn2 (SM121a native 4-bit Approx-as-Smoothing dense/sparse + prefix swap + LSE sinks)."""
    lib_prep, lib_core, lib_dense = _get_sol2_libs(cfg.sol2_lib_dir)
    valid, Hq, D = q.shape
    Hkv = k.shape[1]
    dev = q.device

    kb = k.repeat_interleave(Hq // Hkv, dim=1) if Hq != Hkv else k
    vb = v.repeat_interleave(Hq // Hkv, dim=1) if Hq != Hkv else v

    use_prefix_swap = (not dense) and (video_tokens is not None) and (0 < video_tokens < valid)
    if use_prefix_swap:
        vtok = int(video_tokens)
        pref = valid - vtok
        qb = torch.cat([q[vtok:], q[:vtok]], dim=0).unsqueeze(0).contiguous()
        kb = torch.cat([kb[vtok:], kb[:vtok]], dim=0).unsqueeze(0).contiguous()
        vb = torch.cat([vb[vtok:], vb[:vtok]], dim=0).unsqueeze(0).contiguous()
    else:
        pref = 0
        qb = q.unsqueeze(0).contiguous()
        kb = kb.unsqueeze(0).contiguous()
        vb = vb.unsqueeze(0).contiguous()

    tq = tk = valid
    nq = (tq + 127) // 128
    nb = (tk + 63) // 64
    nc = ((nb + 127) // 128) * 2
    alloc = lambda *dims, dt=torch.uint8: torch.empty((Hq, *dims), device=dev, dtype=dt)
    q4, anc = alloc(nq * 8, 1152), alloc(nq, 1152)
    k4, v4 = alloc(nb, 4608), alloc(nb, 4608)
    kc4, vc4 = alloc(nc, 4608), alloc(nc, 4608)
    q2 = alloc(nq, 2, 128, dt=torch.float32)
    km = alloc(nb, 128, dt=torch.float32)
    vm = alloc(nb, 128, dt=torch.bfloat16)
    stream = torch.cuda.current_stream(dev).cuda_stream
    rc = lib_prep.prepare(
        *(x.data_ptr() for x in (qb, kb, vb, q4, k4, v4, anc, kc4, vc4, q2, km, vm)),
        tq,
        tk,
        Hq,
        stream,
    )
    if rc != 0:
        raise RuntimeError(f"Sol-Attn2 prep error {rc}")

    out = torch.empty((1, tq, Hq, 128), dtype=torch.bfloat16, device=dev)
    basis = torch.empty((Hq, tq), dtype=torch.float32, device=dev)
    denom = torch.empty((Hq, tq), dtype=torch.float32, device=dev)
    if dense:
        rc = lib_dense.run_dense_core(
            q4.data_ptr(),
            k4.data_ptr(),
            v4.data_ptr(),
            kc4.data_ptr(),
            out.data_ptr(),
            basis.data_ptr(),
            denom.data_ptr(),
            tq,
            tk,
            Hq,
            stream,
        )
        if rc != 0:
            raise RuntimeError(f"Sol-Attn2 dense_core error {rc}")
    else:
        prev_tf32 = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        try:
            qc = q2[:, :, 0] + q2[:, :, 1]
            mu = km.mean(1, keepdim=True)
            centered = km - mu
            cov = torch.bmm(centered.mT, centered).div_(nb)
            stats = torch.stack(
                ((qc * mu).sum(-1), torch.bmm(qc, cov).mul_(qc).sum(-1).clamp_min_(0).sqrt_()),
                -1,
            )
        finally:
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32
        words = torch.empty((Hq, nq, (tk + 2047) // 2048), dtype=torch.uint32, device=dev)
        rc = lib_core.run_core(
            q4.data_ptr(),
            k4.data_ptr(),
            v4.data_ptr(),
            anc.data_ptr(),
            kc4.data_ptr(),
            vc4.data_ptr(),
            stats.data_ptr(),
            out.data_ptr(),
            words.data_ptr(),
            basis.data_ptr(),
            denom.data_ptr(),
            tq,
            tk,
            Hq,
            pref,
            float(cfg.sol2_beta),
            stream,
        )
        if rc != 0:
            raise RuntimeError(f"Sol-Attn2 core error {rc}")

    lse = (basis + torch.log2(denom.clamp_min(1e-20))) * math.log(2.0) + cfg.sol2_lse_offset
    o = out[0]
    triton_sinks_gate_inplace(o, lse, sinks.float())
    if use_prefix_swap:
        o = torch.cat([o[pref:], o[:pref]], dim=0)
    return o


_SPARK_CTRL_CACHE: dict = {}
_SPARK_LAYOUT_CACHE: dict = {}


def _spark_attn_with_lse(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    sinks: torch.Tensor,
    layer_idx: int,
    cfg: AttnRuntimeConfig,
    video_tokens: Optional[int],
) -> torch.Tensor:
    """Spark-Attn (Spark-H3 SM120/SM121 CuTe kernel with anchor-reweighted summaries + LSE sinks)."""
    _ensure_extra_paths()
    import h3_sparse_attention.sol_numerator_virtual_q as svq
    from h3_sparse_attention.processor import H3SparseAttentionConfig, PackedLayout, _Controller
    from h3_sparse_attention.spark_integration import spark_attention_bthd

    valid, Hq, D = q.shape
    Hkv = k.shape[1]
    dev = q.device
    vtok = int(video_tokens) if (video_tokens is not None and 0 < video_tokens <= valid) else valid

    ctrl_key = (cfg.spark_mode, cfg.spark_topk)
    ctrl = _SPARK_CTRL_CACHE.get(ctrl_key)
    if ctrl is None:
        scfg = H3SparseAttentionConfig.spark(
            num_denoise_steps=16,
            mode=cfg.spark_mode,
            warmup_mode="warmup_steps",
            warmup_steps=0,
            sol_dense_layers=0,
            sol_route_topk_ratio=cfg.spark_topk,
            sol_log_density=False,
        )
        ctrl = _Controller(scfg)
        _SPARK_CTRL_CACHE[ctrl_key] = ctrl

    lay_key = (valid, vtok, dev.index)
    layout = _SPARK_LAYOUT_CACHE.get(lay_key)
    if layout is None:
        perm = torch.arange(valid, device=dev, dtype=torch.long)
        layout = PackedLayout(
            permutation=perm,
            inverse_permutation=perm,
            grid=(1, 1, vtok),
            video_tokens=vtok,
            sequence_length=valid,
            video_positions=torch.arange(vtok, device=dev, dtype=torch.long),
        )
        _SPARK_LAYOUT_CACHE[lay_key] = layout

    qb = q.unsqueeze(0).contiguous()
    if Hq != Hkv:
        rep = Hq // Hkv
        kb = k.repeat_interleave(rep, dim=1).unsqueeze(0).contiguous()
        vb = v.repeat_interleave(rep, dim=1).unsqueeze(0).contiguous()
    else:
        kb = k.unsqueeze(0).contiguous()
        vb = v.unsqueeze(0).contiguous()

    cap: list[torch.Tensor] = []
    svq._LSE_CAPTURE = cap
    try:
        o_b = spark_attention_bthd(ctrl, qb, kb, vb, layout, layer=layer_idx)
    finally:
        svq._LSE_CAPTURE = None

    o = o_b[0]
    if cap:
        lse_sp = cap[-1]
        lse_hs = lse_sp[0].transpose(0, 1).contiguous() if lse_sp.shape[1] == valid else lse_sp[0].contiguous()
        # Spark-H3 computes tail (audio+text) via dense overwrite without updating lse[vtok:]
        if vtok < valid:
            lse_hs[:, vtok:] = 30.0
        triton_sinks_gate_inplace(o, lse_hs, sinks.float())
    return o


def dispatch_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    sinks: torch.Tensor,
    valid: int,
    layer_idx: int,
    cfg: AttnRuntimeConfig,
    video_tokens: Optional[int] = None,
    audio_end_token: Optional[int] = None,
    lse_stats: Optional[dict] = None,
    step_idx: int = 0,
) -> torch.Tensor:
    """Drop-in replacement for MAGI-2's `attention_with_sinks` with runtime backend selection."""
    del audio_end_token
    S, H, D = q.shape
    if valid == 0:
        return q.new_zeros((S, H, D))
    if layer_idx in cfg.full_prec_layers:
        backend = "flash"
    elif cfg.warmup_steps > 0 and step_idx < cfg.warmup_steps:
        backend = cfg.warmup_backend
    else:
        backend = cfg.backend

    qv, kv, vv = q[:valid], k[:valid], v[:valid]

    if backend == "flash":
        out_v, min_lse, min_gate = _flash_sdpa_with_lse(
            qv, kv, vv, sinks, q_chunk=cfg.q_chunk, record_lse=cfg.log_min_lse
        )
        if cfg.log_min_lse and lse_stats is not None and min_lse is not None:
            prev = lse_stats.get(layer_idx)
            if prev is None:
                lse_stats[layer_idx] = (min_lse, min_gate)
            else:
                lse_stats[layer_idx] = (min(prev[0], min_lse), min(prev[1], min_gate))
    elif backend in ("sage2", "sage2++"):
        out_v = _sage2_attn_with_lse(qv, kv, vv, sinks, q_chunk=cfg.q_chunk)
    elif backend == "sage3":
        out_v = _sage3_attn(qv, kv, vv)
    elif backend == "sol_attn1":
        out_v = _sol_attn1_with_lse(qv, kv, vv, sinks, tau=cfg.sol1_tau, video_tokens=video_tokens)
    elif backend == "sol_attn2":
        out_v = _sol_attn2_with_lse(qv, kv, vv, sinks, cfg=cfg, video_tokens=video_tokens, dense=False)
    elif backend == "sol_attn2_dense":
        out_v = _sol_attn2_with_lse(qv, kv, vv, sinks, cfg=cfg, video_tokens=video_tokens, dense=True)
    elif backend == "spark_attn":
        out_v = _spark_attn_with_lse(qv, kv, vv, sinks, layer_idx=layer_idx, cfg=cfg, video_tokens=video_tokens)
    else:
        raise ValueError(f"Unknown MAGI2_ATTN_BACKEND={backend!r}; expected one of {VALID_BACKENDS}")

    if valid == S:
        return out_v
    return torch.cat([out_v, out_v.new_zeros(S - valid, H, D)], dim=0)
