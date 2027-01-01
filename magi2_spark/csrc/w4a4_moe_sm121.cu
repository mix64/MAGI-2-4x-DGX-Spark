// Native Blackwell sm_121a W4A4 NVFP4 Grouped MoE kernels for MAGI-2 (d_head=512, d_expert=2048).
// Directly consumes `rba_sm120_nvfp4_v1` weights (E2M1 + CuTe 32x4x4 swizzled UE4M3 block-16 scales, gain=1024).
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>

namespace w4a4 {

constexpr float ACT_GAIN = 8.0f;          // supports |val| up to 336 without clipping, well above ue4m3 subnormal floor
constexpr float W_GAIN   = 1024.0f;       // rba_sm120_nvfp4_v1 global_gain
constexpr float INV_SCALE_COMBINED = 1.0f / (ACT_GAIN * W_GAIN);

__device__ __forceinline__ uint32_t float_to_ue4m3_scale(float peak) {
    float x = fminf(448.0f, peak * (1.0f / 6.0f));
    int sub = __float2int_ru(x * 512.0f);
    int norm = int((__float_as_uint(x) + 0x000fffffu) >> 20) - 960;
    int c = (x < 0.015625f) ? sub : norm;
    if (c < 1) c = 1;
    if (c > 254) c = 254;
    return static_cast<uint32_t>(c);
}

__device__ __forceinline__ float decode_ue4m3(uint32_t c) {
    return (c < 8u) ? (float(c) * (1.0f / 512.0f)) : __uint_as_float((c + 960u) << 20);
}

__device__ __forceinline__ uint8_t encode2_e2m1(float v0, float v1) {
    uint32_t r;
    asm("{ .reg .b8 b; cvt.rn.satfinite.e2m1x2.f32 b, %2, %1; mov.b32 %0, {b, 0, 0, 0}; }"
        : "=r"(r) : "f"(v0), "f"(v1));
    return static_cast<uint8_t>(r & 0xffu);
}

__device__ __forceinline__ uint32_t encode8_e2m1(const float *x, float inv_s) {
    uint32_t v;
    asm("{ .reg .b8 a, b, c, d;"
        " cvt.rn.satfinite.e2m1x2.f32 a, %2, %1;"
        " cvt.rn.satfinite.e2m1x2.f32 b, %4, %3;"
        " cvt.rn.satfinite.e2m1x2.f32 c, %6, %5;"
        " cvt.rn.satfinite.e2m1x2.f32 d, %8, %7;"
        " mov.b32 %0, {a, b, c, d}; }"
        : "=r"(v)
        : "f"(x[0]*inv_s), "f"(x[1]*inv_s), "f"(x[2]*inv_s), "f"(x[3]*inv_s),
          "f"(x[4]*inv_s), "f"(x[5]*inv_s), "f"(x[6]*inv_s), "f"(x[7]*inv_s));
    return v;
}

template<int A_SEL = 0, int B_SEL = 0>
__device__ __forceinline__ void mma_m16n8k64(
    float *acc,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sa, uint32_t sb
) {
    asm("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0,%12}, %11, {0,%13};"
        : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "r"(sa), "r"(sb), "n"(A_SEL), "n"(B_SEL));
}

__device__ __forceinline__ int swz16(int row, int chunk16) {
    return (chunk16 ^ (row & 3)) << 4;
}

__global__ void index_select_quant_nvfp4_kernel(
    const __nv_bfloat16* __restrict__ x_src,
    const int64_t* __restrict__ tokens,
    uint8_t* __restrict__ out_q,
    uint8_t* __restrict__ out_s,
    int M,
    int K
) {
    int k16_per_row = K >> 4;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = M * k16_per_row;
    if (idx >= total) return;

    int m = idx / k16_per_row;
    int k16 = idx % k16_per_row;
    int src_row = (tokens != nullptr) ? static_cast<int>(tokens[m]) : m;

    const uint4* src_u4 = reinterpret_cast<const uint4*>(x_src + static_cast<int64_t>(src_row) * K + (k16 << 4));
    uint4 v0 = src_u4[0];
    uint4 v1 = src_u4[1];
    const __nv_bfloat16* bf = reinterpret_cast<const __nv_bfloat16*>(&v0);
    float vals[16];
    float peak = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        float f = __bfloat162float(bf[i]) * ACT_GAIN;
        vals[i] = f;
        peak = fmaxf(peak, fabsf(f));
    }
    const __nv_bfloat16* bf2 = reinterpret_cast<const __nv_bfloat16*>(&v1);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        float f = __bfloat162float(bf2[i]) * ACT_GAIN;
        vals[8 + i] = f;
        peak = fmaxf(peak, fabsf(f));
    }

    uint32_t sc = float_to_ue4m3_scale(peak);
    float inv_s = __frcp_rn(decode_ue4m3(sc));
    uint32_t q_lo = encode8_e2m1(vals, inv_s);
    uint32_t q_hi = encode8_e2m1(vals + 8, inv_s);
    reinterpret_cast<uint2*>(out_q + static_cast<int64_t>(m) * (K >> 1) + (k16 << 3))[0] = make_uint2(q_lo, q_hi);
    out_s[static_cast<int64_t>(m) * k16_per_row + k16] = static_cast<uint8_t>(sc);
}

__global__ void build_m_tasks_128_kernel(
    const int32_t* __restrict__ offs,
    int B,
    int32_t* __restrict__ task_exp,
    int32_t* __restrict__ task_m_base,
    int32_t* __restrict__ task_m_end,
    int32_t* __restrict__ total_tasks
) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        int t = 0, prev = 0;
        for (int b = 0; b < B; ++b) {
            int cur = offs[b];
            for (int m = prev; m < cur; m += 128) {
                task_exp[t] = b;
                task_m_base[t] = m;
                task_m_end[t] = cur;
                ++t;
            }
            prev = cur;
        }
        *total_tasks = t;
    }
}

template<int K_DIM, int F_DIM>
__global__ __launch_bounds__(256, 2)
void grouped_w4a4_gu_swiglu7_quant_v2_kernel(
    const uint8_t* __restrict__ x_q,
    const uint8_t* __restrict__ x_s,
    const int64_t* __restrict__ gu_q_ptrs,
    const int64_t* __restrict__ gu_s_ptrs,
    const int32_t* __restrict__ task_exp,
    const int32_t* __restrict__ task_m_base,
    const int32_t* __restrict__ task_m_end,
    const int32_t* __restrict__ total_tasks,
    uint8_t* __restrict__ hid_q,
    uint8_t* __restrict__ hid_s
) {
    int m_tid = blockIdx.y;
    if (m_tid >= *total_tasks) return;

    int b = task_exp[m_tid];
    int m_base = task_m_base[m_tid];
    int m_end = task_m_end[m_tid];
    int n_half_base = blockIdx.x * 64;

    const uint8_t* wq_base = reinterpret_cast<const uint8_t*>(gu_q_ptrs[b]);
    const uint8_t* ws_base = reinterpret_cast<const uint8_t*>(gu_s_ptrs[b]);

    constexpr int K64_TILES = K_DIM / 64;
    constexpr int K128_TILES = K_DIM / 128;
    constexpr int K_HALF = K_DIM / 2;
    constexpr int K_SCALES = K_DIM / 16;

    __shared__ alignas(128) uint8_t  smem_a[2][128][64];
    __shared__ alignas(128) uint32_t smem_as[2][128][2];
    __shared__ alignas(128) uint8_t  smem_bg[2][64][64];
    __shared__ alignas(128) uint32_t smem_bgs[2][64][2];
    __shared__ alignas(128) uint8_t  smem_bu[2][64][64];
    __shared__ alignas(128) uint32_t smem_bus[2][64][2];

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int group = lane >> 2;
    int t_in_g = lane & 3;
    int wm = warp_id >> 1;
    int wn = warp_id & 1;

    auto load_stage = [&](int stage, int kt128) {
        int kt64_0 = kt128 * 2;
        int k_byte_off = kt128 * 64;
        {
            int c0 = tid & 3;
            int r_lo = tid >> 2;
#pragma unroll
            for (int iter = 0; iter < 2; ++iter) {
                int row = r_lo + iter * 64;
                int gm = m_base + row;
                int sw_off = swz16(row, c0);
                if (gm < m_end) {
                    uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(&smem_a[stage][row][sw_off]));
                    const void* src = x_q + static_cast<int64_t>(gm) * K_HALF + k_byte_off + (c0 << 4);
                    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src) : "memory");
                    if (c0 < 2) {
                        smem_as[stage][row][c0] = reinterpret_cast<const uint32_t*>(x_s + static_cast<int64_t>(gm) * K_SCALES)[kt64_0 + c0];
                    }
                } else {
                    *reinterpret_cast<uint4*>(&smem_a[stage][row][sw_off]) = make_uint4(0, 0, 0, 0);
                    if (c0 < 2) smem_as[stage][row][c0] = 0x38383838u;
                }
            }
        }
        {
            int row = tid >> 2;
            int c0 = tid & 3;
            int sw_off = swz16(row, c0);
            int ng = n_half_base + row;
            int nu = F_DIM + ng;

            uint32_t dst_g = static_cast<uint32_t>(__cvta_generic_to_shared(&smem_bg[stage][row][sw_off]));
            const void* src_g = wq_base + static_cast<int64_t>(ng) * K_HALF + k_byte_off + (c0 << 4);
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst_g), "l"(src_g) : "memory");

            uint32_t dst_u = static_cast<uint32_t>(__cvta_generic_to_shared(&smem_bu[stage][row][sw_off]));
            const void* src_u = wq_base + static_cast<int64_t>(nu) * K_HALF + k_byte_off + (c0 << 4);
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst_u), "l"(src_u) : "memory");

            if (c0 < 2) {
                int kt = kt64_0 + c0;
                int nt_g = ng >> 7, r_g = ng & 127;
                int off_g = (nt_g * K64_TILES + kt) * 512 + (r_g & 31) * 16 + (r_g >> 5) * 4;
                smem_bgs[stage][row][c0] = *reinterpret_cast<const uint32_t*>(ws_base + off_g);

                int nt_u = nu >> 7, r_u = nu & 127;
                int off_u = (nt_u * K64_TILES + kt) * 512 + (r_u & 31) * 16 + (r_u >> 5) * 4;
                smem_bus[stage][row][c0] = *reinterpret_cast<const uint32_t*>(ws_base + off_u);
            }
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };

    float acc_g[2][4][4];
    float acc_u[2][4][4];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
        for (int ni = 0; ni < 4; ++ni)
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                acc_g[mi][ni][c] = 0.0f;
                acc_u[mi][ni][c] = 0.0f;
            }

    load_stage(0, 0);
#pragma unroll 1
    for (int kt128 = 0; kt128 < K128_TILES; ++kt128) {
        int cur = kt128 & 1;
        int nxt = cur ^ 1;
        if (kt128 + 1 < K128_TILES) {
            load_stage(nxt, kt128 + 1);
            asm volatile("cp.async.wait_group 1;" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
        }
        __syncthreads();

#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            int ch0 = ks * 2;
            int ch1 = ch0 + 1;
            uint32_t a0[2], a1[2], a2[2], a3[2], sa[2];
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                int r0 = wm * 32 + mi * 16 + group;
                int r1 = r0 + 8;
                a0[mi] = *reinterpret_cast<const uint32_t*>(&smem_a[cur][r0][swz16(r0, ch0) + t_in_g * 4]);
                a1[mi] = *reinterpret_cast<const uint32_t*>(&smem_a[cur][r1][swz16(r1, ch0) + t_in_g * 4]);
                a2[mi] = *reinterpret_cast<const uint32_t*>(&smem_a[cur][r0][swz16(r0, ch1) + t_in_g * 4]);
                a3[mi] = *reinterpret_cast<const uint32_t*>(&smem_a[cur][r1][swz16(r1, ch1) + t_in_g * 4]);
                sa[mi] = (t_in_g == 0) ? smem_as[cur][r0][ks] : ((t_in_g == 1) ? smem_as[cur][r1][ks] : 0u);
            }
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                int cr = wn * 32 + ni * 8 + group;
                int off_c0 = swz16(cr, ch0) + t_in_g * 4;
                int off_c1 = swz16(cr, ch1) + t_in_g * 4;
                uint32_t bg0 = *reinterpret_cast<const uint32_t*>(&smem_bg[cur][cr][off_c0]);
                uint32_t bg1 = *reinterpret_cast<const uint32_t*>(&smem_bg[cur][cr][off_c1]);
                uint32_t sbg = (t_in_g == 0) ? smem_bgs[cur][cr][ks] : 0u;

                uint32_t bu0 = *reinterpret_cast<const uint32_t*>(&smem_bu[cur][cr][off_c0]);
                uint32_t bu1 = *reinterpret_cast<const uint32_t*>(&smem_bu[cur][cr][off_c1]);
                uint32_t sbu = (t_in_g == 0) ? smem_bus[cur][cr][ks] : 0u;
#pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    mma_m16n8k64<0, 0>(acc_g[mi][ni], a0[mi], a1[mi], a2[mi], a3[mi], bg0, bg1, sa[mi], sbg);
                    mma_m16n8k64<0, 0>(acc_u[mi][ni], a0[mi], a1[mi], a2[mi], a3[mi], bu0, bu1, sa[mi], sbu);
                }
            }
        }
        __syncthreads();
    }

    constexpr int F_HALF = F_DIM / 2;
    constexpr int F_SCALES = F_DIM / 16;

    auto swiglu7_scaled = [](float g_raw, float u_raw) -> float {
        float g = fminf(g_raw * INV_SCALE_COMBINED, 7.0f);
        float u = fminf(fmaxf(u_raw * INV_SCALE_COMBINED, -7.0f), 7.0f);
        float sig = __frcp_rn(1.0f + __expf(-1.702f * g));
        return (g * sig * (u + 1.0f)) * ACT_GAIN;
    };

    auto emit_row_16 = [&](int row_idx, int col16_idx, float y0, float y1, float y2, float y3) {
        float pk = fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3)));
        pk = fmaxf(pk, __shfl_xor_sync(0xffffffffu, pk, 1));
        pk = fmaxf(pk, __shfl_xor_sync(0xffffffffu, pk, 2));
        uint32_t sc = float_to_ue4m3_scale(pk);
        float inv_s = __frcp_rn(decode_ue4m3(sc));
        uint32_t q0 = encode2_e2m1(y0 * inv_s, y1 * inv_s);
        uint32_t q1 = encode2_e2m1(y2 * inv_s, y3 * inv_s);
        uint32_t q0_1 = __shfl_down_sync(0xffffffffu, q0, 1);
        uint32_t q0_2 = __shfl_down_sync(0xffffffffu, q0, 2);
        uint32_t q0_3 = __shfl_down_sync(0xffffffffu, q0, 3);
        uint32_t q1_1 = __shfl_down_sync(0xffffffffu, q1, 1);
        uint32_t q1_2 = __shfl_down_sync(0xffffffffu, q1, 2);
        uint32_t q1_3 = __shfl_down_sync(0xffffffffu, q1, 3);
        if (t_in_g == 0 && row_idx < m_end) {
            uint32_t w0 = q0 | (q0_1 << 8) | (q0_2 << 16) | (q0_3 << 24);
            uint32_t w1 = q1 | (q1_1 << 8) | (q1_2 << 16) | (q1_3 << 24);
            *reinterpret_cast<uint2*>(hid_q + static_cast<int64_t>(row_idx) * F_HALF + col16_idx * 8) = make_uint2(w0, w1);
            hid_s[static_cast<int64_t>(row_idx) * F_SCALES + col16_idx] = static_cast<uint8_t>(sc);
        }
    };

#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        int r0 = m_base + wm * 32 + mi * 16 + group;
        int r1 = r0 + 8;
#pragma unroll
        for (int nb16 = 0; nb16 < 2; ++nb16) {
            int n0 = nb16 * 2, n1 = n0 + 1;
            int col16_idx = (n_half_base + wn * 32) / 16 + nb16;
            emit_row_16(r0, col16_idx,
                swiglu7_scaled(acc_g[mi][n0][0], acc_u[mi][n0][0]),
                swiglu7_scaled(acc_g[mi][n0][1], acc_u[mi][n0][1]),
                swiglu7_scaled(acc_g[mi][n1][0], acc_u[mi][n1][0]),
                swiglu7_scaled(acc_g[mi][n1][1], acc_u[mi][n1][1]));
            emit_row_16(r1, col16_idx,
                swiglu7_scaled(acc_g[mi][n0][2], acc_u[mi][n0][2]),
                swiglu7_scaled(acc_g[mi][n0][3], acc_u[mi][n0][3]),
                swiglu7_scaled(acc_g[mi][n1][2], acc_u[mi][n1][2]),
                swiglu7_scaled(acc_g[mi][n1][3], acc_u[mi][n1][3]));
        }
    }
}

template<int K_DIM, int N_DIM>
__global__ __launch_bounds__(256, 2)
void grouped_w4a4_down_v2_kernel(
    const uint8_t* __restrict__ hid_q,
    const uint8_t* __restrict__ hid_s,
    const int64_t* __restrict__ dn_q_ptrs,
    const int64_t* __restrict__ dn_s_ptrs,
    const int32_t* __restrict__ task_exp,
    const int32_t* __restrict__ task_m_base,
    const int32_t* __restrict__ task_m_end,
    const int32_t* __restrict__ total_tasks,
    __nv_bfloat16* __restrict__ y_out
) {
    int m_tid = blockIdx.y;
    if (m_tid >= *total_tasks) return;

    int b = task_exp[m_tid];
    int m_base = task_m_base[m_tid];
    int m_end = task_m_end[m_tid];
    int n_base = blockIdx.x * 128;

    const uint8_t* wq_base = reinterpret_cast<const uint8_t*>(dn_q_ptrs[b]);
    const uint8_t* ws_base = reinterpret_cast<const uint8_t*>(dn_s_ptrs[b]);

    constexpr int K64_TILES = K_DIM / 64;
    constexpr int K128_TILES = K_DIM / 128;
    constexpr int K_HALF = K_DIM / 2;
    constexpr int K_SCALES = K_DIM / 16;

    __shared__ alignas(128) uint8_t  smem_a[2][128][64];
    __shared__ alignas(128) uint32_t smem_as[2][128][2];
    __shared__ alignas(128) uint8_t  smem_b[2][128][64];
    __shared__ alignas(128) uint32_t smem_bs[2][128][2];

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int group = lane >> 2;
    int t_in_g = lane & 3;
    int wm = warp_id >> 2;
    int wn = warp_id & 3;

    auto load_stage = [&](int stage, int kt128) {
        int kt64_0 = kt128 * 2;
        int k_byte_off = kt128 * 64;
        int c0 = tid & 3;
        int r_lo = tid >> 2;
#pragma unroll
        for (int iter = 0; iter < 2; ++iter) {
            int row = r_lo + iter * 64;
            int sw_off = swz16(row, c0);
            int gm = m_base + row;
            if (gm < m_end) {
                uint32_t dst_a = static_cast<uint32_t>(__cvta_generic_to_shared(&smem_a[stage][row][sw_off]));
                const void* src_a = hid_q + static_cast<int64_t>(gm) * K_HALF + k_byte_off + (c0 << 4);
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst_a), "l"(src_a) : "memory");
                if (c0 < 2) {
                    smem_as[stage][row][c0] = reinterpret_cast<const uint32_t*>(hid_s + static_cast<int64_t>(gm) * K_SCALES)[kt64_0 + c0];
                }
            } else {
                *reinterpret_cast<uint4*>(&smem_a[stage][row][sw_off]) = make_uint4(0, 0, 0, 0);
                if (c0 < 2) smem_as[stage][row][c0] = 0x38383838u;
            }

            int nr = n_base + row;
            uint32_t dst_b = static_cast<uint32_t>(__cvta_generic_to_shared(&smem_b[stage][row][sw_off]));
            const void* src_b = wq_base + static_cast<int64_t>(nr) * K_HALF + k_byte_off + (c0 << 4);
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst_b), "l"(src_b) : "memory");
            if (c0 < 2) {
                int kt = kt64_0 + c0;
                int nt = nr >> 7, r = nr & 127;
                int off = (nt * K64_TILES + kt) * 512 + (r & 31) * 16 + (r >> 5) * 4;
                smem_bs[stage][row][c0] = *reinterpret_cast<const uint32_t*>(ws_base + off);
            }
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };

    float acc[4][4][4];
#pragma unroll
    for (int mi = 0; mi < 4; ++mi)
#pragma unroll
        for (int ni = 0; ni < 4; ++ni)
#pragma unroll
            for (int c = 0; c < 4; ++c)
                acc[mi][ni][c] = 0.0f;

    load_stage(0, 0);
#pragma unroll 1
    for (int kt128 = 0; kt128 < K128_TILES; ++kt128) {
        int cur = kt128 & 1;
        int nxt = cur ^ 1;
        if (kt128 + 1 < K128_TILES) {
            load_stage(nxt, kt128 + 1);
            asm volatile("cp.async.wait_group 1;" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
        }
        __syncthreads();

#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            int ch0 = ks * 2, ch1 = ch0 + 1;
            uint32_t a0[4], a1[4], a2[4], a3[4], sa[4];
#pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                int r0 = wm * 64 + mi * 16 + group;
                int r1 = r0 + 8;
                a0[mi] = *reinterpret_cast<const uint32_t*>(&smem_a[cur][r0][swz16(r0, ch0) + t_in_g * 4]);
                a1[mi] = *reinterpret_cast<const uint32_t*>(&smem_a[cur][r1][swz16(r1, ch0) + t_in_g * 4]);
                a2[mi] = *reinterpret_cast<const uint32_t*>(&smem_a[cur][r0][swz16(r0, ch1) + t_in_g * 4]);
                a3[mi] = *reinterpret_cast<const uint32_t*>(&smem_a[cur][r1][swz16(r1, ch1) + t_in_g * 4]);
                sa[mi] = (t_in_g == 0) ? smem_as[cur][r0][ks] : ((t_in_g == 1) ? smem_as[cur][r1][ks] : 0u);
            }
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                int cr = wn * 32 + ni * 8 + group;
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(&smem_b[cur][cr][swz16(cr, ch0) + t_in_g * 4]);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(&smem_b[cur][cr][swz16(cr, ch1) + t_in_g * 4]);
                uint32_t sb = (t_in_g == 0) ? smem_bs[cur][cr][ks] : 0u;
#pragma unroll
                for (int mi = 0; mi < 4; ++mi) {
                    mma_m16n8k64<0, 0>(acc[mi][ni], a0[mi], a1[mi], a2[mi], a3[mi], b0, b1, sa[mi], sb);
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        int r0 = m_base + wm * 64 + mi * 16 + group;
        int r1 = r0 + 8;
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            int c_col = n_base + wn * 32 + ni * 8 + t_in_g * 2;
            if (r0 < m_end) {
                *reinterpret_cast<__nv_bfloat162*>(y_out + static_cast<int64_t>(r0) * N_DIM + c_col) =
                    __floats2bfloat162_rn(acc[mi][ni][0] * INV_SCALE_COMBINED, acc[mi][ni][1] * INV_SCALE_COMBINED);
            }
            if (r1 < m_end) {
                *reinterpret_cast<__nv_bfloat162*>(y_out + static_cast<int64_t>(r1) * N_DIM + c_col) =
                    __floats2bfloat162_rn(acc[mi][ni][2] * INV_SCALE_COMBINED, acc[mi][ni][3] * INV_SCALE_COMBINED);
            }
        }
    }
}

} // namespace w4a4

extern "C" {

int launch_w4a4_moe_group_512_2048(
    const void* x_h,
    const void* tokens,
    const void* offs,
    int B,
    int M_total,
    const void* gu_q_ptrs,
    const void* gu_s_ptrs,
    const void* dn_q_ptrs,
    const void* dn_s_ptrs,
    void* x_q_buf,
    void* x_s_buf,
    void* hid_q_buf,
    void* hid_s_buf,
    void* task_buf,
    int max_tasks,
    void* y_out,
    cudaStream_t stream
) {
    if (M_total <= 0 || B <= 0) return 0;
    int32_t* t_exp  = reinterpret_cast<int32_t*>(task_buf);
    int32_t* t_base = t_exp + max_tasks;
    int32_t* t_end  = t_base + max_tasks;
    int32_t* t_cnt  = t_end + max_tasks;

    w4a4::build_m_tasks_128_kernel<<<1, 1, 0, stream>>>(
        reinterpret_cast<const int32_t*>(offs), B, t_exp, t_base, t_end, t_cnt
    );

    {
        int total = M_total * 32;
        w4a4::index_select_quant_nvfp4_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x_h),
            reinterpret_cast<const int64_t*>(tokens),
            reinterpret_cast<uint8_t*>(x_q_buf),
            reinterpret_cast<uint8_t*>(x_s_buf),
            M_total, 512
        );
    }

    int max_m_tiles = (M_total + 127) / 128 + B;
    if (max_m_tiles > max_tasks) max_m_tiles = max_tasks;

    {
        dim3 grid(2048 / 64, max_m_tiles);
        w4a4::grouped_w4a4_gu_swiglu7_quant_v2_kernel<512, 2048><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const uint8_t*>(x_q_buf),
            reinterpret_cast<const uint8_t*>(x_s_buf),
            reinterpret_cast<const int64_t*>(gu_q_ptrs),
            reinterpret_cast<const int64_t*>(gu_s_ptrs),
            t_exp, t_base, t_end, t_cnt,
            reinterpret_cast<uint8_t*>(hid_q_buf),
            reinterpret_cast<uint8_t*>(hid_s_buf)
        );
    }

    {
        dim3 grid(512 / 128, max_m_tiles);
        w4a4::grouped_w4a4_down_v2_kernel<2048, 512><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const uint8_t*>(hid_q_buf),
            reinterpret_cast<const uint8_t*>(hid_s_buf),
            reinterpret_cast<const int64_t*>(dn_q_ptrs),
            reinterpret_cast<const int64_t*>(dn_s_ptrs),
            t_exp, t_base, t_end, t_cnt,
            reinterpret_cast<__nv_bfloat16*>(y_out)
        );
    }

    return static_cast<int>(cudaGetLastError());
}

} // extern "C"
