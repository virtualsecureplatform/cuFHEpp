#pragma once

#include <array>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "ckks_tutti_rns_gpu.cuh"
#include "error_gpu.cuh"
#include "gpu_runtime.cuh"

// Native 32-bit RNS (all primes < 2^30) GPU primitives for N = 16384
// implementing Sections 3, 4.1, 4.5, 5.1, 5.2, and 5.4 of ePrint 2026/2989:
//   - Single-CTA 16384-pt Shoup NTT (1024 threads, 64 KiB dynamic smem, 2 barriers)
//   - Exact centered Fast Base Conversion (ModUp)
//   - Bit-exact Fused ModDown + Rescale (Sec 4.5: |P| + |Q_l| NTTs)
//   - Fused OverModRaise switch-back + partial sum kernels (Sec 4.1 & 5.2)
//   - Sparse block-constant plaintext compressed BSGS MAC (Sec 5.4)
//   - Batched Paterson-Stockmeyer leaf weighted-sum kernel (Sec 3.2)

namespace cufhe::ckks_rns32 {

using ckks_tutti::PrimeConst;
using ckks_tutti::add_mod;
using ckks_tutti::bit_reverse_u32;
using ckks_tutti::fwd_bfly;
using ckks_tutti::inv_bfly;
using ckks_tutti::mod_inv_2_32;
using ckks_tutti::mod_inv_u32;
using ckks_tutti::mod_pow_u64;
using ckks_tutti::mont_reduce_sum8;
using ckks_tutti::mul_mont;
using ckks_tutti::mul_shoup_canon;
using ckks_tutti::mul_shoup_lazy;
using ckks_tutti::reduce_u64_mod_p;

static constexpr int kLogN = 14;
static constexpr int kN = 1 << kLogN;      // 16384
static constexpr int kHalfN = kN >> 1;     // 8192
static constexpr int kMaxPrimes = 24;      // Q (up to 16) + P (up to 4) + aux
static constexpr int kMaxDigits = 8;       // Hybrid KS digits beta <= 8

__device__ __forceinline__ uint32_t sub_mod(uint32_t a, uint32_t b,
                                            uint32_t p) {
    return (a >= b) ? (a - b) : (a + p - b);
}

__device__ __forceinline__ uint32_t mul_barrett_u32(uint32_t a, uint32_t b,
                                                    uint32_t p,
                                                    uint64_t recip) {
    return reduce_u64_mod_p(static_cast<uint64_t>(a) * b, p, recip);
}

// ---------------------------------------------------------------------------
// Single-CTA Length-16384 Forward NTT
// 1024 threads, 16 regs/thread, 64 KiB dynamic smem, 2 __syncthreads(),
// 0 bank conflicts, 100% coalesced global I/O, packed uint2 Shoup twiddles.
// Output is in exact bit-reversed evaluation order (for Sec 5.4 compression).
// ---------------------------------------------------------------------------
__device__ __forceinline__ void ntt16384_fwd_core(
    uint32_t r[16], uint32_t* __restrict__ smem, uint32_t* __restrict__ dst,
    const uint2* __restrict__ w2, uint32_t p, uint32_t p2, int tid) {
    // Stage 0: m=1 (stride 8192)
    {
        uint2 tw = __ldg(w2 + 1);
#pragma unroll
        for (int k = 0; k < 8; ++k) fwd_bfly(r[k], r[k + 8], tw, p, p2);
    }
    // Stage 1: m=2 (stride 4096)
    {
        uint2 tw0 = __ldg(w2 + 2);
        uint2 tw1 = __ldg(w2 + 3);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            fwd_bfly(r[k], r[k + 4], tw0, p, p2);
            fwd_bfly(r[k + 8], r[k + 12], tw1, p, p2);
        }
    }
    // Stage 2: m=4 (stride 2048)
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint2 tw = __ldg(w2 + 4 + j);
        fwd_bfly(r[4 * j + 0], r[4 * j + 2], tw, p, p2);
        fwd_bfly(r[4 * j + 1], r[4 * j + 3], tw, p, p2);
    }
    // Stage 3: m=8 (stride 1024)
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        uint2 tw = __ldg(w2 + 8 + j);
        fwd_bfly(r[2 * j], r[2 * j + 1], tw, p, p2);
    }

#pragma unroll
    for (int k = 0; k < 16; ++k) smem[tid + k * 1024] = r[k];
    __syncthreads();

    // 16 independent 1024-element blocks: 64 threads per block
    const int b1024 = tid >> 6;
    const int loc64 = tid & 63;
    const int base1024 = b1024 * 1024;
#pragma unroll
    for (int k = 0; k < 16; ++k) r[k] = smem[base1024 + k * 64 + loc64];

    // Stage 4: m=16 (stride 512)
    {
        uint2 tw = __ldg(w2 + 16 + b1024);
#pragma unroll
        for (int k = 0; k < 8; ++k) fwd_bfly(r[k], r[k + 8], tw, p, p2);
    }
    // Stage 5: m=32 (stride 256)
    {
        uint2 tw0 = __ldg(w2 + 32 + b1024 * 2 + 0);
        uint2 tw1 = __ldg(w2 + 32 + b1024 * 2 + 1);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            fwd_bfly(r[k], r[k + 4], tw0, p, p2);
            fwd_bfly(r[k + 8], r[k + 12], tw1, p, p2);
        }
    }
    // Stage 6: m=64 (stride 128)
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint2 tw = __ldg(w2 + 64 + b1024 * 4 + j);
        fwd_bfly(r[4 * j + 0], r[4 * j + 2], tw, p, p2);
        fwd_bfly(r[4 * j + 1], r[4 * j + 3], tw, p, p2);
    }
    // Stage 7: m=128 (stride 64)
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        uint2 tw = __ldg(w2 + 128 + b1024 * 8 + j);
        fwd_bfly(r[2 * j], r[2 * j + 1], tw, p, p2);
    }

#pragma unroll
    for (int k = 0; k < 16; ++k) smem[base1024 + k * 64 + loc64] = r[k];
    __syncthreads();

    // 256 independent 64-element blocks: 32 warps, 8 blocks/warp
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const bool hi16 = (lane & 16) != 0;
    const bool hi8 = (lane & 8) != 0;
    const bool hi4 = (lane & 4) != 0;
    const bool hi2 = (lane & 2) != 0;
    const bool hi1 = (lane & 1) != 0;
    const int sh10 = lane >> 4;
    const int sh11 = lane >> 3;
    const int sh12 = lane >> 2;
    const int sh13 = lane >> 1;

    auto warp_fwd5 = [&](uint32_t val, int sub32) -> uint32_t {
        {
            uint2 tw = __ldg(w2 + 512 + sub32);
            uint32_t x = hi16 ? mul_shoup_lazy(val, tw.x, tw.y, p) : val;
            uint32_t peer = __shfl_xor_sync(0xffffffffu, x, 16);
            uint32_t res = hi16 ? (peer + p2 - x) : (x + peer);
            if (res >= p2) res -= p2;
            val = res;
        }
        {
            uint2 tw = __ldg(w2 + 1024 + (sub32 << 1) + sh10);
            uint32_t x = hi8 ? mul_shoup_lazy(val, tw.x, tw.y, p) : val;
            uint32_t peer = __shfl_xor_sync(0xffffffffu, x, 8);
            uint32_t res = hi8 ? (peer + p2 - x) : (x + peer);
            if (res >= p2) res -= p2;
            val = res;
        }
        {
            uint2 tw = __ldg(w2 + 2048 + (sub32 << 2) + sh11);
            uint32_t x = hi4 ? mul_shoup_lazy(val, tw.x, tw.y, p) : val;
            uint32_t peer = __shfl_xor_sync(0xffffffffu, x, 4);
            uint32_t res = hi4 ? (peer + p2 - x) : (x + peer);
            if (res >= p2) res -= p2;
            val = res;
        }
        {
            uint2 tw = __ldg(w2 + 4096 + (sub32 << 3) + sh12);
            uint32_t x = hi2 ? mul_shoup_lazy(val, tw.x, tw.y, p) : val;
            uint32_t peer = __shfl_xor_sync(0xffffffffu, x, 2);
            uint32_t res = hi2 ? (peer + p2 - x) : (x + peer);
            if (res >= p2) res -= p2;
            val = res;
        }
        {
            uint2 tw = __ldg(w2 + 8192 + (sub32 << 4) + sh13);
            uint32_t x = hi1 ? mul_shoup_lazy(val, tw.x, tw.y, p) : val;
            uint32_t peer = __shfl_xor_sync(0xffffffffu, x, 1);
            uint32_t res = hi1 ? (peer + p2 - x) : (x + peer);
            if (res >= p2) res -= p2;
            val = res;
        }
        if (val >= p) val -= p;
        return val;
    };

#pragma unroll
    for (int g = 0; g < 8; ++g) {
        const int sub64 = warp * 8 + g;
        const int off = sub64 * 64;
        uint32_t u = smem[off + lane];
        uint32_t v = smem[off + 32 + lane];
        // Stage 8: m=256 (stride 32)
        {
            uint2 tw = __ldg(w2 + 256 + sub64);
            fwd_bfly(u, v, tw, p, p2);
        }
        // Stages 9..13 via warp shuffles
        u = warp_fwd5(u, sub64 * 2 + 0);
        v = warp_fwd5(v, sub64 * 2 + 1);
        dst[off + lane] = u;
        dst[off + 32 + lane] = v;
    }
}

// Batched Forward NTT: processes `batch` polynomials across `num_limbs` limbs.
// prime_ids[blockIdx.y] maps local limb index -> global prime table index!
// Layout: data[(limb * batch + poly) * kN + i]
static __global__ __launch_bounds__(1024, 1) void ntt16384_fwd_indexed_kernel(
    uint32_t* __restrict__ out, const uint32_t* __restrict__ in,
    const uint2* __restrict__ all_fwd_w2, const PrimeConst* __restrict__ primes,
    const int* __restrict__ prime_ids, int batch, int in_limb_stride,
    int out_limb_stride) {
    extern __shared__ uint32_t smem[];
    const int poly = blockIdx.x;
    const int l = blockIdx.y;
    const int pid = prime_ids ? prime_ids[l] : l;
    const PrimeConst pc = primes[pid];
    const uint2* __restrict__ w2 = all_fwd_w2 + static_cast<size_t>(pid) * kN;

    const uint32_t* __restrict__ src =
        in + (static_cast<size_t>(l) * in_limb_stride + poly) * kN;
    uint32_t* __restrict__ dst =
        out + (static_cast<size_t>(l) * out_limb_stride + poly) * kN;

    const int tid = threadIdx.x;
    uint32_t r[16];
#pragma unroll
    for (int k = 0; k < 16; ++k) r[k] = src[tid + k * 1024];

    ntt16384_fwd_core(r, smem, dst, w2, pc.p, pc.p2, tid);
}

// Single-CTA Length-16384 Inverse NTT (exact mirror of forward)
static __global__ __launch_bounds__(1024, 1) void ntt16384_inv_indexed_kernel(
    uint32_t* __restrict__ out, const uint32_t* __restrict__ in,
    const uint2* __restrict__ all_inv_w2, const PrimeConst* __restrict__ primes,
    const int* __restrict__ prime_ids, int batch, int in_limb_stride,
    int out_limb_stride) {
    extern __shared__ uint32_t smem[];
    const int poly = blockIdx.x;
    const int l = blockIdx.y;
    const int pid = prime_ids ? prime_ids[l] : l;
    const PrimeConst pc = primes[pid];
    const uint32_t p = pc.p;
    const uint32_t p2 = pc.p2;
    const uint2* __restrict__ w2 = all_inv_w2 + static_cast<size_t>(pid) * kN;

    const uint32_t* __restrict__ src =
        in + (static_cast<size_t>(l) * in_limb_stride + poly) * kN;
    uint32_t* __restrict__ dst =
        out + (static_cast<size_t>(l) * out_limb_stride + poly) * kN;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const bool hi16 = (lane & 16) != 0;
    const bool hi8 = (lane & 8) != 0;
    const bool hi4 = (lane & 4) != 0;
    const bool hi2 = (lane & 2) != 0;
    const bool hi1 = (lane & 1) != 0;
    const int sh10 = lane >> 4;
    const int sh11 = lane >> 3;
    const int sh12 = lane >> 2;
    const int sh13 = lane >> 1;

    auto warp_inv5 = [&](uint32_t val, int sub32) -> uint32_t {
        {
            uint2 tw = __ldg(w2 + 8192 + (sub32 << 4) + sh13);
            uint32_t peer = __shfl_xor_sync(0xffffffffu, val, 1);
            uint32_t res = hi1 ? (peer + p2 - val) : (val + peer);
            if (!hi1) {
                if (res >= p2) res -= p2;
            } else {
                res = mul_shoup_lazy(res, tw.x, tw.y, p);
            }
            val = res;
        }
        {
            uint2 tw = __ldg(w2 + 4096 + (sub32 << 3) + sh12);
            uint32_t peer = __shfl_xor_sync(0xffffffffu, val, 2);
            uint32_t res = hi2 ? (peer + p2 - val) : (val + peer);
            if (!hi2) {
                if (res >= p2) res -= p2;
            } else {
                res = mul_shoup_lazy(res, tw.x, tw.y, p);
            }
            val = res;
        }
        {
            uint2 tw = __ldg(w2 + 2048 + (sub32 << 2) + sh11);
            uint32_t peer = __shfl_xor_sync(0xffffffffu, val, 4);
            uint32_t res = hi4 ? (peer + p2 - val) : (val + peer);
            if (!hi4) {
                if (res >= p2) res -= p2;
            } else {
                res = mul_shoup_lazy(res, tw.x, tw.y, p);
            }
            val = res;
        }
        {
            uint2 tw = __ldg(w2 + 1024 + (sub32 << 1) + sh10);
            uint32_t peer = __shfl_xor_sync(0xffffffffu, val, 8);
            uint32_t res = hi8 ? (peer + p2 - val) : (val + peer);
            if (!hi8) {
                if (res >= p2) res -= p2;
            } else {
                res = mul_shoup_lazy(res, tw.x, tw.y, p);
            }
            val = res;
        }
        {
            uint2 tw = __ldg(w2 + 512 + sub32);
            uint32_t peer = __shfl_xor_sync(0xffffffffu, val, 16);
            uint32_t res = hi16 ? (peer + p2 - val) : (val + peer);
            if (!hi16) {
                if (res >= p2) res -= p2;
            } else {
                res = mul_shoup_lazy(res, tw.x, tw.y, p);
            }
            val = res;
        }
        return val;
    };

#pragma unroll
    for (int g = 0; g < 8; ++g) {
        const int sub64 = warp * 8 + g;
        const int off = sub64 * 64;
        uint32_t u = src[off + lane];
        uint32_t v = src[off + 32 + lane];
        u = warp_inv5(u, sub64 * 2 + 0);
        v = warp_inv5(v, sub64 * 2 + 1);
        // Stage 8: m=256
        {
            uint2 tw = __ldg(w2 + 256 + sub64);
            inv_bfly(u, v, tw, p, p2);
        }
        smem[off + lane] = u;
        smem[off + 32 + lane] = v;
    }
    __syncthreads();

    const int b1024 = tid >> 6;
    const int loc64 = tid & 63;
    const int base1024 = b1024 * 1024;
    uint32_t r[16];
#pragma unroll
    for (int k = 0; k < 16; ++k) r[k] = smem[base1024 + k * 64 + loc64];

    // Stages 7..4
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        uint2 tw = __ldg(w2 + 128 + b1024 * 8 + j);
        inv_bfly(r[2 * j], r[2 * j + 1], tw, p, p2);
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint2 tw = __ldg(w2 + 64 + b1024 * 4 + j);
        inv_bfly(r[4 * j + 0], r[4 * j + 2], tw, p, p2);
        inv_bfly(r[4 * j + 1], r[4 * j + 3], tw, p, p2);
    }
    {
        uint2 tw0 = __ldg(w2 + 32 + b1024 * 2 + 0);
        uint2 tw1 = __ldg(w2 + 32 + b1024 * 2 + 1);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            inv_bfly(r[k], r[k + 4], tw0, p, p2);
            inv_bfly(r[k + 8], r[k + 12], tw1, p, p2);
        }
    }
    {
        uint2 tw = __ldg(w2 + 16 + b1024);
#pragma unroll
        for (int k = 0; k < 8; ++k) inv_bfly(r[k], r[k + 8], tw, p, p2);
    }

#pragma unroll
    for (int k = 0; k < 16; ++k) smem[base1024 + k * 64 + loc64] = r[k];
    __syncthreads();

#pragma unroll
    for (int k = 0; k < 16; ++k) r[k] = smem[tid + k * 1024];

    // Stages 3..0
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        uint2 tw = __ldg(w2 + 8 + j);
        inv_bfly(r[2 * j], r[2 * j + 1], tw, p, p2);
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint2 tw = __ldg(w2 + 4 + j);
        inv_bfly(r[4 * j + 0], r[4 * j + 2], tw, p, p2);
        inv_bfly(r[4 * j + 1], r[4 * j + 3], tw, p, p2);
    }
    {
        uint2 tw0 = __ldg(w2 + 2);
        uint2 tw1 = __ldg(w2 + 3);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            inv_bfly(r[k], r[k + 4], tw0, p, p2);
            inv_bfly(r[k + 8], r[k + 12], tw1, p, p2);
        }
    }
    {
        uint2 tw = __ldg(w2 + 1);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            inv_bfly(r[k], r[k + 8], tw, p, p2);
            r[k] = mul_shoup_canon(r[k], pc.inv_n, pc.inv_n_q, p);
            r[k + 8] = mul_shoup_canon(r[k + 8], pc.inv_n, pc.inv_n_q, p);
        }
    }

#pragma unroll
    for (int k = 0; k < 16; ++k) dst[tid + k * 1024] = r[k];
}

// ---------------------------------------------------------------------------
// Precomputed exact centered RNS Base-Conversion descriptor (all 32-bit!)
// Converts from `in_cnt` primes (ids in `in_pids`) to `out_cnt` primes
// (ids in `out_pids`). Supports both standalone BConv and Sec 4.5 Fused
// ModDown + Rescale!
// ---------------------------------------------------------------------------
struct BConvPlan {
    int in_cnt = 0;
    int out_cnt = 0;
    int in_pids[kMaxPrimes];
    int out_pids[kMaxPrimes];
    uint32_t hat_inv[kMaxPrimes];    // (M_in / p_j)^{-1} mod p_j
    uint32_t hat_inv_q[kMaxPrimes];  // Shoup quotient of hat_inv
    double inv_p[kMaxPrimes];        // 1.0 / p_j
    // basis_mod[j][i] = (M_in / p_j) mod q_i (flattened: j * kMaxPrimes + i)
    uint32_t basis_mod[kMaxPrimes * kMaxPrimes];
    // M_mod[i] = M_in mod q_i
    uint32_t M_mod[kMaxPrimes];
    // Extra fields for ModDown / Fused ModDown+Rescale:
    uint32_t M_inv_mod[kMaxPrimes];     // M_in^{-1} mod q_i (or (P*q_l)^{-1})
    uint32_t M_inv_mod_q[kMaxPrimes];   // Shoup quotient
    // For Fused ModDown+Rescale (dropping prime q_drop = out_pids[out_cnt]):
    int drop_pid = -1;
    uint32_t drop_basis_mod[kMaxPrimes];  // (P / p_j) mod q_drop
    uint32_t drop_M_mod = 0;              // P mod q_drop
    uint32_t drop_P_inv = 0;              // P^{-1} mod q_drop
    uint32_t drop_P_inv_q = 0;
    uint32_t P_mod_out[kMaxPrimes];       // P mod q_i (same as M_mod[i])
};

// Exact centered Fast Base Conversion kernel (coeff domain):
// in:  [in_cnt][batch][kN] (at in_limb_stride)
// out: [out_cnt][batch][kN] (at out_limb_stride)
// Grid: dim3(kN / 256, batch), Block: 256
static __global__ void rns_bconv_kernel(
    uint32_t* __restrict__ out, const uint32_t* __restrict__ in,
    const BConvPlan* __restrict__ plan, const PrimeConst* __restrict__ primes,
    int batch, int in_limb_stride, int out_limb_stride) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int b = blockIdx.y;
    if (idx >= kN || b >= batch) return;

    const int K = plan->in_cnt;
    const int M = plan->out_cnt;

    int32_t y[kMaxPrimes];
    double v_acc = 0.0;
    for (int j = 0; j < K; ++j) {
        const PrimeConst pc = primes[plan->in_pids[j]];
        uint32_t x = in[(static_cast<size_t>(j) * in_limb_stride + b) * kN + idx];
        uint32_t u = mul_shoup_canon(x, plan->hat_inv[j], plan->hat_inv_q[j], pc.p);
        int32_t ys = (u > (pc.p >> 1)) ? static_cast<int32_t>(u) - static_cast<int32_t>(pc.p)
                                       : static_cast<int32_t>(u);
        y[j] = ys;
        v_acc += static_cast<double>(ys) * plan->inv_p[j];
    }
    const int64_t v = llround(v_acc);

    for (int i = 0; i < M; ++i) {
        const PrimeConst qc = primes[plan->out_pids[i]];
        const uint32_t q = qc.p;
        int64_t sum = 0;
        for (int j = 0; j < K; ++j) {
            sum += static_cast<int64_t>(y[j]) *
                   static_cast<int64_t>(plan->basis_mod[j * kMaxPrimes + i]);
        }
        sum -= v * static_cast<int64_t>(plan->M_mod[i]);
        uint32_t r;
        if (sum >= 0) {
            r = reduce_u64_mod_p(static_cast<uint64_t>(sum), q, qc.recip);
        } else {
            uint32_t mag =
                reduce_u64_mod_p(static_cast<uint64_t>(-sum), q, qc.recip);
            r = (mag == 0u) ? 0u : (q - mag);
        }
        out[(static_cast<size_t>(i) * out_limb_stride + b) * kN + idx] = r;
    }
}

// Sec 4.5 Fused ModDown + Rescale coeff-domain assembly kernel!
// Inputs (coeff domain, from a single batched INTT of |P|+1 primes):
//   in_P:    [|P|][batch][kN] (residues mod P)
//   in_drop: [batch][kN]      (residue mod q_l, the dropped prime!)
// Output (coeff domain, ready for ONE batched FwdNTT of `out_cnt = l` primes):
//   out_Y:   [l][batch][kN]   where Y_i = (X'_i + P * d) mod q_i,
//            d = center_{q_l}((x_{q_l} - X'_{q_l}) * P^{-1} mod q_l).
// Grid: dim3(kN / 256, batch), Block: 256
static __global__ void rns_fused_moddown_rescale_bconv_kernel(
    uint32_t* __restrict__ out_Y, const uint32_t* __restrict__ in_P,
    const uint32_t* __restrict__ in_drop, const BConvPlan* __restrict__ plan,
    const PrimeConst* __restrict__ primes, int batch, int in_P_stride,
    int out_stride) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int b = blockIdx.y;
    if (idx >= kN || b >= batch) return;

    const int K = plan->in_cnt;   // |P|
    const int M = plan->out_cnt;  // l (remaining primes 0..l-1)

    int32_t y[8];  // |P| <= 4
    double v_acc = 0.0;
    for (int j = 0; j < K; ++j) {
        const PrimeConst pc = primes[plan->in_pids[j]];
        uint32_t x = in_P[(static_cast<size_t>(j) * in_P_stride + b) * kN + idx];
        uint32_t u = mul_shoup_canon(x, plan->hat_inv[j], plan->hat_inv_q[j], pc.p);
        int32_t ys = (u > (pc.p >> 1)) ? static_cast<int32_t>(u) - static_cast<int32_t>(pc.p)
                                       : static_cast<int32_t>(u);
        y[j] = ys;
        v_acc += static_cast<double>(ys) * plan->inv_p[j];
    }
    const int64_t v = llround(v_acc);

    // Compute X'_{q_l} and d = center_{q_l}((x_{q_l} - X'_{q_l}) * P^{-1} mod q_l)
    const PrimeConst dc = primes[plan->drop_pid];
    const uint32_t qd = dc.p;
    int64_t sum_d = 0;
    for (int j = 0; j < K; ++j) {
        sum_d += static_cast<int64_t>(y[j]) *
                 static_cast<int64_t>(plan->drop_basis_mod[j]);
    }
    sum_d -= v * static_cast<int64_t>(plan->drop_M_mod);
    uint32_t X_drop;
    if (sum_d >= 0) {
        X_drop = reduce_u64_mod_p(static_cast<uint64_t>(sum_d), qd, dc.recip);
    } else {
        uint32_t mag =
            reduce_u64_mod_p(static_cast<uint64_t>(-sum_d), qd, dc.recip);
        X_drop = (mag == 0u) ? 0u : (qd - mag);
    }
    uint32_t x_drop = in_drop[static_cast<size_t>(b) * kN + idx];
    uint32_t diff_d = sub_mod(x_drop, X_drop, qd);
    uint32_t d_u = mul_shoup_canon(diff_d, plan->drop_P_inv, plan->drop_P_inv_q, qd);
    int64_t d_s = (d_u > (qd >> 1)) ? (static_cast<int64_t>(d_u) - static_cast<int64_t>(qd))
                                    : static_cast<int64_t>(d_u);

    // Assemble Y_i = (X'_i + P * d_s) mod q_i for all remaining primes i = 0..M-1
    for (int i = 0; i < M; ++i) {
        const PrimeConst qc = primes[plan->out_pids[i]];
        const uint32_t q = qc.p;
        int64_t sum = 0;
        for (int j = 0; j < K; ++j) {
            sum += static_cast<int64_t>(y[j]) *
                   static_cast<int64_t>(plan->basis_mod[j * kMaxPrimes + i]);
        }
        // Combine (-v + d_s) * (P mod q_i)! Notice how clean that is!
        sum += (d_s - v) * static_cast<int64_t>(plan->M_mod[i]);
        uint32_t r;
        if (sum >= 0) {
            r = reduce_u64_mod_p(static_cast<uint64_t>(sum), q, qc.recip);
        } else {
            uint32_t mag =
                reduce_u64_mod_p(static_cast<uint64_t>(-sum), q, qc.recip);
            r = (mag == 0u) ? 0u : (q - mag);
        }
        out_Y[(static_cast<size_t>(i) * out_stride + b) * kN + idx] = r;
    }
}

// Final subtract-and-scale kernel (shared by ModDown, Rescale, and Fused ModDown+Rescale):
// out[i] = (in_Q[i] - ntt_Y[i]) * scale[i] mod q_i
// (Optional: if add_base != nullptr, adds add_base[i] after scaling!)
// Grid: dim3(kN / 256, batch, num_out_limbs), Block: 256
static __global__ void rns_sub_scale_kernel(
    uint32_t* __restrict__ out, const uint32_t* __restrict__ in_Q,
    const uint32_t* __restrict__ ntt_Y, const uint32_t* __restrict__ add_base,
    const BConvPlan* __restrict__ plan, const PrimeConst* __restrict__ primes,
    int batch, int in_Q_stride, int ntt_Y_stride, int add_stride,
    int out_stride) {
    const int i = blockIdx.z;
    const int b = blockIdx.y;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= kN || b >= batch) return;

    const PrimeConst qc = primes[plan->out_pids[i]];
    const uint32_t q = qc.p;
    const uint32_t a = in_Q[(static_cast<size_t>(i) * in_Q_stride + b) * kN + idx];
    const uint32_t y = ntt_Y[(static_cast<size_t>(i) * ntt_Y_stride + b) * kN + idx];
    uint32_t diff = sub_mod(a, y, q);
    uint32_t res = mul_shoup_canon(diff, plan->M_inv_mod[i], plan->M_inv_mod_q[i], q);
    if (add_base) {
        uint32_t base_v =
            add_base[(static_cast<size_t>(i) * add_stride + b) * kN + idx];
        res = add_mod(res, base_v, q);
    }
    out[(static_cast<size_t>(i) * out_stride + b) * kN + idx] = res;
}

// Standalone 1-prime Rescale assembly (drops prime q_l from Q_l -> Q_{l-1}):
// Given coeff-domain residue `in_drop` mod q_l (already INTT'd), lifts centered
// d to all remaining primes i = 0..l-1.
// Grid: dim3(kN / 256, batch), Block: 256
static __global__ void rns_rescale_lift_kernel(
    uint32_t* __restrict__ out_Y, const uint32_t* __restrict__ in_drop,
    int drop_pid, const int* __restrict__ out_pids, int out_cnt,
    const PrimeConst* __restrict__ primes, int batch, int out_stride) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int b = blockIdx.y;
    if (idx >= kN || b >= batch) return;

    const uint32_t qd = primes[drop_pid].p;
    const uint32_t x = in_drop[static_cast<size_t>(b) * kN + idx];
    const bool neg = x > (qd >> 1);
    const uint32_t mag = neg ? (qd - x) : x;

    for (int i = 0; i < out_cnt; ++i) {
        const PrimeConst qc = primes[out_pids[i]];
        const uint32_t q = qc.p;
        uint32_t r = (mag < q) ? mag : reduce_u64_mod_p(mag, q, qc.recip);
        if (neg && r != 0u) r = q - r;
        out_Y[(static_cast<size_t>(i) * out_stride + b) * kN + idx] = r;
    }
}

// ---------------------------------------------------------------------------
// Hybrid Key-Switching MAC (supports single-key or multi-key hoisted!)
// For each limb `l` of extended basis Q_L P:
//   digit_ntt: [num_ext_limbs][num_digits][kN] (one decomposed ciphertext!)
//   keys_ntt:  [num_keys][num_ext_limbs][num_digits][2][kN] (Montgomery!)
//   out_ntt:   [num_ext_limbs][num_keys * 2][kN]
// Grid: dim3((kN / 4) / 256, num_keys, num_ext_limbs), Block: 256
// ---------------------------------------------------------------------------
static __global__ void rns_ks_mac_hoisted_kernel(
    uint32_t* __restrict__ out_ntt, const uint32_t* __restrict__ digit_ntt,
    const uint32_t* const* __restrict__ key_ptrs, int num_keys, int num_digits,
    int key_beta, int num_ext_limbs, const int* __restrict__ ext_pids,
    const PrimeConst* __restrict__ primes) {
    const int l = blockIdx.z;
    const int k_idx = blockIdx.y;
    const int vec_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (vec_idx >= (kN / 4) || k_idx >= num_keys) return;

    const PrimeConst pc = primes[ext_pids[l]];
    const uint32_t p = pc.p;
    const uint32_t p2 = pc.p2;
    const uint32_t pinv = pc.p_inv_neg;

    const uint4* __restrict__ d_base = reinterpret_cast<const uint4*>(
        digit_ntt + static_cast<size_t>(l) * num_digits * kN);
    const uint4* __restrict__ k_base = reinterpret_cast<const uint4*>(
        key_ptrs[k_idx] +
        static_cast<size_t>(ext_pids[l]) * key_beta * 2 * kN);

    uint64_t acc0[4] = {0ull, 0ull, 0ull, 0ull};
    uint64_t acc1[4] = {0ull, 0ull, 0ull, 0ull};
    // num_digits <= 8, so ALL digits accumulate in a SINGLE 64-bit pass!
    for (int d = 0; d < num_digits; ++d) {
        uint4 dv = d_base[static_cast<size_t>(d) * (kN / 4) + vec_idx];
        uint4 k0 = __ldg(
            k_base + (static_cast<size_t>(d) * 2 + 0) * (kN / 4) + vec_idx);
        uint4 k1 = __ldg(
            k_base + (static_cast<size_t>(d) * 2 + 1) * (kN / 4) + vec_idx);
        acc0[0] += static_cast<uint64_t>(dv.x) * k0.x;
        acc0[1] += static_cast<uint64_t>(dv.y) * k0.y;
        acc0[2] += static_cast<uint64_t>(dv.z) * k0.z;
        acc0[3] += static_cast<uint64_t>(dv.w) * k0.w;
        acc1[0] += static_cast<uint64_t>(dv.x) * k1.x;
        acc1[1] += static_cast<uint64_t>(dv.y) * k1.y;
        acc1[2] += static_cast<uint64_t>(dv.z) * k1.z;
        acc1[3] += static_cast<uint64_t>(dv.w) * k1.w;
    }

    uint4* __restrict__ o_base = reinterpret_cast<uint4*>(
        out_ntt +
        (static_cast<size_t>(l) * num_keys * 2 + static_cast<size_t>(k_idx) * 2) *
            kN);
    o_base[0 * (kN / 4) + vec_idx] = make_uint4(
        mont_reduce_sum8(acc0[0], p, p2, pinv),
        mont_reduce_sum8(acc0[1], p, p2, pinv),
        mont_reduce_sum8(acc0[2], p, p2, pinv),
        mont_reduce_sum8(acc0[3], p, p2, pinv));
    o_base[1 * (kN / 4) + vec_idx] = make_uint4(
        mont_reduce_sum8(acc1[0], p, p2, pinv),
        mont_reduce_sum8(acc1[1], p, p2, pinv),
        mont_reduce_sum8(acc1[2], p, p2, pinv),
        mont_reduce_sum8(acc1[3], p, p2, pinv));
}

// Batched single-key KS MAC for `batch` ciphertexts using the same key (e.g., relin!)
// digit_ntt: [num_ext_limbs][batch * num_digits][kN]
// out_ntt:   [num_ext_limbs][batch * 2][kN]
// Grid: dim3((kN / 4) / 256, batch, num_ext_limbs), Block: 256
static __global__ void rns_ks_mac_batch_kernel(
    uint32_t* __restrict__ out_ntt, const uint32_t* __restrict__ digit_ntt,
    const uint32_t* __restrict__ key_ntt, int batch, int num_digits,
    int key_beta, const int* __restrict__ ext_pids,
    const PrimeConst* __restrict__ primes) {
    const int l = blockIdx.z;
    const int b = blockIdx.y;
    const int vec_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (vec_idx >= (kN / 4) || b >= batch) return;

    const PrimeConst pc = primes[ext_pids[l]];
    const uint32_t p = pc.p;
    const uint32_t p2 = pc.p2;
    const uint32_t pinv = pc.p_inv_neg;

    const uint4* __restrict__ d_base = reinterpret_cast<const uint4*>(
        digit_ntt +
        (static_cast<size_t>(l) * batch * num_digits +
         static_cast<size_t>(b) * num_digits) *
            kN);
    const uint4* __restrict__ k_base = reinterpret_cast<const uint4*>(
        key_ntt + static_cast<size_t>(ext_pids[l]) * key_beta * 2 * kN);

    uint64_t acc0[4] = {0ull, 0ull, 0ull, 0ull};
    uint64_t acc1[4] = {0ull, 0ull, 0ull, 0ull};
    for (int d = 0; d < num_digits; ++d) {
        uint4 dv = d_base[static_cast<size_t>(d) * (kN / 4) + vec_idx];
        uint4 k0 = __ldg(
            k_base + (static_cast<size_t>(d) * 2 + 0) * (kN / 4) + vec_idx);
        uint4 k1 = __ldg(
            k_base + (static_cast<size_t>(d) * 2 + 1) * (kN / 4) + vec_idx);
        acc0[0] += static_cast<uint64_t>(dv.x) * k0.x;
        acc0[1] += static_cast<uint64_t>(dv.y) * k0.y;
        acc0[2] += static_cast<uint64_t>(dv.z) * k0.z;
        acc0[3] += static_cast<uint64_t>(dv.w) * k0.w;
        acc1[0] += static_cast<uint64_t>(dv.x) * k1.x;
        acc1[1] += static_cast<uint64_t>(dv.y) * k1.y;
        acc1[2] += static_cast<uint64_t>(dv.z) * k1.z;
        acc1[3] += static_cast<uint64_t>(dv.w) * k1.w;
    }

    uint4* __restrict__ o_base = reinterpret_cast<uint4*>(
        out_ntt +
        (static_cast<size_t>(l) * batch * 2 + static_cast<size_t>(b) * 2) * kN);
    o_base[0 * (kN / 4) + vec_idx] = make_uint4(
        mont_reduce_sum8(acc0[0], p, p2, pinv),
        mont_reduce_sum8(acc0[1], p, p2, pinv),
        mont_reduce_sum8(acc0[2], p, p2, pinv),
        mont_reduce_sum8(acc0[3], p, p2, pinv));
    o_base[1 * (kN / 4) + vec_idx] = make_uint4(
        mont_reduce_sum8(acc1[0], p, p2, pinv),
        mont_reduce_sum8(acc1[1], p, p2, pinv),
        mont_reduce_sum8(acc1[2], p, p2, pinv),
        mont_reduce_sum8(acc1[3], p, p2, pinv));
}

// Paired-key KS MAC: item b uses its own digit_ntt[b] AND its own key_ptrs[b]
// (used for batched giant-step rotations in CtS/StC!)
// Grid: dim3((kN / 4) / 256, batch, num_ext_limbs), Block: 256
static __global__ void rns_ks_mac_paired_keys_kernel(
    uint32_t* __restrict__ out_ntt, const uint32_t* __restrict__ digit_ntt,
    const uint32_t* const* __restrict__ key_ptrs, int batch, int num_digits,
    int key_beta, const int* __restrict__ ext_pids,
    const PrimeConst* __restrict__ primes) {
    const int l = blockIdx.z;
    const int b = blockIdx.y;
    const int vec_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (vec_idx >= (kN / 4) || b >= batch) return;

    const PrimeConst pc = primes[ext_pids[l]];
    const uint32_t p = pc.p, p2 = pc.p2, pinv = pc.p_inv_neg;

    const uint4* __restrict__ d_base = reinterpret_cast<const uint4*>(
        digit_ntt +
        (static_cast<size_t>(l) * batch * num_digits +
         static_cast<size_t>(b) * num_digits) *
            kN);
    const uint4* __restrict__ k_base = reinterpret_cast<const uint4*>(
        key_ptrs[b] + static_cast<size_t>(ext_pids[l]) * key_beta * 2 * kN);

    uint64_t acc0[4] = {0ull, 0ull, 0ull, 0ull};
    uint64_t acc1[4] = {0ull, 0ull, 0ull, 0ull};
    for (int d = 0; d < num_digits; ++d) {
        uint4 dv = d_base[static_cast<size_t>(d) * (kN / 4) + vec_idx];
        uint4 k0 = __ldg(
            k_base + (static_cast<size_t>(d) * 2 + 0) * (kN / 4) + vec_idx);
        uint4 k1 = __ldg(
            k_base + (static_cast<size_t>(d) * 2 + 1) * (kN / 4) + vec_idx);
        acc0[0] += static_cast<uint64_t>(dv.x) * k0.x;
        acc0[1] += static_cast<uint64_t>(dv.y) * k0.y;
        acc0[2] += static_cast<uint64_t>(dv.z) * k0.z;
        acc0[3] += static_cast<uint64_t>(dv.w) * k0.w;
        acc1[0] += static_cast<uint64_t>(dv.x) * k1.x;
        acc1[1] += static_cast<uint64_t>(dv.y) * k1.y;
        acc1[2] += static_cast<uint64_t>(dv.z) * k1.z;
        acc1[3] += static_cast<uint64_t>(dv.w) * k1.w;
    }

    uint4* __restrict__ o_base = reinterpret_cast<uint4*>(
        out_ntt +
        (static_cast<size_t>(l) * batch * 2 + static_cast<size_t>(b) * 2) * kN);
    o_base[0 * (kN / 4) + vec_idx] = make_uint4(
        mont_reduce_sum8(acc0[0], p, p2, pinv),
        mont_reduce_sum8(acc0[1], p, p2, pinv),
        mont_reduce_sum8(acc0[2], p, p2, pinv),
        mont_reduce_sum8(acc0[3], p, p2, pinv));
    o_base[1 * (kN / 4) + vec_idx] = make_uint4(
        mont_reduce_sum8(acc1[0], p, p2, pinv),
        mont_reduce_sum8(acc1[1], p, p2, pinv),
        mont_reduce_sum8(acc1[2], p, p2, pinv),
        mont_reduce_sum8(acc1[3], p, p2, pinv));
}

// ---------------------------------------------------------------------------
// NTT-domain Automorphism Permutation + optional base addition:
// Applies perm[i] = pi_k(i) to a ciphertext (2 polys) or adds permuted c0 to KS result!
// Grid: dim3(kN / 256, num_polys, num_limbs), Block: 256
// ---------------------------------------------------------------------------
static __global__ void rns_apply_perm_kernel(
    uint32_t* __restrict__ out, const uint32_t* __restrict__ in,
    const uint16_t* __restrict__ perm, int num_polys, int in_stride,
    int out_stride) {
    const int l = blockIdx.z;
    const int p = blockIdx.y;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= kN || p >= num_polys) return;

    uint16_t src_i = __ldg(perm + idx);
    out[(static_cast<size_t>(l) * out_stride + p) * kN + idx] =
        in[(static_cast<size_t>(l) * in_stride + p) * kN + src_i];
}

// Fused ModDown + Permute + Add c0 for hoisted baby-step rotations!
// For each rotation k = 0..num_keys-1:
//   c0_out[k][i] = ( (ks0[k][i] - ntt_Y0[k][i]) * P^{-1} + c0_in[perm_k[i]] ) mod q_l
//   c1_out[k][i] = ( (ks1[k][i] - ntt_Y1[k][i]) * P^{-1} ) mod q_l
//   (Notice: keys are ALREADY pre-permuted by psi_k in NTT domain, so ks0/ks1
//    are ALREADY in the rotated frame — only c0_in needs perm_k!)
// Grid: dim3(kN / 256, num_keys, num_out_limbs), Block: 256
static __global__ void rns_hoisted_rot_finish_kernel(
    uint32_t* __restrict__ out_babies,  // [num_out_limbs][out_batch * 2][kN]
    const uint32_t* __restrict__ ks_Q,  // [num_ext_limbs][num_keys * 2][kN]
    const uint32_t* __restrict__ ntt_Y, // [num_out_limbs][num_keys * 2][kN]
    const uint32_t* __restrict__ c0_in, // [num_out_limbs][kN] (stride in_c0_stride)
    const uint16_t* const* __restrict__ perms,  // [num_keys]
    const BConvPlan* __restrict__ plan, const PrimeConst* __restrict__ primes,
    int num_keys, int ks_stride, int ntt_Y_stride, int in_c0_stride,
    int out_stride, int out_offset_ct) {
    const int l = blockIdx.z;
    const int k = blockIdx.y;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= kN || k >= num_keys) return;

    const PrimeConst qc = primes[plan->out_pids[l]];
    const uint32_t q = qc.p;
    const uint32_t pinv = plan->M_inv_mod[l];
    const uint32_t pinvq = plan->M_inv_mod_q[l];

    uint16_t src_i = __ldg(perms[k] + idx);
    const size_t ks0_off =
        (static_cast<size_t>(l) * ks_stride + static_cast<size_t>(k) * 2 + 0) * kN + src_i;
    const size_t ks1_off =
        (static_cast<size_t>(l) * ks_stride + static_cast<size_t>(k) * 2 + 1) * kN + src_i;
    const size_t y0_off =
        (static_cast<size_t>(l) * ntt_Y_stride + static_cast<size_t>(k) * 2 + 0) * kN + src_i;
    const size_t y1_off =
        (static_cast<size_t>(l) * ntt_Y_stride + static_cast<size_t>(k) * 2 + 1) * kN + src_i;

    uint32_t d0 = mul_shoup_canon(sub_mod(ks_Q[ks0_off], ntt_Y[y0_off], q), pinv, pinvq, q);
    uint32_t d1 = mul_shoup_canon(sub_mod(ks_Q[ks1_off], ntt_Y[y1_off], q), pinv, pinvq, q);

    uint32_t c0_rot = c0_in[(static_cast<size_t>(l) * in_c0_stride) * kN + src_i];
    d0 = add_mod(d0, c0_rot, q);

    const size_t out_ct = static_cast<size_t>(out_offset_ct + k);
    out_babies[(static_cast<size_t>(l) * out_stride + out_ct * 2 + 0) * kN + idx] = d0;
    out_babies[(static_cast<size_t>(l) * out_stride + out_ct * 2 + 1) * kN + idx] = d1;
}

// ---------------------------------------------------------------------------
// Section 4.1 & 5.2: Fused OverModRaise Switch-Back + Partial Sum Kernels!
// Kernel 1: Accumulates T terms sum_{i=0}^{T-1} c1[perm_i[j]] * k_i[j] in 64-bit
// registers across ALL primes of Q_L * P (Montgomery keys, single digit c1!).
// Grid: dim3(kN / 256, num_ext_limbs), Block: 256
// ---------------------------------------------------------------------------
static __global__ void rns_overmodraise_kernel1(
    uint32_t* __restrict__ out_d01,      // [num_ext_limbs][2][kN]
    const uint32_t* __restrict__ c1_ntt, // [num_ext_limbs][kN]
    const uint32_t* const* __restrict__ ksk_ptrs, // [T], each [max_primes][2][kN] Mont
    const uint16_t* const* __restrict__ perms,    // [T], perm[j] = pi_{in}(j)
    int T, const int* __restrict__ ext_pids,
    const PrimeConst* __restrict__ primes) {
    const int l = blockIdx.y;
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= kN) return;

    const int pid = ext_pids[l];
    const PrimeConst pc = primes[pid];
    const uint32_t p = pc.p;
    const uint32_t p2 = pc.p2;
    const uint32_t pinv = pc.p_inv_neg;
    const uint32_t* __restrict__ c1_l = c1_ntt + static_cast<size_t>(l) * kN;

    uint32_t sum0 = 0u, sum1 = 0u;
    for (int i0 = 0; i0 < T; i0 += 8) {
        int ie = (i0 + 8 < T) ? (i0 + 8) : T;
        uint64_t acc0 = 0ull, acc1 = 0ull;
        for (int i = i0; i < ie; ++i) {
            uint16_t pj = __ldg(perms[i] + j);
            uint32_t cv = c1_l[pj];
            const uint32_t* __restrict__ kb =
                ksk_ptrs[i] + static_cast<size_t>(pid) * 2 * kN;
            uint32_t k0 = __ldg(kb + j);
            uint32_t k1 = __ldg(kb + kN + j);
            acc0 += static_cast<uint64_t>(cv) * k0;
            acc1 += static_cast<uint64_t>(cv) * k1;
        }
        sum0 = add_mod(sum0, mont_reduce_sum8(acc0, p, p2, pinv), p);
        sum1 = add_mod(sum1, mont_reduce_sum8(acc1, p, p2, pinv), p);
    }

    out_d01[(static_cast<size_t>(l) * 2 + 0) * kN + j] = sum0;
    out_d01[(static_cast<size_t>(l) * 2 + 1) * kN + j] = sum1;
}

// Kernel 2 (Sec 5.2): After ModDown by P' (mapping Q_L P -> Q_L A), adds
// sum_{i=0}^{T-1} c0[perm_i[j]] to d0_down[j] AND multiplies both (c0, c1)
// by the OverModRaise normalization integer C = round(c * A) mod q_l!
// Grid: dim3(kN / 256, num_qla_limbs), Block: 256
static __global__ void rns_overmodraise_kernel2(
    uint32_t* __restrict__ out_c01,      // [num_qla_limbs][2][kN]
    const uint32_t* __restrict__ d01_Q,  // [num_ext_limbs][2][kN] (before P' ModDown)
    const uint32_t* __restrict__ ntt_Y,  // [num_qla_limbs][2][kN] (from P' ModDown)
    const uint32_t* __restrict__ c0_ntt, // [num_qla_limbs][kN]
    const uint16_t* const* __restrict__ perms, int T,
    const BConvPlan* __restrict__ pprime_plan,
    const uint32_t* __restrict__ C_mod,   // [num_qla_limbs]
    const uint32_t* __restrict__ C_mod_q, // [num_qla_limbs] Shoup
    const PrimeConst* __restrict__ primes) {
    const int l = blockIdx.y;
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= kN) return;

    const PrimeConst qc = primes[pprime_plan->out_pids[l]];
    const uint32_t q = qc.p;
    const uint32_t pinv = pprime_plan->M_inv_mod[l];
    const uint32_t pinvq = pprime_plan->M_inv_mod_q[l];

    uint32_t d0 = mul_shoup_canon(
        sub_mod(d01_Q[(static_cast<size_t>(l) * 2 + 0) * kN + j],
                ntt_Y[(static_cast<size_t>(l) * 2 + 0) * kN + j], q),
        pinv, pinvq, q);
    uint32_t d1 = mul_shoup_canon(
        sub_mod(d01_Q[(static_cast<size_t>(l) * 2 + 1) * kN + j],
                ntt_Y[(static_cast<size_t>(l) * 2 + 1) * kN + j], q),
        pinv, pinvq, q);

    const uint32_t* __restrict__ c0_l = c0_ntt + static_cast<size_t>(l) * kN;
    uint32_t c0_sum = d0;
    for (int i = 0; i < T; ++i) {
        uint16_t pj = __ldg(perms[i] + j);
        c0_sum = add_mod(c0_sum, c0_l[pj], q);
    }

    // Multiply by OverModRaise integer C = round(c * A) mod q
    const uint32_t Cm = C_mod[l];
    const uint32_t Cmq = C_mod_q[l];
    out_c01[(static_cast<size_t>(l) * 2 + 0) * kN + j] =
        mul_shoup_canon(c0_sum, Cm, Cmq, q);
    out_c01[(static_cast<size_t>(l) * 2 + 1) * kN + j] =
        mul_shoup_canon(d1, Cm, Cmq, q);
}

// Lift a single-prime q0 RLWE ciphertext (coeff domain, in [0, q0)) into
// centered residues across all primes of `out_pids` (ready for FwdNTT).
// Grid: dim3(kN / 256, 2), Block: 256
static __global__ void rns_modraise_lift_kernel(
    uint32_t* __restrict__ out_c01,      // [out_cnt][2][kN] (stride 2)
    const uint32_t* __restrict__ in_q0,  // [2][kN]
    int q0_pid, const int* __restrict__ out_pids, int out_cnt,
    const PrimeConst* __restrict__ primes) {
    const int c = blockIdx.y;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= kN) return;

    const uint32_t q0 = primes[q0_pid].p;
    const uint32_t x = in_q0[static_cast<size_t>(c) * kN + idx];
    const bool neg = x > (q0 >> 1);
    const uint32_t mag = neg ? (q0 - x) : x;

    for (int i = 0; i < out_cnt; ++i) {
        const PrimeConst qc = primes[out_pids[i]];
        const uint32_t q = qc.p;
        uint32_t r = (mag < q) ? mag : reduce_u64_mod_p(mag, q, qc.recip);
        if (neg && r != 0u) r = q - r;
        out_c01[(static_cast<size_t>(i) * 2 + c) * kN + idx] = r;
    }
}

// ---------------------------------------------------------------------------
// Section 5.4: Sparse Block-Constant Plaintext Compressed BSGS MAC Kernel!
// In bit-reversed NTT order, a plaintext with diagonal period `per` has
// block-constant stride `g = kN / (2 * per)` (power of two, shift = log2(g)).
// Entry `idx` reads representative `pt[idx >> g_shift]`, shrinking memory
// footprint up to 1024x!
// baby_ntt: [num_limbs][num_babies * 2][kN]
// pt_comp:  [num_limbs][total_terms * rep_len] (Montgomery!)
// out_ntt:  [num_limbs][num_groups * 2][kN]
// Grid: dim3(kN / 256, num_groups, num_limbs), Block: 256
// ---------------------------------------------------------------------------
static __global__ void rns_bsgs_mac_compressed_kernel(
    uint32_t* __restrict__ out_ntt, const uint32_t* __restrict__ baby_ntt,
    const uint32_t* __restrict__ pt_comp, const int* __restrict__ group_offsets,
    const int* __restrict__ term_baby, int num_babies, int num_groups,
    int total_terms, int rep_len, int g_shift, const int* __restrict__ limb_pids,
    const PrimeConst* __restrict__ primes) {
    const int l = blockIdx.z;
    const int grp = blockIdx.y;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= kN || grp >= num_groups) return;

    const PrimeConst pc = primes[limb_pids[l]];
    const uint32_t p = pc.p;
    const uint32_t p2 = pc.p2;
    const uint32_t pinv = pc.p_inv_neg;

    const uint32_t* __restrict__ b_l =
        baby_ntt + static_cast<size_t>(l) * num_babies * 2 * kN;
    const uint32_t* __restrict__ pt_l =
        pt_comp + static_cast<size_t>(l) * total_terms * rep_len;

    const int rep_idx = idx >> g_shift;
    const int t_begin = group_offsets[grp];
    const int t_end = group_offsets[grp + 1];

    uint32_t sum0 = 0u, sum1 = 0u;
    for (int t0 = t_begin; t0 < t_end; t0 += 8) {
        int te = (t0 + 8 < t_end) ? (t0 + 8) : t_end;
        uint64_t acc0 = 0ull, acc1 = 0ull;
        for (int t = t0; t < te; ++t) {
            const int bid = term_baby[t];
            uint32_t pv = __ldg(pt_l + static_cast<size_t>(t) * rep_len + rep_idx);
            uint32_t b0 = b_l[(static_cast<size_t>(bid) * 2 + 0) * kN + idx];
            uint32_t b1 = b_l[(static_cast<size_t>(bid) * 2 + 1) * kN + idx];
            acc0 += static_cast<uint64_t>(b0) * pv;
            acc1 += static_cast<uint64_t>(b1) * pv;
        }
        sum0 = add_mod(sum0, mont_reduce_sum8(acc0, p, p2, pinv), p);
        sum1 = add_mod(sum1, mont_reduce_sum8(acc1, p, p2, pinv), p);
    }

    out_ntt[(static_cast<size_t>(l) * num_groups * 2 +
             static_cast<size_t>(grp) * 2 + 0) *
                kN +
            idx] = sum0;
    out_ntt[(static_cast<size_t>(l) * num_groups * 2 +
             static_cast<size_t>(grp) * 2 + 1) *
                kN +
            idx] = sum1;
}

// ---------------------------------------------------------------------------
// Section 3.2: Batched Paterson-Stockmeyer Leaf Weighted-Sum Kernel!
// Reads each baby-step ciphertext B_i ONCE and accumulates its contribution
// into ALL `num_leaves` leaves in a single pass!
// Supports real scalar weights (mod q_l) and complex weights (via constant-term
// polynomial or pre-encoded scalar i-polynomial in NTT domain!).
// For real polynomial weights (Chebyshev EvalExp):
//   weights: [num_leaves][num_limbs][k + 1] (Montgomery, index 0 = bias w0!)
//   leaf_num_limbs[leaf] = number of limbs of leaf (<= num_limbs)
//   basis_ptrs[0..k-1]: pointers to B_1 .. B_k, each [limbs][2][kN] (stride 2)
//   leaf_ptrs[0..num_leaves-1]: outputs, each [leaf_limbs][2][kN] (stride 2)
// Grid: dim3(kN / 256, max_limbs), Block: 256
// ---------------------------------------------------------------------------
static __global__ void rns_ps_batched_leaves_real_kernel(
    uint32_t* const* __restrict__ leaf_ptrs,
    const int* __restrict__ leaf_limbs,
    const uint32_t* const* __restrict__ basis_ptrs,
    const uint32_t* __restrict__ weights_mont,  // [num_leaves][max_limbs][k+1]
    const uint32_t* __restrict__ bias_mod,      // [num_leaves][max_limbs] (non-Mont)
    int num_leaves, int k_basis, int max_limbs,
    const int* __restrict__ limb_pids, const PrimeConst* __restrict__ primes) {
    const int l = blockIdx.y;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= kN || l >= max_limbs) return;

    const PrimeConst pc = primes[limb_pids[l]];
    const uint32_t p = pc.p;
    const uint32_t p2 = pc.p2;
    const uint32_t pinv = pc.p_inv_neg;

    // Load all k_basis baby-step elements ONCE into registers (k_basis <= 16)!
    uint32_t b0[16], b1[16];
    for (int i = 0; i < k_basis; ++i) {
        const uint32_t* __restrict__ bp = basis_ptrs[i];
        b0[i] = bp[(static_cast<size_t>(l) * 2 + 0) * kN + idx];
        b1[i] = bp[(static_cast<size_t>(l) * 2 + 1) * kN + idx];
    }

    for (int lf = 0; lf < num_leaves; ++lf) {
        if (l >= leaf_limbs[lf]) continue;
        const uint32_t* __restrict__ w =
            weights_mont +
            (static_cast<size_t>(lf) * max_limbs + l) * (k_basis + 1);
        uint32_t sum0 = bias_mod[lf * max_limbs + l];
        uint32_t sum1 = 0u;
        for (int i0 = 0; i0 < k_basis; i0 += 8) {
            int ie = (i0 + 8 < k_basis) ? (i0 + 8) : k_basis;
            uint64_t acc0 = 0ull, acc1 = 0ull;
            for (int i = i0; i < ie; ++i) {
                uint32_t wi = w[i + 1];
                acc0 += static_cast<uint64_t>(b0[i]) * wi;
                acc1 += static_cast<uint64_t>(b1[i]) * wi;
            }
            sum0 = add_mod(sum0, mont_reduce_sum8(acc0, p, p2, pinv), p);
            sum1 = add_mod(sum1, mont_reduce_sum8(acc1, p, p2, pinv), p);
        }
        uint32_t* __restrict__ out = leaf_ptrs[lf];
        out[(static_cast<size_t>(l) * 2 + 0) * kN + idx] = sum0;
        out[(static_cast<size_t>(l) * 2 + 1) * kN + idx] = sum1;
    }
}

// Complex-coefficient batched PS leaves (for complex EvalExp & EvalLUT power series!):
// Complex constant (re + i * im) in NTT domain is `re + im * ntt_i[l][idx]`,
// where `ntt_i` is the precomputed NTT of X^{N/2} (evaluates to +i at all slots!).
// Grid: dim3(kN / 256, max_limbs), Block: 256
static __global__ void rns_ps_batched_leaves_complex_kernel(
    uint32_t* const* __restrict__ leaf_ptrs,
    const int* __restrict__ leaf_limbs,
    const uint32_t* const* __restrict__ basis_ptrs,
    const uint32_t* __restrict__ w_re_mont,  // [num_leaves][max_limbs][k+1]
    const uint32_t* __restrict__ w_im_mont,  // [num_leaves][max_limbs][k+1]
    const uint32_t* __restrict__ bias_re,    // [num_leaves][max_limbs]
    const uint32_t* __restrict__ bias_im,    // [num_leaves][max_limbs]
    const uint32_t* __restrict__ ntt_i_mont, // [max_limbs][kN] (Montgomery of X^{N/2})
    int num_leaves, int k_basis, int max_limbs,
    const int* __restrict__ limb_pids, const PrimeConst* __restrict__ primes) {
    const int l = blockIdx.y;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= kN || l >= max_limbs) return;

    const PrimeConst pc = primes[limb_pids[l]];
    const uint32_t p = pc.p;
    const uint32_t p2 = pc.p2;
    const uint32_t pinv = pc.p_inv_neg;
    const uint32_t imag_m = __ldg(ntt_i_mont + static_cast<size_t>(l) * kN + idx);

    uint32_t b0[16], b1[16];
    for (int i = 0; i < k_basis; ++i) {
        const uint32_t* __restrict__ bp = basis_ptrs[i];
        b0[i] = bp[(static_cast<size_t>(l) * 2 + 0) * kN + idx];
        b1[i] = bp[(static_cast<size_t>(l) * 2 + 1) * kN + idx];
    }

    for (int lf = 0; lf < num_leaves; ++lf) {
        if (l >= leaf_limbs[lf]) continue;
        const uint32_t* __restrict__ wre =
            w_re_mont +
            (static_cast<size_t>(lf) * max_limbs + l) * (k_basis + 1);
        const uint32_t* __restrict__ wim =
            w_im_mont +
            (static_cast<size_t>(lf) * max_limbs + l) * (k_basis + 1);
        uint32_t sum0 =
            add_mod(bias_re[lf * max_limbs + l],
                    mul_mont(bias_im[lf * max_limbs + l], imag_m, p, pinv), p);
        uint32_t sum1 = 0u;
        for (int i0 = 0; i0 < k_basis; i0 += 8) {
            int ie = (i0 + 8 < k_basis) ? (i0 + 8) : k_basis;
            uint64_t acc0 = 0ull, acc1 = 0ull;
            for (int i = i0; i < ie; ++i) {
                uint32_t wi =
                    add_mod(wre[i + 1], mul_mont(wim[i + 1], imag_m, p, pinv), p);
                acc0 += static_cast<uint64_t>(b0[i]) * wi;
                acc1 += static_cast<uint64_t>(b1[i]) * wi;
            }
            sum0 = add_mod(sum0, mont_reduce_sum8(acc0, p, p2, pinv), p);
            sum1 = add_mod(sum1, mont_reduce_sum8(acc1, p, p2, pinv), p);
        }
        uint32_t* __restrict__ out = leaf_ptrs[lf];
        out[(static_cast<size_t>(l) * 2 + 0) * kN + idx] = sum0;
        out[(static_cast<size_t>(l) * 2 + 1) * kN + idx] = sum1;
    }
}

// ---------------------------------------------------------------------------
// Ciphertext Elementwise Arithmetic in Native 32-bit RNS NTT Domain
// ---------------------------------------------------------------------------
// Tensor product without relinearization: (d0, d1, d2) = (a0*b0, a0*b1 + a1*b0, a1*b1)
// Optional: if add_vs != nullptr (2 or 3 components), accumulates vs directly!
// Grid: dim3(kN / 256, num_limbs), Block: 256
static __global__ void rns_tensor_mul_kernel(
    uint32_t* __restrict__ out_d01,  // [num_limbs][2][kN]
    uint32_t* __restrict__ out_d2,   // [num_limbs][kN]
    const uint32_t* __restrict__ ct_a,
    const uint32_t* __restrict__ ct_b,
    const uint32_t* __restrict__ add_vs01,  // optional [num_limbs][2][kN]
    const uint32_t* __restrict__ add_vs2,   // optional [num_limbs][kN]
    int scale2_cheb,                        // if 1: multiplies product by 2 (for 2*Ti*Tj)
    const uint32_t* __restrict__ sub_const_c0, // optional [num_limbs] subtracted from d0 (e.g. -1 in 2*T^2-1)
    const uint32_t* __restrict__ sub_ct,    // optional [num_limbs][2][kN] subtracted from (d0,d1) (e.g. -T1)
    const int* __restrict__ limb_pids,
    const PrimeConst* __restrict__ primes) {
    const int l = blockIdx.y;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= kN) return;

    const PrimeConst pc = primes[limb_pids[l]];
    const uint32_t p = pc.p;
    const uint64_t recip = pc.recip;

    const size_t off0 = (static_cast<size_t>(l) * 2 + 0) * kN + idx;
    const size_t off1 = (static_cast<size_t>(l) * 2 + 1) * kN + idx;

    const uint32_t a0 = ct_a[off0], a1 = ct_a[off1];
    const uint32_t b0 = ct_b[off0], b1 = ct_b[off1];

    uint64_t p0 = static_cast<uint64_t>(a0) * b0;
    uint64_t p1 = static_cast<uint64_t>(a0) * b1 + static_cast<uint64_t>(a1) * b0;
    uint64_t p2 = static_cast<uint64_t>(a1) * b1;
    if (scale2_cheb) {
        p0 <<= 1;
        p1 <<= 1;
        p2 <<= 1;
    }

    uint32_t d0 = reduce_u64_mod_p(p0, p, recip);
    uint32_t d1 = reduce_u64_mod_p(p1, p, recip);
    uint32_t d2 = reduce_u64_mod_p(p2, p, recip);

    if (sub_const_c0) {
        d0 = sub_mod(d0, sub_const_c0[l], p);
    }
    if (sub_ct) {
        d0 = sub_mod(d0, sub_ct[off0], p);
        d1 = sub_mod(d1, sub_ct[off1], p);
    }
    if (add_vs01) {
        d0 = add_mod(d0, add_vs01[off0], p);
        d1 = add_mod(d1, add_vs01[off1], p);
    }
    if (add_vs2) {
        d2 = add_mod(d2, add_vs2[static_cast<size_t>(l) * kN + idx], p);
    }

    out_d01[off0] = d0;
    out_d01[off1] = d1;
    out_d2[static_cast<size_t>(l) * kN + idx] = d2;
}

// Elementwise ct_out = ct_a + ct_b (or ct_a - ct_b if is_sub=1)
static __global__ void rns_ct_addsub_kernel(
    uint32_t* __restrict__ out, const uint32_t* __restrict__ a,
    const uint32_t* __restrict__ b, int is_sub,
    const int* __restrict__ limb_pids, const PrimeConst* __restrict__ primes) {
    const int l = blockIdx.y;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= kN) return;
    const uint32_t p = primes[limb_pids[l]].p;
    const size_t o0 = (static_cast<size_t>(l) * 2 + 0) * kN + idx;
    const size_t o1 = (static_cast<size_t>(l) * 2 + 1) * kN + idx;
    if (is_sub) {
        out[o0] = sub_mod(a[o0], b[o0], p);
        out[o1] = sub_mod(a[o1], b[o1], p);
    } else {
        out[o0] = add_mod(a[o0], b[o0], p);
        out[o1] = add_mod(a[o1], b[o1], p);
    }
}

// Multiply ciphertext by scalar mod q_l (with optional bias added to c0)
static __global__ void rns_ct_scalar_mul_kernel(
    uint32_t* __restrict__ out, const uint32_t* __restrict__ in,
    const uint32_t* __restrict__ s_mod, const uint32_t* __restrict__ s_mod_q,
    const uint32_t* __restrict__ bias_c0, const int* __restrict__ limb_pids,
    const PrimeConst* __restrict__ primes) {
    const int l = blockIdx.y;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= kN) return;
    const uint32_t p = primes[limb_pids[l]].p;
    const uint32_t sm = s_mod[l], smq = s_mod_q[l];
    const size_t o0 = (static_cast<size_t>(l) * 2 + 0) * kN + idx;
    const size_t o1 = (static_cast<size_t>(l) * 2 + 1) * kN + idx;
    uint32_t r0 = mul_shoup_canon(in[o0], sm, smq, p);
    if (bias_c0) r0 = add_mod(r0, bias_c0[l], p);
    out[o0] = r0;
    out[o1] = mul_shoup_canon(in[o1], sm, smq, p);
}

// Multiply ciphertext by i (X^{N/2}, ntt_i_mont) or split (re, im) = (w+conj(w), -i*(w-conj(w)))
static __global__ void rns_split_re_im_kernel(
    uint32_t* __restrict__ out_re, uint32_t* __restrict__ out_im,
    const uint32_t* __restrict__ w, const uint32_t* __restrict__ w_conj,
    const uint32_t* __restrict__ ntt_neg_i_mont,
    const int* __restrict__ limb_pids, const PrimeConst* __restrict__ primes) {
    const int l = blockIdx.y;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= kN) return;
    const PrimeConst pc = primes[limb_pids[l]];
    const uint32_t p = pc.p, pinv = pc.p_inv_neg;
    const uint32_t neg_i =
        __ldg(ntt_neg_i_mont + static_cast<size_t>(l) * kN + idx);
    const size_t o0 = (static_cast<size_t>(l) * 2 + 0) * kN + idx;
    const size_t o1 = (static_cast<size_t>(l) * 2 + 1) * kN + idx;
    uint32_t w0 = w[o0], w1 = w[o1];
    uint32_t c0 = w_conj[o0], c1 = w_conj[o1];
    out_re[o0] = add_mod(w0, c0, p);
    out_re[o1] = add_mod(w1, c1, p);
    if (out_im) {
        out_im[o0] = mul_mont(sub_mod(w0, c0, p), neg_i, p, pinv);
        out_im[o1] = mul_mont(sub_mod(w1, c1, p), neg_i, p, pinv);
    }
}

// Combine re + i * im -> out (for full packing before StC!)
static __global__ void rns_combine_re_im_kernel(
    uint32_t* __restrict__ out, const uint32_t* __restrict__ in_re,
    const uint32_t* __restrict__ in_im, const uint32_t* __restrict__ ntt_i_mont,
    const int* __restrict__ limb_pids, const PrimeConst* __restrict__ primes) {
    const int l = blockIdx.y;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= kN) return;
    const PrimeConst pc = primes[limb_pids[l]];
    const uint32_t p = pc.p, pinv = pc.p_inv_neg;
    const uint32_t pos_i = __ldg(ntt_i_mont + static_cast<size_t>(l) * kN + idx);
    const size_t o0 = (static_cast<size_t>(l) * 2 + 0) * kN + idx;
    const size_t o1 = (static_cast<size_t>(l) * 2 + 1) * kN + idx;
    out[o0] = add_mod(in_re[o0], mul_mont(in_im[o0], pos_i, p, pinv), p);
    out[o1] = add_mod(in_re[o1], mul_mont(in_im[o1], pos_i, p, pinv), p);
}

// ---------------------------------------------------------------------------
// Fast 2-Prime, 2-Digit (16-bit signed) TLWE -> RLWE Packing at N = 16384!
// Packs up to 16384 lvl1param (n=1024) TLWEs directly into 2-prime RNS
// Q_pack = q0 * q_aux (~55 bits) under uniform ternary secret s!
// Fused unpack (signed 16-bit digits) + forward 16384-pt NTT:
// Grid: dim3(num_rows = 2048, 2), Block: 1024 threads, 64 KiB dynamic smem!
// ---------------------------------------------------------------------------
static __global__ __launch_bounds__(1024, 1) void rns16384_fwd_unpack_tlwe16_kernel(
    uint32_t* __restrict__ out_ntt,  // [2][num_rows][kN]
    const uint32_t* __restrict__ d_tlwe, size_t in_stride, int count,
    int slot_stride, int num_rows, const uint2* __restrict__ all_fwd_w2,
    const PrimeConst* __restrict__ primes, const int* __restrict__ pack_pids) {
    extern __shared__ uint32_t smem[];
    const int row = blockIdx.x;
    const int l = blockIdx.y;  // 0 (q0) or 1 (q_aux)
    const int pid = pack_pids[l];
    const PrimeConst pc = primes[pid];
    const uint32_t p = pc.p;
    const uint2* __restrict__ w2 = all_fwd_w2 + static_cast<size_t>(pid) * kN;
    uint32_t* __restrict__ dst =
        out_ntt + (static_cast<size_t>(l) * num_rows + row) * kN;

    const int tid = threadIdx.x;
    const int word_idx = row >> 1;   // 0..1023
    const int half_idx = row & 1;    // 0 = low 16 bits, 1 = high 16 bits
    uint32_t r[16];
#pragma unroll
    for (int k = 0; k < 16; ++k) {
        int coeff = tid + k * 1024;
        uint32_t v = 0u;
        // For sparse packing (count <= n < N/2), place j-th TLWE at coeff j * slot_stride!
        if ((coeff & (slot_stride - 1)) == 0) {
            int j = coeff / slot_stride;
            if (j < count) {
                uint32_t w =
                    __ldg(d_tlwe + static_cast<size_t>(j) * in_stride + word_idx);
                // Signed balanced 16-bit decomposition: w = d0 + 2^16 * d1 (mod 2^32)
                int32_t d0 = static_cast<int16_t>(w & 0xffffu);
                int32_t carry = (d0 < 0) ? 1 : 0;
                int32_t d1 = static_cast<int16_t>((w >> 16) + carry);
                int32_t d = (half_idx == 0) ? d0 : d1;
                v = (d >= 0) ? static_cast<uint32_t>(d)
                             : (p - static_cast<uint32_t>(-d));
            }
        }
        r[k] = v;
    }

    ntt16384_fwd_core(r, smem, dst, w2, p, pc.p2, tid);
}

// Split-K Packing MAC for 2048 rows x 2 primes (uint4 coalesced)
static __global__ void rns16384_packing_mac_splitk_kernel(
    uint32_t* __restrict__ partial_out,   // [2][num_splits * 2][kN]
    const uint32_t* __restrict__ digit_ntt,
    const uint32_t* __restrict__ key_ntt, // [2][num_rows * 2][kN] Mont
    int num_rows, int num_splits, const int* __restrict__ pack_pids,
    const PrimeConst* __restrict__ primes) {
    const int l = blockIdx.z;
    const int split = blockIdx.y;
    const int vec_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (vec_idx >= (kN / 4)) return;

    const PrimeConst pc = primes[pack_pids[l]];
    const uint32_t p = pc.p, p2 = pc.p2, pinv = pc.p_inv_neg;

    const int rows_per_split = (num_rows + num_splits - 1) / num_splits;
    const int r_begin = split * rows_per_split;
    const int r_end = (r_begin + rows_per_split < num_rows)
                          ? (r_begin + rows_per_split)
                          : num_rows;

    const uint4* __restrict__ d_base = reinterpret_cast<const uint4*>(
        digit_ntt + static_cast<size_t>(l) * num_rows * kN);
    const uint4* __restrict__ k_base = reinterpret_cast<const uint4*>(
        key_ntt + static_cast<size_t>(l) * num_rows * 2 * kN);

    uint32_t sum0[4] = {0u, 0u, 0u, 0u};
    uint32_t sum1[4] = {0u, 0u, 0u, 0u};

    for (int r0 = r_begin; r0 < r_end; r0 += 8) {
        int re = (r0 + 8 < r_end) ? (r0 + 8) : r_end;
        uint64_t acc0[4] = {0ull, 0ull, 0ull, 0ull};
        uint64_t acc1[4] = {0ull, 0ull, 0ull, 0ull};
        for (int r = r0; r < re; ++r) {
            uint4 d = d_base[static_cast<size_t>(r) * (kN / 4) + vec_idx];
            uint4 k0 = __ldg(
                k_base + (static_cast<size_t>(r) * 2 + 0) * (kN / 4) + vec_idx);
            uint4 k1 = __ldg(
                k_base + (static_cast<size_t>(r) * 2 + 1) * (kN / 4) + vec_idx);
            acc0[0] += static_cast<uint64_t>(d.x) * k0.x;
            acc0[1] += static_cast<uint64_t>(d.y) * k0.y;
            acc0[2] += static_cast<uint64_t>(d.z) * k0.z;
            acc0[3] += static_cast<uint64_t>(d.w) * k0.w;
            acc1[0] += static_cast<uint64_t>(d.x) * k1.x;
            acc1[1] += static_cast<uint64_t>(d.y) * k1.y;
            acc1[2] += static_cast<uint64_t>(d.z) * k1.z;
            acc1[3] += static_cast<uint64_t>(d.w) * k1.w;
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            sum0[j] = add_mod(sum0[j], mont_reduce_sum8(acc0[j], p, p2, pinv), p);
            sum1[j] = add_mod(sum1[j], mont_reduce_sum8(acc1[j], p, p2, pinv), p);
        }
    }

    uint4* __restrict__ o_base = reinterpret_cast<uint4*>(
        partial_out +
        (static_cast<size_t>(l) * num_splits * 2 + static_cast<size_t>(split) * 2) *
            kN);
    o_base[0 * (kN / 4) + vec_idx] =
        make_uint4(sum0[0], sum0[1], sum0[2], sum0[3]);
    o_base[1 * (kN / 4) + vec_idx] =
        make_uint4(sum1[0], sum1[1], sum1[2], sum1[3]);
}

// Reduce split-K partial sums (NTT domain)
static __global__ void rns16384_packing_reduce_splitk_kernel(
    uint32_t* __restrict__ out_ntt,  // [2][2][kN]
    const uint32_t* __restrict__ partial_in, int num_splits,
    const int* __restrict__ pack_pids, const PrimeConst* __restrict__ primes) {
    const int l = blockIdx.y;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= kN) return;
    const uint32_t p = primes[pack_pids[l]].p;
    uint32_t s0 = 0u, s1 = 0u;
    for (int sp = 0; sp < num_splits; ++sp) {
        s0 = add_mod(
            s0,
            partial_in[(static_cast<size_t>(l) * num_splits * 2 + sp * 2 + 0) * kN +
                       idx],
            p);
        s1 = add_mod(
            s1,
            partial_in[(static_cast<size_t>(l) * num_splits * 2 + sp * 2 + 1) * kN +
                       idx],
            p);
    }
    out_ntt[(static_cast<size_t>(l) * 2 + 0) * kN + idx] = s0;
    out_ntt[(static_cast<size_t>(l) * 2 + 1) * kN + idx] = s1;
}

// Packing finish (coeff domain):
// Takes INTT'd 2-prime packed sum (c0, c1) mod (q0, q_aux), negates it (since
// b - a*s has minus sign!), adds scaled TLWE body b_j (doubled phase: 2*b_j * Q_pack / 2^32),
// rescales by q_aux -> lands at q0, and subtracts round(q0/4) on c0 for active slots
// so TFHE +-1/8 lands at {0, -1/2} (peaks of cos(2*pi*x))!
// Grid: dim3(kN / 256, 2), Block: 256
static __global__ void rns16384_packing_finish_q0_kernel(
    uint32_t* __restrict__ out_q0,    // [2][kN] (coeff domain mod q0)
    const uint32_t* __restrict__ in_2p,  // [2][2][kN] (l=0: q0, l=1: q_aux)
    const uint32_t* __restrict__ d_tlwe, size_t in_stride, int count,
    int slot_stride, int tlwe_n, uint32_t q0, uint32_t q_aux,
    uint32_t q_aux_inv_q0, uint32_t q_aux_inv_q0_q, uint64_t q0_recip,
    uint32_t quarter_q0) {
    const int c = blockIdx.y;  // 0 = body (c0), 1 = mask (c1)
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= kN) return;

    // Raw RLWE convention in this engine: decrypt = c0 + c1 * s!
    // Packing key row encrypts (+s_tfhe * radix * scale) under s:
    //   k0 + k1 * s = +s_tfhe * radix * scale + e.
    // We want: c0 + c1 * s = scale * (b - a * s_tfhe) = scale * b - sum d_r * (k0 + k1 * s).
    // So c0 = scale * b - sum d_r * k0, c1 = - sum d_r * k1!
    uint32_t v0 = in_2p[(0 * 2 + c) * kN + idx];
    uint32_t v1 = in_2p[(1 * 2 + c) * kN + idx];
    v0 = (v0 == 0u) ? 0u : (q0 - v0);
    v1 = (v1 == 0u) ? 0u : (q_aux - v1);

    // Rescale exact 2-prime (v0 mod q0, v1 mod q_aux) by q_aux -> mod q0:
    //   res = (v0 - center_{q_aux}(v1)) * q_aux^{-1} mod q0!
    // And if c == 0 (body), add scaled TLWE b_j = round(2 * b_j * q0 / 2^32) - quarter_q0
    // directly after rescale (exact to 0.5 LSB of q0, zero error!).
    const bool neg = v1 > (q_aux >> 1);
    const uint32_t mag = neg ? (q_aux - v1) : v1;
    uint32_t r1_mod_q0 = (mag < q0) ? mag : reduce_u64_mod_p(mag, q0, q0_recip);
    if (neg && r1_mod_q0 != 0u) r1_mod_q0 = q0 - r1_mod_q0;

    uint32_t diff = sub_mod(v0, r1_mod_q0, q0);
    uint32_t res = mul_shoup_canon(diff, q_aux_inv_q0, q_aux_inv_q0_q, q0);

    if (c == 0 && (idx & (slot_stride - 1)) == 0) {
        int j = idx / slot_stride;
        if (j < count) {
            uint32_t b_u32 =
                __ldg(d_tlwe + static_cast<size_t>(j) * in_stride + tlwe_n);
            // Multiply phase by 2 (wrapping mod 1) -> uint32_t b2 = b_u32 << 1!
            // Then scale to q0: round(b2 * q0 / 2^32)
            uint32_t b2 = b_u32 << 1;
            uint64_t num = static_cast<uint64_t>(b2) * q0 + (1ull << 31);
            uint32_t b_q0 = static_cast<uint32_t>(num >> 32);
            if (b_q0 >= q0) b_q0 -= q0;
            res = add_mod(res, b_q0, q0);
            res = sub_mod(res, quarter_q0, q0);
        }
    }
    out_q0[static_cast<size_t>(c) * kN + idx] = res;
}

// ---------------------------------------------------------------------------
// Output ModSwitch (q0 -> 2^32) + 16-row Base-4 Subring Switch (N=16384 ->
// 16 x lvl1param(1024) TRLWEs) over 2 exact 30-bit primes!
// ---------------------------------------------------------------------------
// Step A: ModSwitch q0 -> 2^32 (and optionally multiply by factor/shift)
// Input in_q0: [2][kN] (coeff domain mod q0), encrypting c0 + c1*s = (q0/8)*m!
// Output out_u32: [2][kN] uint32_t (mod 2^32), encrypting (2^32/8)*m = +-mu!
static __global__ void rns16384_modswitch_q0_to_u32_kernel(
    uint32_t* __restrict__ out_u32, const uint32_t* __restrict__ in_q0,
    uint32_t q0) {
    const int c = blockIdx.y;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= kN) return;

    uint32_t x = in_q0[static_cast<size_t>(c) * kN + idx];
    // Signed centered lift in (-q0/2, q0/2], then round(x * 2^32 / q0) mod 2^32
    int64_t xs = (x > (q0 >> 1))
                     ? (static_cast<int64_t>(x) - static_cast<int64_t>(q0))
                     : static_cast<int64_t>(x);
    int64_t half = q0 >> 1;
    int64_t scaled = (xs >= 0) ? ((xs << 32) + half) / static_cast<int64_t>(q0)
                               : -((((-xs) << 32) + half) / static_cast<int64_t>(q0));
    out_u32[static_cast<size_t>(c) * kN + idx] = static_cast<uint32_t>(scaled);
}

// Step B: Fused 16-row base-4 decomposition of c1 (u32) + 16384-pt Forward NTT (2 primes!)
// Grid: dim3(16, 2), Block: 1024 threads, 64 KiB dynamic smem
static __global__ __launch_bounds__(1024, 1) void rns16384_subring_decompose_fwd_kernel(
    uint32_t* __restrict__ out_ntt,  // [2][16][kN]
    const uint32_t* __restrict__ in_c1_u32,
    const uint2* __restrict__ all_fwd_w2,
    const PrimeConst* __restrict__ primes, const int* __restrict__ sr_pids) {
    extern __shared__ uint32_t smem[];
    const int row = blockIdx.x;  // 0..15
    const int l = blockIdx.y;    // 0..1
    const int pid = sr_pids[l];
    const PrimeConst pc = primes[pid];
    const uint32_t p = pc.p;
    const uint2* __restrict__ w2 = all_fwd_w2 + static_cast<size_t>(pid) * kN;
    uint32_t* __restrict__ dst =
        out_ntt + (static_cast<size_t>(l) * 16 + row) * kN;

    // Balanced base-4 (2-bit) decomposition of uint32_t: offset = 0xaaaaaaaa
    const uint32_t offset = 0xaaaaaaaau;
    const int shift = (15 - row) * 2;
    const int tid = threadIdx.x;
    uint32_t r[16];
#pragma unroll
    for (int k = 0; k < 16; ++k) {
        uint32_t a = in_c1_u32[tid + k * 1024] + offset;
        int32_t d = static_cast<int32_t>((a >> shift) & 3u) - 2;
        r[k] = (d >= 0) ? static_cast<uint32_t>(d)
                        : (p - static_cast<uint32_t>(-d));
    }

    ntt16384_fwd_core(r, smem, dst, w2, p, pc.p2, tid);
}

// Step C: Subring 16-row MAC over 2 primes (uint4 coalesced)
static __global__ void rns16384_subring_mac_kernel(
    uint32_t* __restrict__ out_ntt,  // [2][2][kN]
    const uint32_t* __restrict__ digit_ntt,
    const uint32_t* __restrict__ key_ntt,  // [2][16 * 2][kN] Mont
    const int* __restrict__ sr_pids, const PrimeConst* __restrict__ primes) {
    const int l = blockIdx.y;
    const int vec_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (vec_idx >= (kN / 4)) return;

    const PrimeConst pc = primes[sr_pids[l]];
    const uint32_t p = pc.p, p2 = pc.p2, pinv = pc.p_inv_neg;
    const uint4* __restrict__ d_base = reinterpret_cast<const uint4*>(
        digit_ntt + static_cast<size_t>(l) * 16 * kN);
    const uint4* __restrict__ k_base = reinterpret_cast<const uint4*>(
        key_ntt + static_cast<size_t>(l) * 16 * 2 * kN);

    uint32_t sum0[4] = {0u, 0u, 0u, 0u};
    uint32_t sum1[4] = {0u, 0u, 0u, 0u};
    for (int r0 = 0; r0 < 16; r0 += 8) {
        uint64_t acc0[4] = {0ull, 0ull, 0ull, 0ull};
        uint64_t acc1[4] = {0ull, 0ull, 0ull, 0ull};
        for (int r = r0; r < r0 + 8; ++r) {
            uint4 dv = d_base[static_cast<size_t>(r) * (kN / 4) + vec_idx];
            uint4 k0 = __ldg(
                k_base + (static_cast<size_t>(r) * 2 + 0) * (kN / 4) + vec_idx);
            uint4 k1 = __ldg(
                k_base + (static_cast<size_t>(r) * 2 + 1) * (kN / 4) + vec_idx);
            acc0[0] += static_cast<uint64_t>(dv.x) * k0.x;
            acc0[1] += static_cast<uint64_t>(dv.y) * k0.y;
            acc0[2] += static_cast<uint64_t>(dv.z) * k0.z;
            acc0[3] += static_cast<uint64_t>(dv.w) * k0.w;
            acc1[0] += static_cast<uint64_t>(dv.x) * k1.x;
            acc1[1] += static_cast<uint64_t>(dv.y) * k1.y;
            acc1[2] += static_cast<uint64_t>(dv.z) * k1.z;
            acc1[3] += static_cast<uint64_t>(dv.w) * k1.w;
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            sum0[j] = add_mod(sum0[j], mont_reduce_sum8(acc0[j], p, p2, pinv), p);
            sum1[j] = add_mod(sum1[j], mont_reduce_sum8(acc1[j], p, p2, pinv), p);
        }
    }
    uint4* __restrict__ o_base =
        reinterpret_cast<uint4*>(out_ntt + static_cast<size_t>(l) * 2 * kN);
    o_base[0 * (kN / 4) + vec_idx] =
        make_uint4(sum0[0], sum0[1], sum0[2], sum0[3]);
    o_base[1 * (kN / 4) + vec_idx] =
        make_uint4(sum1[0], sum1[1], sum1[2], sum1[3]);
}

// Step D: 2-prime exact Garner CRT mod 2^32 + split into 16 lvl1param(1024) TRLWEs!
// Note: TFHEpp TRLWE convention is b - a*s (ct[0]=a, ct[1]=b), whereas CKKS RNS
// here is c0 + c1*s (c0=body, c1=mask). Subring key encrypts (+s_ckks) under
// embedded TFHE secret s_tfhe(X^16) using TFHE convention (k_b - k_a * s_tfhe = +s_ckks):
//   c0 + c1 * s_ckks = c0 + sum d_r * (k_b - k_a * s_tfhe)
//                    = (c0 + sum d_r * k_b) - (sum d_r * k_a) * s_tfhe!
// So TFHE mask a = sum d_r * k_a (comp 0), TFHE body b = c0 + sum d_r * k_b (comp 1)!
// Grid: dim3(kN / 256), Block: 256
static __global__ void rns16384_subring_crt_split_kernel(
    uint32_t* __restrict__ out_split_trlwe,  // [16][2][1024]
    const uint32_t* __restrict__ prod_2p,    // [2][2][kN] (INTT'd: l=0,1; c=0,1)
    const uint32_t* __restrict__ in_c0_u32,  // [kN] (body c0 mod 2^32)
    uint32_t p0, uint32_t p1, uint32_t inv_p0_mod_p1, uint32_t inv_p0_mod_p1_q,
    uint32_t M_mod_2_32) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= kN) return;

    auto crt2 = [&](uint32_t r0, uint32_t r1) -> uint32_t {
        uint32_t r0_mod_p1 = (r0 >= p1) ? (r0 - p1) : r0;
        uint32_t diff = r1 + p1 - r0_mod_p1;
        uint32_t d1 = mul_shoup_canon(diff, inv_p0_mod_p1, inv_p0_mod_p1_q, p1);
        uint32_t val = r0 + p0 * d1;
        if (d1 > (p1 >> 1)) val -= M_mod_2_32;
        return val;
    };

    uint32_t a_val = crt2(prod_2p[(0 * 2 + 0) * kN + i],
                          prod_2p[(1 * 2 + 0) * kN + i]);
    uint32_t b_val = crt2(prod_2p[(0 * 2 + 1) * kN + i],
                          prod_2p[(1 * 2 + 1) * kN + i]);

    const int r = i & 15;   // 0..15 (which of 16 lvl1 TRLWEs)
    const int j = i >> 4;   // 0..1023 (coeff inside lvl1 TRLWE)
    out_split_trlwe[(r * 2 + 0) * 1024 + j] = a_val;
    out_split_trlwe[(r * 2 + 1) * 1024 + j] = in_c0_u32[i] + b_val;
}

// SampleExtractIndex for 16 split lvl1param(1024) TRLWEs -> `count` TLWEs
// Coefficient `coeff = i * slot_stride` lives in TRLWE `r = coeff & 15`, index `k = coeff >> 4`!
// Grid: dim3(count), Block: 256
static __global__ void rns16384_subring_extract_tlwe_kernel(
    uint32_t* __restrict__ out_tlwe, size_t out_stride,
    const uint32_t* __restrict__ split_trlwe, int count, int slot_stride) {
    const int idx = blockIdx.x;
    if (idx >= count) return;
    const int coeff = idx * slot_stride;
    const int r = coeff & 15;
    const int k = coeff >> 4;
    const uint32_t* __restrict__ tr_a = split_trlwe + (r * 2 + 0) * 1024;
    const uint32_t* __restrict__ tr_b = split_trlwe + (r * 2 + 1) * 1024;
    uint32_t* __restrict__ dst = out_tlwe + static_cast<size_t>(idx) * out_stride;

    for (int t = threadIdx.x; t < 1024; t += blockDim.x) {
        dst[t] = (t <= k) ? tr_a[k - t] : (0u - tr_a[1024 + k - t]);
    }
    if (threadIdx.x == 0) dst[1024] = tr_b[k];
}

// SampleExtractIndex -> InvSampleExtractIndex(0) directly into `count` RAM TRLWE cells!
// Grid: dim3(count), Block: 256
static __global__ void rns16384_subring_extract_to_trlwe_kernel(
    uint32_t* __restrict__ out_trlwe, const uint32_t* __restrict__ split_trlwe,
    int count, int slot_stride) {
    const int idx = blockIdx.x;
    if (idx >= count) return;
    const int coeff = idx * slot_stride;
    const int r = coeff & 15;
    const int k = coeff >> 4;
    const uint32_t* __restrict__ tr_a = split_trlwe + (r * 2 + 0) * 1024;
    const uint32_t* __restrict__ tr_b = split_trlwe + (r * 2 + 1) * 1024;
    uint32_t* __restrict__ dst_a = out_trlwe + static_cast<size_t>(idx) * 2048;
    uint32_t* __restrict__ dst_b = dst_a + 1024;

    for (int t = threadIdx.x; t < 1024; t += blockDim.x) {
        // InvSampleExtractIndex(0): a_out[0] = tlwe[0], a_out[t] = -tlwe[1024 - t] (t > 0)
        uint32_t tlwe_t = (t == 0) ? tr_a[k]
                                   : (((1024 - t) <= k)
                                          ? (0u - tr_a[k - (1024 - t)])
                                          : tr_a[k + t]);
        dst_a[t] = tlwe_t;
        dst_b[t] = (t == 0) ? tr_b[k] : 0u;
    }
}

// ---------------------------------------------------------------------------
// Hoisted Giant-Step Accumulation in Extended Basis Q_l * P (Sec 4.5!)
// Accumulates group 0 (scaled by P mod q_l) + rotated groups g = 1..G-1
// (ks_Q + c0[perm_g] * P) into ONE extended-basis ciphertext `acc_ext`
// so ALL G giant steps share ONE single Sec 4.5 Fused ModDown + Rescale!
// Grid: dim3(kN / 256, num_ext_limbs), Block: 256
// ---------------------------------------------------------------------------
static __global__ void rns_giant_accumulate_ext_kernel(
    uint32_t* __restrict__ acc_ext,       // [num_ext_limbs][2][kN]
    const uint32_t* __restrict__ groups,  // [num_q_limbs][G * 2][kN] (NTT)
    const uint32_t* __restrict__ ks_ext,  // [num_ext_limbs][(G-1) * 2][kN] (NTT)
    const uint16_t* const* __restrict__ perms,  // [G-1], for g = 1..G-1
    int G, int num_q_limbs, const uint32_t* __restrict__ P_mod_q,
    const uint32_t* __restrict__ P_mod_q_q, const int* __restrict__ ext_pids,
    const PrimeConst* __restrict__ primes) {
    const int l = blockIdx.y;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= kN) return;

    const uint32_t p = primes[ext_pids[l]].p;
    uint32_t s0 = 0u, s1 = 0u;

    // Sum all key-switched products for g = 1..G-1 across ALL limbs (Q and P),
    // applying automorphism perm[r] in NTT domain (keys target psi_r^{-1}(s)!)
    const int num_rot = G - 1;
    if (num_rot > 0) {
        const uint32_t* __restrict__ ks_l =
            ks_ext + static_cast<size_t>(l) * num_rot * 2 * kN;
        for (int r = 0; r < num_rot; ++r) {
            uint16_t pj = __ldg(perms[r] + idx);
            s0 = add_mod(s0, ks_l[(static_cast<size_t>(r) * 2 + 0) * kN + pj], p);
            s1 = add_mod(s1, ks_l[(static_cast<size_t>(r) * 2 + 1) * kN + pj], p);
        }
    }

    // For Q-limbs only (l < num_q_limbs): add group 0 * P and permuted c0[g] * P!
    // (In P-limbs, P == 0 mod p_j, so group 0 and c0[g] contribute 0!)
    if (l < num_q_limbs) {
        const uint32_t Pm = P_mod_q[l];
        const uint32_t Pmq = P_mod_q_q[l];
        const uint32_t* __restrict__ g_l =
            groups + static_cast<size_t>(l) * G * 2 * kN;
        uint32_t g0_c0 = g_l[0 * kN + idx];
        uint32_t g0_c1 = g_l[1 * kN + idx];
        for (int r = 0; r < num_rot; ++r) {
            uint16_t pj = __ldg(perms[r] + idx);
            g0_c0 = add_mod(
                g0_c0, g_l[(static_cast<size_t>(r + 1) * 2 + 0) * kN + pj], p);
        }
        s0 = add_mod(s0, mul_shoup_canon(g0_c0, Pm, Pmq, p), p);
        s1 = add_mod(s1, mul_shoup_canon(g0_c1, Pm, Pmq, p), p);
    }

    acc_ext[(static_cast<size_t>(l) * 2 + 0) * kN + idx] = s0;
    acc_ext[(static_cast<size_t>(l) * 2 + 1) * kN + idx] = s1;
}

// Add (d0, d1) * P into ks_ext for single/batch Relin + Sec 4.5 Fused ModDown+Rescale!
// (For Q-limbs: acc0 = ks0 + d0*P, acc1 = ks1 + d1*P; for P-limbs: acc = ks!)
// Grid: dim3(kN / 256, batch, num_ext_limbs), Block: 256
static __global__ void rns_relin_add_base_ext_kernel(
    uint32_t* __restrict__ ks_ext,       // [num_ext_limbs][batch * 2][kN] (in-place!)
    const uint32_t* __restrict__ d01,    // [num_q_limbs][batch * 2][kN]
    int batch, int num_q_limbs, const uint32_t* __restrict__ P_mod_q,
    const uint32_t* __restrict__ P_mod_q_q, const int* __restrict__ ext_pids,
    const PrimeConst* __restrict__ primes) {
    const int l = blockIdx.z;
    const int b = blockIdx.y;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= kN || b >= batch || l >= num_q_limbs) return;

    const uint32_t p = primes[ext_pids[l]].p;
    const uint32_t Pm = P_mod_q[l];
    const uint32_t Pmq = P_mod_q_q[l];
    const size_t off0 =
        (static_cast<size_t>(l) * batch * 2 + static_cast<size_t>(b) * 2 + 0) * kN + idx;
    const size_t off1 = off0 + kN;
    ks_ext[off0] = add_mod(ks_ext[off0], mul_shoup_canon(d01[off0], Pm, Pmq, p), p);
    ks_ext[off1] = add_mod(ks_ext[off1], mul_shoup_canon(d01[off1], Pm, Pmq, p), p);
}

// Gather single polynomial component `comp` (0 or 1) from a ciphertext [L][2][kN]
// (or batch of ciphertexts [L][batch*2][kN]) into contiguous [L][batch][kN]
// Grid: dim3(kN / 256, batch, num_limbs), Block: 256
static __global__ void rns_extract_comp_kernel(
    uint32_t* __restrict__ out, const uint32_t* __restrict__ in_ct, int comp,
    int batch, int in_ct_offset, int in_ct_stride, int out_stride) {
    const int l = blockIdx.z;
    const int b = blockIdx.y;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= kN || b >= batch) return;
    out[(static_cast<size_t>(l) * out_stride + b) * kN + idx] =
        in_ct[(static_cast<size_t>(l) * in_ct_stride +
               static_cast<size_t>(in_ct_offset + b) * 2 + comp) *
                  kN +
              idx];
}

// Copy limb-strided RNS buffer (e.g. placing a digit's own NTT limbs into digit_ntt)
// Grid: dim3(kN / 256, batch, num_limbs), Block: 256
static __global__ void rns_copy_limbs_kernel(
    uint32_t* __restrict__ dst, const uint32_t* __restrict__ src, int batch,
    int src_limb_offset, int src_poly_offset, int src_stride,
    int dst_limb_offset, int dst_poly_offset, int dst_stride) {
    const int l = blockIdx.z;
    const int b = blockIdx.y;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= kN || b >= batch) return;
    dst[(static_cast<size_t>(dst_limb_offset + l) * dst_stride +
         dst_poly_offset + b) *
            kN +
        idx] = src[(static_cast<size_t>(src_limb_offset + l) * src_stride +
                    src_poly_offset + b) *
                       kN +
                   idx];
}

// Multi-digit ModUp coeff-domain BConv in ONE kernel launch!
// Expands `batch` polynomials (each having `num_q_limbs` coeff-domain limbs)
// into `num_digits` digits across ALL `num_ext_limbs` of Q_l * P!
// For each digit d = 0..num_digits-1 (owning limbs [d_start..d_end)):
//   - For output limb l in [d_start..d_end): direct copy from in_coeff!
//   - For all other output limbs l: exact centered BConv from digit d's limbs!
// Output layout: out_digits[ext_limb][batch * num_digits + b * num_digits + d][kN]
// Grid: dim3(kN / 256, batch * num_digits), Block: 256
static __global__ void rns_modup_all_digits_kernel(
    uint32_t* __restrict__ out_digits, const uint32_t* __restrict__ in_coeff,
    const BConvPlan* __restrict__ digit_plans,  // [num_digits]
    const int* __restrict__ d_starts,           // [num_digits]
    const int* __restrict__ d_ends,             // [num_digits]
    const int* __restrict__ ext_pids, int batch, int num_digits,
    int num_ext_limbs, int in_stride, const PrimeConst* __restrict__ primes) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int bd = blockIdx.y;
    if (idx >= kN || bd >= batch * num_digits) return;

    const int b = bd / num_digits;
    const int d = bd - b * num_digits;
    const BConvPlan& plan = digit_plans[d];
    const int K = plan.in_cnt;
    const int d_start = d_starts[d];
    const int d_end = d_ends[d];

    int32_t y[4];  // each digit has <= 4 limbs
    double v_acc = 0.0;
    for (int j = 0; j < K; ++j) {
        const PrimeConst pc = primes[plan.in_pids[j]];
        uint32_t x =
            in_coeff[(static_cast<size_t>(d_start + j) * in_stride + b) * kN + idx];
        uint32_t u = mul_shoup_canon(x, plan.hat_inv[j], plan.hat_inv_q[j], pc.p);
        int32_t ys = (u > (pc.p >> 1))
                         ? (static_cast<int32_t>(u) - static_cast<int32_t>(pc.p))
                         : static_cast<int32_t>(u);
        y[j] = ys;
        v_acc += static_cast<double>(ys) * plan.inv_p[j];
    }
    const int64_t v = llround(v_acc);

    const int out_stride = batch * num_digits;
    for (int l = 0; l < num_ext_limbs; ++l) {
        uint32_t r;
        if (l >= d_start && l < d_end) {
            r = in_coeff[(static_cast<size_t>(l) * in_stride + b) * kN + idx];
        } else {
            const PrimeConst qc = primes[ext_pids[l]];
            const uint32_t q = qc.p;
            int64_t sum = 0;
            for (int j = 0; j < K; ++j) {
                sum += static_cast<int64_t>(y[j]) *
                       static_cast<int64_t>(plan.basis_mod[j * kMaxPrimes + l]);
            }
            sum -= v * static_cast<int64_t>(plan.M_mod[l]);
            if (sum >= 0) {
                r = reduce_u64_mod_p(static_cast<uint64_t>(sum), q, qc.recip);
            } else {
                uint32_t mag =
                    reduce_u64_mod_p(static_cast<uint64_t>(-sum), q, qc.recip);
                r = (mag == 0u) ? 0u : (q - mag);
            }
        }
        out_digits[(static_cast<size_t>(l) * out_stride + bd) * kN + idx] = r;
    }
}

}  // namespace cufhe::ckks_rns32
