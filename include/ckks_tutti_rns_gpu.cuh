#pragma once

#include <array>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "error_gpu.cuh"
#include "gpu_runtime.cuh"

namespace cufhe::ckks_tutti {

static constexpr int kNBit = 13;
static constexpr int kN = 1 << kNBit;   // 8192
static constexpr int kHalfN = kN >> 1;  // 4096
static constexpr int kMaxPrimes = 10;   // Up to 10 30-bit primes (~300 bits)
static constexpr int kMaxLimbs = 4;     // Up to 256-bit torus

// First 10 30-bit NTT-friendly primes from TFHEpp::modular_rns32::primes
// (all < 2^30 and == 1 mod 2^17).
struct PrimeSpec {
    uint32_t p;
    uint32_t g;
};

static constexpr PrimeSpec kPrimeSpecs[kMaxPrimes] = {
    {1073479681u, 11u}, {1071513601u, 23u}, {1070727169u, 11u},
    {1068236801u, 3u},  {1065484289u, 3u},  {1064697857u, 3u},
    {1062862849u, 7u},  {1062469633u, 5u},  {1060765697u, 3u},
    {1056440321u, 3u},
};

struct PrimeConst {
    uint32_t p;
    uint32_t p2;
    uint32_t p_inv_neg;  // -p^{-1} mod 2^32
    uint32_t r_mod_p;    // 2^32 mod p
    uint32_t r2_mod_p;   // 2^64 mod p
    uint32_t inv_n;      // N^{-1} mod p
    uint32_t inv_n_q;    // floor((inv_n << 32) / p)
    uint32_t pad;
    uint64_t recip;      // floor(2^64 / p) for exact 4-instruction u64 % p
};

// Precomputed CRT table for a given prime count K (2..10).
struct CrtTable {
    uint64_t basis[kMaxPrimes][kMaxLimbs];          // (M / p_i) mod 2^256
    uint64_t multiples[kMaxPrimes + 1][kMaxLimbs];  // q * M mod 2^256
    uint32_t inv[kMaxPrimes];                       // (M / p_i)^{-1} mod p_i
    uint32_t inv_q[kMaxPrimes];                     // Shoup quotient of inv
    uint64_t recip[kMaxPrimes];                     // floor(2^64 / p_i)
    // Exact Garner fallback tables.
    uint64_t garner_prefix[kMaxPrimes][kMaxLimbs];
    uint32_t garner_inv[kMaxPrimes][kMaxPrimes];
    uint32_t garner_inv_q[kMaxPrimes][kMaxPrimes];
};

// Device-wide NTT/CRT tables stored in global memory per GPU.
struct RnsDeviceTables {
    PrimeConst primes[kMaxPrimes];
    uint2* d_fwd_w2 = nullptr;   // [kMaxPrimes][kN]: {w, w_q} packed for LDG.E.64
    uint2* d_inv_w2 = nullptr;   // [kMaxPrimes][kN]: {w, w_q} packed for LDG.E.64
    CrtTable* d_crt = nullptr;   // [kMaxPrimes + 1], indexed by K (2..kMaxPrimes)
    uint16_t* d_m_to_slot_br = nullptr;  // [kHalfN]
    double2* d_ifft_twiddles = nullptr;  // [kHalfN]
    double2* d_untwist = nullptr;        // [kHalfN]
    bool initialized = false;
};

// ---------------------------------------------------------------------------
// 256-bit (4-limb) unsigned integer arithmetic (fully unrolled -> registers!)
// ---------------------------------------------------------------------------
struct UInt256 {
    uint64_t w[4];
};

__host__ __device__ __forceinline__ UInt256 u256_zero() {
    return {{0ull, 0ull, 0ull, 0ull}};
}

__host__ __device__ __forceinline__ UInt256 u256_from_u64(uint64_t v) {
    return {{v, 0ull, 0ull, 0ull}};
}

__host__ __device__ __forceinline__ UInt256 u256_add(const UInt256& a,
                                                     const UInt256& b) {
    UInt256 r;
    uint64_t c = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        uint64_t s1 = a.w[i] + b.w[i];
        uint64_t c1 = (s1 < a.w[i]);
        uint64_t s2 = s1 + c;
        uint64_t c2 = (s2 < s1);
        r.w[i] = s2;
        c = c1 + c2;
    }
    return r;
}

__host__ __device__ __forceinline__ UInt256 u256_sub(const UInt256& a,
                                                     const UInt256& b) {
    UInt256 r;
    uint64_t borrow = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        uint64_t d1 = a.w[i] - b.w[i];
        uint64_t b1 = (a.w[i] < b.w[i]);
        uint64_t d2 = d1 - borrow;
        uint64_t b2 = (d1 < borrow);
        r.w[i] = d2;
        borrow = b1 + b2;
    }
    return r;
}

__host__ __device__ __forceinline__ UInt256 u256_neg(const UInt256& a) {
    return u256_sub(u256_zero(), a);
}

__host__ __device__ __forceinline__ UInt256 u256_mask_bits(const UInt256& a,
                                                           int bits) {
    UInt256 r;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        int lo = i * 64;
        if (bits >= lo + 64)
            r.w[i] = a.w[i];
        else if (bits <= lo)
            r.w[i] = 0ull;
        else
            r.w[i] = a.w[i] & ((1ull << (bits - lo)) - 1ull);
    }
    return r;
}

__host__ __device__ __forceinline__ bool u256_get_bit(const UInt256& a,
                                                      int bit) {
    uint64_t word = (bit < 64)    ? a.w[0]
                    : (bit < 128) ? a.w[1]
                    : (bit < 192) ? a.w[2]
                                  : a.w[3];
    return ((word >> (bit & 63)) & 1ull) != 0ull;
}

__host__ __device__ __forceinline__ UInt256 u256_set_bit(int bit) {
    UInt256 r = u256_zero();
    uint64_t m = 1ull << (bit & 63);
    int limb = bit >> 6;
    if (limb == 0) r.w[0] = m;
    else if (limb == 1) r.w[1] = m;
    else if (limb == 2) r.w[2] = m;
    else if (limb == 3) r.w[3] = m;
    return r;
}

__host__ __device__ __forceinline__ UInt256 u256_shl(const UInt256& a,
                                                     int shift) {
    if (shift <= 0) return a;
    if (shift >= 256) return u256_zero();
    int ws = shift >> 6;
    int bs = shift & 63;
    UInt256 t = u256_zero();
    if (ws == 0) {
        t = a;
    } else if (ws == 1) {
        t.w[1] = a.w[0];
        t.w[2] = a.w[1];
        t.w[3] = a.w[2];
    } else if (ws == 2) {
        t.w[2] = a.w[0];
        t.w[3] = a.w[1];
    } else {
        t.w[3] = a.w[0];
    }
    if (bs == 0) return t;
    UInt256 r;
    r.w[0] = t.w[0] << bs;
    r.w[1] = (t.w[1] << bs) | (t.w[0] >> (64 - bs));
    r.w[2] = (t.w[2] << bs) | (t.w[1] >> (64 - bs));
    r.w[3] = (t.w[3] << bs) | (t.w[2] >> (64 - bs));
    return r;
}

__host__ __device__ __forceinline__ UInt256 u256_shr(const UInt256& a,
                                                     int shift) {
    if (shift <= 0) return a;
    if (shift >= 256) return u256_zero();
    int ws = shift >> 6;
    int bs = shift & 63;
    UInt256 t = u256_zero();
    if (ws == 0) {
        t = a;
    } else if (ws == 1) {
        t.w[0] = a.w[1];
        t.w[1] = a.w[2];
        t.w[2] = a.w[3];
    } else if (ws == 2) {
        t.w[0] = a.w[2];
        t.w[1] = a.w[3];
    } else {
        t.w[0] = a.w[3];
    }
    if (bs == 0) return t;
    UInt256 r;
    r.w[0] = (t.w[0] >> bs) | (t.w[1] << (64 - bs));
    r.w[1] = (t.w[1] >> bs) | (t.w[2] << (64 - bs));
    r.w[2] = (t.w[2] >> bs) | (t.w[3] << (64 - bs));
    r.w[3] = t.w[3] >> bs;
    return r;
}

// Sign-extend from LogQ bits to full 256 bits (matches centeredLevelToTorus).
__host__ __device__ __forceinline__ UInt256 u256_center_level(const UInt256& v,
                                                              int log_q) {
    UInt256 m = u256_mask_bits(v, log_q);
    if (log_q >= 256 || !u256_get_bit(m, log_q - 1)) return m;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        int lo = i * 64;
        if (log_q <= lo)
            m.w[i] = ~0ull;
        else if (log_q < lo + 64)
            m.w[i] |= (~0ull) << (log_q - lo);
    }
    return m;
}

// Exact match to TFHEpp::ckks_detail::roundedLevelRightShift<P, LogQ, Drop>.
__host__ __device__ __forceinline__ UInt256
u256_rounded_rshift(UInt256 value, int log_q, int drop_bits) {
    int out_q = log_q - drop_bits;
    value = u256_mask_bits(value, log_q);
    bool negative = u256_get_bit(value, log_q - 1);
    UInt256 half = u256_set_bit(drop_bits - 1);
    if (!negative) {
        UInt256 shifted = u256_shr(u256_add(value, half), drop_bits);
        return u256_mask_bits(shifted, out_q);
    }
    UInt256 mag = u256_mask_bits(u256_neg(value), log_q);
    UInt256 rounded = u256_shr(u256_add(mag, half), drop_bits);
    return u256_mask_bits(u256_neg(rounded), out_q);
}

// Extract up to 64 bits starting at bit position `shift` from register UInt256.
__host__ __device__ __forceinline__ uint64_t u256_extract_u64(const UInt256& a,
                                                              int shift) {
    int ws = shift >> 6;
    int bs = shift & 63;
    uint64_t lo = (ws == 0) ? a.w[0] : (ws == 1) ? a.w[1] : (ws == 2) ? a.w[2] : a.w[3];
    if (bs == 0) return lo;
    uint64_t hi = (ws == 0) ? a.w[1] : (ws == 1) ? a.w[2] : (ws == 2) ? a.w[3] : 0ull;
    return (lo >> bs) | (hi << (64 - bs));
}

// ---------------------------------------------------------------------------
// 30-bit modular arithmetic primitives (ZERO integer divisions!)
// ---------------------------------------------------------------------------
__device__ __forceinline__ uint32_t reduce_u64_mod_p(uint64_t x, uint32_t p,
                                                     uint64_t recip) {
    uint64_t q = __umul64hi(x, recip);
    uint32_t r = static_cast<uint32_t>(x - q * p);  // provably in [0, 2p)
    return r >= p ? r - p : r;
}

__device__ __forceinline__ uint32_t mul_shoup_lazy(uint32_t x, uint32_t w,
                                                   uint32_t w_q, uint32_t p) {
    uint32_t q = __umulhi(x, w_q);
    return x * w - q * p;  // in [0, 2p) for all x < 2^32
}

__device__ __forceinline__ uint32_t mul_shoup_canon(uint32_t x, uint32_t w,
                                                    uint32_t w_q, uint32_t p) {
    uint32_t r = mul_shoup_lazy(x, w, w_q, p);
    return r >= p ? r - p : r;
}

// Reduce an accumulated sum of <= 8 products (< 8*p^2 < 2^63) via Montgomery,
// returning (acc * 2^{-32}) mod p in [0, p).
__device__ __forceinline__ uint32_t mont_reduce_sum8(uint64_t acc, uint32_t p,
                                                     uint32_t p2,
                                                     uint32_t p_inv_neg) {
    uint32_t lo = static_cast<uint32_t>(acc);
    uint32_t hi = static_cast<uint32_t>(acc >> 32);
    uint32_t m = lo * p_inv_neg;
    uint64_t t = static_cast<uint64_t>(lo) + static_cast<uint64_t>(m) * p;
    uint32_t r = hi + static_cast<uint32_t>(t >> 32);  // < 3p < 2^32
    if (r >= p2) r -= p2;
    if (r >= p) r -= p;
    return r;
}

__device__ __forceinline__ uint32_t mul_mont(uint32_t a, uint32_t b, uint32_t p,
                                             uint32_t p_inv_neg) {
    uint64_t prod = static_cast<uint64_t>(a) * b;
    uint32_t m = static_cast<uint32_t>(prod) * p_inv_neg;
    uint64_t t = prod + static_cast<uint64_t>(m) * p;
    uint32_t r = static_cast<uint32_t>(t >> 32);
    return r >= p ? r - p : r;
}

__device__ __forceinline__ uint32_t add_mod(uint32_t a, uint32_t b,
                                            uint32_t p) {
    uint32_t s = a + b;
    return s >= p ? s - p : s;
}

__device__ __forceinline__ void fwd_bfly(uint32_t& u, uint32_t& v, uint2 tw,
                                         uint32_t p, uint32_t p2) {
    uint32_t t = mul_shoup_lazy(v, tw.x, tw.y, p);
    uint32_t a = u + t;
    if (a >= p2) a -= p2;
    uint32_t b = u + p2 - t;
    if (b >= p2) b -= p2;
    u = a;
    v = b;
}

__device__ __forceinline__ void inv_bfly(uint32_t& u, uint32_t& v, uint2 tw,
                                         uint32_t p, uint32_t p2) {
    uint32_t a = u + v;
    if (a >= p2) a -= p2;
    uint32_t diff = u + p2 - v;  // in (0, 4p) < 2^32
    uint32_t b = mul_shoup_lazy(diff, tw.x, tw.y, p);
    u = a;
    v = b;
}

// Fast signed i64 mod p (zero division when |v| < p, Barrett fallback otherwise).
__device__ __forceinline__ uint32_t fast_signed_i64_mod_p(int64_t v,
                                                          uint32_t p,
                                                          uint64_t recip) {
    if (v >= 0) {
        uint64_t u = static_cast<uint64_t>(v);
        return (u < p) ? static_cast<uint32_t>(u) : reduce_u64_mod_p(u, p, recip);
    }
    uint64_t mag = static_cast<uint64_t>(-v);
    uint32_t r =
        (mag < p) ? static_cast<uint32_t>(mag) : reduce_u64_mod_p(mag, p, recip);
    return r == 0u ? 0u : p - r;
}

__device__ __forceinline__ uint32_t u256_mod_p_fast(const UInt256& v, int limbs,
                                                    const PrimeConst& pc) {
    uint64_t acc = 0ull;
    if (limbs >= 4) acc = reduce_u64_mod_p(v.w[3], pc.p, pc.recip);
    if (limbs >= 3)
        acc = reduce_u64_mod_p(acc * pc.r2_mod_p + reduce_u64_mod_p(v.w[2], pc.p, pc.recip),
                               pc.p, pc.recip);
    if (limbs >= 2)
        acc = reduce_u64_mod_p(acc * pc.r2_mod_p + reduce_u64_mod_p(v.w[1], pc.p, pc.recip),
                               pc.p, pc.recip);
    acc = reduce_u64_mod_p(acc * pc.r2_mod_p + reduce_u64_mod_p(v.w[0], pc.p, pc.recip),
                           pc.p, pc.recip);
    return static_cast<uint32_t>(acc);
}

// ---------------------------------------------------------------------------
// Core device helper: stages 0..12 forward NTT on registers r[0..15]
// (SkipStage0 = true when r[8..15] == 0, e.g., TLWE packing with count <= 4096!)
// ---------------------------------------------------------------------------
template <bool SkipStage0>
__device__ __forceinline__ void ntt8192_fwd_core(
    uint32_t r[16], uint32_t* __restrict__ smem, uint32_t* __restrict__ dst,
    const uint2* __restrict__ w2_tab, uint32_t p, uint32_t p2, int tid) {
    if constexpr (SkipStage0) {
#pragma unroll
        for (int k = 0; k < 8; ++k) r[k + 8] = r[k];
    } else {
        uint2 tw = __ldg(w2_tab + 1);
#pragma unroll
        for (int k = 0; k < 8; ++k) fwd_bfly(r[k], r[k + 8], tw, p, p2);
    }
    // Stage 1: m = 2
    {
        uint2 tw0 = __ldg(w2_tab + 2);
        uint2 tw1 = __ldg(w2_tab + 3);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            fwd_bfly(r[k], r[k + 4], tw0, p, p2);
            fwd_bfly(r[k + 8], r[k + 12], tw1, p, p2);
        }
    }
    // Stage 2: m = 4
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint2 tw = __ldg(w2_tab + 4 + j);
        fwd_bfly(r[4 * j + 0], r[4 * j + 2], tw, p, p2);
        fwd_bfly(r[4 * j + 1], r[4 * j + 3], tw, p, p2);
    }
    // Stage 3: m = 8
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        uint2 tw = __ldg(w2_tab + 8 + j);
        fwd_bfly(r[2 * j], r[2 * j + 1], tw, p, p2);
    }

#pragma unroll
    for (int k = 0; k < 16; ++k) smem[tid + k * 512] = r[k];
    __syncthreads();

    const int block512 = tid >> 5;
    const int lane = tid & 31;
    const int base512 = block512 * 512;
#pragma unroll
    for (int k = 0; k < 16; ++k) r[k] = smem[base512 + k * 32 + lane];

    // Stage 4: m = 16
    {
        uint2 tw = __ldg(w2_tab + 16 + block512);
#pragma unroll
        for (int k = 0; k < 8; ++k) fwd_bfly(r[k], r[k + 8], tw, p, p2);
    }
    // Stage 5: m = 32
    {
        uint2 tw0 = __ldg(w2_tab + 32 + block512 * 2 + 0);
        uint2 tw1 = __ldg(w2_tab + 32 + block512 * 2 + 1);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            fwd_bfly(r[k], r[k + 4], tw0, p, p2);
            fwd_bfly(r[k + 8], r[k + 12], tw1, p, p2);
        }
    }
    // Stage 6: m = 64
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint2 tw = __ldg(w2_tab + 64 + block512 * 4 + j);
        fwd_bfly(r[4 * j + 0], r[4 * j + 2], tw, p, p2);
        fwd_bfly(r[4 * j + 1], r[4 * j + 3], tw, p, p2);
    }
    // Stage 7: m = 128
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        uint2 tw = __ldg(w2_tab + 128 + block512 * 8 + j);
        fwd_bfly(r[2 * j], r[2 * j + 1], tw, p, p2);
    }

    // Stages 8..12 via warp shuffles with packed uint2 __ldg loads!
    const bool hi16 = (lane & 16) != 0;
    const bool hi8 = (lane & 8) != 0;
    const bool hi4 = (lane & 4) != 0;
    const bool hi2 = (lane & 2) != 0;
    const bool hi1 = (lane & 1) != 0;
    const int sh9 = lane >> 4;
    const int sh10 = lane >> 3;
    const int sh11 = lane >> 2;
    const int sh12 = lane >> 1;

#pragma unroll
    for (int k = 0; k < 16; ++k) {
        uint32_t val = r[k];
        const int sub32 = block512 * 16 + k;

        {
            uint2 tw = __ldg(w2_tab + 256 + sub32);
            uint32_t x = hi16 ? mul_shoup_lazy(val, tw.x, tw.y, p) : val;
            uint32_t peer = __shfl_xor_sync(0xffffffffu, x, 16);
            uint32_t res = hi16 ? (peer + p2 - x) : (x + peer);
            if (res >= p2) res -= p2;
            val = res;
        }
        {
            uint2 tw = __ldg(w2_tab + 512 + (sub32 << 1) + sh9);
            uint32_t x = hi8 ? mul_shoup_lazy(val, tw.x, tw.y, p) : val;
            uint32_t peer = __shfl_xor_sync(0xffffffffu, x, 8);
            uint32_t res = hi8 ? (peer + p2 - x) : (x + peer);
            if (res >= p2) res -= p2;
            val = res;
        }
        {
            uint2 tw = __ldg(w2_tab + 1024 + (sub32 << 2) + sh10);
            uint32_t x = hi4 ? mul_shoup_lazy(val, tw.x, tw.y, p) : val;
            uint32_t peer = __shfl_xor_sync(0xffffffffu, x, 4);
            uint32_t res = hi4 ? (peer + p2 - x) : (x + peer);
            if (res >= p2) res -= p2;
            val = res;
        }
        {
            uint2 tw = __ldg(w2_tab + 2048 + (sub32 << 3) + sh11);
            uint32_t x = hi2 ? mul_shoup_lazy(val, tw.x, tw.y, p) : val;
            uint32_t peer = __shfl_xor_sync(0xffffffffu, x, 2);
            uint32_t res = hi2 ? (peer + p2 - x) : (x + peer);
            if (res >= p2) res -= p2;
            val = res;
        }
        {
            uint2 tw = __ldg(w2_tab + 4096 + (sub32 << 4) + sh12);
            uint32_t x = hi1 ? mul_shoup_lazy(val, tw.x, tw.y, p) : val;
            uint32_t peer = __shfl_xor_sync(0xffffffffu, x, 1);
            uint32_t res = hi1 ? (peer + p2 - x) : (x + peer);
            if (res >= p2) res -= p2;
            val = res;
        }

        if (val >= p) val -= p;
        dst[base512 + k * 32 + lane] = val;
    }
}

// ---------------------------------------------------------------------------
// Standard batched forward NTT (512 threads, 2 CTAs/SM -> 64 regs, 0 spills,
// 100 KB L1 cache for packed uint2 twiddle tables!)
// ---------------------------------------------------------------------------
static __global__ __launch_bounds__(512, 2) void ntt8192_fwd_batch_kernel(
    uint32_t* __restrict__ out, const uint32_t* __restrict__ in,
    const uint2* __restrict__ all_fwd_w2, const PrimeConst* __restrict__ primes,
    int batch_count, int prime_offset) {
    __shared__ uint32_t smem[kN];

    const int poly_idx = blockIdx.x;
    const int p_local = blockIdx.y;
    const int p_idx = prime_offset + p_local;
    const PrimeConst pc = primes[p_idx];
    const uint2* __restrict__ w2_tab = all_fwd_w2 + p_idx * kN;

    const size_t base_offset =
        (static_cast<size_t>(p_local) * batch_count + poly_idx) * kN;
    const uint32_t* __restrict__ src = in + base_offset;
    uint32_t* __restrict__ dst = out + base_offset;

    const int tid = threadIdx.x;
    uint32_t r[16];
#pragma unroll
    for (int k = 0; k < 16; ++k) r[k] = src[tid + k * 512];

    ntt8192_fwd_core<false>(r, smem, dst, w2_tab, pc.p, pc.p2, tid);
}

// ---------------------------------------------------------------------------
// Fused TLWE byte-unpack + forward NTT (eliminates 804 MB of HBM traffic +
// skips Stage 0 since count <= 4096!)
// Grid: dim3(num_rows = 4096, 3), Block: 512 threads
// ---------------------------------------------------------------------------
static __global__ __launch_bounds__(512, 2) void ntt8192_fwd_unpack_tlwe_kernel(
    uint32_t* __restrict__ out, const uint32_t* __restrict__ d_tlwe,
    size_t in_stride, int count, int num_rows,
    const uint2* __restrict__ all_fwd_w2,
    const PrimeConst* __restrict__ primes) {
    __shared__ uint32_t smem[kN];

    const int row = blockIdx.x;
    const int p_idx = blockIdx.y;
    const PrimeConst pc = primes[p_idx];
    const uint2* __restrict__ w2_tab = all_fwd_w2 + p_idx * kN;
    uint32_t* __restrict__ dst =
        out + (static_cast<size_t>(p_idx) * num_rows + row) * kN;

    const int tid = threadIdx.x;
    const int word_idx = row >> 2;
    const int byte_shift = (row & 3) * 8;
    uint32_t r[16];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        int j = tid + k * 512;
        uint32_t v = 0u;
        if (j < count) {
            uint32_t w = __ldg(d_tlwe + static_cast<size_t>(j) * in_stride + word_idx);
            v = (w >> byte_shift) & 255u;
        }
        r[k] = v;
    }

    ntt8192_fwd_core<true>(r, smem, dst, w2_tab, pc.p, pc.p2, tid);
}

// ---------------------------------------------------------------------------
// Fused Balanced-Decompose (+ optional Automorphism d) + Forward NTT!
// Eliminates balanced_decompose_rns_kernel AND its entire HBM round-trip!
// Grid: dim3(batch * rows, K), Block: 512 threads
// ---------------------------------------------------------------------------
static __global__ __launch_bounds__(512, 2) void ntt8192_fwd_decompose_kernel(
    uint32_t* __restrict__ out, const UInt256* __restrict__ in_poly,
    size_t in_stride, int batch, int log_q, int base_bits, int rows,
    uint32_t d_inv, const uint2* __restrict__ all_fwd_w2,
    const PrimeConst* __restrict__ primes) {
    __shared__ uint32_t smem[kN];

    const int poly_id = blockIdx.x;  // b * rows + r
    const int b = poly_id / rows;
    const int row = poly_id - b * rows;
    const int p_idx = blockIdx.y;
    const PrimeConst pc = primes[p_idx];
    const uint32_t p = pc.p;
    const uint2* __restrict__ w2_tab = all_fwd_w2 + p_idx * kN;

    const size_t total_polys = static_cast<size_t>(batch) * rows;
    uint32_t* __restrict__ dst =
        out + (static_cast<size_t>(p_idx) * total_polys + poly_id) * kN;
    const UInt256* __restrict__ src_b =
        in_poly + static_cast<size_t>(b) * in_stride;

    // Precompute balanced-decomposition offset once per thread (in registers!).
    UInt256 offset = u256_zero();
    for (int rr = 0; rr < rows; ++rr) {
        int bit = (rows - 1 - rr) * base_bits + (base_bits - 1);
        if (bit < 256) offset = u256_add(offset, u256_set_bit(bit));
    }
    const int shift = (rows - 1 - row) * base_bits;
    const uint64_t mask = (1ull << base_bits) - 1ull;
    const int64_t half = 1ll << (base_bits - 1);

    const int tid = threadIdx.x;
    uint32_t r[16];
#pragma unroll
    for (int k = 0; k < 16; ++k) {
        int i = tid + k * 512;
        UInt256 raw;
        if (d_inv == 1u) {
            raw = src_b[i];
        } else {
            uint32_t src_full = static_cast<uint32_t>(i) * d_inv;
            uint32_t src_idx = src_full & (kN - 1);
            raw = src_b[src_idx];
            if (src_full & kN) raw = u256_neg(raw);
        }
        UInt256 centered = u256_center_level(raw, log_q);
        UInt256 a = u256_add(centered, offset);
        uint64_t bits = u256_extract_u64(a, shift);
        int64_t digit = static_cast<int64_t>(bits & mask) - half;
        r[k] = (digit >= 0) ? static_cast<uint32_t>(digit)
                            : (p - static_cast<uint32_t>(-digit));
    }

    ntt8192_fwd_core<false>(r, smem, dst, w2_tab, p, pc.p2, tid);
}

// ---------------------------------------------------------------------------
// Fused Centered-TRLWE-to-RNS + Forward NTT (for S2C baby steps!)
// Grid: dim3(batch * 2, K_plain), Block: 512 threads
// ---------------------------------------------------------------------------
static __global__ __launch_bounds__(512, 2) void ntt8192_fwd_trlwe_centered_kernel(
    uint32_t* __restrict__ out, const UInt256* __restrict__ in_trlwe,
    int batch, int log_q, const uint2* __restrict__ all_fwd_w2,
    const PrimeConst* __restrict__ primes) {
    __shared__ uint32_t smem[kN];

    const int poly = blockIdx.x;  // 0 .. batch*2 - 1
    const int p_idx = blockIdx.y;
    const PrimeConst pc = primes[p_idx];
    const uint2* __restrict__ w2_tab = all_fwd_w2 + p_idx * kN;

    const int total_polys = batch * 2;
    const UInt256* __restrict__ src = in_trlwe + static_cast<size_t>(poly) * kN;
    uint32_t* __restrict__ dst =
        out + (static_cast<size_t>(p_idx) * total_polys + poly) * kN;
    const int limbs = (log_q + 63) / 64;

    const int tid = threadIdx.x;
    uint32_t r[16];
#pragma unroll
    for (int k = 0; k < 16; ++k) {
        UInt256 v = u256_mask_bits(src[tid + k * 512], log_q);
        bool neg = u256_get_bit(v, log_q - 1);
        UInt256 mag = neg ? u256_mask_bits(u256_neg(v), log_q) : v;
        uint32_t modp = u256_mod_p_fast(mag, limbs, pc);
        if (neg && modp != 0u) modp = pc.p - modp;
        r[k] = modp;
    }

    ntt8192_fwd_core<false>(r, smem, dst, w2_tab, pc.p, pc.p2, tid);
}

// ---------------------------------------------------------------------------
// Fused Tensor-Limbs-to-RNS + Forward NTT (eliminates tensor_limbs_to_rns_kernel!)
// Grid: dim3(num_pairs * 4 * L, 5), Block: 512 threads
// ---------------------------------------------------------------------------
static __global__ __launch_bounds__(512, 2) void ntt8192_fwd_tensor_limbs_kernel(
    uint32_t* __restrict__ out, const UInt256* __restrict__ factors,
    int num_pairs, int L, int log_q, const uint2* __restrict__ all_fwd_w2,
    const PrimeConst* __restrict__ primes) {
    __shared__ uint32_t smem[kN];

    const int poly_id = blockIdx.x;  // poly_slot * L + limb
    const int p_idx = blockIdx.y;    // 0..4
    const PrimeConst pc = primes[p_idx];
    const uint2* __restrict__ w2_tab = all_fwd_w2 + p_idx * kN;

    const int poly_slot = poly_id / L;
    const int limb = poly_id - poly_slot * L;
    const int pair = poly_slot >> 2;
    const int side = (poly_slot >> 1) & 1;
    const int comp = poly_slot & 1;

    const UInt256* __restrict__ src =
        factors + ((static_cast<size_t>(pair) * 2 + side) * 2 + comp) * kN;
    const size_t total_polys = static_cast<size_t>(num_pairs) * 4 * L;
    uint32_t* __restrict__ dst =
        out + (static_cast<size_t>(p_idx) * total_polys + poly_id) * kN;

    const int tid = threadIdx.x;
    uint32_t r[16];
#pragma unroll
    for (int k = 0; k < 16; ++k) {
        UInt256 v = u256_mask_bits(src[tid + k * 512], log_q);
        uint64_t lw = (limb == 0) ? v.w[0] : (limb == 1) ? v.w[1] : v.w[2];
        r[k] = reduce_u64_mod_p(lw, pc.p, pc.recip);
    }

    ntt8192_fwd_core<false>(r, smem, dst, w2_tab, pc.p, pc.p2, tid);
}

// ---------------------------------------------------------------------------
// Single-CTA, 1-barrier length-8192 Inverse NTT (packed uint2 twiddles,
// 64 regs/thread -> ZERO register spills!)
// ---------------------------------------------------------------------------
static __global__ __launch_bounds__(512, 2) void ntt8192_inv_batch_kernel(
    uint32_t* __restrict__ out, const uint32_t* __restrict__ in,
    const uint2* __restrict__ all_inv_w2, const PrimeConst* __restrict__ primes,
    int batch_count, int prime_offset) {
    __shared__ uint32_t smem[kN];

    const int poly_idx = blockIdx.x;
    const int p_local = blockIdx.y;
    const int p_idx = prime_offset + p_local;
    const PrimeConst pc = primes[p_idx];
    const uint32_t p = pc.p;
    const uint32_t p2 = pc.p2;
    const uint2* __restrict__ w2_tab = all_inv_w2 + p_idx * kN;

    const size_t base_offset =
        (static_cast<size_t>(p_local) * batch_count + poly_idx) * kN;
    const uint32_t* __restrict__ src = in + base_offset;
    uint32_t* __restrict__ dst = out + base_offset;

    const int tid = threadIdx.x;
    const int block512 = tid >> 5;
    const int lane = tid & 31;
    const int base512 = block512 * 512;
    const bool hi16 = (lane & 16) != 0;
    const bool hi8 = (lane & 8) != 0;
    const bool hi4 = (lane & 4) != 0;
    const bool hi2 = (lane & 2) != 0;
    const bool hi1 = (lane & 1) != 0;
    const int sh9 = lane >> 4;
    const int sh10 = lane >> 3;
    const int sh11 = lane >> 2;
    const int sh12 = lane >> 1;

    uint32_t r[16];
#pragma unroll
    for (int k = 0; k < 16; ++k) {
        uint32_t val = src[base512 + k * 32 + lane];
        const int sub32 = block512 * 16 + k;

        {
            uint2 tw = __ldg(w2_tab + 4096 + (sub32 << 4) + sh12);
            uint32_t peer = __shfl_xor_sync(0xffffffffu, val, 1);
            uint32_t res = hi1 ? (peer + p2 - val) : (val + peer);
            if (!hi1) { if (res >= p2) res -= p2; }
            else { res = mul_shoup_lazy(res, tw.x, tw.y, p); }
            val = res;
        }
        {
            uint2 tw = __ldg(w2_tab + 2048 + (sub32 << 3) + sh11);
            uint32_t peer = __shfl_xor_sync(0xffffffffu, val, 2);
            uint32_t res = hi2 ? (peer + p2 - val) : (val + peer);
            if (!hi2) { if (res >= p2) res -= p2; }
            else { res = mul_shoup_lazy(res, tw.x, tw.y, p); }
            val = res;
        }
        {
            uint2 tw = __ldg(w2_tab + 1024 + (sub32 << 2) + sh10);
            uint32_t peer = __shfl_xor_sync(0xffffffffu, val, 4);
            uint32_t res = hi4 ? (peer + p2 - val) : (val + peer);
            if (!hi4) { if (res >= p2) res -= p2; }
            else { res = mul_shoup_lazy(res, tw.x, tw.y, p); }
            val = res;
        }
        {
            uint2 tw = __ldg(w2_tab + 512 + (sub32 << 1) + sh9);
            uint32_t peer = __shfl_xor_sync(0xffffffffu, val, 8);
            uint32_t res = hi8 ? (peer + p2 - val) : (val + peer);
            if (!hi8) { if (res >= p2) res -= p2; }
            else { res = mul_shoup_lazy(res, tw.x, tw.y, p); }
            val = res;
        }
        {
            uint2 tw = __ldg(w2_tab + 256 + sub32);
            uint32_t peer = __shfl_xor_sync(0xffffffffu, val, 16);
            uint32_t res = hi16 ? (peer + p2 - val) : (val + peer);
            if (!hi16) { if (res >= p2) res -= p2; }
            else { res = mul_shoup_lazy(res, tw.x, tw.y, p); }
            val = res;
        }

        r[k] = val;
    }

    // Stages 7..4
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        uint2 tw = __ldg(w2_tab + 128 + block512 * 8 + j);
        inv_bfly(r[2 * j], r[2 * j + 1], tw, p, p2);
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint2 tw = __ldg(w2_tab + 64 + block512 * 4 + j);
        inv_bfly(r[4 * j + 0], r[4 * j + 2], tw, p, p2);
        inv_bfly(r[4 * j + 1], r[4 * j + 3], tw, p, p2);
    }
    {
        uint2 tw0 = __ldg(w2_tab + 32 + block512 * 2 + 0);
        uint2 tw1 = __ldg(w2_tab + 32 + block512 * 2 + 1);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            inv_bfly(r[k], r[k + 4], tw0, p, p2);
            inv_bfly(r[k + 8], r[k + 12], tw1, p, p2);
        }
    }
    {
        uint2 tw = __ldg(w2_tab + 16 + block512);
#pragma unroll
        for (int k = 0; k < 8; ++k) inv_bfly(r[k], r[k + 8], tw, p, p2);
    }

#pragma unroll
    for (int k = 0; k < 16; ++k) smem[base512 + k * 32 + lane] = r[k];
    __syncthreads();

#pragma unroll
    for (int k = 0; k < 16; ++k) r[k] = smem[tid + k * 512];

    // Stages 3..0
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        uint2 tw = __ldg(w2_tab + 8 + j);
        inv_bfly(r[2 * j], r[2 * j + 1], tw, p, p2);
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint2 tw = __ldg(w2_tab + 4 + j);
        inv_bfly(r[4 * j + 0], r[4 * j + 2], tw, p, p2);
        inv_bfly(r[4 * j + 1], r[4 * j + 3], tw, p, p2);
    }
    {
        uint2 tw0 = __ldg(w2_tab + 2);
        uint2 tw1 = __ldg(w2_tab + 3);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            inv_bfly(r[k], r[k + 4], tw0, p, p2);
            inv_bfly(r[k + 8], r[k + 12], tw1, p, p2);
        }
    }
    {
        uint2 tw = __ldg(w2_tab + 1);
        uint32_t inv_n = pc.inv_n, inv_n_q = pc.inv_n_q;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            inv_bfly(r[k], r[k + 8], tw, p, p2);
            dst[tid + k * 512] = mul_shoup_canon(r[k], inv_n, inv_n_q, p);
            dst[tid + (k + 8) * 512] =
                mul_shoup_canon(r[k + 8], inv_n, inv_n_q, p);
        }
    }
}

// ---------------------------------------------------------------------------
// Exact CRT reconstruction (device helper)
// ---------------------------------------------------------------------------
template <int K, int Limbs, bool Centered>
__device__ __forceinline__ UInt256
crt_reconstruct_impl(const uint32_t residues[K],
                     const CrtTable& __restrict__ crt,
                     const PrimeConst* __restrict__ primes) {
    uint64_t sum[4] = {0ull, 0ull, 0ull, 0ull};
    uint64_t low_lo = 0ull, low_hi = 0ull, g_sum = 0ull;

#pragma unroll
    for (int i = 0; i < K; ++i) {
        const uint32_t p = primes[i].p;
        const uint32_t g32 =
            mul_shoup_canon(residues[i], crt.inv[i], crt.inv_q[i], p);
        const uint64_t g = static_cast<uint64_t>(g32);
        g_sum += g;

        uint64_t carry = 0ull;
#pragma unroll
        for (int l = 0; l < Limbs; ++l) {
            uint64_t b = crt.basis[i][l];
            uint64_t lo = g * b;
            uint64_t hi = __umul64hi(g, b);
            uint64_t s1 = sum[l] + lo;
            uint64_t c1 = (s1 < sum[l]);
            uint64_t s2 = s1 + carry;
            uint64_t c2 = (s2 < s1);
            sum[l] = s2;
            carry = hi + c1 + c2;
        }

        uint64_t rec = crt.recip[i];
        uint64_t rlo = g * rec;
        uint64_t rhi = __umul64hi(g, rec);
        uint64_t s = low_lo + rlo;
        low_hi += rhi + (s < low_lo);
        low_lo = s;
    }

    uint64_t h_lo = low_lo + g_sum;
    uint64_t h_hi = low_hi + (h_lo < low_lo);
    uint64_t q_lo, q_hi;
    if constexpr (Centered) {
        q_lo = low_hi + (low_lo >= (1ull << 63));
        q_hi = h_hi + (h_lo >= (1ull << 63));
    } else {
        q_lo = low_hi;
        q_hi = h_hi;
    }

    if (q_lo == q_hi) {
        UInt256 res = {{sum[0], sum[1], sum[2], sum[3]}};
        if (q_lo != 0ull) {
            UInt256 mult = {{crt.multiples[q_lo][0], crt.multiples[q_lo][1],
                             crt.multiples[q_lo][2], crt.multiples[q_lo][3]}};
            res = u256_sub(res, mult);
        }
        return res;
    }

    // Exact Garner mixed-radix fallback.
    uint32_t mr[K];
#pragma unroll
    for (int i = 0; i < K; ++i) mr[i] = residues[i];
    for (int i = 1; i < K; ++i) {
        const uint32_t p = primes[i].p;
        for (int j = 0; j < i; ++j) {
            uint32_t prev = mr[j];
            if (prev >= p) prev -= p;
            uint32_t diff = mr[i] + p - prev;
            mr[i] = mul_shoup_canon(diff, crt.garner_inv[i][j],
                                    crt.garner_inv_q[i][j], p);
        }
    }
    uint64_t gsum[4] = {0ull, 0ull, 0ull, 0ull};
    for (int i = 0; i < K; ++i) {
        uint64_t d = mr[i];
        uint64_t carry = 0ull;
#pragma unroll
        for (int l = 0; l < Limbs; ++l) {
            uint64_t pref = crt.garner_prefix[i][l];
            uint64_t lo = d * pref;
            uint64_t hi = __umul64hi(d, pref);
            uint64_t s1 = gsum[l] + lo;
            uint64_t c1 = (s1 < gsum[l]);
            uint64_t s2 = s1 + carry;
            uint64_t c2 = (s2 < s1);
            gsum[l] = s2;
            carry = hi + c1 + c2;
        }
    }
    UInt256 res = {{gsum[0], gsum[1], gsum[2], gsum[3]}};
    if constexpr (Centered) {
        for (int i = K - 1; i >= 0; --i) {
            uint32_t half_p = primes[i].p >> 1;
            if (mr[i] > half_p) {
                UInt256 M = {{crt.multiples[1][0], crt.multiples[1][1],
                              crt.multiples[1][2], crt.multiples[1][3]}};
                res = u256_sub(res, M);
                break;
            }
            if (mr[i] < half_p) break;
        }
    }
    return res;
}

// ---------------------------------------------------------------------------
// Key upload helper: convert ordinary RNS polynomials in [0, p) to Montgomery
// ---------------------------------------------------------------------------
static __global__ void to_montgomery_kernel(uint32_t* __restrict__ data,
                                     const PrimeConst* __restrict__ primes,
                                     size_t elems_per_prime, int num_primes) {
    const int p_idx = blockIdx.y;
    const size_t idx =
        static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= elems_per_prime) return;
    const PrimeConst pc = primes[p_idx];
    uint32_t* ptr = data + static_cast<size_t>(p_idx) * elems_per_prime + idx;
    *ptr = mul_mont(*ptr, pc.r2_mod_p, pc.p, pc.p_inv_neg);
}

// ---------------------------------------------------------------------------
// Batched Gadget MAC in NTT domain (uint4 vectorized, fused c=0,1)
// ---------------------------------------------------------------------------
static __global__ void gadget_mac_batch_kernel(
    uint32_t* __restrict__ out_ntt, const uint32_t* __restrict__ digit_ntt,
    const uint32_t* __restrict__ key_ntt, int batch, int rows,
    const PrimeConst* __restrict__ primes) {
    const int p_idx = blockIdx.z;
    const int b = blockIdx.y;
    const int vec_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (vec_idx >= (kN / 4)) return;

    const PrimeConst pc = primes[p_idx];
    const uint32_t p = pc.p;
    const uint32_t p2 = pc.p2;
    const uint32_t pinv = pc.p_inv_neg;

    const uint4* __restrict__ d_base = reinterpret_cast<const uint4*>(
        digit_ntt +
        (static_cast<size_t>(p_idx) * batch * rows +
         static_cast<size_t>(b) * rows) *
            kN);
    const uint4* __restrict__ k_base = reinterpret_cast<const uint4*>(
        key_ntt + static_cast<size_t>(p_idx) * rows * 2 * kN);

    uint32_t sum0[4] = {0u, 0u, 0u, 0u};
    uint32_t sum1[4] = {0u, 0u, 0u, 0u};

    for (int r0 = 0; r0 < rows; r0 += 8) {
        int r_end = (r0 + 8 < rows) ? (r0 + 8) : rows;
        uint64_t acc0[4] = {0ull, 0ull, 0ull, 0ull};
        uint64_t acc1[4] = {0ull, 0ull, 0ull, 0ull};
        for (int r = r0; r < r_end; ++r) {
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
        out_ntt +
        (static_cast<size_t>(p_idx) * batch * 2 + static_cast<size_t>(b) * 2) *
            kN);
    o_base[0 * (kN / 4) + vec_idx] =
        make_uint4(sum0[0], sum0[1], sum0[2], sum0[3]);
    o_base[1 * (kN / 4) + vec_idx] =
        make_uint4(sum1[0], sum1[1], sum1[2], sum1[3]);
}

// ---------------------------------------------------------------------------
// Fused CRT reconstruction for GadgetSwitch / AccMul / S2C outputs
// ---------------------------------------------------------------------------
template <int K, int Limbs>
static __global__ void crt_trlwe_finish_kernel(
    UInt256* __restrict__ out, const uint32_t* __restrict__ rns,
    const UInt256* __restrict__ base, size_t base_stride, int batch, int log_q,
    int drop_bits, int mode, uint32_t d_inv,
    const CrtTable* __restrict__ crt_tables,
    const PrimeConst* __restrict__ primes) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total_pairs = batch * 2;
    const int poly = blockIdx.y;
    if (idx >= kN || poly >= total_pairs) return;

    const int b = poly >> 1;
    const int c = poly & 1;

    uint32_t res[K];
#pragma unroll
    for (int p = 0; p < K; ++p) {
        res[p] =
            rns[(static_cast<size_t>(p) * total_pairs + poly) * kN + idx];
    }
    UInt256 val = crt_reconstruct_impl<K, Limbs, true>(res, crt_tables[K], primes);

    UInt256 final_val;
    if (mode == 0 || mode == 3) {
        UInt256 term = u256_neg(val);
        if (c == 1) {
            UInt256 b_coeff;
            if (d_inv == 1u) {
                b_coeff = base[static_cast<size_t>(b) * base_stride + kN + idx];
            } else {
                uint32_t src_full = static_cast<uint32_t>(idx) * d_inv;
                uint32_t src_idx = src_full & (kN - 1);
                b_coeff =
                    base[static_cast<size_t>(b) * base_stride + kN + src_idx];
                if (src_full & kN) b_coeff = u256_neg(b_coeff);
            }
            term = u256_add(b_coeff, term);
        }
        if (mode == 3) {
            UInt256 cur = out[static_cast<size_t>(poly) * kN + idx];
            final_val = u256_mask_bits(u256_add(cur, term), log_q);
        } else {
            final_val = u256_mask_bits(term, log_q);
        }
    } else if (mode == 1) {
        UInt256 sum = u256_add(
            base[static_cast<size_t>(b) * base_stride + c * kN + idx], val);
        final_val = (drop_bits > 0) ? u256_rounded_rshift(sum, log_q, drop_bits)
                                    : u256_mask_bits(sum, log_q);
    } else {
        final_val = (drop_bits > 0) ? u256_rounded_rshift(val, log_q, drop_bits)
                                    : u256_mask_bits(val, log_q);
    }
    out[static_cast<size_t>(poly) * kN + idx] = final_val;
}

inline void launch_crt_trlwe_finish(
    UInt256* out, const uint32_t* rns, const UInt256* base, size_t base_stride,
    int batch, int K, int log_q, int drop_bits, int mode, uint32_t d_inv,
    const RnsDeviceTables& tables, const PrimeConst* d_primes,
    cudaStream_t stream) {
    dim3 block(256);
    dim3 grid(kN / 256, batch * 2);
    int limbs = (log_q + 63) / 64;
    if (limbs < 1) limbs = 1;
    if (limbs > 4) limbs = 4;

#define DISPATCH_CRT_L(KK)                                                  \
    do {                                                                    \
        if (limbs == 1)                                                     \
            crt_trlwe_finish_kernel<KK, 1><<<grid, block, 0, stream>>>(     \
                out, rns, base, base_stride, batch, log_q, drop_bits, mode, \
                d_inv, tables.d_crt, d_primes);                             \
        else if (limbs == 2)                                                \
            crt_trlwe_finish_kernel<KK, 2><<<grid, block, 0, stream>>>(     \
                out, rns, base, base_stride, batch, log_q, drop_bits, mode, \
                d_inv, tables.d_crt, d_primes);                             \
        else if (limbs == 3)                                                \
            crt_trlwe_finish_kernel<KK, 3><<<grid, block, 0, stream>>>(     \
                out, rns, base, base_stride, batch, log_q, drop_bits, mode, \
                d_inv, tables.d_crt, d_primes);                             \
        else                                                                \
            crt_trlwe_finish_kernel<KK, 4><<<grid, block, 0, stream>>>(     \
                out, rns, base, base_stride, batch, log_q, drop_bits, mode, \
                d_inv, tables.d_crt, d_primes);                             \
    } while (0)

    switch (K) {
        case 2: DISPATCH_CRT_L(2); break;
        case 3: DISPATCH_CRT_L(3); break;
        case 4: DISPATCH_CRT_L(4); break;
        case 5: DISPATCH_CRT_L(5); break;
        case 6: DISPATCH_CRT_L(6); break;
        case 7: DISPATCH_CRT_L(7); break;
        case 8: DISPATCH_CRT_L(8); break;
        case 9: DISPATCH_CRT_L(9); break;
        default: throw std::invalid_argument("unsupported CRT prime count K");
    }
#undef DISPATCH_CRT_L
}

// ---------------------------------------------------------------------------
// Tensor product pointwise multiply (ZERO integer divisions -> Barrett u64!)
// ---------------------------------------------------------------------------
static __global__ void tensor_pointwise_mul_kernel(
    uint32_t* __restrict__ out_ntt, const uint32_t* __restrict__ in_ntt,
    int num_pairs, int L, const PrimeConst* __restrict__ primes) {
    const int p_idx = blockIdx.z;
    const int pair = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= kN) return;

    const PrimeConst pc = primes[p_idx];
    const uint32_t p = pc.p;
    const uint64_t recip = pc.recip;
    const size_t in_total = static_cast<size_t>(num_pairs) * 4 * L;
    const size_t out_total = static_cast<size_t>(num_pairs) * 3 * L;
    const uint32_t* __restrict__ src =
        in_ntt +
        (static_cast<size_t>(p_idx) * in_total + static_cast<size_t>(pair) * 4 * L) *
            kN;
    uint32_t* __restrict__ dst =
        out_ntt +
        (static_cast<size_t>(p_idx) * out_total + static_cast<size_t>(pair) * 3 * L) *
            kN;

    uint32_t a0[3], b0[3], a1[3], b1[3];
    for (int l = 0; l < L; ++l) {
        a0[l] = src[(0 * L + l) * kN + i];
        b0[l] = src[(1 * L + l) * kN + i];
        a1[l] = src[(2 * L + l) * kN + i];
        b1[l] = src[(3 * L + l) * kN + i];
    }

    for (int k = 0; k < L; ++k) {
        uint64_t s0 = 0ull, s1 = 0ull, s2 = 0ull;
        for (int il = 0; il <= k; ++il) {
            int jl = k - il;
            s0 += static_cast<uint64_t>(a0[il]) * b1[jl] +
                  static_cast<uint64_t>(a1[il]) * b0[jl];
            s1 += static_cast<uint64_t>(b0[il]) * b1[jl];
            s2 += static_cast<uint64_t>(a0[il]) * a1[jl];
        }
        dst[(0 * L + k) * kN + i] = reduce_u64_mod_p(s0, p, recip);
        dst[(1 * L + k) * kN + i] = reduce_u64_mod_p(s1, p, recip);
        dst[(2 * L + k) * kN + i] = reduce_u64_mod_p(s2, p, recip);
    }
}

static __global__ void tensor_crt_recombine_kernel(
    UInt256* __restrict__ out_m01, UInt256* __restrict__ out_m2,
    const uint32_t* __restrict__ rns, int num_pairs, int L, int log_q,
    const CrtTable* __restrict__ crt_tables,
    const PrimeConst* __restrict__ primes) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int pair = blockIdx.y;
    if (i >= kN || pair >= num_pairs) return;

    const size_t total_polys = static_cast<size_t>(num_pairs) * 3 * L;
    const CrtTable& crt = crt_tables[5];

    for (int mc = 0; mc < 3; ++mc) {
        UInt256 acc = u256_zero();
        for (int k = 0; k < L; ++k) {
            uint32_t res[5];
            const size_t poly_id = (static_cast<size_t>(pair) * 3 + mc) * L + k;
#pragma unroll
            for (int p = 0; p < 5; ++p) {
                res[p] =
                    rns[(static_cast<size_t>(p) * total_polys + poly_id) * kN + i];
            }
            UInt256 term = crt_reconstruct_impl<5, 3, true>(res, crt, primes);
            if (k > 0) term = u256_shl(term, 64 * k);
            acc = u256_add(acc, term);
        }
        acc = u256_mask_bits(acc, log_q);
        if (mc < 2) {
            out_m01[(static_cast<size_t>(pair) * 2 + mc) * kN + i] = acc;
        } else {
            out_m2[static_cast<size_t>(pair) * kN + i] = acc;
        }
    }
}

// ---------------------------------------------------------------------------
// Length-4096 FP64 Complex IFFT for TUTTI AccMul root encoding (ZERO divisions!)
// ---------------------------------------------------------------------------
__device__ __forceinline__ double2 c_add(double2 a, double2 b) {
    return make_double2(a.x + b.x, a.y + b.y);
}
__device__ __forceinline__ double2 c_sub(double2 a, double2 b) {
    return make_double2(a.x - b.x, a.y - b.y);
}
__device__ __forceinline__ double2 c_mul(double2 a, double2 b) {
    return make_double2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}
__device__ __forceinline__ double2 c_mul_neg_i(double2 a) {
    return make_double2(a.y, -a.x);
}
__device__ __forceinline__ double2 c_mul_w8_1(double2 a) {
    constexpr double kInvSqrt2 = 0.70710678118654752440;
    return make_double2((a.x + a.y) * kInvSqrt2, (a.y - a.x) * kInvSqrt2);
}
__device__ __forceinline__ double2 c_mul_w8_3(double2 a) {
    constexpr double kInvSqrt2 = 0.70710678118654752440;
    return make_double2((a.y - a.x) * kInvSqrt2, (-a.x - a.y) * kInvSqrt2);
}

__device__ __forceinline__ void radix8_ifft_reg(double2 x[8]) {
    double2 a0 = c_add(x[0], x[1]), a1 = c_sub(x[0], x[1]);
    double2 a2 = c_add(x[2], x[3]), a3 = c_sub(x[2], x[3]);
    double2 a4 = c_add(x[4], x[5]), a5 = c_sub(x[4], x[5]);
    double2 a6 = c_add(x[6], x[7]), a7 = c_sub(x[6], x[7]);

    double2 b0 = c_add(a0, a2), b2 = c_sub(a0, a2);
    double2 t3 = c_mul_neg_i(a3);
    double2 b1 = c_add(a1, t3), b3 = c_sub(a1, t3);

    double2 b4 = c_add(a4, a6), b6 = c_sub(a4, a6);
    double2 t7 = c_mul_neg_i(a7);
    double2 b5 = c_add(a5, t7), b7 = c_sub(a5, t7);

    double2 u5 = c_mul_w8_1(b5);
    double2 u6 = c_mul_neg_i(b6);
    double2 u7 = c_mul_w8_3(b7);

    x[0] = c_add(b0, b4);
    x[4] = c_sub(b0, b4);
    x[1] = c_add(b1, u5);
    x[5] = c_sub(b1, u5);
    x[2] = c_add(b2, u6);
    x[6] = c_sub(b2, u6);
    x[3] = c_add(b3, u7);
    x[7] = c_sub(b3, u7);
}

static __global__ void tutti_compute_roots_kernel(double2* __restrict__ roots,
                                           double2* __restrict__ block0_slots,
                                           const UInt256* __restrict__ coeffs,
                                           int base_log_q,
                                           double factor_amp_scaled) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= kN) return;

    const uint64_t mask = (1ull << base_log_q) - 1ull;
    const uint64_t sign_bit = 1ull << (base_log_q - 1);
    const double inv_q = ldexp(1.0, -base_log_q);
    constexpr double kTau = 6.283185307179586476925286766559;

    uint64_t a_u = coeffs[i].w[0] & mask;
    int64_t a_s = (a_u & sign_bit) ? static_cast<int64_t>(a_u | ~mask)
                                   : static_cast<int64_t>(a_u);
    double ang_a = -kTau * (static_cast<double>(a_s) * inv_q);
    double s_a, c_a;
    sincos(ang_a, &s_a, &c_a);
    roots[i] = make_double2(c_a, s_a);

    if (i < kHalfN) {
        uint64_t b_u = coeffs[kN + i].w[0] & mask;
        uint64_t diff_u = (b_u - a_u) & mask;
        int64_t diff_s = (diff_u & sign_bit)
                             ? static_cast<int64_t>(diff_u | ~mask)
                             : static_cast<int64_t>(diff_u);
        double ang_d = kTau * (static_cast<double>(diff_s) * inv_q);
        double s_d, c_d;
        sincos(ang_d, &s_d, &c_d);
        block0_slots[i] =
            make_double2(factor_amp_scaled * s_d, -factor_amp_scaled * c_d);
    }
}

static __global__ void encode_block0_kernel(
    UInt256* __restrict__ factor0, const double2* __restrict__ block0_slots,
    const uint16_t* __restrict__ m_to_slot_br,
    const double2* __restrict__ twiddles, const double2* __restrict__ untwist,
    int factor_log_q) {
    extern __shared__ double2 smem[];
    const int tid = threadIdx.x;
    double2 x[8];

#pragma unroll
    for (int k = 0; k < 8; ++k) {
        uint16_t slot = m_to_slot_br[tid * 8 + k];
        x[k] = block0_slots[slot];
    }
    radix8_ifft_reg(x);
#pragma unroll
    for (int k = 0; k < 8; ++k) smem[tid * 8 + k] = x[k];
    __syncthreads();

    constexpr int br3[8] = {0, 4, 2, 6, 1, 5, 3, 7};
    {
        int grp = tid >> 3;
        int off = tid & 7;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            double2 v = smem[grp * 64 + k * 8 + off];
            if (k > 0) v = c_mul(v, twiddles[br3[k] * off * 64]);
            x[k] = v;
        }
        radix8_ifft_reg(x);
#pragma unroll
        for (int k = 0; k < 8; ++k) smem[grp * 64 + k * 8 + off] = x[k];
    }
    __syncthreads();

    {
        int grp = tid >> 6;
        int off = tid & 63;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            double2 v = smem[grp * 512 + k * 64 + off];
            if (k > 0) v = c_mul(v, twiddles[br3[k] * off * 8]);
            x[k] = v;
        }
        radix8_ifft_reg(x);
#pragma unroll
        for (int k = 0; k < 8; ++k) smem[grp * 512 + k * 64 + off] = x[k];
    }
    __syncthreads();

#pragma unroll
    for (int k = 0; k < 8; ++k) {
        double2 v = smem[k * 512 + tid];
        if (k > 0) v = c_mul(v, twiddles[br3[k] * tid]);
        x[k] = v;
    }
    radix8_ifft_reg(x);

#pragma unroll
    for (int k = 0; k < 8; ++k) {
        int j = k * 512 + tid;
        double2 u = c_mul(x[k], untwist[j]);
        int64_t c_lo = llround(u.x);
        int64_t c_hi = llround(u.y);
        UInt256 v_lo = (c_lo >= 0) ? u256_from_u64(static_cast<uint64_t>(c_lo))
                                   : u256_neg(u256_from_u64(
                                         static_cast<uint64_t>(-c_lo)));
        UInt256 v_hi = (c_hi >= 0) ? u256_from_u64(static_cast<uint64_t>(c_hi))
                                   : u256_neg(u256_from_u64(
                                         static_cast<uint64_t>(-c_hi)));
        factor0[j] = u256_zero();
        factor0[j + kHalfN] = u256_zero();
        factor0[kN + j] = u256_mask_bits(v_lo, factor_log_q);
        factor0[kN + j + kHalfN] = u256_mask_bits(v_hi, factor_log_q);
    }
}

static __global__ __launch_bounds__(512, 2) void encode_accmul_roots_rns_kernel(
    uint32_t* __restrict__ root_rns, const double2* __restrict__ roots,
    const uint16_t* __restrict__ m_to_slot_br,
    const double2* __restrict__ twiddles, const double2* __restrict__ untwist,
    int block_width, int stride, int candidates, int indicator_count,
    double plain_scale, int num_primes, const PrimeConst* __restrict__ primes) {
    extern __shared__ double2 smem[];

    const int cand_id = blockIdx.x;
    const int block = 1 + cand_id / candidates;
    const int row = cand_id - (block - 1) * candidates;
    const int position = block * block_width + row * stride;

    const int tid = threadIdx.x;
    double2 x[8];

#pragma unroll
    for (int k = 0; k < 8; ++k) {
        int slot = static_cast<int>(__ldg(m_to_slot_br + tid * 8 + k));
        double2 v;
        if (slot >= position) {
            v = __ldg(roots + (slot - position));
            v.x *= plain_scale;
            v.y *= plain_scale;
        } else {
            v = __ldg(roots + (kN + slot - position));
            v.x *= plain_scale;
            v.y *= -plain_scale;
        }
        x[k] = v;
    }
    radix8_ifft_reg(x);
#pragma unroll
    for (int k = 0; k < 8; ++k) smem[tid * 8 + k] = x[k];
    __syncthreads();

    constexpr int br3[8] = {0, 4, 2, 6, 1, 5, 3, 7};
    {
        int grp = tid >> 3;
        int off = tid & 7;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            double2 v = smem[grp * 64 + k * 8 + off];
            if (k > 0) v = c_mul(v, __ldg(twiddles + br3[k] * off * 64));
            x[k] = v;
        }
        radix8_ifft_reg(x);
#pragma unroll
        for (int k = 0; k < 8; ++k) smem[grp * 64 + k * 8 + off] = x[k];
    }
    __syncthreads();

    {
        int grp = tid >> 6;
        int off = tid & 63;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            double2 v = smem[grp * 512 + k * 64 + off];
            if (k > 0) v = c_mul(v, __ldg(twiddles + br3[k] * off * 8));
            x[k] = v;
        }
        radix8_ifft_reg(x);
#pragma unroll
        for (int k = 0; k < 8; ++k) smem[grp * 512 + k * 64 + off] = x[k];
    }
    __syncthreads();

#pragma unroll
    for (int k = 0; k < 8; ++k) {
        double2 v = smem[k * 512 + tid];
        if (k > 0) v = c_mul(v, __ldg(twiddles + br3[k] * tid));
        x[k] = v;
    }
    radix8_ifft_reg(x);

    // Since |c_lo|, |c_hi| < 2^19 << p (~2^30), NO integer division at all!
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        int j = k * 512 + tid;
        double2 u = c_mul(x[k], __ldg(untwist + j));
        int32_t c_lo = static_cast<int32_t>(llround(u.x));
        int32_t c_hi = static_cast<int32_t>(llround(u.y));
        for (int p_idx = 0; p_idx < num_primes; ++p_idx) {
            uint32_t p = primes[p_idx].p;
            uint32_t v_lo = (c_lo >= 0) ? static_cast<uint32_t>(c_lo)
                                        : (p + static_cast<uint32_t>(c_lo));
            uint32_t v_hi = (c_hi >= 0) ? static_cast<uint32_t>(c_hi)
                                        : (p + static_cast<uint32_t>(c_hi));
            size_t base =
                (static_cast<size_t>(p_idx) * indicator_count + cand_id) * kN;
            root_rns[base + j] = v_lo;
            root_rns[base + j + kHalfN] = v_hi;
        }
    }
}

// ---------------------------------------------------------------------------
// AccMul Pointwise MAC (uint4 coalesced HBM, fused c=0,1)
// ---------------------------------------------------------------------------
static __global__ void accmul_mac_kernel(uint32_t* __restrict__ out_ntt,
                                  const uint32_t* __restrict__ root_ntt,
                                  const uint32_t* __restrict__ ind_ntt,
                                  int num_blocks, int candidates,
                                  const PrimeConst* __restrict__ primes) {
    const int p_idx = blockIdx.z;
    const int blk = blockIdx.y;
    const int vec_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (vec_idx >= (kN / 4)) return;

    const PrimeConst pc = primes[p_idx];
    const uint32_t p = pc.p;
    const uint32_t p2 = pc.p2;
    const uint32_t pinv = pc.p_inv_neg;

    const size_t total_cands = static_cast<size_t>(num_blocks) * candidates;
    const uint4* __restrict__ r_base = reinterpret_cast<const uint4*>(
        root_ntt +
        (static_cast<size_t>(p_idx) * total_cands +
         static_cast<size_t>(blk) * candidates) *
            kN);
    const uint4* __restrict__ k_base = reinterpret_cast<const uint4*>(
        ind_ntt +
        (static_cast<size_t>(p_idx) * total_cands +
         static_cast<size_t>(blk) * candidates) *
            2 * kN);

    uint32_t sum0[4] = {0u, 0u, 0u, 0u};
    uint32_t sum1[4] = {0u, 0u, 0u, 0u};

    for (int r0 = 0; r0 < candidates; r0 += 8) {
        int r_end = (r0 + 8 < candidates) ? (r0 + 8) : candidates;
        uint64_t acc0[4] = {0ull, 0ull, 0ull, 0ull};
        uint64_t acc1[4] = {0ull, 0ull, 0ull, 0ull};
        for (int r = r0; r < r_end; ++r) {
            uint4 d = r_base[static_cast<size_t>(r) * (kN / 4) + vec_idx];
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
        out_ntt +
        (static_cast<size_t>(p_idx) * num_blocks * 2 +
         static_cast<size_t>(blk) * 2) *
            kN);
    o_base[0 * (kN / 4) + vec_idx] =
        make_uint4(sum0[0], sum0[1], sum0[2], sum0[3]);
    o_base[1 * (kN / 4) + vec_idx] =
        make_uint4(sum1[0], sum1[1], sum1[2], sum1[3]);
}

// ---------------------------------------------------------------------------
// S2C Plaintext-Diagonal MAC kernel (supports offset into combined baby_ntt!)
// ---------------------------------------------------------------------------
static __global__ void s2c_plain_mac_kernel(
    uint32_t* __restrict__ out_ntt, const uint32_t* __restrict__ baby_ntt,
    int total_babies_stride, int baby_offset,
    const uint32_t* __restrict__ pt_ntt, const int* __restrict__ group_offsets,
    const int* __restrict__ term_baby, int num_groups, int total_terms,
    const PrimeConst* __restrict__ primes) {
    const int p_idx = blockIdx.z;
    const int g = blockIdx.y;
    const int vec_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (vec_idx >= (kN / 4)) return;

    const PrimeConst pc = primes[p_idx];
    const uint32_t p = pc.p;
    const uint32_t p2 = pc.p2;
    const uint32_t pinv = pc.p_inv_neg;

    const uint4* __restrict__ b_base = reinterpret_cast<const uint4*>(
        baby_ntt +
        (static_cast<size_t>(p_idx) * total_babies_stride +
         static_cast<size_t>(baby_offset)) *
            2 * kN);
    const uint4* __restrict__ pt_base = reinterpret_cast<const uint4*>(
        pt_ntt + static_cast<size_t>(p_idx) * total_terms * kN);

    const int t_begin = group_offsets[g];
    const int t_end = group_offsets[g + 1];

    uint32_t sum0[4] = {0u, 0u, 0u, 0u};
    uint32_t sum1[4] = {0u, 0u, 0u, 0u};

    for (int t0 = t_begin; t0 < t_end; t0 += 8) {
        int te = (t0 + 8 < t_end) ? (t0 + 8) : t_end;
        uint64_t acc0[4] = {0ull, 0ull, 0ull, 0ull};
        uint64_t acc1[4] = {0ull, 0ull, 0ull, 0ull};
        for (int t = t0; t < te; ++t) {
            const int b_id = term_baby[t];
            uint4 pt = __ldg(pt_base + static_cast<size_t>(t) * (kN / 4) + vec_idx);
            uint4 b0 =
                b_base[(static_cast<size_t>(b_id) * 2 + 0) * (kN / 4) + vec_idx];
            uint4 b1 =
                b_base[(static_cast<size_t>(b_id) * 2 + 1) * (kN / 4) + vec_idx];
            acc0[0] += static_cast<uint64_t>(b0.x) * pt.x;
            acc0[1] += static_cast<uint64_t>(b0.y) * pt.y;
            acc0[2] += static_cast<uint64_t>(b0.z) * pt.z;
            acc0[3] += static_cast<uint64_t>(b0.w) * pt.w;
            acc1[0] += static_cast<uint64_t>(b1.x) * pt.x;
            acc1[1] += static_cast<uint64_t>(b1.y) * pt.y;
            acc1[2] += static_cast<uint64_t>(b1.z) * pt.z;
            acc1[3] += static_cast<uint64_t>(b1.w) * pt.w;
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            sum0[j] = add_mod(sum0[j], mont_reduce_sum8(acc0[j], p, p2, pinv), p);
            sum1[j] = add_mod(sum1[j], mont_reduce_sum8(acc1[j], p, p2, pinv), p);
        }
    }

    uint4* __restrict__ o_base = reinterpret_cast<uint4*>(
        out_ntt +
        (static_cast<size_t>(p_idx) * num_groups * 2 +
         static_cast<size_t>(g) * 2) *
            kN);
    o_base[0 * (kN / 4) + vec_idx] =
        make_uint4(sum0[0], sum0[1], sum0[2], sum0[3]);
    o_base[1 * (kN / 4) + vec_idx] =
        make_uint4(sum1[0], sum1[1], sum1[2], sum1[3]);
}

// ---------------------------------------------------------------------------
// TLWE Coefficient Packing MAC + split-K reduce + CRT finish
// ---------------------------------------------------------------------------
static __global__ void packing_mac_splitk_kernel(
    uint32_t* __restrict__ partial_out, const uint32_t* __restrict__ digit_ntt,
    const uint32_t* __restrict__ key_ntt, int num_rows, int num_splits,
    const PrimeConst* __restrict__ primes) {
    const int p_idx = blockIdx.z;
    const int split = blockIdx.y;
    const int vec_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (vec_idx >= (kN / 4)) return;

    const PrimeConst pc = primes[p_idx];
    const uint32_t p = pc.p;
    const uint32_t p2 = pc.p2;
    const uint32_t pinv = pc.p_inv_neg;

    const int rows_per_split = (num_rows + num_splits - 1) / num_splits;
    const int r_begin = split * rows_per_split;
    const int r_end = (r_begin + rows_per_split < num_rows)
                          ? (r_begin + rows_per_split)
                          : num_rows;

    const uint4* __restrict__ d_base = reinterpret_cast<const uint4*>(
        digit_ntt + static_cast<size_t>(p_idx) * num_rows * kN);
    const uint4* __restrict__ k_base = reinterpret_cast<const uint4*>(
        key_ntt + static_cast<size_t>(p_idx) * num_rows * 2 * kN);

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
        (static_cast<size_t>(p_idx) * num_splits * 2 +
         static_cast<size_t>(split) * 2) *
            kN);
    o_base[0 * (kN / 4) + vec_idx] =
        make_uint4(sum0[0], sum0[1], sum0[2], sum0[3]);
    o_base[1 * (kN / 4) + vec_idx] =
        make_uint4(sum1[0], sum1[1], sum1[2], sum1[3]);
}

static __global__ void packing_reduce_splitk_kernel(
    uint32_t* __restrict__ out_ntt, const uint32_t* __restrict__ partial_in,
    int num_splits, const PrimeConst* __restrict__ primes) {
    const int p_idx = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= kN) return;

    const PrimeConst pc = primes[p_idx];
    uint64_t s0 = 0ull, s1 = 0ull;
    const uint32_t* base =
        partial_in + static_cast<size_t>(p_idx) * num_splits * 2 * kN;
    for (int s = 0; s < num_splits; ++s) {
        s0 += base[(static_cast<size_t>(s) * 2 + 0) * kN + i];
        s1 += base[(static_cast<size_t>(s) * 2 + 1) * kN + i];
    }
    out_ntt[(static_cast<size_t>(p_idx) * 2 + 0) * kN + i] =
        reduce_u64_mod_p(s0, pc.p, pc.recip);
    out_ntt[(static_cast<size_t>(p_idx) * 2 + 1) * kN + i] =
        reduce_u64_mod_p(s1, pc.p, pc.recip);
}

static __global__ void packing_crt_finish_kernel(
    UInt256* __restrict__ out_coeffs, const uint32_t* __restrict__ rns,
    const uint32_t* __restrict__ d_tlwe, size_t in_stride, int count,
    int tlwe_n, int base_log_q, const CrtTable* __restrict__ crt_tables,
    const PrimeConst* __restrict__ primes) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int c = blockIdx.y;
    if (i >= kN) return;

    uint32_t res[3];
    res[0] = rns[(0 * 2 + c) * kN + i];
    res[1] = rns[(1 * 2 + c) * kN + i];
    res[2] = rns[(2 * 2 + c) * kN + i];

    UInt256 prod = crt_reconstruct_impl<3, 2, true>(res, crt_tables[3], primes);
    constexpr uint64_t kMask48 = (1ull << 48) - 1ull;
    uint64_t v48 = (0ull - prod.w[0]) & kMask48;
    if (c == 1 && i < count) {
        uint64_t b = static_cast<uint64_t>(
            d_tlwe[static_cast<size_t>(i) * in_stride + tlwe_n]);
        v48 = (v48 + (b << 16)) & kMask48;
    }
    UInt256 packed = u256_from_u64(v48);
    UInt256 lowered = u256_rounded_rshift(packed, 48, 47 - base_log_q);
    out_coeffs[static_cast<size_t>(c) * kN + i] =
        u256_mask_bits(lowered, base_log_q);
}

// ---------------------------------------------------------------------------
// Utility elementwise & subring extract kernels
// ---------------------------------------------------------------------------
static __global__ void lift_trlwe_kernel(UInt256* __restrict__ out,
                                  const UInt256* __restrict__ in, int in_log_q,
                                  int shift_bits) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int c = blockIdx.y;
    if (i >= kN) return;
    UInt256 v = u256_mask_bits(in[static_cast<size_t>(c) * kN + i], in_log_q);
    out[static_cast<size_t>(c) * kN + i] = u256_shl(v, shift_bits);
}

static __global__ void scaledown_trlwe_kernel(UInt256* __restrict__ out,
                                       const UInt256* __restrict__ in,
                                       int in_log_q, int drop_bits,
                                       int post_shl, int post_mask_q) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int c = blockIdx.y;
    if (i >= kN) return;
    UInt256 v = in[static_cast<size_t>(c) * kN + i];
    if (drop_bits > 0) v = u256_rounded_rshift(v, in_log_q, drop_bits);
    if (post_shl > 0) v = u256_shl(v, post_shl);
    out[static_cast<size_t>(c) * kN + i] = u256_mask_bits(v, post_mask_q);
}

static __global__ void add_trlwe_inplace_kernel(UInt256* __restrict__ dst,
                                         const UInt256* __restrict__ src,
                                         int batch, int log_q) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int poly = blockIdx.y;
    if (i >= kN || poly >= batch * 2) return;
    size_t idx = static_cast<size_t>(poly) * kN + i;
    dst[idx] = u256_mask_bits(u256_add(dst[idx], src[idx]), log_q);
}

static __global__ void subring_crt_split_kernel(
    uint32_t* __restrict__ d_split_trlwe, const uint32_t* __restrict__ rns_prod,
    const UInt256* __restrict__ ct32, const CrtTable* __restrict__ crt_tables,
    const PrimeConst* __restrict__ primes) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= kN) return;

    uint32_t res0[2] = {rns_prod[(0 * 2 + 0) * kN + i],
                        rns_prod[(1 * 2 + 0) * kN + i]};
    uint32_t res1[2] = {rns_prod[(0 * 2 + 1) * kN + i],
                        rns_prod[(1 * 2 + 1) * kN + i]};
    UInt256 p0 = crt_reconstruct_impl<2, 1, true>(res0, crt_tables[2], primes);
    UInt256 p1 = crt_reconstruct_impl<2, 1, true>(res1, crt_tables[2], primes);

    const uint32_t prod0 = static_cast<uint32_t>(p0.w[0]);
    const uint32_t prod1 = static_cast<uint32_t>(p1.w[0]);
    const uint32_t b32 = static_cast<uint32_t>(ct32[kN + i].w[0]);

    const int r = i & 7;
    const int j = i >> 3;
    d_split_trlwe[(r * 2 + 0) * 1024 + j] = 0u - prod0;
    d_split_trlwe[(r * 2 + 1) * 1024 + j] = b32 - prod1;
}

static __global__ void subring_sample_extract_tlwe_kernel(
    uint32_t* __restrict__ d_out_tlwe, size_t out_stride,
    const uint32_t* __restrict__ d_split_trlwe, int count) {
    const int cell = blockIdx.x;
    if (cell >= count) return;
    const int r = cell & 7;
    const int k = cell >> 3;
    const uint32_t* __restrict__ a_poly = d_split_trlwe + (r * 2 + 0) * 1024;
    const uint32_t* __restrict__ b_poly = d_split_trlwe + (r * 2 + 1) * 1024;
    uint32_t* __restrict__ dst =
        d_out_tlwe + static_cast<size_t>(cell) * out_stride;

    for (int m = threadIdx.x; m < 1024; m += blockDim.x) {
        dst[m] = (m <= k) ? a_poly[k - m] : (0u - a_poly[1024 + k - m]);
    }
    if (threadIdx.x == 0) {
        dst[1024] = b_poly[k];
    }
}

static __global__ void subring_extract_to_trlwe_kernel(
    uint32_t* __restrict__ d_out_trlwe,
    const uint32_t* __restrict__ d_split_trlwe, int count) {
    const int cell = blockIdx.x;
    if (cell >= count) return;
    const int r = cell & 7;
    const int k = cell >> 3;
    const uint32_t* __restrict__ a_poly = d_split_trlwe + (r * 2 + 0) * 1024;
    const uint32_t* __restrict__ b_poly = d_split_trlwe + (r * 2 + 1) * 1024;
    uint32_t* __restrict__ dst_a =
        d_out_trlwe + static_cast<size_t>(cell) * 2048;
    uint32_t* __restrict__ dst_b = dst_a + 1024;

    for (int t = threadIdx.x; t < 1024; t += blockDim.x) {
        if (t == 0) {
            dst_a[0] = a_poly[k];
            dst_b[0] = b_poly[k];
        } else {
            int idx = k + t;
            dst_a[t] = (idx < 1024) ? a_poly[idx] : (0u - a_poly[idx - 1024]);
            dst_b[t] = 0u;
        }
    }
}

// ---------------------------------------------------------------------------
// Host helpers for prime/root/CRT table generation
// ---------------------------------------------------------------------------
inline uint64_t mod_pow_u64(uint64_t base, uint64_t exp, uint64_t mod) {
    uint64_t res = 1;
    base %= mod;
    while (exp > 0) {
        if (exp & 1) res = static_cast<uint64_t>((__uint128_t(res) * base) % mod);
        base = static_cast<uint64_t>((__uint128_t(base) * base) % mod);
        exp >>= 1;
    }
    return res;
}

inline uint32_t bit_reverse_u32(uint32_t x, int bits) {
    uint32_t r = 0;
    for (int i = 0; i < bits; ++i) {
        r = (r << 1) | (x & 1u);
        x >>= 1;
    }
    return r;
}

inline uint32_t mod_inv_u32(uint32_t a, uint32_t p) {
    return static_cast<uint32_t>(mod_pow_u64(a, p - 2, p));
}

inline uint32_t mod_inv_2_32(uint32_t a) {
    uint32_t x = 1u;
    for (int i = 0; i < 5; ++i) x *= 2u - a * x;
    return x;
}

inline uint32_t mod_inv_2N(uint32_t d) {
    uint32_t x = 1u;
    for (int i = 0; i < 5; ++i) x = (x * (2u - d * x)) & (2u * kN - 1u);
    return x;
}

inline std::array<uint64_t, 8> mul_small_512(std::array<uint64_t, 8> x,
                                             uint32_t s) {
    __uint128_t carry = 0;
    for (auto& w : x) {
        __uint128_t v = static_cast<__uint128_t>(w) * s + carry;
        w = static_cast<uint64_t>(v);
        carry = v >> 64;
    }
    return x;
}

inline void init_rns_tables(RnsDeviceTables& tables, PrimeConst*& d_primes_out,
                            int gpuNum) {
    if (tables.initialized) return;
    CuSafeCall(cudaSetDevice(gpuNum));

    std::vector<uint2> h_fwd_w2(kMaxPrimes * kN, make_uint2(0u, 0u));
    std::vector<uint2> h_inv_w2(kMaxPrimes * kN, make_uint2(0u, 0u));

    for (int pi = 0; pi < kMaxPrimes; ++pi) {
        uint32_t p = kPrimeSpecs[pi].p;
        uint32_t g = kPrimeSpecs[pi].g;
        PrimeConst pc{};
        pc.p = p;
        pc.p2 = 2u * p;
        pc.p_inv_neg = 0u - mod_inv_2_32(p);
        pc.r_mod_p = static_cast<uint32_t>((1ull << 32) % p);
        pc.r2_mod_p = static_cast<uint32_t>(
            (static_cast<uint64_t>(pc.r_mod_p) * pc.r_mod_p) % p);
        pc.inv_n = mod_inv_u32(kN, p);
        pc.inv_n_q =
            static_cast<uint32_t>((static_cast<uint64_t>(pc.inv_n) << 32) / p);
        pc.recip =
            static_cast<uint64_t>((static_cast<__uint128_t>(1) << 64) / p);
        tables.primes[pi] = pc;

        uint32_t psi =
            static_cast<uint32_t>(mod_pow_u64(g, (p - 1) / (2 * kN), p));
        uint32_t psi_inv = mod_inv_u32(psi, p);

        std::vector<uint32_t> psi_pow(kN), psi_inv_pow(kN);
        psi_pow[0] = 1u;
        psi_inv_pow[0] = 1u;
        for (int i = 1; i < kN; ++i) {
            psi_pow[i] =
                static_cast<uint32_t>((uint64_t(psi_pow[i - 1]) * psi) % p);
            psi_inv_pow[i] = static_cast<uint32_t>(
                (uint64_t(psi_inv_pow[i - 1]) * psi_inv) % p);
        }

        for (int i = 0; i < kN; ++i) {
            uint32_t br = bit_reverse_u32(static_cast<uint32_t>(i), kNBit);
            uint32_t fw = psi_pow[br];
            uint32_t iw = psi_inv_pow[br];
            h_fwd_w2[pi * kN + i] = make_uint2(
                fw, static_cast<uint32_t>((static_cast<uint64_t>(fw) << 32) / p));
            h_inv_w2[pi * kN + i] = make_uint2(
                iw, static_cast<uint32_t>((static_cast<uint64_t>(iw) << 32) / p));
        }
    }

    std::vector<CrtTable> h_crt(kMaxPrimes + 1);
    for (int K = 2; K <= kMaxPrimes; ++K) {
        CrtTable& t = h_crt[K];
        std::array<uint64_t, 8> M_full{};
        M_full[0] = 1ull;
        for (int i = 0; i < K; ++i)
            M_full = mul_small_512(M_full, kPrimeSpecs[i].p);
        UInt256 M256 = {{M_full[0], M_full[1], M_full[2], M_full[3]}};
        UInt256 cur = u256_zero();
        for (int q = 0; q <= K; ++q) {
            for (int l = 0; l < 4; ++l) t.multiples[q][l] = cur.w[l];
            cur = u256_add(cur, M256);
        }

        std::array<uint64_t, 8> pref{};
        pref[0] = 1ull;
        for (int i = 0; i < K; ++i) {
            for (int l = 0; l < 4; ++l) t.garner_prefix[i][l] = pref[l];
            pref = mul_small_512(pref, kPrimeSpecs[i].p);

            std::array<uint64_t, 8> B{};
            B[0] = 1ull;
            for (int j = 0; j < K; ++j)
                if (j != i) B = mul_small_512(B, kPrimeSpecs[j].p);
            for (int l = 0; l < 4; ++l) t.basis[i][l] = B[l];

            uint32_t p = kPrimeSpecs[i].p;
            uint64_t rem = 0;
            for (int l = 7; l >= 0; --l)
                rem = static_cast<uint64_t>(
                    ((static_cast<__uint128_t>(rem) << 64) | B[l]) % p);
            t.inv[i] = mod_inv_u32(static_cast<uint32_t>(rem), p);
            t.inv_q[i] =
                static_cast<uint32_t>((static_cast<uint64_t>(t.inv[i]) << 32) / p);
            t.recip[i] =
                static_cast<uint64_t>((static_cast<__uint128_t>(1) << 64) / p);

            for (int j = 0; j < i; ++j) {
                uint32_t ginv = mod_inv_u32(kPrimeSpecs[j].p % p, p);
                t.garner_inv[i][j] = ginv;
                t.garner_inv_q[i][j] =
                    static_cast<uint32_t>((static_cast<uint64_t>(ginv) << 32) / p);
            }
        }
    }

    std::vector<uint16_t> m_to_slot(kHalfN, 0);
    {
        uint64_t g = 1;
        for (int slot = 0; slot < kHalfN; ++slot) {
            uint32_t m = static_cast<uint32_t>((g - 1) >> 2);
            m_to_slot[m] = static_cast<uint16_t>(slot);
            g = (g * 5) % (2 * kN);
        }
    }
    std::vector<uint16_t> h_m_to_slot_br(kHalfN);
    for (int i = 0; i < kHalfN; ++i) {
        uint32_t br = bit_reverse_u32(static_cast<uint32_t>(i), kNBit - 1);
        h_m_to_slot_br[i] = m_to_slot[br];
    }
    constexpr double kPi = 3.141592653589793238462643383279502884;
    std::vector<double2> h_twiddles(kHalfN), h_untwist(kHalfN);
    for (int k = 0; k < kHalfN; ++k) {
        double ang =
            -2.0 * kPi * static_cast<double>(k) / static_cast<double>(kHalfN);
        h_twiddles[k] = make_double2(std::cos(ang), std::sin(ang));
        double uang = -kPi * static_cast<double>(k) / static_cast<double>(kN);
        double inv4096 = 1.0 / static_cast<double>(kHalfN);
        h_untwist[k] =
            make_double2(inv4096 * std::cos(uang), inv4096 * std::sin(uang));
    }

    CuSafeCall(cudaMalloc(&d_primes_out, kMaxPrimes * sizeof(PrimeConst)));
    CuSafeCall(cudaMemcpy(d_primes_out, tables.primes,
                          kMaxPrimes * sizeof(PrimeConst),
                          cudaMemcpyHostToDevice));
    CuSafeCall(cudaMalloc(&tables.d_fwd_w2, h_fwd_w2.size() * sizeof(uint2)));
    CuSafeCall(cudaMalloc(&tables.d_inv_w2, h_inv_w2.size() * sizeof(uint2)));
    CuSafeCall(cudaMemcpy(tables.d_fwd_w2, h_fwd_w2.data(),
                          h_fwd_w2.size() * sizeof(uint2),
                          cudaMemcpyHostToDevice));
    CuSafeCall(cudaMemcpy(tables.d_inv_w2, h_inv_w2.data(),
                          h_inv_w2.size() * sizeof(uint2),
                          cudaMemcpyHostToDevice));

    CuSafeCall(cudaMalloc(&tables.d_crt, h_crt.size() * sizeof(CrtTable)));
    CuSafeCall(cudaMemcpy(tables.d_crt, h_crt.data(),
                          h_crt.size() * sizeof(CrtTable),
                          cudaMemcpyHostToDevice));

    CuSafeCall(cudaMalloc(&tables.d_m_to_slot_br, kHalfN * sizeof(uint16_t)));
    CuSafeCall(cudaMalloc(&tables.d_ifft_twiddles, kHalfN * sizeof(double2)));
    CuSafeCall(cudaMalloc(&tables.d_untwist, kHalfN * sizeof(double2)));
    CuSafeCall(cudaMemcpy(tables.d_m_to_slot_br, h_m_to_slot_br.data(),
                          kHalfN * sizeof(uint16_t), cudaMemcpyHostToDevice));
    CuSafeCall(cudaMemcpy(tables.d_ifft_twiddles, h_twiddles.data(),
                          kHalfN * sizeof(double2), cudaMemcpyHostToDevice));
    CuSafeCall(cudaMemcpy(tables.d_untwist, h_untwist.data(),
                          kHalfN * sizeof(double2), cudaMemcpyHostToDevice));

    tables.initialized = true;
}

}  // namespace cufhe::ckks_tutti
