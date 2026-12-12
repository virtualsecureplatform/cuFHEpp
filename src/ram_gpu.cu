#include "include/ram_gpu.cuh"

#if defined(TFHEPP_HAS_EXTENDED_MULTILIMB_PARAMS) && !defined(CUFHE_USE_HIP)

#include "include/bootstrap_gpu.cuh"
#include "include/ckks_tutti_rns_gpu.cuh"
#include "include/error_gpu.cuh"
#include "include/keyswitch_gpu.cuh"

#include <chrono>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <vector>

namespace cufhe {

extern std::vector<TFHEpp::lvl0param::T*> ksk_devs;

namespace {

using namespace ckks_tutti;
using L = TFHEpp::lvl1param;

static constexpr int kRamNBit = 10;
static constexpr int kRamN = 1 << kRamNBit;  // 1024
static_assert(L::n == kRamN && L::k == 1 && L::l == L::lₐ &&
              L::Bgbit == L::Bgₐbit);
static constexpr int kRamL = static_cast<int>(L::l);
static constexpr int kRamBgBit = static_cast<int>(L::Bgbit);
static constexpr int kRamRows = 2 * kRamL;

// ---------------------------------------------------------------------------
// Length-1024 2-prime exact 30-bit NTT tables (p0 = 1073479681, p1 = 1071513601)
// Prod(p0, p1) ~ 2^59.99 >> 2 * 8 * 1024 * 32 * 2^31 = 2^50 (100% exact mod 2^32!)
// ---------------------------------------------------------------------------
struct RamNtt1024Tables {
    PrimeConst p[2];
    uint32_t inv_p0_mod_p1 = 0;
    uint32_t inv_p0_mod_p1_q = 0;
    uint64_t M_mod_2_32 = 0;  // (p0 * p1) mod 2^32
    uint2* d_fwd_w2 = nullptr;  // [2][1024]
    uint2* d_inv_w2 = nullptr;  // [2][1024]
    bool initialized = false;
};

std::mutex g_ram_ntt_mutex;
RamNtt1024Tables g_ram_ntt[16];

const RamNtt1024Tables& get_ram_ntt1024(int gpuNum) {
    if (gpuNum < 0 || gpuNum >= 16)
        throw std::invalid_argument("invalid GPU index");
    std::lock_guard<std::mutex> lock(g_ram_ntt_mutex);
    auto& t = g_ram_ntt[gpuNum];
    if (t.initialized) return t;

    CuSafeCall(cudaSetDevice(gpuNum));
    std::vector<uint2> h_fwd(2 * kRamN), h_inv(2 * kRamN);

    for (int pi = 0; pi < 2; ++pi) {
        uint32_t p = kPrimeSpecs[pi].p;
        uint32_t g = kPrimeSpecs[pi].g;
        PrimeConst pc{};
        pc.p = p;
        pc.p2 = 2u * p;
        pc.p_inv_neg = 0u - mod_inv_2_32(p);
        pc.r_mod_p = static_cast<uint32_t>((1ull << 32) % p);
        pc.r2_mod_p = static_cast<uint32_t>(
            (static_cast<uint64_t>(pc.r_mod_p) * pc.r_mod_p) % p);
        pc.inv_n = mod_inv_u32(kRamN, p);
        pc.inv_n_q =
            static_cast<uint32_t>((static_cast<uint64_t>(pc.inv_n) << 32) / p);
        pc.recip =
            static_cast<uint64_t>((static_cast<__uint128_t>(1) << 64) / p);
        t.p[pi] = pc;

        uint32_t psi =
            static_cast<uint32_t>(mod_pow_u64(g, (p - 1) / (2 * kRamN), p));
        uint32_t psi_inv = mod_inv_u32(psi, p);
        std::vector<uint32_t> pp(kRamN), ip(kRamN);
        pp[0] = 1u;
        ip[0] = 1u;
        for (int i = 1; i < kRamN; ++i) {
            pp[i] = static_cast<uint32_t>((uint64_t(pp[i - 1]) * psi) % p);
            ip[i] = static_cast<uint32_t>((uint64_t(ip[i - 1]) * psi_inv) % p);
        }
        for (int i = 0; i < kRamN; ++i) {
            uint32_t br = bit_reverse_u32(static_cast<uint32_t>(i), kRamNBit);
            uint32_t fw = pp[br], iw = ip[br];
            h_fwd[pi * kRamN + i] = make_uint2(
                fw, static_cast<uint32_t>((uint64_t(fw) << 32) / p));
            h_inv[pi * kRamN + i] = make_uint2(
                iw, static_cast<uint32_t>((uint64_t(iw) << 32) / p));
        }
    }

    uint32_t p0 = kPrimeSpecs[0].p, p1 = kPrimeSpecs[1].p;
    t.inv_p0_mod_p1 = mod_inv_u32(p0 % p1, p1);
    t.inv_p0_mod_p1_q =
        static_cast<uint32_t>((uint64_t(t.inv_p0_mod_p1) << 32) / p1);
    t.M_mod_2_32 = (static_cast<uint64_t>(p0) * p1) & 0xffffffffull;

    CuSafeCall(cudaMalloc(&t.d_fwd_w2, h_fwd.size() * sizeof(uint2)));
    CuSafeCall(cudaMalloc(&t.d_inv_w2, h_inv.size() * sizeof(uint2)));
    CuSafeCall(cudaMemcpy(t.d_fwd_w2, h_fwd.data(),
                          h_fwd.size() * sizeof(uint2),
                          cudaMemcpyHostToDevice));
    CuSafeCall(cudaMemcpy(t.d_inv_w2, h_inv.data(),
                          h_inv.size() * sizeof(uint2),
                          cudaMemcpyHostToDevice));
    t.initialized = true;
    return t;
}

// ---------------------------------------------------------------------------
// Device length-1024 forward & inverse NTT (128 threads = 4 warps, 8 regs/th,
// 4 KB shared memory, 1 __syncthreads(), 0 bank conflicts!)
// ---------------------------------------------------------------------------
__device__ __forceinline__ void ntt1024_fwd_reg(
    uint32_t r[8], uint32_t* __restrict__ smem, const uint2* __restrict__ w2,
    uint32_t p, uint32_t p2, int tid) {
    // Stage 0: m=1
    {
        uint2 tw = __ldg(w2 + 1);
#pragma unroll
        for (int k = 0; k < 4; ++k) fwd_bfly(r[k], r[k + 4], tw, p, p2);
    }
    // Stage 1: m=2
    {
        uint2 tw0 = __ldg(w2 + 2), tw1 = __ldg(w2 + 3);
        fwd_bfly(r[0], r[2], tw0, p, p2);
        fwd_bfly(r[1], r[3], tw0, p, p2);
        fwd_bfly(r[4], r[6], tw1, p, p2);
        fwd_bfly(r[5], r[7], tw1, p, p2);
    }
    // Stage 2: m=4
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint2 tw = __ldg(w2 + 4 + j);
        fwd_bfly(r[2 * j], r[2 * j + 1], tw, p, p2);
    }

#pragma unroll
    for (int k = 0; k < 8; ++k) smem[tid + k * 128] = r[k];
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int base256 = warp * 256;
#pragma unroll
    for (int k = 0; k < 8; ++k) r[k] = smem[base256 + k * 32 + lane];

    // Stage 3: m=8 (2 blocks of 128 per warp)
    {
        uint2 tw0 = __ldg(w2 + 8 + warp * 2 + 0);
        uint2 tw1 = __ldg(w2 + 8 + warp * 2 + 1);
        fwd_bfly(r[0], r[2], tw0, p, p2);
        fwd_bfly(r[1], r[3], tw0, p, p2);
        fwd_bfly(r[4], r[6], tw1, p, p2);
        fwd_bfly(r[5], r[7], tw1, p, p2);
    }
    // Stage 4: m=16 (4 blocks of 64 per warp)
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint2 tw = __ldg(w2 + 16 + warp * 4 + j);
        fwd_bfly(r[2 * j], r[2 * j + 1], tw, p, p2);
    }

    // Stages 5..9: warp shuffles (strides 16, 8, 4, 2, 1)
    const bool hi16 = (lane & 16) != 0;
    const bool hi8 = (lane & 8) != 0;
    const bool hi4 = (lane & 4) != 0;
    const bool hi2 = (lane & 2) != 0;
    const bool hi1 = (lane & 1) != 0;
    const int sh6 = lane >> 4;
    const int sh7 = lane >> 3;
    const int sh8 = lane >> 2;
    const int sh9 = lane >> 1;

#pragma unroll
    for (int k = 0; k < 8; ++k) {
        uint32_t val = r[k];
        const int sub32 = warp * 8 + k;
        {
            uint2 tw = __ldg(w2 + 32 + sub32);
            uint32_t x = hi16 ? mul_shoup_lazy(val, tw.x, tw.y, p) : val;
            uint32_t peer = __shfl_xor_sync(0xffffffffu, x, 16);
            uint32_t res = hi16 ? (peer + p2 - x) : (x + peer);
            if (res >= p2) res -= p2;
            val = res;
        }
        {
            uint2 tw = __ldg(w2 + 64 + (sub32 << 1) + sh6);
            uint32_t x = hi8 ? mul_shoup_lazy(val, tw.x, tw.y, p) : val;
            uint32_t peer = __shfl_xor_sync(0xffffffffu, x, 8);
            uint32_t res = hi8 ? (peer + p2 - x) : (x + peer);
            if (res >= p2) res -= p2;
            val = res;
        }
        {
            uint2 tw = __ldg(w2 + 128 + (sub32 << 2) + sh7);
            uint32_t x = hi4 ? mul_shoup_lazy(val, tw.x, tw.y, p) : val;
            uint32_t peer = __shfl_xor_sync(0xffffffffu, x, 4);
            uint32_t res = hi4 ? (peer + p2 - x) : (x + peer);
            if (res >= p2) res -= p2;
            val = res;
        }
        {
            uint2 tw = __ldg(w2 + 256 + (sub32 << 3) + sh8);
            uint32_t x = hi2 ? mul_shoup_lazy(val, tw.x, tw.y, p) : val;
            uint32_t peer = __shfl_xor_sync(0xffffffffu, x, 2);
            uint32_t res = hi2 ? (peer + p2 - x) : (x + peer);
            if (res >= p2) res -= p2;
            val = res;
        }
        {
            uint2 tw = __ldg(w2 + 512 + (sub32 << 4) + sh9);
            uint32_t x = hi1 ? mul_shoup_lazy(val, tw.x, tw.y, p) : val;
            uint32_t peer = __shfl_xor_sync(0xffffffffu, x, 1);
            uint32_t res = hi1 ? (peer + p2 - x) : (x + peer);
            if (res >= p2) res -= p2;
            val = res;
        }
        if (val >= p) val -= p;
        r[k] = val;
    }
}

__device__ __forceinline__ void ntt1024_inv_reg(
    uint32_t r[8], uint32_t* __restrict__ smem, const uint2* __restrict__ w2,
    const PrimeConst& pc, int tid) {
    const uint32_t p = pc.p, p2 = pc.p2;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int base256 = warp * 256;
    const bool hi16 = (lane & 16) != 0;
    const bool hi8 = (lane & 8) != 0;
    const bool hi4 = (lane & 4) != 0;
    const bool hi2 = (lane & 2) != 0;
    const bool hi1 = (lane & 1) != 0;
    const int sh6 = lane >> 4;
    const int sh7 = lane >> 3;
    const int sh8 = lane >> 2;
    const int sh9 = lane >> 1;

#pragma unroll
    for (int k = 0; k < 8; ++k) {
        uint32_t val = r[k];
        const int sub32 = warp * 8 + k;
        {
            uint2 tw = __ldg(w2 + 512 + (sub32 << 4) + sh9);
            uint32_t peer = __shfl_xor_sync(0xffffffffu, val, 1);
            uint32_t res = hi1 ? (peer + p2 - val) : (val + peer);
            if (!hi1) { if (res >= p2) res -= p2; }
            else { res = mul_shoup_lazy(res, tw.x, tw.y, p); }
            val = res;
        }
        {
            uint2 tw = __ldg(w2 + 256 + (sub32 << 3) + sh8);
            uint32_t peer = __shfl_xor_sync(0xffffffffu, val, 2);
            uint32_t res = hi2 ? (peer + p2 - val) : (val + peer);
            if (!hi2) { if (res >= p2) res -= p2; }
            else { res = mul_shoup_lazy(res, tw.x, tw.y, p); }
            val = res;
        }
        {
            uint2 tw = __ldg(w2 + 128 + (sub32 << 2) + sh7);
            uint32_t peer = __shfl_xor_sync(0xffffffffu, val, 4);
            uint32_t res = hi4 ? (peer + p2 - val) : (val + peer);
            if (!hi4) { if (res >= p2) res -= p2; }
            else { res = mul_shoup_lazy(res, tw.x, tw.y, p); }
            val = res;
        }
        {
            uint2 tw = __ldg(w2 + 64 + (sub32 << 1) + sh6);
            uint32_t peer = __shfl_xor_sync(0xffffffffu, val, 8);
            uint32_t res = hi8 ? (peer + p2 - val) : (val + peer);
            if (!hi8) { if (res >= p2) res -= p2; }
            else { res = mul_shoup_lazy(res, tw.x, tw.y, p); }
            val = res;
        }
        {
            uint2 tw = __ldg(w2 + 32 + sub32);
            uint32_t peer = __shfl_xor_sync(0xffffffffu, val, 16);
            uint32_t res = hi16 ? (peer + p2 - val) : (val + peer);
            if (!hi16) { if (res >= p2) res -= p2; }
            else { res = mul_shoup_lazy(res, tw.x, tw.y, p); }
            val = res;
        }
        r[k] = val;
    }

    // Stage 4: m=16
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint2 tw = __ldg(w2 + 16 + warp * 4 + j);
        inv_bfly(r[2 * j], r[2 * j + 1], tw, p, p2);
    }
    // Stage 3: m=8
    {
        uint2 tw0 = __ldg(w2 + 8 + warp * 2 + 0);
        uint2 tw1 = __ldg(w2 + 8 + warp * 2 + 1);
        inv_bfly(r[0], r[2], tw0, p, p2);
        inv_bfly(r[1], r[3], tw0, p, p2);
        inv_bfly(r[4], r[6], tw1, p, p2);
        inv_bfly(r[5], r[7], tw1, p, p2);
    }

    __syncthreads();
#pragma unroll
    for (int k = 0; k < 8; ++k) smem[base256 + k * 32 + lane] = r[k];
    __syncthreads();

#pragma unroll
    for (int k = 0; k < 8; ++k) r[k] = smem[tid + k * 128];

    // Stage 2..0
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint2 tw = __ldg(w2 + 4 + j);
        inv_bfly(r[2 * j], r[2 * j + 1], tw, p, p2);
    }
    {
        uint2 tw0 = __ldg(w2 + 2), tw1 = __ldg(w2 + 3);
        inv_bfly(r[0], r[2], tw0, p, p2);
        inv_bfly(r[1], r[3], tw0, p, p2);
        inv_bfly(r[4], r[6], tw1, p, p2);
        inv_bfly(r[5], r[7], tw1, p, p2);
    }
    {
        uint2 tw = __ldg(w2 + 1);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            inv_bfly(r[k], r[k + 4], tw, p, p2);
            r[k] = mul_shoup_canon(r[k], pc.inv_n, pc.inv_n_q, p);
            r[k + 4] = mul_shoup_canon(r[k + 4], pc.inv_n, pc.inv_n_q, p);
        }
    }
}

// Exact 2-prime centered CRT mod 2^32 using Garner mixed radix:
// v = r0 + p0 * d1 (unsigned in [0, p0*p1)), subtract p0*p1 if d1 > p1/2!
__device__ __forceinline__ uint32_t crt2_u32(uint32_t r0, uint32_t r1,
                                             uint32_t p0, uint32_t p1,
                                             uint32_t inv_p0_p1,
                                             uint32_t inv_p0_p1_q,
                                             uint32_t M_mod_2_32) {
    uint32_t r0_mod_p1 = (r0 >= p1) ? (r0 - p1) : r0;
    uint32_t diff = r1 + p1 - r0_mod_p1;
    uint32_t d1 = mul_shoup_canon(diff, inv_p0_p1, inv_p0_p1_q, p1);
    uint32_t val = r0 + p0 * d1;
    if (d1 > (p1 >> 1)) val -= M_mod_2_32;
    return val;
}

// Convert `num_bits` TRGSW<lvl1param> (each kRamRows * 2 * 1024 uint32_t)
// into 2-prime Montgomery NTT domain:
// out_ntt[bit][prime][row][comp][freq]
// Grid: dim3(num_bits * kRamRows * 2, 2), Block: 128 threads
__global__ void trgsw_to_ntt1024_kernel(
    uint32_t* __restrict__ out_ntt, const uint32_t* __restrict__ in_trgsw,
    size_t trgsw_stride, int num_bits, const uint2* __restrict__ fwd_w2,
    PrimeConst pc0, PrimeConst pc1) {
    __shared__ uint32_t smem[kRamN];
    const int p_idx = blockIdx.y;
    const PrimeConst pc = (p_idx == 0) ? pc0 : pc1;
    const uint2* __restrict__ w2 = fwd_w2 + p_idx * kRamN;

    const int poly_id = blockIdx.x;  // bit * (kRamRows*2) + row * 2 + comp
    const int bit = poly_id / (kRamRows * 2);
    const int rem = poly_id - bit * (kRamRows * 2);
    const int row = rem >> 1;
    const int comp = rem & 1;

    const uint32_t* __restrict__ src =
        in_trgsw + static_cast<size_t>(bit) * trgsw_stride +
        (static_cast<size_t>(row) * 2 + comp) * kRamN;

    const int tid = threadIdx.x;
    uint32_t r[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        int32_t s = static_cast<int32_t>(src[tid + k * 128]);
        // Center mod 2^32 -> residue in [0, p)
        if (s >= 0) {
            uint32_t u = static_cast<uint32_t>(s);
            r[k] = (u >= pc.p2) ? (u - pc.p2)
                                : ((u >= pc.p) ? (u - pc.p) : u);
        } else {
            uint32_t mag = static_cast<uint32_t>(-static_cast<int64_t>(s));
            uint32_t mod = (mag >= pc.p2) ? (mag - pc.p2)
                                          : ((mag >= pc.p) ? (mag - pc.p) : mag);
            r[k] = (mod == 0u) ? 0u : (pc.p - mod);
        }
    }

    ntt1024_fwd_reg(r, smem, w2, pc.p, pc.p2, tid);

    const int warp = tid >> 5;
    const int lane = tid & 31;
    uint32_t* __restrict__ dst =
        out_ntt +
        (((static_cast<size_t>(bit) * 2 + p_idx) * kRamRows + row) * 2 + comp) *
            kRamN;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        dst[warp * 256 + k * 32 + lane] =
            mul_mont(r[k], pc.r2_mod_p, pc.p, pc.p_inv_neg);
    }
}

// Fused single-CTA ExternalProduct on TRLWE<lvl1param> in registers + 4 KB SMEM!
// Computes out_a, out_b = ExternalProduct(in_a, in_b, trgsw_ntt) in registers!
__device__ __forceinline__ void fused_extprod_1024(
    uint32_t out_a[8], uint32_t out_b[8], const uint32_t in_a[8],
    const uint32_t in_b[8], const uint32_t* __restrict__ trgsw_ntt_bit,
    uint32_t* __restrict__ smem, const uint2* __restrict__ fwd_w2,
    const uint2* __restrict__ inv_w2, const PrimeConst& pc0,
    const PrimeConst& pc1, uint32_t inv_p0_p1, uint32_t inv_p0_p1_q,
    uint32_t M_mod_2_32, int tid) {
    // Exact TFHEpp decomposition offset for lvl1param (l=4, Bgbit=6 or l=3, Bgbit=6)
    constexpr uint32_t kBgMask = (1u << kRamBgBit) - 1u;
    constexpr int32_t kBgHalf = 1 << (kRamBgBit - 1);
    constexpr uint32_t kOffset = []() constexpr {
        uint32_t off = 1u << (32 - kRamL * kRamBgBit - 1);
        for (int r = 0; r < kRamL; ++r) {
            off += 1u << (32 - (r + 1) * kRamBgBit + kRamBgBit - 1);
        }
        return off;
    }();

    uint32_t a_off[8], b_off[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        a_off[k] = in_a[k] + kOffset;
        b_off[k] = in_b[k] + kOffset;
    }

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int base256 = warp * 256;

    uint32_t res_p0_a[8], res_p0_b[8];

    for (int pi = 0; pi < 2; ++pi) {
        const PrimeConst pc = (pi == 0) ? pc0 : pc1;
        const uint32_t p = pc.p, p2 = pc.p2, pinv = pc.p_inv_neg;
        const uint2* __restrict__ fw2 = fwd_w2 + pi * kRamN;
        const uint2* __restrict__ iw2 = inv_w2 + pi * kRamN;
        const uint32_t* __restrict__ t_base =
            trgsw_ntt_bit + static_cast<size_t>(pi) * kRamRows * 2 * kRamN;

        uint64_t acc_a[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        uint64_t acc_b[8] = {0, 0, 0, 0, 0, 0, 0, 0};

        // 2 * kRamL <= 8 rows -> ALL 8 rows accumulate in uint64 with ZERO
        // intermediate modular reductions (8 * p^2 < 2^63)!
        for (int row = 0; row < kRamRows; ++row) {
            const bool is_b = (row >= kRamL);
            const int l_idx = is_b ? (row - kRamL) : row;
            const int shift = 32 - (l_idx + 1) * kRamBgBit;

            uint32_t r[8];
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                uint32_t src_w = is_b ? b_off[k] : a_off[k];
                int32_t dig =
                    static_cast<int32_t>((src_w >> shift) & kBgMask) - kBgHalf;
                r[k] = (dig >= 0) ? static_cast<uint32_t>(dig)
                                  : (p - static_cast<uint32_t>(-dig));
            }
            if (row > 0) __syncthreads();
            ntt1024_fwd_reg(r, smem, fw2, p, p2, tid);

            const uint32_t* __restrict__ k_a =
                t_base + (static_cast<size_t>(row) * 2 + 0) * kRamN + base256;
            const uint32_t* __restrict__ k_b =
                t_base + (static_cast<size_t>(row) * 2 + 1) * kRamN + base256;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                int pos = k * 32 + lane;
                acc_a[k] += static_cast<uint64_t>(r[k]) * __ldg(k_a + pos);
                acc_b[k] += static_cast<uint64_t>(r[k]) * __ldg(k_b + pos);
            }
        }

        uint32_t ra[8], rb[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            ra[k] = mont_reduce_sum8(acc_a[k], p, p2, pinv);
            rb[k] = mont_reduce_sum8(acc_b[k], p, p2, pinv);
        }
        ntt1024_inv_reg(ra, smem, iw2, pc, tid);
        ntt1024_inv_reg(rb, smem, iw2, pc, tid);

        if (pi == 0) {
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                res_p0_a[k] = ra[k];
                res_p0_b[k] = rb[k];
            }
            __syncthreads();
        } else {
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                out_a[k] = crt2_u32(res_p0_a[k], ra[k], pc0.p, pc1.p, inv_p0_p1,
                                    inv_p0_p1_q, M_mod_2_32);
                out_b[k] = crt2_u32(res_p0_b[k], rb[k], pc0.p, pc1.p, inv_p0_p1,
                                    inv_p0_p1_q, M_mod_2_32);
            }
        }
    }
}

// Fused CMUX read tree level:
//   out[i] = in[2*i] + ExternalProduct(in[2*i + 1] - in[2*i], selector_bit)
// Grid: nodes CTAs, Block: 128 threads, 4 KB SMEM!
__global__ __launch_bounds__(128, 4) void ram_cmux_read_level_kernel(
    uint32_t* __restrict__ out_trlwe, const uint32_t* __restrict__ in_trlwe,
    const uint32_t* __restrict__ trgsw_ntt_bit, int nodes,
    const uint2* __restrict__ fwd_w2, const uint2* __restrict__ inv_w2,
    PrimeConst pc0, PrimeConst pc1, uint32_t inv_p0_p1, uint32_t inv_p0_p1_q,
    uint32_t M_mod_2_32) {
    __shared__ uint32_t smem[kRamN];
    const int node = blockIdx.x;
    if (node >= nodes) return;
    const int tid = threadIdx.x;

    const uint32_t* __restrict__ c0 =
        in_trlwe + static_cast<size_t>(2 * node) * 2 * kRamN;
    const uint32_t* __restrict__ c1 =
        in_trlwe + static_cast<size_t>(2 * node + 1) * 2 * kRamN;

    uint32_t c0_a[8], c0_b[8], diff_a[8], diff_b[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        int idx = tid + k * 128;
        c0_a[k] = c0[idx];
        c0_b[k] = c0[kRamN + idx];
        diff_a[k] = c1[idx] - c0_a[k];
        diff_b[k] = c1[kRamN + idx] - c0_b[k];
    }

    uint32_t ep_a[8], ep_b[8];
    fused_extprod_1024(ep_a, ep_b, diff_a, diff_b, trgsw_ntt_bit, smem, fwd_w2,
                       inv_w2, pc0, pc1, inv_p0_p1, inv_p0_p1_q, M_mod_2_32,
                       tid);

    uint32_t* __restrict__ dst =
        out_trlwe + static_cast<size_t>(node) * 2 * kRamN;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        int idx = tid + k * 128;
        dst[idx] = c0_a[k] + ep_a[k];
        dst[kRamN + idx] = c0_b[k] + ep_b[k];
    }
}

// Fused Demux write tree level:
//   zero = tree[2*i*stride], one = tree[(2*i + 1)*stride]
//   one  = ExternalProduct(zero, selector_bit)
//   zero = zero - one
__global__ __launch_bounds__(128, 4) void ram_demux_write_level_kernel(
    uint32_t* __restrict__ tree, const uint32_t* __restrict__ trgsw_ntt_bit,
    int nodes, int stride, const uint2* __restrict__ fwd_w2,
    const uint2* __restrict__ inv_w2, PrimeConst pc0, PrimeConst pc1,
    uint32_t inv_p0_p1, uint32_t inv_p0_p1_q, uint32_t M_mod_2_32) {
    __shared__ uint32_t smem[kRamN];
    const int node = blockIdx.x;
    if (node >= nodes) return;
    const int tid = threadIdx.x;

    uint32_t* __restrict__ p_zero =
        tree + static_cast<size_t>(2 * node * stride) * 2 * kRamN;
    uint32_t* __restrict__ p_one =
        tree + static_cast<size_t>((2 * node + 1) * stride) * 2 * kRamN;

    uint32_t z_a[8], z_b[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        int idx = tid + k * 128;
        z_a[k] = p_zero[idx];
        z_b[k] = p_zero[kRamN + idx];
    }

    uint32_t one_a[8], one_b[8];
    fused_extprod_1024(one_a, one_b, z_a, z_b, trgsw_ntt_bit, smem, fwd_w2,
                       inv_w2, pc0, pc1, inv_p0_p1, inv_p0_p1_q, M_mod_2_32,
                       tid);

#pragma unroll
    for (int k = 0; k < 8; ++k) {
        int idx = tid + k * 128;
        p_one[idx] = one_a[k];
        p_one[kRamN + idx] = one_b[k];
        p_zero[idx] = z_a[k] - one_a[k];
        p_zero[kRamN + idx] = z_b[k] - one_b[k];
    }
}

// SampleExtractIndex(0) from 1 TRLWE<lvl1param> -> 1 TLWE<lvl1param>
__global__ void ram_sample_extract0_kernel(uint32_t* __restrict__ out_tlwe,
                                           const uint32_t* __restrict__ in_trlwe) {
    const int m = threadIdx.x + blockIdx.x * blockDim.x;
    if (m < kRamN) {
        out_tlwe[m] = (m == 0) ? in_trlwe[0] : (0u - in_trlwe[kRamN - m]);
    }
    if (m == 0) out_tlwe[kRamN] = in_trlwe[kRamN];
}

// Compute tree[0] = value - selected
__global__ void ram_sub_trlwe_kernel(uint32_t* __restrict__ dst,
                                     const uint32_t* __restrict__ a,
                                     const uint32_t* __restrict__ b) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < 2 * kRamN) dst[i] = a[i] - b[i];
}

// Finalize demux write: add demux leaf tree[i] to memory[i] and SampleExtract(0)
// directly into updated_tlwe[i] (stride 1025)!
__global__ void ram_demux_add_extract_kernel(
    uint32_t* __restrict__ updated_tlwe, const uint32_t* __restrict__ tree,
    const uint32_t* __restrict__ memory, int cells) {
    const int cell = blockIdx.x;
    if (cell >= cells) return;
    const uint32_t* __restrict__ t_a = tree + static_cast<size_t>(cell) * 2 * kRamN;
    const uint32_t* __restrict__ m_a = memory + static_cast<size_t>(cell) * 2 * kRamN;
    uint32_t* __restrict__ dst =
        updated_tlwe + static_cast<size_t>(cell) * (kRamN + 1);

    for (int m = threadIdx.x; m < kRamN; m += blockDim.x) {
        if (m == 0) {
            dst[0] = t_a[0] + m_a[0];
        } else {
            int idx = kRamN - m;
            dst[m] = 0u - (t_a[idx] + m_a[idx]);
        }
    }
    if (threadIdx.x == 0) {
        dst[kRamN] = t_a[kRamN] + m_a[kRamN];
    }
}

// Batched GPU KeySwitch: TLWE<lvl1param> -> TLWE<lvl0param> using cuFHEpp's
// KeySwitchPrepared32!
__global__ void ram_ks_lvl10_batch_kernel(
    TFHEpp::lvl0param::T* __restrict__ out_lvl0, size_t out_stride,
    const TFHEpp::lvl1param::T* __restrict__ in_lvl1, size_t in_stride,
    int count, const TFHEpp::lvl0param::T* __restrict__ ksk) {
    using P = TFHEpp::lvl10param;
    constexpr int first = use_subset_key_switch<P> ? P::targetP::k * P::targetP::n : 0;
    constexpr int kcount = P::domainP::k * P::domainP::n - first;
    __shared__ uint32_t sh_rows[kcount * P::t + 1];

    const int idx = blockIdx.x;
    if (idx >= count) return;
    KeySwitchPrepared32<P, 256, false>(
        out_lvl0 + static_cast<size_t>(idx) * out_stride,
        in_lvl1 + static_cast<size_t>(idx) * in_stride, ksk, sh_rows);
}

}  // namespace

struct HomomorphicRAMGpu::Impl {
    std::size_t address_bits = 0;
    std::size_t cells = 0;
    int gpu_num = 0;
    const CKKSTuttiBooleanGpuLL13* tutti = nullptr;
    const CKKSRns32BooleanGpu* rns32 = nullptr;
    const RamNtt1024Tables* ntt = nullptr;

    uint32_t* d_memory = nullptr;        // [cells * 2048]
    uint32_t* d_tree = nullptr;          // [cells * 2048]
    uint32_t* d_read_a = nullptr;        // [(cells/2) * 2048]
    uint32_t* d_read_b = nullptr;        // [(cells/4) * 2048]
    uint32_t* d_updated_tlwe = nullptr;  // [cells * 1025]
    TFHEpp::lvl0param::T* d_lvl0_batch = nullptr;  // [max(cells, address_bits+3) * (lvl0::n+1)]
    uint32_t* d_req_lvl1 = nullptr;      // [(address_bits + 3) * 1025]
    uint32_t* d_selectors_raw = nullptr; // [address_bits * kRamRows * 2048]
    uint32_t* d_selectors_ntt = nullptr; // [address_bits * 2 * kRamRows * 2048]
    uint32_t* d_selected = nullptr;      // [2048]
    uint32_t* d_value = nullptr;         // [2048]
    uint32_t* d_read_tlwe = nullptr;     // [1025]

    ~Impl() {
        if (d_memory) cudaFree(d_memory);
        if (d_tree) cudaFree(d_tree);
        if (d_read_a) cudaFree(d_read_a);
        if (d_read_b) cudaFree(d_read_b);
        if (d_updated_tlwe) cudaFree(d_updated_tlwe);
        if (d_lvl0_batch) cudaFree(d_lvl0_batch);
        if (d_req_lvl1) cudaFree(d_req_lvl1);
        if (d_selectors_raw) cudaFree(d_selectors_raw);
        if (d_selectors_ntt) cudaFree(d_selectors_ntt);
        if (d_selected) cudaFree(d_selected);
        if (d_value) cudaFree(d_value);
        if (d_read_tlwe) cudaFree(d_read_tlwe);
    }
};

HomomorphicRAMGpu::HomomorphicRAMGpu(
    std::size_t address_bits, const CKKSTuttiBooleanGpuLL13* tutti_refresh,
    int gpuNum, const CKKSRns32BooleanGpu* rns32_refresh)
    : impl_(std::make_unique<Impl>()) {
    if (address_bits < 2 || address_bits > 16)
        throw std::invalid_argument("invalid RAM address_bits");
    impl_->address_bits = address_bits;
    impl_->cells = std::size_t{1} << address_bits;
    impl_->gpu_num = gpuNum;
    impl_->tutti = tutti_refresh;
    impl_->rns32 = rns32_refresh;

    CuSafeCall(cudaSetDevice(gpuNum));
    impl_->ntt = &get_ram_ntt1024(gpuNum);

    const std::size_t cells = impl_->cells;
    constexpr std::size_t lvl0_stride = TFHEpp::lvl0param::n + 1;
    const std::size_t lvl0_cap = std::max(cells, address_bits + 4);

    CuSafeCall(cudaMalloc(&impl_->d_memory, cells * 2 * kRamN * sizeof(uint32_t)));
    CuSafeCall(cudaMalloc(&impl_->d_tree, cells * 2 * kRamN * sizeof(uint32_t)));
    CuSafeCall(cudaMalloc(&impl_->d_read_a, (cells / 2) * 2 * kRamN * sizeof(uint32_t)));
    CuSafeCall(cudaMalloc(&impl_->d_read_b,
                          std::max<std::size_t>(1, cells / 4) * 2 * kRamN * sizeof(uint32_t)));
    CuSafeCall(cudaMalloc(&impl_->d_updated_tlwe, cells * (kRamN + 1) * sizeof(uint32_t)));
    CuSafeCall(cudaMalloc(&impl_->d_lvl0_batch,
                          lvl0_cap * lvl0_stride * sizeof(TFHEpp::lvl0param::T)));
    CuSafeCall(cudaMalloc(&impl_->d_req_lvl1,
                          (address_bits + 3) * (kRamN + 1) * sizeof(uint32_t)));
    CuSafeCall(cudaMalloc(&impl_->d_selectors_raw,
                          address_bits * kRamRows * 2 * kRamN * sizeof(uint32_t)));
    CuSafeCall(cudaMalloc(&impl_->d_selectors_ntt,
                          address_bits * 2 * kRamRows * 2 * kRamN * sizeof(uint32_t)));
    CuSafeCall(cudaMalloc(&impl_->d_selected, 2 * kRamN * sizeof(uint32_t)));
    CuSafeCall(cudaMalloc(&impl_->d_value, 2 * kRamN * sizeof(uint32_t)));
    CuSafeCall(cudaMalloc(&impl_->d_read_tlwe, (kRamN + 1) * sizeof(uint32_t)));
}

HomomorphicRAMGpu::~HomomorphicRAMGpu() = default;

std::size_t HomomorphicRAMGpu::addressBits() const {
    return impl_->address_bits;
}
std::size_t HomomorphicRAMGpu::cells() const { return impl_->cells; }

void HomomorphicRAMGpu::uploadMemory(const TFHEpp::TRLWE<L>* cells_host) {
    static_assert(sizeof(TFHEpp::TRLWE<L>) == 2 * kRamN * sizeof(uint32_t));
    CuSafeCall(cudaSetDevice(impl_->gpu_num));
    CuSafeCall(cudaMemcpy(impl_->d_memory, cells_host,
                          impl_->cells * 2 * kRamN * sizeof(uint32_t),
                          cudaMemcpyHostToDevice));
}

void HomomorphicRAMGpu::downloadMemory(TFHEpp::TRLWE<L>* cells_host) const {
    CuSafeCall(cudaSetDevice(impl_->gpu_num));
    CuSafeCall(cudaMemcpy(cells_host, impl_->d_memory,
                          impl_->cells * 2 * kRamN * sizeof(uint32_t),
                          cudaMemcpyDeviceToHost));
}

TFHEpp::TLWE<HomomorphicRAMGpu::L> HomomorphicRAMGpu::access(
    const TFHEpp::TLWE<L>* address_host, const TFHEpp::TLWE<L>& write_enable,
    const TFHEpp::TLWE<L>& write_data, RamRefreshBackend backend,
    HomomorphicRAMGpuTimings* timings, cudaStream_t stream) {
    using Clock = std::chrono::steady_clock;
    if (backend == RamRefreshBackend::GPU_TUTTI && !impl_->tutti)
        throw std::invalid_argument("GPU_TUTTI backend requires tutti_refresh");
    if (backend == RamRefreshBackend::GPU_RNS32_CKKS && !impl_->rns32)
        throw std::invalid_argument("GPU_RNS32_CKKS backend requires rns32_refresh");
    if (impl_->gpu_num >= static_cast<int>(ksk_devs.size()) ||
        !ksk_devs[impl_->gpu_num])
        throw std::runtime_error("cufhe::Initialize must be called first");

    CuSafeCall(cudaSetDevice(impl_->gpu_num));
    const int A = static_cast<int>(impl_->address_bits);
    const int cells = static_cast<int>(impl_->cells);
    constexpr std::size_t lvl1_stride = kRamN + 1;
    constexpr std::size_t lvl0_stride = TFHEpp::lvl0param::n + 1;
    constexpr std::size_t trgsw_stride = kRamRows * 2 * kRamN;
    const auto& ntt = *impl_->ntt;

    auto t0 = Clock::now();
    auto elapsed = [&]() {
        auto now = Clock::now();
        double s = std::chrono::duration<double>(now - t0).count();
        t0 = now;
        return s;
    };

    // Pack [address[0..A-1], write_enable, write_data] -> GPU
    std::vector<TFHEpp::TLWE<L>> req(A + 2);
    for (int i = 0; i < A; ++i) req[i] = address_host[i];
    req[A] = write_enable;
    req[A + 1] = write_data;
    CuSafeCall(cudaMemcpyAsync(impl_->d_req_lvl1, req.data(),
                               req.size() * lvl1_stride * sizeof(uint32_t),
                               cudaMemcpyHostToDevice, stream));

    // Phase 1: Address KeySwitch (A + 2 bits: address + enable + data) +
    //          Batched GPU CircuitBootstrappingSubset + TRGSW->NTT1024
    ram_ks_lvl10_batch_kernel<<<A + 2, 256, 0, stream>>>(
        impl_->d_lvl0_batch, lvl0_stride, impl_->d_req_lvl1, lvl1_stride,
        A + 2, ksk_devs[impl_->gpu_num]);

    CircuitBootstrappingSubsetBatch(impl_->d_selectors_raw, trgsw_stride,
                                    impl_->d_lvl0_batch, lvl0_stride,
                                    static_cast<uint32_t>(A), stream,
                                    impl_->gpu_num);

    {
        dim3 grid(A * kRamRows * 2, 2);
        trgsw_to_ntt1024_kernel<<<grid, 128, 0, stream>>>(
            impl_->d_selectors_ntt, impl_->d_selectors_raw, trgsw_stride, A,
            ntt.d_fwd_w2, ntt.p[0], ntt.p[1]);
    }
    if (timings) {
        CuSafeCall(cudaStreamSynchronize(stream));
        timings->address_seconds += elapsed();
    }

    // Phase 2: Binary CMUX Read Tree (cells - 1 fused GPU CMUXes) + SampleExtract(0)
    const uint32_t* cur_in = impl_->d_memory;
    uint32_t* cur_out = impl_->d_read_a;
    uint32_t* alt_out = impl_->d_read_b;
    for (int bit = 0; bit < A; ++bit) {
        int nodes = cells >> (bit + 1);
        const uint32_t* sel_ntt =
            impl_->d_selectors_ntt +
            static_cast<std::size_t>(bit) * 2 * kRamRows * 2 * kRamN;
        uint32_t* dst = (bit == A - 1) ? impl_->d_selected : cur_out;
        ram_cmux_read_level_kernel<<<nodes, 128, 0, stream>>>(
            dst, cur_in, sel_ntt, nodes, ntt.d_fwd_w2, ntt.d_inv_w2, ntt.p[0],
            ntt.p[1], ntt.inv_p0_mod_p1, ntt.inv_p0_mod_p1_q,
            static_cast<uint32_t>(ntt.M_mod_2_32));
        cur_in = dst;
        std::swap(cur_out, alt_out);
    }
    ram_sample_extract0_kernel<<<4, 256, 0, stream>>>(impl_->d_read_tlwe,
                                                      impl_->d_selected);

    TFHEpp::TLWE<L> read_result{};
    CuSafeCall(cudaMemcpyAsync(read_result.data(), impl_->d_read_tlwe,
                               lvl1_stride * sizeof(uint32_t),
                               cudaMemcpyDeviceToHost, stream));
    if (timings) {
        CuSafeCall(cudaStreamSynchronize(stream));
        timings->read_seconds += elapsed();
    }

    // Phase 3: Write (HomMUXwoSE + Demux ExternalProduct tree + add to memory + SE)
    // KeySwitch read_result (lvl1) -> d_lvl0_batch[A + 2] (lvl0)
    ram_ks_lvl10_batch_kernel<<<1, 256, 0, stream>>>(
        impl_->d_lvl0_batch + static_cast<std::size_t>(A + 2) * lvl0_stride,
        lvl0_stride, impl_->d_read_tlwe, lvl1_stride, 1,
        ksk_devs[impl_->gpu_num]);

    MuxWoSEBootstrapBatch(
        impl_->d_value, 2 * kRamN,
        impl_->d_lvl0_batch + static_cast<std::size_t>(A) * lvl0_stride,
        lvl0_stride,
        impl_->d_lvl0_batch + static_cast<std::size_t>(A + 1) * lvl0_stride,
        lvl0_stride,
        impl_->d_lvl0_batch + static_cast<std::size_t>(A + 2) * lvl0_stride,
        lvl0_stride, 1, stream, impl_->gpu_num);

    ram_sub_trlwe_kernel<<<8, 256, 0, stream>>>(impl_->d_tree, impl_->d_value,
                                                impl_->d_selected);
    for (int bit = A - 1; bit >= 0; --bit) {
        int stride = 1 << bit;
        int nodes = cells >> (bit + 1);
        const uint32_t* sel_ntt =
            impl_->d_selectors_ntt +
            static_cast<std::size_t>(bit) * 2 * kRamRows * 2 * kRamN;
        ram_demux_write_level_kernel<<<nodes, 128, 0, stream>>>(
            impl_->d_tree, sel_ntt, nodes, stride, ntt.d_fwd_w2, ntt.d_inv_w2,
            ntt.p[0], ntt.p[1], ntt.inv_p0_mod_p1, ntt.inv_p0_mod_p1_q,
            static_cast<uint32_t>(ntt.M_mod_2_32));
    }
    ram_demux_add_extract_kernel<<<cells, 256, 0, stream>>>(
        impl_->d_updated_tlwe, impl_->d_tree, impl_->d_memory, cells);
    if (timings) {
        CuSafeCall(cudaStreamSynchronize(stream));
        timings->write_seconds += elapsed();
    }

    // Phase 4: Refresh all `cells` directly into `d_memory` (ZERO H2D/D2H!)
    if (backend == RamRefreshBackend::GPU_TUTTI) {
        constexpr std::size_t kBatch = CKKSTuttiBooleanGpuLL13::batch;
        for (std::size_t off = 0; off < impl_->cells; off += kBatch) {
            std::size_t cnt = std::min(kBatch, impl_->cells - off);
            impl_->tutti->refreshDeviceToTRLWE(
                impl_->d_memory + off * 2 * kRamN,
                impl_->d_updated_tlwe + off * lvl1_stride, lvl1_stride, cnt,
                timings ? &timings->tutti : nullptr, stream);
        }
    } else if (backend == RamRefreshBackend::GPU_RNS32_CKKS) {
        const std::size_t kBatch = impl_->rns32->maxSlots();
        for (std::size_t off = 0; off < impl_->cells; off += kBatch) {
            std::size_t cnt = std::min(kBatch, impl_->cells - off);
            impl_->rns32->refreshDeviceToTRLWE(
                impl_->d_memory + off * 2 * kRamN,
                impl_->d_updated_tlwe + off * lvl1_stride, lvl1_stride, cnt,
                timings ? &timings->rns32 : nullptr, stream);
        }
    } else {
        // GPU_TFHE: batched lvl10 KeySwitch + BootstrapTLWE2TRLWEBatch
        ram_ks_lvl10_batch_kernel<<<cells, 256, 0, stream>>>(
            impl_->d_lvl0_batch, lvl0_stride, impl_->d_updated_tlwe,
            lvl1_stride, cells, ksk_devs[impl_->gpu_num]);
        BootstrapTLWE2TRLWEBatch(impl_->d_memory, 2 * kRamN,
                                 impl_->d_lvl0_batch, lvl0_stride, L::μ,
                                 static_cast<uint32_t>(cells), stream,
                                 impl_->gpu_num);
    }

    CuSafeCall(cudaStreamSynchronize(stream));
    if (timings) {
        timings->refresh_seconds += elapsed();
    }
    return read_result;
}

}  // namespace cufhe
#endif
