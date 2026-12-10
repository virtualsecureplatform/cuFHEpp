/**
 * Small-modulus NTT implementation for cuFHE
 *
 * The modulus is selected by torus width:
 * - Torus32 uses the original 31-bit prime for faster gate evaluation
 * - Torus64 uses the Goldilocks prime to preserve precision
 */

#pragma once

#include "gpu_runtime.cuh"

#include <cstdint>
#include <include/utils_gpu.cuh>
#include <limits>
#include <params.hpp>
#include <type_traits>
#include <vector>

#ifdef USE_FFT
#ifdef USE_GPU_FFT
// GPU-FFT: no fft_negacyclic.cuh needed; tables stored in handler
#else
#include <fft_negacyclic.cuh>
#endif
#endif

// The ROCm port keeps tail butterfly stages, pointwise accumulators, and (for
// lvl02) the bootstrap scratch layout in registers to fit gfx1201's LDS.  The
// same code paths are valid CUDA; these opt-in flags let CUDA builds adopt
// each of them independently without disturbing the established defaults.
#if defined(CUFHE_USE_HIP) || defined(USE_CUDA_WARP_TRANSFORM) || \
    defined(USE_CUDA_WARP_TRANSFORM64)
#define CUFHE_WARP_TRANSFORM_TAIL 1
#endif
#if defined(CUFHE_USE_HIP) || defined(USE_CUDA_REGISTER_NTT_ACCUM)
#define CUFHE_REGISTER_NTT_ACCUM_PLATFORM 1
#endif
#if defined(CUFHE_USE_HIP) || defined(USE_CUDA_LOW_LDS_BOOTSTRAP)
#define CUFHE_LOW_LDS_PLATFORM 1
#endif
#if defined(CUFHE_USE_HIP) || defined(USE_CUDA_PAIRED_GPU_FFT)
#define CUFHE_PAIRED_GPU_FFT_PLATFORM 1
#endif

#if defined(USE_CUDA_WORD32_REDUCTION) || defined(USE_HIP_FUSED_NTT)
#define CUFHE_WORD32_REDUCTION 1
#endif
#if defined(USE_CUDA_PAIRED_NTT_MADD4) || defined(USE_HIP_FUSED_NTT)
#define CUFHE_PAIRED_NTT_MADD4 1
#endif

#if defined(USE_BLOCK_BINARY) && !defined(USE_FFT) && !defined(USE_KEY_BUNDLE) && \
    ((defined(USE_HIP_COOPERATIVE_BATCH) && defined(CUFHE_USE_HIP)) || \
     (!defined(CUFHE_USE_HIP) && defined(USE_CUDA_PAIRED_NTT) && \
      defined(USE_CUDA_WARP_TRANSFORM64) && CUDART_VERSION >= 11040))
#define CUFHE_COOPERATIVE_NAND 1
#endif

#if defined(USE_BLOCK_BINARY) && defined(USE_FFT) && defined(USE_GPU_FFT) && \
    !defined(USE_KEY_BUNDLE) && !defined(CUFHE_USE_HIP) && CUDART_VERSION >= 11040
#define CUFHE_COOPERATIVE_FFT_NAND 1
#endif

namespace cufhe {

// The 64-bit CUDA option leaves all 31-bit transform schedules unchanged.
template <uint32_t Q_BITS>
inline constexpr bool UseWarpNTTTail =
#if defined(CUFHE_USE_HIP) || defined(USE_CUDA_WARP_TRANSFORM)
    Q_BITS == 32 || Q_BITS == 64;
#elif defined(USE_CUDA_WARP_TRANSFORM64)
    Q_BITS == 64;
#else
    false;
#endif

template <class P>
inline constexpr uint32_t BootstrappingTRGSWRows =
    P::k * P::lₐ * P::l̅ₐ + P::l * P::l̅;

//=============================================================================
// NTT Constants
//=============================================================================

namespace small_ntt31 {

using Value = uint32_t;

constexpr Value K = 1048571;
constexpr Value SHIFTAMOUNT = 11;
constexpr Value WORDBITS = 32;
constexpr Value P = (K << SHIFTAMOUNT) + 1;
constexpr Value P_MINUS_ONE = P - 1;
constexpr Value HALF_P = P / 2;

static_assert(P == 2147473409U, "Unexpected lvl1 NTT prime value");
static_assert(P < 3037000500ULL,
              "Modulus too large for safe 64-bit multiplication");

constexpr Value FOLD_BITS = 31;
constexpr Value FOLD_MASK = (1U << FOLD_BITS) - 1;
constexpr Value FOLD_FACTOR = (1U << FOLD_BITS) - P;
constexpr uint64_t MAX_SECOND_FOLD =
    static_cast<uint64_t>(FOLD_MASK) +
    static_cast<uint64_t>(FOLD_FACTOR) * FOLD_FACTOR;
constexpr uint64_t MAX_PRODUCT =
    static_cast<uint64_t>(P_MINUS_ONE) * P_MINUS_ONE;
static_assert(MAX_PRODUCT <=
                  (std::numeric_limits<uint64_t>::max() - P_MINUS_ONE) / 3ULL,
              "Three lvl1 products and one addend must fit in uint64_t");
constexpr uint64_t MAX_MADD3_SUM =
    3ULL * MAX_PRODUCT + P_MINUS_ONE;
constexpr uint64_t MAX_MADD3_FIRST_FOLD =
    static_cast<uint64_t>(FOLD_MASK) +
    (MAX_MADD3_SUM >> FOLD_BITS) * FOLD_FACTOR;
constexpr uint64_t MAX_MADD3_SECOND_FOLD =
    static_cast<uint64_t>(FOLD_MASK) +
    (MAX_MADD3_FIRST_FOLD >> FOLD_BITS) * FOLD_FACTOR;
constexpr uint64_t INV_MODSWITCH_MUL = (1ULL << 63) / P;

static_assert(FOLD_FACTOR == 10239U, "Unexpected lvl1 NTT fold factor");
static_assert(MAX_SECOND_FOLD < 2ULL * P,
              "Two folds must leave at most one conditional subtraction");
static_assert(MAX_SECOND_FOLD < (1ULL << 32),
              "Second fold must fit in a uint32_t");
static_assert(MAX_MADD3_SECOND_FOLD < 2ULL * P,
              "Fused madd fold must need at most one subtraction");
static_assert(MAX_MADD3_SECOND_FOLD < (1ULL << 32),
              "Fused madd fold must fit in a uint32_t");

}  // namespace small_ntt31

namespace small_ntt {

using Value = uint64_t;

constexpr Value P = 0xFFFFFFFF00000001ULL;
constexpr Value P_MINUS_ONE = P - 1;
constexpr Value HALF_P = P / 2;

// Same primitive 2^32-th root used by TFHEpp's integer NTT.
constexpr Value ROOT_2_32 = 12037493425763644479ULL;
constexpr uint32_t WORDBITS = 64;

static_assert(P == 18446744069414584321ULL,
              "Unexpected Goldilocks prime value");

}  // namespace small_ntt

using SmallNTTValue = uint64_t;

template <uint32_t N, uint32_t Q_BITS = 32>
using SmallNTTValueFor =
    std::conditional_t<Q_BITS == 32, uint32_t, uint64_t>;

template <uint32_t N, uint32_t Q_BITS = 32>
struct SmallNTTModulus {
    static_assert(N == TFHEpp::lvl1param::n || N == TFHEpp::lvl2param::n,
                  "Unsupported small NTT length");
    static_assert(Q_BITS == 32 || Q_BITS == 64,
                  "Small NTT supports 32- or 64-bit torus moduli only");
    static constexpr SmallNTTValue P =
        Q_BITS == 32 ? small_ntt31::P : small_ntt::P;
    static constexpr SmallNTTValue P_MINUS_ONE =
        Q_BITS == 32 ? small_ntt31::P_MINUS_ONE : small_ntt::P_MINUS_ONE;
    static constexpr SmallNTTValue HALF_P =
        Q_BITS == 32 ? small_ntt31::HALF_P : small_ntt::HALF_P;
    static constexpr uint32_t WORDBITS =
        Q_BITS == 32 ? small_ntt31::WORDBITS : small_ntt::WORDBITS;
};

template <uint32_t N>
__host__ __device__ constexpr uint32_t SmallLog2()
{
    uint32_t n = N;
    uint32_t log = 0;
    while (n > 1) {
        n >>= 1;
        ++log;
    }
    return log;
}

//=============================================================================
// 64-bit Goldilocks Finite Field Element
//=============================================================================

class FFP64 {
   private:
    SmallNTTValue val_;

   public:
    __host__ __device__ inline FFP64() : val_(0) {}
    __host__ __device__ inline FFP64(SmallNTTValue a)
        : val_(a >= small_ntt::P ? a + static_cast<uint32_t>(-1) : a)
    {
    }
    __host__ __device__ inline FFP64(int32_t a)
    {
        if (a < 0) {
            val_ = small_ntt::P - static_cast<SmallNTTValue>(-a);
            if (val_ == small_ntt::P) val_ = 0;
        }
        else {
            val_ = static_cast<SmallNTTValue>(a);
        }
    }

    __host__ __device__ inline SmallNTTValue& val() { return val_; }
    __host__ __device__ inline const SmallNTTValue& val() const { return val_; }
    __host__ __device__ inline static constexpr SmallNTTValue kModulus()
    {
        return small_ntt::P;
    }

    __host__ __device__ inline explicit operator SmallNTTValue() const
    {
        return val_;
    }
};

//=============================================================================
// Length-selected Modulus Operations
//=============================================================================

__host__ __device__ __forceinline__ SmallNTTValue
small_mod64_normalize(SmallNTTValue a)
{
    return a + static_cast<uint32_t>(-(a >= small_ntt::P));
}

// Internal instruction schedules: 0 = legacy, 1 = carry/select, 2 = carry/compare.
// Every schedule preserves the same field operation and full-word behavior.
template <int NativeAdd = 0>
__host__ __device__ __forceinline__ SmallNTTValue
small_mod64_add(SmallNTTValue a, SmallNTTValue b)
{
#if defined(USE_HIP_NATIVE_NTT64) && defined(__HIP_DEVICE_COMPILE__)
    unsigned carry;
    const uint32_t lo = __builtin_addc(uint32_t(a), uint32_t(b), 0, &carry);
    const uint32_t hi = __builtin_addc(uint32_t(a >> 32), uint32_t(b >> 32), carry, &carry);
    const uint64_t sum = (uint64_t(hi) << 32) | lo;
    const uint32_t correction = -(carry != 0 || sum >= small_ntt::P);
    const uint32_t outlo = __builtin_addc(lo, correction, 0, &carry);
    const uint32_t outhi = hi + carry;
    return (uint64_t(outhi) << 32) | outlo;
#endif

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && !defined(CUFHE_USE_HIP)
    if constexpr (NativeAdd == 1) {
        uint32_t lo, hi;
        // The second carry is exactly sum >= p, since 2^64-p = UINT32_MAX.
        // Select the existing correction on either carry; inputs are consumed
        // before publishing outputs, including for the full-word legacy range.
        asm("{.reg .u32 l,h,ll,hh,c,d; .reg .pred p,q,r;\n\t"
            "add.cc.u32 l,%2,%4;\n\taddc.cc.u32 h,%3,%5;\n\taddc.u32 c,0,0;\n\t"
            "add.cc.u32 ll,l,0xffffffff;\n\taddc.cc.u32 hh,h,0;\n\taddc.u32 d,0,0;\n\t"
            "setp.ne.u32 p,c,0;\n\tsetp.ne.u32 q,d,0;\n\tor.pred r,p,q;\n\t"
            "selp.u32 %0,ll,l,r;\n\tselp.u32 %1,hh,h,r;\n\t}"
            : "=r"(lo), "=r"(hi)
            : "r"(static_cast<uint32_t>(a)), "r"(static_cast<uint32_t>(a >> 32)),
              "r"(static_cast<uint32_t>(b)), "r"(static_cast<uint32_t>(b >> 32)));
        return (static_cast<uint64_t>(hi) << 32) | lo;
    } else if constexpr (NativeAdd == 2) {
        // For the wrapped sum, >= p is high == UINT32_MAX and low != 0.
        uint32_t lo, hi;
        asm("{.reg .u32 l,h,c,k; .reg .pred p,q,r;\n\t"
            "add.cc.u32 l,%2,%4;\n\taddc.cc.u32 h,%3,%5;\n\taddc.u32 c,0,0;\n\t"
            "setp.eq.u32 p,h,0xffffffff;\n\tsetp.ne.and.u32 q,l,0,p;\n\tsetp.ne.or.u32 r,c,0,q;\n\t"
            "selp.u32 k,0xffffffff,0,r;\n\tadd.cc.u32 l,l,k;\n\taddc.u32 h,h,0;\n\t"
            "mov.u32 %0,l;\n\tmov.u32 %1,h;\n\t}"
            : "=r"(lo), "=r"(hi)
            : "r"(static_cast<uint32_t>(a)), "r"(static_cast<uint32_t>(a >> 32)),
              "r"(static_cast<uint32_t>(b)), "r"(static_cast<uint32_t>(b >> 32)));
        return (static_cast<uint64_t>(hi) << 32) | lo;
    } else
#endif
    {
        SmallNTTValue tmp = a + b;
        return tmp + static_cast<uint32_t>(-(tmp < b || tmp >= small_ntt::P));
    }
}

__host__ __device__ __forceinline__ SmallNTTValue
small_mod64_sub(SmallNTTValue a, SmallNTTValue b)
{
#if defined(USE_HIP_NATIVE_NTT64) && defined(__HIP_DEVICE_COMPILE__)
    unsigned borrow;
    const uint32_t lo = __builtin_subc(uint32_t(a), uint32_t(b), 0, &borrow);
    const uint32_t hi = __builtin_subc(uint32_t(a >> 32), uint32_t(b >> 32), borrow, &borrow);
    const uint32_t correction = -borrow;
    const uint32_t outlo = __builtin_subc(lo, correction, 0, &borrow);
    return (uint64_t(hi - borrow) << 32) | outlo;
#else

    SmallNTTValue tmp = a - b;
    return tmp - static_cast<uint32_t>(-(tmp > a));
#endif
}

__host__ __device__ __forceinline__ SmallNTTValue
small_mod64_sub_borrow(SmallNTTValue a, SmallNTTValue b)
{
#if defined(USE_HIP_NATIVE_NTT64) && defined(__HIP_DEVICE_COMPILE__)
    return small_mod64_sub(a, b);
#endif

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && !defined(CUFHE_USE_HIP)
    uint32_t lo, hi;
    // Export the full-width borrow directly, then subtract its existing
    // Goldilocks correction. Publish outputs after consuming every input.
    asm("{.reg .u32 l,h,m;\n\t"
        "sub.cc.u32 l,%2,%4;\n\tsubc.cc.u32 h,%3,%5;\n\tsubc.u32 m,0,0;\n\t"
        "sub.cc.u32 l,l,m;\n\tsubc.u32 h,h,0;\n\tmov.u32 %0,l;\n\tmov.u32 %1,h;\n\t}"
        : "=r"(lo), "=r"(hi)
        : "r"(static_cast<uint32_t>(a)), "r"(static_cast<uint32_t>(a >> 32)),
          "r"(static_cast<uint32_t>(b)), "r"(static_cast<uint32_t>(b >> 32)));
    return (static_cast<uint64_t>(hi) << 32) | lo;
#else
    SmallNTTValue tmp = a - b;
    return tmp - static_cast<uint32_t>(-(tmp > a));
#endif
}

template <int NativeAdd = 0>
__host__ __device__ __forceinline__ SmallNTTValue
small_mod64_reduce_wide(unsigned __int128 value)
{
    const SmallNTTValue lo = static_cast<SmallNTTValue>(value);
    const SmallNTTValue hi = static_cast<SmallNTTValue>(value >> 64);
    const SmallNTTValue hi_lo = static_cast<uint32_t>(hi);
    const SmallNTTValue hi_hi = hi >> 32;

    // With B=2^32 and p=B^2-B+1, B^2 = B-1 (mod p).  Therefore
    // lo + hi*B^2 = lo + hi_lo*(B-1) - hi_hi (mod p).
    // Subtract hi_hi first. If it borrows, subtracting B-1 from the
    // wrapped difference adds p instead of 2^64. Otherwise the difference
    // can be noncanonical, but remains below 2^64. Since folded_hi <= p-B,
    // a carried sum wraps to at most p-B-1: its B-1 correction stays below p.
    // A sum without carry uses the usual >=p correction.
#ifdef USE_HIP_NATIVE_NTT64
    const SmallNTTValue corrected = small_mod64_sub(lo, hi_hi);
#else
    const SmallNTTValue difference = lo - hi_hi;
    const SmallNTTValue corrected = difference -
        (lo < hi_hi ? SmallNTTValue{UINT32_MAX} : 0);
#endif
    const SmallNTTValue folded_hi = (hi_lo << 32) - hi_lo;
    return small_mod64_add<NativeAdd>(corrected, folded_hi);
}

template <int NativeAdd = 0>
__host__ __device__ __forceinline__ SmallNTTValue
small_mod64_mult(SmallNTTValue a, SmallNTTValue b)
{
    return small_mod64_reduce_wide<NativeAdd>(static_cast<unsigned __int128>(a) * b);
}

// In the bit-reversed Goldilocks root table, entry 1 is 2^48, a square root
// of -1.  Keeping the operand constant lets the device compiler replace the
// general 64x64 multiply with shifts while retaining exact field arithmetic.
template <int NativeAdd = 0>
__host__ __device__ __forceinline__ SmallNTTValue
small_mod64_mult_root1(SmallNTTValue a)
{
    return small_mod64_mult<NativeAdd>(a, SmallNTTValue{1} << 48);
}

__host__ __device__ __forceinline__ SmallNTTValue
small_mod64_madd(SmallNTTValue a, SmallNTTValue b, SmallNTTValue c)
{
    return small_mod64_reduce_wide(static_cast<unsigned __int128>(a) * b + c);
}

// Two products and an addend need 129 bits. Each carry contributes
// 2^128 = -2^32 (mod the unchanged Goldilocks prime); combine this term
// with the high-high limb's subtraction to perform only one reduction.
template <int NativeAdd = 0>
__host__ __device__ __forceinline__ SmallNTTValue small_mod64_madd2(
    SmallNTTValue a0, SmallNTTValue b0, SmallNTTValue a1,
    SmallNTTValue b1, SmallNTTValue c)
{
    // Even at UINT64_MAX, a0*b0+c <= 2^128-2^64, so the first sum
    // cannot carry. Only the following product addition needs a carry bit.
    const unsigned __int128 first = static_cast<unsigned __int128>(a0) * b0 + c;
    const unsigned __int128 product1 = static_cast<unsigned __int128>(a1) * b1;
#if defined(__CUDA_ARCH__) && !defined(CUFHE_USE_HIP)
    uint64_t lo, hi;
    uint32_t carry_word;
    // Export the carry from the addition instead of comparing 128-bit sums.
    // Local temporaries consume every input before writing any output operand.
    asm("{\n\t"
        ".reg .u64 sum_lo, sum_hi;\n\t"
        ".reg .u32 sum_carry;\n\t"
        "add.cc.u64 sum_lo, %3, %5;\n\t"
        "addc.cc.u64 sum_hi, %4, %6;\n\t"
        "addc.u32 sum_carry, 0, 0;\n\t"
        "mov.u64 %0, sum_lo;\n\t"
        "mov.u64 %1, sum_hi;\n\t"
        "mov.u32 %2, sum_carry;\n\t"
        "}"
        : "=l"(lo), "=l"(hi), "=r"(carry_word)
        : "l"(static_cast<uint64_t>(first)),
          "l"(static_cast<uint64_t>(first >> 64)),
          "l"(static_cast<uint64_t>(product1)),
          "l"(static_cast<uint64_t>(product1 >> 64)));
    const uint64_t carry = carry_word;
#elif defined(USE_HIP_NATIVE_NTT64) && defined(__HIP_DEVICE_COMPILE__)
    unsigned next = 0;
    uint32_t limbs[4];
#pragma unroll
    for (int limb = 0; limb < 4; ++limb)
        limbs[limb] = __builtin_addc(uint32_t(first >> (32 * limb)),
            uint32_t(product1 >> (32 * limb)), next, &next);
    const uint64_t carry = next;
    const uint64_t lo = (uint64_t(limbs[1]) << 32) | limbs[0];
    const uint64_t hi = (uint64_t(limbs[3]) << 32) | limbs[2];
#else
    const unsigned __int128 with_addend = first + product1;
    const uint64_t carry = with_addend < first;
    const uint64_t lo = static_cast<uint64_t>(with_addend);
    const uint64_t hi = static_cast<uint64_t>(with_addend >> 64);
#endif
    const uint64_t subtraction = (hi >> 32) | (carry << 32);
#ifdef USE_HIP_NATIVE_NTT64
    const uint64_t corrected = small_mod64_sub(lo, subtraction);
#else
    const uint64_t difference = lo - subtraction;
    const uint64_t corrected = difference - (lo < subtraction ? uint64_t{UINT32_MAX} : 0);
#endif
    const uint64_t hi_lo = static_cast<uint32_t>(hi);
    return small_mod64_add<NativeAdd>(corrected, (hi_lo << 32) - hi_lo);
}

__host__ __device__ __forceinline__ void small_mod64_accumulate_product(
    SmallNTTValue a, SmallNTTValue b, SmallNTTValue& limb0,
    SmallNTTValue& limb1, SmallNTTValue& limb2)
{
    const unsigned __int128 product =
        static_cast<unsigned __int128>(a) * b;
    const SmallNTTValue product0 = static_cast<SmallNTTValue>(product);
    const SmallNTTValue product1 =
        static_cast<SmallNTTValue>(product >> 64);

    const SmallNTTValue old0 = limb0;
    limb0 += product0;
    const SmallNTTValue carry0 = limb0 < old0;

    const SmallNTTValue old1 = limb1;
    limb1 += product1;
    const SmallNTTValue carry1 = limb1 < old1;

    const SmallNTTValue old1_carry = limb1;
    limb1 += carry0;
    limb2 += carry1 + static_cast<SmallNTTValue>(limb1 < old1_carry);
}

// Accumulate three 64x64-bit products and one addend into three limbs, then
// reduce once using x^2 = x - 1 for x=2^32 and
// p=x^2-x+1 (the Goldilocks prime).
__host__ __device__ __forceinline__ SmallNTTValue small_mod64_madd3(
    SmallNTTValue a0, SmallNTTValue b0, SmallNTTValue a1,
    SmallNTTValue b1, SmallNTTValue a2, SmallNTTValue b2,
    SmallNTTValue c)
{
    SmallNTTValue limb0 = c;
    SmallNTTValue limb1 = 0;
    SmallNTTValue limb2 = 0;
    small_mod64_accumulate_product(a0, b0, limb0, limb1, limb2);
    small_mod64_accumulate_product(a1, b1, limb0, limb1, limb2);
    small_mod64_accumulate_product(a2, b2, limb0, limb1, limb2);

    const int64_t coeff0 =
        static_cast<int64_t>(static_cast<uint32_t>(limb0)) -
        static_cast<int64_t>(static_cast<uint32_t>(limb1)) -
        static_cast<int64_t>(static_cast<uint32_t>(limb1 >> 32)) +
        static_cast<int64_t>(static_cast<uint32_t>(limb2 >> 32));
    const int64_t coeff1 =
        static_cast<int64_t>(static_cast<uint32_t>(limb0 >> 32)) +
        static_cast<int64_t>(static_cast<uint32_t>(limb1)) -
        static_cast<int64_t>(static_cast<uint32_t>(limb2)) -
        static_cast<int64_t>(static_cast<uint32_t>(limb2 >> 32));

    constexpr __int128 radix = static_cast<__int128>(1) << 32;
    constexpr __int128 modulus = static_cast<__int128>(small_ntt::P);
    __int128 reduced = static_cast<__int128>(coeff0) +
                       static_cast<__int128>(coeff1) * radix + 2 * modulus;
#pragma unroll
    for (int i = 0; i < 3; i++) {
        if (reduced >= modulus) reduced -= modulus;
    }
    return static_cast<SmallNTTValue>(reduced);
}

__host__ __device__ __forceinline__ SmallNTTValue
small_mod31_normalize(SmallNTTValue a)
{
    if (a >= small_ntt31::P) a %= small_ntt31::P;
    return static_cast<uint32_t>(a);
}

__host__ __device__ __forceinline__ SmallNTTValue
small_mod31_add(SmallNTTValue a, SmallNTTValue b)
{
    uint32_t sum = static_cast<uint32_t>(a) + static_cast<uint32_t>(b);
    return (sum >= small_ntt31::P) ? (sum - small_ntt31::P) : sum;
}

__host__ __device__ __forceinline__ SmallNTTValue
small_mod31_sub(SmallNTTValue a, SmallNTTValue b)
{
    uint32_t diff =
        static_cast<uint32_t>(a) + small_ntt31::P - static_cast<uint32_t>(b);
    return (diff >= small_ntt31::P) ? (diff - small_ntt31::P) : diff;
}

// p = 2^31 - factor, hence 2^32 = 2*factor (mod p). Split at
// the native word boundary first, then fold at bit 31. This bound covers
// every uint64_t input, including sums of four canonical products.
__host__ __device__ __forceinline__ uint32_t small_mod31_reduce64(uint64_t z)
{
    constexpr uint32_t p = small_ntt31::P;
    constexpr uint32_t mask = small_ntt31::FOLD_MASK;
    constexpr uint32_t factor = small_ntt31::FOLD_FACTOR;
    constexpr uint64_t max_first = uint64_t(UINT32_MAX) * (2ULL * factor + 1);
    constexpr uint64_t max_second = mask + (max_first >> 31) * factor;
    static_assert(max_second < 2ULL * p && max_second <= UINT32_MAX);
    const uint64_t folded = uint64_t(uint32_t(z)) +
                            uint64_t(uint32_t(z >> 32)) * (2 * factor);
    const uint32_t result = uint32_t(folded & mask) +
                            uint32_t(folded >> 31) * factor;
    return result >= p ? result - p : result;
}

__host__ __device__ __forceinline__ SmallNTTValue
small_mod31_mult(SmallNTTValue a, SmallNTTValue b)
{
#if defined(CUFHE_WORD32_REDUCTION)
    return small_mod31_reduce64(uint64_t(uint32_t(a)) * uint32_t(b));
#else
    constexpr uint32_t p = small_ntt31::P;
    const uint64_t z = static_cast<uint64_t>(static_cast<uint32_t>(a)) *
                       static_cast<uint32_t>(b);
    constexpr uint32_t mask = small_ntt31::FOLD_MASK;
    constexpr uint32_t factor = small_ntt31::FOLD_FACTOR;

    // p = 2^31 - 10239, so 2^31 is congruent to 10239 modulo p.
    // For z < p^2, two folds leave a value below 2p.
    const uint32_t lo = static_cast<uint32_t>(z) & mask;
    const uint32_t hi = static_cast<uint32_t>(z >> 31);
    const uint64_t folded = lo + static_cast<uint64_t>(hi) * factor;
    const uint32_t result = (static_cast<uint32_t>(folded) & mask) +
                            static_cast<uint32_t>(folded >> 31) * factor;
    return (result >= p) ? (result - p) : result;
#endif
}

__host__ __device__ __forceinline__ SmallNTTValue
small_mod31_madd(SmallNTTValue a, SmallNTTValue b, SmallNTTValue c)
{
#if defined(CUFHE_WORD32_REDUCTION)
    return small_mod31_reduce64(uint64_t(uint32_t(a)) * uint32_t(b) + uint32_t(c));
#else
    constexpr uint32_t p = small_ntt31::P;
    const uint64_t z = static_cast<uint64_t>(static_cast<uint32_t>(a)) *
                           static_cast<uint32_t>(b) +
                       static_cast<uint32_t>(c);
    constexpr uint32_t mask = small_ntt31::FOLD_MASK;
    constexpr uint32_t factor = small_ntt31::FOLD_FACTOR;

    const uint32_t lo = static_cast<uint32_t>(z) & mask;
    const uint32_t hi = static_cast<uint32_t>(z >> 31);
    const uint64_t folded = lo + static_cast<uint64_t>(hi) * factor;
    const uint32_t result = (static_cast<uint32_t>(folded) & mask) +
                            static_cast<uint32_t>(folded >> 31) * factor;
    return (result >= p) ? (result - p) : result;
#endif
}

// Canonical inputs keep these fused sums below 2^64.
__host__ __device__ __forceinline__ SmallNTTValue small_mod31_madd3(
    SmallNTTValue a0, SmallNTTValue b0, SmallNTTValue a1, SmallNTTValue b1,
    SmallNTTValue a2, SmallNTTValue b2, SmallNTTValue c)
{
#if defined(CUFHE_WORD32_REDUCTION)
    const uint64_t z = uint64_t(uint32_t(a0)) * uint32_t(b0) +
                       uint64_t(uint32_t(a1)) * uint32_t(b1) +
                       uint64_t(uint32_t(a2)) * uint32_t(b2) + uint32_t(c);
    return small_mod31_reduce64(z);
#else
    constexpr uint32_t p = small_ntt31::P;
    constexpr uint32_t mask = small_ntt31::FOLD_MASK;
    constexpr uint32_t factor = small_ntt31::FOLD_FACTOR;
    const uint64_t z =
        static_cast<uint64_t>(static_cast<uint32_t>(a0)) *
            static_cast<uint32_t>(b0) +
        static_cast<uint64_t>(static_cast<uint32_t>(a1)) *
            static_cast<uint32_t>(b1) +
        static_cast<uint64_t>(static_cast<uint32_t>(a2)) *
            static_cast<uint32_t>(b2) +
        static_cast<uint32_t>(c);

    const uint64_t folded =
        (z & mask) + static_cast<uint64_t>(z >> 31) * factor;
    const uint32_t result =
        static_cast<uint32_t>(folded & mask) +
        static_cast<uint32_t>(folded >> 31) * factor;
    return (result >= p) ? (result - p) : result;
#endif
}

__host__ __device__ __forceinline__ SmallNTTValue small_mod31_madd4(
    SmallNTTValue a0, SmallNTTValue b0, SmallNTTValue a1, SmallNTTValue b1,
    SmallNTTValue a2, SmallNTTValue b2, SmallNTTValue a3, SmallNTTValue b3,
    SmallNTTValue c)
{
#if defined(CUFHE_WORD32_REDUCTION)
    constexpr uint32_t p = small_ntt31::P;
    static_assert(uint64_t(p - 1) * (p - 1) <= (UINT64_MAX - (p - 1)) / 4);
    const uint64_t z = uint64_t(uint32_t(a0)) * uint32_t(b0) +
                       uint64_t(uint32_t(a1)) * uint32_t(b1) +
                       uint64_t(uint32_t(a2)) * uint32_t(b2) +
                       uint64_t(uint32_t(a3)) * uint32_t(b3) + uint32_t(c);
    return small_mod31_reduce64(z);
#else
    constexpr uint32_t p = small_ntt31::P;
    constexpr uint32_t mask = small_ntt31::FOLD_MASK;
    constexpr uint32_t factor = small_ntt31::FOLD_FACTOR;
    static_assert(uint64_t(p - 1) * (p - 1) <= (UINT64_MAX - (p - 1)) / 4);
    static_assert(uint64_t(mask) + uint64_t(4) * factor * factor < uint64_t(2) * p);
    const uint64_t z = uint64_t(uint32_t(a0)) * uint32_t(b0) +
                       uint64_t(uint32_t(a1)) * uint32_t(b1) +
                       uint64_t(uint32_t(a2)) * uint32_t(b2) +
                       uint64_t(uint32_t(a3)) * uint32_t(b3) + uint32_t(c);
    const uint64_t folded = (z & mask) + (z >> 31) * factor;
    const uint32_t result = uint32_t(folded & mask) + uint32_t(folded >> 31) * factor;
    return result >= p ? result - p : result;
#endif
}

template <uint32_t N, uint32_t Q_BITS = 32>
__host__ __device__ __forceinline__ SmallNTTValue
small_mod_normalize(SmallNTTValue a)
{
    if constexpr (Q_BITS == 32) {
        return small_mod31_normalize(a);
    }
    else {
        return small_mod64_normalize(a);
    }
}

template <uint32_t N, uint32_t Q_BITS = 32, int NativeAdd = 0>
__host__ __device__ __forceinline__ SmallNTTValue small_mod_add(SmallNTTValue a,
                                                                SmallNTTValue b)
{
    if constexpr (Q_BITS == 32) {
        return small_mod31_add(a, b);
    }
    else {
        return small_mod64_add<NativeAdd>(a, b);
    }
}

template <uint32_t N, uint32_t Q_BITS = 32>
__host__ __device__ __forceinline__ SmallNTTValue small_mod_sub(SmallNTTValue a,
                                                                SmallNTTValue b)
{
    if constexpr (Q_BITS == 32) {
        return small_mod31_sub(a, b);
    }
    else {
        return small_mod64_sub(a, b);
    }
}

template <uint32_t N, uint32_t Q_BITS = 32, int NativeAdd = 0>
__host__ __device__ __forceinline__ SmallNTTValue
small_mod_mult(SmallNTTValue a, SmallNTTValue b)
{
    if constexpr (Q_BITS == 32) {
        return small_mod31_mult(a, b);
    }
    else {
        return small_mod64_mult<NativeAdd>(a, b);
    }
}

template <uint32_t N, uint32_t Q_BITS = 32>
__host__ __device__ __forceinline__ SmallNTTValue
small_mod_madd(SmallNTTValue a, SmallNTTValue b, SmallNTTValue c)
{
    if constexpr (Q_BITS == 32) {
        return small_mod31_madd(a, b, c);
    }
    else {
        return small_mod64_madd(a, b, c);
    }
}

template <uint32_t N, uint32_t Q_BITS = 32>
__host__ __device__ __forceinline__ SmallNTTValue small_mod_madd3(
    SmallNTTValue a0, SmallNTTValue b0, SmallNTTValue a1, SmallNTTValue b1,
    SmallNTTValue a2, SmallNTTValue b2, SmallNTTValue c)
{
    if constexpr (Q_BITS == 32) {
        return small_mod31_madd3(a0, b0, a1, b1, a2, b2, c);
    }
    else {
        return small_mod64_madd3(a0, b0, a1, b1, a2, b2, c);
    }
}

template <uint32_t N, uint32_t Q_BITS = 32, typename TorusT>
__host__ __device__ __forceinline__ SmallNTTValue
torus_to_ntt_mod(TorusT torus_val)
{
    using UnsignedT = std::make_unsigned_t<TorusT>;
    constexpr int bits = std::numeric_limits<UnsignedT>::digits;
    const auto a = static_cast<UnsignedT>(torus_val);
    unsigned __int128 prod =
        static_cast<unsigned __int128>(a) * SmallNTTModulus<N, Q_BITS>::P;
    prod += static_cast<unsigned __int128>(1) << (bits - 1);
    return static_cast<SmallNTTValue>(prod >> bits);
}

template <uint32_t N, uint32_t Q_BITS = 32>
__host__ __device__ __forceinline__ SmallNTTValue
signed_int_to_ntt_mod(int32_t val)
{
    if (val < 0) {
        return small_mod_sub<N, Q_BITS>(
            0, static_cast<SmallNTTValue>(-static_cast<int64_t>(val)));
    }
    return static_cast<SmallNTTValue>(val);
}

__host__ __device__ __forceinline__ uint64_t
ntt_abs_to_torus64_goldilocks(SmallNTTValue val)
{
    const unsigned __int128 mul = val;
    return static_cast<uint64_t>(((mul << 64) + (mul << 32) - mul +
                                  (static_cast<unsigned __int128>(1) << 63)) >>
                                 64);
}

// The signed conversion supplies a canonical magnitude v <= (p-1)/2.
// With v=h*2^32+l, the existing rounded uint128 expression is exactly
// v+h+(l>h+2^31). The strict comparison preserves its rounding threshold.
__host__ __device__ __forceinline__ uint64_t
ntt_magnitude_to_torus64_goldilocks(SmallNTTValue val)
{
#if defined(USE_HIP_FAST_TORUS64) || (defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && !defined(CUFHE_USE_HIP))
    const uint32_t hi = static_cast<uint32_t>(val >> 32);
    const uint32_t lo = static_cast<uint32_t>(val);
    return val + hi + static_cast<uint64_t>(lo > hi + 0x80000000u);
#else
    return ntt_abs_to_torus64_goldilocks(val);
#endif
}

template <uint32_t N, uint32_t Q_BITS = 32, bool DirectSigned = false>
__host__ __device__ __forceinline__ uint64_t
ntt_mod_to_torus64(SmallNTTValue val)
{
    if constexpr (Q_BITS == 32) {
        const bool neg = val > small_ntt31::HALF_P;
        const SmallNTTValue mag = neg ? (small_ntt31::P - val) : val;
        const unsigned __int128 scaled =
            (static_cast<unsigned __int128>(mag) << 64) + small_ntt31::HALF_P;
        const uint64_t torus64 = static_cast<uint64_t>(scaled / small_ntt31::P);
        return neg ? static_cast<uint64_t>(-torus64) : torus64;
    }
    else {
#if defined(USE_HIP_FAST_TORUS64) || (defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && !defined(CUFHE_USE_HIP))
        if constexpr (DirectSigned) {
            // For a canonical residue v=h*2^32+l, combine the existing signed
            // magnitude conversion into v+h+(l>threshold), modulo 2^64.
            // The negative half adds two to the wrapping 32-bit threshold.
            const uint32_t hi = static_cast<uint32_t>(val >> 32);
            const uint32_t lo = static_cast<uint32_t>(val);
            const uint32_t threshold = hi + 0x80000000u +
                (val > small_ntt::HALF_P ? 2u : 0u);
            return val + hi + static_cast<uint64_t>(lo > threshold);
        }
#endif
        if (val > small_ntt::HALF_P) {
            const uint64_t mag =
                ntt_magnitude_to_torus64_goldilocks(small_ntt::P - val);
            return static_cast<uint64_t>(-mag);
        }
        return ntt_magnitude_to_torus64_goldilocks(val);
    }
}

template <uint32_t N, uint32_t Q_BITS = 32>
__host__ __device__ __forceinline__ uint32_t
ntt_mod_to_torus32(SmallNTTValue val)
{
    if constexpr (Q_BITS == 32) {
        const bool neg = val > small_ntt31::HALF_P;
        const uint32_t mag =
            static_cast<uint32_t>(neg ? (small_ntt31::P - val) : val);
        uint64_t temp =
            static_cast<uint64_t>(mag) * small_ntt31::INV_MODSWITCH_MUL;
        uint32_t torus32 = static_cast<uint32_t>((temp + (1ULL << 30)) >> 31);
        return neg ? static_cast<uint32_t>(-torus32) : torus32;
    }
    else {
        const bool neg = val > small_ntt::HALF_P;
        const uint64_t torus64 =
            ntt_magnitude_to_torus64_goldilocks(neg ? (small_ntt::P - val) : val);
        uint32_t torus32 = static_cast<uint32_t>(torus64 >> 32);
        torus32 +=
            static_cast<uint32_t>((torus64 & 0xFFFFFFFFULL) >= 0x80000000ULL);
        return neg ? static_cast<uint32_t>(-torus32) : torus32;
    }
}

#ifdef CUFHE_GPU_DEVICE_COMPILER

extern __constant__ uint32_t d_const_forward_root_31[TFHEpp::lvl1param::n];
extern __constant__ uint32_t d_const_inverse_root_31[TFHEpp::lvl1param::n];
extern __constant__ uint32_t
    d_const_forward_root_31_shoup[TFHEpp::lvl1param::n];
extern __constant__ uint32_t
    d_const_inverse_root_31_shoup[TFHEpp::lvl1param::n];
extern __constant__ uint64_t d_const_forward_root_64[TFHEpp::lvl2param::n];
extern __constant__ uint64_t d_const_inverse_root_64[TFHEpp::lvl2param::n];

template <class T>
__device__ __forceinline__ T SmallNTTShuffleXor(const T value,
                                                const int lane_mask)
{
    if constexpr (sizeof(T) == sizeof(uint32_t)) {
        return static_cast<T>(__shfl_xor_sync(
            0xFFFFFFFFULL, static_cast<uint32_t>(value), lane_mask));
    }
    else {
        static_assert(sizeof(T) == sizeof(uint64_t),
                      "Unsupported NTT shuffle value width");
        uint32_t lo = static_cast<uint32_t>(value);
        uint32_t hi = static_cast<uint32_t>(value >> 32);
        lo = __shfl_xor_sync(0xFFFFFFFFULL, lo, lane_mask);
        hi = __shfl_xor_sync(0xFFFFFFFFULL, hi, lane_mask);
        return static_cast<T>((static_cast<uint64_t>(hi) << 32) | lo);
    }
}

// Cooley-Tukey butterfly for forward NTT
template <int N_POWER, uint32_t Q_BITS = 32, bool NativeSubtract = false, int NativeAdd = 0>
__device__ __forceinline__ void SmallCooleyTukeyUnit(
    SmallNTTValueFor<1U << N_POWER, Q_BITS>& U, SmallNTTValueFor<1U << N_POWER, Q_BITS>& V,
    SmallNTTValueFor<1U << N_POWER, Q_BITS> root)
{
    constexpr uint32_t N = 1U << N_POWER;
    SmallNTTValue u = U;
    SmallNTTValue v = small_mod_mult<N, Q_BITS, NativeAdd>(V, root);
    U = small_mod_add<N, Q_BITS, NativeAdd>(u, v);
    if constexpr (NativeSubtract && Q_BITS == 64)
        V = small_mod64_sub_borrow(u, v);
    else
        V = small_mod_sub<N, Q_BITS>(u, v);
}

// Gentleman-Sande butterfly for inverse NTT
template <int N_POWER, uint32_t Q_BITS = 32, int NativeAdd = 0>
__device__ __forceinline__ void SmallGentlemanSandeUnit(
    SmallNTTValueFor<1U << N_POWER, Q_BITS>& U, SmallNTTValueFor<1U << N_POWER, Q_BITS>& V,
    SmallNTTValueFor<1U << N_POWER, Q_BITS> root)
{
    constexpr uint32_t N = 1U << N_POWER;
    SmallNTTValue u = U;
    SmallNTTValue v = V;
    U = small_mod_add<N, Q_BITS, NativeAdd>(u, v);
    V = small_mod_mult<N, Q_BITS, NativeAdd>(small_mod_sub<N, Q_BITS>(u, v), root);
}

// Shoup modular multiplication by a fixed operand with precomputed quotient
// w_shoup = floor(w << 32 / P).  Valid for any 32-bit v and w < P; the result
// lands in [0, 2P) before the final correction.  Replaces the two-fold
// pseudo-Mersenne reduction with two 32-bit low multiplies and one high
// multiply when the multiplicand is a table constant.
__device__ __forceinline__ uint32_t small_mod31_mult_shoup(uint32_t v,
                                                           uint32_t w,
                                                           uint32_t w_shoup)
{
    const uint32_t q = __umulhi(v, w_shoup);
    const uint32_t r = v * w - q * small_ntt31::P;
    return (r >= small_ntt31::P) ? (r - small_ntt31::P) : r;
}

__device__ __forceinline__ void SmallCooleyTukeyShoupUnit(uint32_t& U,
                                                          uint32_t& V,
                                                          uint32_t root,
                                                          uint32_t root_shoup)
{
    const uint32_t u = U;
    const uint32_t v = small_mod31_mult_shoup(V, root, root_shoup);
    U = small_mod31_add(u, v);
    V = small_mod31_sub(u, v);
}

// Both inputs and outputs are in [0, 2p). Shoup multiplication accepts any
// uint32 input. Normalize only the untwiddled input; 2p fits in uint32, so
// both output expressions are exact without overflow. Consumers must normalize
// before arithmetic that requires canonical values.
__device__ __forceinline__ void SmallCooleyTukeyLazyShoupUnit(
    uint32_t& U, uint32_t& V, uint32_t root, uint32_t root_shoup)
{
    constexpr uint32_t p = small_ntt31::P;
    static_assert(uint64_t(p) * 2 <= UINT32_MAX);
    const uint32_t u = U >= p ? U - p : U;
    const uint32_t v = small_mod31_mult_shoup(V, root, root_shoup);
    U = u + v;
    V = u + p - v;
}

__device__ __forceinline__ void SmallGentlemanSandeShoupUnit(uint32_t& U,
                                                             uint32_t& V,
                                                             uint32_t root,
                                                             uint32_t root_shoup)
{
    const uint32_t u = U;
    const uint32_t v = V;
    U = small_mod31_add(u, v);
#if (defined(USE_CUDA_UNREDUCED_INVERSE_DIFF) || defined(USE_HIP_UNREDUCED_INVERSE_DIFF))
    // Canonical inputs give u + p - v < 2p < 2^32. Shoup accepts this
    // unreduced difference and returns the same canonical product.
    V = small_mod31_mult_shoup(u + small_ntt31::P - v, root, root_shoup);
#else
    V = small_mod31_mult_shoup(small_mod31_sub(u, v), root, root_shoup);
#endif
}

__device__ __forceinline__ void SmallCooleyTukeyRadix4ShoupUnit(
    uint32_t& a, uint32_t& b, uint32_t& c, uint32_t& d, uint32_t root0,
    uint32_t root0_shoup, uint32_t root1_lo, uint32_t root1_lo_shoup,
    uint32_t root1_hi, uint32_t root1_hi_shoup)
{
    SmallCooleyTukeyShoupUnit(a, c, root0, root0_shoup);
    SmallCooleyTukeyShoupUnit(b, d, root0, root0_shoup);
    SmallCooleyTukeyShoupUnit(a, b, root1_lo, root1_lo_shoup);
    SmallCooleyTukeyShoupUnit(c, d, root1_hi, root1_hi_shoup);
}

__device__ __forceinline__ void SmallGentlemanSandeRadix4ShoupUnit(
    uint32_t& a, uint32_t& b, uint32_t& c, uint32_t& d, uint32_t root0_lo,
    uint32_t root0_lo_shoup, uint32_t root0_hi, uint32_t root0_hi_shoup,
    uint32_t root1, uint32_t root1_shoup)
{
    SmallGentlemanSandeShoupUnit(a, b, root0_lo, root0_lo_shoup);
    SmallGentlemanSandeShoupUnit(c, d, root0_hi, root0_hi_shoup);
    SmallGentlemanSandeShoupUnit(a, c, root1, root1_shoup);
    SmallGentlemanSandeShoupUnit(b, d, root1, root1_shoup);
}

// Scaled variant of the final inverse stage: the root multiply uses Shoup,
// the 1/N normalization keeps the generic multiply.
__device__ __forceinline__ void SmallGentlemanSandeScaledShoupUnit(
    uint32_t& U, uint32_t& V, uint32_t scaled_root, uint32_t scaled_root_shoup,
    uint32_t n_inverse)
{
    const uint32_t u = U;
    const uint32_t v = V;
    U = small_mod31_mult(small_mod31_add(u, v), n_inverse);
#if (defined(USE_CUDA_UNREDUCED_INVERSE_DIFF) || defined(USE_HIP_UNREDUCED_INVERSE_DIFF))
    V = small_mod31_mult_shoup(u + small_ntt31::P - v, scaled_root,
                               scaled_root_shoup);
#else
    V = small_mod31_mult_shoup(small_mod31_sub(u, v), scaled_root,
                               scaled_root_shoup);
#endif
}

template <int NativeAdd = 0>
__device__ __forceinline__ void SmallCooleyTukeyGoldilocksRoot1Unit(
    uint64_t& U, uint64_t& V)
{
    const uint64_t u = U;
    const uint64_t v = small_mod64_mult_root1<NativeAdd>(V);
    U = small_mod64_add<NativeAdd>(u, v);
    V = small_mod64_sub(u, v);
}

// Exact division by 2^Power in the unchanged Goldilocks field, for a < p.
// With a = h*2^Power + low and t = -low mod 2^Power,
// (a+t*p)/2^Power = h + (t<<(64-Power)) - (t<<(32-Power)) + (low!=0).
// Since a<p and t<2^Power, the result is already canonical.
template <int Power>
__host__ __device__ __forceinline__ uint64_t small_mod64_div_pow2(uint64_t a)
{
    static_assert(Power > 0 && Power < 32);
    constexpr uint32_t mask = (uint32_t{1} << Power) - 1;
    const uint32_t low = static_cast<uint32_t>(a) & mask;
    const uint64_t t = (-low) & mask;
#if defined(__CUDA_ARCH__) && !defined(CUFHE_USE_HIP)
    const uint32_t shifted = static_cast<uint32_t>(t) << (32 - Power);
    // shifted is zero iff low is zero, so this correction never underflows.
    const uint32_t correction = shifted - static_cast<uint32_t>(low != 0);
    const uint32_t low_base = static_cast<uint32_t>(a >> Power);
    const uint32_t high_base = static_cast<uint32_t>(a >> (32 + Power)) + shifted;
    uint32_t result_low, result_high;
    asm("sub.cc.u32 %0, %2, %3;\n\t"
        "subc.u32 %1, %4, 0;\n\t"
        : "=&r"(result_low), "=&r"(result_high)
        : "r"(low_base), "r"(correction), "r"(high_base));
    return (uint64_t{result_high} << 32) | result_low;
#else
    return (a >> Power) + (t << (64 - Power)) -
           (t << (32 - Power)) + (low != 0);
#endif
}

// Fixed 1/N normalization for the final inverse stage. The difference
// retains its supplied pre-scaled root; the sum uses exact modular division.
// Inputs and outputs are canonical Goldilocks residues.
template <int Power, int NativeAdd = 0>
__host__ __device__ __forceinline__ void SmallGentlemanSandeGoldilocksScaledUnit(
    uint64_t& U, uint64_t& V, uint64_t scaled_root)
{
    static_assert(Power > 0 && Power < 32);
    const uint64_t u = U, v = V;
    U = small_mod64_div_pow2<Power>(small_mod64_add<NativeAdd>(u, v));
    const uint64_t difference = small_mod64_sub(u, v);
    V = small_mod64_mult<NativeAdd>(difference, scaled_root);
}

template <int N_POWER, uint32_t Q_BITS = 32, int NativeAdd = 0>
__device__ __forceinline__ void SmallGentlemanSandeScaledUnit(
    SmallNTTValueFor<1U << N_POWER, Q_BITS>& U,
    SmallNTTValueFor<1U << N_POWER, Q_BITS>& V,
    SmallNTTValueFor<1U << N_POWER, Q_BITS> scaled_root,
    SmallNTTValueFor<1U << N_POWER, Q_BITS> n_inverse)
{
    constexpr uint32_t N = 1U << N_POWER;
    const SmallNTTValue u = U;
    const SmallNTTValue v = V;
    U = small_mod_mult<N, Q_BITS, NativeAdd>(small_mod_add<N, Q_BITS, NativeAdd>(u, v), n_inverse);
    V = small_mod_mult<N, Q_BITS, NativeAdd>(small_mod_sub<N, Q_BITS>(u, v), scaled_root);
}

template <int N_POWER, uint32_t Q_BITS = 32, bool NativeSubtract = false, int NativeAdd = 0>
__device__ __forceinline__ void SmallCooleyTukeyRadix4Unit(
    SmallNTTValueFor<1U << N_POWER, Q_BITS>& a,
    SmallNTTValueFor<1U << N_POWER, Q_BITS>& b,
    SmallNTTValueFor<1U << N_POWER, Q_BITS>& c,
    SmallNTTValueFor<1U << N_POWER, Q_BITS>& d,
    const SmallNTTValueFor<1U << N_POWER, Q_BITS> root_stage0,
    const SmallNTTValueFor<1U << N_POWER, Q_BITS> root_stage1_lo,
    const SmallNTTValueFor<1U << N_POWER, Q_BITS> root_stage1_hi)
{
    SmallCooleyTukeyUnit<N_POWER, Q_BITS, NativeSubtract, NativeAdd>(a, c, root_stage0);
    SmallCooleyTukeyUnit<N_POWER, Q_BITS, NativeSubtract, NativeAdd>(b, d, root_stage0);
    SmallCooleyTukeyUnit<N_POWER, Q_BITS, NativeSubtract, NativeAdd>(a, b, root_stage1_lo);
    SmallCooleyTukeyUnit<N_POWER, Q_BITS, NativeSubtract, NativeAdd>(c, d, root_stage1_hi);
}

template <int N_POWER, uint32_t Q_BITS = 32, int NativeAdd = 0>
__device__ __forceinline__ void SmallGentlemanSandeRadix4Unit(
    SmallNTTValueFor<1U << N_POWER, Q_BITS>& a,
    SmallNTTValueFor<1U << N_POWER, Q_BITS>& b,
    SmallNTTValueFor<1U << N_POWER, Q_BITS>& c,
    SmallNTTValueFor<1U << N_POWER, Q_BITS>& d,
    const SmallNTTValueFor<1U << N_POWER, Q_BITS> root_stage0_lo,
    const SmallNTTValueFor<1U << N_POWER, Q_BITS> root_stage0_hi,
    const SmallNTTValueFor<1U << N_POWER, Q_BITS> root_stage1)
{
    SmallGentlemanSandeUnit<N_POWER, Q_BITS, NativeAdd>(a, b, root_stage0_lo);
    SmallGentlemanSandeUnit<N_POWER, Q_BITS, NativeAdd>(c, d, root_stage0_hi);
    SmallGentlemanSandeUnit<N_POWER, Q_BITS, NativeAdd>(a, c, root_stage1);
    SmallGentlemanSandeUnit<N_POWER, Q_BITS, NativeAdd>(b, d, root_stage1);
}

template <int N_POWER, uint32_t Q_BITS = 32, bool NativeSubtract = false, int NativeAdd = 0,
          bool ExportAdjacent = false>
__device__ __forceinline__ void SmallForwardNTT(
    SmallNTTValueFor<1U << N_POWER, Q_BITS>* sh,
    const SmallNTTValueFor<1U << N_POWER, Q_BITS>* root_table, int tid,
    SmallNTTValueFor<1U << N_POWER, Q_BITS>* output_pair = nullptr)
{
    static_assert(N_POWER >= 6, "NTT length must be at least 64");
#if defined(CUFHE_WARP_TRANSFORM_TAIL)
    constexpr uint32_t N = 1U << N_POWER;
#endif

    int t_2 = N_POWER - 1;
    int t_ = N_POWER - 1;
    int m = 1;
    int t = 1 << t_;

    int in_shared_address = ((tid >> t_) << t_) + tid;
    int current_root_index;

#pragma unroll
    for (int lp = 0; lp < (N_POWER - 6) / 2; lp++) {
        if (tid < (1 << (N_POWER - 2))) {
            const int radix_t = t >> 1;
            const int group = tid >> (t_ - 1);
            const int offset = tid & (radix_t - 1);
            const int address = (group << (t_ + 1)) + offset;

            const int root0_index = m + group;
            const int root1_lo_index = (m << 1) + (group << 1);
            const int root1_hi_index = root1_lo_index + 1;
            SmallNTTValueFor<1U << N_POWER, Q_BITS> root1_lo =
                __ldg(&root_table[root1_lo_index]);
            SmallNTTValueFor<1U << N_POWER, Q_BITS> root1_hi =
                __ldg(&root_table[root1_hi_index]);
            if constexpr (Q_BITS == 32) {
                root1_lo = d_const_forward_root_31[root1_lo_index];
                root1_hi = d_const_forward_root_31[root1_hi_index];
            }
            else if constexpr (Q_BITS == 64) {
                root1_lo = d_const_forward_root_64[root1_lo_index];
                root1_hi = d_const_forward_root_64[root1_hi_index];
            }

            SmallNTTValueFor<1U << N_POWER, Q_BITS> a = sh[address];
            SmallNTTValueFor<1U << N_POWER, Q_BITS> b = sh[address + radix_t];
            SmallNTTValueFor<1U << N_POWER, Q_BITS> c = sh[address + t];
            SmallNTTValueFor<1U << N_POWER, Q_BITS> d =
                sh[address + t + radix_t];
            if constexpr (Q_BITS == 64) {
                if (lp == 0) {
                    if constexpr (NativeSubtract) {
                        SmallCooleyTukeyUnit<N_POWER, 64, true>(a, c, uint64_t{1} << 48);
                        SmallCooleyTukeyUnit<N_POWER, 64, true>(b, d, uint64_t{1} << 48);
                    } else {
                        SmallCooleyTukeyGoldilocksRoot1Unit<NativeAdd>(a, c);
                        SmallCooleyTukeyGoldilocksRoot1Unit<NativeAdd>(b, d);
                    }
                    SmallCooleyTukeyUnit<N_POWER, Q_BITS, NativeSubtract, NativeAdd>(a, b, root1_lo);
                    SmallCooleyTukeyUnit<N_POWER, Q_BITS, NativeSubtract, NativeAdd>(c, d, root1_hi);
                }
                else {
                    const auto root0 = d_const_forward_root_64[root0_index];
                    SmallCooleyTukeyRadix4Unit<N_POWER, Q_BITS, NativeSubtract, NativeAdd>(
                        a, b, c, d, root0, root1_lo, root1_hi);
                }
            }
            else {
                const auto root0 = d_const_forward_root_31[root0_index];
#if defined(USE_CUDA_SHOUP_NTT)
                SmallCooleyTukeyRadix4ShoupUnit(
                    a, b, c, d, root0,
                    d_const_forward_root_31_shoup[root0_index], root1_lo,
                    d_const_forward_root_31_shoup[root1_lo_index], root1_hi,
                    d_const_forward_root_31_shoup[root1_hi_index]);
#else
                SmallCooleyTukeyRadix4Unit<N_POWER, Q_BITS, NativeSubtract, NativeAdd>(a, b, c, d, root0,
                                                     root1_lo, root1_hi);
#endif
            }
            sh[address] = a;
            sh[address + radix_t] = b;
            sh[address + t] = c;
            sh[address + t + radix_t] = d;
        }

        t >>= 2;
        t_2 -= 2;
        t_ -= 2;
        m <<= 2;
        in_shared_address = ((tid >> t_) << t_) + tid;
        __syncthreads();
    }

    if constexpr ((N_POWER - 6) % 2 != 0) {
        current_root_index = m + (tid >> t_2);
        SmallNTTValueFor<1U << N_POWER, Q_BITS> root =
            __ldg(&root_table[current_root_index]);
        if constexpr (Q_BITS == 32) {
            root = d_const_forward_root_31[current_root_index];
        }
        else if constexpr (Q_BITS == 64) {
            root = d_const_forward_root_64[current_root_index];
        }
        SmallCooleyTukeyUnit<N_POWER, Q_BITS, NativeSubtract, NativeAdd>(sh[in_shared_address],
                                      sh[in_shared_address + t], root);
        t >>= 1;
        t_2 -= 1;
        t_ -= 1;
        m <<= 1;
        in_shared_address = ((tid >> t_) << t_) + tid;
        __syncthreads();
    }

#if defined(CUFHE_WARP_TRANSFORM_TAIL)
    if constexpr (UseWarpNTTTail<Q_BITS>) {
        // Stride 32 is the boundary between shared-memory and wave-local
        // stages on wave32.  Keep its outputs in registers and shuffle the
        // stride-16 pairs into place instead of round-tripping through LDS.
        current_root_index = m + (tid >> t_2);
        auto boundary_u = sh[in_shared_address];
        auto boundary_v = sh[in_shared_address + t];
        SmallCooleyTukeyUnit<N_POWER, Q_BITS, NativeSubtract, NativeAdd>(
            boundary_u, boundary_v,
            __ldg(&root_table[current_root_index]));

        const auto peer_u = SmallNTTShuffleXor(boundary_u, 16);
        const auto peer_v = SmallNTTShuffleXor(boundary_v, 16);
        const bool upper_half = (tid & 16) != 0;
        auto reg_u = upper_half ? peer_v : boundary_u;
        auto reg_v = upper_half ? boundary_v : peer_u;

        t >>= 1;
        --t_2;
        --t_;
        m <<= 1;

        current_root_index = m + (tid >> t_2);
        SmallCooleyTukeyUnit<N_POWER, Q_BITS, NativeSubtract, NativeAdd>(
            reg_u, reg_v, __ldg(&root_table[current_root_index]));

        t >>= 1;
        --t_2;
        --t_;
        m <<= 1;

#pragma unroll
        for (int xor_mask = 8; xor_mask >= 1; xor_mask >>= 1) {
            const bool is_upper = (tid & xor_mask) != 0;
            const auto sent = is_upper ? reg_u : reg_v;
            const auto received = SmallNTTShuffleXor(sent, xor_mask);
            if (is_upper)
                reg_u = received;
            else
                reg_v = received;

            current_root_index = m + (tid >> t_2);
            SmallCooleyTukeyUnit<N_POWER, Q_BITS, NativeSubtract, NativeAdd>(
                reg_u, reg_v, __ldg(&root_table[current_root_index]));
            t >>= 1;
            --t_2;
            --t_;
            m <<= 1;
        }

#if !defined(CUFHE_USE_HIP)
        // Finish all shared loads before publishing the permuted register tail.
        __syncwarp();
#endif
        if constexpr (ExportAdjacent) {
            output_pair[0] = reg_u;
            output_pair[1] = reg_v;
        } else {
            sh[2 * tid] = reg_u;
            sh[2 * tid + 1] = reg_v;
        }
    }
    else
#endif
    {
        static_assert(!ExportAdjacent, "Adjacent export requires the warp transform tail");
#pragma unroll 1
        for (int lp = 0; lp < 6; lp++) {
            current_root_index = m + (tid >> t_2);
#if defined(USE_CUDA_SHOUP_NTT)
            if constexpr (Q_BITS == 32) {
                SmallCooleyTukeyShoupUnit(
                    sh[in_shared_address], sh[in_shared_address + t],
                    __ldg(&root_table[current_root_index]),
                    __ldg(&root_table[(1U << N_POWER) + current_root_index]));
            }
            else {
                SmallCooleyTukeyUnit<N_POWER, Q_BITS, NativeSubtract, NativeAdd>(
                    sh[in_shared_address], sh[in_shared_address + t],
                    __ldg(&root_table[current_root_index]));
            }
#else
            SmallCooleyTukeyUnit<N_POWER, Q_BITS, NativeSubtract, NativeAdd>(
                sh[in_shared_address], sh[in_shared_address + t],
                __ldg(&root_table[current_root_index]));
#endif

            t >>= 1;
            --t_2;
            --t_;
            m <<= 1;
            in_shared_address = ((tid >> t_) << t_) + tid;
#if !defined(CUFHE_USE_HIP)
            __syncwarp();
#endif
        }
    }
    __syncthreads();
}

template <int N_POWER, uint32_t Q_BITS = 32, int NativeAdd = 0>
__device__ __forceinline__ void SmallInverseNTT(
    SmallNTTValueFor<1U << N_POWER, Q_BITS>* sh,
    const SmallNTTValueFor<1U << N_POWER, Q_BITS>* root_table,
    SmallNTTValueFor<1U << N_POWER, Q_BITS> n_inverse, int tid)
{
    static_assert(N_POWER >= 6, "NTT length must be at least 64");
    constexpr uint32_t N = 1U << N_POWER;

    int t_2 = 0;
    int t_ = 0;
    int m = 1 << (N_POWER - 1);
    int t = 1;

    int in_shared_address = ((tid >> t_) << t_) + tid;
    int current_root_index;

#if defined(CUFHE_WARP_TRANSFORM_TAIL)
    if constexpr (UseWarpNTTTail<Q_BITS>) {
        auto reg_u = sh[2 * tid];
        auto reg_v = sh[2 * tid + 1];
        current_root_index = m + (tid >> t_2);
        SmallGentlemanSandeUnit<N_POWER, Q_BITS, NativeAdd>(
            reg_u, reg_v, __ldg(&root_table[current_root_index]));

        t <<= 1;
        ++t_2;
        ++t_;
        m >>= 1;

#pragma unroll
        for (int xor_mask = 1; xor_mask <= 8; xor_mask <<= 1) {
            const bool is_upper = (tid & xor_mask) != 0;
            const auto sent = is_upper ? reg_u : reg_v;
            const auto received = SmallNTTShuffleXor(sent, xor_mask);
            if (is_upper)
                reg_u = received;
            else
                reg_v = received;

            current_root_index = m + (tid >> t_2);
            SmallGentlemanSandeUnit<N_POWER, Q_BITS, NativeAdd>(
                reg_u, reg_v, __ldg(&root_table[current_root_index]));
            t <<= 1;
            ++t_2;
            ++t_;
            m >>= 1;
        }

        // Reassemble the stride-32 butterfly pairs directly from registers.
        // This avoids the stride-16 write/read handoff through LDS.
        const auto peer_u = SmallNTTShuffleXor(reg_u, 16);
        const auto peer_v = SmallNTTShuffleXor(reg_v, 16);
        const bool upper_half = (tid & 16) != 0;
        auto boundary_u = upper_half ? peer_v : reg_u;
        auto boundary_v = upper_half ? reg_v : peer_u;

        in_shared_address = ((tid >> t_) << t_) + tid;
        current_root_index = m + (tid >> t_2);
        SmallGentlemanSandeUnit<N_POWER, Q_BITS, NativeAdd>(
            boundary_u, boundary_v,
            __ldg(&root_table[current_root_index]));
#if !defined(CUFHE_USE_HIP)
        // The boundary stores can reuse locations loaded by another warp lane.
        __syncwarp();
#endif
        sh[in_shared_address] = boundary_u;
        sh[in_shared_address + t] = boundary_v;
        t <<= 1;
        ++t_2;
        ++t_;
        m >>= 1;
        in_shared_address = ((tid >> t_) << t_) + tid;
    }
    else
#endif
    {
#pragma unroll 1
        for (int lp = 0; lp < 6; lp++) {
            current_root_index = m + (tid >> t_2);
#if defined(USE_CUDA_SHOUP_NTT)
            if constexpr (Q_BITS == 32) {
                SmallGentlemanSandeShoupUnit(
                    sh[in_shared_address], sh[in_shared_address + t],
                    __ldg(&root_table[current_root_index]),
                    __ldg(&root_table[N + current_root_index]));
            }
            else {
                SmallGentlemanSandeUnit<N_POWER, Q_BITS, NativeAdd>(
                    sh[in_shared_address], sh[in_shared_address + t],
                    __ldg(&root_table[current_root_index]));
            }
#else
            SmallGentlemanSandeUnit<N_POWER, Q_BITS, NativeAdd>(
                sh[in_shared_address], sh[in_shared_address + t],
                __ldg(&root_table[current_root_index]));
#endif

            t <<= 1;
            ++t_2;
            ++t_;
            m >>= 1;
            in_shared_address = ((tid >> t_) << t_) + tid;
#if !defined(CUFHE_USE_HIP)
            __syncwarp();
#endif
        }
    }
    __syncthreads();

#pragma unroll
    for (int lp = 0; lp < (N_POWER - 6) / 2; lp++) {
        if (tid < (1 << (N_POWER - 2))) {
            const int group = tid >> t_;
            const int offset = tid & (t - 1);
            const int address = (group << (t_ + 2)) + offset;

            const int root0_lo_index = m + (group << 1);
            const int root0_hi_index = root0_lo_index + 1;
            const int root1_index = (m >> 1) + group;
            SmallNTTValueFor<1U << N_POWER, Q_BITS> root0_lo =
                __ldg(&root_table[root0_lo_index]);
            SmallNTTValueFor<1U << N_POWER, Q_BITS> root0_hi =
                __ldg(&root_table[root0_hi_index]);
            SmallNTTValueFor<1U << N_POWER, Q_BITS> root1 =
                __ldg(&root_table[root1_index]);
            if constexpr (Q_BITS == 32) {
                root0_lo = d_const_inverse_root_31[root0_lo_index];
                root0_hi = d_const_inverse_root_31[root0_hi_index];
                root1 = d_const_inverse_root_31[root1_index];
            }
            else if constexpr (Q_BITS == 64) {
                root0_lo = d_const_inverse_root_64[root0_lo_index];
                root0_hi = d_const_inverse_root_64[root0_hi_index];
                root1 = d_const_inverse_root_64[root1_index];
            }

            SmallNTTValueFor<1U << N_POWER, Q_BITS> a = sh[address];
            SmallNTTValueFor<1U << N_POWER, Q_BITS> b = sh[address + t];
            SmallNTTValueFor<1U << N_POWER, Q_BITS> c = sh[address + 2 * t];
            SmallNTTValueFor<1U << N_POWER, Q_BITS> d = sh[address + 3 * t];
            if constexpr (Q_BITS == 32) {
#if defined(USE_CUDA_SHOUP_NTT)
                const uint32_t root0_lo_shoup =
                    d_const_inverse_root_31_shoup[root0_lo_index];
                const uint32_t root0_hi_shoup =
                    d_const_inverse_root_31_shoup[root0_hi_index];
                const uint32_t root1_shoup =
                    d_const_inverse_root_31_shoup[root1_index];
                if ((N_POWER - 6) % 2 == 0 && lp == (N_POWER - 6) / 2 - 1) {
                    // The final inverse root is pre-scaled by 1/N.  Apply
                    // normalization as part of the final two butterflies,
                    // saving one modular multiplication per pair.
                    SmallGentlemanSandeShoupUnit(a, b, root0_lo,
                                                 root0_lo_shoup);
                    SmallGentlemanSandeShoupUnit(c, d, root0_hi,
                                                 root0_hi_shoup);
                    SmallGentlemanSandeScaledShoupUnit(a, c, root1,
                                                       root1_shoup, n_inverse);
                    SmallGentlemanSandeScaledShoupUnit(b, d, root1,
                                                       root1_shoup, n_inverse);
                }
                else {
                    SmallGentlemanSandeRadix4ShoupUnit(
                        a, b, c, d, root0_lo, root0_lo_shoup, root0_hi,
                        root0_hi_shoup, root1, root1_shoup);
                }
#else
                if ((N_POWER - 6) % 2 == 0 && lp == (N_POWER - 6) / 2 - 1) {
                    // The final inverse root is pre-scaled by 1/N.  Apply
                    // normalization as part of the final two butterflies,
                    // saving one modular multiplication per pair.
                    SmallGentlemanSandeUnit<N_POWER, Q_BITS, NativeAdd>(a, b, root0_lo);
                    SmallGentlemanSandeUnit<N_POWER, Q_BITS, NativeAdd>(c, d, root0_hi);
                    SmallGentlemanSandeScaledUnit<N_POWER, Q_BITS, NativeAdd>(a, c, root1,
                                                            n_inverse);
                    SmallGentlemanSandeScaledUnit<N_POWER, Q_BITS, NativeAdd>(b, d, root1,
                                                            n_inverse);
                }
                else {
                    SmallGentlemanSandeRadix4Unit<N_POWER, Q_BITS, NativeAdd>(
                        a, b, c, d, root0_lo, root0_hi, root1);
                }
#endif
            }
            else {
                if ((N_POWER - 6) % 2 == 0 && lp == (N_POWER - 6) / 2 - 1) {
                    SmallGentlemanSandeUnit<N_POWER, Q_BITS, NativeAdd>(a, b, root0_lo);
                    SmallGentlemanSandeUnit<N_POWER, Q_BITS, NativeAdd>(c, d, root0_hi);
#if defined(USE_HIP_SCALED_INVERSE64) || (defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && !defined(CUFHE_USE_HIP))
                    SmallGentlemanSandeGoldilocksScaledUnit<N_POWER, NativeAdd>(a, c, root1);
                    SmallGentlemanSandeGoldilocksScaledUnit<N_POWER, NativeAdd>(b, d, root1);
#else
                    SmallGentlemanSandeScaledUnit<N_POWER, Q_BITS, NativeAdd>(a, c, root1,
                                                                  n_inverse);
                    SmallGentlemanSandeScaledUnit<N_POWER, Q_BITS, NativeAdd>(b, d, root1,
                                                                  n_inverse);
#endif
                }
                else {
                    SmallGentlemanSandeRadix4Unit<N_POWER, Q_BITS, NativeAdd>(
                        a, b, c, d, root0_lo, root0_hi, root1);
                }
            }
            sh[address] = a;
            sh[address + t] = b;
            sh[address + 2 * t] = c;
            sh[address + 3 * t] = d;
        }

        t <<= 2;
        t_2 += 2;
        t_ += 2;
        m >>= 2;
        in_shared_address = ((tid >> t_) << t_) + tid;
        __syncthreads();
    }

    if constexpr ((N_POWER - 6) % 2 != 0) {
        if constexpr (Q_BITS == 64) {
            // Entry 1 is pre-scaled by 1/N, so this final butterfly also
            // performs the inverse normalization.
#if defined(USE_HIP_SCALED_INVERSE64) || (defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && !defined(CUFHE_USE_HIP))
            SmallGentlemanSandeGoldilocksScaledUnit<N_POWER, NativeAdd>(
                sh[in_shared_address], sh[in_shared_address + t],
                d_const_inverse_root_64[1]);
#else
            SmallGentlemanSandeScaledUnit<N_POWER, Q_BITS, NativeAdd>(
                sh[in_shared_address], sh[in_shared_address + t],
                d_const_inverse_root_64[1], n_inverse);
#endif
        }
        else {
            current_root_index = m + (tid >> t_2);
            auto root = d_const_inverse_root_31[current_root_index];
            SmallGentlemanSandeScaledUnit<N_POWER, Q_BITS, NativeAdd>(
                sh[in_shared_address], sh[in_shared_address + t], root,
                n_inverse);
        }
        t <<= 1;
        t_2 += 1;
        t_ += 1;
        m >>= 1;
        in_shared_address = ((tid >> t_) << t_) + tid;
        __syncthreads();
    }

}

// Both polynomials use the same root at each stage. Load each twiddle and
// its quotient once, then apply it to both coefficient pairs in registers.
template <int N_POWER, bool Inverse, bool UniformRoot = false, bool Lazy = false>
__device__ __forceinline__ void SmallNTTPairButterfly31(
    uint32_t& u0, uint32_t& v0, uint32_t& u1, uint32_t& v1,
    const uint32_t* roots, int index)
{
    uint32_t root;
#if defined(USE_CUDA_SHOUP_NTT)
    uint32_t quotient;
#endif
    // Constant memory broadcasts the one root shared by all lanes. Keep
    // generic sizes on their supplied tables, as in the existing loader.
    if constexpr (UniformRoot && N_POWER == TFHEpp::lvl1param::nbit) {
        root = Inverse ? d_const_inverse_root_31[index]
                       : d_const_forward_root_31[index];
#if defined(USE_CUDA_SHOUP_NTT)
        quotient = Inverse ? d_const_inverse_root_31_shoup[index]
                           : d_const_forward_root_31_shoup[index];
#endif
    } else {
#if (defined(USE_CUDA_PACKED_PAIRED_ROOTS) || defined(USE_HIP_PACKED_PAIRED_ROOTS)) && defined(USE_CUDA_SHOUP_NTT)
        const uint2 pair = __ldg(
            reinterpret_cast<const uint2*>(roots + (2U << N_POWER)) + index);
        root = pair.x;
#else
        root = __ldg(&roots[index]);
#endif
#if defined(USE_CUDA_SHOUP_NTT)
#if (defined(USE_CUDA_PACKED_PAIRED_ROOTS) || defined(USE_HIP_PACKED_PAIRED_ROOTS))
        quotient = pair.y;
#else
        quotient = __ldg(&roots[(1U << N_POWER) + index]);
#endif
#endif
    }
#if defined(USE_CUDA_SHOUP_NTT)
    if constexpr (Inverse) {
        SmallGentlemanSandeShoupUnit(u0, v0, root, quotient);
        SmallGentlemanSandeShoupUnit(u1, v1, root, quotient);
    }
    else if constexpr (Lazy) {
        SmallCooleyTukeyLazyShoupUnit(u0, v0, root, quotient);
        SmallCooleyTukeyLazyShoupUnit(u1, v1, root, quotient);
    }
    else {
        SmallCooleyTukeyShoupUnit(u0, v0, root, quotient);
        SmallCooleyTukeyShoupUnit(u1, v1, root, quotient);
    }
#else
    if constexpr (Inverse) {
        SmallGentlemanSandeUnit<N_POWER, 32>(u0, v0, root);
        SmallGentlemanSandeUnit<N_POWER, 32>(u1, v1, root);
    }
    else {
        SmallCooleyTukeyUnit<N_POWER, 32>(u0, v0, root);
        SmallCooleyTukeyUnit<N_POWER, 32>(u1, v1, root);
    }
#endif
}

template <int N_POWER, bool CanonicalOutput = true>
__device__ __forceinline__ void SmallForwardNTTWarpPair31(
    uint32_t* sh0, uint32_t* sh1, const uint32_t* roots, int tid)
{
    const int address = ((tid >> 5) << 5) + tid;
    uint32_t u0 = sh0[address], v0 = sh0[address + 32];
    uint32_t u1 = sh1[address], v1 = sh1[address + 32];
    int shift = 5;
    int m = 1 << (N_POWER - 6);
    SmallNTTPairButterfly31<N_POWER, false, true, true>(u0, v0, u1, v1, roots,
                                            m + (tid >> shift));
    const bool upper = (tid & 16) != 0;
    const auto peer_u0 = SmallNTTShuffleXor(u0, 16);
    const auto peer_v0 = SmallNTTShuffleXor(v0, 16);
    const auto peer_u1 = SmallNTTShuffleXor(u1, 16);
    const auto peer_v1 = SmallNTTShuffleXor(v1, 16);
    u0 = upper ? peer_v0 : u0;
    v0 = upper ? v0 : peer_u0;
    u1 = upper ? peer_v1 : u1;
    v1 = upper ? v1 : peer_u1;
    --shift; m <<= 1;
    SmallNTTPairButterfly31<N_POWER, false, false, true>(u0, v0, u1, v1, roots,
                                            m + (tid >> shift));
#pragma unroll
    for (int mask = 8; mask >= 1; mask >>= 1) {
        const bool hi = (tid & mask) != 0;
        const auto peer0 = SmallNTTShuffleXor(hi ? u0 : v0, mask);
        const auto peer1 = SmallNTTShuffleXor(hi ? u1 : v1, mask);
        if (hi) { u0 = peer0; u1 = peer1; }
        else { v0 = peer0; v1 = peer1; }
        --shift; m <<= 1;
        SmallNTTPairButterfly31<N_POWER, false, false, true>(u0, v0, u1, v1, roots,
                                                m + (tid >> shift));
    }
#if defined(USE_CUDA_SHOUP_NTT)
    if constexpr (CanonicalOutput) {
        constexpr uint32_t p = small_ntt31::P;
        u0 = u0 >= p ? u0 - p : u0;
        v0 = v0 >= p ? v0 - p : v0;
        u1 = u1 >= p ? u1 - p : u1;
        v1 = v1 >= p ? v1 - p : v1;
    }
#endif
#if !defined(CUFHE_USE_HIP)
    __syncwarp();
#endif
    sh0[2 * tid] = u0; sh0[2 * tid + 1] = v0;
    sh1[2 * tid] = u1; sh1[2 * tid + 1] = v1;
}

template <int N_POWER>
__device__ __forceinline__ void SmallInverseNTTWarpPair31(
    uint32_t* sh0, uint32_t* sh1, const uint32_t* roots, int tid)
{
    uint32_t u0 = sh0[2 * tid], v0 = sh0[2 * tid + 1];
    uint32_t u1 = sh1[2 * tid], v1 = sh1[2 * tid + 1];
    int shift = 0;
    int m = 1 << (N_POWER - 1);
    SmallNTTPairButterfly31<N_POWER, true>(u0, v0, u1, v1, roots,
                                           m + (tid >> shift));
#pragma unroll
    for (int mask = 1; mask <= 8; mask <<= 1) {
        const bool hi = (tid & mask) != 0;
        const auto peer0 = SmallNTTShuffleXor(hi ? u0 : v0, mask);
        const auto peer1 = SmallNTTShuffleXor(hi ? u1 : v1, mask);
        if (hi) { u0 = peer0; u1 = peer1; }
        else { v0 = peer0; v1 = peer1; }
        ++shift; m >>= 1;
        SmallNTTPairButterfly31<N_POWER, true>(u0, v0, u1, v1, roots,
                                               m + (tid >> shift));
    }
    const bool upper = (tid & 16) != 0;
    const auto peer_u0 = SmallNTTShuffleXor(u0, 16);
    const auto peer_v0 = SmallNTTShuffleXor(v0, 16);
    const auto peer_u1 = SmallNTTShuffleXor(u1, 16);
    const auto peer_v1 = SmallNTTShuffleXor(v1, 16);
    u0 = upper ? peer_v0 : u0;
    v0 = upper ? v0 : peer_u0;
    u1 = upper ? peer_v1 : u1;
    v1 = upper ? v1 : peer_u1;
    ++shift; m >>= 1;
    SmallNTTPairButterfly31<N_POWER, true, true>(u0, v0, u1, v1, roots,
                                           m + (tid >> shift));
#if !defined(CUFHE_USE_HIP)
    __syncwarp();
#endif
    const int address = ((tid >> 5) << 5) + tid;
    sh0[address] = u0; sh0[address + 32] = v0;
    sh1[address] = u1; sh1[address + 32] = v1;
}

template <int N_POWER, bool CanonicalOutput = true>
__device__ __forceinline__ void SmallForwardNTTWarpPair31ToRegs(
    const uint32_t* sh0, const uint32_t* sh1, const uint32_t* roots, int tid,
    uint32_t& u0, uint32_t& v0, uint32_t& u1, uint32_t& v1)
{
    const int address = ((tid >> 5) << 5) + tid;
    u0 = sh0[address]; v0 = sh0[address + 32];
    u1 = sh1[address]; v1 = sh1[address + 32];
    int shift = 5;
    int m = 1 << (N_POWER - 6);
    SmallNTTPairButterfly31<N_POWER, false, true, true>(u0, v0, u1, v1, roots,
                                                        m + (tid >> shift));
    const bool upper = (tid & 16) != 0;
    const auto peer_u0 = SmallNTTShuffleXor(u0, 16);
    const auto peer_v0 = SmallNTTShuffleXor(v0, 16);
    const auto peer_u1 = SmallNTTShuffleXor(u1, 16);
    const auto peer_v1 = SmallNTTShuffleXor(v1, 16);
    u0 = upper ? peer_v0 : u0;
    v0 = upper ? v0 : peer_u0;
    u1 = upper ? peer_v1 : u1;
    v1 = upper ? v1 : peer_u1;
    --shift; m <<= 1;
    SmallNTTPairButterfly31<N_POWER, false, false, true>(u0, v0, u1, v1, roots,
                                                         m + (tid >> shift));
#pragma unroll
    for (int mask = 8; mask >= 1; mask >>= 1) {
        const bool hi = (tid & mask) != 0;
        const auto peer0 = SmallNTTShuffleXor(hi ? u0 : v0, mask);
        const auto peer1 = SmallNTTShuffleXor(hi ? u1 : v1, mask);
        if (hi) { u0 = peer0; u1 = peer1; }
        else { v0 = peer0; v1 = peer1; }
        --shift; m <<= 1;
        SmallNTTPairButterfly31<N_POWER, false, false, true>(u0, v0, u1, v1, roots,
                                                             m + (tid >> shift));
    }
#if defined(USE_CUDA_SHOUP_NTT)
    if constexpr (CanonicalOutput) {
        constexpr uint32_t p = small_ntt31::P;
        u0 = u0 >= p ? u0 - p : u0;
        v0 = v0 >= p ? v0 - p : v0;
        u1 = u1 >= p ? u1 - p : u1;
        v1 = v1 >= p ? v1 - p : v1;
    }
#endif
}

__device__ __forceinline__ uint32_t SmallNTTLoadU32CG(const uint32_t* ptr)
{
#if defined(__CUDA_ARCH__) && !defined(CUFHE_USE_HIP)
    uint32_t v;
    asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v) : "l"(ptr));
    return v;
#else
    return *reinterpret_cast<const volatile uint32_t*>(ptr);
#endif
}

__device__ __forceinline__ void SmallNTTStoreU32CG(uint32_t* ptr, uint32_t v)
{
#if defined(__CUDA_ARCH__) && !defined(CUFHE_USE_HIP)
    asm volatile("st.global.cg.u32 [%0], %1;" :: "l"(ptr), "r"(v));
#else
    *reinterpret_cast<volatile uint32_t*>(ptr) = v;
#endif
}

template <class targetP, bool CanonicalOutput = true, bool GlobalCG = false>
__device__ __forceinline__ void SmallForwardNTTPairFusedDecompToRegs31(
    uint32_t* sh0, uint32_t* sh1, const typename targetP::T* trlwe,
    uint32_t pair, typename targetP::T decomp_offset,
    const uint32_t* root_table, int tid,
    uint32_t& u0, uint32_t& v0, uint32_t& u1, uint32_t& v1)
{
    constexpr int N_POWER = targetP::nbit;
    constexpr uint32_t N = 1U << N_POWER;
    constexpr int QUARTER = 1 << (N_POWER - 2);
    static_assert(sizeof(typename targetP::T) == 4 && (N_POWER - 6) % 2 == 0);

    uint32_t* const my_sh = tid < QUARTER ? sh0 : sh1;
    const int ptid = tid & (QUARTER - 1);
    const uint32_t row = 2 * pair + (tid < QUARTER ? 0u : 1u);
    const uint32_t component = row / targetP::l;
    const uint32_t digit = row % targetP::l;
    const uint32_t shift_bits = 32 - (digit + 1) * targetP::Bgbit;
    constexpr uint32_t mask = targetP::Bg - 1;
    constexpr int32_t half_bg = targetP::Bg / 2;

    int t_ = N_POWER - 1;
    int m = 1;
    int t = 1 << t_;

    {
        const int radix_t = t >> 1;
        const typename targetP::T* const poly = trlwe + component * N;
        auto load_decomp = [&](int idx) -> uint32_t {
            const typename targetP::T raw =
                GlobalCG ? SmallNTTLoadU32CG(poly + idx) : poly[idx];
            const typename targetP::T value = raw + decomp_offset;
            const int32_t d = static_cast<int32_t>((value >> shift_bits) & mask) - half_bg;
            return signed_int_to_ntt_mod<N, 32>(d);
        };
        uint32_t a = load_decomp(ptid);
        uint32_t b = load_decomp(ptid + radix_t);
        uint32_t c = load_decomp(ptid + t);
        uint32_t d = load_decomp(ptid + t + radix_t);
#if defined(USE_CUDA_SHOUP_NTT)
        SmallCooleyTukeyRadix4ShoupUnit(
            a, b, c, d,
            d_const_forward_root_31[1], d_const_forward_root_31_shoup[1],
            d_const_forward_root_31[2], d_const_forward_root_31_shoup[2],
            d_const_forward_root_31[3], d_const_forward_root_31_shoup[3]);
#else
        SmallCooleyTukeyRadix4Unit<N_POWER, 32>(
            a, b, c, d,
            d_const_forward_root_31[1], d_const_forward_root_31[2],
            d_const_forward_root_31[3]);
#endif
        my_sh[ptid] = a;
        my_sh[ptid + radix_t] = b;
        my_sh[ptid + t] = c;
        my_sh[ptid + t + radix_t] = d;
        t >>= 2;
        t_ -= 2;
        m <<= 2;
        __syncthreads();
    }

#pragma unroll
    for (int lp = 1; lp < (N_POWER - 6) / 2; ++lp) {
        const int radix_t = t >> 1;
        const int group = ptid >> (t_ - 1);
        const int offset = ptid & (radix_t - 1);
        const int address = (group << (t_ + 1)) + offset;

        const int root0_index = m + group;
        const int root1_lo_index = (m << 1) + (group << 1);
        const int root1_hi_index = root1_lo_index + 1;
        uint32_t a = my_sh[address];
        uint32_t b = my_sh[address + radix_t];
        uint32_t c = my_sh[address + t];
        uint32_t d = my_sh[address + t + radix_t];
#if defined(USE_CUDA_SHOUP_NTT)
        SmallCooleyTukeyRadix4ShoupUnit(
            a, b, c, d,
            d_const_forward_root_31[root0_index], d_const_forward_root_31_shoup[root0_index],
            d_const_forward_root_31[root1_lo_index], d_const_forward_root_31_shoup[root1_lo_index],
            d_const_forward_root_31[root1_hi_index], d_const_forward_root_31_shoup[root1_hi_index]);
#else
        SmallCooleyTukeyRadix4Unit<N_POWER, 32>(
            a, b, c, d,
            d_const_forward_root_31[root0_index],
            d_const_forward_root_31[root1_lo_index],
            d_const_forward_root_31[root1_hi_index]);
#endif
        my_sh[address] = a;
        my_sh[address + radix_t] = b;
        my_sh[address + t] = c;
        my_sh[address + t + radix_t] = d;

        t >>= 2;
        t_ -= 2;
        m <<= 2;
        __syncthreads();
    }

    SmallForwardNTTWarpPair31ToRegs<N_POWER, CanonicalOutput>(
        sh0, sh1, root_table, tid, u0, v0, u1, v1);
}

template <int N_POWER, bool AddToTorus = true>
__device__ __forceinline__ void SmallInverseNTTPairFromRegs31(
    uint32_t* sh0, uint32_t* sh1,
    uint32_t u0, uint32_t v0, uint32_t u1, uint32_t v1,
    const uint32_t* root_table, uint32_t n_inverse, int tid,
    uint32_t* torus = nullptr)
{
    constexpr uint32_t N = 1U << N_POWER;
    constexpr int QUARTER = 1 << (N_POWER - 2);
    static_assert((N_POWER - 6) % 2 == 0 && N_POWER > 6);

    int shift = 0;
    int m = 1 << (N_POWER - 1);
    SmallNTTPairButterfly31<N_POWER, true>(u0, v0, u1, v1, root_table,
                                           m + (tid >> shift));
#pragma unroll
    for (int mask = 1; mask <= 8; mask <<= 1) {
        const bool hi = (tid & mask) != 0;
        const auto peer0 = SmallNTTShuffleXor(hi ? u0 : v0, mask);
        const auto peer1 = SmallNTTShuffleXor(hi ? u1 : v1, mask);
        if (hi) { u0 = peer0; u1 = peer1; }
        else { v0 = peer0; v1 = peer1; }
        ++shift; m >>= 1;
        SmallNTTPairButterfly31<N_POWER, true>(u0, v0, u1, v1, root_table,
                                               m + (tid >> shift));
    }
    const bool upper = (tid & 16) != 0;
    const auto peer_u0 = SmallNTTShuffleXor(u0, 16);
    const auto peer_v0 = SmallNTTShuffleXor(v0, 16);
    const auto peer_u1 = SmallNTTShuffleXor(u1, 16);
    const auto peer_v1 = SmallNTTShuffleXor(v1, 16);
    u0 = upper ? peer_v0 : u0;
    v0 = upper ? v0 : peer_u0;
    u1 = upper ? peer_v1 : u1;
    v1 = upper ? v1 : peer_u1;
    ++shift; m >>= 1;
    SmallNTTPairButterfly31<N_POWER, true, true>(u0, v0, u1, v1, root_table,
                                                 m + (tid >> shift));
    // Ensure all threads have finished reading sh0/sh1 from the last forward pass.
    __syncthreads();
    const int boundary = ((tid >> 5) << 5) + tid;
    sh0[boundary] = u0; sh0[boundary + 32] = v0;
    sh1[boundary] = u1; sh1[boundary + 32] = v1;
    __syncthreads();

    uint32_t* const my_sh = tid < QUARTER ? sh0 : sh1;
    const int ptid = tid & (QUARTER - 1);
    int t = 64;
    int t_ = 6;
    m >>= 1;
#pragma unroll
    for (int lp = 0; lp < (N_POWER - 6) / 2; ++lp) {
        const int group = ptid >> t_;
        const int offset = ptid & (t - 1);
        const int address = (group << (t_ + 2)) + offset;
        const int root0_lo_index = m + (group << 1);
        const int root0_hi_index = root0_lo_index + 1;
        const int root1_index = (m >> 1) + group;
        const uint32_t root0_lo = d_const_inverse_root_31[root0_lo_index];
        const uint32_t root0_hi = d_const_inverse_root_31[root0_hi_index];
        const uint32_t root1 = d_const_inverse_root_31[root1_index];
        uint32_t a = my_sh[address];
        uint32_t b = my_sh[address + t];
        uint32_t c = my_sh[address + 2 * t];
        uint32_t d = my_sh[address + 3 * t];
#if defined(USE_CUDA_SHOUP_NTT)
        const uint32_t root0_lo_shoup = d_const_inverse_root_31_shoup[root0_lo_index];
        const uint32_t root0_hi_shoup = d_const_inverse_root_31_shoup[root0_hi_index];
        const uint32_t root1_shoup = d_const_inverse_root_31_shoup[root1_index];
        if (lp == (N_POWER - 6) / 2 - 1) {
            SmallGentlemanSandeShoupUnit(a, b, root0_lo, root0_lo_shoup);
            SmallGentlemanSandeShoupUnit(c, d, root0_hi, root0_hi_shoup);
            SmallGentlemanSandeScaledShoupUnit(a, c, root1, root1_shoup, n_inverse);
            SmallGentlemanSandeScaledShoupUnit(b, d, root1, root1_shoup, n_inverse);
        } else {
            SmallGentlemanSandeRadix4ShoupUnit(
                a, b, c, d, root0_lo, root0_lo_shoup, root0_hi, root0_hi_shoup,
                root1, root1_shoup);
        }
#else
        if (lp == (N_POWER - 6) / 2 - 1) {
            SmallGentlemanSandeUnit<N_POWER, 32>(a, b, root0_lo);
            SmallGentlemanSandeUnit<N_POWER, 32>(c, d, root0_hi);
            SmallGentlemanSandeScaledUnit<N_POWER, 32>(a, c, root1, n_inverse);
            SmallGentlemanSandeScaledUnit<N_POWER, 32>(b, d, root1, n_inverse);
        } else {
            SmallGentlemanSandeRadix4Unit<N_POWER, 32>(a, b, c, d, root0_lo, root0_hi, root1);
        }
#endif
        if constexpr (AddToTorus) {
            if (lp == (N_POWER - 6) / 2 - 1) {
                uint32_t* const output = tid < QUARTER ? torus : torus + N;
                output[address] += ntt_mod_to_torus32<N, 32>(a);
                output[address + t] += ntt_mod_to_torus32<N, 32>(b);
                output[address + 2 * t] += ntt_mod_to_torus32<N, 32>(c);
                output[address + 3 * t] += ntt_mod_to_torus32<N, 32>(d);
            } else {
                my_sh[address] = a;
                my_sh[address + t] = b;
                my_sh[address + 2 * t] = c;
                my_sh[address + 3 * t] = d;
            }
        } else {
            my_sh[address] = a;
            my_sh[address + t] = b;
            my_sh[address + 2 * t] = c;
            my_sh[address + 3 * t] = d;
        }
        t <<= 2;
        t_ += 2;
        m >>= 2;
        __syncthreads();
    }
}

template <int N_POWER, bool UniformRoot = false>
__device__ __forceinline__ void SmallNTTInverseButterfly31(
    uint32_t& u, uint32_t& v, const uint32_t* roots, int index)
{
    uint32_t root;
#if defined(USE_CUDA_SHOUP_NTT)
    uint32_t quotient;
#endif
    if constexpr (UniformRoot && N_POWER == TFHEpp::lvl1param::nbit) {
        root = d_const_inverse_root_31[index];
#if defined(USE_CUDA_SHOUP_NTT)
        quotient = d_const_inverse_root_31_shoup[index];
#endif
    } else {
#if (defined(USE_CUDA_PACKED_PAIRED_ROOTS) || defined(USE_HIP_PACKED_PAIRED_ROOTS)) && defined(USE_CUDA_SHOUP_NTT)
        const uint2 pair = __ldg(
            reinterpret_cast<const uint2*>(roots + (2U << N_POWER)) + index);
        root = pair.x;
        quotient = pair.y;
#else
        root = __ldg(&roots[index]);
#if defined(USE_CUDA_SHOUP_NTT)
        quotient = __ldg(&roots[(1U << N_POWER) + index]);
#endif
#endif
    }
#if defined(USE_CUDA_SHOUP_NTT)
    SmallGentlemanSandeShoupUnit(u, v, root, quotient);
#else
    SmallGentlemanSandeUnit<N_POWER, 32>(u, v, root);
#endif
}

template <int N_POWER, bool AddToTorus = true, bool GlobalCG = false>
__device__ __forceinline__ void SmallInverseNTT31FromRegs(
    uint32_t* sh, uint32_t u, uint32_t v,
    const uint32_t* root_table, uint32_t n_inverse, int tid,
    uint32_t* torus = nullptr)
{
    constexpr uint32_t N = 1U << N_POWER;
    constexpr int QUARTER = 1 << (N_POWER - 2);
    static_assert((N_POWER - 6) % 2 == 0 && N_POWER > 6);

    int shift = 0;
    int m = 1 << (N_POWER - 1);
    SmallNTTInverseButterfly31<N_POWER>(u, v, root_table, m + (tid >> shift));
#pragma unroll
    for (int mask = 1; mask <= 8; mask <<= 1) {
        const bool hi = (tid & mask) != 0;
        const uint32_t peer = SmallNTTShuffleXor(hi ? u : v, mask);
        if (hi) u = peer;
        else v = peer;
        ++shift; m >>= 1;
        SmallNTTInverseButterfly31<N_POWER>(u, v, root_table, m + (tid >> shift));
    }
    const bool upper = (tid & 16) != 0;
    const uint32_t peer_u = SmallNTTShuffleXor(u, 16);
    const uint32_t peer_v = SmallNTTShuffleXor(v, 16);
    u = upper ? peer_v : u;
    v = upper ? v : peer_u;
    ++shift; m >>= 1;
    SmallNTTInverseButterfly31<N_POWER, true>(u, v, root_table, m + (tid >> shift));
    __syncthreads();
    const int boundary = ((tid >> 5) << 5) + tid;
    sh[boundary] = u;
    sh[boundary + 32] = v;
    __syncthreads();

    int t = 64;
    int t_ = 6;
    m >>= 1;
#pragma unroll
    for (int lp = 0; lp < (N_POWER - 6) / 2; ++lp) {
        if (tid < QUARTER) {
            const int group = tid >> t_;
            const int offset = tid & (t - 1);
            const int address = (group << (t_ + 2)) + offset;
            const int root0_lo_index = m + (group << 1);
            const int root0_hi_index = root0_lo_index + 1;
            const int root1_index = (m >> 1) + group;
            const uint32_t root0_lo = d_const_inverse_root_31[root0_lo_index];
            const uint32_t root0_hi = d_const_inverse_root_31[root0_hi_index];
            const uint32_t root1 = d_const_inverse_root_31[root1_index];
            uint32_t a = sh[address];
            uint32_t b = sh[address + t];
            uint32_t c = sh[address + 2 * t];
            uint32_t d = sh[address + 3 * t];
#if defined(USE_CUDA_SHOUP_NTT)
            const uint32_t root0_lo_shoup = d_const_inverse_root_31_shoup[root0_lo_index];
            const uint32_t root0_hi_shoup = d_const_inverse_root_31_shoup[root0_hi_index];
            const uint32_t root1_shoup = d_const_inverse_root_31_shoup[root1_index];
            if (lp == (N_POWER - 6) / 2 - 1) {
                SmallGentlemanSandeShoupUnit(a, b, root0_lo, root0_lo_shoup);
                SmallGentlemanSandeShoupUnit(c, d, root0_hi, root0_hi_shoup);
                SmallGentlemanSandeScaledShoupUnit(a, c, root1, root1_shoup, n_inverse);
                SmallGentlemanSandeScaledShoupUnit(b, d, root1, root1_shoup, n_inverse);
            } else {
                SmallGentlemanSandeRadix4ShoupUnit(
                    a, b, c, d, root0_lo, root0_lo_shoup, root0_hi, root0_hi_shoup,
                    root1, root1_shoup);
            }
#else
            if (lp == (N_POWER - 6) / 2 - 1) {
                SmallGentlemanSandeUnit<N_POWER, 32>(a, b, root0_lo);
                SmallGentlemanSandeUnit<N_POWER, 32>(c, d, root0_hi);
                SmallGentlemanSandeScaledUnit<N_POWER, 32>(a, c, root1, n_inverse);
                SmallGentlemanSandeScaledUnit<N_POWER, 32>(b, d, root1, n_inverse);
            } else {
                SmallGentlemanSandeRadix4Unit<N_POWER, 32>(a, b, c, d, root0_lo, root0_hi, root1);
            }
#endif
            if constexpr (AddToTorus) {
                if (lp == (N_POWER - 6) / 2 - 1) {
                    auto add_to = [&](int idx, uint32_t field_val) {
                        const uint32_t delta = ntt_mod_to_torus32<N, 32>(field_val);
                        if constexpr (GlobalCG) {
                            SmallNTTStoreU32CG(torus + idx, SmallNTTLoadU32CG(torus + idx) + delta);
                        } else {
                            torus[idx] += delta;
                        }
                    };
                    add_to(address, a);
                    add_to(address + t, b);
                    add_to(address + 2 * t, c);
                    add_to(address + 3 * t, d);
                } else {
                    sh[address] = a;
                    sh[address + t] = b;
                    sh[address + 2 * t] = c;
                    sh[address + 3 * t] = d;
                }
            } else {
                sh[address] = a;
                sh[address + t] = b;
                sh[address + 2 * t] = c;
                sh[address + 3 * t] = d;
            }
        }
        t <<= 2;
        t_ += 2;
        m >>= 2;
        __syncthreads();
    }
}

// Transform two independent polynomials with one barrier schedule.  The
// radix-4 stages only occupy N/4 of the block's N/2 threads; pairing gives
// each 256-thread half its own buffer there, and the warp-local tail stages
// process both buffers per thread.  Restricted to the 31-bit lvl1 layout
// (even stage count, no Goldilocks special cases). CanonicalOutput=false
// permits [0, 2p) results for consumers that reduce them exactly before any
// arithmetic requiring canonical inputs.
template <int N_POWER, uint32_t Q_BITS = 32, bool CanonicalOutput = true>
__device__ __forceinline__ void SmallForwardNTTPair(
    SmallNTTValueFor<1U << N_POWER, Q_BITS>* sh0,
    SmallNTTValueFor<1U << N_POWER, Q_BITS>* sh1,
    const SmallNTTValueFor<1U << N_POWER, Q_BITS>* root_table, int tid)
{
    constexpr uint32_t N = 1U << N_POWER;
    static_assert(Q_BITS == 32 && (N_POWER - 6) % 2 == 0,
                  "Paired NTT supports the lvl1 layout only");

    int t_2 = N_POWER - 1;
    int t_ = N_POWER - 1;
    int m = 1;
    int t = 1 << t_;

    constexpr int QUARTER = 1 << (N_POWER - 2);
    SmallNTTValueFor<N, Q_BITS>* const my_sh = tid < QUARTER ? sh0 : sh1;
    const int ptid = tid & (QUARTER - 1);

#pragma unroll
    for (int lp = 0; lp < (N_POWER - 6) / 2; lp++) {
        {
            const int radix_t = t >> 1;
            const int group = ptid >> (t_ - 1);
            const int offset = ptid & (radix_t - 1);
            const int address = (group << (t_ + 1)) + offset;

            const int root0_index = m + group;
            const int root1_lo_index = (m << 1) + (group << 1);
            const int root1_hi_index = root1_lo_index + 1;
            const auto root0 = d_const_forward_root_31[root0_index];
            const auto root1_lo = d_const_forward_root_31[root1_lo_index];
            const auto root1_hi = d_const_forward_root_31[root1_hi_index];

            SmallNTTValueFor<N, Q_BITS> a = my_sh[address];
            SmallNTTValueFor<N, Q_BITS> b = my_sh[address + radix_t];
            SmallNTTValueFor<N, Q_BITS> c = my_sh[address + t];
            SmallNTTValueFor<N, Q_BITS> d = my_sh[address + t + radix_t];
#if defined(USE_CUDA_SHOUP_NTT)
            SmallCooleyTukeyRadix4ShoupUnit(
                a, b, c, d, root0, d_const_forward_root_31_shoup[root0_index],
                root1_lo, d_const_forward_root_31_shoup[root1_lo_index],
                root1_hi, d_const_forward_root_31_shoup[root1_hi_index]);
#else
            SmallCooleyTukeyRadix4Unit<N_POWER, Q_BITS>(a, b, c, d, root0, root1_lo,
                                                root1_hi);
#endif
            my_sh[address] = a;
            my_sh[address + radix_t] = b;
            my_sh[address + t] = c;
            my_sh[address + t + radix_t] = d;
        }

        t >>= 2;
        t_2 -= 2;
        t_ -= 2;
        m <<= 2;
        __syncthreads();
    }

#if defined(USE_HIP_PAIRED_NTT) || (defined(USE_CUDA_PAIRED_NTT_WARP) && defined(__CUDA_ARCH__) && \
    __CUDA_ARCH__ >= 800)
    SmallForwardNTTWarpPair31<N_POWER, CanonicalOutput>(sh0, sh1, root_table, tid);
#else
    int in_shared_address = ((tid >> t_) << t_) + tid;
#pragma unroll 1
    for (int lp = 0; lp < 6; lp++) {
        const int current_root_index = m + (tid >> t_2);
        const auto root = __ldg(&root_table[current_root_index]);
#if defined(USE_CUDA_SHOUP_NTT)
        const auto root_shoup = __ldg(&root_table[N + current_root_index]);
        SmallCooleyTukeyShoupUnit(sh0[in_shared_address],
                                  sh0[in_shared_address + t], root, root_shoup);
        SmallCooleyTukeyShoupUnit(sh1[in_shared_address],
                                  sh1[in_shared_address + t], root, root_shoup);
#else
        SmallCooleyTukeyUnit<N_POWER, Q_BITS>(sh0[in_shared_address],
                                      sh0[in_shared_address + t], root);
        SmallCooleyTukeyUnit<N_POWER, Q_BITS>(sh1[in_shared_address],
                                      sh1[in_shared_address + t], root);
#endif

        t >>= 1;
        --t_2;
        --t_;
        m <<= 1;
        in_shared_address = ((tid >> t_) << t_) + tid;
#if !defined(CUFHE_USE_HIP)
        __syncwarp();
#endif
    }
#endif
    __syncthreads();
}

template <int N_POWER, uint32_t Q_BITS = 32, bool AddToTorus = false>
__device__ __forceinline__ void SmallInverseNTTPair(
    SmallNTTValueFor<1U << N_POWER, Q_BITS>* sh0,
    SmallNTTValueFor<1U << N_POWER, Q_BITS>* sh1,
    const SmallNTTValueFor<1U << N_POWER, Q_BITS>* root_table,
    SmallNTTValueFor<1U << N_POWER, Q_BITS> n_inverse, int tid, uint32_t* torus = nullptr)
{
    constexpr uint32_t N = 1U << N_POWER;
    static_assert(!AddToTorus || (Q_BITS == 32 && N_POWER > 6));
    static_assert(Q_BITS == 32 && (N_POWER - 6) % 2 == 0,
                  "Paired NTT supports the lvl1 layout only");

    int t_2 = 0;
    int t_ = 0;
    int m = 1 << (N_POWER - 1);
    int t = 1;

#if defined(USE_HIP_PAIRED_NTT) || (defined(USE_CUDA_PAIRED_NTT_WARP) && defined(__CUDA_ARCH__) && \
    __CUDA_ARCH__ >= 800)
    SmallInverseNTTWarpPair31<N_POWER>(sh0, sh1, root_table, tid);
    t <<= 6; t_2 += 6; t_ += 6; m >>= 6;
#else
    int in_shared_address = ((tid >> t_) << t_) + tid;
#pragma unroll 1
    for (int lp = 0; lp < 6; lp++) {
        const int current_root_index = m + (tid >> t_2);
        const auto root = __ldg(&root_table[current_root_index]);
#if defined(USE_CUDA_SHOUP_NTT)
        const auto root_shoup = __ldg(&root_table[N + current_root_index]);
        SmallGentlemanSandeShoupUnit(sh0[in_shared_address],
                                     sh0[in_shared_address + t], root,
                                     root_shoup);
        SmallGentlemanSandeShoupUnit(sh1[in_shared_address],
                                     sh1[in_shared_address + t], root,
                                     root_shoup);
#else
        SmallGentlemanSandeUnit<N_POWER, Q_BITS>(sh0[in_shared_address],
                                         sh0[in_shared_address + t], root);
        SmallGentlemanSandeUnit<N_POWER, Q_BITS>(sh1[in_shared_address],
                                         sh1[in_shared_address + t], root);
#endif

        t <<= 1;
        ++t_2;
        ++t_;
        m >>= 1;
        in_shared_address = ((tid >> t_) << t_) + tid;
#if !defined(CUFHE_USE_HIP)
        __syncwarp();
#endif
    }
#endif
    __syncthreads();

    constexpr int QUARTER = 1 << (N_POWER - 2);
    SmallNTTValueFor<N, Q_BITS>* const my_sh = tid < QUARTER ? sh0 : sh1;
    const int ptid = tid & (QUARTER - 1);

#pragma unroll
    for (int lp = 0; lp < (N_POWER - 6) / 2; lp++) {
        {
            const int group = ptid >> t_;
            const int offset = ptid & (t - 1);
            const int address = (group << (t_ + 2)) + offset;

            const int root0_lo_index = m + (group << 1);
            const int root0_hi_index = root0_lo_index + 1;
            const int root1_index = (m >> 1) + group;
            const auto root0_lo = d_const_inverse_root_31[root0_lo_index];
            const auto root0_hi = d_const_inverse_root_31[root0_hi_index];
            const auto root1 = d_const_inverse_root_31[root1_index];

            SmallNTTValueFor<N, Q_BITS> a = my_sh[address];
            SmallNTTValueFor<N, Q_BITS> b = my_sh[address + t];
            SmallNTTValueFor<N, Q_BITS> c = my_sh[address + 2 * t];
            SmallNTTValueFor<N, Q_BITS> d = my_sh[address + 3 * t];
#if defined(USE_CUDA_SHOUP_NTT)
            const uint32_t root0_lo_shoup =
                d_const_inverse_root_31_shoup[root0_lo_index];
            const uint32_t root0_hi_shoup =
                d_const_inverse_root_31_shoup[root0_hi_index];
            const uint32_t root1_shoup =
                d_const_inverse_root_31_shoup[root1_index];
            if (lp == (N_POWER - 6) / 2 - 1) {
                // The final inverse root is pre-scaled by 1/N; fold the
                // normalization into the last two butterflies.
                SmallGentlemanSandeShoupUnit(a, b, root0_lo, root0_lo_shoup);
                SmallGentlemanSandeShoupUnit(c, d, root0_hi, root0_hi_shoup);
                SmallGentlemanSandeScaledShoupUnit(a, c, root1, root1_shoup,
                                                   n_inverse);
                SmallGentlemanSandeScaledShoupUnit(b, d, root1, root1_shoup,
                                                   n_inverse);
            }
            else {
                SmallGentlemanSandeRadix4ShoupUnit(a, b, c, d, root0_lo,
                                                   root0_lo_shoup, root0_hi,
                                                   root0_hi_shoup, root1,
                                                   root1_shoup);
            }
#else
            if (lp == (N_POWER - 6) / 2 - 1) {
                // The final inverse root is pre-scaled by 1/N; fold the
                // normalization into the last two butterflies.
                SmallGentlemanSandeUnit<N_POWER, Q_BITS>(a, b, root0_lo);
                SmallGentlemanSandeUnit<N_POWER, Q_BITS>(c, d, root0_hi);
                SmallGentlemanSandeScaledUnit<N_POWER, Q_BITS>(a, c, root1, n_inverse);
                SmallGentlemanSandeScaledUnit<N_POWER, Q_BITS>(b, d, root1, n_inverse);
            }
            else {
                SmallGentlemanSandeRadix4Unit<N_POWER, Q_BITS>(a, b, c, d, root0_lo,
                                                       root0_hi, root1);
            }
#endif
            if constexpr (AddToTorus) {
                if (lp == (N_POWER - 6) / 2 - 1) {
                    // Keep the same normalized values and torus conversion,
                    // but consume them before an otherwise redundant store/load.
                    uint32_t* const output = tid < QUARTER ? torus : torus + N;
                    output[address] += ntt_mod_to_torus32<N, Q_BITS>(a);
                    output[address + t] += ntt_mod_to_torus32<N, Q_BITS>(b);
                    output[address + 2 * t] += ntt_mod_to_torus32<N, Q_BITS>(c);
                    output[address + 3 * t] += ntt_mod_to_torus32<N, Q_BITS>(d);
                } else {
                    my_sh[address] = a;
                    my_sh[address + t] = b;
                    my_sh[address + 2 * t] = c;
                    my_sh[address + 3 * t] = d;
                }
            } else {
                my_sh[address] = a;
                my_sh[address + t] = b;
                my_sh[address + 2 * t] = c;
                my_sh[address + 3 * t] = d;
            }
        }

        t <<= 2;
        t_2 += 2;
        t_ += 2;
        m >>= 2;
        __syncthreads();
    }
}

template <uint32_t N>
__host__ __device__ constexpr int SmallForwardNTTSyncCount()
{
    return (static_cast<int>(SmallLog2<N>()) - 5) / 2 + 1;
}

template <uint32_t N>
__host__ __device__ constexpr int SmallInverseNTTSyncCount()
{
    return (static_cast<int>(SmallLog2<N>()) - 5) / 2 + 1;
}

#endif  // CUFHE_GPU_DEVICE_COMPILER

//=============================================================================
// Small Modulus NTT Handler
//=============================================================================

// Host-side storage for small NTT parameters
template <uint32_t length, uint32_t Q_BITS = 32>
struct SmallNTTParams {
    SmallNTTValueFor<length, Q_BITS>* forward_root;
    SmallNTTValueFor<length, Q_BITS>* inverse_root;
    SmallNTTValueFor<length, Q_BITS> n_inverse;
    bool initialized;
};

extern std::vector<SmallNTTParams<TFHEpp::lvl1param::n, 32>> g_small_ntt_params;
extern std::vector<SmallNTTParams<TFHEpp::lvl2param::n, 64>>
    g_small_ntt_params_lvl02;

/**
 * Length-selected small-modulus NTT handler for cuFHE
 *
 * Before NTT, coefficients are modulus-switched from the torus to P. After
 * INTT, coefficients are centered and switched back to Torus32/Torus64.
 */
template <uint32_t length = TFHEpp::lvl1param::n, uint32_t Q_BITS = 32>
class CuSmallNTTHandler {
   public:
    using Value = SmallNTTValueFor<length, Q_BITS>;
    static constexpr uint32_t kLength = length;
    static constexpr uint32_t kLogLength = []() constexpr {
        uint32_t n = length, log = 0;
        while (n > 1) {
            n >>= 1;
            ++log;
        }
        return log;
    }();

    Value* forward_root_;
    Value* inverse_root_;
    Value n_inverse_;

    __host__ __device__ CuSmallNTTHandler()
        : forward_root_(nullptr), inverse_root_(nullptr), n_inverse_(0)
    {
    }
    __host__ __device__ ~CuSmallNTTHandler() {}

    __host__ static void Create();
    __host__ static void CreateConstant() {
    }  // No-op for small modulus (tables already set in Create())
    __host__ static void Destroy();
    __host__ void SetDevicePointers(int device_id);

#ifdef CUFHE_GPU_DEVICE_COMPILER
    /**
     * Forward NTT with modulus switching (torus -> NTT domain)
     *
     * This performs:
     * 1. Modulus switch: Convert input from 2^32 to P discretization
     * 2. Forward NTT in modulus P
     */
    template <typename TorusT>
    __device__ inline void NTTWithModSwitch(Value* const out,
                                            const TorusT* const in,
                                            Value* const sh_temp,
                                            uint32_t leading_thread = 0) const
    {
        const int tid = threadIdx.x - leading_thread;
        constexpr int N = length;
        constexpr int NUM_THREADS = N >> 1;  // 512 for N=1024

        // Load and modulus switch: Torus32 -> NTT modulus
        if (tid < NUM_THREADS) {
            sh_temp[tid] = torus_to_ntt_mod<N, Q_BITS>(in[tid]);
            sh_temp[tid + NUM_THREADS] =
                torus_to_ntt_mod<N, Q_BITS>(in[tid + NUM_THREADS]);
        }
        __syncthreads();

        // Forward NTT
        if (tid < NUM_THREADS) {
            SmallForwardNTT<kLogLength, Q_BITS>(sh_temp, forward_root_, tid);
        }
        else {
            for (int i = 0; i < SmallForwardNTTSyncCount<N>(); i++)
                __syncthreads();
        }

        // Copy to output
        if (tid < NUM_THREADS) {
            out[tid] = sh_temp[tid];
            out[tid + NUM_THREADS] = sh_temp[tid + NUM_THREADS];
        }
        __syncthreads();
    }

    /**
     * Forward NTT without modulus switching (for integer polynomials)
     *
     * Used for decomposed polynomials that are already integers
     */
    __device__ inline void NTT(Value* const out, const int32_t* const in,
                               Value* const sh_temp,
                               uint32_t leading_thread = 0) const
    {
        const int tid = threadIdx.x - leading_thread;
        constexpr int N = length;
        constexpr int NUM_THREADS = N >> 1;

        // Load integer values and reduce to [0, P)
        if (tid < NUM_THREADS) {
            int32_t v0 = in[tid];
            int32_t v1 = in[tid + NUM_THREADS];
            sh_temp[tid] = signed_int_to_ntt_mod<N, Q_BITS>(v0);
            sh_temp[tid + NUM_THREADS] = signed_int_to_ntt_mod<N, Q_BITS>(v1);
        }
        __syncthreads();

        // Forward NTT
        if (tid < NUM_THREADS) {
            SmallForwardNTT<kLogLength, Q_BITS>(sh_temp, forward_root_, tid);
        }
        else {
            for (int i = 0; i < SmallForwardNTTSyncCount<N>(); i++)
                __syncthreads();
        }

        // Copy to output
        if (tid < NUM_THREADS) {
            out[tid] = sh_temp[tid];
            out[tid + NUM_THREADS] = sh_temp[tid + NUM_THREADS];
        }
        __syncthreads();
    }

    /**
     * Inverse NTT with modulus switching (NTT domain -> Torus32)
     *
     * This performs:
     * 1. Inverse NTT in modulus P
     * 2. Modulus switch: Convert from P to 2^32 discretization
     */
    __device__ inline void NTTInvWithModSwitch(
        uint32_t* const out, const Value* const in, Value* const sh_temp,
        uint32_t leading_thread = 0) const
    {
        const int tid = threadIdx.x - leading_thread;
        constexpr int N = length;
        constexpr int NUM_THREADS = N >> 1;
        // Load to shared
        if (tid < NUM_THREADS) {
            sh_temp[tid] = in[tid];
            sh_temp[tid + NUM_THREADS] = in[tid + NUM_THREADS];
        }
        __syncthreads();

        // Inverse NTT
        if (tid < NUM_THREADS) {
            SmallInverseNTT<kLogLength, Q_BITS>(sh_temp, inverse_root_, n_inverse_,
                                        tid);
        }
        else {
            for (int i = 0; i < SmallInverseNTTSyncCount<N>(); i++)
                __syncthreads();
        }

        // Convert to signed and apply inverse modulus switch
        if (tid < NUM_THREADS) {
            out[tid] = ntt_mod_to_torus32<N, Q_BITS>(sh_temp[tid]);
            out[tid + NUM_THREADS] =
                ntt_mod_to_torus32<N, Q_BITS>(sh_temp[tid + NUM_THREADS]);
        }
        __syncthreads();
    }

    /**
     * Inverse NTT with modulus switching and addition
     */
    __device__ inline void NTTInvAddWithModSwitch(
        uint32_t* const out, const Value* const in, Value* const sh_temp,
        uint32_t leading_thread = 0) const
    {
        const int tid = threadIdx.x - leading_thread;
        constexpr int N = length;
        constexpr int NUM_THREADS = N >> 1;
        // Load to shared
        if (tid < NUM_THREADS) {
            sh_temp[tid] = in[tid];
            sh_temp[tid + NUM_THREADS] = in[tid + NUM_THREADS];
        }
        __syncthreads();

        // Inverse NTT
        if (tid < NUM_THREADS) {
            SmallInverseNTT<kLogLength, Q_BITS>(sh_temp, inverse_root_, n_inverse_,
                                        tid);
        }
        else {
            for (int i = 0; i < SmallInverseNTTSyncCount<N>(); i++)
                __syncthreads();
        }

        // Convert and ADD to output
        if (tid < NUM_THREADS) {
            out[tid] += ntt_mod_to_torus32<N, Q_BITS>(sh_temp[tid]);
            out[tid + NUM_THREADS] +=
                ntt_mod_to_torus32<N, Q_BITS>(sh_temp[tid + NUM_THREADS]);
        }
        __syncthreads();
    }
#endif  // CUFHE_GPU_DEVICE_COMPILER
};

// gfx1201 exposes 64 KiB of LDS per workgroup.  A lvl02 bootstrap using the
// traditional layout needs 80 KiB (112 KiB for Mux), even though the
// transform itself only needs 16 KiB.  Lvl01's custom FFT also benefits from
// keeping its accumulators in registers: doing so drops the block below half
// the available LDS and removes the LDS limit on a second resident block.  On
// HIP's custom FFT and NTT paths, reuse the transform area as TLWE scratch
// after blind rotate.  CUDA retains the existing shared-memory fast path; the
// 32-bit-only tfhe-rs-style FFT retains its original layout.
template <class P>
constexpr bool USE_LOW_LDS_BOOTSTRAP =
#if defined(CUFHE_LOW_LDS_PLATFORM) && \
    (!defined(USE_BLOCK_BINARY) || defined(USE_HIP_LOW_LDS) || (defined(USE_FFT) && defined(USE_GPU_FFT))) && \
    (!defined(USE_FFT) || defined(USE_GPU_FFT))
#if defined(USE_FFT) && defined(USE_GPU_FFT)
    P::n == TFHEpp::lvl1param::n || sizeof(typename P::T) == 8;
#else
    sizeof(typename P::T) == 8;
#endif
#else
    false;
#endif

// HIP launch bounds express a minimum wave count per execution unit.
// CUDA/Ada launch bounds trade register budget against resident gate blocks.
// The 32-bit lvl1 limit is configurable: three blocks suit shared-memory
// tails, while the paired register tail benefits from a two-block budget.
// The opt-in 64-bit register tail uses one block to avoid spills; other
// 64-bit paths keep two blocks. A100 has separate opt-in lvl1 NTT and
// block-binary lvl02 FFT budgets, both defaulting to unconstrained allocation.
template <class P>
constexpr uint32_t MIN_BLOCKS4HOMGATE =
#if defined(CUFHE_USE_HIP) && defined(CUFHE_HIP_MIN_WAVES_PER_EU)
    CUFHE_HIP_MIN_WAVES_PER_EU;
#elif defined(USE_CUDA_MIN_BLOCKS) && !defined(CUFHE_USE_HIP) && \
    defined(USE_FFT) && defined(USE_GPU_FFT) && defined(USE_BLOCK_BINARY) && \
    defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 800 && \
    defined(CUFHE_CUDA_FFT_MIN_BLOCKS_SM80)
    (P::n == 1024 ? CUFHE_CUDA_FFT_MIN_BLOCKS_SM80 : 1);
#elif defined(USE_CUDA_MIN_BLOCKS) && !defined(CUFHE_USE_HIP) && !defined(USE_FFT)
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
#if defined(USE_CUDA_WARP_TRANSFORM64)
    sizeof(typename P::T) == 8 ? 1 :
#endif
#if defined(CUFHE_CUDA_NTT_MIN_BLOCKS)
    P::n == TFHEpp::lvl1param::n
        ? (sizeof(typename P::T) == 4 ? CUFHE_CUDA_NTT_MIN_BLOCKS : 2) : 1;
#else
    P::n == TFHEpp::lvl1param::n ? (sizeof(typename P::T) == 4 ? 3 : 2) : 1;
#endif
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 800 && \
      defined(CUFHE_CUDA_NTT_MIN_BLOCKS_SM80)
    P::n == TFHEpp::lvl1param::n && sizeof(typename P::T) == 4
        ? CUFHE_CUDA_NTT_MIN_BLOCKS_SM80 : 1;
#else
    1;
#endif
#else
    1;
#endif

#ifdef USE_FFT

//=============================================================================
// FFT mode: Use negacyclic FFT over double2
//=============================================================================

// NTT value type: double2 complex for FFT
using NTTValue = double2;

// Custom FFTs predicate arithmetic internally; every CTA thread must reach
// the same block barriers, including threads without butterfly work.
inline constexpr bool GPUFFTAllThreads =
#ifdef USE_GPU_FFT
    true;
#else
    false;
#endif

template <uint32_t N, uint32_t Q_BITS = 32>
using NTTValueFor = NTTValue;

// Thread configuration: still N/2 = 512 threads per block
// (FFT uses 256 active threads, decomposition uses all 512)
constexpr uint32_t NTT_THREAD_UNITBIT = 1;

// A GPU FFT uses only half of its gate block.  In the KeyBundle path, use the
// other half for a second transform.  lvl1 retains two resident blocks while
// lvl2 already runs with one block per CU.
template <class P>
constexpr bool USE_PAIRED_GPU_FFT =
#if defined(CUFHE_PAIRED_GPU_FFT_PLATFORM) && defined(USE_GPU_FFT) && \
    defined(USE_KEY_BUNDLE) && !defined(USE_BLOCK_BINARY)
    P::n == TFHEpp::lvl1param::n || sizeof(typename P::T) == 8;
#else
    false;
#endif

// Shared memory size per gate:
// sh_fft[N/2] = 512 × double2 = 8 KB (FFT working buffer)
// sh_accum[(k+1) × N/2] = (k+1) × 512 × double2 = 16 KB (for k=1)
// Total: 24 KB for k=1
template <class P = TFHEpp::lvl1param>
constexpr uint32_t MEM4HOMGATE_WORK =
    (P::n / 2) * (USE_PAIRED_GPU_FFT<P> ? 2 : 1) * sizeof(double2);

template <class P = TFHEpp::lvl1param>
constexpr uint32_t MEM4HOMGATE_TLWE = (P::k * P::n + 1) * sizeof(typename P::T);

template <class P = TFHEpp::lvl1param>
constexpr uint32_t MEM4HOMGATE =
    USE_LOW_LDS_BOOTSTRAP<P>
        ? (MEM4HOMGATE_WORK<P> > MEM4HOMGATE_TLWE<P> ? MEM4HOMGATE_WORK<P>
                                                     : MEM4HOMGATE_TLWE<P>)
        : ((P::n / 2) + (P::k + 1) * (P::n / 2)) * sizeof(double2);

// Dynamic shared memory size for regular gates:
// FFT workspace + one TRLWE array placed after it
template <class P = TFHEpp::lvl1param>
constexpr uint32_t MEM4HOMGATE_DYN =
    MEM4HOMGATE<P> + (P::k + 1) * P::n * sizeof(typename P::T);

// Dynamic shared memory size for Mux/NMux gates.  The low-LDS path reuses one
// TRLWE array sequentially; the regular path keeps two arrays.
template <class P = TFHEpp::lvl1param>
constexpr uint32_t MEM4MUXGATE_DYN =
    MEM4HOMGATE<P> + (USE_LOW_LDS_BOOTSTRAP<P> ? 1 : 2) * (P::k + 1) * P::n *
                         sizeof(typename P::T);

// Number of threads for homomorphic gate (N/2 = 512 for N=1024)
template <class P = TFHEpp::lvl1param>
constexpr uint32_t NUM_THREAD4HOMGATE = P::n >> 1;

// On CUDA block-binary GPU-FFT for N=1024, the half-size 512-point complex FFT
// uses 256 active threads. Launching gate CTAs with 256 threads keeps 100% of
// threads active across transforms, hands forward/inverse results directly in
// registers, and allows higher SM occupancy on A100.
template <class P = TFHEpp::lvl1param>
constexpr bool USE_GPU_FFT_256_BLOCK_BINARY =
#if defined(USE_GPU_FFT) && defined(USE_BLOCK_BINARY) && !defined(CUFHE_USE_HIP)
    P::n == 1024;
#else
    false;
#endif

template <class P = TFHEpp::lvl1param>
constexpr uint32_t NUM_THREAD4BLOCKBINARY_GATE =
    USE_GPU_FFT_256_BLOCK_BINARY<P> ? (P::n >> 2) : NUM_THREAD4HOMGATE<P>;

// Binary gates with prepared key-switch capture TRLWE into registers before
// reusing dynamic shared memory for row descriptors, so only the FFT work
// buffer (8 KiB) plus one TRLWE buffer is needed (32 KiB for lvl2, 16 KiB lvl1).
template <class P = TFHEpp::lvl1param>
constexpr uint32_t MEM4HOMGATE_BINARY =
    USE_GPU_FFT_256_BLOCK_BINARY<P> ? MEM4HOMGATE_WORK<P> : MEM4HOMGATE<P>;

template <class P = TFHEpp::lvl1param>
constexpr uint32_t MEM4HOMGATE_BINARY_DYN =
    MEM4HOMGATE_BINARY<P> + (P::k + 1) * P::n * sizeof(typename P::T);

#ifdef USE_GPU_FFT

//=============================================================================
// GPU-FFT mode: Custom shared-memory FFT using GPU-FFT's table generation
//=============================================================================

#ifdef CUFHE_GPU_DEVICE_COMPILER
extern __constant__ double2 d_const_fft_forward_root_512[512];
extern __constant__ double2 d_const_fft_inverse_root_512[512];

// double2 operator overloads for GPU-FFT path
// (These match the tfhe-rs operators but are defined here when
// fft_negacyclic.cuh is excluded)

__device__ inline double2 operator+(const double2 a, const double2 b)
{
    return {__dadd_rn(a.x, b.x), __dadd_rn(a.y, b.y)};
}

__device__ inline double2 operator-(const double2 a, const double2 b)
{
    return {__dsub_rn(a.x, b.x), __dsub_rn(a.y, b.y)};
}

__device__ inline void operator+=(double2& lh, const double2 rh)
{
    lh.x = __dadd_rn(lh.x, rh.x);
    lh.y = __dadd_rn(lh.y, rh.y);
}

__device__ __forceinline__ double2 complex_mul_i(const double2 value)
{
    return {-value.y, value.x};
}

__device__ __forceinline__ double2 complex_mul_minus_i(const double2 value)
{
    return {value.y, -value.x};
}

__device__ __forceinline__ void complex_madd(double2& accum, const double2 a,
                                              const double2 b)
{
    accum.x = __fma_rn(a.x, b.x, accum.x);
    accum.x = __fma_rn(-a.y, b.y, accum.x);
    accum.y = __fma_rn(a.x, b.y, accum.y);
    accum.y = __fma_rn(a.y, b.x, accum.y);
}

__device__ inline double2 operator*(const double2 a, const double2 b)
{
    return {__fma_rn(a.x, b.x, -__dmul_rn(a.y, b.y)),
            __fma_rn(a.x, b.y, __dmul_rn(a.y, b.x))};
}

__device__ inline void operator*=(double2& a, const double2 b)
{
    double real = __fma_rn(a.x, b.x, -__dmul_rn(a.y, b.y));
    a.y = __fma_rn(a.x, b.y, __dmul_rn(a.y, b.x));
    a.x = real;
}

__device__ inline double2 operator*(const double2 a, double b)
{
    return {__dmul_rn(a.x, b), __dmul_rn(a.y, b)};
}

// Warp shuffle helpers for register-based warp-local FFT stages.
// Eliminates shared memory bank conflicts (up to 8-way for double2 at stride
// 1).
__device__ __forceinline__ double shfl_xor_d(double val, int mask)
{
    int lo = __double2loint(val);
    int hi = __double2hiint(val);
    lo = __shfl_xor_sync(0xFFFFFFFFULL, lo, mask);
    hi = __shfl_xor_sync(0xFFFFFFFFULL, hi, mask);
    return __hiloint2double(hi, lo);
}

__device__ __forceinline__ double2 shfl_xor_d2(double2 val, int mask)
{
    return {shfl_xor_d(val.x, mask), shfl_xor_d(val.y, mask)};
}

// Shared-memory exchanges within a CUDA warp still need a memory barrier
// under independent thread scheduling. All CTA threads execute the block
// barriers uniformly; only butterfly arithmetic is predicated.
__device__ __forceinline__ void GPUFFTWarpSync()
{
#if !defined(CUFHE_USE_HIP)
    __syncwarp();
#endif
}

/**
 * GPU-FFT Forward FFT for N/2=256 complex elements.
 * Uses 128 threads and a straightforward shared-memory Cooley-Tukey pass.
 */
__device__ __forceinline__ void GPUFFTForward256(
    double2* sh, const double2* __restrict__ root_table, int tid)
{
    if (tid < 64) {
        const double2 a = sh[tid];
        const double2 b = sh[tid + 64];
        const double2 c = sh[tid + 128];
        const double2 d = sh[tid + 192];
        const double2 w0 = __ldg(&root_table[0]);
        const double2 w1 = __ldg(&root_table[1]);

        const double2 cw = c * w0;
        const double2 dw = d * w0;
        const double2 a1 = a + cw;
        const double2 c1 = a - cw;
        const double2 b1 = b + dw;
        const double2 d1 = b - dw;

        const double2 b1w = b1 * w0;
        const double2 d1w = d1 * w1;
        sh[tid] = a1 + b1w;
        sh[tid + 64] = a1 - b1w;
        sh[tid + 128] = c1 + d1w;
        sh[tid + 192] = c1 - d1w;
    }
    __syncthreads();
    if (tid < 128) {
        {
            const int address = ((tid >> 5) << 5) + tid;
            const double2 root = __ldg(&root_table[tid >> 5]);
            const double2 u = sh[address];
            const double2 v = sh[address + 32] * root;
            sh[address] = u + v;
            sh[address + 32] = u - v;
        }

        GPUFFTWarpSync();
        {
            int root_shift = 4;
            const int address = ((tid >> 4) << 4) + tid;
            double2 reg_u = sh[address];
            double2 reg_v = sh[address + 16];

            double2 root = __ldg(&root_table[tid >> root_shift]);
            double2 weighted = reg_v * root;
            reg_v = reg_u - weighted;
            reg_u = reg_u + weighted;
#pragma unroll
            for (int xor_mask = 8; xor_mask >= 1; xor_mask >>= 1) {
                root_shift--;
                const bool is_upper = (tid & xor_mask) != 0;
                const double2 sent = is_upper ? reg_u : reg_v;
                const double2 received = shfl_xor_d2(sent, xor_mask);
                if (is_upper)
                    reg_u = received;
                else
                    reg_v = received;

                root = __ldg(&root_table[tid >> root_shift]);
                weighted = reg_v * root;
                reg_v = reg_u - weighted;
                reg_u = reg_u + weighted;
            }

            GPUFFTWarpSync();
            sh[2 * tid] = reg_u;
            sh[2 * tid + 1] = reg_v;
        }
    }
    __syncthreads();
}

/**
 * GPU-FFT Inverse FFT for N/2=256 complex elements.
 * The inverse scaling is folded into the untwist table.
 */
__device__ __forceinline__ void GPUFFTInverse256(
    double2* sh, const double2* __restrict__ root_table, int tid)
{
    if (tid < 128) {
        double2 reg_u = sh[2 * tid];
        double2 reg_v = sh[2 * tid + 1];
        int root_shift = 0;
        double2 root = __ldg(&root_table[tid >> root_shift]);
        double2 sum = reg_u + reg_v;
        reg_v = (reg_u - reg_v) * root;
        reg_u = sum;
#pragma unroll
        for (int xor_mask = 1; xor_mask <= 8; xor_mask <<= 1) {
            root_shift++;
            const bool is_upper = (tid & xor_mask) != 0;
            const double2 sent = is_upper ? reg_u : reg_v;
            const double2 received = shfl_xor_d2(sent, xor_mask);
            if (is_upper)
                reg_u = received;
            else
                reg_v = received;

            root = __ldg(&root_table[tid >> root_shift]);
            sum = reg_u + reg_v;
            reg_v = (reg_u - reg_v) * root;
            reg_u = sum;
        }

        const int write_address = ((tid >> 4) << 4) + tid;
        GPUFFTWarpSync();
        sh[write_address] = reg_u;
        sh[write_address + 16] = reg_v;
        GPUFFTWarpSync();

        {
            const int address = ((tid >> 5) << 5) + tid;
            root = __ldg(&root_table[tid >> 5]);
            const double2 u = sh[address];
            const double2 v = sh[address + 32];
            sh[address] = u + v;
            sh[address + 32] = (u - v) * root;
        }
    }
    __syncthreads();

    if (tid < 64) {
        const double2 a = sh[tid];
        const double2 b = sh[tid + 64];
        const double2 c = sh[tid + 128];
        const double2 d = sh[tid + 192];
        const double2 w0 = __ldg(&root_table[0]);
        const double2 w1 = __ldg(&root_table[1]);

        const double2 t0 = a + b;
        const double2 t1 = (a - b) * w0;
        const double2 t2 = c + d;
        const double2 t3 = (c - d) * w1;

        sh[tid] = t0 + t2;
        sh[tid + 128] = (t0 - t2) * w0;
        sh[tid + 64] = t1 + t3;
        sh[tid + 192] = (t1 - t3) * w0;
    }
    __syncthreads();
}

/**
 * GPU-FFT Forward FFT for N/2=512 complex elements
 * Uses 256 threads, Cooley-Tukey butterfly, 9 stages
 *
 * Root table: bit-reversed forward roots from FFNT::ReverseRootTable_ffnt()
 * Root indexing: current_root_index = omega_address >> t_2
 *
 * Radix-4 optimization: stages 0+1 merged into a single radix-4 butterfly,
 * eliminating one __syncthreads barrier.
 *
 * Sync pattern: 1 radix-4 (strides 256+128) + 1 radix-2 (stride 64) +
 * boundary (warp sync) + warp-local + final sync = 3 block-wide syncs
 */
__device__ __forceinline__ void GPUFFTForward512(
    double2* sh, const double2* __restrict__ root_table, int tid)
{
    // Radix-4 merge of stages 0+1 (strides 256+128, CT DIT)
    // 128 active threads, each handles 4 elements
    if (tid < 128) {
        double2 a = sh[tid];
        double2 b = sh[tid + 128];
        double2 c = sh[tid + 256];
        double2 d = sh[tid + 384];

        // Step 1: coarse stage (stride 256)
        // root_table[0] is exactly 1 + 0i.
        double2 a1 = a + c;
        double2 c1 = a - c;
        double2 b1 = b + d;
        double2 d1 = b - d;

        // Step 2: fine stage (stride 128)
        double2 b1w = b1;
        double2 d1w = complex_mul_i(d1);
        sh[tid] = a1 + b1w;
        sh[tid + 128] = a1 - b1w;
        sh[tid + 256] = c1 + d1w;
        sh[tid + 384] = c1 - d1w;
    }
    __syncthreads();
    if (tid < 256) {
        // Stage 2 (stride 64): all 256 threads, normal radix-2
        {
            int in_shared_address = ((tid >> 6) << 6) + tid;
            double2 root = __ldg(&root_table[tid >> 6]);
            double2 U = sh[in_shared_address];
            double2 V = sh[in_shared_address + 64] * root;
            sh[in_shared_address] = U + V;
            sh[in_shared_address + 64] = U - V;
        }
    }
    __syncthreads();
    if (tid < 256) {
        // Boundary stage (stride 32) fused with warp-local stages (stride 16..1)
        // in registers via shfl_xor_d2(..., 16), eliminating a shared-memory
        // round trip and warp sync.
        {
            int in_shared_address = ((tid >> 5) << 5) + tid;
            double2 reg_u = sh[in_shared_address];
            double2 reg_v = sh[in_shared_address + 32];
            {
                double2 root = __ldg(&root_table[tid >> 5]);
                double2 Vw = reg_v * root;
                reg_v = reg_u - Vw;
                reg_u = reg_u + Vw;
            }

            const bool is_upper16 = (tid & 16) != 0;
            const double2 peer_u = shfl_xor_d2(reg_u, 16);
            const double2 peer_v = shfl_xor_d2(reg_v, 16);
            reg_u = is_upper16 ? peer_v : reg_u;
            reg_v = is_upper16 ? reg_v : peer_u;

            int t_2 = 4;
            // Stride 16: butterfly pair already in registers
            {
                double2 root = __ldg(&root_table[tid >> t_2]);
                double2 Vw = reg_v * root;
                reg_v = reg_u - Vw;
                reg_u = reg_u + Vw;
            }

            // Strides 8, 4, 2, 1: shuffle exchange then butterfly
#pragma unroll
            for (int xor_mask = 8; xor_mask >= 1; xor_mask >>= 1) {
                t_2 -= 1;
                bool is_upper = (tid & xor_mask) != 0;
                double2 to_send = is_upper ? reg_u : reg_v;
                double2 received = shfl_xor_d2(to_send, xor_mask);
                if (is_upper)
                    reg_u = received;
                else
                    reg_v = received;

                double2 root = __ldg(&root_table[tid >> t_2]);
                double2 Vw = reg_v * root;
                reg_v = reg_u - Vw;
                reg_u = reg_u + Vw;
            }

            GPUFFTWarpSync();
            sh[2 * tid] = reg_u;
            sh[2 * tid + 1] = reg_v;
        }
    }
    __syncthreads();
}

/**
 * Register-handoff forward GPU-FFT for N/2=512 complex elements (256 threads).
 * Caller has already applied Stage 0 (stride 256) during fold+twist and synced.
 * Executes fused Radix-4 Stages 1+2 (strides 128+64) + register Stages 3..8
 * (strides 32..1) and returns (FFT[2*tid], FFT[2*tid+1]) directly in registers
 * without writing back to shared memory.
 */
__device__ __forceinline__ void GPUFFTForward512ToRegs(
    double2* sh, const double2* __restrict__ root_table, int tid,
    double2& reg_u, double2& reg_v)
{
    // Fused Radix-4 Stages 1+2 (strides 128+64, CT DIT): 128 threads active.
    if (tid < 128) {
        const int group = tid >> 6;  // 0 or 1 (warp-uniform)
        const int local = tid & 63;
        const int base = group * 256 + local;
        const double2 a = sh[base];
        const double2 b = sh[base + 64];
        const double2 c = sh[base + 128];
        const double2 d = sh[base + 192];
        if (group == 0) {
            const double2 a1 = a + c;
            const double2 c1 = a - c;
            const double2 b1 = b + d;
            const double2 d1 = b - d;
            const double2 d1w = complex_mul_i(d1);
            sh[base] = a1 + b1;
            sh[base + 64] = a1 - b1;
            sh[base + 128] = c1 + d1w;
            sh[base + 192] = c1 - d1w;
        }
        else {
            constexpr double kSqrt1_2 = 0.70710678118654752440084436210485;
            const double2 cw = complex_mul_i(c);
            const double2 dw = complex_mul_i(d);
            const double2 a1 = a + cw;
            const double2 c1 = a - cw;
            const double2 b1 = b + dw;
            const double2 d1 = b - dw;
            // root_table[2] = (s, s), root_table[3] = (-s, s), s = sqrt(2)/2
            const double2 b1w = {__dmul_rn(__dsub_rn(b1.x, b1.y), kSqrt1_2),
                                 __dmul_rn(__dadd_rn(b1.x, b1.y), kSqrt1_2)};
            const double2 d1w = {__dmul_rn(__dsub_rn(-d1.x, d1.y), kSqrt1_2),
                                 __dmul_rn(__dsub_rn(d1.x, d1.y), kSqrt1_2)};
            sh[base] = a1 + b1w;
            sh[base + 64] = a1 - b1w;
            sh[base + 128] = c1 + d1w;
            sh[base + 192] = c1 - d1w;
        }
    }
    __syncthreads();

    // Stages 3..8 (strides 32..1) entirely in registers across all 256 threads.
    const int addr32 = ((tid >> 5) << 5) + tid;
    reg_u = sh[addr32];
    reg_v = sh[addr32 + 32];
    {
        const double2 root = d_const_fft_forward_root_512[tid >> 5];
        const double2 Vw = reg_v * root;
        reg_v = reg_u - Vw;
        reg_u = reg_u + Vw;
    }
    {
        const bool upper = (tid & 16) != 0;
        const double2 pu = shfl_xor_d2(reg_u, 16);
        const double2 pv = shfl_xor_d2(reg_v, 16);
        reg_u = upper ? pv : reg_u;
        reg_v = upper ? reg_v : pu;
    }
    {
        const double2 root = d_const_fft_forward_root_512[tid >> 4];
        const double2 Vw = reg_v * root;
        reg_v = reg_u - Vw;
        reg_u = reg_u + Vw;
    }
    int t_2 = 4;
#pragma unroll
    for (int xor_mask = 8; xor_mask >= 1; xor_mask >>= 1) {
        t_2 -= 1;
        const bool is_upper = (tid & xor_mask) != 0;
        const double2 to_send = is_upper ? reg_u : reg_v;
        const double2 received = shfl_xor_d2(to_send, xor_mask);
        if (is_upper)
            reg_u = received;
        else
            reg_v = received;
        const double2 root = __ldg(&root_table[tid >> t_2]);
        const double2 Vw = reg_v * root;
        reg_v = reg_u - Vw;
        reg_u = reg_u + Vw;
    }
}

/**
 * GPU-FFT Inverse FFT for N/2=512 complex elements
 * Uses 256 threads, Gentleman-Sande butterfly, 9 stages
 *
 * Root table: bit-reversed inverse roots from
 * FFNT::InverseReverseRootTable_ffnt() Root indexing: current_root_index = m +
 * (tid >> t_2)
 *
 * n_inverse (1/512) is folded into the untwist table, so no separate scaling
 * pass is needed here.
 *
 * Radix-4 optimization: stages 7+8 (strides 128+256) merged into a single
 * GS radix-4 butterfly, eliminating one __syncthreads barrier.
 *
 * Sync pattern: warp-local + boundary [sync] + stride-64 [sync] +
 * radix-4 strides 128+256 [sync] = 3 total syncs
 */
__device__ __forceinline__ void GPUFFTInverse512(
    double2* sh, const double2* __restrict__ root_table, int tid)
{
    if (tid < 256) {
        int t_2 = 0;
        int t = 1;

        int in_shared_address = ((tid >> 0) << 0) + tid;

        // Warp-local stages (stride 1..16): register-based with warp shuffle.
        {
            double2 reg_u = sh[in_shared_address];
            double2 reg_v = sh[in_shared_address + t];

            // Stride 1: butterfly pair already in registers
            {
                double2 root = __ldg(&root_table[tid >> t_2]);
                double2 sum = reg_u + reg_v;
                reg_v = (reg_u - reg_v) * root;
                reg_u = sum;
            }

            // Strides 2, 4, 8, 16: shuffle exchange then butterfly
#pragma unroll
            for (int xor_mask = 1; xor_mask <= 8; xor_mask <<= 1) {
                t_2 += 1;
                bool is_upper = (tid & xor_mask) != 0;
                double2 to_send = is_upper ? reg_u : reg_v;
                double2 received = shfl_xor_d2(to_send, xor_mask);
                if (is_upper)
                    reg_u = received;
                else
                    reg_v = received;

                double2 root = __ldg(&root_table[tid >> t_2]);
                double2 sum = reg_u + reg_v;
                reg_v = (reg_u - reg_v) * root;
                reg_u = sum;
            }

            // Transition stride 16 -> stride 32 in registers via shfl_xor_d2(..., 16).
            const bool is_upper16 = (tid & 16) != 0;
            const double2 peer_u = shfl_xor_d2(reg_u, 16);
            const double2 peer_v = shfl_xor_d2(reg_v, 16);
            reg_u = is_upper16 ? peer_v : reg_u;
            reg_v = is_upper16 ? reg_v : peer_u;

            // Stage 5 (stride 32)
            {
                double2 root = __ldg(&root_table[tid >> 5]);
                double2 sum = reg_u + reg_v;
                reg_v = (reg_u - reg_v) * root;
                reg_u = sum;
            }
            int wb_addr = ((tid >> 5) << 5) + tid;
            GPUFFTWarpSync();
            sh[wb_addr] = reg_u;
            sh[wb_addr + 32] = reg_v;
        }
    }
    __syncthreads();
    if (tid < 256) {
        // Stage 6 (stride 64): all 256 threads, normal GS radix-2
        {
            int in_shared_address = ((tid >> 6) << 6) + tid;
            double2 root = __ldg(&root_table[tid >> 6]);
            double2 u = sh[in_shared_address];
            double2 v = sh[in_shared_address + 64];
            sh[in_shared_address] = u + v;
            sh[in_shared_address + 64] = (u - v) * root;
        }
    }
    __syncthreads();

    // Radix-4 merge of stages 7+8 (strides 128+256, GS DIF)
    // 128 active threads, each handles 4 elements
    if (tid < 128) {
        double2 a = sh[tid];
        double2 b = sh[tid + 128];
        double2 c = sh[tid + 256];
        double2 d = sh[tid + 384];

        // Step 1: GS at stride 128
        double2 t0 = a + b;
        double2 t1 = a - b;  // root_table[0] is exactly 1 + 0i
        double2 t2 = c + d;
        double2 t3 = complex_mul_minus_i(c - d);

        // Step 2: GS at stride 256
        sh[tid] = t0 + t2;
        sh[tid + 256] = t0 - t2;
        sh[tid + 128] = t1 + t3;
        sh[tid + 384] = t1 - t3;
    }
    __syncthreads();
}

/**
 * Register-handoff inverse GPU-FFT for N/2=512 complex elements (256 threads).
 * Accepts (accum[2*tid], accum[2*tid+1]) directly in registers, runs Stages 0..5
 * in registers, Radix-4 Stages 6+7 (strides 64+128), and Stage 8 (stride 256),
 * returning (out[tid], out[tid+256]) directly in registers for untwist+add.
 */
__device__ __forceinline__ void GPUFFTInverse512FromRegs(
    double2* sh, const double2* __restrict__ root_table, int tid,
    double2 reg_u, double2 reg_v, double2& out_lo, double2& out_hi)
{
    int t_2 = 0;
    {
        const double2 root = __ldg(&root_table[tid]);
        const double2 sum = reg_u + reg_v;
        reg_v = (reg_u - reg_v) * root;
        reg_u = sum;
    }
#pragma unroll
    for (int xor_mask = 1; xor_mask <= 8; xor_mask <<= 1) {
        t_2 += 1;
        const bool is_upper = (tid & xor_mask) != 0;
        const double2 to_send = is_upper ? reg_u : reg_v;
        const double2 received = shfl_xor_d2(to_send, xor_mask);
        if (is_upper)
            reg_u = received;
        else
            reg_v = received;
        const double2 root = __ldg(&root_table[tid >> t_2]);
        const double2 sum = reg_u + reg_v;
        reg_v = (reg_u - reg_v) * root;
        reg_u = sum;
    }
    {
        const bool upper = (tid & 16) != 0;
        const double2 pu = shfl_xor_d2(reg_u, 16);
        const double2 pv = shfl_xor_d2(reg_v, 16);
        reg_u = upper ? pv : reg_u;
        reg_v = upper ? reg_v : pu;
    }
    {
        const double2 root = d_const_fft_inverse_root_512[tid >> 5];
        const double2 sum = reg_u + reg_v;
        reg_v = (reg_u - reg_v) * root;
        reg_u = sum;
    }
    const int addr32 = ((tid >> 5) << 5) + tid;
    sh[addr32] = reg_u;
    sh[addr32 + 32] = reg_v;
    __syncthreads();

    // Fused Radix-4 Stages 6+7 (strides 64+128, GS DIF): 128 threads active.
    if (tid < 128) {
        const int group = tid >> 6;
        const int local = tid & 63;
        const int base = group * 256 + local;
        const double2 a = sh[base];
        const double2 b = sh[base + 64];
        const double2 c = sh[base + 128];
        const double2 d = sh[base + 192];
        if (group == 0) {
            const double2 t0 = a + b;
            const double2 t1 = a - b;
            const double2 t2 = c + d;
            const double2 t3 = complex_mul_minus_i(c - d);
            sh[base] = t0 + t2;
            sh[base + 128] = t0 - t2;
            sh[base + 64] = t1 + t3;
            sh[base + 192] = t1 - t3;
        }
        else {
            constexpr double kSqrt1_2 = 0.70710678118654752440084436210485;
            const double2 t0 = a + b;
            const double2 ab = a - b;
            const double2 t2 = c + d;
            const double2 cd = c - d;
            // inverse_root[2] = (s, -s), inverse_root[3] = (-s, -s)
            const double2 t1 = {__dmul_rn(__dadd_rn(ab.x, ab.y), kSqrt1_2),
                                __dmul_rn(__dsub_rn(ab.y, ab.x), kSqrt1_2)};
            const double2 t3 = {__dmul_rn(__dsub_rn(cd.y, cd.x), kSqrt1_2),
                                __dmul_rn(__dsub_rn(-cd.x, cd.y), kSqrt1_2)};
            sh[base] = t0 + t2;
            sh[base + 128] = complex_mul_minus_i(t0 - t2);
            sh[base + 64] = t1 + t3;
            sh[base + 192] = complex_mul_minus_i(t1 - t3);
        }
    }
    __syncthreads();

    // Stage 8 (stride 256, root = 1): all 256 threads, directly to registers.
    const double2 a = sh[tid];
    const double2 b = sh[tid + 256];
    out_lo = a + b;
    out_hi = a - b;
}

/**
 * Paired register-handoff forward GPU-FFT for two independent N/2=512 complex
 * vectors (256 threads, sh0[512] and sh1[512]).
 * Runs Radix-4 Stages 1+2 across BOTH vectors in parallel (tid < 128 on sh0,
 * tid >= 128 on sh1 — zero idle warps, 1 __syncthreads total) and reuses
 * twiddle roots across both vectors in warp-local Stages 3..8.
 */
__device__ __forceinline__ void GPUFFTForward512PairToRegs(
    double2* sh0, double2* sh1, const double2* __restrict__ root_table, int tid,
    double2& u0, double2& v0, double2& u1, double2& v1)
{
    {
        double2* const my_sh = (tid < 128) ? sh0 : sh1;
        const int ltid = tid & 127;
        const int group = ltid >> 6;
        const int local = ltid & 63;
        const int base = group * 256 + local;
        const double2 a = my_sh[base];
        const double2 b = my_sh[base + 64];
        const double2 c = my_sh[base + 128];
        const double2 d = my_sh[base + 192];
        if (group == 0) {
            const double2 a1 = a + c;
            const double2 c1 = a - c;
            const double2 b1 = b + d;
            const double2 d1 = b - d;
            const double2 d1w = complex_mul_i(d1);
            my_sh[base] = a1 + b1;
            my_sh[base + 64] = a1 - b1;
            my_sh[base + 128] = c1 + d1w;
            my_sh[base + 192] = c1 - d1w;
        }
        else {
            constexpr double kSqrt1_2 = 0.70710678118654752440084436210485;
            const double2 cw = complex_mul_i(c);
            const double2 dw = complex_mul_i(d);
            const double2 a1 = a + cw;
            const double2 c1 = a - cw;
            const double2 b1 = b + dw;
            const double2 d1 = b - dw;
            const double2 b1w = {__dmul_rn(__dsub_rn(b1.x, b1.y), kSqrt1_2),
                                 __dmul_rn(__dadd_rn(b1.x, b1.y), kSqrt1_2)};
            const double2 d1w = {__dmul_rn(__dsub_rn(-d1.x, d1.y), kSqrt1_2),
                                 __dmul_rn(__dsub_rn(d1.x, d1.y), kSqrt1_2)};
            my_sh[base] = a1 + b1w;
            my_sh[base + 64] = a1 - b1w;
            my_sh[base + 128] = c1 + d1w;
            my_sh[base + 192] = c1 - d1w;
        }
    }
    __syncthreads();

    const int addr32 = ((tid >> 5) << 5) + tid;
    u0 = sh0[addr32];
    v0 = sh0[addr32 + 32];
    u1 = sh1[addr32];
    v1 = sh1[addr32 + 32];
    {
        const double2 root = d_const_fft_forward_root_512[tid >> 5];
        const double2 Vw0 = v0 * root;
        v0 = u0 - Vw0;
        u0 = u0 + Vw0;
        const double2 Vw1 = v1 * root;
        v1 = u1 - Vw1;
        u1 = u1 + Vw1;
    }
    {
        const bool upper = (tid & 16) != 0;
        const double2 pu0 = shfl_xor_d2(u0, 16);
        const double2 pv0 = shfl_xor_d2(v0, 16);
        u0 = upper ? pv0 : u0;
        v0 = upper ? v0 : pu0;
        const double2 pu1 = shfl_xor_d2(u1, 16);
        const double2 pv1 = shfl_xor_d2(v1, 16);
        u1 = upper ? pv1 : u1;
        v1 = upper ? v1 : pu1;
    }
    {
        const double2 root = d_const_fft_forward_root_512[tid >> 4];
        const double2 Vw0 = v0 * root;
        v0 = u0 - Vw0;
        u0 = u0 + Vw0;
        const double2 Vw1 = v1 * root;
        v1 = u1 - Vw1;
        u1 = u1 + Vw1;
    }
    int t_2 = 4;
#pragma unroll
    for (int xor_mask = 8; xor_mask >= 1; xor_mask >>= 1) {
        t_2 -= 1;
        const bool is_upper = (tid & xor_mask) != 0;
        const double2 r0 = shfl_xor_d2(is_upper ? u0 : v0, xor_mask);
        if (is_upper) u0 = r0; else v0 = r0;
        const double2 r1 = shfl_xor_d2(is_upper ? u1 : v1, xor_mask);
        if (is_upper) u1 = r1; else v1 = r1;
        const double2 root = __ldg(&root_table[tid >> t_2]);
        const double2 Vw0 = v0 * root;
        v0 = u0 - Vw0;
        u0 = u0 + Vw0;
        const double2 Vw1 = v1 * root;
        v1 = u1 - Vw1;
        u1 = u1 + Vw1;
    }
}

/**
 * Paired register-handoff inverse GPU-FFT for two independent N/2=512 complex
 * vectors (256 threads, sh0[512] and sh1[512]).
 * Reuses twiddle roots across both vectors in warp-local Stages 0..5 and runs
 * Radix-4 Stages 6+7 across both vectors in parallel with zero idle warps.
 */
__device__ __forceinline__ void GPUFFTInverse512PairFromRegs(
    double2* sh0, double2* sh1, const double2* __restrict__ root_table, int tid,
    double2 u0, double2 v0, double2 u1, double2 v1,
    double2& out0_lo, double2& out0_hi, double2& out1_lo, double2& out1_hi)
{
    int t_2 = 0;
    {
        const double2 root = __ldg(&root_table[tid]);
        const double2 s0 = u0 + v0;
        v0 = (u0 - v0) * root;
        u0 = s0;
        const double2 s1 = u1 + v1;
        v1 = (u1 - v1) * root;
        u1 = s1;
    }
#pragma unroll
    for (int xor_mask = 1; xor_mask <= 8; xor_mask <<= 1) {
        t_2 += 1;
        const bool is_upper = (tid & xor_mask) != 0;
        const double2 r0 = shfl_xor_d2(is_upper ? u0 : v0, xor_mask);
        if (is_upper) u0 = r0; else v0 = r0;
        const double2 r1 = shfl_xor_d2(is_upper ? u1 : v1, xor_mask);
        if (is_upper) u1 = r1; else v1 = r1;
        const double2 root = __ldg(&root_table[tid >> t_2]);
        const double2 s0 = u0 + v0;
        v0 = (u0 - v0) * root;
        u0 = s0;
        const double2 s1 = u1 + v1;
        v1 = (u1 - v1) * root;
        u1 = s1;
    }
    {
        const bool upper = (tid & 16) != 0;
        const double2 pu0 = shfl_xor_d2(u0, 16);
        const double2 pv0 = shfl_xor_d2(v0, 16);
        u0 = upper ? pv0 : u0;
        v0 = upper ? v0 : pu0;
        const double2 pu1 = shfl_xor_d2(u1, 16);
        const double2 pv1 = shfl_xor_d2(v1, 16);
        u1 = upper ? pv1 : u1;
        v1 = upper ? v1 : pu1;
    }
    {
        const double2 root = d_const_fft_inverse_root_512[tid >> 5];
        const double2 s0 = u0 + v0;
        v0 = (u0 - v0) * root;
        u0 = s0;
        const double2 s1 = u1 + v1;
        v1 = (u1 - v1) * root;
        u1 = s1;
    }
    const int addr32 = ((tid >> 5) << 5) + tid;
    sh0[addr32] = u0;
    sh0[addr32 + 32] = v0;
    sh1[addr32] = u1;
    sh1[addr32 + 32] = v1;
    __syncthreads();

    {
        double2* const my_sh = (tid < 128) ? sh0 : sh1;
        const int ltid = tid & 127;
        const int group = ltid >> 6;
        const int local = ltid & 63;
        const int base = group * 256 + local;
        const double2 a = my_sh[base];
        const double2 b = my_sh[base + 64];
        const double2 c = my_sh[base + 128];
        const double2 d = my_sh[base + 192];
        if (group == 0) {
            const double2 t0 = a + b;
            const double2 t1 = a - b;
            const double2 t2 = c + d;
            const double2 t3 = complex_mul_minus_i(c - d);
            my_sh[base] = t0 + t2;
            my_sh[base + 128] = t0 - t2;
            my_sh[base + 64] = t1 + t3;
            my_sh[base + 192] = t1 - t3;
        }
        else {
            constexpr double kSqrt1_2 = 0.70710678118654752440084436210485;
            const double2 t0 = a + b;
            const double2 ab = a - b;
            const double2 t2 = c + d;
            const double2 cd = c - d;
            const double2 t1 = {__dmul_rn(__dadd_rn(ab.x, ab.y), kSqrt1_2),
                                __dmul_rn(__dsub_rn(ab.y, ab.x), kSqrt1_2)};
            const double2 t3 = {__dmul_rn(__dsub_rn(cd.y, cd.x), kSqrt1_2),
                                __dmul_rn(__dsub_rn(-cd.x, cd.y), kSqrt1_2)};
            my_sh[base] = t0 + t2;
            my_sh[base + 128] = complex_mul_minus_i(t0 - t2);
            my_sh[base + 64] = t1 + t3;
            my_sh[base + 192] = complex_mul_minus_i(t1 - t3);
        }
    }
    __syncthreads();

    const double2 a0 = sh0[tid];
    const double2 b0 = sh0[tid + 256];
    out0_lo = a0 + b0;
    out0_hi = a0 - b0;
    const double2 a1 = sh1[tid];
    const double2 b1 = sh1[tid + 256];
    out1_lo = a1 + b1;
    out1_hi = a1 - b1;
}

/**
 * GPU-FFT Forward FFT for N/2=1024 complex elements
 * Uses 512 threads, Cooley-Tukey butterfly, 10 stages (log2(1024)=10)
 *
 * Radix-4 optimization: stages 0+1 and 2+3 each merged into radix-4
 * butterflies, eliminating two __syncthreads barriers.
 *
 * Sync pattern: 2 radix-4 stages + boundary (warp sync) + warp-local +
 * final sync = 3 block-wide syncs
 */
__device__ __forceinline__ void GPUFFTForward1024(
    double2* sh, const double2* __restrict__ root_table, int tid)
{
    // Radix-4 merge of stages 0+1 (strides 512+256, CT DIT)
    // 256 active threads out of 512, each handles 4 elements
    if (tid < 256) {
        double2 a = sh[tid];
        double2 b = sh[tid + 256];
        double2 c = sh[tid + 512];
        double2 d = sh[tid + 768];

        // Step 1: coarse stage (stride 512)
        // root_table[0] is exactly 1 + 0i.
        double2 a1 = a + c;
        double2 c1 = a - c;
        double2 b1 = b + d;
        double2 d1 = b - d;

        // Step 2: fine stage (stride 256)
        double2 b1w = b1;
        double2 d1w = complex_mul_i(d1);
        sh[tid] = a1 + b1w;
        sh[tid + 256] = a1 - b1w;
        sh[tid + 512] = c1 + d1w;
        sh[tid + 768] = c1 - d1w;
    }
    __syncthreads();

    // Radix-4 merge of stages 2+3 (strides 128+64, CT DIT)
    // 256 active threads, each handles 4 elements in groups of 256
    if (tid < 256) {
        int group = tid >> 6;  // 0..3
        int local = tid & 63;  // 0..63
        int base = group * 256 + local;

        double2 a = sh[base];
        double2 b = sh[base + 64];
        double2 c = sh[base + 128];
        double2 d = sh[base + 192];

        double2 w0 = __ldg(&root_table[group]);  // coarse (stride 128)
        double2 w1a =
            __ldg(&root_table[2 * group]);  // fine (stride 64), first pair
        double2 w1b =
            __ldg(&root_table[2 * group + 1]);  // fine (stride 64), second pair

        // Step 1: coarse stage (stride 128)
        double2 cw = c * w0;
        double2 dw = d * w0;
        double2 a1 = a + cw;
        double2 c1 = a - cw;
        double2 b1 = b + dw;
        double2 d1 = b - dw;

        // Step 2: fine stage (stride 64)
        double2 b1w = b1 * w1a;
        double2 d1w = d1 * w1b;
        sh[base] = a1 + b1w;
        sh[base + 64] = a1 - b1w;
        sh[base + 128] = c1 + d1w;
        sh[base + 192] = c1 - d1w;
    }
    __syncthreads();
    if (tid < 512) {
        // Boundary stage (stride 32): all 512 threads, followed by a warp exchange.
        {
            int in_shared_address = ((tid >> 5) << 5) + tid;
            double2 root = __ldg(&root_table[tid >> 5]);
            double2 U = sh[in_shared_address];
            double2 V = sh[in_shared_address + 32] * root;
            sh[in_shared_address] = U + V;
            sh[in_shared_address + 32] = U - V;
        }

        GPUFFTWarpSync();
        // Warp-local stages (stride 16..1): register-based with warp shuffle.
        {
            int t_2 = 4;
            int in_shared_address = ((tid >> 4) << 4) + tid;

            double2 reg_u = sh[in_shared_address];
            double2 reg_v = sh[in_shared_address + 16];

            // Stride 16: butterfly pair already in registers
            {
                double2 root = __ldg(&root_table[tid >> t_2]);
                double2 Vw = reg_v * root;
                reg_v = reg_u - Vw;
                reg_u = reg_u + Vw;
            }

            // Strides 8, 4, 2, 1: shuffle exchange then butterfly
#pragma unroll
            for (int xor_mask = 8; xor_mask >= 1; xor_mask >>= 1) {
                t_2 -= 1;
                bool is_upper = (tid & xor_mask) != 0;
                double2 to_send = is_upper ? reg_u : reg_v;
                double2 received = shfl_xor_d2(to_send, xor_mask);
                if (is_upper)
                    reg_u = received;
                else
                    reg_v = received;

                double2 root = __ldg(&root_table[tid >> t_2]);
                double2 Vw = reg_v * root;
                reg_v = reg_u - Vw;
                reg_u = reg_u + Vw;
            }

            GPUFFTWarpSync();
            sh[2 * tid] = reg_u;
            sh[2 * tid + 1] = reg_v;
        }
    }
    __syncthreads();
}

/**
 * GPU-FFT Inverse FFT for N/2=1024 complex elements
 * Uses 512 threads, Gentleman-Sande butterfly, 10 stages
 *
 * n_inverse (1/1024) is folded into the untwist table.
 *
 * Radix-4 optimization: stages 6+7 and 8+9 each merged into GS radix-4
 * butterflies, eliminating two __syncthreads barriers.
 *
 * Sync pattern: warp-local + boundary [sync] + radix-4 strides 64+128
 * [sync] + radix-4 strides 256+512 [sync] = 3 total syncs
 */
__device__ __forceinline__ void GPUFFTInverse1024(
    double2* sh, const double2* __restrict__ root_table, int tid)
{
    if (tid < 512) {
        int t_2 = 0;
        int t = 1;

        int in_shared_address = ((tid >> 0) << 0) + tid;

        // Warp-local stages (stride 1..16): register-based with warp shuffle.
        {
            double2 reg_u = sh[in_shared_address];
            double2 reg_v = sh[in_shared_address + t];

            // Stride 1: butterfly pair already in registers
            {
                double2 root = __ldg(&root_table[tid >> t_2]);
                double2 sum = reg_u + reg_v;
                reg_v = (reg_u - reg_v) * root;
                reg_u = sum;
            }

            // Strides 2, 4, 8, 16: shuffle exchange then butterfly
#pragma unroll
            for (int xor_mask = 1; xor_mask <= 8; xor_mask <<= 1) {
                t_2 += 1;
                bool is_upper = (tid & xor_mask) != 0;
                double2 to_send = is_upper ? reg_u : reg_v;
                double2 received = shfl_xor_d2(to_send, xor_mask);
                if (is_upper)
                    reg_u = received;
                else
                    reg_v = received;

                double2 root = __ldg(&root_table[tid >> t_2]);
                double2 sum = reg_u + reg_v;
                reg_v = (reg_u - reg_v) * root;
                reg_u = sum;
            }

            int wb_addr = ((tid >> 4) << 4) + tid;
            GPUFFTWarpSync();
            sh[wb_addr] = reg_u;
            sh[wb_addr + 16] = reg_v;
        }
        GPUFFTWarpSync();

        // Stage 5 (stride 32): reads data written by same-warp threads.
        {
            int in_shared_address = ((tid >> 5) << 5) + tid;
            double2 root = __ldg(&root_table[tid >> 5]);
            double2 u = sh[in_shared_address];
            double2 v = sh[in_shared_address + 32];
            sh[in_shared_address] = u + v;
            sh[in_shared_address + 32] = (u - v) * root;
        }
    }
    __syncthreads();

    // Radix-4 merge of stages 6+7 (strides 64+128, GS DIF)
    // 256 active threads out of 512, each handles 4 elements in groups of 256
    if (tid < 256) {
        int group = tid >> 6;  // 0..3
        int local = tid & 63;  // 0..63
        int base = group * 256 + local;

        double2 a = sh[base];
        double2 b = sh[base + 64];
        double2 c = sh[base + 128];
        double2 d = sh[base + 192];

        double2 w_s1 = __ldg(&root_table[2 * group]);  // stride 64, first pair
        double2 w_s2 =
            __ldg(&root_table[2 * group + 1]);     // stride 64, second pair
        double2 w_2s = __ldg(&root_table[group]);  // stride 128

        // Step 1: GS at stride 64
        double2 t0 = a + b;
        double2 t1 = (a - b) * w_s1;
        double2 t2 = c + d;
        double2 t3 = (c - d) * w_s2;

        // Step 2: GS at stride 128
        sh[base] = t0 + t2;
        sh[base + 128] = (t0 - t2) * w_2s;
        sh[base + 64] = t1 + t3;
        sh[base + 192] = (t1 - t3) * w_2s;
    }
    __syncthreads();

    // Radix-4 merge of stages 8+9 (strides 256+512, GS DIF)
    // 256 active threads, each handles 4 elements
    if (tid < 256) {
        double2 a = sh[tid];
        double2 b = sh[tid + 256];
        double2 c = sh[tid + 512];
        double2 d = sh[tid + 768];

        // Step 1: GS at stride 256
        double2 t0 = a + b;
        double2 t1 = a - b;  // root_table[0] is exactly 1 + 0i
        double2 t2 = c + d;
        double2 t3 = complex_mul_minus_i(c - d);

        // Step 2: GS at stride 512
        sh[tid] = t0 + t2;
        sh[tid + 512] = t0 - t2;
        sh[tid + 256] = t1 + t3;
        sh[tid + 768] = t1 - t3;
    }
    __syncthreads();
}

template <uint32_t N>
__host__ __device__ constexpr int GPUFFTSharedSyncCount()
{
    static_assert(N == 512 || N == 1024 || N == 2048,
                  "Unsupported GPU-FFT polynomial degree");
    return N == 512 ? 2 : 3;
}

template <uint32_t N>
__device__ __forceinline__ void GPUFFTForward(
    double2* sh, const double2* __restrict__ root_table, int tid)
{
    if constexpr (N == 512)
        GPUFFTForward256(sh, root_table, tid);
    else if constexpr (N == 1024)
        GPUFFTForward512(sh, root_table, tid);
    else if constexpr (N == 2048)
        GPUFFTForward1024(sh, root_table, tid);
    else
        static_assert(N == 512 || N == 1024 || N == 2048,
                      "Unsupported GPU-FFT polynomial degree");
}

template <uint32_t N>
__device__ __forceinline__ void GPUFFTInverse(
    double2* sh, const double2* __restrict__ root_table, int tid)
{
    if constexpr (N == 512)
        GPUFFTInverse256(sh, root_table, tid);
    else if constexpr (N == 1024)
        GPUFFTInverse512(sh, root_table, tid);
    else if constexpr (N == 2048)
        GPUFFTInverse1024(sh, root_table, tid);
    else
        static_assert(N == 512 || N == 1024 || N == 2048,
                      "Unsupported GPU-FFT polynomial degree");
}

#endif  // CUFHE_GPU_DEVICE_COMPILER

/**
 * CuGPUFFTHandler - handler for GPU-FFT library FFT
 *
 * Stores forward/inverse root tables and twist/untwist tables generated by
 * gpufft::FFNT<Float64>. Each table has N/2 = 512 complex (double2) entries.
 */
template <uint32_t length = TFHEpp::lvl1param::n, uint32_t Q_BITS = 32>
class CuGPUFFTHandler {
   public:
    static constexpr uint32_t kLength = length;
    static constexpr uint32_t kHalfLength = length >> 1;

    double2* forward_root_;  // N/2 forward roots (bit-reversed)
    double2* inverse_root_;  // N/2 inverse roots (bit-reversed)
    double2* twist_;         // N/2 twist factors
    double2* untwist_;       // N/2 untwist factors (scaled by n_inverse)

    __host__ __device__ CuGPUFFTHandler()
        : forward_root_(nullptr),
          inverse_root_(nullptr),
          twist_(nullptr),
          untwist_(nullptr)
    {
    }
    __host__ __device__ ~CuGPUFFTHandler() {}

    __host__ static void Create();
    __host__ static void CreateConstant() {}
    __host__ static void Destroy();
    __host__ void SetDevicePointers(int device_id);
};

template <uint32_t length = TFHEpp::lvl1param::n, uint32_t Q_BITS = 32>
using CuNTTHandler = CuGPUFFTHandler<length, Q_BITS>;

#else  // !USE_GPU_FFT (tfhe-rs FFT)

//=============================================================================
// tfhe-rs FFT mode
// (fft_negacyclic.cuh included above, outside namespace cufhe)
//=============================================================================

/**
 * CuFFTHandler - replacement for CuNTTHandler when using tfhe-rs negacyclic FFT
 *
 * The twiddle factors are stored in device memory (__device__ negtwiddles[])
 * rather than in handler-specific allocations, so the handler is mostly a
 * no-op placeholder to maintain API compatibility.
 */
template <uint32_t length = TFHEpp::lvl1param::n>
class CuFFTHandler {
   public:
    static constexpr uint32_t kLength = length;

    __host__ __device__ CuFFTHandler() {}
    __host__ __device__ ~CuFFTHandler() {}

    __host__ static void Create() {}
    __host__ static void CreateConstant() {}
    __host__ static void Destroy() {}
    __host__ void SetDevicePointers(int device_id) {}
};

template <uint32_t length = TFHEpp::lvl1param::n, uint32_t Q_BITS = 32>
using CuNTTHandler = CuFFTHandler<length>;

template <uint32_t N>
__host__ __device__ constexpr int TfheRsFFTSharedSyncCount()
{
    return 2 * HalfDegree<Degree<N> >::log2_degree - 7;
}

#endif  // USE_GPU_FFT

#else  // !USE_FFT

//=============================================================================
// NTT mode: use a modulus selected for each supported ring size
//=============================================================================

// Thread configuration for NTT
// N/2 threads, each handles 2 elements (e.g., 512 threads for N=1024)
constexpr uint32_t NTT_THREAD_UNITBIT = 1;

template <uint32_t length = TFHEpp::lvl1param::n, uint32_t Q_BITS = 32>
using CuNTTHandler = CuSmallNTTHandler<length, Q_BITS>;

// NTT storage follows the selected modulus: 32-bit for lvl1 and 64-bit for
// lvl02's Goldilocks prime. NTTValue remains the lvl1 API shorthand.
template <uint32_t N, uint32_t Q_BITS = 32>
using NTTValueFor = SmallNTTValueFor<N, Q_BITS>;
using NTTValue = NTTValueFor<TFHEpp::lvl1param::n>;

// The lvl02 low-LDS path requires register-resident accumulators to fit the
// R9700's per-workgroup LDS limit.  lvl01 does not require them for capacity,
// but benefits from avoiding an LDS read/write for every pointwise MAC.
// Block-binary lvl1 keeps coefficient-local sums in registers. The HIP
// low-LDS option also enables register accumulators for block-binary lvl02.
template <class P>
constexpr bool USE_REGISTER_NTT_ACCUM =
#if defined(CUFHE_REGISTER_NTT_ACCUM_PLATFORM)
#if defined(USE_BLOCK_BINARY)
    sizeof(typename P::T) == 4 || USE_LOW_LDS_BOOTSTRAP<P>;
#else
    P::n == TFHEpp::lvl1param::n || USE_LOW_LDS_BOOTSTRAP<P>;
#endif
#else
    USE_LOW_LDS_BOOTSTRAP<P>;
#endif

// Transform two decomposition digits (and both output components) per pass so
// the radix-4 NTT stages fill the whole block.  Requires the
// register-accumulator layout and a second N-element transform buffer.
template <class P>
constexpr bool USE_PAIRED_NTT =
#if (defined(USE_CUDA_PAIRED_NTT) && !defined(CUFHE_USE_HIP)) || defined(USE_HIP_PAIRED_NTT)
    sizeof(typename P::T) == 4 && P::n == TFHEpp::lvl1param::n &&
    USE_REGISTER_NTT_ACCUM<P> && P::k == 1 && P::lₐ == P::l &&
    P::Bgₐbit == P::Bgbit && (((P::k + 1) * P::l) % 2 == 0);
#else
    false;
#endif

// Stage two unchanged monomial polynomials for the Torus64 block-binary path.
template <class P>
constexpr bool USE_ASYNC_MONOMIALS64 =
#if defined(USE_HIP_MONOMIAL_STAGING)
    sizeof(typename P::T) == 8 && USE_REGISTER_NTT_ACCUM<P>;
#elif defined(USE_CUDA_ASYNC_MONOMIALS) && defined(CUFHE_PAIRED_NTT_MADD4) && \
    defined(USE_BLOCK_BINARY) && !defined(CUFHE_USE_HIP) && !defined(USE_KEY_BUNDLE)
    sizeof(typename P::T) == 8 && !USE_REGISTER_NTT_ACCUM<P>;
#else
    false;
#endif

// Eligible Goldilocks layout for paired decomposition rows. Callers choose
// staged large batches or unstaged raw binary gates; other paths keep their workspace.
template <class P>
constexpr bool USE_PAIRED_NTT64 =
#if defined(USE_HIP_PAIRED_NTT64)
    sizeof(typename P::T) == 8 && P::n == TFHEpp::lvl2param::n &&
    P::nbit >= 8 && (P::nbit - 6) % 2 == 0 && P::k == 2 &&
    P::lₐ == P::l && P::Bgₐbit == P::Bgbit;
#elif defined(USE_CUDA_PAIRED_NTT) && defined(USE_CUDA_WARP_TRANSFORM64) && !defined(CUFHE_USE_HIP)
    USE_ASYNC_MONOMIALS64<P> && P::n == TFHEpp::lvl2param::n &&
    P::nbit >= 8 && (P::nbit - 6) % 2 == 0 && P::k == 2 &&
    P::lₐ == P::l && P::Bgₐbit == P::Bgbit;
#else
    false;
#endif

// Shared memory size per gate: (k+2) * N field elements normally.  The
// register-accumulator path needs one N-element transform buffer plus
// extracted-TLWE scratch, with the larger determining the reusable prefix.
template <class P = TFHEpp::lvl1param>
constexpr uint32_t MEM4HOMGATE_WORK =
    (USE_PAIRED_NTT<P> || USE_PAIRED_NTT64<P> ? 2 : 1) * P::n * sizeof(NTTValueFor<P::n, sizeof(typename P::T) * 8>)
#if (defined(USE_CUDA_ASYNC_MONOMIALS) || defined(USE_HIP_MONOMIAL_STAGING)) && defined(CUFHE_PAIRED_NTT_MADD4) && defined(USE_BLOCK_BINARY)
    + (USE_PAIRED_NTT<P> ? 2 * P::n * sizeof(NTTValueFor<P::n, sizeof(typename P::T) * 8>) : 0)
#endif
    ;

template <class P = TFHEpp::lvl1param>
constexpr uint32_t MEM4HOMGATE_TLWE = (P::k * P::n + 1) * sizeof(typename P::T);

template <class P = TFHEpp::lvl1param, bool StageMonomials64 = false, bool PairUnstaged64 = false>
constexpr uint32_t MEM4HOMGATE =
    USE_REGISTER_NTT_ACCUM<P>
        ? ((MEM4HOMGATE_WORK<P> > MEM4HOMGATE_TLWE<P> ? MEM4HOMGATE_WORK<P>
                                                     : MEM4HOMGATE_TLWE<P>) +
           (StageMonomials64 && USE_ASYNC_MONOMIALS64<P> ? 2 * P::n * sizeof(NTTValueFor<P::n, sizeof(typename P::T) * 8>) : 0))
        : ((P::k + 2) + (StageMonomials64 && USE_ASYNC_MONOMIALS64<P> ? 2 : 0) +
           ((StageMonomials64 || PairUnstaged64) && USE_PAIRED_NTT64<P> ? 1 : 0)) * P::n *
              sizeof(NTTValueFor<P::n, sizeof(typename P::T) * 8>);

// Dynamic shared memory size for regular gates:
// NTT workspace + one TRLWE array placed after it
template <class P = TFHEpp::lvl1param, bool StageMonomials64 = false, bool PairUnstaged64 = false>
constexpr uint32_t MEM4HOMGATE_DYN =
    MEM4HOMGATE<P, StageMonomials64, PairUnstaged64> + (P::k + 1) * P::n * sizeof(typename P::T);

// Dynamic shared memory size for Mux/NMux gates.  The low-LDS path reuses one
// TRLWE array sequentially; the regular path keeps two arrays.
template <class P = TFHEpp::lvl1param>
constexpr uint32_t MEM4MUXGATE_DYN =
    MEM4HOMGATE<P> + (USE_LOW_LDS_BOOTSTRAP<P> ? 1 : 2) * (P::k + 1) * P::n *
                         sizeof(typename P::T);

// Number of threads for NTT (N/2 = 512 for N=1024)
template <class P = TFHEpp::lvl1param>
constexpr uint32_t NUM_THREAD4HOMGATE = P::n >> 1;

template <class P = TFHEpp::lvl1param>
constexpr bool USE_GPU_FFT_256_BLOCK_BINARY = false;

template <class P = TFHEpp::lvl1param>
constexpr uint32_t NUM_THREAD4BLOCKBINARY_GATE = NUM_THREAD4HOMGATE<P>;

template <class P = TFHEpp::lvl1param>
constexpr uint32_t MEM4HOMGATE_BINARY = MEM4HOMGATE<P, false, USE_PAIRED_NTT64<P>>;

template <class P = TFHEpp::lvl1param>
constexpr uint32_t MEM4HOMGATE_BINARY_DYN = MEM4HOMGATE_DYN<P, false, USE_PAIRED_NTT64<P>>;

#endif  // USE_FFT

// Generic external products keep one transform work array and k+1 output
// accumulators in shared memory. They do not use the register accumulators
// that let the fused bootstrap kernels reserve a smaller workspace.
template <class P>
constexpr uint32_t MEM4EXTERNALPRODUCT =
    (P::k + 2) *
#ifdef USE_FFT
    (P::n / 2) *
#else
    P::n *
#endif
    sizeof(NTTValueFor<P::n, sizeof(typename P::T) * 8>);

#if defined(USE_KEY_BUNDLE) || defined(USE_BLOCK_BINARY)
extern std::vector<NTTValue*> xai_ntt_devs;
extern std::vector<NTTValue*> one_trgsw_ntt_devs;
#ifdef USE_BLOCK_BINARY
extern __device__ NTTValue* block_xai_fft;
extern __device__ NTTValueFor<TFHEpp::lvl2param::n, 64>* block_xai_fft_lvl02;
#endif

void InitializeXaiNTT(const int gpuNum);
void InitializeOneTRGSWNTT(const int gpuNum);
void DeleteXaiNTT();
void DeleteOneTRGSWNTT();

// lvl02 (N=2048) key-bundle tables
extern std::vector<NTTValueFor<TFHEpp::lvl2param::n, 64>*> xai_ntt_devs_lvl02;
extern std::vector<NTTValueFor<TFHEpp::lvl2param::n, 64>*> one_trgsw_ntt_devs_lvl02;

void InitializeXaiNTT_lvl02(const int gpuNum);
void InitializeOneTRGSWNTT_lvl02(const int gpuNum);
void DeleteXaiNTT_lvl02();
void DeleteOneTRGSWNTT_lvl02();
#endif

}  // namespace cufhe
