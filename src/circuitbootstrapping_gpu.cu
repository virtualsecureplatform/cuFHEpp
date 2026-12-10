#include <include/gpu_runtime.cuh>

#include <cmath>
#include <cstdint>
#include <include/annihilate_gpu.cuh>
#include <include/bootstrap_gpu.cuh>
#include <include/circuitbootstrapping_gpu.cuh>
#include <include/error_gpu.cuh>
#include <include/gatebootstrapping_gpu.cuh>
#include <include/keyswitch_gpu.cuh>
#include <include/ntt_small_modulus.cuh>
#include <limits>
#include <tfhe/key.hpp>
#include <tfhe/trgsw.hpp>
#include <type_traits>
#include <vector>

namespace cufhe {

extern std::vector<NTTValue*> bk_ntts;
extern std::vector<NTTValueFor<TFHEpp::lvl2param::n, 64>*> bk_ntts_lvl02;
extern std::vector<CuNTTHandler<>*> ntt_handlers;
extern std::vector<CuNTTHandler<TFHEpp::lvl2param::n, 64>*> ntt_handlers_lvl02;

std::vector<NTTValueFor<TFHEpp::lvl1param::n>*> cbsk_ntts_lvl1;
std::vector<NTTValueFor<TFHEpp::lvl2param::n, 64>*> cbsk_ntts_lvl2;

namespace {

template <class P, class = void>
struct HasBlockBinaryDomain : std::false_type {};

template <class P>
struct HasBlockBinaryDomain<P, std::void_t<decltype(P::ell)>> : std::true_type {
};

__host__ __device__ constexpr uint32_t BitsNeeded(const uint32_t data)
{
    uint32_t value = data;
    uint32_t bits = 0;
    while (value != 0) {
        bits++;
        value >>= 1;
    }
    return bits;
}

template <class P>
constexpr bool is_lvl1_ring_v =
    P::n == TFHEpp::lvl1param::n &&
    sizeof(typename P::T) == sizeof(typename TFHEpp::lvl1param::T);

template <class P>
constexpr bool is_lvl2_ring_v =
    sizeof(typename P::T) == 8 &&
    sizeof(typename P::T) == sizeof(typename TFHEpp::lvl2param::T);

template <class P>
std::vector<NTTValueFor<P::n, sizeof(typename P::T) * 8>*>& CBswitchingKeyStorage()
{
    if constexpr (is_lvl1_ring_v<P>)
        return cbsk_ntts_lvl1;
    else if constexpr (is_lvl2_ring_v<P>)
        return cbsk_ntts_lvl2;
    else
        static_assert(is_lvl1_ring_v<P> || is_lvl2_ring_v<P>,
                      "Unsupported CB switching key ring");
}

template <class P>
CuNTTHandler<P::n, sizeof(typename P::T) * 8>* RingHandler(const int gpuNum)
{
    if constexpr (is_lvl1_ring_v<P>) {
        return reinterpret_cast<CuNTTHandler<P::n, sizeof(typename P::T) * 8>*>(ntt_handlers[gpuNum]);
    }
    else if constexpr (is_lvl2_ring_v<P>) {
        return reinterpret_cast<CuNTTHandler<P::n, sizeof(typename P::T) * 8>*>(
            ntt_handlers_lvl02[gpuNum]);
    }
    else {
        static_assert(is_lvl1_ring_v<P> || is_lvl2_ring_v<P>,
                      "Unsupported ring handler");
    }
}

template <class brP>
NTTValueFor<brP::targetP::n, sizeof(typename brP::targetP::T) * 8>* BootstrappingKeyStorage(const int gpuNum)
{
    if constexpr (sizeof(typename brP::targetP::T) == 8)
        return bk_ntts_lvl02[gpuNum];
    else
        return bk_ntts[gpuNum];
}

#ifdef USE_KEY_BUNDLE
template <class P>
NTTValueFor<P::n, sizeof(typename P::T) * 8>* OneTRGSWStorage(const int gpuNum)
{
    if constexpr (sizeof(typename P::T) == 8)
        return one_trgsw_ntt_devs_lvl02[gpuNum];
    else
        return one_trgsw_ntt_devs[gpuNum];
}

template <class P>
NTTValueFor<P::n, sizeof(typename P::T) * 8>* XaiStorage(const int gpuNum)
{
    if constexpr (sizeof(typename P::T) == 8)
        return xai_ntt_devs_lvl02[gpuNum];
    else
        return xai_ntt_devs[gpuNum];
}
#endif

template <class iksP>
typename iksP::targetP::T* KeySwitchingKeyStorage(const int gpuNum)
{
    if constexpr (sizeof(typename iksP::domainP::T) == 8)
        return reinterpret_cast<typename iksP::targetP::T*>(
            ksk_devs_lvl20[gpuNum]);
    else
        return reinterpret_cast<typename iksP::targetP::T*>(ksk_devs[gpuNum]);
}

template <class P>
__host__ __device__ constexpr uint32_t TRGSWRows()
{
    return P::k * P::lₐ * P::l̅ₐ + P::l * P::l̅;
}

template <class P>
__host__ __device__ constexpr size_t TRGSWFFTElements()
{
#if defined(USE_FFT)
    constexpr uint32_t transform_size = P::n / 2;
#else
    constexpr uint32_t transform_size = P::n;
#endif
    return static_cast<size_t>(TRGSWRows<P>()) * (P::k + 1) * transform_size;
}

template <class P>
constexpr size_t CBswitchingKeyElements()
{
    return static_cast<size_t>(P::k) * TRGSWFFTElements<P>();
}

template <class P>
__host__ __device__ constexpr size_t TRLWEElements()
{
    return static_cast<size_t>(P::k + 1) * P::n;
}

template <class P>
constexpr size_t TRGSWElements()
{
    return static_cast<size_t>(TRGSWRows<P>()) * TRLWEElements<P>();
}

template <class P>
constexpr bool USE_GPU_FFT_256_CB =
#if defined(USE_GPU_FFT) && !defined(CUFHE_USE_HIP)
    P::n == 1024;
#else
    false;
#endif

template <class P>
constexpr uint32_t NUM_THREAD4CB_EP =
    USE_GPU_FFT_256_CB<P> ? (P::n >> 2) : NUM_THREAD4HOMGATE<P>;

template <class P>
constexpr size_t MEM4CB_EP =
    USE_GPU_FFT_256_CB<P> ? ((P::n / 2) * sizeof(double2))
                          : size_t(MEM4EXTERNALPRODUCT<P>);

template <class brP>
constexpr bool USE_CB_BLOCK_BINARY =
#ifdef USE_BLOCK_BINARY
    HasBlockBinaryDomain<typename brP::domainP>::value;
#else
    false;
#endif

template <class brP>
constexpr uint32_t NUM_THREAD4CB_BR =
    USE_CB_BLOCK_BINARY<brP>
        ? NUM_THREAD4BLOCKBINARY_GATE<typename brP::targetP>
        : NUM_THREAD4HOMGATE<typename brP::targetP>;

template <class brP>
constexpr size_t MEM4CB_BR_WORK =
    USE_CB_BLOCK_BINARY<brP>
        ? size_t(MEM4HOMGATE_BINARY<typename brP::targetP>)
        : size_t(MEM4HOMGATE<typename brP::targetP>);

template <class brP>
constexpr size_t MEM4CB_BR_DYN =
    MEM4CB_BR_WORK<brP> +
    static_cast<size_t>(brP::targetP::k + 1) * brP::targetP::n *
        sizeof(typename brP::targetP::T);

template <class P, bool IsNonce>
__device__ constexpr typename P::T ExternalProductOffset()
{
    constexpr uint32_t levels = IsNonce ? P::lₐ : P::l;
    constexpr uint32_t bgbit = IsNonce ? P::Bgₐbit : P::Bgbit;
    constexpr typename P::T bg = IsNonce ? P::Bgₐ : P::Bg;
    typename P::T offset = 0;
    for (uint32_t i = 1; i <= levels; i++)
        offset += (bg / 2) *
                  (static_cast<typename P::T>(1)
                   << (std::numeric_limits<typename P::T>::digits - i * bgbit));
    return offset;
}

}  // namespace

#if defined(USE_FFT)
template <class P>
__global__ void __TRGSWPolynomialToFFT__(NTTValueFor<P::n, sizeof(typename P::T) * 8>* const out,
                                         const typename P::T* const in,
                                         CuNTTHandler<P::n, sizeof(typename P::T) * 8> ntt)
{
    constexpr uint32_t N = P::n;
    constexpr uint32_t half_n = N / 2;
#ifdef USE_GPU_FFT
    constexpr uint32_t fft_threads = half_n >> 1;
#else
    constexpr uint32_t fft_threads = half_n / (Degree<N>::opt / 2);
#endif
    __shared__ double2 sh_fft[half_n];

    const uint32_t tid = ThisThreadRankInBlock();
    const size_t row = blockIdx.x;
    const size_t in_index = row * N;
    const size_t out_index = row * half_n;
    constexpr double norm =
        1.0 /
        static_cast<double>(
            1ULL << (std::numeric_limits<typename P::T>::digits / 2)) /
        static_cast<double>(
            1ULL << (std::numeric_limits<typename P::T>::digits -
                     std::numeric_limits<typename P::T>::digits / 2));

    if (tid < half_n) {
        const double re =
            static_cast<double>(static_cast<std::make_signed_t<typename P::T>>(
                in[in_index + tid])) *
            norm;
        const double im =
            static_cast<double>(static_cast<std::make_signed_t<typename P::T>>(
                in[in_index + tid + half_n])) *
            norm;
        NTTValueFor<P::n, sizeof(typename P::T) * 8> folded = {re, im};
#ifdef USE_GPU_FFT
        folded *= __ldg(&ntt.twist_[tid]);
#endif
        sh_fft[tid] = folded;
    }
    __syncthreads();

    if (tid < fft_threads || cufhe::GPUFFTAllThreads) {
#ifdef USE_GPU_FFT
        GPUFFTForward<N>(sh_fft, ntt.forward_root_, tid);
#else
        NSMFFT_direct<HalfDegree<Degree<N>>>(sh_fft);
#endif
    }
    else {
#ifdef USE_GPU_FFT
        for (int s = 0; s < GPUFFTSharedSyncCount<N>(); s++) __syncthreads();
#else
        for (int s = 0; s < TfheRsFFTSharedSyncCount<N>(); s++) __syncthreads();
#endif
    }

    if constexpr (USE_GPU_FFT_256_CB<P>) {
        constexpr uint32_t quarter_n = half_n >> 1;
        if (tid < quarter_n) {
            out[out_index + tid] = sh_fft[2 * tid];
            out[out_index + quarter_n + tid] = sh_fft[2 * tid + 1];
        }
    }
    else {
        if (tid < half_n) out[out_index + tid] = sh_fft[tid];
    }
}
#else
template <class P>
__global__ void __TRGSWPolynomialToNTT__(NTTValueFor<P::n, sizeof(typename P::T) * 8>* const out,
                                         const typename P::T* const in,
                                         CuNTTHandler<P::n, sizeof(typename P::T) * 8> ntt)
{
    constexpr uint32_t N = P::n;
    constexpr uint32_t num_threads = N / 2;
    __shared__ NTTValueFor<P::n, sizeof(typename P::T) * 8> sh_ntt[N];

    const uint32_t tid = ThisThreadRankInBlock();
    const size_t row = blockIdx.x;
    const size_t row_offset = row * N;

    if (tid < num_threads) {
#pragma unroll
        for (int e = 0; e < 2; e++) {
            const uint32_t i = tid + e * num_threads;
            sh_ntt[i] = torus_to_ntt_mod<N, sizeof(typename P::T) * 8>(in[row_offset + i]);
        }
    }
    __syncthreads();

    if (tid < num_threads) {
        SmallForwardNTT<P::nbit, sizeof(typename P::T) * 8>(sh_ntt, ntt.forward_root_, tid);
    }
    else {
        for (int s = 0; s < SmallForwardNTTSyncCount<N>(); s++) __syncthreads();
    }

    if (tid < num_threads) {
#pragma unroll
        for (int e = 0; e < 2; e++) {
            const uint32_t i = tid + e * num_threads;
            out[row_offset + i] = sh_ntt[i];
        }
    }
}
#endif  // USE_FFT

template <class P, uint32_t num_out>
__device__ inline typename P::T CBGadgetHalfValue(const uint32_t digit)
{
    if constexpr (num_out == P::l) {
        return static_cast<typename P::T>(1)
               << (std::numeric_limits<typename P::T>::digits -
                   (digit + 1) * P::Bgbit - 1);
    }
    else {
        static_assert(num_out == P::l + P::lₐ);
        if (digit < P::l)
            return static_cast<typename P::T>(1)
                   << (std::numeric_limits<typename P::T>::digits -
                       (digit + 1) * P::Bgbit - 1);
        if (digit < P::l + P::lₐ)
            return static_cast<typename P::T>(1)
                   << (std::numeric_limits<typename P::T>::digits -
                       (digit - P::l + 1) * P::Bgₐbit - 1);
        return 0;
    }
}

template <class P, uint32_t num_out>
__device__ inline typename P::T CBTestVectorValue(const uint32_t index)
{
    constexpr uint32_t bitwidth = BitsNeeded(num_out - 1);
    constexpr uint32_t mask = (1U << bitwidth) - 1;
    const uint32_t digit = index & mask;
    return CBGadgetHalfValue<P, num_out>(digit);
}

template <class P, uint32_t num_out>
__device__ inline typename P::T RotatedCBTestVectorValue(
    const uint32_t index, const uint32_t exponent)
{
    constexpr uint32_t N = P::n;
    if (exponent == 0 || exponent == 2 * N)
        return CBTestVectorValue<P, num_out>(index);
    if (exponent < N) {
        const uint32_t src = (index - exponent) & (N - 1);
        const typename P::T value = CBTestVectorValue<P, num_out>(src);
        return index < exponent ? -value : value;
    }

    const uint32_t shifted = exponent - N;
    const uint32_t src = (index - shifted) & (N - 1);
    const typename P::T value = CBTestVectorValue<P, num_out>(src);
    return index < shifted ? value : -value;
}

template <class brP, uint32_t num_out>
__device__ inline uint32_t CBModSwitch(const typename brP::domainP::T value)
{
    constexpr uint32_t bitwidth = BitsNeeded(num_out - 1);
    return (value >> (std::numeric_limits<typename brP::domainP::T>::digits -
                      1 - brP::targetP::nbit + bitwidth))
           << bitwidth;
}

template <class brP, uint32_t num_out>
__global__ __launch_bounds__(
    NUM_THREAD4CB_BR<brP>,
    MIN_BLOCKS4HOMGATE<typename brP::targetP>)
void __BlindRotateCBKernel__(typename brP::targetP::T* const out,
                             const typename brP::domainP::T* const in,
                             const NTTValueFor<brP::targetP::n, sizeof(typename brP::targetP::T) * 8>* const
                                 bk,
#ifdef USE_KEY_BUNDLE
                             const NTTValueFor<brP::targetP::n, sizeof(typename brP::targetP::T) * 8>* const
                                 one_trgsw_ntt,
                             const NTTValueFor<brP::targetP::n, sizeof(typename brP::targetP::T) * 8>* const
                                 xai_ntt,
#endif
                             const CuNTTHandler<brP::targetP::n, sizeof(typename brP::targetP::T) * 8>
                                 ntt)
{
    using targetP = typename brP::targetP;
    const uint32_t tid = ThisThreadRankInBlock();
    constexpr uint32_t N = targetP::n;
    constexpr uint32_t total = (targetP::k + 1) * N;
    const uint32_t bdim = ThisBlockSize();
    constexpr typename brP::domainP::T roundoffset =
        static_cast<typename brP::domainP::T>(1)
        << (std::numeric_limits<typename brP::domainP::T>::digits - 2 -
            targetP::nbit + BitsNeeded(num_out - 1));
    constexpr uint32_t mod_shift =
        std::numeric_limits<typename brP::domainP::T>::digits - 1 -
        targetP::nbit;
    constexpr uint32_t input_count = brP::domainP::k * brP::domainP::n;
    using DomainT = typename brP::domainP::T;
    using SignedDomainT = std::make_signed_t<typename brP::domainP::T>;
    __shared__ DomainT residual[NUM_THREAD4CB_BR<brP>];

    DomainT local_residual = 0;
    for (uint32_t i = tid; i < input_count; i += bdim) {
        const uint32_t moded = CBModSwitch<brP, num_out>(in[i] + roundoffset);
        const typename brP::domainP::T rounded =
            static_cast<typename brP::domainP::T>(moded << mod_shift);
        local_residual += static_cast<SignedDomainT>(in[i] - rounded);
    }
    residual[tid] = local_residual;
    __syncthreads();
    for (uint32_t stride = bdim >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) residual[tid] += residual[tid + stride];
        __syncthreads();
    }

    extern __shared__ __align__(16) unsigned char dynamic_shared[];
    auto* const sh_acc_ntt =
        reinterpret_cast<NTTValueFor<brP::targetP::n, sizeof(typename brP::targetP::T) * 8>*>(dynamic_shared);
    typename targetP::T* const trlwe =
        reinterpret_cast<typename targetP::T*>(dynamic_shared + MEM4CB_BR_WORK<brP>);

    const typename brP::domainP::T corrected_b =
        static_cast<typename brP::domainP::T>(
            in[brP::domainP::k * brP::domainP::n] -
            static_cast<SignedDomainT>(residual[0]) / 2 + roundoffset);
    const uint32_t bbar = 2 * N - CBModSwitch<brP, num_out>(corrected_b);
    for (uint32_t i = tid; i < total; i += bdim) {
        const uint32_t k_idx = i >> targetP::nbit;
        const uint32_t n = i & (N - 1);
        trlwe[i] = k_idx == targetP::k
                       ? RotatedCBTestVectorValue<targetP, num_out>(n, bbar)
                       : 0;
    }
    __syncthreads();

#ifdef USE_BLOCK_BINARY
    if constexpr (HasBlockBinaryDomain<typename brP::domainP>::value) {
        constexpr uint32_t blocks = input_count / brP::domainP::ell;
        for (uint32_t block = 0; block < blocks; block++) {
            uint32_t bara[brP::domainP::ell];
#pragma unroll
            for (uint32_t offset = 0; offset < brP::domainP::ell; offset++)
                bara[offset] = CBModSwitch<brP, num_out>(
                    in[block * brP::domainP::ell + offset] + roundoffset);
#ifdef USE_FFT
            AccumulateBlockBinary<brP, USE_GPU_FFT_256_BLOCK_BINARY<targetP>>(
                trlwe, sh_acc_ntt, block, bara, bk, ntt);
#else
            AccumulateBlockBinary<brP, false, USE_PAIRED_NTT64<targetP>, true, 2>(
                trlwe, sh_acc_ntt, block, bara, bk, ntt);
#endif
        }
    }
    else {
#ifdef USE_FFT
        constexpr size_t trgsw_size = BootstrappingTRGSWRows<targetP> *
                                      (targetP::k + 1) * (targetP::n / 2);
#else
        constexpr size_t trgsw_size =
            BootstrappingTRGSWRows<targetP> * (targetP::k + 1) * targetP::n;
#endif
        for (uint32_t i = 0; i < input_count; i++) {
            const uint32_t abar =
                CBModSwitch<brP, num_out>(in[i] + roundoffset);
            if (abar != 0)
                Accumulate<brP>(trlwe, sh_acc_ntt, abar, bk + i * trgsw_size,
                                ntt);
        }
    }
#elif defined(USE_KEY_BUNDLE)
    constexpr uint32_t num_pairs =
        brP::domainP::k * brP::domainP::n / brP::Addends;
#ifdef USE_FFT
    constexpr size_t trgsw_size =
        BootstrappingTRGSWRows<targetP> * (targetP::k + 1) * (targetP::n / 2);
#else
    constexpr size_t trgsw_size =
        BootstrappingTRGSWRows<targetP> * (targetP::k + 1) * targetP::n;
#endif
    for (uint32_t i = 0; i < num_pairs; i++) {
        const uint32_t bara0 =
            CBModSwitch<brP, num_out>(in[2 * i] + roundoffset);
        const uint32_t bara1 =
            CBModSwitch<brP, num_out>(in[2 * i + 1] + roundoffset);
        const NTTValueFor<brP::targetP::n, sizeof(typename brP::targetP::T) * 8>* const bk0 = bk + i * 3 * trgsw_size;
        const NTTValueFor<brP::targetP::n, sizeof(typename brP::targetP::T) * 8>* const bk1 =
            bk + (i * 3 + 1) * trgsw_size;
        const NTTValueFor<brP::targetP::n, sizeof(typename brP::targetP::T) * 8>* const bk2 =
            bk + (i * 3 + 2) * trgsw_size;
        AccumulateKeyBundle<brP>(trlwe, sh_acc_ntt, bara0, bara1, bk0, bk1, bk2,
                                 one_trgsw_ntt, xai_ntt, ntt);
    }
#else
#ifdef USE_FFT
    constexpr size_t trgsw_size =
        BootstrappingTRGSWRows<targetP> * (targetP::k + 1) * (targetP::n / 2);
#else
    constexpr size_t trgsw_size =
        BootstrappingTRGSWRows<targetP> * (targetP::k + 1) * targetP::n;
#endif
    for (uint32_t i = 0; i < brP::domainP::k * brP::domainP::n; i++) {
        const uint32_t abar = CBModSwitch<brP, num_out>(in[i] + roundoffset);
        if (abar == 0) continue;
        Accumulate<brP>(trlwe, sh_acc_ntt, abar, bk + i * trgsw_size, ntt);
    }
#endif

    for (uint32_t i = tid; i < total; i += bdim) out[i] = trlwe[i];
}

template <class brP, uint32_t num_out>
__global__ __launch_bounds__(
    NUM_THREAD4CB_BR<brP>,
    MIN_BLOCKS4HOMGATE<typename brP::targetP>)
void __BlindRotateCBBatchKernel__(typename brP::targetP::T* const out,
                                  const size_t out_stride,
                                  const typename brP::domainP::T* const in,
                                  const size_t in_stride,
                                  const NTTValueFor<
                                      brP::targetP::n, sizeof(typename brP::targetP::T) * 8>* const bk,
#ifdef USE_KEY_BUNDLE
                                  const NTTValueFor<
                                      brP::targetP::n, sizeof(typename brP::targetP::T) * 8>* const
                                      one_trgsw_ntt,
                                  const NTTValueFor<
                                      brP::targetP::n, sizeof(typename brP::targetP::T) * 8>* const
                                      xai_ntt,
#endif
                                  const CuNTTHandler<brP::targetP::n, sizeof(typename brP::targetP::T) * 8>
                                      ntt,
                                  const size_t batch_count)
{
    using targetP = typename brP::targetP;
    const size_t batch = blockIdx.x;
    if (batch >= batch_count) return;

    typename targetP::T* const batch_out = out + batch * out_stride;
    const typename brP::domainP::T* const batch_in = in + batch * in_stride;
    const uint32_t tid = ThisThreadRankInBlock();
    constexpr uint32_t N = targetP::n;
    constexpr uint32_t total = (targetP::k + 1) * N;
    const uint32_t bdim = ThisBlockSize();
    constexpr typename brP::domainP::T roundoffset =
        static_cast<typename brP::domainP::T>(1)
        << (std::numeric_limits<typename brP::domainP::T>::digits - 2 -
            targetP::nbit + BitsNeeded(num_out - 1));
    constexpr uint32_t mod_shift =
        std::numeric_limits<typename brP::domainP::T>::digits - 1 -
        targetP::nbit;
    constexpr uint32_t input_count = brP::domainP::k * brP::domainP::n;
    using DomainT = typename brP::domainP::T;
    using SignedDomainT = std::make_signed_t<typename brP::domainP::T>;
    __shared__ DomainT residual[NUM_THREAD4CB_BR<brP>];

    DomainT local_residual = 0;
    for (uint32_t i = tid; i < input_count; i += bdim) {
        const uint32_t moded =
            CBModSwitch<brP, num_out>(batch_in[i] + roundoffset);
        const typename brP::domainP::T rounded =
            static_cast<typename brP::domainP::T>(moded << mod_shift);
        local_residual += static_cast<SignedDomainT>(batch_in[i] - rounded);
    }
    residual[tid] = local_residual;
    __syncthreads();
    for (uint32_t stride = bdim >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) residual[tid] += residual[tid + stride];
        __syncthreads();
    }

    extern __shared__ __align__(16) unsigned char dynamic_shared[];
    auto* const sh_acc_ntt =
        reinterpret_cast<NTTValueFor<brP::targetP::n, sizeof(typename brP::targetP::T) * 8>*>(dynamic_shared);
    typename targetP::T* const trlwe =
        reinterpret_cast<typename targetP::T*>(dynamic_shared + MEM4CB_BR_WORK<brP>);

    const typename brP::domainP::T corrected_b =
        static_cast<typename brP::domainP::T>(
            batch_in[brP::domainP::k * brP::domainP::n] -
            static_cast<SignedDomainT>(residual[0]) / 2 + roundoffset);
    const uint32_t bbar = 2 * N - CBModSwitch<brP, num_out>(corrected_b);
    for (uint32_t i = tid; i < total; i += bdim) {
        const uint32_t k_idx = i >> targetP::nbit;
        const uint32_t n = i & (N - 1);
        trlwe[i] = k_idx == targetP::k
                       ? RotatedCBTestVectorValue<targetP, num_out>(n, bbar)
                       : 0;
    }
    __syncthreads();

#ifdef USE_BLOCK_BINARY
    if constexpr (HasBlockBinaryDomain<typename brP::domainP>::value) {
        constexpr uint32_t blocks = input_count / brP::domainP::ell;
        for (uint32_t block = 0; block < blocks; block++) {
            uint32_t bara[brP::domainP::ell];
#pragma unroll
            for (uint32_t offset = 0; offset < brP::domainP::ell; offset++)
                bara[offset] = CBModSwitch<brP, num_out>(
                    batch_in[block * brP::domainP::ell + offset] +
                    roundoffset);
#ifdef USE_FFT
            AccumulateBlockBinary<brP, USE_GPU_FFT_256_BLOCK_BINARY<targetP>>(
                trlwe, sh_acc_ntt, block, bara, bk, ntt);
#else
            AccumulateBlockBinary<brP, false, USE_PAIRED_NTT64<targetP>, true, 2>(
                trlwe, sh_acc_ntt, block, bara, bk, ntt);
#endif
        }
    }
    else {
#ifdef USE_FFT
        constexpr size_t trgsw_size = BootstrappingTRGSWRows<targetP> *
                                      (targetP::k + 1) * (targetP::n / 2);
#else
        constexpr size_t trgsw_size =
            BootstrappingTRGSWRows<targetP> * (targetP::k + 1) * targetP::n;
#endif
        for (uint32_t i = 0; i < input_count; i++) {
            const uint32_t abar =
                CBModSwitch<brP, num_out>(batch_in[i] + roundoffset);
            if (abar != 0)
                Accumulate<brP>(trlwe, sh_acc_ntt, abar,
                                bk + i * trgsw_size, ntt);
        }
    }
#elif defined(USE_KEY_BUNDLE)
    constexpr uint32_t num_pairs =
        brP::domainP::k * brP::domainP::n / brP::Addends;
#ifdef USE_FFT
    constexpr size_t trgsw_size =
        BootstrappingTRGSWRows<targetP> * (targetP::k + 1) * (targetP::n / 2);
#else
    constexpr size_t trgsw_size =
        BootstrappingTRGSWRows<targetP> * (targetP::k + 1) * targetP::n;
#endif
    for (uint32_t i = 0; i < num_pairs; i++) {
        const uint32_t bara0 =
            CBModSwitch<brP, num_out>(batch_in[2 * i] + roundoffset);
        const uint32_t bara1 =
            CBModSwitch<brP, num_out>(batch_in[2 * i + 1] + roundoffset);
        const NTTValueFor<brP::targetP::n, sizeof(typename brP::targetP::T) * 8>* const bk0 = bk + i * 3 * trgsw_size;
        const NTTValueFor<brP::targetP::n, sizeof(typename brP::targetP::T) * 8>* const bk1 =
            bk + (i * 3 + 1) * trgsw_size;
        const NTTValueFor<brP::targetP::n, sizeof(typename brP::targetP::T) * 8>* const bk2 =
            bk + (i * 3 + 2) * trgsw_size;
        AccumulateKeyBundle<brP>(trlwe, sh_acc_ntt, bara0, bara1, bk0, bk1,
                                 bk2, one_trgsw_ntt, xai_ntt, ntt);
    }
#else
#ifdef USE_FFT
    constexpr size_t trgsw_size =
        BootstrappingTRGSWRows<targetP> * (targetP::k + 1) * (targetP::n / 2);
#else
    constexpr size_t trgsw_size =
        BootstrappingTRGSWRows<targetP> * (targetP::k + 1) * targetP::n;
#endif
    for (uint32_t i = 0; i < brP::domainP::k * brP::domainP::n; i++) {
        const uint32_t abar =
            CBModSwitch<brP, num_out>(batch_in[i] + roundoffset);
        if (abar == 0) continue;
        Accumulate<brP>(trlwe, sh_acc_ntt, abar, bk + i * trgsw_size, ntt);
    }
#endif

    for (uint32_t i = tid; i < total; i += bdim) batch_out[i] = trlwe[i];
}

template <class P, uint32_t num_out>
__device__ inline typename P::T SampleExtractValue(
    const typename P::T* const trlwe, const uint32_t index,
    const uint32_t tlwe_index)
{
    constexpr uint32_t N = P::n;
    if (tlwe_index == P::k * N) return trlwe[P::k * N + index];
    const uint32_t k_idx = tlwe_index >> P::nbit;
    const uint32_t n = tlwe_index & (N - 1);
    return n <= index ? trlwe[k_idx * N + index - n]
                      : -trlwe[k_idx * N + N + index - n];
}

template <class P, uint32_t num_out>
__global__ void __InvSampleExtractCBKernel__(typename P::T* const out,
                                             const typename P::T* const acc)
{
    const uint32_t digit = blockIdx.x;
    const uint32_t tid = ThisThreadRankInBlock();
    const uint32_t bdim = ThisBlockSize();
    constexpr uint32_t N = P::n;
    constexpr size_t trlwe_elems = TRLWEElements<P>();
    typename P::T* const trlwe = out + static_cast<size_t>(digit) * trlwe_elems;

    for (uint32_t i = tid; i < trlwe_elems; i += bdim) {
        const uint32_t k_idx = i >> P::nbit;
        const uint32_t n = i & (N - 1);
        if (k_idx < P::k) {
            if (n == 0)
                trlwe[i] =
                    SampleExtractValue<P, num_out>(acc, digit, k_idx * N);
            else
                trlwe[i] = -SampleExtractValue<P, num_out>(acc, digit,
                                                           k_idx * N + (N - n));
        }
        else {
            if (n == 0) {
                const typename P::T offset =
                    CBGadgetHalfValue<P, num_out>(digit);
                trlwe[i] = acc[P::k * N + digit] + offset;
            }
            else {
                trlwe[i] = 0;
            }
        }
    }
}

template <class P, uint32_t num_out>
__global__ void __InvSampleExtractCBBatchKernel__(
    typename P::T* const out, const size_t out_stride,
    const typename P::T* const acc, const size_t acc_stride,
    const size_t batch_count)
{
    const uint32_t digit = blockIdx.x;
    const size_t batch = blockIdx.y;
    if (batch >= batch_count) return;

    const uint32_t tid = ThisThreadRankInBlock();
    const uint32_t bdim = ThisBlockSize();
    constexpr uint32_t N = P::n;
    constexpr size_t trlwe_elems = TRLWEElements<P>();
    typename P::T* const trlwe =
        out + batch * out_stride + static_cast<size_t>(digit) * trlwe_elems;
    const typename P::T* const batch_acc = acc + batch * acc_stride;

    for (uint32_t i = tid; i < trlwe_elems; i += bdim) {
        const uint32_t k_idx = i >> P::nbit;
        const uint32_t n = i & (N - 1);
        if (k_idx < P::k) {
            if (n == 0)
                trlwe[i] =
                    SampleExtractValue<P, num_out>(batch_acc, digit, k_idx * N);
            else
                trlwe[i] = -SampleExtractValue<P, num_out>(batch_acc, digit,
                                                           k_idx * N + (N - n));
        }
        else {
            if (n == 0) {
                const typename P::T offset =
                    CBGadgetHalfValue<P, num_out>(digit);
                trlwe[i] = batch_acc[P::k * N + digit] + offset;
            }
            else {
                trlwe[i] = 0;
            }
        }
    }
}

#if defined(USE_FFT)
template <class P>
__device__ inline typename P::T CBTorusFromDouble(const double value)
{
    if constexpr (sizeof(typename P::T) == 4) {
        return static_cast<typename P::T>(
            static_cast<int32_t>(llrint(value * 4294967296.0)));
    }
    else {
        return static_cast<typename P::T>(
            double_to_torus64(value * 18446744073709551616.0));
    }
}
#else
template <class P>
__device__ inline typename P::T CBTorusFromNTT(const NTTValueFor<P::n, sizeof(typename P::T) * 8> value)
{
    if constexpr (sizeof(typename P::T) == 8) {
        return static_cast<typename P::T>(ntt_mod_to_torus64<P::n, sizeof(typename P::T) * 8>(value));
    }
    else {
        return static_cast<typename P::T>(ntt_mod_to_torus32<P::n, sizeof(typename P::T) * 8>(value));
    }
}
#endif

#if defined(USE_FFT)
template <class P>
__device__ inline void ExternalProductTRLWE_TRGSWFFT(
    typename P::T* const out, const typename P::T* const in,
    const NTTValueFor<P::n, sizeof(typename P::T) * 8>* const trgswfft,
    NTTValueFor<P::n, sizeof(typename P::T) * 8>* const sh_acc_ntt, const CuNTTHandler<P::n, sizeof(typename P::T) * 8> ntt)
{
    const uint32_t tid = ThisThreadRankInBlock();
    constexpr uint32_t N = P::n;
    constexpr uint32_t half_n = N / 2;

    if constexpr (USE_GPU_FFT_256_CB<P>) {
        using T = typename P::T;
        constexpr uint32_t quarter_n = half_n >> 1;
        double2* const sh_fft = sh_acc_ntt;
        double2 acc_u[P::k + 1];
        double2 acc_v[P::k + 1];
#pragma unroll
        for (uint32_t out_k = 0; out_k <= P::k; ++out_k) {
            acc_u[out_k] = {0.0, 0.0};
            acc_v[out_k] = {0.0, 0.0};
        }
        const double2 tw_lo = __ldg(&ntt.twist_[tid]);
        const double2 tw_hi = __ldg(&ntt.twist_[tid + quarter_n]);

        for (uint32_t part = 0; part <= P::k; ++part) {
            const bool nonce = part < P::k;
            const uint32_t levels = nonce ? P::lₐ : P::l;
            const uint32_t bgbit = nonce ? P::Bgₐbit : P::Bgbit;
            const T offset = nonce ? ExternalProductOffset<P, true>()
                                   : ExternalProductOffset<P, false>();
            const int remaining_bits =
                std::numeric_limits<T>::digits - levels * bgbit;
            const T roundoffset =
                remaining_bits > 0 ? (static_cast<T>(1) << (remaining_bits - 1))
                                   : static_cast<T>(0);
            const T total_offset = offset + roundoffset;
            const T decomp_mask = (static_cast<T>(1) << bgbit) - 1;
            const T decomp_half = static_cast<T>(1) << (bgbit - 1);

            const T t0 = __ldg(&in[part * N + tid]) + total_offset;
            const T t1 = __ldg(&in[part * N + tid + half_n]) + total_offset;
            const T t2 = __ldg(&in[part * N + tid + quarter_n]) + total_offset;
            const T t3 =
                __ldg(&in[part * N + tid + quarter_n + half_n]) + total_offset;

            for (uint32_t digit = 0; digit < levels; ++digit) {
                const uint32_t shift =
                    std::numeric_limits<T>::digits - (digit + 1) * bgbit;
                const int32_t d0 =
                    static_cast<int32_t>(((t0 >> shift) & decomp_mask) -
                                         decomp_half);
                const int32_t d1 =
                    static_cast<int32_t>(((t1 >> shift) & decomp_mask) -
                                         decomp_half);
                const int32_t d2 =
                    static_cast<int32_t>(((t2 >> shift) & decomp_mask) -
                                         decomp_half);
                const int32_t d3 =
                    static_cast<int32_t>(((t3 >> shift) & decomp_mask) -
                                         decomp_half);
                const double2 tw0 =
                    double2{static_cast<double>(d0), static_cast<double>(d1)} *
                    tw_lo;
                const double2 tw1 =
                    double2{static_cast<double>(d2), static_cast<double>(d3)} *
                    tw_hi;
                sh_fft[tid] = tw0 + tw1;
                sh_fft[tid + quarter_n] = tw0 - tw1;
                __syncthreads();

                double2 reg_u, reg_v;
                GPUFFTForward512ToRegs(sh_fft, ntt.forward_root_, tid, reg_u,
                                       reg_v);

                const uint32_t row =
                    nonce ? part * P::lₐ + digit : P::k * P::lₐ + digit;
#pragma unroll
                for (uint32_t out_k = 0; out_k <= P::k; ++out_k) {
                    const size_t key_base =
                        (static_cast<size_t>(row) * (P::k + 1) + out_k) *
                            half_n +
                        tid;
                    complex_madd(acc_u[out_k], reg_u,
                                 __ldg(&trgswfft[key_base]));
                    complex_madd(acc_v[out_k], reg_v,
                                 __ldg(&trgswfft[key_base + quarter_n]));
                }
                __syncthreads();
            }
        }

        const double2 utw_lo = __ldg(&ntt.untwist_[tid]);
        const double2 utw_hi = __ldg(&ntt.untwist_[tid + quarter_n]);
#pragma unroll
        for (uint32_t k_idx = 0; k_idx <= P::k; ++k_idx) {
            double2 out_lo, out_hi;
            GPUFFTInverse512FromRegs(sh_fft, ntt.inverse_root_, tid,
                                     acc_u[k_idx], acc_v[k_idx], out_lo,
                                     out_hi);
            const double2 val_lo = out_lo * utw_lo;
            const double2 val_hi = out_hi * utw_hi;
            out[k_idx * N + tid] = CBTorusFromDouble<P>(val_lo.x);
            out[k_idx * N + tid + half_n] = CBTorusFromDouble<P>(val_lo.y);
            out[k_idx * N + tid + quarter_n] = CBTorusFromDouble<P>(val_hi.x);
            out[k_idx * N + tid + quarter_n + half_n] =
                CBTorusFromDouble<P>(val_hi.y);
            __syncthreads();
        }
        return;
    }

    constexpr uint32_t num_threads = N / 2;
#ifdef USE_GPU_FFT
    constexpr uint32_t fft_threads = half_n >> 1;
#else
    constexpr uint32_t fft_threads = half_n / (Degree<N>::opt / 2);
#endif
    NTTValueFor<P::n, sizeof(typename P::T) * 8>* const sh_fft = &sh_acc_ntt[0];
    NTTValueFor<P::n, sizeof(typename P::T) * 8>* const sh_accum = &sh_acc_ntt[half_n];

    for (uint32_t i = tid; i < (P::k + 1) * half_n; i += num_threads)
        sh_accum[i] = {0.0, 0.0};
    __syncthreads();

    for (uint32_t part = 0; part <= P::k; part++) {
        const bool nonce = part < P::k;
        const uint32_t levels = nonce ? P::lₐ : P::l;
        const uint32_t bgbit = nonce ? P::Bgₐbit : P::Bgbit;
        const typename P::T offset = nonce ? ExternalProductOffset<P, true>()
                                           : ExternalProductOffset<P, false>();
        const int remaining_bits =
            std::numeric_limits<typename P::T>::digits - levels * bgbit;
        const typename P::T roundoffset =
            remaining_bits > 0
                ? (static_cast<typename P::T>(1) << (remaining_bits - 1))
                : static_cast<typename P::T>(0);
        const typename P::T decomp_mask =
            (static_cast<typename P::T>(1) << bgbit) - 1;
        const typename P::T decomp_half = static_cast<typename P::T>(1)
                                          << (bgbit - 1);

        for (uint32_t digit = 0; digit < levels; digit++) {
            if (tid < half_n) {
                typename P::T temp_re =
                    in[part * N + tid] + offset + roundoffset;
                typename P::T temp_im =
                    in[part * N + tid + half_n] + offset + roundoffset;
                const int32_t digit_re = static_cast<int32_t>(
                    ((temp_re >> (std::numeric_limits<typename P::T>::digits -
                                  (digit + 1) * bgbit)) &
                     decomp_mask) -
                    decomp_half);
                const int32_t digit_im = static_cast<int32_t>(
                    ((temp_im >> (std::numeric_limits<typename P::T>::digits -
                                  (digit + 1) * bgbit)) &
                     decomp_mask) -
                    decomp_half);
                NTTValueFor<P::n, sizeof(typename P::T) * 8> folded = {static_cast<double>(digit_re),
                                            static_cast<double>(digit_im)};
#ifdef USE_GPU_FFT
                folded *= __ldg(&ntt.twist_[tid]);
#endif
                sh_fft[tid] = folded;
            }
            __syncthreads();

            if (tid < fft_threads || cufhe::GPUFFTAllThreads) {
#ifdef USE_GPU_FFT
                GPUFFTForward<N>(sh_fft, ntt.forward_root_, tid);
#else
                NSMFFT_direct<HalfDegree<Degree<N>>>(sh_fft);
#endif
            }
            else {
#ifdef USE_GPU_FFT
                for (int s = 0; s < GPUFFTSharedSyncCount<N>(); s++)
                    __syncthreads();
#else
                for (int s = 0; s < TfheRsFFTSharedSyncCount<N>(); s++)
                    __syncthreads();
#endif
            }

            if (tid < half_n) {
                const uint32_t row =
                    nonce ? part * P::lₐ + digit : P::k * P::lₐ + digit;
                const NTTValueFor<P::n, sizeof(typename P::T) * 8> fft_val = sh_fft[tid];
                for (uint32_t out_k = 0; out_k <= P::k; out_k++) {
                    const size_t key_offset =
                        (static_cast<size_t>(row) * (P::k + 1) + out_k) *
                            half_n +
                        tid;
                    const NTTValueFor<P::n, sizeof(typename P::T) * 8> key_val =
                        __ldg(&trgswfft[key_offset]);
                    sh_accum[out_k * half_n + tid] += fft_val * key_val;
                }
            }
            __syncthreads();
        }
    }

    for (uint32_t k_idx = 0; k_idx <= P::k; k_idx++) {
        NTTValueFor<P::n, sizeof(typename P::T) * 8>* const sh_inv = &sh_accum[k_idx * half_n];
        if (tid < fft_threads || cufhe::GPUFFTAllThreads) {
#ifdef USE_GPU_FFT
            GPUFFTInverse<N>(sh_inv, ntt.inverse_root_, tid);
#else
            NSMFFT_inverse<HalfDegree<Degree<N>>>(sh_inv);
#endif
        }
        else {
#ifdef USE_GPU_FFT
            for (int s = 0; s < GPUFFTSharedSyncCount<N>(); s++)
                __syncthreads();
#else
            for (int s = 0; s < TfheRsFFTSharedSyncCount<N>(); s++)
                __syncthreads();
#endif
        }

        if (tid < half_n) {
            NTTValueFor<P::n, sizeof(typename P::T) * 8> val = sh_inv[tid];
#ifdef USE_GPU_FFT
            val *= __ldg(&ntt.untwist_[tid]);
#endif
            out[k_idx * N + tid] = CBTorusFromDouble<P>(val.x);
            out[k_idx * N + tid + half_n] = CBTorusFromDouble<P>(val.y);
        }
        __syncthreads();
    }
}
#else
template <class P>
__device__ inline void ExternalProductTRLWE_TRGSWNTT(
    typename P::T* const out, const typename P::T* const in,
    const NTTValueFor<P::n, sizeof(typename P::T) * 8>* const trgswntt,
    NTTValueFor<P::n, sizeof(typename P::T) * 8>* const sh_acc_ntt, const CuNTTHandler<P::n, sizeof(typename P::T) * 8> ntt)
{
    const uint32_t tid = ThisThreadRankInBlock();
    constexpr uint32_t N = P::n;
    constexpr uint32_t num_threads = N / 2;
    NTTValueFor<P::n, sizeof(typename P::T) * 8>* const sh_work = &sh_acc_ntt[0];
    NTTValueFor<P::n, sizeof(typename P::T) * 8>* const sh_accum = &sh_acc_ntt[N];

    for (uint32_t i = tid; i < (P::k + 1) * N; i += num_threads)
        sh_accum[i] = 0;
    __syncthreads();

    for (uint32_t part = 0; part <= P::k; part++) {
        const bool nonce = part < P::k;
        const uint32_t levels = nonce ? P::lₐ : P::l;
        const uint32_t bgbit = nonce ? P::Bgₐbit : P::Bgbit;
        const typename P::T offset = nonce ? ExternalProductOffset<P, true>()
                                           : ExternalProductOffset<P, false>();
        const int remaining_bits =
            std::numeric_limits<typename P::T>::digits - levels * bgbit;
        const typename P::T roundoffset =
            remaining_bits > 0
                ? (static_cast<typename P::T>(1) << (remaining_bits - 1))
                : static_cast<typename P::T>(0);
        const typename P::T decomp_mask =
            (static_cast<typename P::T>(1) << bgbit) - 1;
        const typename P::T decomp_half = static_cast<typename P::T>(1)
                                          << (bgbit - 1);

        for (uint32_t digit = 0; digit < levels; digit++) {
            if (tid < num_threads) {
#pragma unroll
                for (int e = 0; e < 2; e++) {
                    const uint32_t i = tid + e * num_threads;
                    typename P::T temp =
                        in[part * N + i] + offset + roundoffset;
                    const int32_t digit_val = static_cast<int32_t>(
                        ((temp >> (std::numeric_limits<typename P::T>::digits -
                                   (digit + 1) * bgbit)) &
                         decomp_mask) -
                        decomp_half);
                    sh_work[i] = signed_int_to_ntt_mod<N, sizeof(typename P::T) * 8>(digit_val);
                }
            }
            __syncthreads();

            if (tid < num_threads) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && !defined(CUFHE_USE_HIP)
                constexpr int NativeAdd = (sizeof(typename P::T) == 8) ? 2 : 0;
#else
                constexpr int NativeAdd = 0;
#endif
                SmallForwardNTT<P::nbit, sizeof(typename P::T) * 8, false, NativeAdd>(sh_work, ntt.forward_root_, tid);
            }
            else {
                for (int s = 0; s < SmallForwardNTTSyncCount<N>(); s++)
                    __syncthreads();
            }

            if (tid < num_threads) {
                const uint32_t row =
                    nonce ? part * P::lₐ + digit : P::k * P::lₐ + digit;
#pragma unroll
                for (int e = 0; e < 2; e++) {
                    const uint32_t i = tid + e * num_threads;
                    const NTTValueFor<P::n, sizeof(typename P::T) * 8> ntt_val = sh_work[i];
                    for (uint32_t out_k = 0; out_k <= P::k; out_k++) {
                        const size_t key_offset =
                            (static_cast<size_t>(row) * (P::k + 1) + out_k) *
                                N +
                            i;
                        sh_accum[out_k * N + i] = small_mod_madd<N, sizeof(typename P::T) * 8>(
                            ntt_val, __ldg(&trgswntt[key_offset]),
                            sh_accum[out_k * N + i]);
                    }
                }
            }
            __syncthreads();
        }
    }

    for (uint32_t k_idx = 0; k_idx <= P::k; k_idx++) {
        NTTValueFor<P::n, sizeof(typename P::T) * 8>* const sh_inv = &sh_accum[k_idx * N];
        if (tid < num_threads) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && !defined(CUFHE_USE_HIP)
            constexpr int NativeAdd = (sizeof(typename P::T) == 8) ? 2 : 0;
#else
            constexpr int NativeAdd = 0;
#endif
            SmallInverseNTT<P::nbit, sizeof(typename P::T) * 8, NativeAdd>(sh_inv, ntt.inverse_root_, ntt.n_inverse_,
                                     tid);
        }
        else {
            for (int s = 0; s < SmallInverseNTTSyncCount<N>(); s++)
                __syncthreads();
        }

        if (tid < num_threads) {
#pragma unroll
            for (int e = 0; e < 2; e++) {
                const uint32_t i = tid + e * num_threads;
                out[k_idx * N + i] = CBTorusFromNTT<P>(sh_inv[i]);
            }
        }
        __syncthreads();
    }
}
#endif  // USE_FFT

template <class P>
__global__
__launch_bounds__(NUM_THREAD4CB_EP<P>, 2) void __CBExternalProductKernel__(
    typename P::T* const out, const typename P::T* const in,
    const NTTValueFor<P::n, sizeof(typename P::T) * 8>* const cbsk, const CuNTTHandler<P::n, sizeof(typename P::T) * 8> ntt)
{
    extern __shared__ __align__(16) unsigned char dynamic_shared[];
    auto* const sh_acc_ntt =
        reinterpret_cast<NTTValueFor<P::n, sizeof(typename P::T) * 8>*>(dynamic_shared);
#if defined(USE_FFT)
    ExternalProductTRLWE_TRGSWFFT<P>(out, in, cbsk, sh_acc_ntt, ntt);
#else
    ExternalProductTRLWE_TRGSWNTT<P>(out, in, cbsk, sh_acc_ntt, ntt);
#endif
}

template <class P, uint32_t num_out, uint32_t target_l_a>
__global__
__launch_bounds__(NUM_THREAD4CB_EP<P>, 2) void __CBExternalProductBatchKernel__(
    typename P::T* const trgsw, const size_t trgsw_stride,
    const NTTValueFor<P::n, sizeof(typename P::T) * 8>* const cbsk, const CuNTTHandler<P::n, sizeof(typename P::T) * 8> ntt,
    const size_t batch_count)
{
    const uint32_t row = blockIdx.x;
    const size_t batch = blockIdx.y;
    if (batch >= batch_count) return;

    constexpr size_t trlwe_elems = TRLWEElements<P>();
    constexpr uint32_t main_row_offset = P::k * target_l_a;
    constexpr size_t cbsk_one_key_elems = TRGSWFFTElements<P>();
    const uint32_t k = row / num_out;
    const uint32_t i = row % num_out;
    typename P::T* const batch_trgsw = trgsw + batch * trgsw_stride;

    extern __shared__ __align__(16) unsigned char dynamic_shared[];
    auto* const sh_acc_ntt =
        reinterpret_cast<NTTValueFor<P::n, sizeof(typename P::T) * 8>*>(dynamic_shared);
#if defined(USE_FFT)
    ExternalProductTRLWE_TRGSWFFT<P>(
        batch_trgsw + static_cast<size_t>(k * target_l_a + i) * trlwe_elems,
        batch_trgsw + static_cast<size_t>(main_row_offset + i) * trlwe_elems,
        cbsk + static_cast<size_t>(k) * cbsk_one_key_elems, sh_acc_ntt, ntt);
#else
    ExternalProductTRLWE_TRGSWNTT<P>(
        batch_trgsw + static_cast<size_t>(k * target_l_a + i) * trlwe_elems,
        batch_trgsw + static_cast<size_t>(main_row_offset + i) * trlwe_elems,
        cbsk + static_cast<size_t>(k) * cbsk_one_key_elems, sh_acc_ntt, ntt);
#endif
}

template <class P, uint32_t target_l_a>
__global__ __launch_bounds__(
    NUM_THREAD4CB_EP<P>, 2) void __CBExternalProductFromSourceBatchKernel__(typename P::T* const
                                                                trgsw,
                                                            const size_t
                                                                trgsw_stride,
                                                            const uint32_t
                                                                nonce_digit,
                                                            const typename P::
                                                                T* const source,
                                                            const size_t
                                                                source_stride,
                                                            const NTTValueFor<
                                                                P::n>* const
                                                                cbsk,
                                                            const CuNTTHandler<
                                                                P::n>
                                                                ntt,
                                                            const size_t
                                                                batch_count)
{
    const uint32_t k = blockIdx.x;
    const size_t batch = blockIdx.y;
    if (batch >= batch_count) return;

    constexpr size_t trlwe_elems = TRLWEElements<P>();
    constexpr size_t cbsk_one_key_elems = TRGSWFFTElements<P>();
    typename P::T* const batch_trgsw = trgsw + batch * trgsw_stride;
    const typename P::T* const batch_source = source + batch * source_stride;

    extern __shared__ unsigned char dynamic_shared[];
    auto* const sh_acc_ntt =
        reinterpret_cast<NTTValueFor<P::n, sizeof(typename P::T) * 8>*>(dynamic_shared);
#if defined(USE_FFT)
    ExternalProductTRLWE_TRGSWFFT<P>(
        batch_trgsw +
            static_cast<size_t>(k * target_l_a + nonce_digit) * trlwe_elems,
        batch_source, cbsk + static_cast<size_t>(k) * cbsk_one_key_elems,
        sh_acc_ntt, ntt);
#else
    ExternalProductTRLWE_TRGSWNTT<P>(
        batch_trgsw +
            static_cast<size_t>(k * target_l_a + nonce_digit) * trlwe_elems,
        batch_source, cbsk + static_cast<size_t>(k) * cbsk_one_key_elems,
        sh_acc_ntt, ntt);
#endif
}

template <class iksP>
__global__ void __IdentityKeySwitchKernel__(
    typename iksP::targetP::T* const out,
    const typename iksP::domainP::T* const in,
    const typename iksP::targetP::T* const ksk)
{
    KeySwitchFromTLWE<iksP>(out, in, ksk);
}

template <class P>
void CBswitchingKeyPolynomialGen(CBswitchingKeyPolynomial<P>& cbsk,
                                 const TFHEpp::Key<P>& key)
{
    for (uint32_t key_idx = 0; key_idx < P::k; key_idx++) {
        TFHEpp::Polynomial<P> partkey{};
        for (uint32_t i = 0; i < P::n; i++)
            partkey[i] = -key[key_idx * P::n + i];
        TFHEpp::trgswSymEncrypt<P>(cbsk[key_idx], partkey, key);
    }
}

template <class P>
void CBswitchingKeyPolynomialGen(CBswitchingKeyPolynomial<P>& cbsk,
                                 const TFHEpp::SecretKey& sk)
{
    CBswitchingKeyPolynomialGen<P>(cbsk, sk.key.getIndependent<P>());
}

template <class P>
void CBswitchingKeyPolynomialToDevice(const CBswitchingKeyPolynomial<P>& cbsk,
                                      const int gpuNum)
{
    static_assert(
        P::l̅ == 1 && P::l̅ₐ == 1,
        "CUDA CB switching currently supports standard decomposition");

    auto& storage = CBswitchingKeyStorage<P>();
    constexpr uint32_t rows = P::k * TRGSWRows<P>() * (P::k + 1);
    constexpr size_t poly_elems = static_cast<size_t>(rows) * P::n;
    const size_t poly_bytes = poly_elems * sizeof(typename P::T);
    const size_t fft_bytes =
        CBswitchingKeyElements<P>() * sizeof(NTTValueFor<P::n, sizeof(typename P::T) * 8>);

    std::vector<typename P::T> packed(poly_elems);
    size_t row = 0;
    for (uint32_t key_idx = 0; key_idx < P::k; key_idx++) {
        for (uint32_t trgsw_row = 0; trgsw_row < TRGSWRows<P>(); trgsw_row++) {
            for (uint32_t out_k = 0; out_k <= P::k; out_k++) {
                const auto& poly = cbsk[key_idx][trgsw_row][out_k];
                for (uint32_t i = 0; i < P::n; i++)
                    packed[row * P::n + i] = poly[i];
                row++;
            }
        }
    }

    storage.resize(gpuNum);
    for (int i = 0; i < gpuNum; i++) {
        cudaSetDevice(i);
        if (storage[i] != nullptr) CuSafeCall(cudaFree(storage[i]));
        CuSafeCall(cudaMalloc(&storage[i], fft_bytes));
        typename P::T* d_poly = nullptr;
        CuSafeCall(cudaMalloc(&d_poly, poly_bytes));
        CuSafeCall(cudaMemcpy(d_poly, packed.data(), poly_bytes,
                              cudaMemcpyHostToDevice));
#if defined(USE_FFT)
        __TRGSWPolynomialToFFT__<P>
            <<<rows, P::n / 2>>>(storage[i], d_poly, *RingHandler<P>(i));
#else
        __TRGSWPolynomialToNTT__<P>
            <<<rows, P::n / 2>>>(storage[i], d_poly, *RingHandler<P>(i));
#endif
        CuCheckError();
        CuSafeCall(cudaFree(d_poly));
    }
}

template <class P>
void DeleteCBswitchingKey(const int gpuNum)
{
    auto& storage = CBswitchingKeyStorage<P>();
    for (size_t i = 0; i < storage.size(); i++) {
        cudaSetDevice(i);
        cudaFree(storage[i]);
    }
    storage.clear();
}

template <class brP, class ahP>
void AnnihilateCircuitBootstrappingWithWorkspace(
    typename brP::targetP::T* const out,
    const typename brP::domainP::T* const in,
    typename brP::targetP::T* const acc,
    typename brP::targetP::T* const temptrlwe, const cudaStream_t st,
    const int gpuNum)
{
    using targetP = typename brP::targetP;
    static_assert(targetP::k == ahP::k, "brP::targetP::k must match ahP::k");
    static_assert(targetP::n == ahP::n &&
                      sizeof(typename targetP::T) == sizeof(typename ahP::T),
                  "brP::targetP and ahP must share the same torus ring");

    cudaSetDevice(gpuNum);
    constexpr uint32_t num_out = CircuitBootstrapLUTCount<targetP>;
    constexpr size_t trlwe_elems = TRLWEElements<targetP>();

    static bool blindrotate_attribute_set[16] = {};
    if (gpuNum < 0 || gpuNum >= 16 || !blindrotate_attribute_set[gpuNum]) {
        CuSafeCall(cudaFuncSetAttribute(
            __BlindRotateCBKernel__<brP, num_out>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, MEM4CB_BR_DYN<brP>));
#if !defined(CUFHE_USE_HIP)
        const int carveout = MEM4CB_BR_DYN<brP> > 49152 ? 70
                           : MEM4CB_BR_DYN<brP> >= 24576 ? 55
                                                         : 35;
        cudaFuncSetAttribute(
            __BlindRotateCBKernel__<brP, num_out>,
            cudaFuncAttributePreferredSharedMemoryCarveout, carveout);
#endif
        if (gpuNum >= 0 && gpuNum < 16)
            blindrotate_attribute_set[gpuNum] = true;
    }
    __BlindRotateCBKernel__<brP, num_out>
        <<<1, NUM_THREAD4CB_BR<brP>, MEM4CB_BR_DYN<brP>, st>>>(
            acc, in, BootstrappingKeyStorage<brP>(gpuNum),
#ifdef USE_KEY_BUNDLE
            OneTRGSWStorage<targetP>(gpuNum), XaiStorage<targetP>(gpuNum),
#endif
            *RingHandler<targetP>(gpuNum));

    __InvSampleExtractCBKernel__<targetP, num_out>
        <<<num_out, NUM_THREAD4HOMGATE<targetP>, 0, st>>>(temptrlwe, acc);

    constexpr uint32_t main_row_offset = targetP::k * targetP::lₐ;
    constexpr size_t cbsk_one_key_elems = TRGSWFFTElements<ahP>();
    const NTTValueFor<ahP::n, sizeof(typename ahP::T) * 8>* const cbsk =
        CBswitchingKeyStorage<ahP>()[gpuNum];

    if constexpr (!CircuitBootstrapSharedGadget<targetP>) {
        static bool external_product_attribute_set[16] = {};
        if (gpuNum < 0 || gpuNum >= 16 ||
            !external_product_attribute_set[gpuNum]) {
            CuSafeCall(cudaFuncSetAttribute(
                __CBExternalProductKernel__<ahP>,
                cudaFuncAttributeMaxDynamicSharedMemorySize, MEM4CB_EP<ahP>));
            if (gpuNum >= 0 && gpuNum < 16)
                external_product_attribute_set[gpuNum] = true;
        }
        for (uint32_t i = 0; i < targetP::lₐ; i++) {
            typename targetP::T* const extracted =
                temptrlwe + static_cast<size_t>(targetP::l + i) * trlwe_elems;
            AnnihilateKeySwitchingWithWorkspace<ahP>(acc, extracted, extracted,
                                                     st, gpuNum);
            for (uint32_t k = 0; k < targetP::k; k++) {
                __CBExternalProductKernel__<ahP>
                    <<<1, NUM_THREAD4CB_EP<ahP>, MEM4CB_EP<ahP>, st>>>(
                        out + static_cast<size_t>(k * targetP::lₐ + i) *
                                  trlwe_elems,
                        acc, cbsk + static_cast<size_t>(k) * cbsk_one_key_elems,
                        *RingHandler<ahP>(gpuNum));
            }
        }
    }

    // Run all targetP::l AnnihilateKeySwitching digits in parallel across SMs.
    AnnihilateKeySwitchingBatchWithWorkspace<ahP>(
        out + static_cast<size_t>(main_row_offset) * trlwe_elems, trlwe_elems,
        temptrlwe, trlwe_elems, temptrlwe, trlwe_elems, targetP::l, st, gpuNum);

    if constexpr (CircuitBootstrapSharedGadget<targetP>) {
        static bool external_product_batch_attribute_set[16] = {};
        if (gpuNum < 0 || gpuNum >= 16 ||
            !external_product_batch_attribute_set[gpuNum]) {
            CuSafeCall(cudaFuncSetAttribute(
                __CBExternalProductBatchKernel__<ahP, targetP::l, targetP::lₐ>,
                cudaFuncAttributeMaxDynamicSharedMemorySize, MEM4CB_EP<ahP>));
            if (gpuNum >= 0 && gpuNum < 16)
                external_product_batch_attribute_set[gpuNum] = true;
        }
        const dim3 external_grid(targetP::k * targetP::lₐ, 1);
        __CBExternalProductBatchKernel__<ahP, targetP::l, targetP::lₐ>
            <<<external_grid, NUM_THREAD4CB_EP<ahP>, MEM4CB_EP<ahP>, st>>>(
                out, 0, cbsk, *RingHandler<ahP>(gpuNum), 1);
    }

    CuCheckError();
}

template <class brP, class ahP>
void AnnihilateCircuitBootstrappingBatchWithWorkspace(
    typename brP::targetP::T* const out, const size_t out_stride,
    const typename brP::domainP::T* const in, const size_t in_stride,
    typename brP::targetP::T* const acc,
    typename brP::targetP::T* const temptrlwe, const size_t batch_count,
    const cudaStream_t st, const int gpuNum)
{
    using targetP = typename brP::targetP;
    static_assert(targetP::k == ahP::k, "brP::targetP::k must match ahP::k");
    static_assert(targetP::n == ahP::n &&
                      sizeof(typename targetP::T) == sizeof(typename ahP::T),
                  "brP::targetP and ahP must share the same torus ring");
    if (batch_count == 0) return;

    cudaSetDevice(gpuNum);
    constexpr uint32_t num_out = CircuitBootstrapLUTCount<targetP>;
    constexpr size_t trlwe_elems = TRLWEElements<targetP>();
    constexpr size_t temptrlwe_stride =
        static_cast<size_t>(num_out) * trlwe_elems;

    static bool blindrotate_batch_attribute_set[16] = {};
    if (gpuNum < 0 || gpuNum >= 16 ||
        !blindrotate_batch_attribute_set[gpuNum]) {
        CuSafeCall(cudaFuncSetAttribute(
            __BlindRotateCBBatchKernel__<brP, num_out>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, MEM4CB_BR_DYN<brP>));
#if !defined(CUFHE_USE_HIP)
        const int carveout = MEM4CB_BR_DYN<brP> > 49152 ? 70
                           : MEM4CB_BR_DYN<brP> >= 24576 ? 55
                                                         : 35;
        cudaFuncSetAttribute(
            __BlindRotateCBBatchKernel__<brP, num_out>,
            cudaFuncAttributePreferredSharedMemoryCarveout, carveout);
#endif
        if (gpuNum >= 0 && gpuNum < 16)
            blindrotate_batch_attribute_set[gpuNum] = true;
    }
    __BlindRotateCBBatchKernel__<brP, num_out>
        <<<batch_count, NUM_THREAD4CB_BR<brP>, MEM4CB_BR_DYN<brP>,
           st>>>(acc, trlwe_elems, in, in_stride,
                 BootstrappingKeyStorage<brP>(gpuNum),
#ifdef USE_KEY_BUNDLE
                 OneTRGSWStorage<targetP>(gpuNum), XaiStorage<targetP>(gpuNum),
#endif
                 *RingHandler<targetP>(gpuNum), batch_count);

    const dim3 extract_grid(num_out, batch_count);
    __InvSampleExtractCBBatchKernel__<targetP, num_out>
        <<<extract_grid, NUM_THREAD4HOMGATE<targetP>, 0, st>>>(
            temptrlwe, temptrlwe_stride, acc, trlwe_elems, batch_count);

    constexpr uint32_t main_row_offset = targetP::k * targetP::lₐ;
    const NTTValueFor<ahP::n, sizeof(typename ahP::T) * 8>* const cbsk =
        CBswitchingKeyStorage<ahP>()[gpuNum];

    if constexpr (!CircuitBootstrapSharedGadget<targetP>) {
        static bool external_product_source_attribute_set[16] = {};
        if (gpuNum < 0 || gpuNum >= 16 ||
            !external_product_source_attribute_set[gpuNum]) {
            CuSafeCall(cudaFuncSetAttribute(
                __CBExternalProductFromSourceBatchKernel__<ahP, targetP::lₐ>,
                cudaFuncAttributeMaxDynamicSharedMemorySize, MEM4CB_EP<ahP>));
            if (gpuNum >= 0 && gpuNum < 16)
                external_product_source_attribute_set[gpuNum] = true;
        }
        const dim3 external_grid(targetP::k, batch_count);
        for (uint32_t i = 0; i < targetP::lₐ; i++) {
            typename targetP::T* const extracted =
                temptrlwe + static_cast<size_t>(targetP::l + i) * trlwe_elems;
            AnnihilateKeySwitchingBatchWithWorkspace<ahP>(
                acc, trlwe_elems, extracted, temptrlwe_stride, extracted,
                temptrlwe_stride, batch_count, st, gpuNum);
            __CBExternalProductFromSourceBatchKernel__<ahP, targetP::lₐ>
                <<<external_grid, NUM_THREAD4CB_EP<ahP>, MEM4CB_EP<ahP>,
                   st>>>(out, out_stride, i, acc, trlwe_elems, cbsk,
                         *RingHandler<ahP>(gpuNum), batch_count);
        }
    }

    for (uint32_t i = 0; i < targetP::l; i++) {
        typename targetP::T* const extracted =
            temptrlwe + static_cast<size_t>(i) * trlwe_elems;
        AnnihilateKeySwitchingBatchWithWorkspace<ahP>(
            out + static_cast<size_t>(main_row_offset + i) * trlwe_elems,
            out_stride, extracted, temptrlwe_stride, extracted,
            temptrlwe_stride, batch_count, st, gpuNum);
    }

    if constexpr (CircuitBootstrapSharedGadget<targetP>) {
        static bool external_product_batch_attribute_set[16] = {};
        if (gpuNum < 0 || gpuNum >= 16 ||
            !external_product_batch_attribute_set[gpuNum]) {
            CuSafeCall(cudaFuncSetAttribute(
                __CBExternalProductBatchKernel__<ahP, targetP::l, targetP::lₐ>,
                cudaFuncAttributeMaxDynamicSharedMemorySize, MEM4CB_EP<ahP>));
            if (gpuNum >= 0 && gpuNum < 16)
                external_product_batch_attribute_set[gpuNum] = true;
        }
        const dim3 external_grid(targetP::k * targetP::lₐ, batch_count);
        __CBExternalProductBatchKernel__<ahP, targetP::l, targetP::lₐ>
            <<<external_grid, NUM_THREAD4CB_EP<ahP>, MEM4CB_EP<ahP>, st>>>(
                out, out_stride, cbsk, *RingHandler<ahP>(gpuNum), batch_count);
    }

    CuCheckError();
}

template <class brP, class ahP>
void AnnihilateCircuitBootstrapping(typename brP::targetP::T* const out,
                                    const typename brP::domainP::T* const in,
                                    const cudaStream_t st, const int gpuNum)
{
    using targetP = typename brP::targetP;
    constexpr uint32_t num_out = CircuitBootstrapLUTCount<targetP>;
    constexpr size_t trlwe_elems = TRLWEElements<targetP>();
    constexpr size_t trlwe_bytes = trlwe_elems * sizeof(typename targetP::T);
    typename targetP::T* acc = nullptr;
    typename targetP::T* temptrlwe = nullptr;
    CuSafeCall(cudaMalloc(&acc, trlwe_bytes));
    CuSafeCall(cudaMalloc(&temptrlwe, num_out * trlwe_bytes));
    AnnihilateCircuitBootstrappingWithWorkspace<brP, ahP>(
        out, in, acc, temptrlwe, st, gpuNum);
    CuSafeCall(cudaFree(temptrlwe));
    CuSafeCall(cudaFree(acc));
}

template <class iksP, class brP, class ahP>
void AnnihilateCircuitBootstrapping(typename brP::targetP::T* const out,
                                    const typename iksP::domainP::T* const in,
                                    const cudaStream_t st, const int gpuNum)
{
    static_assert(std::is_same_v<typename iksP::targetP, typename brP::domainP>,
                  "iksP::targetP must match brP::domainP");
    cudaSetDevice(gpuNum);
    constexpr size_t tlwe0_bytes = (brP::domainP::k * brP::domainP::n + 1) *
                                   sizeof(typename brP::domainP::T);
    typename brP::domainP::T* tlwe0 = nullptr;
    CuSafeCall(cudaMalloc(&tlwe0, tlwe0_bytes));
    __IdentityKeySwitchKernel__<iksP>
        <<<1, iksP::targetP::k * iksP::targetP::n + 1, 0, st>>>(
            tlwe0, in, KeySwitchingKeyStorage<iksP>(gpuNum));
    AnnihilateCircuitBootstrapping<brP, ahP>(out, tlwe0, st, gpuNum);
    CuSafeCall(cudaFree(tlwe0));
}

#define INST_KEY(P)                                                            \
    template void CBswitchingKeyPolynomialGen<P>(CBswitchingKeyPolynomial<P>&, \
                                                 const TFHEpp::Key<P>&);       \
    template void CBswitchingKeyPolynomialGen<P>(CBswitchingKeyPolynomial<P>&, \
                                                 const TFHEpp::SecretKey&);    \
    template void CBswitchingKeyPolynomialToDevice<P>(                         \
        const CBswitchingKeyPolynomial<P>&, const int);                        \
    template void DeleteCBswitchingKey<P>(const int)

INST_KEY(TFHEpp::AHlvl1param);
INST_KEY(TFHEpp::AHlvl2param);
#ifdef USE_DIFFERENT_AH_PARAM
INST_KEY(TFHEpp::cbAHlvl2param);
#endif

#undef INST_KEY

#define INST_CB(brP, ahP)                                                     \
    template void AnnihilateCircuitBootstrappingWithWorkspace<brP, ahP>(      \
        typename brP::targetP::T* const,                                      \
        const typename brP::domainP::T* const,                                \
        typename brP::targetP::T* const, typename brP::targetP::T* const,     \
        const cudaStream_t, const int);                                       \
    template void AnnihilateCircuitBootstrappingBatchWithWorkspace<brP, ahP>( \
        typename brP::targetP::T* const, const size_t,                        \
        const typename brP::domainP::T* const, const size_t,                  \
        typename brP::targetP::T* const, typename brP::targetP::T* const,     \
        const size_t, const cudaStream_t, const int);                         \
    template void AnnihilateCircuitBootstrapping<brP, ahP>(                   \
        typename brP::targetP::T* const,                                      \
        const typename brP::domainP::T* const, const cudaStream_t, const int)

INST_CB(TFHEpp::lvl01param, TFHEpp::AHlvl1param);
INST_CB(TFHEpp::lvl02param, TFHEpp::AHlvl2param);
INST_CB(TFHEpp::lvlh2param, TFHEpp::AHlvl2param);
#if defined(USE_DIFFERENT_BR_PARAM) && defined(USE_DIFFERENT_AH_PARAM)
INST_CB(TFHEpp::cblvl02param, TFHEpp::cbAHlvl2param);
INST_CB(TFHEpp::cblvlh2param, TFHEpp::cbAHlvl2param);
#endif

#undef INST_CB

#define INST_CB_IKS(iksP, brP, ahP)                               \
    template void AnnihilateCircuitBootstrapping<iksP, brP, ahP>( \
        typename brP::targetP::T* const,                          \
        const typename iksP::domainP::T* const, const cudaStream_t, const int)

INST_CB_IKS(TFHEpp::lvl10param, TFHEpp::lvl01param, TFHEpp::AHlvl1param);
INST_CB_IKS(TFHEpp::lvl20param, TFHEpp::lvl02param, TFHEpp::AHlvl2param);
#if defined(USE_DIFFERENT_BR_PARAM) && defined(USE_DIFFERENT_AH_PARAM)
INST_CB_IKS(TFHEpp::lvl20param, TFHEpp::cblvl02param, TFHEpp::cbAHlvl2param);
#endif

#undef INST_CB_IKS

}  // namespace cufhe
