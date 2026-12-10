#include <include/gpu_runtime.cuh>

#include <cstdint>
#include <include/annihilate_gpu.cuh>
#include <include/error_gpu.cuh>
#include <include/gatebootstrapping_gpu.cuh>
#include <limits>
#include <tfhe/key.hpp>
#include <tfhe/trgsw.hpp>
#include <type_traits>
#include <utils.hpp>
#include <vector>

namespace cufhe {

extern std::vector<CuNTTHandler<>*> ntt_handlers;
extern std::vector<CuNTTHandler<TFHEpp::lvl2param::n, 64>*> ntt_handlers_lvl02;

std::vector<NTTValueFor<TFHEpp::lvl1param::n>*> ahk_ntts_lvl1;
std::vector<NTTValueFor<TFHEpp::lvl2param::n, 64>*> ahk_ntts_lvl2;

namespace {

template <class P>
constexpr bool is_lvl1_ring_v =
    P::n == TFHEpp::lvl1param::n &&
    sizeof(typename P::T) == sizeof(typename TFHEpp::lvl1param::T);

template <class P>
constexpr bool is_lvl2_ring_v =
    sizeof(typename P::T) == 8 &&
    sizeof(typename P::T) == sizeof(typename TFHEpp::lvl2param::T);

template <class P>
std::vector<NTTValueFor<P::n, sizeof(typename P::T) * 8>*>& AnnihilateKeyStorage()
{
    if constexpr (is_lvl1_ring_v<P>)
        return ahk_ntts_lvl1;
    else if constexpr (is_lvl2_ring_v<P>)
        return ahk_ntts_lvl2;
    else
        static_assert(is_lvl1_ring_v<P> || is_lvl2_ring_v<P>,
                      "Unsupported annihilate parameter ring");
}

template <class P>
CuNTTHandler<P::n, sizeof(typename P::T) * 8>* AnnihilateHandler(const int gpuNum)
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
                      "Unsupported annihilate parameter ring");
    }
}

template <class P>
constexpr bool USE_GPU_FFT_256_ANNIHILATE =
#if defined(USE_GPU_FFT) && !defined(CUFHE_USE_HIP)
    P::n == 1024;
#else
    false;
#endif

template <class P>
constexpr uint32_t NUM_THREAD4ANNIHILATE =
    USE_GPU_FFT_256_ANNIHILATE<P> ? (P::n >> 2) : NUM_THREAD4HOMGATE<P>;

template <class P>
constexpr size_t MEM4ANNIHILATE_FUSED =
    (USE_GPU_FFT_256_ANNIHILATE<P> ? ((P::n / 2) * sizeof(double2))
                                   : size_t(MEM4EXTERNALPRODUCT<P>)) +
    static_cast<size_t>(P::k + 2) * P::n * sizeof(typename P::T);

template <class P>
constexpr bool USE_FUSED_ANNIHILATE =
#if defined(CUFHE_USE_HIP)
    MEM4ANNIHILATE_FUSED<P> <= 49152;
#else
    true;
#endif

template <class P>
constexpr size_t EvalAutoKeyElements()
{
#if defined(USE_FFT)
    constexpr uint32_t transform_size = P::n / 2;
#else
    constexpr uint32_t transform_size = P::n;
#endif
    return static_cast<size_t>(P::k) * P::l * (P::k + 1) * transform_size;
}

template <class P>
constexpr size_t AnnihilateKeyElements()
{
    return static_cast<size_t>(P::nbit) * EvalAutoKeyElements<P>();
}

}  // namespace

#if defined(USE_FFT)
template <class P>
__global__ void __HalfTRGSWPolynomialToFFT__(NTTValueFor<P::n, sizeof(typename P::T) * 8>* const out,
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

    if constexpr (USE_GPU_FFT_256_ANNIHILATE<P>) {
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
__global__ void __HalfTRGSWPolynomialToNTT__(NTTValueFor<P::n, sizeof(typename P::T) * 8>* const out,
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

template <class P>
__global__ void __DivideTRLWEBy2__(typename P::T* const trlwe)
{
    const uint32_t tid = ThisThreadRankInBlock();
    constexpr uint32_t N = P::n;
    constexpr uint32_t total = (P::k + 1) * N;
    const uint32_t bdim = ThisBlockSize();
    for (uint32_t i = tid; i < total; i += bdim) trlwe[i] >>= 1;
}

template <class P>
__global__ void __TRLWEAddInPlace__(typename P::T* const out,
                                    const typename P::T* const addend)
{
    const uint32_t tid = ThisThreadRankInBlock();
    constexpr uint32_t N = P::n;
    constexpr uint32_t total = (P::k + 1) * N;
    const uint32_t bdim = ThisBlockSize();
    for (uint32_t i = tid; i < total; i += bdim) out[i] += addend[i];
}

template <class P>
__device__ inline void __AutomorphismPolynomial__(typename P::T* const out,
                                                  const typename P::T* const in,
                                                  const uint32_t d)
{
    const uint32_t tid = ThisThreadRankInBlock();
    constexpr uint32_t N = P::n;
    constexpr uint32_t Nmask = N - 1;
    constexpr uint32_t signmask = N;
    const uint32_t bdim = ThisBlockSize();
    for (uint32_t i = tid; i < N; i += bdim) {
        const uint32_t index = i * d;
        const typename P::T value = in[i];
        out[index & Nmask] = (index & signmask) ? -value : value;
    }
}

#if defined(USE_FFT)
template <class P>
__device__ inline typename P::T __TorusFromDouble__(const double value)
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
__device__ inline typename P::T __TorusFromNTT__(const NTTValueFor<P::n, sizeof(typename P::T) * 8> value)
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
__device__ inline void __ExternalProductPolyHalfTRGSWFFT__(
    typename P::T* const out, const typename P::T* const poly,
    const NTTValueFor<P::n, sizeof(typename P::T) * 8>* const halftrgswfft,
    NTTValueFor<P::n, sizeof(typename P::T) * 8>* const sh_acc_ntt, const CuNTTHandler<P::n, sizeof(typename P::T) * 8> ntt)
{
    const uint32_t tid = ThisThreadRankInBlock();
    constexpr uint32_t N = P::n;
    constexpr uint32_t half_n = N / 2;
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

    constexpr typename P::T decomp_offset = offsetgen<P>();
    constexpr int remaining_bits =
        std::numeric_limits<typename P::T>::digits - P::l * P::Bgbit;
    constexpr typename P::T roundoffset =
        remaining_bits > 0
            ? (static_cast<typename P::T>(1) << (remaining_bits - 1))
            : static_cast<typename P::T>(0);
    constexpr typename P::T decomp_mask =
        (static_cast<typename P::T>(1) << P::Bgbit) - 1;
    constexpr typename P::T decomp_half = static_cast<typename P::T>(1)
                                          << (P::Bgbit - 1);

    for (uint32_t digit = 0; digit < P::l; digit++) {
        if (tid < half_n) {
            typename P::T temp_re = poly[tid] + decomp_offset + roundoffset;
            typename P::T temp_im =
                poly[tid + half_n] + decomp_offset + roundoffset;
            const int32_t digit_re = static_cast<int32_t>(
                ((temp_re >> (std::numeric_limits<typename P::T>::digits -
                              (digit + 1) * P::Bgbit)) &
                 decomp_mask) -
                decomp_half);
            const int32_t digit_im = static_cast<int32_t>(
                ((temp_im >> (std::numeric_limits<typename P::T>::digits -
                              (digit + 1) * P::Bgbit)) &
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
            const NTTValueFor<P::n, sizeof(typename P::T) * 8> fft_val = sh_fft[tid];
            for (uint32_t out_k = 0; out_k <= P::k; out_k++) {
                const size_t key_offset =
                    (static_cast<size_t>(digit) * (P::k + 1) + out_k) * half_n +
                    tid;
                const NTTValueFor<P::n, sizeof(typename P::T) * 8> key_val =
                    __ldg(&halftrgswfft[key_offset]);
                sh_accum[out_k * half_n + tid] += fft_val * key_val;
            }
        }
        __syncthreads();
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
            const typename P::T lo = __TorusFromDouble__<P>(val.x);
            const typename P::T hi = __TorusFromDouble__<P>(val.y);
            out[k_idx * N + tid] -= lo;
            out[k_idx * N + tid + half_n] -= hi;
        }
        __syncthreads();
    }
}
#else
template <class P>
__device__ inline void __ExternalProductPolyHalfTRGSWNTT__(
    typename P::T* const out, const typename P::T* const poly,
    const NTTValueFor<P::n, sizeof(typename P::T) * 8>* const halftrgswntt,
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

    constexpr typename P::T decomp_offset = offsetgen<P>();
    constexpr int remaining_bits =
        std::numeric_limits<typename P::T>::digits - P::l * P::Bgbit;
    constexpr typename P::T roundoffset =
        remaining_bits > 0
            ? (static_cast<typename P::T>(1) << (remaining_bits - 1))
            : static_cast<typename P::T>(0);
    constexpr typename P::T decomp_mask =
        (static_cast<typename P::T>(1) << P::Bgbit) - 1;
    constexpr typename P::T decomp_half = static_cast<typename P::T>(1)
                                          << (P::Bgbit - 1);

    for (uint32_t digit = 0; digit < P::l; digit++) {
        if (tid < num_threads) {
#pragma unroll
            for (int e = 0; e < 2; e++) {
                const uint32_t i = tid + e * num_threads;
                typename P::T temp = poly[i] + decomp_offset + roundoffset;
                const int32_t digit_val = static_cast<int32_t>(
                    ((temp >> (std::numeric_limits<typename P::T>::digits -
                               (digit + 1) * P::Bgbit)) &
                     decomp_mask) -
                    decomp_half);
                sh_work[i] = signed_int_to_ntt_mod<N, sizeof(typename P::T) * 8>(digit_val);
            }
        }
        __syncthreads();

        if (tid < num_threads) {
            SmallForwardNTT<P::nbit, sizeof(typename P::T) * 8>(sh_work, ntt.forward_root_, tid);
        }
        else {
            for (int s = 0; s < SmallForwardNTTSyncCount<N>(); s++)
                __syncthreads();
        }

        if (tid < num_threads) {
#pragma unroll
            for (int e = 0; e < 2; e++) {
                const uint32_t i = tid + e * num_threads;
                const NTTValueFor<P::n, sizeof(typename P::T) * 8> ntt_val = sh_work[i];
                for (uint32_t out_k = 0; out_k <= P::k; out_k++) {
                    const size_t key_offset =
                        (static_cast<size_t>(digit) * (P::k + 1) + out_k) * N +
                        i;
                    sh_accum[out_k * N + i] = small_mod_madd<N, sizeof(typename P::T) * 8>(
                        ntt_val, __ldg(&halftrgswntt[key_offset]),
                        sh_accum[out_k * N + i]);
                }
            }
        }
        __syncthreads();
    }

    for (uint32_t k_idx = 0; k_idx <= P::k; k_idx++) {
        NTTValueFor<P::n, sizeof(typename P::T) * 8>* const sh_inv = &sh_accum[k_idx * N];
        if (tid < num_threads) {
            SmallInverseNTT<P::nbit, sizeof(typename P::T) * 8>(sh_inv, ntt.inverse_root_, ntt.n_inverse_,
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
                const typename P::T val = __TorusFromNTT__<P>(sh_inv[i]);
                out[k_idx * N + i] -= val;
            }
        }
        __syncthreads();
    }
}
#endif  // USE_FFT

template <class P>
__global__ __launch_bounds__(NUM_THREAD4HOMGATE<P>) void __EvalAutoKernel__(
    typename P::T* const out, const typename P::T* const in, const uint32_t d,
    const NTTValueFor<P::n, sizeof(typename P::T) * 8>* const evalautokey, const CuNTTHandler<P::n, sizeof(typename P::T) * 8> ntt)
{
    extern __shared__ char dyn_sh[];
    constexpr size_t fft_bytes = MEM4EXTERNALPRODUCT<P>;
    auto* sh_acc_ntt = reinterpret_cast<NTTValueFor<P::n, sizeof(typename P::T) * 8>*>(dyn_sh);
    auto* auto_poly = reinterpret_cast<typename P::T*>(dyn_sh + fft_bytes);
    const uint32_t tid = ThisThreadRankInBlock();
    const uint32_t bdim = ThisBlockSize();
    constexpr uint32_t total = (P::k + 1) * P::n;
#if defined(USE_FFT)
    constexpr uint32_t transform_size = P::n / 2;
#else
    constexpr uint32_t transform_size = P::n;
#endif
    constexpr size_t halftrgsw_elems =
        static_cast<size_t>(P::l) * (P::k + 1) * transform_size;

    for (uint32_t i = tid; i < total; i += bdim) out[i] = 0;
    __AutomorphismPolynomial__<P>(out + P::k * P::n, in + P::k * P::n, d);
    __syncthreads();

    for (uint32_t key_idx = 0; key_idx < P::k; key_idx++) {
        __AutomorphismPolynomial__<P>(auto_poly, in + key_idx * P::n, d);
        __syncthreads();
#if defined(USE_FFT)
        __ExternalProductPolyHalfTRGSWFFT__<P>(
            out, auto_poly, evalautokey + key_idx * halftrgsw_elems, sh_acc_ntt,
            ntt);
#else
        __ExternalProductPolyHalfTRGSWNTT__<P>(
            out, auto_poly, evalautokey + key_idx * halftrgsw_elems, sh_acc_ntt,
            ntt);
#endif
    }
}

template <class P>
__global__ void __CopyTRLWEBatch__(typename P::T* const out,
                                   const size_t out_stride,
                                   const typename P::T* const in,
                                   const size_t in_stride,
                                   const size_t batch_count)
{
    const size_t batch = blockIdx.x;
    if (batch >= batch_count) return;

    const uint32_t tid = ThisThreadRankInBlock();
    constexpr uint32_t total = (P::k + 1) * P::n;
    const uint32_t bdim = ThisBlockSize();
    typename P::T* const batch_out = out + batch * out_stride;
    const typename P::T* const batch_in = in + batch * in_stride;
    for (uint32_t i = tid; i < total; i += bdim) batch_out[i] = batch_in[i];
}

template <class P>
__global__ void __DivideTRLWEBy2Batch__(typename P::T* const trlwe,
                                        const size_t stride,
                                        const size_t batch_count)
{
    const size_t batch = blockIdx.x;
    if (batch >= batch_count) return;

    const uint32_t tid = ThisThreadRankInBlock();
    constexpr uint32_t total = (P::k + 1) * P::n;
    const uint32_t bdim = ThisBlockSize();
    typename P::T* const batch_trlwe = trlwe + batch * stride;
    for (uint32_t i = tid; i < total; i += bdim) batch_trlwe[i] >>= 1;
}

template <class P>
__global__ void __TRLWEAddInPlaceBatch__(typename P::T* const out,
                                         const size_t out_stride,
                                         const typename P::T* const addend,
                                         const size_t addend_stride,
                                         const size_t batch_count)
{
    const size_t batch = blockIdx.x;
    if (batch >= batch_count) return;

    const uint32_t tid = ThisThreadRankInBlock();
    constexpr uint32_t total = (P::k + 1) * P::n;
    const uint32_t bdim = ThisBlockSize();
    typename P::T* const batch_out = out + batch * out_stride;
    const typename P::T* const batch_addend = addend + batch * addend_stride;
    for (uint32_t i = tid; i < total; i += bdim)
        batch_out[i] += batch_addend[i];
}

template <class P>
__global__
__launch_bounds__(NUM_THREAD4HOMGATE<P>) void __EvalAutoBatchKernel__(
    typename P::T* const out, const size_t out_stride,
    const typename P::T* const in, const size_t in_stride, const uint32_t d,
    const NTTValueFor<P::n, sizeof(typename P::T) * 8>* const evalautokey, const CuNTTHandler<P::n, sizeof(typename P::T) * 8> ntt,
    const size_t batch_count)
{
    const size_t batch = blockIdx.x;
    if (batch >= batch_count) return;

    extern __shared__ char dyn_sh[];
    constexpr size_t fft_bytes = MEM4EXTERNALPRODUCT<P>;
    auto* sh_acc_ntt = reinterpret_cast<NTTValueFor<P::n, sizeof(typename P::T) * 8>*>(dyn_sh);
    auto* auto_poly = reinterpret_cast<typename P::T*>(dyn_sh + fft_bytes);

    const typename P::T* const batch_in = in + batch * in_stride;
    typename P::T* const batch_out = out + batch * out_stride;
    const uint32_t tid = ThisThreadRankInBlock();
    const uint32_t bdim = ThisBlockSize();
    constexpr uint32_t total = (P::k + 1) * P::n;
#if defined(USE_FFT)
    constexpr uint32_t transform_size = P::n / 2;
#else
    constexpr uint32_t transform_size = P::n;
#endif
    constexpr size_t halftrgsw_elems =
        static_cast<size_t>(P::l) * (P::k + 1) * transform_size;

    for (uint32_t i = tid; i < total; i += bdim) batch_out[i] = 0;
    __AutomorphismPolynomial__<P>(batch_out + P::k * P::n,
                                  batch_in + P::k * P::n, d);
    __syncthreads();

    for (uint32_t key_idx = 0; key_idx < P::k; key_idx++) {
        __AutomorphismPolynomial__<P>(auto_poly, batch_in + key_idx * P::n, d);
        __syncthreads();
#if defined(USE_FFT)
        __ExternalProductPolyHalfTRGSWFFT__<P>(
            batch_out, auto_poly, evalautokey + key_idx * halftrgsw_elems,
            sh_acc_ntt, ntt);
#else
        __ExternalProductPolyHalfTRGSWNTT__<P>(
            batch_out, auto_poly, evalautokey + key_idx * halftrgsw_elems,
            sh_acc_ntt, ntt);
#endif
    }
}

template <class P>
__global__ __launch_bounds__(NUM_THREAD4ANNIHILATE<P>, 2)
void __AnnihilateKeySwitchingFusedBatchKernel__(
    typename P::T* const out, const size_t out_stride,
    const typename P::T* const in, const size_t in_stride,
    const NTTValueFor<P::n, sizeof(typename P::T) * 8>* const ahk,
    const CuNTTHandler<P::n, sizeof(typename P::T) * 8> ntt,
    const size_t batch_count)
{
    const size_t batch = blockIdx.x;
    if (batch >= batch_count) return;

    using T = typename P::T;
    constexpr uint32_t N = P::n;
    constexpr uint32_t total = (P::k + 1) * N;
    constexpr uint32_t bdim = NUM_THREAD4ANNIHILATE<P>;
    const uint32_t tid = ThisThreadRankInBlock();

    extern __shared__ __align__(16) unsigned char fused_dyn_sh[];
#if defined(USE_FFT)
    constexpr uint32_t transform_size = N / 2;
    constexpr size_t work_bytes = USE_GPU_FFT_256_ANNIHILATE<P>
                                      ? (transform_size * sizeof(double2))
                                      : size_t(MEM4EXTERNALPRODUCT<P>);
#else
    constexpr uint32_t transform_size = N;
    constexpr size_t work_bytes = size_t(MEM4EXTERNALPRODUCT<P>);
#endif
    auto* const sh_acc_ntt =
        reinterpret_cast<NTTValueFor<N, sizeof(T) * 8>*>(fused_dyn_sh);
    T* const sh_trlwe = reinterpret_cast<T*>(fused_dyn_sh + work_bytes);
    T* const sh_auto_poly = sh_trlwe + total;

    const T* const batch_in = in + batch * in_stride;
    T* const batch_out = out + batch * out_stride;
    for (uint32_t i = tid; i < total; i += bdim) sh_trlwe[i] = batch_in[i];
    __syncthreads();

    constexpr size_t halftrgsw_elems =
        static_cast<size_t>(P::l) * (P::k + 1) * transform_size;
    constexpr size_t evalauto_key_elems =
        static_cast<size_t>(P::k) * halftrgsw_elems;

    constexpr T decomp_offset = offsetgen<P>();
    constexpr int remaining_bits =
        std::numeric_limits<T>::digits - P::l * P::Bgbit;
    constexpr T roundoffset =
        remaining_bits > 0 ? (static_cast<T>(1) << (remaining_bits - 1))
                           : static_cast<T>(0);
    constexpr T total_offset = decomp_offset + roundoffset;
    constexpr T decomp_mask = (static_cast<T>(1) << P::Bgbit) - 1;
    constexpr T decomp_half = static_cast<T>(1) << (P::Bgbit - 1);

    for (uint32_t bit = 0; bit < P::nbit; ++bit) {
        const uint32_t d = (1U << (bit + 1)) + 1U;
        for (uint32_t i = tid; i < total; i += bdim) sh_trlwe[i] >>= 1;
        __syncthreads();

        const auto* const evalautokey =
            ahk + static_cast<size_t>(bit) * evalauto_key_elems;

#if defined(USE_FFT)
        if constexpr (USE_GPU_FFT_256_ANNIHILATE<P>) {
            constexpr uint32_t HALF_N = N >> 1;
            constexpr uint32_t QUARTER_N = HALF_N >> 1;
            double2* const sh_fft = sh_acc_ntt;
            double2 acc_u[P::k + 1];
            double2 acc_v[P::k + 1];
#pragma unroll
            for (uint32_t out_k = 0; out_k <= P::k; ++out_k) {
                acc_u[out_k] = {0.0, 0.0};
                acc_v[out_k] = {0.0, 0.0};
            }

            const double2 tw_lo = __ldg(&ntt.twist_[tid]);
            const double2 tw_hi = __ldg(&ntt.twist_[tid + QUARTER_N]);

            for (uint32_t key_idx = 0; key_idx < P::k; ++key_idx) {
                __AutomorphismPolynomial__<P>(
                    sh_auto_poly, sh_trlwe + key_idx * N, d);
                __syncthreads();
                const double2* const halfkey =
                    evalautokey + static_cast<size_t>(key_idx) * halftrgsw_elems;

                const T t0 = sh_auto_poly[tid] + total_offset;
                const T t1 = sh_auto_poly[tid + HALF_N] + total_offset;
                const T t2 = sh_auto_poly[tid + QUARTER_N] + total_offset;
                const T t3 =
                    sh_auto_poly[tid + QUARTER_N + HALF_N] + total_offset;

                for (uint32_t digit = 0; digit < P::l; ++digit) {
                    const uint32_t shift =
                        std::numeric_limits<T>::digits - (digit + 1) * P::Bgbit;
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
                        double2{static_cast<double>(d0),
                                static_cast<double>(d1)} *
                        tw_lo;
                    const double2 tw1 =
                        double2{static_cast<double>(d2),
                                static_cast<double>(d3)} *
                        tw_hi;
                    sh_fft[tid] = tw0 + tw1;
                    sh_fft[tid + QUARTER_N] = tw0 - tw1;
                    __syncthreads();

                    double2 reg_u, reg_v;
                    GPUFFTForward512ToRegs(sh_fft, ntt.forward_root_, tid,
                                           reg_u, reg_v);

#pragma unroll
                    for (uint32_t out_k = 0; out_k <= P::k; ++out_k) {
                        const size_t key_base =
                            (static_cast<size_t>(digit) * (P::k + 1) + out_k) *
                                HALF_N +
                            tid;
                        const double2 ku = __ldg(&halfkey[key_base]);
                        const double2 kv =
                            __ldg(&halfkey[key_base + QUARTER_N]);
                        complex_madd(acc_u[out_k], reg_u, ku);
                        complex_madd(acc_v[out_k], reg_v, kv);
                    }
                    __syncthreads();
                }
            }

            __AutomorphismPolynomial__<P>(sh_auto_poly, sh_trlwe + P::k * N, d);
            __syncthreads();
            for (uint32_t i = tid; i < N; i += bdim)
                sh_trlwe[P::k * N + i] += sh_auto_poly[i];
            __syncthreads();

            const double2 utw_lo = __ldg(&ntt.untwist_[tid]);
            const double2 utw_hi = __ldg(&ntt.untwist_[tid + QUARTER_N]);
#pragma unroll
            for (uint32_t k_idx = 0; k_idx <= P::k; ++k_idx) {
                double2 out_lo, out_hi;
                GPUFFTInverse512FromRegs(sh_fft, ntt.inverse_root_, tid,
                                         acc_u[k_idx], acc_v[k_idx], out_lo,
                                         out_hi);
                const double2 val_lo = out_lo * utw_lo;
                const double2 val_hi = out_hi * utw_hi;
                sh_trlwe[k_idx * N + tid] -= __TorusFromDouble__<P>(val_lo.x);
                sh_trlwe[k_idx * N + tid + HALF_N] -=
                    __TorusFromDouble__<P>(val_lo.y);
                sh_trlwe[k_idx * N + tid + QUARTER_N] -=
                    __TorusFromDouble__<P>(val_hi.x);
                sh_trlwe[k_idx * N + tid + QUARTER_N + HALF_N] -=
                    __TorusFromDouble__<P>(val_hi.y);
                __syncthreads();
            }
        }
        else {
            constexpr uint32_t half_n = N / 2;
#ifdef USE_GPU_FFT
            constexpr uint32_t fft_threads = half_n >> 1;
#else
            constexpr uint32_t fft_threads = half_n / (Degree<N>::opt / 2);
#endif
            double2* const sh_fft = &sh_acc_ntt[0];
            double2* const sh_accum = &sh_acc_ntt[half_n];
            for (uint32_t i = tid; i < (P::k + 1) * half_n; i += bdim)
                sh_accum[i] = {0.0, 0.0};
            __syncthreads();

            for (uint32_t key_idx = 0; key_idx < P::k; ++key_idx) {
                __AutomorphismPolynomial__<P>(
                    sh_auto_poly, sh_trlwe + key_idx * N, d);
                __syncthreads();
                const double2* const halfkey =
                    evalautokey + static_cast<size_t>(key_idx) * halftrgsw_elems;

                for (uint32_t digit = 0; digit < P::l; ++digit) {
                    if (tid < half_n) {
                        const T temp_re = sh_auto_poly[tid] + total_offset;
                        const T temp_im =
                            sh_auto_poly[tid + half_n] + total_offset;
                        const uint32_t shift =
                            std::numeric_limits<T>::digits -
                            (digit + 1) * P::Bgbit;
                        const int32_t digit_re = static_cast<int32_t>(
                            ((temp_re >> shift) & decomp_mask) - decomp_half);
                        const int32_t digit_im = static_cast<int32_t>(
                            ((temp_im >> shift) & decomp_mask) - decomp_half);
                        double2 folded = {static_cast<double>(digit_re),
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
                        const double2 fft_val = sh_fft[tid];
                        for (uint32_t out_k = 0; out_k <= P::k; ++out_k) {
                            const size_t key_offset =
                                (static_cast<size_t>(digit) * (P::k + 1) +
                                 out_k) *
                                    half_n +
                                tid;
                            sh_accum[out_k * half_n + tid] +=
                                fft_val * __ldg(&halfkey[key_offset]);
                        }
                    }
                    __syncthreads();
                }
            }

            __AutomorphismPolynomial__<P>(sh_auto_poly, sh_trlwe + P::k * N, d);
            __syncthreads();
            for (uint32_t i = tid; i < N; i += bdim)
                sh_trlwe[P::k * N + i] += sh_auto_poly[i];
            __syncthreads();

            for (uint32_t k_idx = 0; k_idx <= P::k; ++k_idx) {
                double2* const sh_inv = &sh_accum[k_idx * half_n];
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
                    double2 val = sh_inv[tid];
#ifdef USE_GPU_FFT
                    val *= __ldg(&ntt.untwist_[tid]);
#endif
                    sh_trlwe[k_idx * N + tid] -= __TorusFromDouble__<P>(val.x);
                    sh_trlwe[k_idx * N + tid + half_n] -=
                        __TorusFromDouble__<P>(val.y);
                }
                __syncthreads();
            }
        }
#else
        constexpr uint32_t num_threads = N / 2;
        using NTTVal = NTTValueFor<N, sizeof(T) * 8>;
        NTTVal* const sh_work = &sh_acc_ntt[0];
        NTTVal* const sh_accum = &sh_acc_ntt[N];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && !defined(CUFHE_USE_HIP)
        constexpr int NativeAdd = (sizeof(T) == 8) ? 2 : 0;
#else
        constexpr int NativeAdd = 0;
#endif
        for (uint32_t i = tid; i < (P::k + 1) * N; i += num_threads)
            sh_accum[i] = 0;
        __syncthreads();

        for (uint32_t key_idx = 0; key_idx < P::k; ++key_idx) {
            __AutomorphismPolynomial__<P>(sh_auto_poly, sh_trlwe + key_idx * N, d);
            __syncthreads();
            const NTTVal* const halfkey =
                evalautokey + static_cast<size_t>(key_idx) * halftrgsw_elems;

            for (uint32_t digit = 0; digit < P::l; ++digit) {
                const uint32_t shift =
                    std::numeric_limits<T>::digits - (digit + 1) * P::Bgbit;
                if (tid < num_threads) {
#pragma unroll
                    for (int e = 0; e < 2; ++e) {
                        const uint32_t i = tid + e * num_threads;
                        const T temp = sh_auto_poly[i] + total_offset;
                        const int32_t digit_val = static_cast<int32_t>(
                            ((temp >> shift) & decomp_mask) - decomp_half);
                        sh_work[i] =
                            signed_int_to_ntt_mod<N, sizeof(T) * 8>(digit_val);
                    }
                }
                __syncthreads();

                if (tid < num_threads) {
                    SmallForwardNTT<P::nbit, sizeof(T) * 8, false, NativeAdd>(
                        sh_work, ntt.forward_root_, tid);
                }
                else {
                    for (int s = 0; s < SmallForwardNTTSyncCount<N>(); s++)
                        __syncthreads();
                }

                if (tid < num_threads) {
#pragma unroll
                    for (int e = 0; e < 2; ++e) {
                        const uint32_t i = tid + e * num_threads;
                        const NTTVal ntt_val = sh_work[i];
                        for (uint32_t out_k = 0; out_k <= P::k; ++out_k) {
                            const size_t key_offset =
                                (static_cast<size_t>(digit) * (P::k + 1) +
                                 out_k) *
                                    N +
                                i;
                            sh_accum[out_k * N + i] =
                                small_mod_madd<N, sizeof(T) * 8>(
                                    ntt_val, __ldg(&halfkey[key_offset]),
                                    sh_accum[out_k * N + i]);
                        }
                    }
                }
                __syncthreads();
            }
        }

        __AutomorphismPolynomial__<P>(sh_auto_poly, sh_trlwe + P::k * N, d);
        __syncthreads();
        for (uint32_t i = tid; i < N; i += bdim)
            sh_trlwe[P::k * N + i] += sh_auto_poly[i];
        __syncthreads();

        for (uint32_t k_idx = 0; k_idx <= P::k; ++k_idx) {
            NTTVal* const sh_inv = &sh_accum[k_idx * N];
            if (tid < num_threads) {
                SmallInverseNTT<P::nbit, sizeof(T) * 8, NativeAdd>(
                    sh_inv, ntt.inverse_root_, ntt.n_inverse_, tid);
            }
            else {
                for (int s = 0; s < SmallInverseNTTSyncCount<N>(); s++)
                    __syncthreads();
            }

            if (tid < num_threads) {
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const uint32_t i = tid + e * num_threads;
                    sh_trlwe[k_idx * N + i] -= __TorusFromNTT__<P>(sh_inv[i]);
                }
            }
            __syncthreads();
        }
#endif
    }

    for (uint32_t i = tid; i < total; i += bdim) batch_out[i] = sh_trlwe[i];
}

template <class P>
void AnnihilateKeyPolynomialGen(AnnihilateKeyPolynomial<P>& ahk,
                                const TFHEpp::Key<P>& key)
{
    for (uint32_t bit = 0; bit < P::nbit; bit++) {
        const uint32_t d = (1U << (bit + 1)) + 1U;
        for (uint32_t key_idx = 0; key_idx < P::k; key_idx++) {
            TFHEpp::Polynomial<P> partkey{};
            for (uint32_t i = 0; i < P::n; i++)
                partkey[i] = key[key_idx * P::n + i];

            TFHEpp::Polynomial<P> autokey{};
            TFHEpp::Automorphism<P>(autokey, partkey, d);
            TFHEpp::halftrgswSymEncrypt<P>(ahk[bit][key_idx], autokey, key);
        }
    }
}

template <class P>
void AnnihilateKeyPolynomialGen(AnnihilateKeyPolynomial<P>& ahk,
                                const TFHEpp::SecretKey& sk)
{
    AnnihilateKeyPolynomialGen<P>(ahk, sk.key.getIndependent<P>());
}

template <class P>
void AnnihilateKeyPolynomialToDevice(const AnnihilateKeyPolynomial<P>& ahk,
                                     const int gpuNum)
{
    static_assert(P::l̅ == 1 && P::l̅ₐ == 1,
                  "CUDA annihilate currently supports standard decomposition");
    auto& storage = AnnihilateKeyStorage<P>();
    constexpr uint32_t rows = P::nbit * P::k * P::l * (P::k + 1);
    constexpr size_t poly_elems = static_cast<size_t>(rows) * P::n;
    const size_t poly_bytes = poly_elems * sizeof(typename P::T);
    const size_t fft_bytes =
        AnnihilateKeyElements<P>() * sizeof(NTTValueFor<P::n, sizeof(typename P::T) * 8>);

    std::vector<typename P::T> packed(poly_elems);
    size_t row = 0;
    for (uint32_t bit = 0; bit < P::nbit; bit++) {
        for (uint32_t key_idx = 0; key_idx < P::k; key_idx++) {
            for (uint32_t digit = 0; digit < P::l; digit++) {
                for (uint32_t out_k = 0; out_k <= P::k; out_k++) {
                    const auto& poly = ahk[bit][key_idx][digit][out_k];
                    for (uint32_t i = 0; i < P::n; i++)
                        packed[row * P::n + i] = poly[i];
                    row++;
                }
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
        __HalfTRGSWPolynomialToFFT__<P>
            <<<rows, P::n / 2>>>(storage[i], d_poly, *AnnihilateHandler<P>(i));
#else
        __HalfTRGSWPolynomialToNTT__<P>
            <<<rows, P::n / 2>>>(storage[i], d_poly, *AnnihilateHandler<P>(i));
#endif
        CuCheckError();
        CuSafeCall(cudaFree(d_poly));
    }
}

template <class P>
void DeleteAnnihilateKey(const int gpuNum)
{
    auto& storage = AnnihilateKeyStorage<P>();
    for (size_t i = 0; i < storage.size(); i++) {
        cudaSetDevice(i);
        cudaFree(storage[i]);
    }
    storage.clear();
}

template <class P>
void AnnihilateKeySwitchingWithWorkspace(typename P::T* const out,
                                         const typename P::T* const in,
                                         typename P::T* const evaledauto,
                                         const cudaStream_t st,
                                         const int gpuNum)
{
    if constexpr (USE_FUSED_ANNIHILATE<P>) {
        AnnihilateKeySwitchingBatchWithWorkspace<P>(
            out, 0, in, 0, evaledauto, 0, 1, st, gpuNum);
        return;
    }

    cudaSetDevice(gpuNum);
    auto& storage = AnnihilateKeyStorage<P>();
    const NTTValueFor<P::n, sizeof(typename P::T) * 8>* const ahk = storage[gpuNum];
    auto* const handler = AnnihilateHandler<P>(gpuNum);

    constexpr size_t trlwe_bytes = (P::k + 1) * P::n * sizeof(typename P::T);
    CuSafeCall(
        cudaMemcpyAsync(out, in, trlwe_bytes, cudaMemcpyDeviceToDevice, st));

    constexpr size_t evalauto_key_elems = EvalAutoKeyElements<P>();
    constexpr size_t shmem = MEM4EXTERNALPRODUCT<P> + P::n * sizeof(typename P::T);
    static bool evalauto_attribute_set = false;
    if (!evalauto_attribute_set) {
        CuSafeCall(cudaFuncSetAttribute(
            __EvalAutoKernel__<P>, cudaFuncAttributeMaxDynamicSharedMemorySize,
            shmem));
        evalauto_attribute_set = true;
    }

    for (uint32_t bit = 0; bit < P::nbit; bit++) {
        __DivideTRLWEBy2__<P><<<1, NUM_THREAD4HOMGATE<P>, 0, st>>>(out);
        const uint32_t d = (1U << (bit + 1)) + 1U;
        __EvalAutoKernel__<P><<<1, NUM_THREAD4HOMGATE<P>, shmem, st>>>(
            evaledauto, out, d, ahk + bit * evalauto_key_elems, *handler);
        __TRLWEAddInPlace__<P>
            <<<1, NUM_THREAD4HOMGATE<P>, 0, st>>>(out, evaledauto);
    }

    CuCheckError();
}

template <class P>
void AnnihilateKeySwitchingBatchWithWorkspace(
    typename P::T* const out, const size_t out_stride,
    const typename P::T* const in, const size_t in_stride,
    typename P::T* const evaledauto, const size_t evaledauto_stride,
    const size_t batch_count, const cudaStream_t st, const int gpuNum)
{
    if (batch_count == 0) return;

    cudaSetDevice(gpuNum);
    auto& storage = AnnihilateKeyStorage<P>();
    const NTTValueFor<P::n, sizeof(typename P::T) * 8>* const ahk = storage[gpuNum];
    auto* const handler = AnnihilateHandler<P>(gpuNum);

    if constexpr (USE_FUSED_ANNIHILATE<P>) {
        constexpr size_t shmem = MEM4ANNIHILATE_FUSED<P>;
        static bool fused_attr_set[16] = {};
        if (gpuNum < 0 || gpuNum >= 16 || !fused_attr_set[gpuNum]) {
            CuSafeCall(cudaFuncSetAttribute(
                __AnnihilateKeySwitchingFusedBatchKernel__<P>,
                cudaFuncAttributeMaxDynamicSharedMemorySize, shmem));
#if !defined(CUFHE_USE_HIP)
            const int carveout = shmem > 49152 ? 70
                               : shmem >= 24576 ? 55
                                                : 35;
            cudaFuncSetAttribute(
                __AnnihilateKeySwitchingFusedBatchKernel__<P>,
                cudaFuncAttributePreferredSharedMemoryCarveout, carveout);
#endif
            if (gpuNum >= 0 && gpuNum < 16) fused_attr_set[gpuNum] = true;
        }
        __AnnihilateKeySwitchingFusedBatchKernel__<P>
            <<<batch_count, NUM_THREAD4ANNIHILATE<P>, shmem, st>>>(
                out, out_stride, in, in_stride, ahk, *handler, batch_count);
        CuCheckError();
        return;
    }

    constexpr size_t evalauto_key_elems = EvalAutoKeyElements<P>();
    constexpr size_t shmem = MEM4EXTERNALPRODUCT<P> + P::n * sizeof(typename P::T);
    static bool evalauto_batch_attribute_set = false;
    if (!evalauto_batch_attribute_set) {
        CuSafeCall(cudaFuncSetAttribute(
            __EvalAutoBatchKernel__<P>,
            cudaFuncAttributeMaxDynamicSharedMemorySize, shmem));
        evalauto_batch_attribute_set = true;
    }

    __CopyTRLWEBatch__<P><<<batch_count, NUM_THREAD4HOMGATE<P>, 0, st>>>(
        out, out_stride, in, in_stride, batch_count);
    for (uint32_t bit = 0; bit < P::nbit; bit++) {
        __DivideTRLWEBy2Batch__<P>
            <<<batch_count, NUM_THREAD4HOMGATE<P>, 0, st>>>(out, out_stride,
                                                            batch_count);
        const uint32_t d = (1U << (bit + 1)) + 1U;
        __EvalAutoBatchKernel__<P>
            <<<batch_count, NUM_THREAD4HOMGATE<P>, shmem, st>>>(
                evaledauto, evaledauto_stride, out, out_stride, d,
                ahk + bit * evalauto_key_elems, *handler, batch_count);
        __TRLWEAddInPlaceBatch__<P>
            <<<batch_count, NUM_THREAD4HOMGATE<P>, 0, st>>>(
                out, out_stride, evaledauto, evaledauto_stride, batch_count);
    }

    CuCheckError();
}

template <class P>
void AnnihilateKeySwitching(typename P::T* const out,
                            const typename P::T* const in,
                            const cudaStream_t st, const int gpuNum)
{
    constexpr size_t trlwe_bytes = (P::k + 1) * P::n * sizeof(typename P::T);
    typename P::T* evaledauto = nullptr;
    CuSafeCall(cudaMalloc(&evaledauto, trlwe_bytes));
    AnnihilateKeySwitchingWithWorkspace<P>(out, in, evaledauto, st, gpuNum);
    CuSafeCall(cudaFree(evaledauto));
}

#define INST(P)                                                              \
    template void AnnihilateKeyPolynomialGen<P>(AnnihilateKeyPolynomial<P>&, \
                                                const TFHEpp::Key<P>&);      \
    template void AnnihilateKeyPolynomialGen<P>(AnnihilateKeyPolynomial<P>&, \
                                                const TFHEpp::SecretKey&);   \
    template void AnnihilateKeyPolynomialToDevice<P>(                        \
        const AnnihilateKeyPolynomial<P>&, const int);                       \
    template void DeleteAnnihilateKey<P>(const int);                         \
    template void AnnihilateKeySwitchingWithWorkspace<P>(                    \
        typename P::T* const, const typename P::T* const,                    \
        typename P::T* const, const cudaStream_t, const int);                \
    template void AnnihilateKeySwitchingBatchWithWorkspace<P>(               \
        typename P::T* const, const size_t, const typename P::T* const,      \
        const size_t, typename P::T* const, const size_t, const size_t,      \
        const cudaStream_t, const int);                                      \
    template void AnnihilateKeySwitching<P>(typename P::T* const,            \
                                            const typename P::T* const,      \
                                            const cudaStream_t, const int)

INST(TFHEpp::lvl1param);
#if !defined(USE_BLOCK_BINARY) && !defined(USE_CONCRETE)
INST(TFHEpp::AHlvl1param);
#endif
INST(TFHEpp::lvl2param);
#if !defined(USE_BLOCK_BINARY) && !defined(USE_CONCRETE)
INST(TFHEpp::AHlvl2param);
#endif
#ifdef USE_DIFFERENT_AH_PARAM
INST(TFHEpp::cbAHlvl2param);
#endif

#undef INST

}  // namespace cufhe
