/**
 * Copyright 2018 Wei Dai <wdai3141@gmail.com>
 *
 * Permission is hereby granted, free of charge, to any person obtaining a
 * copy of this software and associated documentation files (the "Software"),
 * to deal in the Software without restriction, including without limitation
 * the rights to use, copy, modify, merge, publish, distribute, sublicense,
 * and/or sell copies of the Software, and to permit persons to whom the
 * Software is furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
 * FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
 * DEALINGS IN THE SOFTWARE.
 */

#include <algorithm>
#include <atomic>
#include <include/bootstrap_gpu.cuh>
#include <tfhe/cloudkey.hpp>
#include <include/cufhe_gpu.cuh>
#include <include/error_gpu.cuh>
#include <include/gatebootstrapping_gpu.cuh>
#include <include/keyswitch_gpu.cuh>
#include <include/ntt_small_modulus.cuh>
#include <include/utils_gpu.cuh>
#include <limits>
#include <memory>
#include <mulfft.hpp>
#include <mutex>
#include <stdexcept>
#include <string_view>
#include <thread>
#include <vector>

#if defined(CUFHE_COOPERATIVE_NAND) || defined(CUFHE_COOPERATIVE_FFT_NAND)
#if defined(CUFHE_USE_HIP)
#include <hip/hip_cooperative_groups.h>
#else
#include <cooperative_groups.h>
#endif
#endif

namespace cufhe {

#if defined(CUFHE_COOPERATIVE_NAND) || defined(CUFHE_COOPERATIVE_FFT_NAND)
namespace {
std::vector<cudaMemPool_t> cooperative_scratch_pools;
void InitializeCooperativeScratchPools(int gpu_count);
void DeleteCooperativeScratchPools();
}
#endif

using namespace std;
using namespace TFHEpp;

vector<NTTValue*> bk_ntts;
vector<CuNTTHandler<>*> ntt_handlers;

// lvl02 storage (lvl0 -> lvl2 bootstrapping)
vector<NTTValueFor<TFHEpp::lvl2param::n, 64>*> bk_ntts_lvl02;
vector<CuNTTHandler<TFHEpp::lvl2param::n, 64>*> ntt_handlers_lvl02;

template <class P>
auto& BootstrappingKeyStorage()
{
    if constexpr (sizeof(typename P::T) == 8) {
        return bk_ntts_lvl02;
    }
    else {
        static_assert(sizeof(typename P::T) == 4,
                      "Unsupported bootstrapping ring size");
        return bk_ntts;
    }
}

#ifdef USE_FFT

// ============================================================================
// FFT mode: BSK conversion to Fourier domain
// ============================================================================

#ifdef USE_GPU_FFT

/**
 * __TRGSW2FFT__ (GPU-FFT variant): Convert BSK polynomial to Fourier domain
 * Uses fold + twist + GPUFFTForward
 * Generic for both uint32_t (lvl1) and uint64_t (lvl2) Torus types
 */
template <class P = TFHEpp::lvl1param>
__global__ void __TRGSW2FFT__(NTTValue* const bk_fft,
                              const typename P::T* const bk,
                              CuNTTHandler<P::n, sizeof(typename P::T) * 8> ntt)
{
    constexpr uint32_t N = P::n;
    constexpr uint32_t HALF_N = N >> 1;
    constexpr uint32_t FFT_THREADS = HALF_N >> 1;

    __shared__ double2 sh_fft[HALF_N];

    const int in_index =
        blockIdx.z * (BootstrappingTRGSWRows<P> * (P::k + 1) * N) +
        blockIdx.y * N;
    const int out_index =
        blockIdx.z * (BootstrappingTRGSWRows<P> * (P::k + 1) * HALF_N) +
        blockIdx.y * HALF_N;

    const uint32_t tid = threadIdx.x;

    // Load + normalize + fold + twist
    constexpr double norm =
        1.0 /
        static_cast<double>(
            1ULL << (std::numeric_limits<typename P::T>::digits / 2)) /
        static_cast<double>(
            1ULL << (std::numeric_limits<typename P::T>::digits -
                     std::numeric_limits<typename P::T>::digits / 2));
    if (tid < HALF_N) {
        double re =
            static_cast<double>(static_cast<std::make_signed_t<typename P::T>>(
                bk[in_index + tid])) *
            norm;
        double im =
            static_cast<double>(static_cast<std::make_signed_t<typename P::T>>(
                bk[in_index + tid + HALF_N])) *
            norm;
        double2 folded = {re, im};
        double2 tw = __ldg(&ntt.twist_[tid]);
        sh_fft[tid] = folded * tw;
    }
    __syncthreads();

    if (tid < FFT_THREADS || cufhe::GPUFFTAllThreads) {
        GPUFFTForward<N>(sh_fft, ntt.forward_root_, tid);
    }
    else {
        for (int s = 0; s < GPUFFTSharedSyncCount<N>(); s++) __syncthreads();
    }

    if constexpr (USE_GPU_FFT_256_BLOCK_BINARY<P>) {
        // Store even frequencies [0,2,...,510] in [0..255] and odd frequencies
        // [1,3,...,511] in [256..511] for 100% coalesced stride-1 warp loads.
        if (tid < FFT_THREADS) {
            bk_fft[out_index + tid] = sh_fft[2 * tid];
            bk_fft[out_index + FFT_THREADS + tid] = sh_fft[2 * tid + 1];
        }
    }
    else if (tid < HALF_N) {
        bk_fft[out_index + tid] = sh_fft[tid];
    }
}

#else  // !USE_GPU_FFT (tfhe-rs FFT)

/**
 * __TRGSW2FFT__ (tfhe-rs variant): Convert BSK polynomial to Fourier domain
 * Uses simple pack + NSMFFT_direct
 */
template <class P = TFHEpp::lvl1param>
__global__ void __TRGSW2FFT__(NTTValue* const bk_fft,
                              const typename P::T* const bk,
                              CuNTTHandler<P::n, sizeof(typename P::T) * 8> ntt)
{
    constexpr uint32_t N = P::n;
    constexpr uint32_t HALF_N = N >> 1;
    constexpr uint32_t FFT_THREADS = HALF_N / (Degree<N>::opt / 2);

    __shared__ double2 sh_fft[HALF_N];

    const int in_index =
        blockIdx.z * (BootstrappingTRGSWRows<P> * (P::k + 1) * N) +
        blockIdx.y * N;
    const int out_index =
        blockIdx.z * (BootstrappingTRGSWRows<P> * (P::k + 1) * HALF_N) +
        blockIdx.y * HALF_N;

    const uint32_t tid = threadIdx.x;

    constexpr double norm = 1.0 / 4294967296.0;  // 1 / 2^32
    if (tid < HALF_N) {
        sh_fft[tid] = {
            static_cast<double>(static_cast<int32_t>(bk[in_index + tid])) *
                norm,
            static_cast<double>(
                static_cast<int32_t>(bk[in_index + tid + HALF_N])) *
                norm};
    }
    __syncthreads();

    if (tid < FFT_THREADS) {
        NSMFFT_direct<HalfDegree<Degree<N>>>(sh_fft);
    }
    else {
        for (int s = 0; s < 11; s++) __syncthreads();
    }

    if (tid < HALF_N) {
        bk_fft[out_index + tid] = sh_fft[tid];
    }
}

#endif  // USE_GPU_FFT

void TRGSW2NTT(cuFHETRGSWNTTlvl1& trgswntt,
               const TFHEpp::TRGSW<TFHEpp::lvl1param>& trgsw, Stream& st)
{
    cudaSetDevice(st.device_id());
    TFHEpp::lvl1param::T* d_trgsw;
    cudaMalloc((void**)&d_trgsw, sizeof(trgsw));
    cudaMemcpyAsync(d_trgsw, trgsw.data(), sizeof(trgsw),
                    cudaMemcpyHostToDevice, st.st());

    constexpr uint32_t num_threads = lvl1param::n >> 1;  // N/2
    dim3 grid(1, BootstrappingTRGSWRows<lvl1param> * (lvl1param::k + 1), 1);
    dim3 block(num_threads);
    __TRGSW2FFT__<<<grid, block, 0, st.st()>>>(
        trgswntt.trgswdevices[st.device_id()], d_trgsw,
        *ntt_handlers[st.device_id()]);
    CuCheckError();
    cudaMemcpyAsync(trgswntt.trgswhost.data(),
                    trgswntt.trgswdevices[st.device_id()],
                    cuFHETRGSWNTTlvl1::kNumElements * sizeof(NTTValue),
                    cudaMemcpyDeviceToHost, st.st());
    cudaFree(d_trgsw);
}

void InitializeNTThandlers(const int gpuNum)
{
#ifdef USE_GPU_FFT
    // GPU-FFT mode: generate tables and allocate per-GPU device memory
    CuNTTHandler<>::Create();
#if defined(CUFHE_COOPERATIVE_FFT_NAND)
    InitializeCooperativeScratchPools(gpuNum);
#endif
    for (int i = 0; i < gpuNum; i++) {
        cudaSetDevice(i);
        ntt_handlers.push_back(new CuNTTHandler<>());
        ntt_handlers[i]->SetDevicePointers(i);
        cudaDeviceSynchronize();
        CuCheckError();
    }
#else
    // tfhe-rs FFT mode: twiddles are in __device__ memory, no per-GPU
    // initialization needed
    for (int i = 0; i < gpuNum; i++) {
        cudaSetDevice(i);
        ntt_handlers.push_back(new CuNTTHandler<>());
        cudaDeviceSynchronize();
        CuCheckError();
    }
#endif
}

template <class P>
void BootstrappingKeyToNTT(const BootstrappingKey<P>& bk, const int gpuNum)
{
    constexpr uint32_t N = P::targetP::n;
    constexpr uint32_t HALF_N = N >> 1;

    auto& bk_storage = BootstrappingKeyStorage<typename P::targetP>();

    bk_storage.resize(gpuNum);
    for (int i = 0; i < gpuNum; i++) {
        cudaSetDevice(i);

        // FFT BSK: n_lwe * (k+1)*l * (k+1) * (N/2) double2 elements
        size_t fft_elems = static_cast<size_t>(P::domainP::n) *
                           BootstrappingTRGSWRows<typename P::targetP> *
                           (P::targetP::k + 1) * HALF_N;
        cudaMalloc((void**)&bk_storage[i], sizeof(NTTValue) * fft_elems);

        typename P::targetP::T* d_bk;
        cudaMalloc((void**)&d_bk, sizeof(bk));
        cudaMemcpy(d_bk, bk.data(), sizeof(bk), cudaMemcpyHostToDevice);

        cudaDeviceSynchronize();
        CuCheckError();

        // Grid: 1 x ((k+1)*l*(k+1)) x n_lwe
        dim3 grid(
            1,
            BootstrappingTRGSWRows<typename P::targetP> * (P::targetP::k + 1),
            P::domainP::n);
        dim3 block(N >> NTT_THREAD_UNITBIT);
        if constexpr (sizeof(typename P::targetP::T) == 8) {
            __TRGSW2FFT__<typename P::targetP>
                <<<grid, block>>>(bk_storage[i], d_bk, *ntt_handlers_lvl02[i]);
        }
        else {
            __TRGSW2FFT__<typename P::targetP>
                <<<grid, block>>>(bk_storage[i], d_bk, *ntt_handlers[i]);
        }
        cudaDeviceSynchronize();
        CuCheckError();

        cudaFree(d_bk);
    }
}
#define INST(P)                                                           \
    template void BootstrappingKeyToNTT<P>(const BootstrappingKey<P>& bk, \
                                           const int gpuNum)
INST(TFHEpp::lvl01param);
INST(TFHEpp::lvl02param);
INST(TFHEpp::lvlh2param);
#ifdef USE_DIFFERENT_BR_PARAM
INST(TFHEpp::cblvl02param);
INST(TFHEpp::cblvlh2param);
#endif
#undef INST

#ifdef USE_KEY_BUNDLE
template <class P>
void BootstrappingKeyBundleToNTT(const BootstrappingKey<P>& bk,
                                 const int gpuNum)
{
    constexpr uint32_t N = P::targetP::n;
    constexpr uint32_t HALF_N = N >> 1;
    constexpr uint32_t num_pairs = P::domainP::k * P::domainP::n / P::Addends;
    constexpr uint32_t bk_elements_per_pair = (1 << P::Addends) - 1;  // 3
    constexpr uint32_t trgsw_polys =
        BootstrappingTRGSWRows<typename P::targetP> * (P::targetP::k + 1);
    constexpr size_t total_fft_elems = static_cast<size_t>(num_pairs) *
                                       bk_elements_per_pair * trgsw_polys *
                                       HALF_N;

    auto& bk_storage = BootstrappingKeyStorage<typename P::targetP>();

    bk_storage.resize(gpuNum);
    for (int i = 0; i < gpuNum; i++) {
        cudaSetDevice(i);

        cudaMalloc((void**)&bk_storage[i], sizeof(NTTValue) * total_fft_elems);

        typename P::targetP::T* d_bk;
        size_t bk_byte_size = sizeof(bk);
        cudaMalloc((void**)&d_bk, bk_byte_size);
        cudaMemcpy(d_bk, bk.data(), bk_byte_size, cudaMemcpyHostToDevice);

        cudaDeviceSynchronize();
        CuCheckError();

        // Grid: 1 x trgsw_polys x (num_pairs * bk_elements_per_pair)
        dim3 grid(1, trgsw_polys, num_pairs * bk_elements_per_pair);
        dim3 block(HALF_N);
        if constexpr (sizeof(typename P::targetP::T) == 8) {
            __TRGSW2FFT__<typename P::targetP>
                <<<grid, block>>>(bk_storage[i], d_bk, *ntt_handlers_lvl02[i]);
        }
        else {
            __TRGSW2FFT__<<<grid, block>>>(bk_storage[i], d_bk,
                                           *ntt_handlers[i]);
        }
        cudaDeviceSynchronize();
        CuCheckError();

        cudaFree(d_bk);
    }
}
#define INST(P)                                   \
    template void BootstrappingKeyBundleToNTT<P>( \
        const BootstrappingKey<P>& bk, const int gpuNum)
INST(TFHEpp::lvl01param);
INST(TFHEpp::lvl02param);
INST(TFHEpp::lvlh2param);
#ifdef USE_DIFFERENT_BR_PARAM
INST(TFHEpp::cblvl02param);
INST(TFHEpp::cblvlh2param);
#endif
#undef INST
#endif  // USE_KEY_BUNDLE

void DeleteBootstrappingKeyNTT(const int gpuNum)
{
    for (size_t i = 0; i < bk_ntts.size(); i++) {
        cudaSetDevice(i);
        cudaFree(bk_ntts[i]);
        delete ntt_handlers[i];
    }
    bk_ntts.clear();
    ntt_handlers.clear();
#if defined(CUFHE_COOPERATIVE_FFT_NAND)
    if (ntt_handlers_lvl02.empty()) DeleteCooperativeScratchPools();
#endif
}

void InitializeNTThandlers_lvl02(const int gpuNum)
{
    CuNTTHandler<TFHEpp::lvl2param::n, 64>::Create();
#if defined(CUFHE_COOPERATIVE_FFT_NAND)
    InitializeCooperativeScratchPools(gpuNum);
#endif
    for (int i = 0; i < gpuNum; i++) {
        cudaSetDevice(i);
        ntt_handlers_lvl02.push_back(new CuNTTHandler<TFHEpp::lvl2param::n, 64>());
        ntt_handlers_lvl02[i]->SetDevicePointers(i);
        cudaDeviceSynchronize();
        CuCheckError();
    }
}

void DeleteBootstrappingKeyNTT_lvl02(const int gpuNum)
{
    for (size_t i = 0; i < bk_ntts_lvl02.size(); i++) {
        cudaSetDevice(i);
        cudaFree(bk_ntts_lvl02[i]);
    }
    bk_ntts_lvl02.clear();
    for (size_t i = 0; i < ntt_handlers_lvl02.size(); i++) {
        delete ntt_handlers_lvl02[i];
    }
    ntt_handlers_lvl02.clear();
    CuNTTHandler<TFHEpp::lvl2param::n, 64>::Destroy();
#if defined(CUFHE_COOPERATIVE_FFT_NAND)
    if (ntt_handlers.empty()) DeleteCooperativeScratchPools();
#endif
}

void BootstrappingKeyFlatToNTT_lvl02(
    const TFHEpp::TRGSW<TFHEpp::lvl2param>* flat_bk,
    const uint32_t num_elements, const int gpuNum)
{
    using tgtP = TFHEpp::lvl2param;
    constexpr uint32_t N = tgtP::n;
    constexpr uint32_t HALF_N = N >> 1;
    constexpr uint32_t trgsw_polys =
        BootstrappingTRGSWRows<tgtP> * (tgtP::k + 1);

    size_t fft_elems = static_cast<size_t>(num_elements) * trgsw_polys * HALF_N;

    bk_ntts_lvl02.resize(gpuNum);
    for (int i = 0; i < gpuNum; i++) {
        cudaSetDevice(i);

        cudaMalloc((void**)&bk_ntts_lvl02[i], sizeof(NTTValue) * fft_elems);

        // Copy flat TRGSW array to device
        size_t bk_bytes =
            static_cast<size_t>(num_elements) * sizeof(TFHEpp::TRGSW<tgtP>);
        typename tgtP::T* d_bk;
        cudaMalloc((void**)&d_bk, bk_bytes);
        cudaMemcpy(d_bk, flat_bk, bk_bytes, cudaMemcpyHostToDevice);
        cudaDeviceSynchronize();
        CuCheckError();

        dim3 grid(1, trgsw_polys, num_elements);
        dim3 block(N >> NTT_THREAD_UNITBIT);
        __TRGSW2FFT__<tgtP>
            <<<grid, block>>>(bk_ntts_lvl02[i], d_bk, *ntt_handlers_lvl02[i]);
        cudaDeviceSynchronize();
        CuCheckError();

        cudaFree(d_bk);
    }
}

#else  // !USE_FFT

// ============================================================================
// NTT mode: BSK conversion to NTT domain (existing implementation)
// ============================================================================

template <class P = TFHEpp::lvl1param>
__global__ void __TRGSW2NTT__(NTTValueFor<P::n, sizeof(typename P::T) * 8>* const bk_ntt,
                              const typename P::T* const bk,
                              CuNTTHandler<P::n, sizeof(typename P::T) * 8> ntt)
{
    __shared__ NTTValueFor<P::n, sizeof(typename P::T) * 8> sh_temp[P::n];
    const int index =
        blockIdx.z * (BootstrappingTRGSWRows<P> * (P::k + 1) * P::n) +
        blockIdx.y * (P::k + 1) * P::n + blockIdx.x * P::n;
    const uint32_t tid = threadIdx.x;
    const uint32_t bdim = blockDim.x;
    // Load and convert each element: Torus -> NTT mod
    for (int i = tid; i < P::n; i += bdim) {
        sh_temp[i] = torus_to_ntt_mod<P::n, sizeof(typename P::T) * 8>(bk[index + i]);
    }
    __syncthreads();

    // Forward NTT
    SmallForwardNTT<P::nbit, sizeof(typename P::T) * 8>(sh_temp, ntt.forward_root_, tid);

    // Store result
    for (int i = tid; i < P::n; i += bdim) {
        bk_ntt[index + i] = sh_temp[i];
    }
}

void TRGSW2NTT(cuFHETRGSWNTTlvl1& trgswntt,
               const TFHEpp::TRGSW<TFHEpp::lvl1param>& trgsw, Stream& st)
{
    cudaSetDevice(st.device_id());
    TFHEpp::lvl1param::T* d_trgsw;
    cudaMalloc((void**)&d_trgsw, sizeof(trgsw));
    cudaMemcpyAsync(d_trgsw, trgsw.data(), sizeof(trgsw),
                    cudaMemcpyHostToDevice, st.st());

    constexpr uint32_t num_threads = lvl1param::n >> 1;  // N/2
    dim3 grid(lvl1param::k + 1, BootstrappingTRGSWRows<lvl1param>, 1);
    dim3 block(num_threads);
    __TRGSW2NTT__<<<grid, block, 0, st.st()>>>(
        trgswntt.trgswdevices[st.device_id()], d_trgsw,
        *ntt_handlers[st.device_id()]);
    CuCheckError();
    // Copy NTT results back to host (NTTValue sized)
    cudaMemcpyAsync(trgswntt.trgswhost.data(),
                    trgswntt.trgswdevices[st.device_id()],
                    cuFHETRGSWNTTlvl1::kNumElements * sizeof(NTTValue),
                    cudaMemcpyDeviceToHost, st.st());
    cudaFree(d_trgsw);
}

void InitializeNTThandlers(const int gpuNum)
{
#if defined(CUFHE_COOPERATIVE_NAND)
    InitializeCooperativeScratchPools(gpuNum);
#endif
    for (int i = 0; i < gpuNum; i++) {
        cudaSetDevice(i);

        ntt_handlers.push_back(new CuNTTHandler<>());
        ntt_handlers[i]->Create();
        ntt_handlers[i]->CreateConstant();
        ntt_handlers[i]->SetDevicePointers(
            i);  // Set device pointers for this GPU
        cudaDeviceSynchronize();
        CuCheckError();
    }
}

template <class P>
void BootstrappingKeyToNTT(const BootstrappingKey<P>& bk, const int gpuNum)
{
    constexpr uint32_t N = P::targetP::n;

    auto& bk_storage = BootstrappingKeyStorage<typename P::targetP>();

    bk_storage.resize(gpuNum);
    for (int i = 0; i < gpuNum; i++) {
        cudaSetDevice(i);

        cudaMalloc((void**)&bk_storage[i],
                   sizeof(NTTValueFor<N, sizeof(typename P::targetP::T) * 8>) * P::domainP::n *
                       BootstrappingTRGSWRows<typename P::targetP> *
                       (P::targetP::k + 1) * N);

        typename P::targetP::T* d_bk;
        cudaMalloc((void**)&d_bk, sizeof(bk));
        cudaMemcpy(d_bk, bk.data(), sizeof(bk), cudaMemcpyHostToDevice);

        cudaDeviceSynchronize();
        CuCheckError();

        dim3 grid(P::targetP::k + 1,
                  BootstrappingTRGSWRows<typename P::targetP>, P::domainP::n);
        dim3 block(N >> NTT_THREAD_UNITBIT);
        if constexpr (sizeof(typename P::targetP::T) == 8) {
            __TRGSW2NTT__<typename P::targetP>
                <<<grid, block>>>(bk_storage[i], d_bk, *ntt_handlers_lvl02[i]);
        }
        else {
            __TRGSW2NTT__<typename P::targetP>
                <<<grid, block>>>(bk_storage[i], d_bk, *ntt_handlers[i]);
        }
        cudaDeviceSynchronize();
        CuCheckError();

        cudaFree(d_bk);
    }
}
#define INST(P)                                                           \
    template void BootstrappingKeyToNTT<P>(const BootstrappingKey<P>& bk, \
                                           const int gpuNum)
INST(TFHEpp::lvl01param);
INST(TFHEpp::lvl02param);
INST(TFHEpp::lvlh2param);
#ifdef USE_DIFFERENT_BR_PARAM
INST(TFHEpp::cblvl02param);
INST(TFHEpp::cblvlh2param);
#endif
#undef INST

#ifdef USE_KEY_BUNDLE
template <class P>
void BootstrappingKeyBundleToNTT(const BootstrappingKey<P>& bk,
                                 const int gpuNum)
{
    constexpr uint32_t N = P::targetP::n;
    constexpr uint32_t num_pairs = P::domainP::k * P::domainP::n / P::Addends;
    constexpr uint32_t bk_elements_per_pair =
        (1 << P::Addends) - 1;  // 3 for Addends=2
    constexpr uint32_t trgsw_polys =
        BootstrappingTRGSWRows<typename P::targetP> * (P::targetP::k + 1);
    constexpr size_t total_ntt_elems =
        static_cast<size_t>(num_pairs) * bk_elements_per_pair * trgsw_polys * N;

    auto& bk_storage = BootstrappingKeyStorage<typename P::targetP>();

    bk_storage.resize(gpuNum);
    for (int i = 0; i < gpuNum; i++) {
        cudaSetDevice(i);

        cudaMalloc((void**)&bk_storage[i],
                   sizeof(NTTValueFor<N, sizeof(typename P::targetP::T) * 8>) * total_ntt_elems);

        typename P::targetP::T* d_bk;
        size_t bk_byte_size = sizeof(bk);
        cudaMalloc((void**)&d_bk, bk_byte_size);
        cudaMemcpy(d_bk, bk.data(), bk_byte_size, cudaMemcpyHostToDevice);

        cudaDeviceSynchronize();
        CuCheckError();

        dim3 grid(P::targetP::k + 1,
                  BootstrappingTRGSWRows<typename P::targetP>,
                  num_pairs * bk_elements_per_pair);
        dim3 block(N >> NTT_THREAD_UNITBIT);
        if constexpr (sizeof(typename P::targetP::T) == 8) {
            __TRGSW2NTT__<typename P::targetP>
                <<<grid, block>>>(bk_storage[i], d_bk, *ntt_handlers_lvl02[i]);
        }
        else {
            __TRGSW2NTT__<typename P::targetP>
                <<<grid, block>>>(bk_storage[i], d_bk, *ntt_handlers[i]);
        }
        cudaDeviceSynchronize();
        CuCheckError();

        cudaFree(d_bk);
    }
}
#define INST(P)                                   \
    template void BootstrappingKeyBundleToNTT<P>( \
        const BootstrappingKey<P>& bk, const int gpuNum)
INST(TFHEpp::lvl01param);
INST(TFHEpp::lvl02param);
INST(TFHEpp::lvlh2param);
#ifdef USE_DIFFERENT_BR_PARAM
INST(TFHEpp::cblvl02param);
INST(TFHEpp::cblvlh2param);
#endif
#undef INST
#endif  // USE_KEY_BUNDLE

void DeleteBootstrappingKeyNTT(const int gpuNum)
{
    for (size_t i = 0; i < bk_ntts.size(); i++) {
        cudaSetDevice(i);
        cudaFree(bk_ntts[i]);

        ntt_handlers[i]->Destroy();
        delete ntt_handlers[i];
    }
    ntt_handlers.clear();
#if defined(CUFHE_COOPERATIVE_NAND)
    if (ntt_handlers_lvl02.empty()) DeleteCooperativeScratchPools();
#endif
}

void InitializeNTThandlers_lvl02(const int gpuNum)
{
    CuNTTHandler<TFHEpp::lvl2param::n, 64>::Create();
#if defined(CUFHE_COOPERATIVE_NAND)
    InitializeCooperativeScratchPools(gpuNum);
#endif
    for (int i = 0; i < gpuNum; i++) {
        cudaSetDevice(i);
        ntt_handlers_lvl02.push_back(new CuNTTHandler<TFHEpp::lvl2param::n, 64>());
        ntt_handlers_lvl02[i]->SetDevicePointers(i);
        cudaDeviceSynchronize();
        CuCheckError();
    }
}

void DeleteBootstrappingKeyNTT_lvl02(const int gpuNum)
{
    (void)gpuNum;
    for (size_t i = 0; i < bk_ntts_lvl02.size(); i++) {
        cudaSetDevice(i);
        cudaFree(bk_ntts_lvl02[i]);
    }
    bk_ntts_lvl02.clear();

    for (size_t i = 0; i < ntt_handlers_lvl02.size(); i++) {
        delete ntt_handlers_lvl02[i];
    }
    ntt_handlers_lvl02.clear();
    CuNTTHandler<TFHEpp::lvl2param::n, 64>::Destroy();
#if defined(CUFHE_COOPERATIVE_NAND)
    if (ntt_handlers.empty()) DeleteCooperativeScratchPools();
#endif
}

void BootstrappingKeyFlatToNTT_lvl02(
    const TFHEpp::TRGSW<TFHEpp::lvl2param>* flat_bk,
    const uint32_t num_elements, const int gpuNum)
{
    using tgtP = TFHEpp::lvl2param;
    constexpr uint32_t N = tgtP::n;
    constexpr uint32_t trgsw_polys =
        BootstrappingTRGSWRows<tgtP> * (tgtP::k + 1);

    size_t ntt_elems = static_cast<size_t>(num_elements) * trgsw_polys * N;

    bk_ntts_lvl02.resize(gpuNum);
    for (int i = 0; i < gpuNum; i++) {
        cudaSetDevice(i);

        cudaMalloc((void**)&bk_ntts_lvl02[i],
                   sizeof(NTTValueFor<N, 64>) * ntt_elems);

        size_t bk_bytes =
            static_cast<size_t>(num_elements) * sizeof(TFHEpp::TRGSW<tgtP>);
        typename tgtP::T* d_bk;
        cudaMalloc((void**)&d_bk, bk_bytes);
        cudaMemcpy(d_bk, flat_bk, bk_bytes, cudaMemcpyHostToDevice);
        cudaDeviceSynchronize();
        CuCheckError();

        dim3 grid(tgtP::k + 1, BootstrappingTRGSWRows<tgtP>, num_elements);
        dim3 block(N >> NTT_THREAD_UNITBIT);
        __TRGSW2NTT__<tgtP>
            <<<grid, block>>>(bk_ntts_lvl02[i], d_bk, *ntt_handlers_lvl02[i]);
        cudaDeviceSynchronize();
        CuCheckError();

        cudaFree(d_bk);
    }
}

#endif  // USE_FFT

// ============================================================================
// CMUX operation
// ============================================================================

#ifdef USE_FFT

#ifdef USE_GPU_FFT

__global__
__launch_bounds__(NUM_THREAD4HOMGATE<TFHEpp::lvl1param>, MIN_BLOCKS4HOMGATE<TFHEpp::lvl1param>) void __CMUXNTT__(
    TFHEpp::lvl1param::T* out, const NTTValue* const tgsw_fft,
    const TFHEpp::lvl1param::T* const trlwe1,
    const TFHEpp::lvl1param::T* const trlwe0, const CuNTTHandler<> ntt)
{
    const uint32_t tid = ThisThreadRankInBlock();

    constexpr uint32_t N = lvl1param::n;
    constexpr uint32_t HALF_N = N >> 1;
    constexpr uint32_t NUM_THREADS = N >> 1;
    constexpr uint32_t FFT_THREADS = HALF_N >> 1;  // 256

    extern __shared__ NTTValue sh_cmux[];
    double2* const sh_fft = &sh_cmux[0];
    double2* const sh_accum = &sh_cmux[HALF_N];

    for (int i = tid; i < (lvl1param::k + 1) * HALF_N; i += NUM_THREADS) {
        sh_accum[i] = {0.0, 0.0};
    }
    __syncthreads();

    constexpr uint32_t decomp_mask = (1 << lvl1param::Bgbit) - 1;
    constexpr int32_t decomp_half = 1 << (lvl1param::Bgbit - 1);
    constexpr uint32_t decomp_offset = offsetgen<lvl1param>();
    constexpr typename lvl1param::T roundoffset =
        1ULL << (std::numeric_limits<typename lvl1param::T>::digits -
                 lvl1param::l * lvl1param::Bgbit - 1);

    for (int j = 0; j <= lvl1param::k; j++) {
        for (int digit = 0; digit < lvl1param::l; digit++) {
            if (tid < HALF_N) {
                typename lvl1param::T temp_re = trlwe1[j * N + tid] -
                                                trlwe0[j * N + tid] +
                                                decomp_offset + roundoffset;
                int32_t digit_re = static_cast<int32_t>(
                    ((temp_re >>
                      (std::numeric_limits<typename lvl1param::T>::digits -
                       (digit + 1) * lvl1param::Bgbit)) &
                     decomp_mask) -
                    decomp_half);

                typename lvl1param::T temp_im = trlwe1[j * N + tid + HALF_N] -
                                                trlwe0[j * N + tid + HALF_N] +
                                                decomp_offset + roundoffset;
                int32_t digit_im = static_cast<int32_t>(
                    ((temp_im >>
                      (std::numeric_limits<typename lvl1param::T>::digits -
                       (digit + 1) * lvl1param::Bgbit)) &
                     decomp_mask) -
                    decomp_half);

                // Fold + twist
                double2 folded = {static_cast<double>(digit_re),
                                  static_cast<double>(digit_im)};
                double2 tw = __ldg(&ntt.twist_[tid]);
                sh_fft[tid] = folded * tw;
            }
            __syncthreads();

            if (tid < FFT_THREADS || cufhe::GPUFFTAllThreads) {
                GPUFFTForward<N>(sh_fft, ntt.forward_root_, tid);
            }
            else {
                for (int s = 0; s < GPUFFTSharedSyncCount<N>(); s++)
                    __syncthreads();
            }

            int digit_linear = j * lvl1param::l + digit;
            if (tid < HALF_N) {
                double2 fft_val = sh_fft[tid];
                const uint32_t bk_idx =
                    USE_GPU_FFT_256_BLOCK_BINARY<lvl1param>
                        ? ((tid & 1) ? ((HALF_N >> 1) + (tid >> 1)) : (tid >> 1))
                        : tid;
#pragma unroll
                for (int out_k = 0; out_k <= lvl1param::k; out_k++) {
                    double2 bk_val = __ldg(
                        &tgsw_fft[((lvl1param::k + 1) * digit_linear + out_k) *
                                      HALF_N +
                                  bk_idx]);
                    sh_accum[out_k * HALF_N + tid] += fft_val * bk_val;
                }
            }
            __syncthreads();
        }
    }

    constexpr double denorm = 4294967296.0;  // 2^32
    for (int k_idx = 0; k_idx <= lvl1param::k; k_idx++) {
        double2* const sh_inv = &sh_accum[k_idx * HALF_N];
        if (tid < FFT_THREADS || cufhe::GPUFFTAllThreads) {
            GPUFFTInverse<N>(sh_inv, ntt.inverse_root_, tid);
        }
        else {
            for (int s = 0; s < GPUFFTSharedSyncCount<N>(); s++)
                __syncthreads();
        }

        if (tid < HALF_N) {
            double2 val = sh_inv[tid];
            double2 utw = __ldg(&ntt.untwist_[tid]);
            val = val * utw;
            out[k_idx * N + tid] = trlwe0[k_idx * N + tid] +
                                   static_cast<uint32_t>(static_cast<int64_t>(
                                       llrint(val.x * denorm)));
            out[k_idx * N + tid + HALF_N] =
                trlwe0[k_idx * N + tid + HALF_N] +
                static_cast<uint32_t>(
                    static_cast<int64_t>(llrint(val.y * denorm)));
        }
        __syncthreads();
    }
}

#else  // !USE_GPU_FFT (tfhe-rs FFT CMUX)

__global__
__launch_bounds__(NUM_THREAD4HOMGATE<TFHEpp::lvl1param>, MIN_BLOCKS4HOMGATE<TFHEpp::lvl1param>) void __CMUXNTT__(
    TFHEpp::lvl1param::T* out, const NTTValue* const tgsw_fft,
    const TFHEpp::lvl1param::T* const trlwe1,
    const TFHEpp::lvl1param::T* const trlwe0, const CuNTTHandler<> ntt)
{
    const uint32_t tid = ThisThreadRankInBlock();

    constexpr uint32_t N = lvl1param::n;
    constexpr uint32_t HALF_N = N >> 1;
    constexpr uint32_t NUM_THREADS = N >> 1;
    constexpr uint32_t FFT_THREADS = HALF_N / (Degree<N>::opt / 2);

    extern __shared__ NTTValue sh_cmux[];
    double2* const sh_fft = &sh_cmux[0];
    double2* const sh_accum = &sh_cmux[HALF_N];

    for (int i = tid; i < (lvl1param::k + 1) * HALF_N; i += NUM_THREADS) {
        sh_accum[i] = {0.0, 0.0};
    }
    __syncthreads();

    constexpr uint32_t decomp_mask = (1 << lvl1param::Bgbit) - 1;
    constexpr int32_t decomp_half = 1 << (lvl1param::Bgbit - 1);
    constexpr uint32_t decomp_offset = offsetgen<lvl1param>();
    constexpr typename lvl1param::T roundoffset =
        1ULL << (std::numeric_limits<typename lvl1param::T>::digits -
                 lvl1param::l * lvl1param::Bgbit - 1);

    for (int j = 0; j <= lvl1param::k; j++) {
        for (int digit = 0; digit < lvl1param::l; digit++) {
            if (tid < HALF_N) {
                typename lvl1param::T temp_re = trlwe1[j * N + tid] -
                                                trlwe0[j * N + tid] +
                                                decomp_offset + roundoffset;
                int32_t digit_re = static_cast<int32_t>(
                    ((temp_re >>
                      (std::numeric_limits<typename lvl1param::T>::digits -
                       (digit + 1) * lvl1param::Bgbit)) &
                     decomp_mask) -
                    decomp_half);

                typename lvl1param::T temp_im = trlwe1[j * N + tid + HALF_N] -
                                                trlwe0[j * N + tid + HALF_N] +
                                                decomp_offset + roundoffset;
                int32_t digit_im = static_cast<int32_t>(
                    ((temp_im >>
                      (std::numeric_limits<typename lvl1param::T>::digits -
                       (digit + 1) * lvl1param::Bgbit)) &
                     decomp_mask) -
                    decomp_half);

                sh_fft[tid] = {static_cast<double>(digit_re),
                               static_cast<double>(digit_im)};
            }
            __syncthreads();

            if (tid < FFT_THREADS) {
                NSMFFT_direct<HalfDegree<Degree<N>>>(sh_fft);
            }
            else {
                for (int s = 0; s < 11; s++) __syncthreads();
            }

            int digit_linear = j * lvl1param::l + digit;
            if (tid < HALF_N) {
                double2 fft_val = sh_fft[tid];
                const uint32_t bk_idx =
                    USE_GPU_FFT_256_BLOCK_BINARY<lvl1param>
                        ? ((tid & 1) ? ((HALF_N >> 1) + (tid >> 1)) : (tid >> 1))
                        : tid;
#pragma unroll
                for (int out_k = 0; out_k <= lvl1param::k; out_k++) {
                    double2 bk_val = __ldg(
                        &tgsw_fft[((lvl1param::k + 1) * digit_linear + out_k) *
                                      HALF_N +
                                  bk_idx]);
                    sh_accum[out_k * HALF_N + tid] += fft_val * bk_val;
                }
            }
            __syncthreads();
        }
    }

    constexpr double denorm = 4294967296.0;  // 2^32
    for (int k_idx = 0; k_idx <= lvl1param::k; k_idx++) {
        double2* const sh_inv = &sh_accum[k_idx * HALF_N];
        if (tid < FFT_THREADS) {
            NSMFFT_inverse<HalfDegree<Degree<N>>>(sh_inv);
        }
        else {
            for (int s = 0; s < 11; s++) __syncthreads();
        }

        if (tid < HALF_N) {
            double2 val = sh_inv[tid];
            out[k_idx * N + tid] = trlwe0[k_idx * N + tid] +
                                   static_cast<uint32_t>(static_cast<int64_t>(
                                       llrint(val.x * denorm)));
            out[k_idx * N + tid + HALF_N] =
                trlwe0[k_idx * N + tid + HALF_N] +
                static_cast<uint32_t>(
                    static_cast<int64_t>(llrint(val.y * denorm)));
        }
        __syncthreads();
    }
}

#endif  // USE_GPU_FFT

#else  // !USE_FFT

__global__
__launch_bounds__(NUM_THREAD4HOMGATE<TFHEpp::lvl1param>, MIN_BLOCKS4HOMGATE<TFHEpp::lvl1param>) void __CMUXNTT__(
    TFHEpp::lvl1param::T* out, const NTTValue* const tgsw_ntt,
    const TFHEpp::lvl1param::T* const trlwe1,
    const TFHEpp::lvl1param::T* const trlwe0, const CuNTTHandler<> ntt)
{
    const uint32_t tid = ThisThreadRankInBlock();

    constexpr uint32_t N = lvl1param::n;
    constexpr uint32_t NUM_THREADS = N >> 1;  // 512

    extern __shared__ NTTValue sh_cmux[];
    NTTValue* const sh_work =
        &sh_cmux[0];  // Working buffer for NTT (N elements)
    NTTValue* const sh_accum =
        &sh_cmux[N];  // Accumulated results ((k+1)*N elements)

    // Initialize accumulated results to zero
    if (tid < NUM_THREADS) {
        for (int k_idx = 0; k_idx <= lvl1param::k; k_idx++) {
            sh_accum[k_idx * N + tid] = 0;
            sh_accum[k_idx * N + tid + NUM_THREADS] = 0;
        }
    }
    __syncthreads();

    // Decomposition constants
    constexpr uint32_t decomp_mask = (1 << lvl1param::Bgbit) - 1;
    constexpr int32_t decomp_half = 1 << (lvl1param::Bgbit - 1);
    constexpr uint32_t decomp_offset = offsetgen<lvl1param>();
    constexpr typename lvl1param::T roundoffset =
        1ULL << (std::numeric_limits<typename lvl1param::T>::digits -
                 lvl1param::l * lvl1param::Bgbit - 1);

    // Process each TRLWE component and decomposition level sequentially
    for (int j = 0; j <= lvl1param::k; j++) {
        for (int digit = 0; digit < lvl1param::l; digit++) {
            // Step 1: Decompose (trlwe1 - trlwe0) for component j, digit
            if (tid < NUM_THREADS) {
#pragma unroll
                for (int e = 0; e < 2; e++) {
                    int i = tid + e * NUM_THREADS;
                    typename lvl1param::T temp = trlwe1[j * N + i] -
                                                 trlwe0[j * N + i] +
                                                 decomp_offset + roundoffset;
                    int32_t digit_val = static_cast<int32_t>(
                        ((temp >>
                          (std::numeric_limits<typename lvl1param::T>::digits -
                           (digit + 1) * lvl1param::Bgbit)) &
                         decomp_mask) -
                        decomp_half);
                    sh_work[i] = signed_int_to_ntt_mod<N>(digit_val);
                }
            }
            __syncthreads();

            // Step 2: Forward NTT on decomposed polynomial
            if (tid < NUM_THREADS) {
                SmallForwardNTT<lvl1param::nbit>(sh_work, ntt.forward_root_,
                                                 tid);
            }
            else {
                for (int s = 0; s < SmallForwardNTTSyncCount<N>(); s++)
                    __syncthreads();
            }

            // Step 3: Multiply with TRGSW_NTT and accumulate
            int digit_linear = j * lvl1param::l + digit;
            if (tid < NUM_THREADS) {
#pragma unroll
                for (int e = 0; e < 2; e++) {
                    int i = tid + e * NUM_THREADS;
                    NTTValue ntt_val = sh_work[i];
#pragma unroll
                    for (int out_k = 0; out_k <= lvl1param::k; out_k++) {
                        NTTValue bk_val = __ldg(
                            &tgsw_ntt[(((lvl1param::k + 1) * digit_linear +
                                        out_k)
                                       << lvl1param::nbit) +
                                      i]);
                        sh_accum[out_k * N + i] = small_mod_madd<N>(
                            ntt_val, bk_val, sh_accum[out_k * N + i]);
                    }
                }
            }
            __syncthreads();
        }
    }

    // Step 4: Inverse NTT on accumulated results, modswitch, add to trlwe0,
    // write out Operate directly on sh_accum to avoid copying to sh_work
    for (int k_idx = 0; k_idx <= lvl1param::k; k_idx++) {
        NTTValue* const sh_ntt_buf = &sh_accum[k_idx * N];

        // Inverse NTT directly on accumulator buffer
        if (tid < NUM_THREADS) {
            SmallInverseNTT<lvl1param::nbit>(sh_ntt_buf, ntt.inverse_root_,
                                             ntt.n_inverse_, tid);
        }
        else {
            for (int s = 0; s < SmallInverseNTTSyncCount<N>(); s++)
                __syncthreads();
        }

        // Convert with modulus switching and add to trlwe0
        if (tid < NUM_THREADS) {
#pragma unroll
            for (int e = 0; e < 2; e++) {
                int i = tid + e * NUM_THREADS;
                out[k_idx * N + i] = trlwe0[k_idx * N + i] +
                                     ntt_mod_to_torus32<N>(sh_ntt_buf[i]);
            }
        }
        __syncthreads();
    }
}

#endif  // USE_FFT

namespace {

struct CachedDeviceInfo {
    std::atomic<bool> ready{false};
    cudaDeviceProp prop{};
    int mem_pools_supported = 0;
};
constexpr int kMaxCachedGpus = 16;
CachedDeviceInfo g_device_info_cache[kMaxCachedGpus];
std::mutex g_device_info_mutex;

inline const CachedDeviceInfo& GetCachedDeviceInfo(int gpu)
{
    if (gpu >= 0 && gpu < kMaxCachedGpus &&
        g_device_info_cache[gpu].ready.load(std::memory_order_acquire)) {
        return g_device_info_cache[gpu];
    }
    std::lock_guard<std::mutex> lock(g_device_info_mutex);
    if (gpu >= 0 && gpu < kMaxCachedGpus) {
        auto& info = g_device_info_cache[gpu];
        if (!info.ready.load(std::memory_order_relaxed)) {
            CuSafeCall(cudaGetDeviceProperties(&info.prop, gpu));
            CuSafeCall(cudaDeviceGetAttribute(
                &info.mem_pools_supported,
                cudaDevAttrMemoryPoolsSupported, gpu));
            info.ready.store(true, std::memory_order_release);
        }
        return info;
    }
    static thread_local CachedDeviceInfo fallback;
    CuSafeCall(cudaGetDeviceProperties(&fallback.prop, gpu));
    CuSafeCall(cudaDeviceGetAttribute(
        &fallback.mem_pools_supported,
        cudaDevAttrMemoryPoolsSupported, gpu));
    return fallback;
}

struct ShmemConfigSlot {
    std::atomic<uintptr_t> fn{0};
    int gpu = -1;
    std::atomic<size_t> bytes{0};
};
constexpr size_t kShmemConfigSlots = 256;
ShmemConfigSlot g_shmem_config_cache[kShmemConfigSlots];
std::mutex g_shmem_config_mutex;

struct OccupancySlot {
    std::atomic<uintptr_t> fn{0};
    int gpu = -1;
    int threads = 0;
    size_t bytes = 0;
    int active = 0;
};
constexpr size_t kOccupancySlots = 128;
OccupancySlot g_occupancy_cache[kOccupancySlots];
std::mutex g_occupancy_mutex;

inline size_t HashKernelKey(uintptr_t fn, int gpu, size_t extra)
{
    uintptr_t h = fn ^ (uintptr_t(gpu + 1) * 0x9e3779b97f4a7c15ULL) ^
                  (extra * 0xbf58476d1ce4e5b9ULL);
    h ^= h >> 33;
    h *= 0xff51afd7ed558ccdULL;
    h ^= h >> 33;
    return static_cast<size_t>(h);
}

inline int GetCachedMaxActiveBlocks(const void* kernel, int threads,
                                    size_t shared_bytes, int gpu)
{
    const uintptr_t fn = reinterpret_cast<uintptr_t>(kernel);
    const size_t mask = kOccupancySlots - 1;
    const size_t start =
        HashKernelKey(fn, gpu, shared_bytes ^ (size_t(threads) << 32)) & mask;
    for (size_t probe = 0; probe < kOccupancySlots; ++probe) {
        const auto& slot = g_occupancy_cache[(start + probe) & mask];
        const uintptr_t cur = slot.fn.load(std::memory_order_acquire);
        if (cur == 0) break;
        if (cur == fn && slot.gpu == gpu && slot.threads == threads &&
            slot.bytes == shared_bytes) {
            return slot.active;
        }
    }
    int active = 0;
    CuSafeCall(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &active, kernel, threads, shared_bytes));
    std::lock_guard<std::mutex> lock(g_occupancy_mutex);
    for (size_t probe = 0; probe < kOccupancySlots; ++probe) {
        auto& slot = g_occupancy_cache[(start + probe) & mask];
        const uintptr_t cur = slot.fn.load(std::memory_order_relaxed);
        if (cur == fn && slot.gpu == gpu && slot.threads == threads &&
            slot.bytes == shared_bytes) {
            return slot.active;
        }
        if (cur == 0) {
            slot.gpu = gpu;
            slot.threads = threads;
            slot.bytes = shared_bytes;
            slot.active = active;
            slot.fn.store(fn, std::memory_order_release);
            break;
        }
    }
    return active;
}

}  // namespace

template <class Kernel>
inline void ConfigureGateSharedMemory(Kernel kernel, size_t shared_bytes,
                                      int gpu = -1, int min_blocks = 2)
{
    if (gpu < 0) CuSafeCall(cudaGetDevice(&gpu));
    const uintptr_t fn = reinterpret_cast<uintptr_t>(kernel);
    const size_t cache_tag = shared_bytes | (static_cast<size_t>(min_blocks) << 48);
    const size_t mask = kShmemConfigSlots - 1;
    const size_t start = HashKernelKey(fn, gpu, 0) & mask;
    for (size_t probe = 0; probe < kShmemConfigSlots; ++probe) {
        const auto& slot = g_shmem_config_cache[(start + probe) & mask];
        const uintptr_t cur = slot.fn.load(std::memory_order_acquire);
        if (cur == 0) break;
        if (cur == fn && slot.gpu == gpu) {
            if (slot.bytes.load(std::memory_order_acquire) == cache_tag)
                return;
            break;
        }
    }

    auto apply_attrs = [&]() {
        CuSafeCall(cudaFuncSetAttribute(
            kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
            shared_bytes));
#if !defined(CUFHE_USE_HIP)
        const size_t sm_shared =
            shared_bytes * static_cast<size_t>(min_blocks > 0 ? min_blocks : 1);
        if (sm_shared > 131072) {
            cudaFuncSetAttribute(
                kernel, cudaFuncAttributePreferredSharedMemoryCarveout,
                cudaSharedmemCarveoutMaxShared);
        }
        else if (sm_shared > 98304) {
            cudaFuncSetAttribute(
                kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 70);
        }
        else if (sm_shared > 49152) {
            cudaFuncSetAttribute(
                kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 55);
        }
        else if (sm_shared >= 16384) {
            cudaFuncSetAttribute(
                kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 35);
        }
#endif
    };

    std::lock_guard<std::mutex> lock(g_shmem_config_mutex);
    for (size_t probe = 0; probe < kShmemConfigSlots; ++probe) {
        auto& slot = g_shmem_config_cache[(start + probe) & mask];
        const uintptr_t cur = slot.fn.load(std::memory_order_relaxed);
        if (cur == fn && slot.gpu == gpu &&
            slot.bytes.load(std::memory_order_relaxed) == cache_tag) {
            return;
        }
        if (cur == 0 || (cur == fn && slot.gpu == gpu)) {
            apply_attrs();
            slot.gpu = gpu;
            slot.bytes.store(cache_tag, std::memory_order_release);
            slot.fn.store(fn, std::memory_order_release);
            return;
        }
    }

    apply_attrs();
}

template <class brP, class iksP>
__global__
__launch_bounds__(NUM_THREAD4BLOCKBINARY_GATE<typename brP::targetP>, MIN_BLOCKS4HOMGATE<typename brP::targetP>) void __Bootstrap__(
    typename iksP::targetP::T* const out,
    const typename brP::domainP::T* const in, const typename brP::targetP::T mu,
    const NTTValueFor<brP::targetP::n, sizeof(typename brP::targetP::T) * 8>* const bk,
    const typename iksP::targetP::T* const ksk,
    const CuNTTHandler<brP::targetP::n, sizeof(typename brP::targetP::T) * 8> ntt)
{
    __shared__
        typename brP::targetP::T tlwe[(brP::targetP::k + 1) * brP::targetP::n];

#if defined(USE_CUDA_PAIRED_NTT_WARP) && !defined(USE_FFT) && \
    defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr size_t prepared_bytes =
        ((iksP::domainP::k * iksP::domainP::n -
          (use_subset_key_switch<iksP> ? iksP::targetP::k * iksP::targetP::n : 0)) *
             iksP::t + 1) * sizeof(uint32_t);
    if constexpr (std::is_same_v<iksP, TFHEpp::lvl10param> &&
                  prepared_bytes <= MEM4HOMGATE<typename brP::targetP>) {
        extern __shared__ char generic_scratch[];
        __BlindRotate__<brP, false, false, 0, true, /*KeySwitchAfter31=*/true>(
            tlwe, in, mu, bk, ntt);
        KeySwitchPrepared32<iksP, NUM_THREAD4BLOCKBINARY_GATE<typename brP::targetP>, true>(
            out, tlwe, ksk, reinterpret_cast<uint32_t*>(generic_scratch));
    } else
#endif
    {
        __BlindRotate__<brP>(tlwe, in, mu, bk, ntt);
        KeySwitch<iksP>(out, tlwe, ksk);
    }
}

// template <class iksP, class bkP>
// __global__ __launch_bounds__(NUM_THREAD4HOMGATE) void __Bootstrap__(
//     typename iksP::domainP::T* const out, const typename iksP::domainP::T*
//     const in, const typename bkP::targetP::T mu, const NTTValue* const bk,
//     const typename iksP::targetP::T* const ksk, const CuNTTHandler<> ntt)
// {
//     __shared__ typename bkP::targetP::T
//     tlwe[iksP::targetP::k*iksP::targetP::n+1];

//     KeySwitch<iksP>(tlwe, in, ksk);
//     __threadfence();
//     __BlindRotate__<bkP>(out,tlwe,mu,bk,ntt);
//     __threadfence();
// }

template <class P>
__global__ __launch_bounds__(NUM_THREAD4BLOCKBINARY_GATE<typename P:: targetP>, MIN_BLOCKS4HOMGATE<typename P:: targetP>) void __BlindRotateGlobal__(TFHEpp::lvl1param::T* const
                                                     out,
                                                 const TFHEpp::lvl0param::
                                                     T* const in,
                                                 const TFHEpp::lvl1param::T mu,
                                                 const NTTValue* const bk,
#ifdef USE_KEY_BUNDLE
                                                 const NTTValue* const
                                                     one_trgsw_ntt,
                                                 const NTTValue* const xai_ntt,
#endif
                                                 const CuNTTHandler<P::targetP::n, sizeof(typename P::targetP::T) * 8>
                                                     ntt)
{
#ifdef USE_KEY_BUNDLE
    __BlindRotateKeyBundle__<P>(out, in, mu, bk, one_trgsw_ntt, xai_ntt, ntt);
#else
    __BlindRotate__<P>(out, in, mu, bk, ntt);
#endif
}

__global__ __launch_bounds__(NUM_THREAD4HOMGATE<TFHEpp:: lvl1param>, MIN_BLOCKS4HOMGATE<TFHEpp:: lvl1param>) void __SEIandBootstrap2TRLWE__(TFHEpp::lvl1param::
                                                           T* const out,
                                                       const TFHEpp::lvl1param::
                                                           T* const in,
                                                       const TFHEpp::lvl1param::
                                                           T mu,
                                                       const NTTValue* const bk,
                                                       const TFHEpp::lvl0param::
                                                           T* const ksk,
#ifdef USE_KEY_BUNDLE
                                                       const NTTValue* const
                                                           one_trgsw_ntt,
                                                       const NTTValue* const
                                                           xai_ntt,
#endif
                                                       const CuNTTHandler<> ntt)
{
    extern __shared__ NTTValue sh[];
#ifdef USE_FFT
    // Shared memory layout for FFT mode:
    // Accumulate uses (N/2 + (k+1)*N/2) double2 = (k+2)*N/2 double2
    // After that: tlwe needs (k+1)*N uint32_t, tlwelvl0 needs lvl0 TLWE
    // uint32_t Convert byte offset: (k+2)*N/2 double2 = (k+2)*N/2 * 16 bytes In
    // NTTValue (double2) units: (k+2)*N/2
    constexpr size_t acc_ntt_elems = (lvl1param::k + 2) * (lvl1param::n / 2);
#ifndef USE_KEY_BUNDLE
    NTTValue* sh_acc_ntt = &sh[0];
#endif
    TFHEpp::lvl1param::T* tlwe = (TFHEpp::lvl1param::T*)&sh[acc_ntt_elems];
    // tlwe occupies (k+1)*N uint32_t = (k+1)*N*4 bytes = (k+1)*N/4 double2
    // elements
    constexpr size_t tlwe_in_nttval =
        ((lvl1param::k + 1) * lvl1param::n * sizeof(uint32_t) +
         sizeof(NTTValue) - 1) /
        sizeof(NTTValue);
    lvl0param::T* tlwelvl0 = (lvl0param::T*)&sh[acc_ntt_elems + tlwe_in_nttval];
#else
    // Shared memory layout for NTT mode (all uint32_t / NTTValue):
    // [0, (k+2)*N): sh_acc_ntt for Accumulate (working buf + accum)
    // [(k+2)*N, (2k+3)*N): tlwe (TRLWE with (k+1)*N elements)
    // [(2k+3)*N, ...): tlwelvl0 (lvl0 TLWE)
#ifndef USE_KEY_BUNDLE
    NTTValue* sh_acc_ntt = &sh[0];
#endif
    TFHEpp::lvl1param::T* tlwe =
        (TFHEpp::lvl1param::T*)&sh[(lvl1param::k + 2) * lvl1param::n];
    lvl0param::T* tlwelvl0 =
        (lvl0param::T*)&sh[(lvl1param::k + 2 + lvl1param::k + 1) *
                           lvl1param::n];
#endif

#if defined(USE_CUDA_PAIRED_NTT_WARP) && !defined(USE_FFT) && !defined(USE_KEY_BUNDLE) && \
    defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr size_t prepared_bytes =
        ((lvl10param::domainP::k * lvl10param::domainP::n -
          (use_subset_key_switch<lvl10param> ? lvl10param::targetP::k * lvl10param::targetP::n : 0)) *
             lvl10param::t + 1) * sizeof(uint32_t);
    if constexpr (prepared_bytes <= (lvl1param::k + 2) * lvl1param::n * sizeof(NTTValue)) {
        KeySwitchPrepared32<lvl10param, NUM_THREAD4HOMGATE<lvl1param>, true>(
            tlwelvl0, in, ksk, reinterpret_cast<uint32_t*>(sh));
    } else
#endif
    {
        KeySwitch<lvl10param>(tlwelvl0, in, ksk);
    }
    __syncthreads();

#ifdef USE_KEY_BUNDLE
    __BlindRotateKeyBundle__<lvl01param>(tlwe, tlwelvl0, mu, bk, one_trgsw_ntt,
                                         xai_ntt, ntt);
#else
    // test vector
    // acc.a = 0; acc.b = vec(mu) * x ^ (in.b()/2048)
    uint32_t bar =
        2 * TFHEpp::lvl1param::n -
        (tlwelvl0[TFHEpp::lvl0param::k * TFHEpp::lvl0param::n] >>
         (std::numeric_limits<typename TFHEpp::lvl0param::T>::digits - 1 -
          TFHEpp::lvl1param::nbit));
    RotatedTestVector<lvl1param>(tlwe, bar, mu);

    // accumulate
    for (int i = 0; i < lvl0param::n; i++) {
        constexpr typename TFHEpp::lvl0param::T roundoffset =
            1ULL
            << (std::numeric_limits<typename TFHEpp::lvl0param::T>::digits - 2 -
                TFHEpp::lvl1param::nbit);
        bar = modSwitchFromTorus<lvl01param>(tlwelvl0[i] + roundoffset);
#ifdef USE_FFT
        constexpr size_t trgsw_fft_size = (lvl1param::k + 1) * lvl1param::l *
                                          (lvl1param::k + 1) *
                                          (lvl1param::n / 2);
        Accumulate<lvl01param>(tlwe, sh_acc_ntt, bar, bk + i * trgsw_fft_size,
                               ntt);
#else
#if defined(USE_CUDA_PAIRED_NTT_WARP) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        AccumulateLegacyPairedNTT<lvl01param>(tlwe, sh_acc_ntt, bar,
#else
        Accumulate<lvl01param>(tlwe, sh_acc_ntt, bar,
#endif
                               bk + (i << lvl1param::nbit) *
                                        (lvl1param::k + 1) *
                                        (lvl1param::k + 1) * lvl1param::l,
                               ntt);
#endif
    }
#endif
    __syncthreads();
    for (int i = 0; i < (lvl1param::k + 1) * lvl1param::n; i++) {
        out[i] = tlwe[i];
    }
}

template <class P, uint index>
__device__ inline typename P::T __SampleExtractValue__(
    const typename P::T* const in, const uint i)
{
    constexpr uint nmask = P::n - 1;
    if (i == P::k * P::n) return in[P::k * P::n + index];

    const uint k = i >> P::nbit;
    const uint n = i & nmask;
    return n <= index ? in[k * P::n + index - n]
                      : -in[k * P::n + P::n + index - n];
}

template <class P, uint index>
__device__ inline void __SampleExtractIndex__(typename P::T* const res,
                                              const typename P::T* const in)
{
    const uint32_t tid = ThisThreadRankInBlock();
    const uint32_t bdim = ThisBlockSize();
    for (uint i = tid; i <= P::k * P::n; i += bdim)
        res[i] = __SampleExtractValue__<P, index>(in, i);
}

// Combine a sample extraction directly with a previously extracted TLWE.
// This lets the low-LDS Mux path reuse one TRLWE buffer for both blind
// rotations instead of keeping two 32 KiB lvl02 ciphertexts in shared memory.
template <class P, uint index, bool negate>
__device__ inline void __SampleExtractCombine__(typename P::T* const res,
                                                const typename P::T* const in)
{
    const uint32_t tid = ThisThreadRankInBlock();
    const uint32_t bdim = ThisBlockSize();
    for (uint i = tid; i <= P::k * P::n; i += bdim) {
        const typename P::T value = __SampleExtractValue__<P, index>(in, i);

        if constexpr (negate)
            res[i] = -res[i] - value;
        else
            res[i] += value;
    }
}

template <class P, uint index>
__device__ inline void __SampleExtractToRegisters__(typename P::T* const res,
                                                    const typename P::T* in)
{
    const uint32_t tid = ThisThreadRankInBlock();
    const uint32_t bdim = ThisBlockSize();
    uint slot = 0;
    for (uint i = tid; i <= P::k * P::n; i += bdim)
        res[slot++] = __SampleExtractValue__<P, index>(in, i);
}

template <class P, uint index, bool negate>
__device__ inline void __SampleExtractRegistersCombine__(
    typename P::T* const res, const typename P::T* const saved,
    const typename P::T* const in)
{
    const uint32_t tid = ThisThreadRankInBlock();
    const uint32_t bdim = ThisBlockSize();
    uint slot = 0;
    for (uint i = tid; i <= P::k * P::n; i += bdim) {
        const typename P::T value = __SampleExtractValue__<P, index>(in, i);
        if constexpr (negate)
            res[i] = -saved[slot++] - value;
        else
            res[i] = saved[slot++] + value;
    }
}

// Reuse the blind-rotation workspace for prepared signed row addresses after
// capturing its input, including the already-combined TLWE in MUX/NMux.
template <class iksP, class brP, bool ExtractFromTRLWE>
__device__ inline void __KeySwitchAfterBlindRotate__(
    typename iksP::targetP::T* out, const typename iksP::domainP::T* input,
    const typename iksP::targetP::T* ksk, char* dyn_sh)
{
#if defined(USE_HIP_PREPARED_KEYSWITCH) || (defined(__CUDA_ARCH__) && !defined(CUFHE_USE_HIP) && \
    ((defined(USE_CUDA_PAIRED_NTT_WARP) && !defined(USE_FFT) && \
      (__CUDA_ARCH__ == 800 || __CUDA_ARCH__ >= 890)) || \
     (defined(USE_FFT) && defined(USE_BLOCK_BINARY) && __CUDA_ARCH__ == 800)))
    constexpr size_t prepared_bytes =
        (iksP::domainP::k * iksP::domainP::n * iksP::t + 1) * sizeof(uint16_t);
    constexpr size_t dyn_capacity =
        ExtractFromTRLWE ? MEM4HOMGATE_BINARY_DYN<typename brP::targetP>
                         : MEM4HOMGATE_DYN<typename brP::targetP>;
    if constexpr (std::is_same_v<iksP, TFHEpp::lvl20param> &&
                  prepared_bytes <= dyn_capacity) {
        KeySwitchPrepared16<iksP, NUM_THREAD4BLOCKBINARY_GATE<typename brP::targetP>,
                            ExtractFromTRLWE>(
            out, input, ksk, reinterpret_cast<uint16_t*>(dyn_sh));
    } else if constexpr (std::is_same_v<iksP, TFHEpp::lvl10param> &&
        ((iksP::domainP::k * iksP::domainP::n -
          (use_subset_key_switch<iksP> ? iksP::targetP::k * iksP::targetP::n : 0)) *
             iksP::t + 1) * sizeof(uint32_t) <= dyn_capacity) {
        KeySwitchPrepared32<iksP, NUM_THREAD4BLOCKBINARY_GATE<typename brP::targetP>, ExtractFromTRLWE>(
            out, input, ksk, reinterpret_cast<uint32_t*>(dyn_sh));
    } else
#endif
    {
        const typename iksP::domainP::T* tlwe = input;
        if constexpr (ExtractFromTRLWE) {
            auto* extracted = reinterpret_cast<typename iksP::domainP::T*>(dyn_sh);
            __SampleExtractIndex__<typename iksP::domainP, 0>(extracted, input);
            __syncthreads();
            tlwe = extracted;
        }
        KeySwitchFromTLWE<iksP>(out, tlwe, ksk);
    }
}

// The MUX workspace prefix is dead before each blind rotation. Keep the
// prepared key rows inside that prefix so neither TRLWE buffer is overwritten.
template <class iksP, class brP, int Sign0, int Sign1, auto Offset>
__device__ __forceinline__ void __KeySwitchMuxPreAdd__(
    typename iksP::targetP::T* out, const typename iksP::domainP::T* in0,
    const typename iksP::domainP::T* in1, const typename iksP::targetP::T* ksk,
    char* scratch)
{
#if defined(USE_HIP_PREPARED_KEYSWITCH) || (defined(USE_CUDA_PAIRED_NTT_WARP) && !defined(USE_FFT) && \
    defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && !defined(CUFHE_USE_HIP))
    constexpr size_t count = (iksP::domainP::k * iksP::domainP::n -
        (use_subset_key_switch<iksP> ? iksP::targetP::k * iksP::targetP::n : 0)) * iksP::t;
    if constexpr (std::is_same_v<iksP, TFHEpp::lvl10param> &&
                  count * sizeof(uint32_t) <= MEM4HOMGATE<typename brP::targetP>) {
        IdentityKeySwitchPreAddPrepared<iksP, Sign0, Sign1, Offset>(
            out, in0, in1, ksk, reinterpret_cast<uint32_t*>(scratch));
    } else if constexpr (std::is_same_v<iksP, TFHEpp::lvl20param> &&
                         count * sizeof(uint16_t) <= MEM4HOMGATE<typename brP::targetP>) {
        IdentityKeySwitchPreAddPrepared16<iksP, Sign0, Sign1, Offset>(
            out, in0, in1, ksk, reinterpret_cast<uint16_t*>(scratch));
    } else
#endif
    {
        IdentityKeySwitchPreAdd<iksP, Sign0, Sign1, Offset>(out, in0, in1, ksk);
    }
}

// Exact paired transforms for eligible raw binary gates; this is a hardware
// schedule choice, with the cryptographic parameter types unchanged.
template <class brP>
constexpr bool USE_RAW_PAIRED_NTT64 =
#ifndef USE_FFT
    USE_PAIRED_NTT64<typename brP::targetP> && brP::domainP::ell == 2;
#else
    false;
#endif

template <class brP>
constexpr size_t MEM4RAWBINARYGATE_DYN =
#ifdef USE_FFT
    MEM4HOMGATE_BINARY_DYN<typename brP::targetP>;
#else
    MEM4HOMGATE_DYN<typename brP::targetP, false, USE_RAW_PAIRED_NTT64<brP>>;
#endif

template <class iksP, class brP, std::make_signed_t<typename brP::targetP::T> μ,
          int casign, int cbsign, auto offset, bool StageMonomials64 = false, bool PairUnstaged64 = false>
__device__ inline void __HomGate__(typename brP::targetP::T* const out,
                                   const typename iksP::domainP::T* const in0,
                                   const typename iksP::domainP::T* const in1,
                                   const NTTValueFor<brP::targetP::n, sizeof(typename brP::targetP::T) * 8>* const bk,
                                   const typename iksP::targetP::T* const ksk,
                                   const CuNTTHandler<brP::targetP::n, sizeof(typename brP::targetP::T) * 8> ntt)
{
    __shared__
        typename iksP::targetP::T tlwe[iksP::targetP::k * iksP::targetP::n + 1];

    extern __shared__ char dyn_sh[];
    constexpr int prepared_count = (iksP::domainP::k * iksP::domainP::n -
        (use_subset_key_switch<iksP> ? iksP::targetP::k * iksP::targetP::n : 0)) * iksP::t;
#if defined(USE_HIP_PREPARED_KEYSWITCH) || (defined(__CUDA_ARCH__) && !defined(CUFHE_USE_HIP) && \
    ((defined(USE_CUDA_PAIRED_NTT_WARP) && !defined(USE_FFT) && \
      (__CUDA_ARCH__ == 800 || __CUDA_ARCH__ >= 890)) || \
     (defined(USE_FFT) && defined(USE_BLOCK_BINARY) && __CUDA_ARCH__ == 800)))
#ifdef USE_FFT
    // No dynamic TRLWE data is live yet. The prepared rows may use the full
    // allocation; the CTA barrier below retires them before rotation starts.
    constexpr size_t prepared_capacity = MEM4HOMGATE_BINARY_DYN<typename brP::targetP>;
#else
    constexpr size_t prepared_capacity = MEM4HOMGATE<typename brP::targetP>;
#endif
    if constexpr (std::is_same_v<iksP, TFHEpp::lvl10param> &&
                  prepared_count * sizeof(uint32_t) <= prepared_capacity) {
        IdentityKeySwitchPreAddPrepared<iksP, casign, cbsign, offset>(
            tlwe, in0, in1, ksk, reinterpret_cast<uint32_t*>(dyn_sh));
    } else if constexpr (std::is_same_v<iksP, TFHEpp::lvl20param> &&
                         prepared_count * sizeof(uint16_t) <=
                             MEM4HOMGATE_BINARY_DYN<typename brP::targetP>) {
        IdentityKeySwitchPreAddPrepared16<iksP, casign, cbsign, offset>(
            tlwe, in0, in1, ksk, reinterpret_cast<uint16_t*>(dyn_sh));
    } else
#endif
    {
        IdentityKeySwitchPreAdd<iksP, casign, cbsign, offset>(tlwe, in0, in1, ksk);
    }
    __syncthreads();

#ifdef USE_FFT
    constexpr size_t fft_bytes = MEM4HOMGATE_BINARY<typename brP::targetP>;
#else
    constexpr size_t fft_bytes = MEM4HOMGATE<typename brP::targetP, StageMonomials64, PairUnstaged64>;
#endif
    typename brP::targetP::T* trlwe =
        reinterpret_cast<typename brP::targetP::T*>(dyn_sh + fft_bytes);

#ifdef USE_FFT
    __BlindRotate__<brP, StageMonomials64>(trlwe, tlwe, μ, bk, ntt);
#else
    __BlindRotate__<brP, StageMonomials64, PairUnstaged64, 0, true>(trlwe, tlwe, μ, bk, ntt);
#endif
    __SampleExtractIndex__<typename brP::targetP, 0>(out, trlwe);
}

template <class brP, std::make_signed_t<typename brP::targetP::T> μ, class iksP,
          int casign, int cbsign, auto offset, bool CacheOutputExponents = true>
__device__ inline void __HomGate__(typename iksP::targetP::T* const out,
                                   const typename brP::domainP::T* const in0,
                                   const typename brP::domainP::T* const in1,
                                   const NTTValueFor<brP::targetP::n, sizeof(typename brP::targetP::T) * 8>* const bk,
                                   const typename iksP::targetP::T* const ksk,
                                   const CuNTTHandler<brP::targetP::n, sizeof(typename brP::targetP::T) * 8> ntt)
{
    extern __shared__ char dyn_sh[];
    constexpr size_t fft_bytes = MEM4HOMGATE_BINARY<typename brP::targetP>;
    typename brP::targetP::T* trlwe =
        reinterpret_cast<typename brP::targetP::T*>(dyn_sh + fft_bytes);

    // Select the measured cache only for this single-blind-rotation binary schedule.
#if defined(USE_BLOCK_BINARY) && !defined(USE_FFT) && (!defined(CUFHE_USE_HIP) || defined(USE_HIP_OUTPUT_EXPONENT_CACHE))
    if constexpr (CacheOutputExponents && std::is_same_v<brP, TFHEpp::lvl02param> &&
                  std::is_same_v<typename iksP::targetP, typename brP::domainP>) {
        __BlindRotatePreAdd__<brP, casign, cbsign, offset, true, true, true, true,
                              USE_PAIRED_NTT64<typename brP::targetP>>(
            trlwe, in0, in1, bk, ntt, out);
    } else
#endif
    {
        __BlindRotatePreAdd__<brP, casign, cbsign, offset, true, true, false, false
#ifndef USE_FFT
                              , USE_PAIRED_NTT64<typename brP::targetP>
#endif
                              >(
            trlwe, in0, in1, bk, ntt);
    }

    __KeySwitchAfterBlindRotate__<iksP, brP, true>(out, trlwe, ksk, dyn_sh);
}

#ifdef USE_KEY_BUNDLE
// Key-bundle HomGate variants (IKS-BR order)
template <class iksP, class brP, std::make_signed_t<typename brP::targetP::T> μ,
          int casign, int cbsign, auto offset>
__device__ inline void __HomGateKeyBundle__(
    typename brP::targetP::T* const out,
    const typename iksP::domainP::T* const in0,
    const typename iksP::domainP::T* const in1,
    const NTTValueFor<brP::targetP::n, sizeof(typename brP::targetP::T) * 8>* const bk,
    const typename iksP::targetP::T* const ksk,
    const NTTValueFor<brP::targetP::n, sizeof(typename brP::targetP::T) * 8>* const one_trgsw_ntt,
    const NTTValueFor<brP::targetP::n, sizeof(typename brP::targetP::T) * 8>* const xai_ntt,
    const CuNTTHandler<brP::targetP::n, sizeof(typename brP::targetP::T) * 8> ntt)
{
    __shared__
        typename iksP::targetP::T tlwe[iksP::targetP::k * iksP::targetP::n + 1];

    IdentityKeySwitchPreAdd<iksP, casign, cbsign, offset>(tlwe, in0, in1, ksk);
    __syncthreads();

    extern __shared__ char dyn_sh[];
    constexpr size_t fft_bytes = MEM4HOMGATE_BINARY<typename brP::targetP>;
    typename brP::targetP::T* trlwe =
        reinterpret_cast<typename brP::targetP::T*>(dyn_sh + fft_bytes);

    __BlindRotateKeyBundle__<brP>(trlwe, tlwe, μ, bk, one_trgsw_ntt, xai_ntt,
                                  ntt);
    __SampleExtractIndex__<typename brP::targetP, 0>(out, trlwe);
}

// Key-bundle HomGate variants (BR-IKS order)
template <class brP, std::make_signed_t<typename brP::targetP::T> μ, class iksP,
          int casign, int cbsign, auto offset>
__device__ inline void __HomGateKeyBundle__(
    typename iksP::targetP::T* const out,
    const typename brP::domainP::T* const in0,
    const typename brP::domainP::T* const in1,
    const NTTValueFor<brP::targetP::n, sizeof(typename brP::targetP::T) * 8>* const bk,
    const typename iksP::targetP::T* const ksk,
    const NTTValueFor<brP::targetP::n, sizeof(typename brP::targetP::T) * 8>* const one_trgsw_ntt,
    const NTTValueFor<brP::targetP::n, sizeof(typename brP::targetP::T) * 8>* const xai_ntt,
    const CuNTTHandler<brP::targetP::n, sizeof(typename brP::targetP::T) * 8> ntt)
{
    extern __shared__ char dyn_sh[];
    constexpr size_t fft_bytes = MEM4HOMGATE_BINARY<typename brP::targetP>;
    typename brP::targetP::T* trlwe =
        reinterpret_cast<typename brP::targetP::T*>(dyn_sh + fft_bytes);

    __BlindRotatePreAddKeyBundle__<brP, casign, cbsign, offset>(
        trlwe, in0, in1, bk, one_trgsw_ntt, xai_ntt, ntt);

    // After BlindRotate, FFT workspace is free -- reuse for tlwe
    typename brP::targetP::T* tlwe =
        reinterpret_cast<typename brP::targetP::T*>(dyn_sh);
    __SampleExtractIndex__<typename brP::targetP, 0>(tlwe, trlwe);
    __syncthreads();

    KeySwitchFromTLWE<iksP>(out, tlwe, ksk);
}
#endif  // USE_KEY_BUNDLE

// br iks ver.
template <class brP = TFHEpp::lvl01param,
          typename brP::targetP::T μ = TFHEpp::lvl1param::μ,
          class iksP = TFHEpp::lvl10param>
__global__ __launch_bounds__(NUM_THREAD4BLOCKBINARY_GATE<typename brP:: targetP>, MIN_BLOCKS4HOMGATE<typename brP:: targetP>) void __NandBootstrap__(typename iksP::targetP::T* const
                                                 out,
                                             const typename brP::domainP::
                                                 T* const in0,
                                             const typename brP::domainP::
                                                 T* const in1,
                                             NTTValueFor<brP::targetP::n, sizeof(typename brP::targetP::T) * 8>* bk,
                                             const typename iksP::targetP::
                                                 T* const ksk,
                                             const CuNTTHandler<brP::targetP::n, sizeof(typename brP::targetP::T) * 8>
                                                 ntt)
{
    __HomGate__<brP, μ, iksP, -1, -1, brP::domainP::μ>(out, in0, in1, bk, ksk,
                                                       ntt);
}

template <class brP = TFHEpp::lvl01param,
          typename brP::targetP::T μ = TFHEpp::lvl1param::μ,
          class iksP = TFHEpp::lvl10param>
__global__ __launch_bounds__(NUM_THREAD4BLOCKBINARY_GATE<typename brP:: targetP>, MIN_BLOCKS4HOMGATE<typename brP:: targetP>) void __NorBootstrap__(typename iksP::targetP::T* const
                                                out,
                                            const typename brP::domainP::
                                                T* const in0,
                                            const typename brP::domainP::
                                                T* const in1,
                                            NTTValueFor<brP::targetP::n, sizeof(typename brP::targetP::T) * 8>* bk,
                                            const typename iksP::targetP::
                                                T* const ksk,
                                            const CuNTTHandler<brP::targetP::n, sizeof(typename brP::targetP::T) * 8>
                                                ntt)
{
    __HomGate__<brP, μ, iksP, -1, -1, -brP::domainP::μ>(out, in0, in1, bk, ksk,
                                                        ntt);
}

template <class brP = TFHEpp::lvl01param,
          typename brP::targetP::T μ = TFHEpp::lvl1param::μ,
          class iksP = TFHEpp::lvl10param>
__global__ __launch_bounds__(NUM_THREAD4BLOCKBINARY_GATE<typename brP:: targetP>, MIN_BLOCKS4HOMGATE<typename brP:: targetP>) void __XnorBootstrap__(typename iksP::targetP::T* const
                                                 out,
                                             const typename brP::domainP::
                                                 T* const in0,
                                             const typename brP::domainP::
                                                 T* const in1,
                                             NTTValueFor<brP::targetP::n, sizeof(typename brP::targetP::T) * 8>* bk,
                                             const typename iksP::targetP::
                                                 T* const ksk,
                                             const CuNTTHandler<brP::targetP::n, sizeof(typename brP::targetP::T) * 8>
                                                 ntt)
{
    __HomGate__<brP, μ, iksP, -2, -2, -2 * brP::domainP::μ>(out, in0, in1, bk,
                                                            ksk, ntt);
}

template <class brP = TFHEpp::lvl01param,
          typename brP::targetP::T μ = TFHEpp::lvl1param::μ,
          class iksP = TFHEpp::lvl10param>
__global__ __launch_bounds__(NUM_THREAD4BLOCKBINARY_GATE<typename brP:: targetP>, MIN_BLOCKS4HOMGATE<typename brP:: targetP>) void __AndBootstrap__(typename iksP::targetP::T* const
                                                out,
                                            const typename brP::domainP::
                                                T* const in0,
                                            const typename brP::domainP::
                                                T* const in1,
                                            NTTValueFor<brP::targetP::n, sizeof(typename brP::targetP::T) * 8>* bk,
                                            const typename iksP::targetP::
                                                T* const ksk,
                                            const CuNTTHandler<brP::targetP::n, sizeof(typename brP::targetP::T) * 8>
                                                ntt)
{
    __HomGate__<brP, μ, iksP, 1, 1, -brP::domainP::μ>(out, in0, in1, bk, ksk,
                                                      ntt);
}

template <class brP = TFHEpp::lvl01param,
          typename brP::targetP::T μ = TFHEpp::lvl1param::μ,
          class iksP = TFHEpp::lvl10param>
__global__ __launch_bounds__(NUM_THREAD4BLOCKBINARY_GATE<typename brP:: targetP>, MIN_BLOCKS4HOMGATE<typename brP:: targetP>) void __OrBootstrap__(typename iksP::targetP::T* const out,
                                           const typename brP::domainP::T* const
                                               in0,
                                           const typename brP::domainP::T* const
                                               in1,
                                           NTTValueFor<brP::targetP::n, sizeof(typename brP::targetP::T) * 8>* bk,
                                           const typename iksP::targetP::
                                               T* const ksk,
                                           const CuNTTHandler<brP::targetP::n, sizeof(typename brP::targetP::T) * 8>
                                               ntt)
{
    __HomGate__<brP, μ, iksP, 1, 1, brP::domainP::μ>(out, in0, in1, bk, ksk,
                                                     ntt);
}

template <class brP = TFHEpp::lvl01param,
          typename brP::targetP::T μ = TFHEpp::lvl1param::μ,
          class iksP = TFHEpp::lvl10param>
__global__ __launch_bounds__(NUM_THREAD4BLOCKBINARY_GATE<typename brP:: targetP>, MIN_BLOCKS4HOMGATE<typename brP:: targetP>) void __XorBootstrap__(typename iksP::targetP::T* const
                                                out,
                                            const typename brP::domainP::
                                                T* const in0,
                                            const typename brP::domainP::
                                                T* const in1,
                                            NTTValueFor<brP::targetP::n, sizeof(typename brP::targetP::T) * 8>* bk,
                                            const typename iksP::targetP::
                                                T* const ksk,
                                            const CuNTTHandler<brP::targetP::n, sizeof(typename brP::targetP::T) * 8>
                                                ntt)
{
    __HomGate__<brP, μ, iksP, 2, 2, 2 * brP::domainP::μ>(out, in0, in1, bk, ksk,
                                                         ntt);
}

template <class brP = TFHEpp::lvl01param,
          typename brP::targetP::T μ = TFHEpp::lvl1param::μ,
          class iksP = TFHEpp::lvl10param>
__global__ __launch_bounds__(NUM_THREAD4BLOCKBINARY_GATE<typename brP:: targetP>, MIN_BLOCKS4HOMGATE<typename brP:: targetP>) void __AndNYBootstrap__(typename iksP::targetP::T* const
                                                  out,
                                              const typename brP::domainP::
                                                  T* const in0,
                                              const typename brP::domainP::
                                                  T* const in1,
                                              NTTValueFor<brP::targetP::n, sizeof(typename brP::targetP::T) * 8>* bk,
                                              const typename iksP::targetP::
                                                  T* const ksk,
                                              const CuNTTHandler<brP::targetP::n, sizeof(typename brP::targetP::T) * 8>
                                                  ntt)
{
    __HomGate__<brP, μ, iksP, -1, 1, -brP::domainP::μ>(out, in0, in1, bk, ksk,
                                                       ntt);
}

template <class brP = TFHEpp::lvl01param,
          typename brP::targetP::T μ = TFHEpp::lvl1param::μ,
          class iksP = TFHEpp::lvl10param>
__global__ __launch_bounds__(NUM_THREAD4BLOCKBINARY_GATE<typename brP:: targetP>, MIN_BLOCKS4HOMGATE<typename brP:: targetP>) void __AndYNBootstrap__(typename iksP::targetP::T* const
                                                  out,
                                              const typename brP::domainP::
                                                  T* const in0,
                                              const typename brP::domainP::
                                                  T* const in1,
                                              NTTValueFor<brP::targetP::n, sizeof(typename brP::targetP::T) * 8>* bk,
                                              const typename iksP::targetP::
                                                  T* const ksk,
                                              const CuNTTHandler<brP::targetP::n, sizeof(typename brP::targetP::T) * 8>
                                                  ntt)
{
    __HomGate__<brP, μ, iksP, 1, -1, -brP::domainP::μ>(out, in0, in1, bk, ksk,
                                                       ntt);
}

template <class brP = TFHEpp::lvl01param,
          typename brP::targetP::T μ = TFHEpp::lvl1param::μ,
          class iksP = TFHEpp::lvl10param>
__global__ __launch_bounds__(NUM_THREAD4BLOCKBINARY_GATE<typename brP:: targetP>, MIN_BLOCKS4HOMGATE<typename brP:: targetP>) void __OrNYBootstrap__(typename iksP::targetP::T* const
                                                 out,
                                             const typename brP::domainP::
                                                 T* const in0,
                                             const typename brP::domainP::
                                                 T* const in1,
                                             NTTValueFor<brP::targetP::n, sizeof(typename brP::targetP::T) * 8>* bk,
                                             const typename iksP::targetP::
                                                 T* const ksk,
                                             const CuNTTHandler<brP::targetP::n, sizeof(typename brP::targetP::T) * 8>
                                                 ntt)
{
    __HomGate__<brP, μ, iksP, -1, 1, brP::domainP::μ>(out, in0, in1, bk, ksk,
                                                      ntt);
}

template <class brP = TFHEpp::lvl01param,
          typename brP::targetP::T μ = TFHEpp::lvl1param::μ,
          class iksP = TFHEpp::lvl10param>
__global__ __launch_bounds__(NUM_THREAD4BLOCKBINARY_GATE<typename brP:: targetP>, MIN_BLOCKS4HOMGATE<typename brP:: targetP>) void __OrYNBootstrap__(typename iksP::targetP::T* const
                                                 out,
                                             const typename brP::domainP::
                                                 T* const in0,
                                             const typename brP::domainP::
                                                 T* const in1,
                                             NTTValueFor<brP::targetP::n, sizeof(typename brP::targetP::T) * 8>* bk,
                                             const typename iksP::targetP::
                                                 T* const ksk,
                                             const CuNTTHandler<brP::targetP::n, sizeof(typename brP::targetP::T) * 8>
                                                 ntt)
{
    __HomGate__<brP, μ, iksP, 1, -1, brP::domainP::μ>(out, in0, in1, bk, ksk,
                                                      ntt);
}

// Mux(inc,in1,in0) = inc?in1:in0 = inc&in1 + (!inc)&in0
template <class brP, typename brP::targetP::T μ, class iksP>
__global__ __launch_bounds__(NUM_THREAD4BLOCKBINARY_GATE<typename brP:: targetP>, MIN_BLOCKS4HOMGATE<typename brP:: targetP>) void __MuxBootstrap__(typename iksP::targetP::T* const
                                                out,
                                            const typename brP::domainP::
                                                T* const inc,
                                            const typename brP::domainP::
                                                T* const in1,
                                            const typename brP::domainP::
                                                T* const in0,
                                            const NTTValueFor<brP::targetP::n, sizeof(typename brP::targetP::T) * 8>* const bk,
                                            const typename iksP::targetP::
                                                T* const ksk,
                                            const CuNTTHandler<brP::targetP::n, sizeof(typename brP::targetP::T) * 8>
                                                ntt)
{
    extern __shared__ char dyn_sh[];
#if !defined(USE_FFT) && (defined(USE_HIP_SCALAR_MONOMIAL_CACHE64) || (!defined(CUFHE_USE_HIP) && defined(CUFHE_WARP_TRANSFORM_TAIL) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800))
    // Preserve all original inputs through both rotations; no output workspace.
    constexpr bool adjacent64 =
        std::is_same_v<brP, TFHEpp::lvl02param> && UseWarpNTTTail<64>;
#else
    constexpr bool adjacent64 = false;
#endif
    constexpr size_t fft_bytes = MEM4HOMGATE<typename brP::targetP>;
    constexpr bool low_lds = USE_LOW_LDS_BOOTSTRAP<typename brP::targetP>;
    constexpr size_t trlwe_bytes = (brP::targetP::k + 1) * brP::targetP::n *
                                   sizeof(typename brP::targetP::T);
    typename brP::targetP::T* trlwe1 =
        reinterpret_cast<typename brP::targetP::T*>(dyn_sh + fft_bytes);
    typename brP::targetP::T* trlwe0 =
        low_lds ? trlwe1
                : reinterpret_cast<typename brP::targetP::T*>(
                      dyn_sh + fft_bytes + trlwe_bytes);

    __BlindRotatePreAdd__<brP, 1, 1, -brP::domainP::μ,
                          adjacent64,
#ifdef USE_HIP_REGISTER_MONOMIALS31
                          true,
#else
                          false,
#endif
                          false, adjacent64>(
        trlwe1, inc, in1, bk, ntt);
    volatile const uint32_t tid = ThisThreadRankInBlock();
    volatile const uint32_t bdim = ThisBlockSize();
    typename brP::targetP::T* tlwe =
        reinterpret_cast<typename brP::targetP::T*>(dyn_sh);

    if constexpr (low_lds) {
        typename brP::targetP::T saved[
            (brP::targetP::k * brP::targetP::n +
             NUM_THREAD4BLOCKBINARY_GATE<typename brP::targetP>) /
            NUM_THREAD4BLOCKBINARY_GATE<typename brP::targetP> + 1];
        __SampleExtractToRegisters__<typename brP::targetP, 0>(saved, trlwe1);
        __syncthreads();

        __BlindRotatePreAdd__<brP, -1, 1, -brP::domainP::μ,
                              adjacent64,
#ifdef USE_HIP_REGISTER_MONOMIALS31
                          true,
#else
                          false,
#endif
                          false, adjacent64>(
            trlwe1, inc, in0, bk, ntt);
        __SampleExtractRegistersCombine__<typename brP::targetP, 0, false>(
            tlwe, saved, trlwe1);
        if (tid == 0) tlwe[brP::targetP::k * brP::targetP::n] += μ;
        __syncthreads();
    }
    else {
        __BlindRotatePreAdd__<brP, -1, 1, -brP::domainP::μ,
                              adjacent64,
#ifdef USE_HIP_REGISTER_MONOMIALS31
                          true,
#else
                          false,
#endif
                          false, adjacent64>(
            trlwe0, inc, in0, bk, ntt);

        constexpr uint32_t trlwe_size = (brP::targetP::k + 1) * brP::targetP::n;
#pragma unroll
        for (int i = tid; i < trlwe_size; i += bdim) trlwe1[i] += trlwe0[i];
        if (tid == 0) trlwe1[brP::targetP::k * brP::targetP::n] += μ;
        __syncthreads();

        __SampleExtractIndex__<typename brP::targetP, 0>(tlwe, trlwe1);
        __syncthreads();
    }

    __KeySwitchAfterBlindRotate__<iksP, brP, false>(out, tlwe, ksk, dyn_sh);
}

// NMux(inc,in1,in0) = !(inc?in1:in0) = !(inc&in1 + (!inc)&in0)
template <class brP, typename brP::targetP::T μ, class iksP>
__global__ __launch_bounds__(NUM_THREAD4BLOCKBINARY_GATE<typename brP:: targetP>, MIN_BLOCKS4HOMGATE<typename brP:: targetP>) void __NMuxBootstrap__(typename iksP::targetP::T* const
                                                 out,
                                             const typename brP::domainP::
                                                 T* const inc,
                                             const typename brP::domainP::
                                                 T* const in1,
                                             const typename brP::domainP::
                                                 T* const in0,
                                             const NTTValueFor<brP::targetP::n, sizeof(typename brP::targetP::T) * 8>* const bk,
                                             const typename iksP::targetP::
                                                 T* const ksk,
                                             const CuNTTHandler<brP::targetP::n, sizeof(typename brP::targetP::T) * 8>
                                                 ntt)
{
    extern __shared__ char dyn_sh[];
#if !defined(USE_FFT) && (defined(USE_HIP_SCALAR_MONOMIAL_CACHE64) || (!defined(CUFHE_USE_HIP) && defined(CUFHE_WARP_TRANSFORM_TAIL) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800))
    // Preserve all original inputs through both rotations; no output workspace.
    constexpr bool adjacent64 =
        std::is_same_v<brP, TFHEpp::lvl02param> && UseWarpNTTTail<64>;
#else
    constexpr bool adjacent64 = false;
#endif
    constexpr size_t fft_bytes = MEM4HOMGATE<typename brP::targetP>;
    constexpr bool low_lds = USE_LOW_LDS_BOOTSTRAP<typename brP::targetP>;
    constexpr size_t trlwe_bytes = (brP::targetP::k + 1) * brP::targetP::n *
                                   sizeof(typename brP::targetP::T);
    typename brP::targetP::T* trlwe1 =
        reinterpret_cast<typename brP::targetP::T*>(dyn_sh + fft_bytes);
    typename brP::targetP::T* trlwe0 =
        low_lds ? trlwe1
                : reinterpret_cast<typename brP::targetP::T*>(
                      dyn_sh + fft_bytes + trlwe_bytes);

    __BlindRotatePreAdd__<brP, 1, 1, -brP::domainP::μ,
                          adjacent64,
#ifdef USE_HIP_REGISTER_MONOMIALS31
                          true,
#else
                          false,
#endif
                          false, adjacent64>(
        trlwe1, inc, in1, bk, ntt);
    volatile const uint32_t tid = ThisThreadRankInBlock();
    volatile const uint32_t bdim = ThisBlockSize();
    typename brP::targetP::T* tlwe =
        reinterpret_cast<typename brP::targetP::T*>(dyn_sh);

    if constexpr (low_lds) {
        typename brP::targetP::T saved[
            (brP::targetP::k * brP::targetP::n +
             NUM_THREAD4BLOCKBINARY_GATE<typename brP::targetP>) /
            NUM_THREAD4BLOCKBINARY_GATE<typename brP::targetP> + 1];
        __SampleExtractToRegisters__<typename brP::targetP, 0>(saved, trlwe1);
        __syncthreads();

        __BlindRotatePreAdd__<brP, -1, 1, -brP::domainP::μ,
                              adjacent64,
#ifdef USE_HIP_REGISTER_MONOMIALS31
                          true,
#else
                          false,
#endif
                          false, adjacent64>(
            trlwe1, inc, in0, bk, ntt);
        __SampleExtractRegistersCombine__<typename brP::targetP, 0, true>(
            tlwe, saved, trlwe1);
        if (tid == 0) tlwe[brP::targetP::k * brP::targetP::n] -= μ;
        __syncthreads();
    }
    else {
        __BlindRotatePreAdd__<brP, -1, 1, -brP::domainP::μ,
                              adjacent64,
#ifdef USE_HIP_REGISTER_MONOMIALS31
                          true,
#else
                          false,
#endif
                          false, adjacent64>(
            trlwe0, inc, in0, bk, ntt);

        constexpr uint32_t trlwe_size = (brP::targetP::k + 1) * brP::targetP::n;
#pragma unroll
        for (int i = tid; i < trlwe_size; i += bdim)
            trlwe1[i] = -trlwe1[i] - trlwe0[i];
        if (tid == 0) trlwe1[brP::targetP::k * brP::targetP::n] -= μ;
        __syncthreads();

        __SampleExtractIndex__<typename brP::targetP, 0>(tlwe, trlwe1);
        __syncthreads();
    }

    __KeySwitchAfterBlindRotate__<iksP, brP, false>(out, tlwe, ksk, dyn_sh);
}

// Public NAND batch: each block runs the unchanged scalar fused operation.
template <class brP, typename brP::targetP::T μ, class iksP>
__global__ __launch_bounds__(NUM_THREAD4BLOCKBINARY_GATE<typename brP::targetP>,
                            MIN_BLOCKS4HOMGATE<typename brP::targetP>)
void __NandBootstrapBatch__(
    typename iksP::targetP::T* out, size_t out_stride,
    const typename brP::domainP::T* in0, size_t in0_stride,
    const typename brP::domainP::T* in1, size_t in1_stride,
    const NTTValueFor<brP::targetP::n, sizeof(typename brP::targetP::T) * 8>* bk,
    const typename iksP::targetP::T* ksk,
#ifdef USE_KEY_BUNDLE
    const NTTValueFor<brP::targetP::n, sizeof(typename brP::targetP::T) * 8>* one,
    const NTTValueFor<brP::targetP::n, sizeof(typename brP::targetP::T) * 8>* xai,
#endif
    CuNTTHandler<brP::targetP::n, sizeof(typename brP::targetP::T) * 8> ntt)
{
    const size_t i = blockIdx.x;
#ifdef USE_KEY_BUNDLE
    __HomGateKeyBundle__<brP, μ, iksP, -1, -1, brP::domainP::μ>(
        out + i * out_stride, in0 + i * in0_stride, in1 + i * in1_stride,
        bk, ksk, one, xai, ntt);
#else
    __HomGate__<brP, μ, iksP, -1, -1, brP::domainP::μ, false>(
        out + i * out_stride, in0 + i * in0_stride, in1 + i * in1_stride,
        bk, ksk, ntt);
#endif
}

// All blocks share the evaluation key, while each block owns its TLWE/TRLWE
// workspace and evaluates an independent ciphertext. No common-mask assumption.
template <class iksP, class brP, typename brP::targetP::T μ, bool StageMonomials64 = false>
__global__ __launch_bounds__(NUM_THREAD4BLOCKBINARY_GATE<typename brP::targetP>,
                            MIN_BLOCKS4HOMGATE<typename brP::targetP>)
void __NandBootstrapBatch__(
    typename brP::targetP::T* out, size_t out_stride,
    const typename iksP::domainP::T* in0, size_t in0_stride,
    const typename iksP::domainP::T* in1, size_t in1_stride,
    const NTTValueFor<brP::targetP::n, sizeof(typename brP::targetP::T) * 8>* bk,
    const typename iksP::targetP::T* ksk,
#ifdef USE_KEY_BUNDLE
    const NTTValueFor<brP::targetP::n, sizeof(typename brP::targetP::T) * 8>* one,
    const NTTValueFor<brP::targetP::n, sizeof(typename brP::targetP::T) * 8>* xai,
#endif
    CuNTTHandler<brP::targetP::n, sizeof(typename brP::targetP::T) * 8> ntt)
{
    const size_t i = blockIdx.x;
#ifdef USE_KEY_BUNDLE
    __HomGateKeyBundle__<iksP, brP, μ, -1, -1, iksP::domainP::μ>(
        out + i * out_stride, in0 + i * in0_stride, in1 + i * in1_stride,
        bk, ksk, one, xai, ntt);
#else
    __HomGate__<iksP, brP, μ, -1, -1, iksP::domainP::μ, StageMonomials64,
                !StageMonomials64 && USE_RAW_PAIRED_NTT64<brP>>(
        out + i * out_stride, in0 + i * in0_stride, in1 + i * in1_stride,
        bk, ksk, ntt);
#endif
}

// iks br ver.
template <class iksP = TFHEpp::lvl10param, class brP = TFHEpp::lvl01param,
          typename brP::targetP::T μ = TFHEpp::lvl1param::μ>
__global__ __launch_bounds__(NUM_THREAD4BLOCKBINARY_GATE<typename brP:: targetP>, MIN_BLOCKS4HOMGATE<typename brP:: targetP>) void __NandBootstrap__(typename brP::targetP::T* const
                                                 out,
                                             const typename iksP::domainP::
                                                 T* const in0,
                                             const typename iksP::domainP::
                                                 T* const in1,
                                             NTTValueFor<brP::targetP::n, sizeof(typename brP::targetP::T) * 8>* bk,
                                             const typename iksP::targetP::
                                                 T* const ksk,
                                             const CuNTTHandler<brP::targetP::n, sizeof(typename brP::targetP::T) * 8>
                                                 ntt)
{
    __HomGate__<iksP, brP, μ, -1, -1, iksP::domainP::μ, false,
                USE_RAW_PAIRED_NTT64<brP>>(
        out, in0, in1, bk, ksk, ntt);
}

template <class iksP = TFHEpp::lvl10param, class brP = TFHEpp::lvl01param,
          typename brP::targetP::T μ = TFHEpp::lvl1param::μ>
__global__ __launch_bounds__(NUM_THREAD4BLOCKBINARY_GATE<typename brP:: targetP>, MIN_BLOCKS4HOMGATE<typename brP:: targetP>) void __NorBootstrap__(typename brP::targetP::T* const out,
                                            const typename iksP::domainP::
                                                T* const in0,
                                            const typename iksP::domainP::
                                                T* const in1,
                                            NTTValueFor<brP::targetP::n, sizeof(typename brP::targetP::T) * 8>* bk,
                                            const typename iksP::targetP::
                                                T* const ksk,
                                            const CuNTTHandler<brP::targetP::n, sizeof(typename brP::targetP::T) * 8>
                                                ntt)
{
    __HomGate__<iksP, brP, μ, -1, -1, -iksP::domainP::μ, false,
                USE_RAW_PAIRED_NTT64<brP>>(
        out, in0, in1, bk, ksk, ntt);
}

template <class iksP = TFHEpp::lvl10param, class brP = TFHEpp::lvl01param,
          typename brP::targetP::T μ = TFHEpp::lvl1param::μ>
__global__ __launch_bounds__(NUM_THREAD4BLOCKBINARY_GATE<typename brP:: targetP>, MIN_BLOCKS4HOMGATE<typename brP:: targetP>) void __XnorBootstrap__(typename brP::targetP::T* const
                                                 out,
                                             const typename iksP::domainP::
                                                 T* const in0,
                                             const typename iksP::domainP::
                                                 T* const in1,
                                             NTTValueFor<brP::targetP::n, sizeof(typename brP::targetP::T) * 8>* bk,
                                             const typename iksP::targetP::
                                                 T* const ksk,
                                             const CuNTTHandler<brP::targetP::n, sizeof(typename brP::targetP::T) * 8>
                                                 ntt)
{
    __HomGate__<iksP, brP, μ, -2, -2, -2 * iksP::domainP::μ, false,
                USE_RAW_PAIRED_NTT64<brP>>(
        out, in0, in1, bk, ksk, ntt);
}

template <class iksP = TFHEpp::lvl10param, class brP = TFHEpp::lvl01param,
          typename brP::targetP::T μ = TFHEpp::lvl1param::μ>
__global__ __launch_bounds__(NUM_THREAD4BLOCKBINARY_GATE<typename brP:: targetP>, MIN_BLOCKS4HOMGATE<typename brP:: targetP>) void __AndBootstrap__(typename brP::targetP::T* const out,
                                            const typename iksP::domainP::
                                                T* const in0,
                                            const typename iksP::domainP::
                                                T* const in1,
                                            NTTValueFor<brP::targetP::n, sizeof(typename brP::targetP::T) * 8>* bk,
                                            const typename iksP::targetP::
                                                T* const ksk,
                                            const CuNTTHandler<brP::targetP::n, sizeof(typename brP::targetP::T) * 8>
                                                ntt)
{
    __HomGate__<iksP, brP, μ, 1, 1, -iksP::domainP::μ, false,
                USE_RAW_PAIRED_NTT64<brP>>(
        out, in0, in1, bk, ksk, ntt);
}

template <class iksP = TFHEpp::lvl10param, class brP = TFHEpp::lvl01param,
          typename brP::targetP::T μ = TFHEpp::lvl1param::μ>
__global__ __launch_bounds__(NUM_THREAD4BLOCKBINARY_GATE<typename brP:: targetP>, MIN_BLOCKS4HOMGATE<typename brP:: targetP>) void __OrBootstrap__(typename brP::targetP::T* const out,
                                           const typename iksP::domainP::
                                               T* const in0,
                                           const typename iksP::domainP::
                                               T* const in1,
                                           NTTValueFor<brP::targetP::n, sizeof(typename brP::targetP::T) * 8>* bk,
                                           const typename iksP::targetP::
                                               T* const ksk,
                                           const CuNTTHandler<brP::targetP::n, sizeof(typename brP::targetP::T) * 8>
                                               ntt)
{
    __HomGate__<iksP, brP, μ, 1, 1, iksP::domainP::μ, false,
                USE_RAW_PAIRED_NTT64<brP>>(
        out, in0, in1, bk, ksk, ntt);
}

template <class iksP = TFHEpp::lvl10param, class brP = TFHEpp::lvl01param,
          typename brP::targetP::T μ = TFHEpp::lvl1param::μ>
__global__ __launch_bounds__(NUM_THREAD4BLOCKBINARY_GATE<typename brP:: targetP>, MIN_BLOCKS4HOMGATE<typename brP:: targetP>) void __XorBootstrap__(typename brP::targetP::T* const out,
                                            const typename iksP::domainP::
                                                T* const in0,
                                            const typename iksP::domainP::
                                                T* const in1,
                                            NTTValueFor<brP::targetP::n, sizeof(typename brP::targetP::T) * 8>* bk,
                                            const typename iksP::targetP::
                                                T* const ksk,
                                            const CuNTTHandler<brP::targetP::n, sizeof(typename brP::targetP::T) * 8>
                                                ntt)
{
    __HomGate__<iksP, brP, μ, 2, 2, 2 * iksP::domainP::μ, false,
                USE_RAW_PAIRED_NTT64<brP>>(
        out, in0, in1, bk, ksk, ntt);
}

template <class iksP = TFHEpp::lvl10param, class brP = TFHEpp::lvl01param,
          typename brP::targetP::T μ = TFHEpp::lvl1param::μ>
__global__ __launch_bounds__(NUM_THREAD4BLOCKBINARY_GATE<typename brP:: targetP>, MIN_BLOCKS4HOMGATE<typename brP:: targetP>) void __AndNYBootstrap__(typename brP::targetP::T* const
                                                  out,
                                              const typename iksP::domainP::
                                                  T* const in0,
                                              const typename iksP::domainP::
                                                  T* const in1,
                                              NTTValueFor<brP::targetP::n, sizeof(typename brP::targetP::T) * 8>* bk,
                                              const typename iksP::targetP::
                                                  T* const ksk,
                                              const CuNTTHandler<brP::targetP::n, sizeof(typename brP::targetP::T) * 8>
                                                  ntt)
{
    __HomGate__<iksP, brP, μ, -1, 1, -iksP::domainP::μ, false,
                USE_RAW_PAIRED_NTT64<brP>>(
        out, in0, in1, bk, ksk, ntt);
}

template <class iksP = TFHEpp::lvl10param, class brP = TFHEpp::lvl01param,
          typename brP::targetP::T μ = TFHEpp::lvl1param::μ>
__global__ __launch_bounds__(NUM_THREAD4BLOCKBINARY_GATE<typename brP:: targetP>, MIN_BLOCKS4HOMGATE<typename brP:: targetP>) void __AndYNBootstrap__(typename brP::targetP::T* const
                                                  out,
                                              const typename iksP::domainP::
                                                  T* const in0,
                                              const typename iksP::domainP::
                                                  T* const in1,
                                              NTTValueFor<brP::targetP::n, sizeof(typename brP::targetP::T) * 8>* bk,
                                              const typename iksP::targetP::
                                                  T* const ksk,
                                              const CuNTTHandler<brP::targetP::n, sizeof(typename brP::targetP::T) * 8>
                                                  ntt)
{
    __HomGate__<iksP, brP, μ, 1, -1, -iksP::domainP::μ, false,
                USE_RAW_PAIRED_NTT64<brP>>(
        out, in0, in1, bk, ksk, ntt);
}

template <class iksP = TFHEpp::lvl10param, class brP = TFHEpp::lvl01param,
          typename brP::targetP::T μ = TFHEpp::lvl1param::μ>
__global__ __launch_bounds__(NUM_THREAD4BLOCKBINARY_GATE<typename brP:: targetP>, MIN_BLOCKS4HOMGATE<typename brP:: targetP>) void __OrNYBootstrap__(typename brP::targetP::T* const
                                                 out,
                                             const typename iksP::domainP::
                                                 T* const in0,
                                             const typename iksP::domainP::
                                                 T* const in1,
                                             NTTValueFor<brP::targetP::n, sizeof(typename brP::targetP::T) * 8>* bk,
                                             const typename iksP::targetP::
                                                 T* const ksk,
                                             const CuNTTHandler<brP::targetP::n, sizeof(typename brP::targetP::T) * 8>
                                                 ntt)
{
    __HomGate__<iksP, brP, μ, -1, 1, iksP::domainP::μ, false,
                USE_RAW_PAIRED_NTT64<brP>>(
        out, in0, in1, bk, ksk, ntt);
}

template <class iksP = TFHEpp::lvl10param, class brP = TFHEpp::lvl01param,
          typename brP::targetP::T μ = TFHEpp::lvl1param::μ>
__global__ __launch_bounds__(NUM_THREAD4BLOCKBINARY_GATE<typename brP:: targetP>, MIN_BLOCKS4HOMGATE<typename brP:: targetP>) void __OrYNBootstrap__(typename brP::targetP::T* const
                                                 out,
                                             const typename iksP::domainP::
                                                 T* const in0,
                                             const typename iksP::domainP::
                                                 T* const in1,
                                             NTTValueFor<brP::targetP::n, sizeof(typename brP::targetP::T) * 8>* bk,
                                             const typename iksP::targetP::
                                                 T* const ksk,
                                             const CuNTTHandler<brP::targetP::n, sizeof(typename brP::targetP::T) * 8>
                                                 ntt)
{
    __HomGate__<iksP, brP, μ, 1, -1, iksP::domainP::μ, false,
                USE_RAW_PAIRED_NTT64<brP>>(
        out, in0, in1, bk, ksk, ntt);
}

#ifdef USE_KEY_BUNDLE
// Key-bundle gate kernels (BR-IKS order)
#define DEFINE_KB_GATE_BRIKS(Name, casign_val, cbsign_val, offset_expr) \
    template <class brP = TFHEpp::lvl01param,                           \
              typename brP::targetP::T μ = TFHEpp::lvl1param::μ,        \
              class iksP = TFHEpp::lvl10param>                          \
    __global__ __launch_bounds__(NUM_THREAD4HOMGATE<typename brP::targetP>, MIN_BLOCKS4HOMGATE<typename brP::targetP>) void                 \
        __##Name##BootstrapKB__(                                        \
            typename iksP::targetP::T* const out,                       \
            const typename brP::domainP::T* const in0,                  \
            const typename brP::domainP::T* const in1,                  \
            NTTValueFor<brP::targetP::n, sizeof(typename brP::targetP::T) * 8>* bk,                           \
            const typename iksP::targetP::T* const ksk,                 \
            const NTTValueFor<brP::targetP::n, sizeof(typename brP::targetP::T) * 8>* const one_trgsw_ntt,    \
            const NTTValueFor<brP::targetP::n, sizeof(typename brP::targetP::T) * 8>* const xai_ntt,          \
            const CuNTTHandler<brP::targetP::n, sizeof(typename brP::targetP::T) * 8> ntt)                    \
    {                                                                   \
        __HomGateKeyBundle__<brP, μ, iksP, casign_val, cbsign_val,      \
                             offset_expr>(out, in0, in1, bk, ksk,       \
                                          one_trgsw_ntt, xai_ntt, ntt); \
    }

DEFINE_KB_GATE_BRIKS(Nand, -1, -1, brP::domainP::μ)
DEFINE_KB_GATE_BRIKS(Nor, -1, -1, -brP::domainP::μ)
DEFINE_KB_GATE_BRIKS(Xnor, -2, -2, -2 * brP::domainP::μ)
DEFINE_KB_GATE_BRIKS(And, 1, 1, -brP::domainP::μ)
DEFINE_KB_GATE_BRIKS(Or, 1, 1, brP::domainP::μ)
DEFINE_KB_GATE_BRIKS(Xor, 2, 2, 2 * brP::domainP::μ)
DEFINE_KB_GATE_BRIKS(AndNY, -1, 1, -brP::domainP::μ)
DEFINE_KB_GATE_BRIKS(AndYN, 1, -1, -brP::domainP::μ)
DEFINE_KB_GATE_BRIKS(OrNY, -1, 1, brP::domainP::μ)
DEFINE_KB_GATE_BRIKS(OrYN, 1, -1, brP::domainP::μ)
#undef DEFINE_KB_GATE_BRIKS

// Key-bundle gate kernels (IKS-BR order)
#define DEFINE_KB_GATE_IKSBR(Name, casign_val, cbsign_val, offset_expr)        \
    template <class iksP = TFHEpp::lvl10param, class brP = TFHEpp::lvl01param, \
              typename brP::targetP::T μ = TFHEpp::lvl1param::μ>               \
    __global__ __launch_bounds__(NUM_THREAD4HOMGATE<typename brP::targetP>, MIN_BLOCKS4HOMGATE<typename brP::targetP>) void                        \
        __##Name##BootstrapKB__(                                               \
            typename brP::targetP::T* const out,                               \
            const typename iksP::domainP::T* const in0,                        \
            const typename iksP::domainP::T* const in1,                        \
            NTTValueFor<brP::targetP::n, sizeof(typename brP::targetP::T) * 8>* bk,                                  \
            const typename iksP::targetP::T* const ksk,                        \
            const NTTValueFor<brP::targetP::n, sizeof(typename brP::targetP::T) * 8>* const one_trgsw_ntt,           \
            const NTTValueFor<brP::targetP::n, sizeof(typename brP::targetP::T) * 8>* const xai_ntt,                 \
            const CuNTTHandler<brP::targetP::n, sizeof(typename brP::targetP::T) * 8> ntt)                           \
    {                                                                          \
        __HomGateKeyBundle__<iksP, brP, μ, casign_val, cbsign_val,             \
                             offset_expr>(out, in0, in1, bk, ksk,              \
                                          one_trgsw_ntt, xai_ntt, ntt);        \
    }

DEFINE_KB_GATE_IKSBR(Nand, -1, -1, iksP::domainP::μ)
DEFINE_KB_GATE_IKSBR(Nor, -1, -1, -iksP::domainP::μ)
DEFINE_KB_GATE_IKSBR(Xnor, -2, -2, -2 * iksP::domainP::μ)
DEFINE_KB_GATE_IKSBR(And, 1, 1, -iksP::domainP::μ)
DEFINE_KB_GATE_IKSBR(Or, 1, 1, iksP::domainP::μ)
DEFINE_KB_GATE_IKSBR(Xor, 2, 2, 2 * iksP::domainP::μ)
DEFINE_KB_GATE_IKSBR(AndNY, -1, 1, -iksP::domainP::μ)
DEFINE_KB_GATE_IKSBR(AndYN, 1, -1, -iksP::domainP::μ)
DEFINE_KB_GATE_IKSBR(OrNY, -1, 1, iksP::domainP::μ)
DEFINE_KB_GATE_IKSBR(OrYN, 1, -1, iksP::domainP::μ)
#undef DEFINE_KB_GATE_IKSBR

// Key-bundle Mux (BR-IKS order)
template <class brP, typename brP::targetP::T μ, class iksP>
__global__ __launch_bounds__(NUM_THREAD4HOMGATE<typename brP:: targetP>, MIN_BLOCKS4HOMGATE<typename brP:: targetP>) void __MuxBootstrapKB__(typename iksP::targetP::T* const
                                                  out,
                                              const typename brP::domainP::
                                                  T* const inc,
                                              const typename brP::domainP::
                                                  T* const in1,
                                              const typename brP::domainP::
                                                  T* const in0,
                                              const NTTValueFor<brP::targetP::n, sizeof(typename brP::targetP::T) * 8>* const bk,
                                              const typename iksP::targetP::
                                                  T* const ksk,
                                              const NTTValueFor<brP::targetP::n, sizeof(typename brP::targetP::T) * 8>* const
                                                  one_trgsw_ntt,
                                              const NTTValueFor<brP::targetP::n, sizeof(typename brP::targetP::T) * 8>* const
                                                  xai_ntt,
                                              const CuNTTHandler<brP::targetP::n, sizeof(typename brP::targetP::T) * 8>
                                                  ntt)
{
    extern __shared__ char dyn_sh[];
    constexpr size_t fft_bytes = MEM4HOMGATE<typename brP::targetP>;
    constexpr bool low_lds = USE_LOW_LDS_BOOTSTRAP<typename brP::targetP>;
    constexpr size_t trlwe_bytes = (brP::targetP::k + 1) * brP::targetP::n *
                                   sizeof(typename brP::targetP::T);
    typename brP::targetP::T* trlwe1 =
        reinterpret_cast<typename brP::targetP::T*>(dyn_sh + fft_bytes);
    typename brP::targetP::T* trlwe0 =
        low_lds ? trlwe1
                : reinterpret_cast<typename brP::targetP::T*>(
                      dyn_sh + fft_bytes + trlwe_bytes);

    __BlindRotatePreAddKeyBundle__<brP, 1, 1, -brP::domainP::μ>(
        trlwe1, inc, in1, bk, one_trgsw_ntt, xai_ntt, ntt);
    volatile const uint32_t tid = ThisThreadRankInBlock();
    volatile const uint32_t bdim = ThisBlockSize();
    typename brP::targetP::T* tlwe =
        reinterpret_cast<typename brP::targetP::T*>(dyn_sh);

    if constexpr (low_lds) {
        typename brP::targetP::T saved[
            (brP::targetP::k * brP::targetP::n +
             NUM_THREAD4BLOCKBINARY_GATE<typename brP::targetP>) /
            NUM_THREAD4BLOCKBINARY_GATE<typename brP::targetP> + 1];
        __SampleExtractToRegisters__<typename brP::targetP, 0>(saved, trlwe1);
        __syncthreads();

        __BlindRotatePreAddKeyBundle__<brP, -1, 1, -brP::domainP::μ>(
            trlwe1, inc, in0, bk, one_trgsw_ntt, xai_ntt, ntt);
        __SampleExtractRegistersCombine__<typename brP::targetP, 0, false>(
            tlwe, saved, trlwe1);
        if (tid == 0) tlwe[brP::targetP::k * brP::targetP::n] += μ;
        __syncthreads();
    }
    else {
        __BlindRotatePreAddKeyBundle__<brP, -1, 1, -brP::domainP::μ>(
            trlwe0, inc, in0, bk, one_trgsw_ntt, xai_ntt, ntt);

        constexpr uint32_t trlwe_size = (brP::targetP::k + 1) * brP::targetP::n;
#pragma unroll
        for (int i = tid; i < trlwe_size; i += bdim) trlwe1[i] += trlwe0[i];
        if (tid == 0) trlwe1[brP::targetP::k * brP::targetP::n] += μ;
        __syncthreads();

        __SampleExtractIndex__<typename brP::targetP, 0>(tlwe, trlwe1);
        __syncthreads();
    }

    KeySwitchFromTLWE<iksP>(out, tlwe, ksk);
}

// Key-bundle NMux (BR-IKS order)
template <class brP, typename brP::targetP::T μ, class iksP>
__global__ __launch_bounds__(NUM_THREAD4HOMGATE<typename brP:: targetP>, MIN_BLOCKS4HOMGATE<typename brP:: targetP>) void __NMuxBootstrapKB__(typename iksP::targetP::T* const
                                                   out,
                                               const typename brP::domainP::
                                                   T* const inc,
                                               const typename brP::domainP::
                                                   T* const in1,
                                               const typename brP::domainP::
                                                   T* const in0,
                                               const NTTValueFor<brP::targetP::n, sizeof(typename brP::targetP::T) * 8>* const bk,
                                               const typename iksP::targetP::
                                                   T* const ksk,
                                               const NTTValueFor<brP::targetP::n, sizeof(typename brP::targetP::T) * 8>* const
                                                   one_trgsw_ntt,
                                               const NTTValueFor<brP::targetP::n, sizeof(typename brP::targetP::T) * 8>* const
                                                   xai_ntt,
                                               const CuNTTHandler<brP::targetP::n, sizeof(typename brP::targetP::T) * 8>
                                                   ntt)
{
    extern __shared__ char dyn_sh[];
    constexpr size_t fft_bytes = MEM4HOMGATE<typename brP::targetP>;
    constexpr bool low_lds = USE_LOW_LDS_BOOTSTRAP<typename brP::targetP>;
    constexpr size_t trlwe_bytes = (brP::targetP::k + 1) * brP::targetP::n *
                                   sizeof(typename brP::targetP::T);
    typename brP::targetP::T* trlwe1 =
        reinterpret_cast<typename brP::targetP::T*>(dyn_sh + fft_bytes);
    typename brP::targetP::T* trlwe0 =
        low_lds ? trlwe1
                : reinterpret_cast<typename brP::targetP::T*>(
                      dyn_sh + fft_bytes + trlwe_bytes);

    __BlindRotatePreAddKeyBundle__<brP, 1, 1, -brP::domainP::μ>(
        trlwe1, inc, in1, bk, one_trgsw_ntt, xai_ntt, ntt);
    volatile const uint32_t tid = ThisThreadRankInBlock();
    volatile const uint32_t bdim = ThisBlockSize();
    typename brP::targetP::T* tlwe =
        reinterpret_cast<typename brP::targetP::T*>(dyn_sh);

    if constexpr (low_lds) {
        typename brP::targetP::T saved[
            (brP::targetP::k * brP::targetP::n +
             NUM_THREAD4BLOCKBINARY_GATE<typename brP::targetP>) /
            NUM_THREAD4BLOCKBINARY_GATE<typename brP::targetP> + 1];
        __SampleExtractToRegisters__<typename brP::targetP, 0>(saved, trlwe1);
        __syncthreads();

        __BlindRotatePreAddKeyBundle__<brP, -1, 1, -brP::domainP::μ>(
            trlwe1, inc, in0, bk, one_trgsw_ntt, xai_ntt, ntt);
        __SampleExtractRegistersCombine__<typename brP::targetP, 0, true>(
            tlwe, saved, trlwe1);
        if (tid == 0) tlwe[brP::targetP::k * brP::targetP::n] -= μ;
        __syncthreads();
    }
    else {
        __BlindRotatePreAddKeyBundle__<brP, -1, 1, -brP::domainP::μ>(
            trlwe0, inc, in0, bk, one_trgsw_ntt, xai_ntt, ntt);

        constexpr uint32_t trlwe_size = (brP::targetP::k + 1) * brP::targetP::n;
#pragma unroll
        for (int i = tid; i < trlwe_size; i += bdim)
            trlwe1[i] = -trlwe1[i] - trlwe0[i];
        if (tid == 0) trlwe1[brP::targetP::k * brP::targetP::n] -= μ;
        __syncthreads();

        __SampleExtractIndex__<typename brP::targetP, 0>(tlwe, trlwe1);
        __syncthreads();
    }

    KeySwitchFromTLWE<iksP>(out, tlwe, ksk);
}

// Key-bundle Mux (IKS-BR order)
template <class iksP, class brP, typename brP::targetP::T μ>
__global__ __launch_bounds__(NUM_THREAD4HOMGATE<typename brP:: targetP>, MIN_BLOCKS4HOMGATE<typename brP:: targetP>) void __MuxBootstrapKB__(typename brP::targetP::T* const
                                                  out,
                                              const typename iksP::domainP::
                                                  T* const inc,
                                              const typename iksP::domainP::
                                                  T* const in1,
                                              const typename iksP::domainP::
                                                  T* const in0,
                                              const NTTValueFor<brP::targetP::n, sizeof(typename brP::targetP::T) * 8>* const bk,
                                              const typename iksP::targetP::
                                                  T* const ksk,
                                              const NTTValueFor<brP::targetP::n, sizeof(typename brP::targetP::T) * 8>* const
                                                  one_trgsw_ntt,
                                              const NTTValueFor<brP::targetP::n, sizeof(typename brP::targetP::T) * 8>* const
                                                  xai_ntt,
                                              const CuNTTHandler<brP::targetP::n, sizeof(typename brP::targetP::T) * 8>
                                                  ntt)
{
    __shared__ typename iksP::targetP::T
        tlwelvl0[iksP::targetP::k * iksP::targetP::n + 1];

    extern __shared__ char dyn_sh[];
    constexpr size_t fft_bytes = MEM4HOMGATE<typename brP::targetP>;
    constexpr bool low_lds = USE_LOW_LDS_BOOTSTRAP<typename brP::targetP>;
    constexpr size_t trlwe_bytes = (brP::targetP::k + 1) * brP::targetP::n *
                                   sizeof(typename brP::targetP::T);
    typename brP::targetP::T* tlwe1 =
        reinterpret_cast<typename brP::targetP::T*>(dyn_sh + fft_bytes);
    typename brP::targetP::T* tlwe0 =
        low_lds ? tlwe1
                : reinterpret_cast<typename brP::targetP::T*>(
                      dyn_sh + fft_bytes + trlwe_bytes);

    IdentityKeySwitchPreAdd<iksP, 1, 1, -iksP::domainP::μ>(tlwelvl0, inc, in1,
                                                           ksk);
    __syncthreads();
    __BlindRotateKeyBundle__<brP>(tlwe1, tlwelvl0, μ, bk, one_trgsw_ntt,
                                  xai_ntt, ntt);
    __SampleExtractIndex__<typename brP::targetP, 0>(out, tlwe1);

    IdentityKeySwitchPreAdd<iksP, -1, 1, -iksP::domainP::μ>(tlwelvl0, inc, in0,
                                                            ksk);
    __syncthreads();
    __BlindRotateKeyBundle__<brP>(tlwe0, tlwelvl0, μ, bk, one_trgsw_ntt,
                                  xai_ntt, ntt);

    volatile const uint32_t tid = ThisThreadRankInBlock();
    volatile const uint32_t bdim = ThisBlockSize();
    if constexpr (low_lds) {
        __SampleExtractCombine__<typename brP::targetP, 0, false>(out, tlwe0);
    }
    else {
        __SampleExtractIndex__<typename brP::targetP, 0>(tlwe1, tlwe0);
        __syncthreads();

        constexpr uint32_t tlwe_size = brP::targetP::k * brP::targetP::n + 1;
#pragma unroll
        for (int i = tid; i < tlwe_size; i += bdim) out[i] += tlwe1[i];
    }
    if (tid == 0) out[brP::targetP::k * brP::targetP::n] += μ;
}

// Key-bundle NMux (IKS-BR order)
template <class iksP, class brP, typename brP::targetP::T μ>
__global__ __launch_bounds__(NUM_THREAD4HOMGATE<typename brP:: targetP>, MIN_BLOCKS4HOMGATE<typename brP:: targetP>) void __NMuxBootstrapKB__(typename brP::targetP::T* const
                                                   out,
                                               const typename iksP::domainP::
                                                   T* const inc,
                                               const typename iksP::domainP::
                                                   T* const in1,
                                               const typename iksP::domainP::
                                                   T* const in0,
                                               const NTTValueFor<brP::targetP::n, sizeof(typename brP::targetP::T) * 8>* const bk,
                                               const typename iksP::targetP::
                                                   T* const ksk,
                                               const NTTValueFor<brP::targetP::n, sizeof(typename brP::targetP::T) * 8>* const
                                                   one_trgsw_ntt,
                                               const NTTValueFor<brP::targetP::n, sizeof(typename brP::targetP::T) * 8>* const
                                                   xai_ntt,
                                               const CuNTTHandler<brP::targetP::n, sizeof(typename brP::targetP::T) * 8>
                                                   ntt)
{
    __shared__ typename iksP::targetP::T
        tlwelvl0[iksP::targetP::k * iksP::targetP::n + 1];

    extern __shared__ char dyn_sh[];
    constexpr size_t fft_bytes = MEM4HOMGATE<typename brP::targetP>;
    constexpr bool low_lds = USE_LOW_LDS_BOOTSTRAP<typename brP::targetP>;
    constexpr size_t trlwe_bytes = (brP::targetP::k + 1) * brP::targetP::n *
                                   sizeof(typename brP::targetP::T);
    typename brP::targetP::T* tlwe1 =
        reinterpret_cast<typename brP::targetP::T*>(dyn_sh + fft_bytes);
    typename brP::targetP::T* tlwe0 =
        low_lds ? tlwe1
                : reinterpret_cast<typename brP::targetP::T*>(
                      dyn_sh + fft_bytes + trlwe_bytes);

    IdentityKeySwitchPreAdd<iksP, 1, 1, -iksP::domainP::μ>(tlwelvl0, inc, in1,
                                                           ksk);
    __syncthreads();
    __BlindRotateKeyBundle__<brP>(tlwe1, tlwelvl0, μ, bk, one_trgsw_ntt,
                                  xai_ntt, ntt);
    __SampleExtractIndex__<typename brP::targetP, 0>(out, tlwe1);

    IdentityKeySwitchPreAdd<iksP, -1, 1, -iksP::domainP::μ>(tlwelvl0, inc, in0,
                                                            ksk);
    __syncthreads();
    __BlindRotateKeyBundle__<brP>(tlwe0, tlwelvl0, μ, bk, one_trgsw_ntt,
                                  xai_ntt, ntt);

    volatile const uint32_t tid = ThisThreadRankInBlock();
    volatile const uint32_t bdim = ThisBlockSize();
    if constexpr (low_lds) {
        __SampleExtractCombine__<typename brP::targetP, 0, true>(out, tlwe0);
    }
    else {
        __SampleExtractIndex__<typename brP::targetP, 0>(tlwe1, tlwe0);
        __syncthreads();

        constexpr uint32_t tlwe_size = brP::targetP::k * brP::targetP::n + 1;
#pragma unroll
        for (int i = tid; i < tlwe_size; i += bdim) out[i] = -out[i] - tlwe1[i];
    }
    if (tid == 0) out[brP::targetP::k * brP::targetP::n] -= μ;
}
#endif  // USE_KEY_BUNDLE

template <class P>
__global__
__launch_bounds__(NUM_THREAD4BLOCKBINARY_GATE<TFHEpp::lvl1param>, MIN_BLOCKS4HOMGATE<TFHEpp::lvl1param>) void __CopyBootstrap__(
    typename P::T* const out, const typename P::T* const in)
{
    const uint tid = ThisThreadRankInBlock();
    const uint bdim = ThisBlockSize();
    for (int i = tid; i <= P::k * P::n; i += bdim) out[i] = in[i];
    __syncthreads();
}

template <class P>
__global__
__launch_bounds__(NUM_THREAD4BLOCKBINARY_GATE<TFHEpp::lvl1param>, MIN_BLOCKS4HOMGATE<TFHEpp::lvl1param>) void __NotBootstrap__(
    typename P::T* const out, const typename P::T* const in)
{
    const uint tid = ThisThreadRankInBlock();
    const uint bdim = ThisBlockSize();
    for (int i = tid; i <= P::k * P::n; i += bdim) out[i] = -in[i];
    __syncthreads();
}

// Finish raw MUX/NMux after an AND has written the first partial output.
// A separate CTA launch keeps each blind rotation's register lifetime local.
template <class iksP, class brP, typename brP::targetP::T mu, bool Negate>
__global__ __launch_bounds__(NUM_THREAD4BLOCKBINARY_GATE<typename brP::targetP>,
                            MIN_BLOCKS4HOMGATE<typename brP::targetP>)
void __RawMuxCombine__(typename brP::targetP::T* out,
    const typename iksP::domainP::T* selector,
    const typename iksP::domainP::T* data_zero,
    const NTTValueFor<brP::targetP::n, sizeof(typename brP::targetP::T) * 8>* bk,
    const typename iksP::targetP::T* ksk,
    CuNTTHandler<brP::targetP::n, sizeof(typename brP::targetP::T) * 8> ntt)
{
    using P = typename brP::targetP;
    __shared__ typename iksP::targetP::T tlwe[iksP::targetP::k * iksP::targetP::n + 1];
    extern __shared__ char dyn_sh[];
    constexpr size_t prefix = MEM4RAWBINARYGATE_DYN<brP> -
        (P::k + 1) * P::n * sizeof(typename P::T);
    auto* trlwe = reinterpret_cast<typename P::T*>(dyn_sh + prefix);
    __KeySwitchMuxPreAdd__<iksP, brP, -1, 1, -iksP::domainP::μ>(
        tlwe, selector, data_zero, ksk, dyn_sh);
    __syncthreads();
    __BlindRotate__<brP, false, USE_RAW_PAIRED_NTT64<brP>>(
        trlwe, tlwe, mu, bk, ntt);
    __SampleExtractCombine__<P, 0, Negate>(out, trlwe);
    if (threadIdx.x == 0) {
        if constexpr (Negate) out[P::k * P::n] -= mu;
        else out[P::k * P::n] += mu;
    }
}

// Mux(inc,in1,in0) = inc?in1:in0 = inc&in1 + (!inc)&in0
template <class iksP, class brP, typename brP::targetP::T μ>
__global__ __launch_bounds__(NUM_THREAD4BLOCKBINARY_GATE<typename brP:: targetP>, MIN_BLOCKS4HOMGATE<typename brP:: targetP>) void __MuxBootstrap__(typename brP::targetP::T* const out,
                                            const typename iksP::domainP::
                                                T* const inc,
                                            const typename iksP::domainP::
                                                T* const in1,
                                            const typename iksP::domainP::
                                                T* const in0,
                                            const NTTValueFor<brP::targetP::n, sizeof(typename brP::targetP::T) * 8>* const bk,
                                            const typename iksP::targetP::
                                                T* const ksk,
                                            const CuNTTHandler<brP::targetP::n, sizeof(typename brP::targetP::T) * 8>
                                                ntt)
{
    __shared__ typename iksP::targetP::T
        tlwelvl0[iksP::targetP::k * iksP::targetP::n + 1];

    extern __shared__ char dyn_sh[];
    constexpr size_t fft_bytes = MEM4HOMGATE<typename brP::targetP>;
    constexpr bool low_lds = USE_LOW_LDS_BOOTSTRAP<typename brP::targetP>;
    constexpr size_t trlwe_bytes = (brP::targetP::k + 1) * brP::targetP::n *
                                   sizeof(typename brP::targetP::T);
    typename brP::targetP::T* tlwe1 =
        reinterpret_cast<typename brP::targetP::T*>(dyn_sh + fft_bytes);
    typename brP::targetP::T* tlwe0 =
        low_lds ? tlwe1
                : reinterpret_cast<typename brP::targetP::T*>(
                      dyn_sh + fft_bytes + trlwe_bytes);

    __KeySwitchMuxPreAdd__<iksP, brP, 1, 1, -iksP::domainP::μ>(
        tlwelvl0, inc, in1, ksk, dyn_sh);
    __syncthreads();
    // Exact carry lowering benefits this scalar 64-bit MUX schedule.
    __BlindRotate__<brP, false, false,
                    sizeof(typename brP::targetP::T) == 8
#ifdef USE_HIP_REGISTER_MONOMIALS31
                    , true
#endif
                    >(tlwe1, tlwelvl0, μ, bk, ntt);

    __KeySwitchMuxPreAdd__<iksP, brP, -1, 1, -iksP::domainP::μ>(
        tlwelvl0, inc, in0, ksk, dyn_sh);
    __syncthreads();
    // Both key switches have consumed their inputs before any aliased write.
    __SampleExtractIndex__<typename brP::targetP, 0>(out, tlwe1);
    // The low-LDS layout reuses tlwe1 for the second blind rotation.
    __syncthreads();
    __BlindRotate__<brP, false, false,
                    sizeof(typename brP::targetP::T) == 8
#ifdef USE_HIP_REGISTER_MONOMIALS31
                    , true
#endif
                    >(tlwe0, tlwelvl0, μ, bk, ntt);

    volatile const uint32_t tid = ThisThreadRankInBlock();
    volatile const uint32_t bdim = ThisBlockSize();
    if constexpr (low_lds) {
        __SampleExtractCombine__<typename brP::targetP, 0, false>(out, tlwe0);
    }
    else {
        __SampleExtractIndex__<typename brP::targetP, 0>(tlwe1, tlwe0);
        __syncthreads();

        constexpr uint32_t tlwe_size = brP::targetP::k * brP::targetP::n + 1;
#pragma unroll
        for (int i = tid; i < tlwe_size; i += bdim) out[i] += tlwe1[i];
    }
    if (tid == 0) out[brP::targetP::k * brP::targetP::n] += μ;
}

// NMux(inc,in1,in0) = !(inc?in1:in0) = !(inc&in1 + (!inc)&in0)
template <class iksP, class brP, typename brP::targetP::T μ>
__global__ __launch_bounds__(NUM_THREAD4BLOCKBINARY_GATE<typename brP:: targetP>, MIN_BLOCKS4HOMGATE<typename brP:: targetP>) void __NMuxBootstrap__(typename brP::targetP::T* const
                                                 out,
                                             const typename iksP::domainP::
                                                 T* const inc,
                                             const typename iksP::domainP::
                                                 T* const in1,
                                             const typename iksP::domainP::
                                                 T* const in0,
                                             const NTTValueFor<brP::targetP::n, sizeof(typename brP::targetP::T) * 8>* const bk,
                                             const typename iksP::targetP::
                                                 T* const ksk,
                                             const CuNTTHandler<brP::targetP::n, sizeof(typename brP::targetP::T) * 8>
                                                 ntt)
{
    __shared__ typename iksP::targetP::T
        tlwelvl0[iksP::targetP::k * iksP::targetP::n + 1];

    extern __shared__ char dyn_sh[];
    constexpr size_t fft_bytes = MEM4HOMGATE<typename brP::targetP>;
    constexpr bool low_lds = USE_LOW_LDS_BOOTSTRAP<typename brP::targetP>;
    constexpr size_t trlwe_bytes = (brP::targetP::k + 1) * brP::targetP::n *
                                   sizeof(typename brP::targetP::T);
    typename brP::targetP::T* tlwe1 =
        reinterpret_cast<typename brP::targetP::T*>(dyn_sh + fft_bytes);
    typename brP::targetP::T* tlwe0 =
        low_lds ? tlwe1
                : reinterpret_cast<typename brP::targetP::T*>(
                      dyn_sh + fft_bytes + trlwe_bytes);

    __KeySwitchMuxPreAdd__<iksP, brP, 1, 1, -iksP::domainP::μ>(
        tlwelvl0, inc, in1, ksk, dyn_sh);
    __syncthreads();
    // Exact carry lowering benefits this scalar 64-bit MUX schedule.
    __BlindRotate__<brP, false, false,
                    sizeof(typename brP::targetP::T) == 8
#ifdef USE_HIP_REGISTER_MONOMIALS31
                    , true
#endif
                    >(tlwe1, tlwelvl0, μ, bk, ntt);

    __KeySwitchMuxPreAdd__<iksP, brP, -1, 1, -iksP::domainP::μ>(
        tlwelvl0, inc, in0, ksk, dyn_sh);
    __syncthreads();
    // Both key switches have consumed their inputs before any aliased write.
    __SampleExtractIndex__<typename brP::targetP, 0>(out, tlwe1);
    // The low-LDS layout reuses tlwe1 for the second blind rotation.
    __syncthreads();
    __BlindRotate__<brP, false, false,
                    sizeof(typename brP::targetP::T) == 8
#ifdef USE_HIP_REGISTER_MONOMIALS31
                    , true
#endif
                    >(tlwe0, tlwelvl0, μ, bk, ntt);

    volatile const uint32_t tid = ThisThreadRankInBlock();
    volatile const uint32_t bdim = ThisBlockSize();
    if constexpr (low_lds) {
        __SampleExtractCombine__<typename brP::targetP, 0, true>(out, tlwe0);
    }
    else {
        __SampleExtractIndex__<typename brP::targetP, 0>(tlwe1, tlwe0);
        __syncthreads();

        constexpr uint32_t tlwe_size = brP::targetP::k * brP::targetP::n + 1;
#pragma unroll
        for (int i = tid; i < tlwe_size; i += bdim) out[i] = -out[i] - tlwe1[i];
    }
    if (tid == 0) out[brP::targetP::k * brP::targetP::n] -= μ;
}

void Bootstrap(TFHEpp::lvl0param::T* const out,
               const TFHEpp::lvl0param::T* const in, const lvl1param::T mu,
               const cudaStream_t st, const int gpuNum)
{
    constexpr size_t shared_bytes = MEM4HOMGATE<TFHEpp::lvl1param>;
    ConfigureGateSharedMemory(__Bootstrap__<lvl01param, lvl10param>, shared_bytes);
    __Bootstrap__<lvl01param, lvl10param>
        <<<1, NUM_THREAD4BLOCKBINARY_GATE<TFHEpp::lvl1param>, shared_bytes, st>>>(
            out, in, mu, bk_ntts[gpuNum], ksk_devs[gpuNum],
            *ntt_handlers[gpuNum]);
    CuCheckError();
}

void CMUXNTTkernel(TFHEpp::lvl1param::T* const res, const NTTValue* const cs,
                   TFHEpp::lvl1param::T* const c1,
                   TFHEpp::lvl1param::T* const c0, cudaStream_t st,
                   const int gpuNum)
{
    constexpr size_t shmem_size =
        (TFHEpp::lvl1param::k + 2) * TFHEpp::lvl1param::n * sizeof(NTTValue);
    ConfigureGateSharedMemory(__CMUXNTT__, shmem_size);
    __CMUXNTT__<<<1, NUM_THREAD4HOMGATE<TFHEpp::lvl1param>, shmem_size, st>>>(
        res, cs, c1, c0, *ntt_handlers[gpuNum]);
    CuCheckError();
}

void BootstrapTLWE2TRLWE(TFHEpp::lvl1param::T* const out,
                         const TFHEpp::lvl0param::T* const in,
                         const lvl1param::T mu, const cudaStream_t st,
                         const int gpuNum)
{
    ConfigureGateSharedMemory(__BlindRotateGlobal__<TFHEpp::lvl01param>, MEM4HOMGATE<TFHEpp::lvl1param>);
    __BlindRotateGlobal__<TFHEpp::lvl01param>
        <<<1, NUM_THREAD4BLOCKBINARY_GATE<TFHEpp::lvl1param>,
           MEM4HOMGATE<TFHEpp::lvl1param>, st>>>(out, in, mu, bk_ntts[gpuNum],
#ifdef USE_KEY_BUNDLE
                                                 one_trgsw_ntt_devs[gpuNum],
                                                 xai_ntt_devs[gpuNum],
#endif
                                                 *ntt_handlers[gpuNum]);
    CuCheckError();
}

void SEIandBootstrap2TRLWE(TFHEpp::lvl1param::T* const out,
                           const TFHEpp::lvl1param::T* const in,
                           const lvl1param::T mu, const cudaStream_t st,
                           const int gpuNum)
{
    // Shared memory layout (all uint32_t / NTTValue):
    // [0, (k+2)*N): Accumulate working space
    // [(k+2)*N, (2k+3)*N): tlwe (TRLWE)
    // [(2k+3)*N, ...): tlwelvl0 (lvl0 TLWE, ceil((n0+1)/2+1) uint32_ts)
    constexpr size_t shmem_elems =
        (lvl1param::k + 2 + lvl1param::k + 1) * lvl1param::n +
        (lvl0param::n + 1) / 2 + 1;
    constexpr size_t shmem_size = shmem_elems * sizeof(NTTValue);
    ConfigureGateSharedMemory(__SEIandBootstrap2TRLWE__, shmem_size);
    __SEIandBootstrap2TRLWE__<<<1, NUM_THREAD4HOMGATE<TFHEpp::lvl1param>,
                                shmem_size, st>>>(
        out, in, mu, bk_ntts[gpuNum], ksk_devs[gpuNum],
#ifdef USE_KEY_BUNDLE
        one_trgsw_ntt_devs[gpuNum], xai_ntt_devs[gpuNum],
#endif
        *ntt_handlers[gpuNum]);
    CuCheckError();
}

#if defined(CUFHE_COOPERATIVE_NAND) && (defined(USE_CUDA_COOPERATIVE_SCALAR) || defined(USE_HIP_COOPERATIVE_SCALAR))
namespace {
bool TryCooperativeScalarNand(TFHEpp::lvl0param::T*,
    const TFHEpp::lvl0param::T*, const TFHEpp::lvl0param::T*, cudaStream_t, int);
bool TryCooperativeScalarNand(TFHEpp::lvl2param::T*,
    const TFHEpp::lvl2param::T*, const TFHEpp::lvl2param::T*, cudaStream_t, int);
#if !defined(CUFHE_USE_HIP)
template <bool Public>
bool TryCooperativeLvl1NandBatch(
    std::conditional_t<Public, TFHEpp::lvl0param::T, TFHEpp::lvl1param::T>* out,
    size_t out_stride,
    const std::conditional_t<Public, TFHEpp::lvl0param::T, TFHEpp::lvl1param::T>* in0,
    size_t in0_stride,
    const std::conditional_t<Public, TFHEpp::lvl0param::T, TFHEpp::lvl1param::T>* in1,
    size_t in1_stride,
    uint32_t count, cudaStream_t stream, int gpu);
#endif
}
#endif
#if defined(CUFHE_COOPERATIVE_FFT_NAND) && defined(USE_CUDA_COOPERATIVE_SCALAR)
namespace {
template <class brP, class iksP, bool Public>
bool TryCooperativeFFTNandBatch(
    std::conditional_t<Public, typename brP::domainP::T, typename brP::targetP::T>* out,
    size_t out_stride,
    const std::conditional_t<Public, typename brP::domainP::T, typename brP::targetP::T>* in0,
    size_t in0_stride,
    const std::conditional_t<Public, typename brP::domainP::T, typename brP::targetP::T>* in1,
    size_t in1_stride,
    uint32_t count, cudaStream_t stream, int gpu);
}
#endif

template <class brP, typename brP::targetP::T μ, class iksP>
void NandBootstrap(typename iksP::targetP::T* const out,
                   const typename brP::domainP::T* const in0,
                   const typename brP::domainP::T* const in1,
                   const cudaStream_t st, const int gpuNum)
{
#if defined(CUFHE_COOPERATIVE_NAND) && (defined(USE_CUDA_COOPERATIVE_SCALAR) || defined(USE_HIP_COOPERATIVE_SCALAR))
    if constexpr (std::is_same_v<iksP, TFHEpp::lvl20param> &&
                  std::is_same_v<brP, TFHEpp::lvl02param> &&

#ifndef CUFHE_USE_HIP
                  USE_RAW_PAIRED_NTT64<brP> &&
#endif
                  μ == brP::targetP::μ) {
        if (TryCooperativeScalarNand(out, in0, in1, st, gpuNum)) return;
    }
#if !defined(CUFHE_USE_HIP)
    if constexpr (std::is_same_v<iksP, TFHEpp::lvl10param> &&
                  std::is_same_v<brP, TFHEpp::lvl01param> &&
                  USE_PAIRED_NTT<typename brP::targetP> &&
                  μ == brP::targetP::μ) {
        constexpr size_t elements = brP::domainP::k * brP::domainP::n + 1;
        if (TryCooperativeLvl1NandBatch<true>(
                out, elements, in0, elements, in1, elements, 1, st, gpuNum))
            return;
    }
#endif
#endif
#if defined(CUFHE_COOPERATIVE_FFT_NAND) && defined(USE_CUDA_COOPERATIVE_SCALAR)
    if constexpr (USE_GPU_FFT_256_BLOCK_BINARY<typename brP::targetP> &&
                  μ == brP::targetP::μ &&
                  ((std::is_same_v<brP, TFHEpp::lvl02param> &&
                    std::is_same_v<iksP, TFHEpp::lvl20param>) ||
                   (std::is_same_v<brP, TFHEpp::lvl01param> &&
                    std::is_same_v<iksP, TFHEpp::lvl10param>))) {
        constexpr size_t elements = brP::domainP::k * brP::domainP::n + 1;
        if (TryCooperativeFFTNandBatch<brP, iksP, true>(
                out, elements, in0, elements, in1, elements, 1, st, gpuNum))
            return;
    }
#endif

#ifdef USE_KEY_BUNDLE
    if constexpr (sizeof(typename brP::targetP::T) == 8) {
        cudaFuncSetAttribute(__NandBootstrapKB__<brP, brP::targetP::μ, iksP>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize,
                             MEM4HOMGATE_DYN<typename brP::targetP>);
        __NandBootstrapKB__<brP, μ, iksP>
            <<<1, NUM_THREAD4HOMGATE<typename brP::targetP>,
               MEM4HOMGATE_DYN<typename brP::targetP>, st>>>(
                out, in0, in1, bk_ntts_lvl02[gpuNum], ksk_devs_lvl20[gpuNum],
                one_trgsw_ntt_devs_lvl02[gpuNum], xai_ntt_devs_lvl02[gpuNum],
                *ntt_handlers_lvl02[gpuNum]);
    }
    else {
        cudaFuncSetAttribute(__NandBootstrapKB__<brP, brP::targetP::μ, iksP>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize,
                             MEM4HOMGATE_DYN<typename brP::targetP>);
        __NandBootstrapKB__<brP, μ, iksP>
            <<<1, NUM_THREAD4HOMGATE<typename brP::targetP>,
               MEM4HOMGATE_DYN<typename brP::targetP>, st>>>(
                out, in0, in1, bk_ntts[gpuNum], ksk_devs[gpuNum],
                one_trgsw_ntt_devs[gpuNum], xai_ntt_devs[gpuNum],
                *ntt_handlers[gpuNum]);
    }
#else
    ConfigureGateSharedMemory(__NandBootstrap__<brP, brP::targetP::μ, iksP>,
                              MEM4HOMGATE_BINARY_DYN<typename brP::targetP>);
    if constexpr (sizeof(typename brP::targetP::T) == 8) {
        __NandBootstrap__<brP, μ, iksP>
            <<<1, NUM_THREAD4BLOCKBINARY_GATE<typename brP::targetP>,
               MEM4HOMGATE_BINARY_DYN<typename brP::targetP>, st>>>(
                out, in0, in1, bk_ntts_lvl02[gpuNum], ksk_devs_lvl20[gpuNum],
                *ntt_handlers_lvl02[gpuNum]);
    }
    else {
        __NandBootstrap__<brP, μ, iksP>
            <<<1, NUM_THREAD4BLOCKBINARY_GATE<typename brP::targetP>,
               MEM4HOMGATE_BINARY_DYN<typename brP::targetP>, st>>>(
                out, in0, in1, bk_ntts[gpuNum], ksk_devs[gpuNum],
                *ntt_handlers[gpuNum]);
    }
#endif
    CuCheckError();
}
#define INST(brP, μ, iksP)                                                \
    template void NandBootstrap<brP, μ, iksP>(                            \
        typename iksP::targetP::T* const out,                             \
        const typename brP::domainP::T* const in0,                        \
        const typename brP::domainP::T* const in1, const cudaStream_t st, \
        const int gpuNum)
INST(TFHEpp::lvl01param, TFHEpp::lvl1param::μ, TFHEpp::lvl10param);
INST(TFHEpp::lvl02param, TFHEpp::lvl2param::μ, TFHEpp::lvl20param);
#undef INST
template <class iksP, class brP, typename brP::targetP::T μ>
void NandBootstrap(typename brP::targetP::T* const out,
                   const typename iksP::domainP::T* const in0,
                   const typename iksP::domainP::T* const in1,
                   const cudaStream_t st, const int gpuNum)
{
#if defined(CUFHE_COOPERATIVE_NAND) && (defined(USE_CUDA_COOPERATIVE_SCALAR) || defined(USE_HIP_COOPERATIVE_SCALAR))
    if constexpr (std::is_same_v<iksP, TFHEpp::lvl20param> &&
                  std::is_same_v<brP, TFHEpp::lvl02param> &&

#ifndef CUFHE_USE_HIP
                  USE_RAW_PAIRED_NTT64<brP> &&
#endif
                  μ == brP::targetP::μ) {
        if (TryCooperativeScalarNand(out, in0, in1, st, gpuNum)) return;
    }
#if !defined(CUFHE_USE_HIP)
    if constexpr (std::is_same_v<iksP, TFHEpp::lvl10param> &&
                  std::is_same_v<brP, TFHEpp::lvl01param> &&
                  USE_PAIRED_NTT<typename brP::targetP> &&
                  μ == brP::targetP::μ) {
        constexpr size_t elements = brP::targetP::k * brP::targetP::n + 1;
        if (TryCooperativeLvl1NandBatch<false>(
                out, elements, in0, elements, in1, elements, 1, st, gpuNum))
            return;
    }
#endif
#endif
#if defined(CUFHE_COOPERATIVE_FFT_NAND) && defined(USE_CUDA_COOPERATIVE_SCALAR)
    if constexpr (USE_GPU_FFT_256_BLOCK_BINARY<typename brP::targetP> &&
                  μ == brP::targetP::μ &&
                  ((std::is_same_v<brP, TFHEpp::lvl02param> &&
                    std::is_same_v<iksP, TFHEpp::lvl20param>) ||
                   (std::is_same_v<brP, TFHEpp::lvl01param> &&
                    std::is_same_v<iksP, TFHEpp::lvl10param>))) {
        constexpr size_t elements = brP::targetP::k * brP::targetP::n + 1;
        if (TryCooperativeFFTNandBatch<brP, iksP, false>(
                out, elements, in0, elements, in1, elements, 1, st, gpuNum))
            return;
    }
#endif

#ifdef USE_KEY_BUNDLE
    if constexpr (sizeof(typename brP::targetP::T) == 8) {
        cudaFuncSetAttribute(__NandBootstrapKB__<iksP, brP, brP::targetP::μ>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize,
                             MEM4HOMGATE_DYN<typename brP::targetP>);
        __NandBootstrapKB__<iksP, brP, μ>
            <<<1, NUM_THREAD4HOMGATE<typename brP::targetP>,
               MEM4HOMGATE_DYN<typename brP::targetP>, st>>>(
                out, in0, in1, bk_ntts_lvl02[gpuNum], ksk_devs_lvl20[gpuNum],
                one_trgsw_ntt_devs_lvl02[gpuNum], xai_ntt_devs_lvl02[gpuNum],
                *ntt_handlers_lvl02[gpuNum]);
    }
    else {
        cudaFuncSetAttribute(__NandBootstrapKB__<iksP, brP, brP::targetP::μ>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize,
                             MEM4HOMGATE_DYN<typename brP::targetP>);
        __NandBootstrapKB__<iksP, brP, μ>
            <<<1, NUM_THREAD4HOMGATE<typename brP::targetP>,
               MEM4HOMGATE_DYN<typename brP::targetP>, st>>>(
                out, in0, in1, bk_ntts[gpuNum], ksk_devs[gpuNum],
                one_trgsw_ntt_devs[gpuNum], xai_ntt_devs[gpuNum],
                *ntt_handlers[gpuNum]);
    }
#else
    ConfigureGateSharedMemory(__NandBootstrap__<iksP, brP, brP::targetP::μ>,
                              MEM4RAWBINARYGATE_DYN<brP>);
    if constexpr (sizeof(typename brP::targetP::T) == 8) {
        __NandBootstrap__<iksP, brP, μ>
            <<<1, NUM_THREAD4BLOCKBINARY_GATE<typename brP::targetP>,
               MEM4RAWBINARYGATE_DYN<brP>, st>>>(
                out, in0, in1, bk_ntts_lvl02[gpuNum], ksk_devs_lvl20[gpuNum],
                *ntt_handlers_lvl02[gpuNum]);
    }
    else {
        __NandBootstrap__<iksP, brP, μ>
            <<<1, NUM_THREAD4BLOCKBINARY_GATE<typename brP::targetP>,
               MEM4RAWBINARYGATE_DYN<brP>, st>>>(
                out, in0, in1, bk_ntts[gpuNum], ksk_devs[gpuNum],
                *ntt_handlers[gpuNum]);
    }
#endif
    CuCheckError();
}
#define INST(iksP, brP, μ)                                                 \
    template void NandBootstrap<iksP, brP, μ>(                             \
        typename brP::targetP::T* const out,                               \
        const typename iksP::domainP::T* const in0,                        \
        const typename iksP::domainP::T* const in1, const cudaStream_t st, \
        const int gpuNum)
INST(TFHEpp::lvl10param, TFHEpp::lvl01param, TFHEpp::lvl1param::μ);
INST(TFHEpp::lvl20param, TFHEpp::lvl02param, TFHEpp::lvl2param::μ);
#undef INST

#if defined(CUFHE_COOPERATIVE_NAND)
namespace {
namespace cg = cooperative_groups;
using CoopBR = TFHEpp::lvl02param;
using CoopKS = TFHEpp::lvl20param;
using CoopTarget = CoopBR::targetP;
using CoopWord = CoopTarget::T;
template <bool Public>
using CoopIO = std::conditional_t<Public, CoopBR::domainP::T, CoopWord>;
constexpr int CoopN = CoopTarget::n;
constexpr int CoopRows = BootstrappingTRGSWRows<CoopTarget>;
constexpr int CoopThreads = CoopN / 2;
constexpr size_t CoopKeyWords = size_t(CoopRows) * (CoopTarget::k + 1) * CoopN;
constexpr size_t CoopScratchBytes =
    (CoopRows + 1) * (CoopTarget::k + 1) * CoopN * sizeof(CoopWord) +
    CoopBR::domainP::n * sizeof(CoopBR::domainP::T);
// Exponents are uint16_t; round the next sample's state up to 16-byte alignment
// so 128-bit vector global loads/stores stay aligned for every sample.
constexpr size_t CoopScratchWords =
    ((CoopScratchBytes + 15) & ~size_t{15}) / sizeof(CoopWord);
constexpr size_t CoopSharedBytes = 65536;
static_assert(CoopN == 1024 && CoopTarget::k == 2 && CoopRows == 9 &&
              CoopBR::domainP::ell == 2);
static_assert(CoopTarget::l == CoopTarget::lₐ &&
              CoopTarget::Bgbit == CoopTarget::Bgₐbit);

#if !defined(CUFHE_USE_HIP)
__device__ __forceinline__ uint16_t CoopLoadU16CG(const uint16_t* ptr)
{
    uint16_t v;
    asm volatile("ld.global.cg.u16 %0, [%1];" : "=h"(v) : "l"(ptr));
    return v;
}

__device__ __forceinline__ ulonglong2 CoopLoadU64x2CG(const uint64_t* ptr)
{
    ulonglong2 v;
    asm volatile("ld.global.cg.v2.u64 {%0, %1}, [%2];"
                 : "=l"(v.x), "=l"(v.y) : "l"(ptr));
    return v;
}

__device__ __forceinline__ void CoopStoreU64x2CG(uint64_t* ptr, ulonglong2 v)
{
    asm volatile("st.global.cg.v2.u64 [%0], {%1, %2};"
                 :: "l"(ptr), "l"(v.x), "l"(v.y));
}
#endif

// Small independent batches trade extra SMs and global partial sums for latency.
// Every sample has nine row CTAs. All CTAs participate in every grid barrier;
// the host only launches a grid that can be resident in full.
template <bool Public, bool Dense = false>
__global__ __launch_bounds__(CoopThreads, Dense ? 2 : 1)
void CooperativeNandBatchKernel(
    CoopIO<Public>* out, size_t out_stride,
    const CoopIO<Public>* in0, size_t in0_stride,
    const CoopIO<Public>* in1, size_t in1_stride,
    const uint64_t* bk, const CoopKS::targetP::T* ksk,
    CuNTTHandler<CoopN, 64> ntt, CoopWord* scratch)
{
    auto grid = cg::this_grid();
    const int tid = threadIdx.x;
    const int row = blockIdx.x % CoopRows, sample = blockIdx.x / CoopRows;
    out += sample * out_stride;
    in0 += sample * in0_stride;
    in1 += sample * in1_stride;
    scratch += sample * CoopScratchWords;
    extern __shared__ __align__(16) unsigned char dynamic_shared[];
    auto* work = reinterpret_cast<uint64_t*>(dynamic_shared);
    __shared__ CoopBR::domainP::T lwe[CoopBR::domainP::n + 1];
    auto* state = scratch;
    auto* partial = state + (CoopTarget::k + 1) * CoopN;
    auto* powers = reinterpret_cast<CoopBR::domainP::T*>(
        partial + CoopRows * (CoopTarget::k + 1) * CoopN);
    // Mutable cross-CTA state must not use the read-only cache (__ldg).
    volatile CoopWord* state_read = state;
    volatile CoopWord* partial_rw = partial;
    volatile CoopBR::domainP::T* power_read = powers;
    if (row == 0) {
        if constexpr (Public) {
            for (int i = tid; i <= CoopBR::domainP::n; i += CoopThreads)
                lwe[i] = (i == CoopBR::domainP::n ? CoopBR::domainP::μ : 0) -
                         in0[i] - in1[i];
        } else {
            IdentityKeySwitchPreAddPrepared16<CoopKS, -1, -1, CoopKS::domainP::μ>(
                lwe, in0, in1, ksk, reinterpret_cast<uint16_t*>(dynamic_shared));
        }
        __syncthreads();
        const auto correction = BlockBinaryModSwitchCorrection<CoopBR>(lwe);
        constexpr CoopBR::domainP::T roundoffset = CoopBR::domainP::T{1} <<
            (std::numeric_limits<CoopBR::domainP::T>::digits - 2 - CoopTarget::nbit);
        const CoopBR::domainP::T corrected =
            lwe[CoopBR::domainP::n] - correction / 2 + roundoffset;
        const uint32_t bar = 2 * CoopN - modSwitchFromTorus<CoopBR>(corrected);
        RotatedTestVector<CoopTarget>(state, bar, CoopTarget::μ);
        for (int i = tid; i < CoopBR::domainP::n; i += CoopThreads)
            powers[i] = modSwitchFromTorus<CoopBR>(lwe[i] + roundoffset);
    }
    grid.sync();
    constexpr CoopWord offset = offsetgen<CoopTarget>() +
        (CoopWord{1} << (64 - CoopTarget::l * CoopTarget::Bgbit - 1));
    for (uint32_t block = 0;
         block < CoopBR::domainP::n / CoopBR::domainP::ell; ++block) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && !defined(CUFHE_USE_HIP)
        const uint32_t a0 = CoopLoadU16CG(powers + 2 * block);
        const uint32_t a1 = CoopLoadU16CG(powers + 2 * block + 1);
        uint64_t u0, v0;
        SmallForwardNTT64FusedDecompToRegs<CoopTarget, true, 2, true>(
            work, state, row, offset, ntt.forward_root_, tid, u0, v0);
        const bool odd0 = (a0 & 1) != 0;
        const bool odd1 = (a1 & 1) != 0;
        const uint64_t x0_u = LoadPairedMonomial64(block_xai_fft_lvl02 + a0 * CoopN + 2 * tid);
        const uint64_t x1_u = LoadPairedMonomial64(block_xai_fft_lvl02 + a1 * CoopN + 2 * tid);
        const uint64_t x0_v = odd0 ? (small_ntt::P - 2ULL - x0_u) : x0_u;
        const uint64_t x1_v = odd1 ? (small_ntt::P - 2ULL - x1_u) : x1_u;
        const uint64_t d0_u = small_mod64_mult<2>(u0, x0_u);
        const uint64_t d1_u = small_mod64_mult<2>(u0, x1_u);
        const uint64_t d0_v = small_mod64_mult<2>(v0, x0_v);
        const uint64_t d1_v = small_mod64_mult<2>(v0, x1_v);
        uint64_t self_u = 0, self_v = 0;
        const size_t row_base = block * 2 * CoopKeyWords +
            (row * (CoopTarget::k + 1)) * CoopN + 2 * tid;
#pragma unroll
        for (int outpoly = 0; outpoly <= CoopTarget::k; ++outpoly) {
            const size_t index = row_base + outpoly * CoopN;
            const ulonglong2 k0 = __ldg(reinterpret_cast<const ulonglong2*>(bk + index));
            const ulonglong2 k1 = __ldg(reinterpret_cast<const ulonglong2*>(bk + index + CoopKeyWords));
            const uint64_t res_u = small_mod64_madd2<2>(d0_u, k0.x, d1_u, k1.x, 0);
            const uint64_t res_v = small_mod64_madd2<2>(d0_v, k0.y, d1_v, k1.y, 0);
            if (outpoly == row) {
                self_u = res_u;
                self_v = res_v;
            } else {
                CoopStoreU64x2CG(
                    partial + (row * (CoopTarget::k + 1) + outpoly) * CoopN + 2 * tid,
                    make_ulonglong2(res_u, res_v));
            }
        }
        grid.sync();
        if (row <= CoopTarget::k) {
            uint64_t sum_u = self_u, sum_v = self_v;
#pragma unroll
            for (int source = 0; source < CoopRows; ++source) {
                if (source == row) continue;
                const ulonglong2 p = CoopLoadU64x2CG(
                    partial + (source * (CoopTarget::k + 1) + row) * CoopN + 2 * tid);
                sum_u = small_mod64_add<2>(sum_u, p.x);
                sum_v = small_mod64_add<2>(sum_v, p.y);
            }
            SmallInverseNTT64FromRegs<CoopTarget::nbit, 2, true, true>(
                work, sum_u, sum_v, ntt.inverse_root_, ntt.n_inverse_, tid,
                state + row * CoopN);
        }
        grid.sync();
#else
        const uint32_t a0 = power_read[2 * block], a1 = power_read[2 * block + 1];
        const int component = row / CoopTarget::l, digit = row % CoopTarget::l;
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            const int i = tid + e * CoopThreads;
            const CoopWord value = state_read[component * CoopN + i] + offset;
            const int32_t decomp = int32_t((value >>
                (64 - (digit + 1) * CoopTarget::Bgbit)) & (CoopTarget::Bg - 1)) -
                CoopTarget::Bg / 2;
            work[i] = signed_int_to_ntt_mod<CoopN, 64>(decomp);
        }
        __syncthreads();
        SmallForwardNTT<CoopTarget::nbit, 64, false, 2>(work, ntt.forward_root_, tid);
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            const int i = tid + e * CoopThreads;
            const auto x0 = __ldg(block_xai_fft_lvl02 + a0 * CoopN + i);
            const auto x1 = __ldg(block_xai_fft_lvl02 + a1 * CoopN + i);
            const auto d0 = small_mod64_mult<2>(work[i], x0);
            const auto d1 = small_mod64_mult<2>(work[i], x1);
#pragma unroll
            for (int outpoly = 0; outpoly <= CoopTarget::k; ++outpoly) {
                const size_t local = (row * (CoopTarget::k + 1) + outpoly) * CoopN + i;
                const size_t index = block * 2 * CoopKeyWords + local;
                partial_rw[local] = small_mod64_madd2<2>(
                    d0, __ldg(bk + index), d1, __ldg(bk + index + CoopKeyWords), 0);
            }
        }
        grid.sync();
        if (row <= CoopTarget::k) {
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const int i = tid + e * CoopThreads;
                uint64_t sum = 0;
#pragma unroll
                for (int source = 0; source < CoopRows; ++source)
                    sum = small_mod64_add<2>(sum,
                        partial_rw[(source * (CoopTarget::k + 1) + row) * CoopN + i]);
                work[i] = sum;
            }
            __syncthreads();
            SmallInverseNTT<CoopTarget::nbit, 64, 2>(
                work, ntt.inverse_root_, ntt.n_inverse_, tid);
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const int i = tid + e * CoopThreads;
                state[row * CoopN + i] = state_read[row * CoopN + i] +
                    ntt_mod_to_torus64<CoopN, 64, true>(work[i]);
            }
        }
        grid.sync();
#endif
    }
    if (row == 0) {
        if constexpr (Public) {
            // Mutable cross-CTA state must bypass the read-only cache.
            // Retire the local copy before reusing it for prepared key rows.
            for (int i = tid; i < (CoopTarget::k + 1) * CoopN; i += CoopThreads)
                work[i] = state_read[i];
            __syncthreads();
            KeySwitchPrepared16<CoopKS, CoopThreads, true>(
                out, reinterpret_cast<CoopWord*>(work), ksk,
                reinterpret_cast<uint16_t*>(work));
        } else {
            __SampleExtractIndex__<CoopTarget, 0>(out, state);
        }
    }
}

// Three row groups reduce cross-block partial storage for medium batches.
constexpr int CoopThreeGroups = 3;
constexpr size_t CoopThreeScratchBytes =
    (CoopThreeGroups + 1) * (CoopTarget::k + 1) * CoopN * sizeof(CoopWord) +
    CoopBR::domainP::n * sizeof(CoopBR::domainP::T);
constexpr size_t CoopThreeScratchWords =
    ((CoopThreeScratchBytes + 15) & ~size_t{15}) / sizeof(CoopWord);

template <bool Public, bool Dense = false>
__global__ __launch_bounds__(CoopThreads, Dense ? 2 : 1)
void CooperativeNandBatchThreeKernel(
    CoopIO<Public>* out, size_t out_stride,
    const CoopIO<Public>* in0, size_t in0_stride,
    const CoopIO<Public>* in1, size_t in1_stride,
    const uint64_t* bk, const CoopKS::targetP::T* ksk,
    CuNTTHandler<CoopN, 64> ntt, CoopWord* scratch)
{
    auto grid = cg::this_grid();
    const int tid = threadIdx.x;
    const int row = blockIdx.x % CoopThreeGroups, sample = blockIdx.x / CoopThreeGroups;
    out += sample * out_stride;
    in0 += sample * in0_stride;
    in1 += sample * in1_stride;
    scratch += sample * CoopThreeScratchWords;
    extern __shared__ __align__(16) unsigned char dynamic_shared[];
    auto* work = reinterpret_cast<uint64_t*>(dynamic_shared);
    __shared__ CoopBR::domainP::T lwe[CoopBR::domainP::n + 1];
    auto* state = scratch;
    auto* partial = state + (CoopTarget::k + 1) * CoopN;
    auto* powers = reinterpret_cast<CoopBR::domainP::T*>(
        partial + CoopThreeGroups * (CoopTarget::k + 1) * CoopN);
    // Mutable cross-CTA state must not use the read-only cache (__ldg).
    volatile CoopWord* state_read = state;
    volatile CoopWord* partial_rw = partial;
    volatile CoopBR::domainP::T* power_read = powers;
    if (row == 0) {
        if constexpr (Public) {
            for (int i = tid; i <= CoopBR::domainP::n; i += CoopThreads)
                lwe[i] = (i == CoopBR::domainP::n ? CoopBR::domainP::μ : 0) -
                         in0[i] - in1[i];
        } else {
            IdentityKeySwitchPreAddPrepared16<CoopKS, -1, -1, CoopKS::domainP::μ>(
                lwe, in0, in1, ksk, reinterpret_cast<uint16_t*>(dynamic_shared));
        }
        __syncthreads();
        const auto correction = BlockBinaryModSwitchCorrection<CoopBR>(lwe);
        constexpr CoopBR::domainP::T roundoffset = CoopBR::domainP::T{1} <<
            (std::numeric_limits<CoopBR::domainP::T>::digits - 2 - CoopTarget::nbit);
        const CoopBR::domainP::T corrected =
            lwe[CoopBR::domainP::n] - correction / 2 + roundoffset;
        const uint32_t bar = 2 * CoopN - modSwitchFromTorus<CoopBR>(corrected);
        RotatedTestVector<CoopTarget>(state, bar, CoopTarget::μ);
        for (int i = tid; i < CoopBR::domainP::n; i += CoopThreads)
            powers[i] = modSwitchFromTorus<CoopBR>(lwe[i] + roundoffset);
    }
    grid.sync();
    constexpr CoopWord offset = offsetgen<CoopTarget>() +
        (CoopWord{1} << (64 - CoopTarget::l * CoopTarget::Bgbit - 1));
    for (uint32_t block = 0;
         block < CoopBR::domainP::n / CoopBR::domainP::ell; ++block) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && !defined(CUFHE_USE_HIP)
        const uint32_t a0 = CoopLoadU16CG(powers + 2 * block);
        const uint32_t a1 = CoopLoadU16CG(powers + 2 * block + 1);
        const bool odd0 = (a0 & 1) != 0;
        const bool odd1 = (a1 & 1) != 0;
        const uint64_t x0_u = LoadPairedMonomial64(block_xai_fft_lvl02 + a0 * CoopN + 2 * tid);
        const uint64_t x1_u = LoadPairedMonomial64(block_xai_fft_lvl02 + a1 * CoopN + 2 * tid);
        auto* const work0 = work;
        auto* const work1 = work + CoopN;
        auto* const accum_pair = reinterpret_cast<ulonglong2*>(work + 2 * CoopN);
        const uint32_t first_row = row * 3;
        {
            uint64_t u0, v0, u1, v1;
            SmallForwardNTTPair64FusedDecompToRegs<CoopTarget, true, 2, true, true>(
                work0, work1, state, first_row, offset, ntt.forward_root_, tid,
                u0, v0, u1, v1);
            const uint64_t x0_v = odd0 ? (small_ntt::P - 2ULL - x0_u) : x0_u;
            const uint64_t x1_v = odd1 ? (small_ntt::P - 2ULL - x1_u) : x1_u;
            const uint64_t d0_u = small_mod64_mult<2>(u0, x0_u);
            const uint64_t d1_u = small_mod64_mult<2>(u0, x1_u);
            const uint64_t d2_u = small_mod64_mult<2>(u1, x0_u);
            const uint64_t d3_u = small_mod64_mult<2>(u1, x1_u);
            const uint64_t d0_v = small_mod64_mult<2>(v0, x0_v);
            const uint64_t d1_v = small_mod64_mult<2>(v0, x1_v);
            const uint64_t d2_v = small_mod64_mult<2>(v1, x0_v);
            const uint64_t d3_v = small_mod64_mult<2>(v1, x1_v);
            const size_t pair_base = block * 2 * CoopKeyWords +
                (first_row * (CoopTarget::k + 1)) * CoopN + 2 * tid;
#pragma unroll 1
            for (int outpoly = 0; outpoly <= CoopTarget::k; ++outpoly) {
                const size_t index = pair_base + outpoly * CoopN;
                const ulonglong2 k0 = __ldg(reinterpret_cast<const ulonglong2*>(bk + index));
                const ulonglong2 k1 = __ldg(reinterpret_cast<const ulonglong2*>(bk + index + CoopKeyWords));
                const ulonglong2 k2 = __ldg(reinterpret_cast<const ulonglong2*>(bk + index + (CoopTarget::k + 1) * CoopN));
                const ulonglong2 k3 = __ldg(reinterpret_cast<const ulonglong2*>(bk + index + CoopKeyWords + (CoopTarget::k + 1) * CoopN));
                const uint64_t res_u = small_mod64_madd4<2>(
                    d0_u, k0.x, d1_u, k1.x, d2_u, k2.x, d3_u, k3.x, 0);
                const uint64_t res_v = small_mod64_madd4<2>(
                    d0_v, k0.y, d1_v, k1.y, d2_v, k2.y, d3_v, k3.y, 0);
                accum_pair[outpoly * CoopThreads + tid] = make_ulonglong2(res_u, res_v);
            }
        }
        __syncthreads();
        uint64_t self_u = 0, self_v = 0;
        {
            const uint32_t last_row = first_row + 2;
            uint64_t u0, v0;
            SmallForwardNTT64FusedDecompToRegs<CoopTarget, true, 2, true>(
                work0, state, last_row, offset, ntt.forward_root_, tid, u0, v0);
            const uint64_t x0_v = odd0 ? (small_ntt::P - 2ULL - x0_u) : x0_u;
            const uint64_t x1_v = odd1 ? (small_ntt::P - 2ULL - x1_u) : x1_u;
            const uint64_t d0_u = small_mod64_mult<2>(u0, x0_u);
            const uint64_t d1_u = small_mod64_mult<2>(u0, x1_u);
            const uint64_t d0_v = small_mod64_mult<2>(v0, x0_v);
            const uint64_t d1_v = small_mod64_mult<2>(v0, x1_v);
            const size_t row_base = block * 2 * CoopKeyWords +
                (last_row * (CoopTarget::k + 1)) * CoopN + 2 * tid;
#pragma unroll 1
            for (int outpoly = 0; outpoly <= CoopTarget::k; ++outpoly) {
                const size_t index = row_base + outpoly * CoopN;
                const ulonglong2 k0 = __ldg(reinterpret_cast<const ulonglong2*>(bk + index));
                const ulonglong2 k1 = __ldg(reinterpret_cast<const ulonglong2*>(bk + index + CoopKeyWords));
                const ulonglong2 prev = accum_pair[outpoly * CoopThreads + tid];
                const uint64_t res_u = small_mod64_madd2<2>(d0_u, k0.x, d1_u, k1.x, prev.x);
                const uint64_t res_v = small_mod64_madd2<2>(d0_v, k0.y, d1_v, k1.y, prev.y);
                if (outpoly == row) {
                    self_u = res_u;
                    self_v = res_v;
                } else {
                    CoopStoreU64x2CG(
                        partial + (row * (CoopTarget::k + 1) + outpoly) * CoopN + 2 * tid,
                        make_ulonglong2(res_u, res_v));
                }
            }
        }
        grid.sync();
        {
            uint64_t sum_u = self_u, sum_v = self_v;
#pragma unroll
            for (int source = 0; source < CoopThreeGroups; ++source) {
                if (source == row) continue;
                const ulonglong2 p = CoopLoadU64x2CG(
                    partial + (source * (CoopTarget::k + 1) + row) * CoopN + 2 * tid);
                sum_u = small_mod64_add<2>(sum_u, p.x);
                sum_v = small_mod64_add<2>(sum_v, p.y);
            }
            SmallInverseNTT64FromRegs<CoopTarget::nbit, 2, true, true>(
                work0, sum_u, sum_v, ntt.inverse_root_, ntt.n_inverse_, tid,
                state + row * CoopN);
        }
        grid.sync();
#else
        const uint32_t a0 = power_read[2 * block], a1 = power_read[2 * block + 1];
        auto* sums = work + 2 * CoopN;
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            const int i = tid + e * CoopThreads;
#pragma unroll
            for (int outpoly = 0; outpoly <= CoopTarget::k; ++outpoly)
                sums[outpoly * CoopN + i] = 0;
        }
#pragma unroll
        for (int step = 0; step < 2; ++step) {
            const int first = row * CoopRows / CoopThreeGroups + 2 * step;
            const int limit = (row + 1) * CoopRows / CoopThreeGroups;
            if (first < limit) {
                const bool paired = first + 1 < limit;
#pragma unroll
                for (int which = 0; which < 2; ++which) {
                    if (which == 0 || paired) {
                        const int source_row = first + which;
                        const int component = source_row / CoopTarget::l;
                        const int digit = source_row % CoopTarget::l;
#pragma unroll
                        for (int e = 0; e < 2; ++e) {
                            const int i = tid + e * CoopThreads;
                            const CoopWord value = state_read[component * CoopN + i] + offset;
                            const int32_t decomp = int32_t((value >>
                                (64 - (digit + 1) * CoopTarget::Bgbit)) & (CoopTarget::Bg - 1)) -
                                CoopTarget::Bg / 2;
                            work[which * CoopN + i] = signed_int_to_ntt_mod<CoopN, 64>(decomp);
                        }
                    }
                }
                __syncthreads();
                if (paired)
                    SmallForwardNTTPair64<CoopTarget::nbit, false, 2, false>(
                        work, work + CoopN, ntt.forward_root_, tid);
                else
                    SmallForwardNTT<CoopTarget::nbit, 64, false, 2>(work, ntt.forward_root_, tid);
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const int i = tid + e * CoopThreads;
                    const auto x0 = __ldg(block_xai_fft_lvl02 + a0 * CoopN + i);
                    const auto x1 = __ldg(block_xai_fft_lvl02 + a1 * CoopN + i);
                    const auto d0 = small_mod64_mult<2>(work[i], x0);
                    const auto d1 = small_mod64_mult<2>(work[i], x1);
                    if (paired) {
                        const auto d2 = small_mod64_mult<2>(work[CoopN + i], x0);
                        const auto d3 = small_mod64_mult<2>(work[CoopN + i], x1);
#pragma unroll
                        for (int outpoly = 0; outpoly <= CoopTarget::k; ++outpoly) {
                            const size_t index = block * 2 * CoopKeyWords +
                                (first * (CoopTarget::k + 1) + outpoly) * CoopN + i;
                            sums[outpoly * CoopN + i] = small_mod64_madd4<2>(
                                d0, __ldg(bk + index), d1, __ldg(bk + index + CoopKeyWords),
                                d2, __ldg(bk + index + (CoopTarget::k + 1) * CoopN),
                                d3, __ldg(bk + index + CoopKeyWords + (CoopTarget::k + 1) * CoopN),
                                sums[outpoly * CoopN + i]);
                        }
                    } else {
#pragma unroll
                        for (int outpoly = 0; outpoly <= CoopTarget::k; ++outpoly) {
                            const size_t index = block * 2 * CoopKeyWords +
                                (first * (CoopTarget::k + 1) + outpoly) * CoopN + i;
                            sums[outpoly * CoopN + i] = small_mod64_madd2<2>(
                                d0, __ldg(bk + index), d1, __ldg(bk + index + CoopKeyWords),
                                sums[outpoly * CoopN + i]);
                        }
                    }
                }
                __syncthreads();
            }
        }
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            const int i = tid + e * CoopThreads;
#pragma unroll
            for (int outpoly = 0; outpoly <= CoopTarget::k; ++outpoly)
                partial_rw[(row * (CoopTarget::k + 1) + outpoly) * CoopN + i] =
                    sums[outpoly * CoopN + i];
        }
        grid.sync();
        if (row <= CoopTarget::k) {
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const int i = tid + e * CoopThreads;
                uint64_t sum = 0;
#pragma unroll
                for (int source = 0; source < CoopThreeGroups; ++source)
                    sum = small_mod64_add<2>(sum,
                        partial_rw[(source * (CoopTarget::k + 1) + row) * CoopN + i]);
                work[i] = sum;
            }
            __syncthreads();
            SmallInverseNTT<CoopTarget::nbit, 64, 2>(
                work, ntt.inverse_root_, ntt.n_inverse_, tid);
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const int i = tid + e * CoopThreads;
                state[row * CoopN + i] = state_read[row * CoopN + i] +
                    ntt_mod_to_torus64<CoopN, 64, true>(work[i]);
            }
        }
        grid.sync();
#endif
    }
    if (row == 0) {
        if constexpr (Public) {
            // Mutable cross-CTA state must bypass the read-only cache.
            // Retire the local copy before reusing it for prepared key rows.
            for (int i = tid; i < (CoopTarget::k + 1) * CoopN; i += CoopThreads)
                work[i] = state_read[i];
            __syncthreads();
            KeySwitchPrepared16<CoopKS, CoopThreads, true>(
                out, reinterpret_cast<CoopWord*>(work), ksk,
                reinterpret_cast<uint16_t*>(work));
        } else {
            __SampleExtractIndex__<CoopTarget, 0>(out, state);
        }
    }
}

// Two blocks cover batches beyond the three-block resident limit. Rows 0..3
// use two forward pairs and own inverse polynomials 0/1; rows 4..8 use two
// forward pairs plus one scalar transform and own inverse polynomial 2.
constexpr int CoopTwoGroups = 2;
constexpr size_t CoopTwoScratchBytes =
    (CoopTwoGroups + 1) * (CoopTarget::k + 1) * CoopN * sizeof(CoopWord) +
    CoopBR::domainP::n * sizeof(CoopBR::domainP::T);
constexpr size_t CoopTwoScratchWords =
    ((CoopTwoScratchBytes + 15) & ~size_t{15}) / sizeof(CoopWord);

template <bool Public, bool Dense = false>
__global__ __launch_bounds__(CoopThreads, Dense ? 2 : 1)
void CooperativeNandBatchTwoKernel(
    CoopIO<Public>* out, size_t out_stride,
    const CoopIO<Public>* in0, size_t in0_stride,
    const CoopIO<Public>* in1, size_t in1_stride,
    const uint64_t* bk, const CoopKS::targetP::T* ksk,
    CuNTTHandler<CoopN, 64> ntt, CoopWord* scratch)
{
    auto grid = cg::this_grid();
    const int tid = threadIdx.x;
    const int row = blockIdx.x % CoopTwoGroups, sample = blockIdx.x / CoopTwoGroups;
    out += sample * out_stride;
    in0 += sample * in0_stride;
    in1 += sample * in1_stride;
    scratch += sample * CoopTwoScratchWords;
    extern __shared__ __align__(16) unsigned char dynamic_shared[];
    auto* work = reinterpret_cast<uint64_t*>(dynamic_shared);
    __shared__ CoopBR::domainP::T lwe[CoopBR::domainP::n + 1];
    auto* state = scratch;
    auto* partial = state + (CoopTarget::k + 1) * CoopN;
    auto* powers = reinterpret_cast<CoopBR::domainP::T*>(
        partial + CoopTwoGroups * (CoopTarget::k + 1) * CoopN);
    // Mutable cross-CTA state must not use the read-only cache (__ldg).
    volatile CoopWord* state_read = state;
    volatile CoopWord* partial_rw = partial;
    volatile CoopBR::domainP::T* power_read = powers;
    if (row == 0) {
        if constexpr (Public) {
            for (int i = tid; i <= CoopBR::domainP::n; i += CoopThreads)
                lwe[i] = (i == CoopBR::domainP::n ? CoopBR::domainP::μ : 0) -
                         in0[i] - in1[i];
        } else {
            IdentityKeySwitchPreAddPrepared16<CoopKS, -1, -1, CoopKS::domainP::μ>(
                lwe, in0, in1, ksk, reinterpret_cast<uint16_t*>(dynamic_shared));
        }
        __syncthreads();
        const auto correction = BlockBinaryModSwitchCorrection<CoopBR>(lwe);
        constexpr CoopBR::domainP::T roundoffset = CoopBR::domainP::T{1} <<
            (std::numeric_limits<CoopBR::domainP::T>::digits - 2 - CoopTarget::nbit);
        const CoopBR::domainP::T corrected =
            lwe[CoopBR::domainP::n] - correction / 2 + roundoffset;
        const uint32_t bar = 2 * CoopN - modSwitchFromTorus<CoopBR>(corrected);
        RotatedTestVector<CoopTarget>(state, bar, CoopTarget::μ);
        for (int i = tid; i < CoopBR::domainP::n; i += CoopThreads)
            powers[i] = modSwitchFromTorus<CoopBR>(lwe[i] + roundoffset);
    }
    grid.sync();
    constexpr CoopWord offset = offsetgen<CoopTarget>() +
        (CoopWord{1} << (64 - CoopTarget::l * CoopTarget::Bgbit - 1));
    for (uint32_t block = 0;
         block < CoopBR::domainP::n / CoopBR::domainP::ell; ++block) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && !defined(CUFHE_USE_HIP)
        const uint32_t a0 = CoopLoadU16CG(powers + 2 * block);
        const uint32_t a1 = CoopLoadU16CG(powers + 2 * block + 1);
        const bool odd0 = (a0 & 1) != 0;
        const bool odd1 = (a1 & 1) != 0;
        const uint64_t x0_u = LoadPairedMonomial64(block_xai_fft_lvl02 + a0 * CoopN + 2 * tid);
        const uint64_t x1_u = LoadPairedMonomial64(block_xai_fft_lvl02 + a1 * CoopN + 2 * tid);
        auto* const work0 = work;
        auto* const work1 = work + CoopN;
        auto* const accum_pair = reinterpret_cast<ulonglong2*>(work + 2 * CoopN);
        const uint32_t base_row = (row == 0) ? 0u : 4u;
#pragma unroll 1
        for (int p = 0; p < 2; ++p) {
            if (p > 0) __syncthreads();
            const uint32_t first_row = base_row + 2u * p;
            uint64_t u0, v0, u1, v1;
            SmallForwardNTTPair64FusedDecompToRegs<CoopTarget, true, 2, true, true>(
                work0, work1, state, first_row, offset, ntt.forward_root_, tid,
                u0, v0, u1, v1);
            const uint64_t x0_v = odd0 ? (small_ntt::P - 2ULL - x0_u) : x0_u;
            const uint64_t x1_v = odd1 ? (small_ntt::P - 2ULL - x1_u) : x1_u;
            const uint64_t d0_u = small_mod64_mult<2>(u0, x0_u);
            const uint64_t d1_u = small_mod64_mult<2>(u0, x1_u);
            const uint64_t d2_u = small_mod64_mult<2>(u1, x0_u);
            const uint64_t d3_u = small_mod64_mult<2>(u1, x1_u);
            const uint64_t d0_v = small_mod64_mult<2>(v0, x0_v);
            const uint64_t d1_v = small_mod64_mult<2>(v0, x1_v);
            const uint64_t d2_v = small_mod64_mult<2>(v1, x0_v);
            const uint64_t d3_v = small_mod64_mult<2>(v1, x1_v);
            const size_t pair_base = block * 2 * CoopKeyWords +
                (first_row * (CoopTarget::k + 1)) * CoopN + 2 * tid;
#pragma unroll 1
            for (int outpoly = 0; outpoly <= CoopTarget::k; ++outpoly) {
                const size_t index = pair_base + outpoly * CoopN;
                const ulonglong2 k0 = __ldg(reinterpret_cast<const ulonglong2*>(bk + index));
                const ulonglong2 k1 = __ldg(reinterpret_cast<const ulonglong2*>(bk + index + CoopKeyWords));
                const ulonglong2 k2 = __ldg(reinterpret_cast<const ulonglong2*>(bk + index + (CoopTarget::k + 1) * CoopN));
                const ulonglong2 k3 = __ldg(reinterpret_cast<const ulonglong2*>(bk + index + CoopKeyWords + (CoopTarget::k + 1) * CoopN));
                const ulonglong2 prev = (p == 0)
                    ? make_ulonglong2(0ULL, 0ULL)
                    : accum_pair[outpoly * CoopThreads + tid];
                const uint64_t res_u = small_mod64_madd4<2>(
                    d0_u, k0.x, d1_u, k1.x, d2_u, k2.x, d3_u, k3.x, prev.x);
                const uint64_t res_v = small_mod64_madd4<2>(
                    d0_v, k0.y, d1_v, k1.y, d2_v, k2.y, d3_v, k3.y, prev.y);
                if (row == 0 && p == 1 && outpoly == 2) {
                    CoopStoreU64x2CG(
                        partial + (0 * (CoopTarget::k + 1) + 2) * CoopN + 2 * tid,
                        make_ulonglong2(res_u, res_v));
                } else {
                    accum_pair[outpoly * CoopThreads + tid] = make_ulonglong2(res_u, res_v);
                }
            }
        }
        uint64_t self2_u = 0, self2_v = 0;
        if (row == 1) {
            __syncthreads();
            uint64_t u0, v0;
            SmallForwardNTT64FusedDecompToRegs<CoopTarget, true, 2, true>(
                work0, state, 8u, offset, ntt.forward_root_, tid, u0, v0);
            const uint64_t x0_v = odd0 ? (small_ntt::P - 2ULL - x0_u) : x0_u;
            const uint64_t x1_v = odd1 ? (small_ntt::P - 2ULL - x1_u) : x1_u;
            const uint64_t d0_u = small_mod64_mult<2>(u0, x0_u);
            const uint64_t d1_u = small_mod64_mult<2>(u0, x1_u);
            const uint64_t d0_v = small_mod64_mult<2>(v0, x0_v);
            const uint64_t d1_v = small_mod64_mult<2>(v0, x1_v);
            const size_t row_base = block * 2 * CoopKeyWords +
                (8u * (CoopTarget::k + 1)) * CoopN + 2 * tid;
#pragma unroll 1
            for (int outpoly = 0; outpoly <= CoopTarget::k; ++outpoly) {
                const size_t index = row_base + outpoly * CoopN;
                const ulonglong2 k0 = __ldg(reinterpret_cast<const ulonglong2*>(bk + index));
                const ulonglong2 k1 = __ldg(reinterpret_cast<const ulonglong2*>(bk + index + CoopKeyWords));
                const ulonglong2 prev = accum_pair[outpoly * CoopThreads + tid];
                const uint64_t res_u = small_mod64_madd2<2>(d0_u, k0.x, d1_u, k1.x, prev.x);
                const uint64_t res_v = small_mod64_madd2<2>(d0_v, k0.y, d1_v, k1.y, prev.y);
                if (outpoly == 2) {
                    self2_u = res_u;
                    self2_v = res_v;
                } else {
                    CoopStoreU64x2CG(
                        partial + (1 * (CoopTarget::k + 1) + outpoly) * CoopN + 2 * tid,
                        make_ulonglong2(res_u, res_v));
                }
            }
        }
        grid.sync();
        if (row == 0) {
            const ulonglong2 s0 = accum_pair[tid];
            const ulonglong2 s1 = accum_pair[CoopThreads + tid];
            const ulonglong2 p0 = CoopLoadU64x2CG(
                partial + (1 * (CoopTarget::k + 1) + 0) * CoopN + 2 * tid);
            const ulonglong2 p1 = CoopLoadU64x2CG(
                partial + (1 * (CoopTarget::k + 1) + 1) * CoopN + 2 * tid);
            const uint64_t sum0_u = small_mod64_add<2>(s0.x, p0.x);
            const uint64_t sum0_v = small_mod64_add<2>(s0.y, p0.y);
            const uint64_t sum1_u = small_mod64_add<2>(s1.x, p1.x);
            const uint64_t sum1_v = small_mod64_add<2>(s1.y, p1.y);
            SmallInverseNTTPair64FromRegs<CoopTarget::nbit, 2, true, true, true>(
                work0, work1, sum0_u, sum0_v, sum1_u, sum1_v,
                ntt.inverse_root_, ntt.n_inverse_, tid, state);
        } else {
            const ulonglong2 p2 = CoopLoadU64x2CG(
                partial + (0 * (CoopTarget::k + 1) + 2) * CoopN + 2 * tid);
            const uint64_t sum2_u = small_mod64_add<2>(self2_u, p2.x);
            const uint64_t sum2_v = small_mod64_add<2>(self2_v, p2.y);
            SmallInverseNTT64FromRegs<CoopTarget::nbit, 2, true, true>(
                work0, sum2_u, sum2_v, ntt.inverse_root_, ntt.n_inverse_, tid,
                state + 2 * CoopN);
        }
        grid.sync();
#else
        const uint32_t a0 = power_read[2 * block], a1 = power_read[2 * block + 1];
        auto* sums = work + 2 * CoopN;
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            const int i = tid + e * CoopThreads;
#pragma unroll
            for (int outpoly = 0; outpoly <= CoopTarget::k; ++outpoly)
                sums[outpoly * CoopN + i] = 0;
        }
#pragma unroll
        for (int step = 0; step < 3; ++step) {
            const int first = row * CoopRows / CoopTwoGroups + 2 * step;
            const int limit = (row + 1) * CoopRows / CoopTwoGroups;
            if (first < limit) {
                const bool paired = first + 1 < limit;
#pragma unroll
                for (int which = 0; which < 2; ++which) {
                    if (which == 0 || paired) {
                        const int source_row = first + which;
                        const int component = source_row / CoopTarget::l;
                        const int digit = source_row % CoopTarget::l;
#pragma unroll
                        for (int e = 0; e < 2; ++e) {
                            const int i = tid + e * CoopThreads;
                            const CoopWord value = state_read[component * CoopN + i] + offset;
                            const int32_t decomp = int32_t((value >>
                                (64 - (digit + 1) * CoopTarget::Bgbit)) & (CoopTarget::Bg - 1)) -
                                CoopTarget::Bg / 2;
                            work[which * CoopN + i] = signed_int_to_ntt_mod<CoopN, 64>(decomp);
                        }
                    }
                }
                __syncthreads();
                if (paired)
                    SmallForwardNTTPair64<CoopTarget::nbit, false, 2, false>(
                        work, work + CoopN, ntt.forward_root_, tid);
                else
                    SmallForwardNTT<CoopTarget::nbit, 64, false, 2>(work, ntt.forward_root_, tid);
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const int i = tid + e * CoopThreads;
                    const auto x0 = __ldg(block_xai_fft_lvl02 + a0 * CoopN + i);
                    const auto x1 = __ldg(block_xai_fft_lvl02 + a1 * CoopN + i);
                    const auto d0 = small_mod64_mult<2>(work[i], x0);
                    const auto d1 = small_mod64_mult<2>(work[i], x1);
                    if (paired) {
                        const auto d2 = small_mod64_mult<2>(work[CoopN + i], x0);
                        const auto d3 = small_mod64_mult<2>(work[CoopN + i], x1);
#pragma unroll
                        for (int outpoly = 0; outpoly <= CoopTarget::k; ++outpoly) {
                            const size_t index = block * 2 * CoopKeyWords +
                                (first * (CoopTarget::k + 1) + outpoly) * CoopN + i;
                            sums[outpoly * CoopN + i] = small_mod64_madd4<2>(
                                d0, __ldg(bk + index), d1, __ldg(bk + index + CoopKeyWords),
                                d2, __ldg(bk + index + (CoopTarget::k + 1) * CoopN),
                                d3, __ldg(bk + index + CoopKeyWords + (CoopTarget::k + 1) * CoopN),
                                sums[outpoly * CoopN + i]);
                        }
                    } else {
#pragma unroll
                        for (int outpoly = 0; outpoly <= CoopTarget::k; ++outpoly) {
                            const size_t index = block * 2 * CoopKeyWords +
                                (first * (CoopTarget::k + 1) + outpoly) * CoopN + i;
                            sums[outpoly * CoopN + i] = small_mod64_madd2<2>(
                                d0, __ldg(bk + index), d1, __ldg(bk + index + CoopKeyWords),
                                sums[outpoly * CoopN + i]);
                        }
                    }
                }
                __syncthreads();
            }
        }
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            const int i = tid + e * CoopThreads;
#pragma unroll
            for (int outpoly = 0; outpoly <= CoopTarget::k; ++outpoly)
                partial_rw[(row * (CoopTarget::k + 1) + outpoly) * CoopN + i] =
                    sums[outpoly * CoopN + i];
        }
        grid.sync();
        if (row == 0) {
#pragma unroll
            for (int poly = 0; poly < 2; ++poly) {
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const int i = tid + e * CoopThreads;
                    uint64_t sum = 0;
#pragma unroll
                    for (int source = 0; source < CoopTwoGroups; ++source)
                        sum = small_mod64_add<2>(sum,
                            partial_rw[(source * (CoopTarget::k + 1) + poly) * CoopN + i]);
                    work[poly * CoopN + i] = sum;
                }
            }
            __syncthreads();
            SmallInverseNTTPair64<CoopTarget::nbit, 2, false>(
                work, work + CoopN, ntt.inverse_root_, ntt.n_inverse_, tid);
#pragma unroll
            for (int poly = 0; poly < 2; ++poly) {
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const int i = tid + e * CoopThreads;
                    state[poly * CoopN + i] = state_read[poly * CoopN + i] +
                        ntt_mod_to_torus64<CoopN, 64, true>(work[poly * CoopN + i]);
                }
            }
        } else {
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const int i = tid + e * CoopThreads;
                uint64_t sum = 0;
#pragma unroll
                for (int source = 0; source < CoopTwoGroups; ++source)
                    sum = small_mod64_add<2>(sum,
                        partial_rw[(source * (CoopTarget::k + 1) + 2) * CoopN + i]);
                work[i] = sum;
            }
            __syncthreads();
            SmallInverseNTT<CoopTarget::nbit, 64, 2>(
                work, ntt.inverse_root_, ntt.n_inverse_, tid);
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const int i = tid + e * CoopThreads;
                state[2 * CoopN + i] = state_read[2 * CoopN + i] +
                    ntt_mod_to_torus64<CoopN, 64, true>(work[i]);
            }
        }
        grid.sync();
#endif
    }
    if (row == 0) {
        if constexpr (Public) {
            // Mutable cross-CTA state must bypass the read-only cache.
            // Retire the local copy before reusing it for prepared key rows.
            for (int i = tid; i < (CoopTarget::k + 1) * CoopN; i += CoopThreads)
                work[i] = state_read[i];
            __syncthreads();
            KeySwitchPrepared16<CoopKS, CoopThreads, true>(
                out, reinterpret_cast<CoopWord*>(work), ksk,
                reinterpret_cast<uint16_t*>(work));
        } else {
            __SampleExtractIndex__<CoopTarget, 0>(out, state);
        }
    }
}

// Five groups partition the nine existing rows into groups of one or two.
constexpr int CoopFiveGroups = 5;
constexpr size_t CoopFiveScratchBytes =
    (CoopFiveGroups + 1) * (CoopTarget::k + 1) * CoopN * sizeof(CoopWord) +
    CoopBR::domainP::n * sizeof(CoopBR::domainP::T);
constexpr size_t CoopFiveScratchWords =
    ((CoopFiveScratchBytes + 15) & ~size_t{15}) / sizeof(CoopWord);

template <bool Public, bool Dense = false>
__global__ __launch_bounds__(CoopThreads, Dense ? 2 : 1)
void CooperativeNandBatchFiveKernel(
    CoopIO<Public>* out, size_t out_stride,
    const CoopIO<Public>* in0, size_t in0_stride,
    const CoopIO<Public>* in1, size_t in1_stride,
    const uint64_t* bk, const CoopKS::targetP::T* ksk,
    CuNTTHandler<CoopN, 64> ntt, CoopWord* scratch)
{
    auto grid = cg::this_grid();
    const int tid = threadIdx.x;
    const int row = blockIdx.x % CoopFiveGroups, sample = blockIdx.x / CoopFiveGroups;
    out += sample * out_stride;
    in0 += sample * in0_stride;
    in1 += sample * in1_stride;
    scratch += sample * CoopFiveScratchWords;
    extern __shared__ __align__(16) unsigned char dynamic_shared[];
    auto* work = reinterpret_cast<uint64_t*>(dynamic_shared);
    __shared__ CoopBR::domainP::T lwe[CoopBR::domainP::n + 1];
    auto* state = scratch;
    auto* partial = state + (CoopTarget::k + 1) * CoopN;
    auto* powers = reinterpret_cast<CoopBR::domainP::T*>(
        partial + CoopFiveGroups * (CoopTarget::k + 1) * CoopN);
    // Mutable cross-CTA state must not use the read-only cache (__ldg).
    volatile CoopWord* state_read = state;
    volatile CoopWord* partial_rw = partial;
    volatile CoopBR::domainP::T* power_read = powers;
    if (row == 0) {
        if constexpr (Public) {
            for (int i = tid; i <= CoopBR::domainP::n; i += CoopThreads)
                lwe[i] = (i == CoopBR::domainP::n ? CoopBR::domainP::μ : 0) -
                         in0[i] - in1[i];
        } else {
            IdentityKeySwitchPreAddPrepared16<CoopKS, -1, -1, CoopKS::domainP::μ>(
                lwe, in0, in1, ksk, reinterpret_cast<uint16_t*>(dynamic_shared));
        }
        __syncthreads();
        const auto correction = BlockBinaryModSwitchCorrection<CoopBR>(lwe);
        constexpr CoopBR::domainP::T roundoffset = CoopBR::domainP::T{1} <<
            (std::numeric_limits<CoopBR::domainP::T>::digits - 2 - CoopTarget::nbit);
        const CoopBR::domainP::T corrected =
            lwe[CoopBR::domainP::n] - correction / 2 + roundoffset;
        const uint32_t bar = 2 * CoopN - modSwitchFromTorus<CoopBR>(corrected);
        RotatedTestVector<CoopTarget>(state, bar, CoopTarget::μ);
        for (int i = tid; i < CoopBR::domainP::n; i += CoopThreads)
            powers[i] = modSwitchFromTorus<CoopBR>(lwe[i] + roundoffset);
    }
    grid.sync();
    constexpr CoopWord offset = offsetgen<CoopTarget>() +
        (CoopWord{1} << (64 - CoopTarget::l * CoopTarget::Bgbit - 1));
    for (uint32_t block = 0;
         block < CoopBR::domainP::n / CoopBR::domainP::ell; ++block) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && !defined(CUFHE_USE_HIP)
        const uint32_t a0 = CoopLoadU16CG(powers + 2 * block);
        const uint32_t a1 = CoopLoadU16CG(powers + 2 * block + 1);
        const bool odd0 = (a0 & 1) != 0;
        const bool odd1 = (a1 & 1) != 0;
        const uint64_t x0_u = LoadPairedMonomial64(block_xai_fft_lvl02 + a0 * CoopN + 2 * tid);
        const uint64_t x1_u = LoadPairedMonomial64(block_xai_fft_lvl02 + a1 * CoopN + 2 * tid);
        uint64_t self_u = 0, self_v = 0;
        if (row == 0) {
            uint64_t u0, v0;
            SmallForwardNTT64FusedDecompToRegs<CoopTarget, true, 2, true>(
                work, state, 0u, offset, ntt.forward_root_, tid, u0, v0);
            const uint64_t x0_v = odd0 ? (small_ntt::P - 2ULL - x0_u) : x0_u;
            const uint64_t x1_v = odd1 ? (small_ntt::P - 2ULL - x1_u) : x1_u;
            const uint64_t d0_u = small_mod64_mult<2>(u0, x0_u);
            const uint64_t d1_u = small_mod64_mult<2>(u0, x1_u);
            const uint64_t d0_v = small_mod64_mult<2>(v0, x0_v);
            const uint64_t d1_v = small_mod64_mult<2>(v0, x1_v);
            const size_t row_base = block * 2 * CoopKeyWords + 2 * tid;
#pragma unroll 1
            for (int outpoly = 0; outpoly <= CoopTarget::k; ++outpoly) {
                const size_t index = row_base + outpoly * CoopN;
                const ulonglong2 k0 = __ldg(reinterpret_cast<const ulonglong2*>(bk + index));
                const ulonglong2 k1 = __ldg(reinterpret_cast<const ulonglong2*>(bk + index + CoopKeyWords));
                const uint64_t res_u = small_mod64_madd2<2>(d0_u, k0.x, d1_u, k1.x, 0);
                const uint64_t res_v = small_mod64_madd2<2>(d0_v, k0.y, d1_v, k1.y, 0);
                if (outpoly == 0) {
                    self_u = res_u;
                    self_v = res_v;
                } else {
                    CoopStoreU64x2CG(
                        partial + (0 * (CoopTarget::k + 1) + outpoly) * CoopN + 2 * tid,
                        make_ulonglong2(res_u, res_v));
                }
            }
        } else {
            const uint32_t first_row = 2u * row - 1u;
            uint64_t u0, v0, u1, v1;
            SmallForwardNTTPair64FusedDecompToRegs<CoopTarget, true, 2, true, true>(
                work, work + CoopN, state, first_row, offset, ntt.forward_root_, tid,
                u0, v0, u1, v1);
            const uint64_t x0_v = odd0 ? (small_ntt::P - 2ULL - x0_u) : x0_u;
            const uint64_t x1_v = odd1 ? (small_ntt::P - 2ULL - x1_u) : x1_u;
            const uint64_t d0_u = small_mod64_mult<2>(u0, x0_u);
            const uint64_t d1_u = small_mod64_mult<2>(u0, x1_u);
            const uint64_t d2_u = small_mod64_mult<2>(u1, x0_u);
            const uint64_t d3_u = small_mod64_mult<2>(u1, x1_u);
            const uint64_t d0_v = small_mod64_mult<2>(v0, x0_v);
            const uint64_t d1_v = small_mod64_mult<2>(v0, x1_v);
            const uint64_t d2_v = small_mod64_mult<2>(v1, x0_v);
            const uint64_t d3_v = small_mod64_mult<2>(v1, x1_v);
            const size_t pair_base = block * 2 * CoopKeyWords +
                (first_row * (CoopTarget::k + 1)) * CoopN + 2 * tid;
#pragma unroll 1
            for (int outpoly = 0; outpoly <= CoopTarget::k; ++outpoly) {
                const size_t index = pair_base + outpoly * CoopN;
                const ulonglong2 k0 = __ldg(reinterpret_cast<const ulonglong2*>(bk + index));
                const ulonglong2 k1 = __ldg(reinterpret_cast<const ulonglong2*>(bk + index + CoopKeyWords));
                const ulonglong2 k2 = __ldg(reinterpret_cast<const ulonglong2*>(bk + index + (CoopTarget::k + 1) * CoopN));
                const ulonglong2 k3 = __ldg(reinterpret_cast<const ulonglong2*>(bk + index + CoopKeyWords + (CoopTarget::k + 1) * CoopN));
                const uint64_t res_u = small_mod64_madd4<2>(
                    d0_u, k0.x, d1_u, k1.x, d2_u, k2.x, d3_u, k3.x, 0);
                const uint64_t res_v = small_mod64_madd4<2>(
                    d0_v, k0.y, d1_v, k1.y, d2_v, k2.y, d3_v, k3.y, 0);
                if (outpoly == row) {
                    self_u = res_u;
                    self_v = res_v;
                } else {
                    CoopStoreU64x2CG(
                        partial + (row * (CoopTarget::k + 1) + outpoly) * CoopN + 2 * tid,
                        make_ulonglong2(res_u, res_v));
                }
            }
        }
        grid.sync();
        if (row <= CoopTarget::k) {
            uint64_t sum_u = self_u, sum_v = self_v;
#pragma unroll
            for (int source = 0; source < CoopFiveGroups; ++source) {
                if (source == row) continue;
                const ulonglong2 p = CoopLoadU64x2CG(
                    partial + (source * (CoopTarget::k + 1) + row) * CoopN + 2 * tid);
                sum_u = small_mod64_add<2>(sum_u, p.x);
                sum_v = small_mod64_add<2>(sum_v, p.y);
            }
            SmallInverseNTT64FromRegs<CoopTarget::nbit, 2, true, true>(
                work, sum_u, sum_v, ntt.inverse_root_, ntt.n_inverse_, tid,
                state + row * CoopN);
        }
        grid.sync();
#else
        const uint32_t a0 = power_read[2 * block], a1 = power_read[2 * block + 1];
        auto* sums = work + 2 * CoopN;
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            const int i = tid + e * CoopThreads;
#pragma unroll
            for (int outpoly = 0; outpoly <= CoopTarget::k; ++outpoly)
                sums[outpoly * CoopN + i] = 0;
        }
#pragma unroll
        for (int step = 0; step < 1; ++step) {
            const int first = row * CoopRows / CoopFiveGroups + 2 * step;
            const int limit = (row + 1) * CoopRows / CoopFiveGroups;
            if (first < limit) {
                const bool paired = first + 1 < limit;
#pragma unroll
                for (int which = 0; which < 2; ++which) {
                    if (which == 0 || paired) {
                        const int source_row = first + which;
                        const int component = source_row / CoopTarget::l;
                        const int digit = source_row % CoopTarget::l;
#pragma unroll
                        for (int e = 0; e < 2; ++e) {
                            const int i = tid + e * CoopThreads;
                            const CoopWord value = state_read[component * CoopN + i] + offset;
                            const int32_t decomp = int32_t((value >>
                                (64 - (digit + 1) * CoopTarget::Bgbit)) & (CoopTarget::Bg - 1)) -
                                CoopTarget::Bg / 2;
                            work[which * CoopN + i] = signed_int_to_ntt_mod<CoopN, 64>(decomp);
                        }
                    }
                }
                __syncthreads();
                if (paired)
                    SmallForwardNTTPair64<CoopTarget::nbit, false, 2, false>(
                        work, work + CoopN, ntt.forward_root_, tid);
                else
                    SmallForwardNTT<CoopTarget::nbit, 64, false, 2>(work, ntt.forward_root_, tid);
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const int i = tid + e * CoopThreads;
                    const auto x0 = __ldg(block_xai_fft_lvl02 + a0 * CoopN + i);
                    const auto x1 = __ldg(block_xai_fft_lvl02 + a1 * CoopN + i);
                    const auto d0 = small_mod64_mult<2>(work[i], x0);
                    const auto d1 = small_mod64_mult<2>(work[i], x1);
                    if (paired) {
                        const auto d2 = small_mod64_mult<2>(work[CoopN + i], x0);
                        const auto d3 = small_mod64_mult<2>(work[CoopN + i], x1);
#pragma unroll
                        for (int outpoly = 0; outpoly <= CoopTarget::k; ++outpoly) {
                            const size_t index = block * 2 * CoopKeyWords +
                                (first * (CoopTarget::k + 1) + outpoly) * CoopN + i;
                            sums[outpoly * CoopN + i] = small_mod64_madd4<2>(
                                d0, __ldg(bk + index), d1, __ldg(bk + index + CoopKeyWords),
                                d2, __ldg(bk + index + (CoopTarget::k + 1) * CoopN),
                                d3, __ldg(bk + index + CoopKeyWords + (CoopTarget::k + 1) * CoopN),
                                sums[outpoly * CoopN + i]);
                        }
                    } else {
#pragma unroll
                        for (int outpoly = 0; outpoly <= CoopTarget::k; ++outpoly) {
                            const size_t index = block * 2 * CoopKeyWords +
                                (first * (CoopTarget::k + 1) + outpoly) * CoopN + i;
                            sums[outpoly * CoopN + i] = small_mod64_madd2<2>(
                                d0, __ldg(bk + index), d1, __ldg(bk + index + CoopKeyWords),
                                sums[outpoly * CoopN + i]);
                        }
                    }
                }
                __syncthreads();
            }
        }
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            const int i = tid + e * CoopThreads;
#pragma unroll
            for (int outpoly = 0; outpoly <= CoopTarget::k; ++outpoly)
                partial_rw[(row * (CoopTarget::k + 1) + outpoly) * CoopN + i] =
                    sums[outpoly * CoopN + i];
        }
        grid.sync();
        if (row <= CoopTarget::k) {
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const int i = tid + e * CoopThreads;
                uint64_t sum = 0;
#pragma unroll
                for (int source = 0; source < CoopFiveGroups; ++source)
                    sum = small_mod64_add<2>(sum,
                        partial_rw[(source * (CoopTarget::k + 1) + row) * CoopN + i]);
                work[i] = sum;
            }
            __syncthreads();
            SmallInverseNTT<CoopTarget::nbit, 64, 2>(
                work, ntt.inverse_root_, ntt.n_inverse_, tid);
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const int i = tid + e * CoopThreads;
                state[row * CoopN + i] = state_read[row * CoopN + i] +
                    ntt_mod_to_torus64<CoopN, 64, true>(work[i]);
            }
        }
        grid.sync();
#endif
    }
    if (row == 0) {
        if constexpr (Public) {
            // Mutable cross-CTA state must bypass the read-only cache.
            // Retire the local copy before reusing it for prepared key rows.
            for (int i = tid; i < (CoopTarget::k + 1) * CoopN; i += CoopThreads)
                work[i] = state_read[i];
            __syncthreads();
            KeySwitchPrepared16<CoopKS, CoopThreads, true>(
                out, reinterpret_cast<CoopWord*>(work), ksk,
                reinterpret_cast<uint16_t*>(work));
        } else {
            __SampleExtractIndex__<CoopTarget, 0>(out, state);
        }
    }
}

bool CooperativeDeviceSupported(const cudaDeviceProp& prop)
{
#ifdef CUFHE_USE_HIP
    return prop.cooperativeLaunch && prop.warpSize == 32 &&
           std::string_view(prop.gcnArchName).starts_with("gfx1201");
#else
    return prop.cooperativeLaunch && prop.major == 8 &&
           (prop.minor == 0 || prop.minor == 9);
#endif
}

// Keep a bounded cache for this implementation without changing the caller's
// current/default CUDA memory pool. Scratch allocations remain stream ordered.
void InitializeCooperativeScratchPools(int gpu_count)
{
    cooperative_scratch_pools.resize(gpu_count, nullptr);
    for (int gpu = 0; gpu < gpu_count; ++gpu) {
        CuSafeCall(cudaSetDevice(gpu));
        cudaDeviceProp prop{};
        CuSafeCall(cudaGetDeviceProperties(&prop, gpu));
        if (!CooperativeDeviceSupported(prop)) continue;
        int supported = 0;
        CuSafeCall(cudaDeviceGetAttribute(
            &supported, cudaDevAttrMemoryPoolsSupported, gpu));
        if (!supported || cooperative_scratch_pools[gpu]) continue;
        cudaMemPoolProps properties{};
        properties.allocType = cudaMemAllocationTypePinned;
        properties.handleTypes = cudaMemHandleTypeNone;
        properties.location.type = cudaMemLocationTypeDevice;
        properties.location.id = gpu;
        cudaMemPool_t pool = nullptr;
        CuSafeCall(cudaMemPoolCreate(&pool, &properties));
        const uint64_t max_scratch = std::max(
            uint64_t(prop.multiProcessorCount / CoopRows) * CoopScratchWords,
            std::max(uint64_t(prop.multiProcessorCount / CoopThreeGroups) * CoopThreeScratchWords,
                     uint64_t(prop.multiProcessorCount / CoopTwoGroups) * CoopTwoScratchWords)) *
            sizeof(CoopWord);
        // CUDA may reserve much more backing memory than the requested scratch.
        // Learn that reservation while priming one maximum-size call, rather
        // than assuming an allocator granularity or modifying the caller pool.
        void* priming = nullptr;
        CuSafeCall(cudaMallocFromPoolAsync(&priming, max_scratch, pool, nullptr));
        CuSafeCall(cudaStreamSynchronize(nullptr));
        uint64_t retained_bytes = 0;
        CuSafeCall(cudaMemPoolGetAttribute(
            pool, cudaMemPoolAttrReservedMemCurrent, &retained_bytes));
        CuSafeCall(cudaMemPoolSetAttribute(
            pool, cudaMemPoolAttrReleaseThreshold, &retained_bytes));
        CuSafeCall(cudaFreeAsync(priming, nullptr));
        CuSafeCall(cudaStreamSynchronize(nullptr));
        cooperative_scratch_pools[gpu] = pool;
    }
}

void DeleteCooperativeScratchPools()
{
    for (size_t gpu = 0; gpu < cooperative_scratch_pools.size(); ++gpu) {
        if (!cooperative_scratch_pools[gpu]) continue;
        CuSafeCall(cudaSetDevice(gpu));
        CuSafeCall(cudaMemPoolDestroy(cooperative_scratch_pools[gpu]));
    }
    cooperative_scratch_pools.clear();
}

template <bool Public = false>
bool TryCooperativeNandBatch(
    CoopIO<Public>* out, size_t out_stride,
    const CoopIO<Public>* in0, size_t in0_stride,
    const CoopIO<Public>* in1, size_t in1_stride,
    uint32_t count, cudaStream_t stream, int gpu)
{
    const auto& dev_info = GetCachedDeviceInfo(gpu);
    const cudaDeviceProp& prop = dev_info.prop;
    // Restrict this schedule to the Ampere/Ada configurations tested here.
    if (!CooperativeDeviceSupported(prop) ||
        count > uint32_t(Public ? 2 * prop.multiProcessorCount / CoopThreeGroups :
                                  prop.multiProcessorCount / CoopTwoGroups))
        return false;
    // The public API schedule is enabled only on the measured SM80 GPU.
#ifndef CUFHE_USE_HIP
    if constexpr (Public) if (prop.minor != 0) return false;
#endif
    if (!dev_info.mem_pools_supported) return false;
    // SM80 measurements favor two resident CTAs only when the extra row
    // groups outweigh the tighter register budget. Keep the latency schedule
    // for smaller batches and the measured one-CTA schedule between windows.
    const bool dense =
#ifdef CUFHE_USE_HIP
        false;
#else
        Public &&
        ((count > uint32_t(prop.multiProcessorCount / CoopThreeGroups) &&
          count <= uint32_t(2 * prop.multiProcessorCount / CoopFiveGroups)) ||
         (count > uint32_t(prop.multiProcessorCount / CoopTwoGroups) &&
          count <= uint32_t(2 * prop.multiProcessorCount / CoopThreeGroups)));
#endif
    const int scheduling_sms = (dense ? 2 : 1) * prop.multiProcessorCount;
    const int automatic_groups =
#ifndef CUFHE_USE_HIP
        count <= uint32_t(scheduling_sms / CoopRows) ? CoopRows :
#endif
        // R9700 measurements favor paired five-group products even for one
        // sample. Nine independent rows retain their CUDA schedule above.
        count <= uint32_t(scheduling_sms / CoopFiveGroups) ? CoopFiveGroups :
        count <= uint32_t(scheduling_sms / CoopThreeGroups) ? CoopThreeGroups : CoopTwoGroups;
#if defined(CUFHE_USE_HIP) && CUFHE_HIP_COOPERATIVE_GROUPS != 0
    const int groups = CUFHE_HIP_COOPERATIVE_GROUPS;
#else
    const int groups = automatic_groups;
#endif
    const bool two_groups = groups == CoopTwoGroups;
    const bool three_groups = groups == CoopThreeGroups;
    const bool five_groups = groups == CoopFiveGroups;
    const size_t scratch_words = two_groups ? CoopTwoScratchWords :
                                 three_groups ? CoopThreeScratchWords :
                                 five_groups ? CoopFiveScratchWords : CoopScratchWords;
    const void* kernel = two_groups ? (const void*)CooperativeNandBatchTwoKernel<Public> :
                         three_groups ? (const void*)CooperativeNandBatchThreeKernel<Public> :
                         five_groups ? (const void*)CooperativeNandBatchFiveKernel<Public> :
                                       (const void*)CooperativeNandBatchKernel<Public>;
    if constexpr (Public) {
        if (dense) kernel = five_groups ?
            (const void*)CooperativeNandBatchFiveKernel<Public, true> :
            (const void*)CooperativeNandBatchThreeKernel<Public, true>;
    }
    // Forward pairs and three output accumulators occupy 40 KiB; the final
    // extraction/row table also fits. Leave room for static/driver shared memory
    // so two blocks fit the 100 KiB carveout.
#ifdef CUFHE_USE_HIP
    // Row groups reuse their transform prefix for extraction and prepared
    // key rows. Include the body descriptor, then align for vector accesses.
    constexpr size_t key_rows_bytes =
        (CoopKS::domainP::k * CoopKS::domainP::n * CoopKS::t + 1) * sizeof(uint16_t);
    const size_t transform_bytes = (groups == CoopRows ? 1 : 5) * CoopN * sizeof(CoopWord);
    const size_t extraction_bytes = (CoopTarget::k + 1) * CoopN * sizeof(CoopWord);
    const size_t shared_bytes =
        (std::max({transform_bytes, extraction_bytes, key_rows_bytes}) + 15) & ~size_t{15};
#else
    const size_t shared_bytes = dense ? 40960 : CoopSharedBytes;
#endif
    // Query residency with the actual shared-memory reservation on this GPU.
    ConfigureGateSharedMemory(kernel, shared_bytes, gpu, dense ? 2 : 1);
    const int active =
        GetCachedMaxActiveBlocks(kernel, CoopThreads, shared_bytes, gpu);
    if (active == 0 || count > uint32_t(active * prop.multiProcessorCount / groups) ||
        !cooperative_scratch_pools.at(gpu)) return false;

    // Stream-ordered allocation/free gives concurrent calls independent state
    // and becomes allocation/free graph nodes during stream capture.
    CoopWord* workspace = nullptr;
    CuSafeCall(cudaMallocFromPoolAsync(&workspace,
        count * scratch_words * sizeof(CoopWord),
        cooperative_scratch_pools.at(gpu), stream));
    auto* bk = bk_ntts_lvl02[gpu];
    auto* ksk = ksk_devs_lvl20[gpu];
    auto ntt = *ntt_handlers_lvl02[gpu];
    void* args[] = {&out, &out_stride, &in0, &in0_stride, &in1, &in1_stride,
                    &bk, &ksk, &ntt, &workspace};
    const auto launch = cudaLaunchCooperativeKernel(
        kernel, dim3(groups * count),
        dim3(CoopThreads), args, shared_bytes, stream);
    const auto release = cudaFreeAsync(workspace, stream);
    CuSafeCall(launch);
    CuSafeCall(release);
    return true;
}
#if !defined(CUFHE_USE_HIP)
using CoopLvl1Target = TFHEpp::lvl1param;
using CoopLvl1BR = TFHEpp::lvl01param;
using CoopLvl1KS = TFHEpp::lvl10param;
using CoopLvl1Word = CoopLvl1Target::T;
template <bool Public>
using CoopLvl1IO = std::conditional_t<Public, CoopLvl1BR::domainP::T, CoopLvl1Word>;
constexpr int CoopLvl1N = CoopLvl1Target::n;
constexpr int CoopLvl1Threads = CoopLvl1N / 2;
constexpr int CoopLvl1Rows = BootstrappingTRGSWRows<CoopLvl1Target>;
constexpr size_t CoopLvl1KeyWords = CoopLvl1Rows * (CoopLvl1Target::k + 1) * CoopLvl1N;

template <int Groups>
__host__ __device__ constexpr size_t CoopLvl1ScratchBytes()
{
    constexpr size_t state_bytes = (CoopLvl1Target::k + 1) * CoopLvl1N * sizeof(uint32_t);
    constexpr size_t partial_bytes = Groups * (CoopLvl1Target::k + 1) * CoopLvl1N * sizeof(uint32_t);
    constexpr size_t power_bytes = CoopLvl1BR::domainP::n * sizeof(CoopLvl1BR::domainP::T);
    return ((state_bytes + partial_bytes + power_bytes) + 15) & ~size_t{15};
}

__device__ __forceinline__ uint2 CoopLoadU32x2CG(const uint32_t* ptr)
{
    uint2 v;
    asm volatile("ld.global.cg.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(ptr));
    return v;
}

__device__ __forceinline__ void CoopStoreU32x2CG(uint32_t* ptr, uint2 v)
{
    asm volatile("st.global.cg.v2.u32 [%0], {%1, %2};" :: "l"(ptr), "r"(v.x), "r"(v.y));
}

template <bool Public, int Groups>
__global__ __launch_bounds__(CoopLvl1Threads, 2)
void CooperativeNandBatchLvl1Kernel(
    CoopLvl1IO<Public>* out, size_t out_stride,
    const CoopLvl1IO<Public>* in0, size_t in0_stride,
    const CoopLvl1IO<Public>* in1, size_t in1_stride,
    const uint32_t* bk, const CoopLvl1KS::targetP::T* ksk,
    CuNTTHandler<CoopLvl1N, 32> ntt, unsigned char* scratch_bytes)
{
    static_assert(Groups == 2 || Groups == 4);
    static_assert(CoopLvl1Target::k == 1 && CoopLvl1Rows == 8);
    constexpr int PairsPerGroup = (CoopLvl1Rows / 2) / Groups;
    auto grid = cg::this_grid();
    const int tid = threadIdx.x;
    const int group = blockIdx.x % Groups;
    const int sample = blockIdx.x / Groups;
    out += sample * out_stride;
    in0 += sample * in0_stride;
    in1 += sample * in1_stride;
    scratch_bytes += static_cast<size_t>(sample) * CoopLvl1ScratchBytes<Groups>();

    extern __shared__ __align__(16) unsigned char dynamic_shared[];
    uint32_t* const work0 = reinterpret_cast<uint32_t*>(dynamic_shared);
    uint32_t* const work1 = work0 + CoopLvl1N;
    __shared__ CoopLvl1BR::domainP::T lwe[CoopLvl1BR::domainP::n + 1];

    uint32_t* const state = reinterpret_cast<uint32_t*>(scratch_bytes);
    uint32_t* const partial = state + (CoopLvl1Target::k + 1) * CoopLvl1N;
    auto* const powers = reinterpret_cast<CoopLvl1BR::domainP::T*>(
        partial + Groups * (CoopLvl1Target::k + 1) * CoopLvl1N);

    if (group == 0) {
        if constexpr (Public) {
            for (int i = tid; i <= CoopLvl1BR::domainP::n; i += CoopLvl1Threads)
                lwe[i] = (i == CoopLvl1BR::domainP::n ? CoopLvl1BR::domainP::μ : 0) -
                         in0[i] - in1[i];
        } else {
            IdentityKeySwitchPreAddPrepared<CoopLvl1KS, -1, -1, CoopLvl1KS::domainP::μ>(
                lwe, in0, in1, ksk, work0);
        }
        __syncthreads();
        const auto correction = BlockBinaryModSwitchCorrection<CoopLvl1BR>(lwe);
        constexpr CoopLvl1BR::domainP::T roundoffset = CoopLvl1BR::domainP::T{1} <<
            (std::numeric_limits<CoopLvl1BR::domainP::T>::digits - 2 - CoopLvl1Target::nbit);
        const CoopLvl1BR::domainP::T corrected =
            lwe[CoopLvl1BR::domainP::n] - correction / 2 + roundoffset;
        const uint32_t bar = 2 * CoopLvl1N - modSwitchFromTorus<CoopLvl1BR>(corrected);
        RotatedTestVector<CoopLvl1Target>(state, bar, CoopLvl1Target::μ);
        for (int i = tid; i < CoopLvl1BR::domainP::n; i += CoopLvl1Threads)
            powers[i] = modSwitchFromTorus<CoopLvl1BR>(lwe[i] + roundoffset);
    }
    grid.sync();

    constexpr uint32_t p = small_ntt31::P;
    constexpr uint32_t offset = offsetgen<CoopLvl1Target>() +
        (uint32_t{1} << (32 - CoopLvl1Target::l * CoopLvl1Target::Bgbit - 1));
#if defined(CUFHE_WORD32_REDUCTION)
    constexpr bool canonical_transform = false;
#else
    constexpr bool canonical_transform = true;
#endif
    for (uint32_t block = 0;
         block < CoopLvl1BR::domainP::n / CoopLvl1BR::domainP::ell; ++block) {
        const uint32_t a0 = CoopLoadU16CG(powers + 2 * block);
        const uint32_t a1 = CoopLoadU16CG(powers + 2 * block + 1);
        const bool odd0 = (a0 & 1) != 0;
        const bool odd1 = (a1 & 1) != 0;
        const uint32_t x0_u = __ldg(block_xai_fft + a0 * CoopLvl1N + 2 * tid);
        const uint32_t x1_u = __ldg(block_xai_fft + a1 * CoopLvl1N + 2 * tid);
        uint32_t acc0_u = 0, acc0_v = 0, acc1_u = 0, acc1_v = 0;
#pragma unroll 1
        for (int s = 0; s < PairsPerGroup; ++s) {
            if (s > 0) __syncthreads();
            const uint32_t pair = static_cast<uint32_t>(group * PairsPerGroup + s);
            uint32_t u0, v0, u1, v1;
            SmallForwardNTTPairFusedDecompToRegs31<CoopLvl1Target, canonical_transform, true>(
                work0, work1, state, pair, offset, ntt.forward_root_, tid,
                u0, v0, u1, v1);
            const uint32_t x0_v = odd0 ? (p - 2u - x0_u) : x0_u;
            const uint32_t x1_v = odd1 ? (p - 2u - x1_u) : x1_u;
            const uint32_t a0_u = small_mod31_mult(u0, x0_u);
            const uint32_t a1_u = small_mod31_mult(u0, x1_u);
            const uint32_t a2_u = small_mod31_mult(u1, x0_u);
            const uint32_t a3_u = small_mod31_mult(u1, x1_u);
            const uint32_t a0_v = small_mod31_mult(v0, x0_v);
            const uint32_t a1_v = small_mod31_mult(v0, x1_v);
            const uint32_t a2_v = small_mod31_mult(v1, x0_v);
            const uint32_t a3_v = small_mod31_mult(v1, x1_v);
            const size_t base = block * 2 * CoopLvl1KeyWords +
                (4 * pair) * CoopLvl1N + 2 * tid;
            const uint2 k0_0 = __ldg(reinterpret_cast<const uint2*>(bk + base));
            const uint2 k1_0 = __ldg(reinterpret_cast<const uint2*>(bk + base + CoopLvl1KeyWords));
            const uint2 k2_0 = __ldg(reinterpret_cast<const uint2*>(bk + base + 2 * CoopLvl1N));
            const uint2 k3_0 = __ldg(reinterpret_cast<const uint2*>(bk + base + CoopLvl1KeyWords + 2 * CoopLvl1N));
            acc0_u = small_mod31_madd4(a0_u, k0_0.x, a1_u, k1_0.x, a2_u, k2_0.x, a3_u, k3_0.x, acc0_u);
            acc0_v = small_mod31_madd4(a0_v, k0_0.y, a1_v, k1_0.y, a2_v, k2_0.y, a3_v, k3_0.y, acc0_v);
            const uint2 k0_1 = __ldg(reinterpret_cast<const uint2*>(bk + base + CoopLvl1N));
            const uint2 k1_1 = __ldg(reinterpret_cast<const uint2*>(bk + base + CoopLvl1N + CoopLvl1KeyWords));
            const uint2 k2_1 = __ldg(reinterpret_cast<const uint2*>(bk + base + 3 * CoopLvl1N));
            const uint2 k3_1 = __ldg(reinterpret_cast<const uint2*>(bk + base + 3 * CoopLvl1N + CoopLvl1KeyWords));
            acc1_u = small_mod31_madd4(a0_u, k0_1.x, a1_u, k1_1.x, a2_u, k2_1.x, a3_u, k3_1.x, acc1_u);
            acc1_v = small_mod31_madd4(a0_v, k0_1.y, a1_v, k1_1.y, a2_v, k2_1.y, a3_v, k3_1.y, acc1_v);
        }
        if (group != 0)
            CoopStoreU32x2CG(partial + (group * 2 + 0) * CoopLvl1N + 2 * tid,
                             make_uint2(acc0_u, acc0_v));
        if (group != 1)
            CoopStoreU32x2CG(partial + (group * 2 + 1) * CoopLvl1N + 2 * tid,
                             make_uint2(acc1_u, acc1_v));
        grid.sync();
        if (group < 2) {
            uint32_t sum_u = (group == 0) ? acc0_u : acc1_u;
            uint32_t sum_v = (group == 0) ? acc0_v : acc1_v;
#pragma unroll
            for (int src = 0; src < Groups; ++src) {
                if (src != group) {
                    const uint2 pv = CoopLoadU32x2CG(
                        partial + (src * 2 + group) * CoopLvl1N + 2 * tid);
                    sum_u = small_mod31_add(sum_u, pv.x);
                    sum_v = small_mod31_add(sum_v, pv.y);
                }
            }
            SmallInverseNTT31FromRegs<CoopLvl1Target::nbit, true, true>(
                work0, sum_u, sum_v, ntt.inverse_root_, ntt.n_inverse_, tid,
                state + group * CoopLvl1N);
        }
        grid.sync();
    }

    if (group == 0) {
        uint32_t* const trlwe_sh = work0 + 2 * CoopLvl1N;
        for (int i = tid; i < (CoopLvl1Target::k + 1) * CoopLvl1N; i += CoopLvl1Threads)
            trlwe_sh[i] = SmallNTTLoadU32CG(state + i);
        __syncthreads();
        if constexpr (Public) {
            KeySwitchPrepared32<CoopLvl1KS, CoopLvl1Threads, true>(
                out, trlwe_sh, ksk, work0);
        } else {
            __SampleExtractIndex__<CoopLvl1Target, 0>(out, trlwe_sh);
        }
    }
}

template <bool Public>
bool TryCooperativeLvl1NandBatch(
    CoopLvl1IO<Public>* out, size_t out_stride,
    const CoopLvl1IO<Public>* in0, size_t in0_stride,
    const CoopLvl1IO<Public>* in1, size_t in1_stride,
    uint32_t count, cudaStream_t stream, int gpu)
{
    const auto& dev_info = GetCachedDeviceInfo(gpu);
    const cudaDeviceProp& prop = dev_info.prop;
    if (!CooperativeDeviceSupported(prop)) return false;
    const uint32_t max_count = uint32_t(prop.multiProcessorCount / 2);
    if (count > max_count) return false;
    if (!dev_info.mem_pools_supported ||
        gpu >= static_cast<int>(cooperative_scratch_pools.size()) ||
        !cooperative_scratch_pools[gpu])
        return false;

    const bool use_four = count <= uint32_t(prop.multiProcessorCount / 4);
    const int groups = use_four ? 4 : 2;
    const size_t scratch_per_sample =
        use_four ? CoopLvl1ScratchBytes<4>() : CoopLvl1ScratchBytes<2>();
    const void* kernel = use_four
        ? reinterpret_cast<const void*>(&CooperativeNandBatchLvl1Kernel<Public, 4>)
        : reinterpret_cast<const void*>(&CooperativeNandBatchLvl1Kernel<Public, 2>);
    constexpr size_t shared_bytes = 16384;
    ConfigureGateSharedMemory(kernel, shared_bytes, gpu);
    const int active =
        GetCachedMaxActiveBlocks(kernel, CoopLvl1Threads, shared_bytes, gpu);
    if (active == 0 || count > uint32_t(active * prop.multiProcessorCount / groups))
        return false;

    unsigned char* workspace = nullptr;
    CuSafeCall(cudaMallocFromPoolAsync(&workspace,
        size_t(count) * scratch_per_sample,
        cooperative_scratch_pools[gpu], stream));
    const uint32_t* bk = bk_ntts[gpu];
    const CoopLvl1KS::targetP::T* ksk = ksk_devs[gpu];
    auto ntt = *ntt_handlers[gpu];
    void* args[] = {&out, &out_stride, &in0, &in0_stride, &in1, &in1_stride,
                    &bk, &ksk, &ntt, &workspace};
    const auto launch = cudaLaunchCooperativeKernel(
        kernel, dim3(groups * count), dim3(CoopLvl1Threads), args,
        shared_bytes, stream);
    const auto release = cudaFreeAsync(workspace, stream);
    CuSafeCall(launch);
    CuSafeCall(release);
    return true;
}
#endif
#if defined(USE_CUDA_COOPERATIVE_SCALAR) || defined(USE_HIP_COOPERATIVE_SCALAR)
bool TryCooperativeScalarNand(TFHEpp::lvl0param::T* out,
    const TFHEpp::lvl0param::T* in0, const TFHEpp::lvl0param::T* in1,
    cudaStream_t stream, int gpu)
{
    CuSafeCall(cudaSetDevice(gpu));
    constexpr size_t elements = TFHEpp::lvl0param::k * TFHEpp::lvl0param::n + 1;
    return TryCooperativeNandBatch<true>(out, elements, in0, elements,
                                       in1, elements, 1, stream, gpu);
}
bool TryCooperativeScalarNand(TFHEpp::lvl2param::T* out,
    const TFHEpp::lvl2param::T* in0, const TFHEpp::lvl2param::T* in1,
    cudaStream_t stream, int gpu)
{
    CuSafeCall(cudaSetDevice(gpu));
#ifndef CUFHE_USE_HIP
    int major = 0, minor = 0;
    CuSafeCall(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, gpu));
    CuSafeCall(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, gpu));
    if (major != 8 || minor != 0) return false;
#endif
    constexpr size_t elements = TFHEpp::lvl2param::k * TFHEpp::lvl2param::n + 1;
    return TryCooperativeNandBatch<false>(out, elements, in0, elements,
                                        in1, elements, 1, stream, gpu);
}
#endif
}  // namespace
#endif

#if defined(CUFHE_COOPERATIVE_FFT_NAND)
namespace {
namespace cg = cooperative_groups;

__device__ __forceinline__ double2 LoadGlobalCoherentD2(const double2* ptr)
{
    double x, y;
    asm volatile("ld.global.cg.v2.f64 {%0, %1}, [%2];"
                 : "=d"(x), "=d"(y)
                 : "l"(ptr));
    return {x, y};
}

__device__ __forceinline__ void StoreGlobalCoherentD2(double2* ptr, double2 v)
{
    asm volatile("st.global.cg.v2.f64 [%0], {%1, %2};"
                 :: "l"(ptr), "d"(v.x), "d"(v.y));
}

__device__ __forceinline__ uint64_t LoadGlobalCoherentU64(const uint64_t* ptr)
{
    uint64_t v;
    asm volatile("ld.global.cg.u64 %0, [%1];" : "=l"(v) : "l"(ptr));
    return v;
}

__device__ __forceinline__ void StoreGlobalCoherentU64(uint64_t* ptr, uint64_t v)
{
    asm volatile("st.global.cg.u64 [%0], %1;" :: "l"(ptr), "l"(v));
}

__device__ __forceinline__ uint32_t LoadGlobalCoherentU32(const uint32_t* ptr)
{
    uint32_t v;
    asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v) : "l"(ptr));
    return v;
}

__device__ __forceinline__ void StoreGlobalCoherentU32(uint32_t* ptr, uint32_t v)
{
    asm volatile("st.global.cg.u32 [%0], %1;" :: "l"(ptr), "r"(v));
}

__device__ __forceinline__ uint16_t LoadGlobalCoherentU16(const uint16_t* ptr)
{
    uint16_t v;
    asm volatile("ld.global.cg.u16 %0, [%1];" : "=h"(v) : "l"(ptr));
    return v;
}

template <class T>
__device__ __forceinline__ T LoadGlobalCoherentT(const T* ptr)
{
    if constexpr (sizeof(T) == 8) return LoadGlobalCoherentU64(ptr);
    else if constexpr (sizeof(T) == 4) return LoadGlobalCoherentU32(ptr);
    else return LoadGlobalCoherentU16(ptr);
}

template <class T>
__device__ __forceinline__ void StoreGlobalCoherentT(T* ptr, T v)
{
    if constexpr (sizeof(T) == 8) StoreGlobalCoherentU64(ptr, v);
    else StoreGlobalCoherentU32(ptr, v);
}

constexpr int CoopFFTThreads = 256;

template <class brP, int Groups>
__host__ __device__ constexpr size_t CoopFFTScratchBytes()
{
    using targetP = typename brP::targetP;
    constexpr size_t state_bytes =
        (targetP::k + 1) * targetP::n * sizeof(typename targetP::T);
    constexpr size_t partial_bytes =
        size_t(Groups) * (targetP::k + 1) * (targetP::n / 2) * sizeof(double2);
    constexpr size_t powers_bytes =
        brP::domainP::n * sizeof(typename brP::domainP::T);
    return (state_bytes + partial_bytes + powers_bytes + 15) & ~size_t{15};
}

// Generic cooperative GPU-FFT NAND batch kernel for N=1024 block-binary.
// Supports both lvl02 (Groups=9 or 3, k=2, l=3, ROWS=9) and
// lvl01 (Groups=8 or 4, k=1, l=4, ROWS=8).
template <class brP, class iksP, bool Public, int Groups>
__global__ __launch_bounds__(CoopFFTThreads, 2)
void CooperativeFFTNandBatchKernel(
    std::conditional_t<Public, typename brP::domainP::T, typename brP::targetP::T>* out,
    size_t out_stride,
    const std::conditional_t<Public, typename brP::domainP::T, typename brP::targetP::T>* in0,
    size_t in0_stride,
    const std::conditional_t<Public, typename brP::domainP::T, typename brP::targetP::T>* in1,
    size_t in1_stride,
    const double2* bk, const typename iksP::targetP::T* ksk,
    CuNTTHandler<brP::targetP::n, sizeof(typename brP::targetP::T) * 8> ntt,
    unsigned char* scratch_base)
{
    using targetP = typename brP::targetP;
    using T = typename targetP::T;
    using DomT = typename brP::domainP::T;
    constexpr uint32_t N = targetP::n;
    constexpr uint32_t HALF_N = N >> 1;      // 512
    constexpr uint32_t QUARTER_N = N >> 2;   // 256
    constexpr uint32_t ROWS = BootstrappingTRGSWRows<targetP>;
    constexpr uint32_t ROWS_PER_GROUP = ROWS / Groups;
    constexpr size_t TRGSW_SIZE = size_t(ROWS) * (targetP::k + 1) * HALF_N;
    static_assert(N == 1024 && brP::domainP::ell == 2 && ROWS % Groups == 0);
    static_assert(targetP::l == targetP::lₐ && targetP::Bgbit == targetP::Bgₐbit);

    auto grid = cg::this_grid();
    const int tid = threadIdx.x;
    const int group = blockIdx.x % Groups;
    const int sample = blockIdx.x / Groups;

    out += sample * out_stride;
    in0 += sample * in0_stride;
    in1 += sample * in1_stride;
    unsigned char* sample_scratch =
        scratch_base + size_t(sample) * CoopFFTScratchBytes<brP, Groups>();

    auto* state = reinterpret_cast<T*>(sample_scratch);
    auto* partial = reinterpret_cast<double2*>(
        sample_scratch + (targetP::k + 1) * N * sizeof(T));
    auto* powers = reinterpret_cast<DomT*>(
        reinterpret_cast<unsigned char*>(partial) +
        size_t(Groups) * (targetP::k + 1) * HALF_N * sizeof(double2));
    volatile DomT* power_read = powers;

    extern __shared__ __align__(16) unsigned char dynamic_shared[];
    auto* sh_fft = reinterpret_cast<double2*>(dynamic_shared);
    __shared__ DomT lwe[brP::domainP::n + 1];

    if (group == 0) {
        if constexpr (Public) {
            for (int i = tid; i <= brP::domainP::n; i += CoopFFTThreads)
                lwe[i] = (i == brP::domainP::n ? brP::domainP::μ : 0) -
                         in0[i] - in1[i];
        }
        else {
            if constexpr (std::is_same_v<iksP, TFHEpp::lvl20param>) {
                IdentityKeySwitchPreAddPrepared16<iksP, -1, -1, iksP::domainP::μ>(
                    lwe, in0, in1, ksk, reinterpret_cast<uint16_t*>(dynamic_shared));
            }
            else {
                IdentityKeySwitchPreAddPrepared<iksP, -1, -1, iksP::domainP::μ>(
                    lwe, in0, in1, ksk, reinterpret_cast<uint32_t*>(dynamic_shared));
            }
        }
        __syncthreads();
        const auto correction = BlockBinaryModSwitchCorrection<brP>(lwe);
        constexpr DomT roundoffset =
            DomT{1} << (std::numeric_limits<DomT>::digits - 2 - targetP::nbit);
        const DomT corrected =
            lwe[brP::domainP::n] - correction / 2 + roundoffset;
        const uint32_t bar = 2 * N - modSwitchFromTorus<brP>(corrected);
        for (uint32_t i = tid; i < N; i += CoopFFTThreads) {
#pragma unroll
            for (int comp = 0; comp < targetP::k; ++comp)
                StoreGlobalCoherentT(state + comp * N + i, T{0});
            const T bval = (bar == 2 * N)
                               ? targetP::μ
                               : (((i < (bar & (N - 1))) ^ (bar >> targetP::nbit))
                                      ? static_cast<T>(-targetP::μ)
                                      : targetP::μ);
            StoreGlobalCoherentT(state + targetP::k * N + i, bval);
        }
        for (int i = tid; i < brP::domainP::n; i += CoopFFTThreads)
            powers[i] = modSwitchFromTorus<brP>(lwe[i] + roundoffset);
    }
    grid.sync();

    constexpr T total_offset =
        offsetgen<targetP>() +
        (T{1} << (std::numeric_limits<T>::digits - targetP::l * targetP::Bgbit - 1));
    constexpr uint32_t mask = targetP::Bg - 1;
    constexpr int32_t halfbase = targetP::Bg >> 1;
    constexpr double denorm =
        sizeof(T) == 4 ? 4294967296.0 : 18446744073709551616.0;
    const double2* const xai_fft =
        sizeof(T) == 4 ? block_xai_fft : block_xai_fft_lvl02;

    const double2 twist_lo = __ldg(&ntt.twist_[tid]);
    const double2 twist_hi = __ldg(&ntt.twist_[tid + QUARTER_N]);
    const double2 untwist_lo = __ldg(&ntt.untwist_[tid]);
    const double2 untwist_hi = __ldg(&ntt.untwist_[tid + QUARTER_N]);

    constexpr uint32_t blocks = brP::domainP::n / brP::domainP::ell;
    for (uint32_t block = 0; block < blocks; ++block) {
        const uint32_t a0 = power_read[2 * block];
        const uint32_t a1 = power_read[2 * block + 1];
        const double2 x0_u = __ldg(&xai_fft[a0 * HALF_N + tid]);
        const double2 x1_u = __ldg(&xai_fft[a1 * HALF_N + tid]);
        const double2 x0_v = (a0 & 1U) ? double2{-x0_u.x - 2.0, -x0_u.y} : x0_u;
        const double2 x1_v = (a1 & 1U) ? double2{-x1_u.x - 2.0, -x1_u.y} : x1_u;
        const size_t block_bk_base = static_cast<size_t>(block * 2) * TRGSW_SIZE;

        double2 local_u[targetP::k + 1];
        double2 local_v[targetP::k + 1];
#pragma unroll
        for (int outp = 0; outp <= targetP::k; ++outp) {
            local_u[outp] = {0.0, 0.0};
            local_v[outp] = {0.0, 0.0};
        }

        // All rows in a group belong to the same TRLWE component for Groups in {9,3,8,4}.
        const uint32_t first_row = group * ROWS_PER_GROUP;
        const uint32_t component = first_row / targetP::l;
        const T c0 = LoadGlobalCoherentT(state + component * N + tid) + total_offset;
        const T c1 = LoadGlobalCoherentT(state + component * N + tid + HALF_N) + total_offset;
        const T c2 = LoadGlobalCoherentT(state + component * N + tid + QUARTER_N) + total_offset;
        const T c3 = LoadGlobalCoherentT(state + component * N + tid + QUARTER_N + HALF_N) + total_offset;

#pragma unroll 1
        for (uint32_t r = 0; r < ROWS_PER_GROUP; ++r) {
            const uint32_t row = first_row + r;
            const uint32_t digit = row % targetP::l;
            const uint32_t shift =
                std::numeric_limits<T>::digits - (digit + 1) * targetP::Bgbit;
            const int32_t d0 = static_cast<int32_t>((c0 >> shift) & mask) - halfbase;
            const int32_t d1 = static_cast<int32_t>((c1 >> shift) & mask) - halfbase;
            const int32_t d2 = static_cast<int32_t>((c2 >> shift) & mask) - halfbase;
            const int32_t d3 = static_cast<int32_t>((c3 >> shift) & mask) - halfbase;

            const double2 tw0 = double2{double(d0), double(d1)} * twist_lo;
            const double2 tw1 = double2{double(d2), double(d3)} * twist_hi;
            sh_fft[tid] = tw0 + tw1;
            sh_fft[tid + QUARTER_N] = tw0 - tw1;
            __syncthreads();

            double2 reg_u, reg_v;
            GPUFFTForward512ToRegs(sh_fft, ntt.forward_root_, tid, reg_u, reg_v);

            const double2 u0 = reg_u * x0_u;
            const double2 u1 = reg_u * x1_u;
            const size_t row_base0 =
                block_bk_base + (row * (targetP::k + 1)) * HALF_N + tid;
            const size_t row_base1 = row_base0 + TRGSW_SIZE;

            double2 bk0_u[targetP::k + 1], bk1_u[targetP::k + 1];
#pragma unroll
            for (int outp = 0; outp <= targetP::k; ++outp) {
                bk0_u[outp] = __ldg(bk + row_base0 + outp * HALF_N);
                bk1_u[outp] = __ldg(bk + row_base1 + outp * HALF_N);
            }
            const double2 v0 = reg_v * x0_v;
            const double2 v1 = reg_v * x1_v;
            double2 bk0_v[targetP::k + 1], bk1_v[targetP::k + 1];
#pragma unroll
            for (int outp = 0; outp <= targetP::k; ++outp) {
                bk0_v[outp] = __ldg(bk + row_base0 + outp * HALF_N + QUARTER_N);
                bk1_v[outp] = __ldg(bk + row_base1 + outp * HALF_N + QUARTER_N);
            }
#pragma unroll
            for (int outp = 0; outp <= targetP::k; ++outp) {
                complex_madd(local_u[outp], u0, bk0_u[outp]);
                complex_madd(local_u[outp], u1, bk1_u[outp]);
                complex_madd(local_v[outp], v0, bk0_v[outp]);
                complex_madd(local_v[outp], v1, bk1_v[outp]);
            }
            if constexpr (ROWS_PER_GROUP > 1) {
                if (r + 1 < ROWS_PER_GROUP) __syncthreads();
            }
        }

#pragma unroll
        for (int outp = 0; outp <= targetP::k; ++outp) {
            // For Groups == k+1, each group keeps its own diagonal partial in registers.
            if constexpr (Groups == targetP::k + 1) {
                if (outp == group) continue;
            }
            const size_t p_idx = (group * (targetP::k + 1) + outp) * HALF_N + tid;
            StoreGlobalCoherentD2(partial + p_idx, local_u[outp]);
            StoreGlobalCoherentD2(partial + p_idx + QUARTER_N, local_v[outp]);
        }
        grid.sync();

        if (group <= targetP::k) {
            double2 sum_u = {0.0, 0.0};
            double2 sum_v = {0.0, 0.0};
#pragma unroll
            for (int src = 0; src < Groups; ++src) {
                if constexpr (Groups == targetP::k + 1) {
                    if (src == group) {
                        sum_u += local_u[group];
                        sum_v += local_v[group];
                        continue;
                    }
                }
                const size_t p_idx = (src * (targetP::k + 1) + group) * HALF_N + tid;
                sum_u += LoadGlobalCoherentD2(partial + p_idx);
                sum_v += LoadGlobalCoherentD2(partial + p_idx + QUARTER_N);
            }

            double2 out_lo, out_hi;
            GPUFFTInverse512FromRegs(sh_fft, ntt.inverse_root_, tid,
                                     sum_u, sum_v, out_lo, out_hi);
            const double2 val_lo = out_lo * untwist_lo;
            const double2 val_hi = out_hi * untwist_hi;

            T s0 = LoadGlobalCoherentT(state + group * N + tid);
            T s1 = LoadGlobalCoherentT(state + group * N + tid + HALF_N);
            T s2 = LoadGlobalCoherentT(state + group * N + tid + QUARTER_N);
            T s3 = LoadGlobalCoherentT(state + group * N + tid + QUARTER_N + HALF_N);
            if constexpr (sizeof(T) == 4) {
                s0 += static_cast<T>(static_cast<int32_t>(llrint(val_lo.x * denorm)));
                s1 += static_cast<T>(static_cast<int32_t>(llrint(val_lo.y * denorm)));
                s2 += static_cast<T>(static_cast<int32_t>(llrint(val_hi.x * denorm)));
                s3 += static_cast<T>(static_cast<int32_t>(llrint(val_hi.y * denorm)));
            }
            else {
                s0 += static_cast<T>(double_to_torus64(val_lo.x * denorm));
                s1 += static_cast<T>(double_to_torus64(val_lo.y * denorm));
                s2 += static_cast<T>(double_to_torus64(val_hi.x * denorm));
                s3 += static_cast<T>(double_to_torus64(val_hi.y * denorm));
            }
            StoreGlobalCoherentT(state + group * N + tid, s0);
            StoreGlobalCoherentT(state + group * N + tid + HALF_N, s1);
            StoreGlobalCoherentT(state + group * N + tid + QUARTER_N, s2);
            StoreGlobalCoherentT(state + group * N + tid + QUARTER_N + HALF_N, s3);
        }
        grid.sync();
    }

    if (group == 0) {
        auto* work_t = reinterpret_cast<T*>(dynamic_shared);
        for (uint32_t i = tid; i < (targetP::k + 1) * N; i += CoopFFTThreads)
            work_t[i] = LoadGlobalCoherentT(state + i);
        __syncthreads();
        if constexpr (Public) {
            if constexpr (std::is_same_v<iksP, TFHEpp::lvl20param>) {
                KeySwitchPrepared16<iksP, CoopFFTThreads, true>(
                    out, work_t, ksk, reinterpret_cast<uint16_t*>(dynamic_shared));
            }
            else {
                KeySwitchPrepared32<iksP, CoopFFTThreads, true>(
                    out, work_t, ksk, reinterpret_cast<uint32_t*>(dynamic_shared));
            }
        }
        else {
            __SampleExtractIndex__<targetP, 0>(out, work_t);
        }
    }
}

bool CooperativeFFTDeviceSupported(const cudaDeviceProp& prop)
{
    return prop.cooperativeLaunch &&
           ((prop.major == 8 && (prop.minor == 0 || prop.minor == 9)) ||
            prop.major >= 9);
}

template <class brP, class iksP, bool Public>
__global__ __launch_bounds__(CoopFFTThreads, 2)
void NandBootstrapBatch2xFFTKernel(
    std::conditional_t<Public, typename brP::domainP::T, typename brP::targetP::T>* out_base,
    size_t out_stride,
    const std::conditional_t<Public, typename brP::domainP::T, typename brP::targetP::T>* in0_base,
    size_t in0_stride,
    const std::conditional_t<Public, typename brP::domainP::T, typename brP::targetP::T>* in1_base,
    size_t in1_stride,
    uint32_t count,
    const double2* bk,
    const typename iksP::targetP::T* ksk,
    CuGPUFFTHandler<brP::targetP::n, sizeof(typename brP::targetP::T) * 8> ntt)
{
    using targetP = typename brP::targetP;
    using T = typename targetP::T;
    using DomainT = typename brP::domainP::T;
    constexpr uint32_t N = targetP::n;
    constexpr uint32_t HALF_N = N >> 1;
    constexpr size_t trlwe_elems = (targetP::k + 1) * N;
    constexpr size_t fft_bytes = N * sizeof(double2);
    constexpr size_t trlwe_bytes = trlwe_elems * sizeof(T);

    const uint32_t tid = threadIdx.x;
    const uint32_t idx0 = blockIdx.x * 2;
    const uint32_t idx1 = idx0 + 1;
    const bool has_second = idx1 < count;

    extern __shared__ __align__(16) unsigned char dyn_sh[];
    double2* const sh_fft = reinterpret_cast<double2*>(dyn_sh);
    T* const trlwe0 = reinterpret_cast<T*>(dyn_sh + fft_bytes);
    T* const trlwe1 = reinterpret_cast<T*>(dyn_sh + fft_bytes + trlwe_bytes);
    __shared__ DomainT lwe0[brP::domainP::n + 1];
    __shared__ DomainT lwe1[brP::domainP::n + 1];

    const auto* in0_0 = in0_base + size_t(idx0) * in0_stride;
    const auto* in1_0 = in1_base + size_t(idx0) * in1_stride;
    if constexpr (Public) {
        for (uint32_t i = tid; i <= brP::domainP::n; i += CoopFFTThreads)
            lwe0[i] = (i == brP::domainP::n ? brP::domainP::μ : 0) - in0_0[i] - in1_0[i];
        if (has_second) {
            const auto* in0_1 = in0_base + size_t(idx1) * in0_stride;
            const auto* in1_1 = in1_base + size_t(idx1) * in1_stride;
            for (uint32_t i = tid; i <= brP::domainP::n; i += CoopFFTThreads)
                lwe1[i] = (i == brP::domainP::n ? brP::domainP::μ : 0) - in0_1[i] - in1_1[i];
        }
    } else {
        if constexpr (std::is_same_v<iksP, TFHEpp::lvl20param>) {
            IdentityKeySwitchPreAddPrepared16<iksP, -1, -1, iksP::domainP::μ>(
                lwe0, in0_0, in1_0, ksk, reinterpret_cast<uint16_t*>(dyn_sh));
            if (has_second) {
                __syncthreads();
                const auto* in0_1 = in0_base + size_t(idx1) * in0_stride;
                const auto* in1_1 = in1_base + size_t(idx1) * in1_stride;
                IdentityKeySwitchPreAddPrepared16<iksP, -1, -1, iksP::domainP::μ>(
                    lwe1, in0_1, in1_1, ksk, reinterpret_cast<uint16_t*>(dyn_sh));
            }
        } else {
            IdentityKeySwitchPreAdd<iksP, -1, -1, iksP::domainP::μ>(
                lwe0, in0_0, in1_0, ksk);
            if (has_second) {
                __syncthreads();
                const auto* in0_1 = in0_base + size_t(idx1) * in0_stride;
                const auto* in1_1 = in1_base + size_t(idx1) * in1_stride;
                IdentityKeySwitchPreAdd<iksP, -1, -1, iksP::domainP::μ>(
                    lwe1, in0_1, in1_1, ksk);
            }
        }
    }
    __syncthreads();

    constexpr DomainT ms_roundoffset = DomainT{1} <<
        (std::numeric_limits<DomainT>::digits - 2 - targetP::nbit);
    {
        const auto corr0 = BlockBinaryModSwitchCorrection<brP>(lwe0);
        const uint32_t bar0 = 2 * N - modSwitchFromTorus<brP>(
            lwe0[brP::domainP::n] - corr0 / 2 + ms_roundoffset);
        RotatedTestVector<targetP>(trlwe0, bar0, targetP::μ);
        if (has_second) {
            const auto corr1 = BlockBinaryModSwitchCorrection<brP>(lwe1);
            const uint32_t bar1 = 2 * N - modSwitchFromTorus<brP>(
                lwe1[brP::domainP::n] - corr1 / 2 + ms_roundoffset);
            RotatedTestVector<targetP>(trlwe1, bar1, targetP::μ);
        }
    }

    constexpr uint32_t blocks = brP::domainP::n / brP::domainP::ell;
    if (has_second) {
        for (uint32_t block = 0; block < blocks; ++block) {
            const uint32_t a0_g0 = modSwitchFromTorus<brP>(lwe0[2 * block] + ms_roundoffset);
            const uint32_t a1_g0 = modSwitchFromTorus<brP>(lwe0[2 * block + 1] + ms_roundoffset);
            const uint32_t a0_g1 = modSwitchFromTorus<brP>(lwe1[2 * block] + ms_roundoffset);
            const uint32_t a1_g1 = modSwitchFromTorus<brP>(lwe1[2 * block + 1] + ms_roundoffset);
            AccumulateBlockBinary256FFT2x<brP>(
                trlwe0, trlwe1, sh_fft, block,
                a0_g0, a1_g0, a0_g1, a1_g1, bk, ntt);
        }
    } else {
        for (uint32_t block = 0; block < blocks; ++block) {
            const uint32_t a0_g0 = modSwitchFromTorus<brP>(lwe0[2 * block] + ms_roundoffset);
            const uint32_t a1_g0 = modSwitchFromTorus<brP>(lwe0[2 * block + 1] + ms_roundoffset);
            AccumulateBlockBinary256FFT<brP>(
                trlwe0, sh_fft, block, a0_g0, a1_g0, bk, ntt);
        }
    }

    auto* out0 = out_base + size_t(idx0) * out_stride;
    if constexpr (Public) {
        if constexpr (std::is_same_v<iksP, TFHEpp::lvl20param>) {
            KeySwitchPrepared16<iksP, CoopFFTThreads, true>(
                out0, trlwe0, ksk, reinterpret_cast<uint16_t*>(dyn_sh));
            if (has_second) {
                __syncthreads();
                KeySwitchPrepared16<iksP, CoopFFTThreads, true>(
                    out_base + size_t(idx1) * out_stride, trlwe1, ksk,
                    reinterpret_cast<uint16_t*>(dyn_sh));
            }
        } else {
            KeySwitchPrepared32<iksP, CoopFFTThreads, true>(
                out0, trlwe0, ksk, reinterpret_cast<uint32_t*>(dyn_sh));
            if (has_second) {
                __syncthreads();
                KeySwitchPrepared32<iksP, CoopFFTThreads, true>(
                    out_base + size_t(idx1) * out_stride, trlwe1, ksk,
                    reinterpret_cast<uint32_t*>(dyn_sh));
            }
        }
    } else {
        __SampleExtractIndex__<targetP, 0>(out0, trlwe0);
        if (has_second) {
            __SampleExtractIndex__<targetP, 0>(
                out_base + size_t(idx1) * out_stride, trlwe1);
        }
    }
}

void InitializeCooperativeScratchPools(int gpu_count)
{
    if (static_cast<int>(cooperative_scratch_pools.size()) < gpu_count)
        cooperative_scratch_pools.resize(gpu_count, nullptr);
    for (int gpu = 0; gpu < gpu_count; ++gpu) {
        if (cooperative_scratch_pools[gpu]) continue;
        CuSafeCall(cudaSetDevice(gpu));
        cudaDeviceProp prop{};
        CuSafeCall(cudaGetDeviceProperties(&prop, gpu));
        if (!CooperativeFFTDeviceSupported(prop)) continue;
        int supported = 0;
        CuSafeCall(cudaDeviceGetAttribute(
            &supported, cudaDevAttrMemoryPoolsSupported, gpu));
        if (!supported) continue;
        cudaMemPoolProps properties{};
        properties.allocType = cudaMemAllocationTypePinned;
        properties.handleTypes = cudaMemHandleTypeNone;
        properties.location.type = cudaMemLocationTypeDevice;
        properties.location.id = gpu;
        cudaMemPool_t pool = nullptr;
        CuSafeCall(cudaMemPoolCreate(&pool, &properties));
        const uint64_t max_scratch = std::max(
            std::max(
                uint64_t(2 * prop.multiProcessorCount / 9) *
                    CoopFFTScratchBytes<TFHEpp::lvl02param, 9>(),
                uint64_t(2 * prop.multiProcessorCount / 3) *
                    CoopFFTScratchBytes<TFHEpp::lvl02param, 3>()),
            std::max(
                uint64_t(2 * prop.multiProcessorCount / 8) *
                    CoopFFTScratchBytes<TFHEpp::lvl01param, 8>(),
                uint64_t(2 * prop.multiProcessorCount / 4) *
                    CoopFFTScratchBytes<TFHEpp::lvl01param, 4>()));
        void* priming = nullptr;
        CuSafeCall(cudaMallocFromPoolAsync(&priming, max_scratch, pool, nullptr));
        CuSafeCall(cudaStreamSynchronize(nullptr));
        uint64_t retained_bytes = 0;
        CuSafeCall(cudaMemPoolGetAttribute(
            pool, cudaMemPoolAttrReservedMemCurrent, &retained_bytes));
        CuSafeCall(cudaMemPoolSetAttribute(
            pool, cudaMemPoolAttrReleaseThreshold, &retained_bytes));
        CuSafeCall(cudaFreeAsync(priming, nullptr));
        CuSafeCall(cudaStreamSynchronize(nullptr));
        cooperative_scratch_pools[gpu] = pool;
    }
}

void DeleteCooperativeScratchPools()
{
    for (size_t gpu = 0; gpu < cooperative_scratch_pools.size(); ++gpu) {
        if (!cooperative_scratch_pools[gpu]) continue;
        CuSafeCall(cudaSetDevice(gpu));
        CuSafeCall(cudaMemPoolDestroy(cooperative_scratch_pools[gpu]));
    }
    cooperative_scratch_pools.clear();
}

template <class brP, class iksP, bool Public>
bool TryCooperativeFFTNandBatch(
    std::conditional_t<Public, typename brP::domainP::T, typename brP::targetP::T>* out,
    size_t out_stride,
    const std::conditional_t<Public, typename brP::domainP::T, typename brP::targetP::T>* in0,
    size_t in0_stride,
    const std::conditional_t<Public, typename brP::domainP::T, typename brP::targetP::T>* in1,
    size_t in1_stride,
    uint32_t count, cudaStream_t stream, int gpu)
{
    using targetP = typename brP::targetP;
    constexpr bool is_lvl02 = std::is_same_v<brP, TFHEpp::lvl02param>;
    constexpr int HighGroups = is_lvl02 ? 9 : 8;
    constexpr int LowGroups = is_lvl02 ? 3 : 4;
    const auto& dev_info = GetCachedDeviceInfo(gpu);
    const cudaDeviceProp& prop = dev_info.prop;
    if (!CooperativeFFTDeviceSupported(prop)) return false;
    const uint32_t max_count = is_lvl02
        ? uint32_t(2 * prop.multiProcessorCount / LowGroups)
        : uint32_t(prop.multiProcessorCount / LowGroups);
    if (count > max_count) return false;
    if (!dev_info.mem_pools_supported ||
        gpu >= static_cast<int>(cooperative_scratch_pools.size()) ||
        !cooperative_scratch_pools[gpu])
        return false;

    const bool use_high = count <= uint32_t(prop.multiProcessorCount / HighGroups);
    const int groups = use_high ? HighGroups : LowGroups;
    const size_t scratch_per_sample = use_high
        ? CoopFFTScratchBytes<brP, HighGroups>()
        : CoopFFTScratchBytes<brP, LowGroups>();
    const void* kernel = use_high
        ? reinterpret_cast<const void*>(
              &CooperativeFFTNandBatchKernel<brP, iksP, Public, HighGroups>)
        : reinterpret_cast<const void*>(
              &CooperativeFFTNandBatchKernel<brP, iksP, Public, LowGroups>);
    constexpr size_t shared_bytes = is_lvl02 ? 32768 : 16384;
    ConfigureGateSharedMemory(kernel, shared_bytes, gpu);
    const int active =
        GetCachedMaxActiveBlocks(kernel, CoopFFTThreads, shared_bytes, gpu);
    if (active == 0 || count > uint32_t(active * prop.multiProcessorCount / groups))
        return false;

    unsigned char* workspace = nullptr;
    CuSafeCall(cudaMallocFromPoolAsync(&workspace,
        size_t(count) * scratch_per_sample,
        cooperative_scratch_pools[gpu], stream));
    const double2* bk = is_lvl02 ? bk_ntts_lvl02[gpu] : bk_ntts[gpu];
    const typename iksP::targetP::T* ksk =
        is_lvl02 ? ksk_devs_lvl20[gpu] : ksk_devs[gpu];
    auto ntt = [&]() {
        if constexpr (is_lvl02) return *ntt_handlers_lvl02[gpu];
        else return *ntt_handlers[gpu];
    }();
    void* args[] = {&out, &out_stride, &in0, &in0_stride, &in1, &in1_stride,
                    &bk, &ksk, &ntt, &workspace};
    const auto launch = cudaLaunchCooperativeKernel(
        kernel, dim3(groups * count), dim3(CoopFFTThreads), args,
        shared_bytes, stream);
    const auto release = cudaFreeAsync(workspace, stream);
    CuSafeCall(launch);
    CuSafeCall(release);
    return true;
}

template <class brP, class iksP, bool Public>
bool TryPaired2xFFTNandBatch(
    std::conditional_t<Public, typename brP::domainP::T, typename brP::targetP::T>* out,
    size_t out_stride,
    const std::conditional_t<Public, typename brP::domainP::T, typename brP::targetP::T>* in0,
    size_t in0_stride,
    const std::conditional_t<Public, typename brP::domainP::T, typename brP::targetP::T>* in1,
    size_t in1_stride,
    uint32_t count, cudaStream_t stream, int gpu)
{
    using targetP = typename brP::targetP;
    constexpr bool is_lvl02 = std::is_same_v<brP, TFHEpp::lvl02param>;
    const cudaDeviceProp& prop = GetCachedDeviceInfo(gpu).prop;
    // Require enough paired CTAs to fill >= 1.5 blocks/SM (e.g., count >= 324
    // on A100, so 432 gates launches 216 CTAs = 2 full blocks/SM).
    if (count < uint32_t(3 * prop.multiProcessorCount)) return false;
    // Guard cross-CTA forward overlap.
    const bool forward_overlap =
        (out > in0 && out < in0 + size_t(count) * in0_stride) ||
        (out > in1 && out < in1 + size_t(count) * in1_stride);
    if (forward_overlap) return false;

    constexpr size_t shared_bytes =
        targetP::n * sizeof(double2) +
        2 * (targetP::k + 1) * targetP::n * sizeof(typename targetP::T);
    ConfigureGateSharedMemory(NandBootstrapBatch2xFFTKernel<brP, iksP, Public>,
                              shared_bytes, gpu);
    const double2* bk = is_lvl02 ? bk_ntts_lvl02[gpu] : bk_ntts[gpu];
    const typename iksP::targetP::T* ksk =
        is_lvl02 ? ksk_devs_lvl20[gpu] : ksk_devs[gpu];
    auto ntt = [&]() {
        if constexpr (is_lvl02) return *ntt_handlers_lvl02[gpu];
        else return *ntt_handlers[gpu];
    }();
    const uint32_t grid_ctas = (count + 1) / 2;
    NandBootstrapBatch2xFFTKernel<brP, iksP, Public>
        <<<grid_ctas, CoopFFTThreads, shared_bytes, stream>>>(
            out, out_stride, in0, in0_stride, in1, in1_stride, count,
            bk, ksk, ntt);
    CuCheckError();
    return true;
}

template <class DomP>
__device__ __forceinline__ void DecodeBinaryGateCoeffs(
    uint8_t kind, int& ca, int& cb, typename DomP::T& offset)
{
    using T = typename DomP::T;
    constexpr T mu = DomP::μ;
    switch (static_cast<GateOpKind>(kind)) {
    case GateOpKind::AND:   ca =  1; cb =  1; offset = static_cast<T>(-mu); break;
    case GateOpKind::NAND:  ca = -1; cb = -1; offset = mu; break;
    case GateOpKind::ANDYN: ca =  1; cb = -1; offset = static_cast<T>(-mu); break;
    case GateOpKind::ANDNY: ca = -1; cb =  1; offset = static_cast<T>(-mu); break;
    case GateOpKind::OR:    ca =  1; cb =  1; offset = mu; break;
    case GateOpKind::NOR:   ca = -1; cb = -1; offset = static_cast<T>(-mu); break;
    case GateOpKind::ORYN:  ca =  1; cb = -1; offset = mu; break;
    case GateOpKind::ORNY:  ca = -1; cb =  1; offset = mu; break;
    case GateOpKind::XOR:   ca =  2; cb =  2; offset = static_cast<T>(2 * mu); break;
    case GateOpKind::XNOR:  ca = -2; cb = -2; offset = static_cast<T>(-2 * mu); break;
    default:                ca = -1; cb = -1; offset = mu; break;
    }
}

template <class brP, class iksP, bool Public>
__device__ __forceinline__ void PrepareMixedLwe(
    typename brP::domainP::T* lwe,
    const std::conditional_t<Public, typename brP::domainP::T, typename brP::targetP::T>* in0,
    const std::conditional_t<Public, typename brP::domainP::T, typename brP::targetP::T>* in1,
    int ca, int cb,
    std::conditional_t<Public, typename brP::domainP::T, typename iksP::domainP::T> offset,
    const typename iksP::targetP::T* ksk,
    void* scratch_rows)
{
    const uint32_t tid = threadIdx.x;
    if constexpr (Public) {
        using DomT = typename brP::domainP::T;
        const DomT ca_t = static_cast<DomT>(ca);
        const DomT cb_t = static_cast<DomT>(cb);
        for (uint32_t i = tid; i <= brP::domainP::n; i += CoopFFTThreads) {
            lwe[i] = ca_t * in0[i] + cb_t * in1[i] +
                     (i == brP::domainP::n ? offset : DomT{0});
        }
    } else {
        constexpr int first =
            use_subset_key_switch<iksP> ? (iksP::targetP::k * iksP::targetP::n) : 0;
        constexpr int count = iksP::domainP::k * iksP::domainP::n - first;
        constexpr size_t fft_bytes = (brP::targetP::n / 2) * sizeof(double2);
        if constexpr (sizeof(typename iksP::domainP::T) == 4 &&
                      size_t(count) * iksP::t * sizeof(uint32_t) <= fft_bytes) {
            IdentityKeySwitchPreAddPreparedRuntime<iksP>(
                lwe, in0, in1, ca, cb, offset, ksk,
                reinterpret_cast<uint32_t*>(scratch_rows));
        } else {
            IdentityKeySwitchPreAddRuntime<iksP>(
                lwe, in0, in1, ca, cb, offset, ksk);
        }
    }
}

// Cooperative multi-CTA GPU-FFT mixed binary + MUX/NMUX gate batch kernel.
// ops[0..num_binary-1] are binary gates; ops[num_binary..num_binary+num_mux-1]
// are MUX/NMUX gates (each mapped to 2 adjacent blind-rotation samples).
template <class brP, class iksP, bool Public, int Groups>
__global__ __launch_bounds__(CoopFFTThreads, 2)
void CooperativeFFTMixedGateBatchKernel(
    std::conditional_t<Public, typename brP::domainP::T, typename brP::targetP::T>* wire_out,
    size_t out_stride,
    const std::conditional_t<Public, typename brP::domainP::T, typename brP::targetP::T>* wire_in,
    size_t in_stride,
    const IndexedGateOp* ops,
    uint32_t num_binary,
    const double2* bk,
    const typename iksP::targetP::T* ksk,
    CuGPUFFTHandler<brP::targetP::n, sizeof(typename brP::targetP::T) * 8> ntt,
    unsigned char* scratch_base)
{
    using targetP = typename brP::targetP;
    using T = typename targetP::T;
    using DomT = typename brP::domainP::T;
    using PreP = std::conditional_t<Public, typename brP::domainP, typename iksP::domainP>;
    constexpr uint32_t N = targetP::n;
    constexpr uint32_t HALF_N = N >> 1;
    constexpr uint32_t QUARTER_N = N >> 2;
    constexpr uint32_t ROWS = BootstrappingTRGSWRows<targetP>;
    constexpr uint32_t ROWS_PER_GROUP = ROWS / Groups;
    constexpr size_t TRGSW_SIZE = size_t(ROWS) * (targetP::k + 1) * HALF_N;
    static_assert(N == 1024 && brP::domainP::ell == 2 && ROWS % Groups == 0);

    auto grid = cg::this_grid();
    const uint32_t tid = threadIdx.x;
    const uint32_t group = blockIdx.x % Groups;
    const uint32_t sample = blockIdx.x / Groups;
    const bool is_mux_sample = sample >= num_binary;
    const uint32_t op_idx = is_mux_sample
        ? (num_binary + ((sample - num_binary) >> 1))
        : sample;
    const uint32_t mux_branch = is_mux_sample ? ((sample - num_binary) & 1U) : 0U;

    const size_t sample_stride = CoopFFTScratchBytes<brP, Groups>();
    unsigned char* sample_scratch = scratch_base + size_t(sample) * sample_stride;
    auto* state = reinterpret_cast<T*>(sample_scratch);
    auto* partial = reinterpret_cast<double2*>(
        sample_scratch + (targetP::k + 1) * N * sizeof(T));
    auto* powers = reinterpret_cast<DomT*>(
        reinterpret_cast<unsigned char*>(partial) +
        size_t(Groups) * (targetP::k + 1) * HALF_N * sizeof(double2));

    extern __shared__ __align__(16) unsigned char dynamic_shared[];
    auto* sh_fft = reinterpret_cast<double2*>(dynamic_shared);
    __shared__ DomT lwe[brP::domainP::n + 1];

    const IndexedGateOp op = ops[op_idx];

    if (group == 0) {
        int ca, cb;
        typename PreP::T off;
        uint32_t idx_a, idx_b;
        if (!is_mux_sample) {
            DecodeBinaryGateCoeffs<PreP>(op.kind, ca, cb, off);
            idx_a = op.in0_idx;
            idx_b = op.in1_idx;
        } else if (mux_branch == 0) {
            ca = 1; cb = 1; off = static_cast<typename PreP::T>(-PreP::μ);
            idx_a = op.in0_idx;
            idx_b = op.in1_idx;
        } else {
            ca = -1; cb = 1; off = static_cast<typename PreP::T>(-PreP::μ);
            idx_a = op.in0_idx;
            idx_b = op.in2_idx;
        }
        PrepareMixedLwe<brP, iksP, Public>(
            lwe, wire_in + size_t(idx_a) * in_stride,
            wire_in + size_t(idx_b) * in_stride, ca, cb, off, ksk, dynamic_shared);
        __syncthreads();
        const auto correction = BlockBinaryModSwitchCorrection<brP>(lwe);
        constexpr DomT roundoffset =
            DomT{1} << (std::numeric_limits<DomT>::digits - 2 - targetP::nbit);
        const DomT corrected =
            lwe[brP::domainP::n] - correction / 2 + roundoffset;
        const uint32_t bar = 2 * N - modSwitchFromTorus<brP>(corrected);
        for (uint32_t i = tid; i < N; i += CoopFFTThreads) {
#pragma unroll
            for (int comp = 0; comp < targetP::k; ++comp)
                StoreGlobalCoherentT(state + comp * N + i, T{0});
            const T bval = (bar == 2 * N)
                               ? targetP::μ
                               : (((i < (bar & (N - 1))) ^ (bar >> targetP::nbit))
                                      ? static_cast<T>(-targetP::μ)
                                      : targetP::μ);
            StoreGlobalCoherentT(state + targetP::k * N + i, bval);
        }
        for (int i = tid; i < brP::domainP::n; i += CoopFFTThreads)
            powers[i] = modSwitchFromTorus<brP>(lwe[i] + roundoffset);
    }
    grid.sync();

    // Cache powers in shared memory (reusing lwe[]) to eliminate 630 volatile global loads/CTA.
    for (int i = tid; i < brP::domainP::n; i += CoopFFTThreads)
        lwe[i] = powers[i];
    __syncthreads();

    constexpr T total_offset =
        offsetgen<targetP>() +
        (T{1} << (std::numeric_limits<T>::digits - targetP::l * targetP::Bgbit - 1));
    constexpr uint32_t mask = targetP::Bg - 1;
    constexpr int32_t halfbase = targetP::Bg >> 1;
    constexpr double denorm =
        sizeof(T) == 4 ? 4294967296.0 : 18446744073709551616.0;
    const double2* const xai_fft =
        sizeof(T) == 4 ? block_xai_fft : block_xai_fft_lvl02;

    const double2 twist_lo = __ldg(&ntt.twist_[tid]);
    const double2 twist_hi = __ldg(&ntt.twist_[tid + QUARTER_N]);
    const double2 untwist_lo = __ldg(&ntt.untwist_[tid]);
    const double2 untwist_hi = __ldg(&ntt.untwist_[tid + QUARTER_N]);

    constexpr uint32_t REDUCE_STRIDE = Groups / (targetP::k + 1);
    const bool is_reducer = (group % REDUCE_STRIDE) == 0;
    const uint32_t reduce_out = group / REDUCE_STRIDE;

    constexpr uint32_t blocks = brP::domainP::n / brP::domainP::ell;
    for (uint32_t block = 0; block < blocks; ++block) {
        const uint32_t a0 = lwe[2 * block];
        const uint32_t a1 = lwe[2 * block + 1];
        const double2 x0_u = __ldg(&xai_fft[a0 * HALF_N + tid]);
        const double2 x1_u = __ldg(&xai_fft[a1 * HALF_N + tid]);
        const double2 x0_v = (a0 & 1U) ? double2{-x0_u.x - 2.0, -x0_u.y} : x0_u;
        const double2 x1_v = (a1 & 1U) ? double2{-x1_u.x - 2.0, -x1_u.y} : x1_u;
        const size_t block_bk_base = static_cast<size_t>(block * 2) * TRGSW_SIZE;

        double2 local_u[targetP::k + 1];
        double2 local_v[targetP::k + 1];
#pragma unroll
        for (int outp = 0; outp <= targetP::k; ++outp) {
            local_u[outp] = {0.0, 0.0};
            local_v[outp] = {0.0, 0.0};
        }

        const uint32_t first_row = group * ROWS_PER_GROUP;
        const uint32_t component = first_row / targetP::l;
        const T s0_raw = LoadGlobalCoherentT(state + component * N + tid);
        const T s1_raw = LoadGlobalCoherentT(state + component * N + tid + HALF_N);
        const T s2_raw = LoadGlobalCoherentT(state + component * N + tid + QUARTER_N);
        const T s3_raw = LoadGlobalCoherentT(state + component * N + tid + QUARTER_N + HALF_N);
        const T c0 = s0_raw + total_offset;
        const T c1 = s1_raw + total_offset;
        const T c2 = s2_raw + total_offset;
        const T c3 = s3_raw + total_offset;

        if constexpr (ROWS_PER_GROUP == 2 && sizeof(T) == 4) {
            // Pair both rows in the 16 KB sh_fft with parallel Radix-4 Stage 1+2 (zero idle warps).
            double2* const sh_fft0 = sh_fft;
            double2* const sh_fft1 = sh_fft + HALF_N;
            const uint32_t shift0 =
                std::numeric_limits<T>::digits - ((first_row % targetP::l) + 1) * targetP::Bgbit;
            const uint32_t shift1 =
                std::numeric_limits<T>::digits - (((first_row + 1) % targetP::l) + 1) * targetP::Bgbit;
            {
                const int32_t d0 = static_cast<int32_t>((c0 >> shift0) & mask) - halfbase;
                const int32_t d1 = static_cast<int32_t>((c1 >> shift0) & mask) - halfbase;
                const int32_t d2 = static_cast<int32_t>((c2 >> shift0) & mask) - halfbase;
                const int32_t d3 = static_cast<int32_t>((c3 >> shift0) & mask) - halfbase;
                const double2 tw0 = double2{double(d0), double(d1)} * twist_lo;
                const double2 tw1 = double2{double(d2), double(d3)} * twist_hi;
                sh_fft0[tid] = tw0 + tw1;
                sh_fft0[tid + QUARTER_N] = tw0 - tw1;
            }
            {
                const int32_t d0 = static_cast<int32_t>((c0 >> shift1) & mask) - halfbase;
                const int32_t d1 = static_cast<int32_t>((c1 >> shift1) & mask) - halfbase;
                const int32_t d2 = static_cast<int32_t>((c2 >> shift1) & mask) - halfbase;
                const int32_t d3 = static_cast<int32_t>((c3 >> shift1) & mask) - halfbase;
                const double2 tw0 = double2{double(d0), double(d1)} * twist_lo;
                const double2 tw1 = double2{double(d2), double(d3)} * twist_hi;
                sh_fft1[tid] = tw0 + tw1;
                sh_fft1[tid + QUARTER_N] = tw0 - tw1;
            }
            __syncthreads();
            double2 r0_u, r0_v, r1_u, r1_v;
            GPUFFTForward512PairToRegs(sh_fft0, sh_fft1, ntt.forward_root_, tid,
                                       r0_u, r0_v, r1_u, r1_v);
            auto accumRow = [&](uint32_t row, const double2& reg_u, const double2& reg_v) {
                const double2 u0 = reg_u * x0_u;
                const double2 u1 = reg_u * x1_u;
                const double2 v0 = reg_v * x0_v;
                const double2 v1 = reg_v * x1_v;
                const size_t row_base0 =
                    block_bk_base + (row * (targetP::k + 1)) * HALF_N + tid;
                const size_t row_base1 = row_base0 + TRGSW_SIZE;
#pragma unroll
                for (int outp = 0; outp <= targetP::k; ++outp) {
                    const double2 bk0_u = __ldg(bk + row_base0 + outp * HALF_N);
                    const double2 bk1_u = __ldg(bk + row_base1 + outp * HALF_N);
                    const double2 bk0_v = __ldg(bk + row_base0 + outp * HALF_N + QUARTER_N);
                    const double2 bk1_v = __ldg(bk + row_base1 + outp * HALF_N + QUARTER_N);
                    complex_madd(local_u[outp], u0, bk0_u);
                    complex_madd(local_u[outp], u1, bk1_u);
                    complex_madd(local_v[outp], v0, bk0_v);
                    complex_madd(local_v[outp], v1, bk1_v);
                }
            };
            accumRow(first_row, r0_u, r0_v);
            accumRow(first_row + 1, r1_u, r1_v);
        } else {
#pragma unroll 1
            for (uint32_t r = 0; r < ROWS_PER_GROUP; ++r) {
                const uint32_t row = first_row + r;
                const uint32_t digit = row % targetP::l;
                const uint32_t shift =
                    std::numeric_limits<T>::digits - (digit + 1) * targetP::Bgbit;
                const int32_t d0 = static_cast<int32_t>((c0 >> shift) & mask) - halfbase;
                const int32_t d1 = static_cast<int32_t>((c1 >> shift) & mask) - halfbase;
                const int32_t d2 = static_cast<int32_t>((c2 >> shift) & mask) - halfbase;
                const int32_t d3 = static_cast<int32_t>((c3 >> shift) & mask) - halfbase;

                const double2 tw0 = double2{double(d0), double(d1)} * twist_lo;
                const double2 tw1 = double2{double(d2), double(d3)} * twist_hi;
                sh_fft[tid] = tw0 + tw1;
                sh_fft[tid + QUARTER_N] = tw0 - tw1;
                __syncthreads();

                double2 reg_u, reg_v;
                GPUFFTForward512ToRegs(sh_fft, ntt.forward_root_, tid, reg_u, reg_v);

                const double2 u0 = reg_u * x0_u;
                const double2 u1 = reg_u * x1_u;
                const size_t row_base0 =
                    block_bk_base + (row * (targetP::k + 1)) * HALF_N + tid;
                const size_t row_base1 = row_base0 + TRGSW_SIZE;

                double2 bk0_u[targetP::k + 1], bk1_u[targetP::k + 1];
#pragma unroll
                for (int outp = 0; outp <= targetP::k; ++outp) {
                    bk0_u[outp] = __ldg(bk + row_base0 + outp * HALF_N);
                    bk1_u[outp] = __ldg(bk + row_base1 + outp * HALF_N);
                }
                const double2 v0 = reg_v * x0_v;
                const double2 v1 = reg_v * x1_v;
                double2 bk0_v[targetP::k + 1], bk1_v[targetP::k + 1];
#pragma unroll
                for (int outp = 0; outp <= targetP::k; ++outp) {
                    bk0_v[outp] = __ldg(bk + row_base0 + outp * HALF_N + QUARTER_N);
                    bk1_v[outp] = __ldg(bk + row_base1 + outp * HALF_N + QUARTER_N);
                }
#pragma unroll
                for (int outp = 0; outp <= targetP::k; ++outp) {
                    complex_madd(local_u[outp], u0, bk0_u[outp]);
                    complex_madd(local_u[outp], u1, bk1_u[outp]);
                    complex_madd(local_v[outp], v0, bk0_v[outp]);
                    complex_madd(local_v[outp], v1, bk1_v[outp]);
                }
                if constexpr (ROWS_PER_GROUP > 1) {
                    if (r + 1 < ROWS_PER_GROUP) __syncthreads();
                }
            }
        }

#pragma unroll
        for (int outp = 0; outp <= targetP::k; ++outp) {
            if (is_reducer && outp == static_cast<int>(reduce_out)) continue;
            const size_t p_idx = (group * (targetP::k + 1) + outp) * HALF_N + tid;
            StoreGlobalCoherentD2(partial + p_idx, local_u[outp]);
            StoreGlobalCoherentD2(partial + p_idx + QUARTER_N, local_v[outp]);
        }
        grid.sync();

        if (is_reducer) {
            double2 sum_u = local_u[reduce_out];
            double2 sum_v = local_v[reduce_out];
#pragma unroll
            for (int src = 0; src < Groups; ++src) {
                if (src == static_cast<int>(group)) continue;
                const size_t p_idx = (src * (targetP::k + 1) + reduce_out) * HALF_N + tid;
                sum_u += LoadGlobalCoherentD2(partial + p_idx);
                sum_v += LoadGlobalCoherentD2(partial + p_idx + QUARTER_N);
            }

            double2 out_lo, out_hi;
            GPUFFTInverse512FromRegs(sh_fft, ntt.inverse_root_, tid,
                                     sum_u, sum_v, out_lo, out_hi);
            const double2 val_lo = out_lo * untwist_lo;
            const double2 val_hi = out_hi * untwist_hi;

            T s0 = s0_raw;
            T s1 = s1_raw;
            T s2 = s2_raw;
            T s3 = s3_raw;
            if constexpr (sizeof(T) == 4) {
                s0 += static_cast<T>(static_cast<int32_t>(llrint(val_lo.x * denorm)));
                s1 += static_cast<T>(static_cast<int32_t>(llrint(val_lo.y * denorm)));
                s2 += static_cast<T>(static_cast<int32_t>(llrint(val_hi.x * denorm)));
                s3 += static_cast<T>(static_cast<int32_t>(llrint(val_hi.y * denorm)));
            } else {
                s0 += static_cast<T>(double_to_torus64(val_lo.x * denorm));
                s1 += static_cast<T>(double_to_torus64(val_lo.y * denorm));
                s2 += static_cast<T>(double_to_torus64(val_hi.x * denorm));
                s3 += static_cast<T>(double_to_torus64(val_hi.y * denorm));
            }
            StoreGlobalCoherentT(state + reduce_out * N + tid, s0);
            StoreGlobalCoherentT(state + reduce_out * N + tid + HALF_N, s1);
            StoreGlobalCoherentT(state + reduce_out * N + tid + QUARTER_N, s2);
            StoreGlobalCoherentT(state + reduce_out * N + tid + QUARTER_N + HALF_N, s3);
        }
        grid.sync();
    }

    if (group == 0 && (!is_mux_sample || mux_branch == 0)) {
        auto* work_t = reinterpret_cast<T*>(dynamic_shared);
        if (!is_mux_sample) {
            for (uint32_t i = tid; i < (targetP::k + 1) * N; i += CoopFFTThreads)
                work_t[i] = LoadGlobalCoherentT(state + i);
        } else {
            const auto* state1 = reinterpret_cast<const T*>(sample_scratch + sample_stride);
            const bool is_nmux = static_cast<GateOpKind>(op.kind) == GateOpKind::NMUX;
            if (!is_nmux) {
                for (uint32_t i = tid; i < (targetP::k + 1) * N; i += CoopFFTThreads)
                    work_t[i] = LoadGlobalCoherentT(state + i) + LoadGlobalCoherentT(state1 + i);
                if (tid == 0) work_t[targetP::k * N] += targetP::μ;
            } else {
                for (uint32_t i = tid; i < (targetP::k + 1) * N; i += CoopFFTThreads)
                    work_t[i] = -LoadGlobalCoherentT(state + i) - LoadGlobalCoherentT(state1 + i);
                if (tid == 0) work_t[targetP::k * N] -= targetP::μ;
            }
        }
        __syncthreads();
        auto* out_ptr = wire_out + size_t(op.out_idx) * out_stride;
        if constexpr (Public) {
            if constexpr (std::is_same_v<iksP, TFHEpp::lvl20param>) {
                KeySwitchPrepared16<iksP, CoopFFTThreads, true>(
                    out_ptr, work_t, ksk, reinterpret_cast<uint16_t*>(dynamic_shared));
            } else {
                KeySwitchPrepared32<iksP, CoopFFTThreads, true>(
                    out_ptr, work_t, ksk, reinterpret_cast<uint32_t*>(dynamic_shared));
            }
        } else {
            __SampleExtractIndex__<targetP, 0>(out_ptr, work_t);
        }
    }
}

// 2-BR-per-CTA GPU-FFT pure binary gate batch kernel (2 heterogeneous binary gates per CTA).
template <class brP, class iksP, bool Public>
__global__ __launch_bounds__(CoopFFTThreads, 2)
void BinaryGateBatch2xFFTKernel(
    std::conditional_t<Public, typename brP::domainP::T, typename brP::targetP::T>* wire_out,
    size_t out_stride,
    const std::conditional_t<Public, typename brP::domainP::T, typename brP::targetP::T>* wire_in,
    size_t in_stride,
    const IndexedGateOp* ops,
    uint32_t num_binary,
    const double2* bk,
    const typename iksP::targetP::T* ksk,
    CuGPUFFTHandler<brP::targetP::n, sizeof(typename brP::targetP::T) * 8> ntt)
{
    using targetP = typename brP::targetP;
    using T = typename targetP::T;
    using DomainT = typename brP::domainP::T;
    using PreP = std::conditional_t<Public, typename brP::domainP, typename iksP::domainP>;
    constexpr uint32_t N = targetP::n;
    constexpr uint32_t HALF_N = N >> 1;
    constexpr size_t trlwe_elems = (targetP::k + 1) * N;
    constexpr size_t fft_bytes = N * sizeof(double2);
    constexpr size_t trlwe_bytes = trlwe_elems * sizeof(T);

    extern __shared__ __align__(16) unsigned char dyn_sh[];
    double2* const sh_fft = reinterpret_cast<double2*>(dyn_sh);
    T* const trlwe0 = reinterpret_cast<T*>(dyn_sh + fft_bytes);
    T* const trlwe1 = reinterpret_cast<T*>(dyn_sh + fft_bytes + trlwe_bytes);
    __shared__ DomainT lwe0[brP::domainP::n + 1];
    __shared__ DomainT lwe1[brP::domainP::n + 1];
    __shared__ uint32_t sh_out0;
    __shared__ uint32_t sh_out1;
    __shared__ uint32_t sh_has_second;

    const uint32_t idx0 = blockIdx.x * 2;
    const uint32_t idx1 = idx0 + 1;
    const bool has_second = idx1 < num_binary;
    const IndexedGateOp op0 = ops[idx0];
    const IndexedGateOp op1 = has_second ? ops[idx1] : op0;
    if (threadIdx.x == 0) {
        sh_out0 = op0.out_idx;
        sh_out1 = op1.out_idx;
        sh_has_second = has_second ? 1u : 0u;
    }

    {
        int ca0, cb0;
        typename PreP::T off0;
        DecodeBinaryGateCoeffs<PreP>(op0.kind, ca0, cb0, off0);
        PrepareMixedLwe<brP, iksP, Public>(
            lwe0, wire_in + size_t(op0.in0_idx) * in_stride,
            wire_in + size_t(op0.in1_idx) * in_stride,
            ca0, cb0, off0, ksk, dyn_sh);
        __syncthreads();
        int ca1, cb1;
        typename PreP::T off1;
        DecodeBinaryGateCoeffs<PreP>(op1.kind, ca1, cb1, off1);
        PrepareMixedLwe<brP, iksP, Public>(
            lwe1, wire_in + size_t(op1.in0_idx) * in_stride,
            wire_in + size_t(op1.in1_idx) * in_stride,
            ca1, cb1, off1, ksk, dyn_sh);
    }
    __syncthreads();

    constexpr DomainT ms_roundoffset = DomainT{1} <<
        (std::numeric_limits<DomainT>::digits - 2 - targetP::nbit);
    {
        const auto corr0 = BlockBinaryModSwitchCorrection<brP>(lwe0);
        const uint32_t bar0 = 2 * N - modSwitchFromTorus<brP>(
            lwe0[brP::domainP::n] - corr0 / 2 + ms_roundoffset);
        RotatedTestVector<targetP>(trlwe0, bar0, targetP::μ);
        const auto corr1 = BlockBinaryModSwitchCorrection<brP>(lwe1);
        const uint32_t bar1 = 2 * N - modSwitchFromTorus<brP>(
            lwe1[brP::domainP::n] - corr1 / 2 + ms_roundoffset);
        RotatedTestVector<targetP>(trlwe1, bar1, targetP::μ);
    }

    constexpr uint32_t blocks = brP::domainP::n / brP::domainP::ell;
    for (uint32_t block = 0; block < blocks; ++block) {
        const uint32_t a0_g0 = modSwitchFromTorus<brP>(lwe0[2 * block] + ms_roundoffset);
        const uint32_t a1_g0 = modSwitchFromTorus<brP>(lwe0[2 * block + 1] + ms_roundoffset);
        const uint32_t a0_g1 = modSwitchFromTorus<brP>(lwe1[2 * block] + ms_roundoffset);
        const uint32_t a1_g1 = modSwitchFromTorus<brP>(lwe1[2 * block + 1] + ms_roundoffset);
        AccumulateBlockBinary256FFT2x<brP>(
            trlwe0, trlwe1, sh_fft, block,
            a0_g0, a1_g0, a0_g1, a1_g1, bk, ntt);
    }

    if constexpr (Public) {
        const uint32_t outs[2] = {sh_out0, sh_out1};
        T* const trlwes[2] = {trlwe0, trlwe1};
        const int n_out = sh_has_second ? 2 : 1;
#pragma unroll 1
        for (int s = 0; s < n_out; ++s) {
            if (s == 1) __syncthreads();
            auto* out_s = wire_out + size_t(outs[s]) * out_stride;
            if constexpr (std::is_same_v<iksP, TFHEpp::lvl20param>) {
                KeySwitchPrepared16<iksP, CoopFFTThreads, true>(
                    out_s, trlwes[s], ksk, reinterpret_cast<uint16_t*>(dyn_sh));
            } else {
                KeySwitchPrepared32<iksP, CoopFFTThreads, true>(
                    out_s, trlwes[s], ksk, reinterpret_cast<uint32_t*>(dyn_sh));
            }
        }
    } else {
        __SampleExtractIndex__<targetP, 0>(wire_out + size_t(sh_out0) * out_stride, trlwe0);
        if (sh_has_second) {
            __SampleExtractIndex__<targetP, 0>(
                wire_out + size_t(sh_out1) * out_stride, trlwe1);
        }
    }
}

// 2-BR-per-CTA GPU-FFT pure MUX/NMUX gate batch kernel (1 MUX/NMUX per CTA sharing BSK).
template <class brP, class iksP, bool Public>
__global__ __launch_bounds__(CoopFFTThreads, 2)
void MuxGateBatch2xFFTKernel(
    std::conditional_t<Public, typename brP::domainP::T, typename brP::targetP::T>* wire_out,
    size_t out_stride,
    const std::conditional_t<Public, typename brP::domainP::T, typename brP::targetP::T>* wire_in,
    size_t in_stride,
    const IndexedGateOp* mux_ops,
    const double2* bk,
    const typename iksP::targetP::T* ksk,
    CuGPUFFTHandler<brP::targetP::n, sizeof(typename brP::targetP::T) * 8> ntt)
{
    using targetP = typename brP::targetP;
    using T = typename targetP::T;
    using DomainT = typename brP::domainP::T;
    using PreP = std::conditional_t<Public, typename brP::domainP, typename iksP::domainP>;
    constexpr uint32_t N = targetP::n;
    constexpr uint32_t HALF_N = N >> 1;
    constexpr size_t trlwe_elems = (targetP::k + 1) * N;
    constexpr size_t fft_bytes = N * sizeof(double2);
    constexpr size_t trlwe_bytes = trlwe_elems * sizeof(T);
    const uint32_t tid = threadIdx.x;

    extern __shared__ __align__(16) unsigned char dyn_sh[];
    double2* const sh_fft = reinterpret_cast<double2*>(dyn_sh);
    T* const trlwe0 = reinterpret_cast<T*>(dyn_sh + fft_bytes);
    T* const trlwe1 = reinterpret_cast<T*>(dyn_sh + fft_bytes + trlwe_bytes);
    __shared__ DomainT lwe0[brP::domainP::n + 1];
    __shared__ DomainT lwe1[brP::domainP::n + 1];
    __shared__ uint32_t sh_out0;
    __shared__ uint32_t sh_is_nmux;

    {
        const IndexedGateOp op = mux_ops[blockIdx.x];
        if (tid == 0) {
            sh_out0 = op.out_idx;
            sh_is_nmux = (static_cast<GateOpKind>(op.kind) == GateOpKind::NMUX) ? 1u : 0u;
        }
        PrepareMixedLwe<brP, iksP, Public>(
            lwe0, wire_in + size_t(op.in0_idx) * in_stride,
            wire_in + size_t(op.in1_idx) * in_stride,
            1, 1, static_cast<typename PreP::T>(-PreP::μ), ksk, dyn_sh);
        __syncthreads();
        PrepareMixedLwe<brP, iksP, Public>(
            lwe1, wire_in + size_t(op.in0_idx) * in_stride,
            wire_in + size_t(op.in2_idx) * in_stride,
            -1, 1, static_cast<typename PreP::T>(-PreP::μ), ksk, dyn_sh);
    }
    __syncthreads();

    constexpr DomainT ms_roundoffset = DomainT{1} <<
        (std::numeric_limits<DomainT>::digits - 2 - targetP::nbit);
    {
        const auto corr0 = BlockBinaryModSwitchCorrection<brP>(lwe0);
        const uint32_t bar0 = 2 * N - modSwitchFromTorus<brP>(
            lwe0[brP::domainP::n] - corr0 / 2 + ms_roundoffset);
        RotatedTestVector<targetP>(trlwe0, bar0, targetP::μ);
        const auto corr1 = BlockBinaryModSwitchCorrection<brP>(lwe1);
        const uint32_t bar1 = 2 * N - modSwitchFromTorus<brP>(
            lwe1[brP::domainP::n] - corr1 / 2 + ms_roundoffset);
        RotatedTestVector<targetP>(trlwe1, bar1, targetP::μ);
    }

    constexpr uint32_t blocks = brP::domainP::n / brP::domainP::ell;
    for (uint32_t block = 0; block < blocks; ++block) {
        const uint32_t a0_g0 = modSwitchFromTorus<brP>(lwe0[2 * block] + ms_roundoffset);
        const uint32_t a1_g0 = modSwitchFromTorus<brP>(lwe0[2 * block + 1] + ms_roundoffset);
        const uint32_t a0_g1 = modSwitchFromTorus<brP>(lwe1[2 * block] + ms_roundoffset);
        const uint32_t a1_g1 = modSwitchFromTorus<brP>(lwe1[2 * block + 1] + ms_roundoffset);
        AccumulateBlockBinary256FFT2x<brP>(
            trlwe0, trlwe1, sh_fft, block,
            a0_g0, a1_g0, a0_g1, a1_g1, bk, ntt);
    }

    if (!sh_is_nmux) {
        for (uint32_t i = tid; i < trlwe_elems; i += CoopFFTThreads)
            trlwe0[i] += trlwe1[i];
        if (tid == 0) trlwe0[targetP::k * N] += targetP::μ;
    } else {
        for (uint32_t i = tid; i < trlwe_elems; i += CoopFFTThreads)
            trlwe0[i] = -trlwe0[i] - trlwe1[i];
        if (tid == 0) trlwe0[targetP::k * N] -= targetP::μ;
    }
    __syncthreads();
    auto* out0 = wire_out + size_t(sh_out0) * out_stride;
    if constexpr (Public) {
        if constexpr (std::is_same_v<iksP, TFHEpp::lvl20param>) {
            KeySwitchPrepared16<iksP, CoopFFTThreads, true>(
                out0, trlwe0, ksk, reinterpret_cast<uint16_t*>(dyn_sh));
        } else {
            KeySwitchPrepared32<iksP, CoopFFTThreads, true>(
                out0, trlwe0, ksk, reinterpret_cast<uint32_t*>(dyn_sh));
        }
    } else {
        __SampleExtractIndex__<targetP, 0>(out0, trlwe0);
    }
}

// 2-BR-per-CTA GPU-FFT mixed binary + MUX/NMUX gate batch kernel.
// Blocks [0..num_mux-1] each evaluate one MUX/NMUX (both branches sharing BSK);
// blocks [num_mux..] each evaluate a pair of heterogeneous binary gates sharing BSK.
template <class brP, class iksP, bool Public>
__global__ __launch_bounds__(CoopFFTThreads, 2)
void MixedGateBatch2xFFTKernel(
    std::conditional_t<Public, typename brP::domainP::T, typename brP::targetP::T>* wire_out,
    size_t out_stride,
    const std::conditional_t<Public, typename brP::domainP::T, typename brP::targetP::T>* wire_in,
    size_t in_stride,
    const IndexedGateOp* ops,
    uint32_t num_binary,
    uint32_t num_mux,
    const double2* bk,
    const typename iksP::targetP::T* ksk,
    CuGPUFFTHandler<brP::targetP::n, sizeof(typename brP::targetP::T) * 8> ntt)
{
    using targetP = typename brP::targetP;
    using T = typename targetP::T;
    using DomainT = typename brP::domainP::T;
    using PreP = std::conditional_t<Public, typename brP::domainP, typename iksP::domainP>;
    constexpr uint32_t N = targetP::n;
    constexpr uint32_t HALF_N = N >> 1;
    constexpr size_t trlwe_elems = (targetP::k + 1) * N;
    constexpr size_t fft_bytes = N * sizeof(double2);
    constexpr size_t trlwe_bytes = trlwe_elems * sizeof(T);

    const uint32_t tid = threadIdx.x;
    const bool is_mux = blockIdx.x < num_mux;

    extern __shared__ __align__(16) unsigned char dyn_sh[];
    double2* const sh_fft = reinterpret_cast<double2*>(dyn_sh);
    T* const trlwe0 = reinterpret_cast<T*>(dyn_sh + fft_bytes);
    T* const trlwe1 = reinterpret_cast<T*>(dyn_sh + fft_bytes + trlwe_bytes);
    __shared__ DomainT lwe0[brP::domainP::n + 1];
    __shared__ DomainT lwe1[brP::domainP::n + 1];
    __shared__ uint32_t sh_out0;
    __shared__ uint32_t sh_out1;
    __shared__ uint32_t sh_flags;  // bit 0: has_second, bit 1: is_nmux

    if (is_mux) {
        const IndexedGateOp op0 = ops[num_binary + blockIdx.x];
        if (tid == 0) {
            sh_out0 = op0.out_idx;
            sh_out1 = op0.out_idx;
            sh_flags = (static_cast<GateOpKind>(op0.kind) == GateOpKind::NMUX) ? 2u : 0u;
        }
        PrepareMixedLwe<brP, iksP, Public>(
            lwe0, wire_in + size_t(op0.in0_idx) * in_stride,
            wire_in + size_t(op0.in1_idx) * in_stride,
            1, 1, static_cast<typename PreP::T>(-PreP::μ), ksk, dyn_sh);
        __syncthreads();
        PrepareMixedLwe<brP, iksP, Public>(
            lwe1, wire_in + size_t(op0.in0_idx) * in_stride,
            wire_in + size_t(op0.in2_idx) * in_stride,
            -1, 1, static_cast<typename PreP::T>(-PreP::μ), ksk, dyn_sh);
    } else {
        const uint32_t pair = blockIdx.x - num_mux;
        const uint32_t idx0 = pair * 2;
        const uint32_t idx1 = idx0 + 1;
        const bool has_second = idx1 < num_binary;
        const IndexedGateOp op0 = ops[idx0];
        const IndexedGateOp op1 = has_second ? ops[idx1] : op0;
        if (tid == 0) {
            sh_out0 = op0.out_idx;
            sh_out1 = op1.out_idx;
            sh_flags = has_second ? 1u : 0u;
        }
        int ca0, cb0;
        typename PreP::T off0;
        DecodeBinaryGateCoeffs<PreP>(op0.kind, ca0, cb0, off0);
        PrepareMixedLwe<brP, iksP, Public>(
            lwe0, wire_in + size_t(op0.in0_idx) * in_stride,
            wire_in + size_t(op0.in1_idx) * in_stride,
            ca0, cb0, off0, ksk, dyn_sh);
        __syncthreads();
        int ca1, cb1;
        typename PreP::T off1;
        DecodeBinaryGateCoeffs<PreP>(op1.kind, ca1, cb1, off1);
        PrepareMixedLwe<brP, iksP, Public>(
            lwe1, wire_in + size_t(op1.in0_idx) * in_stride,
            wire_in + size_t(op1.in1_idx) * in_stride,
            ca1, cb1, off1, ksk, dyn_sh);
    }
    __syncthreads();

    constexpr DomainT ms_roundoffset = DomainT{1} <<
        (std::numeric_limits<DomainT>::digits - 2 - targetP::nbit);
    {
        const auto corr0 = BlockBinaryModSwitchCorrection<brP>(lwe0);
        const uint32_t bar0 = 2 * N - modSwitchFromTorus<brP>(
            lwe0[brP::domainP::n] - corr0 / 2 + ms_roundoffset);
        RotatedTestVector<targetP>(trlwe0, bar0, targetP::μ);
        const auto corr1 = BlockBinaryModSwitchCorrection<brP>(lwe1);
        const uint32_t bar1 = 2 * N - modSwitchFromTorus<brP>(
            lwe1[brP::domainP::n] - corr1 / 2 + ms_roundoffset);
        RotatedTestVector<targetP>(trlwe1, bar1, targetP::μ);
    }

    constexpr uint32_t blocks = brP::domainP::n / brP::domainP::ell;
    for (uint32_t block = 0; block < blocks; ++block) {
        const uint32_t a0_g0 = modSwitchFromTorus<brP>(lwe0[2 * block] + ms_roundoffset);
        const uint32_t a1_g0 = modSwitchFromTorus<brP>(lwe0[2 * block + 1] + ms_roundoffset);
        const uint32_t a0_g1 = modSwitchFromTorus<brP>(lwe1[2 * block] + ms_roundoffset);
        const uint32_t a1_g1 = modSwitchFromTorus<brP>(lwe1[2 * block + 1] + ms_roundoffset);
        AccumulateBlockBinary256FFT2x<brP>(
            trlwe0, trlwe1, sh_fft, block,
            a0_g0, a1_g0, a0_g1, a1_g1, bk, ntt);
    }

    if (is_mux) {
        if ((sh_flags & 2u) == 0u) {
            for (uint32_t i = tid; i < trlwe_elems; i += CoopFFTThreads)
                trlwe0[i] += trlwe1[i];
            if (tid == 0) trlwe0[targetP::k * N] += targetP::μ;
        } else {
            for (uint32_t i = tid; i < trlwe_elems; i += CoopFFTThreads)
                trlwe0[i] = -trlwe0[i] - trlwe1[i];
            if (tid == 0) trlwe0[targetP::k * N] -= targetP::μ;
        }
        __syncthreads();
    }

    if constexpr (Public) {
        const uint32_t outs[2] = {sh_out0, sh_out1};
        T* const trlwes[2] = {trlwe0, trlwe1};
        const int n_out = (!is_mux && (sh_flags & 1u)) ? 2 : 1;
#pragma unroll 1
        for (int s = 0; s < n_out; ++s) {
            if (s == 1) __syncthreads();
            auto* out_s = wire_out + size_t(outs[s]) * out_stride;
            if constexpr (std::is_same_v<iksP, TFHEpp::lvl20param>) {
                KeySwitchPrepared16<iksP, CoopFFTThreads, true>(
                    out_s, trlwes[s], ksk, reinterpret_cast<uint16_t*>(dyn_sh));
            } else {
                KeySwitchPrepared32<iksP, CoopFFTThreads, true>(
                    out_s, trlwes[s], ksk, reinterpret_cast<uint32_t*>(dyn_sh));
            }
        }
    } else {
        __SampleExtractIndex__<targetP, 0>(wire_out + size_t(sh_out0) * out_stride, trlwe0);
        if (!is_mux && (sh_flags & 1u)) {
            __SampleExtractIndex__<targetP, 0>(
                wire_out + size_t(sh_out1) * out_stride, trlwe1);
        }
    }
}

// 4-BR-per-CTA GPU-FFT mixed binary + MUX/NMUX gate batch kernel (lvl01 only).
// Blocks [0..num_mux_ctas-1] each evaluate up to 2 MUX/NMUX gates (4 BRs);
// blocks [num_mux_ctas..] each evaluate up to 4 binary gates (4 BRs).
// All 4 BRs in a CTA share one bootstrapping key load (4x BSK reuse).
template <bool Public>
__global__ __launch_bounds__(CoopFFTThreads, 1)
void MixedGateBatch4xFFTKernel(
    std::conditional_t<Public, TFHEpp::lvl0param::T, TFHEpp::lvl1param::T>* wire_out,
    size_t out_stride,
    const std::conditional_t<Public, TFHEpp::lvl0param::T, TFHEpp::lvl1param::T>* wire_in,
    size_t in_stride,
    const IndexedGateOp* ops,
    uint32_t num_binary,
    uint32_t num_mux,
    const double2* bk,
    const TFHEpp::lvl0param::T* ksk,
    CuGPUFFTHandler<TFHEpp::lvl1param::n, 32> ntt)
{
    using brP = TFHEpp::lvl01param;
    using iksP = TFHEpp::lvl10param;
    using targetP = TFHEpp::lvl1param;
    using T = targetP::T;
    using DomainT = brP::domainP::T;
    using PreP = std::conditional_t<Public, brP::domainP, iksP::domainP>;
    constexpr uint32_t N = targetP::n;
    constexpr size_t trlwe_elems = 2 * N;
    constexpr size_t fft_bytes = N * sizeof(double2);
    constexpr size_t trlwe_bytes = trlwe_elems * sizeof(T);

    const uint32_t tid = threadIdx.x;
    const uint32_t num_mux_ctas = (num_mux + 1U) >> 1;
    const bool is_mux = blockIdx.x < num_mux_ctas;

    extern __shared__ __align__(16) unsigned char dyn_sh[];
    double2* const sh_fft = reinterpret_cast<double2*>(dyn_sh);
    T* const trlwe0 = reinterpret_cast<T*>(dyn_sh + fft_bytes);
    T* const trlwe1 = reinterpret_cast<T*>(dyn_sh + fft_bytes + trlwe_bytes);
    T* const trlwe2 = reinterpret_cast<T*>(dyn_sh + fft_bytes + 2 * trlwe_bytes);
    T* const trlwe3 = reinterpret_cast<T*>(dyn_sh + fft_bytes + 3 * trlwe_bytes);
    __shared__ DomainT lwe0[brP::domainP::n + 1];
    __shared__ DomainT lwe1[brP::domainP::n + 1];
    __shared__ DomainT lwe2[brP::domainP::n + 1];
    __shared__ DomainT lwe3[brP::domainP::n + 1];
    __shared__ uint32_t sh_out[4];
    __shared__ uint32_t sh_count;
    __shared__ uint32_t sh_nmux_mask;

    if (is_mux) {
        const uint32_t m0 = blockIdx.x * 2U;
        const uint32_t m1 = m0 + 1U;
        const bool has_m1 = m1 < num_mux;
        const IndexedGateOp op0 = ops[num_binary + m0];
        const IndexedGateOp op1 = has_m1 ? ops[num_binary + m1] : op0;
        if (tid == 0) {
            sh_out[0] = op0.out_idx;
            sh_out[1] = op1.out_idx;
            sh_count = has_m1 ? 2U : 1U;
            sh_nmux_mask =
                ((static_cast<GateOpKind>(op0.kind) == GateOpKind::NMUX) ? 1U : 0U) |
                ((static_cast<GateOpKind>(op1.kind) == GateOpKind::NMUX) ? 2U : 0U);
        }
        PrepareMixedLwe<brP, iksP, Public>(
            lwe0, wire_in + size_t(op0.in0_idx) * in_stride,
            wire_in + size_t(op0.in1_idx) * in_stride,
            1, 1, static_cast<typename PreP::T>(-PreP::μ), ksk, dyn_sh);
        __syncthreads();
        PrepareMixedLwe<brP, iksP, Public>(
            lwe1, wire_in + size_t(op0.in0_idx) * in_stride,
            wire_in + size_t(op0.in2_idx) * in_stride,
            -1, 1, static_cast<typename PreP::T>(-PreP::μ), ksk, dyn_sh);
        __syncthreads();
        PrepareMixedLwe<brP, iksP, Public>(
            lwe2, wire_in + size_t(op1.in0_idx) * in_stride,
            wire_in + size_t(op1.in1_idx) * in_stride,
            1, 1, static_cast<typename PreP::T>(-PreP::μ), ksk, dyn_sh);
        __syncthreads();
        PrepareMixedLwe<brP, iksP, Public>(
            lwe3, wire_in + size_t(op1.in0_idx) * in_stride,
            wire_in + size_t(op1.in2_idx) * in_stride,
            -1, 1, static_cast<typename PreP::T>(-PreP::μ), ksk, dyn_sh);
    } else {
        const uint32_t base = (blockIdx.x - num_mux_ctas) * 4U;
        const uint32_t valid = (num_binary - base < 4U) ? (num_binary - base) : 4U;
        const IndexedGateOp op0 = ops[base];
        const IndexedGateOp op1 = (valid > 1U) ? ops[base + 1U] : op0;
        const IndexedGateOp op2 = (valid > 2U) ? ops[base + 2U] : op0;
        const IndexedGateOp op3 = (valid > 3U) ? ops[base + 3U] : op0;
        if (tid == 0) {
            sh_out[0] = op0.out_idx;
            sh_out[1] = op1.out_idx;
            sh_out[2] = op2.out_idx;
            sh_out[3] = op3.out_idx;
            sh_count = valid;
            sh_nmux_mask = 0U;
        }
        auto prepBin = [&](DomainT* dst, const IndexedGateOp& op) {
            int ca, cb;
            typename PreP::T off;
            DecodeBinaryGateCoeffs<PreP>(op.kind, ca, cb, off);
            PrepareMixedLwe<brP, iksP, Public>(
                dst, wire_in + size_t(op.in0_idx) * in_stride,
                wire_in + size_t(op.in1_idx) * in_stride,
                ca, cb, off, ksk, dyn_sh);
        };
        prepBin(lwe0, op0); __syncthreads();
        prepBin(lwe1, op1); __syncthreads();
        prepBin(lwe2, op2); __syncthreads();
        prepBin(lwe3, op3);
    }
    __syncthreads();

    constexpr DomainT ms_roundoffset = DomainT{1} <<
        (std::numeric_limits<DomainT>::digits - 2 - targetP::nbit);
    {
        auto initTv = [&](T* dst, const DomainT* lwe) {
            const auto corr = BlockBinaryModSwitchCorrection<brP>(lwe);
            const uint32_t bar = 2 * N - modSwitchFromTorus<brP>(
                lwe[brP::domainP::n] - corr / 2 + ms_roundoffset);
            RotatedTestVector<targetP>(dst, bar, targetP::μ);
        };
        initTv(trlwe0, lwe0);
        initTv(trlwe1, lwe1);
        initTv(trlwe2, lwe2);
        initTv(trlwe3, lwe3);
    }

    constexpr uint32_t blocks = brP::domainP::n / brP::domainP::ell;
    for (uint32_t block = 0; block < blocks; ++block) {
        const uint32_t a0_0 = modSwitchFromTorus<brP>(lwe0[2 * block] + ms_roundoffset);
        const uint32_t a1_0 = modSwitchFromTorus<brP>(lwe0[2 * block + 1] + ms_roundoffset);
        const uint32_t a0_1 = modSwitchFromTorus<brP>(lwe1[2 * block] + ms_roundoffset);
        const uint32_t a1_1 = modSwitchFromTorus<brP>(lwe1[2 * block + 1] + ms_roundoffset);
        const uint32_t a0_2 = modSwitchFromTorus<brP>(lwe2[2 * block] + ms_roundoffset);
        const uint32_t a1_2 = modSwitchFromTorus<brP>(lwe2[2 * block + 1] + ms_roundoffset);
        const uint32_t a0_3 = modSwitchFromTorus<brP>(lwe3[2 * block] + ms_roundoffset);
        const uint32_t a1_3 = modSwitchFromTorus<brP>(lwe3[2 * block + 1] + ms_roundoffset);
        AccumulateBlockBinary256FFT4x<brP>(
            trlwe0, trlwe1, trlwe2, trlwe3, sh_fft, block,
            a0_0, a1_0, a0_1, a1_1, a0_2, a1_2, a0_3, a1_3, bk, ntt);
    }

    if (is_mux) {
        if ((sh_nmux_mask & 1U) == 0U) {
            for (uint32_t i = tid; i < trlwe_elems; i += CoopFFTThreads)
                trlwe0[i] += trlwe1[i];
            if (tid == 0) trlwe0[targetP::k * N] += targetP::μ;
        } else {
            for (uint32_t i = tid; i < trlwe_elems; i += CoopFFTThreads)
                trlwe0[i] = -trlwe0[i] - trlwe1[i];
            if (tid == 0) trlwe0[targetP::k * N] -= targetP::μ;
        }
        if (sh_count > 1U) {
            if ((sh_nmux_mask & 2U) == 0U) {
                for (uint32_t i = tid; i < trlwe_elems; i += CoopFFTThreads)
                    trlwe2[i] += trlwe3[i];
                if (tid == 0) trlwe2[targetP::k * N] += targetP::μ;
            } else {
                for (uint32_t i = tid; i < trlwe_elems; i += CoopFFTThreads)
                    trlwe2[i] = -trlwe2[i] - trlwe3[i];
                if (tid == 0) trlwe2[targetP::k * N] -= targetP::μ;
            }
        }
        __syncthreads();
    }

    T* const out_trlwes[4] = {
        trlwe0, is_mux ? trlwe2 : trlwe1, trlwe2, trlwe3
    };
    const uint32_t n_out = sh_count;
    if constexpr (Public) {
#pragma unroll 1
        for (uint32_t s = 0; s < n_out; ++s) {
            if (s > 0U) __syncthreads();
            auto* out_s = wire_out + size_t(sh_out[s]) * out_stride;
            KeySwitchPrepared32<iksP, CoopFFTThreads, true>(
                out_s, out_trlwes[s], ksk, reinterpret_cast<uint32_t*>(dyn_sh));
        }
    } else {
#pragma unroll 1
        for (uint32_t s = 0; s < n_out; ++s) {
            __SampleExtractIndex__<targetP, 0>(
                wire_out + size_t(sh_out[s]) * out_stride, out_trlwes[s]);
        }
    }
}

// 1-gate-per-CTA 256-thread GPU-FFT heterogeneous binary gate batch kernel.
// Optimal on A100 for medium binary-only batches (28..108 gates, <= 1 SM wave).
template <class brP, class iksP, bool Public>
__global__ __launch_bounds__(CoopFFTThreads, 2)
void BinaryGateBatch1xFFTKernel(
    std::conditional_t<Public, typename brP::domainP::T, typename brP::targetP::T>* wire_out,
    size_t out_stride,
    const std::conditional_t<Public, typename brP::domainP::T, typename brP::targetP::T>* wire_in,
    size_t in_stride,
    const IndexedGateOp* ops,
    const double2* bk,
    const typename iksP::targetP::T* ksk,
    CuGPUFFTHandler<brP::targetP::n, sizeof(typename brP::targetP::T) * 8> ntt)
{
    using targetP = typename brP::targetP;
    using T = typename targetP::T;
    using DomainT = typename brP::domainP::T;
    using PreP = std::conditional_t<Public, typename brP::domainP, typename iksP::domainP>;
    constexpr uint32_t N = targetP::n;
    constexpr uint32_t HALF_N = N >> 1;
    constexpr size_t fft_bytes = HALF_N * sizeof(double2);

    extern __shared__ __align__(16) unsigned char dyn_sh[];
    double2* const sh_fft = reinterpret_cast<double2*>(dyn_sh);
    T* const trlwe = reinterpret_cast<T*>(dyn_sh + fft_bytes);
    __shared__ DomainT lwe[brP::domainP::n + 1];

    const IndexedGateOp op = ops[blockIdx.x];
    int ca, cb;
    typename PreP::T off;
    DecodeBinaryGateCoeffs<PreP>(op.kind, ca, cb, off);
    PrepareMixedLwe<brP, iksP, Public>(
        lwe, wire_in + size_t(op.in0_idx) * in_stride,
        wire_in + size_t(op.in1_idx) * in_stride,
        ca, cb, off, ksk, dyn_sh);
    __syncthreads();

    constexpr DomainT ms_roundoffset = DomainT{1} <<
        (std::numeric_limits<DomainT>::digits - 2 - targetP::nbit);
    const auto corr = BlockBinaryModSwitchCorrection<brP>(lwe);
    const uint32_t bar = 2 * N - modSwitchFromTorus<brP>(
        lwe[brP::domainP::n] - corr / 2 + ms_roundoffset);
    RotatedTestVector<targetP>(trlwe, bar, targetP::μ);

    constexpr uint32_t blocks = brP::domainP::n / brP::domainP::ell;
    for (uint32_t block = 0; block < blocks; ++block) {
        const uint32_t a0 = modSwitchFromTorus<brP>(lwe[2 * block] + ms_roundoffset);
        const uint32_t a1 = modSwitchFromTorus<brP>(lwe[2 * block + 1] + ms_roundoffset);
        AccumulateBlockBinary256FFT<brP>(trlwe, sh_fft, block, a0, a1, bk, ntt);
    }

    auto* out = wire_out + size_t(op.out_idx) * out_stride;
    if constexpr (Public) {
        if constexpr (std::is_same_v<iksP, TFHEpp::lvl20param>) {
            KeySwitchPrepared16<iksP, CoopFFTThreads, true>(
                out, trlwe, ksk, reinterpret_cast<uint16_t*>(dyn_sh));
        } else {
            KeySwitchPrepared32<iksP, CoopFFTThreads, true>(
                out, trlwe, ksk, reinterpret_cast<uint32_t*>(dyn_sh));
        }
    } else {
        __SampleExtractIndex__<targetP, 0>(out, trlwe);
    }
}

// Scalar fused-2x-BR MUX / NMUX kernel: runs both blind rotations simultaneously
// in one CTA sharing every BSK load. Safe for any in-place output aliasing.
template <class brP, class iksP, bool Public, bool Negated>
__global__ __launch_bounds__(CoopFFTThreads, 2)
void ScalarMux2xFFTKernel(
    std::conditional_t<Public, typename brP::domainP::T, typename brP::targetP::T>* out,
    const std::conditional_t<Public, typename brP::domainP::T, typename brP::targetP::T>* inc,
    const std::conditional_t<Public, typename brP::domainP::T, typename brP::targetP::T>* in1,
    const std::conditional_t<Public, typename brP::domainP::T, typename brP::targetP::T>* in0,
    const double2* bk,
    const typename iksP::targetP::T* ksk,
    CuGPUFFTHandler<brP::targetP::n, sizeof(typename brP::targetP::T) * 8> ntt)
{
    using targetP = typename brP::targetP;
    using T = typename targetP::T;
    using DomainT = typename brP::domainP::T;
    using PreP = std::conditional_t<Public, typename brP::domainP, typename iksP::domainP>;
    constexpr uint32_t N = targetP::n;
    constexpr uint32_t HALF_N = N >> 1;
    constexpr size_t trlwe_elems = (targetP::k + 1) * N;
    constexpr size_t fft_bytes = N * sizeof(double2);
    constexpr size_t trlwe_bytes = trlwe_elems * sizeof(T);
    const uint32_t tid = threadIdx.x;

    extern __shared__ __align__(16) unsigned char dyn_sh[];
    double2* const sh_fft = reinterpret_cast<double2*>(dyn_sh);
    T* const trlwe0 = reinterpret_cast<T*>(dyn_sh + fft_bytes);
    T* const trlwe1 = reinterpret_cast<T*>(dyn_sh + fft_bytes + trlwe_bytes);
    __shared__ DomainT lwe0[brP::domainP::n + 1];
    __shared__ DomainT lwe1[brP::domainP::n + 1];

    PrepareMixedLwe<brP, iksP, Public>(
        lwe0, inc, in1, 1, 1, static_cast<typename PreP::T>(-PreP::μ), ksk, dyn_sh);
    __syncthreads();
    PrepareMixedLwe<brP, iksP, Public>(
        lwe1, inc, in0, -1, 1, static_cast<typename PreP::T>(-PreP::μ), ksk, dyn_sh);
    __syncthreads();

    constexpr DomainT ms_roundoffset = DomainT{1} <<
        (std::numeric_limits<DomainT>::digits - 2 - targetP::nbit);
    const auto corr0 = BlockBinaryModSwitchCorrection<brP>(lwe0);
    const uint32_t bar0 = 2 * N - modSwitchFromTorus<brP>(
        lwe0[brP::domainP::n] - corr0 / 2 + ms_roundoffset);
    RotatedTestVector<targetP>(trlwe0, bar0, targetP::μ);
    const auto corr1 = BlockBinaryModSwitchCorrection<brP>(lwe1);
    const uint32_t bar1 = 2 * N - modSwitchFromTorus<brP>(
        lwe1[brP::domainP::n] - corr1 / 2 + ms_roundoffset);
    RotatedTestVector<targetP>(trlwe1, bar1, targetP::μ);

    constexpr uint32_t blocks = brP::domainP::n / brP::domainP::ell;
    for (uint32_t block = 0; block < blocks; ++block) {
        const uint32_t a0_g0 = modSwitchFromTorus<brP>(lwe0[2 * block] + ms_roundoffset);
        const uint32_t a1_g0 = modSwitchFromTorus<brP>(lwe0[2 * block + 1] + ms_roundoffset);
        const uint32_t a0_g1 = modSwitchFromTorus<brP>(lwe1[2 * block] + ms_roundoffset);
        const uint32_t a1_g1 = modSwitchFromTorus<brP>(lwe1[2 * block + 1] + ms_roundoffset);
        AccumulateBlockBinary256FFT2x<brP>(
            trlwe0, trlwe1, sh_fft, block,
            a0_g0, a1_g0, a0_g1, a1_g1, bk, ntt);
    }

    if constexpr (!Negated) {
        for (uint32_t i = tid; i < trlwe_elems; i += CoopFFTThreads)
            trlwe0[i] += trlwe1[i];
        if (tid == 0) trlwe0[targetP::k * N] += targetP::μ;
    } else {
        for (uint32_t i = tid; i < trlwe_elems; i += CoopFFTThreads)
            trlwe0[i] = -trlwe0[i] - trlwe1[i];
        if (tid == 0) trlwe0[targetP::k * N] -= targetP::μ;
    }
    __syncthreads();
    if constexpr (Public) {
        if constexpr (std::is_same_v<iksP, TFHEpp::lvl20param>) {
            KeySwitchPrepared16<iksP, CoopFFTThreads, true>(
                out, trlwe0, ksk, reinterpret_cast<uint16_t*>(dyn_sh));
        } else {
            KeySwitchPrepared32<iksP, CoopFFTThreads, true>(
                out, trlwe0, ksk, reinterpret_cast<uint32_t*>(dyn_sh));
        }
    } else {
        __SampleExtractIndex__<targetP, 0>(out, trlwe0);
    }
}

template <class brP, class iksP, bool Public>
bool TryCooperativeFFTMixedGateBatch(
    std::conditional_t<Public, typename brP::domainP::T, typename brP::targetP::T>* wire_out,
    size_t out_stride,
    const std::conditional_t<Public, typename brP::domainP::T, typename brP::targetP::T>* wire_in,
    size_t in_stride,
    const IndexedGateOp* d_ops, uint32_t num_binary, uint32_t num_mux,
    cudaStream_t stream, int gpu)
{
    constexpr bool is_lvl02 = std::is_same_v<brP, TFHEpp::lvl02param>;
    constexpr int HighGroups = is_lvl02 ? 9 : 8;
    constexpr int LowGroups = is_lvl02 ? 3 : 4;
    const uint32_t total_br = num_binary + 2 * num_mux;
    if (total_br == 0) return true;
    const auto& dev_info = GetCachedDeviceInfo(gpu);
    const cudaDeviceProp& prop = dev_info.prop;
    if (!CooperativeFFTDeviceSupported(prop)) return false;
    const uint32_t max_br = is_lvl02
        ? uint32_t(2 * prop.multiProcessorCount / LowGroups)
        : uint32_t(prop.multiProcessorCount / LowGroups);
    if (total_br > max_br) return false;
    if (!dev_info.mem_pools_supported ||
        gpu >= static_cast<int>(cooperative_scratch_pools.size()) ||
        !cooperative_scratch_pools[gpu])
        return false;

    const bool use_high = total_br <= uint32_t(prop.multiProcessorCount / HighGroups);
    const int groups = use_high ? HighGroups : LowGroups;
    const size_t scratch_per_sample = use_high
        ? CoopFFTScratchBytes<brP, HighGroups>()
        : CoopFFTScratchBytes<brP, LowGroups>();
    const void* kernel = use_high
        ? reinterpret_cast<const void*>(
              &CooperativeFFTMixedGateBatchKernel<brP, iksP, Public, HighGroups>)
        : reinterpret_cast<const void*>(
              &CooperativeFFTMixedGateBatchKernel<brP, iksP, Public, LowGroups>);
    constexpr size_t shared_bytes = is_lvl02 ? 32768 : 16384;
    ConfigureGateSharedMemory(kernel, shared_bytes, gpu);
    const int active =
        GetCachedMaxActiveBlocks(kernel, CoopFFTThreads, shared_bytes, gpu);
    if (active == 0 || total_br > uint32_t(active * prop.multiProcessorCount / groups))
        return false;

    unsigned char* workspace = nullptr;
    CuSafeCall(cudaMallocFromPoolAsync(&workspace,
        size_t(total_br) * scratch_per_sample,
        cooperative_scratch_pools[gpu], stream));
    const double2* bk = is_lvl02 ? bk_ntts_lvl02[gpu] : bk_ntts[gpu];
    const typename iksP::targetP::T* ksk =
        is_lvl02 ? ksk_devs_lvl20[gpu] : ksk_devs[gpu];
    auto ntt = [&]() {
        if constexpr (is_lvl02) return *ntt_handlers_lvl02[gpu];
        else return *ntt_handlers[gpu];
    }();
    void* args[] = {&wire_out, &out_stride, &wire_in, &in_stride,
                    &d_ops, &num_binary, &bk, &ksk, &ntt, &workspace};
    const auto launch = cudaLaunchCooperativeKernel(
        kernel, dim3(groups * total_br), dim3(CoopFFTThreads), args,
        shared_bytes, stream);
    const auto release = cudaFreeAsync(workspace, stream);
    CuSafeCall(launch);
    CuSafeCall(release);
    return true;
}

// Batched lvl0 TLWE -> lvl2 TRLWE ManyLUT blind rotation for CircuitBootstrapping
// producing lvl1param gadget rows (num_out = lvl1param::l, Bgbit = lvl1param::Bgbit).
template <int Groups>
__global__ __launch_bounds__(CoopFFTThreads, 2)
void CooperativeFFTLvl02ManyLUTBatchKernel(
    TFHEpp::lvl2param::T* out_base, size_t out_stride,
    const TFHEpp::lvl0param::T* in_base, size_t in_stride,
    const double2* bk,
    CuGPUFFTHandler<TFHEpp::lvl2param::n, 64> ntt,
    unsigned char* scratch_base)
{
    using brP = TFHEpp::lvl02param;
    using targetP = TFHEpp::lvl2param;
    using cbOutP = TFHEpp::lvl1param;
    using T = targetP::T;
    using DomT = brP::domainP::T;
    constexpr uint32_t N = targetP::n;
    constexpr uint32_t HALF_N = N >> 1;
    constexpr uint32_t QUARTER_N = N >> 2;
    constexpr uint32_t ROWS = BootstrappingTRGSWRows<targetP>;
    constexpr uint32_t ROWS_PER_GROUP = ROWS / Groups;
    constexpr size_t TRGSW_SIZE = size_t(ROWS) * (targetP::k + 1) * HALF_N;
    static_assert(N == 1024 && targetP::k == 2 && brP::domainP::ell == 2 &&
                  ROWS % Groups == 0 && cbOutP::l == 4);

    auto grid = cg::this_grid();
    const uint32_t tid = threadIdx.x;
    const uint32_t group = blockIdx.x % Groups;
    const uint32_t sample = blockIdx.x / Groups;

    unsigned char* sample_scratch =
        scratch_base + size_t(sample) * CoopFFTScratchBytes<brP, Groups>();
    auto* state = reinterpret_cast<T*>(sample_scratch);
    auto* partial = reinterpret_cast<double2*>(
        sample_scratch + (targetP::k + 1) * N * sizeof(T));
    auto* powers = reinterpret_cast<DomT*>(
        reinterpret_cast<unsigned char*>(partial) +
        size_t(Groups) * (targetP::k + 1) * HALF_N * sizeof(double2));
    volatile DomT* power_read = powers;

    extern __shared__ __align__(16) unsigned char dynamic_shared[];
    auto* sh_fft = reinterpret_cast<double2*>(dynamic_shared);
    __shared__ DomT lwe[brP::domainP::n + 1];

    if (group == 0) {
        const DomT* in = in_base + size_t(sample) * in_stride;
        for (uint32_t i = tid; i <= brP::domainP::n; i += CoopFFTThreads)
            lwe[i] = in[i];
        __syncthreads();

        // Exact BRModSwitch<lvl02param, 4> with bitwidth = 2.
        constexpr uint32_t bitwidth = 2;
        constexpr uint32_t modulusbit = targetP::nbit + 1;
        constexpr uint32_t domDigits = std::numeric_limits<DomT>::digits;
        constexpr DomT roundoffset = DomT{1} << (domDigits - 1 - modulusbit + bitwidth);
        constexpr uint32_t shift_down = domDigits - modulusbit + bitwidth;
        constexpr uint32_t shift_up = domDigits - modulusbit;

        __shared__ int64_t sh_corr[CoopFFTThreads];
        int64_t local_c = 0;
        for (uint32_t i = tid; i < brP::domainP::n; i += CoopFFTThreads) {
            const DomT reduced = static_cast<DomT>(
                (static_cast<DomT>(lwe[i] + roundoffset) >> shift_down) << bitwidth);
            powers[i] = reduced;
            const DomT rounded = static_cast<DomT>(reduced << shift_up);
            local_c += static_cast<int64_t>(
                static_cast<std::make_signed_t<DomT>>(lwe[i] - rounded));
        }
        sh_corr[tid] = local_c;
        __syncthreads();
        for (uint32_t stride = CoopFFTThreads >> 1; stride > 0; stride >>= 1) {
            if (tid < stride) sh_corr[tid] += sh_corr[tid + stride];
            __syncthreads();
        }
        const int64_t total_c = sh_corr[0];
        const DomT b_adj = static_cast<DomT>(
            static_cast<int64_t>(lwe[brP::domainP::n]) - total_c / 2 + roundoffset);
        const uint32_t bar = 2 * N - ((static_cast<uint32_t>(b_adj) >> shift_down) << bitwidth);

        auto cbTv = [](uint32_t idx) -> T {
            const uint32_t j = idx & 3U;
            return T{1} << (63U - (j + 1U) * cbOutP::Bgbit);
        };
        for (uint32_t i = tid; i < N; i += CoopFFTThreads) {
            StoreGlobalCoherentT(state + i, T{0});
            StoreGlobalCoherentT(state + N + i, T{0});
            T bval;
            if (bar == 0 || bar == 2 * N) {
                bval = cbTv(i);
            } else if (bar < N) {
                const uint32_t src = (i - bar) & (N - 1);
                const T v = cbTv(src);
                bval = (i < bar) ? static_cast<T>(-v) : v;
            } else {
                const uint32_t sh = bar - N;
                const uint32_t src = (i - sh) & (N - 1);
                const T v = cbTv(src);
                bval = (i < sh) ? v : static_cast<T>(-v);
            }
            StoreGlobalCoherentT(state + 2 * N + i, bval);
        }
    }
    grid.sync();

    constexpr T total_offset =
        offsetgen<targetP>() +
        (T{1} << (std::numeric_limits<T>::digits - targetP::l * targetP::Bgbit - 1));
    constexpr uint32_t mask = targetP::Bg - 1;
    constexpr int32_t halfbase = targetP::Bg >> 1;
    constexpr double denorm = 18446744073709551616.0;
    const double2* const xai_fft = block_xai_fft_lvl02;

    const double2 twist_lo = __ldg(&ntt.twist_[tid]);
    const double2 twist_hi = __ldg(&ntt.twist_[tid + QUARTER_N]);
    const double2 untwist_lo = __ldg(&ntt.untwist_[tid]);
    const double2 untwist_hi = __ldg(&ntt.untwist_[tid + QUARTER_N]);

    constexpr uint32_t blocks = brP::domainP::n / brP::domainP::ell;
    for (uint32_t block = 0; block < blocks; ++block) {
        const uint32_t a0 = power_read[2 * block];
        const uint32_t a1 = power_read[2 * block + 1];
        const double2 x0_u = __ldg(&xai_fft[a0 * HALF_N + tid]);
        const double2 x1_u = __ldg(&xai_fft[a1 * HALF_N + tid]);
        const double2 x0_v = (a0 & 1U) ? double2{-x0_u.x - 2.0, -x0_u.y} : x0_u;
        const double2 x1_v = (a1 & 1U) ? double2{-x1_u.x - 2.0, -x1_u.y} : x1_u;
        const size_t block_bk_base = static_cast<size_t>(block * 2) * TRGSW_SIZE;

        double2 local_u[3] = {{0.0, 0.0}, {0.0, 0.0}, {0.0, 0.0}};
        double2 local_v[3] = {{0.0, 0.0}, {0.0, 0.0}, {0.0, 0.0}};

        const uint32_t first_row = group * ROWS_PER_GROUP;
        const uint32_t component = first_row / targetP::l;
        const T c0 = LoadGlobalCoherentT(state + component * N + tid) + total_offset;
        const T c1 = LoadGlobalCoherentT(state + component * N + tid + HALF_N) + total_offset;
        const T c2 = LoadGlobalCoherentT(state + component * N + tid + QUARTER_N) + total_offset;
        const T c3 = LoadGlobalCoherentT(state + component * N + tid + QUARTER_N + HALF_N) + total_offset;

#pragma unroll 1
        for (uint32_t r = 0; r < ROWS_PER_GROUP; ++r) {
            const uint32_t row = first_row + r;
            const uint32_t digit = row % targetP::l;
            const uint32_t shift = 64 - (digit + 1) * targetP::Bgbit;
            const int32_t d0 = static_cast<int32_t>((c0 >> shift) & mask) - halfbase;
            const int32_t d1 = static_cast<int32_t>((c1 >> shift) & mask) - halfbase;
            const int32_t d2 = static_cast<int32_t>((c2 >> shift) & mask) - halfbase;
            const int32_t d3 = static_cast<int32_t>((c3 >> shift) & mask) - halfbase;

            const double2 tw0 = double2{double(d0), double(d1)} * twist_lo;
            const double2 tw1 = double2{double(d2), double(d3)} * twist_hi;
            sh_fft[tid] = tw0 + tw1;
            sh_fft[tid + QUARTER_N] = tw0 - tw1;
            __syncthreads();

            double2 reg_u, reg_v;
            GPUFFTForward512ToRegs(sh_fft, ntt.forward_root_, tid, reg_u, reg_v);

            const double2 u0 = reg_u * x0_u;
            const double2 u1 = reg_u * x1_u;
            const double2 v0 = reg_v * x0_v;
            const double2 v1 = reg_v * x1_v;
            const size_t row_base0 = block_bk_base + (row * 3) * HALF_N + tid;
            const size_t row_base1 = row_base0 + TRGSW_SIZE;

#pragma unroll
            for (int outp = 0; outp < 3; ++outp) {
                const double2 bk0_u = __ldg(bk + row_base0 + outp * HALF_N);
                const double2 bk1_u = __ldg(bk + row_base1 + outp * HALF_N);
                const double2 bk0_v = __ldg(bk + row_base0 + outp * HALF_N + QUARTER_N);
                const double2 bk1_v = __ldg(bk + row_base1 + outp * HALF_N + QUARTER_N);
                complex_madd(local_u[outp], u0, bk0_u);
                complex_madd(local_u[outp], u1, bk1_u);
                complex_madd(local_v[outp], v0, bk0_v);
                complex_madd(local_v[outp], v1, bk1_v);
            }
            if constexpr (ROWS_PER_GROUP > 1) {
                if (r + 1 < ROWS_PER_GROUP) __syncthreads();
            }
        }

#pragma unroll
        for (int outp = 0; outp < 3; ++outp) {
            if constexpr (Groups == 3) {
                if (outp == group) continue;
            }
            const size_t p_idx = (group * 3 + outp) * HALF_N + tid;
            StoreGlobalCoherentD2(partial + p_idx, local_u[outp]);
            StoreGlobalCoherentD2(partial + p_idx + QUARTER_N, local_v[outp]);
        }
        grid.sync();

        if (group < 3) {
            double2 sum_u = {0.0, 0.0};
            double2 sum_v = {0.0, 0.0};
#pragma unroll
            for (int src = 0; src < Groups; ++src) {
                if constexpr (Groups == 3) {
                    if (src == group) {
                        sum_u += local_u[group];
                        sum_v += local_v[group];
                        continue;
                    }
                }
                const size_t p_idx = (src * 3 + group) * HALF_N + tid;
                sum_u += LoadGlobalCoherentD2(partial + p_idx);
                sum_v += LoadGlobalCoherentD2(partial + p_idx + QUARTER_N);
            }
            double2 out_lo, out_hi;
            GPUFFTInverse512FromRegs(sh_fft, ntt.inverse_root_, tid,
                                     sum_u, sum_v, out_lo, out_hi);
            const double2 val_lo = out_lo * untwist_lo;
            const double2 val_hi = out_hi * untwist_hi;

            T s0 = LoadGlobalCoherentT(state + group * N + tid) + double_to_torus64(val_lo.x * denorm);
            T s1 = LoadGlobalCoherentT(state + group * N + tid + HALF_N) + double_to_torus64(val_lo.y * denorm);
            T s2 = LoadGlobalCoherentT(state + group * N + tid + QUARTER_N) + double_to_torus64(val_hi.x * denorm);
            T s3 = LoadGlobalCoherentT(state + group * N + tid + QUARTER_N + HALF_N) + double_to_torus64(val_hi.y * denorm);
            StoreGlobalCoherentT(state + group * N + tid, s0);
            StoreGlobalCoherentT(state + group * N + tid + HALF_N, s1);
            StoreGlobalCoherentT(state + group * N + tid + QUARTER_N, s2);
            StoreGlobalCoherentT(state + group * N + tid + QUARTER_N + HALF_N, s3);
        }
        grid.sync();
    }

    if (group == 0) {
        T* out = out_base + size_t(sample) * out_stride;
        for (uint32_t i = tid; i < 3 * N; i += CoopFFTThreads)
            out[i] = LoadGlobalCoherentT(state + i);
    }
}

__global__ __launch_bounds__(CoopFFTThreads, 2)
void Lvl02ManyLUTBatch1xFFTKernel(
    TFHEpp::lvl2param::T* out_base, size_t out_stride,
    const TFHEpp::lvl0param::T* in_base, size_t in_stride,
    const double2* bk,
    CuGPUFFTHandler<TFHEpp::lvl2param::n, 64> ntt)
{
    using brP = TFHEpp::lvl02param;
    using targetP = TFHEpp::lvl2param;
    using cbOutP = TFHEpp::lvl1param;
    using T = targetP::T;
    using DomT = brP::domainP::T;
    constexpr uint32_t N = targetP::n;
    constexpr uint32_t HALF_N = N >> 1;
    constexpr size_t fft_bytes = HALF_N * sizeof(double2);
    const uint32_t tid = threadIdx.x;

    extern __shared__ __align__(16) unsigned char dyn_sh[];
    double2* const sh_fft = reinterpret_cast<double2*>(dyn_sh);
    T* const trlwe = reinterpret_cast<T*>(dyn_sh + fft_bytes);
    __shared__ DomT lwe[brP::domainP::n + 1];
    __shared__ DomT powers[brP::domainP::n];

    const DomT* in = in_base + size_t(blockIdx.x) * in_stride;
    for (uint32_t i = tid; i <= brP::domainP::n; i += CoopFFTThreads)
        lwe[i] = in[i];
    __syncthreads();

    constexpr uint32_t bitwidth = 2;
    constexpr uint32_t modulusbit = targetP::nbit + 1;
    constexpr uint32_t domDigits = std::numeric_limits<DomT>::digits;
    constexpr DomT roundoffset = DomT{1} << (domDigits - 1 - modulusbit + bitwidth);
    constexpr uint32_t shift_down = domDigits - modulusbit + bitwidth;
    constexpr uint32_t shift_up = domDigits - modulusbit;

    __shared__ int64_t sh_corr[CoopFFTThreads];
    int64_t local_c = 0;
    for (uint32_t i = tid; i < brP::domainP::n; i += CoopFFTThreads) {
        const DomT reduced = static_cast<DomT>(
            (static_cast<DomT>(lwe[i] + roundoffset) >> shift_down) << bitwidth);
        powers[i] = reduced;
        const DomT rounded = static_cast<DomT>(reduced << shift_up);
        local_c += static_cast<int64_t>(
            static_cast<std::make_signed_t<DomT>>(lwe[i] - rounded));
    }
    sh_corr[tid] = local_c;
    __syncthreads();
    for (uint32_t stride = CoopFFTThreads >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) sh_corr[tid] += sh_corr[tid + stride];
        __syncthreads();
    }
    const int64_t total_c = sh_corr[0];
    const DomT b_adj = static_cast<DomT>(
        static_cast<int64_t>(lwe[brP::domainP::n]) - total_c / 2 + roundoffset);
    const uint32_t bar = 2 * N - ((static_cast<uint32_t>(b_adj) >> shift_down) << bitwidth);

    auto cbTv = [](uint32_t idx) -> T {
        const uint32_t j = idx & 3U;
        return T{1} << (63U - (j + 1U) * cbOutP::Bgbit);
    };
    for (uint32_t i = tid; i < N; i += CoopFFTThreads) {
        trlwe[i] = T{0};
        trlwe[N + i] = T{0};
        T bval;
        if (bar == 0 || bar == 2 * N) {
            bval = cbTv(i);
        } else if (bar < N) {
            const uint32_t src = (i - bar) & (N - 1);
            const T v = cbTv(src);
            bval = (i < bar) ? static_cast<T>(-v) : v;
        } else {
            const uint32_t sh = bar - N;
            const uint32_t src = (i - sh) & (N - 1);
            const T v = cbTv(src);
            bval = (i < sh) ? v : static_cast<T>(-v);
        }
        trlwe[2 * N + i] = bval;
    }
    __syncthreads();

    constexpr uint32_t blocks = brP::domainP::n / brP::domainP::ell;
    for (uint32_t block = 0; block < blocks; ++block) {
        const uint32_t a0 = powers[2 * block];
        const uint32_t a1 = powers[2 * block + 1];
        AccumulateBlockBinary256FFT<brP>(trlwe, sh_fft, block, a0, a1, bk, ntt);
    }

    T* out = out_base + size_t(blockIdx.x) * out_stride;
    for (uint32_t i = tid; i < 3 * N; i += CoopFFTThreads)
        out[i] = trlwe[i];
}

// Batched lvl0 TLWE -> lvl1 TRLWE blind rotation (RAM refresh).
template <int Groups>
__global__ __launch_bounds__(CoopFFTThreads, 2)
void CooperativeFFTBootstrapTLWE2TRLWEBatchKernel(
    TFHEpp::lvl1param::T* out_base, size_t out_stride,
    const TFHEpp::lvl0param::T* in_base, size_t in_stride,
    TFHEpp::lvl1param::T mu,
    const double2* bk,
    CuGPUFFTHandler<TFHEpp::lvl1param::n, 32> ntt,
    unsigned char* scratch_base)
{
    using brP = TFHEpp::lvl01param;
    using targetP = TFHEpp::lvl1param;
    using T = targetP::T;
    using DomT = brP::domainP::T;
    constexpr uint32_t N = targetP::n;
    constexpr uint32_t HALF_N = N >> 1;
    constexpr uint32_t QUARTER_N = N >> 2;
    constexpr uint32_t ROWS = BootstrappingTRGSWRows<targetP>;
    constexpr uint32_t ROWS_PER_GROUP = ROWS / Groups;
    constexpr size_t TRGSW_SIZE = size_t(ROWS) * (targetP::k + 1) * HALF_N;

    auto grid = cg::this_grid();
    const uint32_t tid = threadIdx.x;
    const uint32_t group = blockIdx.x % Groups;
    const uint32_t sample = blockIdx.x / Groups;

    unsigned char* sample_scratch =
        scratch_base + size_t(sample) * CoopFFTScratchBytes<brP, Groups>();
    auto* state = reinterpret_cast<T*>(sample_scratch);
    auto* partial = reinterpret_cast<double2*>(
        sample_scratch + (targetP::k + 1) * N * sizeof(T));
    auto* powers = reinterpret_cast<DomT*>(
        reinterpret_cast<unsigned char*>(partial) +
        size_t(Groups) * (targetP::k + 1) * HALF_N * sizeof(double2));
    volatile DomT* power_read = powers;

    extern __shared__ __align__(16) unsigned char dynamic_shared[];
    auto* sh_fft = reinterpret_cast<double2*>(dynamic_shared);
    __shared__ DomT lwe[brP::domainP::n + 1];

    if (group == 0) {
        const DomT* in = in_base + size_t(sample) * in_stride;
        for (uint32_t i = tid; i <= brP::domainP::n; i += CoopFFTThreads)
            lwe[i] = in[i];
        __syncthreads();
        const auto correction = BlockBinaryModSwitchCorrection<brP>(lwe);
        constexpr DomT roundoffset =
            DomT{1} << (std::numeric_limits<DomT>::digits - 2 - targetP::nbit);
        const DomT corrected =
            lwe[brP::domainP::n] - correction / 2 + roundoffset;
        const uint32_t bar = 2 * N - modSwitchFromTorus<brP>(corrected);
        for (uint32_t i = tid; i < N; i += CoopFFTThreads) {
            StoreGlobalCoherentT(state + i, T{0});
            const T bval = (bar == 2 * N)
                               ? mu
                               : (((i < (bar & (N - 1))) ^ (bar >> targetP::nbit))
                                      ? static_cast<T>(-mu)
                                      : mu);
            StoreGlobalCoherentT(state + N + i, bval);
        }
        for (int i = tid; i < brP::domainP::n; i += CoopFFTThreads)
            powers[i] = modSwitchFromTorus<brP>(lwe[i] + roundoffset);
    }
    grid.sync();

    constexpr T total_offset =
        offsetgen<targetP>() +
        (T{1} << (std::numeric_limits<T>::digits - targetP::l * targetP::Bgbit - 1));
    constexpr uint32_t mask = targetP::Bg - 1;
    constexpr int32_t halfbase = targetP::Bg >> 1;
    constexpr double denorm = 4294967296.0;
    const double2* const xai_fft = block_xai_fft;

    const double2 twist_lo = __ldg(&ntt.twist_[tid]);
    const double2 twist_hi = __ldg(&ntt.twist_[tid + QUARTER_N]);
    const double2 untwist_lo = __ldg(&ntt.untwist_[tid]);
    const double2 untwist_hi = __ldg(&ntt.untwist_[tid + QUARTER_N]);

    constexpr uint32_t blocks = brP::domainP::n / brP::domainP::ell;
    for (uint32_t block = 0; block < blocks; ++block) {
        const uint32_t a0 = power_read[2 * block];
        const uint32_t a1 = power_read[2 * block + 1];
        const double2 x0_u = __ldg(&xai_fft[a0 * HALF_N + tid]);
        const double2 x1_u = __ldg(&xai_fft[a1 * HALF_N + tid]);
        const double2 x0_v = (a0 & 1U) ? double2{-x0_u.x - 2.0, -x0_u.y} : x0_u;
        const double2 x1_v = (a1 & 1U) ? double2{-x1_u.x - 2.0, -x1_u.y} : x1_u;
        const size_t block_bk_base = static_cast<size_t>(block * 2) * TRGSW_SIZE;

        double2 local_u[2] = {{0.0, 0.0}, {0.0, 0.0}};
        double2 local_v[2] = {{0.0, 0.0}, {0.0, 0.0}};

        const uint32_t first_row = group * ROWS_PER_GROUP;
        const uint32_t component = first_row / targetP::l;
        const T c0 = LoadGlobalCoherentT(state + component * N + tid) + total_offset;
        const T c1 = LoadGlobalCoherentT(state + component * N + tid + HALF_N) + total_offset;
        const T c2 = LoadGlobalCoherentT(state + component * N + tid + QUARTER_N) + total_offset;
        const T c3 = LoadGlobalCoherentT(state + component * N + tid + QUARTER_N + HALF_N) + total_offset;

#pragma unroll 1
        for (uint32_t r = 0; r < ROWS_PER_GROUP; ++r) {
            const uint32_t row = first_row + r;
            const uint32_t digit = row % targetP::l;
            const uint32_t shift = 32 - (digit + 1) * targetP::Bgbit;
            const int32_t d0 = static_cast<int32_t>((c0 >> shift) & mask) - halfbase;
            const int32_t d1 = static_cast<int32_t>((c1 >> shift) & mask) - halfbase;
            const int32_t d2 = static_cast<int32_t>((c2 >> shift) & mask) - halfbase;
            const int32_t d3 = static_cast<int32_t>((c3 >> shift) & mask) - halfbase;

            const double2 tw0 = double2{double(d0), double(d1)} * twist_lo;
            const double2 tw1 = double2{double(d2), double(d3)} * twist_hi;
            sh_fft[tid] = tw0 + tw1;
            sh_fft[tid + QUARTER_N] = tw0 - tw1;
            __syncthreads();

            double2 reg_u, reg_v;
            GPUFFTForward512ToRegs(sh_fft, ntt.forward_root_, tid, reg_u, reg_v);

            const double2 u0 = reg_u * x0_u;
            const double2 u1 = reg_u * x1_u;
            const double2 v0 = reg_v * x0_v;
            const double2 v1 = reg_v * x1_v;
            const size_t row_base0 = block_bk_base + (row * 2) * HALF_N + tid;
            const size_t row_base1 = row_base0 + TRGSW_SIZE;

#pragma unroll
            for (int outp = 0; outp < 2; ++outp) {
                const double2 bk0_u = __ldg(bk + row_base0 + outp * HALF_N);
                const double2 bk1_u = __ldg(bk + row_base1 + outp * HALF_N);
                const double2 bk0_v = __ldg(bk + row_base0 + outp * HALF_N + QUARTER_N);
                const double2 bk1_v = __ldg(bk + row_base1 + outp * HALF_N + QUARTER_N);
                complex_madd(local_u[outp], u0, bk0_u);
                complex_madd(local_u[outp], u1, bk1_u);
                complex_madd(local_v[outp], v0, bk0_v);
                complex_madd(local_v[outp], v1, bk1_v);
            }
            if constexpr (ROWS_PER_GROUP > 1) {
                if (r + 1 < ROWS_PER_GROUP) __syncthreads();
            }
        }

#pragma unroll
        for (int outp = 0; outp < 2; ++outp) {
            const size_t p_idx = (group * 2 + outp) * HALF_N + tid;
            StoreGlobalCoherentD2(partial + p_idx, local_u[outp]);
            StoreGlobalCoherentD2(partial + p_idx + QUARTER_N, local_v[outp]);
        }
        grid.sync();

        if (group < 2) {
            double2 sum_u = {0.0, 0.0};
            double2 sum_v = {0.0, 0.0};
#pragma unroll
            for (int src = 0; src < Groups; ++src) {
                const size_t p_idx = (src * 2 + group) * HALF_N + tid;
                sum_u += LoadGlobalCoherentD2(partial + p_idx);
                sum_v += LoadGlobalCoherentD2(partial + p_idx + QUARTER_N);
            }
            double2 out_lo, out_hi;
            GPUFFTInverse512FromRegs(sh_fft, ntt.inverse_root_, tid,
                                     sum_u, sum_v, out_lo, out_hi);
            const double2 val_lo = out_lo * untwist_lo;
            const double2 val_hi = out_hi * untwist_hi;
            T s0 = LoadGlobalCoherentT(state + group * N + tid);
            T s1 = LoadGlobalCoherentT(state + group * N + tid + HALF_N);
            T s2 = LoadGlobalCoherentT(state + group * N + tid + QUARTER_N);
            T s3 = LoadGlobalCoherentT(state + group * N + tid + QUARTER_N + HALF_N);
            s0 += static_cast<T>(static_cast<int32_t>(llrint(val_lo.x * denorm)));
            s1 += static_cast<T>(static_cast<int32_t>(llrint(val_lo.y * denorm)));
            s2 += static_cast<T>(static_cast<int32_t>(llrint(val_hi.x * denorm)));
            s3 += static_cast<T>(static_cast<int32_t>(llrint(val_hi.y * denorm)));
            StoreGlobalCoherentT(state + group * N + tid, s0);
            StoreGlobalCoherentT(state + group * N + tid + HALF_N, s1);
            StoreGlobalCoherentT(state + group * N + tid + QUARTER_N, s2);
            StoreGlobalCoherentT(state + group * N + tid + QUARTER_N + HALF_N, s3);
        }
        grid.sync();
    }

    if (group == 0) {
        T* out = out_base + size_t(sample) * out_stride;
        for (uint32_t i = tid; i < 2 * N; i += CoopFFTThreads)
            out[i] = LoadGlobalCoherentT(state + i);
    }
}

__global__ __launch_bounds__(CoopFFTThreads, 2)
void BootstrapTLWE2TRLWEBatch1xFFTKernel(
    TFHEpp::lvl1param::T* out_base, size_t out_stride,
    const TFHEpp::lvl0param::T* in_base, size_t in_stride,
    TFHEpp::lvl1param::T mu,
    const double2* bk,
    CuGPUFFTHandler<TFHEpp::lvl1param::n, 32> ntt)
{
    using brP = TFHEpp::lvl01param;
    using targetP = TFHEpp::lvl1param;
    using T = targetP::T;
    using DomainT = brP::domainP::T;
    constexpr uint32_t N = targetP::n;
    constexpr size_t fft_bytes = (N / 2) * sizeof(double2);
    const uint32_t tid = threadIdx.x;

    extern __shared__ __align__(16) unsigned char dyn_sh[];
    double2* const sh_fft = reinterpret_cast<double2*>(dyn_sh);
    T* const trlwe = reinterpret_cast<T*>(dyn_sh + fft_bytes);
    __shared__ DomainT lwe[brP::domainP::n + 1];

    const DomainT* in = in_base + size_t(blockIdx.x) * in_stride;
    for (uint32_t i = tid; i <= brP::domainP::n; i += CoopFFTThreads)
        lwe[i] = in[i];
    __syncthreads();

    constexpr DomainT ms_roundoffset = DomainT{1} <<
        (std::numeric_limits<DomainT>::digits - 2 - targetP::nbit);
    const auto corr = BlockBinaryModSwitchCorrection<brP>(lwe);
    const uint32_t bar = 2 * N - modSwitchFromTorus<brP>(
        lwe[brP::domainP::n] - corr / 2 + ms_roundoffset);
    RotatedTestVector<targetP>(trlwe, bar, mu);

    constexpr uint32_t blocks = brP::domainP::n / brP::domainP::ell;
    for (uint32_t block = 0; block < blocks; ++block) {
        const uint32_t a0 = modSwitchFromTorus<brP>(lwe[2 * block] + ms_roundoffset);
        const uint32_t a1 = modSwitchFromTorus<brP>(lwe[2 * block + 1] + ms_roundoffset);
        AccumulateBlockBinary256FFT<brP>(trlwe, sh_fft, block, a0, a1, bk, ntt);
    }

    T* out = out_base + size_t(blockIdx.x) * out_stride;
    for (uint32_t i = tid; i < 2 * N; i += CoopFFTThreads)
        out[i] = trlwe[i];
}

__global__ __launch_bounds__(CoopFFTThreads, 2)
void BootstrapTLWE2TRLWEBatch2xFFTKernel(
    TFHEpp::lvl1param::T* out_base, size_t out_stride,
    const TFHEpp::lvl0param::T* in_base, size_t in_stride,
    TFHEpp::lvl1param::T mu,
    uint32_t count,
    const double2* bk,
    CuGPUFFTHandler<TFHEpp::lvl1param::n, 32> ntt)
{
    using brP = TFHEpp::lvl01param;
    using targetP = TFHEpp::lvl1param;
    using T = targetP::T;
    using DomainT = brP::domainP::T;
    constexpr uint32_t N = targetP::n;
    constexpr size_t fft_bytes = N * sizeof(double2);
    constexpr size_t trlwe_elems = 2 * N;
    constexpr size_t trlwe_bytes = trlwe_elems * sizeof(T);
    const uint32_t tid = threadIdx.x;
    const uint32_t idx0 = blockIdx.x * 2;
    const uint32_t idx1 = idx0 + 1;
    const bool has_second = idx1 < count;

    extern __shared__ __align__(16) unsigned char dyn_sh[];
    double2* const sh_fft = reinterpret_cast<double2*>(dyn_sh);
    T* const trlwe0 = reinterpret_cast<T*>(dyn_sh + fft_bytes);
    T* const trlwe1 = reinterpret_cast<T*>(dyn_sh + fft_bytes + trlwe_bytes);
    __shared__ DomainT lwe0[brP::domainP::n + 1];
    __shared__ DomainT lwe1[brP::domainP::n + 1];

    const DomainT* in0 = in_base + size_t(idx0) * in_stride;
    for (uint32_t i = tid; i <= brP::domainP::n; i += CoopFFTThreads)
        lwe0[i] = in0[i];
    if (has_second) {
        const DomainT* in1 = in_base + size_t(idx1) * in_stride;
        for (uint32_t i = tid; i <= brP::domainP::n; i += CoopFFTThreads)
            lwe1[i] = in1[i];
    }
    __syncthreads();

    constexpr DomainT ms_roundoffset = DomainT{1} <<
        (std::numeric_limits<DomainT>::digits - 2 - targetP::nbit);
    const auto corr0 = BlockBinaryModSwitchCorrection<brP>(lwe0);
    const uint32_t bar0 = 2 * N - modSwitchFromTorus<brP>(
        lwe0[brP::domainP::n] - corr0 / 2 + ms_roundoffset);
    RotatedTestVector<targetP>(trlwe0, bar0, mu);
    if (has_second) {
        const auto corr1 = BlockBinaryModSwitchCorrection<brP>(lwe1);
        const uint32_t bar1 = 2 * N - modSwitchFromTorus<brP>(
            lwe1[brP::domainP::n] - corr1 / 2 + ms_roundoffset);
        RotatedTestVector<targetP>(trlwe1, bar1, mu);
    }

    constexpr uint32_t blocks = brP::domainP::n / brP::domainP::ell;
    if (has_second) {
        for (uint32_t block = 0; block < blocks; ++block) {
            const uint32_t a0_g0 = modSwitchFromTorus<brP>(lwe0[2 * block] + ms_roundoffset);
            const uint32_t a1_g0 = modSwitchFromTorus<brP>(lwe0[2 * block + 1] + ms_roundoffset);
            const uint32_t a0_g1 = modSwitchFromTorus<brP>(lwe1[2 * block] + ms_roundoffset);
            const uint32_t a1_g1 = modSwitchFromTorus<brP>(lwe1[2 * block + 1] + ms_roundoffset);
            AccumulateBlockBinary256FFT2x<brP>(
                trlwe0, trlwe1, sh_fft, block,
                a0_g0, a1_g0, a0_g1, a1_g1, bk, ntt);
        }
    } else {
        for (uint32_t block = 0; block < blocks; ++block) {
            const uint32_t a0_g0 = modSwitchFromTorus<brP>(lwe0[2 * block] + ms_roundoffset);
            const uint32_t a1_g0 = modSwitchFromTorus<brP>(lwe0[2 * block + 1] + ms_roundoffset);
            AccumulateBlockBinary256FFT<brP>(
                trlwe0, sh_fft, block, a0_g0, a1_g0, bk, ntt);
        }
    }

    T* out0 = out_base + size_t(idx0) * out_stride;
    for (uint32_t i = tid; i < trlwe_elems; i += CoopFFTThreads)
        out0[i] = trlwe0[i];
    if (has_second) {
        T* out1 = out_base + size_t(idx1) * out_stride;
        for (uint32_t i = tid; i < trlwe_elems; i += CoopFFTThreads)
            out1[i] = trlwe1[i];
    }
}

__global__ __launch_bounds__(CoopFFTThreads, 1)
void BootstrapTLWE2TRLWEBatch4xFFTKernel(
    TFHEpp::lvl1param::T* out_base, size_t out_stride,
    const TFHEpp::lvl0param::T* in_base, size_t in_stride,
    TFHEpp::lvl1param::T mu, uint32_t count,
    const double2* bk,
    CuGPUFFTHandler<TFHEpp::lvl1param::n, 32> ntt)
{
    using brP = TFHEpp::lvl01param;
    using targetP = TFHEpp::lvl1param;
    using T = targetP::T;
    using DomainT = brP::domainP::T;
    constexpr uint32_t N = targetP::n;
    constexpr size_t fft_bytes = N * sizeof(double2);
    constexpr size_t trlwe_elems = 2 * N;
    constexpr size_t trlwe_bytes = trlwe_elems * sizeof(T);
    const uint32_t tid = threadIdx.x;
    const uint32_t base = blockIdx.x * 4U;
    const uint32_t valid = (count - base < 4U) ? (count - base) : 4U;

    extern __shared__ __align__(16) unsigned char dyn_sh[];
    double2* const sh_fft = reinterpret_cast<double2*>(dyn_sh);
    T* const trlwe0 = reinterpret_cast<T*>(dyn_sh + fft_bytes);
    T* const trlwe1 = reinterpret_cast<T*>(dyn_sh + fft_bytes + trlwe_bytes);
    T* const trlwe2 = reinterpret_cast<T*>(dyn_sh + fft_bytes + 2 * trlwe_bytes);
    T* const trlwe3 = reinterpret_cast<T*>(dyn_sh + fft_bytes + 3 * trlwe_bytes);
    __shared__ DomainT lwe0[brP::domainP::n + 1];
    __shared__ DomainT lwe1[brP::domainP::n + 1];
    __shared__ DomainT lwe2[brP::domainP::n + 1];
    __shared__ DomainT lwe3[brP::domainP::n + 1];

    auto loadLwe = [&](DomainT* dst, uint32_t offset) {
        const uint32_t idx = (offset < valid) ? (base + offset) : base;
        const DomainT* src = in_base + size_t(idx) * in_stride;
        for (uint32_t i = tid; i <= brP::domainP::n; i += CoopFFTThreads)
            dst[i] = src[i];
    };
    loadLwe(lwe0, 0);
    loadLwe(lwe1, 1);
    loadLwe(lwe2, 2);
    loadLwe(lwe3, 3);
    __syncthreads();

    constexpr DomainT ms_roundoffset = DomainT{1} <<
        (std::numeric_limits<DomainT>::digits - 2 - targetP::nbit);
    auto initTv = [&](T* dst, const DomainT* lwe) {
        const auto corr = BlockBinaryModSwitchCorrection<brP>(lwe);
        const uint32_t bar = 2 * N - modSwitchFromTorus<brP>(
            lwe[brP::domainP::n] - corr / 2 + ms_roundoffset);
        RotatedTestVector<targetP>(dst, bar, mu);
    };
    initTv(trlwe0, lwe0);
    initTv(trlwe1, lwe1);
    initTv(trlwe2, lwe2);
    initTv(trlwe3, lwe3);

    constexpr uint32_t blocks = brP::domainP::n / brP::domainP::ell;
    for (uint32_t block = 0; block < blocks; ++block) {
        const uint32_t a0_0 = modSwitchFromTorus<brP>(lwe0[2 * block] + ms_roundoffset);
        const uint32_t a1_0 = modSwitchFromTorus<brP>(lwe0[2 * block + 1] + ms_roundoffset);
        const uint32_t a0_1 = modSwitchFromTorus<brP>(lwe1[2 * block] + ms_roundoffset);
        const uint32_t a1_1 = modSwitchFromTorus<brP>(lwe1[2 * block + 1] + ms_roundoffset);
        const uint32_t a0_2 = modSwitchFromTorus<brP>(lwe2[2 * block] + ms_roundoffset);
        const uint32_t a1_2 = modSwitchFromTorus<brP>(lwe2[2 * block + 1] + ms_roundoffset);
        const uint32_t a0_3 = modSwitchFromTorus<brP>(lwe3[2 * block] + ms_roundoffset);
        const uint32_t a1_3 = modSwitchFromTorus<brP>(lwe3[2 * block + 1] + ms_roundoffset);
        AccumulateBlockBinary256FFT4x<brP>(
            trlwe0, trlwe1, trlwe2, trlwe3, sh_fft, block,
            a0_0, a1_0, a0_1, a1_1, a0_2, a1_2, a0_3, a1_3, bk, ntt);
    }

    T* const trlwes[4] = {trlwe0, trlwe1, trlwe2, trlwe3};
    for (uint32_t s = 0; s < valid; ++s) {
        T* dst = out_base + size_t(base + s) * out_stride;
        for (uint32_t i = tid; i < trlwe_elems; i += CoopFFTThreads)
            dst[i] = trlwes[s][i];
    }
}

// Batched HomMUXwoSE (lvl0 -> lvl1 TRLWE without sample extract).
template <int Groups>
__global__ __launch_bounds__(CoopFFTThreads, 2)
void CooperativeFFTMuxWoSEBatchKernel(
    TFHEpp::lvl1param::T* out_base, size_t out_stride,
    const TFHEpp::lvl0param::T* inc_base, size_t inc_stride,
    const TFHEpp::lvl0param::T* in1_base, size_t in1_stride,
    const TFHEpp::lvl0param::T* in0_base, size_t in0_stride,
    const double2* bk,
    CuGPUFFTHandler<TFHEpp::lvl1param::n, 32> ntt,
    unsigned char* scratch_base)
{
    using brP = TFHEpp::lvl01param;
    using targetP = TFHEpp::lvl1param;
    using T = targetP::T;
    using DomT = brP::domainP::T;
    constexpr uint32_t N = targetP::n;
    constexpr uint32_t HALF_N = N >> 1;
    constexpr uint32_t QUARTER_N = N >> 2;
    constexpr uint32_t ROWS = BootstrappingTRGSWRows<targetP>;
    constexpr uint32_t ROWS_PER_GROUP = ROWS / Groups;
    constexpr size_t TRGSW_SIZE = size_t(ROWS) * (targetP::k + 1) * HALF_N;

    auto grid = cg::this_grid();
    const uint32_t tid = threadIdx.x;
    const uint32_t group = blockIdx.x % Groups;
    const uint32_t sample = blockIdx.x / Groups;
    const uint32_t mux_idx = sample >> 1;
    const uint32_t branch = sample & 1U;

    const size_t sample_stride = CoopFFTScratchBytes<brP, Groups>();
    unsigned char* sample_scratch = scratch_base + size_t(sample) * sample_stride;
    auto* state = reinterpret_cast<T*>(sample_scratch);
    auto* partial = reinterpret_cast<double2*>(
        sample_scratch + 2 * N * sizeof(T));
    auto* powers = reinterpret_cast<DomT*>(
        reinterpret_cast<unsigned char*>(partial) +
        size_t(Groups) * 2 * HALF_N * sizeof(double2));
    volatile DomT* power_read = powers;

    extern __shared__ __align__(16) unsigned char dynamic_shared[];
    auto* sh_fft = reinterpret_cast<double2*>(dynamic_shared);
    __shared__ DomT lwe[brP::domainP::n + 1];

    if (group == 0) {
        const DomT* inc = inc_base + size_t(mux_idx) * inc_stride;
        const DomT* rhs = (branch == 0)
            ? (in1_base + size_t(mux_idx) * in1_stride)
            : (in0_base + size_t(mux_idx) * in0_stride);
        const DomT ca = branch == 0 ? DomT{1} : static_cast<DomT>(-1);
        for (uint32_t i = tid; i <= brP::domainP::n; i += CoopFFTThreads) {
            lwe[i] = ca * inc[i] + rhs[i] -
                     (i == brP::domainP::n ? brP::domainP::μ : DomT{0});
        }
        __syncthreads();
        const auto correction = BlockBinaryModSwitchCorrection<brP>(lwe);
        constexpr DomT roundoffset =
            DomT{1} << (std::numeric_limits<DomT>::digits - 2 - targetP::nbit);
        const DomT corrected =
            lwe[brP::domainP::n] - correction / 2 + roundoffset;
        const uint32_t bar = 2 * N - modSwitchFromTorus<brP>(corrected);
        for (uint32_t i = tid; i < N; i += CoopFFTThreads) {
            StoreGlobalCoherentT(state + i, T{0});
            const T bval = (bar == 2 * N)
                               ? targetP::μ
                               : (((i < (bar & (N - 1))) ^ (bar >> targetP::nbit))
                                      ? static_cast<T>(-targetP::μ)
                                      : targetP::μ);
            StoreGlobalCoherentT(state + N + i, bval);
        }
        for (int i = tid; i < brP::domainP::n; i += CoopFFTThreads)
            powers[i] = modSwitchFromTorus<brP>(lwe[i] + roundoffset);
    }
    grid.sync();

    constexpr T total_offset =
        offsetgen<targetP>() +
        (T{1} << (std::numeric_limits<T>::digits - targetP::l * targetP::Bgbit - 1));
    constexpr uint32_t mask = targetP::Bg - 1;
    constexpr int32_t halfbase = targetP::Bg >> 1;
    constexpr double denorm = 4294967296.0;
    const double2* const xai_fft = block_xai_fft;

    const double2 twist_lo = __ldg(&ntt.twist_[tid]);
    const double2 twist_hi = __ldg(&ntt.twist_[tid + QUARTER_N]);
    const double2 untwist_lo = __ldg(&ntt.untwist_[tid]);
    const double2 untwist_hi = __ldg(&ntt.untwist_[tid + QUARTER_N]);

    constexpr uint32_t blocks = brP::domainP::n / brP::domainP::ell;
    for (uint32_t block = 0; block < blocks; ++block) {
        const uint32_t a0 = power_read[2 * block];
        const uint32_t a1 = power_read[2 * block + 1];
        const double2 x0_u = __ldg(&xai_fft[a0 * HALF_N + tid]);
        const double2 x1_u = __ldg(&xai_fft[a1 * HALF_N + tid]);
        const double2 x0_v = (a0 & 1U) ? double2{-x0_u.x - 2.0, -x0_u.y} : x0_u;
        const double2 x1_v = (a1 & 1U) ? double2{-x1_u.x - 2.0, -x1_u.y} : x1_u;
        const size_t block_bk_base = static_cast<size_t>(block * 2) * TRGSW_SIZE;

        double2 local_u[2] = {{0.0, 0.0}, {0.0, 0.0}};
        double2 local_v[2] = {{0.0, 0.0}, {0.0, 0.0}};

        const uint32_t first_row = group * ROWS_PER_GROUP;
        const uint32_t component = first_row / targetP::l;
        const T c0 = LoadGlobalCoherentT(state + component * N + tid) + total_offset;
        const T c1 = LoadGlobalCoherentT(state + component * N + tid + HALF_N) + total_offset;
        const T c2 = LoadGlobalCoherentT(state + component * N + tid + QUARTER_N) + total_offset;
        const T c3 = LoadGlobalCoherentT(state + component * N + tid + QUARTER_N + HALF_N) + total_offset;

#pragma unroll 1
        for (uint32_t r = 0; r < ROWS_PER_GROUP; ++r) {
            const uint32_t row = first_row + r;
            const uint32_t digit = row % targetP::l;
            const uint32_t shift = 32 - (digit + 1) * targetP::Bgbit;
            const int32_t d0 = static_cast<int32_t>((c0 >> shift) & mask) - halfbase;
            const int32_t d1 = static_cast<int32_t>((c1 >> shift) & mask) - halfbase;
            const int32_t d2 = static_cast<int32_t>((c2 >> shift) & mask) - halfbase;
            const int32_t d3 = static_cast<int32_t>((c3 >> shift) & mask) - halfbase;

            const double2 tw0 = double2{double(d0), double(d1)} * twist_lo;
            const double2 tw1 = double2{double(d2), double(d3)} * twist_hi;
            sh_fft[tid] = tw0 + tw1;
            sh_fft[tid + QUARTER_N] = tw0 - tw1;
            __syncthreads();

            double2 reg_u, reg_v;
            GPUFFTForward512ToRegs(sh_fft, ntt.forward_root_, tid, reg_u, reg_v);

            const double2 u0 = reg_u * x0_u;
            const double2 u1 = reg_u * x1_u;
            const double2 v0 = reg_v * x0_v;
            const double2 v1 = reg_v * x1_v;
            const size_t row_base0 = block_bk_base + (row * 2) * HALF_N + tid;
            const size_t row_base1 = row_base0 + TRGSW_SIZE;

#pragma unroll
            for (int outp = 0; outp < 2; ++outp) {
                const double2 bk0_u = __ldg(bk + row_base0 + outp * HALF_N);
                const double2 bk1_u = __ldg(bk + row_base1 + outp * HALF_N);
                const double2 bk0_v = __ldg(bk + row_base0 + outp * HALF_N + QUARTER_N);
                const double2 bk1_v = __ldg(bk + row_base1 + outp * HALF_N + QUARTER_N);
                complex_madd(local_u[outp], u0, bk0_u);
                complex_madd(local_u[outp], u1, bk1_u);
                complex_madd(local_v[outp], v0, bk0_v);
                complex_madd(local_v[outp], v1, bk1_v);
            }
            if constexpr (ROWS_PER_GROUP > 1) {
                if (r + 1 < ROWS_PER_GROUP) __syncthreads();
            }
        }

#pragma unroll
        for (int outp = 0; outp < 2; ++outp) {
            const size_t p_idx = (group * 2 + outp) * HALF_N + tid;
            StoreGlobalCoherentD2(partial + p_idx, local_u[outp]);
            StoreGlobalCoherentD2(partial + p_idx + QUARTER_N, local_v[outp]);
        }
        grid.sync();

        if (group < 2) {
            double2 sum_u = {0.0, 0.0};
            double2 sum_v = {0.0, 0.0};
#pragma unroll
            for (int src = 0; src < Groups; ++src) {
                const size_t p_idx = (src * 2 + group) * HALF_N + tid;
                sum_u += LoadGlobalCoherentD2(partial + p_idx);
                sum_v += LoadGlobalCoherentD2(partial + p_idx + QUARTER_N);
            }
            double2 out_lo, out_hi;
            GPUFFTInverse512FromRegs(sh_fft, ntt.inverse_root_, tid,
                                     sum_u, sum_v, out_lo, out_hi);
            const double2 val_lo = out_lo * untwist_lo;
            const double2 val_hi = out_hi * untwist_hi;
            T s0 = LoadGlobalCoherentT(state + group * N + tid);
            T s1 = LoadGlobalCoherentT(state + group * N + tid + HALF_N);
            T s2 = LoadGlobalCoherentT(state + group * N + tid + QUARTER_N);
            T s3 = LoadGlobalCoherentT(state + group * N + tid + QUARTER_N + HALF_N);
            s0 += static_cast<T>(static_cast<int32_t>(llrint(val_lo.x * denorm)));
            s1 += static_cast<T>(static_cast<int32_t>(llrint(val_lo.y * denorm)));
            s2 += static_cast<T>(static_cast<int32_t>(llrint(val_hi.x * denorm)));
            s3 += static_cast<T>(static_cast<int32_t>(llrint(val_hi.y * denorm)));
            StoreGlobalCoherentT(state + group * N + tid, s0);
            StoreGlobalCoherentT(state + group * N + tid + HALF_N, s1);
            StoreGlobalCoherentT(state + group * N + tid + QUARTER_N, s2);
            StoreGlobalCoherentT(state + group * N + tid + QUARTER_N + HALF_N, s3);
        }
        grid.sync();
    }

    if (group == 0 && branch == 0) {
        const auto* state1 = reinterpret_cast<const T*>(sample_scratch + sample_stride);
        T* out = out_base + size_t(mux_idx) * out_stride;
        for (uint32_t i = tid; i < 2 * N; i += CoopFFTThreads) {
            T val = LoadGlobalCoherentT(state + i) + LoadGlobalCoherentT(state1 + i);
            if (i == N) val += targetP::μ;
            out[i] = val;
        }
    }
}

__global__ __launch_bounds__(CoopFFTThreads, 2)
void MuxWoSEBatch2xFFTKernel(
    TFHEpp::lvl1param::T* out_base, size_t out_stride,
    const TFHEpp::lvl0param::T* inc_base, size_t inc_stride,
    const TFHEpp::lvl0param::T* in1_base, size_t in1_stride,
    const TFHEpp::lvl0param::T* in0_base, size_t in0_stride,
    const double2* bk,
    CuGPUFFTHandler<TFHEpp::lvl1param::n, 32> ntt)
{
    using brP = TFHEpp::lvl01param;
    using targetP = TFHEpp::lvl1param;
    using T = targetP::T;
    using DomainT = brP::domainP::T;
    constexpr uint32_t N = targetP::n;
    constexpr size_t fft_bytes = N * sizeof(double2);
    constexpr size_t trlwe_elems = 2 * N;
    constexpr size_t trlwe_bytes = trlwe_elems * sizeof(T);
    const uint32_t tid = threadIdx.x;
    const uint32_t idx = blockIdx.x;

    extern __shared__ __align__(16) unsigned char dyn_sh[];
    double2* const sh_fft = reinterpret_cast<double2*>(dyn_sh);
    T* const trlwe0 = reinterpret_cast<T*>(dyn_sh + fft_bytes);
    T* const trlwe1 = reinterpret_cast<T*>(dyn_sh + fft_bytes + trlwe_bytes);
    __shared__ DomainT lwe0[brP::domainP::n + 1];
    __shared__ DomainT lwe1[brP::domainP::n + 1];

    const DomainT* inc = inc_base + size_t(idx) * inc_stride;
    const DomainT* in1 = in1_base + size_t(idx) * in1_stride;
    const DomainT* in0 = in0_base + size_t(idx) * in0_stride;
    for (uint32_t i = tid; i <= brP::domainP::n; i += CoopFFTThreads) {
        const DomainT off = (i == brP::domainP::n ? brP::domainP::μ : DomainT{0});
        lwe0[i] = inc[i] + in1[i] - off;
        lwe1[i] = static_cast<DomainT>(-inc[i]) + in0[i] - off;
    }
    __syncthreads();

    constexpr DomainT ms_roundoffset = DomainT{1} <<
        (std::numeric_limits<DomainT>::digits - 2 - targetP::nbit);
    const auto corr0 = BlockBinaryModSwitchCorrection<brP>(lwe0);
    const uint32_t bar0 = 2 * N - modSwitchFromTorus<brP>(
        lwe0[brP::domainP::n] - corr0 / 2 + ms_roundoffset);
    RotatedTestVector<targetP>(trlwe0, bar0, targetP::μ);
    const auto corr1 = BlockBinaryModSwitchCorrection<brP>(lwe1);
    const uint32_t bar1 = 2 * N - modSwitchFromTorus<brP>(
        lwe1[brP::domainP::n] - corr1 / 2 + ms_roundoffset);
    RotatedTestVector<targetP>(trlwe1, bar1, targetP::μ);

    constexpr uint32_t blocks = brP::domainP::n / brP::domainP::ell;
    for (uint32_t block = 0; block < blocks; ++block) {
        const uint32_t a0_g0 = modSwitchFromTorus<brP>(lwe0[2 * block] + ms_roundoffset);
        const uint32_t a1_g0 = modSwitchFromTorus<brP>(lwe0[2 * block + 1] + ms_roundoffset);
        const uint32_t a0_g1 = modSwitchFromTorus<brP>(lwe1[2 * block] + ms_roundoffset);
        const uint32_t a1_g1 = modSwitchFromTorus<brP>(lwe1[2 * block + 1] + ms_roundoffset);
        AccumulateBlockBinary256FFT2x<brP>(
            trlwe0, trlwe1, sh_fft, block,
            a0_g0, a1_g0, a0_g1, a1_g1, bk, ntt);
    }

    T* out = out_base + size_t(idx) * out_stride;
    for (uint32_t i = tid; i < trlwe_elems; i += CoopFFTThreads) {
        T val = trlwe0[i] + trlwe1[i];
        if (i == N) val += targetP::μ;
        out[i] = val;
    }
}
}  // namespace
#endif

template <class brP, typename brP::targetP::T μ, class iksP>
void NandBootstrapBatch(
    typename iksP::targetP::T* out, size_t out_stride,
    const typename brP::domainP::T* in0, size_t in0_stride,
    const typename brP::domainP::T* in1, size_t in1_stride,
    uint32_t count, cudaStream_t st, int gpuNum)
{
    if (count == 0) return;
    constexpr size_t out_elements = iksP::targetP::k * iksP::targetP::n + 1;
    constexpr size_t in_elements = brP::domainP::k * brP::domainP::n + 1;
    if (out_stride < out_elements || in0_stride < in_elements ||
        in1_stride < in_elements)
        throw std::invalid_argument("NandBootstrapBatch: TLWE stride is too small");
    CuSafeCall(cudaSetDevice(gpuNum));
#if defined(CUFHE_COOPERATIVE_NAND)
    if constexpr (std::is_same_v<iksP, TFHEpp::lvl20param> &&
                  std::is_same_v<brP, TFHEpp::lvl02param> &&

#ifndef CUFHE_USE_HIP
                  USE_RAW_PAIRED_NTT64<brP> &&
#endif
                  μ == brP::targetP::μ) {
        if (TryCooperativeNandBatch<true>(out, out_stride, in0, in0_stride,
                                        in1, in1_stride, count, st, gpuNum))
            return;
    }
#if !defined(CUFHE_USE_HIP)
    if constexpr (std::is_same_v<iksP, TFHEpp::lvl10param> &&
                  std::is_same_v<brP, TFHEpp::lvl01param> &&
                  USE_PAIRED_NTT<typename brP::targetP> &&
                  μ == brP::targetP::μ) {
        if (TryCooperativeLvl1NandBatch<true>(out, out_stride, in0, in0_stride,
                                             in1, in1_stride, count, st, gpuNum))
            return;
    }
#endif
#endif
#if defined(CUFHE_COOPERATIVE_FFT_NAND)
    if constexpr (USE_GPU_FFT_256_BLOCK_BINARY<typename brP::targetP> &&
                  μ == brP::targetP::μ) {
        if (TryCooperativeFFTNandBatch<brP, iksP, true>(
                out, out_stride, in0, in0_stride, in1, in1_stride, count, st, gpuNum))
            return;
        if (TryPaired2xFFTNandBatch<brP, iksP, true>(
                out, out_stride, in0, in0_stride, in1, in1_stride, count, st, gpuNum))
            return;
    }
#endif
    if (count == 1) {
        NandBootstrap<brP, μ, iksP>(out, in0, in1, st, gpuNum);
        return;
    }
    auto& handlers = []() -> auto& {
        if constexpr (sizeof(typename brP::targetP::T) == 8)
            return ntt_handlers_lvl02;
        else
            return ntt_handlers;
    }();
    auto& keys = BootstrappingKeyStorage<typename brP::targetP>();
    auto& switching_keys = sizeof(typename brP::targetP::T) == 8
                               ? ksk_devs_lvl20 : ksk_devs;
#ifdef USE_KEY_BUNDLE
    auto& ones = []() -> auto& {
        if constexpr (sizeof(typename brP::targetP::T) == 8)
            return one_trgsw_ntt_devs_lvl02;
        else
            return one_trgsw_ntt_devs;
    }();
    auto& monomials = []() -> auto& {
        if constexpr (sizeof(typename brP::targetP::T) == 8)
            return xai_ntt_devs_lvl02;
        else
            return xai_ntt_devs;
    }();
#endif
    constexpr size_t shared_bytes = MEM4HOMGATE_BINARY_DYN<typename brP::targetP>;
    ConfigureGateSharedMemory(__NandBootstrapBatch__<brP, μ, iksP>, shared_bytes);
    __NandBootstrapBatch__<brP, μ, iksP>
        <<<count, NUM_THREAD4BLOCKBINARY_GATE<typename brP::targetP>, shared_bytes, st>>>(
            out, out_stride, in0, in0_stride, in1, in1_stride,
            keys[gpuNum], switching_keys[gpuNum],
#ifdef USE_KEY_BUNDLE
            ones[gpuNum], monomials[gpuNum],
#endif
            *handlers[gpuNum]);
    CuCheckError();
}

template void NandBootstrapBatch<TFHEpp::lvl01param, TFHEpp::lvl1param::μ, TFHEpp::lvl10param>(
    TFHEpp::lvl0param::T*, size_t, const TFHEpp::lvl0param::T*, size_t,
    const TFHEpp::lvl0param::T*, size_t, uint32_t, cudaStream_t, int);
template void NandBootstrapBatch<TFHEpp::lvl02param, TFHEpp::lvl2param::μ, TFHEpp::lvl20param>(
    TFHEpp::lvl0param::T*, size_t, const TFHEpp::lvl0param::T*, size_t,
    const TFHEpp::lvl0param::T*, size_t, uint32_t, cudaStream_t, int);


template <class iksP, class brP, typename brP::targetP::T μ>
void NandBootstrapBatch(
    typename brP::targetP::T* out, size_t out_stride,
    const typename iksP::domainP::T* in0, size_t in0_stride,
    const typename iksP::domainP::T* in1, size_t in1_stride,
    uint32_t count, cudaStream_t st, int gpuNum)
{
    if (count == 0) return;
    constexpr size_t out_elements = brP::targetP::k * brP::targetP::n + 1;
    constexpr size_t in_elements = iksP::domainP::k * iksP::domainP::n + 1;
    if (out_stride < out_elements || in0_stride < in_elements ||
        in1_stride < in_elements)
        throw std::invalid_argument("NandBootstrapBatch: TLWE stride is too small");
    CuSafeCall(cudaSetDevice(gpuNum));
#if defined(CUFHE_COOPERATIVE_NAND)
    if constexpr (std::is_same_v<iksP, TFHEpp::lvl20param> &&
                  std::is_same_v<brP, TFHEpp::lvl02param> &&

#ifndef CUFHE_USE_HIP
                  USE_RAW_PAIRED_NTT64<brP> &&
#endif
                  μ == brP::targetP::μ) {
        if (TryCooperativeNandBatch(out, out_stride, in0, in0_stride,
                                   in1, in1_stride, count, st, gpuNum))
            return;
    }
#if !defined(CUFHE_USE_HIP)
    if constexpr (std::is_same_v<iksP, TFHEpp::lvl10param> &&
                  std::is_same_v<brP, TFHEpp::lvl01param> &&
                  USE_PAIRED_NTT<typename brP::targetP> &&
                  μ == brP::targetP::μ) {
        if (TryCooperativeLvl1NandBatch<false>(out, out_stride, in0, in0_stride,
                                              in1, in1_stride, count, st, gpuNum))
            return;
    }
#endif
#endif
#if defined(CUFHE_COOPERATIVE_FFT_NAND)
    if constexpr (USE_GPU_FFT_256_BLOCK_BINARY<typename brP::targetP> &&
                  μ == brP::targetP::μ) {
        if (TryCooperativeFFTNandBatch<brP, iksP, false>(
                out, out_stride, in0, in0_stride, in1, in1_stride, count, st, gpuNum))
            return;
        if (TryPaired2xFFTNandBatch<brP, iksP, false>(
                out, out_stride, in0, in0_stride, in1, in1_stride, count, st, gpuNum))
            return;
    }
#endif

    auto& handlers = []() -> auto& {
        if constexpr (sizeof(typename brP::targetP::T) == 8)
            return ntt_handlers_lvl02;
        else
            return ntt_handlers;
    }();
    auto& keys = BootstrappingKeyStorage<typename brP::targetP>();
    auto& switching_keys = sizeof(typename brP::targetP::T) == 8
                               ? ksk_devs_lvl20 : ksk_devs;
#ifdef USE_KEY_BUNDLE
    auto& ones = []() -> auto& {
        if constexpr (sizeof(typename brP::targetP::T) == 8)
            return one_trgsw_ntt_devs_lvl02;
        else
            return one_trgsw_ntt_devs;
    }();
    auto& monomials = []() -> auto& {
        if constexpr (sizeof(typename brP::targetP::T) == 8)
            return xai_ntt_devs_lvl02;
        else
            return xai_ntt_devs;
    }();
#endif
    auto launch = [&](auto stage_tag) {
        constexpr bool staged = decltype(stage_tag)::value;
#ifdef USE_FFT
        constexpr size_t shared_bytes = MEM4HOMGATE_BINARY_DYN<typename brP::targetP>;
#else
        constexpr size_t shared_bytes = MEM4HOMGATE_DYN<typename brP::targetP, staged,
            !staged && USE_RAW_PAIRED_NTT64<brP>>;
#endif
        ConfigureGateSharedMemory(__NandBootstrapBatch__<iksP, brP, μ, staged>,
                                  shared_bytes);
        __NandBootstrapBatch__<iksP, brP, μ, staged>
            <<<count, NUM_THREAD4BLOCKBINARY_GATE<typename brP::targetP>,
               shared_bytes, st>>>(
                out, out_stride, in0, in0_stride, in1, in1_stride,
                keys[gpuNum], switching_keys[gpuNum],
#ifdef USE_KEY_BUNDLE
                ones[gpuNum], monomials[gpuNum],
#endif
                *handlers[gpuNum]);
    };
#if defined(USE_HIP_MONOMIAL_STAGING) && !defined(USE_FFT)
    if constexpr (USE_PAIRED_NTT64<typename brP::targetP>) {
        launch(std::true_type{});
        CuCheckError();
        return;
    }
#endif
#if defined(USE_BLOCK_BINARY) && !defined(USE_FFT) && \
    !defined(CUFHE_USE_HIP) && !defined(USE_KEY_BUNDLE)
    if constexpr (USE_ASYNC_MONOMIALS64<typename brP::targetP> &&
                  brP::domainP::ell == 2) {
        int multiprocessors = 0;
        CuSafeCall(cudaDeviceGetAttribute(&multiprocessors,
            cudaDevAttrMultiProcessorCount, gpuNum));
        // Retain staging outside the measured SM89 raw-pair configuration.
        if (count >= static_cast<uint32_t>(multiprocessors)) {
            bool prefer_raw_pair = false;
            if constexpr (USE_RAW_PAIRED_NTT64<brP>) {
                int major = 0, minor = 0;
                CuSafeCall(cudaDeviceGetAttribute(&major,
                    cudaDevAttrComputeCapabilityMajor, gpuNum));
                CuSafeCall(cudaDeviceGetAttribute(&minor,
                    cudaDevAttrComputeCapabilityMinor, gpuNum));
                // On SM80+ the direct paired kernel wins without extra staging.
                prefer_raw_pair = major >= 8;
            }
            if (!prefer_raw_pair) {
                launch(std::true_type{});
                CuCheckError();
                return;
            }
        }
    }
#endif
    launch(std::false_type{});
    CuCheckError();
}

#define INST(iksP, brP, mu)                                                \
    template void NandBootstrapBatch<iksP, brP, mu>(                         \
        typename brP::targetP::T*, size_t,                                  \
        const typename iksP::domainP::T*, size_t,                            \
        const typename iksP::domainP::T*, size_t,                            \
        uint32_t, cudaStream_t, int)
INST(TFHEpp::lvl10param, TFHEpp::lvl01param, TFHEpp::lvl1param::μ);
INST(TFHEpp::lvl20param, TFHEpp::lvl02param, TFHEpp::lvl2param::μ);
#undef INST



template <class brP, typename brP::targetP::T μ, class iksP>
void OrBootstrap(typename iksP::targetP::T* const out,
                 const typename brP::domainP::T* const in0,
                 const typename brP::domainP::T* const in1,
                 const cudaStream_t st, const int gpuNum)
{
#ifdef USE_KEY_BUNDLE
    if constexpr (sizeof(typename brP::targetP::T) == 8) {
        cudaFuncSetAttribute(__OrBootstrapKB__<brP, brP::targetP::μ, iksP>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize,
                             MEM4HOMGATE_DYN<typename brP::targetP>);
        __OrBootstrapKB__<brP, μ, iksP>
            <<<1, NUM_THREAD4HOMGATE<typename brP::targetP>,
               MEM4HOMGATE_DYN<typename brP::targetP>, st>>>(
                out, in0, in1, bk_ntts_lvl02[gpuNum], ksk_devs_lvl20[gpuNum],
                one_trgsw_ntt_devs_lvl02[gpuNum], xai_ntt_devs_lvl02[gpuNum],
                *ntt_handlers_lvl02[gpuNum]);
    }
    else {
        cudaFuncSetAttribute(__OrBootstrapKB__<brP, brP::targetP::μ, iksP>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize,
                             MEM4HOMGATE_DYN<typename brP::targetP>);
        __OrBootstrapKB__<brP, μ, iksP>
            <<<1, NUM_THREAD4HOMGATE<typename brP::targetP>,
               MEM4HOMGATE_DYN<typename brP::targetP>, st>>>(
                out, in0, in1, bk_ntts[gpuNum], ksk_devs[gpuNum],
                one_trgsw_ntt_devs[gpuNum], xai_ntt_devs[gpuNum],
                *ntt_handlers[gpuNum]);
    }
#else
    ConfigureGateSharedMemory(__OrBootstrap__<brP, brP::targetP::μ, iksP>,
                              MEM4HOMGATE_BINARY_DYN<typename brP::targetP>);
    if constexpr (sizeof(typename brP::targetP::T) == 8) {
        __OrBootstrap__<brP, brP::targetP::μ, iksP>
            <<<1, NUM_THREAD4BLOCKBINARY_GATE<typename brP::targetP>,
               MEM4HOMGATE_BINARY_DYN<typename brP::targetP>, st>>>(
                out, in0, in1, bk_ntts_lvl02[gpuNum], ksk_devs_lvl20[gpuNum],
                *ntt_handlers_lvl02[gpuNum]);
    }
    else {
        __OrBootstrap__<brP, brP::targetP::μ, iksP>
            <<<1, NUM_THREAD4BLOCKBINARY_GATE<typename brP::targetP>,
               MEM4HOMGATE_BINARY_DYN<typename brP::targetP>, st>>>(
                out, in0, in1, bk_ntts[gpuNum], ksk_devs[gpuNum],
                *ntt_handlers[gpuNum]);
    }
#endif
    CuCheckError();
}
#define INST(brP, μ, iksP)                                                \
    template void OrBootstrap<brP, μ, iksP>(                              \
        typename iksP::targetP::T* const out,                             \
        const typename brP::domainP::T* const in0,                        \
        const typename brP::domainP::T* const in1, const cudaStream_t st, \
        const int gpuNum)
INST(TFHEpp::lvl01param, TFHEpp::lvl1param::μ, TFHEpp::lvl10param);
INST(TFHEpp::lvl02param, TFHEpp::lvl2param::μ, TFHEpp::lvl20param);
#undef INST
template <class iksP, class brP, typename brP::targetP::T μ>
void OrBootstrap(typename brP::targetP::T* const out,
                 const typename iksP::domainP::T* const in0,
                 const typename iksP::domainP::T* const in1,
                 const cudaStream_t st, const int gpuNum)
{
#ifdef USE_KEY_BUNDLE
    if constexpr (sizeof(typename brP::targetP::T) == 8) {
        cudaFuncSetAttribute(__OrBootstrapKB__<iksP, brP, brP::targetP::μ>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize,
                             MEM4HOMGATE_DYN<typename brP::targetP>);
        __OrBootstrapKB__<iksP, brP, μ>
            <<<1, NUM_THREAD4HOMGATE<typename brP::targetP>,
               MEM4HOMGATE_DYN<typename brP::targetP>, st>>>(
                out, in0, in1, bk_ntts_lvl02[gpuNum], ksk_devs_lvl20[gpuNum],
                one_trgsw_ntt_devs_lvl02[gpuNum], xai_ntt_devs_lvl02[gpuNum],
                *ntt_handlers_lvl02[gpuNum]);
    }
    else {
        cudaFuncSetAttribute(__OrBootstrapKB__<iksP, brP, brP::targetP::μ>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize,
                             MEM4HOMGATE_DYN<typename brP::targetP>);
        __OrBootstrapKB__<iksP, brP, μ>
            <<<1, NUM_THREAD4HOMGATE<typename brP::targetP>,
               MEM4HOMGATE_DYN<typename brP::targetP>, st>>>(
                out, in0, in1, bk_ntts[gpuNum], ksk_devs[gpuNum],
                one_trgsw_ntt_devs[gpuNum], xai_ntt_devs[gpuNum],
                *ntt_handlers[gpuNum]);
    }
#else
    ConfigureGateSharedMemory(__OrBootstrap__<iksP, brP, brP::targetP::μ>,
                              MEM4RAWBINARYGATE_DYN<brP>);
    if constexpr (sizeof(typename brP::targetP::T) == 8) {
        __OrBootstrap__<iksP, brP, μ>
            <<<1, NUM_THREAD4BLOCKBINARY_GATE<typename brP::targetP>,
               MEM4RAWBINARYGATE_DYN<brP>, st>>>(
                out, in0, in1, bk_ntts_lvl02[gpuNum], ksk_devs_lvl20[gpuNum],
                *ntt_handlers_lvl02[gpuNum]);
    }
    else {
        __OrBootstrap__<iksP, brP, μ>
            <<<1, NUM_THREAD4BLOCKBINARY_GATE<typename brP::targetP>,
               MEM4RAWBINARYGATE_DYN<brP>, st>>>(
                out, in0, in1, bk_ntts[gpuNum], ksk_devs[gpuNum],
                *ntt_handlers[gpuNum]);
    }
#endif
    CuCheckError();
}
#define INST(iksP, brP, μ)                                                 \
    template void OrBootstrap<iksP, brP, μ>(                               \
        typename brP::targetP::T* const out,                               \
        const typename iksP::domainP::T* const in0,                        \
        const typename iksP::domainP::T* const in1, const cudaStream_t st, \
        const int gpuNum)
INST(TFHEpp::lvl10param, TFHEpp::lvl01param, TFHEpp::lvl1param::μ);
INST(TFHEpp::lvl20param, TFHEpp::lvl02param, TFHEpp::lvl2param::μ);
#undef INST

template <class brP, typename brP::targetP::T μ, class iksP>
void OrYNBootstrap(typename iksP::targetP::T* const out,
                   const typename brP::domainP::T* const in0,
                   const typename brP::domainP::T* const in1,
                   const cudaStream_t st, const int gpuNum)
{
#ifdef USE_KEY_BUNDLE
    if constexpr (sizeof(typename brP::targetP::T) == 8) {
        cudaFuncSetAttribute(__OrYNBootstrapKB__<brP, brP::targetP::μ, iksP>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize,
                             MEM4HOMGATE_DYN<typename brP::targetP>);
        __OrYNBootstrapKB__<brP, μ, iksP>
            <<<1, NUM_THREAD4HOMGATE<typename brP::targetP>,
               MEM4HOMGATE_DYN<typename brP::targetP>, st>>>(
                out, in0, in1, bk_ntts_lvl02[gpuNum], ksk_devs_lvl20[gpuNum],
                one_trgsw_ntt_devs_lvl02[gpuNum], xai_ntt_devs_lvl02[gpuNum],
                *ntt_handlers_lvl02[gpuNum]);
    }
    else {
        cudaFuncSetAttribute(__OrYNBootstrapKB__<brP, brP::targetP::μ, iksP>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize,
                             MEM4HOMGATE_DYN<typename brP::targetP>);
        __OrYNBootstrapKB__<brP, μ, iksP>
            <<<1, NUM_THREAD4HOMGATE<typename brP::targetP>,
               MEM4HOMGATE_DYN<typename brP::targetP>, st>>>(
                out, in0, in1, bk_ntts[gpuNum], ksk_devs[gpuNum],
                one_trgsw_ntt_devs[gpuNum], xai_ntt_devs[gpuNum],
                *ntt_handlers[gpuNum]);
    }
#else
    ConfigureGateSharedMemory(__OrYNBootstrap__<brP, brP::targetP::μ, iksP>,
                              MEM4HOMGATE_BINARY_DYN<typename brP::targetP>);
    if constexpr (sizeof(typename brP::targetP::T) == 8) {
        __OrYNBootstrap__<brP, brP::targetP::μ, iksP>
            <<<1, NUM_THREAD4BLOCKBINARY_GATE<typename brP::targetP>,
               MEM4HOMGATE_BINARY_DYN<typename brP::targetP>, st>>>(
                out, in0, in1, bk_ntts_lvl02[gpuNum], ksk_devs_lvl20[gpuNum],
                *ntt_handlers_lvl02[gpuNum]);
    }
    else {
        __OrYNBootstrap__<brP, brP::targetP::μ, iksP>
            <<<1, NUM_THREAD4BLOCKBINARY_GATE<typename brP::targetP>,
               MEM4HOMGATE_BINARY_DYN<typename brP::targetP>, st>>>(
                out, in0, in1, bk_ntts[gpuNum], ksk_devs[gpuNum],
                *ntt_handlers[gpuNum]);
    }
#endif
    CuCheckError();
}
#define INST(brP, μ, iksP)                                                \
    template void OrYNBootstrap<brP, μ, iksP>(                            \
        typename iksP::targetP::T* const out,                             \
        const typename brP::domainP::T* const in0,                        \
        const typename brP::domainP::T* const in1, const cudaStream_t st, \
        const int gpuNum)
INST(TFHEpp::lvl01param, TFHEpp::lvl1param::μ, TFHEpp::lvl10param);
INST(TFHEpp::lvl02param, TFHEpp::lvl2param::μ, TFHEpp::lvl20param);
#undef INST
template <class iksP, class brP, typename brP::targetP::T μ>
void OrYNBootstrap(typename brP::targetP::T* const out,
                   const typename iksP::domainP::T* const in0,
                   const typename iksP::domainP::T* const in1,
                   const cudaStream_t st, const int gpuNum)
{
#ifdef USE_KEY_BUNDLE
    if constexpr (sizeof(typename brP::targetP::T) == 8) {
        cudaFuncSetAttribute(__OrYNBootstrapKB__<iksP, brP, brP::targetP::μ>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize,
                             MEM4HOMGATE_DYN<typename brP::targetP>);
        __OrYNBootstrapKB__<iksP, brP, μ>
            <<<1, NUM_THREAD4HOMGATE<typename brP::targetP>,
               MEM4HOMGATE_DYN<typename brP::targetP>, st>>>(
                out, in0, in1, bk_ntts_lvl02[gpuNum], ksk_devs_lvl20[gpuNum],
                one_trgsw_ntt_devs_lvl02[gpuNum], xai_ntt_devs_lvl02[gpuNum],
                *ntt_handlers_lvl02[gpuNum]);
    }
    else {
        cudaFuncSetAttribute(__OrYNBootstrapKB__<iksP, brP, brP::targetP::μ>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize,
                             MEM4HOMGATE_DYN<typename brP::targetP>);
        __OrYNBootstrapKB__<iksP, brP, μ>
            <<<1, NUM_THREAD4HOMGATE<typename brP::targetP>,
               MEM4HOMGATE_DYN<typename brP::targetP>, st>>>(
                out, in0, in1, bk_ntts[gpuNum], ksk_devs[gpuNum],
                one_trgsw_ntt_devs[gpuNum], xai_ntt_devs[gpuNum],
                *ntt_handlers[gpuNum]);
    }
#else
    ConfigureGateSharedMemory(__OrYNBootstrap__<iksP, brP, brP::targetP::μ>,
                              MEM4RAWBINARYGATE_DYN<brP>);
    if constexpr (sizeof(typename brP::targetP::T) == 8) {
        __OrYNBootstrap__<iksP, brP, μ>
            <<<1, NUM_THREAD4BLOCKBINARY_GATE<typename brP::targetP>,
               MEM4RAWBINARYGATE_DYN<brP>, st>>>(
                out, in0, in1, bk_ntts_lvl02[gpuNum], ksk_devs_lvl20[gpuNum],
                *ntt_handlers_lvl02[gpuNum]);
    }
    else {
        __OrYNBootstrap__<iksP, brP, μ>
            <<<1, NUM_THREAD4BLOCKBINARY_GATE<typename brP::targetP>,
               MEM4RAWBINARYGATE_DYN<brP>, st>>>(
                out, in0, in1, bk_ntts[gpuNum], ksk_devs[gpuNum],
                *ntt_handlers[gpuNum]);
    }
#endif
    CuCheckError();
}
#define INST(iksP, brP, μ)                                                 \
    template void OrYNBootstrap<iksP, brP, μ>(                             \
        typename brP::targetP::T* const out,                               \
        const typename iksP::domainP::T* const in0,                        \
        const typename iksP::domainP::T* const in1, const cudaStream_t st, \
        const int gpuNum)
INST(TFHEpp::lvl10param, TFHEpp::lvl01param, TFHEpp::lvl1param::μ);
INST(TFHEpp::lvl20param, TFHEpp::lvl02param, TFHEpp::lvl2param::μ);
#undef INST

template <class brP, typename brP::targetP::T μ, class iksP>
void OrNYBootstrap(typename iksP::targetP::T* const out,
                   const typename brP::domainP::T* const in0,
                   const typename brP::domainP::T* const in1,
                   const cudaStream_t st, const int gpuNum)
{
#ifdef USE_KEY_BUNDLE
    if constexpr (sizeof(typename brP::targetP::T) == 8) {
        cudaFuncSetAttribute(__OrNYBootstrapKB__<brP, brP::targetP::μ, iksP>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize,
                             MEM4HOMGATE_DYN<typename brP::targetP>);
        __OrNYBootstrapKB__<brP, μ, iksP>
            <<<1, NUM_THREAD4HOMGATE<typename brP::targetP>,
               MEM4HOMGATE_DYN<typename brP::targetP>, st>>>(
                out, in0, in1, bk_ntts_lvl02[gpuNum], ksk_devs_lvl20[gpuNum],
                one_trgsw_ntt_devs_lvl02[gpuNum], xai_ntt_devs_lvl02[gpuNum],
                *ntt_handlers_lvl02[gpuNum]);
    }
    else {
        cudaFuncSetAttribute(__OrNYBootstrapKB__<brP, brP::targetP::μ, iksP>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize,
                             MEM4HOMGATE_DYN<typename brP::targetP>);
        __OrNYBootstrapKB__<brP, μ, iksP>
            <<<1, NUM_THREAD4HOMGATE<typename brP::targetP>,
               MEM4HOMGATE_DYN<typename brP::targetP>, st>>>(
                out, in0, in1, bk_ntts[gpuNum], ksk_devs[gpuNum],
                one_trgsw_ntt_devs[gpuNum], xai_ntt_devs[gpuNum],
                *ntt_handlers[gpuNum]);
    }
#else
    ConfigureGateSharedMemory(__OrNYBootstrap__<brP, brP::targetP::μ, iksP>,
                              MEM4HOMGATE_BINARY_DYN<typename brP::targetP>);
    if constexpr (sizeof(typename brP::targetP::T) == 8) {
        __OrNYBootstrap__<brP, brP::targetP::μ, iksP>
            <<<1, NUM_THREAD4BLOCKBINARY_GATE<typename brP::targetP>,
               MEM4HOMGATE_BINARY_DYN<typename brP::targetP>, st>>>(
                out, in0, in1, bk_ntts_lvl02[gpuNum], ksk_devs_lvl20[gpuNum],
                *ntt_handlers_lvl02[gpuNum]);
    }
    else {
        __OrNYBootstrap__<brP, brP::targetP::μ, iksP>
            <<<1, NUM_THREAD4BLOCKBINARY_GATE<typename brP::targetP>,
               MEM4HOMGATE_BINARY_DYN<typename brP::targetP>, st>>>(
                out, in0, in1, bk_ntts[gpuNum], ksk_devs[gpuNum],
                *ntt_handlers[gpuNum]);
    }
#endif
    CuCheckError();
}
#define INST(brP, μ, iksP)                                                \
    template void OrNYBootstrap<brP, μ, iksP>(                            \
        typename iksP::targetP::T* const out,                             \
        const typename brP::domainP::T* const in0,                        \
        const typename brP::domainP::T* const in1, const cudaStream_t st, \
        const int gpuNum)
INST(TFHEpp::lvl01param, TFHEpp::lvl1param::μ, TFHEpp::lvl10param);
INST(TFHEpp::lvl02param, TFHEpp::lvl2param::μ, TFHEpp::lvl20param);
#undef INST
template <class iksP, class brP, typename brP::targetP::T μ>
void OrNYBootstrap(typename brP::targetP::T* const out,
                   const typename iksP::domainP::T* const in0,
                   const typename iksP::domainP::T* const in1,
                   const cudaStream_t st, const int gpuNum)
{
#ifdef USE_KEY_BUNDLE
    if constexpr (sizeof(typename brP::targetP::T) == 8) {
        cudaFuncSetAttribute(__OrNYBootstrapKB__<iksP, brP, brP::targetP::μ>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize,
                             MEM4HOMGATE_DYN<typename brP::targetP>);
        __OrNYBootstrapKB__<iksP, brP, μ>
            <<<1, NUM_THREAD4HOMGATE<typename brP::targetP>,
               MEM4HOMGATE_DYN<typename brP::targetP>, st>>>(
                out, in0, in1, bk_ntts_lvl02[gpuNum], ksk_devs_lvl20[gpuNum],
                one_trgsw_ntt_devs_lvl02[gpuNum], xai_ntt_devs_lvl02[gpuNum],
                *ntt_handlers_lvl02[gpuNum]);
    }
    else {
        cudaFuncSetAttribute(__OrNYBootstrapKB__<iksP, brP, brP::targetP::μ>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize,
                             MEM4HOMGATE_DYN<typename brP::targetP>);
        __OrNYBootstrapKB__<iksP, brP, μ>
            <<<1, NUM_THREAD4HOMGATE<typename brP::targetP>,
               MEM4HOMGATE_DYN<typename brP::targetP>, st>>>(
                out, in0, in1, bk_ntts[gpuNum], ksk_devs[gpuNum],
                one_trgsw_ntt_devs[gpuNum], xai_ntt_devs[gpuNum],
                *ntt_handlers[gpuNum]);
    }
#else
    ConfigureGateSharedMemory(__OrNYBootstrap__<iksP, brP, brP::targetP::μ>,
                              MEM4RAWBINARYGATE_DYN<brP>);
    if constexpr (sizeof(typename brP::targetP::T) == 8) {
        __OrNYBootstrap__<iksP, brP, μ>
            <<<1, NUM_THREAD4BLOCKBINARY_GATE<typename brP::targetP>,
               MEM4RAWBINARYGATE_DYN<brP>, st>>>(
                out, in0, in1, bk_ntts_lvl02[gpuNum], ksk_devs_lvl20[gpuNum],
                *ntt_handlers_lvl02[gpuNum]);
    }
    else {
        __OrNYBootstrap__<iksP, brP, μ>
            <<<1, NUM_THREAD4BLOCKBINARY_GATE<typename brP::targetP>,
               MEM4RAWBINARYGATE_DYN<brP>, st>>>(
                out, in0, in1, bk_ntts[gpuNum], ksk_devs[gpuNum],
                *ntt_handlers[gpuNum]);
    }
#endif
    CuCheckError();
}
#define INST(iksP, brP, μ)                                                 \
    template void OrNYBootstrap<iksP, brP, μ>(                             \
        typename brP::targetP::T* const out,                               \
        const typename iksP::domainP::T* const in0,                        \
        const typename iksP::domainP::T* const in1, const cudaStream_t st, \
        const int gpuNum)
INST(TFHEpp::lvl10param, TFHEpp::lvl01param, TFHEpp::lvl1param::μ);
INST(TFHEpp::lvl20param, TFHEpp::lvl02param, TFHEpp::lvl2param::μ);
#undef INST

template <class brP, typename brP::targetP::T μ, class iksP>
void AndBootstrap(typename iksP::targetP::T* const out,
                  const typename brP::domainP::T* const in0,
                  const typename brP::domainP::T* const in1,
                  const cudaStream_t st, const int gpuNum)
{
#ifdef USE_KEY_BUNDLE
    if constexpr (sizeof(typename brP::targetP::T) == 8) {
        cudaFuncSetAttribute(__AndBootstrapKB__<brP, brP::targetP::μ, iksP>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize,
                             MEM4HOMGATE_DYN<typename brP::targetP>);
        __AndBootstrapKB__<brP, μ, iksP>
            <<<1, NUM_THREAD4HOMGATE<typename brP::targetP>,
               MEM4HOMGATE_DYN<typename brP::targetP>, st>>>(
                out, in0, in1, bk_ntts_lvl02[gpuNum], ksk_devs_lvl20[gpuNum],
                one_trgsw_ntt_devs_lvl02[gpuNum], xai_ntt_devs_lvl02[gpuNum],
                *ntt_handlers_lvl02[gpuNum]);
    }
    else {
        cudaFuncSetAttribute(__AndBootstrapKB__<brP, brP::targetP::μ, iksP>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize,
                             MEM4HOMGATE_DYN<typename brP::targetP>);
        __AndBootstrapKB__<brP, μ, iksP>
            <<<1, NUM_THREAD4HOMGATE<typename brP::targetP>,
               MEM4HOMGATE_DYN<typename brP::targetP>, st>>>(
                out, in0, in1, bk_ntts[gpuNum], ksk_devs[gpuNum],
                one_trgsw_ntt_devs[gpuNum], xai_ntt_devs[gpuNum],
                *ntt_handlers[gpuNum]);
    }
#else
    ConfigureGateSharedMemory(__AndBootstrap__<brP, brP::targetP::μ, iksP>,
                              MEM4HOMGATE_BINARY_DYN<typename brP::targetP>);
    if constexpr (sizeof(typename brP::targetP::T) == 8) {
        __AndBootstrap__<brP, brP::targetP::μ, iksP>
            <<<1, NUM_THREAD4BLOCKBINARY_GATE<typename brP::targetP>,
               MEM4HOMGATE_BINARY_DYN<typename brP::targetP>, st>>>(
                out, in0, in1, bk_ntts_lvl02[gpuNum], ksk_devs_lvl20[gpuNum],
                *ntt_handlers_lvl02[gpuNum]);
    }
    else {
        __AndBootstrap__<brP, brP::targetP::μ, iksP>
            <<<1, NUM_THREAD4BLOCKBINARY_GATE<typename brP::targetP>,
               MEM4HOMGATE_BINARY_DYN<typename brP::targetP>, st>>>(
                out, in0, in1, bk_ntts[gpuNum], ksk_devs[gpuNum],
                *ntt_handlers[gpuNum]);
    }
#endif
    CuCheckError();
}
#define INST(brP, μ, iksP)                                                \
    template void AndBootstrap<brP, μ, iksP>(                             \
        typename iksP::targetP::T* const out,                             \
        const typename brP::domainP::T* const in0,                        \
        const typename brP::domainP::T* const in1, const cudaStream_t st, \
        const int gpuNum)
INST(TFHEpp::lvl01param, TFHEpp::lvl1param::μ, TFHEpp::lvl10param);
INST(TFHEpp::lvl02param, TFHEpp::lvl2param::μ, TFHEpp::lvl20param);
#undef INST
template <class iksP, class brP, typename brP::targetP::T μ>
void AndBootstrap(typename brP::targetP::T* const out,
                  const typename iksP::domainP::T* const in0,
                  const typename iksP::domainP::T* const in1,
                  const cudaStream_t st, const int gpuNum)
{
#ifdef USE_KEY_BUNDLE
    if constexpr (sizeof(typename brP::targetP::T) == 8) {
        cudaFuncSetAttribute(__AndBootstrapKB__<iksP, brP, brP::targetP::μ>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize,
                             MEM4HOMGATE_DYN<typename brP::targetP>);
        __AndBootstrapKB__<iksP, brP, μ>
            <<<1, NUM_THREAD4HOMGATE<typename brP::targetP>,
               MEM4HOMGATE_DYN<typename brP::targetP>, st>>>(
                out, in0, in1, bk_ntts_lvl02[gpuNum], ksk_devs_lvl20[gpuNum],
                one_trgsw_ntt_devs_lvl02[gpuNum], xai_ntt_devs_lvl02[gpuNum],
                *ntt_handlers_lvl02[gpuNum]);
    }
    else {
        cudaFuncSetAttribute(__AndBootstrapKB__<iksP, brP, brP::targetP::μ>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize,
                             MEM4HOMGATE_DYN<typename brP::targetP>);
        __AndBootstrapKB__<iksP, brP, μ>
            <<<1, NUM_THREAD4HOMGATE<typename brP::targetP>,
               MEM4HOMGATE_DYN<typename brP::targetP>, st>>>(
                out, in0, in1, bk_ntts[gpuNum], ksk_devs[gpuNum],
                one_trgsw_ntt_devs[gpuNum], xai_ntt_devs[gpuNum],
                *ntt_handlers[gpuNum]);
    }
#else
    ConfigureGateSharedMemory(__AndBootstrap__<iksP, brP, brP::targetP::μ>,
                              MEM4RAWBINARYGATE_DYN<brP>);
    if constexpr (sizeof(typename brP::targetP::T) == 8) {
        __AndBootstrap__<iksP, brP, μ>
            <<<1, NUM_THREAD4BLOCKBINARY_GATE<typename brP::targetP>,
               MEM4RAWBINARYGATE_DYN<brP>, st>>>(
                out, in0, in1, bk_ntts_lvl02[gpuNum], ksk_devs_lvl20[gpuNum],
                *ntt_handlers_lvl02[gpuNum]);
    }
    else {
        __AndBootstrap__<iksP, brP, μ>
            <<<1, NUM_THREAD4BLOCKBINARY_GATE<typename brP::targetP>,
               MEM4RAWBINARYGATE_DYN<brP>, st>>>(
                out, in0, in1, bk_ntts[gpuNum], ksk_devs[gpuNum],
                *ntt_handlers[gpuNum]);
    }
#endif
    CuCheckError();
}
#define INST(iksP, brP, μ)                                                 \
    template void AndBootstrap<iksP, brP, μ>(                              \
        typename brP::targetP::T* const out,                               \
        const typename iksP::domainP::T* const in0,                        \
        const typename iksP::domainP::T* const in1, const cudaStream_t st, \
        const int gpuNum)
INST(TFHEpp::lvl10param, TFHEpp::lvl01param, TFHEpp::lvl1param::μ);
INST(TFHEpp::lvl20param, TFHEpp::lvl02param, TFHEpp::lvl2param::μ);
#undef INST

template <class brP, typename brP::targetP::T μ, class iksP>
void AndYNBootstrap(typename iksP::targetP::T* const out,
                    const typename brP::domainP::T* const in0,
                    const typename brP::domainP::T* const in1,
                    const cudaStream_t st, const int gpuNum)
{
#ifdef USE_KEY_BUNDLE
    if constexpr (sizeof(typename brP::targetP::T) == 8) {
        cudaFuncSetAttribute(__AndYNBootstrapKB__<brP, brP::targetP::μ, iksP>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize,
                             MEM4HOMGATE_DYN<typename brP::targetP>);
        __AndYNBootstrapKB__<brP, μ, iksP>
            <<<1, NUM_THREAD4HOMGATE<typename brP::targetP>,
               MEM4HOMGATE_DYN<typename brP::targetP>, st>>>(
                out, in0, in1, bk_ntts_lvl02[gpuNum], ksk_devs_lvl20[gpuNum],
                one_trgsw_ntt_devs_lvl02[gpuNum], xai_ntt_devs_lvl02[gpuNum],
                *ntt_handlers_lvl02[gpuNum]);
    }
    else {
        cudaFuncSetAttribute(__AndYNBootstrapKB__<brP, brP::targetP::μ, iksP>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize,
                             MEM4HOMGATE_DYN<typename brP::targetP>);
        __AndYNBootstrapKB__<brP, μ, iksP>
            <<<1, NUM_THREAD4HOMGATE<typename brP::targetP>,
               MEM4HOMGATE_DYN<typename brP::targetP>, st>>>(
                out, in0, in1, bk_ntts[gpuNum], ksk_devs[gpuNum],
                one_trgsw_ntt_devs[gpuNum], xai_ntt_devs[gpuNum],
                *ntt_handlers[gpuNum]);
    }
#else
    ConfigureGateSharedMemory(__AndYNBootstrap__<brP, brP::targetP::μ, iksP>,
                              MEM4HOMGATE_BINARY_DYN<typename brP::targetP>);
    if constexpr (sizeof(typename brP::targetP::T) == 8) {
        __AndYNBootstrap__<brP, brP::targetP::μ, iksP>
            <<<1, NUM_THREAD4BLOCKBINARY_GATE<typename brP::targetP>,
               MEM4HOMGATE_BINARY_DYN<typename brP::targetP>, st>>>(
                out, in0, in1, bk_ntts_lvl02[gpuNum], ksk_devs_lvl20[gpuNum],
                *ntt_handlers_lvl02[gpuNum]);
    }
    else {
        __AndYNBootstrap__<brP, brP::targetP::μ, iksP>
            <<<1, NUM_THREAD4BLOCKBINARY_GATE<typename brP::targetP>,
               MEM4HOMGATE_BINARY_DYN<typename brP::targetP>, st>>>(
                out, in0, in1, bk_ntts[gpuNum], ksk_devs[gpuNum],
                *ntt_handlers[gpuNum]);
    }
#endif
    CuCheckError();
}
#define INST(brP, μ, iksP)                                                \
    template void AndYNBootstrap<brP, μ, iksP>(                           \
        typename iksP::targetP::T* const out,                             \
        const typename brP::domainP::T* const in0,                        \
        const typename brP::domainP::T* const in1, const cudaStream_t st, \
        const int gpuNum)
INST(TFHEpp::lvl01param, TFHEpp::lvl1param::μ, TFHEpp::lvl10param);
INST(TFHEpp::lvl02param, TFHEpp::lvl2param::μ, TFHEpp::lvl20param);
#undef INST
template <class iksP, class brP, typename brP::targetP::T μ>
void AndYNBootstrap(typename brP::targetP::T* const out,
                    const typename iksP::domainP::T* const in0,
                    const typename iksP::domainP::T* const in1,
                    const cudaStream_t st, const int gpuNum)
{
#ifdef USE_KEY_BUNDLE
    if constexpr (sizeof(typename brP::targetP::T) == 8) {
        cudaFuncSetAttribute(__AndYNBootstrapKB__<iksP, brP, brP::targetP::μ>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize,
                             MEM4HOMGATE_DYN<typename brP::targetP>);
        __AndYNBootstrapKB__<iksP, brP, μ>
            <<<1, NUM_THREAD4HOMGATE<typename brP::targetP>,
               MEM4HOMGATE_DYN<typename brP::targetP>, st>>>(
                out, in0, in1, bk_ntts_lvl02[gpuNum], ksk_devs_lvl20[gpuNum],
                one_trgsw_ntt_devs_lvl02[gpuNum], xai_ntt_devs_lvl02[gpuNum],
                *ntt_handlers_lvl02[gpuNum]);
    }
    else {
        cudaFuncSetAttribute(__AndYNBootstrapKB__<iksP, brP, brP::targetP::μ>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize,
                             MEM4HOMGATE_DYN<typename brP::targetP>);
        __AndYNBootstrapKB__<iksP, brP, μ>
            <<<1, NUM_THREAD4HOMGATE<typename brP::targetP>,
               MEM4HOMGATE_DYN<typename brP::targetP>, st>>>(
                out, in0, in1, bk_ntts[gpuNum], ksk_devs[gpuNum],
                one_trgsw_ntt_devs[gpuNum], xai_ntt_devs[gpuNum],
                *ntt_handlers[gpuNum]);
    }
#else
    ConfigureGateSharedMemory(__AndYNBootstrap__<iksP, brP, brP::targetP::μ>,
                              MEM4RAWBINARYGATE_DYN<brP>);
    if constexpr (sizeof(typename brP::targetP::T) == 8) {
        __AndYNBootstrap__<iksP, brP, μ>
            <<<1, NUM_THREAD4BLOCKBINARY_GATE<typename brP::targetP>,
               MEM4RAWBINARYGATE_DYN<brP>, st>>>(
                out, in0, in1, bk_ntts_lvl02[gpuNum], ksk_devs_lvl20[gpuNum],
                *ntt_handlers_lvl02[gpuNum]);
    }
    else {
        __AndYNBootstrap__<iksP, brP, μ>
            <<<1, NUM_THREAD4BLOCKBINARY_GATE<typename brP::targetP>,
               MEM4RAWBINARYGATE_DYN<brP>, st>>>(
                out, in0, in1, bk_ntts[gpuNum], ksk_devs[gpuNum],
                *ntt_handlers[gpuNum]);
    }
#endif
    CuCheckError();
}
#define INST(iksP, brP, μ)                                                 \
    template void AndYNBootstrap<iksP, brP, μ>(                            \
        typename brP::targetP::T* const out,                               \
        const typename iksP::domainP::T* const in0,                        \
        const typename iksP::domainP::T* const in1, const cudaStream_t st, \
        const int gpuNum)
INST(TFHEpp::lvl10param, TFHEpp::lvl01param, TFHEpp::lvl1param::μ);
INST(TFHEpp::lvl20param, TFHEpp::lvl02param, TFHEpp::lvl2param::μ);
#undef INST

template <class brP, typename brP::targetP::T μ, class iksP>
void AndNYBootstrap(typename iksP::targetP::T* const out,
                    const typename brP::domainP::T* const in0,
                    const typename brP::domainP::T* const in1,
                    const cudaStream_t st, const int gpuNum)
{
#ifdef USE_KEY_BUNDLE
    if constexpr (sizeof(typename brP::targetP::T) == 8) {
        cudaFuncSetAttribute(__AndNYBootstrapKB__<brP, brP::targetP::μ, iksP>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize,
                             MEM4HOMGATE_DYN<typename brP::targetP>);
        __AndNYBootstrapKB__<brP, μ, iksP>
            <<<1, NUM_THREAD4HOMGATE<typename brP::targetP>,
               MEM4HOMGATE_DYN<typename brP::targetP>, st>>>(
                out, in0, in1, bk_ntts_lvl02[gpuNum], ksk_devs_lvl20[gpuNum],
                one_trgsw_ntt_devs_lvl02[gpuNum], xai_ntt_devs_lvl02[gpuNum],
                *ntt_handlers_lvl02[gpuNum]);
    }
    else {
        cudaFuncSetAttribute(__AndNYBootstrapKB__<brP, brP::targetP::μ, iksP>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize,
                             MEM4HOMGATE_DYN<typename brP::targetP>);
        __AndNYBootstrapKB__<brP, μ, iksP>
            <<<1, NUM_THREAD4HOMGATE<typename brP::targetP>,
               MEM4HOMGATE_DYN<typename brP::targetP>, st>>>(
                out, in0, in1, bk_ntts[gpuNum], ksk_devs[gpuNum],
                one_trgsw_ntt_devs[gpuNum], xai_ntt_devs[gpuNum],
                *ntt_handlers[gpuNum]);
    }
#else
    ConfigureGateSharedMemory(__AndNYBootstrap__<brP, brP::targetP::μ, iksP>,
                              MEM4HOMGATE_BINARY_DYN<typename brP::targetP>);
    if constexpr (sizeof(typename brP::targetP::T) == 8) {
        __AndNYBootstrap__<brP, brP::targetP::μ, iksP>
            <<<1, NUM_THREAD4BLOCKBINARY_GATE<typename brP::targetP>,
               MEM4HOMGATE_BINARY_DYN<typename brP::targetP>, st>>>(
                out, in0, in1, bk_ntts_lvl02[gpuNum], ksk_devs_lvl20[gpuNum],
                *ntt_handlers_lvl02[gpuNum]);
    }
    else {
        __AndNYBootstrap__<brP, brP::targetP::μ, iksP>
            <<<1, NUM_THREAD4BLOCKBINARY_GATE<typename brP::targetP>,
               MEM4HOMGATE_BINARY_DYN<typename brP::targetP>, st>>>(
                out, in0, in1, bk_ntts[gpuNum], ksk_devs[gpuNum],
                *ntt_handlers[gpuNum]);
    }
#endif
    CuCheckError();
}
#define INST(brP, μ, iksP)                                                \
    template void AndNYBootstrap<brP, μ, iksP>(                           \
        typename iksP::targetP::T* const out,                             \
        const typename brP::domainP::T* const in0,                        \
        const typename brP::domainP::T* const in1, const cudaStream_t st, \
        const int gpuNum)
INST(TFHEpp::lvl01param, TFHEpp::lvl1param::μ, TFHEpp::lvl10param);
INST(TFHEpp::lvl02param, TFHEpp::lvl2param::μ, TFHEpp::lvl20param);
#undef INST
template <class iksP, class brP, typename brP::targetP::T μ>
void AndNYBootstrap(typename brP::targetP::T* const out,
                    const typename iksP::domainP::T* const in0,
                    const typename iksP::domainP::T* const in1,
                    const cudaStream_t st, const int gpuNum)
{
#ifdef USE_KEY_BUNDLE
    if constexpr (sizeof(typename brP::targetP::T) == 8) {
        cudaFuncSetAttribute(__AndNYBootstrapKB__<iksP, brP, brP::targetP::μ>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize,
                             MEM4HOMGATE_DYN<typename brP::targetP>);
        __AndNYBootstrapKB__<iksP, brP, μ>
            <<<1, NUM_THREAD4HOMGATE<typename brP::targetP>,
               MEM4HOMGATE_DYN<typename brP::targetP>, st>>>(
                out, in0, in1, bk_ntts_lvl02[gpuNum], ksk_devs_lvl20[gpuNum],
                one_trgsw_ntt_devs_lvl02[gpuNum], xai_ntt_devs_lvl02[gpuNum],
                *ntt_handlers_lvl02[gpuNum]);
    }
    else {
        cudaFuncSetAttribute(__AndNYBootstrapKB__<iksP, brP, brP::targetP::μ>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize,
                             MEM4HOMGATE_DYN<typename brP::targetP>);
        __AndNYBootstrapKB__<iksP, brP, μ>
            <<<1, NUM_THREAD4HOMGATE<typename brP::targetP>,
               MEM4HOMGATE_DYN<typename brP::targetP>, st>>>(
                out, in0, in1, bk_ntts[gpuNum], ksk_devs[gpuNum],
                one_trgsw_ntt_devs[gpuNum], xai_ntt_devs[gpuNum],
                *ntt_handlers[gpuNum]);
    }
#else
    ConfigureGateSharedMemory(__AndNYBootstrap__<iksP, brP, brP::targetP::μ>,
                              MEM4RAWBINARYGATE_DYN<brP>);
    if constexpr (sizeof(typename brP::targetP::T) == 8) {
        __AndNYBootstrap__<iksP, brP, μ>
            <<<1, NUM_THREAD4BLOCKBINARY_GATE<typename brP::targetP>,
               MEM4RAWBINARYGATE_DYN<brP>, st>>>(
                out, in0, in1, bk_ntts_lvl02[gpuNum], ksk_devs_lvl20[gpuNum],
                *ntt_handlers_lvl02[gpuNum]);
    }
    else {
        __AndNYBootstrap__<iksP, brP, μ>
            <<<1, NUM_THREAD4BLOCKBINARY_GATE<typename brP::targetP>,
               MEM4RAWBINARYGATE_DYN<brP>, st>>>(
                out, in0, in1, bk_ntts[gpuNum], ksk_devs[gpuNum],
                *ntt_handlers[gpuNum]);
    }
#endif
    CuCheckError();
}
#define INST(iksP, brP, μ)                                                 \
    template void AndNYBootstrap<iksP, brP, μ>(                            \
        typename brP::targetP::T* const out,                               \
        const typename iksP::domainP::T* const in0,                        \
        const typename iksP::domainP::T* const in1, const cudaStream_t st, \
        const int gpuNum)
INST(TFHEpp::lvl10param, TFHEpp::lvl01param, TFHEpp::lvl1param::μ);
INST(TFHEpp::lvl20param, TFHEpp::lvl02param, TFHEpp::lvl2param::μ);
#undef INST

template <class brP, typename brP::targetP::T μ, class iksP>
void NorBootstrap(typename iksP::targetP::T* const out,
                  const typename brP::domainP::T* const in0,
                  const typename brP::domainP::T* const in1,
                  const cudaStream_t st, const int gpuNum)
{
#ifdef USE_KEY_BUNDLE
    if constexpr (sizeof(typename brP::targetP::T) == 8) {
        cudaFuncSetAttribute(__NorBootstrapKB__<brP, brP::targetP::μ, iksP>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize,
                             MEM4HOMGATE_DYN<typename brP::targetP>);
        __NorBootstrapKB__<brP, μ, iksP>
            <<<1, NUM_THREAD4HOMGATE<typename brP::targetP>,
               MEM4HOMGATE_DYN<typename brP::targetP>, st>>>(
                out, in0, in1, bk_ntts_lvl02[gpuNum], ksk_devs_lvl20[gpuNum],
                one_trgsw_ntt_devs_lvl02[gpuNum], xai_ntt_devs_lvl02[gpuNum],
                *ntt_handlers_lvl02[gpuNum]);
    }
    else {
        cudaFuncSetAttribute(__NorBootstrapKB__<brP, brP::targetP::μ, iksP>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize,
                             MEM4HOMGATE_DYN<typename brP::targetP>);
        __NorBootstrapKB__<brP, μ, iksP>
            <<<1, NUM_THREAD4HOMGATE<typename brP::targetP>,
               MEM4HOMGATE_DYN<typename brP::targetP>, st>>>(
                out, in0, in1, bk_ntts[gpuNum], ksk_devs[gpuNum],
                one_trgsw_ntt_devs[gpuNum], xai_ntt_devs[gpuNum],
                *ntt_handlers[gpuNum]);
    }
#else
    ConfigureGateSharedMemory(__NorBootstrap__<brP, brP::targetP::μ, iksP>,
                              MEM4HOMGATE_BINARY_DYN<typename brP::targetP>);
    if constexpr (sizeof(typename brP::targetP::T) == 8) {
        __NorBootstrap__<brP, brP::targetP::μ, iksP>
            <<<1, NUM_THREAD4BLOCKBINARY_GATE<typename brP::targetP>,
               MEM4HOMGATE_BINARY_DYN<typename brP::targetP>, st>>>(
                out, in0, in1, bk_ntts_lvl02[gpuNum], ksk_devs_lvl20[gpuNum],
                *ntt_handlers_lvl02[gpuNum]);
    }
    else {
        __NorBootstrap__<brP, brP::targetP::μ, iksP>
            <<<1, NUM_THREAD4BLOCKBINARY_GATE<typename brP::targetP>,
               MEM4HOMGATE_BINARY_DYN<typename brP::targetP>, st>>>(
                out, in0, in1, bk_ntts[gpuNum], ksk_devs[gpuNum],
                *ntt_handlers[gpuNum]);
    }
#endif
    CuCheckError();
}
#define INST(brP, μ, iksP)                                                \
    template void NorBootstrap<brP, μ, iksP>(                             \
        typename iksP::targetP::T* const out,                             \
        const typename brP::domainP::T* const in0,                        \
        const typename brP::domainP::T* const in1, const cudaStream_t st, \
        const int gpuNum)
INST(TFHEpp::lvl01param, TFHEpp::lvl1param::μ, TFHEpp::lvl10param);
INST(TFHEpp::lvl02param, TFHEpp::lvl2param::μ, TFHEpp::lvl20param);
#undef INST
template <class iksP, class brP, typename brP::targetP::T μ>
void NorBootstrap(typename brP::targetP::T* const out,
                  const typename iksP::domainP::T* const in0,
                  const typename iksP::domainP::T* const in1,
                  const cudaStream_t st, const int gpuNum)
{
#ifdef USE_KEY_BUNDLE
    if constexpr (sizeof(typename brP::targetP::T) == 8) {
        cudaFuncSetAttribute(__NorBootstrapKB__<iksP, brP, brP::targetP::μ>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize,
                             MEM4HOMGATE_DYN<typename brP::targetP>);
        __NorBootstrapKB__<iksP, brP, μ>
            <<<1, NUM_THREAD4HOMGATE<typename brP::targetP>,
               MEM4HOMGATE_DYN<typename brP::targetP>, st>>>(
                out, in0, in1, bk_ntts_lvl02[gpuNum], ksk_devs_lvl20[gpuNum],
                one_trgsw_ntt_devs_lvl02[gpuNum], xai_ntt_devs_lvl02[gpuNum],
                *ntt_handlers_lvl02[gpuNum]);
    }
    else {
        cudaFuncSetAttribute(__NorBootstrapKB__<iksP, brP, brP::targetP::μ>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize,
                             MEM4HOMGATE_DYN<typename brP::targetP>);
        __NorBootstrapKB__<iksP, brP, μ>
            <<<1, NUM_THREAD4HOMGATE<typename brP::targetP>,
               MEM4HOMGATE_DYN<typename brP::targetP>, st>>>(
                out, in0, in1, bk_ntts[gpuNum], ksk_devs[gpuNum],
                one_trgsw_ntt_devs[gpuNum], xai_ntt_devs[gpuNum],
                *ntt_handlers[gpuNum]);
    }
#else
    ConfigureGateSharedMemory(__NorBootstrap__<iksP, brP, brP::targetP::μ>,
                              MEM4RAWBINARYGATE_DYN<brP>);
    if constexpr (sizeof(typename brP::targetP::T) == 8) {
        __NorBootstrap__<iksP, brP, μ>
            <<<1, NUM_THREAD4BLOCKBINARY_GATE<typename brP::targetP>,
               MEM4RAWBINARYGATE_DYN<brP>, st>>>(
                out, in0, in1, bk_ntts_lvl02[gpuNum], ksk_devs_lvl20[gpuNum],
                *ntt_handlers_lvl02[gpuNum]);
    }
    else {
        __NorBootstrap__<iksP, brP, μ>
            <<<1, NUM_THREAD4BLOCKBINARY_GATE<typename brP::targetP>,
               MEM4RAWBINARYGATE_DYN<brP>, st>>>(
                out, in0, in1, bk_ntts[gpuNum], ksk_devs[gpuNum],
                *ntt_handlers[gpuNum]);
    }
#endif
    CuCheckError();
}
#define INST(iksP, brP, μ)                                                 \
    template void NorBootstrap<iksP, brP, μ>(                              \
        typename brP::targetP::T* const out,                               \
        const typename iksP::domainP::T* const in0,                        \
        const typename iksP::domainP::T* const in1, const cudaStream_t st, \
        const int gpuNum)
INST(TFHEpp::lvl10param, TFHEpp::lvl01param, TFHEpp::lvl1param::μ);
INST(TFHEpp::lvl20param, TFHEpp::lvl02param, TFHEpp::lvl2param::μ);
#undef INST

template <class brP, typename brP::targetP::T μ, class iksP>
void XorBootstrap(typename iksP::targetP::T* const out,
                  const typename brP::domainP::T* const in0,
                  const typename brP::domainP::T* const in1,
                  const cudaStream_t st, const int gpuNum)
{
#ifdef USE_KEY_BUNDLE
    if constexpr (sizeof(typename brP::targetP::T) == 8) {
        cudaFuncSetAttribute(__XorBootstrapKB__<brP, brP::targetP::μ, iksP>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize,
                             MEM4HOMGATE_DYN<typename brP::targetP>);
        __XorBootstrapKB__<brP, μ, iksP>
            <<<1, NUM_THREAD4HOMGATE<typename brP::targetP>,
               MEM4HOMGATE_DYN<typename brP::targetP>, st>>>(
                out, in0, in1, bk_ntts_lvl02[gpuNum], ksk_devs_lvl20[gpuNum],
                one_trgsw_ntt_devs_lvl02[gpuNum], xai_ntt_devs_lvl02[gpuNum],
                *ntt_handlers_lvl02[gpuNum]);
    }
    else {
        cudaFuncSetAttribute(__XorBootstrapKB__<brP, brP::targetP::μ, iksP>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize,
                             MEM4HOMGATE_DYN<typename brP::targetP>);
        __XorBootstrapKB__<brP, μ, iksP>
            <<<1, NUM_THREAD4HOMGATE<typename brP::targetP>,
               MEM4HOMGATE_DYN<typename brP::targetP>, st>>>(
                out, in0, in1, bk_ntts[gpuNum], ksk_devs[gpuNum],
                one_trgsw_ntt_devs[gpuNum], xai_ntt_devs[gpuNum],
                *ntt_handlers[gpuNum]);
    }
#else
    ConfigureGateSharedMemory(__XorBootstrap__<brP, brP::targetP::μ, iksP>,
                              MEM4HOMGATE_BINARY_DYN<typename brP::targetP>);
    if constexpr (sizeof(typename brP::targetP::T) == 8) {
        __XorBootstrap__<brP, brP::targetP::μ, iksP>
            <<<1, NUM_THREAD4BLOCKBINARY_GATE<typename brP::targetP>,
               MEM4HOMGATE_BINARY_DYN<typename brP::targetP>, st>>>(
                out, in0, in1, bk_ntts_lvl02[gpuNum], ksk_devs_lvl20[gpuNum],
                *ntt_handlers_lvl02[gpuNum]);
    }
    else {
        __XorBootstrap__<brP, brP::targetP::μ, iksP>
            <<<1, NUM_THREAD4BLOCKBINARY_GATE<typename brP::targetP>,
               MEM4HOMGATE_BINARY_DYN<typename brP::targetP>, st>>>(
                out, in0, in1, bk_ntts[gpuNum], ksk_devs[gpuNum],
                *ntt_handlers[gpuNum]);
    }
#endif
    CuCheckError();
}
#define INST(brP, μ, iksP)                                                \
    template void XorBootstrap<brP, μ, iksP>(                             \
        typename iksP::targetP::T* const out,                             \
        const typename brP::domainP::T* const in0,                        \
        const typename brP::domainP::T* const in1, const cudaStream_t st, \
        const int gpuNum)
INST(TFHEpp::lvl01param, TFHEpp::lvl1param::μ, TFHEpp::lvl10param);
INST(TFHEpp::lvl02param, TFHEpp::lvl2param::μ, TFHEpp::lvl20param);
#undef INST
template <class iksP, class brP, typename brP::targetP::T μ>
void XorBootstrap(typename brP::targetP::T* const out,
                  const typename iksP::domainP::T* const in0,
                  const typename iksP::domainP::T* const in1,
                  const cudaStream_t st, const int gpuNum)
{
#ifdef USE_KEY_BUNDLE
    if constexpr (sizeof(typename brP::targetP::T) == 8) {
        cudaFuncSetAttribute(__XorBootstrapKB__<iksP, brP, brP::targetP::μ>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize,
                             MEM4HOMGATE_DYN<typename brP::targetP>);
        __XorBootstrapKB__<iksP, brP, μ>
            <<<1, NUM_THREAD4HOMGATE<typename brP::targetP>,
               MEM4HOMGATE_DYN<typename brP::targetP>, st>>>(
                out, in0, in1, bk_ntts_lvl02[gpuNum], ksk_devs_lvl20[gpuNum],
                one_trgsw_ntt_devs_lvl02[gpuNum], xai_ntt_devs_lvl02[gpuNum],
                *ntt_handlers_lvl02[gpuNum]);
    }
    else {
        cudaFuncSetAttribute(__XorBootstrapKB__<iksP, brP, brP::targetP::μ>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize,
                             MEM4HOMGATE_DYN<typename brP::targetP>);
        __XorBootstrapKB__<iksP, brP, μ>
            <<<1, NUM_THREAD4HOMGATE<typename brP::targetP>,
               MEM4HOMGATE_DYN<typename brP::targetP>, st>>>(
                out, in0, in1, bk_ntts[gpuNum], ksk_devs[gpuNum],
                one_trgsw_ntt_devs[gpuNum], xai_ntt_devs[gpuNum],
                *ntt_handlers[gpuNum]);
    }
#else
    ConfigureGateSharedMemory(__XorBootstrap__<iksP, brP, brP::targetP::μ>,
                              MEM4RAWBINARYGATE_DYN<brP>);
    if constexpr (sizeof(typename brP::targetP::T) == 8) {
        __XorBootstrap__<iksP, brP, μ>
            <<<1, NUM_THREAD4BLOCKBINARY_GATE<typename brP::targetP>,
               MEM4RAWBINARYGATE_DYN<brP>, st>>>(
                out, in0, in1, bk_ntts_lvl02[gpuNum], ksk_devs_lvl20[gpuNum],
                *ntt_handlers_lvl02[gpuNum]);
    }
    else {
        __XorBootstrap__<iksP, brP, μ>
            <<<1, NUM_THREAD4BLOCKBINARY_GATE<typename brP::targetP>,
               MEM4RAWBINARYGATE_DYN<brP>, st>>>(
                out, in0, in1, bk_ntts[gpuNum], ksk_devs[gpuNum],
                *ntt_handlers[gpuNum]);
    }
#endif
    CuCheckError();
}
#define INST(iksP, brP, μ)                                                 \
    template void XorBootstrap<iksP, brP, μ>(                              \
        typename brP::targetP::T* const out,                               \
        const typename iksP::domainP::T* const in0,                        \
        const typename iksP::domainP::T* const in1, const cudaStream_t st, \
        const int gpuNum)
INST(TFHEpp::lvl10param, TFHEpp::lvl01param, TFHEpp::lvl1param::μ);
INST(TFHEpp::lvl20param, TFHEpp::lvl02param, TFHEpp::lvl2param::μ);
#undef INST

template <class brP, typename brP::targetP::T μ, class iksP>
void XnorBootstrap(typename iksP::targetP::T* const out,
                   const typename brP::domainP::T* const in0,
                   const typename brP::domainP::T* const in1,
                   const cudaStream_t st, const int gpuNum)
{
#ifdef USE_KEY_BUNDLE
    if constexpr (sizeof(typename brP::targetP::T) == 8) {
        cudaFuncSetAttribute(__XnorBootstrapKB__<brP, brP::targetP::μ, iksP>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize,
                             MEM4HOMGATE_DYN<typename brP::targetP>);
        __XnorBootstrapKB__<brP, μ, iksP>
            <<<1, NUM_THREAD4HOMGATE<typename brP::targetP>,
               MEM4HOMGATE_DYN<typename brP::targetP>, st>>>(
                out, in0, in1, bk_ntts_lvl02[gpuNum], ksk_devs_lvl20[gpuNum],
                one_trgsw_ntt_devs_lvl02[gpuNum], xai_ntt_devs_lvl02[gpuNum],
                *ntt_handlers_lvl02[gpuNum]);
    }
    else {
        cudaFuncSetAttribute(__XnorBootstrapKB__<brP, brP::targetP::μ, iksP>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize,
                             MEM4HOMGATE_DYN<typename brP::targetP>);
        __XnorBootstrapKB__<brP, μ, iksP>
            <<<1, NUM_THREAD4HOMGATE<typename brP::targetP>,
               MEM4HOMGATE_DYN<typename brP::targetP>, st>>>(
                out, in0, in1, bk_ntts[gpuNum], ksk_devs[gpuNum],
                one_trgsw_ntt_devs[gpuNum], xai_ntt_devs[gpuNum],
                *ntt_handlers[gpuNum]);
    }
#else
    ConfigureGateSharedMemory(__XnorBootstrap__<brP, brP::targetP::μ, iksP>,
                              MEM4HOMGATE_BINARY_DYN<typename brP::targetP>);
    if constexpr (sizeof(typename brP::targetP::T) == 8) {
        __XnorBootstrap__<brP, brP::targetP::μ, iksP>
            <<<1, NUM_THREAD4BLOCKBINARY_GATE<typename brP::targetP>,
               MEM4HOMGATE_BINARY_DYN<typename brP::targetP>, st>>>(
                out, in0, in1, bk_ntts_lvl02[gpuNum], ksk_devs_lvl20[gpuNum],
                *ntt_handlers_lvl02[gpuNum]);
    }
    else {
        __XnorBootstrap__<brP, brP::targetP::μ, iksP>
            <<<1, NUM_THREAD4BLOCKBINARY_GATE<typename brP::targetP>,
               MEM4HOMGATE_BINARY_DYN<typename brP::targetP>, st>>>(
                out, in0, in1, bk_ntts[gpuNum], ksk_devs[gpuNum],
                *ntt_handlers[gpuNum]);
    }
#endif
    CuCheckError();
}
#define INST(brP, μ, iksP)                                                \
    template void XnorBootstrap<brP, μ, iksP>(                            \
        typename iksP::targetP::T* const out,                             \
        const typename brP::domainP::T* const in0,                        \
        const typename brP::domainP::T* const in1, const cudaStream_t st, \
        const int gpuNum)
INST(TFHEpp::lvl01param, TFHEpp::lvl1param::μ, TFHEpp::lvl10param);
INST(TFHEpp::lvl02param, TFHEpp::lvl2param::μ, TFHEpp::lvl20param);
#undef INST
template <class iksP, class brP, typename brP::targetP::T μ>
void XnorBootstrap(typename brP::targetP::T* const out,
                   const typename iksP::domainP::T* const in0,
                   const typename iksP::domainP::T* const in1,
                   const cudaStream_t st, const int gpuNum)
{
#ifdef USE_KEY_BUNDLE
    if constexpr (sizeof(typename brP::targetP::T) == 8) {
        cudaFuncSetAttribute(__XnorBootstrapKB__<iksP, brP, brP::targetP::μ>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize,
                             MEM4HOMGATE_DYN<typename brP::targetP>);
        __XnorBootstrapKB__<iksP, brP, μ>
            <<<1, NUM_THREAD4HOMGATE<typename brP::targetP>,
               MEM4HOMGATE_DYN<typename brP::targetP>, st>>>(
                out, in0, in1, bk_ntts_lvl02[gpuNum], ksk_devs_lvl20[gpuNum],
                one_trgsw_ntt_devs_lvl02[gpuNum], xai_ntt_devs_lvl02[gpuNum],
                *ntt_handlers_lvl02[gpuNum]);
    }
    else {
        cudaFuncSetAttribute(__XnorBootstrapKB__<iksP, brP, brP::targetP::μ>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize,
                             MEM4HOMGATE_DYN<typename brP::targetP>);
        __XnorBootstrapKB__<iksP, brP, μ>
            <<<1, NUM_THREAD4HOMGATE<typename brP::targetP>,
               MEM4HOMGATE_DYN<typename brP::targetP>, st>>>(
                out, in0, in1, bk_ntts[gpuNum], ksk_devs[gpuNum],
                one_trgsw_ntt_devs[gpuNum], xai_ntt_devs[gpuNum],
                *ntt_handlers[gpuNum]);
    }
#else
    ConfigureGateSharedMemory(__XnorBootstrap__<iksP, brP, brP::targetP::μ>,
                              MEM4RAWBINARYGATE_DYN<brP>);
    if constexpr (sizeof(typename brP::targetP::T) == 8) {
        __XnorBootstrap__<iksP, brP, μ>
            <<<1, NUM_THREAD4BLOCKBINARY_GATE<typename brP::targetP>,
               MEM4RAWBINARYGATE_DYN<brP>, st>>>(
                out, in0, in1, bk_ntts_lvl02[gpuNum], ksk_devs_lvl20[gpuNum],
                *ntt_handlers_lvl02[gpuNum]);
    }
    else {
        __XnorBootstrap__<iksP, brP, μ>
            <<<1, NUM_THREAD4BLOCKBINARY_GATE<typename brP::targetP>,
               MEM4RAWBINARYGATE_DYN<brP>, st>>>(
                out, in0, in1, bk_ntts[gpuNum], ksk_devs[gpuNum],
                *ntt_handlers[gpuNum]);
    }
#endif
    CuCheckError();
}
#define INST(iksP, brP, μ)                                                 \
    template void XnorBootstrap<iksP, brP, μ>(                             \
        typename brP::targetP::T* const out,                               \
        const typename iksP::domainP::T* const in0,                        \
        const typename iksP::domainP::T* const in1, const cudaStream_t st, \
        const int gpuNum)
INST(TFHEpp::lvl10param, TFHEpp::lvl01param, TFHEpp::lvl1param::μ);
INST(TFHEpp::lvl20param, TFHEpp::lvl02param, TFHEpp::lvl2param::μ);
#undef INST

template <class P>
void CopyBootstrap(typename P::T* const out, const typename P::T* const in,
                   const cudaStream_t st, const int gpuNum)
{
    __CopyBootstrap__<P>
        <<<1, std::min(P::n + 1, NUM_THREAD4BLOCKBINARY_GATE<TFHEpp::lvl1param>), 0,
           st>>>(out, in);
    CuCheckError();
}
#define INST(P)                                                   \
    template void CopyBootstrap<P>(typename P::T* const out,      \
                                   const typename P::T* const in, \
                                   const cudaStream_t st, const int gpuNum)
INST(TFHEpp::lvl0param);
INST(TFHEpp::lvl1param);
#undef INST

template <class P>
void NotBootstrap(typename P::T* const out, const typename P::T* const in,
                  const cudaStream_t st, const int gpuNum)
{
    __NotBootstrap__<P>
        <<<1, std::min(P::n + 1, NUM_THREAD4BLOCKBINARY_GATE<TFHEpp::lvl1param>), 0,
           st>>>(out, in);
    CuCheckError();
}
#define INST(P)                                                  \
    template void NotBootstrap<P>(typename P::T* const out,      \
                                  const typename P::T* const in, \
                                  const cudaStream_t st, const int gpuNum)
INST(TFHEpp::lvl0param);
INST(TFHEpp::lvl1param);
#undef INST

template <class brP, typename brP::targetP::T μ, class iksP>
void MuxBootstrap(typename iksP::targetP::T* const out,
                  const typename brP::domainP::T* const inc,
                  const typename brP::domainP::T* const in1,
                  const typename brP::domainP::T* const in0,
                  const cudaStream_t st, const int gpuNum)
{
#ifdef USE_KEY_BUNDLE
    if constexpr (sizeof(typename brP::targetP::T) == 8) {
        cudaFuncSetAttribute(__MuxBootstrapKB__<brP, μ, iksP>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize,
                             MEM4MUXGATE_DYN<typename brP::targetP>);
        __MuxBootstrapKB__<brP, μ, iksP>
            <<<1, NUM_THREAD4HOMGATE<typename brP::targetP>,
               MEM4MUXGATE_DYN<typename brP::targetP>, st>>>(
                out, inc, in1, in0, bk_ntts_lvl02[gpuNum],
                ksk_devs_lvl20[gpuNum], one_trgsw_ntt_devs_lvl02[gpuNum],
                xai_ntt_devs_lvl02[gpuNum], *ntt_handlers_lvl02[gpuNum]);
    }
    else {
        cudaFuncSetAttribute(__MuxBootstrapKB__<brP, μ, iksP>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize,
                             MEM4MUXGATE_DYN<typename brP::targetP>);
        __MuxBootstrapKB__<brP, μ, iksP>
            <<<1, NUM_THREAD4HOMGATE<typename brP::targetP>,
               MEM4MUXGATE_DYN<typename brP::targetP>, st>>>(
                out, inc, in1, in0, bk_ntts[gpuNum], ksk_devs[gpuNum],
                one_trgsw_ntt_devs[gpuNum], xai_ntt_devs[gpuNum],
                *ntt_handlers[gpuNum]);
    }
#else
#if defined(CUFHE_COOPERATIVE_FFT_NAND)
    if constexpr (USE_GPU_FFT_256_BLOCK_BINARY<typename brP::targetP> &&
                  μ == brP::targetP::μ) {
        constexpr size_t shared_bytes =
            brP::targetP::n * sizeof(double2) +
            2 * (brP::targetP::k + 1) * brP::targetP::n * sizeof(typename brP::targetP::T);
        ConfigureGateSharedMemory(ScalarMux2xFFTKernel<brP, iksP, true, false>,
                                  shared_bytes, gpuNum);
        if constexpr (sizeof(typename brP::targetP::T) == 8) {
            ScalarMux2xFFTKernel<brP, iksP, true, false>
                <<<1, CoopFFTThreads, shared_bytes, st>>>(
                    out, inc, in1, in0, bk_ntts_lvl02[gpuNum],
                    ksk_devs_lvl20[gpuNum], *ntt_handlers_lvl02[gpuNum]);
        } else {
            ScalarMux2xFFTKernel<brP, iksP, true, false>
                <<<1, CoopFFTThreads, shared_bytes, st>>>(
                    out, inc, in1, in0, bk_ntts[gpuNum],
                    ksk_devs[gpuNum], *ntt_handlers[gpuNum]);
        }
        CuCheckError();
        return;
    }
#endif
    ConfigureGateSharedMemory(__MuxBootstrap__<brP, μ, iksP>,
                              MEM4MUXGATE_DYN<typename brP::targetP>);
    if constexpr (sizeof(typename brP::targetP::T) == 8) {
        __MuxBootstrap__<brP, μ, iksP>
            <<<1, NUM_THREAD4BLOCKBINARY_GATE<typename brP::targetP>,
               MEM4MUXGATE_DYN<typename brP::targetP>, st>>>(
                out, inc, in1, in0, bk_ntts_lvl02[gpuNum],
                ksk_devs_lvl20[gpuNum], *ntt_handlers_lvl02[gpuNum]);
    }
    else {
        __MuxBootstrap__<brP, μ, iksP>
            <<<1, NUM_THREAD4BLOCKBINARY_GATE<typename brP::targetP>,
               MEM4MUXGATE_DYN<typename brP::targetP>, st>>>(
                out, inc, in1, in0, bk_ntts[gpuNum], ksk_devs[gpuNum],
                *ntt_handlers[gpuNum]);
    }
#endif
    CuCheckError();
}
#define INST(brP, μ, iksP)                                                \
    template void MuxBootstrap<brP, μ, iksP>(                             \
        typename iksP::targetP::T* const out,                             \
        const typename brP::domainP::T* const inc,                        \
        const typename brP::domainP::T* const in1,                        \
        const typename brP::domainP::T* const in0, const cudaStream_t st, \
        const int gpuNum)
INST(TFHEpp::lvl01param, TFHEpp::lvl1param::μ, TFHEpp::lvl10param);
INST(TFHEpp::lvl02param, TFHEpp::lvl2param::μ, TFHEpp::lvl20param);
#undef INST
template <class iksP, class brP, typename brP::targetP::T μ>
void MuxBootstrap(typename brP::targetP::T* const out,
                  const typename iksP::domainP::T* const inc,
                  const typename iksP::domainP::T* const in1,
                  const typename iksP::domainP::T* const in0,
                  const cudaStream_t st, const int gpuNum)
{
#if !defined(USE_KEY_BUNDLE) && !defined(CUFHE_USE_HIP) && CUDART_VERSION >= 10000
    if constexpr (USE_RAW_PAIRED_NTT64<brP>) {
        cudaStreamCaptureStatus capture_status;
        CuSafeCall(cudaStreamIsCapturing(st, &capture_status));
        // The first graph node writes out before the second reads these inputs.
        if (capture_status == cudaStreamCaptureStatusActive &&
            out != inc && out != in0) {
            AndBootstrap<iksP, brP, μ>(out, inc, in1, st, gpuNum);
            constexpr size_t shared_bytes = MEM4RAWBINARYGATE_DYN<brP>;
            ConfigureGateSharedMemory(__RawMuxCombine__<iksP, brP, μ, false>,
                                      shared_bytes);
            __RawMuxCombine__<iksP, brP, μ, false>
                <<<1, NUM_THREAD4BLOCKBINARY_GATE<typename brP::targetP>, shared_bytes, st>>>(
                    out, inc, in0, bk_ntts_lvl02[gpuNum], ksk_devs_lvl20[gpuNum],
                    *ntt_handlers_lvl02[gpuNum]);
            CuCheckError();
            return;
        }
    }
#endif

#ifdef USE_KEY_BUNDLE
    if constexpr (sizeof(typename brP::targetP::T) == 8) {
        cudaFuncSetAttribute(__MuxBootstrapKB__<iksP, brP, μ>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize,
                             MEM4MUXGATE_DYN<typename brP::targetP>);
        __MuxBootstrapKB__<iksP, brP, μ>
            <<<1, NUM_THREAD4HOMGATE<typename brP::targetP>,
               MEM4MUXGATE_DYN<typename brP::targetP>, st>>>(
                out, inc, in1, in0, bk_ntts_lvl02[gpuNum],
                ksk_devs_lvl20[gpuNum], one_trgsw_ntt_devs_lvl02[gpuNum],
                xai_ntt_devs_lvl02[gpuNum], *ntt_handlers_lvl02[gpuNum]);
    }
    else {
        cudaFuncSetAttribute(__MuxBootstrapKB__<iksP, brP, μ>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize,
                             MEM4MUXGATE_DYN<typename brP::targetP>);
        __MuxBootstrapKB__<iksP, brP, μ>
            <<<1, NUM_THREAD4HOMGATE<typename brP::targetP>,
               MEM4MUXGATE_DYN<typename brP::targetP>, st>>>(
                out, inc, in1, in0, bk_ntts[gpuNum], ksk_devs[gpuNum],
                one_trgsw_ntt_devs[gpuNum], xai_ntt_devs[gpuNum],
                *ntt_handlers[gpuNum]);
    }
#else
#if defined(CUFHE_COOPERATIVE_FFT_NAND)
    if constexpr (USE_GPU_FFT_256_BLOCK_BINARY<typename brP::targetP> &&
                  μ == brP::targetP::μ) {
        constexpr size_t shared_bytes =
            brP::targetP::n * sizeof(double2) +
            2 * (brP::targetP::k + 1) * brP::targetP::n * sizeof(typename brP::targetP::T);
        ConfigureGateSharedMemory(ScalarMux2xFFTKernel<brP, iksP, false, false>,
                                  shared_bytes, gpuNum);
        if constexpr (sizeof(typename brP::targetP::T) == 8) {
            ScalarMux2xFFTKernel<brP, iksP, false, false>
                <<<1, CoopFFTThreads, shared_bytes, st>>>(
                    out, inc, in1, in0, bk_ntts_lvl02[gpuNum],
                    ksk_devs_lvl20[gpuNum], *ntt_handlers_lvl02[gpuNum]);
        } else {
            ScalarMux2xFFTKernel<brP, iksP, false, false>
                <<<1, CoopFFTThreads, shared_bytes, st>>>(
                    out, inc, in1, in0, bk_ntts[gpuNum],
                    ksk_devs[gpuNum], *ntt_handlers[gpuNum]);
        }
        CuCheckError();
        return;
    }
#endif
    ConfigureGateSharedMemory(__MuxBootstrap__<iksP, brP, μ>,
                              MEM4MUXGATE_DYN<typename brP::targetP>);
    if constexpr (sizeof(typename brP::targetP::T) == 8) {
        __MuxBootstrap__<iksP, brP, μ>
            <<<1, NUM_THREAD4BLOCKBINARY_GATE<typename brP::targetP>,
               MEM4MUXGATE_DYN<typename brP::targetP>, st>>>(
                out, inc, in1, in0, bk_ntts_lvl02[gpuNum],
                ksk_devs_lvl20[gpuNum], *ntt_handlers_lvl02[gpuNum]);
    }
    else {
        __MuxBootstrap__<iksP, brP, μ>
            <<<1, NUM_THREAD4BLOCKBINARY_GATE<typename brP::targetP>,
               MEM4MUXGATE_DYN<typename brP::targetP>, st>>>(
                out, inc, in1, in0, bk_ntts[gpuNum], ksk_devs[gpuNum],
                *ntt_handlers[gpuNum]);
    }
#endif
    CuCheckError();
}
#define INST(iksP, brP, μ)                                                 \
    template void MuxBootstrap<iksP, brP, μ>(                              \
        typename brP::targetP::T* const out,                               \
        const typename iksP::domainP::T* const inc,                        \
        const typename iksP::domainP::T* const in1,                        \
        const typename iksP::domainP::T* const in0, const cudaStream_t st, \
        const int gpuNum)
INST(TFHEpp::lvl10param, TFHEpp::lvl01param, TFHEpp::lvl1param::μ);
INST(TFHEpp::lvl20param, TFHEpp::lvl02param, TFHEpp::lvl2param::μ);
#undef INST

template <class iksP, class brP, typename brP::targetP::T μ>
void NMuxBootstrap(typename brP::targetP::T* const out,
                   const typename iksP::domainP::T* const inc,
                   const typename iksP::domainP::T* const in1,
                   const typename iksP::domainP::T* const in0,
                   const cudaStream_t st, const int gpuNum)
{
#if !defined(USE_KEY_BUNDLE) && !defined(CUFHE_USE_HIP) && CUDART_VERSION >= 10000
    if constexpr (USE_RAW_PAIRED_NTT64<brP>) {
        cudaStreamCaptureStatus capture_status;
        CuSafeCall(cudaStreamIsCapturing(st, &capture_status));
        // The first graph node writes out before the second reads these inputs.
        if (capture_status == cudaStreamCaptureStatusActive &&
            out != inc && out != in0) {
            AndBootstrap<iksP, brP, μ>(out, inc, in1, st, gpuNum);
            constexpr size_t shared_bytes = MEM4RAWBINARYGATE_DYN<brP>;
            ConfigureGateSharedMemory(__RawMuxCombine__<iksP, brP, μ, true>,
                                      shared_bytes);
            __RawMuxCombine__<iksP, brP, μ, true>
                <<<1, NUM_THREAD4BLOCKBINARY_GATE<typename brP::targetP>, shared_bytes, st>>>(
                    out, inc, in0, bk_ntts_lvl02[gpuNum], ksk_devs_lvl20[gpuNum],
                    *ntt_handlers_lvl02[gpuNum]);
            CuCheckError();
            return;
        }
    }
#endif

#ifdef USE_KEY_BUNDLE
    if constexpr (sizeof(typename brP::targetP::T) == 8) {
        cudaFuncSetAttribute(__NMuxBootstrapKB__<iksP, brP, μ>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize,
                             MEM4MUXGATE_DYN<typename brP::targetP>);
        __NMuxBootstrapKB__<iksP, brP, μ>
            <<<1, NUM_THREAD4HOMGATE<typename brP::targetP>,
               MEM4MUXGATE_DYN<typename brP::targetP>, st>>>(
                out, inc, in1, in0, bk_ntts_lvl02[gpuNum],
                ksk_devs_lvl20[gpuNum], one_trgsw_ntt_devs_lvl02[gpuNum],
                xai_ntt_devs_lvl02[gpuNum], *ntt_handlers_lvl02[gpuNum]);
    }
    else {
        cudaFuncSetAttribute(__NMuxBootstrapKB__<iksP, brP, μ>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize,
                             MEM4MUXGATE_DYN<typename brP::targetP>);
        __NMuxBootstrapKB__<iksP, brP, μ>
            <<<1, NUM_THREAD4HOMGATE<typename brP::targetP>,
               MEM4MUXGATE_DYN<typename brP::targetP>, st>>>(
                out, inc, in1, in0, bk_ntts[gpuNum], ksk_devs[gpuNum],
                one_trgsw_ntt_devs[gpuNum], xai_ntt_devs[gpuNum],
                *ntt_handlers[gpuNum]);
    }
#else
#if defined(CUFHE_COOPERATIVE_FFT_NAND)
    if constexpr (USE_GPU_FFT_256_BLOCK_BINARY<typename brP::targetP> &&
                  μ == brP::targetP::μ) {
        constexpr size_t shared_bytes =
            brP::targetP::n * sizeof(double2) +
            2 * (brP::targetP::k + 1) * brP::targetP::n * sizeof(typename brP::targetP::T);
        ConfigureGateSharedMemory(ScalarMux2xFFTKernel<brP, iksP, false, true>,
                                  shared_bytes, gpuNum);
        if constexpr (sizeof(typename brP::targetP::T) == 8) {
            ScalarMux2xFFTKernel<brP, iksP, false, true>
                <<<1, CoopFFTThreads, shared_bytes, st>>>(
                    out, inc, in1, in0, bk_ntts_lvl02[gpuNum],
                    ksk_devs_lvl20[gpuNum], *ntt_handlers_lvl02[gpuNum]);
        } else {
            ScalarMux2xFFTKernel<brP, iksP, false, true>
                <<<1, CoopFFTThreads, shared_bytes, st>>>(
                    out, inc, in1, in0, bk_ntts[gpuNum],
                    ksk_devs[gpuNum], *ntt_handlers[gpuNum]);
        }
        CuCheckError();
        return;
    }
#endif
    ConfigureGateSharedMemory(__NMuxBootstrap__<iksP, brP, μ>,
                              MEM4MUXGATE_DYN<typename brP::targetP>);
    if constexpr (sizeof(typename brP::targetP::T) == 8) {
        __NMuxBootstrap__<iksP, brP, μ>
            <<<1, NUM_THREAD4BLOCKBINARY_GATE<typename brP::targetP>,
               MEM4MUXGATE_DYN<typename brP::targetP>, st>>>(
                out, inc, in1, in0, bk_ntts_lvl02[gpuNum],
                ksk_devs_lvl20[gpuNum], *ntt_handlers_lvl02[gpuNum]);
    }
    else {
        __NMuxBootstrap__<iksP, brP, μ>
            <<<1, NUM_THREAD4BLOCKBINARY_GATE<typename brP::targetP>,
               MEM4MUXGATE_DYN<typename brP::targetP>, st>>>(
                out, inc, in1, in0, bk_ntts[gpuNum], ksk_devs[gpuNum],
                *ntt_handlers[gpuNum]);
    }
#endif
    CuCheckError();
}
#define INST(iksP, brP, μ)                                                 \
    template void NMuxBootstrap<iksP, brP, μ>(                             \
        typename brP::targetP::T* const out,                               \
        const typename iksP::domainP::T* const inc,                        \
        const typename iksP::domainP::T* const in1,                        \
        const typename iksP::domainP::T* const in0, const cudaStream_t st, \
        const int gpuNum)
INST(TFHEpp::lvl10param, TFHEpp::lvl01param, TFHEpp::lvl1param::μ);
INST(TFHEpp::lvl20param, TFHEpp::lvl02param, TFHEpp::lvl2param::μ);
#undef INST
template <class brP, typename brP::targetP::T μ, class iksP>
void NMuxBootstrap(typename iksP::targetP::T* const out,
                   const typename brP::domainP::T* const inc,
                   const typename brP::domainP::T* const in1,
                   const typename brP::domainP::T* const in0,
                   const cudaStream_t st, const int gpuNum)
{
#ifdef USE_KEY_BUNDLE
    if constexpr (sizeof(typename brP::targetP::T) == 8) {
        cudaFuncSetAttribute(__NMuxBootstrapKB__<brP, μ, iksP>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize,
                             MEM4MUXGATE_DYN<typename brP::targetP>);
        __NMuxBootstrapKB__<brP, μ, iksP>
            <<<1, NUM_THREAD4HOMGATE<typename brP::targetP>,
               MEM4MUXGATE_DYN<typename brP::targetP>, st>>>(
                out, inc, in1, in0, bk_ntts_lvl02[gpuNum],
                ksk_devs_lvl20[gpuNum], one_trgsw_ntt_devs_lvl02[gpuNum],
                xai_ntt_devs_lvl02[gpuNum], *ntt_handlers_lvl02[gpuNum]);
    }
    else {
        cudaFuncSetAttribute(__NMuxBootstrapKB__<brP, μ, iksP>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize,
                             MEM4MUXGATE_DYN<typename brP::targetP>);
        __NMuxBootstrapKB__<brP, μ, iksP>
            <<<1, NUM_THREAD4HOMGATE<typename brP::targetP>,
               MEM4MUXGATE_DYN<typename brP::targetP>, st>>>(
                out, inc, in1, in0, bk_ntts[gpuNum], ksk_devs[gpuNum],
                one_trgsw_ntt_devs[gpuNum], xai_ntt_devs[gpuNum],
                *ntt_handlers[gpuNum]);
    }
#else
#if defined(CUFHE_COOPERATIVE_FFT_NAND)
    if constexpr (USE_GPU_FFT_256_BLOCK_BINARY<typename brP::targetP> &&
                  μ == brP::targetP::μ) {
        constexpr size_t shared_bytes =
            brP::targetP::n * sizeof(double2) +
            2 * (brP::targetP::k + 1) * brP::targetP::n * sizeof(typename brP::targetP::T);
        ConfigureGateSharedMemory(ScalarMux2xFFTKernel<brP, iksP, true, true>,
                                  shared_bytes, gpuNum);
        if constexpr (sizeof(typename brP::targetP::T) == 8) {
            ScalarMux2xFFTKernel<brP, iksP, true, true>
                <<<1, CoopFFTThreads, shared_bytes, st>>>(
                    out, inc, in1, in0, bk_ntts_lvl02[gpuNum],
                    ksk_devs_lvl20[gpuNum], *ntt_handlers_lvl02[gpuNum]);
        } else {
            ScalarMux2xFFTKernel<brP, iksP, true, true>
                <<<1, CoopFFTThreads, shared_bytes, st>>>(
                    out, inc, in1, in0, bk_ntts[gpuNum],
                    ksk_devs[gpuNum], *ntt_handlers[gpuNum]);
        }
        CuCheckError();
        return;
    }
#endif
    ConfigureGateSharedMemory(__NMuxBootstrap__<brP, μ, iksP>,
                              MEM4MUXGATE_DYN<typename brP::targetP>);
    if constexpr (sizeof(typename brP::targetP::T) == 8) {
        __NMuxBootstrap__<brP, μ, iksP>
            <<<1, NUM_THREAD4BLOCKBINARY_GATE<typename brP::targetP>,
               MEM4MUXGATE_DYN<typename brP::targetP>, st>>>(
                out, inc, in1, in0, bk_ntts_lvl02[gpuNum],
                ksk_devs_lvl20[gpuNum], *ntt_handlers_lvl02[gpuNum]);
    }
    else {
        __NMuxBootstrap__<brP, μ, iksP>
            <<<1, NUM_THREAD4BLOCKBINARY_GATE<typename brP::targetP>,
               MEM4MUXGATE_DYN<typename brP::targetP>, st>>>(
                out, inc, in1, in0, bk_ntts[gpuNum], ksk_devs[gpuNum],
                *ntt_handlers[gpuNum]);
    }
#endif
    CuCheckError();
}
#define INST(brP, μ, iksP)                                                \
    template void NMuxBootstrap<brP, μ, iksP>(                            \
        typename iksP::targetP::T* const out,                             \
        const typename brP::domainP::T* const inc,                        \
        const typename brP::domainP::T* const in1,                        \
        const typename brP::domainP::T* const in0, const cudaStream_t st, \
        const int gpuNum)
INST(TFHEpp::lvl01param, TFHEpp::lvl1param::μ, TFHEpp::lvl10param);
INST(TFHEpp::lvl02param, TFHEpp::lvl2param::μ, TFHEpp::lvl20param);
#undef INST

template <class P>
__global__ void __NotBootstrapBatchKernel__(
    typename P::T* wire_out, size_t out_stride,
    const typename P::T* wire_in, size_t in_stride,
    const IndexedNotOp* ops, uint32_t count)
{
    constexpr uint32_t elems = P::k * P::n + 1;
    const uint32_t idx = blockIdx.x;
    if (idx >= count) return;
    const IndexedNotOp op = ops[idx];
    typename P::T* out = wire_out + size_t(op.out_idx) * out_stride;
    const typename P::T* in = wire_in + size_t(op.in_idx) * in_stride;
    for (uint32_t i = threadIdx.x; i < elems; i += blockDim.x)
        out[i] = -in[i];
}

template <class P>
void NotBootstrapBatch(typename P::T* wire_out, size_t out_stride,
                       const typename P::T* wire_in, size_t in_stride,
                       const IndexedNotOp* d_ops, uint32_t count,
                       cudaStream_t st, int gpuNum)
{
    if (count == 0) return;
    CuSafeCall(cudaSetDevice(gpuNum));
    __NotBootstrapBatchKernel__<P><<<count, 256, 0, st>>>(
        wire_out, out_stride, wire_in, in_stride, d_ops, count);
    CuCheckError();
}
template void NotBootstrapBatch<TFHEpp::lvl0param>(
    TFHEpp::lvl0param::T*, size_t, const TFHEpp::lvl0param::T*, size_t,
    const IndexedNotOp*, uint32_t, cudaStream_t, int);
template void NotBootstrapBatch<TFHEpp::lvl1param>(
    TFHEpp::lvl1param::T*, size_t, const TFHEpp::lvl1param::T*, size_t,
    const IndexedNotOp*, uint32_t, cudaStream_t, int);

template <class brP, typename brP::targetP::T μ, class iksP>
void MixedGateBootstrapBatch(
    typename iksP::targetP::T* wire_out, size_t out_stride,
    const typename brP::domainP::T* wire_in, size_t in_stride,
    const IndexedGateOp* d_ops, uint32_t num_binary, uint32_t num_mux,
    cudaStream_t st, int gpuNum)
{
    const uint32_t total_ops = num_binary + num_mux;
    if (total_ops == 0) return;
    CuSafeCall(cudaSetDevice(gpuNum));
#if defined(CUFHE_COOPERATIVE_FFT_NAND)
    if constexpr (USE_GPU_FFT_256_BLOCK_BINARY<typename brP::targetP> &&
                  μ == brP::targetP::μ) {
        if (TryCooperativeFFTMixedGateBatch<brP, iksP, true>(
                wire_out, out_stride, wire_in, in_stride, d_ops,
                num_binary, num_mux, st, gpuNum))
            return;
        const auto& prop = GetCachedDeviceInfo(gpuNum).prop;
        constexpr bool is_lvl02 = std::is_same_v<brP, TFHEpp::lvl02param>;
        const double2* bk = is_lvl02 ? bk_ntts_lvl02[gpuNum] : bk_ntts[gpuNum];
        const typename iksP::targetP::T* ksk =
            is_lvl02 ? ksk_devs_lvl20[gpuNum] : ksk_devs[gpuNum];
        auto ntt = [&]() {
            if constexpr (is_lvl02) return *ntt_handlers_lvl02[gpuNum];
            else return *ntt_handlers[gpuNum];
        }();
        static const uint32_t fft4x_min_br = []() -> uint32_t {
            const char* env = std::getenv("TANGOR_FFT4X_MIN_BR");
            if (!env || !*env) return UINT32_MAX;
            const long v = std::strtol(env, nullptr, 10);
            return v > 0 ? static_cast<uint32_t>(v) : UINT32_MAX;
        }();
        const uint32_t total_br = num_binary + 2 * num_mux;
        if constexpr (!is_lvl02) {
            if (total_br >= fft4x_min_br) {
                constexpr size_t shared_bytes4 =
                    brP::targetP::n * sizeof(double2) +
                    4 * (brP::targetP::k + 1) * brP::targetP::n * sizeof(typename brP::targetP::T);
                ConfigureGateSharedMemory(
                    MixedGateBatch4xFFTKernel<true>, shared_bytes4, gpuNum);
                const uint32_t grid_ctas = (num_mux + 1) / 2 + (num_binary + 3) / 4;
                MixedGateBatch4xFFTKernel<true>
                    <<<grid_ctas, CoopFFTThreads, shared_bytes4, st>>>(
                        wire_out, out_stride, wire_in, in_stride, d_ops,
                        num_binary, num_mux, bk, ksk, ntt);
                CuCheckError();
                return;
            }
        }
        if (num_mux == 0 && num_binary <= uint32_t(2 * prop.multiProcessorCount)) {
            constexpr size_t shared_bytes =
                (brP::targetP::n / 2) * sizeof(double2) +
                (brP::targetP::k + 1) * brP::targetP::n * sizeof(typename brP::targetP::T);
            ConfigureGateSharedMemory(
                BinaryGateBatch1xFFTKernel<brP, iksP, true>, shared_bytes, gpuNum);
            BinaryGateBatch1xFFTKernel<brP, iksP, true>
                <<<num_binary, CoopFFTThreads, shared_bytes, st>>>(
                    wire_out, out_stride, wire_in, in_stride, d_ops,
                    bk, ksk, ntt);
            CuCheckError();
            return;
        }
        constexpr size_t shared_bytes =
            brP::targetP::n * sizeof(double2) +
            2 * (brP::targetP::k + 1) * brP::targetP::n * sizeof(typename brP::targetP::T);
        if (num_mux == 0) {
            ConfigureGateSharedMemory(
                BinaryGateBatch2xFFTKernel<brP, iksP, true>, shared_bytes, gpuNum);
            const uint32_t grid_ctas = (num_binary + 1) / 2;
            BinaryGateBatch2xFFTKernel<brP, iksP, true>
                <<<grid_ctas, CoopFFTThreads, shared_bytes, st>>>(
                    wire_out, out_stride, wire_in, in_stride, d_ops,
                    num_binary, bk, ksk, ntt);
            CuCheckError();
            return;
        }
        if (num_binary == 0) {
            ConfigureGateSharedMemory(
                MuxGateBatch2xFFTKernel<brP, iksP, true>, shared_bytes, gpuNum);
            MuxGateBatch2xFFTKernel<brP, iksP, true>
                <<<num_mux, CoopFFTThreads, shared_bytes, st>>>(
                    wire_out, out_stride, wire_in, in_stride, d_ops,
                    bk, ksk, ntt);
            CuCheckError();
            return;
        }
        ConfigureGateSharedMemory(
            MixedGateBatch2xFFTKernel<brP, iksP, true>, shared_bytes, gpuNum);
        const uint32_t grid_ctas = num_mux + (num_binary + 1) / 2;
        MixedGateBatch2xFFTKernel<brP, iksP, true>
            <<<grid_ctas, CoopFFTThreads, shared_bytes, st>>>(
                wire_out, out_stride, wire_in, in_stride, d_ops,
                num_binary, num_mux, bk, ksk, ntt);
        CuCheckError();
        return;
    }
#endif
    // Fallback for non-GPU-FFT builds: copy ops to host and launch per gate.
    std::vector<IndexedGateOp> h_ops(total_ops);
    CuSafeCall(cudaMemcpyAsync(h_ops.data(), d_ops,
                               total_ops * sizeof(IndexedGateOp),
                               cudaMemcpyDeviceToHost, st));
    CuSafeCall(cudaStreamSynchronize(st));
    for (uint32_t i = 0; i < total_ops; ++i) {
        const auto& op = h_ops[i];
        auto* out = wire_out + size_t(op.out_idx) * out_stride;
        const auto* a = wire_in + size_t(op.in0_idx) * in_stride;
        const auto* b = wire_in + size_t(op.in1_idx) * in_stride;
        const auto* c = wire_in + size_t(op.in2_idx) * in_stride;
        switch (static_cast<GateOpKind>(op.kind)) {
        case GateOpKind::AND:   AndBootstrap<brP, μ, iksP>(out, a, b, st, gpuNum); break;
        case GateOpKind::NAND:  NandBootstrap<brP, μ, iksP>(out, a, b, st, gpuNum); break;
        case GateOpKind::ANDYN: AndYNBootstrap<brP, μ, iksP>(out, a, b, st, gpuNum); break;
        case GateOpKind::ANDNY: AndNYBootstrap<brP, μ, iksP>(out, a, b, st, gpuNum); break;
        case GateOpKind::OR:    OrBootstrap<brP, μ, iksP>(out, a, b, st, gpuNum); break;
        case GateOpKind::NOR:   NorBootstrap<brP, μ, iksP>(out, a, b, st, gpuNum); break;
        case GateOpKind::ORYN:  OrYNBootstrap<brP, μ, iksP>(out, a, b, st, gpuNum); break;
        case GateOpKind::ORNY:  OrNYBootstrap<brP, μ, iksP>(out, a, b, st, gpuNum); break;
        case GateOpKind::XOR:   XorBootstrap<brP, μ, iksP>(out, a, b, st, gpuNum); break;
        case GateOpKind::XNOR:  XnorBootstrap<brP, μ, iksP>(out, a, b, st, gpuNum); break;
        case GateOpKind::MUX:   MuxBootstrap<brP, μ, iksP>(out, a, b, c, st, gpuNum); break;
        case GateOpKind::NMUX:  NMuxBootstrap<brP, μ, iksP>(out, a, b, c, st, gpuNum); break;
        }
    }
}
template void MixedGateBootstrapBatch<TFHEpp::lvl01param, TFHEpp::lvl1param::μ, TFHEpp::lvl10param>(
    TFHEpp::lvl0param::T*, size_t, const TFHEpp::lvl0param::T*, size_t,
    const IndexedGateOp*, uint32_t, uint32_t, cudaStream_t, int);

template <class iksP, class brP, typename brP::targetP::T μ>
void MixedGateBootstrapBatch(
    typename brP::targetP::T* wire_out, size_t out_stride,
    const typename iksP::domainP::T* wire_in, size_t in_stride,
    const IndexedGateOp* d_ops, uint32_t num_binary, uint32_t num_mux,
    cudaStream_t st, int gpuNum)
{
    const uint32_t total_ops = num_binary + num_mux;
    if (total_ops == 0) return;
    CuSafeCall(cudaSetDevice(gpuNum));
#if defined(CUFHE_COOPERATIVE_FFT_NAND)
    if constexpr (USE_GPU_FFT_256_BLOCK_BINARY<typename brP::targetP> &&
                  μ == brP::targetP::μ) {
        if (TryCooperativeFFTMixedGateBatch<brP, iksP, false>(
                wire_out, out_stride, wire_in, in_stride, d_ops,
                num_binary, num_mux, st, gpuNum))
            return;
        const auto& prop = GetCachedDeviceInfo(gpuNum).prop;
        constexpr bool is_lvl02 = std::is_same_v<brP, TFHEpp::lvl02param>;
        const double2* bk = is_lvl02 ? bk_ntts_lvl02[gpuNum] : bk_ntts[gpuNum];
        const typename iksP::targetP::T* ksk =
            is_lvl02 ? ksk_devs_lvl20[gpuNum] : ksk_devs[gpuNum];
        auto ntt = [&]() {
            if constexpr (is_lvl02) return *ntt_handlers_lvl02[gpuNum];
            else return *ntt_handlers[gpuNum];
        }();
        static const uint32_t fft4x_min_br = []() -> uint32_t {
            const char* env = std::getenv("TANGOR_FFT4X_MIN_BR");
            if (!env || !*env) return 216u;
            const long v = std::strtol(env, nullptr, 10);
            return v > 0 ? static_cast<uint32_t>(v) : 216u;
        }();
        const uint32_t total_br = num_binary + 2 * num_mux;
        if constexpr (!is_lvl02) {
            if (total_br >= fft4x_min_br) {
                constexpr size_t shared_bytes4 =
                    brP::targetP::n * sizeof(double2) +
                    4 * (brP::targetP::k + 1) * brP::targetP::n * sizeof(typename brP::targetP::T);
                ConfigureGateSharedMemory(
                    MixedGateBatch4xFFTKernel<false>, shared_bytes4, gpuNum);
                const uint32_t grid_ctas = (num_mux + 1) / 2 + (num_binary + 3) / 4;
                MixedGateBatch4xFFTKernel<false>
                    <<<grid_ctas, CoopFFTThreads, shared_bytes4, st>>>(
                        wire_out, out_stride, wire_in, in_stride, d_ops,
                        num_binary, num_mux, bk, ksk, ntt);
                CuCheckError();
                return;
            }
        }
        if (num_mux == 0 && num_binary <= uint32_t(2 * prop.multiProcessorCount)) {
            constexpr size_t shared_bytes =
                (brP::targetP::n / 2) * sizeof(double2) +
                (brP::targetP::k + 1) * brP::targetP::n * sizeof(typename brP::targetP::T);
            ConfigureGateSharedMemory(
                BinaryGateBatch1xFFTKernel<brP, iksP, false>, shared_bytes, gpuNum);
            BinaryGateBatch1xFFTKernel<brP, iksP, false>
                <<<num_binary, CoopFFTThreads, shared_bytes, st>>>(
                    wire_out, out_stride, wire_in, in_stride, d_ops,
                    bk, ksk, ntt);
            CuCheckError();
            return;
        }
        constexpr size_t shared_bytes =
            brP::targetP::n * sizeof(double2) +
            2 * (brP::targetP::k + 1) * brP::targetP::n * sizeof(typename brP::targetP::T);
        if (num_mux == 0) {
            ConfigureGateSharedMemory(
                BinaryGateBatch2xFFTKernel<brP, iksP, false>, shared_bytes, gpuNum);
            const uint32_t grid_ctas = (num_binary + 1) / 2;
            BinaryGateBatch2xFFTKernel<brP, iksP, false>
                <<<grid_ctas, CoopFFTThreads, shared_bytes, st>>>(
                    wire_out, out_stride, wire_in, in_stride, d_ops,
                    num_binary, bk, ksk, ntt);
            CuCheckError();
            return;
        }
        if (num_binary == 0) {
            ConfigureGateSharedMemory(
                MuxGateBatch2xFFTKernel<brP, iksP, false>, shared_bytes, gpuNum);
            MuxGateBatch2xFFTKernel<brP, iksP, false>
                <<<num_mux, CoopFFTThreads, shared_bytes, st>>>(
                    wire_out, out_stride, wire_in, in_stride, d_ops,
                    bk, ksk, ntt);
            CuCheckError();
            return;
        }
        ConfigureGateSharedMemory(
            MixedGateBatch2xFFTKernel<brP, iksP, false>, shared_bytes, gpuNum);
        const uint32_t grid_ctas = num_mux + (num_binary + 1) / 2;
        MixedGateBatch2xFFTKernel<brP, iksP, false>
            <<<grid_ctas, CoopFFTThreads, shared_bytes, st>>>(
                wire_out, out_stride, wire_in, in_stride, d_ops,
                num_binary, num_mux, bk, ksk, ntt);
        CuCheckError();
        return;
    }
#endif
    std::vector<IndexedGateOp> h_ops(total_ops);
    CuSafeCall(cudaMemcpyAsync(h_ops.data(), d_ops,
                               total_ops * sizeof(IndexedGateOp),
                               cudaMemcpyDeviceToHost, st));
    CuSafeCall(cudaStreamSynchronize(st));
    for (uint32_t i = 0; i < total_ops; ++i) {
        const auto& op = h_ops[i];
        auto* out = wire_out + size_t(op.out_idx) * out_stride;
        const auto* a = wire_in + size_t(op.in0_idx) * in_stride;
        const auto* b = wire_in + size_t(op.in1_idx) * in_stride;
        const auto* c = wire_in + size_t(op.in2_idx) * in_stride;
        switch (static_cast<GateOpKind>(op.kind)) {
        case GateOpKind::AND:   AndBootstrap<iksP, brP, μ>(out, a, b, st, gpuNum); break;
        case GateOpKind::NAND:  NandBootstrap<iksP, brP, μ>(out, a, b, st, gpuNum); break;
        case GateOpKind::ANDYN: AndYNBootstrap<iksP, brP, μ>(out, a, b, st, gpuNum); break;
        case GateOpKind::ANDNY: AndNYBootstrap<iksP, brP, μ>(out, a, b, st, gpuNum); break;
        case GateOpKind::OR:    OrBootstrap<iksP, brP, μ>(out, a, b, st, gpuNum); break;
        case GateOpKind::NOR:   NorBootstrap<iksP, brP, μ>(out, a, b, st, gpuNum); break;
        case GateOpKind::ORYN:  OrYNBootstrap<iksP, brP, μ>(out, a, b, st, gpuNum); break;
        case GateOpKind::ORNY:  OrNYBootstrap<iksP, brP, μ>(out, a, b, st, gpuNum); break;
        case GateOpKind::XOR:   XorBootstrap<iksP, brP, μ>(out, a, b, st, gpuNum); break;
        case GateOpKind::XNOR:  XnorBootstrap<iksP, brP, μ>(out, a, b, st, gpuNum); break;
        case GateOpKind::MUX:   MuxBootstrap<iksP, brP, μ>(out, a, b, c, st, gpuNum); break;
        case GateOpKind::NMUX:  NMuxBootstrap<iksP, brP, μ>(out, a, b, c, st, gpuNum); break;
        }
    }
}
template void MixedGateBootstrapBatch<TFHEpp::lvl10param, TFHEpp::lvl01param, TFHEpp::lvl1param::μ>(
    TFHEpp::lvl1param::T*, size_t, const TFHEpp::lvl1param::T*, size_t,
    const IndexedGateOp*, uint32_t, uint32_t, cudaStream_t, int);

void BootstrapTLWE2TRLWEBatch(TFHEpp::lvl1param::T* out, size_t out_stride,
                              const TFHEpp::lvl0param::T* in, size_t in_stride,
                              TFHEpp::lvl1param::T mu, uint32_t count,
                              cudaStream_t st, int gpuNum)
{
    if (count == 0) return;
    CuSafeCall(cudaSetDevice(gpuNum));
#if defined(CUFHE_COOPERATIVE_FFT_NAND)
    if constexpr (USE_GPU_FFT_256_BLOCK_BINARY<TFHEpp::lvl1param>) {
        const auto& dev_info = GetCachedDeviceInfo(gpuNum);
        const cudaDeviceProp& prop = dev_info.prop;
        if (CooperativeFFTDeviceSupported(prop) &&
            count <= uint32_t(prop.multiProcessorCount / 4) &&
            dev_info.mem_pools_supported &&
            gpuNum < static_cast<int>(cooperative_scratch_pools.size()) &&
            cooperative_scratch_pools[gpuNum]) {
            const bool use_eight = count <= uint32_t(prop.multiProcessorCount / 8);
            const int groups = use_eight ? 8 : 4;
            const size_t scratch_per_sample = use_eight
                ? CoopFFTScratchBytes<TFHEpp::lvl01param, 8>()
                : CoopFFTScratchBytes<TFHEpp::lvl01param, 4>();
            const void* kernel = use_eight
                ? reinterpret_cast<const void*>(&CooperativeFFTBootstrapTLWE2TRLWEBatchKernel<8>)
                : reinterpret_cast<const void*>(&CooperativeFFTBootstrapTLWE2TRLWEBatchKernel<4>);
            constexpr size_t shared_bytes = 16384;
            ConfigureGateSharedMemory(kernel, shared_bytes, gpuNum);
            const int active = GetCachedMaxActiveBlocks(kernel, CoopFFTThreads, shared_bytes, gpuNum);
            if (active > 0 && count <= uint32_t(active * prop.multiProcessorCount / groups)) {
                unsigned char* workspace = nullptr;
                CuSafeCall(cudaMallocFromPoolAsync(&workspace,
                    size_t(count) * scratch_per_sample,
                    cooperative_scratch_pools[gpuNum], st));
                const double2* bk = bk_ntts[gpuNum];
                auto ntt = *ntt_handlers[gpuNum];
                void* args[] = {&out, &out_stride, &in, &in_stride, &mu, &bk, &ntt, &workspace};
                const auto launch = cudaLaunchCooperativeKernel(
                    kernel, dim3(groups * count), dim3(CoopFFTThreads), args,
                    shared_bytes, st);
                const auto release = cudaFreeAsync(workspace, st);
                CuSafeCall(launch);
                CuSafeCall(release);
                return;
            }
        }
        static const uint32_t fft4x_min_ram = []() -> uint32_t {
            const char* env = std::getenv("TANGOR_FFT4X_MIN_BR");
            if (!env || !*env) return UINT32_MAX;
            const long v = std::strtol(env, nullptr, 10);
            return v > 0 ? static_cast<uint32_t>(v) : UINT32_MAX;
        }();
        if (count >= fft4x_min_ram) {
            constexpr size_t shared_bytes4 =
                TFHEpp::lvl1param::n * sizeof(double2) +
                8 * TFHEpp::lvl1param::n * sizeof(TFHEpp::lvl1param::T);
            ConfigureGateSharedMemory(BootstrapTLWE2TRLWEBatch4xFFTKernel, shared_bytes4, gpuNum);
            const uint32_t grid_ctas = (count + 3) / 4;
            BootstrapTLWE2TRLWEBatch4xFFTKernel<<<grid_ctas, CoopFFTThreads, shared_bytes4, st>>>(
                out, out_stride, in, in_stride, mu, count, bk_ntts[gpuNum], *ntt_handlers[gpuNum]);
            CuCheckError();
            return;
        }
        if (count <= uint32_t(2 * prop.multiProcessorCount)) {
            constexpr size_t shared_bytes =
                (TFHEpp::lvl1param::n / 2) * sizeof(double2) +
                2 * TFHEpp::lvl1param::n * sizeof(TFHEpp::lvl1param::T);
            ConfigureGateSharedMemory(BootstrapTLWE2TRLWEBatch1xFFTKernel, shared_bytes, gpuNum);
            BootstrapTLWE2TRLWEBatch1xFFTKernel<<<count, CoopFFTThreads, shared_bytes, st>>>(
                out, out_stride, in, in_stride, mu, bk_ntts[gpuNum], *ntt_handlers[gpuNum]);
            CuCheckError();
            return;
        }
        constexpr size_t shared_bytes =
            TFHEpp::lvl1param::n * sizeof(double2) +
            4 * TFHEpp::lvl1param::n * sizeof(TFHEpp::lvl1param::T);
        ConfigureGateSharedMemory(BootstrapTLWE2TRLWEBatch2xFFTKernel, shared_bytes, gpuNum);
        const uint32_t grid_ctas = (count + 1) / 2;
        BootstrapTLWE2TRLWEBatch2xFFTKernel<<<grid_ctas, CoopFFTThreads, shared_bytes, st>>>(
            out, out_stride, in, in_stride, mu, count, bk_ntts[gpuNum], *ntt_handlers[gpuNum]);
        CuCheckError();
        return;
    }
#endif
    for (uint32_t i = 0; i < count; ++i) {
        BootstrapTLWE2TRLWE(out + size_t(i) * out_stride,
                            in + size_t(i) * in_stride, mu, st, gpuNum);
    }
}

void MuxWoSEBootstrapBatch(TFHEpp::lvl1param::T* out, size_t out_stride,
                           const TFHEpp::lvl0param::T* inc, size_t inc_stride,
                           const TFHEpp::lvl0param::T* in1, size_t in1_stride,
                           const TFHEpp::lvl0param::T* in0, size_t in0_stride,
                           uint32_t count, cudaStream_t st, int gpuNum)
{
    if (count == 0) return;
    CuSafeCall(cudaSetDevice(gpuNum));
#if defined(CUFHE_COOPERATIVE_FFT_NAND)
    if constexpr (USE_GPU_FFT_256_BLOCK_BINARY<TFHEpp::lvl1param>) {
        const uint32_t total_br = 2 * count;
        const auto& dev_info = GetCachedDeviceInfo(gpuNum);
        const cudaDeviceProp& prop = dev_info.prop;
        if (CooperativeFFTDeviceSupported(prop) &&
            total_br <= uint32_t(prop.multiProcessorCount / 4) &&
            dev_info.mem_pools_supported &&
            gpuNum < static_cast<int>(cooperative_scratch_pools.size()) &&
            cooperative_scratch_pools[gpuNum]) {
            const bool use_eight = total_br <= uint32_t(prop.multiProcessorCount / 8);
            const int groups = use_eight ? 8 : 4;
            const size_t scratch_per_sample = use_eight
                ? CoopFFTScratchBytes<TFHEpp::lvl01param, 8>()
                : CoopFFTScratchBytes<TFHEpp::lvl01param, 4>();
            const void* kernel = use_eight
                ? reinterpret_cast<const void*>(&CooperativeFFTMuxWoSEBatchKernel<8>)
                : reinterpret_cast<const void*>(&CooperativeFFTMuxWoSEBatchKernel<4>);
            constexpr size_t shared_bytes = 16384;
            ConfigureGateSharedMemory(kernel, shared_bytes, gpuNum);
            const int active = GetCachedMaxActiveBlocks(kernel, CoopFFTThreads, shared_bytes, gpuNum);
            if (active > 0 && total_br <= uint32_t(active * prop.multiProcessorCount / groups)) {
                unsigned char* workspace = nullptr;
                CuSafeCall(cudaMallocFromPoolAsync(&workspace,
                    size_t(total_br) * scratch_per_sample,
                    cooperative_scratch_pools[gpuNum], st));
                const double2* bk = bk_ntts[gpuNum];
                auto ntt = *ntt_handlers[gpuNum];
                void* args[] = {&out, &out_stride, &inc, &inc_stride,
                                &in1, &in1_stride, &in0, &in0_stride,
                                &bk, &ntt, &workspace};
                const auto launch = cudaLaunchCooperativeKernel(
                    kernel, dim3(groups * total_br), dim3(CoopFFTThreads), args,
                    shared_bytes, st);
                const auto release = cudaFreeAsync(workspace, st);
                CuSafeCall(launch);
                CuSafeCall(release);
                return;
            }
        }
        constexpr size_t shared_bytes =
            TFHEpp::lvl1param::n * sizeof(double2) +
            4 * TFHEpp::lvl1param::n * sizeof(TFHEpp::lvl1param::T);
        ConfigureGateSharedMemory(MuxWoSEBatch2xFFTKernel, shared_bytes, gpuNum);
        MuxWoSEBatch2xFFTKernel<<<count, CoopFFTThreads, shared_bytes, st>>>(
            out, out_stride, inc, inc_stride, in1, in1_stride, in0, in0_stride,
            bk_ntts[gpuNum], *ntt_handlers[gpuNum]);
        CuCheckError();
        return;
    }
#endif
    throw std::runtime_error("MuxWoSEBootstrapBatch requires GPU-FFT block-binary build");
}

namespace {
std::mutex g_lvl02_init_mutex;
bool g_lvl02_from_bkfft_initialized = false;
int g_lvl02_from_bkfft_gpus = 0;

bool g_cb_ks_initialized = false;
int g_cb_ks_gpus = 0;
std::vector<TFHEpp::lvl1param::T*> g_subiksk_lvl21_devs;
std::vector<std::array<TFHEpp::lvl1param::T*, 2>> g_subprivksk_lvl21_devs;

__global__ void CBSubsetIKSLvl21BatchKernel(
    TFHEpp::lvl1param::T* reduced_out,
    const TFHEpp::lvl2param::T* trlwe_in,
    size_t trlwe_stride,
    const TFHEpp::lvl1param::T* subiksk)
{
    using P = TFHEpp::lvl21param;
    using DomP = TFHEpp::lvl2param;
    using TgtP = TFHEpp::lvl1param;
    constexpr uint32_t N = TgtP::n;           // 1024
    constexpr uint32_t IKS_LEN = DomP::k * DomP::n - TgtP::k * TgtP::n;  // 1024
    constexpr uint32_t T_STEPS = P::t;        // 8
    constexpr uint32_t BASEBIT = P::basebit;  // 3
    constexpr uint32_t HALF_BASE = 1U << (BASEBIT - 1);  // 4
    constexpr uint64_t MASK = (1ULL << BASEBIT) - 1ULL;  // 7
    constexpr uint64_t OFFSET = []() constexpr {
        uint64_t off = 0;
        for (uint32_t k = 1; k <= T_STEPS; ++k)
            off += uint64_t(HALF_BASE) << (64U - k * BASEBIT);
        return off;
    }();
    constexpr uint64_t ROUNDOFFSET = 1ULL << (64U - (1U + BASEBIT * T_STEPS));
    constexpr uint32_t ROW_ELEMS = N + 1;     // 1025
    constexpr size_t STRIDE_J = size_t(HALF_BASE) * ROW_ELEMS;
    constexpr size_t STRIDE_I = size_t(T_STEPS) * STRIDE_J;

    const uint32_t half = blockIdx.x & 1U;
    const uint32_t sr = blockIdx.x >> 1;
    const uint32_t sample = sr >> 2;
    const uint32_t row = sr & 3U;
    const uint32_t tid = threadIdx.x;  // 0..255

    const uint64_t* trlwe = trlwe_in + size_t(sample) * trlwe_stride;
    const uint64_t* trlwe0 = trlwe;
    const uint64_t* trlwe1 = trlwe + N;
    const uint64_t* trlwe2 = trlwe + 2 * N;

    // Stage SampleExtractIndex(trlwe, row)[1024..2047] into shared memory.
    __shared__ uint64_t sh_a1[IKS_LEN];
    for (uint32_t i = tid; i < IKS_LEN; i += 256) {
        const uint64_t v = (i <= row) ? trlwe1[row - i]
                                      : static_cast<uint64_t>(-trlwe1[N + row - i]);
        sh_a1[i] = v + OFFSET + ROUNDOFFSET;
    }
    __syncthreads();

    const uint32_t e0 = half * 512U + tid;
    const uint32_t e1 = e0 + 256U;
    const bool has_b = (half == 1U && tid == 255U);

    auto init_elem = [&](uint32_t e) -> uint32_t {
        const uint64_t v = (e <= row) ? trlwe0[row - e]
                                      : static_cast<uint64_t>(-trlwe0[N + row - e]);
        return static_cast<uint32_t>((v + (1ULL << 31)) >> 32);
    };
    uint32_t r0 = init_elem(e0);
    uint32_t r1 = init_elem(e1);
    uint32_t rb = 0;
    if (has_b) {
        const uint64_t b = trlwe2[row] +
            (1ULL << (64U - (row + 1U) * TgtP::Bgbit - 1U));
        rb = static_cast<uint32_t>((b + (1ULL << 31)) >> 32);
    }

    for (uint32_t i = 0; i < IKS_LEN; ++i) {
        const uint64_t aibar = sh_a1[i];
        const size_t base_i = size_t(i) * STRIDE_I;
#pragma unroll
        for (uint32_t j = 0; j < T_STEPS; ++j) {
            const int32_t aij =
                static_cast<int32_t>((aibar >> (64U - (j + 1U) * BASEBIT)) & MASK) -
                static_cast<int32_t>(HALF_BASE);
            if (aij > 0) {
                const uint32_t* krow = subiksk + base_i + j * STRIDE_J +
                                       size_t(aij - 1) * ROW_ELEMS;
                r0 -= __ldg(krow + e0);
                r1 -= __ldg(krow + e1);
                if (has_b) rb -= __ldg(krow + N);
            } else if (aij < 0) {
                const uint32_t* krow = subiksk + base_i + j * STRIDE_J +
                                       size_t(-aij - 1) * ROW_ELEMS;
                r0 += __ldg(krow + e0);
                r1 += __ldg(krow + e1);
                if (has_b) rb += __ldg(krow + N);
            }
        }
    }

    uint32_t* out = reduced_out + size_t(sr) * ROW_ELEMS;
    out[e0] = r0;
    out[e1] = r1;
    if (has_b) out[N] = rb;
}

__global__ void CBSubsetPrivKSLvl21BatchKernel(
    TFHEpp::lvl1param::T* out_trgsw,
    size_t out_stride,
    const TFHEpp::lvl1param::T* reduced_in,
    const TFHEpp::lvl1param::T* privksk0,
    const TFHEpp::lvl1param::T* privksk1)
{
    using P = TFHEpp::lvl21param;
    using TgtP = TFHEpp::lvl1param;
    constexpr uint32_t N = TgtP::n;            // 1024
    constexpr uint32_t IN_LEN = N + 1;         // 1025
    constexpr uint32_t T_STEPS = P::t;         // 8
    constexpr uint32_t BASEBIT = P::basebit;   // 3
    constexpr uint32_t NUM_DIG = (1U << BASEBIT) - 1U;  // 7
    constexpr uint32_t MASK = (1U << BASEBIT) - 1U;     // 7
    constexpr uint32_t PREC_OFFSET = 1U << (32U - (1U + BASEBIT * T_STEPS));
    constexpr uint32_t VECS_PER_TRLWE = (2U * N) / 4U;  // 512 uint4s

    const uint32_t chunk = blockIdx.x & 3U;    // 0..3 (128 uint4s each)
    const uint32_t tmp = blockIdx.x >> 2;
    const uint32_t k = tmp & 1U;               // 0..1
    const uint32_t sr = tmp >> 1;              // sample * 4 + row
    const uint32_t sample = sr >> 2;
    const uint32_t row = sr & 3U;
    const uint32_t tid = threadIdx.x;          // 0..127
    const uint32_t vec_idx = chunk * 128U + tid;

    __shared__ uint32_t sh_in[IN_LEN];
    const uint32_t* in_row = reduced_in + size_t(sr) * IN_LEN;
    for (uint32_t i = tid; i < IN_LEN; i += 128)
        sh_in[i] = in_row[i] + PREC_OFFSET;
    __syncthreads();

    const uint4* pk_base = reinterpret_cast<const uint4*>(k == 0 ? privksk0 : privksk1);
    uint4 acc{0U, 0U, 0U, 0U};

    for (uint32_t i = 0; i < IN_LEN; ++i) {
        const uint32_t aibar = sh_in[i];
        const size_t base_i = size_t(i) * (T_STEPS * NUM_DIG);
#pragma unroll
        for (uint32_t j = 0; j < T_STEPS; ++j) {
            const uint32_t aij = (aibar >> (32U - (j + 1U) * BASEBIT)) & MASK;
            if (aij != 0U) {
                const uint4 v = __ldg(
                    pk_base + (base_i + j * NUM_DIG + (aij - 1U)) * VECS_PER_TRLWE + vec_idx);
                acc.x -= v.x;
                acc.y -= v.y;
                acc.z -= v.z;
                acc.w -= v.w;
            }
        }
    }

    uint4* dst = reinterpret_cast<uint4*>(
        out_trgsw + size_t(sample) * out_stride + size_t(row + k * TgtP::l) * (2U * N));
    dst[vec_idx] = acc;
}
}  // namespace

void InitializeLvl02FromBKFFT(
    const TFHEpp::BootstrappingKeyFFT<TFHEpp::lvl02param>& bkfft, int gpuNum)
{
    std::lock_guard<std::mutex> lock(g_lvl02_init_mutex);
    if (g_lvl02_from_bkfft_initialized) return;
    InitializeNTThandlers_lvl02(gpuNum);
#if defined(USE_KEY_BUNDLE) || defined(USE_BLOCK_BINARY)
    InitializeXaiNTT_lvl02(gpuNum);
#endif
    auto bk = std::make_unique<TFHEpp::BootstrappingKey<TFHEpp::lvl02param>>();
    constexpr size_t n_lwe = TFHEpp::lvl0param::n;
    constexpr size_t key_diff = TFHEpp::lvl0param::key_value_diff;
    constexpr size_t rows = BootstrappingTRGSWRows<TFHEpp::lvl2param>;
    constexpr size_t k1 = TFHEpp::lvl2param::k + 1;
    const unsigned nthreads = std::max(1u, std::min(16u, std::thread::hardware_concurrency()));
    std::vector<std::thread> workers;
    workers.reserve(nthreads);
    for (unsigned t = 0; t < nthreads; ++t) {
        const size_t begin = (n_lwe * t) / nthreads;
        const size_t end = (n_lwe * (t + 1)) / nthreads;
        workers.emplace_back([&, begin, end] {
            alignas(64) TFHEpp::PolynomialInFD<TFHEpp::lvl2param> tmp;
            for (size_t i = begin; i < end; ++i) {
                for (size_t d = 0; d < key_diff; ++d) {
                    for (size_t r = 0; r < rows; ++r) {
                        for (size_t c = 0; c < k1; ++c) {
                            tmp = bkfft[i][d][r][c];
                            TFHEpp::TwistFFT<TFHEpp::lvl2param>((*bk)[i][d][r][c], tmp);
                        }
                    }
                }
            }
        });
    }
    for (auto& w : workers) w.join();

    BootstrappingKeyToNTT<TFHEpp::lvl02param>(*bk, gpuNum);
    cudaSetDevice(0);
    g_lvl02_from_bkfft_gpus = gpuNum;
    g_lvl02_from_bkfft_initialized = true;
}

void CleanUpLvl02()
{
    std::lock_guard<std::mutex> lock(g_lvl02_init_mutex);
    if (!g_lvl02_from_bkfft_initialized) return;
    DeleteBootstrappingKeyNTT_lvl02(g_lvl02_from_bkfft_gpus);
#if defined(USE_KEY_BUNDLE) || defined(USE_BLOCK_BINARY)
    DeleteXaiNTT_lvl02();
#endif
    g_lvl02_from_bkfft_gpus = 0;
    g_lvl02_from_bkfft_initialized = false;
}

bool InitializeCircuitBootstrapping(const TFHEpp::EvalKey& ek, int gpuNum)
{
#if defined(CUFHE_COOPERATIVE_FFT_NAND) && defined(USE_BLOCK_BINARY) && defined(USE_GPU_FFT)
    const auto& bkfftPtr = std::get<
        std::shared_ptr<TFHEpp::BootstrappingKeyFFT<TFHEpp::lvl02param>>>(ek.keys);
    const auto& subikskPtr = std::get<
        std::shared_ptr<TFHEpp::SubsetKeySwitchingKey<TFHEpp::lvl21param>>>(ek.keys);
    const auto& privMap = std::get<std::unordered_map<
        std::string,
        std::shared_ptr<TFHEpp::SubsetPrivateKeySwitchingKey<TFHEpp::lvl21param>>>>(ek.keys);
    const auto it0 = privMap.find("subprivksk4cb_0");
    const auto it1 = privMap.find("subprivksk4cb_1");
    if (!bkfftPtr || !subikskPtr || it0 == privMap.end() || !it0->second ||
        it1 == privMap.end() || !it1->second) {
        return false;
    }

    InitializeLvl02FromBKFFT(*bkfftPtr, gpuNum);

    std::lock_guard<std::mutex> lock(g_lvl02_init_mutex);
    if (g_cb_ks_initialized) return true;

    const size_t iksBytes = sizeof(*subikskPtr);
    const size_t privBytes = sizeof(*it0->second);
    g_subiksk_lvl21_devs.assign(gpuNum, nullptr);
    g_subprivksk_lvl21_devs.assign(gpuNum, {nullptr, nullptr});

    std::vector<std::thread> uploaders;
    uploaders.reserve(gpuNum);
    for (int g = 0; g < gpuNum; ++g) {
        uploaders.emplace_back([&, g] {
            CuSafeCall(cudaSetDevice(g));
            CuSafeCall(cudaMalloc(&g_subiksk_lvl21_devs[g], iksBytes));
            CuSafeCall(cudaMalloc(&g_subprivksk_lvl21_devs[g][0], privBytes));
            CuSafeCall(cudaMalloc(&g_subprivksk_lvl21_devs[g][1], privBytes));
            CuSafeCall(cudaMemcpy(g_subiksk_lvl21_devs[g], subikskPtr->data(),
                                  iksBytes, cudaMemcpyHostToDevice));
            CuSafeCall(cudaMemcpy(g_subprivksk_lvl21_devs[g][0], it0->second->data(),
                                  privBytes, cudaMemcpyHostToDevice));
            CuSafeCall(cudaMemcpy(g_subprivksk_lvl21_devs[g][1], it1->second->data(),
                                  privBytes, cudaMemcpyHostToDevice));
        });
    }
    for (auto& t : uploaders) t.join();
    cudaSetDevice(0);
    g_cb_ks_gpus = gpuNum;
    g_cb_ks_initialized = true;
    return true;
#else
    (void)ek;
    (void)gpuNum;
    return false;
#endif
}

bool IsCircuitBootstrappingInitialized()
{
    return g_cb_ks_initialized;
}

void CleanUpCircuitBootstrapping()
{
    {
        std::lock_guard<std::mutex> lock(g_lvl02_init_mutex);
        if (g_cb_ks_initialized) {
            for (int g = 0; g < g_cb_ks_gpus; ++g) {
                cudaSetDevice(g);
                if (g_subiksk_lvl21_devs[g] != nullptr)
                    cudaFree(g_subiksk_lvl21_devs[g]);
                if (g_subprivksk_lvl21_devs[g][0] != nullptr)
                    cudaFree(g_subprivksk_lvl21_devs[g][0]);
                if (g_subprivksk_lvl21_devs[g][1] != nullptr)
                    cudaFree(g_subprivksk_lvl21_devs[g][1]);
            }
            g_subiksk_lvl21_devs.clear();
            g_subprivksk_lvl21_devs.clear();
            g_cb_ks_gpus = 0;
            g_cb_ks_initialized = false;
        }
    }
    CleanUpLvl02();
}

void BootstrapTLWE2TRLWELvl02ManyLUTBatch(
    TFHEpp::lvl2param::T* out, std::size_t out_stride,
    const TFHEpp::lvl0param::T* in, std::size_t in_stride,
    uint32_t count, cudaStream_t st, int gpuNum)
{
    if (count == 0) return;
    CuSafeCall(cudaSetDevice(gpuNum));
#if defined(CUFHE_COOPERATIVE_FFT_NAND)
    if constexpr (USE_GPU_FFT_256_BLOCK_BINARY<TFHEpp::lvl2param>) {
        const auto& dev_info = GetCachedDeviceInfo(gpuNum);
        const cudaDeviceProp& prop = dev_info.prop;
        if (CooperativeFFTDeviceSupported(prop) &&
            count <= uint32_t(2 * prop.multiProcessorCount / 3) &&
            dev_info.mem_pools_supported &&
            gpuNum < static_cast<int>(cooperative_scratch_pools.size()) &&
            cooperative_scratch_pools[gpuNum]) {
            const bool use_nine = count <= uint32_t(prop.multiProcessorCount / 9);
            const int groups = use_nine ? 9 : 3;
            const size_t scratch_per_sample = use_nine
                ? CoopFFTScratchBytes<TFHEpp::lvl02param, 9>()
                : CoopFFTScratchBytes<TFHEpp::lvl02param, 3>();
            const void* kernel = use_nine
                ? reinterpret_cast<const void*>(&CooperativeFFTLvl02ManyLUTBatchKernel<9>)
                : reinterpret_cast<const void*>(&CooperativeFFTLvl02ManyLUTBatchKernel<3>);
            constexpr size_t shared_bytes = 16384;
            ConfigureGateSharedMemory(kernel, shared_bytes, gpuNum);
            const int active = GetCachedMaxActiveBlocks(kernel, CoopFFTThreads, shared_bytes, gpuNum);
            if (active > 0 && count <= uint32_t(active * prop.multiProcessorCount / groups)) {
                unsigned char* workspace = nullptr;
                CuSafeCall(cudaMallocFromPoolAsync(&workspace,
                    size_t(count) * scratch_per_sample,
                    cooperative_scratch_pools[gpuNum], st));
                const double2* bk = bk_ntts_lvl02[gpuNum];
                auto ntt = *ntt_handlers_lvl02[gpuNum];
                void* args[] = {&out, &out_stride, &in, &in_stride, &bk, &ntt, &workspace};
                const auto launch = cudaLaunchCooperativeKernel(
                    kernel, dim3(groups * count), dim3(CoopFFTThreads), args,
                    shared_bytes, st);
                const auto release = cudaFreeAsync(workspace, st);
                CuSafeCall(launch);
                CuSafeCall(release);
                return;
            }
        }
        constexpr size_t shared_bytes =
            (TFHEpp::lvl2param::n / 2) * sizeof(double2) +
            3 * TFHEpp::lvl2param::n * sizeof(TFHEpp::lvl2param::T);
        ConfigureGateSharedMemory(Lvl02ManyLUTBatch1xFFTKernel, shared_bytes, gpuNum);
        Lvl02ManyLUTBatch1xFFTKernel<<<count, CoopFFTThreads, shared_bytes, st>>>(
            out, out_stride, in, in_stride, bk_ntts_lvl02[gpuNum], *ntt_handlers_lvl02[gpuNum]);
        CuCheckError();
        return;
    }
#endif
    throw std::runtime_error(
        "BootstrapTLWE2TRLWELvl02ManyLUTBatch requires GPU-FFT block-binary cuFHEpp");
}

void CircuitBootstrappingSubsetBatch(
    TFHEpp::lvl1param::T* out_trgsw, std::size_t out_stride,
    const TFHEpp::lvl0param::T* in_tlwe, std::size_t in_stride,
    uint32_t count, cudaStream_t st, int gpuNum)
{
    if (count == 0) return;
    if (!g_cb_ks_initialized || gpuNum >= g_cb_ks_gpus)
        throw std::runtime_error("CircuitBootstrappingSubsetBatch called before InitializeCircuitBootstrapping");
    CuSafeCall(cudaSetDevice(gpuNum));

    constexpr size_t trlwe2_elems = (TFHEpp::lvl2param::k + 1) * TFHEpp::lvl2param::n;
    constexpr size_t reduced_elems = TFHEpp::lvl1param::n + 1;
    const size_t trlwe2_bytes = size_t(count) * trlwe2_elems * sizeof(TFHEpp::lvl2param::T);
    const size_t reduced_bytes = size_t(count) * TFHEpp::lvl1param::l * reduced_elems * sizeof(TFHEpp::lvl1param::T);

    TFHEpp::lvl2param::T* d_trlwe2 = nullptr;
    TFHEpp::lvl1param::T* d_reduced = nullptr;
#if defined(CUFHE_COOPERATIVE_FFT_NAND)
    const bool use_pool = gpuNum < static_cast<int>(cooperative_scratch_pools.size()) &&
                          cooperative_scratch_pools[gpuNum] != nullptr;
    if (use_pool) {
        CuSafeCall(cudaMallocFromPoolAsync(&d_trlwe2, trlwe2_bytes,
                                           cooperative_scratch_pools[gpuNum], st));
        CuSafeCall(cudaMallocFromPoolAsync(&d_reduced, reduced_bytes,
                                           cooperative_scratch_pools[gpuNum], st));
    } else
#endif
    {
        CuSafeCall(cudaMallocAsync(&d_trlwe2, trlwe2_bytes, st));
        CuSafeCall(cudaMallocAsync(&d_reduced, reduced_bytes, st));
    }

    BootstrapTLWE2TRLWELvl02ManyLUTBatch(
        d_trlwe2, trlwe2_elems, in_tlwe, in_stride, count, st, gpuNum);

    CBSubsetIKSLvl21BatchKernel<<<count * 8U, 256, 0, st>>>(
        d_reduced, d_trlwe2, trlwe2_elems, g_subiksk_lvl21_devs[gpuNum]);
    CuCheckError();

    CBSubsetPrivKSLvl21BatchKernel<<<count * 32U, 128, 0, st>>>(
        out_trgsw, out_stride, d_reduced,
        g_subprivksk_lvl21_devs[gpuNum][0],
        g_subprivksk_lvl21_devs[gpuNum][1]);
    CuCheckError();

    CuSafeCall(cudaFreeAsync(d_trlwe2, st));
    CuSafeCall(cudaFreeAsync(d_reduced, st));
}

}  // namespace cufhe
