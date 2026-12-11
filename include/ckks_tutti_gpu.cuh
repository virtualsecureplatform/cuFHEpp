#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "gpu_runtime.cuh"

#include <ckks/tutti.hpp>
#include <ckks/tutti_boolean.hpp>

#if defined(TFHEPP_HAS_EXTENDED_MULTILIMB_PARAMS) && !defined(CUFHE_USE_HIP)
namespace cufhe {

struct CKKSTuttiGpuTimings {
    double linear_seconds = 0.0;
    double accmul_seconds = 0.0;
    double tree_seconds = 0.0;
    double finish_seconds = 0.0;
};

struct CKKSTuttiBooleanGpuTimings {
    double packing_seconds = 0.0;
    double bootstrap_seconds = 0.0;
    double decoding_seconds = 0.0;
    double switching_seconds = 0.0;
    CKKSTuttiGpuTimings bootstrap;
};

// CUDA implementation of full real-slot TUTTI CKKS bootstrapping
// (TFHEpp::CKKSTuttiLL13Config, N = 8192, 64 blocks, stride 4) tuned for A100.
class CKKSTuttiGpuLL13 {
public:
    using Config = TFHEpp::CKKSTuttiLL13Config;
    using Schedule = TFHEpp::CKKSTuttiSchedule<Config>;
    using Param = typename Schedule::Param;

    explicit CKKSTuttiGpuLL13(const TFHEpp::CKKSTuttiKey<Schedule>& key,
                              int gpuNum = 0);
    ~CKKSTuttiGpuLL13();

    CKKSTuttiGpuLL13(const CKKSTuttiGpuLL13&) = delete;
    CKKSTuttiGpuLL13& operator=(const CKKSTuttiGpuLL13&) = delete;
    CKKSTuttiGpuLL13(CKKSTuttiGpuLL13&&) noexcept;
    CKKSTuttiGpuLL13& operator=(CKKSTuttiGpuLL13&&) noexcept;

    void bootstrap(typename Schedule::Output& out,
                   const typename Schedule::Input& in,
                   CKKSTuttiGpuTimings* timings = nullptr,
                   cudaStream_t stream = nullptr) const;

    void bootstrapCoefficients(typename Schedule::Output& out,
                               const typename Schedule::Coefficients& in,
                               CKKSTuttiGpuTimings* timings = nullptr,
                               cudaStream_t stream = nullptr) const;

    std::size_t deviceBytes() const;
    int gpuNum() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// CUDA implementation of TUTTI CKKS Boolean batch refresh
// (TFHEpp::CKKSTuttiBooleanLL13Config, N = 8192, up to 4096 lvl1param TLWEs per
// batch) for accelerating homomorphic RAM evaluation on A100.
class CKKSTuttiBooleanGpuLL13 {
public:
    using Config = TFHEpp::CKKSTuttiBooleanLL13Config;
    using Schedule = TFHEpp::CKKSTuttiSchedule<Config>;
    using Param = typename Schedule::Param;
    using L = TFHEpp::lvl1param;
    static constexpr std::size_t batch = Param::n / 2;

    explicit CKKSTuttiBooleanGpuLL13(
        const TFHEpp::CKKSTuttiBooleanRefreshKey<Config, L>& key,
        int gpuNum = 0);
    ~CKKSTuttiBooleanGpuLL13();

    CKKSTuttiBooleanGpuLL13(const CKKSTuttiBooleanGpuLL13&) = delete;
    CKKSTuttiBooleanGpuLL13& operator=(const CKKSTuttiBooleanGpuLL13&) = delete;
    CKKSTuttiBooleanGpuLL13(CKKSTuttiBooleanGpuLL13&&) noexcept;
    CKKSTuttiBooleanGpuLL13& operator=(CKKSTuttiBooleanGpuLL13&&) noexcept;

    // Host-vector API: drop-in replacement for TFHEpp::CKKSTuttiBooleanRefresh.
    void refresh(
        std::vector<TFHEpp::TLWE<L>>& out,
        const std::vector<TFHEpp::TLWE<L>>& in,
        CKKSTuttiBooleanGpuTimings* timings = nullptr,
        TFHEpp::CKKSCiphertext<Param, 32, 29>* pre_switch = nullptr,
        cudaStream_t stream = nullptr) const;

    // Device-resident zero-copy API: reads `count` (1..4096) TLWE<lvl1param>
    // ciphertexts from device memory (stride in uint32_t elements, >= 1025)
    // and writes `count` refreshed TLWE<lvl1param> ciphertexts to device memory.
    void refreshDevice(L::T* d_out_tlwe, std::size_t out_stride,
                       const L::T* d_in_tlwe, std::size_t in_stride,
                       std::size_t count,
                       CKKSTuttiBooleanGpuTimings* timings = nullptr,
                       cudaStream_t stream = nullptr) const;

    // Device-resident RAM cell API: refreshes `count` (1..4096) TLWE<lvl1param>
    // ciphertexts and installs them directly via InvSampleExtractIndex(0) into
    // `count` contiguous TRLWE<lvl1param> RAM cells (stride = 2048 uint32_t).
    void refreshDeviceToTRLWE(L::T* d_out_trlwe, const L::T* d_in_tlwe,
                              std::size_t in_stride, std::size_t count,
                              CKKSTuttiBooleanGpuTimings* timings = nullptr,
                              cudaStream_t stream = nullptr) const;

    std::size_t deviceBytes() const;
    int gpuNum() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Low-level self-test hook for verifying GPU RNS-NTT, CRT, and slot IFFT
// against CPU TFHEpp references.
bool CKKSTuttiGpuSelfTest(int gpuNum = 0);

}  // namespace cufhe
#endif
