#pragma once

#include <cstddef>
#include <memory>
#include <vector>

#include "ckks_rns32_gpu.cuh"
#include "ckks_tutti_gpu.cuh"
#include "gpu_runtime.cuh"

#include <params.hpp>

#if defined(TFHEPP_HAS_EXTENDED_MULTILIMB_PARAMS) && !defined(CUFHE_USE_HIP)
namespace cufhe {

struct HomomorphicRAMGpuTimings {
    double address_seconds = 0.0;
    double read_seconds = 0.0;
    double write_seconds = 0.0;
    double refresh_seconds = 0.0;
    CKKSTuttiBooleanGpuTimings tutti;
    CKKSRns32BooleanTimings rns32;
};

enum class RamRefreshBackend {
    GPU_TUTTI,      // CUDA CKKS TUTTI Boolean batch refresh (up to 4096 cells/batch)
    GPU_RNS32_CKKS, // CUDA 32-bit RNS Discrete-CKKS refresh (up to 16384 cells/batch, CUDA Graph)
    GPU_TFHE,       // CUDA TFHE per-cell keyswitch + BootstrapTLWE2TRLWEBatch
};

// Full GPU-resident read-before-write homomorphic RAM for lvl1param (1-bit
// words, 2^address_bits cells). Uses:
//   - Address: GPU lvl10 KeySwitch + CircuitBootstrappingSubsetBatch
//   - Read:    GPU fused 2-prime 1024-pt NTT binary CMUX tree
//   - Write:   GPU MuxWoSEBootstrapBatch + fused 1024-pt NTT demux tree
//   - Refresh: GPU_TUTTI (CKKSTuttiBooleanGpuLL13::refreshDeviceToTRLWE),
//              GPU_RNS32_CKKS (CKKSRns32BooleanGpu::refreshDeviceToTRLWE),
//              or GPU_TFHE (lvl10 KeySwitch + BootstrapTLWE2TRLWEBatch)
//
// Precondition: cufhe::Initialize(ek) and
// cufhe::InitializeCircuitBootstrapping(ek, gpuNum + 1) must be initialized
// with keys matching the lvl1param secret.
class HomomorphicRAMGpu {
public:
    using L = TFHEpp::lvl1param;

    HomomorphicRAMGpu(std::size_t address_bits,
                      const CKKSTuttiBooleanGpuLL13* tutti_refresh,
                      int gpuNum = 0,
                      const CKKSRns32BooleanGpu* rns32_refresh = nullptr);
    ~HomomorphicRAMGpu();

    HomomorphicRAMGpu(const HomomorphicRAMGpu&) = delete;
    HomomorphicRAMGpu& operator=(const HomomorphicRAMGpu&) = delete;

    std::size_t addressBits() const;
    std::size_t cells() const;

    void uploadMemory(const TFHEpp::TRLWE<L>* cells_host);
    void downloadMemory(TFHEpp::TRLWE<L>* cells_host) const;

    TFHEpp::TLWE<L> access(const TFHEpp::TLWE<L>* address_host,
                           const TFHEpp::TLWE<L>& write_enable,
                           const TFHEpp::TLWE<L>& write_data,
                           RamRefreshBackend backend,
                           HomomorphicRAMGpuTimings* timings = nullptr,
                           cudaStream_t stream = nullptr);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace cufhe
#endif
