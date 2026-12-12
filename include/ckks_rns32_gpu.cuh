#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "gpu_runtime.cuh"
#include <params.hpp>

#if defined(TFHEPP_HAS_EXTENDED_MULTILIMB_PARAMS) && !defined(CUFHE_USE_HIP)
namespace cufhe {

struct CKKSRns32Timings {
    double overmodraise_seconds = 0.0;
    double cts_seconds = 0.0;
    double eval_seconds = 0.0;
    double stc_seconds = 0.0;
    double total_seconds = 0.0;
};

struct CKKSRns32BooleanTimings {
    double packing_seconds = 0.0;
    double bootstrap_seconds = 0.0;
    double switching_seconds = 0.0;
    double total_seconds = 0.0;
    CKKSRns32Timings bootstrap;
};

// Native 32-bit RNS (all primes < 2^30) Discrete-CKKS Functional Bootstrapping
// on GPU at N = 16384 (128-bit Hybrid Ternary security, log2(Q_L * P) <= 430),
// implementing Sections 3, 4.1, 4.4, 4.5, and 5.1-5.4 of ePrint 2026/2989.
//
// Supports:
//   - 1-bit Boolean functional bootstrapping for slots in {64, 256, 1024, 4096, 8192, 16384}
//     (outputs +-target_scale * (-1)^m or arbitrary 1-bit LUT f:{0,1}->R)
//   - Multi-bit discrete LUT functional bootstrapping (e.g. p=4 -> 2-bit LUTs)
//     using the general complex-coefficient Paterson-Stockmeyer evaluator (Algorithm 2).
class CKKSRns32DiscreteGpu {
public:
    static constexpr std::size_t kRingDim = 16384;
    static constexpr std::size_t kMaxSlots = kRingDim;

    struct Config {
        int num_values = 8192;   // 64, 256, 1024, 4096, 8192 (N/2), or 16384 (N)
        int plaintext_bits = 1;  // 1 (Boolean, fast even-cos) or 2 (4-entry LUT)
        int cts_levels = 0;      // 0 = auto optimal
        int stc_levels = 0;      // 0 = auto optimal
        int beta = 0;            // 0 = auto optimal (<= 2 limbs/digit)
        int dense_weight = 512;  // 512 = balanced fixed-weight ternary (4.6x lower RS noise, cap <= 426b -> >=128.9b MATZOV); 0 = uniform ternary (cap <= 430b)
        bool use_cuda_graph = true;
        // Output LUT values (size = 1 << plaintext_bits).
        // Empty = default Boolean {-1, +1} mapped to {-1/8, +1/8} (or identity for p>2).
        std::vector<double> lut_values;
        // Target output amplitude in units of q0 (e.g. 0.125 for TFHE +-1/8, or 1.0/p for RLWE).
        double output_scale_ratio = 0.125;
    };

    explicit CKKSRns32DiscreteGpu(const Config& cfg, int gpuNum = 0,
                                  uint64_t seed = 0x20262989ull);
    ~CKKSRns32DiscreteGpu();

    CKKSRns32DiscreteGpu(const CKKSRns32DiscreteGpu&) = delete;
    CKKSRns32DiscreteGpu& operator=(const CKKSRns32DiscreteGpu&) = delete;
    CKKSRns32DiscreteGpu(CKKSRns32DiscreteGpu&&) noexcept;
    CKKSRns32DiscreteGpu& operator=(CKKSRns32DiscreteGpu&&) noexcept;

    uint32_t q0() const;
    int numValues() const;
    int slotStride() const;
    double logQLP() const;
    std::size_t deviceBytes() const;
    int gpuNum() const;

    // RLWE encrypt/decrypt over q0 (under main uniform ternary secret s)
    // `messages` has length numValues(), values in [0, 2^plaintext_bits).
    void encryptRLWE(std::vector<uint32_t>& ct_c0, std::vector<uint32_t>& ct_c1,
                     const std::vector<int>& messages,
                     uint64_t seed = 0x12345678ull) const;

    // Decrypt RLWE over q0 -> normalized phase in [-0.5, 0.5)
    void decryptRLWEPhase(std::vector<double>& phases,
                          const std::vector<uint32_t>& ct_c0,
                          const std::vector<uint32_t>& ct_c1) const;

    // Host-vector RLWE functional bootstrapping (input under s, output under s at q0)
    void bootstrapRLWE(std::vector<uint32_t>& out_c0,
                       std::vector<uint32_t>& out_c1,
                       const std::vector<uint32_t>& in_c0,
                       const std::vector<uint32_t>& in_c1,
                       CKKSRns32Timings* timings = nullptr,
                       cudaStream_t stream = nullptr) const;

    // Device-resident zero-copy RLWE bootstrapping (d_in_q0, d_out_q0 are [2][kRingDim] mod q0)
    void bootstrapRLWEDevice(uint32_t* d_out_q0, const uint32_t* d_in_q0,
                             CKKSRns32Timings* timings = nullptr,
                             cudaStream_t stream = nullptr) const;

    // Accessors for CKKSRns32BooleanGpu bridge (main uniform ternary secret s)
    const std::vector<int8_t>& mainSecret() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Native 32-bit RNS Discrete-CKKS Boolean Batch Refresh for TFHEpp::lvl1param
// TLWE ciphertexts (up to 16,384 bits in a SINGLE pass — 4x TUTTI's 4096 batch!).
// Drop-in zero-copy GPU refresh backend for HomomorphicRAMGpu Phase 4.
class CKKSRns32BooleanGpu {
public:
    using L = TFHEpp::lvl1param;
    static constexpr std::size_t kMaxBatch = 16384;

    explicit CKKSRns32BooleanGpu(const TFHEpp::Key<L>& tfhe_secret,
                                 std::size_t max_slots = 16384,
                                 bool use_cuda_graph = true, int gpuNum = 0,
                                 uint64_t seed = 0x20262989ull);
    ~CKKSRns32BooleanGpu();

    CKKSRns32BooleanGpu(const CKKSRns32BooleanGpu&) = delete;
    CKKSRns32BooleanGpu& operator=(const CKKSRns32BooleanGpu&) = delete;
    CKKSRns32BooleanGpu(CKKSRns32BooleanGpu&&) noexcept;
    CKKSRns32BooleanGpu& operator=(CKKSRns32BooleanGpu&&) noexcept;

    std::size_t maxSlots() const;
    double logQLP() const;
    std::size_t deviceBytes() const;
    int gpuNum() const;

    // Host-vector API: refreshes up to maxSlots() lvl1param Boolean TLWEs (+-1/8 phase).
    void refresh(std::vector<TFHEpp::TLWE<L>>& out,
                 const std::vector<TFHEpp::TLWE<L>>& in,
                 CKKSRns32BooleanTimings* timings = nullptr,
                 cudaStream_t stream = nullptr) const;

    // Device-resident zero-copy API: reads `count` TLWEs (stride >= 1025)
    // and writes `count` refreshed TLWEs.
    void refreshDevice(L::T* d_out_tlwe, std::size_t out_stride,
                       const L::T* d_in_tlwe, std::size_t in_stride,
                       std::size_t count,
                       CKKSRns32BooleanTimings* timings = nullptr,
                       cudaStream_t stream = nullptr) const;

    // Device-resident RAM cell API: refreshes `count` TLWEs and writes them
    // directly via InvSampleExtractIndex(0) into `count` contiguous TRLWE RAM cells!
    void refreshDeviceToTRLWE(L::T* d_out_trlwe, const L::T* d_in_tlwe,
                              std::size_t in_stride, std::size_t count,
                              CKKSRns32BooleanTimings* timings = nullptr,
                              cudaStream_t stream = nullptr) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Low-level self-test verifying length-16384 32-bit NTT, BConv, Fused ModDown+Rescale,
// OverModRaise, and sparse plaintext compression bit-exactness on GPU.
bool CKKSRns32GpuSelfTest(int gpuNum = 0);

}  // namespace cufhe
#endif
