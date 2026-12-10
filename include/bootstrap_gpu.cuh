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

#pragma once

#include <cstddef>
#include <params.hpp>

#include "ntt_small_modulus.cuh"

namespace TFHEpp {
struct EvalKey;
}  // namespace TFHEpp

namespace cufhe {

//=============================================================================
// Bootstrap Functions
//
// Small modulus (~2^31) NTT with Torus discretization switching (RAINTT-style)
// - NTT domain uses 32-bit uint32_t type
// - Torus discretization switching: 2^32 <-> NTT modulus P
// - BK storage: 4 bytes per NTT element
//=============================================================================

void InitializeNTThandlers(const int gpuNum);
void InitializeNTThandlers_lvl02(const int gpuNum);
template <class P>
void BootstrappingKeyToNTT(const TFHEpp::BootstrappingKey<P>& bk,
                           const int gpuNum);
#ifdef USE_KEY_BUNDLE
template <class P>
void BootstrappingKeyBundleToNTT(const TFHEpp::BootstrappingKey<P>& bk,
                                 const int gpuNum);
#endif
void DeleteBootstrappingKeyNTT(const int gpuNum);
void DeleteBootstrappingKeyNTT_lvl02(const int gpuNum);
void BootstrappingKeyFlatToNTT_lvl02(
    const TFHEpp::TRGSW<TFHEpp::lvl2param>* flat_bk,
    const uint32_t num_elements, const int gpuNum);

void CMUXNTTkernel(TFHEpp::lvl1param::T* const res, const NTTValue* const cs,
                   TFHEpp::lvl1param::T* const c1,
                   TFHEpp::lvl1param::T* const c0, cudaStream_t st,
                   const int gpuNum);

void Bootstrap(TFHEpp::lvl0param::T* const out,
               const TFHEpp::lvl0param::T* const in,
               const TFHEpp::lvl1param::T mu, const cudaStream_t st,
               const int gpuNum);
void BootstrapTLWE2TRLWE(TFHEpp::lvl1param::T* const out,
                         const TFHEpp::lvl0param::T* const in,
                         const TFHEpp::lvl1param::T mu, const cudaStream_t st,
                         const int gpuNum);
void SEIandBootstrap2TRLWE(TFHEpp::lvl1param::T* const out,
                           const TFHEpp::lvl1param::T* const in,
                           const TFHEpp::lvl1param::T mu, const cudaStream_t st,
                           const int gpuNum);

template <class brP, typename brP::targetP::T μ, class iksP>
void NandBootstrap(typename iksP::targetP::T* const out,
                   const typename brP::domainP::T* const in0,
                   const typename brP::domainP::T* const in1,
                   const cudaStream_t st, const int gpuNum);
template <class iksP, class brP, typename brP::targetP::T μ>
void NandBootstrap(typename brP::targetP::T* const out,
                   const typename iksP::domainP::T* const in0,
                   const typename iksP::domainP::T* const in1,
                   const cudaStream_t st, const int gpuNum);

// GPU-resident independent NANDs in one grid. Eligible CUDA and R9700
// profiles use cooperative row groups for small lvl02 batches; other batches
// use one ciphertext per block.
// Cooperative scratch is allocated/freed in stream order and supports capture.
// Strides count torus coefficients and must fit a complete TLWE. Input/output
// transfers are caller-owned. Distinct outputs must not overlap; in-place
// operation is supported when each output aliases only its corresponding input.
// count == 0 is a no-op, including when pointers are null and strides are zero.
template <class iksP, class brP, typename brP::targetP::T μ>
void NandBootstrapBatch(
    typename brP::targetP::T* out, std::size_t out_stride,
    const typename iksP::domainP::T* in0, std::size_t in0_stride,
    const typename iksP::domainP::T* in1, std::size_t in1_stride,
    uint32_t count, cudaStream_t st, int gpuNum);

// Public BR-to-IKS order: the same independent-grid and stride contract.
template <class brP, typename brP::targetP::T μ, class iksP>
void NandBootstrapBatch(
    typename iksP::targetP::T* out, std::size_t out_stride,
    const typename brP::domainP::T* in0, std::size_t in0_stride,
    const typename brP::domainP::T* in1, std::size_t in1_stride,
    uint32_t count, cudaStream_t st, int gpuNum);

template <class brP, typename brP::targetP::T μ, class iksP>
void OrBootstrap(typename iksP::targetP::T* const out,
                 const typename brP::domainP::T* const in0,
                 const typename brP::domainP::T* const in1,
                 const cudaStream_t st, const int gpuNum);
template <class iksP, class brP, typename brP::targetP::T μ>
void OrBootstrap(typename brP::targetP::T* const out,
                 const typename iksP::domainP::T* const in0,
                 const typename iksP::domainP::T* const in1,
                 const cudaStream_t st, const int gpuNum);

template <class brP, typename brP::targetP::T μ, class iksP>
void OrYNBootstrap(typename iksP::targetP::T* const out,
                   const typename brP::domainP::T* const in0,
                   const typename brP::domainP::T* const in1,
                   const cudaStream_t st, const int gpuNum);
template <class iksP, class brP, typename brP::targetP::T μ>
void OrYNBootstrap(typename brP::targetP::T* const out,
                   const typename iksP::domainP::T* const in0,
                   const typename iksP::domainP::T* const in1,
                   const cudaStream_t st, const int gpuNum);

template <class brP, typename brP::targetP::T μ, class iksP>
void OrNYBootstrap(typename iksP::targetP::T* const out,
                   const typename brP::domainP::T* const in0,
                   const typename brP::domainP::T* const in1,
                   const cudaStream_t st, const int gpuNum);
template <class iksP, class brP, typename brP::targetP::T μ>
void OrNYBootstrap(typename brP::targetP::T* const out,
                   const typename iksP::domainP::T* const in0,
                   const typename iksP::domainP::T* const in1,
                   const cudaStream_t st, const int gpuNum);

template <class brP, typename brP::targetP::T μ, class iksP>
void AndBootstrap(typename iksP::targetP::T* const out,
                  const typename brP::domainP::T* const in0,
                  const typename brP::domainP::T* const in1,
                  const cudaStream_t st, const int gpuNum);
template <class iksP, class brP, typename brP::targetP::T μ>
void AndBootstrap(typename brP::targetP::T* const out,
                  const typename iksP::domainP::T* const in0,
                  const typename iksP::domainP::T* const in1,
                  const cudaStream_t st, const int gpuNum);

template <class brP, typename brP::targetP::T μ, class iksP>
void AndYNBootstrap(typename iksP::targetP::T* const out,
                    const typename brP::domainP::T* const in0,
                    const typename brP::domainP::T* const in1,
                    const cudaStream_t st, const int gpuNum);
template <class iksP, class brP, typename brP::targetP::T μ>
void AndYNBootstrap(typename brP::targetP::T* const out,
                    const typename iksP::domainP::T* const in0,
                    const typename iksP::domainP::T* const in1,
                    const cudaStream_t st, const int gpuNum);

template <class brP, typename brP::targetP::T μ, class iksP>
void AndNYBootstrap(typename iksP::targetP::T* const out,
                    const typename brP::domainP::T* const in0,
                    const typename brP::domainP::T* const in1,
                    const cudaStream_t st, const int gpuNum);
template <class iksP, class brP, typename brP::targetP::T μ>
void AndNYBootstrap(typename brP::targetP::T* const out,
                    const typename iksP::domainP::T* const in0,
                    const typename iksP::domainP::T* const in1,
                    const cudaStream_t st, const int gpuNum);

template <class brP, typename brP::targetP::T μ, class iksP>
void NorBootstrap(typename iksP::targetP::T* const out,
                  const typename brP::domainP::T* const in0,
                  const typename brP::domainP::T* const in1,
                  const cudaStream_t st, const int gpuNum);
template <class iksP, class brP, typename brP::targetP::T μ>
void NorBootstrap(typename brP::targetP::T* const out,
                  const typename iksP::domainP::T* const in0,
                  const typename iksP::domainP::T* const in1,
                  const cudaStream_t st, const int gpuNum);

template <class brP, typename brP::targetP::T μ, class iksP>
void XorBootstrap(typename iksP::targetP::T* const out,
                  const typename brP::domainP::T* const in0,
                  const typename brP::domainP::T* const in1,
                  const cudaStream_t st, const int gpuNum);
template <class iksP, class brP, typename brP::targetP::T μ>
void XorBootstrap(typename brP::targetP::T* const out,
                  const typename iksP::domainP::T* const in0,
                  const typename iksP::domainP::T* const in1,
                  const cudaStream_t st, const int gpuNum);

template <class brP, typename brP::targetP::T μ, class iksP>
void XnorBootstrap(typename iksP::targetP::T* const out,
                   const typename brP::domainP::T* const in0,
                   const typename brP::domainP::T* const in1,
                   const cudaStream_t st, const int gpuNum);
template <class iksP, class brP, typename brP::targetP::T μ>
void XnorBootstrap(typename brP::targetP::T* const out,
                   const typename iksP::domainP::T* const in0,
                   const typename iksP::domainP::T* const in1,
                   const cudaStream_t st, const int gpuNum);

template <class P>
void CopyBootstrap(typename P::T* const out, const typename P::T* const in,
                   const cudaStream_t st, const int gpuNum);
template <class P>
void NotBootstrap(typename P::T* const out, const typename P::T* const in,
                  const cudaStream_t st, const int gpuNum);

template <class brP, typename brP::targetP::T μ, class iksP>
void MuxBootstrap(typename iksP::targetP::T* const out,
                  const typename brP::domainP::T* const inc,
                  const typename brP::domainP::T* const in1,
                  const typename brP::domainP::T* const in0,
                  const cudaStream_t st, const int gpuNum);
template <class iksP, class brP, typename brP::targetP::T μ>
void MuxBootstrap(typename brP::targetP::T* const out,
                  const typename iksP::domainP::T* const inc,
                  const typename iksP::domainP::T* const in1,
                  const typename iksP::domainP::T* const in0,
                  const cudaStream_t st, const int gpuNum);

template <class brP, typename brP::targetP::T μ, class iksP>
void NMuxBootstrap(typename iksP::targetP::T* const out,
                   const typename brP::domainP::T* const inc,
                   const typename brP::domainP::T* const in1,
                   const typename brP::domainP::T* const in0,
                   const cudaStream_t st, const int gpuNum);
template <class iksP, class brP, typename brP::targetP::T μ>
void NMuxBootstrap(typename brP::targetP::T* const out,
                   const typename iksP::domainP::T* const inc,
                   const typename iksP::domainP::T* const in1,
                   const typename iksP::domainP::T* const in0,
                   const cudaStream_t st, const int gpuNum);

// Heterogeneous indexed logic-gate batching for homomorphic circuit evaluation.
// Supports all 10 binary gates plus MUX/NMUX in a single grid launch, using
// cooperative multi-CTA dispatch for narrow critical-path waves and 2-BR-per-CTA
// BSK reuse (Batch2x) for wider waves and MUX/NMUX gates.
enum class GateOpKind : uint8_t {
    AND = 0,
    NAND = 1,
    ANDYN = 2,
    ANDNY = 3,
    OR = 4,
    NOR = 5,
    ORYN = 6,
    ORNY = 7,
    XOR = 8,
    XNOR = 9,
    MUX = 10,
    NMUX = 11,
};

struct IndexedGateOp {
    uint32_t out_idx;
    uint32_t in0_idx;
    uint32_t in1_idx;
    uint32_t in2_idx;  // Used by MUX/NMUX: in0=select, in1=whenTrue, in2=whenFalse.
    uint8_t kind;      // GateOpKind
    uint8_t pad[3];
};

struct IndexedNotOp {
    uint32_t out_idx;
    uint32_t in_idx;
};

// Public BR-to-IKS order (lvl0 I/O): ops[0..num_binary-1] must be binary gates
// (AND..XNOR) and ops[num_binary..num_binary+num_mux-1] must be MUX/NMUX.
// ops resides in device memory on gpuNum.
template <class brP, typename brP::targetP::T μ, class iksP>
void MixedGateBootstrapBatch(
    typename iksP::targetP::T* wire_out, std::size_t out_stride,
    const typename brP::domainP::T* wire_in, std::size_t in_stride,
    const IndexedGateOp* d_ops, uint32_t num_binary, uint32_t num_mux,
    cudaStream_t st, int gpuNum);

// Raw IKS-to-BR order (lvl1 I/O): same contract for Tangor's native circuit path.
template <class iksP, class brP, typename brP::targetP::T μ>
void MixedGateBootstrapBatch(
    typename brP::targetP::T* wire_out, std::size_t out_stride,
    const typename iksP::domainP::T* wire_in, std::size_t in_stride,
    const IndexedGateOp* d_ops, uint32_t num_binary, uint32_t num_mux,
    cudaStream_t st, int gpuNum);

template <class P>
void NotBootstrapBatch(typename P::T* wire_out, std::size_t out_stride,
                       const typename P::T* wire_in, std::size_t in_stride,
                       const IndexedNotOp* d_ops, uint32_t count,
                       cudaStream_t st, int gpuNum);

// Batched TLWE(lvl0) -> TRLWE(lvl1) blind rotation for RAM cell refreshes.
void BootstrapTLWE2TRLWEBatch(TFHEpp::lvl1param::T* out, std::size_t out_stride,
                              const TFHEpp::lvl0param::T* in, std::size_t in_stride,
                              TFHEpp::lvl1param::T mu, uint32_t count,
                              cudaStream_t st, int gpuNum);

// Batched HomMUXwoSE: lvl0 (inc, in1, in0) -> lvl1 TRLWE without sample extract.
void MuxWoSEBootstrapBatch(TFHEpp::lvl1param::T* out, std::size_t out_stride,
                           const TFHEpp::lvl0param::T* inc, std::size_t inc_stride,
                           const TFHEpp::lvl0param::T* in1, std::size_t in1_stride,
                           const TFHEpp::lvl0param::T* in0, std::size_t in0_stride,
                           uint32_t count, cudaStream_t st, int gpuNum);

// Initialize / clean up lvl02 + lvl21 CircuitBootstrapping GPU state from an
// existing CPU TFHEpp::EvalKey (e.g., from Iyokan's EvalKey).
void InitializeLvl02FromBKFFT(
    const TFHEpp::BootstrappingKeyFFT<TFHEpp::lvl02param>& bkfft, int gpuNum);
void CleanUpLvl02();

bool InitializeCircuitBootstrapping(const TFHEpp::EvalKey& ek, int gpuNum);
bool IsCircuitBootstrappingInitialized();
void CleanUpCircuitBootstrapping();

// Batched lvl0 TLWE -> lvl2 TRLWE ManyLUT blind rotation for CircuitBootstrapping
// into lvl1param TRGSW (l = lvl1param::l, Bgbit = lvl1param::Bgbit).
void BootstrapTLWE2TRLWELvl02ManyLUTBatch(
    TFHEpp::lvl2param::T* out, std::size_t out_stride,
    const TFHEpp::lvl0param::T* in, std::size_t in_stride,
    uint32_t count, cudaStream_t st, int gpuNum);

// Full batched GPU CircuitBootstrappingSubset:
// lvl0 TLWE -> lvl2 ManyLUT BR -> lvl21 SubsetIKS -> lvl21 SubsetPrivKS -> lvl1 TRGSW
// (out_stride in lvl1param::T elements, >= 8 * 2 * 1024 = 16384).
void CircuitBootstrappingSubsetBatch(
    TFHEpp::lvl1param::T* out_trgsw, std::size_t out_stride,
    const TFHEpp::lvl0param::T* in_tlwe, std::size_t in_stride,
    uint32_t count, cudaStream_t st, int gpuNum);

}  // namespace cufhe
