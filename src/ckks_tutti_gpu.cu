#include "include/ckks_tutti_gpu.cuh"

#if defined(TFHEPP_HAS_EXTENDED_MULTILIMB_PARAMS) && !defined(CUFHE_USE_HIP)

#include "include/ckks_tutti_rns_gpu.cuh"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iostream>
#include <mutex>
#include <stdexcept>
#include <vector>

namespace cufhe {
namespace {

using namespace ckks_tutti;

// ---------------------------------------------------------------------------
// Per-GPU shared RNS NTT/CRT/IFFT tables (initialized lazily once per GPU)
// ---------------------------------------------------------------------------
struct PerGpuRnsState {
    RnsDeviceTables tables;
    PrimeConst* d_primes = nullptr;
    bool smem_configured = false;
};

std::mutex g_rns_mutex;
PerGpuRnsState g_rns_states[16];

const PerGpuRnsState& get_gpu_rns(int gpuNum) {
    if (gpuNum < 0 || gpuNum >= 16)
        throw std::invalid_argument("invalid GPU index");
    std::lock_guard<std::mutex> lock(g_rns_mutex);
    auto& st = g_rns_states[gpuNum];
    if (!st.tables.initialized) {
        init_rns_tables(st.tables, st.d_primes, gpuNum);
    }
    if (!st.smem_configured) {
        CuSafeCall(cudaSetDevice(gpuNum));
        CuSafeCall(cudaFuncSetAttribute(
            encode_block0_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
            kHalfN * sizeof(double2)));
        CuSafeCall(cudaFuncSetAttribute(
            encode_accmul_roots_rns_kernel,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            kHalfN * sizeof(double2)));
        st.smem_configured = true;
    }
    return st;
}

// ---------------------------------------------------------------------------
// RAII device and pinned host buffer helpers
// ---------------------------------------------------------------------------
template <class T>
struct DevBuf {
    T* ptr = nullptr;
    std::size_t count = 0;

    DevBuf() = default;
    ~DevBuf() { reset(); }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
    DevBuf(DevBuf&& o) noexcept : ptr(o.ptr), count(o.count) {
        o.ptr = nullptr;
        o.count = 0;
    }
    DevBuf& operator=(DevBuf&& o) noexcept {
        if (this != &o) {
            reset();
            ptr = o.ptr;
            count = o.count;
            o.ptr = nullptr;
            o.count = 0;
        }
        return *this;
    }

    void alloc(std::size_t n) {
        reset();
        if (n == 0) return;
        CuSafeCall(cudaMalloc(&ptr, n * sizeof(T)));
        count = n;
    }
    void reset() {
        if (ptr) {
            cudaFree(ptr);
            ptr = nullptr;
            count = 0;
        }
    }
    std::size_t bytes() const { return count * sizeof(T); }
};

template <class T>
struct PinnedBuf {
    T* ptr = nullptr;
    std::size_t count = 0;

    PinnedBuf() = default;
    ~PinnedBuf() { reset(); }
    PinnedBuf(const PinnedBuf&) = delete;
    PinnedBuf& operator=(const PinnedBuf&) = delete;

    void alloc(std::size_t n) {
        reset();
        if (n == 0) return;
        CuSafeCall(cudaHostAlloc(&ptr, n * sizeof(T), cudaHostAllocDefault));
        count = n;
    }
    void reset() {
        if (ptr) {
            cudaFreeHost(ptr);
            ptr = nullptr;
            count = 0;
        }
    }
};

// Fast exact host 64-bit Barrett modulo using precomputed recip = floor(2^64/p)
inline uint32_t reduce_u64_mod_p_host(uint64_t x, const PrimeConst& pc) {
    uint64_t q =
        static_cast<uint64_t>((static_cast<__uint128_t>(x) * pc.recip) >> 64);
    uint32_t r = static_cast<uint32_t>(x - q * pc.p);
    return r >= pc.p ? r - pc.p : r;
}

int choose_prime_count(int need_bits) {
    double acc_bits = 0.0;
    for (int k = 0; k < kMaxPrimes; ++k) {
        acc_bits += std::log2(static_cast<double>(kPrimeSpecs[k].p));
        if (k + 1 >= 2 && acc_bits > static_cast<double>(need_bits) + 0.5)
            return k + 1;
    }
    throw std::invalid_argument("required CRT bit width exceeds 10 primes");
}

template <class T>
inline uint32_t centered_torus_mod_p_fast(const T& raw, int log_q, int limbs,
                                          const PrimeConst& pc) {
    UInt256 v = {{raw.limb[0], raw.limb[1], raw.limb[2], raw.limb[3]}};
    v = u256_mask_bits(v, log_q);
    bool neg = u256_get_bit(v, log_q - 1);
    UInt256 mag = neg ? u256_mask_bits(u256_neg(v), log_q) : v;
    uint64_t acc = 0;
    for (int l = limbs - 1; l >= 0; --l) {
        acc = reduce_u64_mod_p_host(
            acc * pc.r2_mod_p + reduce_u64_mod_p_host(mag.w[l], pc), pc);
    }
    uint32_t r = static_cast<uint32_t>(acc);
    return (neg && r != 0u) ? (pc.p - r) : r;
}

inline uint32_t signed_i64_mod_p_host(int64_t v, const PrimeConst& pc) {
    if (v >= 0) return reduce_u64_mod_p_host(static_cast<uint64_t>(v), pc);
    uint64_t mag = static_cast<uint64_t>(-(v + 1)) + 1ull;
    uint32_t r = reduce_u64_mod_p_host(mag, pc);
    return r == 0u ? 0u : (pc.p - r);
}

inline void launch_ntt_fwd(uint32_t* out, const uint32_t* in, int batch, int K,
                           const PerGpuRnsState& rns, cudaStream_t stream) {
    if (batch <= 0) return;
    dim3 grid(batch, K);
    ntt8192_fwd_batch_kernel<<<grid, 512, 0, stream>>>(
        out, in, rns.tables.d_fwd_w2, rns.d_primes, batch, 0);
}

inline void launch_ntt_inv(uint32_t* out, const uint32_t* in, int batch, int K,
                           const PerGpuRnsState& rns, cudaStream_t stream) {
    if (batch <= 0) return;
    dim3 grid(batch, K);
    ntt8192_inv_batch_kernel<<<grid, 512, 0, stream>>>(
        out, in, rns.tables.d_inv_w2, rns.d_primes, batch, 0);
}

inline void launch_to_montgomery(uint32_t* data, std::size_t elems_per_prime,
                                 int K, const PerGpuRnsState& rns,
                                 cudaStream_t stream) {
    dim3 block(256);
    dim3 grid(static_cast<unsigned int>((elems_per_prime + 255) / 256), K);
    to_montgomery_kernel<<<grid, block, 0, stream>>>(
        data, rns.d_primes, elems_per_prime, K);
}

// ---------------------------------------------------------------------------
// GPU Gadget Key + fused Decompose-NTT -> MAC -> INTT -> CRT launcher
// ---------------------------------------------------------------------------
struct GpuGadgetKey {
    DevBuf<uint32_t> ntt_mont;
    int rows = 0;
    int K = 0;
    int log_q = 0;
    int base_bits = 0;

    std::size_t bytes() const { return ntt_mont.bytes(); }
};

template <class FetchCoeff>
void upload_gadget_key(GpuGadgetKey& out, int rows, int log_q, int base_bits,
                       int K, FetchCoeff&& fetch, const PerGpuRnsState& rns) {
    out.rows = rows;
    out.log_q = log_q;
    out.base_bits = base_bits;
    out.K = K;
    const int limbs = (log_q + 63) / 64;
    const std::size_t polys_per_prime = static_cast<std::size_t>(rows) * 2;
    const std::size_t elems_per_prime = polys_per_prime * kN;
    std::vector<uint32_t> h_buf(static_cast<std::size_t>(K) * elems_per_prime);

#pragma omp parallel for schedule(static)
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < 2; ++c) {
            for (int i = 0; i < kN; ++i) {
                const auto val = fetch(r, c, i);
                for (int p = 0; p < K; ++p) {
                    h_buf[(static_cast<std::size_t>(p) * polys_per_prime +
                           static_cast<std::size_t>(r) * 2 + c) *
                              kN +
                          i] = centered_torus_mod_p_fast(
                        val, log_q, limbs, rns.tables.primes[p]);
                }
            }
        }
    }

    out.ntt_mont.alloc(h_buf.size());
    CuSafeCall(cudaMemcpy(out.ntt_mont.ptr, h_buf.data(),
                          h_buf.size() * sizeof(uint32_t),
                          cudaMemcpyHostToDevice));
    launch_ntt_fwd(out.ntt_mont.ptr, out.ntt_mont.ptr,
                   static_cast<int>(polys_per_prime), K, rns, nullptr);
    launch_to_montgomery(out.ntt_mont.ptr, elems_per_prime, K, rns, nullptr);
    CuSafeCall(cudaStreamSynchronize(nullptr));
}

// Fused GadgetSwitch: Decompose+Auto+FwdNTT -> GadgetMAC -> InvNTT -> CRT
inline void run_gadget_switch_batch(
    UInt256* d_out, const UInt256* d_in_poly, std::size_t in_stride,
    const UInt256* d_base_trlwe, std::size_t base_stride, int batch,
    const GpuGadgetKey& key, int drop_bits, int mode, uint32_t d_inv,
    uint32_t* d_ntt_a, uint32_t* d_ntt_b, const PerGpuRnsState& rns,
    cudaStream_t stream) {
    if (batch <= 0) return;
    // 1. Fused Balanced-Decompose (+ Automorphism) + Forward NTT -> d_ntt_a
    {
        dim3 grid(batch * key.rows, key.K);
        ntt8192_fwd_decompose_kernel<<<grid, 512, 0, stream>>>(
            d_ntt_a, d_in_poly, in_stride, batch, key.log_q, key.base_bits,
            key.rows, d_inv, rns.tables.d_fwd_w2, rns.d_primes);
    }
    // 2. Gadget MAC -> d_ntt_b [K][batch * 2][8192]
    {
        dim3 block(256);
        dim3 grid((kN / 4) / 256, batch, key.K);
        gadget_mac_batch_kernel<<<grid, block, 0, stream>>>(
            d_ntt_b, d_ntt_a, key.ntt_mont.ptr, batch, key.rows, rns.d_primes);
    }
    // 3. Inverse NTT in-place on d_ntt_b
    launch_ntt_inv(d_ntt_b, d_ntt_b, batch * 2, key.K, rns, stream);

    // 4. CRT finish
    launch_crt_trlwe_finish(d_out, d_ntt_b, d_base_trlwe, base_stride, batch,
                            key.K, key.log_q, drop_bits, mode, d_inv,
                            rns.tables, rns.d_primes, stream);
}

// ---------------------------------------------------------------------------
// GPU S2C Compact Real Linear Transform
// Merges direct + conjugate into ONE combined baby tree (batch 2,4,8,16,32,64),
// ONE combined plaintext MAC, ONE inverse NTT/CRT, and ONE giant merge tree!
// ---------------------------------------------------------------------------
struct GpuS2CLinear {
    int eval_in_log_q = 0;
    int plain_log_delta = 0;
    int eval_out_log_q = 0;
    int aux_log_scale = 0;
    int k_step = 0;
    int baby_bits = 0;
    int giant_bits = 0;
    int num_groups = 0;  // 1 << giant_bits (or active giant groups)
    int total_terms = 0;
    int K_plain = 4;
    bool has_direct = false;
    bool has_conjugate = false;

    DevBuf<uint32_t> pt_ntt_mont;   // [K_plain][total_terms][8192]
    DevBuf<int> d_group_offsets;    // [num_groups + 1]
    DevBuf<int> d_term_baby;        // [total_terms]
    std::vector<GpuGadgetKey> input_rot_keys;   // [0..baby_bits-1]
    GpuGadgetKey input_conj_key;                // gk[nbit]
    std::vector<GpuGadgetKey> output_rot_keys;  // [0..giant_bits-1]

    std::size_t bytes() const {
        std::size_t total = pt_ntt_mont.bytes() + d_group_offsets.bytes() +
                            d_term_baby.bytes() + input_conj_key.bytes();
        for (const auto& k : input_rot_keys) total += k.bytes();
        for (const auto& k : output_rot_keys) total += k.bytes();
        return total;
    }

    template <class P, std::uint32_t EvalQ, std::uint32_t EvalDelta,
              std::uint32_t PlainDelta>
    void upload(
        const TFHEpp::CKKSCompactRealLinearTransformPlan<P, EvalQ, EvalDelta,
                                                         PlainDelta>& plan,
        const TFHEpp::CKKSGaloisKey<P, EvalQ>& in_gk,
        const TFHEpp::CKKSGaloisKey<P, EvalQ - PlainDelta>& out_gk,
        int aux_scale, const PerGpuRnsState& rns) {
        eval_in_log_q = static_cast<int>(EvalQ);
        plain_log_delta = static_cast<int>(PlainDelta);
        eval_out_log_q = static_cast<int>(EvalQ - PlainDelta);
        aux_log_scale = aux_scale;
        has_direct = plan.has_direct;
        has_conjugate = plan.has_conjugate;

        k_step = has_direct ? plan.direct.k_step : plan.conjugate.k_step;
        if (k_step <= 0 || !std::has_single_bit(static_cast<unsigned>(k_step)))
            throw std::invalid_argument("S2C GPU requires power-of-two k_step");
        baby_bits =
            static_cast<int>(std::countr_zero(static_cast<unsigned>(k_step)));

        int max_giant = 0;
        if (has_direct)
            for (const auto& g : plan.direct.groups)
                max_giant = std::max(max_giant, g.giant_step);
        if (has_conjugate)
            for (const auto& g : plan.conjugate.groups)
                max_giant = std::max(max_giant, g.giant_step);
        giant_bits = max_giant > 0 ? static_cast<int>(std::bit_width(
                                         static_cast<unsigned>(max_giant)))
                                   : 0;
        num_groups = 1 << giant_bits;

        // Merge direct + conjugate terms per giant_step into one combined table!
        // When both are present: direct baby s -> 2*s, conjugate baby s -> 2*s+1.
        const bool both = has_direct && has_conjugate;
        struct TermRef {
            int baby_id;
            const std::array<std::int64_t, P::n>* coeffs;
        };
        std::vector<std::vector<TermRef>> merged(num_groups);
        if (has_direct) {
            for (const auto& g : plan.direct.groups) {
                for (const auto& t : g.terms) {
                    merged[g.giant_step].push_back(
                        {both ? (2 * t.baby_step) : t.baby_step,
                         &t.coefficients});
                }
            }
        }
        if (has_conjugate) {
            for (const auto& g : plan.conjugate.groups) {
                for (const auto& t : g.terms) {
                    merged[g.giant_step].push_back(
                        {both ? (2 * t.baby_step + 1) : t.baby_step,
                         &t.coefficients});
                }
            }
        }

        std::vector<int> h_offsets(num_groups + 1, 0);
        std::vector<int> h_babies;
        std::vector<const std::array<std::int64_t, P::n>*> flat_coeffs;
        int64_t max_pt_abs = 1;
        int max_terms_in_group = 1;
        for (int g = 0; g < num_groups; ++g) {
            int nt = static_cast<int>(merged[g].size());
            max_terms_in_group = std::max(max_terms_in_group, nt);
            for (const auto& tr : merged[g]) {
                h_babies.push_back(tr.baby_id);
                flat_coeffs.push_back(tr.coeffs);
                for (int i = 0; i < kN; ++i) {
                    int64_t c = (*tr.coeffs)[i];
                    max_pt_abs = std::max(max_pt_abs, c < 0 ? -c : c);
                }
            }
            h_offsets[g + 1] = static_cast<int>(h_babies.size());
        }
        total_terms = static_cast<int>(h_babies.size());
        int pt_bits =
            static_cast<int>(std::bit_width(static_cast<uint64_t>(max_pt_abs)));
        int term_bits = static_cast<int>(
            std::bit_width(static_cast<unsigned>(max_terms_in_group)));
        int need_bits = eval_in_log_q + pt_bits + kNBit + term_bits;
        K_plain = choose_prime_count(need_bits);

        const std::size_t elems_per_prime =
            static_cast<std::size_t>(total_terms) * kN;
        std::vector<uint32_t> h_pt(static_cast<std::size_t>(K_plain) *
                                   elems_per_prime);
#pragma omp parallel for schedule(static)
        for (int tidx = 0; tidx < total_terms; ++tidx) {
            const auto& coeffs = *flat_coeffs[tidx];
            for (int i = 0; i < kN; ++i) {
                int64_t c = coeffs[i];
                for (int p = 0; p < K_plain; ++p) {
                    h_pt[(static_cast<std::size_t>(p) * total_terms + tidx) * kN +
                         i] = signed_i64_mod_p_host(c, rns.tables.primes[p]);
                }
            }
        }
        pt_ntt_mont.alloc(h_pt.size());
        CuSafeCall(cudaMemcpy(pt_ntt_mont.ptr, h_pt.data(),
                              h_pt.size() * sizeof(uint32_t),
                              cudaMemcpyHostToDevice));
        launch_ntt_fwd(pt_ntt_mont.ptr, pt_ntt_mont.ptr, total_terms, K_plain,
                       rns, nullptr);
        launch_to_montgomery(pt_ntt_mont.ptr, elems_per_prime, K_plain, rns,
                             nullptr);

        d_group_offsets.alloc(h_offsets.size());
        d_term_baby.alloc(h_babies.size());
        CuSafeCall(cudaMemcpy(d_group_offsets.ptr, h_offsets.data(),
                              h_offsets.size() * sizeof(int),
                              cudaMemcpyHostToDevice));
        CuSafeCall(cudaMemcpy(d_term_baby.ptr, h_babies.data(),
                              h_babies.size() * sizeof(int),
                              cudaMemcpyHostToDevice));
        CuSafeCall(cudaStreamSynchronize(nullptr));

        // Upload needed Galois keys.
        constexpr int in_rows =
            static_cast<int>(TFHEpp::CKKSKeySwitchRowCountForLevel<P, EvalQ>());
        constexpr int in_bits = static_cast<int>(P::B̅gbit);
        int K_in = choose_prime_count(
            eval_in_log_q + in_bits + kNBit +
            static_cast<int>(std::bit_width(static_cast<unsigned>(in_rows))));

        input_rot_keys.resize(baby_bits);
        for (int b = 0; b < baby_bits; ++b) {
            upload_gadget_key(
                input_rot_keys[b], in_rows, eval_in_log_q, in_bits, K_in,
                [&](int r, int c, int i) { return in_gk[b][0][r][c][i]; }, rns);
        }
        if (has_conjugate) {
            upload_gadget_key(
                input_conj_key, in_rows, eval_in_log_q, in_bits, K_in,
                [&](int r, int c, int i) { return in_gk[P::nbit][0][r][c][i]; },
                rns);
        }

        constexpr int out_rows = static_cast<int>(
            TFHEpp::CKKSKeySwitchRowCountForLevel<P, EvalQ - PlainDelta>());
        int K_out = choose_prime_count(
            eval_out_log_q + in_bits + kNBit +
            static_cast<int>(std::bit_width(static_cast<unsigned>(out_rows))));
        output_rot_keys.resize(giant_bits);
        for (int b = 0; b < giant_bits; ++b) {
            upload_gadget_key(
                output_rot_keys[b], out_rows, eval_out_log_q, in_bits, K_out,
                [&](int r, int c, int i) {
                    return out_gk[baby_bits + b][0][r][c][i];
                },
                rns);
        }
    }

    // d_babies must hold >= (both ? 2 : 1) * k_step TRLWEs (128 TRLWEs = 64 MB)
    // d_giants must hold >= num_groups TRLWEs (64 TRLWEs = 32 MB)
    void apply(UInt256* d_out_raised, const UInt256* d_in_lifted,
               UInt256* d_babies, UInt256* d_giants, uint32_t* d_ntt_a,
               uint32_t* d_ntt_b, const PerGpuRnsState& rns,
               cudaStream_t stream) const {
        const bool both = has_direct && has_conjugate;
        const int num_roots = both ? 2 : 1;
        const int total_babies = num_roots * k_step;

        // 1. Seed baby tree roots: [direct] or [conj] or [direct, conj]
        if (has_direct) {
            CuSafeCall(cudaMemcpyAsync(d_babies, d_in_lifted,
                                       2 * kN * sizeof(UInt256),
                                       cudaMemcpyDeviceToDevice, stream));
        }
        if (has_conjugate) {
            UInt256* conj_dst =
                has_direct ? (d_babies + 2 * kN) : d_babies;
            run_gadget_switch_batch(conj_dst, d_in_lifted, 2 * kN, d_in_lifted,
                                    2 * kN, 1, input_conj_key, 0, /*mode=0*/ 0,
                                    2u * kN - 1u, d_ntt_a, d_ntt_b, rns, stream);
        }

        // 2. Single combined binary baby-step tree (batch = 2,4,8,16,32,64!)
        uint32_t d_exp = 5u;
        for (int bit = 0; bit < baby_bits; ++bit) {
            int batch = num_roots << bit;
            uint32_t d_inv = mod_inv_2N(d_exp);
            run_gadget_switch_batch(
                d_babies + static_cast<std::size_t>(batch) * 2 * kN, d_babies,
                2 * kN, d_babies, 2 * kN, batch, input_rot_keys[bit], 0,
                /*mode=0*/ 0, d_inv, d_ntt_a, d_ntt_b, rns, stream);
            d_exp = static_cast<uint32_t>(
                (static_cast<uint64_t>(d_exp) * d_exp) % (2 * kN));
        }

        // 3. Fused centered-to-RNS + forward NTT of all total_babies TRLWEs
        {
            dim3 grid(total_babies * 2, K_plain);
            ntt8192_fwd_trlwe_centered_kernel<<<grid, 512, 0, stream>>>(
                d_ntt_a, d_babies, total_babies, eval_in_log_q,
                rns.tables.d_fwd_w2, rns.d_primes);
        }

        // 4. Single combined direct+conjugate plaintext-diagonal MAC
        {
            dim3 block(256);
            dim3 grid((kN / 4) / 256, num_groups, K_plain);
            s2c_plain_mac_kernel<<<grid, block, 0, stream>>>(
                d_ntt_b, d_ntt_a, total_babies, 0, pt_ntt_mont.ptr,
                d_group_offsets.ptr, d_term_baby.ptr, num_groups, total_terms,
                rns.d_primes);
        }

        // 5. Single inverse NTT + CRT + rounded_rshift by plain_log_delta
        launch_ntt_inv(d_ntt_b, d_ntt_b, num_groups * 2, K_plain, rns, stream);
        launch_crt_trlwe_finish(d_giants, d_ntt_b, nullptr, 0, num_groups,
                                K_plain, eval_in_log_q, plain_log_delta,
                                /*mode=2*/ 2, 1u, rns.tables, rns.d_primes,
                                stream);

        // 6. Single giant-step binary merge tree (batch = 32,16,8,4,2,1)
        uint32_t d_base = 5u;
        for (int s = 0; s < baby_bits; ++s)
            d_base = static_cast<uint32_t>(
                (static_cast<uint64_t>(d_base) * d_base) % (2 * kN));
        std::vector<uint32_t> giant_d(giant_bits);
        for (int b = 0; b < giant_bits; ++b) {
            giant_d[b] = d_base;
            d_base = static_cast<uint32_t>(
                (static_cast<uint64_t>(d_base) * d_base) % (2 * kN));
        }

        for (int bit = giant_bits - 1; bit >= 0; --bit) {
            int half = 1 << bit;
            uint32_t d_inv = mod_inv_2N(giant_d[bit]);
            const UInt256* hi_src =
                d_giants + static_cast<std::size_t>(half) * 2 * kN;
            run_gadget_switch_batch(d_giants, hi_src, 2 * kN, hi_src, 2 * kN,
                                    half, output_rot_keys[bit], 0,
                                    /*mode=3*/ 3, d_inv, d_ntt_a, d_ntt_b, rns,
                                    stream);
        }

        CuSafeCall(cudaMemcpyAsync(d_out_raised, d_giants,
                                   2 * kN * sizeof(UInt256),
                                   cudaMemcpyDeviceToDevice, stream));
    }
};

// ---------------------------------------------------------------------------
// Core TUTTI Bootstrapper on GPU (shared by LL13 and BooleanLL13!)
// ---------------------------------------------------------------------------
template <class Schedule>
struct GpuTuttiCore {
    using P = typename Schedule::Param;
    static constexpr int kBaseLogQ =
        static_cast<int>(Schedule::coefficient_log_q);
    static constexpr int kBlocks = static_cast<int>(Schedule::blocks);
    static constexpr int kStride = static_cast<int>(Schedule::stride);
    static constexpr int kBlockWidth = static_cast<int>(Schedule::block_width);
    static constexpr int kCandidates = static_cast<int>(Schedule::candidates);
    static constexpr int kIndicatorCount =
        static_cast<int>(Schedule::indicator_count);
    static constexpr int kTreeDepth = static_cast<int>(Schedule::tree_depth);
    static constexpr int kLogDelta = static_cast<int>(Schedule::log_delta);
    static constexpr int kPlainLogDelta =
        static_cast<int>(Schedule::plain_log_delta);
    static constexpr int kFactorLogQ = static_cast<int>(Schedule::factor_log_q);
    static constexpr int kSelectorLogQ =
        static_cast<int>(Schedule::selector_log_q);
    static constexpr int kAccMulDrop = static_cast<int>(Schedule::accmul_drop);
    static constexpr int kTreeLogQ = static_cast<int>(Schedule::tree_log_q);
    static constexpr int kOutputLogQ = static_cast<int>(Schedule::output_log_q);
    static constexpr int kOutputDrop = static_cast<int>(Schedule::output_drop);
    static constexpr int kAuxScale =
        static_cast<int>(Schedule::auxiliary_log_scale);
    static constexpr int kOutputKeyLogQ =
        static_cast<int>(Schedule::output_key_log_q);

    int K_ind = 0;
    GpuGadgetKey to_sparse;
    DevBuf<uint32_t> ind_ntt_mont;
    std::array<GpuGadgetKey, kTreeDepth> relin_keys;
    GpuGadgetKey conj_key;
    double factor_amp = 1.0;

    std::size_t bytes() const {
        std::size_t total =
            to_sparse.bytes() + ind_ntt_mont.bytes() + conj_key.bytes();
        for (const auto& rk : relin_keys) total += rk.bytes();
        return total;
    }

    void upload(const TFHEpp::CKKSTuttiKey<Schedule>& key,
                const PerGpuRnsState& rns) {
        factor_amp = Schedule::factor_amplitude();

        using SP = typename Schedule::SparseParam;
        constexpr int sp_rows = static_cast<int>(
            TFHEpp::CKKSKeySwitchRowCountForLevel<SP,
                                                  Schedule::coefficient_log_q>());
        constexpr int sp_bits = static_cast<int>(SP::B̅gbit);
        int K_sp = choose_prime_count(
            kBaseLogQ + sp_bits + kNBit +
            static_cast<int>(std::bit_width(static_cast<unsigned>(sp_rows))));
        upload_gadget_key(
            to_sparse, sp_rows, kBaseLogQ, sp_bits, K_sp,
            [&](int r, int c, int i) { return key.to_sparse[0][r][c][i]; }, rns);

        int need_ind_bits =
            kSelectorLogQ + (kPlainLogDelta + 1) + kNBit +
            static_cast<int>(
                std::bit_width(static_cast<unsigned>(kCandidates)));
        K_ind = choose_prime_count(need_ind_bits);
        {
            const int ind_limbs = (kSelectorLogQ + 63) / 64;
            const std::size_t polys_per_prime =
                static_cast<std::size_t>(kIndicatorCount) * 2;
            const std::size_t elems_per_prime = polys_per_prime * kN;
            std::vector<uint32_t> h_ind(static_cast<std::size_t>(K_ind) *
                                        elems_per_prime);
#pragma omp parallel for schedule(static)
            for (int j = 0; j < kIndicatorCount; ++j) {
                for (int c = 0; c < 2; ++c) {
                    for (int i = 0; i < kN; ++i) {
                        const auto& val = key.indicators[j].ct[c][i];
                        for (int p = 0; p < K_ind; ++p) {
                            h_ind[(static_cast<std::size_t>(p) * polys_per_prime +
                                   static_cast<std::size_t>(j) * 2 + c) *
                                      kN +
                                  i] = centered_torus_mod_p_fast(
                                val, kSelectorLogQ, ind_limbs,
                                rns.tables.primes[p]);
                        }
                    }
                }
            }
            ind_ntt_mont.alloc(h_ind.size());
            CuSafeCall(cudaMemcpy(ind_ntt_mont.ptr, h_ind.data(),
                                  h_ind.size() * sizeof(uint32_t),
                                  cudaMemcpyHostToDevice));
            launch_ntt_fwd(ind_ntt_mont.ptr, ind_ntt_mont.ptr,
                           static_cast<int>(polys_per_prime), K_ind, rns,
                           nullptr);
            launch_to_montgomery(ind_ntt_mont.ptr, elems_per_prime, K_ind, rns,
                                 nullptr);
            CuSafeCall(cudaStreamSynchronize(nullptr));
        }

        auto upload_relin_level = [&]<std::size_t Lvl>() {
            const auto& rk = key.relin.template get<Lvl>();
            using RK = std::decay_t<decltype(rk)>;
            constexpr int Q = static_cast<int>(RK::log_q);
            constexpr int Bg = static_cast<int>(RK::relin_bgbit);
            constexpr int Bbar = static_cast<int>(RK::relin_bbarbit);
            constexpr int primary_rows = static_cast<int>(RK::primary_rows);
            constexpr int bbar_rows = static_cast<int>(RK::bbar_rows);

            int K_rk = choose_prime_count(
                Q + Bg + kNBit +
                static_cast<int>(
                    std::bit_width(static_cast<unsigned>(primary_rows))));

            std::vector<typename P::T> ordinary(
                static_cast<std::size_t>(primary_rows) * 2 * kN);
#pragma omp parallel for collapse(2) schedule(static)
            for (int r = 0; r < primary_rows; ++r) {
                for (int c = 0; c < 2; ++c) {
                    for (int i = 0; i < kN; ++i) {
                        typename P::T value{};
                        for (int d = 0; d < bbar_rows; ++d) {
                            value += P::T::from_signed_i64(rk.data[r][d][c][i])
                                     << ((bbar_rows - d - 1) * Bbar);
                        }
                        ordinary[(static_cast<std::size_t>(r) * 2 + c) * kN + i] =
                            TFHEpp::ckks_detail::reduceToLevel<P, RK::log_q>(
                                value);
                    }
                }
            }
            upload_gadget_key(
                relin_keys[Lvl], primary_rows, Q, Bg, K_rk,
                [&](int r, int c, int i) {
                    return ordinary[(static_cast<std::size_t>(r) * 2 + c) * kN +
                                    i];
                },
                rns);
        };
        [&]<std::size_t... Is>(std::index_sequence<Is...>) {
            (upload_relin_level.template operator()<Is>(), ...);
        }(std::make_index_sequence<kTreeDepth>{});

        constexpr int conj_rows = static_cast<int>(
            TFHEpp::CKKSKeySwitchRowCountForLevel<P, Schedule::output_key_log_q>());
        constexpr int conj_bits = static_cast<int>(P::B̅gbit);
        int K_conj = choose_prime_count(
            kOutputKeyLogQ + conj_bits + kNBit +
            static_cast<int>(std::bit_width(static_cast<unsigned>(conj_rows))));
        upload_gadget_key(
            conj_key, conj_rows, kOutputKeyLogQ, conj_bits, K_conj,
            [&](int r, int c, int i) { return key.conjugation[0][r][c][i]; },
            rns);
    }

    void runBootstrapCoefficients(
        UInt256* d_out_slots, const UInt256* d_in_coeffs, UInt256* d_buf_a,
        UInt256* d_buf_b, UInt256* d_buf_c, uint32_t* d_ntt_a,
        uint32_t* d_ntt_b, double2* d_roots, double2* d_block0_slots,
        const PerGpuRnsState& rns, CKKSTuttiGpuTimings* timings,
        cudaStream_t stream) const {
        cudaEvent_t ev0 = nullptr, ev1 = nullptr, ev2 = nullptr, ev3 = nullptr,
                    ev4 = nullptr;
        if (timings) {
            CuSafeCall(cudaEventCreate(&ev0));
            CuSafeCall(cudaEventCreate(&ev1));
            CuSafeCall(cudaEventCreate(&ev2));
            CuSafeCall(cudaEventCreate(&ev3));
            CuSafeCall(cudaEventCreate(&ev4));
            CuSafeCall(cudaEventRecord(ev0, stream));
        }

        // Step 1: Sparse key switch at base_log_q
        run_gadget_switch_batch(d_buf_c, d_in_coeffs, 2 * kN, d_in_coeffs,
                                2 * kN, 1, to_sparse, 0, /*mode=0*/ 0, 1u,
                                d_ntt_a, d_ntt_b, rns, stream);
        if (timings) CuSafeCall(cudaEventRecord(ev1, stream));

        // Step 2: AccMul -> 64 factors in d_buf_a[0..63]
        {
            const double block0_scale = std::ldexp(factor_amp, kLogDelta);
            tutti_compute_roots_kernel<<<kN / 256, 256, 0, stream>>>(
                d_roots, d_block0_slots, d_buf_c, kBaseLogQ, block0_scale);

            encode_block0_kernel<<<1, 512, kHalfN * sizeof(double2), stream>>>(
                d_buf_a, d_block0_slots, rns.tables.d_m_to_slot_br,
                rns.tables.d_ifft_twiddles, rns.tables.d_untwist, kFactorLogQ);

            const double plain_scale = std::ldexp(factor_amp, kPlainLogDelta);
            encode_accmul_roots_rns_kernel<<<kIndicatorCount, 512,
                                             kHalfN * sizeof(double2),
                                             stream>>>(
                d_ntt_a, d_roots, rns.tables.d_m_to_slot_br,
                rns.tables.d_ifft_twiddles, rns.tables.d_untwist, kBlockWidth,
                kStride, kCandidates, kIndicatorCount, plain_scale, K_ind,
                rns.d_primes);

            launch_ntt_fwd(d_ntt_a, d_ntt_a, kIndicatorCount, K_ind, rns,
                           stream);

            {
                dim3 block(256);
                dim3 grid((kN / 4) / 256, kBlocks - 1, K_ind);
                accmul_mac_kernel<<<grid, block, 0, stream>>>(
                    d_ntt_b, d_ntt_a, ind_ntt_mont.ptr, kBlocks - 1,
                    kCandidates, rns.d_primes);
            }

            launch_ntt_inv(d_ntt_b, d_ntt_b, (kBlocks - 1) * 2, K_ind, rns,
                           stream);

            launch_crt_trlwe_finish(
                d_buf_a + 2 * kN, d_ntt_b, nullptr, 0, kBlocks - 1, K_ind,
                kSelectorLogQ, kAccMulDrop, /*mode=2*/ 2, 1u, rns.tables,
                rns.d_primes, stream);
        }
        if (timings) CuSafeCall(cudaEventRecord(ev2, stream));

        // Step 3: 6-level balanced product tree (fused tensor limbs + NTT!)
        UInt256* cur_factors = d_buf_a;
        UInt256* nxt_factors = d_buf_b;
        for (int lvl = 0; lvl < kTreeDepth; ++lvl) {
            const int num_pairs = kBlocks >> (lvl + 1);
            const int Q = kFactorLogQ - lvl * kLogDelta;
            const int L = (Q + 63) / 64;

            // 3a. Fused limbs-to-RNS + forward NTT (5 primes)
            {
                dim3 grid(num_pairs * 4 * L, 5);
                ntt8192_fwd_tensor_limbs_kernel<<<grid, 512, 0, stream>>>(
                    d_ntt_a, cur_factors, num_pairs, L, Q, rns.tables.d_fwd_w2,
                    rns.d_primes);
            }
            {
                dim3 block(256);
                dim3 grid(kN / 256, num_pairs, 5);
                tensor_pointwise_mul_kernel<<<grid, block, 0, stream>>>(
                    d_ntt_b, d_ntt_a, num_pairs, L, rns.d_primes);
            }
            launch_ntt_inv(d_ntt_b, d_ntt_b, num_pairs * 3 * L, 5, rns, stream);

            UInt256* d_m01 = d_buf_c;
            UInt256* d_m2 =
                d_buf_c + static_cast<std::size_t>(num_pairs) * 2 * kN;
            {
                dim3 block(256);
                dim3 grid(kN / 256, num_pairs);
                tensor_crt_recombine_kernel<<<grid, block, 0, stream>>>(
                    d_m01, d_m2, d_ntt_b, num_pairs, L, Q, rns.tables.d_crt,
                    rns.d_primes);
            }

            // 3b. Fused relin (decompose+NTT -> MAC -> INTT -> CRT+add+rescale)
            run_gadget_switch_batch(nxt_factors, d_m2, kN, d_m01, 2 * kN,
                                    num_pairs, relin_keys[lvl], kLogDelta,
                                    /*mode=1*/ 1, 1u, d_ntt_a, d_ntt_b, rns,
                                    stream);

            std::swap(cur_factors, nxt_factors);
        }
        if (timings) CuSafeCall(cudaEventRecord(ev3, stream));

        // Step 4: Finish (optional output_drop + auxiliary-lifted conjugation + add)
        {
            if constexpr (kOutputDrop != 0) {
                dim3 block(256);
                dim3 grid(kN / 256, 2);
                scaledown_trlwe_kernel<<<grid, block, 0, stream>>>(
                    d_out_slots, cur_factors, kTreeLogQ, kOutputDrop, 0,
                    kOutputLogQ);
            } else {
                CuSafeCall(cudaMemcpyAsync(d_out_slots, cur_factors,
                                           2 * kN * sizeof(UInt256),
                                           cudaMemcpyDeviceToDevice, stream));
            }

            {
                dim3 block(256);
                dim3 grid(kN / 256, 2);
                lift_trlwe_kernel<<<grid, block, 0, stream>>>(
                    d_buf_b, d_out_slots, kOutputLogQ, kAuxScale);
            }
            run_gadget_switch_batch(d_buf_c, d_buf_b, 2 * kN, d_buf_b, 2 * kN,
                                    1, conj_key, 0, /*mode=0*/ 0, 2u * kN - 1u,
                                    d_ntt_a, d_ntt_b, rns, stream);
            {
                dim3 block(256);
                dim3 grid(kN / 256, 2);
                scaledown_trlwe_kernel<<<grid, block, 0, stream>>>(
                    d_buf_b, d_buf_c, kOutputKeyLogQ, kAuxScale, 0,
                    kOutputLogQ);
            }
            {
                dim3 block(256);
                dim3 grid(kN / 256, 2);
                add_trlwe_inplace_kernel<<<grid, block, 0, stream>>>(
                    d_out_slots, d_buf_b, 1, kOutputLogQ);
            }
        }

        if (timings) {
            CuSafeCall(cudaEventRecord(ev4, stream));
            CuSafeCall(cudaEventSynchronize(ev4));
            float ms01 = 0, ms12 = 0, ms23 = 0, ms34 = 0;
            CuSafeCall(cudaEventElapsedTime(&ms01, ev0, ev1));
            CuSafeCall(cudaEventElapsedTime(&ms12, ev1, ev2));
            CuSafeCall(cudaEventElapsedTime(&ms23, ev2, ev3));
            CuSafeCall(cudaEventElapsedTime(&ms34, ev3, ev4));
            timings->linear_seconds += ms01 * 1e-3;
            timings->accmul_seconds += ms12 * 1e-3;
            timings->tree_seconds += ms23 * 1e-3;
            timings->finish_seconds += ms34 * 1e-3;
            cudaEventDestroy(ev0);
            cudaEventDestroy(ev1);
            cudaEventDestroy(ev2);
            cudaEventDestroy(ev3);
            cudaEventDestroy(ev4);
        }
    }
};

template <class P>
void pack_trlwe_to_u256(UInt256* dst, const TFHEpp::TRLWE<P>& src) {
    for (int c = 0; c < 2; ++c)
        for (int i = 0; i < kN; ++i)
            for (int l = 0; l < 4; ++l) dst[c * kN + i].w[l] = src[c][i].limb[l];
}

template <class P>
void unpack_u256_to_trlwe(TFHEpp::TRLWE<P>& dst, const UInt256* src) {
    for (int c = 0; c < 2; ++c)
        for (int i = 0; i < kN; ++i)
            for (int l = 0; l < 4; ++l) dst[c][i].limb[l] = src[c * kN + i].w[l];
}

}  // namespace

// ===========================================================================
// CKKSTuttiGpuLL13 implementation
// ===========================================================================
struct CKKSTuttiGpuLL13::Impl {
    int gpu_num = 0;
    const PerGpuRnsState* rns = nullptr;
    GpuTuttiCore<Schedule> core;
    GpuS2CLinear opening_s2c;

    DevBuf<UInt256> d_in;
    DevBuf<UInt256> d_out;
    DevBuf<UInt256> d_coeffs;
    DevBuf<UInt256> d_buf_a;   // 128 TRLWEs (for combined direct+conj S2C babies)
    DevBuf<UInt256> d_buf_b;   // 64 TRLWEs (for S2C giants / tree ping-pong)
    DevBuf<UInt256> d_buf_c;   // 64 TRLWEs (for tensor m01+m2)
    DevBuf<uint32_t> d_ntt_a;
    DevBuf<uint32_t> d_ntt_b;
    DevBuf<double2> d_roots;
    DevBuf<double2> d_block0_slots;
    PinnedBuf<UInt256> h_stage;

    std::size_t totalBytes() const {
        return core.bytes() + opening_s2c.bytes() + d_in.bytes() +
               d_out.bytes() + d_coeffs.bytes() + d_buf_a.bytes() +
               d_buf_b.bytes() + d_buf_c.bytes() + d_ntt_a.bytes() +
               d_ntt_b.bytes() + d_roots.bytes() + d_block0_slots.bytes();
    }
};

CKKSTuttiGpuLL13::CKKSTuttiGpuLL13(const TFHEpp::CKKSTuttiKey<Schedule>& key,
                                   int gpuNum)
    : impl_(std::make_unique<Impl>()) {
    impl_->gpu_num = gpuNum;
    CuSafeCall(cudaSetDevice(gpuNum));
    impl_->rns = &get_gpu_rns(gpuNum);

    impl_->core.upload(key, *impl_->rns);
    impl_->opening_s2c.upload(key.s2c_plan, key.s2c_input_galois,
                              key.s2c_output_galois,
                              static_cast<int>(Schedule::auxiliary_log_scale),
                              *impl_->rns);

    impl_->d_in.alloc(2 * kN);
    impl_->d_out.alloc(2 * kN);
    impl_->d_coeffs.alloc(2 * kN);
    impl_->d_buf_a.alloc(128 * 2 * kN);
    impl_->d_buf_b.alloc(64 * 2 * kN);
    impl_->d_buf_c.alloc(64 * 2 * kN);
    const std::size_t ntt_a_polys = std::max<std::size_t>(
        static_cast<std::size_t>(impl_->core.K_ind) * Schedule::indicator_count,
        static_cast<std::size_t>(8) * 32 * 16);
    impl_->d_ntt_a.alloc(ntt_a_polys * kN);
    const std::size_t ntt_b_polys = std::max<std::size_t>(
        static_cast<std::size_t>(impl_->core.K_ind) * (Schedule::blocks - 1) * 2,
        static_cast<std::size_t>(5) * 32 * 3 * 3);
    impl_->d_ntt_b.alloc(ntt_b_polys * kN);
    impl_->d_roots.alloc(kN);
    impl_->d_block0_slots.alloc(kHalfN);
    impl_->h_stage.alloc(2 * kN);
}

CKKSTuttiGpuLL13::~CKKSTuttiGpuLL13() = default;
CKKSTuttiGpuLL13::CKKSTuttiGpuLL13(CKKSTuttiGpuLL13&&) noexcept = default;
CKKSTuttiGpuLL13& CKKSTuttiGpuLL13::operator=(CKKSTuttiGpuLL13&&) noexcept =
    default;

std::size_t CKKSTuttiGpuLL13::deviceBytes() const {
    return impl_->totalBytes();
}
int CKKSTuttiGpuLL13::gpuNum() const { return impl_->gpu_num; }

void CKKSTuttiGpuLL13::bootstrapCoefficients(
    typename Schedule::Output& out, const typename Schedule::Coefficients& in,
    CKKSTuttiGpuTimings* timings, cudaStream_t stream) const {
    CuSafeCall(cudaSetDevice(impl_->gpu_num));
    pack_trlwe_to_u256<Param>(impl_->h_stage.ptr, in.ct);
    CuSafeCall(cudaMemcpyAsync(impl_->d_coeffs.ptr, impl_->h_stage.ptr,
                               2 * kN * sizeof(UInt256),
                               cudaMemcpyHostToDevice, stream));

    impl_->core.runBootstrapCoefficients(
        impl_->d_out.ptr, impl_->d_coeffs.ptr, impl_->d_buf_a.ptr,
        impl_->d_buf_b.ptr, impl_->d_buf_c.ptr, impl_->d_ntt_a.ptr,
        impl_->d_ntt_b.ptr, impl_->d_roots.ptr, impl_->d_block0_slots.ptr,
        *impl_->rns, timings, stream);

    CuSafeCall(cudaMemcpyAsync(impl_->h_stage.ptr, impl_->d_out.ptr,
                               2 * kN * sizeof(UInt256),
                               cudaMemcpyDeviceToHost, stream));
    CuSafeCall(cudaStreamSynchronize(stream));
    unpack_u256_to_trlwe<Param>(out.ct, impl_->h_stage.ptr);
}

void CKKSTuttiGpuLL13::bootstrap(typename Schedule::Output& out,
                                 const typename Schedule::Input& in,
                                 CKKSTuttiGpuTimings* timings,
                                 cudaStream_t stream) const {
    CuSafeCall(cudaSetDevice(impl_->gpu_num));
    pack_trlwe_to_u256<Param>(impl_->h_stage.ptr, in.ct);
    CuSafeCall(cudaMemcpyAsync(impl_->d_in.ptr, impl_->h_stage.ptr,
                               2 * kN * sizeof(UInt256),
                               cudaMemcpyHostToDevice, stream));

    cudaEvent_t ev_s2c0 = nullptr, ev_s2c1 = nullptr;
    if (timings) {
        CuSafeCall(cudaEventCreate(&ev_s2c0));
        CuSafeCall(cudaEventCreate(&ev_s2c1));
        CuSafeCall(cudaEventRecord(ev_s2c0, stream));
    }

    constexpr int in_q = static_cast<int>(Schedule::input_log_q);
    constexpr int aux = static_cast<int>(Schedule::auxiliary_log_scale);
    constexpr int eval_coeff_q =
        static_cast<int>(Schedule::evaluation_coefficient_log_q);
    constexpr int base_q = static_cast<int>(Schedule::coefficient_log_q);
    {
        dim3 block(256);
        dim3 grid(kN / 256, 2);
        lift_trlwe_kernel<<<grid, block, 0, stream>>>(
            impl_->d_out.ptr, impl_->d_in.ptr, in_q, aux);
    }
    impl_->opening_s2c.apply(impl_->d_in.ptr, impl_->d_out.ptr,
                             impl_->d_buf_a.ptr, impl_->d_buf_b.ptr,
                             impl_->d_ntt_a.ptr, impl_->d_ntt_b.ptr,
                             *impl_->rns, stream);
    {
        dim3 block(256);
        dim3 grid(kN / 256, 2);
        scaledown_trlwe_kernel<<<grid, block, 0, stream>>>(
            impl_->d_coeffs.ptr, impl_->d_in.ptr, eval_coeff_q, aux, 0, base_q);
    }

    if (timings) {
        CuSafeCall(cudaEventRecord(ev_s2c1, stream));
        CuSafeCall(cudaEventSynchronize(ev_s2c1));
        float ms = 0.0f;
        CuSafeCall(cudaEventElapsedTime(&ms, ev_s2c0, ev_s2c1));
        timings->linear_seconds += ms * 1e-3;
        cudaEventDestroy(ev_s2c0);
        cudaEventDestroy(ev_s2c1);
    }

    impl_->core.runBootstrapCoefficients(
        impl_->d_out.ptr, impl_->d_coeffs.ptr, impl_->d_buf_a.ptr,
        impl_->d_buf_b.ptr, impl_->d_buf_c.ptr, impl_->d_ntt_a.ptr,
        impl_->d_ntt_b.ptr, impl_->d_roots.ptr, impl_->d_block0_slots.ptr,
        *impl_->rns, timings, stream);

    CuSafeCall(cudaMemcpyAsync(impl_->h_stage.ptr, impl_->d_out.ptr,
                               2 * kN * sizeof(UInt256),
                               cudaMemcpyDeviceToHost, stream));
    CuSafeCall(cudaStreamSynchronize(stream));
    unpack_u256_to_trlwe<Param>(out.ct, impl_->h_stage.ptr);
}

// ===========================================================================
// CKKSTuttiBooleanGpuLL13 implementation
// ===========================================================================
struct CKKSTuttiBooleanGpuLL13::Impl {
    static constexpr int kPackRows = static_cast<int>(L::n * 4);  // 4096
    static constexpr int kPackSplits = 32;
    static constexpr int kSubringRows = 16;

    int gpu_num = 0;
    const PerGpuRnsState* rns = nullptr;

    DevBuf<uint32_t> pack_ntt_mont;
    GpuTuttiCore<Schedule> core;
    GpuS2CLinear closing_s2c;
    GpuGadgetKey subring_key;

    DevBuf<uint32_t> d_in_tlwe;
    DevBuf<uint32_t> d_out_tlwe;
    DevBuf<uint32_t> d_split_trlwe;
    DevBuf<UInt256> d_coeffs;
    DevBuf<UInt256> d_slots;
    DevBuf<UInt256> d_extracted;
    DevBuf<UInt256> d_buf_a;
    DevBuf<UInt256> d_buf_b;
    DevBuf<UInt256> d_buf_c;
    DevBuf<uint32_t> d_ntt_a;
    DevBuf<uint32_t> d_ntt_b;
    DevBuf<double2> d_roots;
    DevBuf<double2> d_block0_slots;

    PinnedBuf<uint32_t> h_tlwe_in;
    PinnedBuf<uint32_t> h_tlwe_out;
    PinnedBuf<UInt256> h_ext_stage;

    std::size_t totalBytes() const {
        return pack_ntt_mont.bytes() + core.bytes() + closing_s2c.bytes() +
               subring_key.bytes() + d_in_tlwe.bytes() + d_out_tlwe.bytes() +
               d_split_trlwe.bytes() + d_coeffs.bytes() + d_slots.bytes() +
               d_extracted.bytes() + d_buf_a.bytes() + d_buf_b.bytes() +
               d_buf_c.bytes() + d_ntt_a.bytes() + d_ntt_b.bytes() +
               d_roots.bytes() + d_block0_slots.bytes();
    }

    void runPipelineToSplit(const uint32_t* d_tlwe_in, std::size_t in_stride,
                            int count, CKKSTuttiBooleanGpuTimings* timings,
                            cudaStream_t stream) const {
        cudaEvent_t ev0 = nullptr, ev1 = nullptr, ev2 = nullptr, ev3 = nullptr,
                    ev4 = nullptr;
        if (timings) {
            CuSafeCall(cudaEventCreate(&ev0));
            CuSafeCall(cudaEventCreate(&ev1));
            CuSafeCall(cudaEventCreate(&ev2));
            CuSafeCall(cudaEventCreate(&ev3));
            CuSafeCall(cudaEventCreate(&ev4));
            CuSafeCall(cudaEventRecord(ev0, stream));
        }

        // Stage 1: Fused TLWE unpack + forward NTT (skips Stage 0!) -> MAC -> INTT -> CRT
        {
            dim3 grid(kPackRows, 3);
            ntt8192_fwd_unpack_tlwe_kernel<<<grid, 512, 0, stream>>>(
                d_ntt_a.ptr, d_tlwe_in, in_stride, count, kPackRows,
                rns->tables.d_fwd_w2, rns->d_primes);
        }
        {
            dim3 block(256);
            dim3 grid((kN / 4) / 256, kPackSplits, 3);
            packing_mac_splitk_kernel<<<grid, block, 0, stream>>>(
                d_ntt_b.ptr, d_ntt_a.ptr, pack_ntt_mont.ptr, kPackRows,
                kPackSplits, rns->d_primes);
        }
        {
            dim3 block(256);
            dim3 grid(kN / 256, 3);
            packing_reduce_splitk_kernel<<<grid, block, 0, stream>>>(
                d_ntt_a.ptr, d_ntt_b.ptr, kPackSplits, rns->d_primes);
        }
        launch_ntt_inv(d_ntt_a.ptr, d_ntt_a.ptr, 2, 3, *rns, stream);
        {
            dim3 block(256);
            dim3 grid(kN / 256, 2);
            packing_crt_finish_kernel<<<grid, block, 0, stream>>>(
                d_coeffs.ptr, d_ntt_a.ptr, d_tlwe_in, in_stride, count,
                static_cast<int>(L::n), static_cast<int>(Config::base_log_q),
                rns->tables.d_crt, rns->d_primes);
        }
        if (timings) CuSafeCall(cudaEventRecord(ev1, stream));

        // Stage 2: TUTTI Boolean bootstrap (coefficients -> slots at Q=46)
        core.runBootstrapCoefficients(
            d_slots.ptr, d_coeffs.ptr, d_buf_a.ptr, d_buf_b.ptr, d_buf_c.ptr,
            d_ntt_a.ptr, d_ntt_b.ptr, d_roots.ptr, d_block0_slots.ptr, *rns,
            timings ? &timings->bootstrap : nullptr, stream);
        if (timings) CuSafeCall(cudaEventRecord(ev2, stream));

        // Stage 3: Closing S2C linear transform
        constexpr int out_q = static_cast<int>(Schedule::output_log_q);
        constexpr int aux = static_cast<int>(Config::auxiliary_log_scale);
        constexpr int eval_coeff_q =
            static_cast<int>(
                TFHEpp::CKKSTuttiBooleanRefreshKey<Config, L>::Linear::
                    evaluation_coefficient_log_q);
        constexpr int post_shl =
            28 - static_cast<int>(Config::output_log_delta);
        {
            dim3 block(256);
            dim3 grid(kN / 256, 2);
            lift_trlwe_kernel<<<grid, block, 0, stream>>>(
                d_coeffs.ptr, d_slots.ptr, out_q, aux);
        }
        closing_s2c.apply(d_slots.ptr, d_coeffs.ptr, d_buf_a.ptr, d_buf_b.ptr,
                          d_ntt_a.ptr, d_ntt_b.ptr, *rns, stream);
        {
            dim3 block(256);
            dim3 grid(kN / 256, 2);
            scaledown_trlwe_kernel<<<grid, block, 0, stream>>>(
                d_extracted.ptr, d_slots.ptr, eval_coeff_q, aux, post_shl, 32);
        }
        if (timings) CuSafeCall(cudaEventRecord(ev3, stream));

        // Stage 4a: Fused subring switch -> 8 lvl1 TRLWEs
        {
            dim3 grid(kSubringRows, 2);
            ntt8192_fwd_decompose_kernel<<<grid, 512, 0, stream>>>(
                d_ntt_a.ptr, d_extracted.ptr, 2 * kN, 1, 32, 2, kSubringRows,
                1u, rns->tables.d_fwd_w2, rns->d_primes);
        }
        {
            dim3 block(256);
            dim3 grid((kN / 4) / 256, 1, 2);
            gadget_mac_batch_kernel<<<grid, block, 0, stream>>>(
                d_ntt_b.ptr, d_ntt_a.ptr, subring_key.ntt_mont.ptr, 1,
                kSubringRows, rns->d_primes);
        }
        launch_ntt_inv(d_ntt_b.ptr, d_ntt_b.ptr, 2, 2, *rns, stream);
        {
            dim3 block(256);
            dim3 grid(kN / 256);
            subring_crt_split_kernel<<<grid, block, 0, stream>>>(
                d_split_trlwe.ptr, d_ntt_b.ptr, d_extracted.ptr,
                rns->tables.d_crt, rns->d_primes);
        }

        if (timings) {
            CuSafeCall(cudaEventRecord(ev4, stream));
            CuSafeCall(cudaEventSynchronize(ev4));
            float ms01 = 0, ms12 = 0, ms23 = 0, ms34 = 0;
            CuSafeCall(cudaEventElapsedTime(&ms01, ev0, ev1));
            CuSafeCall(cudaEventElapsedTime(&ms12, ev1, ev2));
            CuSafeCall(cudaEventElapsedTime(&ms23, ev2, ev3));
            CuSafeCall(cudaEventElapsedTime(&ms34, ev3, ev4));
            timings->packing_seconds += ms01 * 1e-3;
            timings->bootstrap_seconds += ms12 * 1e-3;
            timings->decoding_seconds += ms23 * 1e-3;
            timings->switching_seconds += ms34 * 1e-3;
            cudaEventDestroy(ev0);
            cudaEventDestroy(ev1);
            cudaEventDestroy(ev2);
            cudaEventDestroy(ev3);
            cudaEventDestroy(ev4);
        }
    }
};

CKKSTuttiBooleanGpuLL13::CKKSTuttiBooleanGpuLL13(
    const TFHEpp::CKKSTuttiBooleanRefreshKey<Config, L>& key, int gpuNum)
    : impl_(std::make_unique<Impl>()) {
    impl_->gpu_num = gpuNum;
    CuSafeCall(cudaSetDevice(gpuNum));
    impl_->rns = &get_gpu_rns(gpuNum);

    // 1. Upload TLWE packing key (fast Barrett host reduction!)
    {
        using PK = TFHEpp::TLWECoefficientPackingKey48<Param, L>;
        constexpr int rows = static_cast<int>(PK::rows);
        const std::size_t polys_per_prime = static_cast<std::size_t>(rows) * 2;
        const std::size_t elems_per_prime = polys_per_prime * kN;
        std::vector<uint32_t> h_pack(3 * elems_per_prime);
        const auto& pc0 = impl_->rns->tables.primes[0];
        const auto& pc1 = impl_->rns->tables.primes[1];
        const auto& pc2 = impl_->rns->tables.primes[2];
#pragma omp parallel for schedule(static)
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < 2; ++c) {
                const std::size_t row_off =
                    (static_cast<std::size_t>(r) * 2 + c) * kN;
                const uint64_t* src = &key.packing.data[PK::index(r, c, 0)];
                uint32_t* d0 = h_pack.data() + 0 * elems_per_prime + row_off;
                uint32_t* d1 = h_pack.data() + 1 * elems_per_prime + row_off;
                uint32_t* d2 = h_pack.data() + 2 * elems_per_prime + row_off;
                for (int i = 0; i < kN; ++i) {
                    uint64_t v = src[i];
                    d0[i] = reduce_u64_mod_p_host(v, pc0);
                    d1[i] = reduce_u64_mod_p_host(v, pc1);
                    d2[i] = reduce_u64_mod_p_host(v, pc2);
                }
            }
        }
        impl_->pack_ntt_mont.alloc(h_pack.size());
        CuSafeCall(cudaMemcpy(impl_->pack_ntt_mont.ptr, h_pack.data(),
                              h_pack.size() * sizeof(uint32_t),
                              cudaMemcpyHostToDevice));
        launch_ntt_fwd(impl_->pack_ntt_mont.ptr, impl_->pack_ntt_mont.ptr,
                       static_cast<int>(polys_per_prime), 3, *impl_->rns,
                       nullptr);
        launch_to_montgomery(impl_->pack_ntt_mont.ptr, elems_per_prime, 3,
                             *impl_->rns, nullptr);
        CuSafeCall(cudaStreamSynchronize(nullptr));
    }

    impl_->core.upload(key.bootstrap, *impl_->rns);
    impl_->closing_s2c.upload(key.s2c_plan, key.s2c_input_galois,
                              key.s2c_output_galois,
                              static_cast<int>(Config::auxiliary_log_scale),
                              *impl_->rns);
    upload_gadget_key(
        impl_->subring_key, 16, 32, 2, 2,
        [&](int r, int c, int i) {
            return typename Param::T{
                static_cast<uint64_t>(key.to_tfhe.ciphertexts[r][c][i])};
        },
        *impl_->rns);

    // Pre-allocate device & pinned host staging workspace.
    impl_->d_in_tlwe.alloc(batch * (L::n + 1));
    impl_->d_out_tlwe.alloc(batch * (L::n + 1));
    impl_->d_split_trlwe.alloc(8 * 2 * L::n);
    impl_->d_coeffs.alloc(2 * kN);
    impl_->d_slots.alloc(2 * kN);
    impl_->d_extracted.alloc(2 * kN);
    impl_->d_buf_a.alloc(128 * 2 * kN);
    impl_->d_buf_b.alloc(64 * 2 * kN);
    impl_->d_buf_c.alloc(64 * 2 * kN);

    const std::size_t ntt_a_polys = std::max<std::size_t>(
        static_cast<std::size_t>(impl_->core.K_ind) * Schedule::indicator_count,
        static_cast<std::size_t>(3) * Impl::kPackRows);
    impl_->d_ntt_a.alloc(ntt_a_polys * kN);
    const std::size_t ntt_b_polys = std::max<std::size_t>(
        static_cast<std::size_t>(impl_->core.K_ind) * (Schedule::blocks - 1) * 2,
        static_cast<std::size_t>(5) * 32 * 3 * 3);
    impl_->d_ntt_b.alloc(ntt_b_polys * kN);
    impl_->d_roots.alloc(kN);
    impl_->d_block0_slots.alloc(kHalfN);

    impl_->h_tlwe_in.alloc(batch * (L::n + 1));
    impl_->h_tlwe_out.alloc(batch * (L::n + 1));
    impl_->h_ext_stage.alloc(2 * kN);
}

CKKSTuttiBooleanGpuLL13::~CKKSTuttiBooleanGpuLL13() = default;
CKKSTuttiBooleanGpuLL13::CKKSTuttiBooleanGpuLL13(
    CKKSTuttiBooleanGpuLL13&&) noexcept = default;
CKKSTuttiBooleanGpuLL13& CKKSTuttiBooleanGpuLL13::operator=(
    CKKSTuttiBooleanGpuLL13&&) noexcept = default;

std::size_t CKKSTuttiBooleanGpuLL13::deviceBytes() const {
    return impl_->totalBytes();
}
int CKKSTuttiBooleanGpuLL13::gpuNum() const { return impl_->gpu_num; }

void CKKSTuttiBooleanGpuLL13::refreshDevice(
    L::T* d_out_tlwe, std::size_t out_stride, const L::T* d_in_tlwe,
    std::size_t in_stride, std::size_t count,
    CKKSTuttiBooleanGpuTimings* timings, cudaStream_t stream) const {
    if (count == 0 || count > batch)
        throw std::invalid_argument("invalid TUTTI Boolean GPU batch size");
    if (in_stride < L::n + 1 || out_stride < L::n + 1)
        throw std::invalid_argument("invalid TLWE stride");
    CuSafeCall(cudaSetDevice(impl_->gpu_num));

    cudaEvent_t ev_sw0 = nullptr, ev_sw1 = nullptr;
    if (timings) {
        CuSafeCall(cudaEventCreate(&ev_sw0));
        CuSafeCall(cudaEventCreate(&ev_sw1));
    }

    impl_->runPipelineToSplit(d_in_tlwe, in_stride, static_cast<int>(count),
                              timings, stream);

    if (timings) CuSafeCall(cudaEventRecord(ev_sw0, stream));
    subring_sample_extract_tlwe_kernel<<<static_cast<unsigned>(count), 256, 0,
                                         stream>>>(
        d_out_tlwe, out_stride, impl_->d_split_trlwe.ptr,
        static_cast<int>(count));
    if (timings) {
        CuSafeCall(cudaEventRecord(ev_sw1, stream));
        CuSafeCall(cudaEventSynchronize(ev_sw1));
        float ms = 0.0f;
        CuSafeCall(cudaEventElapsedTime(&ms, ev_sw0, ev_sw1));
        timings->switching_seconds += ms * 1e-3;
        cudaEventDestroy(ev_sw0);
        cudaEventDestroy(ev_sw1);
    }
}

void CKKSTuttiBooleanGpuLL13::refreshDeviceToTRLWE(
    L::T* d_out_trlwe, const L::T* d_in_tlwe, std::size_t in_stride,
    std::size_t count, CKKSTuttiBooleanGpuTimings* timings,
    cudaStream_t stream) const {
    if (count == 0 || count > batch)
        throw std::invalid_argument("invalid TUTTI Boolean GPU batch size");
    if (in_stride < L::n + 1)
        throw std::invalid_argument("invalid TLWE stride");
    CuSafeCall(cudaSetDevice(impl_->gpu_num));

    cudaEvent_t ev_sw0 = nullptr, ev_sw1 = nullptr;
    if (timings) {
        CuSafeCall(cudaEventCreate(&ev_sw0));
        CuSafeCall(cudaEventCreate(&ev_sw1));
    }

    impl_->runPipelineToSplit(d_in_tlwe, in_stride, static_cast<int>(count),
                              timings, stream);

    if (timings) CuSafeCall(cudaEventRecord(ev_sw0, stream));
    subring_extract_to_trlwe_kernel<<<static_cast<unsigned>(count), 256, 0,
                                      stream>>>(
        d_out_trlwe, impl_->d_split_trlwe.ptr, static_cast<int>(count));
    if (timings) {
        CuSafeCall(cudaEventRecord(ev_sw1, stream));
        CuSafeCall(cudaEventSynchronize(ev_sw1));
        float ms = 0.0f;
        CuSafeCall(cudaEventElapsedTime(&ms, ev_sw0, ev_sw1));
        timings->switching_seconds += ms * 1e-3;
        cudaEventDestroy(ev_sw0);
        cudaEventDestroy(ev_sw1);
    }
}

void CKKSTuttiBooleanGpuLL13::refresh(
    std::vector<TFHEpp::TLWE<L>>& out, const std::vector<TFHEpp::TLWE<L>>& in,
    CKKSTuttiBooleanGpuTimings* timings,
    TFHEpp::CKKSCiphertext<Param, 32, 29>* pre_switch,
    cudaStream_t stream) const {
    if (in.empty() || in.size() > batch)
        throw std::invalid_argument("invalid TUTTI Boolean batch size");
    static_assert(sizeof(TFHEpp::TLWE<L>) == (L::n + 1) * sizeof(L::T));

    CuSafeCall(cudaSetDevice(impl_->gpu_num));
    const std::size_t count = in.size();
    const std::size_t tlwe_bytes = count * (L::n + 1) * sizeof(L::T);

    std::memcpy(impl_->h_tlwe_in.ptr, in.data(), tlwe_bytes);
    CuSafeCall(cudaMemcpyAsync(impl_->d_in_tlwe.ptr, impl_->h_tlwe_in.ptr,
                               tlwe_bytes, cudaMemcpyHostToDevice, stream));

    refreshDevice(impl_->d_out_tlwe.ptr, L::n + 1, impl_->d_in_tlwe.ptr,
                  L::n + 1, count, timings, stream);

    CuSafeCall(cudaMemcpyAsync(impl_->h_tlwe_out.ptr, impl_->d_out_tlwe.ptr,
                               tlwe_bytes, cudaMemcpyDeviceToHost, stream));
    if (pre_switch) {
        CuSafeCall(cudaMemcpyAsync(impl_->h_ext_stage.ptr,
                                   impl_->d_extracted.ptr,
                                   2 * kN * sizeof(UInt256),
                                   cudaMemcpyDeviceToHost, stream));
    }
    CuSafeCall(cudaStreamSynchronize(stream));
    out.resize(count);
    std::memcpy(out.data(), impl_->h_tlwe_out.ptr, tlwe_bytes);
    if (pre_switch) {
        unpack_u256_to_trlwe<Param>(pre_switch->ct, impl_->h_ext_stage.ptr);
    }
}

// ===========================================================================
// Low-level self-test
// ===========================================================================
bool CKKSTuttiGpuSelfTest(int gpuNum) {
    CuSafeCall(cudaSetDevice(gpuNum));
    const auto& rns = get_gpu_rns(gpuNum);

    // 1. Verify length-8192 NTT roundtrip + exact negacyclic convolution
    {
        std::vector<uint32_t> h_a(kMaxPrimes * kN), h_b(kMaxPrimes * kN);
        std::vector<uint32_t> h_a_orig(kMaxPrimes * kN);
        uint64_t rng = 0x123456789abcdef0ull;
        auto next_u32 = [&]() {
            rng ^= rng >> 12;
            rng ^= rng << 25;
            rng ^= rng >> 27;
            return static_cast<uint32_t>((rng * 0x2545F4914F6CDD1Dull) >> 32);
        };
        for (int p = 0; p < kMaxPrimes; ++p) {
            uint32_t mod = kPrimeSpecs[p].p;
            for (int i = 0; i < kN; ++i) {
                h_a[p * kN + i] = next_u32() % mod;
                h_b[p * kN + i] = next_u32() % mod;
            }
        }
        h_a_orig = h_a;

        DevBuf<uint32_t> d_a, d_b;
        d_a.alloc(h_a.size());
        d_b.alloc(h_b.size());
        CuSafeCall(cudaMemcpy(d_a.ptr, h_a.data(), h_a.size() * sizeof(uint32_t),
                              cudaMemcpyHostToDevice));
        CuSafeCall(cudaMemcpy(d_b.ptr, h_b.data(), h_b.size() * sizeof(uint32_t),
                              cudaMemcpyHostToDevice));

        launch_ntt_fwd(d_a.ptr, d_a.ptr, 1, kMaxPrimes, rns, nullptr);
        launch_ntt_inv(d_a.ptr, d_a.ptr, 1, kMaxPrimes, rns, nullptr);
        std::vector<uint32_t> h_rt(h_a.size());
        CuSafeCall(cudaMemcpy(h_rt.data(), d_a.ptr,
                              h_rt.size() * sizeof(uint32_t),
                              cudaMemcpyDeviceToHost));
        for (int p = 0; p < kMaxPrimes; ++p) {
            for (int i = 0; i < kN; ++i) {
                if (h_rt[p * kN + i] != h_a_orig[p * kN + i]) {
                    std::cerr << "NTT roundtrip mismatch prime " << p << " idx "
                              << i << "\n";
                    return false;
                }
            }
        }

        launch_ntt_fwd(d_a.ptr, d_a.ptr, 1, kMaxPrimes, rns, nullptr);
        launch_ntt_fwd(d_b.ptr, d_b.ptr, 1, kMaxPrimes, rns, nullptr);
        std::vector<uint32_t> h_fa(h_a.size()), h_fb(h_b.size());
        CuSafeCall(cudaMemcpy(h_fa.data(), d_a.ptr,
                              h_fa.size() * sizeof(uint32_t),
                              cudaMemcpyDeviceToHost));
        CuSafeCall(cudaMemcpy(h_fb.data(), d_b.ptr,
                              h_fb.size() * sizeof(uint32_t),
                              cudaMemcpyDeviceToHost));
        for (int p = 0; p < kMaxPrimes; ++p) {
            uint32_t mod = kPrimeSpecs[p].p;
            for (int i = 0; i < kN; ++i)
                h_fa[p * kN + i] = static_cast<uint32_t>(
                    (uint64_t(h_fa[p * kN + i]) * h_fb[p * kN + i]) % mod);
        }
        CuSafeCall(cudaMemcpy(d_a.ptr, h_fa.data(),
                              h_fa.size() * sizeof(uint32_t),
                              cudaMemcpyHostToDevice));
        launch_ntt_inv(d_a.ptr, d_a.ptr, 1, kMaxPrimes, rns, nullptr);
        CuSafeCall(cudaMemcpy(h_rt.data(), d_a.ptr,
                              h_rt.size() * sizeof(uint32_t),
                              cudaMemcpyDeviceToHost));

        for (int p = 0; p < 4; ++p) {
            TFHEpp::modular_ntt32::NegacyclicNTTPlan plan(
                kN, TFHEpp::modular_rns32::primes[p]);
            std::vector<uint32_t> ca(kN), cb(kN);
            for (int i = 0; i < kN; ++i) {
                ca[i] = plan.arithmetic().encode(h_a_orig[p * kN + i]);
                cb[i] = plan.arithmetic().encode(h_b[p * kN + i]);
            }
            plan.forward(ca);
            plan.forward(cb);
            for (int i = 0; i < kN; ++i)
                ca[i] = plan.arithmetic().canonical(
                    plan.arithmetic().multiplyLazy(ca[i], cb[i]));
            plan.inverse(ca);
            for (int i = 0; i < kN; ++i) {
                uint32_t expected = plan.arithmetic().decode(ca[i]);
                if (h_rt[p * kN + i] != expected) {
                    std::cerr << "NTT negacyclic conv mismatch prime " << p
                              << " idx " << i << "\n";
                    return false;
                }
            }
        }
    }

    // 2. Verify 4096-pt FP64 complex IFFT against TFHEpp::ckksSlotEncode
    {
        using P = TFHEpp::CKKSTuttiParam<13, 4>;
        auto slots = std::make_unique<TFHEpp::CKKSSlotVector<P>>();
        std::vector<double2> h_slots(kHalfN);
        const double scale = std::ldexp(1.0, 22);
        for (int i = 0; i < kHalfN; ++i) {
            double ang = 0.001234 * i + 0.5;
            (*slots)[i] = std::complex<double>(std::cos(ang), std::sin(ang));
            h_slots[i] =
                make_double2(std::cos(ang) * scale, std::sin(ang) * scale);
        }
        auto cpu_poly = std::make_unique<TFHEpp::Polynomial<P>>();
        TFHEpp::ckksSlotEncode<P, 180, 22>(*cpu_poly, *slots);

        DevBuf<double2> d_slots;
        DevBuf<UInt256> d_factor0;
        d_slots.alloc(kHalfN);
        d_factor0.alloc(2 * kN);
        CuSafeCall(cudaMemcpy(d_slots.ptr, h_slots.data(),
                              kHalfN * sizeof(double2),
                              cudaMemcpyHostToDevice));
        encode_block0_kernel<<<1, 512, kHalfN * sizeof(double2)>>>(
            d_factor0.ptr, d_slots.ptr, rns.tables.d_m_to_slot_br,
            rns.tables.d_ifft_twiddles, rns.tables.d_untwist, 180);
        std::vector<UInt256> h_factor0(2 * kN);
        CuSafeCall(cudaMemcpy(h_factor0.data(), d_factor0.ptr,
                              2 * kN * sizeof(UInt256),
                              cudaMemcpyDeviceToHost));
        int max_diff = 0;
        for (int i = 0; i < kN; ++i) {
            UInt256 cpu_v{};
            for (int l = 0; l < 4; ++l) cpu_v.w[l] = (*cpu_poly)[i].limb[l];
            UInt256 diff = u256_center_level(
                u256_sub(h_factor0[kN + i], cpu_v), 180);
            int64_t ds = static_cast<int64_t>(diff.w[0]);
            int ad = static_cast<int>(ds < 0 ? -ds : ds);
            if (ad > max_diff) max_diff = ad;
        }
        if (max_diff > 1) {
            std::cerr << "Slot IFFT mismatch: max integer diff = " << max_diff
                      << "\n";
            return false;
        }
    }

    return true;
}

}  // namespace cufhe
#endif
