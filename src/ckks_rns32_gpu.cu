#include "include/ckks_rns32_gpu.cuh"

#if defined(TFHEPP_HAS_EXTENDED_MULTILIMB_PARAMS) && !defined(CUFHE_USE_HIP)

#include "include/ckks_rns32_ntt_gpu.cuh"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstring>
#include <iostream>
#include <map>
#include <mutex>
#include <numeric>
#include <random>
#include <stdexcept>
#include <tuple>
#include <vector>

namespace cufhe {
namespace {

using namespace ckks_rns32;

constexpr double kPi = 3.141592653589793238462643383279502884;
constexpr double kTwoPi = 6.283185307179586476925286766559005768;

// ---------------------------------------------------------------------------
// RAII Device & Pinned Host Buffers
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
    void upload(const std::vector<T>& h) {
        alloc(h.size());
        if (!h.empty()) {
            CuSafeCall(cudaMemcpy(ptr, h.data(), h.size() * sizeof(T),
                                  cudaMemcpyHostToDevice));
        }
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

// ---------------------------------------------------------------------------
// Host 32-bit Prime Utilities (all primes < 2^30 and == 1 mod 2^16)
// ---------------------------------------------------------------------------
bool is_prime_u64(uint64_t n) {
    if (n < 2) return false;
    static constexpr uint64_t small[] = {2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37};
    for (uint64_t p : small) {
        if (n == p) return true;
        if (n % p == 0) return false;
    }
    uint64_t d = n - 1;
    int s = 0;
    while ((d & 1) == 0) {
        d >>= 1;
        ++s;
    }
    for (uint64_t a : small) {
        if (a >= n) continue;
        uint64_t x = mod_pow_u64(a, d, n);
        if (x == 1 || x == n - 1) continue;
        bool composite = true;
        for (int r = 1; r < s; ++r) {
            x = static_cast<uint64_t>((static_cast<__uint128_t>(x) * x) % n);
            if (x == n - 1) {
                composite = false;
                break;
            }
        }
        if (composite) return false;
    }
    return true;
}

uint32_t find_primitive_root(uint32_t p) {
    uint32_t phi = p - 1;
    std::vector<uint32_t> factors;
    uint32_t n = phi;
    for (uint32_t f = 2; static_cast<uint64_t>(f) * f <= n; ++f) {
        if (n % f == 0) {
            factors.push_back(f);
            while (n % f == 0) n /= f;
        }
    }
    if (n > 1) factors.push_back(n);
    for (uint32_t g = 2; g < p; ++g) {
        bool ok = true;
        for (uint32_t f : factors) {
            if (mod_pow_u64(g, phi / f, p) == 1) {
                ok = false;
                break;
            }
        }
        if (ok) return g;
    }
    throw std::runtime_error("failed to find primitive root");
}

std::vector<uint32_t> find_ntt_primes_around(double target_val, int count,
                                             std::vector<uint32_t>& used,
                                             uint32_t step = 65536u) {
    uint64_t center = (static_cast<uint64_t>(target_val) / step) * step;
    std::vector<uint32_t> res;
    for (uint64_t d = 0; d < 20000 && static_cast<int>(res.size()) < count; ++d) {
        for (int sgn : {0, -1, 1}) {
            if (d == 0 && sgn != 0) continue;
            if (d > 0 && sgn == 0) continue;
            if (sgn < 0 && center < d * step) continue;
            uint64_t cand = (sgn < 0) ? (center - d * step + 1)
                                      : (center + d * step + 1);
            if (cand <= 2 || cand >= (1ull << 30)) continue;
            uint32_t c32 = static_cast<uint32_t>(cand);
            if (std::find(used.begin(), used.end(), c32) != used.end()) continue;
            if (is_prime_u64(cand)) {
                res.push_back(c32);
                used.push_back(c32);
                if (static_cast<int>(res.size()) == count) break;
            }
        }
    }
    if (static_cast<int>(res.size()) < count)
        throw std::runtime_error("not enough 30-bit NTT primes found");
    return res;
}

inline uint32_t make_shoup_q(uint32_t w, uint32_t p) {
    return static_cast<uint32_t>((static_cast<uint64_t>(w) << 32) / p);
}

inline uint32_t signed_i64_mod_p(int64_t v, uint32_t p) {
    int64_t r = v % static_cast<int64_t>(p);
    return static_cast<uint32_t>(r < 0 ? r + static_cast<int64_t>(p) : r);
}

inline uint32_t to_mont_host(uint32_t x, const PrimeConst& pc) {
    return static_cast<uint32_t>((static_cast<uint64_t>(x) * pc.r_mod_p) % pc.p);
}

PrimeConst make_prime_const(uint32_t p) {
    PrimeConst pc{};
    pc.p = p;
    pc.p2 = 2u * p;
    pc.p_inv_neg = 0u - mod_inv_2_32(p);
    pc.r_mod_p = static_cast<uint32_t>((1ull << 32) % p);
    pc.r2_mod_p = static_cast<uint32_t>(
        (static_cast<uint64_t>(pc.r_mod_p) * pc.r_mod_p) % p);
    pc.inv_n = mod_inv_u32(kN, p);
    pc.inv_n_q = make_shoup_q(pc.inv_n, p);
    pc.recip = static_cast<uint64_t>((static_cast<__uint128_t>(1) << 64) / p);
    return pc;
}

// Host negacyclic NTT for key/plaintext preparation (exact match to GPU DIF/DIT!)
struct HostNtt16384 {
    PrimeConst pc;
    std::vector<uint2> fwd_w2;
    std::vector<uint2> inv_w2;

    void init(uint32_t p) {
        pc = make_prime_const(p);
        uint32_t g = find_primitive_root(p);
        uint32_t psi = static_cast<uint32_t>(mod_pow_u64(g, (p - 1) / (2 * kN), p));
        uint32_t psi_inv = mod_inv_u32(psi, p);
        std::vector<uint32_t> pp(kN), ip(kN);
        pp[0] = 1u;
        ip[0] = 1u;
        for (int i = 1; i < kN; ++i) {
            pp[i] = static_cast<uint32_t>((static_cast<uint64_t>(pp[i - 1]) * psi) % p);
            ip[i] = static_cast<uint32_t>((static_cast<uint64_t>(ip[i - 1]) * psi_inv) % p);
        }
        fwd_w2.resize(kN);
        inv_w2.resize(kN);
        for (int i = 0; i < kN; ++i) {
            uint32_t br = bit_reverse_u32(static_cast<uint32_t>(i), kLogN);
            fwd_w2[i] = make_uint2(pp[br], make_shoup_q(pp[br], p));
            inv_w2[i] = make_uint2(ip[br], make_shoup_q(ip[br], p));
        }
    }

    void forward(uint32_t* a) const {
        const uint32_t p = pc.p;
        for (int m = 1, t = kN >> 1; m < kN; m <<= 1, t >>= 1) {
            for (int i = 0; i < m; ++i) {
                uint32_t w = fwd_w2[m + i].x;
                int j0 = 2 * i * t;
                for (int j = j0; j < j0 + t; ++j) {
                    uint32_t u = a[j];
                    uint32_t v = static_cast<uint32_t>(
                        (static_cast<uint64_t>(a[j + t]) * w) % p);
                    uint32_t s = u + v;
                    if (s >= p) s -= p;
                    uint32_t d = (u >= v) ? (u - v) : (u + p - v);
                    a[j] = s;
                    a[j + t] = d;
                }
            }
        }
    }

    void inverse(uint32_t* a) const {
        const uint32_t p = pc.p;
        for (int m = kN >> 1, t = 1; m >= 1; m >>= 1, t <<= 1) {
            for (int i = 0; i < m; ++i) {
                uint32_t w = inv_w2[m + i].x;
                int j0 = 2 * i * t;
                for (int j = j0; j < j0 + t; ++j) {
                    uint32_t u = a[j];
                    uint32_t v = a[j + t];
                    uint32_t s = u + v;
                    if (s >= p) s -= p;
                    uint32_t d = (u >= v) ? (u - v) : (u + p - v);
                    a[j] = s;
                    a[j + t] = static_cast<uint32_t>(
                        (static_cast<uint64_t>(d) * w) % p);
                }
            }
        }
        for (int i = 0; i < kN; ++i) {
            a[i] = static_cast<uint32_t>(
                (static_cast<uint64_t>(a[i]) * pc.inv_n) % p);
        }
    }
};

// Compute bit-reversed NTT permutation for X -> X^k (mod X^N + 1), odd k in [1, 2N)
std::vector<uint16_t> make_ntt_perm(uint32_t k_auto) {
    std::vector<uint16_t> perm(kN);
    const uint32_t mod2N = 2u * kN;
    for (int idx = 0; idx < kN; ++idx) {
        uint32_t br = bit_reverse_u32(static_cast<uint32_t>(idx), kLogN);
        uint32_t e = ((2u * br + 1u) * k_auto) % mod2N;
        uint32_t src_br = (e - 1u) >> 1;
        perm[idx] = static_cast<uint16_t>(bit_reverse_u32(src_br, kLogN));
    }
    return perm;
}

uint32_t rot_to_k(int rot) {
    const uint32_t mod2N = 2u * kN;
    int r = rot % kHalfN;
    if (r < 0) r += kHalfN;
    uint32_t k = 1u;
    for (int i = 0; i < r; ++i) k = (k * 5u) % mod2N;
    return k;
}

uint32_t mod_inv_odd_2N(uint32_t k) {
    const uint32_t mod2N = 2u * kN;
    uint32_t inv = 1u;
    for (int i = 0; i < 15; ++i) inv = (inv * (2u - k * inv)) & (mod2N - 1u);
    return inv;
}

// Apply automorphism X -> X^k (mod X^N + 1) to signed ternary secret in coeff domain
std::vector<int8_t> apply_auto_secret(const std::vector<int8_t>& s, uint32_t k) {
    std::vector<int8_t> out(kN, 0);
    const uint32_t mod2N = 2u * kN;
    for (int i = 0; i < kN; ++i) {
        if (s[i] == 0) continue;
        uint32_t pos = (static_cast<uint32_t>(i) * k) % mod2N;
        if (pos < static_cast<uint32_t>(kN))
            out[pos] = s[i];
        else
            out[pos - kN] = static_cast<int8_t>(-s[i]);
    }
    return out;
}

// Build BConvPlan (supports standalone BConv, ModDown, and Sec 4.5 Fused ModDown+Rescale)
BConvPlan build_bconv_plan(const std::vector<int>& in_pids,
                           const std::vector<int>& out_pids,
                           const std::vector<uint32_t>& all_primes,
                           int drop_pid = -1) {
    BConvPlan plan{};
    plan.in_cnt = static_cast<int>(in_pids.size());
    plan.out_cnt = static_cast<int>(out_pids.size());
    plan.drop_pid = drop_pid;

    for (int j = 0; j < plan.in_cnt; ++j) {
        plan.in_pids[j] = in_pids[j];
        uint32_t pj = all_primes[in_pids[j]];
        plan.inv_p[j] = 1.0 / static_cast<double>(pj);
        uint64_t hat = 1ull;
        for (int k = 0; k < plan.in_cnt; ++k) {
            if (k == j) continue;
            hat = (hat * (all_primes[in_pids[k]] % pj)) % pj;
        }
        plan.hat_inv[j] = mod_inv_u32(static_cast<uint32_t>(hat), pj);
        plan.hat_inv_q[j] = make_shoup_q(plan.hat_inv[j], pj);
    }

    for (int i = 0; i < plan.out_cnt; ++i) {
        plan.out_pids[i] = out_pids[i];
        uint32_t qi = all_primes[out_pids[i]];
        uint64_t M_mod = 1ull;
        for (int k = 0; k < plan.in_cnt; ++k) {
            M_mod = (M_mod * (all_primes[in_pids[k]] % qi)) % qi;
        }
        plan.M_mod[i] = static_cast<uint32_t>(M_mod);
        plan.P_mod_out[i] = plan.M_mod[i];
        if (M_mod != 0ull) {
            uint64_t denom = M_mod;
            if (drop_pid >= 0) {
                denom = (denom * (all_primes[drop_pid] % qi)) % qi;
            }
            plan.M_inv_mod[i] = mod_inv_u32(static_cast<uint32_t>(denom), qi);
            plan.M_inv_mod_q[i] = make_shoup_q(plan.M_inv_mod[i], qi);
        }
        for (int j = 0; j < plan.in_cnt; ++j) {
            uint64_t b = 1ull;
            for (int k = 0; k < plan.in_cnt; ++k) {
                if (k == j) continue;
                b = (b * (all_primes[in_pids[k]] % qi)) % qi;
            }
            plan.basis_mod[j * kMaxPrimes + i] = static_cast<uint32_t>(b);
        }
    }

    if (drop_pid >= 0) {
        uint32_t qd = all_primes[drop_pid];
        uint64_t M_mod = 1ull;
        for (int k = 0; k < plan.in_cnt; ++k)
            M_mod = (M_mod * (all_primes[in_pids[k]] % qd)) % qd;
        plan.drop_M_mod = static_cast<uint32_t>(M_mod);
        plan.drop_P_inv = mod_inv_u32(plan.drop_M_mod, qd);
        plan.drop_P_inv_q = make_shoup_q(plan.drop_P_inv, qd);
        for (int j = 0; j < plan.in_cnt; ++j) {
            uint64_t b = 1ull;
            for (int k = 0; k < plan.in_cnt; ++k) {
                if (k == j) continue;
                b = (b * (all_primes[in_pids[k]] % qd)) % qd;
            }
            plan.drop_basis_mod[j] = static_cast<uint32_t>(b);
        }
    }
    return plan;
}

// ---------------------------------------------------------------------------
// Fast Host Slot Encoding (period `per` | N/2 -> sparse polynomial with stride g = N/(2*per))
// Uses O(per log per) Cooley-Tukey special-FFT inverse!
// ---------------------------------------------------------------------------
void encode_periodic_slots_to_poly(std::vector<int64_t>& poly,
                                   const std::vector<std::complex<double>>& z,
                                   int per, double scale) {
    poly.assign(kN, 0);
    const int log_per = static_cast<int>(std::countr_zero(static_cast<unsigned>(per)));
    const int g = kN / (2 * per);

    // Apply inverse of special FFT: w = (1/per) * U_0^dagger * z
    // Exact inverse of stages s = log_per - 1 down to 0!
    std::vector<std::complex<double>> v(z.begin(), z.begin() + per);
    std::vector<std::complex<double>> nxt(per);
    for (int s = log_per - 1; s >= 0; --s) {
        const int L = 1 << (s + 1);
        const int H = 1 << s;
        const int m4 = 4 * L;
        std::vector<std::complex<double>> tw(H);
        uint64_t p5 = 1;
        for (int r = 0; r < H; ++r) {
            double ang = -kTwoPi * static_cast<double>(p5) / static_cast<double>(m4);
            tw[r] = std::complex<double>(std::cos(ang), std::sin(ang));
            p5 = (p5 * 5ull) % static_cast<uint64_t>(m4);
        }
        for (int blk = 0; blk < per; blk += L) {
            for (int r = 0; r < H; ++r) {
                auto a = v[blk + r];
                auto b = v[blk + r + H];
                nxt[blk + r] = 0.5 * (a + b);
                nxt[blk + r + H] = 0.5 * (a - b) * tw[r];
            }
        }
        v.swap(nxt);
    }

    // Un-bit-reverse into polynomial coefficients at stride g
    for (int r = 0; r < per; ++r) {
        int k = static_cast<int>(bit_reverse_u32(static_cast<uint32_t>(r), log_per));
        poly[k * g] = std::llround(v[r].real() * scale);
        poly[(k + per) * g] = std::llround(v[r].imag() * scale);
    }
}

// ---------------------------------------------------------------------------
// Factored CtS / StC Diagonal Matrix Generator (matches our verified Python math!)
// ---------------------------------------------------------------------------
struct SparseDiagMatrix {
    std::map<int, std::vector<std::complex<double>>> diags;  // d in [0, n) -> len n
    int n = 0;
};

SparseDiagMatrix make_butterfly_stage(int n, int s) {
    SparseDiagMatrix M;
    M.n = n;
    const int L = 1 << (s + 1);
    const int H = 1 << s;
    const int m4 = 4 * L;
    auto add_entry = [&](int d, int idx, std::complex<double> val) {
        d %= n;
        if (d < 0) d += n;
        auto& vec = M.diags[d];
        if (vec.empty()) vec.assign(n, {0.0, 0.0});
        vec[idx] += val;
    };
    uint64_t p5 = 1;
    std::vector<std::complex<double>> tw(H);
    for (int r = 0; r < H; ++r) {
        double ang = kTwoPi * static_cast<double>(p5) / static_cast<double>(m4);
        tw[r] = std::complex<double>(std::cos(ang), std::sin(ang));
        p5 = (p5 * 5ull) % static_cast<uint64_t>(m4);
    }
    for (int blk = 0; blk < n; blk += L) {
        for (int r = 0; r < H; ++r) {
            add_entry(0, blk + r, {1.0, 0.0});
            add_entry(H, blk + r, tw[r]);
            add_entry(-H, blk + r + H, {1.0, 0.0});
            add_entry(0, blk + r + H, -tw[r]);
        }
    }
    return M;
}

SparseDiagMatrix dagger_matrix(const SparseDiagMatrix& A) {
    SparseDiagMatrix R;
    R.n = A.n;
    for (const auto& [d, vals] : A.diags) {
        int dinv = (A.n - d) % A.n;
        std::vector<std::complex<double>> out(A.n);
        for (int i = 0; i < A.n; ++i)
            out[i] = std::conj(vals[(i + dinv) % A.n]);
        R.diags[dinv] = std::move(out);
    }
    return R;
}

// Compose B * A (apply A first, then B)
SparseDiagMatrix compose_matrices(const SparseDiagMatrix& B,
                                  const SparseDiagMatrix& A) {
    SparseDiagMatrix R;
    R.n = A.n;
    const int n = A.n;
    for (const auto& [dB, vB] : B.diags) {
        for (const auto& [dA, vA] : A.diags) {
            int d = (dA + dB) % n;
            auto& dst = R.diags[d];
            if (dst.empty()) dst.assign(n, {0.0, 0.0});
            for (int i = 0; i < n; ++i) {
                dst[i] += vB[i] * vA[(i + dB) % n];
            }
        }
    }
    // Prune zero diagonals
    for (auto it = R.diags.begin(); it != R.diags.end();) {
        double mx = 0.0;
        for (auto c : it->second) mx = std::max(mx, std::abs(c));
        if (mx < 1e-12)
            it = R.diags.erase(it);
        else
            ++it;
    }
    return R;
}

int minimal_period_pow2(const std::vector<std::complex<double>>& v) {
    int n = static_cast<int>(v.size());
    for (int p = 1; p < n; p <<= 1) {
        bool ok = true;
        for (int i = p; i < n; ++i) {
            if (std::abs(v[i] - v[i & (p - 1)]) > 1e-10) {
                ok = false;
                break;
            }
        }
        if (ok) return p;
    }
    return n;
}

// ---------------------------------------------------------------------------
// BSGS Plan for ONE Factored Linear Transform Level (with Sec 5.4 Compression!)
// ---------------------------------------------------------------------------
struct LinearLevelPlan {
    int n_slots = 0;
    int level = 0;       // Input ciphertext level l (output lands at l-1)
    int num_babies = 0;  // Includes baby 0 (unrotated) -> num_babies - 1 rotations
    int num_groups = 0;  // Includes group 0 (rot 0 if present) -> num_groups - 1 giant rots
    int total_terms = 0;
    int rep_len = 0;     // 2 * max_period (Sec 5.4!)
    int g_shift = 0;     // log2(kN / rep_len)

    std::vector<int> baby_rots;   // length num_babies (baby_rots[0] == 0)
    std::vector<int> giant_rots;  // length num_groups (giant_rots[0] == 0 if any)
    bool group0_is_zero = true;

    DevBuf<uint32_t> pt_comp;     // [level+1][total_terms * rep_len] Montgomery!
    DevBuf<int> d_group_offsets;  // [num_groups + 1]
    DevBuf<int> d_term_baby;      // [total_terms]

    // Pre-populated pointer tables for CUDA Graph compatibility (Sec 5.3 Upload Hoisting!)
    DevBuf<const uint32_t*> d_baby_key_ptrs;    // [num_babies - 1]
    DevBuf<const uint16_t*> d_baby_perm_ptrs;   // [num_babies - 1]
    DevBuf<const uint32_t*> d_giant_key_ptrs;   // [num_groups - 1] (or num_groups)
    DevBuf<const uint16_t*> d_giant_perm_ptrs;  // [num_groups - 1]

    std::size_t bytes() const {
        return pt_comp.bytes() + d_group_offsets.bytes() + d_term_baby.bytes() +
               d_baby_key_ptrs.bytes() + d_baby_perm_ptrs.bytes() +
               d_giant_key_ptrs.bytes() + d_giant_perm_ptrs.bytes();
    }
};

// ---------------------------------------------------------------------------
// Chebyshev & Power-Basis Paterson-Stockmeyer Planner (Section 3, Algorithm 2!)
// ---------------------------------------------------------------------------
struct PolyVec {
    std::vector<std::complex<double>> c;
    int deg() const {
        int d = static_cast<int>(c.size()) - 1;
        while (d > 0 && std::abs(c[d]) < 1e-14) --d;
        return d;
    }
    void trim() { c.resize(static_cast<std::size_t>(deg() + 1)); }
};

// Polynomial long division in Power or Chebyshev basis:
// Divides f by B_m (x^m or T_m(x)) -> f = q * B_m + r with deg(r) < m!
void poly_div_basis(PolyVec& q, PolyVec& r, const PolyVec& f, int m,
                    bool is_cheb) {
    int df = f.deg();
    if (df < m) {
        q.c = {{0.0, 0.0}};
        r = f;
        r.trim();
        return;
    }
    if (!is_cheb) {
        // Power basis: trivial split!
        r.c.assign(f.c.begin(), f.c.begin() + m);
        q.c.assign(f.c.begin() + m, f.c.begin() + df + 1);
        q.trim();
        r.trim();
        return;
    }
    // Chebyshev basis: T_m * T_j = 0.5 * (T_{m+j} + T_{|m-j|})
    // So for j > 0: 2 * c_{m+j} * T_m * T_j cancels c_{m+j} * T_{m+j} and adds c_{m+j} * T_{|m-j|}!
    // For j = 0: c_m * T_m * T_0 cancels c_m * T_m!
    std::vector<std::complex<double>> rem = f.c;
    q.c.assign(static_cast<std::size_t>(df - m + 1), {0.0, 0.0});
    for (int i = df; i >= m; --i) {
        auto coeff = rem[i];
        int j = i - m;
        if (j == 0) {
            q.c[0] += coeff;
            rem[m] -= coeff;
        } else {
            q.c[j] += 2.0 * coeff;
            rem[i] -= coeff;
            rem[std::abs(m - j)] -= coeff;
        }
    }
    r.c.assign(rem.begin(), rem.begin() + m);
    q.trim();
    r.trim();
}

// Compute Chebyshev coefficients of f(alpha * t) on [-1, 1]
std::vector<std::complex<double>> cheb_fit_complex(
    int deg, double alpha, bool only_real_cos) {
    const int M = 2048;
    std::vector<std::complex<double>> y(M);
    for (int j = 0; j < M; ++j) {
        double theta = kPi * (static_cast<double>(j) + 0.5) / static_cast<double>(M);
        double x = alpha * std::cos(theta);
        if (only_real_cos)
            y[j] = {std::cos(x), 0.0};
        else
            y[j] = {std::cos(x), std::sin(x)};
    }
    std::vector<std::complex<double>> c(deg + 1, {0.0, 0.0});
    for (int k = 0; k <= deg; ++k) {
        std::complex<double> acc = {0.0, 0.0};
        for (int j = 0; j < M; ++j) {
            double theta = kPi * (static_cast<double>(j) + 0.5) / static_cast<double>(M);
            acc += y[j] * std::cos(static_cast<double>(k) * theta);
        }
        acc *= 2.0 / static_cast<double>(M);
        if (k == 0) acc *= 0.5;
        if (only_real_cos && (k & 1)) acc = {0.0, 0.0};
        c[k] = acc;
    }
    return c;
}

// First-order AKP trigonometric Hermite LUT polynomial T_f(z) of degree p-1
// Re(T_f(omega_p^k)) = values[k], Re(T_f'(omega_p^k)) = 0!
std::vector<std::complex<double>> build_akp_hermite_lut(
    const std::vector<double>& values) {
    const int p = static_cast<int>(values.size());
    std::vector<std::complex<double>> c(p, {0.0, 0.0});
    double mean = 0.0;
    for (double v : values) mean += v;
    c[0] = {mean / static_cast<double>(p), 0.0};
    for (int k = 1; k < p; ++k) {
        std::complex<double> dft = {0.0, 0.0};
        for (int l = 0; l < p; ++l) {
            double ang = -kTwoPi * static_cast<double>(k * l) / static_cast<double>(p);
            dft += values[l] * std::complex<double>(std::cos(ang), std::sin(ang));
        }
        double scale = 2.0 * static_cast<double>(p - k) /
                       static_cast<double>(p * p);
        c[k] = scale * dft;
    }
    return c;
}

// ---------------------------------------------------------------------------
// Core Native 32-bit RNS GPU Engine (shared by DiscreteGpu & BooleanGpu)
// ---------------------------------------------------------------------------
struct Rns32Context {
    int gpu_num = 0;
    int L = 0;          // Max level (Q_L has L+1 primes: pids 0..L)
    int num_P = 0;      // Special primes count (pids L+1 .. L+num_P)
    int num_A = 0;      // OverModRaise A = p_0 .. p_{num_A-1} (num_A = 2)
    int total_primes = 0;  // L + 1 + num_P (+ optional extra aux primes)
    int beta = 5;       // Hybrid KS digits

    std::vector<uint32_t> primes;  // [0..L]: Q_L, [L+1..L+num_P]: P, [L+num_P+1..]: aux
    std::vector<HostNtt16384> ntts;
    std::vector<double> level_scales;  // Nominal scaling factor at each level

    // Digit decomposition ranges [d_start[d], d_end[d]) covering 0..L
    std::vector<int> d_start;
    std::vector<int> d_end;

    // Device tables
    DevBuf<PrimeConst> d_primes;
    DevBuf<uint2> d_fwd_w2;
    DevBuf<uint2> d_inv_w2;
    DevBuf<uint32_t> d_ntt_i_mont;      // [L+1][kN] NTT(X^{N/2}) in Mont
    DevBuf<uint32_t> d_ntt_neg_i_mont;  // [L+1][kN] NTT(-X^{N/2}) in Mont

    // Per-level precomputed plans (for zero host uploads during CUDA graph!)
    // For every level l in [1..L]:
    //   - q_pids[l] = [0..l]
    //   - ext_pids[l] = [0..l, L+1..L+num_P]
    //   - moddown_plans[l]: P -> Q_l (divides by P)
    //   - fused_moddown_rs_plans[l]: P + drop q_l -> Q_{l-1} (Sec 4.5!)
    //   - rescale_plans[l]: drop q_l -> Q_{l-1} (standalone rescale)
    //   - modup_plans[l]: [num_active_digits(l)] BConvPlans into ext_pids[l]
    std::vector<DevBuf<int>> d_q_pids;
    std::vector<DevBuf<int>> d_ext_pids;
    std::vector<DevBuf<int>> d_p_pids;          // [num_P]
    std::vector<DevBuf<int>> d_p_and_drop_pids; // [l]: [L+1..L+num_P, l] (size num_P+1)
    std::vector<DevBuf<BConvPlan>> d_moddown_plan;
    std::vector<DevBuf<BConvPlan>> d_fused_mdrs_plan;
    std::vector<DevBuf<BConvPlan>> d_rescale_plan;
    std::vector<DevBuf<BConvPlan>> d_modup_plans;
    std::vector<DevBuf<int>> d_modup_starts;
    std::vector<DevBuf<int>> d_modup_ends;
    std::vector<int> active_digits;             // active digits at level l
    std::vector<DevBuf<uint32_t>> d_P_mod_q;    // [l]: P mod q_i for i=0..l
    std::vector<DevBuf<uint32_t>> d_P_mod_q_q;  // Shoup

    // OverModRaise plans (Sec 4.1):
    //   Q_L * A has L+1+num_A primes: [0..L, L+1..L+num_A]
    //   P' has num_P - num_A primes: [L+1+num_A..L+num_P] (1 prime p_2!)
    DevBuf<int> d_qla_pids;        // [L+1+num_A]
    DevBuf<int> d_pprime_pids;     // [num_P - num_A]
    DevBuf<int> d_A_pids;          // [num_A]
    DevBuf<BConvPlan> d_pprime_md_plan;  // P' -> Q_L * A
    DevBuf<BConvPlan> d_A_md_plan;       // A -> Q_L

    // Cached automorphism permutation tables (k_auto -> DevBuf<uint16_t>)
    std::map<uint32_t, DevBuf<uint16_t>> d_perms;

    std::size_t bytes() const {
        std::size_t tot = d_primes.bytes() + d_fwd_w2.bytes() + d_inv_w2.bytes() +
                          d_ntt_i_mont.bytes() + d_ntt_neg_i_mont.bytes() +
                          d_qla_pids.bytes() + d_pprime_pids.bytes() +
                          d_A_pids.bytes() + d_pprime_md_plan.bytes() +
                          d_A_md_plan.bytes();
        for (const auto& b : d_q_pids) tot += b.bytes();
        for (const auto& b : d_ext_pids) tot += b.bytes();
        for (const auto& b : d_p_pids) tot += b.bytes();
        for (const auto& b : d_p_and_drop_pids) tot += b.bytes();
        for (const auto& b : d_moddown_plan) tot += b.bytes();
        for (const auto& b : d_fused_mdrs_plan) tot += b.bytes();
        for (const auto& b : d_rescale_plan) tot += b.bytes();
        for (const auto& b : d_modup_plans) tot += b.bytes();
        for (const auto& b : d_modup_starts) tot += b.bytes();
        for (const auto& b : d_modup_ends) tot += b.bytes();
        for (const auto& b : d_P_mod_q) tot += b.bytes();
        for (const auto& b : d_P_mod_q_q) tot += b.bytes();
        for (const auto& [_, b] : d_perms) tot += b.bytes();
        return tot;
    }

    const uint16_t* get_perm_ptr(uint32_t k_auto) {
        auto it = d_perms.find(k_auto);
        if (it != d_perms.end()) return it->second.ptr;
        auto hp = make_ntt_perm(k_auto);
        DevBuf<uint16_t> db;
        db.upload(hp);
        const uint16_t* ptr = db.ptr;
        d_perms.emplace(k_auto, std::move(db));
        return ptr;
    }

    void init(const std::vector<uint32_t>& q_primes,
              const std::vector<uint32_t>& p_primes,
              const std::vector<uint32_t>& aux_primes, int num_digits_beta,
              int gpu) {
        gpu_num = gpu;
        CuSafeCall(cudaSetDevice(gpu_num));

        // Configure 64 KiB dynamic shared memory on A100 for length-16384 single-CTA NTT!
        const int smem_bytes = kN * static_cast<int>(sizeof(uint32_t));
        CuSafeCall(cudaFuncSetAttribute(
            ntt16384_fwd_indexed_kernel,
            cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes));
        CuSafeCall(cudaFuncSetAttribute(
            ntt16384_inv_indexed_kernel,
            cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes));
        CuSafeCall(cudaFuncSetAttribute(
            rns16384_fwd_unpack_tlwe16_kernel,
            cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes));
        CuSafeCall(cudaFuncSetAttribute(
            rns16384_subring_decompose_fwd_kernel,
            cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes));

        L = static_cast<int>(q_primes.size()) - 1;
        num_P = static_cast<int>(p_primes.size());
        num_A = std::min(2, num_P - 1);  // A = p_0 * p_1, P' = p_2
        if (num_A < 1) throw std::invalid_argument("need at least 2 special primes for OverModRaise");

        primes.clear();
        for (uint32_t q : q_primes) primes.push_back(q);
        for (uint32_t p : p_primes) primes.push_back(p);
        for (uint32_t a : aux_primes) primes.push_back(a);
        total_primes = static_cast<int>(primes.size());
        if (total_primes > kMaxPrimes)
            throw std::invalid_argument("total primes exceeds kMaxPrimes");

        // Partition 0..L into <= beta balanced digits
        int num_q = L + 1;
        beta = std::min(num_digits_beta, num_q);
        d_start.clear();
        d_end.clear();
        int base_sz = num_q / beta;
        int rem = num_q % beta;
        int cur = 0;
        for (int d = 0; d < beta; ++d) {
            int sz = base_sz + (d < rem ? 1 : 0);
            d_start.push_back(cur);
            d_end.push_back(cur + sz);
            cur += sz;
        }

        // Build Host NTTs and upload device prime & twiddle tables
        ntts.resize(total_primes);
        std::vector<PrimeConst> h_pc(total_primes);
        std::vector<uint2> h_fwd(static_cast<std::size_t>(total_primes) * kN);
        std::vector<uint2> h_inv(static_cast<std::size_t>(total_primes) * kN);
        for (int i = 0; i < total_primes; ++i) {
            ntts[i].init(primes[i]);
            h_pc[i] = ntts[i].pc;
            std::memcpy(h_fwd.data() + static_cast<std::size_t>(i) * kN,
                        ntts[i].fwd_w2.data(), kN * sizeof(uint2));
            std::memcpy(h_inv.data() + static_cast<std::size_t>(i) * kN,
                        ntts[i].inv_w2.data(), kN * sizeof(uint2));
        }
        d_primes.upload(h_pc);
        d_fwd_w2.upload(h_fwd);
        d_inv_w2.upload(h_inv);

        // Precompute NTT(X^{N/2}) and NTT(-X^{N/2}) in Montgomery across Q_L
        std::vector<uint32_t> h_i(static_cast<std::size_t>(L + 1) * kN, 0u);
        std::vector<uint32_t> h_ni(static_cast<std::size_t>(L + 1) * kN, 0u);
        for (int l = 0; l <= L; ++l) {
            std::vector<uint32_t> tmp(kN, 0u);
            tmp[kHalfN] = 1u;
            ntts[l].forward(tmp.data());
            const auto& pc = ntts[l].pc;
            for (int j = 0; j < kN; ++j) {
                uint32_t v = tmp[j];
                uint32_t nv = (v == 0u) ? 0u : (pc.p - v);
                h_i[static_cast<std::size_t>(l) * kN + j] = to_mont_host(v, pc);
                h_ni[static_cast<std::size_t>(l) * kN + j] = to_mont_host(nv, pc);
            }
        }
        d_ntt_i_mont.upload(h_i);
        d_ntt_neg_i_mont.upload(h_ni);

        // Precompute per-level index lists and BConvPlans
        std::vector<int> p_ids(num_P);
        for (int j = 0; j < num_P; ++j) p_ids[j] = L + 1 + j;
        d_p_pids.resize(1);
        d_p_pids[0].upload(p_ids);

        d_q_pids.resize(L + 1);
        d_ext_pids.resize(L + 1);
        d_p_and_drop_pids.resize(L + 1);
        d_moddown_plan.resize(L + 1);
        d_fused_mdrs_plan.resize(L + 1);
        d_rescale_plan.resize(L + 1);
        d_modup_plans.resize(L + 1);
        d_modup_starts.resize(L + 1);
        d_modup_ends.resize(L + 1);
        active_digits.assign(L + 1, 0);
        d_P_mod_q.resize(L + 1);
        d_P_mod_q_q.resize(L + 1);

        for (int l = 0; l <= L; ++l) {
            std::vector<int> q_ids(l + 1);
            std::iota(q_ids.begin(), q_ids.end(), 0);
            d_q_pids[l].upload(q_ids);

            std::vector<int> ext_ids = q_ids;
            ext_ids.insert(ext_ids.end(), p_ids.begin(), p_ids.end());
            d_ext_pids[l].upload(ext_ids);

            std::vector<uint32_t> pmq(l + 1), pmqq(l + 1);
            for (int i = 0; i <= l; ++i) {
                uint64_t prod = 1ull;
                for (int pid : p_ids) prod = (prod * (primes[pid] % primes[i])) % primes[i];
                pmq[i] = static_cast<uint32_t>(prod);
                pmqq[i] = make_shoup_q(pmq[i], primes[i]);
            }
            d_P_mod_q[l].upload(pmq);
            d_P_mod_q_q[l].upload(pmqq);

            // ModDown P -> Q_l
            auto md = build_bconv_plan(p_ids, q_ids, primes);
            d_moddown_plan[l].upload({md});

            // ModUp plans for active digits at level l
            std::vector<BConvPlan> up_plans;
            std::vector<int> up_s, up_e;
            for (int d = 0; d < beta; ++d) {
                if (d_start[d] > l) break;
                int s = d_start[d];
                int e = std::min(d_end[d], l + 1);
                std::vector<int> d_in;
                for (int j = s; j < e; ++j) d_in.push_back(j);
                up_plans.push_back(build_bconv_plan(d_in, ext_ids, primes));
                up_s.push_back(s);
                up_e.push_back(e);
            }
            active_digits[l] = static_cast<int>(up_plans.size());
            d_modup_plans[l].upload(up_plans);
            d_modup_starts[l].upload(up_s);
            d_modup_ends[l].upload(up_e);

            if (l >= 1) {
                std::vector<int> q_prev(l);
                std::iota(q_prev.begin(), q_prev.end(), 0);
                // Fused ModDown + Rescale (Sec 4.5): P + drop q_l -> Q_{l-1}
                auto fmd = build_bconv_plan(p_ids, q_prev, primes, l);
                d_fused_mdrs_plan[l].upload({fmd});
                std::vector<int> p_drop = p_ids;
                p_drop.push_back(l);
                d_p_and_drop_pids[l].upload(p_drop);

                // Standalone Rescale (drop q_l -> Q_{l-1})
                auto rs = build_bconv_plan({l}, q_prev, primes);
                d_rescale_plan[l].upload({rs});
            }
        }

        // OverModRaise plans (Sec 4.1)
        std::vector<int> qla_ids, pprime_ids, A_ids, qL_ids;
        for (int i = 0; i <= L; ++i) {
            qla_ids.push_back(i);
            qL_ids.push_back(i);
        }
        for (int j = 0; j < num_A; ++j) {
            qla_ids.push_back(L + 1 + j);
            A_ids.push_back(L + 1 + j);
        }
        for (int j = num_A; j < num_P; ++j) pprime_ids.push_back(L + 1 + j);
        d_qla_pids.upload(qla_ids);
        d_pprime_pids.upload(pprime_ids);
        d_A_pids.upload(A_ids);
        d_pprime_md_plan.upload({build_bconv_plan(pprime_ids, qla_ids, primes)});
        d_A_md_plan.upload({build_bconv_plan(A_ids, qL_ids, primes)});
    }

    // Launchers
    void launch_ntt_fwd(uint32_t* out, const uint32_t* in,
                        const int* d_pids, int num_limbs, int batch,
                        int in_stride, int out_stride,
                        cudaStream_t stream) const {
        if (batch <= 0 || num_limbs <= 0) return;
        dim3 grid(batch, num_limbs);
        ntt16384_fwd_indexed_kernel<<<grid, 1024, kN * sizeof(uint32_t), stream>>>(
            out, in, d_fwd_w2.ptr, d_primes.ptr, d_pids, batch, in_stride,
            out_stride);
    }

    void launch_ntt_inv(uint32_t* out, const uint32_t* in,
                        const int* d_pids, int num_limbs, int batch,
                        int in_stride, int out_stride,
                        cudaStream_t stream) const {
        if (batch <= 0 || num_limbs <= 0) return;
        dim3 grid(batch, num_limbs);
        ntt16384_inv_indexed_kernel<<<grid, 1024, kN * sizeof(uint32_t), stream>>>(
            out, in, d_inv_w2.ptr, d_primes.ptr, d_pids, batch, in_stride,
            out_stride);
    }

    // ModUp `batch` NTT-domain polynomials (at level l) into `d_digits` [num_ext][batch*num_d][kN]
    // Requires scratch `d_coeff` [l+1][batch][kN]
    void run_modup(uint32_t* d_digits, const uint32_t* d_in_ntt,
                   uint32_t* d_coeff, int level, int batch, int in_stride,
                   cudaStream_t stream) const {
        const int num_q = level + 1;
        const int num_ext = num_q + num_P;
        const int nd = active_digits[level];
        // 1. INTT all Q_l limbs -> d_coeff
        launch_ntt_inv(d_coeff, d_in_ntt, d_q_pids[level].ptr, num_q, batch,
                       in_stride, batch, stream);
        // 2. Single-kernel exact centered ModUp for all digits
        {
            dim3 block(256);
            dim3 grid(kN / 256, batch * nd);
            rns_modup_all_digits_kernel<<<grid, block, 0, stream>>>(
                d_digits, d_coeff, d_modup_plans[level].ptr,
                d_modup_starts[level].ptr, d_modup_ends[level].ptr,
                d_ext_pids[level].ptr, batch, nd, num_ext, batch, d_primes.ptr);
        }
        // 3. FwdNTT all digits across all ext limbs
        launch_ntt_fwd(d_digits, d_digits, d_ext_pids[level].ptr, num_ext,
                       batch * nd, batch * nd, batch * nd, stream);
    }

    // Standalone Rescale of `batch` ciphertexts (batch*2 polys) from level l -> l-1
    // in_ct: [l+1][batch*2][kN] -> out_ct: [l][batch*2][kN]
    // Scratch: d_drop [batch*2][kN], d_Y [l][batch*2][kN]
    void run_rescale(uint32_t* d_out, const uint32_t* d_in, uint32_t* d_drop,
                     uint32_t* d_Y, int level, int batch_ct,
                     cudaStream_t stream) const {
        const int n_poly = batch_ct * 2;
        const uint32_t* in_drop_ntt =
            d_in + static_cast<std::size_t>(level) * n_poly * kN;
        // 1. INTT dropped prime q_l
        launch_ntt_inv(d_drop, in_drop_ntt, d_q_pids[level].ptr + level, 1,
                       n_poly, n_poly, n_poly, stream);
        // 2. Lift centered d to primes 0..l-1
        {
            dim3 block(256);
            dim3 grid(kN / 256, n_poly);
            rns_rescale_lift_kernel<<<grid, block, 0, stream>>>(
                d_Y, d_drop, level, d_q_pids[level - 1].ptr, level, d_primes.ptr,
                n_poly, n_poly);
        }
        // 3. FwdNTT lifted primes
        launch_ntt_fwd(d_Y, d_Y, d_q_pids[level - 1].ptr, level, n_poly, n_poly,
                       n_poly, stream);
        // 4. Subtract & scale by q_l^{-1}
        {
            dim3 block(256);
            dim3 grid(kN / 256, n_poly, level);
            rns_sub_scale_kernel<<<grid, block, 0, stream>>>(
                d_out, d_in, d_Y, nullptr, d_rescale_plan[level].ptr,
                d_primes.ptr, n_poly, n_poly, n_poly, 0, n_poly);
        }
    }

    // Sec 4.5 BIT-EXACT Fused ModDown (by P) + Rescale (by q_l)!
    // Input `d_ext`: [l+1+num_P][batch_ct*2][kN] in NTT domain
    // Output `d_out`: [l][batch_ct*2][kN] in NTT domain (level l-1)
    // Scratch: d_in_pdrop [num_P+1][batch_ct*2][kN], d_Y [l][batch_ct*2][kN]
    void run_fused_moddown_rescale(uint32_t* d_out, const uint32_t* d_ext,
                                   uint32_t* d_in_pdrop, uint32_t* d_Y,
                                   int level, int batch_ct,
                                   cudaStream_t stream) const {
        const int n_poly = batch_ct * 2;
        // Pack P-limbs (l+1..l+num_P) + dropped q_l (limb l) -> 1 batched INTT!
        // Notice: limb l is RIGHT BEFORE limbs l+1..l+num_P in d_ext!
        // So limbs [l .. l+num_P] are ALREADY CONTIGUOUS in d_ext!!
        // Wait: limb l is at index 0 of that contiguous slice, and P is at indices 1..num_P!
        // Let's INTT `d_ext + l * n_poly * kN` for `num_P + 1` limbs in ONE launch!
        // Wait: d_ext_pids[level] has [0..l, L+1..L+num_P], so `d_ext_pids[level] + level`
        // IS ALREADY `[l, L+1..L+num_P]`!! ZERO COPY NEEDED!!
        const uint32_t* pdrop_src =
            d_ext + static_cast<std::size_t>(level) * n_poly * kN;
        launch_ntt_inv(d_in_pdrop, pdrop_src, d_ext_pids[level].ptr + level,
                       num_P + 1, n_poly, n_poly, n_poly, stream);
        // d_in_pdrop[0] is dropped q_l, d_in_pdrop[1..num_P] are P!
        const uint32_t* d_drop_coeff = d_in_pdrop;
        const uint32_t* d_P_coeff =
            d_in_pdrop + static_cast<std::size_t>(n_poly) * kN;
        {
            dim3 block(256);
            dim3 grid(kN / 256, n_poly);
            rns_fused_moddown_rescale_bconv_kernel<<<grid, block, 0, stream>>>(
                d_Y, d_P_coeff, d_drop_coeff, d_fused_mdrs_plan[level].ptr,
                d_primes.ptr, n_poly, n_poly, n_poly);
        }
        // Single batched FwdNTT on l remaining limbs!
        launch_ntt_fwd(d_Y, d_Y, d_q_pids[level - 1].ptr, level, n_poly, n_poly,
                       n_poly, stream);
        // Subtract & scale by (P * q_l)^{-1}
        {
            dim3 block(256);
            dim3 grid(kN / 256, n_poly, level);
            rns_sub_scale_kernel<<<grid, block, 0, stream>>>(
                d_out, d_ext, d_Y, nullptr, d_fused_mdrs_plan[level].ptr,
                d_primes.ptr, n_poly, n_poly, n_poly, 0, n_poly);
        }
    }

    // Standalone ModDown (by P) without rescaling: Q_l*P -> Q_l (optionally adds base)
    void run_moddown(uint32_t* d_out, const uint32_t* d_ext,
                     const uint32_t* d_add_base, uint32_t* d_P_coeff,
                     uint32_t* d_Y, int level, int batch_ct,
                     cudaStream_t stream) const {
        const int n_poly = batch_ct * 2;
        const int num_q = level + 1;
        const uint32_t* P_src =
            d_ext + static_cast<std::size_t>(num_q) * n_poly * kN;
        launch_ntt_inv(d_P_coeff, P_src, d_p_pids[0].ptr, num_P, n_poly, n_poly,
                       n_poly, stream);
        {
            dim3 block(256);
            dim3 grid(kN / 256, n_poly);
            rns_bconv_kernel<<<grid, block, 0, stream>>>(
                d_Y, d_P_coeff, d_moddown_plan[level].ptr, d_primes.ptr, n_poly,
                n_poly, n_poly);
        }
        launch_ntt_fwd(d_Y, d_Y, d_q_pids[level].ptr, num_q, n_poly, n_poly,
                       n_poly, stream);
        {
            dim3 block(256);
            dim3 grid(kN / 256, n_poly, num_q);
            rns_sub_scale_kernel<<<grid, block, 0, stream>>>(
                d_out, d_ext, d_Y, d_add_base, d_moddown_plan[level].ptr,
                d_primes.ptr, n_poly, n_poly, n_poly, n_poly, n_poly);
        }
    }
};

// ---------------------------------------------------------------------------
// Host Key Generation Helpers (Uniform Ternary HT + Sparse Weight-32 s')
// ---------------------------------------------------------------------------
std::vector<int8_t> sample_uniform_ternary(std::mt19937_64& rng) {
    std::uniform_int_distribution<int> dist(-1, 1);
    std::vector<int8_t> s(kN);
    for (int i = 0; i < kN; ++i) s[i] = static_cast<int8_t>(dist(rng));
    return s;
}

std::vector<int8_t> sample_sparse_ternary(std::mt19937_64& rng, int h) {
    // Exact balanced fixed-weight ternary (h/2 of +1, h - h/2 of -1 via Fisher-Yates),
    // matching Parameter-Selection's ND.SparseTernary(h//2, h - h//2, n=N).
    std::vector<int8_t> s(kN, 0);
    std::vector<int> idx(kN);
    std::iota(idx.begin(), idx.end(), 0);
    for (int i = 0; i < h; ++i) {
        std::uniform_int_distribution<int> d(i, kN - 1);
        std::swap(idx[i], idx[d(rng)]);
    }
    const int pos_cnt = h / 2;
    for (int i = 0; i < pos_cnt; ++i) s[idx[i]] = 1;
    for (int i = pos_cnt; i < h; ++i) s[idx[i]] = -1;
    return s;
}

std::vector<int32_t> sample_gaussian(std::mt19937_64& rng, double sigma = 3.2) {
    std::normal_distribution<double> nd(0.0, sigma);
    std::vector<int32_t> e(kN);
    for (int i = 0; i < kN; ++i) e[i] = static_cast<int32_t>(std::llround(nd(rng)));
    return e;
}

// Convert signed polynomial to NTT domain across primes[0..num_primes-1]
std::vector<std::vector<uint32_t>> secret_to_ntt(
    const std::vector<int8_t>& s, const Rns32Context& ctx, int count_primes) {
    std::vector<std::vector<uint32_t>> res(count_primes, std::vector<uint32_t>(kN));
    for (int p = 0; p < count_primes; ++p) {
        uint32_t mod = ctx.primes[p];
        for (int i = 0; i < kN; ++i) {
            res[p][i] = (s[i] >= 0) ? static_cast<uint32_t>(s[i])
                                    : (mod - static_cast<uint32_t>(-s[i]));
        }
        ctx.ntts[p].forward(res[p].data());
    }
    return res;
}

// Generate standard hybrid KS key switching s_src -> s_dst (stored in Montgomery NTT!)
// Layout: [ext_pid (0..L+num_P)][beta][2][kN]
DevBuf<uint32_t> generate_hybrid_ksk(
    const std::vector<std::vector<uint32_t>>& s_src_ntt,
    const std::vector<std::vector<uint32_t>>& s_dst_ntt,
    const Rns32Context& ctx, std::mt19937_64& rng) {
    const int num_ext = ctx.L + 1 + ctx.num_P;
    const int beta = ctx.beta;
    std::vector<uint32_t> h_key(
        static_cast<std::size_t>(num_ext) * beta * 2 * kN, 0u);

    // Pre-generate seeds per digit so we can parallelize across digits cleanly
    std::vector<uint64_t> d_seeds(beta);
    for (int d = 0; d < beta; ++d) d_seeds[d] = rng();

#pragma omp parallel for schedule(static)
    for (int d = 0; d < beta; ++d) {
        std::mt19937_64 lrng(d_seeds[d]);
        auto err = sample_gaussian(lrng, 3.2);
        std::vector<uint32_t> e_ntt(kN), a_ntt(kN);
        for (int p = 0; p < num_ext; ++p) {
            const auto& pc = ctx.ntts[p].pc;
            const uint32_t mod = pc.p;
            // Random uniform a_ntt directly in NTT domain (bijection!)
            std::uniform_int_distribution<uint32_t> udist(0u, mod - 1u);
            for (int i = 0; i < kN; ++i) a_ntt[i] = udist(lrng);
            // Error e in NTT domain
            for (int i = 0; i < kN; ++i) e_ntt[i] = signed_i64_mod_p(err[i], mod);
            ctx.ntts[p].forward(e_ntt.data());

            // P mod q_p if p is in digit d, else 0!
            uint32_t P_weight = 0u;
            if (p >= ctx.d_start[d] && p < ctx.d_end[d]) {
                uint64_t pw = 1ull;
                for (int j = 0; j < ctx.num_P; ++j)
                    pw = (pw * (ctx.primes[ctx.L + 1 + j] % mod)) % mod;
                P_weight = static_cast<uint32_t>(pw);
            }

            uint32_t* dst0 = h_key.data() +
                             (static_cast<std::size_t>(p) * beta * 2 + d * 2 + 0) * kN;
            uint32_t* dst1 = dst0 + kN;
            for (int i = 0; i < kN; ++i) {
                uint32_t as = static_cast<uint32_t>(
                    (static_cast<uint64_t>(a_ntt[i]) * s_dst_ntt[p][i]) % mod);
                uint32_t b = (e_ntt[i] >= as) ? (e_ntt[i] - as)
                                              : (e_ntt[i] + mod - as);
                if (P_weight != 0u) {
                    uint32_t ps = static_cast<uint32_t>(
                        (static_cast<uint64_t>(P_weight) * s_src_ntt[p][i]) % mod);
                    b += ps;
                    if (b >= mod) b -= mod;
                }
                dst0[i] = to_mont_host(b, pc);
                dst1[i] = to_mont_host(a_ntt[i], pc);
            }
        }
    }
    DevBuf<uint32_t> dev;
    dev.upload(h_key);
    return dev;
}

// Generate single-row OverModRaise switch-back key (Sec 4.1 & 5.2):
// Switches from sparse s' to psi_{k_auto}^{-1}(s) over Q_L*P with gadget P' = p_2,
// AND pre-applies psi_{k_auto} (perm) in NTT domain so kernel1 reads linearly!
// Layout: [ext_pid (0..L+num_P)][2][kN] (Montgomery)
DevBuf<uint32_t> generate_overmodraise_ksk(
    const std::vector<std::vector<uint32_t>>& s_sparse_ntt,
    const std::vector<int8_t>& s_main, uint32_t k_auto, const Rns32Context& ctx,
    std::mt19937_64& rng) {
    const int num_ext = ctx.L + 1 + ctx.num_P;
    const int num_qla = ctx.L + 1 + ctx.num_A;
    uint32_t k_inv = mod_inv_odd_2N(k_auto);
    auto s_target = apply_auto_secret(s_main, k_inv);
    auto s_target_ntt = secret_to_ntt(s_target, ctx, num_ext);
    auto perm = make_ntt_perm(k_auto);

    auto err = sample_gaussian(rng, 3.2);
    std::vector<uint32_t> h_key(static_cast<std::size_t>(num_ext) * 2 * kN, 0u);
    std::vector<uint32_t> e_ntt(kN), a_ntt(kN), b_ntt(kN);

    for (int p = 0; p < num_ext; ++p) {
        const auto& pc = ctx.ntts[p].pc;
        const uint32_t mod = pc.p;
        std::uniform_int_distribution<uint32_t> udist(0u, mod - 1u);
        for (int i = 0; i < kN; ++i) a_ntt[i] = udist(rng);
        for (int i = 0; i < kN; ++i) e_ntt[i] = signed_i64_mod_p(err[i], mod);
        ctx.ntts[p].forward(e_ntt.data());

        // Gadget P' = prod_{j=num_A}^{num_P-1} p_j on Q_L * A limbs ONLY!
        uint32_t Pp_weight = 0u;
        if (p < num_qla) {
            uint64_t pw = 1ull;
            for (int j = ctx.num_A; j < ctx.num_P; ++j)
                pw = (pw * (ctx.primes[ctx.L + 1 + j] % mod)) % mod;
            Pp_weight = static_cast<uint32_t>(pw);
        }

        for (int i = 0; i < kN; ++i) {
            uint32_t as = static_cast<uint32_t>(
                (static_cast<uint64_t>(a_ntt[i]) * s_target_ntt[p][i]) % mod);
            uint32_t b = (e_ntt[i] >= as) ? (e_ntt[i] - as)
                                          : (e_ntt[i] + mod - as);
            if (Pp_weight != 0u) {
                uint32_t ps = static_cast<uint32_t>(
                    (static_cast<uint64_t>(Pp_weight) * s_sparse_ntt[p][i]) % mod);
                b += ps;
                if (b >= mod) b -= mod;
            }
            b_ntt[i] = to_mont_host(b, pc);
            a_ntt[i] = to_mont_host(a_ntt[i], pc);
        }
        // Sec 5.2: Pre-apply automorphism perm at key-loading time!
        uint32_t* dst0 = h_key.data() + (static_cast<std::size_t>(p) * 2 + 0) * kN;
        uint32_t* dst1 = dst0 + kN;
        for (int i = 0; i < kN; ++i) {
            uint16_t pi = perm[i];
            dst0[i] = b_ntt[pi];
            dst1[i] = a_ntt[pi];
        }
    }
    DevBuf<uint32_t> dev;
    dev.upload(h_key);
    return dev;
}

// ---------------------------------------------------------------------------
// 1-Prime Switch s_main -> s_sparse at q0 (base-8 balanced decomposition, 9 rows)
// ---------------------------------------------------------------------------
static constexpr int kToSparseBits = 3;
static constexpr int kToSparseRows = 10;  // 10 * 3 = 30 >= log2(q0) (covers all < 2^30 primes!)

static __global__ __launch_bounds__(1024, 1) void rns_q0_tosparse_decomp_fwd_kernel(
    uint32_t* __restrict__ out_ntt,     // [9][kN]
    const uint32_t* __restrict__ in_c1, // [kN] coeff domain mod q0
    uint32_t q0, uint32_t q0_2, const uint2* __restrict__ w2_q0) {
    extern __shared__ uint32_t smem[];
    const int row = blockIdx.x;  // 0..8
    const int tid = threadIdx.x;
    const uint32_t half_q0 = q0 >> 1;
    const int shift = row * kToSparseBits;
    uint32_t r[16];
#pragma unroll
    for (int k = 0; k < 16; ++k) {
        uint32_t x = in_c1[tid + k * 1024];
        int32_t xs = (x > half_q0) ? (static_cast<int32_t>(x) - static_cast<int32_t>(q0))
                                   : static_cast<int32_t>(x);
        // Balanced base-8 decomposition of signed 27-bit integer
        int32_t val = xs;
        int32_t dig = 0;
        for (int j = 0; j <= row; ++j) {
            int32_t rem = val & 7;
            if (rem >= 4) rem -= 8;
            dig = rem;
            val = (val - rem) >> 3;
        }
        r[k] = (dig >= 0) ? static_cast<uint32_t>(dig)
                          : (q0 - static_cast<uint32_t>(-dig));
    }
    (void)shift;
    ntt16384_fwd_core(r, smem, out_ntt + static_cast<size_t>(row) * kN, w2_q0,
                      q0, q0_2, tid);
}

static __global__ void rns_q0_tosparse_mac_kernel(
    uint32_t* __restrict__ out_ntt,      // [2][kN]
    const uint32_t* __restrict__ d_ntt,  // [9][kN]
    const uint32_t* __restrict__ k_ntt,  // [9][2][kN] Mont
    PrimeConst pc0) {
    const int vec_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (vec_idx >= (kN / 4)) return;
    const uint32_t p = pc0.p, p2 = pc0.p2, pinv = pc0.p_inv_neg;
    const uint4* __restrict__ db = reinterpret_cast<const uint4*>(d_ntt);
    const uint4* __restrict__ kb = reinterpret_cast<const uint4*>(k_ntt);
    uint32_t sum0[4] = {0u, 0u, 0u, 0u}, sum1[4] = {0u, 0u, 0u, 0u};
    for (int r0 = 0; r0 < kToSparseRows; r0 += 8) {
        int re = (r0 + 8 < kToSparseRows) ? (r0 + 8) : kToSparseRows;
        uint64_t a0[4] = {0, 0, 0, 0}, a1[4] = {0, 0, 0, 0};
        for (int r = r0; r < re; ++r) {
            uint4 dv = db[static_cast<size_t>(r) * (kN / 4) + vec_idx];
            uint4 k0 = __ldg(kb + (static_cast<size_t>(r) * 2 + 0) * (kN / 4) + vec_idx);
            uint4 k1 = __ldg(kb + (static_cast<size_t>(r) * 2 + 1) * (kN / 4) + vec_idx);
            a0[0] += uint64_t(dv.x) * k0.x; a0[1] += uint64_t(dv.y) * k0.y;
            a0[2] += uint64_t(dv.z) * k0.z; a0[3] += uint64_t(dv.w) * k0.w;
            a1[0] += uint64_t(dv.x) * k1.x; a1[1] += uint64_t(dv.y) * k1.y;
            a1[2] += uint64_t(dv.z) * k1.z; a1[3] += uint64_t(dv.w) * k1.w;
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            sum0[j] = add_mod(sum0[j], mont_reduce_sum8(a0[j], p, p2, pinv), p);
            sum1[j] = add_mod(sum1[j], mont_reduce_sum8(a1[j], p, p2, pinv), p);
        }
    }
    uint4* __restrict__ ob = reinterpret_cast<uint4*>(out_ntt);
    ob[0 * (kN / 4) + vec_idx] = make_uint4(sum0[0], sum0[1], sum0[2], sum0[3]);
    ob[1 * (kN / 4) + vec_idx] = make_uint4(sum1[0], sum1[1], sum1[2], sum1[3]);
}

static __global__ void rns_q0_add_c0_kernel(
    uint32_t* __restrict__ out_q0, const uint32_t* __restrict__ ks_q0,
    const uint32_t* __restrict__ in_c0, uint32_t q0) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= kN) return;
    out_q0[i] = add_mod(ks_q0[i], in_c0[i], q0);
    out_q0[kN + i] = ks_q0[kN + i];
}

// ---------------------------------------------------------------------------
// Precomputed Paterson-Stockmeyer GPU Schedule (Sec 3, Algorithm 2!)
// Handles BOTH:
//   - Fast even-Chebyshev 1-bit EvalExp (K=17, r=3, deg=24 -> deg 12 in u=2t^2-1!)
//   - General complex Chebyshev EvalExp + complex Power-basis EvalLUT (p=4)
// ---------------------------------------------------------------------------
struct EvenCos1BitPlan {
    static constexpr double kBound = 17.0;  // Deterministic 0 overflow failure for h=32!
    static constexpr int kSquarings = 3;
    static constexpr int kDegT = 24;        // 12.5 bits precision, deg 12 in u=2t^2-1!
    static constexpr int kDegU = 12;

    int start_level = 0;  // Input level (e.g. L - L_CtS = 10)
    double out_scale = 1.0;
    int out_level = 0;

    // Precomputed constants for u = 2t^2 - 1, B2..B4, T8, and 3 double-angle squarings
    DevBuf<uint32_t> d_c_u;   // 1 encoded at scale Delta(t)^2 on [start_level+1]
    DevBuf<uint32_t> d_c_b2;  // 1 encoded at scale Delta(u)^2 on [start_level]
    DevBuf<uint32_t> d_c_b4;  // 1 encoded at scale Delta(B2)^2 on [start_level-1]
    DevBuf<uint32_t> d_c_t8;  // 1 encoded at scale Delta(B4)^2 on [start_level-2]
    DevBuf<uint32_t> d_s_u_to_b2;   // scalar adj for T1(u) in B3 = 2*u*B2 - u
    DevBuf<uint32_t> d_s_u_to_b2_q;
    // Batched leaves (3 leaves: fq at lvl-3, fsq at lvl-3, fss at lvl-4 noise-deg-2!)
    // Basis B = {B1=u, B2, B3, B4} -> k_basis = 4!
    // Wait: B1 is at lvl-1, B2 at lvl-2, B3 & B4 at lvl-3.
    // All 3 leaves only need limbs 0..(lvl-3) -> exact tower drop of B1, B2!
    DevBuf<int> d_leaf_limbs;
    DevBuf<uint32_t> d_leaf_weights_mont;  // [3][lvl-2][5] (index 0 unused, 1..4 = B1..B4)
    DevBuf<uint32_t> d_leaf_bias_mod;      // [3][lvl-2]
    DevBuf<uint32_t> d_da_one[kSquarings]; // 1 encoded at Delta^2 for each double-angle

    void init(int in_level, double in_scale, const Rns32Context& ctx) {
        start_level = in_level;
        const auto enc_const = [&](double val, int n_limbs) {
            std::vector<uint32_t> v(n_limbs);
            int64_t iv = std::llround(val);
            for (int l = 0; l < n_limbs; ++l) v[l] = signed_i64_mod_p(iv, ctx.primes[l]);
            DevBuf<uint32_t> db;
            db.upload(v);
            return db;
        };

        // Level tracking:
        // t at l0 = in_level, scale s0 = in_scale
        int l0 = in_level;
        double s0 = in_scale;
        // 1) u = RelinRS(2*t^2 - 1) -> l1 = l0 - 1, s1 = s0^2 / q_{l0}
        d_c_u = enc_const(s0 * s0, l0 + 1);
        int l1 = l0 - 1;
        double s1 = (s0 * s0) / static_cast<double>(ctx.primes[l0]);

        // 2) B2 = RelinRS(2*u^2 - 1) -> l2 = l1 - 1, s2 = s1^2 / q_{l1}
        d_c_b2 = enc_const(s1 * s1, l1 + 1);
        int l2 = l1 - 1;
        double s2 = (s1 * s1) / static_cast<double>(ctx.primes[l1]);

        // 3) B3 = RelinRS(2*u*B2 - u) -> l3 = l2 - 1, s3 = s1 * s2 / q_{l2}
        //    Notice: u has scale s1, B2 has scale s2, so 2*u*B2 has scale s1*s2!
        //    To subtract u at scale s1*s2, multiply u by round(s2) (ZERO extra rescale!)
        {
            std::vector<uint32_t> sm(l2 + 1), smq(l2 + 1);
            int64_t iv = std::llround(s2);
            for (int l = 0; l <= l2; ++l) {
                sm[l] = signed_i64_mod_p(iv, ctx.primes[l]);
                smq[l] = make_shoup_q(sm[l], ctx.primes[l]);
            }
            d_s_u_to_b2.upload(sm);
            d_s_u_to_b2_q.upload(smq);
        }
        int l3 = l2 - 1;
        double s3 = (s1 * s2) / static_cast<double>(ctx.primes[l2]);

        // 4) B4 = RelinRS(2*B2^2 - 1) -> l3 = l2 - 1, s4 = s2^2 / q_{l2}
        d_c_b4 = enc_const(s2 * s2, l2 + 1);
        double s4 = (s2 * s2) / static_cast<double>(ctx.primes[l2]);

        // 5) T8 = RelinRS(2*B4^2 - 1) -> l4 = l3 - 1, s8 = s4^2 / q_{l3}
        d_c_t8 = enc_const(s4 * s4, l3 + 1);
        int l4 = l3 - 1;
        double s8 = (s4 * s4) / static_cast<double>(ctx.primes[l3]);

        // Build exact even Chebyshev coefficients in u = T_2(t) of degree 12!
        double alpha = kTwoPi * kBound / static_cast<double>(1 << kSquarings);
        auto c_full = cheb_fit_complex(kDegT, alpha, true);
        PolyVec Pu;
        Pu.c.resize(kDegU + 1);
        for (int j = 0; j <= kDegU; ++j) Pu.c[j] = {c_full[2 * j].real(), 0.0};

        // Long-divide Pu by T_8 -> Pu = fq * T_8 + rem7 (deg(fq)=4, deg(rem7)<=7)
        // Long-divide rem7 by T_4 -> rem7 = fsq * T_4 + fss (deg(fsq)<=3, deg(fss)<=3)
        PolyVec fq, rem7, fsq, fss;
        poly_div_basis(fq, rem7, Pu, 8, true);
        poly_div_basis(fsq, fss, rem7, 4, true);

        // Sec 3.2 Target-Scale Leaf Encoding (Algorithm 2):
        // All products fq*T8 and fsq*B4 meet at level l4!
        //   - Leaf 0 (fq): produced at level l3 with scale sigma_fq = q_{l3} * s4,
        //     then rescaled ONCE to level l4 with scale s4 -> fq * T8 has scale s_root = s4 * s8!
        //   - Leaf 1 (fsq): produced at level l3 with scale sigma_fsq = q_{l3} * s8,
        //     then rescaled ONCE to level l4 with scale s8 -> fsq * B4 (tower dropped to l4, scale s4)
        //     has EXACT SAME scale s_root = s4 * s8!
        //   - Leaf 2 (fss): produced DIRECTLY at level l4 with noise-deg-2 scale s_root = s4 * s8
        //     (NEVER RESCALED!)
        const double q_l3 = static_cast<double>(ctx.primes[l3]);
        const double s_root = s4 * s8;
        const std::array<double, 4> basis_scales = {s1, s2, s3, s4};
        const std::array<int, 3> lf_limbs = {l3 + 1, l3 + 1, l4 + 1};
        const std::array<double, 3> lf_scales = {q_l3 * s4, q_l3 * s8, s_root};
        const std::array<const PolyVec*, 3> lf_polys = {&fq, &fsq, &fss};

        const int max_lf_limbs = l3 + 1;
        std::vector<int> h_limbs(lf_limbs.begin(), lf_limbs.end());
        std::vector<uint32_t> h_w(3 * max_lf_limbs * 5, 0u);
        std::vector<uint32_t> h_b(3 * max_lf_limbs, 0u);

        for (int lf = 0; lf < 3; ++lf) {
            const auto& pv = *lf_polys[lf];
            double sig = lf_scales[lf];
            double w0 = pv.c.empty() ? 0.0 : pv.c[0].real();
            int64_t b0 = std::llround(w0 * sig);
            for (int l = 0; l < lf_limbs[lf]; ++l) {
                const auto& pc = ctx.ntts[l].pc;
                h_b[lf * max_lf_limbs + l] = signed_i64_mod_p(b0, pc.p);
                for (int i = 1; i <= 4; ++i) {
                    double wi = (i < static_cast<int>(pv.c.size())) ? pv.c[i].real() : 0.0;
                    int64_t scaled = std::llround(wi * sig / basis_scales[i - 1]);
                    uint32_t m = signed_i64_mod_p(scaled, pc.p);
                    h_w[(lf * max_lf_limbs + l) * 5 + i] = to_mont_host(m, pc);
                }
            }
        }
        d_leaf_limbs.upload(h_limbs);
        d_leaf_weights_mont.upload(h_w);
        d_leaf_bias_mod.upload(h_b);

        // Root RelinRS moves from l4 -> l5 = l4 - 1 with scale s_cur = s_root / q_{l4}
        int cur_l = l4 - 1;
        double cur_s = s_root / static_cast<double>(ctx.primes[l4]);
        // 3 double-angle squarings: c <- RelinRS(2*c^2 - 1)
        for (int sq = 0; sq < kSquarings; ++sq) {
            d_da_one[sq] = enc_const(cur_s * cur_s, cur_l + 1);
            cur_s = (cur_s * cur_s) / static_cast<double>(ctx.primes[cur_l]);
            cur_l -= 1;
        }
        out_level = cur_l;
        out_scale = cur_s;
    }
};

// General Complex-Coefficient Paterson-Stockmeyer Plan (Algorithm 2!)
// Used for multi-bit EvalExp (complex Chebyshev) & EvalLUT (complex power basis)!
struct GeneralPSNode {
    bool is_leaf = false;
    int leaf_idx = -1;
    int target_level = 0;
    double target_scale = 0.0;
    int giant_idx = -1;    // Index into giant_steps (for B_{2^{mu-1}*k})
    int q_child = -1;
    int s_child = -1;
    int fc_leaf = -1;
    bool q_is_leaf = false;
};

struct GeneralPSPlan {
    bool is_cheb = false;
    int k = 4;
    int mu = 2;
    int start_level = 0;
    int out_level = 0;
    double out_scale = 1.0;

    // Precomputed baby/giant recurrence constants & batched leaf tables
    std::vector<int> baby_levels;
    std::vector<double> baby_scales;
    std::vector<int> giant_levels;
    std::vector<double> giant_scales;
    std::vector<GeneralPSNode> nodes;
    int root_node = -1;
    int num_leaves = 0;

    // For simple degree <= 3 power series (2-bit LUT: p=4 -> deg 3!):
    // c3*z^3 + c2*z^2 + c1*z + c0 = z^2*(c3*z + c2) + (c1*z + c0) (Sec 4.3, 2 levels!)
    bool is_deg3_fast = false;
    DevBuf<int> d_leaf_limbs;
    DevBuf<uint32_t> d_w_re_mont;
    DevBuf<uint32_t> d_w_im_mont;
    DevBuf<uint32_t> d_b_re;
    DevBuf<uint32_t> d_b_im;

    void init_deg3_power(const std::vector<std::complex<double>>& coeffs,
                         int in_level, double in_scale, const Rns32Context& ctx) {
        is_deg3_fast = true;
        is_cheb = false;
        k = 1;
        start_level = in_level;
        // z at l0 = in_level (scale s0)
        // z2 = RelinRS(z^2) -> l1 = l0 - 1, scale s2 = s0^2 / q_{l0}
        int l0 = in_level;
        double s0 = in_scale;
        int l1 = l0 - 1;
        double s2 = (s0 * s0) / static_cast<double>(ctx.primes[l0]);
        // Leaf 0: (c3*z + c2) produced at l0 with scale q_{l0} * s0, rescaled to l1 (scale s0)
        //         multiplied by z2 (scale s2) -> scale s_root = s0 * s2 at l1!
        // Leaf 1: (c1*z + c0) produced directly at l1 with scale s_root = s0 * s2 (NO rescale!)
        // Root: RelinRS((c3*z+c2)*z2 + (c1*z+c0)) -> l2 = l1 - 1, scale s_root / q_{l1}!
        double q_l0 = static_cast<double>(ctx.primes[l0]);
        double s_root = s0 * s2;
        int max_limbs = l0 + 1;
        std::vector<int> h_limbs = {l0 + 1, l1 + 1};
        std::vector<uint32_t> h_wre(2 * max_limbs * 2, 0u), h_wim(2 * max_limbs * 2, 0u);
        std::vector<uint32_t> h_bre(2 * max_limbs, 0u), h_bim(2 * max_limbs, 0u);

        auto set_leaf = [&](int lf, int nl, double sig, std::complex<double> w0,
                            std::complex<double> w1) {
            int64_t b0r = std::llround(w0.real() * sig);
            int64_t b0i = std::llround(w0.imag() * sig);
            int64_t w1r = std::llround(w1.real() * sig / s0);
            int64_t w1i = std::llround(w1.imag() * sig / s0);
            for (int l = 0; l < nl; ++l) {
                const auto& pc = ctx.ntts[l].pc;
                h_bre[lf * max_limbs + l] = signed_i64_mod_p(b0r, pc.p);
                h_bim[lf * max_limbs + l] = signed_i64_mod_p(b0i, pc.p);
                h_wre[(lf * max_limbs + l) * 2 + 1] =
                    to_mont_host(signed_i64_mod_p(w1r, pc.p), pc);
                h_wim[(lf * max_limbs + l) * 2 + 1] =
                    to_mont_host(signed_i64_mod_p(w1i, pc.p), pc);
            }
        };
        std::complex<double> c0 = coeffs.size() > 0 ? coeffs[0] : 0.0;
        std::complex<double> c1 = coeffs.size() > 1 ? coeffs[1] : 0.0;
        std::complex<double> c2 = coeffs.size() > 2 ? coeffs[2] : 0.0;
        std::complex<double> c3 = coeffs.size() > 3 ? coeffs[3] : 0.0;
        set_leaf(0, l0 + 1, q_l0 * s0, c2, c3);
        set_leaf(1, l1 + 1, s_root, c0, c1);

        d_leaf_limbs.upload(h_limbs);
        d_w_re_mont.upload(h_wre);
        d_w_im_mont.upload(h_wim);
        d_b_re.upload(h_bre);
        d_b_im.upload(h_bim);

        out_level = l1 - 1;
        out_scale = s_root / static_cast<double>(ctx.primes[l1]);
    }
};

// General Chebyshev/Power polynomial long division `A = Q * B + R` (deg(R) < deg(B))
void poly_div_poly(PolyVec& Q, PolyVec& R, const PolyVec& A, const PolyVec& B,
                   bool is_cheb) {
    int dA = A.deg(), dB = B.deg();
    if (dA < dB) {
        Q.c = {{0.0, 0.0}};
        R = A;
        R.trim();
        return;
    }
    std::vector<std::complex<double>> rem = A.c;
    Q.c.assign(static_cast<std::size_t>(dA - dB + 1), {0.0, 0.0});
    std::complex<double> leadB = B.c[dB];
    for (int i = dA; i >= dB; --i) {
        std::complex<double> coeff = rem[i];
        int j = i - dB;
        if (!is_cheb) {
            std::complex<double> qj = coeff / leadB;
            Q.c[j] += qj;
            for (int k = 0; k <= dB; ++k) rem[j + k] -= qj * B.c[k];
        } else {
            // Leading term of T_j * B is (j == 0 ? 1 : 0.5) * leadB * T_{j+dB}
            std::complex<double> qj = (j == 0) ? (coeff / leadB)
                                               : (2.0 * coeff / leadB);
            Q.c[j] += qj;
            for (int k = 0; k <= dB; ++k) {
                if (j == 0) {
                    rem[k] -= qj * B.c[k];
                } else {
                    rem[j + k] -= 0.5 * qj * B.c[k];
                    rem[std::abs(j - k)] -= 0.5 * qj * B.c[k];
                }
            }
        }
    }
    R.c.assign(rem.begin(), rem.begin() + dB);
    Q.trim();
    R.trim();
}

// ---------------------------------------------------------------------------
// Complete Algorithm 2 (Sec 3.2) Complex Chebyshev PS Plan (k=4, mu=3, deg <= 27)
// Depth = 5 levels! Plus 3 squarings -> 8 levels for complex exp(2*pi*i*x)!
// ---------------------------------------------------------------------------
struct ComplexAlg2ExpPlan {
    static constexpr double kBound = 17.0;
    static constexpr int kSquarings = 3;
    static constexpr int kDeg = 24;

    int start_level = 0;
    int out_level = 0;
    double out_scale = 1.0;

    // Baby & Giant recurrence constants
    DevBuf<uint32_t> d_c_b2, d_c_b4, d_c_b8, d_c_b16;
    DevBuf<uint32_t> d_s_t1_b2, d_s_t1_b2_q;   // B3 = 2*B1*B2 - B1
    DevBuf<uint32_t> d_s_b4_b8, d_s_b4_b8_q;   // B12 = 2*B4*B8 - B4 (unrescaled)
    DevBuf<uint32_t> d_s_b12_b16, d_s_b12_b16_q; // B28 = 2*B12*B16 - B4 (top element!)

    // 7 Batched leaves (Algorithm 2):
    //   0: fc_root  (at l3, added to unrescaled B16_bar -> RS -> l4)
    //   1: fc_q     (at l2, added to unrescaled B8_bar  -> RS -> l3)
    //   2: fq_q     (at l2, RS -> l3)
    //   3: fs_q     (at l3, noise deg 2, NO RS!)
    //   4: fc_s     (at l2, added to unrescaled B8_bar  -> RS -> l3, drop tower -> l4)
    //   5: fq_s     (at l3, RS -> l4)
    //   6: fs_s     (at l4, noise deg 2, NO RS!)
    DevBuf<int> d_leaf_limbs;
    DevBuf<uint32_t> d_w_re_mont, d_w_im_mont;
    DevBuf<uint32_t> d_b_re, d_b_im;

    void init(int in_level, double in_scale, const Rns32Context& ctx) {
        start_level = in_level;
        const auto enc_const = [&](double val, int n_limbs) {
            std::vector<uint32_t> v(n_limbs);
            int64_t iv = std::llround(val);
            for (int l = 0; l < n_limbs; ++l) v[l] = signed_i64_mod_p(iv, ctx.primes[l]);
            DevBuf<uint32_t> db;
            db.upload(v);
            return db;
        };
        const auto enc_scalar = [&](double val, int n_limbs,
                                    DevBuf<uint32_t>& sm_out,
                                    DevBuf<uint32_t>& smq_out) {
            std::vector<uint32_t> sm(n_limbs), smq(n_limbs);
            int64_t iv = std::llround(val);
            for (int l = 0; l < n_limbs; ++l) {
                sm[l] = signed_i64_mod_p(iv, ctx.primes[l]);
                smq[l] = make_shoup_q(sm[l], ctx.primes[l]);
            }
            sm_out.upload(sm);
            smq_out.upload(smq);
        };

        int l0 = in_level;
        double s0 = in_scale;
        // B2 = RS(2*B1^2 - 1) -> l1
        d_c_b2 = enc_const(s0 * s0, l0 + 1);
        int l1 = l0 - 1;
        double s2 = (s0 * s0) / static_cast<double>(ctx.primes[l0]);
        // B3 = RS(2*B1*B2 - B1) -> l2
        enc_scalar(s2, l1 + 1, d_s_t1_b2, d_s_t1_b2_q);
        int l2 = l1 - 1;
        double s3 = (s0 * s2) / static_cast<double>(ctx.primes[l1]);
        // B4 = RS(2*B2^2 - 1) -> l2
        d_c_b4 = enc_const(s2 * s2, l1 + 1);
        double s4 = (s2 * s2) / static_cast<double>(ctx.primes[l1]);
        // B8_bar = 2*B4^2 - 1 (unrescaled at l2, scale s4^2); B8 = RS(B8_bar) -> l3, scale s8
        d_c_b8 = enc_const(s4 * s4, l2 + 1);
        int l3 = l2 - 1;
        double s8_bar = s4 * s4;
        double s8 = s8_bar / static_cast<double>(ctx.primes[l2]);
        // B12 = RS(2*B4*B8 - B4) -> l4, scale s12 = s4*s8 / q_{l3}
        enc_scalar(s8, l3 + 1, d_s_b4_b8, d_s_b4_b8_q);
        // B16_bar = 2*B8^2 - 1 (unrescaled at l3, scale s8^2); B16 = RS(B16_bar) -> l4, scale s16
        d_c_b16 = enc_const(s8 * s8, l3 + 1);
        int l4 = l3 - 1;
        double s16_bar = s8 * s8;
        double s16 = s16_bar / static_cast<double>(ctx.primes[l3]);
        double s12 = (s4 * s8) / static_cast<double>(ctx.primes[l3]);
        // Top element B28_bar = 2*B12*B16 - B4 (unrescaled & unrelinearized at l4, scale s12*s16!)
        // Check: 2*T_12*T_16 = T_28 + T_4, so T_28 = 2*T_12*T_16 - T_4!
        // Multiply B4 (scale s4, drop to l4) by round(s12*s16 / s4) to match s_root = s12*s16!
        double s_root = s12 * s16;
        enc_scalar(s_root / s4, l4 + 1, d_s_b12_b16, d_s_b12_b16_q);

        // Perform exact Algorithm 2 (CCS19 / Eq 2) Chebyshev long divisions!
        // Make f monic of degree 28: f_m = f + T_28
        double alpha = kTwoPi * kBound / static_cast<double>(1 << kSquarings);
        PolyVec f_m;
        f_m.c = cheb_fit_complex(kDeg, alpha, false);
        f_m.c.resize(29, {0.0, 0.0});
        f_m.c[28] = {1.0, 0.0};

        // Level mu=3: f_m = (T_16 + fc_root) * fq + fs
        //   1) Divide f_m by T_16 -> fq (deg 12), r_tmp (deg < 16)
        //   2) Divide r_tmp by fq -> fc_root (deg < 4), fs (deg < 12)
        //   Notice: T_16 * fq has leading term 0.5 * fq[12] * T_28 = T_28 => fq[12] = 2!
        //   Wait: to make BOTH fq and fs have exact monic form (coeff of T_12 == 1) for mu=2:
        //   Let's normalize fq by its leading coeff? NO! Just divide directly by T_8!
        //   Check: fq has deg 12 -> divide fq by T_8 -> q (deg 4), r (deg < 8) -> divide r by q -> fc_q (deg < 4), fs_q (deg < 4)!
        //   Check: fs has deg < 12 -> make fs_m = fs + T_12 (so subtract T_12? Wait: Algorithm 2 ONLY
        //   adds T_28 once at the root; why does fs have deg 12 in Alg 2? Because in PS [CCS19],
        //   you make fs monic by writing f_m = (T_16 + fc_root) * fq + (fs + T_12) - T_12 -> NO:
        //   just add T_12 to r_tmp BEFORE dividing by fq? Wait: if fq has deg 12 and lead = 2,
        //   then r_tmp - fc_root * fq has deg < 12. Adding T_12 to fs is cancelled by adding +1 to fc_root?
        //   NO! Adding +c*T_12 to fs is cancelled by subtracting c*T_12 from T_16*fq, which isn't a multiple of fq!
        //   Wait: HOW does CCS19 make fs monic of deg 12?
        //     Add `T_12` to `fs`, and subtract `T_12` from `fs` -> wait: `fs = (fs + T_12) - T_12`, where `T_12` is ALREADY computed in the giant steps!!
        //     OR EVEN SIMPLER: Since `fq` has deg 12 and `fq[12] = 2` (NOT 0!), let `c_q = fq[12]`,
        //     and for `fs` (deg <= 11): write `fs = (fs + T_12) - T_12`!
        //     Wait: we ALREADY have `B12` (unrescaled `B12_bar` at l3 -> `B12` at l4)!
        //     Even simpler: if we write `fs_m = fs + T_12`, then:
        //       f = (T_16 + fc_root) * fq + fs_m - T_12 - T_28!
        //     Notice `-T_12` is subtracted at `l4` (scale `s_root`) right alongside `-T_28` (i.e. `B28_bar = 2*B12*B16 - B4`,
        //     just add `B12` scaled by `s_root/s12 = s16` to `B28_bar`!) — ZERO extra multiplications!!
        PolyVec fq, r_tmp, fc_root, fs;
        poly_div_basis(fq, r_tmp, f_m, 16, true);
        poly_div_poly(fc_root, fs, r_tmp, fq, true);

        // Make fs monic of degree 12: fs_m = fs + T_12 (so subtract T_12 at the root!)
        PolyVec fs_m = fs;
        if (fs_m.c.size() < 13) fs_m.c.resize(13, {0.0, 0.0});
        fs_m.c[12] += std::complex<double>(1.0, 0.0);

        // Split fq (deg 12) by T_8 -> fq = (T_8 + fc_q) * fq_q + fs_q (all leaves deg <= 4!)
        PolyVec fq_q, rq_tmp, fc_q, fs_q;
        poly_div_basis(fq_q, rq_tmp, fq, 8, true);
        poly_div_poly(fc_q, fs_q, rq_tmp, fq_q, true);

        // Split fs_m (deg 12) by T_8 -> fs_m = (T_8 + fc_s) * fq_s + fs_s (all leaves deg <= 4!)
        PolyVec fq_s, rs_tmp, fc_s, fs_s;
        poly_div_basis(fq_s, rs_tmp, fs_m, 8, true);
        poly_div_poly(fc_s, fs_s, rs_tmp, fq_s, true);

        // Exact Algorithm 2 target levels & scaling factors for all 7 leaves:
        // Root target: (l4, s_root = s12 * s16)
        //   - vc_root = RS(fc_root(l3, s16_bar) + B16_bar(l3, s16_bar)) -> (l4, s16)
        //   - fq_node targets (l3, sigma_q = s_root * q_{l3} / s16 = s12 * q_{l3}) -> RelinRS -> (l4, s12)
        //       Inside fq_node (l3, sigma_q):
        //         - vc_q = RS(fc_q(l2, s8_bar) + B8_bar(l2, s8_bar)) -> (l3, s8)
        //         - fq_q targets (l2, sigma_qq = sigma_q * q_{l2} / s8) -> RS -> (l3, sigma_q / s8)
        //         - fs_q targets (l3, sigma_q) [NO RS!]
        //   - fs_node targets (l4, s_root) [NO RelinRS!]
        //       Inside fs_node (l4, s_root):
        //         - vc_s = RS(fc_s(l2, s8_bar) + B8_bar(l2, s8_bar)) -> (l3, s8), drop tower -> (l4, s8)
        //         - fq_s targets (l3, sigma_qs = s_root * q_{l3} / s8) -> RS -> (l4, s_root / s8)
        //         - fs_s targets (l4, s_root) [NO RS!]
        // Check: vc_root(l4, s16) * fq(l4, s12) + vc_s(l4, s8) * fq_s(l4, s_root/s8) + fs_s(l4, s_root)
        //        - B28_bar(l4, s_root) - s16 * B12(l4, s12) -> ALL at (l4, s_root)!!
        const double q_l2 = static_cast<double>(ctx.primes[l2]);
        const double q_l3 = static_cast<double>(ctx.primes[l3]);
        const double sigma_q = s12 * q_l3;
        const double sigma_qq = sigma_q * q_l2 / s8;
        const double sigma_qs = s_root * q_l3 / s8;

        const std::array<int, 7> lf_limbs = {
            l3 + 1,  // 0: fc_root
            l2 + 1,  // 1: fc_q
            l2 + 1,  // 2: fq_q
            l3 + 1,  // 3: fs_q
            l2 + 1,  // 4: fc_s
            l3 + 1,  // 5: fq_s
            l4 + 1   // 6: fs_s
        };
        const std::array<double, 7> lf_scales = {
            s16_bar, s8_bar, sigma_qq, sigma_q, s8_bar, sigma_qs, s_root};
        const std::array<const PolyVec*, 7> lf_polys = {
            &fc_root, &fc_q, &fq_q, &fs_q, &fc_s, &fq_s, &fs_s};
        const std::array<double, 4> basis_scales = {s0, s2, s3, s4};

        const int max_lf_limbs = l2 + 1;  // max over {l2+1, l3+1, l4+1} is l2+1!
        std::vector<int> h_limbs(lf_limbs.begin(), lf_limbs.end());
        std::vector<uint32_t> h_wre(7 * max_lf_limbs * 5, 0u),
            h_wim(7 * max_lf_limbs * 5, 0u);
        std::vector<uint32_t> h_bre(7 * max_lf_limbs, 0u),
            h_bim(7 * max_lf_limbs, 0u);

        for (int lf = 0; lf < 7; ++lf) {
            const auto& pv = *lf_polys[lf];
            double sig = lf_scales[lf];
            std::complex<double> w0 = pv.c.empty() ? 0.0 : pv.c[0];
            int64_t b0r = std::llround(w0.real() * sig);
            int64_t b0i = std::llround(w0.imag() * sig);
            for (int l = 0; l < lf_limbs[lf]; ++l) {
                const auto& pc = ctx.ntts[l].pc;
                h_bre[lf * max_lf_limbs + l] = signed_i64_mod_p(b0r, pc.p);
                h_bim[lf * max_lf_limbs + l] = signed_i64_mod_p(b0i, pc.p);
                for (int i = 1; i <= 4; ++i) {
                    std::complex<double> wi =
                        (i < static_cast<int>(pv.c.size())) ? pv.c[i] : 0.0;
                    int64_t wr = std::llround(wi.real() * sig / basis_scales[i - 1]);
                    int64_t wi_i = std::llround(wi.imag() * sig / basis_scales[i - 1]);
                    h_wre[(lf * max_lf_limbs + l) * 5 + i] =
                        to_mont_host(signed_i64_mod_p(wr, pc.p), pc);
                    h_wim[(lf * max_lf_limbs + l) * 5 + i] =
                        to_mont_host(signed_i64_mod_p(wi_i, pc.p), pc);
                }
            }
        }
        d_leaf_limbs.upload(h_limbs);
        d_w_re_mont.upload(h_wre);
        d_w_im_mont.upload(h_wim);
        d_b_re.upload(h_bre);
        d_b_im.upload(h_bim);

        // Root RelinRS moves l4 -> l5 = l4 - 1, scale s_root / q_{l4}
        int cur_l = l4 - 1;
        double cur_s = s_root / static_cast<double>(ctx.primes[l4]);
        // 3 complex squarings z <- RelinRS(z^2)
        for (int sq = 0; sq < kSquarings; ++sq) {
            cur_s = (cur_s * cur_s) / static_cast<double>(ctx.primes[cur_l]);
            cur_l -= 1;
        }
        out_level = cur_l;
        out_scale = cur_s;
    }
};

}  // namespace

// ---------------------------------------------------------------------------
// CKKSRns32DiscreteGpu::Impl
// ---------------------------------------------------------------------------
struct CKKSRns32DiscreteGpu::Impl {
    Config cfg;
    int gpu_num = 0;
    int n_slots = 0;       // <= N/2 = 8192
    int slot_stride = 1;   // g = N / (2 * n_slots)
    bool full_pack = false;  // true if num_values == N = 16384
    int omr_T = 1;         // Fused switch-back + partial sum terms <= 16
    int extra_fold_rounds = 0;  // If g > 16, remaining radix-2/4 fold rounds after OverModRaise
    double log_qlp = 0.0;

    Rns32Context ctx;

    // Secrets (host-side for encrypt/decrypt & keygen)
    std::vector<int8_t> s_main;    // Uniform ternary (HT, Sec 4.4)
    std::vector<int8_t> s_sparse;  // Weight-32 sparse secret (encapsulation)

    // GPU keys
    DevBuf<uint32_t> d_tosparse_ksk;  // [9][2][kN] Mont mod q0
    DevBuf<uint32_t> d_relin_key;     // [L+1+num_P][beta][2][kN] Mont
    std::map<uint32_t, DevBuf<uint32_t>> d_rot_keys;  // k_auto -> hybrid KSK
    std::vector<DevBuf<uint32_t>> d_omr_ksks;         // [omr_T] OverModRaise switch-back keys
    DevBuf<const uint32_t*> d_omr_ksk_ptrs;
    DevBuf<const uint16_t*> d_omr_perm_ptrs;
    DevBuf<uint32_t> d_omr_C_mod;
    DevBuf<uint32_t> d_omr_C_mod_q;

    // Extra partial-sum fold rotations (if g > 16, e.g. n = 64 or 256)
    std::vector<uint32_t> extra_fold_k;

    // Factored CtS & StC level plans
    std::vector<LinearLevelPlan> cts_plans;
    std::vector<LinearLevelPlan> stc_plans;

    // Polynomial evaluation plans
    EvenCos1BitPlan eval_cos1;
    ComplexAlg2ExpPlan eval_cexp;
    GeneralPSPlan eval_lut;
    // Pointer tables for batched PS leaves (uploaded once for CUDA Graph!)
    DevBuf<const uint32_t*> d_ps_basis_ptrs;
    DevBuf<uint32_t*> d_ps_leaf_ptrs;
    // Extra scalar for subtracting T12 in ComplexAlg2ExpPlan
    DevBuf<uint32_t> d_s16_mod, d_s16_mod_q;

    // Static GPU Scratch Workspace (Sec 5.3: zero dynamic allocations during execution!)
    DevBuf<uint32_t> d_in_q0;      // [2][kN]
    DevBuf<uint32_t> d_out_q0;     // [2][kN]
    DevBuf<uint32_t> d_sparse_q0;  // [2][kN]
    DevBuf<uint32_t> d_ts_digits;  // [9][kN]
    DevBuf<uint32_t> d_ts_ks;      // [2][kN]
    DevBuf<uint32_t> d_ct_main;    // [L+1+num_P][2][kN]
    DevBuf<uint32_t> d_ct_alt;     // [L+1+num_P][2][kN]
    DevBuf<uint32_t> d_ct_re;      // [L+1][2][kN]
    DevBuf<uint32_t> d_ct_im;      // [L+1][2][kN]
    DevBuf<uint32_t> d_ct_conj;    // [L+1][2][kN]
    DevBuf<uint32_t> d_omr_lifted; // [L+1+num_P][2][kN]
    DevBuf<uint32_t> d_omr_c0;     // [L+1+num_P][kN]
    DevBuf<uint32_t> d_omr_c1;     // [L+1+num_P][kN]
    // BSGS scratch (max 24 babies, max 16 giant groups)
    static constexpr int kMaxBabies = 24;
    static constexpr int kMaxGroups = 24;
    DevBuf<uint32_t> d_babies;     // [L+1][kMaxBabies * 2][kN]
    DevBuf<uint32_t> d_groups;     // [L+1][kMaxGroups * 2][kN]
    DevBuf<uint32_t> d_ks_digits;  // [L+1+num_P][kMaxGroups * beta][kN]
    DevBuf<uint32_t> d_ks_ext;     // [L+1+num_P][kMaxBabies * 2][kN]
    DevBuf<uint32_t> d_coeff_tmp;  // [L+1+num_P][kMaxBabies * 2][kN]
    DevBuf<uint32_t> d_Y_tmp;      // [L+1+num_P][kMaxBabies * 2][kN]
    // PS scratch (basis B1..B4, giants B8_bar, B8, B12, B16_bar, B16, 7 leaves, tensor d01/d2)
    DevBuf<uint32_t> d_ps_B[4];       // each [L+1][2][kN]
    DevBuf<uint32_t> d_ps_B8_bar;     // [L+1][2][kN]
    DevBuf<uint32_t> d_ps_B8;         // [L+1][2][kN]
    DevBuf<uint32_t> d_ps_B12;        // [L+1][2][kN]
    DevBuf<uint32_t> d_ps_B16_bar;    // [L+1][2][kN]
    DevBuf<uint32_t> d_ps_B16;        // [L+1][2][kN]
    DevBuf<uint32_t> d_ps_leaves[7];  // each [L+1][2][kN]
    DevBuf<uint32_t> d_ps_tmp0;       // [L+1][2][kN]
    DevBuf<uint32_t> d_ps_tmp1;       // [L+1][2][kN]
    DevBuf<uint32_t> d_ps_d01_a;      // [L+1][2][kN]
    DevBuf<uint32_t> d_ps_d2_a;       // [L+1][kN]
    DevBuf<uint32_t> d_ps_d01_b;      // [L+1][2][kN]
    DevBuf<uint32_t> d_ps_d2_b;       // [L+1][kN]
    DevBuf<uint32_t> d_ps_d01_c;      // [L+1][2][kN]
    DevBuf<uint32_t> d_ps_d2_c;       // [L+1][kN]

    PinnedBuf<uint32_t> h_stage_in;
    PinnedBuf<uint32_t> h_stage_out;

    // Cached CUDA Graph (Sec 5.3) for fixed (d_out_q0, d_in_q0)
    mutable cudaGraph_t cached_graph = nullptr;
    mutable cudaGraphExec_t cached_exec = nullptr;
    mutable const uint32_t* cached_in_ptr = nullptr;
    mutable uint32_t* cached_out_ptr = nullptr;

    ~Impl() {
        if (cached_exec) cudaGraphExecDestroy(cached_exec);
        if (cached_graph) cudaGraphDestroy(cached_graph);
    }

    std::size_t totalBytes() const {
        std::size_t tot = ctx.bytes() + d_tosparse_ksk.bytes() + d_relin_key.bytes() +
                          d_omr_ksk_ptrs.bytes() + d_omr_perm_ptrs.bytes() +
                          d_omr_C_mod.bytes() + d_omr_C_mod_q.bytes() +
                          d_ps_basis_ptrs.bytes() + d_ps_leaf_ptrs.bytes() +
                          d_in_q0.bytes() + d_out_q0.bytes() + d_sparse_q0.bytes() +
                          d_ts_digits.bytes() + d_ts_ks.bytes() + d_ct_main.bytes() +
                          d_ct_alt.bytes() + d_ct_re.bytes() + d_ct_im.bytes() +
                          d_ct_conj.bytes() + d_omr_lifted.bytes() + d_omr_c0.bytes() +
                          d_omr_c1.bytes() + d_babies.bytes() + d_groups.bytes() +
                          d_ks_digits.bytes() + d_ks_ext.bytes() + d_coeff_tmp.bytes() +
                          d_Y_tmp.bytes() + d_ps_B8_bar.bytes() + d_ps_B8.bytes() +
                          d_ps_B12.bytes() + d_ps_B16_bar.bytes() + d_ps_B16.bytes() +
                          d_ps_tmp0.bytes() + d_ps_tmp1.bytes() + d_ps_d01_a.bytes() +
                          d_ps_d2_a.bytes() + d_ps_d01_b.bytes() + d_ps_d2_b.bytes() +
                          d_ps_d01_c.bytes() + d_ps_d2_c.bytes();
        for (const auto& [_, b] : d_rot_keys) tot += b.bytes();
        for (const auto& b : d_omr_ksks) tot += b.bytes();
        for (const auto& p : cts_plans) tot += p.bytes();
        for (const auto& p : stc_plans) tot += p.bytes();
        for (const auto& b : d_ps_B) tot += b.bytes();
        for (const auto& b : d_ps_leaves) tot += b.bytes();
        return tot;
    }

    const uint32_t* ensure_rot_key(
        uint32_t k_auto, const std::vector<std::vector<uint32_t>>& s_main_ntt,
        std::mt19937_64& rng) {
        auto it = d_rot_keys.find(k_auto);
        if (it != d_rot_keys.end()) return it->second.ptr;
        uint32_t k_inv = mod_inv_odd_2N(k_auto);
        auto s_dst = apply_auto_secret(s_main, k_inv);
        auto s_dst_ntt = secret_to_ntt(s_dst, ctx, ctx.L + 1 + ctx.num_P);
        auto dev = generate_hybrid_ksk(s_main_ntt, s_dst_ntt, ctx, rng);
        const uint32_t* ptr = dev.ptr;
        d_rot_keys.emplace(k_auto, std::move(dev));
        return ptr;
    }

    // Build BSGS LinearLevelPlan from a SparseDiagMatrix + Sec 5.4 compression!
    LinearLevelPlan build_linear_level(
        const SparseDiagMatrix& M, int level, double mat_scale,
        const std::vector<std::vector<uint32_t>>& s_main_ntt,
        std::mt19937_64& rng) {
        LinearLevelPlan plan;
        plan.n_slots = M.n;
        plan.level = level;
        const int n = M.n;

        // Find GCD step of non-zero diagonal offsets
        int step = 0;
        for (const auto& [d, _] : M.diags) {
            if (d != 0) step = std::gcd(step, d);
        }
        if (step == 0) step = 1;
        step = std::gcd(step, n);
        const int m_eff = n / step;  // effective range of scaled indices

        // Signed indices k in [-m_eff/2, m_eff/2)
        std::vector<int> ks;
        ks.reserve(M.diags.size());
        for (const auto& [d, _] : M.diags) {
            int k = d / step;
            if (k >= m_eff / 2 && m_eff > 1) k -= m_eff;
            ks.push_back(k);
        }
        std::sort(ks.begin(), ks.end());
        int k_min = ks.front();
        int k_max = ks.back();
        int span = k_max - k_min + 1;
        int b1 = std::max(1, static_cast<int>(std::ceil(std::sqrt(static_cast<double>(span)))));

        // Align k_min down to a multiple of b1 so k=0 aligns to giant_rot=0!
        int k_base = (k_min >= 0) ? (k_min / b1) * b1
                                  : -(((-k_min) + b1 - 1) / b1) * b1;

        // Group diagonals by giant index g
        std::map<int, std::vector<std::pair<int, int>>> groups_map;  // giant_rot -> [(baby_rot, orig_d)]
        std::vector<int> used_baby_set(b1, 0);
        used_baby_set[0] = 1;
        for (int k : ks) {
            int rel = k - k_base;
            int g = rel / b1;
            int b = rel % b1;
            used_baby_set[b] = 1;
            int g_rot = ((k_base + g * b1) * step) % n;
            if (g_rot < 0) g_rot += n;
            int b_rot = (b * step) % n;
            int orig_d = (k * step) % n;
            if (orig_d < 0) orig_d += n;
            groups_map[g_rot].push_back({b_rot, orig_d});
        }

        // Order babies: 0 first, then ascending
        std::map<int, int> brot_to_id;
        for (int b = 0; b < b1; ++b) {
            if (!used_baby_set[b]) continue;
            int brot = (b * step) % n;
            brot_to_id[brot] = static_cast<int>(plan.baby_rots.size());
            plan.baby_rots.push_back(brot);
        }
        plan.num_babies = static_cast<int>(plan.baby_rots.size());

        // Order groups: g_rot == 0 FIRST (if present)!
        plan.group0_is_zero = (groups_map.count(0) > 0);
        if (plan.group0_is_zero) plan.giant_rots.push_back(0);
        for (const auto& [g_rot, _] : groups_map) {
            if (g_rot == 0) continue;
            plan.giant_rots.push_back(g_rot);
        }
        plan.num_groups = static_cast<int>(plan.giant_rots.size());

        // Determine max minimal period across all diagonals (Sec 5.4!)
        int max_per = 1;
        for (const auto& [_, vec] : M.diags) {
            max_per = std::max(max_per, minimal_period_pow2(vec));
        }
        plan.rep_len = 2 * max_per;
        int stride_g = kN / plan.rep_len;
        plan.g_shift = static_cast<int>(std::countr_zero(static_cast<unsigned>(stride_g)));

        // Flatten terms & encode compressed plaintexts across limbs 0..level
        std::vector<int> h_offsets(plan.num_groups + 1, 0);
        std::vector<int> h_term_baby;
        std::vector<std::vector<std::complex<double>>> flat_diags;
        for (int gi = 0; gi < plan.num_groups; ++gi) {
            int g_rot = plan.giant_rots[gi];
            for (const auto& [b_rot, orig_d] : groups_map[g_rot]) {
                h_term_baby.push_back(brot_to_id[b_rot]);
                // Pre-rotate diagonal by -g_rot (mod n) for BSGS!
                const auto& src = M.diags.at(orig_d);
                std::vector<std::complex<double>> shifted(max_per);
                for (int i = 0; i < max_per; ++i) {
                    int idx = (i - g_rot) % n;
                    if (idx < 0) idx += n;
                    shifted[i] = src[idx];
                }
                flat_diags.push_back(std::move(shifted));
            }
            h_offsets[gi + 1] = static_cast<int>(h_term_baby.size());
        }
        plan.total_terms = static_cast<int>(h_term_baby.size());
        plan.d_group_offsets.upload(h_offsets);
        plan.d_term_baby.upload(h_term_baby);

        const int num_limbs = level + 1;
        std::vector<uint32_t> h_pt(
            static_cast<std::size_t>(num_limbs) * plan.total_terms * plan.rep_len,
            0u);

#pragma omp parallel for schedule(static)
        for (int t = 0; t < plan.total_terms; ++t) {
            std::vector<int64_t> poly;
            encode_periodic_slots_to_poly(poly, flat_diags[t], max_per, mat_scale);
            std::vector<uint32_t> ntt_buf(kN);
            for (int l = 0; l < num_limbs; ++l) {
                const auto& pc = ctx.ntts[l].pc;
                for (int i = 0; i < kN; ++i)
                    ntt_buf[i] = signed_i64_mod_p(poly[i], pc.p);
                ctx.ntts[l].forward(ntt_buf.data());
                // Sec 5.4: Store ONLY 1 representative per block of `stride_g` entries!
                uint32_t* dst =
                    h_pt.data() +
                    (static_cast<std::size_t>(l) * plan.total_terms + t) *
                        plan.rep_len;
                for (int r = 0; r < plan.rep_len; ++r) {
                    dst[r] = to_mont_host(ntt_buf[r * stride_g], pc);
                }
            }
        }
        plan.pt_comp.upload(h_pt);

        // Ensure all required rotation keys & upload pointer tables (Sec 5.3 Upload Hoisting!)
        std::vector<const uint32_t*> b_kptrs;
        std::vector<const uint16_t*> b_pptrs;
        for (int i = 1; i < plan.num_babies; ++i) {
            uint32_t k_auto = rot_to_k(plan.baby_rots[i]);
            b_kptrs.push_back(ensure_rot_key(k_auto, s_main_ntt, rng));
            b_pptrs.push_back(ctx.get_perm_ptr(k_auto));
        }
        plan.d_baby_key_ptrs.upload(b_kptrs);
        plan.d_baby_perm_ptrs.upload(b_pptrs);

        std::vector<const uint32_t*> g_kptrs;
        std::vector<const uint16_t*> g_pptrs;
        int g_start = plan.group0_is_zero ? 1 : 0;
        for (int i = g_start; i < plan.num_groups; ++i) {
            uint32_t k_auto = rot_to_k(plan.giant_rots[i]);
            g_kptrs.push_back(ensure_rot_key(k_auto, s_main_ntt, rng));
            g_pptrs.push_back(ctx.get_perm_ptr(k_auto));
        }
        plan.d_giant_key_ptrs.upload(g_kptrs);
        plan.d_giant_perm_ptrs.upload(g_pptrs);

        return plan;
    }

    // Execute ONE factored CtS or StC level (hoisted babies + compressed MAC +
    // hoisted giant accumulation + Sec 4.5 Fused ModDown + Rescale!)
    void run_linear_level(uint32_t* d_out, const uint32_t* d_in,
                          const LinearLevelPlan& plan,
                          cudaStream_t stream) const {
        const int l = plan.level;
        const int num_q = l + 1;
        const int num_ext = num_q + ctx.num_P;
        const int nd = ctx.active_digits[l];

        // 1. Place baby 0 (unrotated input) at slot 0 of d_babies
        {
            dim3 block(256);
            dim3 grid(kN / 256, 2, num_q);
            rns_copy_limbs_kernel<<<grid, block, 0, stream>>>(
                d_babies.ptr, d_in, 2, 0, 0, 2, 0, 0, plan.num_babies * 2);
        }

        // 2. Hoisted baby rotations (1 ModUp shared across ALL num_babies - 1 rotations!)
        const int nb_rot = plan.num_babies - 1;
        if (nb_rot > 0) {
            // Extract c1 -> d_coeff_tmp (single poly) -> ModUp -> d_ks_digits
            {
                dim3 block(256);
                dim3 grid(kN / 256, 1, num_q);
                rns_extract_comp_kernel<<<grid, block, 0, stream>>>(
                    d_Y_tmp.ptr, d_in, 1, 1, 0, 2, 1);
            }
            ctx.run_modup(d_ks_digits.ptr, d_Y_tmp.ptr, d_coeff_tmp.ptr, l, 1, 1,
                          stream);
            // Multi-key coalesced MAC -> d_ks_ext [num_ext][nb_rot * 2][kN]
            {
                dim3 block(256);
                dim3 grid((kN / 4) / 256, nb_rot, num_ext);
                rns_ks_mac_hoisted_kernel<<<grid, block, 0, stream>>>(
                    d_ks_ext.ptr, d_ks_digits.ptr, plan.d_baby_key_ptrs.ptr,
                    nb_rot, nd, ctx.beta, num_ext, ctx.d_ext_pids[l].ptr,
                    ctx.d_primes.ptr);
            }
            // ModDown by P for all nb_rot babies -> d_Y_tmp [num_q][nb_rot*2][kN]
            const int n_poly = nb_rot * 2;
            const uint32_t* P_src =
                d_ks_ext.ptr + static_cast<std::size_t>(num_q) * n_poly * kN;
            ctx.launch_ntt_inv(d_coeff_tmp.ptr, P_src, ctx.d_p_pids[0].ptr,
                               ctx.num_P, n_poly, n_poly, n_poly, stream);
            {
                dim3 block(256);
                dim3 grid(kN / 256, n_poly);
                rns_bconv_kernel<<<grid, block, 0, stream>>>(
                    d_Y_tmp.ptr, d_coeff_tmp.ptr, ctx.d_moddown_plan[l].ptr,
                    ctx.d_primes.ptr, n_poly, n_poly, n_poly);
            }
            ctx.launch_ntt_fwd(d_Y_tmp.ptr, d_Y_tmp.ptr, ctx.d_q_pids[l].ptr,
                               num_q, n_poly, n_poly, n_poly, stream);
            // Fused ModDown finish + Permute + Add c0 into d_babies[1..nb_rot]
            {
                dim3 block(256);
                dim3 grid(kN / 256, nb_rot, num_q);
                rns_hoisted_rot_finish_kernel<<<grid, block, 0, stream>>>(
                    d_babies.ptr, d_ks_ext.ptr, d_Y_tmp.ptr, d_in,
                    plan.d_baby_perm_ptrs.ptr, ctx.d_moddown_plan[l].ptr,
                    ctx.d_primes.ptr, nb_rot, n_poly, n_poly, 2,
                    plan.num_babies * 2, 1);
            }
        }

        // 3. Sec 5.4 Compressed BSGS Plaintext MAC -> d_groups [num_q][num_groups*2][kN]
        {
            dim3 block(256);
            dim3 grid(kN / 256, plan.num_groups, num_q);
            rns_bsgs_mac_compressed_kernel<<<grid, block, 0, stream>>>(
                d_groups.ptr, d_babies.ptr, plan.pt_comp.ptr,
                plan.d_group_offsets.ptr, plan.d_term_baby.ptr, plan.num_babies,
                plan.num_groups, plan.total_terms, plan.rep_len, plan.g_shift,
                ctx.d_q_pids[l].ptr, ctx.d_primes.ptr);
        }

        // 4. Giant rotations + Hoisted Extended-Basis Accumulation + Sec 4.5 Fused ModDown+Rescale!
        const int ng = plan.num_groups;
        if (ng == 1 && plan.group0_is_zero) {
            // Single unrotated group -> just standalone Rescale l -> l-1!
            ctx.run_rescale(d_out, d_groups.ptr, d_coeff_tmp.ptr, d_Y_tmp.ptr, l,
                            1, stream);
            return;
        }
        const int ng_rot = ng - 1;  // group0_is_zero is always true in our aligned BSGS
        if (ng_rot > 0) {
            // Extract c1 of groups 1..ng-1 -> ModUp -> paired-key KS MAC
            {
                dim3 block(256);
                dim3 grid(kN / 256, ng_rot, num_q);
                rns_extract_comp_kernel<<<grid, block, 0, stream>>>(
                    d_Y_tmp.ptr, d_groups.ptr, 1, ng_rot, 1, ng * 2, ng_rot);
            }
            ctx.run_modup(d_ks_digits.ptr, d_Y_tmp.ptr, d_coeff_tmp.ptr, l, ng_rot,
                          ng_rot, stream);
            {
                dim3 block(256);
                dim3 grid((kN / 4) / 256, ng_rot, num_ext);
                rns_ks_mac_paired_keys_kernel<<<grid, block, 0, stream>>>(
                    d_ks_ext.ptr, d_ks_digits.ptr, plan.d_giant_key_ptrs.ptr,
                    ng_rot, nd, ctx.beta, ctx.d_ext_pids[l].ptr, ctx.d_primes.ptr);
            }
        }
        // Accumulate group 0 * P + rotated groups 1..ng-1 into d_ct_alt (in Q_l * P)
        {
            dim3 block(256);
            dim3 grid(kN / 256, num_ext);
            rns_giant_accumulate_ext_kernel<<<grid, block, 0, stream>>>(
                d_ct_alt.ptr, d_groups.ptr, d_ks_ext.ptr,
                plan.d_giant_perm_ptrs.ptr, ng, num_q, ctx.d_P_mod_q[l].ptr,
                ctx.d_P_mod_q_q[l].ptr, ctx.d_ext_pids[l].ptr, ctx.d_primes.ptr);
        }
        // ONE SINGLE Sec 4.5 Fused ModDown + Rescale for the entire level!
        ctx.run_fused_moddown_rescale(d_out, d_ct_alt.ptr, d_coeff_tmp.ptr,
                                      d_Y_tmp.ptr, l, 1, stream);
    }

    // Helper: Rotate single ciphertext by k_auto (used for conj & extra fold rounds)
    void run_single_rotate(uint32_t* d_out, const uint32_t* d_in,
                           uint32_t k_auto, int level,
                           cudaStream_t stream) const {
        const int num_q = level + 1;
        const int num_ext = num_q + ctx.num_P;
        const int nd = ctx.active_digits[level];
        const uint32_t* kptr = d_rot_keys.at(k_auto).ptr;
        const uint16_t* pptr = ctx.d_perms.at(k_auto).ptr;

        {
            dim3 block(256);
            dim3 grid(kN / 256, 1, num_q);
            rns_extract_comp_kernel<<<grid, block, 0, stream>>>(
                d_Y_tmp.ptr, d_in, 1, 1, 0, 2, 1);
        }
        ctx.run_modup(d_ks_digits.ptr, d_Y_tmp.ptr, d_coeff_tmp.ptr, level, 1, 1,
                      stream);
        {
            dim3 block(256);
            dim3 grid((kN / 4) / 256, 1, num_ext);
            rns_ks_mac_batch_kernel<<<grid, block, 0, stream>>>(
                d_ks_ext.ptr, d_ks_digits.ptr, kptr, 1, nd, ctx.beta,
                ctx.d_ext_pids[level].ptr, ctx.d_primes.ptr);
        }
        // ModDown -> d_ct_alt (unpermuted), then permute + add permuted c0!
        ctx.run_moddown(d_ct_alt.ptr, d_ks_ext.ptr, nullptr, d_coeff_tmp.ptr,
                        d_Y_tmp.ptr, level, 1, stream);
        // Apply perm to d_ct_alt -> d_out, and add permuted d_in.c0 to d_out.c0
        {
            dim3 block(256);
            dim3 grid(kN / 256, 2, num_q);
            rns_apply_perm_kernel<<<grid, block, 0, stream>>>(
                d_out, d_ct_alt.ptr, pptr, 2, 2, 2);
        }
        {
            dim3 block(256);
            dim3 grid(kN / 256, 1, num_q);
            rns_apply_perm_kernel<<<grid, block, 0, stream>>>(
                d_Y_tmp.ptr, d_in, pptr, 1, 2, 1);
        }
        // Add d_Y_tmp (1 poly) to d_out.c0 (comp 0)
        // Quick reuse: copy d_out.c1? Or add in-place on comp 0 using a tiny loop?
        // Actually reuse rns_hoisted_rot_finish_kernel or add directly:
        // Wait: in d_out, comp 0 is at stride 2, d_Y_tmp is at stride 1. Let's use
        // rns_copy_limbs_kernel to zero comp 1 of d_ct_alt? Even simpler:
        // Put d_in.c0 into d_ct_alt BEFORE perm? YES!
        // Look: d_ct_alt has (ks0/P, ks1/P) BEFORE perm, and d_in has (c0, c1) BEFORE perm!
        // So adding (c0, 0) to d_ct_alt BEFORE perm, THEN applying perm ONCE gives (perm(ks0/P + c0), perm(ks1/P))!
        // Even better: pass `d_in`? No, d_in has c1 too, so don't add c1!
        // Let's do it cleanly: copy d_in.c0 to d_Y_tmp[0], zero d_Y_tmp[1]? Actually
        // we can just run rns_sub_scale_kernel or use a dedicated 1-line helper!
        // Wait: we already ran rns_apply_perm_kernel above into d_out and d_Y_tmp!
        // Let's simply do a clean ModDown + add c0 BEFORE perm!
        // Look at line above: replace the 2nd perm + add with adding c0 in run_moddown?
        // No, let's check: d_out currently has (perm(ks0/P), perm(ks1/P)), and d_Y_tmp has perm(c0).
        // Copy d_Y_tmp to d_ct_alt[comp 0] and zero d_ct_alt[comp 1] -> rns_ct_addsub!
        CuSafeCall(cudaMemsetAsync(d_ct_alt.ptr, 0,
                                   static_cast<std::size_t>(num_q) * 2 * kN *
                                       sizeof(uint32_t),
                                   stream));
        {
            dim3 block(256);
            dim3 grid(kN / 256, 1, num_q);
            rns_copy_limbs_kernel<<<grid, block, 0, stream>>>(
                d_ct_alt.ptr, d_Y_tmp.ptr, 1, 0, 0, 1, 0, 0, 2);
        }
        {
            dim3 block(256);
            dim3 grid(kN / 256, num_q);
            rns_ct_addsub_kernel<<<grid, block, 0, stream>>>(
                d_out, d_out, d_ct_alt.ptr, 0, ctx.d_q_pids[level].ptr,
                ctx.d_primes.ptr);
        }
    }

    // Sec 4.5 Fused Relin + Rescale: takes unrelinearized (d01, d2) at level l
    // -> relinearizes d2 + adds d01*P in Q_l*P -> ONE Fused ModDown+Rescale -> level l-1!
    void run_relin_rs(uint32_t* d_out, const uint32_t* d_d01,
                      const uint32_t* d_d2, int level,
                      cudaStream_t stream) const {
        const int num_q = level + 1;
        const int num_ext = num_q + ctx.num_P;
        const int nd = ctx.active_digits[level];
        ctx.run_modup(d_ks_digits.ptr, d_d2, d_coeff_tmp.ptr, level, 1, 1, stream);
        {
            dim3 block(256);
            dim3 grid((kN / 4) / 256, 1, num_ext);
            rns_ks_mac_batch_kernel<<<grid, block, 0, stream>>>(
                d_ks_ext.ptr, d_ks_digits.ptr, d_relin_key.ptr, 1, nd, ctx.beta,
                ctx.d_ext_pids[level].ptr, ctx.d_primes.ptr);
        }
        {
            dim3 block(256);
            dim3 grid(kN / 256, 1, num_ext);
            rns_relin_add_base_ext_kernel<<<grid, block, 0, stream>>>(
                d_ks_ext.ptr, d_d01, 1, num_q, ctx.d_P_mod_q[level].ptr,
                ctx.d_P_mod_q_q[level].ptr, ctx.d_ext_pids[level].ptr,
                ctx.d_primes.ptr);
        }
        ctx.run_fused_moddown_rescale(d_out, d_ks_ext.ptr, d_coeff_tmp.ptr,
                                      d_Y_tmp.ptr, level, 1, stream);
    }

    // Fast 1-bit Even-Cosine EvalExp (Section 3 Algorithm 2 + Section 4.5 Fused RelinRS!)
    // Evaluates cos(2*pi*x) on [-17, 17] in 8 levels (10 muls, 9 fused RelinRS)!
    void run_eval_cos1(uint32_t* d_out, const uint32_t* d_in_t,
                       cudaStream_t stream) const {
        const auto& P = eval_cos1;
        int l0 = P.start_level;

        // 1. u = RelinRS(2*t^2 - 1) -> d_ps_B[0] at l1 = l0 - 1
        {
            dim3 block(256);
            dim3 grid(kN / 256, l0 + 1);
            rns_tensor_mul_kernel<<<grid, block, 0, stream>>>(
                d_ps_d01_a.ptr, d_ps_d2_a.ptr, d_in_t, d_in_t, nullptr, nullptr,
                1, P.d_c_u.ptr, nullptr, ctx.d_q_pids[l0].ptr, ctx.d_primes.ptr);
        }
        run_relin_rs(d_ps_B[0].ptr, d_ps_d01_a.ptr, d_ps_d2_a.ptr, l0, stream);
        int l1 = l0 - 1;

        // 2. B2 = RelinRS(2*u^2 - 1) -> d_ps_B[1] at l2 = l1 - 1
        {
            dim3 block(256);
            dim3 grid(kN / 256, l1 + 1);
            rns_tensor_mul_kernel<<<grid, block, 0, stream>>>(
                d_ps_d01_a.ptr, d_ps_d2_a.ptr, d_ps_B[0].ptr, d_ps_B[0].ptr,
                nullptr, nullptr, 1, P.d_c_b2.ptr, nullptr, ctx.d_q_pids[l1].ptr,
                ctx.d_primes.ptr);
        }
        run_relin_rs(d_ps_B[1].ptr, d_ps_d01_a.ptr, d_ps_d2_a.ptr, l1, stream);
        int l2 = l1 - 1;

        // 3. B3 = RelinRS(2*u*B2 - s2*u) -> d_ps_B[2] at l3 = l2 - 1
        {
            dim3 block(256);
            dim3 grid(kN / 256, l2 + 1);
            rns_ct_scalar_mul_kernel<<<grid, block, 0, stream>>>(
                d_ps_tmp0.ptr, d_ps_B[0].ptr, P.d_s_u_to_b2.ptr,
                P.d_s_u_to_b2_q.ptr, nullptr, ctx.d_q_pids[l2].ptr,
                ctx.d_primes.ptr);
            rns_tensor_mul_kernel<<<grid, block, 0, stream>>>(
                d_ps_d01_a.ptr, d_ps_d2_a.ptr, d_ps_B[0].ptr, d_ps_B[1].ptr,
                nullptr, nullptr, 1, nullptr, d_ps_tmp0.ptr, ctx.d_q_pids[l2].ptr,
                ctx.d_primes.ptr);
        }
        run_relin_rs(d_ps_B[2].ptr, d_ps_d01_a.ptr, d_ps_d2_a.ptr, l2, stream);

        // 4. B4 = RelinRS(2*B2^2 - 1) -> d_ps_B[3] at l3 = l2 - 1
        {
            dim3 block(256);
            dim3 grid(kN / 256, l2 + 1);
            rns_tensor_mul_kernel<<<grid, block, 0, stream>>>(
                d_ps_d01_a.ptr, d_ps_d2_a.ptr, d_ps_B[1].ptr, d_ps_B[1].ptr,
                nullptr, nullptr, 1, P.d_c_b4.ptr, nullptr, ctx.d_q_pids[l2].ptr,
                ctx.d_primes.ptr);
        }
        run_relin_rs(d_ps_B[3].ptr, d_ps_d01_a.ptr, d_ps_d2_a.ptr, l2, stream);
        int l3 = l2 - 1;

        // 5. T8 = RelinRS(2*B4^2 - 1) -> d_ps_B8 at l4 = l3 - 1
        {
            dim3 block(256);
            dim3 grid(kN / 256, l3 + 1);
            rns_tensor_mul_kernel<<<grid, block, 0, stream>>>(
                d_ps_d01_a.ptr, d_ps_d2_a.ptr, d_ps_B[3].ptr, d_ps_B[3].ptr,
                nullptr, nullptr, 1, P.d_c_t8.ptr, nullptr, ctx.d_q_pids[l3].ptr,
                ctx.d_primes.ptr);
        }
        run_relin_rs(d_ps_B8.ptr, d_ps_d01_a.ptr, d_ps_d2_a.ptr, l3, stream);
        int l4 = l3 - 1;

        // 6. Sec 3.2 Batched Leaf Pass: evaluates ALL 3 leaves (fq, fsq, fss) in ONE kernel!
        {
            dim3 block(256);
            dim3 grid(kN / 256, l3 + 1);
            rns_ps_batched_leaves_real_kernel<<<grid, block, 0, stream>>>(
                d_ps_leaf_ptrs.ptr, P.d_leaf_limbs.ptr, d_ps_basis_ptrs.ptr,
                P.d_leaf_weights_mont.ptr, P.d_leaf_bias_mod.ptr, 3, 4, l3 + 1,
                ctx.d_q_pids[l3].ptr, ctx.d_primes.ptr);
        }
        // Rescale leaf 0 (fq) and leaf 1 (fsq) from l3 -> l4 (leaf 2 fss needs NO rescale!)
        ctx.run_rescale(d_ps_tmp0.ptr, d_ps_leaves[0].ptr, d_coeff_tmp.ptr,
                        d_Y_tmp.ptr, l3, 1, stream);
        ctx.run_rescale(d_ps_tmp1.ptr, d_ps_leaves[1].ptr, d_coeff_tmp.ptr,
                        d_Y_tmp.ptr, l3, 1, stream);

        // 7. Root combination at l4 (UNRELINEARIZED!):
        //    (d01_a, d2_a) = fq * T8 + fss
        //    (d01_b, d2_b) = fsq * B4 (tower dropped to l4) + (d01_a, d2_a)
        //    ONE SINGLE Fused Relin+Rescale -> l5 = l4 - 1!
        {
            dim3 block(256);
            dim3 grid(kN / 256, l4 + 1);
            rns_tensor_mul_kernel<<<grid, block, 0, stream>>>(
                d_ps_d01_a.ptr, d_ps_d2_a.ptr, d_ps_tmp0.ptr, d_ps_B8.ptr,
                d_ps_leaves[2].ptr, nullptr, 0, nullptr, nullptr,
                ctx.d_q_pids[l4].ptr, ctx.d_primes.ptr);
            rns_tensor_mul_kernel<<<grid, block, 0, stream>>>(
                d_ps_d01_b.ptr, d_ps_d2_b.ptr, d_ps_tmp1.ptr, d_ps_B[3].ptr,
                d_ps_d01_a.ptr, d_ps_d2_a.ptr, 0, nullptr, nullptr,
                ctx.d_q_pids[l4].ptr, ctx.d_primes.ptr);
        }
        uint32_t* cur_ct = d_ps_tmp0.ptr;
        uint32_t* nxt_ct = d_ps_tmp1.ptr;
        run_relin_rs(cur_ct, d_ps_d01_b.ptr, d_ps_d2_b.ptr, l4, stream);
        int cur_l = l4 - 1;

        // 8. 3 double-angle squarings: c <- RelinRS(2*c^2 - 1)
        for (int sq = 0; sq < EvenCos1BitPlan::kSquarings; ++sq) {
            dim3 block(256);
            dim3 grid(kN / 256, cur_l + 1);
            rns_tensor_mul_kernel<<<grid, block, 0, stream>>>(
                d_ps_d01_a.ptr, d_ps_d2_a.ptr, cur_ct, cur_ct, nullptr, nullptr,
                1, P.d_da_one[sq].ptr, nullptr, ctx.d_q_pids[cur_l].ptr,
                ctx.d_primes.ptr);
            uint32_t* dst = (sq == EvenCos1BitPlan::kSquarings - 1) ? d_out : nxt_ct;
            run_relin_rs(dst, d_ps_d01_a.ptr, d_ps_d2_a.ptr, cur_l, stream);
            std::swap(cur_ct, nxt_ct);
            cur_l -= 1;
        }
    }

    // General Complex EvalExp (Algorithm 2, deg 24, k=4, mu=3 -> 5 levels + 3 squarings)
    // + Deg-3 Complex Power-Basis EvalLUT (2 levels) for 2-bit arbitrary LUTs!
    void run_eval_complex_lut2(uint32_t* d_out, const uint32_t* d_in_t,
                               cudaStream_t stream) const {
        const auto& P = eval_cexp;
        int l0 = P.start_level;

        // Copy T1 = d_in_t -> d_ps_B[0]
        {
            dim3 block(256);
            dim3 grid(kN / 256, 2, l0 + 1);
            rns_copy_limbs_kernel<<<grid, block, 0, stream>>>(
                d_ps_B[0].ptr, d_in_t, 2, 0, 0, 2, 0, 0, 2);
        }
        // T2 = RelinRS(2*T1^2 - 1) -> d_ps_B[1] at l1
        {
            dim3 block(256);
            dim3 grid(kN / 256, l0 + 1);
            rns_tensor_mul_kernel<<<grid, block, 0, stream>>>(
                d_ps_d01_a.ptr, d_ps_d2_a.ptr, d_ps_B[0].ptr, d_ps_B[0].ptr,
                nullptr, nullptr, 1, P.d_c_b2.ptr, nullptr, ctx.d_q_pids[l0].ptr,
                ctx.d_primes.ptr);
        }
        run_relin_rs(d_ps_B[1].ptr, d_ps_d01_a.ptr, d_ps_d2_a.ptr, l0, stream);
        int l1 = l0 - 1;

        // T3 = RelinRS(2*T1*T2 - s2*T1) -> d_ps_B[2] at l2
        {
            dim3 block(256);
            dim3 grid(kN / 256, l1 + 1);
            rns_ct_scalar_mul_kernel<<<grid, block, 0, stream>>>(
                d_ps_tmp0.ptr, d_ps_B[0].ptr, P.d_s_t1_b2.ptr, P.d_s_t1_b2_q.ptr,
                nullptr, ctx.d_q_pids[l1].ptr, ctx.d_primes.ptr);
            rns_tensor_mul_kernel<<<grid, block, 0, stream>>>(
                d_ps_d01_a.ptr, d_ps_d2_a.ptr, d_ps_B[0].ptr, d_ps_B[1].ptr,
                nullptr, nullptr, 1, nullptr, d_ps_tmp0.ptr, ctx.d_q_pids[l1].ptr,
                ctx.d_primes.ptr);
        }
        run_relin_rs(d_ps_B[2].ptr, d_ps_d01_a.ptr, d_ps_d2_a.ptr, l1, stream);

        // T4 = RelinRS(2*T2^2 - 1) -> d_ps_B[3] at l2
        {
            dim3 block(256);
            dim3 grid(kN / 256, l1 + 1);
            rns_tensor_mul_kernel<<<grid, block, 0, stream>>>(
                d_ps_d01_a.ptr, d_ps_d2_a.ptr, d_ps_B[1].ptr, d_ps_B[1].ptr,
                nullptr, nullptr, 1, P.d_c_b4.ptr, nullptr, ctx.d_q_pids[l1].ptr,
                ctx.d_primes.ptr);
        }
        run_relin_rs(d_ps_B[3].ptr, d_ps_d01_a.ptr, d_ps_d2_a.ptr, l1, stream);
        int l2 = l1 - 1;

        // T8_bar = Relin(2*T4^2 - 1) (unrescaled at l2!), T8 = RS(T8_bar) -> l3
        {
            dim3 block(256);
            dim3 grid(kN / 256, l2 + 1);
            rns_tensor_mul_kernel<<<grid, block, 0, stream>>>(
                d_ps_d01_a.ptr, d_ps_d2_a.ptr, d_ps_B[3].ptr, d_ps_B[3].ptr,
                nullptr, nullptr, 1, P.d_c_b8.ptr, nullptr, ctx.d_q_pids[l2].ptr,
                ctx.d_primes.ptr);
        }
        // Relin without rescale -> d_ps_B8_bar at l2
        {
            const int num_q = l2 + 1, num_ext = num_q + ctx.num_P;
            const int nd = ctx.active_digits[l2];
            ctx.run_modup(d_ks_digits.ptr, d_ps_d2_a.ptr, d_coeff_tmp.ptr, l2, 1,
                          1, stream);
            dim3 block(256);
            dim3 grid((kN / 4) / 256, 1, num_ext);
            rns_ks_mac_batch_kernel<<<grid, block, 0, stream>>>(
                d_ks_ext.ptr, d_ks_digits.ptr, d_relin_key.ptr, 1, nd, ctx.beta,
                ctx.d_ext_pids[l2].ptr, ctx.d_primes.ptr);
            ctx.run_moddown(d_ps_B8_bar.ptr, d_ks_ext.ptr, d_ps_d01_a.ptr,
                            d_coeff_tmp.ptr, d_Y_tmp.ptr, l2, 1, stream);
        }
        ctx.run_rescale(d_ps_B8.ptr, d_ps_B8_bar.ptr, d_coeff_tmp.ptr, d_Y_tmp.ptr,
                        l2, 1, stream);
        int l3 = l2 - 1;

        // T12 = RelinRS(2*T4*T8 - s8*T4) -> d_ps_B12 at l4
        {
            dim3 block(256);
            dim3 grid(kN / 256, l3 + 1);
            rns_ct_scalar_mul_kernel<<<grid, block, 0, stream>>>(
                d_ps_tmp0.ptr, d_ps_B[3].ptr, P.d_s_b4_b8.ptr, P.d_s_b4_b8_q.ptr,
                nullptr, ctx.d_q_pids[l3].ptr, ctx.d_primes.ptr);
            rns_tensor_mul_kernel<<<grid, block, 0, stream>>>(
                d_ps_d01_a.ptr, d_ps_d2_a.ptr, d_ps_B[3].ptr, d_ps_B8.ptr,
                nullptr, nullptr, 1, nullptr, d_ps_tmp0.ptr, ctx.d_q_pids[l3].ptr,
                ctx.d_primes.ptr);
        }
        run_relin_rs(d_ps_B12.ptr, d_ps_d01_a.ptr, d_ps_d2_a.ptr, l3, stream);

        // T16_bar = Relin(2*T8^2 - 1) (unrescaled at l3!), T16 = RS(T16_bar) -> l4
        {
            dim3 block(256);
            dim3 grid(kN / 256, l3 + 1);
            rns_tensor_mul_kernel<<<grid, block, 0, stream>>>(
                d_ps_d01_a.ptr, d_ps_d2_a.ptr, d_ps_B8.ptr, d_ps_B8.ptr, nullptr,
                nullptr, 1, P.d_c_b16.ptr, nullptr, ctx.d_q_pids[l3].ptr,
                ctx.d_primes.ptr);
        }
        {
            const int num_q = l3 + 1, num_ext = num_q + ctx.num_P;
            const int nd = ctx.active_digits[l3];
            ctx.run_modup(d_ks_digits.ptr, d_ps_d2_a.ptr, d_coeff_tmp.ptr, l3, 1,
                          1, stream);
            dim3 block(256);
            dim3 grid((kN / 4) / 256, 1, num_ext);
            rns_ks_mac_batch_kernel<<<grid, block, 0, stream>>>(
                d_ks_ext.ptr, d_ks_digits.ptr, d_relin_key.ptr, 1, nd, ctx.beta,
                ctx.d_ext_pids[l3].ptr, ctx.d_primes.ptr);
            ctx.run_moddown(d_ps_B16_bar.ptr, d_ks_ext.ptr, d_ps_d01_a.ptr,
                            d_coeff_tmp.ptr, d_Y_tmp.ptr, l3, 1, stream);
        }
        ctx.run_rescale(d_ps_B16.ptr, d_ps_B16_bar.ptr, d_coeff_tmp.ptr,
                        d_Y_tmp.ptr, l3, 1, stream);
        int l4 = l3 - 1;

        // Sec 3.2 Batched Complex Leaf Pass: ALL 7 leaves in ONE kernel!
        {
            dim3 block(256);
            dim3 grid(kN / 256, l2 + 1);
            rns_ps_batched_leaves_complex_kernel<<<grid, block, 0, stream>>>(
                d_ps_leaf_ptrs.ptr, P.d_leaf_limbs.ptr, d_ps_basis_ptrs.ptr,
                P.d_w_re_mont.ptr, P.d_w_im_mont.ptr, P.d_b_re.ptr, P.d_b_im.ptr,
                ctx.d_ntt_i_mont.ptr, 7, 4, l2 + 1, ctx.d_q_pids[l2].ptr,
                ctx.d_primes.ptr);
        }

        // Replay fq_node at l3 -> RelinRS -> fq at l4:
        //   vc_q = RS(fc_q(1) + B8_bar) -> l3; vq_q = RS(fq_q(2)) -> l3
        {
            dim3 block(256);
            dim3 grid(kN / 256, l2 + 1);
            rns_ct_addsub_kernel<<<grid, block, 0, stream>>>(
                d_ps_leaves[1].ptr, d_ps_leaves[1].ptr, d_ps_B8_bar.ptr, 0,
                ctx.d_q_pids[l2].ptr, ctx.d_primes.ptr);
        }
        ctx.run_rescale(d_ps_tmp0.ptr, d_ps_leaves[1].ptr, d_coeff_tmp.ptr,
                        d_Y_tmp.ptr, l2, 1, stream);
        ctx.run_rescale(d_ps_tmp1.ptr, d_ps_leaves[2].ptr, d_coeff_tmp.ptr,
                        d_Y_tmp.ptr, l2, 1, stream);
        {
            dim3 block(256);
            dim3 grid(kN / 256, l3 + 1);
            rns_tensor_mul_kernel<<<grid, block, 0, stream>>>(
                d_ps_d01_a.ptr, d_ps_d2_a.ptr, d_ps_tmp0.ptr, d_ps_tmp1.ptr,
                d_ps_leaves[3].ptr, nullptr, 0, nullptr, nullptr,
                ctx.d_q_pids[l3].ptr, ctx.d_primes.ptr);
        }
        // fq -> d_ps_leaves[3] (reuse buffer at l4!)
        run_relin_rs(d_ps_leaves[3].ptr, d_ps_d01_a.ptr, d_ps_d2_a.ptr, l3,
                     stream);

        // Replay fs_node at l4 (UNRELINEARIZED!):
        //   vc_s = RS(fc_s(4) + B8_bar) -> l3 (drop to l4); vq_s = RS(fq_s(5)) -> l4
        {
            dim3 block(256);
            dim3 grid(kN / 256, l2 + 1);
            rns_ct_addsub_kernel<<<grid, block, 0, stream>>>(
                d_ps_leaves[4].ptr, d_ps_leaves[4].ptr, d_ps_B8_bar.ptr, 0,
                ctx.d_q_pids[l2].ptr, ctx.d_primes.ptr);
        }
        ctx.run_rescale(d_ps_tmp0.ptr, d_ps_leaves[4].ptr, d_coeff_tmp.ptr,
                        d_Y_tmp.ptr, l2, 1, stream);
        ctx.run_rescale(d_ps_tmp1.ptr, d_ps_leaves[5].ptr, d_coeff_tmp.ptr,
                        d_Y_tmp.ptr, l3, 1, stream);
        // (d01_a, d2_a) = vc_s * vq_s + fs_s(6) at l4!
        {
            dim3 block(256);
            dim3 grid(kN / 256, l4 + 1);
            rns_tensor_mul_kernel<<<grid, block, 0, stream>>>(
                d_ps_d01_a.ptr, d_ps_d2_a.ptr, d_ps_tmp0.ptr, d_ps_tmp1.ptr,
                d_ps_leaves[6].ptr, nullptr, 0, nullptr, nullptr,
                ctx.d_q_pids[l4].ptr, ctx.d_primes.ptr);
        }

        // Root at l4: vc_root = RS(fc_root(0) + B16_bar) -> l4
        {
            dim3 block(256);
            dim3 grid(kN / 256, l3 + 1);
            rns_ct_addsub_kernel<<<grid, block, 0, stream>>>(
                d_ps_leaves[0].ptr, d_ps_leaves[0].ptr, d_ps_B16_bar.ptr, 0,
                ctx.d_q_pids[l3].ptr, ctx.d_primes.ptr);
        }
        ctx.run_rescale(d_ps_tmp0.ptr, d_ps_leaves[0].ptr, d_coeff_tmp.ptr,
                        d_Y_tmp.ptr, l3, 1, stream);
        // (d01_b, d2_b) = vc_root * fq + (d01_a, d2_a) at l4
        {
            dim3 block(256);
            dim3 grid(kN / 256, l4 + 1);
            rns_tensor_mul_kernel<<<grid, block, 0, stream>>>(
                d_ps_d01_b.ptr, d_ps_d2_b.ptr, d_ps_tmp0.ptr, d_ps_leaves[3].ptr,
                d_ps_d01_a.ptr, d_ps_d2_a.ptr, 0, nullptr, nullptr,
                ctx.d_q_pids[l4].ptr, ctx.d_primes.ptr);
            // Subtract B28_bar + s16*B12 = 2*B12*B16 - s_b4*B4 + s16*B12 from (d01_b, d2_b)!
            // Equivalently: 2*(-B12)*B16 - (s16*B12 - s_b4*B4) + (d01_b, d2_b)!
            rns_ct_scalar_mul_kernel<<<grid, block, 0, stream>>>(
                d_ps_tmp0.ptr, d_ps_B[3].ptr, P.d_s_b12_b16.ptr,
                P.d_s_b12_b16_q.ptr, nullptr, ctx.d_q_pids[l4].ptr,
                ctx.d_primes.ptr);
            rns_ct_scalar_mul_kernel<<<grid, block, 0, stream>>>(
                d_ps_tmp1.ptr, d_ps_B12.ptr, d_s16_mod.ptr, d_s16_mod_q.ptr,
                nullptr, ctx.d_q_pids[l4].ptr, ctx.d_primes.ptr);
            // d_ps_tmp0 = s16*B12 - s_b4*B4
            rns_ct_addsub_kernel<<<grid, block, 0, stream>>>(
                d_ps_tmp0.ptr, d_ps_tmp1.ptr, d_ps_tmp0.ptr, 1,
                ctx.d_q_pids[l4].ptr, ctx.d_primes.ptr);
            // d_ps_leaves[0] = -B12 (0 - B12)
            CuSafeCall(cudaMemsetAsync(d_ps_leaves[0].ptr, 0,
                                       static_cast<std::size_t>(l4 + 1) * 2 * kN *
                                           sizeof(uint32_t),
                                       stream));
            rns_ct_addsub_kernel<<<grid, block, 0, stream>>>(
                d_ps_leaves[0].ptr, d_ps_leaves[0].ptr, d_ps_B12.ptr, 1,
                ctx.d_q_pids[l4].ptr, ctx.d_primes.ptr);
            // (d01_c, d2_c) = 2*(-B12)*B16 - (s16*B12 - s_b4*B4) + (d01_b, d2_b)
            rns_tensor_mul_kernel<<<grid, block, 0, stream>>>(
                d_ps_d01_c.ptr, d_ps_d2_c.ptr, d_ps_leaves[0].ptr, d_ps_B16.ptr,
                d_ps_d01_b.ptr, d_ps_d2_b.ptr, 1, nullptr, d_ps_tmp0.ptr,
                ctx.d_q_pids[l4].ptr, ctx.d_primes.ptr);
        }
        uint32_t* cur_ct = d_ps_tmp0.ptr;
        uint32_t* nxt_ct = d_ps_tmp1.ptr;
        run_relin_rs(cur_ct, d_ps_d01_c.ptr, d_ps_d2_c.ptr, l4, stream);
        int cur_l = l4 - 1;

        // 3 complex squarings: z <- RelinRS(z^2) -> cur_l = l4 - 1 - 3!
        for (int sq = 0; sq < ComplexAlg2ExpPlan::kSquarings; ++sq) {
            dim3 block(256);
            dim3 grid(kN / 256, cur_l + 1);
            rns_tensor_mul_kernel<<<grid, block, 0, stream>>>(
                d_ps_d01_a.ptr, d_ps_d2_a.ptr, cur_ct, cur_ct, nullptr, nullptr,
                0, nullptr, nullptr, ctx.d_q_pids[cur_l].ptr, ctx.d_primes.ptr);
            run_relin_rs(nxt_ct, d_ps_d01_a.ptr, d_ps_d2_a.ptr, cur_l, stream);
            std::swap(cur_ct, nxt_ct);
            cur_l -= 1;
        }

        // Now cur_ct holds z = exp(2*pi*i*x) at level `cur_l`!
        // Evaluate degree-3 AKP Hermite LUT: (c3*z + c2)*z^2 + (c1*z + c0) (2 levels!)
        const auto& L3 = eval_lut;
        // Copy z -> d_ps_B[0]
        {
            dim3 block(256);
            dim3 grid(kN / 256, 2, cur_l + 1);
            rns_copy_limbs_kernel<<<grid, block, 0, stream>>>(
                d_ps_B[0].ptr, cur_ct, 2, 0, 0, 2, 0, 0, 2);
        }
        // z2 = RelinRS(z^2) -> d_ps_B[1] at cur_l - 1
        {
            dim3 block(256);
            dim3 grid(kN / 256, cur_l + 1);
            rns_tensor_mul_kernel<<<grid, block, 0, stream>>>(
                d_ps_d01_a.ptr, d_ps_d2_a.ptr, d_ps_B[0].ptr, d_ps_B[0].ptr,
                nullptr, nullptr, 0, nullptr, nullptr, ctx.d_q_pids[cur_l].ptr,
                ctx.d_primes.ptr);
        }
        run_relin_rs(d_ps_B[1].ptr, d_ps_d01_a.ptr, d_ps_d2_a.ptr, cur_l, stream);
        int lut_l1 = cur_l - 1;

        // Batched complex leaves (2 leaves: c3*z+c2 at cur_l, c1*z+c0 at lut_l1)
        {
            dim3 block(256);
            dim3 grid(kN / 256, cur_l + 1);
            rns_ps_batched_leaves_complex_kernel<<<grid, block, 0, stream>>>(
                d_ps_leaf_ptrs.ptr, L3.d_leaf_limbs.ptr, d_ps_basis_ptrs.ptr,
                L3.d_w_re_mont.ptr, L3.d_w_im_mont.ptr, L3.d_b_re.ptr,
                L3.d_b_im.ptr, ctx.d_ntt_i_mont.ptr, 2, 1, cur_l + 1,
                ctx.d_q_pids[cur_l].ptr, ctx.d_primes.ptr);
        }
        ctx.run_rescale(d_ps_tmp0.ptr, d_ps_leaves[0].ptr, d_coeff_tmp.ptr,
                        d_Y_tmp.ptr, cur_l, 1, stream);
        {
            dim3 block(256);
            dim3 grid(kN / 256, lut_l1 + 1);
            rns_tensor_mul_kernel<<<grid, block, 0, stream>>>(
                d_ps_d01_a.ptr, d_ps_d2_a.ptr, d_ps_tmp0.ptr, d_ps_B[1].ptr,
                d_ps_leaves[1].ptr, nullptr, 0, nullptr, nullptr,
                ctx.d_q_pids[lut_l1].ptr, ctx.d_primes.ptr);
        }
        // RelinRS -> cur_ct at lut_l1 - 1
        run_relin_rs(d_ps_tmp0.ptr, d_ps_d01_a.ptr, d_ps_d2_a.ptr, lut_l1, stream);
        int out_l = lut_l1 - 1;
        // Take real part: d_out = tmp0 + conj(tmp0) (factor 1/2 folded into StC!)
        run_single_rotate(d_ps_tmp1.ptr, d_ps_tmp0.ptr, 2u * kN - 1u, out_l,
                          stream);
        {
            dim3 block(256);
            dim3 grid(kN / 256, out_l + 1);
            rns_ct_addsub_kernel<<<grid, block, 0, stream>>>(
                d_out, d_ps_tmp0.ptr, d_ps_tmp1.ptr, 0, ctx.d_q_pids[out_l].ptr,
                ctx.d_primes.ptr);
        }
    }

    // Core device-resident bootstrapping pipeline (zero dynamic allocs -> CUDA Graph ready!)
    void runPipelineCore(uint32_t* d_out_q0_dst, const uint32_t* d_in_q0_src,
                         CKKSRns32Timings* timings, cudaStream_t stream) const {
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

        // Step 0: Switch main secret s -> sparse secret s' at q0 (1 prime, ~0.04 ms!)
        {
            const auto& pc0 = ctx.ntts[0].pc;
            rns_q0_tosparse_decomp_fwd_kernel<<<kToSparseRows, 1024,
                                                kN * sizeof(uint32_t), stream>>>(
                d_ts_digits.ptr, d_in_q0_src + kN, pc0.p, pc0.p2,
                ctx.d_fwd_w2.ptr);
            rns_q0_tosparse_mac_kernel<<<(kN / 4) / 256, 256, 0, stream>>>(
                d_ts_ks.ptr, d_ts_digits.ptr, d_tosparse_ksk.ptr, pc0);
            ctx.launch_ntt_inv(d_ts_ks.ptr, d_ts_ks.ptr, ctx.d_q_pids[0].ptr, 1,
                               2, 2, 2, stream);
            rns_q0_add_c0_kernel<<<kN / 256, 256, 0, stream>>>(
                d_sparse_q0.ptr, d_ts_ks.ptr, d_in_q0_src, pc0.p);
        }

        // Step 1: Sec 4.1 & 5.2 OverModRaise + Fused Switch-Back + Partial Sum!
        const int num_qL = ctx.L + 1;
        const int num_qla = num_qL + ctx.num_A;
        const int num_ext = num_qL + ctx.num_P;
        {
            // Lift (c0, c1) from q0 to all primes of Q_L * P
            dim3 block(256);
            dim3 grid(kN / 256, 2);
            rns_modraise_lift_kernel<<<grid, block, 0, stream>>>(
                d_omr_lifted.ptr, d_sparse_q0.ptr, 0, ctx.d_ext_pids[ctx.L].ptr,
                num_ext, ctx.d_primes.ptr);
            ctx.launch_ntt_fwd(d_omr_lifted.ptr, d_omr_lifted.ptr,
                               ctx.d_ext_pids[ctx.L].ptr, num_ext, 2, 2, 2,
                               stream);
            // Extract c0 -> d_omr_c0 [num_qla][kN], c1 -> d_omr_c1 [num_ext][kN]
            {
                dim3 g0(kN / 256, 1, num_qla);
                rns_extract_comp_kernel<<<g0, block, 0, stream>>>(
                    d_omr_c0.ptr, d_omr_lifted.ptr, 0, 1, 0, 2, 1);
                dim3 g1(kN / 256, 1, num_ext);
                rns_extract_comp_kernel<<<g1, block, 0, stream>>>(
                    d_omr_c1.ptr, d_omr_lifted.ptr, 1, 1, 0, 2, 1);
            }
            // Kernel 1 (Sec 5.2): sum_{i=0}^{T-1} c1[perm_i] * tilde_ksk_i over Q_L * P
            {
                dim3 g(kN / 256, num_ext);
                rns_overmodraise_kernel1<<<g, block, 0, stream>>>(
                    d_ks_ext.ptr, d_omr_c1.ptr, d_omr_ksk_ptrs.ptr,
                    d_omr_perm_ptrs.ptr, omr_T, ctx.d_ext_pids[ctx.L].ptr,
                    ctx.d_primes.ptr);
            }
            // Single ModDown by P' (1 prime p_2!) mapping Q_L*P -> Q_L*A
            const int num_pp = ctx.num_P - ctx.num_A;
            const uint32_t* pp_src =
                d_ks_ext.ptr + static_cast<std::size_t>(num_qla) * 2 * kN;
            ctx.launch_ntt_inv(d_coeff_tmp.ptr, pp_src, ctx.d_pprime_pids.ptr,
                               num_pp, 2, 2, 2, stream);
            {
                dim3 g(kN / 256, 2);
                rns_bconv_kernel<<<g, block, 0, stream>>>(
                    d_Y_tmp.ptr, d_coeff_tmp.ptr, ctx.d_pprime_md_plan.ptr,
                    ctx.d_primes.ptr, 2, 2, 2);
            }
            ctx.launch_ntt_fwd(d_Y_tmp.ptr, d_Y_tmp.ptr, ctx.d_qla_pids.ptr,
                               num_qla, 2, 2, 2, stream);
            // Kernel 2 (Sec 5.2): finish P' ModDown + add sum c0[perm_i] + mul by C = round(c*A)!
            {
                dim3 g(kN / 256, num_qla);
                rns_overmodraise_kernel2<<<g, block, 0, stream>>>(
                    d_omr_lifted.ptr, d_ks_ext.ptr, d_Y_tmp.ptr, d_omr_c0.ptr,
                    d_omr_perm_ptrs.ptr, omr_T, ctx.d_pprime_md_plan.ptr,
                    d_omr_C_mod.ptr, d_omr_C_mod_q.ptr, ctx.d_primes.ptr);
            }
            // Single ModDown by A = p_0 * p_1 mapping Q_L*A -> Q_L (level L, 0 levels spent!)
            const uint32_t* A_src =
                d_omr_lifted.ptr + static_cast<std::size_t>(num_qL) * 2 * kN;
            ctx.launch_ntt_inv(d_coeff_tmp.ptr, A_src, ctx.d_A_pids.ptr,
                               ctx.num_A, 2, 2, 2, stream);
            {
                dim3 g(kN / 256, 2);
                rns_bconv_kernel<<<g, block, 0, stream>>>(
                    d_Y_tmp.ptr, d_coeff_tmp.ptr, ctx.d_A_md_plan.ptr,
                    ctx.d_primes.ptr, 2, 2, 2);
            }
            ctx.launch_ntt_fwd(d_Y_tmp.ptr, d_Y_tmp.ptr, ctx.d_q_pids[ctx.L].ptr,
                               num_qL, 2, 2, 2, stream);
            {
                dim3 g(kN / 256, 2, num_qL);
                rns_sub_scale_kernel<<<g, block, 0, stream>>>(
                    d_ct_main.ptr, d_omr_lifted.ptr, d_Y_tmp.ptr, nullptr,
                    ctx.d_A_md_plan.ptr, ctx.d_primes.ptr, 2, 2, 2, 0, 2);
            }
            // If g > 16 (very sparse packing, e.g. n=64 or 256): extra fold rotations at level L!
            for (uint32_t k_f : extra_fold_k) {
                run_single_rotate(d_ct_conj.ptr, d_ct_main.ptr, k_f, ctx.L,
                                  stream);
                dim3 g(kN / 256, num_qL);
                rns_ct_addsub_kernel<<<g, block, 0, stream>>>(
                    d_ct_main.ptr, d_ct_main.ptr, d_ct_conj.ptr, 0,
                    ctx.d_q_pids[ctx.L].ptr, ctx.d_primes.ptr);
            }
        }
        if (timings) CuSafeCall(cudaEventRecord(ev1, stream));

        // Step 2: Factored CtS (CoeffToSlot) with Sec 5.4 Compression + Sec 4.5 Fused ModDown+RS
        uint32_t* cur = d_ct_main.ptr;
        uint32_t* nxt = d_ct_re.ptr;
        for (const auto& plan : cts_plans) {
            run_linear_level(nxt, cur, plan, stream);
            std::swap(cur, nxt);
        }
        const int eval_in_lvl = ctx.L - static_cast<int>(cts_plans.size());
        // Split real (and imaginary if full_pack) via conjugation!
        run_single_rotate(d_ct_conj.ptr, cur, 2u * kN - 1u, eval_in_lvl, stream);
        {
            dim3 block(256);
            dim3 grid(kN / 256, eval_in_lvl + 1);
            rns_split_re_im_kernel<<<grid, block, 0, stream>>>(
                d_ct_re.ptr, full_pack ? d_ct_im.ptr : nullptr, cur,
                d_ct_conj.ptr, ctx.d_ntt_neg_i_mont.ptr,
                ctx.d_q_pids[eval_in_lvl].ptr, ctx.d_primes.ptr);
        }
        if (timings) CuSafeCall(cudaEventRecord(ev2, stream));

        // Step 3: EvalExp (+ EvalLUT for p > 2) via Sec 3 Paterson-Stockmeyer!
        int post_eval_lvl = 0;
        if (cfg.plaintext_bits == 1) {
            run_eval_cos1(d_ct_main.ptr, d_ct_re.ptr, stream);
            post_eval_lvl = eval_cos1.out_level;
            if (full_pack) {
                run_eval_cos1(d_ct_conj.ptr, d_ct_im.ptr, stream);
                dim3 block(256);
                dim3 grid(kN / 256, post_eval_lvl + 1);
                rns_combine_re_im_kernel<<<grid, block, 0, stream>>>(
                    d_ct_main.ptr, d_ct_main.ptr, d_ct_conj.ptr,
                    ctx.d_ntt_i_mont.ptr, ctx.d_q_pids[post_eval_lvl].ptr,
                    ctx.d_primes.ptr);
            }
        } else {
            run_eval_complex_lut2(d_ct_main.ptr, d_ct_re.ptr, stream);
            post_eval_lvl = eval_lut.out_level;
            if (full_pack) {
                run_eval_complex_lut2(d_ct_conj.ptr, d_ct_im.ptr, stream);
                dim3 block(256);
                dim3 grid(kN / 256, post_eval_lvl + 1);
                rns_combine_re_im_kernel<<<grid, block, 0, stream>>>(
                    d_ct_main.ptr, d_ct_main.ptr, d_ct_conj.ptr,
                    ctx.d_ntt_i_mont.ptr, ctx.d_q_pids[post_eval_lvl].ptr,
                    ctx.d_primes.ptr);
            }
        }
        if (timings) CuSafeCall(cudaEventRecord(ev3, stream));

        // Step 4: Factored StC (SlotToCoeff) down to level 0 (q0) + 1-prime INTT!
        cur = d_ct_main.ptr;
        nxt = d_ct_re.ptr;
        for (const auto& plan : stc_plans) {
            run_linear_level(nxt, cur, plan, stream);
            std::swap(cur, nxt);
        }
        // Final level-0 ciphertext is in `cur` (NTT domain mod q0) -> INTT -> d_out_q0_dst!
        ctx.launch_ntt_inv(d_out_q0_dst, cur, ctx.d_q_pids[0].ptr, 1, 2, 2, 2,
                           stream);

        if (timings) {
            CuSafeCall(cudaEventRecord(ev4, stream));
            CuSafeCall(cudaEventSynchronize(ev4));
            float m01 = 0, m12 = 0, m23 = 0, m34 = 0, m04 = 0;
            CuSafeCall(cudaEventElapsedTime(&m01, ev0, ev1));
            CuSafeCall(cudaEventElapsedTime(&m12, ev1, ev2));
            CuSafeCall(cudaEventElapsedTime(&m23, ev2, ev3));
            CuSafeCall(cudaEventElapsedTime(&m34, ev3, ev4));
            CuSafeCall(cudaEventElapsedTime(&m04, ev0, ev4));
            timings->overmodraise_seconds += m01 * 1e-3;
            timings->cts_seconds += m12 * 1e-3;
            timings->eval_seconds += m23 * 1e-3;
            timings->stc_seconds += m34 * 1e-3;
            timings->total_seconds += m04 * 1e-3;
            cudaEventDestroy(ev0);
            cudaEventDestroy(ev1);
            cudaEventDestroy(ev2);
            cudaEventDestroy(ev3);
            cudaEventDestroy(ev4);
        }
    }

    // Sec 5.3 CUDA Graph capture & replay wrapper
    void runDeviceWithGraph(uint32_t* d_out_q0_dst, const uint32_t* d_in_q0_src,
                            CKKSRns32Timings* timings,
                            cudaStream_t stream) const {
        if (!cfg.use_cuda_graph || timings != nullptr) {
            runPipelineCore(d_out_q0_dst, d_in_q0_src, timings, stream);
            return;
        }
        if (cached_exec && cached_in_ptr == d_in_q0_src &&
            cached_out_ptr == d_out_q0_dst) {
            CuSafeCall(cudaGraphLaunch(cached_exec, stream));
            return;
        }
        // Need a non-default stream for cudaStreamBeginCapture if caller passed nullptr
        cudaStream_t cap_stream = stream;
        bool own_stream = (stream == nullptr);
        if (own_stream) CuSafeCall(cudaStreamCreate(&cap_stream));

        if (cached_exec) {
            cudaGraphExecDestroy(cached_exec);
            cached_exec = nullptr;
        }
        if (cached_graph) {
            cudaGraphDestroy(cached_graph);
            cached_graph = nullptr;
        }
        CuSafeCall(cudaStreamBeginCapture(cap_stream, cudaStreamCaptureModeGlobal));
        runPipelineCore(d_out_q0_dst, d_in_q0_src, nullptr, cap_stream);
        CuSafeCall(cudaStreamEndCapture(cap_stream, &cached_graph));
        CuSafeCall(cudaGraphInstantiate(&cached_exec, cached_graph, nullptr,
                                        nullptr, 0));
        cached_in_ptr = d_in_q0_src;
        cached_out_ptr = d_out_q0_dst;

        CuSafeCall(cudaGraphLaunch(cached_exec, cap_stream));
        if (own_stream) {
            CuSafeCall(cudaStreamSynchronize(cap_stream));
            cudaStreamDestroy(cap_stream);
        }
    }
};

// ---------------------------------------------------------------------------
// CKKSRns32DiscreteGpu Public Methods
// ---------------------------------------------------------------------------
CKKSRns32DiscreteGpu::CKKSRns32DiscreteGpu(const Config& cfg, int gpuNum,
                                           uint64_t seed)
    : impl_(std::make_unique<Impl>()) {
    impl_->cfg = cfg;
    impl_->gpu_num = gpuNum;
    if (cfg.plaintext_bits != 1 && cfg.plaintext_bits != 2)
        throw std::invalid_argument("CKKSRns32DiscreteGpu supports plaintext_bits 1 or 2 at N=16384");
    if (cfg.num_values <= 0 || cfg.num_values > kN ||
        !std::has_single_bit(static_cast<unsigned>(cfg.num_values)))
        throw std::invalid_argument("num_values must be a power of 2 in [1, 16384]");

    impl_->full_pack = (cfg.num_values == kN);
    impl_->n_slots = impl_->full_pack ? kHalfN : cfg.num_values;
    impl_->slot_stride = kN / (2 * impl_->n_slots);

    // Choose optimal CtS / StC levels so total depth fits 128-bit HT bound (<= 430 bits)!
    const int log_n = static_cast<int>(std::countr_zero(static_cast<unsigned>(impl_->n_slots)));
    int l_cts = cfg.cts_levels;
    int l_stc = cfg.stc_levels;
    if (cfg.plaintext_bits == 1) {
        if (l_cts <= 0) l_cts = 2;
        if (l_stc <= 0) l_stc = (impl_->n_slots <= 256) ? 1 : 2;
    } else {
        // 2-bit LUT (p=4): EvalExp (8) + EvalLUT (2) = 10 levels -> keep CtS + StC <= 3!
        if (l_cts <= 0) l_cts = (impl_->n_slots <= 64) ? 1 : 2;
        if (l_stc <= 0) l_stc = 1;
    }
    l_cts = std::min(l_cts, std::max(1, log_n));
    l_stc = std::min(l_stc, std::max(1, log_n));

    const int eval_depth = (cfg.plaintext_bits == 1) ? 8 : 10;
    const int total_L = l_cts + eval_depth + l_stc;  // 11..13

    // Select graded 32-bit NTT primes (< 2^30, == 1 mod 2^16) within 430-bit HT security bound!
    // Using <= 2 limbs per KS digit (beta = ceil((L+1)/2)) lets us shrink P to ~72 bits
    // (still > 15 bits KS headroom!) and put 28.5-29.8 bit primes on the critical CtS + EvalExp
    // levels while using smaller 23-24 bit primes on q0 and StC (1x noise amp)!
    const int eff_beta = (cfg.beta > 0) ? cfg.beta : ((total_L + 2) / 2);
    std::vector<uint32_t> used;
    std::vector<uint32_t> q_all;
    std::vector<uint32_t> p_vec;

    if (total_L <= 11) {
        // L=11 (e.g. 1-bit n<=256): q0=24b, StC(1)=24b, Eval+CtS(10)=29.7b, P={22.5,22.5,29.7}=74.7b
        auto q0_v = find_ntt_primes_around(std::pow(2.0, 24.0), 1, used);
        auto stc_v = find_ntt_primes_around(std::pow(2.0, 24.0), l_stc, used);
        auto hi_v = find_ntt_primes_around(std::pow(2.0, 29.7), total_L - l_stc, used);
        auto pa_v = find_ntt_primes_around(std::pow(2.0, 22.5), 2, used);
        auto pp_v = find_ntt_primes_around(std::pow(2.0, 29.7), 1, used);
        q_all.push_back(q0_v[0]);
        for (uint32_t q : stc_v) q_all.push_back(q);
        for (uint32_t q : hi_v) q_all.push_back(q);
        p_vec = {pa_v[0], pa_v[1], pp_v[0]};
    } else if (total_L == 12) {
        // L=12 (1-bit n>=512 or 2-bit n<=64): stays strictly <= 426.0 bits (>= 128.96b MATZOV at w=512!)
        // q0=23b, StC=23.5b, Eval+CtS=28.3b (or 27.9b if l_stc=1), P={21.5, 21.5, 29.5}=72.5b
        double hi_bits = (l_stc >= 2) ? 28.3 : 27.9;
        auto q0_v = find_ntt_primes_around(std::pow(2.0, 23.0), 1, used);
        auto stc_v = find_ntt_primes_around(std::pow(2.0, 23.5), l_stc, used);
        auto hi_v = find_ntt_primes_around(std::pow(2.0, hi_bits), total_L - l_stc, used);
        auto pa_v = find_ntt_primes_around(std::pow(2.0, 21.5), 2, used);
        auto pp_v = find_ntt_primes_around(std::pow(2.0, 29.5), 1, used);
        q_all.push_back(q0_v[0]);
        for (uint32_t q : stc_v) q_all.push_back(q);
        for (uint32_t q : hi_v) q_all.push_back(q);
        p_vec = {pa_v[0], pa_v[1], pp_v[0]};
    } else {
        // L=13 (2-bit n>=128): stays strictly <= 426.0 bits (>= 128.96b MATZOV at w=512!)
        // q0=23b, StC(1)=23.5b, Eval+CtS(12)=25.8b, P={20.5,20.5,28.8}=69.8b
        auto q0_v = find_ntt_primes_around(std::pow(2.0, 23.0), 1, used);
        auto stc_v = find_ntt_primes_around(std::pow(2.0, 23.5), l_stc, used);
        auto hi_v = find_ntt_primes_around(std::pow(2.0, 25.8), total_L - l_stc, used);
        auto pa_v = find_ntt_primes_around(std::pow(2.0, 20.5), 2, used);
        auto pp_v = find_ntt_primes_around(std::pow(2.0, 28.8), 1, used);
        q_all.push_back(q0_v[0]);
        for (uint32_t q : stc_v) q_all.push_back(q);
        for (uint32_t q : hi_v) q_all.push_back(q);
        p_vec = {pa_v[0], pa_v[1], pp_v[0]};
    }

    double log_qlp = 0.0;
    for (uint32_t q : q_all) log_qlp += std::log2(static_cast<double>(q));
    for (uint32_t p : p_vec) log_qlp += std::log2(static_cast<double>(p));
    const double max_cap = (cfg.dense_weight > 0) ? 426.5 : 430.0;
    if (log_qlp > max_cap) {
        throw std::runtime_error("parameter set exceeded 128-bit MATZOV security cap");
    }
    impl_->log_qlp = log_qlp;

    // Initialize GPU RNS context
    impl_->ctx.init(q_all, p_vec, {}, eff_beta, gpuNum);
    CuSafeCall(cudaFuncSetAttribute(
        rns_q0_tosparse_decomp_fwd_kernel,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        kN * static_cast<int>(sizeof(uint32_t))));

    // Sample secrets: balanced fixed-weight ternary dense s (default h=512 -> 4.6x lower
    // rescaling noise, verified >=128.9b MATZOV at <=426b), weight-32 sparse s' (K=17 exact!)
    std::mt19937_64 rng(seed);
    if (cfg.dense_weight > 0) {
        impl_->s_main = sample_sparse_ternary(rng, cfg.dense_weight);
    } else {
        impl_->s_main = sample_uniform_ternary(rng);
    }
    impl_->s_sparse = sample_sparse_ternary(rng, 32);

    const int num_ext = impl_->ctx.L + 1 + impl_->ctx.num_P;
    auto s_main_ntt = secret_to_ntt(impl_->s_main, impl_->ctx, num_ext);
    auto s_sparse_ntt = secret_to_ntt(impl_->s_sparse, impl_->ctx, num_ext);

    // 1. Switch s_main -> s_sparse key at q0 (9 base-8 rows)
    {
        const auto& pc0 = impl_->ctx.ntts[0].pc;
        const uint32_t q0 = pc0.p;
        std::vector<uint32_t> h_k(kToSparseRows * 2 * kN);
        std::uniform_int_distribution<uint32_t> udist(0u, q0 - 1u);
        for (int r = 0; r < kToSparseRows; ++r) {
            auto err = sample_gaussian(rng, 3.2);
            std::vector<uint32_t> a_ntt(kN), e_ntt(kN);
            for (int i = 0; i < kN; ++i) {
                a_ntt[i] = udist(rng);
                e_ntt[i] = signed_i64_mod_p(err[i], q0);
            }
            impl_->ctx.ntts[0].forward(e_ntt.data());
            uint32_t radix = (1u << (r * kToSparseBits)) % q0;
            uint32_t* d0 = h_k.data() + (r * 2 + 0) * kN;
            uint32_t* d1 = d0 + kN;
            for (int i = 0; i < kN; ++i) {
                uint32_t as = static_cast<uint32_t>(
                    (static_cast<uint64_t>(a_ntt[i]) * s_sparse_ntt[0][i]) % q0);
                uint32_t b = (e_ntt[i] >= as) ? (e_ntt[i] - as)
                                              : (e_ntt[i] + q0 - as);
                uint32_t ms = static_cast<uint32_t>(
                    (static_cast<uint64_t>(radix) * s_main_ntt[0][i]) % q0);
                b += ms;
                if (b >= q0) b -= q0;
                d0[i] = to_mont_host(b, pc0);
                d1[i] = to_mont_host(a_ntt[i], pc0);
            }
        }
        impl_->d_tosparse_ksk.upload(h_k);
    }

    // 2. Relinearization key (s_main^2 -> s_main)
    {
        std::vector<std::vector<uint32_t>> s_sq_ntt(num_ext, std::vector<uint32_t>(kN));
        for (int p = 0; p < num_ext; ++p) {
            uint32_t mod = impl_->ctx.primes[p];
            for (int i = 0; i < kN; ++i) {
                s_sq_ntt[p][i] = static_cast<uint32_t>(
                    (static_cast<uint64_t>(s_main_ntt[p][i]) * s_main_ntt[p][i]) % mod);
            }
        }
        impl_->d_relin_key = generate_hybrid_ksk(s_sq_ntt, s_main_ntt, impl_->ctx, rng);
    }

    // 3. Conjugation key (k = 2N - 1)
    impl_->ensure_rot_key(2u * kN - 1u, s_main_ntt, rng);
    impl_->ctx.get_perm_ptr(2u * kN - 1u);

    // 4. Sec 4.1 & 5.2 OverModRaise Fused Switch-Back + Partial Sum Keys & C = round(c * A)
    {
        const int g = impl_->slot_stride;  // N / (2 * n_slots)
        impl_->omr_T = std::min(g, 16);
        std::vector<const uint32_t*> kptrs;
        std::vector<const uint16_t*> pptrs;
        impl_->d_omr_ksks.reserve(impl_->omr_T);
        for (int i = 0; i < impl_->omr_T; ++i) {
            uint32_t k_auto = rot_to_k(i * impl_->n_slots);
            impl_->d_omr_ksks.push_back(generate_overmodraise_ksk(
                s_sparse_ntt, impl_->s_main, k_auto, impl_->ctx, rng));
            kptrs.push_back(impl_->d_omr_ksks.back().ptr);
            pptrs.push_back(impl_->ctx.get_perm_ptr(k_auto));
        }
        impl_->d_omr_ksk_ptrs.upload(kptrs);
        impl_->d_omr_perm_ptrs.upload(pptrs);

        // If g > 16 (e.g. n = 64 -> g = 128, n = 256 -> g = 32): add radix-2 fold rotations
        for (int stride_r = impl_->omr_T; stride_r < g; stride_r <<= 1) {
            uint32_t kf = rot_to_k(stride_r * impl_->n_slots);
            impl_->ensure_rot_key(kf, s_main_ntt, rng);
            impl_->ctx.get_perm_ptr(kf);
            impl_->extra_fold_k.push_back(kf);
        }

        // OverModRaise normalization constant:
        // c_omr = Delta_L * sqrt(n_slots) / (q0 * N)  (with unitary CtS scaling!)
        // Compute exact weighted geometric-mean Delta_L so that all intermediate
        // scales through EvalExp (+ EvalLUT) stay locked within ~0.2% of q_i
        // (preventing scale drift / int64 overflow during squarings!).
        auto compute_optimal_delta = [&](int eval_start_l) -> double {
            // EvenCos1BitPlan: s_out = s0^192 / (q0^96 q1^48 q2^24 q3^8 q4^8 q5^4 q6^2 q7)
            // ComplexAlg2ExpPlan + deg3 LUT: s_out = s0^672 / (...)
            double log_s = 0.0;
            if (cfg.plaintext_bits == 1) {
                const int w[8] = {96, 48, 24, 8, 8, 4, 2, 1};
                for (int i = 0; i < 8; ++i)
                    log_s += w[i] * std::log2(static_cast<double>(q_all[eval_start_l - i]));
                log_s += std::log2(static_cast<double>(q_all[eval_start_l - 7]));
                log_s /= 192.0;
            } else {
                // ComplexAlg2ExpPlan (l0..l7): s_root = s12*s16 = s0^28 / (q0^14 q1^7 q2^3 q3^2)
                // -> / q4 -> 3 squarings (q5, q6, q7) -> s_z = s0^224 / (q0^112 q1^56 q2^24 q3^16 q4^8 q5^4 q6^2 q7)
                // -> deg3 LUT (q8, q9): s_lut = s_z^3 / (q8 q9) = s0^672 / (...)
                const int w[10] = {336, 168, 72, 48, 24, 12, 6, 3, 1, 1};
                for (int i = 0; i < 10; ++i)
                    log_s += w[i] * std::log2(static_cast<double>(q_all[eval_start_l - i]));
                log_s += std::log2(static_cast<double>(q_all[eval_start_l - 9]));
                log_s /= 672.0;
            }
            return std::pow(2.0, log_s);
        };
        double Delta_L = compute_optimal_delta(impl_->ctx.L - l_cts);
        double q0_d = static_cast<double>(q_all[0]);
        double c_omr = Delta_L * std::sqrt(static_cast<double>(impl_->n_slots)) /
                       (q0_d * static_cast<double>(kN));
        double A_val = 1.0;
        for (int j = 0; j < impl_->ctx.num_A; ++j)
            A_val *= static_cast<double>(p_vec[j]);
        uint64_t C_int = static_cast<uint64_t>(std::llround(c_omr * A_val));

        const int num_qla = impl_->ctx.L + 1 + impl_->ctx.num_A;
        std::vector<uint32_t> h_C(num_qla), h_Cq(num_qla);
        for (int i = 0; i < num_qla; ++i) {
            uint32_t qi = impl_->ctx.primes[i];
            h_C[i] = static_cast<uint32_t>(C_int % qi);
            h_Cq[i] = make_shoup_q(h_C[i], qi);
        }
        impl_->d_omr_C_mod.upload(h_C);
        impl_->d_omr_C_mod_q.upload(h_Cq);

        // 5. Build Factored CtS Levels (outermost -> innermost, unitary scaling + 1/K in last!)
        std::vector<SparseDiagMatrix> stages;
        stages.reserve(log_n);
        for (int s = 0; s < log_n; ++s)
            stages.push_back(make_butterfly_stage(impl_->n_slots, s));

        // Partition log_n stages across l_cts levels (put larger radix on outermost level!)
        std::vector<int> cts_sizes(l_cts, log_n / l_cts);
        for (int i = 0; i < log_n % l_cts; ++i) cts_sizes[i] += 1;

        const double K_bound = EvenCos1BitPlan::kBound;  // 17.0
        int stage_top = log_n;
        int cur_lvl = impl_->ctx.L;
        double cur_scale = Delta_L;
        for (int lv = 0; lv < l_cts; ++lv) {
            int sz = cts_sizes[lv];
            SparseDiagMatrix M = dagger_matrix(stages[stage_top - 1]);
            for (int k = 1; k < sz; ++k) {
                M = compose_matrices(dagger_matrix(stages[stage_top - 1 - k]), M);
            }
            stage_top -= sz;
            double unitary = std::pow(2.0, -0.5 * static_cast<double>(sz));
            double extra = (lv == l_cts - 1) ? (1.0 / K_bound) : 1.0;
            // Encode diagonals at scale q_{cur_lvl} * unitary * extra so after RS by q_{cur_lvl},
            // ciphertext stays at exact scale `cur_scale`!
            double mat_scale =
                static_cast<double>(impl_->ctx.primes[cur_lvl]) * unitary * extra;
            impl_->cts_plans.push_back(impl_->build_linear_level(
                M, cur_lvl, mat_scale, s_main_ntt, rng));
            cur_lvl -= 1;
        }

        // 6. Build EvalExp (+ EvalLUT for 2-bit) PS plans!
        double post_eval_scale = 1.0;
        int post_eval_lvl = 0;
        if (cfg.plaintext_bits == 1) {
            impl_->eval_cos1.init(cur_lvl, cur_scale, impl_->ctx);
            post_eval_lvl = impl_->eval_cos1.out_level;
            post_eval_scale = impl_->eval_cos1.out_scale;
        } else {
            impl_->eval_cexp.init(cur_lvl, cur_scale, impl_->ctx);
            // Upload s16 scalar for subtracting T12 at l4 = cur_lvl - 4
            int l4 = cur_lvl - 4;
            double s0 = cur_scale;
            double s2 = (s0 * s0) / impl_->ctx.primes[cur_lvl];
            double s4 = (s2 * s2) / impl_->ctx.primes[cur_lvl - 1];
            double s8 = (s4 * s4) / impl_->ctx.primes[cur_lvl - 2];
            double s16 = (s8 * s8) / impl_->ctx.primes[cur_lvl - 3];
            std::vector<uint32_t> sm(l4 + 1), smq(l4 + 1);
            int64_t iv = std::llround(s16);
            for (int l = 0; l <= l4; ++l) {
                sm[l] = signed_i64_mod_p(iv, impl_->ctx.primes[l]);
                smq[l] = make_shoup_q(sm[l], impl_->ctx.primes[l]);
            }
            impl_->d_s16_mod.upload(sm);
            impl_->d_s16_mod_q.upload(smq);

            std::vector<double> lut_vals = cfg.lut_values;
            if (lut_vals.size() != 4) {
                // Default 2-bit identity: {0, 1, 2, 3} -> {0, 0.25, 0.5, 0.75}
                lut_vals = {0.0, 0.25, 0.5, 0.75};
            }
            auto akp = build_akp_hermite_lut(lut_vals);
            impl_->eval_lut.init_deg3_power(akp, impl_->eval_cexp.out_level,
                                            impl_->eval_cexp.out_scale,
                                            impl_->ctx);
            post_eval_lvl = impl_->eval_lut.out_level;
            // Remember we take (v + conj(v)) without dividing by 2 -> scale is 2 * out_scale!
            post_eval_scale = 2.0 * impl_->eval_lut.out_scale;
        }
        if (post_eval_lvl != l_stc) {
            throw std::runtime_error("internal level mismatch between Eval and StC");
        }

        // 7. Build Factored StC Levels (innermost -> outermost, down to level 0 = q0!)
        // For 1-bit Boolean: cos(2*pi*x) outputs +1 (for b=1) or -1 (for b=0).
        // Scale final RLWE to `output_scale_ratio * q0` (e.g. 0.125 * q0 = +-q0/8 for TFHE!)
        // For 2-bit LUT: Re(T_f(z)) outputs lut_vals[m], scale final RLWE to `output_scale_ratio * q0`
        // (e.g. output_scale_ratio = 1.0 when lut_vals are already in [0, 1) like k/4!).
        std::vector<int> stc_sizes(l_stc, log_n / l_stc);
        for (int i = 0; i < log_n % l_stc; ++i) stc_sizes[l_stc - 1 - i] += 1;

        // Recall: StC applies U_0 (unnormalized, norm sqrt(n_slots)).
        // If we scale each StC level by unitary 2^{-sz/2}, total matrix is (1/sqrt(n)) * U_0,
        // so we multiply the last StC level by sqrt(n_slots) * (target_out / cur_stc_scale)!
        // Wait: in StC, the output of level 0 (coeffs) equals `U_0^{-1} * (U_0 * v) = v`!
        // Because CKKS slot-decoding of `m(X)` IS `U_0 * m`, placing `U_0 * v` in the SLOTS
        // means the COEFFICIENTS of `m(X)` ARE `v`!!
        // Wait: double-check normalization!!
        //   Let `v` be in slots -> `m(X)` has `m(\zeta^{5^j}) = (U_0 * v)_j = \sum_k v_k \zeta^{5^j k}`.
        //   Therefore the coefficients of `m(X)` ARE `v_k` with factor **1** (NOT 1/n)!
        //   Wait: our `stages[0..log_n-1]` product IS `U_0` (exact factor 1)!
        //   So if we multiply level lv by `2^{-sz/2}` (unitary), the product is `U_0 / sqrt(n)`,
        //   so we compensate by `* sqrt(n)` at the last StC level!
        //   Target coefficient scale at level 0: `target_q0_scale = cfg.output_scale_ratio * q0`!
        //   Notice for 1-bit with custom lut_values `{y0, y1}`: default is {-1, +1} -> `y1 - y0 = 2`,
        //   for symmetric Boolean `cos(2*pi*x) in {-1, +1}`, multiplying by `output_scale_ratio * q0`
        //   puts `+output_scale_ratio * q0` (e.g. +q0/8) for true and `-q0/8` for false!
        int st_idx = 0;
        cur_lvl = post_eval_lvl;
        double stc_scale = post_eval_scale;
        const double target_out_scale =
            cfg.output_scale_ratio * static_cast<double>(q_all[0]);
        for (int lv = 0; lv < l_stc; ++lv) {
            int sz = stc_sizes[lv];
            SparseDiagMatrix M = stages[st_idx];
            for (int k = 1; k < sz; ++k) {
                M = compose_matrices(stages[st_idx + k], M);
            }
            st_idx += sz;
            double mat_scale;
            if (lv < l_stc - 1) {
                double unitary = std::pow(2.0, -0.5 * static_cast<double>(sz));
                mat_scale = static_cast<double>(impl_->ctx.primes[cur_lvl]) * unitary;
                stc_scale *= unitary;  // ciphertext scale after RS stays `stc_scale_orig * unitary`?
                // Wait: after multiplying by `q_l * unitary` and rescaling by `q_l`,
                // the matrix applied `unitary * M` AND ciphertext scale is unchanged (`stc_scale`),
                // while message magnitude was multiplied by `unitary` (total factor = unitary)!
                // Track total accumulated factor cleanly in `stc_scale`!
            } else {
                // Final StC level (cur_lvl == 1 -> 0, rescaled by q_1):
                // We want `stc_scale * (mat_scale / q_1) = target_out_scale`!
                // Wait: remember earlier levels multiplied message by product of `unitary_prev`,
                // which is already absorbed into `stc_scale`!
                mat_scale = static_cast<double>(impl_->ctx.primes[cur_lvl]) *
                            (target_out_scale / stc_scale);
            }
            impl_->stc_plans.push_back(impl_->build_linear_level(
                M, cur_lvl, mat_scale, s_main_ntt, rng));
            cur_lvl -= 1;
        }
    }

    // 8. Allocate static GPU scratch workspace (Sec 5.3) sized to exact plan peak
    const int num_qL = impl_->ctx.L + 1;
    std::size_t need_babies = static_cast<std::size_t>(num_qL) * 2 * kN;
    std::size_t need_groups = static_cast<std::size_t>(num_qL) * 2 * kN;
    std::size_t need_ks_digits = static_cast<std::size_t>(num_ext) * impl_->ctx.beta * kN;
    std::size_t need_ks_ext = static_cast<std::size_t>(num_ext) * 2 * kN;
    auto account_plan = [&](const LinearLevelPlan& pl) {
        const std::size_t nq = static_cast<std::size_t>(pl.level + 1);
        const std::size_t ne = nq + static_cast<std::size_t>(impl_->ctx.num_P);
        const std::size_t nb = static_cast<std::size_t>(pl.num_babies);
        const std::size_t ng = static_cast<std::size_t>(pl.num_groups);
        const std::size_t nd = static_cast<std::size_t>(impl_->ctx.active_digits[pl.level]);
        need_babies = std::max(need_babies, nq * nb * 2 * kN);
        need_groups = std::max(need_groups, nq * ng * 2 * kN);
        need_ks_digits = std::max(need_ks_digits, ne * std::max<std::size_t>(1, ng) * nd * kN);
        need_ks_ext = std::max(need_ks_ext, ne * std::max(nb, ng) * 2 * kN);
    };
    for (const auto& pl : impl_->cts_plans) account_plan(pl);
    for (const auto& pl : impl_->stc_plans) account_plan(pl);

    impl_->d_in_q0.alloc(2 * kN);
    impl_->d_out_q0.alloc(2 * kN);
    impl_->d_sparse_q0.alloc(2 * kN);
    impl_->d_ts_digits.alloc(kToSparseRows * kN);
    impl_->d_ts_ks.alloc(2 * kN);
    impl_->d_ct_main.alloc(static_cast<std::size_t>(num_ext) * 2 * kN);
    impl_->d_ct_alt.alloc(static_cast<std::size_t>(num_ext) * 2 * kN);
    impl_->d_ct_re.alloc(static_cast<std::size_t>(num_qL) * 2 * kN);
    impl_->d_ct_im.alloc(static_cast<std::size_t>(num_qL) * 2 * kN);
    impl_->d_ct_conj.alloc(static_cast<std::size_t>(num_qL) * 2 * kN);
    impl_->d_omr_lifted.alloc(static_cast<std::size_t>(num_ext) * 2 * kN);
    impl_->d_omr_c0.alloc(static_cast<std::size_t>(num_ext) * kN);
    impl_->d_omr_c1.alloc(static_cast<std::size_t>(num_ext) * kN);
    impl_->d_babies.alloc(need_babies);
    impl_->d_groups.alloc(need_groups);
    impl_->d_ks_digits.alloc(need_ks_digits);
    impl_->d_ks_ext.alloc(need_ks_ext);
    impl_->d_coeff_tmp.alloc(need_ks_ext);
    impl_->d_Y_tmp.alloc(need_ks_ext);

    for (int i = 0; i < 4; ++i) impl_->d_ps_B[i].alloc(static_cast<std::size_t>(num_qL) * 2 * kN);
    impl_->d_ps_B8_bar.alloc(static_cast<std::size_t>(num_qL) * 2 * kN);
    impl_->d_ps_B8.alloc(static_cast<std::size_t>(num_qL) * 2 * kN);
    impl_->d_ps_B12.alloc(static_cast<std::size_t>(num_qL) * 2 * kN);
    impl_->d_ps_B16_bar.alloc(static_cast<std::size_t>(num_qL) * 2 * kN);
    impl_->d_ps_B16.alloc(static_cast<std::size_t>(num_qL) * 2 * kN);
    for (int i = 0; i < 7; ++i)
        impl_->d_ps_leaves[i].alloc(static_cast<std::size_t>(num_qL) * 2 * kN);
    impl_->d_ps_tmp0.alloc(static_cast<std::size_t>(num_qL) * 2 * kN);
    impl_->d_ps_tmp1.alloc(static_cast<std::size_t>(num_qL) * 2 * kN);
    impl_->d_ps_d01_a.alloc(static_cast<std::size_t>(num_qL) * 2 * kN);
    impl_->d_ps_d2_a.alloc(static_cast<std::size_t>(num_qL) * kN);
    impl_->d_ps_d01_b.alloc(static_cast<std::size_t>(num_qL) * 2 * kN);
    impl_->d_ps_d2_b.alloc(static_cast<std::size_t>(num_qL) * kN);
    impl_->d_ps_d01_c.alloc(static_cast<std::size_t>(num_qL) * 2 * kN);
    impl_->d_ps_d2_c.alloc(static_cast<std::size_t>(num_qL) * kN);

    std::vector<const uint32_t*> bptrs = {impl_->d_ps_B[0].ptr, impl_->d_ps_B[1].ptr,
                                          impl_->d_ps_B[2].ptr, impl_->d_ps_B[3].ptr};
    std::vector<uint32_t*> lptrs;
    for (int i = 0; i < 7; ++i) lptrs.push_back(impl_->d_ps_leaves[i].ptr);
    impl_->d_ps_basis_ptrs.upload(bptrs);
    impl_->d_ps_leaf_ptrs.upload(lptrs);

    impl_->h_stage_in.alloc(2 * kN);
    impl_->h_stage_out.alloc(2 * kN);
}

CKKSRns32DiscreteGpu::~CKKSRns32DiscreteGpu() = default;
CKKSRns32DiscreteGpu::CKKSRns32DiscreteGpu(CKKSRns32DiscreteGpu&&) noexcept = default;
CKKSRns32DiscreteGpu& CKKSRns32DiscreteGpu::operator=(CKKSRns32DiscreteGpu&&) noexcept = default;

uint32_t CKKSRns32DiscreteGpu::q0() const { return impl_->ctx.primes[0]; }
int CKKSRns32DiscreteGpu::numValues() const { return impl_->cfg.num_values; }
int CKKSRns32DiscreteGpu::slotStride() const { return impl_->slot_stride; }
double CKKSRns32DiscreteGpu::logQLP() const { return impl_->log_qlp; }
std::size_t CKKSRns32DiscreteGpu::deviceBytes() const { return impl_->totalBytes(); }
int CKKSRns32DiscreteGpu::gpuNum() const { return impl_->gpu_num; }
const std::vector<int8_t>& CKKSRns32DiscreteGpu::mainSecret() const { return impl_->s_main; }

void CKKSRns32DiscreteGpu::encryptRLWE(std::vector<uint32_t>& ct_c0,
                                       std::vector<uint32_t>& ct_c1,
                                       const std::vector<int>& messages,
                                       uint64_t seed) const {
    if (static_cast<int>(messages.size()) != impl_->cfg.num_values)
        throw std::invalid_argument("messages length mismatch");
    const uint32_t q0 = impl_->ctx.primes[0];
    const int p_plain = 1 << impl_->cfg.plaintext_bits;
    std::mt19937_64 rng(seed);
    std::uniform_int_distribution<uint32_t> udist(0u, q0 - 1u);
    auto err = sample_gaussian(rng, 3.2);

    std::vector<uint32_t> a(kN), a_ntt(kN), s_ntt(kN);
    for (int i = 0; i < kN; ++i) {
        a[i] = udist(rng);
        a_ntt[i] = a[i];
        s_ntt[i] = (impl_->s_main[i] >= 0) ? static_cast<uint32_t>(impl_->s_main[i])
                                           : (q0 - static_cast<uint32_t>(-impl_->s_main[i]));
    }
    impl_->ctx.ntts[0].forward(a_ntt.data());
    impl_->ctx.ntts[0].forward(s_ntt.data());
    for (int i = 0; i < kN; ++i)
        a_ntt[i] = static_cast<uint32_t>(
            (static_cast<uint64_t>(a_ntt[i]) * s_ntt[i]) % q0);
    impl_->ctx.ntts[0].inverse(a_ntt.data());

    ct_c0.resize(kN);
    ct_c1 = a;
    for (int i = 0; i < kN; ++i) {
        uint32_t e = signed_i64_mod_p(err[i], q0);
        uint32_t b = (e >= a_ntt[i]) ? (e - a_ntt[i]) : (e + q0 - a_ntt[i]);
        ct_c0[i] = b;
    }
    const int g = impl_->slot_stride;
    for (int j = 0; j < impl_->cfg.num_values; ++j) {
        int m = ((messages[j] % p_plain) + p_plain) % p_plain;
        // For 1-bit Boolean: m=1 -> phase 0 (cos=+1), m=0 -> phase 0.5 (cos=-1)
        // For multi-bit: m -> phase m/p_plain
        double frac = (impl_->cfg.plaintext_bits == 1)
                          ? (m ? 0.0 : 0.5)
                          : (static_cast<double>(m) / static_cast<double>(p_plain));
        uint32_t mv = static_cast<uint32_t>(std::llround(frac * static_cast<double>(q0))) % q0;
        int coeff = j * g;
        ct_c0[coeff] += mv;
        if (ct_c0[coeff] >= q0) ct_c0[coeff] -= q0;
    }
}

void CKKSRns32DiscreteGpu::decryptRLWEPhase(std::vector<double>& phases,
                                            const std::vector<uint32_t>& ct_c0,
                                            const std::vector<uint32_t>& ct_c1) const {
    const uint32_t q0 = impl_->ctx.primes[0];
    std::vector<uint32_t> a_ntt = ct_c1;
    std::vector<uint32_t> s_ntt(kN);
    for (int i = 0; i < kN; ++i)
        s_ntt[i] = (impl_->s_main[i] >= 0) ? static_cast<uint32_t>(impl_->s_main[i])
                                           : (q0 - static_cast<uint32_t>(-impl_->s_main[i]));
    impl_->ctx.ntts[0].forward(a_ntt.data());
    impl_->ctx.ntts[0].forward(s_ntt.data());
    for (int i = 0; i < kN; ++i)
        a_ntt[i] = static_cast<uint32_t>(
            (static_cast<uint64_t>(a_ntt[i]) * s_ntt[i]) % q0);
    impl_->ctx.ntts[0].inverse(a_ntt.data());

    phases.resize(impl_->cfg.num_values);
    const int g = impl_->slot_stride;
    for (int j = 0; j < impl_->cfg.num_values; ++j) {
        int coeff = j * g;
        uint32_t v = ct_c0[coeff] + a_ntt[coeff];
        if (v >= q0) v -= q0;
        int64_t vs = (v > (q0 >> 1)) ? (static_cast<int64_t>(v) - static_cast<int64_t>(q0))
                                     : static_cast<int64_t>(v);
        phases[j] = static_cast<double>(vs) / static_cast<double>(q0);
    }
}

void CKKSRns32DiscreteGpu::bootstrapRLWEDevice(uint32_t* d_out_q0,
                                               const uint32_t* d_in_q0,
                                               CKKSRns32Timings* timings,
                                               cudaStream_t stream) const {
    CuSafeCall(cudaSetDevice(impl_->gpu_num));
    impl_->runDeviceWithGraph(d_out_q0, d_in_q0, timings, stream);
}

void CKKSRns32DiscreteGpu::bootstrapRLWE(std::vector<uint32_t>& out_c0,
                                         std::vector<uint32_t>& out_c1,
                                         const std::vector<uint32_t>& in_c0,
                                         const std::vector<uint32_t>& in_c1,
                                         CKKSRns32Timings* timings,
                                         cudaStream_t stream) const {
    CuSafeCall(cudaSetDevice(impl_->gpu_num));
    std::memcpy(impl_->h_stage_in.ptr, in_c0.data(), kN * sizeof(uint32_t));
    std::memcpy(impl_->h_stage_in.ptr + kN, in_c1.data(), kN * sizeof(uint32_t));
    CuSafeCall(cudaMemcpyAsync(impl_->d_in_q0.ptr, impl_->h_stage_in.ptr,
                               2 * kN * sizeof(uint32_t),
                               cudaMemcpyHostToDevice, stream));
    impl_->runDeviceWithGraph(impl_->d_out_q0.ptr, impl_->d_in_q0.ptr, timings,
                              stream);
    CuSafeCall(cudaMemcpyAsync(impl_->h_stage_out.ptr, impl_->d_out_q0.ptr,
                               2 * kN * sizeof(uint32_t),
                               cudaMemcpyDeviceToHost, stream));
    CuSafeCall(cudaStreamSynchronize(stream));
    out_c0.assign(impl_->h_stage_out.ptr, impl_->h_stage_out.ptr + kN);
    out_c1.assign(impl_->h_stage_out.ptr + kN, impl_->h_stage_out.ptr + 2 * kN);
}

// ---------------------------------------------------------------------------
// CKKSRns32BooleanGpu: Up to 16,384 lvl1param Boolean TLWEs in ONE pass!
//   1. Fast 2-prime, 2-digit (16-bit signed) TLWE->RLWE packing into Q_pack = q0*q_aux
//   2. Rescale q_aux -> q0 + add doubled TLWE body - q0/4
//   3. CKKSRns32DiscreteGpu 1-bit Boolean bootstrapping (OverModRaise + CtS + PS + StC)
//   4. ModSwitch q0 -> 2^32 + 16-row base-4 Subring Switch -> 16 x lvl1param TRLWEs
//   5. Zero-copy SampleExtract to TLWEs or InvSampleExtract(0) to RAM TRLWE cells!
// ---------------------------------------------------------------------------
struct CKKSRns32BooleanGpu::Impl {
    static constexpr int kPackRows = static_cast<int>(L::n * 2);  // 2048 (16-bit signed digits!)
    static constexpr int kPackSplits = 32;

    int gpu_num = 0;
    std::size_t max_slots = 16384;
    bool use_cuda_graph = true;
    int slot_stride = 1;

    std::unique_ptr<CKKSRns32DiscreteGpu> boot;

    // Extra 30-bit primes for Packing (q0, q_aux) and Subring Switch (sr_p0, sr_p1)
    uint32_t q0 = 0;
    uint32_t q_aux = 0;
    uint32_t q_aux_inv_q0 = 0;
    uint32_t q_aux_inv_q0_q = 0;
    uint64_t q0_recip = 0;
    uint32_t quarter_q0 = 0;

    uint32_t sr_p0 = 0, sr_p1 = 0;
    uint32_t sr_inv_p0_p1 = 0, sr_inv_p0_p1_q = 0;
    uint32_t sr_M_mod_2_32 = 0;

    // Mini 4-prime NTT table for [0]=q0, [1]=q_aux, [2]=sr_p0, [3]=sr_p1
    std::array<HostNtt16384, 4> aux_ntts;
    DevBuf<PrimeConst> d_aux_primes;
    DevBuf<uint2> d_aux_fwd_w2;
    DevBuf<uint2> d_aux_inv_w2;
    DevBuf<int> d_pack_pids;  // {0, 1}
    DevBuf<int> d_sr_pids;    // {2, 3}

    // GPU Keys:
    //   pack_key: [2][2048 * 2][kN] Mont (~512 MiB!)
    //   subring_key: [2][16 * 2][kN] Mont (~4 MiB!)
    DevBuf<uint32_t> d_pack_key;
    DevBuf<uint32_t> d_subring_key;

    // Static GPU Scratch Workspace
    DevBuf<uint32_t> d_in_tlwe;      // [max_slots * 1025] (for host API)
    DevBuf<uint32_t> d_out_tlwe;     // [max_slots * 1025] (for host API)
    DevBuf<uint32_t> d_pack_digits;  // [2][2048][kN] (~256 MiB)
    DevBuf<uint32_t> d_pack_part;    // [2][32 * 2][kN] (~8 MiB)
    DevBuf<uint32_t> d_pack_2p;      // [2][2][kN]
    DevBuf<uint32_t> d_rlwe_in_q0;   // [2][kN]
    DevBuf<uint32_t> d_rlwe_out_q0;  // [2][kN]
    DevBuf<uint32_t> d_rlwe_u32;     // [2][kN]
    DevBuf<uint32_t> d_sr_digits;    // [2][16][kN]
    DevBuf<uint32_t> d_sr_prod;      // [2][2][kN]
    DevBuf<uint32_t> d_split_trlwe;  // [16][2][1024]

    PinnedBuf<uint32_t> h_tlwe_in;
    PinnedBuf<uint32_t> h_tlwe_out;

    // Cached CUDA Graph for full end-to-end device refresh (pack + boot + switch + extract!)
    struct GraphKey {
        void* d_out = nullptr;
        const void* d_in = nullptr;
        std::size_t out_stride = 0;
        std::size_t in_stride = 0;
        std::size_t count = 0;
        bool to_trlwe = false;
        bool operator==(const GraphKey& o) const {
            return d_out == o.d_out && d_in == o.d_in &&
                   out_stride == o.out_stride && in_stride == o.in_stride &&
                   count == o.count && to_trlwe == o.to_trlwe;
        }
    };
    mutable GraphKey cached_key{};
    mutable cudaGraph_t cached_graph = nullptr;
    mutable cudaGraphExec_t cached_exec = nullptr;

    ~Impl() {
        if (cached_exec) cudaGraphExecDestroy(cached_exec);
        if (cached_graph) cudaGraphDestroy(cached_graph);
    }

    std::size_t totalBytes() const {
        return boot->deviceBytes() + d_aux_primes.bytes() + d_aux_fwd_w2.bytes() +
               d_aux_inv_w2.bytes() + d_pack_pids.bytes() + d_sr_pids.bytes() +
               d_pack_key.bytes() + d_subring_key.bytes() + d_in_tlwe.bytes() +
               d_out_tlwe.bytes() + d_pack_digits.bytes() + d_pack_part.bytes() +
               d_pack_2p.bytes() + d_rlwe_in_q0.bytes() + d_rlwe_out_q0.bytes() +
               d_rlwe_u32.bytes() + d_sr_digits.bytes() + d_sr_prod.bytes() +
               d_split_trlwe.bytes();
    }

    void runEndToEnd(uint32_t* d_out, std::size_t out_stride,
                     const uint32_t* d_in_tlwe_ptr, std::size_t in_stride,
                     int count, bool to_trlwe,
                     CKKSRns32BooleanTimings* timings,
                     cudaStream_t stream) const {
        cudaEvent_t ev0 = nullptr, ev1 = nullptr, ev2 = nullptr, ev3 = nullptr;
        if (timings) {
            CuSafeCall(cudaEventCreate(&ev0));
            CuSafeCall(cudaEventCreate(&ev1));
            CuSafeCall(cudaEventCreate(&ev2));
            CuSafeCall(cudaEventCreate(&ev3));
            CuSafeCall(cudaEventRecord(ev0, stream));
        }

        const int smem_bytes = kN * static_cast<int>(sizeof(uint32_t));
        // Stage 1: Fast 2-prime, 2-digit (16-bit signed) TLWE -> RLWE Packing
        {
            dim3 grid(kPackRows, 2);
            rns16384_fwd_unpack_tlwe16_kernel<<<grid, 1024, smem_bytes, stream>>>(
                d_pack_digits.ptr, d_in_tlwe_ptr, in_stride, count, slot_stride,
                kPackRows, d_aux_fwd_w2.ptr, d_aux_primes.ptr, d_pack_pids.ptr);
        }
        {
            dim3 block(256);
            dim3 grid((kN / 4) / 256, kPackSplits, 2);
            rns16384_packing_mac_splitk_kernel<<<grid, block, 0, stream>>>(
                d_pack_part.ptr, d_pack_digits.ptr, d_pack_key.ptr, kPackRows,
                kPackSplits, d_pack_pids.ptr, d_aux_primes.ptr);
        }
        {
            dim3 block(256);
            dim3 grid(kN / 256, 2);
            rns16384_packing_reduce_splitk_kernel<<<grid, block, 0, stream>>>(
                d_pack_2p.ptr, d_pack_part.ptr, kPackSplits, d_pack_pids.ptr,
                d_aux_primes.ptr);
        }
        {
            dim3 grid(2, 2);
            ntt16384_inv_indexed_kernel<<<grid, 1024, smem_bytes, stream>>>(
                d_pack_2p.ptr, d_pack_2p.ptr, d_aux_inv_w2.ptr, d_aux_primes.ptr,
                d_pack_pids.ptr, 2, 2, 2);
        }
        {
            dim3 block(256);
            dim3 grid(kN / 256, 2);
            rns16384_packing_finish_q0_kernel<<<grid, block, 0, stream>>>(
                d_rlwe_in_q0.ptr, d_pack_2p.ptr, d_in_tlwe_ptr, in_stride, count,
                slot_stride, static_cast<int>(L::n), q0, q_aux, q_aux_inv_q0,
                q_aux_inv_q0_q, q0_recip, quarter_q0);
        }
        if (timings) CuSafeCall(cudaEventRecord(ev1, stream));

        // Stage 2: Native 32-bit RNS Discrete-CKKS 1-bit Bootstrapping!
        // Note: When capturing our outer graph (timings==nullptr), boot runs eager kernels
        // so the ENTIRE pack + boot + switch + extract lives in ONE single CUDA Graph!
        boot->bootstrapRLWEDevice(d_rlwe_out_q0.ptr, d_rlwe_in_q0.ptr,
                                  timings ? &timings->bootstrap : nullptr,
                                  stream);
        if (timings) CuSafeCall(cudaEventRecord(ev2, stream));

        // Stage 3: ModSwitch q0 -> 2^32 + 16-row Base-4 Subring Switch + Extract!
        {
            dim3 block(256);
            dim3 grid(kN / 256, 2);
            rns16384_modswitch_q0_to_u32_kernel<<<grid, block, 0, stream>>>(
                d_rlwe_u32.ptr, d_rlwe_out_q0.ptr, q0);
        }
        {
            dim3 grid(16, 2);
            rns16384_subring_decompose_fwd_kernel<<<grid, 1024, smem_bytes, stream>>>(
                d_sr_digits.ptr, d_rlwe_u32.ptr + kN, d_aux_fwd_w2.ptr,
                d_aux_primes.ptr, d_sr_pids.ptr);
        }
        {
            dim3 block(256);
            dim3 grid((kN / 4) / 256, 2);
            rns16384_subring_mac_kernel<<<grid, block, 0, stream>>>(
                d_sr_prod.ptr, d_sr_digits.ptr, d_subring_key.ptr, d_sr_pids.ptr,
                d_aux_primes.ptr);
        }
        {
            dim3 grid(2, 2);
            ntt16384_inv_indexed_kernel<<<grid, 1024, smem_bytes, stream>>>(
                d_sr_prod.ptr, d_sr_prod.ptr, d_aux_inv_w2.ptr, d_aux_primes.ptr,
                d_sr_pids.ptr, 2, 2, 2);
        }
        {
            dim3 block(256);
            dim3 grid(kN / 256);
            rns16384_subring_crt_split_kernel<<<grid, block, 0, stream>>>(
                d_split_trlwe.ptr, d_sr_prod.ptr, d_rlwe_u32.ptr, sr_p0, sr_p1,
                sr_inv_p0_p1, sr_inv_p0_p1_q, sr_M_mod_2_32);
        }
        if (to_trlwe) {
            rns16384_subring_extract_to_trlwe_kernel<<<static_cast<unsigned>(count),
                                                       256, 0, stream>>>(
                d_out, d_split_trlwe.ptr, count, slot_stride);
        } else {
            rns16384_subring_extract_tlwe_kernel<<<static_cast<unsigned>(count),
                                                   256, 0, stream>>>(
                d_out, out_stride, d_split_trlwe.ptr, count, slot_stride);
        }

        if (timings) {
            CuSafeCall(cudaEventRecord(ev3, stream));
            CuSafeCall(cudaEventSynchronize(ev3));
            float m01 = 0, m12 = 0, m23 = 0, m03 = 0;
            CuSafeCall(cudaEventElapsedTime(&m01, ev0, ev1));
            CuSafeCall(cudaEventElapsedTime(&m12, ev1, ev2));
            CuSafeCall(cudaEventElapsedTime(&m23, ev2, ev3));
            CuSafeCall(cudaEventElapsedTime(&m03, ev0, ev3));
            timings->packing_seconds += m01 * 1e-3;
            timings->bootstrap_seconds += m12 * 1e-3;
            timings->switching_seconds += m23 * 1e-3;
            timings->total_seconds += m03 * 1e-3;
            cudaEventDestroy(ev0);
            cudaEventDestroy(ev1);
            cudaEventDestroy(ev2);
            cudaEventDestroy(ev3);
        }
    }

    void runWithGraph(uint32_t* d_out, std::size_t out_stride,
                      const uint32_t* d_in_tlwe_ptr, std::size_t in_stride,
                      std::size_t count, bool to_trlwe,
                      CKKSRns32BooleanTimings* timings,
                      cudaStream_t stream) const {
        if (!use_cuda_graph || timings != nullptr) {
            runEndToEnd(d_out, out_stride, d_in_tlwe_ptr, in_stride,
                        static_cast<int>(count), to_trlwe, timings, stream);
            return;
        }
        GraphKey key{d_out, d_in_tlwe_ptr, out_stride, in_stride, count, to_trlwe};
        if (cached_exec && cached_key == key) {
            CuSafeCall(cudaGraphLaunch(cached_exec, stream));
            return;
        }
        cudaStream_t cap_stream = stream;
        bool own_stream = (stream == nullptr);
        if (own_stream) CuSafeCall(cudaStreamCreate(&cap_stream));

        if (cached_exec) {
            cudaGraphExecDestroy(cached_exec);
            cached_exec = nullptr;
        }
        if (cached_graph) {
            cudaGraphDestroy(cached_graph);
            cached_graph = nullptr;
        }
        CuSafeCall(cudaStreamBeginCapture(cap_stream, cudaStreamCaptureModeGlobal));
        runEndToEnd(d_out, out_stride, d_in_tlwe_ptr, in_stride,
                    static_cast<int>(count), to_trlwe, nullptr, cap_stream);
        CuSafeCall(cudaStreamEndCapture(cap_stream, &cached_graph));
        CuSafeCall(cudaGraphInstantiate(&cached_exec, cached_graph, nullptr,
                                        nullptr, 0));
        cached_key = key;

        CuSafeCall(cudaGraphLaunch(cached_exec, cap_stream));
        if (own_stream) {
            CuSafeCall(cudaStreamSynchronize(cap_stream));
            cudaStreamDestroy(cap_stream);
        }
    }
};

CKKSRns32BooleanGpu::CKKSRns32BooleanGpu(const TFHEpp::Key<L>& tfhe_secret,
                                         std::size_t max_slots,
                                         bool use_cuda_graph, int gpuNum,
                                         uint64_t seed)
    : impl_(std::make_unique<Impl>()) {
    if (max_slots == 0 || max_slots > kMaxBatch ||
        !std::has_single_bit(max_slots))
        throw std::invalid_argument("max_slots must be power of 2 in [1, 16384]");

    impl_->gpu_num = gpuNum;
    impl_->max_slots = max_slots;
    impl_->use_cuda_graph = use_cuda_graph;

    // Inner discrete bootstrapper runs with use_cuda_graph=false so outer BooleanGpu
    // captures the ENTIRE (packing + bootstrap + subring switch + extract) into ONE graph!
    CKKSRns32DiscreteGpu::Config bcfg;
    bcfg.num_values = static_cast<int>(max_slots);
    bcfg.plaintext_bits = 1;
    bcfg.output_scale_ratio = 0.125;  // TFHE +-1/8 convention!
    bcfg.use_cuda_graph = false;
    impl_->boot = std::make_unique<CKKSRns32DiscreteGpu>(bcfg, gpuNum, seed);
    impl_->slot_stride = impl_->boot->slotStride();

    CuSafeCall(cudaSetDevice(gpuNum));
    CuSafeCall(cudaFuncSetAttribute(
        rns16384_fwd_unpack_tlwe16_kernel,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        kN * static_cast<int>(sizeof(uint32_t))));
    CuSafeCall(cudaFuncSetAttribute(
        rns16384_subring_decompose_fwd_kernel,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        kN * static_cast<int>(sizeof(uint32_t))));
    impl_->q0 = impl_->boot->q0();
    std::vector<uint32_t> used = {impl_->q0};
    impl_->q_aux = find_ntt_primes_around(std::pow(2.0, 29.0), 1, used)[0];
    // 2 exact 30-bit primes for subring switch mod 2^32 (prod > 2^59.9 >> 2^51!)
    impl_->sr_p0 = 1073479681u;
    impl_->sr_p1 = 1071513601u;

    const std::array<uint32_t, 4> aux_p = {impl_->q0, impl_->q_aux, impl_->sr_p0,
                                           impl_->sr_p1};
    std::vector<PrimeConst> h_pc(4);
    std::vector<uint2> h_fwd(4 * kN), h_inv(4 * kN);
    for (int i = 0; i < 4; ++i) {
        impl_->aux_ntts[i].init(aux_p[i]);
        h_pc[i] = impl_->aux_ntts[i].pc;
        std::memcpy(h_fwd.data() + i * kN, impl_->aux_ntts[i].fwd_w2.data(),
                    kN * sizeof(uint2));
        std::memcpy(h_inv.data() + i * kN, impl_->aux_ntts[i].inv_w2.data(),
                    kN * sizeof(uint2));
    }
    impl_->d_aux_primes.upload(h_pc);
    impl_->d_aux_fwd_w2.upload(h_fwd);
    impl_->d_aux_inv_w2.upload(h_inv);
    impl_->d_pack_pids.upload({0, 1});
    impl_->d_sr_pids.upload({2, 3});

    impl_->q_aux_inv_q0 = mod_inv_u32(impl_->q_aux % impl_->q0, impl_->q0);
    impl_->q_aux_inv_q0_q = make_shoup_q(impl_->q_aux_inv_q0, impl_->q0);
    impl_->q0_recip = impl_->aux_ntts[0].pc.recip;
    impl_->quarter_q0 = (impl_->q0 + 2u) >> 2;

    impl_->sr_inv_p0_p1 = mod_inv_u32(impl_->sr_p0 % impl_->sr_p1, impl_->sr_p1);
    impl_->sr_inv_p0_p1_q = make_shoup_q(impl_->sr_inv_p0_p1, impl_->sr_p1);
    impl_->sr_M_mod_2_32 = static_cast<uint32_t>(
        (static_cast<uint64_t>(impl_->sr_p0) * impl_->sr_p1) & 0xffffffffull);

    const auto& s_main = impl_->boot->mainSecret();
    std::mt19937_64 rng(seed ^ 0x9e3779b97f4a7c15ull);

    // 1. Generate 2-Prime, 2-Digit (16-bit signed) TLWE Packing Key (2048 rows!)
    //    Encrypts s_tfhe[word] * round(2 * Q_pack * 2^{16*half} / 2^32) under s_main!
    {
        std::array<std::vector<uint32_t>, 2> s_ntt;
        for (int l = 0; l < 2; ++l) {
            uint32_t mod = aux_p[l];
            s_ntt[l].resize(kN);
            for (int i = 0; i < kN; ++i)
                s_ntt[l][i] = (s_main[i] >= 0) ? static_cast<uint32_t>(s_main[i])
                                               : (mod - static_cast<uint32_t>(-s_main[i]));
            impl_->aux_ntts[l].forward(s_ntt[l].data());
        }
        const uint64_t Q_pack = static_cast<uint64_t>(impl_->q0) * impl_->q_aux;
        // scale0 = round(2 * Q_pack / 2^32), scale1 = round(2 * Q_pack / 2^16)
        const uint64_t scale0 =
            static_cast<uint64_t>(((static_cast<__uint128_t>(Q_pack) << 1) +
                                   (1ull << 31)) >>
                                  32);
        const uint64_t scale1 =
            static_cast<uint64_t>(((static_cast<__uint128_t>(Q_pack) << 1) +
                                   (1ull << 15)) >>
                                  16);

        std::vector<uint32_t> h_pk(
            static_cast<std::size_t>(2) * Impl::kPackRows * 2 * kN);
        std::vector<uint64_t> r_seeds(Impl::kPackRows);
        for (int r = 0; r < Impl::kPackRows; ++r) r_seeds[r] = rng();

#pragma omp parallel for schedule(static)
        for (int row = 0; row < Impl::kPackRows; ++row) {
            std::mt19937_64 lrng(r_seeds[row]);
            auto err = sample_gaussian(lrng, 3.2);
            const int word = row >> 1;
            const int half = row & 1;
            // Important: TFHEpp::Key<lvl1param> stores signed ternary {-1,0,1} in uint32_t!
            const int64_t s_bit =
                static_cast<int64_t>(static_cast<int32_t>(tfhe_secret[word]));
            const int64_t msg_const =
                s_bit * static_cast<int64_t>(half == 0 ? scale0 : scale1);

            std::vector<uint32_t> a_ntt(kN), e_ntt(kN);
            for (int l = 0; l < 2; ++l) {
                const auto& pc = impl_->aux_ntts[l].pc;
                const uint32_t mod = pc.p;
                std::uniform_int_distribution<uint32_t> udist(0u, mod - 1u);
                for (int i = 0; i < kN; ++i) a_ntt[i] = udist(lrng);
                for (int i = 0; i < kN; ++i) e_ntt[i] = signed_i64_mod_p(err[i], mod);
                // Add constant polynomial `msg_const` at coeff 0 BEFORE NTT!
                uint32_t mc = signed_i64_mod_p(msg_const, mod);
                e_ntt[0] += mc;
                if (e_ntt[0] >= mod) e_ntt[0] -= mod;
                impl_->aux_ntts[l].forward(e_ntt.data());

                uint32_t* d0 =
                    h_pk.data() +
                    (static_cast<std::size_t>(l) * Impl::kPackRows * 2 +
                     static_cast<std::size_t>(row) * 2 + 0) *
                        kN;
                uint32_t* d1 = d0 + kN;
                for (int i = 0; i < kN; ++i) {
                    uint32_t as = static_cast<uint32_t>(
                        (static_cast<uint64_t>(a_ntt[i]) * s_ntt[l][i]) % mod);
                    uint32_t b = (e_ntt[i] >= as) ? (e_ntt[i] - as)
                                                  : (e_ntt[i] + mod - as);
                    d0[i] = to_mont_host(b, pc);
                    d1[i] = to_mont_host(a_ntt[i], pc);
                }
            }
        }
        impl_->d_pack_key.upload(h_pk);
    }

    // 2. Generate 16-row Base-4 Subring Switch Key (s_main -> embedded tfhe_secret(X^16))
    //    TFHE convention: k_b - k_a * s_emb = +s_main * 2^{30 - 2*r} + e (sigma=256 mod 2^32)
    //    Stored in 2-prime Montgomery NTT (primes sr_p0, sr_p1), comp 0 = k_a, comp 1 = k_b!
    {
        std::vector<int8_t> s_emb(kN, 0);
        for (std::size_t j = 0; j < L::n; ++j)
            s_emb[j * 16] = static_cast<int8_t>(tfhe_secret[j]);
        std::vector<uint32_t> s_emb_ntt0(kN), s_emb_ntt1(kN);
        for (int i = 0; i < kN; ++i) {
            s_emb_ntt0[i] = (s_emb[i] >= 0) ? static_cast<uint32_t>(s_emb[i])
                                            : (impl_->sr_p0 - static_cast<uint32_t>(-s_emb[i]));
            s_emb_ntt1[i] = (s_emb[i] >= 0) ? static_cast<uint32_t>(s_emb[i])
                                            : (impl_->sr_p1 - static_cast<uint32_t>(-s_emb[i]));
        }
        impl_->aux_ntts[2].forward(s_emb_ntt0.data());
        impl_->aux_ntts[3].forward(s_emb_ntt1.data());

        std::vector<uint32_t> h_sr(static_cast<std::size_t>(2) * 16 * 2 * kN);
        std::uniform_int_distribution<uint32_t> u32dist(0u, 0xffffffffu);
        for (int r = 0; r < 16; ++r) {
            auto err = sample_gaussian(rng, 256.0);
            std::vector<uint32_t> ka(kN), kb(kN);
            for (int i = 0; i < kN; ++i) ka[i] = u32dist(rng);

            // Compute ka * s_emb mod 2^32 exactly using 2-prime NTT!
            std::vector<uint32_t> a0(kN), a1(kN);
            for (int i = 0; i < kN; ++i) {
                int32_t s = static_cast<int32_t>(ka[i]);
                a0[i] = signed_i64_mod_p(s, impl_->sr_p0);
                a1[i] = signed_i64_mod_p(s, impl_->sr_p1);
            }
            impl_->aux_ntts[2].forward(a0.data());
            impl_->aux_ntts[3].forward(a1.data());
            for (int i = 0; i < kN; ++i) {
                a0[i] = static_cast<uint32_t>(
                    (static_cast<uint64_t>(a0[i]) * s_emb_ntt0[i]) % impl_->sr_p0);
                a1[i] = static_cast<uint32_t>(
                    (static_cast<uint64_t>(a1[i]) * s_emb_ntt1[i]) % impl_->sr_p1);
            }
            impl_->aux_ntts[2].inverse(a0.data());
            impl_->aux_ntts[3].inverse(a1.data());

            const int shift = 30 - 2 * r;
            for (int i = 0; i < kN; ++i) {
                // Exact 2-prime Garner CRT mod 2^32
                uint32_t r0 = a0[i], r1 = a1[i];
                uint32_t r0_p1 = (r0 >= impl_->sr_p1) ? (r0 - impl_->sr_p1) : r0;
                uint32_t diff = (r1 + impl_->sr_p1 - r0_p1) % impl_->sr_p1;
                uint32_t d1 = static_cast<uint32_t>(
                    (static_cast<uint64_t>(diff) * impl_->sr_inv_p0_p1) % impl_->sr_p1);
                uint32_t as_u32 = r0 + impl_->sr_p0 * d1;
                if (d1 > (impl_->sr_p1 >> 1)) as_u32 -= impl_->sr_M_mod_2_32;

                uint32_t msg = static_cast<uint32_t>(static_cast<int32_t>(s_main[i]))
                               << shift;
                kb[i] = as_u32 + msg + static_cast<uint32_t>(err[i]);
            }

            // Transform centered (ka, kb) into 2-prime Montgomery NTT!
            for (int l = 0; l < 2; ++l) {
                const auto& ntt = impl_->aux_ntts[2 + l];
                const auto& pc = ntt.pc;
                std::vector<uint32_t> fa(kN), fb(kN);
                for (int i = 0; i < kN; ++i) {
                    fa[i] = signed_i64_mod_p(static_cast<int32_t>(ka[i]), pc.p);
                    fb[i] = signed_i64_mod_p(static_cast<int32_t>(kb[i]), pc.p);
                }
                ntt.forward(fa.data());
                ntt.forward(fb.data());
                uint32_t* d0 = h_sr.data() +
                               (static_cast<std::size_t>(l) * 16 * 2 + r * 2 + 0) * kN;
                uint32_t* d1 = d0 + kN;
                for (int i = 0; i < kN; ++i) {
                    d0[i] = to_mont_host(fa[i], pc);
                    d1[i] = to_mont_host(fb[i], pc);
                }
            }
        }
        impl_->d_subring_key.upload(h_sr);
    }

    // 3. Allocate static workspace
    impl_->d_in_tlwe.alloc(max_slots * (L::n + 1));
    impl_->d_out_tlwe.alloc(max_slots * (L::n + 1));
    impl_->d_pack_digits.alloc(static_cast<std::size_t>(2) * Impl::kPackRows * kN);
    impl_->d_pack_part.alloc(static_cast<std::size_t>(2) * Impl::kPackSplits * 2 * kN);
    impl_->d_pack_2p.alloc(2 * 2 * kN);
    impl_->d_rlwe_in_q0.alloc(2 * kN);
    impl_->d_rlwe_out_q0.alloc(2 * kN);
    impl_->d_rlwe_u32.alloc(2 * kN);
    impl_->d_sr_digits.alloc(2 * 16 * kN);
    impl_->d_sr_prod.alloc(2 * 2 * kN);
    impl_->d_split_trlwe.alloc(16 * 2 * L::n);
    impl_->h_tlwe_in.alloc(max_slots * (L::n + 1));
    impl_->h_tlwe_out.alloc(max_slots * (L::n + 1));
}

CKKSRns32BooleanGpu::~CKKSRns32BooleanGpu() = default;
CKKSRns32BooleanGpu::CKKSRns32BooleanGpu(CKKSRns32BooleanGpu&&) noexcept = default;
CKKSRns32BooleanGpu& CKKSRns32BooleanGpu::operator=(CKKSRns32BooleanGpu&&) noexcept = default;

std::size_t CKKSRns32BooleanGpu::maxSlots() const { return impl_->max_slots; }
double CKKSRns32BooleanGpu::logQLP() const { return impl_->boot->logQLP(); }
std::size_t CKKSRns32BooleanGpu::deviceBytes() const { return impl_->totalBytes(); }
int CKKSRns32BooleanGpu::gpuNum() const { return impl_->gpu_num; }

void CKKSRns32BooleanGpu::refreshDevice(L::T* d_out_tlwe, std::size_t out_stride,
                                        const L::T* d_in_tlwe,
                                        std::size_t in_stride, std::size_t count,
                                        CKKSRns32BooleanTimings* timings,
                                        cudaStream_t stream) const {
    if (count == 0 || count > impl_->max_slots)
        throw std::invalid_argument("invalid RNS32 Boolean GPU batch size");
    if (in_stride < L::n + 1 || out_stride < L::n + 1)
        throw std::invalid_argument("invalid TLWE stride");
    CuSafeCall(cudaSetDevice(impl_->gpu_num));
    impl_->runWithGraph(d_out_tlwe, out_stride, d_in_tlwe, in_stride, count,
                        /*to_trlwe=*/false, timings, stream);
}

void CKKSRns32BooleanGpu::refreshDeviceToTRLWE(L::T* d_out_trlwe,
                                               const L::T* d_in_tlwe,
                                               std::size_t in_stride,
                                               std::size_t count,
                                               CKKSRns32BooleanTimings* timings,
                                               cudaStream_t stream) const {
    if (count == 0 || count > impl_->max_slots)
        throw std::invalid_argument("invalid RNS32 Boolean GPU batch size");
    if (in_stride < L::n + 1)
        throw std::invalid_argument("invalid TLWE stride");
    CuSafeCall(cudaSetDevice(impl_->gpu_num));
    impl_->runWithGraph(d_out_trlwe, 2 * L::n, d_in_tlwe, in_stride, count,
                        /*to_trlwe=*/true, timings, stream);
}

void CKKSRns32BooleanGpu::refresh(std::vector<TFHEpp::TLWE<L>>& out,
                                  const std::vector<TFHEpp::TLWE<L>>& in,
                                  CKKSRns32BooleanTimings* timings,
                                  cudaStream_t stream) const {
    if (in.empty() || in.size() > impl_->max_slots)
        throw std::invalid_argument("invalid RNS32 Boolean batch size");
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
    CuSafeCall(cudaStreamSynchronize(stream));
    out.resize(count);
    std::memcpy(out.data(), impl_->h_tlwe_out.ptr, tlwe_bytes);
}

// ---------------------------------------------------------------------------
// Low-Level Self-Test: Length-16384 NTT, Bit-Exact Fused ModDown+Rescale (Sec 4.5),
// and Sparse Plaintext Compression (Sec 5.4)!
// ---------------------------------------------------------------------------
bool CKKSRns32GpuSelfTest(int gpuNum) {
    CuSafeCall(cudaSetDevice(gpuNum));
    std::vector<uint32_t> used;
    auto q_primes = find_ntt_primes_around(std::pow(2.0, 25.0), 6, used);
    auto p_primes = find_ntt_primes_around(std::pow(2.0, 27.0), 3, used);
    Rns32Context ctx;
    ctx.init(q_primes, p_primes, {}, 3, gpuNum);

    std::mt19937_64 rng(0xabcdef1234567890ull);
    const int n_all = ctx.L + 1 + ctx.num_P;

    // 1. Length-16384 Single-CTA NTT exact match against Host reference + roundtrip!
    {
        std::vector<uint32_t> h_in(n_all * kN), h_gpu_fwd(n_all * kN),
            h_gpu_rt(n_all * kN);
        for (int p = 0; p < n_all; ++p) {
            std::uniform_int_distribution<uint32_t> ud(0u, ctx.primes[p] - 1u);
            for (int i = 0; i < kN; ++i) h_in[p * kN + i] = ud(rng);
        }
        DevBuf<uint32_t> d_buf;
        d_buf.upload(h_in);
        ctx.launch_ntt_fwd(d_buf.ptr, d_buf.ptr, ctx.d_ext_pids[ctx.L].ptr, n_all,
                           1, 1, 1, nullptr);
        CuSafeCall(cudaMemcpy(h_gpu_fwd.data(), d_buf.ptr,
                              h_gpu_fwd.size() * sizeof(uint32_t),
                              cudaMemcpyDeviceToHost));
        for (int p = 0; p < n_all; ++p) {
            std::vector<uint32_t> ref(h_in.begin() + p * kN,
                                      h_in.begin() + (p + 1) * kN);
            ctx.ntts[p].forward(ref.data());
            for (int i = 0; i < kN; ++i) {
                if (h_gpu_fwd[p * kN + i] != ref[i]) {
                    std::cerr << "NTT16384 fwd mismatch prime " << p << " idx "
                              << i << " got " << h_gpu_fwd[p * kN + i]
                              << " exp " << ref[i] << "\n";
                    return false;
                }
            }
        }
        ctx.launch_ntt_inv(d_buf.ptr, d_buf.ptr, ctx.d_ext_pids[ctx.L].ptr, n_all,
                           1, 1, 1, nullptr);
        CuSafeCall(cudaMemcpy(h_gpu_rt.data(), d_buf.ptr,
                              h_gpu_rt.size() * sizeof(uint32_t),
                              cudaMemcpyDeviceToHost));
        if (h_gpu_rt != h_in) {
            std::cerr << "NTT16384 roundtrip mismatch!\n";
            return false;
        }
    }

    // 2. Sec 4.5 Fused ModDown + Rescale bit-exactness vs unfused ModDown then Rescale!
    {
        const int lvl = ctx.L;
        const int num_ext = lvl + 1 + ctx.num_P;
        std::vector<uint32_t> h_ext(num_ext * 2 * kN);
        for (int p = 0; p < num_ext; ++p) {
            std::uniform_int_distribution<uint32_t> ud(0u, ctx.primes[p] - 1u);
            for (int i = 0; i < 2 * kN; ++i) h_ext[p * 2 * kN + i] = ud(rng);
        }
        DevBuf<uint32_t> d_ext, d_unfused_mid, d_unfused_out, d_fused_out, d_c, d_y;
        d_ext.upload(h_ext);
        d_unfused_mid.alloc((lvl + 1) * 2 * kN);
        d_unfused_out.alloc(lvl * 2 * kN);
        d_fused_out.alloc(lvl * 2 * kN);
        d_c.alloc((ctx.num_P + 1) * 2 * kN);
        d_y.alloc((lvl + 1) * 2 * kN);

        // Unfused: ModDown (Q_l*P -> Q_l) then Rescale (Q_l -> Q_{l-1})
        ctx.run_moddown(d_unfused_mid.ptr, d_ext.ptr, nullptr, d_c.ptr, d_y.ptr,
                        lvl, 1, nullptr);
        ctx.run_rescale(d_unfused_out.ptr, d_unfused_mid.ptr, d_c.ptr, d_y.ptr,
                        lvl, 1, nullptr);
        // Fused (Sec 4.5): Q_l*P -> Q_{l-1} directly!
        ctx.run_fused_moddown_rescale(d_fused_out.ptr, d_ext.ptr, d_c.ptr, d_y.ptr,
                                      lvl, 1, nullptr);
        std::vector<uint32_t> h_unf(lvl * 2 * kN), h_fus(lvl * 2 * kN);
        CuSafeCall(cudaMemcpy(h_unf.data(), d_unfused_out.ptr,
                              h_unf.size() * sizeof(uint32_t),
                              cudaMemcpyDeviceToHost));
        CuSafeCall(cudaMemcpy(h_fus.data(), d_fused_out.ptr,
                              h_fus.size() * sizeof(uint32_t),
                              cudaMemcpyDeviceToHost));
        if (h_unf != h_fus) {
            for (std::size_t i = 0; i < h_unf.size(); ++i) {
                if (h_unf[i] != h_fus[i]) {
                    std::cerr << "Sec 4.5 Fused ModDown+Rescale mismatch at " << i
                              << ": unf=" << h_unf[i] << " fus=" << h_fus[i] << "\n";
                    return false;
                }
            }
        }
    }

    // 3. Sec 5.4 Sparse Block-Constant Plaintext Compression bit-exactness!
    {
        const int per = 32;
        const int g = kN / (2 * per);
        std::vector<std::complex<double>> z(per);
        for (int i = 0; i < per; ++i)
            z[i] = {std::cos(0.17 * i + 0.3), std::sin(0.29 * i - 0.5)};
        std::vector<int64_t> poly;
        encode_periodic_slots_to_poly(poly, z, per, std::pow(2.0, 22.0));
        std::vector<uint32_t> ntt_v(kN);
        for (int i = 0; i < kN; ++i)
            ntt_v[i] = signed_i64_mod_p(poly[i], ctx.primes[0]);
        ctx.ntts[0].forward(ntt_v.data());
        for (int blk = 0; blk < 2 * per; ++blk) {
            uint32_t rep = ntt_v[blk * g];
            for (int off = 1; off < g; ++off) {
                if (ntt_v[blk * g + off] != rep) {
                    std::cerr << "Sec 5.4 block-constant check failed at blk=" << blk
                              << " off=" << off << "\n";
                    return false;
                }
            }
        }
    }

    return true;
}

}  // namespace cufhe
#endif
