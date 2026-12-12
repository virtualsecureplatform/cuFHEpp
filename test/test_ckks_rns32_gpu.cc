#include <include/ckks_rns32_gpu.cuh>
#include <tfhe/key.hpp>
#include <tfhe/tlwe.hpp>

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;

double since(Clock::time_point t0) {
    return std::chrono::duration<double>(Clock::now() - t0).count();
}

int test_discrete_1bit(int num_values, int gpu, int reps) {
    cufhe::CKKSRns32DiscreteGpu::Config cfg;
    cfg.num_values = num_values;
    cfg.plaintext_bits = 1;
    cfg.output_scale_ratio = 0.125;  // +-1/8
    cfg.use_cuda_graph = true;

    auto t0 = Clock::now();
    cufhe::CKKSRns32DiscreteGpu ctx(cfg, gpu);
    double setup_s = since(t0);

    std::mt19937_64 rng(0x11223344ull + num_values);
    std::uniform_int_distribution<int> coin(0, 1);
    std::vector<int> bits(num_values);
    for (int i = 0; i < num_values; ++i) bits[i] = coin(rng);

    std::vector<uint32_t> in_c0, in_c1, out_c0, out_c1;
    ctx.encryptRLWE(in_c0, in_c1, bits, 0x99887766ull + num_values);

    // First run + verify exact correctness
    cufhe::CKKSRns32Timings st;
    ctx.bootstrapRLWE(out_c0, out_c1, in_c0, in_c1, &st);

    std::vector<double> phases;
    ctx.decryptRLWEPhase(phases, out_c0, out_c1);
    double worst_err = 0.0;
    int mismatches = 0;
    for (int i = 0; i < num_values; ++i) {
        double target = bits[i] ? 0.125 : -0.125;
        double err = std::abs(phases[i] - target);
        worst_err = std::max(worst_err, err);
        if ((phases[i] >= 0.0) != (bits[i] != 0)) ++mismatches;
    }

    // Measure device-resident CUDA Graph replay latency!
    uint32_t* d_in = nullptr;
    uint32_t* d_out = nullptr;
    const std::size_t rlwe_bytes =
        2 * cufhe::CKKSRns32DiscreteGpu::kRingDim * sizeof(uint32_t);
    cudaSetDevice(gpu);
    cudaMalloc(&d_in, rlwe_bytes);
    cudaMalloc(&d_out, rlwe_bytes);
    cudaMemcpy(d_in, in_c0.data(), rlwe_bytes / 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_in + cufhe::CKKSRns32DiscreteGpu::kRingDim, in_c1.data(),
               rlwe_bytes / 2, cudaMemcpyHostToDevice);

    // Warm-up (captures CUDA Graph!)
    ctx.bootstrapRLWEDevice(d_out, d_in);
    cudaDeviceSynchronize();

    double best_ms = 1e9, sum_ms = 0.0;
    for (int r = 0; r < reps; ++r) {
        auto tr0 = Clock::now();
        ctx.bootstrapRLWEDevice(d_out, d_in);
        cudaDeviceSynchronize();
        double ms = since(tr0) * 1e3;
        best_ms = std::min(best_ms, ms);
        sum_ms += ms;
    }

    // Verify graph output matches exact decryption!
    std::vector<uint32_t> g_c0(cufhe::CKKSRns32DiscreteGpu::kRingDim),
        g_c1(cufhe::CKKSRns32DiscreteGpu::kRingDim);
    cudaMemcpy(g_c0.data(), d_out, rlwe_bytes / 2, cudaMemcpyDeviceToHost);
    cudaMemcpy(g_c1.data(), d_out + cufhe::CKKSRns32DiscreteGpu::kRingDim,
               rlwe_bytes / 2, cudaMemcpyDeviceToHost);
    ctx.decryptRLWEPhase(phases, g_c0, g_c1);
    double graph_worst = 0.0;
    int graph_mismatches = 0;
    for (int i = 0; i < num_values; ++i) {
        double target = bits[i] ? 0.125 : -0.125;
        graph_worst = std::max(graph_worst, std::abs(phases[i] - target));
        if ((phases[i] >= 0.0) != (bits[i] != 0)) ++graph_mismatches;
    }

    cudaFree(d_in);
    cudaFree(d_out);

    std::cout << std::fixed << std::setprecision(2)
              << "  1-bit RLWE n=" << std::setw(5) << num_values
              << " (logQLP=" << ctx.logQLP() << "b, VRAM="
              << (static_cast<double>(ctx.deviceBytes()) / (1024.0 * 1024.0))
              << " MiB, setup=" << setup_s << "s): "
              << "graph mean=" << (sum_ms / reps) << " ms (best=" << best_ms
              << " ms, " << (sum_ms * 1e3 / reps / num_values) << " us/bit) | "
              << "eager=" << st.total_seconds * 1e3 << " ms "
              << "(omr=" << st.overmodraise_seconds * 1e3
              << ", cts=" << st.cts_seconds * 1e3
              << ", eval=" << st.eval_seconds * 1e3
              << ", stc=" << st.stc_seconds * 1e3 << ") | "
              << "worst_err=" << std::setprecision(5) << worst_err
              << " (graph=" << graph_worst << ")\n";

    if (mismatches != 0 || graph_mismatches != 0 || worst_err > 0.03) {
        std::cerr << "FAIL: 1-bit RLWE mismatches=" << mismatches
                  << " graph_mismatches=" << graph_mismatches
                  << " worst_err=" << worst_err << "\n";
        return 1;
    }
    return 0;
}

int test_discrete_2bit_lut(int num_values, int gpu, int reps) {
    // Arbitrary non-linear 2-bit LUT: f(0)=3, f(1)=0, f(2)=2, f(3)=1 -> mapped to [-0.375, -0.125, 0.125, 0.375]
    const std::vector<int> lut_int = {3, 0, 2, 1};
    const std::vector<double> lut_vals = {
        (lut_int[0] - 1.5) / 4.0, (lut_int[1] - 1.5) / 4.0,
        (lut_int[2] - 1.5) / 4.0, (lut_int[3] - 1.5) / 4.0};

    cufhe::CKKSRns32DiscreteGpu::Config cfg;
    cfg.num_values = num_values;
    cfg.plaintext_bits = 2;
    cfg.lut_values = lut_vals;
    cfg.output_scale_ratio = 1.0;  // lut_vals already scaled to [-0.375, 0.375]
    cfg.use_cuda_graph = true;

    auto t0 = Clock::now();
    cufhe::CKKSRns32DiscreteGpu ctx(cfg, gpu);
    double setup_s = since(t0);

    std::mt19937_64 rng(0x55667788ull + num_values);
    std::uniform_int_distribution<int> dist(0, 3);
    std::vector<int> msgs(num_values);
    for (int i = 0; i < num_values; ++i) msgs[i] = dist(rng);

    std::vector<uint32_t> in_c0, in_c1, out_c0, out_c1;
    ctx.encryptRLWE(in_c0, in_c1, msgs, 0x33445566ull + num_values);

    cufhe::CKKSRns32Timings st;
    ctx.bootstrapRLWE(out_c0, out_c1, in_c0, in_c1, &st);

    std::vector<double> phases;
    ctx.decryptRLWEPhase(phases, out_c0, out_c1);
    double worst_err = 0.0;
    int mismatches = 0;
    for (int i = 0; i < num_values; ++i) {
        double target = lut_vals[msgs[i]];
        worst_err = std::max(worst_err, std::abs(phases[i] - target));
        int dec = static_cast<int>(std::llround(phases[i] * 4.0 + 1.5));
        if (dec != lut_int[msgs[i]]) ++mismatches;
    }

    // Graph replay timing
    uint32_t *d_in = nullptr, *d_out = nullptr;
    const std::size_t rlwe_bytes =
        2 * cufhe::CKKSRns32DiscreteGpu::kRingDim * sizeof(uint32_t);
    cudaSetDevice(gpu);
    cudaMalloc(&d_in, rlwe_bytes);
    cudaMalloc(&d_out, rlwe_bytes);
    cudaMemcpy(d_in, in_c0.data(), rlwe_bytes / 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_in + cufhe::CKKSRns32DiscreteGpu::kRingDim, in_c1.data(),
               rlwe_bytes / 2, cudaMemcpyHostToDevice);
    ctx.bootstrapRLWEDevice(d_out, d_in);
    cudaDeviceSynchronize();

    double best_ms = 1e9, sum_ms = 0.0;
    for (int r = 0; r < reps; ++r) {
        auto tr0 = Clock::now();
        ctx.bootstrapRLWEDevice(d_out, d_in);
        cudaDeviceSynchronize();
        double ms = since(tr0) * 1e3;
        best_ms = std::min(best_ms, ms);
        sum_ms += ms;
    }
    cudaFree(d_in);
    cudaFree(d_out);

    std::cout << std::fixed << std::setprecision(2)
              << "  2-bit LUT  n=" << std::setw(5) << num_values
              << " (logQLP=" << ctx.logQLP() << "b, setup=" << setup_s
              << "s): graph mean=" << (sum_ms / reps) << " ms (best=" << best_ms
              << " ms) | eager=" << st.total_seconds * 1e3
              << " ms | worst_err=" << std::setprecision(5) << worst_err
              << " mismatches=" << mismatches << "\n";

    if (mismatches != 0) {
        std::cerr << "FAIL: 2-bit LUT had " << mismatches << " mismatches!\n";
        return 1;
    }
    return 0;
}

int test_boolean_tlwe_refresh(std::size_t count, int gpu, int reps) {
    using namespace TFHEpp;
    using L = lvl1param;
    auto sk = std::make_unique<SecretKey>();
    const auto& secret = sk->key.getSubset<L>();

    auto t0 = Clock::now();
    cufhe::CKKSRns32BooleanGpu gpu_ctx(secret, count, true, gpu);
    double setup_s = since(t0);

    std::vector<TLWE<L>> in(count), out;
    std::vector<bool> bits(count);
    std::uniform_int_distribution<int> coin(0, 1);
    for (std::size_t i = 0; i < count; ++i) {
        bits[i] = coin(generator) != 0;
        tlweSymEncrypt<L>(in[i], bits[i] ? L::μ : -L::μ, secret);
    }

    // Verify correctness via host API (with stage breakdown!)
    cufhe::CKKSRns32BooleanTimings st;
    gpu_ctx.refresh(out, in, &st);

    double worst = 0.0;
    double sum_sq = 0.0;
    int flips = 0;
    for (std::size_t i = 0; i < count; ++i) {
        if (tlweSymDecrypt<L>(out[i], secret) != bits[i]) ++flips;
        double phase = std::ldexp(
            static_cast<double>(
                std::bit_cast<std::int32_t>(tlweSymPhase<L>(out[i], secret))),
            -32);
        double err = std::abs(phase - (bits[i] ? 0.125 : -0.125));
        worst = std::max(worst, err);
        sum_sq += err * err;
    }
    double rms = std::sqrt(sum_sq / static_cast<double>(count));

    // For full batch (n=16384), also run 10 independent random ciphertexts (163,840 bits)
    // to measure empirical RMS and worst-slot tail across many independent masks/overflows!
    double multi_worst = worst;
    double multi_rms = rms;
    int multi_flips = flips;
    if (count == 16384) {
        double m_sq = sum_sq;
        std::size_t m_tot = count;
        for (int tr = 1; tr < 10; ++tr) {
            for (std::size_t i = 0; i < count; ++i) {
                bits[i] = coin(generator) != 0;
                tlweSymEncrypt<L>(in[i], bits[i] ? L::μ : -L::μ, secret);
            }
            gpu_ctx.refresh(out, in);
            for (std::size_t i = 0; i < count; ++i) {
                if (tlweSymDecrypt<L>(out[i], secret) != bits[i]) ++multi_flips;
                double phase = std::ldexp(
                    static_cast<double>(
                        std::bit_cast<std::int32_t>(tlweSymPhase<L>(out[i], secret))),
                    -32);
                double err = std::abs(phase - (bits[i] ? 0.125 : -0.125));
                multi_worst = std::max(multi_worst, err);
                m_sq += err * err;
            }
            m_tot += count;
        }
        multi_rms = std::sqrt(m_sq / static_cast<double>(m_tot));
    }

    // Measure device-resident zero-copy CUDA Graph latency!
    L::T *d_in = nullptr, *d_out = nullptr;
    const std::size_t tlwe_bytes = count * (L::n + 1) * sizeof(L::T);
    cudaSetDevice(gpu);
    cudaMalloc(&d_in, tlwe_bytes);
    cudaMalloc(&d_out, tlwe_bytes);
    cudaMemcpy(d_in, in.data(), tlwe_bytes, cudaMemcpyHostToDevice);

    // Warm-up (captures full pack+boot+switch+extract CUDA Graph!)
    gpu_ctx.refreshDevice(d_out, L::n + 1, d_in, L::n + 1, count);
    cudaDeviceSynchronize();

    double best_ms = 1e9, sum_ms = 0.0;
    for (int r = 0; r < reps; ++r) {
        auto tr0 = Clock::now();
        gpu_ctx.refreshDevice(d_out, L::n + 1, d_in, L::n + 1, count);
        cudaDeviceSynchronize();
        double ms = since(tr0) * 1e3;
        best_ms = std::min(best_ms, ms);
        sum_ms += ms;
    }

    // Verify device graph output!
    std::vector<TLWE<L>> g_out(count);
    cudaMemcpy(g_out.data(), d_out, tlwe_bytes, cudaMemcpyDeviceToHost);
    int g_flips = 0;
    double g_worst = 0.0;
    for (std::size_t i = 0; i < count; ++i) {
        if (tlweSymDecrypt<L>(g_out[i], secret) != bits[i]) ++g_flips;
        double phase = std::ldexp(
            static_cast<double>(
                std::bit_cast<std::int32_t>(tlweSymPhase<L>(g_out[i], secret))),
            -32);
        g_worst = std::max(g_worst, std::abs(phase - (bits[i] ? 0.125 : -0.125)));
    }
    cudaFree(d_in);
    cudaFree(d_out);

    std::cout << std::fixed << std::setprecision(2)
              << "  TLWE Boolean refresh n=" << std::setw(5) << count
              << " (VRAM="
              << (static_cast<double>(gpu_ctx.deviceBytes()) / (1024.0 * 1024.0))
              << " MiB, setup=" << setup_s << "s):\n"
              << "    device graph: mean=" << (sum_ms / reps)
              << " ms (best=" << best_ms << " ms, "
              << (sum_ms * 1e3 / reps / static_cast<double>(count))
              << " us/bit) | eager=" << st.total_seconds * 1e3 << " ms "
              << "(pack=" << st.packing_seconds * 1e3
              << ", boot=" << st.bootstrap_seconds * 1e3
              << " [omr=" << st.bootstrap.overmodraise_seconds * 1e3
              << ", cts=" << st.bootstrap.cts_seconds * 1e3
              << ", eval=" << st.bootstrap.eval_seconds * 1e3
              << ", stc=" << st.bootstrap.stc_seconds * 1e3
              << "], sw=" << st.switching_seconds * 1e3 << ")\n"
              << "    rms phase err=" << std::setprecision(5) << rms
              << ", max phase err=" << worst << " (graph=" << g_worst
              << "), flips=" << flips << "/" << g_flips;
    if (count == 16384) {
        std::cout << " | 10-trial (163,840 bits): rms=" << multi_rms
                  << ", max=" << multi_worst << ", flips=" << multi_flips;
    }
    std::cout << "\n";

    if (flips != 0 || g_flips != 0 || multi_flips != 0) {
        std::cerr << "FAIL: TLWE Boolean refresh flipped bits!\n";
        return 1;
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    int gpu = argc > 1 ? std::atoi(argv[1]) : 0;
    int reps = argc > 2 ? std::atoi(argv[2]) : 10;
    std::string mode = argc > 3 ? argv[3] : "all";

    std::cout << "Running CKKSRns32GpuSelfTest on GPU " << gpu << "...\n";
    if (!cufhe::CKKSRns32GpuSelfTest(gpu)) {
        std::cerr << "FAIL: CKKSRns32GpuSelfTest failed!\n";
        return 1;
    }
    std::cout << "CKKSRns32GpuSelfTest PASSED (NTT16384 + Sec 4.5 Fused ModDown+RS + Sec 5.4 Compression)!\n\n";

    if (mode == "all" || mode == "1bit") {
        std::cout << "=== 1-Bit Discrete-CKKS Functional Bootstrapping (N=16384, HT 128-bit) ===\n";
        for (int n : {64, 1024, 4096, 8192, 16384}) {
            if (test_discrete_1bit(n, gpu, reps) != 0) return 1;
        }
    }

    if (mode == "all" || mode == "2bit") {
        std::cout << "\n=== 2-Bit Arbitrary LUT Discrete-CKKS Functional Bootstrapping (N=16384) ===\n";
        for (int n : {64, 1024}) {
            if (test_discrete_2bit_lut(n, gpu, reps) != 0) return 1;
        }
    }

    if (mode == "all" || mode == "tlwe") {
        std::cout << "\n=== Native 32-bit RNS Boolean TLWE Batch Refresh (lvl1param, up to 16,384 bits) ===\n";
        for (std::size_t n : {std::size_t{1024}, std::size_t{4096},
                              std::size_t{8192}, std::size_t{16384}}) {
            if (test_boolean_tlwe_refresh(n, gpu, reps) != 0) return 1;
        }
    }

    std::cout << "\nALL NATIVE 32-BIT RNS DISCRETE-CKKS GPU TESTS PASSED!\n";
    return 0;
}
