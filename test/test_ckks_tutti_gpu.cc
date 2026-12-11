#include <include/ckks_tutti_gpu.cuh>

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

template <class CP>
double audit_pre_switch(const TFHEpp::CKKSCiphertext<CP, 32, 29>& ct,
                        const TFHEpp::Key<CP>& dense, std::size_t count) {
    auto values = std::make_unique<std::array<double, CP::n>>();
    TFHEpp::ckksDecrypt<CP, 32, 29>(*values, ct, dense);
    double worst = 0.0;
    for (std::size_t i = 0; i < count; ++i)
        worst = std::max(worst, std::abs(std::abs((*values)[i]) - 1.0) / 8.0);
    return worst;
}

int test_ll13_real(int gpu, int reps, bool compare_cpu) {
    using namespace TFHEpp;
    using Config = CKKSTuttiLL13Config;
    using Schedule = CKKSTuttiSchedule<Config>;
    using P = Schedule::Param;

    std::cout << "\n=== TUTTI LL13 Real-Slot CKKS Bootstrapping (N=" << P::n
              << ", blocks=" << Schedule::blocks << ") ===\n";
    auto t0 = Clock::now();
    auto dense = std::make_unique<Key<P>>();
    auto sparse = std::make_unique<Key<P>>();
    CKKSTuttiDenseKeyGen<P>(*dense, Config::dense_weight);
    CKKSTuttiSparseKeyGen<Schedule>(*sparse);
    auto key = std::make_unique<CKKSTuttiKey<Schedule>>();
    CKKSTuttiKeyGen(*key, *dense, *sparse);
    std::cout << "CPU KeyGen + Prepare: " << std::fixed << std::setprecision(3)
              << since(t0) << " s\n";

    t0 = Clock::now();
    cufhe::CKKSTuttiGpuLL13 gpu_ctx(*key, gpu);
    std::cout << "GPU Upload + NTT Prep: " << since(t0) << " s (VRAM "
              << (static_cast<double>(gpu_ctx.deviceBytes()) / (1024.0 * 1024.0))
              << " MiB)\n";

    auto slots = std::make_unique<CKKSSlotVector<P>>();
    auto decoded = std::make_unique<CKKSSlotVector<P>>();
    const double count = static_cast<double>(slots->size());
    for (std::size_t i = 0; i < slots->size(); ++i)
        (*slots)[i] = Config::message_bound *
                      (2.0 * static_cast<double>(i) / count - 1.0);

    auto input = std::make_unique<Schedule::Input>();
    ckksSlotEncrypt<P>(*input, *slots, *dense);

    auto cpu_out = std::make_unique<Schedule::Output>();
    if (compare_cpu) {
        CKKSTuttiTimings cpu_t;
        t0 = Clock::now();
        CKKSTuttiBootstrap(*cpu_out, *input, *key, &cpu_t);
        double cpu_s = since(t0);
        ckksSlotDecrypt<P>(*decoded, *cpu_out, *dense);
        double worst = 0, sq = 0;
        for (std::size_t i = 0; i < slots->size(); ++i) {
            double err = std::abs((*decoded)[i] - (*slots)[i]);
            worst = std::max(worst, err);
            sq += err * err;
        }
        std::cout << "CPU bootstrap: " << cpu_s * 1e3 << " ms (linear "
                  << cpu_t.linear_seconds * 1e3 << ", accmul "
                  << cpu_t.accmul_seconds * 1e3 << ", tree "
                  << cpu_t.tree_seconds * 1e3 << ", finish "
                  << cpu_t.finish_seconds * 1e3 << "), worst "
                  << -std::log2(worst) << " bits, rms "
                  << -std::log2(std::sqrt(sq / count)) << " bits\n";
    }

    auto gpu_out = std::make_unique<Schedule::Output>();
    // Warm-up
    gpu_ctx.bootstrap(*gpu_out, *input);

    cufhe::CKKSTuttiGpuTimings gpu_t;
    double total_wall = 0.0;
    for (int r = 0; r < reps; ++r) {
        t0 = Clock::now();
        gpu_ctx.bootstrap(*gpu_out, *input, &gpu_t);
        total_wall += since(t0);
    }
    double mean_ms = (total_wall / reps) * 1e3;
    ckksSlotDecrypt<P>(*decoded, *gpu_out, *dense);
    double worst = 0, sq = 0;
    for (std::size_t i = 0; i < slots->size(); ++i) {
        double err = std::abs((*decoded)[i] - (*slots)[i]);
        worst = std::max(worst, err);
        sq += err * err;
    }
    std::cout << "GPU bootstrap (" << reps << " runs mean): " << mean_ms
              << " ms (linear+sparse " << (gpu_t.linear_seconds / reps) * 1e3
              << ", accmul " << (gpu_t.accmul_seconds / reps) * 1e3
              << ", tree " << (gpu_t.tree_seconds / reps) * 1e3 << ", finish "
              << (gpu_t.finish_seconds / reps) * 1e3 << "), worst "
              << -std::log2(worst) << " bits, rms "
              << -std::log2(std::sqrt(sq / count)) << " bits\n";

    if (compare_cpu) {
        auto cpu_dec = std::make_unique<CKKSSlotVector<P>>();
        ckksSlotDecrypt<P>(*cpu_dec, *cpu_out, *dense);
        double max_cpu_gpu_diff = 0.0;
        for (std::size_t i = 0; i < slots->size(); ++i)
            max_cpu_gpu_diff = std::max(
                max_cpu_gpu_diff, std::abs((*decoded)[i] - (*cpu_dec)[i]));
        std::cout << "Max |GPU - CPU| slot difference: " << std::scientific
                  << max_cpu_gpu_diff << std::fixed << "\n";
    }

    // Post-refresh multiplication check
    constexpr auto q = Schedule::output_log_q;
    constexpr auto scale = Schedule::output_log_delta;
    auto relin = std::make_unique<CKKSDDRelinKeyChain<P, q + scale, scale, 1>>();
    CKKSDDRelinKeyChainGen<P, q + scale, scale, 1>(*relin, *dense);
    auto squared = std::make_unique<CKKSCiphertext<P, q - scale, scale>>();
    CKKSMultRelinThenRescale<P>(*squared, *gpu_out, *gpu_out,
                                relin->template get<0>());
    ckksSlotDecrypt<P>(*decoded, *squared, *dense);
    double sq_worst = 0.0;
    for (std::size_t i = 0; i < slots->size(); ++i)
        sq_worst = std::max(
            sq_worst, std::abs((*decoded)[i] - (*slots)[i] * (*slots)[i]));
    std::cout << "Square after GPU refresh: worst " << -std::log2(sq_worst)
              << " bits\n";

    if (!(worst < 0.0625) || !(sq_worst < 0.125)) {
        std::cerr << "FAIL: TUTTI LL13 GPU precision below threshold!\n";
        return 1;
    }
    return 0;
}

int test_ll13_boolean(int gpu, int reps, bool compare_cpu) {
    using namespace TFHEpp;
    using Config = CKKSTuttiBooleanLL13Config;
    using Schedule = CKKSTuttiSchedule<Config>;
    using CP = Schedule::Param;
    using L = lvl1param;
    using RefreshKey = CKKSTuttiBooleanRefreshKey<Config, L>;

    std::cout << "\n=== TUTTI LL13 Boolean Batch Refresh (batch="
              << RefreshKey::batch << " TLWEs) ===\n";
    auto t0 = Clock::now();
    auto sk = std::make_unique<SecretKey>();
    const auto& secret = sk->key.getIndependent<L>();
    auto dense = std::make_unique<Key<CP>>();
    auto sparse = std::make_unique<Key<CP>>();
    CKKSTuttiDenseKeyGen<CP>(*dense, Config::dense_weight);
    CKKSTuttiSparseKeyGen<Schedule>(*sparse);
    auto key = std::make_unique<RefreshKey>();
    CKKSTuttiBooleanKeyGen(*key, secret, *dense, *sparse);
    std::cout << "CPU Boolean KeyGen + Prepare: " << std::fixed
              << std::setprecision(3) << since(t0) << " s\n";

    t0 = Clock::now();
    cufhe::CKKSTuttiBooleanGpuLL13 gpu_ctx(*key, gpu);
    std::cout << "GPU Boolean Upload + NTT Prep: " << since(t0) << " s (VRAM "
              << (static_cast<double>(gpu_ctx.deviceBytes()) / (1024.0 * 1024.0))
              << " MiB)\n";

    std::vector<TLWE<L>> in(RefreshKey::batch);
    std::vector<bool> bits(in.size());
    std::uniform_int_distribution<int> coin(0, 1);
    for (std::size_t i = 0; i < in.size(); ++i) {
        bits[i] = coin(generator) != 0;
        tlweSymEncrypt<L>(in[i], bits[i] ? L::μ : -L::μ, secret);
    }

    if (compare_cpu) {
        std::vector<TLWE<L>> cpu_out;
        CKKSTuttiBooleanTimings cpu_t;
        auto cpu_pre = std::make_unique<CKKSCiphertext<CP, 32, 29>>();
        t0 = Clock::now();
        CKKSTuttiBooleanRefresh(cpu_out, in, *key, &cpu_t, cpu_pre.get(), true);
        double cpu_ms = since(t0) * 1e3;
        double worst = 0.0;
        for (std::size_t i = 0; i < in.size(); ++i) {
            if (tlweSymDecrypt<L>(cpu_out[i], secret) != bits[i]) {
                std::cerr << "CPU bit flip at " << i << "\n";
                return 1;
            }
            double phase = std::ldexp(
                static_cast<double>(
                    std::bit_cast<std::int32_t>(tlweSymPhase<L>(cpu_out[i], secret))),
                -32);
            worst = std::max(worst, std::abs(phase - (bits[i] ? 0.125 : -0.125)));
        }
        std::cout << "CPU Boolean refresh: " << cpu_ms << " ms (pack "
                  << cpu_t.packing_seconds * 1e3 << ", boot "
                  << cpu_t.bootstrap_seconds * 1e3 << ", s2c "
                  << cpu_t.decoding_seconds * 1e3 << ", switch "
                  << cpu_t.switching_seconds * 1e3 << "), pre-switch err "
                  << audit_pre_switch<CP>(*cpu_pre, *dense, in.size())
                  << ", phase err " << worst << "\n";
    }

    // Warm-up GPU host-vector API
    std::vector<TLWE<L>> gpu_out;
    auto gpu_pre = std::make_unique<CKKSCiphertext<CP, 32, 29>>();
    gpu_ctx.refresh(gpu_out, in, nullptr, gpu_pre.get());

    // Measure host-vector API (includes H2D + D2H of 4096 TLWEs = 33.6 MB)
    cufhe::CKKSTuttiBooleanGpuTimings gpu_t;
    double wall_host = 0.0;
    for (int r = 0; r < reps; ++r) {
        t0 = Clock::now();
        gpu_ctx.refresh(gpu_out, in, &gpu_t);
        wall_host += since(t0);
    }

    double worst = 0.0;
    for (std::size_t i = 0; i < in.size(); ++i) {
        if (tlweSymDecrypt<L>(gpu_out[i], secret) != bits[i]) {
            std::cerr << "FAIL: GPU Boolean refresh flipped bit " << i << "\n";
            return 1;
        }
        double phase = std::ldexp(
            static_cast<double>(
                std::bit_cast<std::int32_t>(tlweSymPhase<L>(gpu_out[i], secret))),
            -32);
        worst = std::max(worst, std::abs(phase - (bits[i] ? 0.125 : -0.125)));
    }
    double pre_err = audit_pre_switch<CP>(*gpu_pre, *dense, in.size());
    std::cout << "GPU Boolean refresh (host-vector, " << reps
              << " runs mean): " << (wall_host / reps) * 1e3 << " ms"
              << " (" << ((wall_host / reps) * 1e6 / in.size()) << " us/bit)\n"
              << "  stages: pack " << (gpu_t.packing_seconds / reps) * 1e3
              << " ms, boot " << (gpu_t.bootstrap_seconds / reps) * 1e3
              << " ms (sparse " << (gpu_t.bootstrap.linear_seconds / reps) * 1e3
              << ", accmul " << (gpu_t.bootstrap.accmul_seconds / reps) * 1e3
              << ", tree " << (gpu_t.bootstrap.tree_seconds / reps) * 1e3
              << ", finish " << (gpu_t.bootstrap.finish_seconds / reps) * 1e3
              << "), s2c " << (gpu_t.decoding_seconds / reps) * 1e3
              << " ms, switch " << (gpu_t.switching_seconds / reps) * 1e3
              << " ms\n"
              << "  pre-switch err " << pre_err << ", output phase err "
              << worst << "\n";

    // Measure device-resident zero-copy API (no H2D/D2H)
    L::T* d_in = nullptr;
    L::T* d_out = nullptr;
    const std::size_t tlwe_bytes = in.size() * (L::n + 1) * sizeof(L::T);
    cudaSetDevice(gpu);
    cudaMalloc(&d_in, tlwe_bytes);
    cudaMalloc(&d_out, tlwe_bytes);
    cudaMemcpy(d_in, in.data(), tlwe_bytes, cudaMemcpyHostToDevice);
    gpu_ctx.refreshDevice(d_out, L::n + 1, d_in, L::n + 1, in.size());
    cudaDeviceSynchronize();

    t0 = Clock::now();
    for (int r = 0; r < reps; ++r) {
        gpu_ctx.refreshDevice(d_out, L::n + 1, d_in, L::n + 1, in.size());
    }
    cudaDeviceSynchronize();
    double dev_ms = (since(t0) / reps) * 1e3;
    std::cout << "GPU Boolean refresh (device-resident, " << reps
              << " runs mean): " << dev_ms << " ms ("
              << (dev_ms * 1e3 / in.size()) << " us/bit)\n";
    cudaFree(d_in);
    cudaFree(d_out);

    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    int gpu = argc > 1 ? std::atoi(argv[1]) : 0;
    int reps = argc > 2 ? std::atoi(argv[2]) : 5;
    std::string mode = argc > 3 ? argv[3] : "all";
    bool compare_cpu = (argc <= 4 || std::string(argv[4]) != "nocpu");

    std::cout << "Running CKKSTuttiGpuSelfTest on GPU " << gpu << "...\n";
    if (!cufhe::CKKSTuttiGpuSelfTest(gpu)) {
        std::cerr << "FAIL: CKKSTuttiGpuSelfTest failed!\n";
        return 1;
    }
    std::cout << "CKKSTuttiGpuSelfTest PASSED!\n";

    if (mode == "all" || mode == "real") {
        if (test_ll13_real(gpu, reps, compare_cpu) != 0) return 1;
    }
    if (mode == "all" || mode == "bool") {
        if (test_ll13_boolean(gpu, reps, compare_cpu) != 0) return 1;
    }
    std::cout << "\nALL CUDA TUTTI CKKS TESTS PASSED!\n";
    return 0;
}
