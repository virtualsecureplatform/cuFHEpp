// End-to-end Homomorphic RAM verification and A100 benchmark:
// Compares on the EXACT SAME keys, initial encrypted RAM, and requests:
//   1. Full GPU RAM + GPU TUTTI CKKS Boolean Refresh
//   2. Full GPU RAM + GPU TFHE Batch Refresh (BootstrapTLWE2TRLWEBatch)
//   3. CPU Parallel-Demux RAM + GPU TUTTI CKKS Refresh (hybrid)
//   4. CPU Parallel-Demux RAM + CPU TUTTI CKKS Refresh (CPU baseline)
//
// Usage:
//   test_ckks_tutti_ram_gpu [address_bits: 8,10,12,13 or 0 for all]
//                           [measured_accesses: 1..7]
//                           [include_cpu: 0|1]
//                           [gpu: 0]
#include <include/bootstrap_gpu.cuh>
#include <include/ckks_rns32_gpu.cuh>
#include <include/ckks_tutti_gpu.cuh>
#include <include/cufhe_gpu.cuh>
#include <include/ram_gpu.cuh>
#include <include/tfhepp_keygen.hpp>
#include <tfhe/circuitbootstrapping.hpp>
#include <tfhe/detwfa.hpp>
#include <tfhe/gate.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

namespace {
using namespace TFHEpp;
using Clock = std::chrono::steady_clock;
using Config = CKKSTuttiBooleanLL13Config;
using Schedule = CKKSTuttiSchedule<Config>;
using CP = Schedule::Param;
using L = lvl1param;
using RefreshKey = CKKSTuttiBooleanRefreshKey<Config, L>;

double since(Clock::time_point t0) {
    return std::chrono::duration<double>(Clock::now() - t0).count();
}

struct Request {
    std::uint32_t address;
    bool enable;
    bool data;
};

struct RamBenchContext {
    const Key<L>& secret;
    const EvalKey& ek;
    const RefreshKey& cpu_tutti_key;
    const cufhe::CKKSTuttiBooleanGpuLL13& gpu_tutti;
    const cufhe::CKKSRns32BooleanGpu& gpu_rns32;
    int measured;
    bool include_cpu;
    int gpu;
};

// CPU Parallel-Demux RefreshableRAM using the exact same subset keys as GPU RAM.
template <std::size_t A, class RefreshFn>
TLWE<L> cpu_ram_access_subset(std::vector<TRLWE<L>>& memory,
                              const std::array<TLWE<L>, A>& address,
                              const TLWE<L>& write_enable,
                              const TLWE<L>& write_data, const EvalKey& ek,
                              RefreshFn&& refresh, double& t_addr,
                              double& t_read, double& t_write,
                              double& t_refresh) {
    constexpr std::size_t cells = std::size_t{1} << A;
    auto then = Clock::now();
    auto step_t = [&]() {
        auto now = Clock::now();
        double s = std::chrono::duration<double>(now - then).count();
        then = now;
        return s;
    };

    // Phase 1: Address CB (parallel OpenMP)
    auto selectors =
        std::make_unique<std::array<std::array<TRGSWFFT<L>, A>, 2>>();
#pragma omp parallel for schedule(dynamic)
    for (std::size_t i = 0; i < A; ++i) {
        TLWE<lvl0param> addr0;
        SubsetIdentityKeySwitch<lvl10param>(addr0, address[i],
                                            ek.getsubiksk<lvl10param>());
        CircuitBootstrappingSubsetWithInv<lvl02param, lvl21param>(
            (*selectors)[1][i], (*selectors)[0][i], addr0, ek);
    }
    t_addr += step_t();

    // Phase 2: Parallel CMUX Read Tree
    std::vector<TRLWE<L>> rtree(cells / 2);
    for (std::size_t bit = 0; bit < A; ++bit) {
        const std::size_t nodes = cells >> (bit + 1);
        const std::size_t stride = std::size_t{1} << bit;
#pragma omp parallel for schedule(static) if (nodes >= 64)
        for (std::size_t i = 0; i < nodes; ++i) {
            if (bit == 0)
                CMUXFFT<L>(rtree[i], (*selectors)[0][0], memory[2 * i],
                           memory[2 * i + 1]);
            else
                CMUXFFT<L>(rtree[2 * i * stride / 2], (*selectors)[0][bit],
                           rtree[2 * i * stride / 2],
                           rtree[(2 * i + 1) * stride / 2]);
        }
    }
    const TRLWE<L> selected = rtree[0];
    TLWE<L> result{};
    SampleExtractIndex<L>(result, selected, 0);
    t_read += step_t();

    // Phase 3: HomMUXwoSE + Parallel Demux Write Tree
    TRLWE<L> value;
    {
        TLWE<lvl0param> en0, d0, r0;
        SubsetIdentityKeySwitch<lvl10param>(en0, write_enable,
                                            ek.getsubiksk<lvl10param>());
        SubsetIdentityKeySwitch<lvl10param>(d0, write_data,
                                            ek.getsubiksk<lvl10param>());
        SubsetIdentityKeySwitch<lvl10param>(r0, result,
                                            ek.getsubiksk<lvl10param>());
        // HomMUXwoSE<lvl01param>: mux(en0, d0, r0) -> TRLWE<lvl1param>
        TLWE<lvl0param> temp1, temp0;
        for (std::size_t i = 0; i <= lvl0param::n; ++i) {
            temp1[i] = en0[i] + d0[i];
            temp0[i] = -en0[i] + r0[i];
        }
        temp1[lvl0param::n] -= lvl0param::μ;
        temp0[lvl0param::n] -= lvl0param::μ;
        TRLWE<L> u1, u0;
        BlindRotate<lvl01param>(u1, temp1, ek.getbkfft<lvl01param>(),
                                μpolygen<L, L::μ>());
        BlindRotate<lvl01param>(u0, temp0, ek.getbkfft<lvl01param>(),
                                μpolygen<L, L::μ>());
        for (std::size_t k = 0; k <= L::k; ++k)
            for (std::size_t i = 0; i < L::n; ++i)
                value[k][i] = u1[k][i] + u0[k][i];
        value[L::k][0] += L::μ;
    }
    std::vector<TRLWE<L>> wtree(cells);
    for (std::size_t k = 0; k <= L::k; ++k)
        for (std::size_t j = 0; j < L::n; ++j)
            wtree[0][k][j] = value[k][j] - selected[k][j];
    for (std::size_t bit = A; bit-- > 0;) {
        const std::size_t stride = std::size_t{1} << bit;
        const std::size_t nodes = cells >> (bit + 1);
#pragma omp parallel for schedule(static) if (nodes >= 64)
        for (std::size_t i = 0; i < nodes; ++i) {
            auto& zero = wtree[2 * i * stride];
            auto& one = wtree[(2 * i + 1) * stride];
            ExternalProduct<L>(one, zero, (*selectors)[1][bit]);
            for (std::size_t k = 0; k <= L::k; ++k)
                for (std::size_t j = 0; j < L::n; ++j) zero[k][j] -= one[k][j];
        }
    }
    std::vector<TLWE<L>> updated(cells);
#pragma omp parallel for schedule(static)
    for (std::size_t i = 0; i < cells; ++i) {
        for (std::size_t k = 0; k <= L::k; ++k)
            for (std::size_t j = 0; j < L::n; ++j)
                wtree[i][k][j] += memory[i][k][j];
        SampleExtractIndex<L>(updated[i], wtree[i], 0);
    }
    t_write += step_t();

    // Phase 4: Refresh + InvSampleExtract
    const auto refreshed = refresh(updated);
    for (std::size_t i = 0; i < cells; ++i)
        InvSampleExtractIndex<L>(memory[i], refreshed[i], 0);
    t_refresh += step_t();
    return result;
}

template <std::size_t A>
int run_size(const RamBenchContext& ctx) {
    constexpr std::size_t cells = std::size_t{1} << A;
    std::vector<Request> requests{
        {0, true, true},
        {static_cast<std::uint32_t>(cells - 1), true, false},
        {static_cast<std::uint32_t>(cells / 2 - 1), false, false},
        {0, false, false},
        {static_cast<std::uint32_t>(cells - 1), false, true},
        {static_cast<std::uint32_t>(cells / 2), true, true},
        {static_cast<std::uint32_t>(cells / 2), false, false},
        {1, true, false}};
    requests.resize(std::min<std::size_t>(
        requests.size(), static_cast<std::size_t>(ctx.measured + 1)));

    std::vector<TRLWE<L>> initial_mem(cells);
    for (std::size_t i = 0; i < cells; ++i) {
        Polynomial<L> msg{};
        msg[0] = (i & 1) ? L::μ : -L::μ;
        trlweSymEncrypt<L>(initial_mem[i], msg, ctx.secret);
    }
    std::vector<std::array<TLWE<L>, A>> addresses(requests.size());
    std::vector<TLWE<L>> enables(requests.size());
    std::vector<TLWE<L>> data(requests.size());
    for (std::size_t r = 0; r < requests.size(); ++r) {
        for (std::size_t i = 0; i < A; ++i) {
            tlweSymEncrypt<L>(addresses[r][i],
                              ((requests[r].address >> i) & 1) ? L::μ : -L::μ,
                              ctx.secret);
        }
        tlweSymEncrypt<L>(enables[r], requests[r].enable ? L::μ : -L::μ,
                          ctx.secret);
        tlweSymEncrypt<L>(data[r], requests[r].data ? L::μ : -L::μ, ctx.secret);
    }

    std::cout << "\n==========================================================\n"
              << "RAM " << cells << " x 1 bit (A=" << A << "), "
              << (requests.size() - 1) << " measured accesses after 1 warm-up\n"
              << "==========================================================\n";

    auto check_state = [&](const std::vector<TRLWE<L>>& mem,
                           const TLWE<L>& read_ct, std::vector<bool>& expected,
                           const Request& req, double& worst_phase_err,
                           const std::string& label, std::size_t step) -> bool {
        if (tlweSymDecrypt<L>(read_ct, ctx.secret) != expected[req.address]) {
            std::cerr << "FAIL [" << label << "] step " << step
                      << ": RAM read mismatch at addr " << req.address << "\n";
            return false;
        }
        if (req.enable) expected[req.address] = req.data;
        for (std::size_t i = 0; i < cells; ++i) {
            TLWE<L> cell;
            SampleExtractIndex<L>(cell, mem[i], 0);
            if (tlweSymDecrypt<L>(cell, ctx.secret) != expected[i]) {
                std::cerr << "FAIL [" << label << "] step " << step
                          << ": RAM cell mismatch at cell " << i << "\n";
                return false;
            }
            double phase = std::ldexp(
                static_cast<double>(
                    std::bit_cast<std::int32_t>(tlweSymPhase<L>(cell, ctx.secret))),
                -32);
            worst_phase_err = std::max(
                worst_phase_err,
                std::abs(phase - (expected[i] ? 0.125 : -0.125)));
        }
        return true;
    };

    // 1, 2 & 3: Full GPU-resident RAM (GPU_RNS32_CKKS vs GPU_TUTTI vs GPU_TFHE)
    cufhe::HomomorphicRAMGpu gpu_ram(A, &ctx.gpu_tutti, ctx.gpu, &ctx.gpu_rns32);
    std::vector<TRLWE<L>> check_mem(cells);

    for (auto backend :
         {cufhe::RamRefreshBackend::GPU_RNS32_CKKS,
          cufhe::RamRefreshBackend::GPU_TUTTI,
          cufhe::RamRefreshBackend::GPU_TFHE}) {
        const std::string label =
            (backend == cufhe::RamRefreshBackend::GPU_RNS32_CKKS)
                ? "GPU-RAM + GPU-RNS32"
                : ((backend == cufhe::RamRefreshBackend::GPU_TUTTI)
                       ? "GPU-RAM + GPU-TUTTI"
                       : "GPU-RAM + GPU-TFHE ");
        gpu_ram.uploadMemory(initial_mem.data());
        std::vector<bool> expected(cells);
        for (std::size_t i = 0; i < cells; ++i) expected[i] = (i & 1) != 0;

        double total = 0.0, worst_err = 0.0;
        cufhe::HomomorphicRAMGpuTimings sum_t;
        for (std::size_t step = 0; step < requests.size(); ++step) {
            cufhe::HomomorphicRAMGpuTimings st;
            auto t0 = Clock::now();
            TLWE<L> read_out = gpu_ram.access(
                addresses[step].data(), enables[step], data[step], backend, &st);
            double sec = since(t0);

            gpu_ram.downloadMemory(check_mem.data());
            if (!check_state(check_mem, read_out, expected, requests[step],
                             worst_err, label, step))
                return 1;

            if (step > 0) {
                total += sec;
                sum_t.address_seconds += st.address_seconds;
                sum_t.read_seconds += st.read_seconds;
                sum_t.write_seconds += st.write_seconds;
                sum_t.refresh_seconds += st.refresh_seconds;
            }
        }
        // Also measure wall-clock WITHOUT internal per-stage cudaStreamSynchronize
        gpu_ram.uploadMemory(initial_mem.data());
        double total_nosync = 0.0;
        for (std::size_t step = 0; step < requests.size(); ++step) {
            auto t0 = Clock::now();
            (void)gpu_ram.access(addresses[step].data(), enables[step],
                                 data[step], backend, nullptr);
            double sec = since(t0);
            if (step > 0) total_nosync += sec;
        }
        double n = static_cast<double>(requests.size() - 1);
        std::cout << std::fixed << std::setprecision(2) << "  " << label
                  << ": mean " << (total_nosync / n) * 1e3 << " ms"
                  << "  (addr " << (sum_t.address_seconds / n) * 1e3
                  << ", read " << (sum_t.read_seconds / n) * 1e3 << ", write "
                  << (sum_t.write_seconds / n) * 1e3 << ", refresh "
                  << (sum_t.refresh_seconds / n) * 1e3 << " ms)"
                  << ", max phase err " << std::setprecision(4) << worst_err
                  << "\n";
    }

    // 3 & 4: Optional CPU Parallel-Demux RAM comparisons
    if (ctx.include_cpu) {
        auto run_cpu_ram = [&](bool use_gpu_tutti,
                               const std::string& label) -> int {
            std::vector<TRLWE<L>> mem = initial_mem;
            std::vector<bool> expected(cells);
            for (std::size_t i = 0; i < cells; ++i) expected[i] = (i & 1) != 0;

            double total = 0, addr = 0, read = 0, write = 0, refr = 0,
                   worst_err = 0;
            for (std::size_t step = 0; step < requests.size(); ++step) {
                double ta = 0, tr = 0, tw = 0, tf = 0;
                auto t0 = Clock::now();
                TLWE<L> out = cpu_ram_access_subset<A>(
                    mem, addresses[step], enables[step], data[step], ctx.ek,
                    [&](const std::vector<TLWE<L>>& in) {
                        std::vector<TLWE<L>> res;
                        res.reserve(in.size());
                        for (std::size_t off = 0; off < in.size();
                             off += RefreshKey::batch) {
                            std::size_t cnt =
                                std::min(RefreshKey::batch, in.size() - off);
                            std::vector<TLWE<L>> part(
                                in.begin() + off, in.begin() + off + cnt);
                            std::vector<TLWE<L>> out_part;
                            if (use_gpu_tutti)
                                ctx.gpu_tutti.refresh(out_part, part);
                            else
                                CKKSTuttiBooleanRefresh(out_part, part,
                                                        ctx.cpu_tutti_key,
                                                        nullptr, nullptr, true);
                            res.insert(res.end(), out_part.begin(),
                                       out_part.end());
                        }
                        return res;
                    },
                    ta, tr, tw, tf);
                double sec = since(t0);
                if (!check_state(mem, out, expected, requests[step], worst_err,
                                 label, step))
                    return 1;
                if (step > 0) {
                    total += sec;
                    addr += ta;
                    read += tr;
                    write += tw;
                    refr += tf;
                }
            }
            double n = static_cast<double>(requests.size() - 1);
            std::cout << std::fixed << std::setprecision(2) << "  " << label
                      << ": mean " << (total / n) * 1e3 << " ms"
                      << "  (addr " << (addr / n) * 1e3 << ", read "
                      << (read / n) * 1e3 << ", write " << (write / n) * 1e3
                      << ", refresh " << (refr / n) * 1e3 << " ms)"
                      << ", max phase err " << std::setprecision(4) << worst_err
                      << "\n";
            return 0;
        };
        if (run_cpu_ram(true, "CPU-RAM + GPU-TUTTI") != 0) return 1;
        if (run_cpu_ram(false, "CPU-RAM + CPU-TUTTI") != 0) return 1;
    }

    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    int addr_bits = argc > 1 ? std::atoi(argv[1]) : 0;
    int measured = argc > 2 ? std::atoi(argv[2]) : 3;
    bool include_cpu = argc > 3 ? (std::atoi(argv[3]) != 0) : true;
    int gpu = argc > 4 ? std::atoi(argv[4]) : 0;

    if (measured < 1 || measured > 7) {
        std::cerr << "measured accesses must be 1..7\n";
        return 2;
    }

    auto t0 = Clock::now();
    auto sk = std::make_unique<SecretKey>();
    auto ek = std::make_unique<EvalKey>();
    ek->emplacebk<lvl01param>(*sk);
    cufhe::EmplaceGateKeySwitchingKey<lvl10param>(*ek, *sk);
    ek->emplacebkfft<lvl02param>(*sk);
    ek->emplacesubiksk<lvl21param>(*sk);
    ek->emplacesubprivksk4cb<lvl21param>(*sk);
    if (include_cpu) {
        ek->emplacebkfft<lvl01param>(*sk);
    }
    std::cout << "TFHE keygen: " << std::fixed << std::setprecision(2)
              << since(t0) << " s\n";

    t0 = Clock::now();
    cufhe::SetGPUNum(gpu + 1);
    cufhe::Initialize(*ek);
    if (!cufhe::InitializeCircuitBootstrapping(*ek, gpu + 1)) {
        std::cerr << "FAIL: InitializeCircuitBootstrapping returned false!\n";
        return 1;
    }
    std::cout << "GPU TFHE + CB init: " << since(t0) << " s\n";

    t0 = Clock::now();
    const auto& secret = sk->key.getSubset<L>();
    auto dense = std::make_unique<Key<CP>>();
    auto sparse = std::make_unique<Key<CP>>();
    CKKSTuttiDenseKeyGen<CP>(*dense, Config::dense_weight);
    CKKSTuttiSparseKeyGen<Schedule>(*sparse);
    auto tutti_key = std::make_unique<RefreshKey>();
    CKKSTuttiBooleanKeyGen(*tutti_key, secret, *dense, *sparse);
    std::cout << "TUTTI Boolean CPU keygen: " << since(t0) << " s\n";

    t0 = Clock::now();
    cufhe::CKKSTuttiBooleanGpuLL13 gpu_tutti(*tutti_key, gpu);
    std::cout << "TUTTI Boolean GPU upload: " << since(t0) << " s (VRAM "
              << (static_cast<double>(gpu_tutti.deviceBytes()) /
                  (1024.0 * 1024.0))
              << " MiB)\n";

    t0 = Clock::now();
    const std::size_t rns32_slots =
        (addr_bits == 0 || addr_bits >= 14)
            ? 16384
            : std::max<std::size_t>(1024, std::size_t{1} << addr_bits);
    cufhe::CKKSRns32BooleanGpu gpu_rns32(secret, rns32_slots, true, gpu);
    std::cout << "RNS32 Discrete-CKKS GPU setup (slots=" << rns32_slots
              << ", logQLP=" << gpu_rns32.logQLP() << "b): " << since(t0)
              << " s (VRAM "
              << (static_cast<double>(gpu_rns32.deviceBytes()) /
                  (1024.0 * 1024.0))
              << " MiB)\n";

    RamBenchContext ctx{secret, *ek, *tutti_key, gpu_tutti, gpu_rns32,
                        measured, include_cpu, gpu};

    int rc = 0;
    if (addr_bits == 0) {
        rc |= run_size<8>(ctx);
        rc |= run_size<10>(ctx);
        rc |= run_size<12>(ctx);
        rc |= run_size<13>(ctx);
        rc |= run_size<14>(ctx);
    } else if (addr_bits == 8) {
        rc = run_size<8>(ctx);
    } else if (addr_bits == 10) {
        rc = run_size<10>(ctx);
    } else if (addr_bits == 12) {
        rc = run_size<12>(ctx);
    } else if (addr_bits == 13) {
        rc = run_size<13>(ctx);
    } else if (addr_bits == 14) {
        rc = run_size<14>(ctx);
    } else {
        std::cerr << "address_bits must be 0 (all), 8, 10, 12, 13, or 14\n";
        rc = 2;
    }

    cufhe::CleanUpCircuitBootstrapping();
    cufhe::CleanUp();
    if (rc == 0) std::cout << "\nALL HOMOMORPHIC RAM GPU TESTS PASSED!\n";
    return rc;
}
