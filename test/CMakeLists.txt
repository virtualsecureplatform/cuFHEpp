set(CUFHE_TEST_GPU_SOURCES
    test_backend_gate_bench.cu
    test_small_modulus.cu
    test_bootstrap_generic.cu
    test_bootstrap_trlwe.cu
    test_keyswitch_gpu.cu
    test_fft_roundtrip.cu
    test_accumulate_diag.cu
    test_annihilate_gpu.cu
    test_circuitbootstrapping_gpu.cu
    test_keyswitch_diag.cu
    test_compare_cpu_gpu.cu
    test_single_cmux.cu
    test_blind_rotate_compare.cu
    test_fft_perf.cu
    test_aes_decrypt_gpu.cu
    test_ascon_xof_gpu.cu)
cufhe_set_gpu_sources(${CUFHE_TEST_GPU_SOURCES})

function(cufhe_enable_cuda_separable_compilation target)
    if(CUFHE_GPU_BACKEND STREQUAL "CUDA")
        set_target_properties(${target} PROPERTIES
            CUDA_SEPARABLE_COMPILATION ON)
    endif()
endfunction()

add_executable(test_gate_gpu test_gate_gpu.cc)
target_include_directories(test_gate_gpu PRIVATE ${CUFHE_GPU_INCLUDE_DIRECTORIES})
target_link_libraries(test_gate_gpu cufhe_gpu ${CUFHE_GPU_RUNTIME_TARGET})

add_executable(test_gate_gpu_lvl01_br_iks test_gate_gpu.cc)
target_compile_definitions(test_gate_gpu_lvl01_br_iks PRIVATE CUFHE_TEST_BR_IKS=1)
target_include_directories(test_gate_gpu_lvl01_br_iks PRIVATE ${CUFHE_GPU_INCLUDE_DIRECTORIES})
target_link_libraries(test_gate_gpu_lvl01_br_iks cufhe_gpu ${CUFHE_GPU_RUNTIME_TARGET})

add_executable(test_bootstrap_bench test_bootstrap_bench.cc)
target_include_directories(test_bootstrap_bench PRIVATE ${CUFHE_GPU_INCLUDE_DIRECTORIES})
target_link_libraries(test_bootstrap_bench cufhe_gpu ${CUFHE_GPU_RUNTIME_TARGET})

add_executable(test_bootstrap_bench_lvl02 test_bootstrap_bench.cc)
target_compile_definitions(test_bootstrap_bench_lvl02 PRIVATE CUFHE_BENCH_LVL02=1)
target_include_directories(test_bootstrap_bench_lvl02 PRIVATE ${CUFHE_GPU_INCLUDE_DIRECTORIES})
target_link_libraries(test_bootstrap_bench_lvl02 cufhe_gpu ${CUFHE_GPU_RUNTIME_TARGET})

add_executable(test_bootstrap_bench_lvl01_br_iks test_bootstrap_bench.cc)
target_compile_definitions(test_bootstrap_bench_lvl01_br_iks PRIVATE CUFHE_BENCH_BR_IKS=1)
target_include_directories(test_bootstrap_bench_lvl01_br_iks PRIVATE ${CUFHE_GPU_INCLUDE_DIRECTORIES})
target_link_libraries(test_bootstrap_bench_lvl01_br_iks cufhe_gpu ${CUFHE_GPU_RUNTIME_TARGET})

add_executable(test_bootstrap_bench_lvl02_br_iks test_bootstrap_bench.cc)
target_compile_definitions(test_bootstrap_bench_lvl02_br_iks PRIVATE CUFHE_BENCH_LVL02=1 CUFHE_BENCH_BR_IKS=1)
target_include_directories(test_bootstrap_bench_lvl02_br_iks PRIVATE ${CUFHE_GPU_INCLUDE_DIRECTORIES})
target_link_libraries(test_bootstrap_bench_lvl02_br_iks cufhe_gpu ${CUFHE_GPU_RUNTIME_TARGET})

add_executable(test_bootstrap_public_batch test_bootstrap_public_batch.cc)
target_include_directories(test_bootstrap_public_batch PRIVATE ${CUFHE_GPU_INCLUDE_DIRECTORIES})
target_link_libraries(test_bootstrap_public_batch cufhe_gpu ${CUFHE_GPU_RUNTIME_TARGET})

add_executable(test_bootstrap_batch test_bootstrap_batch.cc)
target_include_directories(test_bootstrap_batch PRIVATE ${CUFHE_GPU_INCLUDE_DIRECTORIES})
target_link_libraries(test_bootstrap_batch cufhe_gpu ${CUFHE_GPU_RUNTIME_TARGET})

add_executable(test_bootstrap_mux test_bootstrap_mux.cc)
target_include_directories(test_bootstrap_mux PRIVATE ${CUFHE_GPU_INCLUDE_DIRECTORIES})
target_link_libraries(test_bootstrap_mux cufhe_gpu ${CUFHE_GPU_RUNTIME_TARGET})

add_executable(test_bootstrap_public_mux test_bootstrap_mux.cc)
target_compile_definitions(test_bootstrap_public_mux PRIVATE CUFHE_TEST_BR_IKS=1)
target_include_directories(test_bootstrap_public_mux PRIVATE ${CUFHE_GPU_INCLUDE_DIRECTORIES})
target_link_libraries(test_bootstrap_public_mux cufhe_gpu ${CUFHE_GPU_RUNTIME_TARGET})

add_executable(test_bootstrap_binary test_bootstrap_binary.cc)
target_include_directories(test_bootstrap_binary PRIVATE ${CUFHE_GPU_INCLUDE_DIRECTORIES})
target_link_libraries(test_bootstrap_binary cufhe_gpu ${CUFHE_GPU_RUNTIME_TARGET})

add_executable(test_bootstrap_public_binary test_bootstrap_binary.cc)
target_compile_definitions(test_bootstrap_public_binary PRIVATE CUFHE_TEST_BR_IKS=1)
target_include_directories(test_bootstrap_public_binary PRIVATE ${CUFHE_GPU_INCLUDE_DIRECTORIES})
target_link_libraries(test_bootstrap_public_binary cufhe_gpu ${CUFHE_GPU_RUNTIME_TARGET})

if(USE_BLOCK_BINARY)
    add_executable(test_block_binary_gpu test_block_binary_gpu.cc)
    target_include_directories(test_block_binary_gpu PRIVATE ${CUFHE_GPU_INCLUDE_DIRECTORIES})
    target_link_libraries(test_block_binary_gpu cufhe_gpu ${CUFHE_GPU_RUNTIME_TARGET})
endif()

add_executable(test_gate_gpu_multi test_gate_gpu_multi.cc)
target_include_directories(test_gate_gpu_multi PRIVATE ${CUFHE_GPU_INCLUDE_DIRECTORIES})
target_link_libraries(test_gate_gpu_multi cufhe_gpu ${CUFHE_GPU_RUNTIME_TARGET})

add_executable(test_intensive test_intensive.cc)
target_include_directories(test_intensive PRIVATE ${CUFHE_GPU_INCLUDE_DIRECTORIES})
target_link_libraries(test_intensive cufhe_gpu ${CUFHE_GPU_RUNTIME_TARGET})

if(NOT USE_BLOCK_BINARY)
    add_executable(test_perf test_perf.cc)
    target_include_directories(test_perf PRIVATE ${CUFHE_GPU_INCLUDE_DIRECTORIES})
    target_link_libraries(test_perf cufhe_gpu ${CUFHE_GPU_RUNTIME_TARGET})

    add_executable(test_backend_gate_bench test_backend_gate_bench.cu)
    target_include_directories(test_backend_gate_bench PRIVATE ${CUFHE_GPU_INCLUDE_DIRECTORIES})
    cufhe_enable_cuda_separable_compilation(test_backend_gate_bench)
    target_link_libraries(test_backend_gate_bench cufhe_gpu ${CUFHE_GPU_RUNTIME_TARGET})
endif()

if(NOT USE_FFT AND USE_BLOCK_BINARY AND NOT USE_KEY_BUNDLE AND
   ((CUFHE_GPU_BACKEND STREQUAL "CUDA" AND CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL 11.4) OR
    (CUFHE_GPU_BACKEND STREQUAL "HIP" AND USE_HIP_COOPERATIVE_BATCH)))
    add_executable(test_bootstrap_public_cooperative test_bootstrap_cooperative.cc)
    target_compile_definitions(test_bootstrap_public_cooperative PRIVATE CUFHE_TEST_PUBLIC_COOPERATIVE=1)
    target_include_directories(test_bootstrap_public_cooperative PRIVATE ${CUFHE_GPU_INCLUDE_DIRECTORIES})
    target_link_libraries(test_bootstrap_public_cooperative cufhe_gpu ${CUFHE_GPU_RUNTIME_TARGET})

    add_executable(test_bootstrap_cooperative test_bootstrap_cooperative.cc)
    target_include_directories(test_bootstrap_cooperative PRIVATE ${CUFHE_GPU_INCLUDE_DIRECTORIES})
    target_link_libraries(test_bootstrap_cooperative cufhe_gpu ${CUFHE_GPU_RUNTIME_TARGET})
endif()

if(NOT USE_FFT)
    add_executable(test_bootstrap_circuit_bench test_bootstrap_circuit_bench.cc)
    target_include_directories(test_bootstrap_circuit_bench PRIVATE ${CUFHE_GPU_INCLUDE_DIRECTORIES})
    target_link_libraries(test_bootstrap_circuit_bench cufhe_gpu ${CUFHE_GPU_RUNTIME_TARGET})

    if(NOT USE_KEY_BUNDLE)
        add_executable(test_bootstrap_trlwe_bench test_bootstrap_trlwe_bench.cc)
        target_include_directories(test_bootstrap_trlwe_bench PRIVATE ${CUFHE_GPU_INCLUDE_DIRECTORIES})
        target_link_libraries(test_bootstrap_trlwe_bench cufhe_gpu ${CUFHE_GPU_RUNTIME_TARGET})

        add_executable(test_bootstrap_trlwe test_bootstrap_trlwe.cu)
        target_include_directories(test_bootstrap_trlwe PRIVATE ${CUFHE_GPU_INCLUDE_DIRECTORIES})
        cufhe_enable_cuda_separable_compilation(test_bootstrap_trlwe)
        target_link_libraries(test_bootstrap_trlwe cufhe_gpu ${CUFHE_GPU_RUNTIME_TARGET})
    endif()

    add_executable(test_bootstrap_generic test_bootstrap_generic.cu)
    target_include_directories(test_bootstrap_generic PRIVATE ${CUFHE_GPU_INCLUDE_DIRECTORIES})
    cufhe_enable_cuda_separable_compilation(test_bootstrap_generic)
    target_link_libraries(test_bootstrap_generic cufhe_gpu ${CUFHE_GPU_RUNTIME_TARGET})

    add_executable(test_small_modulus test_small_modulus.cu)
    target_include_directories(test_small_modulus PRIVATE ${CUFHE_GPU_INCLUDE_DIRECTORIES})
    cufhe_enable_cuda_separable_compilation(test_small_modulus)
    target_link_libraries(test_small_modulus cufhe_gpu ${CUFHE_GPU_RUNTIME_TARGET})
endif()

# Key switching is integer arithmetic shared by the FFT and NTT backends.
add_executable(test_keyswitch_gpu test_keyswitch_gpu.cu)
target_include_directories(test_keyswitch_gpu PRIVATE ${CUFHE_GPU_INCLUDE_DIRECTORIES})
cufhe_enable_cuda_separable_compilation(test_keyswitch_gpu)
target_link_libraries(test_keyswitch_gpu cufhe_gpu ${CUFHE_GPU_RUNTIME_TARGET})

add_executable(test_keyswitch_gpu_lvl20 test_keyswitch_gpu.cu)
target_compile_definitions(test_keyswitch_gpu_lvl20 PRIVATE CUFHE_TEST_COMPACT_LVL20=1)
target_include_directories(test_keyswitch_gpu_lvl20 PRIVATE ${CUFHE_GPU_INCLUDE_DIRECTORIES})
cufhe_enable_cuda_separable_compilation(test_keyswitch_gpu_lvl20)
target_link_libraries(test_keyswitch_gpu_lvl20 cufhe_gpu ${CUFHE_GPU_RUNTIME_TARGET})

add_executable(test_gate_gpu_lvl02 test_gate_gpu_lvl02.cc)
target_include_directories(test_gate_gpu_lvl02 PRIVATE ${CUFHE_GPU_INCLUDE_DIRECTORIES})
target_link_libraries(test_gate_gpu_lvl02 cufhe_gpu ${CUFHE_GPU_RUNTIME_TARGET})

if(USE_FFT AND USE_GPU_FFT)
    add_executable(test_fft_roundtrip test_fft_roundtrip.cu)
    target_include_directories(test_fft_roundtrip PRIVATE ${CUFHE_GPU_INCLUDE_DIRECTORIES})
    cufhe_enable_cuda_separable_compilation(test_fft_roundtrip)
    target_link_libraries(test_fft_roundtrip cufhe_gpu ${CUFHE_GPU_RUNTIME_TARGET})
endif()

if(USE_FFT AND USE_GPU_FFT AND NOT USE_BLOCK_BINARY)
    add_executable(test_accumulate_diag test_accumulate_diag.cu)
    target_include_directories(test_accumulate_diag PRIVATE ${CUFHE_GPU_INCLUDE_DIRECTORIES})
    cufhe_enable_cuda_separable_compilation(test_accumulate_diag)
    target_link_libraries(test_accumulate_diag cufhe_gpu ${CUFHE_GPU_RUNTIME_TARGET})
endif()

if(NOT USE_CONCRETE)
    add_executable(test_annihilate_gpu test_annihilate_gpu.cu)
    target_include_directories(test_annihilate_gpu PRIVATE ${CUFHE_GPU_INCLUDE_DIRECTORIES})
    cufhe_enable_cuda_separable_compilation(test_annihilate_gpu)
    target_link_libraries(test_annihilate_gpu cufhe_gpu ${CUFHE_GPU_RUNTIME_TARGET})

    add_executable(test_circuitbootstrapping_gpu test_circuitbootstrapping_gpu.cu)
    target_include_directories(test_circuitbootstrapping_gpu PRIVATE ${CUFHE_GPU_INCLUDE_DIRECTORIES})
    cufhe_enable_cuda_separable_compilation(test_circuitbootstrapping_gpu)
    target_link_libraries(test_circuitbootstrapping_gpu cufhe_gpu ${CUFHE_GPU_RUNTIME_TARGET})
endif()

add_executable(test_keyswitch_diag test_keyswitch_diag.cu)
target_include_directories(test_keyswitch_diag PRIVATE ${CUFHE_GPU_INCLUDE_DIRECTORIES})
cufhe_enable_cuda_separable_compilation(test_keyswitch_diag)
target_link_libraries(test_keyswitch_diag cufhe_gpu ${CUFHE_GPU_RUNTIME_TARGET})

add_executable(test_cpu_lvl02 test_cpu_lvl02.cc)
target_include_directories(test_cpu_lvl02 PRIVATE ${CUFHE_GPU_INCLUDE_DIRECTORIES})
target_link_libraries(test_cpu_lvl02 cufhe_gpu ${CUFHE_GPU_RUNTIME_TARGET})

if(NOT USE_BLOCK_BINARY)
    add_executable(test_compare_cpu_gpu test_compare_cpu_gpu.cu)
    target_include_directories(test_compare_cpu_gpu PRIVATE ${CUFHE_GPU_INCLUDE_DIRECTORIES})
    cufhe_enable_cuda_separable_compilation(test_compare_cpu_gpu)
    target_link_libraries(test_compare_cpu_gpu cufhe_gpu ${CUFHE_GPU_RUNTIME_TARGET})
endif()

if(USE_FFT AND USE_GPU_FFT AND NOT USE_BLOCK_BINARY)
    add_executable(test_single_cmux test_single_cmux.cu)
    target_include_directories(test_single_cmux PRIVATE ${CUFHE_GPU_INCLUDE_DIRECTORIES})
    cufhe_enable_cuda_separable_compilation(test_single_cmux)
    target_link_libraries(test_single_cmux cufhe_gpu ${CUFHE_GPU_RUNTIME_TARGET})

    add_executable(test_blind_rotate_compare test_blind_rotate_compare.cu)
    target_include_directories(test_blind_rotate_compare PRIVATE ${CUFHE_GPU_INCLUDE_DIRECTORIES})
    cufhe_enable_cuda_separable_compilation(test_blind_rotate_compare)
    target_link_libraries(test_blind_rotate_compare cufhe_gpu ${CUFHE_GPU_RUNTIME_TARGET})
endif()

if(USE_FFT AND USE_GPU_FFT)
    add_executable(test_fft_perf test_fft_perf.cu)
    target_include_directories(test_fft_perf PRIVATE ${CUFHE_GPU_INCLUDE_DIRECTORIES})
    cufhe_enable_cuda_separable_compilation(test_fft_perf)
    target_link_libraries(test_fft_perf cufhe_gpu ${CUFHE_GPU_RUNTIME_TARGET})
endif()

if(USE_FFT AND NOT USE_CONCRETE)
    add_executable(test_aes_decrypt_gpu
        test_aes_decrypt_gpu.cu
        ${PROJECT_SOURCE_DIR}/thirdparties/TFHEpp/thirdparties/AES/src/AES.cpp)
    target_include_directories(test_aes_decrypt_gpu PRIVATE ${CUFHE_GPU_INCLUDE_DIRECTORIES})
    cufhe_enable_cuda_separable_compilation(test_aes_decrypt_gpu)
    target_link_libraries(test_aes_decrypt_gpu cufhe_gpu ${CUFHE_GPU_RUNTIME_TARGET})

    add_executable(test_ascon_xof_gpu
        test_ascon_xof_gpu.cu
        ${PROJECT_SOURCE_DIR}/thirdparties/TFHEpp/thirdparties/ascon-c/crypto_hash/asconxof128/ref/hash.c)
    target_include_directories(test_ascon_xof_gpu
        PRIVATE
        ${CUFHE_GPU_INCLUDE_DIRECTORIES}
        ${PROJECT_SOURCE_DIR}/thirdparties/TFHEpp/thirdparties/ascon-c/tests)
    cufhe_enable_cuda_separable_compilation(test_ascon_xof_gpu)
    target_link_libraries(test_ascon_xof_gpu cufhe_gpu ${CUFHE_GPU_RUNTIME_TARGET})
endif()

if(CUFHE_GPU_BACKEND STREQUAL "CUDA")
    add_executable(test_ckks_rns32_gpu test_ckks_rns32_gpu.cc)
    target_include_directories(test_ckks_rns32_gpu PRIVATE ${CUFHE_GPU_INCLUDE_DIRECTORIES})
    target_link_libraries(test_ckks_rns32_gpu cufhe_gpu ${CUFHE_GPU_RUNTIME_TARGET})

    add_executable(test_ckks_tutti_gpu test_ckks_tutti_gpu.cc)
    target_include_directories(test_ckks_tutti_gpu PRIVATE ${CUFHE_GPU_INCLUDE_DIRECTORIES})
    target_link_libraries(test_ckks_tutti_gpu cufhe_gpu ${CUFHE_GPU_RUNTIME_TARGET})

    if(USE_BLOCK_BINARY AND USE_GPU_FFT)
        add_executable(test_ckks_tutti_ram_gpu test_ckks_tutti_ram_gpu.cc)
        target_include_directories(test_ckks_tutti_ram_gpu PRIVATE ${CUFHE_GPU_INCLUDE_DIRECTORIES})
        target_link_libraries(test_ckks_tutti_ram_gpu cufhe_gpu ${CUFHE_GPU_RUNTIME_TARGET})
    endif()
endif()

if(CUFHE_GPU_BACKEND STREQUAL "HIP")
    get_property(CUFHE_TEST_TARGETS DIRECTORY PROPERTY BUILDSYSTEM_TARGETS)
    foreach(target IN LISTS CUFHE_TEST_TARGETS)
        cufhe_configure_gpu_target(${target})
    endforeach()
endif()
