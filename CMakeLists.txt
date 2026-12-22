# Lamina Engine - top-level build.
#
# The engine (`lamina-engine`), the server (`lamina`, the image encoder in it) and
# the GPU tools need LAMINA_ENABLE_CUDA and NVIDIA GPUs of compute capability 8.0 or newer; without CUDA only the
# CPU-side libraries, their tools and tests build. CMakePresets.json has the two builds: `native` (this PC's GPUs and
# CPU, in build/) and `portable` (the releases': RTX 30, 40 and 50, any AVX2 CPU, in build-portable/); build.bat and
# build.sh run one. The programs run from the build folder; `cmake --install <build> --prefix <folder>` puts them
# into a folder of their own as a release lays them out.
# CMake 3.22 (Ubuntu 22.04's) or newer, with 3.24's policies where CMake has them
cmake_minimum_required(VERSION 3.22...3.24)
project(lamina VERSION 0.5.1 LANGUAGES CXX)
# on the files that print it alone: a new version recompiles these, not every one (the CUDA kernels, ggml)
set_property(SOURCE src/program/main.cpp src/program/serve_loop.cpp src/server/main.cpp src/server/bench.cpp
             src/server/model_config.cpp src/server/params.cpp
             APPEND PROPERTY COMPILE_DEFINITIONS LAMINA_VERSION="${PROJECT_VERSION}")

# cmake --install: flat, as a release's download extracts (component lamina): the programs, the draft layer's download
# script and the licenses.  The CUDA runtime is linked in: a program loads the NVIDIA driver alone.
if(CMAKE_INSTALL_PREFIX_INITIALIZED_TO_DEFAULT)
  set(CMAKE_INSTALL_PREFIX "${CMAKE_BINARY_DIR}/install" CACHE PATH "the folder cmake --install fills (--prefix names another)" FORCE)
endif()
# every compile and link in one job pool: half the logical cores (LAMINA_JOBS sets another number)
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/lamina_jobs.cmake)
lamina_job_pool()

# x86-64 or arm64.  The CPU expert kernels (AVX-512, AVX2, AVX: expert.cpp and the *_avx*.cpp files) exist on x86-64
# only; on arm64 the experts run on ggml-cpu's dot products (include/lamina/platform/cpu_arch.hpp).
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64|x64)$")
  set(LAMINA_CPU_X86 ON)
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64|ARM64)$")
  set(LAMINA_CPU_X86 OFF)
else()
  message(FATAL_ERROR "Lamina builds for x86-64 and arm64 CPUs, not '${CMAKE_SYSTEM_PROCESSOR}'")
endif()

# A build for other PCs (the release binaries): ggml's CPU backend for any AVX2 CPU (arm64: any
# Armv8.2 CPU with the dot product and FP16 instructions) instead of this machine's (the engine's own AVX-512 kernels
# are per-file and chosen at run time either way), and the C++ runtime linked in: on Windows the MSVC runtime, so no
# Visual C++ redistributable is needed; on Linux GCC's libstdc++ and libgcc, so the programs run where the system's
# libstdc++ is older than the build machine's (RHEL 9's and its rebuilds' are GCC 11's).
option(LAMINA_PORTABLE "build for other PCs: AVX2 (arm64: Armv8.2 + dotprod + fp16) baseline, static C++ runtime" OFF)
if(LAMINA_PORTABLE AND MSVC)
  set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded")
elseif(LAMINA_PORTABLE AND CMAKE_SYSTEM_NAME STREQUAL "Linux")
  # A library the process loads may bring the system's libstdc++: the archives' symbols (libstdc++'s among them) stay
  # unexported, so its calls and the system library's own stay there instead of binding to the programs' copy
  add_link_options(-static-libstdc++ -static-libgcc -Wl,--exclude-libs,ALL)
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

option(LAMINA_ENABLE_CUDA "Build the CUDA targets" OFF)
option(LAMINA_BUILD_TESTS "Build the test suite" OFF)
option(LAMINA_WERROR "Treat compiler warnings as errors" OFF)
# (a check of the build a CUDA toolkit without cuBLAS gets, on a PC whose toolkit has it)
option(LAMINA_CUBLAS_NAMES "ggml-cuda's headers take cuBLAS's names from src/prefill/cublas_names even where the toolkit has cuBLAS" OFF)

if(LAMINA_ENABLE_CUDA)
  include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/lamina_cuda.cmake)
  # nvcc compiles host code with the C++ compiler (CXX=g++-14 makes it nvcc's too; CUDAHOSTCXX names another); on
  # Windows it takes MSVC's cl alone, the PATH's
  if(NOT WIN32 AND NOT CMAKE_CUDA_HOST_COMPILER AND "$ENV{CUDAHOSTCXX}" STREQUAL "")
    set(CMAKE_CUDA_HOST_COMPILER "${CMAKE_CXX_COMPILER}" CACHE FILEPATH "nvcc's host compiler")
  endif()
  # The GPUs the kernels are built for. native, the default: this PC's, as nvidia-smi names them at each configure (a
  # card added later is built for at the next build), without those older than compute capability 8.0: the kernels'
  # tf32 mma and bf16 math need it.
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES AND "$ENV{CUDAARCHS}" STREQUAL "")
    set(CMAKE_CUDA_ARCHITECTURES native CACHE STRING "the CUDA architectures (native: this PC's GPUs)")
  endif()
  if(CMAKE_CUDA_ARCHITECTURES STREQUAL "native")
    find_program(_lamina_smi nvidia-smi NO_CACHE)
    set(_smi "")
    if(_lamina_smi)
      execute_process(COMMAND "${_lamina_smi}" --query-gpu=name,compute_cap --format=csv,noheader
                      OUTPUT_VARIABLE _smi ERROR_QUIET)
    endif()
    string(REPLACE "\n" ";" _smi "${_smi}")
    set(_archs "")
    foreach(_g IN LISTS _smi)
      if(_g MATCHES "^(.*), *([0-9]+)\\.([0-9]+)")
        if("${CMAKE_MATCH_2}${CMAKE_MATCH_3}" LESS 80)
          message(STATUS "Lamina: ${CMAKE_MATCH_1} left out (compute capability ${CMAKE_MATCH_2}.${CMAKE_MATCH_3}: "
                         "Lamina needs 8.0 or newer)")
        else()
          list(APPEND _archs "${CMAKE_MATCH_2}${CMAKE_MATCH_3}-real")
        endif()
      endif()
    endforeach()
    list(REMOVE_DUPLICATES _archs)
    list(SORT _archs COMPARE NATURAL)
    if(NOT _archs)
      message(FATAL_ERROR "CMAKE_CUDA_ARCHITECTURES is native, and nvidia-smi names no NVIDIA GPU of compute "
                          "capability 8.0 or newer (RTX 30 series or newer) on this PC. Name the GPUs to build for "
                          "(-DCMAKE_CUDA_ARCHITECTURES=86;120), or build the portable preset: RTX 30, 40 and 50.")
    endif()
    set(CMAKE_CUDA_ARCHITECTURES "${_archs}")   # this configure's list, over the cache's native
  endif()
  # The newest compute capability built for, which decides the toolkits refused (CUDAARCHS's list when the cache has
  # none: enable_language takes it)
  set(_lamina_archs "${CMAKE_CUDA_ARCHITECTURES}")
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(_lamina_archs "$ENV{CUDAARCHS}")
  endif()
  set(_lamina_newest 0)
  foreach(_a IN LISTS _lamina_archs)
    string(REGEX REPLACE "[^0-9].*$" "" _base "${_a}")     # 120-real, 120-virtual, 120a: 120
    if(_base STREQUAL "")   # all, all-major
      continue()
    endif()
    if(_base LESS 80)
      message(FATAL_ERROR
        "Lamina needs an NVIDIA GPU of compute capability 8.0 or newer (RTX 30 / 40 / 50 series), but "
        "CMAKE_CUDA_ARCHITECTURES is '${_lamina_archs}'.")
    endif()
    if(_base GREATER _lamina_newest)
      set(_lamina_newest ${_base})
    endif()
  endforeach()
  # nvcc: CMAKE_CUDA_COMPILER or CUDACXX, else the first installed one Lamina builds with
  if(NOT CMAKE_CUDA_COMPILER AND "$ENV{CUDACXX}" STREQUAL "")
    lamina_find_nvcc(${_lamina_newest})
  endif()
  enable_language(CUDA)
  lamina_cuda_refusal("${CMAKE_CUDA_COMPILER_VERSION}" ${_lamina_newest} _why)
  if(NOT _why STREQUAL "")
    message(FATAL_ERROR "${CMAKE_CUDA_COMPILER} is CUDA ${CMAKE_CUDA_COMPILER_VERSION}. ${_why} Name another nvcc with "
                        "CUDACXX or -DCMAKE_CUDA_COMPILER, in a fresh build folder (cmake --fresh).")
  endif()
  # The .cu files are C++20 too (CUDA_STANDARD falls back to CXX_STANDARD), and CMake learnt nvcc's flag for it in
  # 3.25.2: what that release sets, for the older ones (Ubuntu 22.04's 3.22, Debian 12's 3.25.1)
  if(CMAKE_VERSION VERSION_LESS 3.25.2 AND CMAKE_CUDA_COMPILER_ID STREQUAL "NVIDIA")
    set(CMAKE_CUDA20_STANDARD_COMPILE_OPTION "-std=c++20")
    set(CMAKE_CUDA20_EXTENSION_COMPILE_OPTION "-std=c++20")
  endif()
  # nvcc packs a fatbin's PTX alone and stores its machine code (SASS), nearly all of a program, unpacked; size packs
  # every entry with zstd: lamina 170 -> 44 MB built for 86-real;120-real, the same code unpacked. The driver
  # unpacks an entry when it loads its module, once per process: ~65 ms more per GPU had it loaded every module.
  add_compile_options($<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CUDA_COMPILER_ID:NVIDIA>>:-compress-mode=size>)
  # `enable_language(CUDA)` gives the .cu compile rules but NOT the imported targets, so `CUDA::cudart_static` has to
  # be brought in explicitly for the host-side tests that call cudaMalloc themselves.
  find_package(CUDAToolkit REQUIRED)
  # The CUDA runtime linked into every program (the CUDA language's own link and CUDA::cudart_static alike): a program
  # loads the driver alone, and no CUDA runtime of another version on the library path can stand in for its own.  On
  # Windows CUDA 13's cudart.lib is this same static library; on Linux libcudart.so is a library of its own.
  set(CMAKE_CUDA_RUNTIME_LIBRARY Static)
  message(STATUS "Lamina: CUDA ${CMAKE_CUDA_COMPILER_VERSION}, architectures ${CMAKE_CUDA_ARCHITECTURES}")
endif()

# GCC 12-14 miscompile with ipa-modref: the summary of a function kept out of line can miss its reads through a
# lambda's by-reference capture passed by value, and the caller's store into the captured variable is then dropped as
# dead (GCC bug 115033's kind, a regression since GCC 12; GCC 15 computes it right) - a std::all_of over a [&]
# predicate, kept out of line at -O3, compared against the variable's earlier value.  Off for every file built here
# (ggml's too) and for the CUDA files' host code where nvcc's host compiler is that GCC.
if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND CMAKE_CXX_COMPILER_VERSION VERSION_GREATER_EQUAL 12 AND
   CMAKE_CXX_COMPILER_VERSION VERSION_LESS 15)
  add_compile_options($<$<COMPILE_LANGUAGE:C,CXX>:-fno-ipa-modref>)
  if(LAMINA_ENABLE_CUDA AND (NOT CMAKE_CUDA_HOST_COMPILER OR CMAKE_CUDA_HOST_COMPILER STREQUAL CMAKE_CXX_COMPILER))
    add_compile_options($<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CUDA_COMPILER_ID:NVIDIA>>:-Xcompiler=-fno-ipa-modref>)
  endif()
  message(STATUS "Lamina: GCC ${CMAKE_CXX_COMPILER_VERSION} builds with -fno-ipa-modref (a miscompile of GCC 12-14)")
endif()

# Warnings live on an INTERFACE target that every target of this file links but the vendored libraries' (the loop at
# its end), NOT in add_compile_options: applied globally they would also hit the vendored code and ggml's, whose
# warnings are not this project's to fix.
#
# MSVC's flags go to clang-cl too (MSVC is set for both: Windows on Arm compiles with clang-cl), and nvcc's host
# compiler on Windows is always MSVC's cl.  Every flag is guarded by COMPILE_LANGUAGE:CXX.  Without that guard nvcc
# receives bare `/W4 /utf-8` and dies with "A single input file is required for a non-link phase" - it parses them as
# inputs rather than host flags.  Host flags for CUDA must go through -Xcompiler, which is what COMPILE_LANGUAGE:CUDA
# does below.
add_library(lamina_warnings INTERFACE)
target_compile_options(lamina_warnings INTERFACE
  $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<BOOL:${MSVC}>>:/W4>
  $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<BOOL:${MSVC}>>:/utf-8>
  # C4324: a struct padded after an alignas member (the CPU pool's activation images), as intended; the CUDA
  # sources that include them (the Qwen3.6 path) see it through the host compiler.
  $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<BOOL:${MSVC}>>:/wd4324>
  $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<PLATFORM_ID:Windows>>:-Xcompiler=/wd4324>
  $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<NOT:$<BOOL:${MSVC}>>>:-Wall>
  $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<NOT:$<BOOL:${MSVC}>>>:-Wextra>
  $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<PLATFORM_ID:Windows>>:-Xcompiler=/W4>
  # C4211 comes from the host stubs nvcc generates for kernels with internal linkage (anonymous namespaces).
  $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<PLATFORM_ID:Windows>>:-Xcompiler=/wd4211>)
# fopen, sscanf and getenv are standard C; MSVC deprecates them in favour of its own _s variants.
target_compile_definitions(lamina_warnings INTERFACE $<$<PLATFORM_ID:Windows>:_CRT_SECURE_NO_WARNINGS>)
if(LAMINA_WERROR)
  target_compile_options(lamina_warnings INTERFACE
    $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<BOOL:${MSVC}>>:/WX>
    $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<NOT:$<BOOL:${MSVC}>>>:-Werror>
    # the CUDA sources' host code too (their /W4 above): a warning there printed and passed before
    $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<PLATFORM_ID:Windows>>:-Xcompiler=/WX>
    # and nvcc's own diagnostics (its front end's #NNN-D, the device code's among them)
    $<$<COMPILE_LANGUAGE:CUDA>:--Werror=all-warnings>)
endif()

# Files built into a program (cmake/embed_files.cmake, include/lamina/embedded.hpp): `out`, a source of the build tree,
# defines lamina::<func>(path) for the files that `glob` matches below `dir`.
function(lamina_embed out dir glob func comment)
  file(GLOB_RECURSE _files CONFIGURE_DEPENDS ${dir}/${glob})
  add_custom_command(OUTPUT ${out}
    COMMAND ${CMAKE_COMMAND} -DDIR=${dir} -DGLOB=${glob} -DOUT=${out} -DFUNC=${func}
            -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_files.cmake
    DEPENDS ${_files} ${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_files.cmake
    COMMENT "${comment}" VERBATIM)
endfunction()

# ---- lamina_artifact -------------------------------------------------------
# Header-only, and that is a deliberate property rather than an unfinished split: the GGUF reader and the
# scalar dequantizers hold no state worth hiding, and a header-only boundary cannot introduce a
# duplicate-symbol or missing-declaration bug into code that is already validated against the real artifact.
add_library(lamina_artifact INTERFACE)
target_include_directories(lamina_artifact INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)

add_executable(lamina-gguf src/artifact/gguf_reader.cpp)
target_link_libraries(lamina-gguf PRIVATE lamina_artifact)

add_executable(lamina-dequant src/artifact/dequant.cpp)
target_link_libraries(lamina-dequant PRIVATE lamina_artifact)
# this file is now nothing but the CLI entry point, and its inherited guard spells that as a "selftest"
target_compile_definitions(lamina-dequant PRIVATE LAMINA_DEQUANT_SELFTEST)
# the GGUF reader on synthetic files (CPU only; against ggml's type table where ggml is built: below)
add_executable(gguf_reader_test tests/core/gguf_reader_test.cpp)
target_link_libraries(gguf_reader_test PRIVATE lamina_artifact)
add_test(NAME gguf_reader_test COMMAND gguf_reader_test)

# ---- lamina_core (CUDA) ---------------------------------------------------
# Only built when CUDA is on, so the targets above keep working on a machine with no toolkit.  The arch guard
# above has already refused anything older than sm_80 by the time this runs.
if(LAMINA_ENABLE_CUDA)
  add_library(lamina_core STATIC src/platform/memory.cpp src/core/weights.cpp src/core/layout.cpp
                                 src/platform/console_quit.cpp src/platform/slice_read.cpp src/platform/spill.cpp
                                 src/platform/notice.cpp src/platform/spawn.cpp src/platform/nvml.cpp
                                 src/core/disk_tier.cpp src/core/cuda_fault.cpp src/core/gguf_loader.cpp
                                 src/core/graph_dump.cpp src/core/graph_capture.cpp src/core/device_memory.cpp
                                 src/core/vmm.cpp src/core/weight_arena.cpp src/platform/vram_budget.cpp)
  target_include_directories(lamina_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
  # CUDA::cudart_static is PUBLIC because host translation units call the runtime: the .cu sources get cudart through
  # the CUDA language rules, a .cpp does not.
  target_link_libraries(lamina_core PUBLIC CUDA::cudart_static)
  if(WIN32)
    target_link_libraries(lamina_core PRIVATE dxgi)   # the VRAM budget's report (platform/vram_budget.hpp)
  endif()

  # ---- lamina_kernels ----
  # Naive first, each with a parity test against a reference that was itself validated against ggml.  The
  # kernels link `lamina_artifact` for the scalar dequantizers, because using the VALIDATED scalar path as the
  # reference is the whole point - a kernel checked against another copy of itself proves nothing.
  add_library(lamina_kernels STATIC src/kernels/cuda/quantize_act.cu
                          src/kernels/cuda/rope.cu
                          src/kernels/cuda/sampler.cu
    src/kernels/cuda/s2_expert_grouped.cu
                          src/kernels/cuda/shared_expert.cu
                          src/kernels/cuda/gr.cu
                          src/kernels/cuda/qsa.cu
                          src/kernels/cuda/mapped_copy.cu
                          src/kernels/cuda/native_mmvq.cu
                          src/kernels/cuda/native_mma.cu
                          src/kernels/cuda/native_bf16.cu
                          src/kernels/cuda/native_gr_norm.cu
                          src/kernels/cuda/native_moe.cu
                          src/kernels/cuda/native_gr_postops.cu
                          src/kernels/cuda/native_router.cu
                          src/kernels/cuda/native_qsa.cu
                          src/kernels/cuda/native_rope.cu
                          src/kernels/cuda/native_ple_postops.cu
                          src/kernels/cuda/native_qsa_indexer.cu
                          src/kernels/cuda/ple.cu
                          src/kernels/cuda/kv_q8.cu
                          src/kernels/cuda/kv_q4.cu
                          src/kernels/cuda/fused_gr.cu
                          src/kernels/cuda/cvec.cu
                          src/kernels/cuda/qsa_decode_attn.cu
                          src/kernels/cuda/fused_gdn.cu
                          src/kernels/cuda/dequant_f16.cu
                          src/kernels/cuda/qsa_select.cu
                          src/kernels/cuda/verify_kernels.cu
                          src/kernels/cuda/draft_proxy.cu
                          src/kernels/cuda/dflash.cu
                          src/kernels/cuda/iq_kernels.cu
                          src/kernels/cuda/nvfp4_gemm.cu
                          src/kernels/cuda/gemm.cu
                          src/kernels/ngram.cpp
                          src/ngram/ple_reader.cpp
                          src/platform/direct_file.cpp)
  target_link_libraries(lamina_kernels PUBLIC lamina_core lamina_artifact)
  # llama.cpp's block layouts and codebook grids for the i-quant formats (MIT, third_party/ggml)
  target_include_directories(lamina_kernels PRIVATE third_party/ggml third_party/ggml-tq)
  # Peer-GPU (RTX 5060 Ti, sm_120a) native FP4 Tensor Core MXFP4 decode/dedup kernels for NemoChonk.
  # Compiled for 120a-real only so non-Blackwell builds/cards stay untouched and fall back to SOA DP4A.
  set(_lamina_nemo_fp4_arch "")
  foreach(_a ${CMAKE_CUDA_ARCHITECTURES})
    if(_a MATCHES "^120a?(-real|-virtual)?$")
      set(_lamina_nemo_fp4_arch "120a-real")
    endif()
  endforeach()
  if(_lamina_nemo_fp4_arch)
    add_library(lamina_nemo_mxfp4_fp4 OBJECT src/kernels/cuda/nemo_mxfp4_fp4.cu)
    set_target_properties(lamina_nemo_mxfp4_fp4 PROPERTIES CUDA_ARCHITECTURES "${_lamina_nemo_fp4_arch}")
    target_include_directories(lamina_nemo_mxfp4_fp4 PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include third_party/ggml)
    target_compile_definitions(lamina_nemo_mxfp4_fp4 PRIVATE LAMINA_HAVE_NEMO_MXFP4_FP4=1)
    target_sources(lamina_kernels PRIVATE $<TARGET_OBJECTS:lamina_nemo_mxfp4_fp4>)
    target_compile_definitions(lamina_kernels PRIVATE LAMINA_HAVE_NEMO_MXFP4_FP4=1)
  endif()
  # Match the pinned llama.cpp CUDA arithmetic contract for this adapter only.
  set_source_files_properties(src/kernels/cuda/native_mmvq.cu src/kernels/cuda/native_mma.cu src/kernels/cuda/native_bf16.cu
    src/kernels/cuda/native_gr_norm.cu
    src/kernels/cuda/native_moe.cu
    src/kernels/cuda/native_gr_postops.cu
    src/kernels/cuda/native_router.cu
    src/kernels/cuda/native_qsa.cu
    src/kernels/cuda/native_rope.cu
    src/kernels/cuda/native_ple_postops.cu
    src/kernels/cuda/native_qsa_indexer.cu
    src/kernels/cuda/draft_proxy.cu
    PROPERTIES COMPILE_OPTIONS "--use_fast_math")

  # ---- lamina_engine -------------------------------------------------------------
  # The COMPOSED layer lives here and not in `lamina_core`, because it calls kernels and `lamina_kernels`
  # already links `lamina_core` - putting `gdn_layer` in core would make the two mutually dependent.  A third
  # library is the honest shape of the dependency graph: core knows about devices and weights, kernels know
  # about arithmetic, and this one knows the ORDER the arithmetic happens in.
  # the models' expert profiles (data/expert-profiles), --expert-profile builtin (the default under --serve)
  lamina_embed(${CMAKE_CURRENT_BINARY_DIR}/embedded_profile.cpp ${CMAKE_CURRENT_SOURCE_DIR}/data/expert-profiles *.bin
               profile_file "Embedding the expert profiles")
  add_library(lamina_engine STATIC src/core/layer.cpp src/core/session.cpp src/core/expert_source.cpp
    src/core/expert_cache.cpp src/core/native_head.cpp src/core/native_dense.cpp src/core/verify.cpp src/core/mtp.cpp src/core/dflash.cpp
    src/core/prompt_cache.cpp src/core/adaptive_tier.cpp src/core/tier_gpu.cpp src/core/arena_place.cpp
    src/core/split_head.cpp src/core/gpu_select.cpp src/core/peer_link.cpp src/core/boot_cache.cpp
    src/core/peer_rules.cpp src/core/gpu_usable.cu src/core/pack_image.cpp
    src/core/control_vector.cpp src/core/model_check.cpp src/core/ggml_floats.cpp
    ${CMAKE_CURRENT_BINARY_DIR}/embedded_profile.cpp)
  # the architectures a GPU the build has no kernels for is told of (a definition's value cannot hold a ';')
  string(REPLACE ";" "," _lamina_archs "${CMAKE_CUDA_ARCHITECTURES}")
  set_source_files_properties(src/core/gpu_usable.cu PROPERTIES
                              COMPILE_DEFINITIONS "LAMINA_CUDA_ARCHS=\"${_lamina_archs}\"")
  target_include_directories(lamina_engine PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(lamina_engine PUBLIC lamina_core lamina_kernels lamina_kernels_cpu CUDA::cudart_static
                        ${CMAKE_DL_LIBS})

  # `lamina-engine generate`.  The FIRST user-facing program: everything under it is a component, and this is what
  # composes them into a token.  No tokenizer - the prompt arrives as ids - because the parity checks compare logits
  # against llama.cpp on the SAME ids and a tokenizer on one side of that comparison is a second variable.
  # batched prompt processing (tensor-core GEMMs: lamina_kernels' gemm.cu).
  add_library(lamina_prefill STATIC src/prefill/gemm.cpp src/prefill/kernels.cu src/prefill/experts.cpp
                                    src/prefill/prefill.cpp src/prefill/split.cpp)
  target_include_directories(lamina_prefill PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
  target_link_libraries(lamina_prefill PUBLIC lamina_engine CUDA::cudart_static)

  # the engine as a library: the lamina-engine binary's main (src/program/main.cpp) and lamina's engine thread,
  # which speaks the --serve protocol through in-process channels (serve_io.hpp)
  add_library(lamina_serve_io STATIC src/program/serve_io.cpp)
  target_include_directories(lamina_serve_io PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(lamina_serve_io PRIVATE lamina_core)   # Ctrl+C as a QUIT (platform/console_quit.cpp)
  add_library(lamina_program STATIC src/program/generate.cpp src/program/flash_engine.cpp src/program/family_switch.cpp src/program/drive.cpp
              src/program/prompt_buffers.cpp src/program/draft_dump.cpp src/program/prompt_path.cpp
              src/program/kv_grow.cpp src/program/decode_round.cpp src/program/serve_loop.cpp
              src/program/generate_mode.cpp)
  target_include_directories(lamina_program PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
  target_link_libraries(lamina_program PUBLIC lamina_engine lamina_prefill lamina_spec lamina_serve_io lamina_cards
                        CUDA::cudart_static)
  # src/platform/cpu_floor.cpp: the CPU check before anything else of the program runs
  add_executable(lamina-engine src/program/main.cpp src/platform/cpu_floor.cpp)
  target_link_libraries(lamina-engine PRIVATE lamina_program)
  # the hyper-connection read's fused up projection + mix against the product + gr_mix_r at every sub-chunk size (--bench)
  add_executable(gr_upmix_parity tests/prefill/gr_upmix_parity.cu)
  target_link_libraries(gr_upmix_parity PRIVATE lamina_prefill CUDA::cudart_static)
  add_test(NAME gr_upmix_parity COMMAND gr_upmix_parity)
  set_tests_properties(gr_upmix_parity PROPERTIES SKIP_RETURN_CODE 77)

  add_executable(adaptive_policy_test tests/core/adaptive_policy_test.cpp)
  add_executable(transfer_policy_test tests/prefill/transfer_policy_test.cpp)
  # the layers a --prompt-split stage may start at (lamina/prefill/split.hpp; CPU only)
  add_executable(split_stages_test tests/prefill/split_stages_test.cpp)
  target_link_libraries(split_stages_test PRIVATE lamina_prefill)
  # peer_link's choice of peer access between two GPUs on times measured (lamina/core/peer_link.hpp; CPU only)
  add_executable(peer_pick_test tests/core/peer_pick_test.cpp src/core/peer_rules.cpp)
  target_include_directories(peer_pick_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  # the matrix products' planner on cards described by hand (src/kernels/cuda/gemm_plan.hpp, host code alone)
  add_executable(gemm_plan_test tests/kernels/gemm_plan_test.cpp)
  target_include_directories(gemm_plan_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/cuda)
  target_include_directories(transfer_policy_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_include_directories(adaptive_policy_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(adaptive_policy_test PRIVATE lamina_artifact)
  # the adaptive tier's guard: on for an expert in pageable RAM, not for one only in VRAM (CPU only)
  add_executable(adaptive_guard_test tests/core/adaptive_guard_test.cpp)
  target_link_libraries(adaptive_guard_test PRIVATE lamina_engine)
  # #477: the learned expert profile (--expert-profile-save): its order and make_profile.py's file format (CPU only)
  add_executable(expert_profile_save_test tests/core/expert_profile_save_test.cpp)
  target_link_libraries(expert_profile_save_test PRIVATE lamina_engine)
  # the prompt cache's checkpoint retention (spread_victim) against least recent use (CPU only)
  add_executable(prompt_cache_spread_test tests/core/prompt_cache_spread_test.cpp)
  target_link_libraries(prompt_cache_spread_test PRIVATE lamina_engine)
  # the conversation cache's ownership: retention, the starvation regression, and the park's budgets (CPU only)
  add_executable(conversation_cache_test tests/core/conversation_cache_test.cpp)
  target_link_libraries(conversation_cache_test PRIVATE lamina_engine)
  # the prompt cache's pinned buffers for a run's checkpoints inside it, where the chains hold them all (a CUDA device)
  add_executable(prompt_cache_pinned_test tests/core/prompt_cache_pinned_test.cpp)
  target_link_libraries(prompt_cache_pinned_test PRIVATE lamina_engine)
  # the prompt cache after non-finite logits: what it forgets, the sessions that decode then (CPU only)
  add_executable(prompt_cache_poison_test tests/core/prompt_cache_poison_test.cpp)
  target_link_libraries(prompt_cache_poison_test PRIVATE lamina_engine)
  # the prompt cache's files written ahead: of the conversations a park would evict, their eviction then writing
  # nothing, taken back whole from the file or from RAM (CPU only)
  add_executable(prompt_cache_ahead_test tests/core/prompt_cache_ahead_test.cpp)
  target_link_libraries(prompt_cache_ahead_test PRIVATE lamina_engine)

  # the model families: the guards, the geometry from metadata, the layout tables (synthetic GGUFs, CPU only)
  add_executable(model_family_test tests/core/model_family_test.cpp)
  target_link_libraries(model_family_test PRIVATE lamina_artifact)
  # the native pack's token embedding: every type the engine's embedding reads taken (synthetic GGUFs, CPU only)
  add_executable(pack_embed_test tests/core/pack_embed_test.cpp)
  target_link_libraries(pack_embed_test PRIVATE lamina_engine)
  # the native pack's prism.hadamard: identity and explicit signs taken, explicit sets short of a width refused
  # (synthetic GGUFs, CPU only)
  add_executable(pack_hadamard_test tests/core/pack_hadamard_test.cpp)
  target_link_libraries(pack_hadamard_test PRIVATE lamina_engine)
  # the expert arena's reads of the model's file against its blobs, every expert in it and one only in VRAM (a
  # synthetic GGUF; CPU only: without a GPU the arena stays in pageable memory)
  add_executable(arena_read_test tests/core/arena_read_test.cpp)
  target_link_libraries(arena_read_test PRIVATE lamina_engine)
  # the elastic K/V's growth when a new chunk cannot be cleared or filled, its chunks holding other bytes before (a GPU
  # with virtual memory management, else skipped)
  add_executable(kv_elastic_clear_test tests/core/kv_elastic_clear_test.cpp)
  target_link_libraries(kv_elastic_clear_test PRIVATE lamina_engine)

  add_executable(disk_tier_test tests/core/disk_tier_test.cpp)
  target_link_libraries(disk_tier_test PRIVATE lamina_core)
  # a layer's tensors by name, and the QSA shapes core and the kernels derive alike for every compiled shape (CPU only)
  add_executable(layout_test tests/core/layout_test.cpp)
  target_link_libraries(layout_test PRIVATE lamina_core)
  # the path loaders' GGUF tensors: by name, read ahead, as floats, an expert's stride; on the device with a GPU
  # (synthetic GGUFs; the device part skipped without one)
  add_executable(gguf_loader_test tests/core/gguf_loader_test.cpp)
  target_link_libraries(gguf_loader_test PRIVATE lamina_core)
  # the dense weights' loader: the arena from the index, a skip compacting it, every index it refuses unwritten (a GPU)
  add_executable(weights_test tests/core/weights_test.cpp)
  target_link_libraries(weights_test PRIVATE lamina_core)
  # how the options name a GPU: ordinals, UUIDs, bus ids, names whole or in part, and why none is found (CPU only)
  add_executable(gpu_select_test tests/core/gpu_select_test.cpp)
  target_link_libraries(gpu_select_test PRIVATE lamina_engine)
  # a boot's cache file: this boot's lines read, kept or replaced, other boots' dropped, the file named or none (CPU only)
  add_executable(boot_cache_test tests/core/boot_cache_test.cpp)
  target_link_libraries(boot_cache_test PRIVATE lamina_engine)
  # the sequence state: every compiled shape's carve inside its bytes, a checkpoint loaded and saved alike (a GPU)
  add_executable(session_test tests/core/session_test.cpp)
  target_link_libraries(session_test PRIVATE lamina_engine)
  # the projections served in their GGUF blocks, and the shard checks before any upload (synthetic GGUFs, CPU only)
  add_executable(native_dense_test tests/core/native_dense_test.cpp)
  target_link_libraries(native_dense_test PRIVATE lamina_engine)
  # the output head's blocks on the device, the rows it keeps, the files it refuses (a synthetic GGUF; a GPU)
  add_executable(native_head_test tests/core/native_head_test.cpp)
  target_link_libraries(native_head_test PRIVATE lamina_engine)
  # Inkling 2: a prompt chunk's rows against the VRAM a split's two cards hold the context in (CPU only)
  add_executable(prefill_budget_test tests/inkling2/prefill_budget_test.cpp)
  target_include_directories(prefill_budget_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  # the picture rows' reader: a list of the encoder's files reads as one file of their records (CPU only)
  add_executable(vision_records_test tests/core/vision_records_test.cpp)
  target_link_libraries(vision_records_test PRIVATE lamina_serve_io)
  # --tokens-file's reader, every path's: the file's bytes as --tokens' text (CPU only)
  add_executable(tokens_file_test tests/core/tokens_file_test.cpp)
  target_link_libraries(tokens_file_test PRIVATE lamina_serve_io)
  # the serve loop's input: a STOP read while its request's line waits is the request's, one before it stale (CPU only)
  add_executable(serve_input_test tests/core/serve_input_test.cpp)
  target_link_libraries(serve_input_test PRIVATE lamina_serve_io)

  add_executable(control_vector_test tests/core/control_vector_test.cpp)
  target_link_libraries(control_vector_test PRIVATE lamina_engine)
  # Hy4-flash's file check: the widths its kernels are built for passed, others refused (synthetic GGUFs, CPU only)
  add_executable(hy4_file_check_test tests/core/hy4_file_check_test.cpp)
  target_link_libraries(hy4_file_check_test PRIVATE lamina_engine)
  add_executable(inkling2_file_check_test tests/core/inkling2_file_check_test.cpp)
  target_link_libraries(inkling2_file_check_test PRIVATE lamina_engine)
  # the draft layer's dense tensors against what the drafter reads: names, kinds and shapes (CPU only)
  add_executable(mtp_tensors_test tests/core/mtp_tensors_test.cpp)
  target_link_libraries(mtp_tensors_test PRIVATE lamina_engine)
  # a sampled request's drafts: the number a position draws with, on the host, and a draft's chance to pass (CPU only)
  add_executable(draft_pass_test tests/core/draft_pass_test.cpp)
  target_include_directories(draft_pass_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  # Inkling 2's checkpoint marks against the rules they had before the shared glue, over generated conversations
  # (CPU only)
  add_executable(inkling2_marks_test tests/inkling2/checkpoint_marks_test.cpp src/inkling2/inkling2_marks.cpp)
  target_include_directories(inkling2_marks_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  if(LAMINA_BUILD_TESTS)
    add_test(NAME draft_pass_test COMMAND draft_pass_test)
    add_test(NAME expert_profile_save_test COMMAND expert_profile_save_test)
    add_test(NAME prompt_cache_spread_test COMMAND prompt_cache_spread_test)
    add_test(NAME conversation_cache_test COMMAND conversation_cache_test)
    add_test(NAME prompt_cache_pinned_test COMMAND prompt_cache_pinned_test)
    set_tests_properties(prompt_cache_pinned_test PROPERTIES SKIP_RETURN_CODE 77)
    add_test(NAME prompt_cache_poison_test COMMAND prompt_cache_poison_test)
    add_test(NAME prompt_cache_ahead_test COMMAND prompt_cache_ahead_test)
    add_test(NAME disk_tier_test COMMAND disk_tier_test)
    add_test(NAME layout_test COMMAND layout_test)
    add_test(NAME gguf_loader_test COMMAND gguf_loader_test)
    add_test(NAME weights_test COMMAND weights_test)
    add_test(NAME gpu_select_test COMMAND gpu_select_test)
    add_test(NAME boot_cache_test COMMAND boot_cache_test)
    add_test(NAME session_test COMMAND session_test)
    set_tests_properties(session_test PROPERTIES SKIP_RETURN_CODE 77)
    add_test(NAME native_dense_test COMMAND native_dense_test)
    add_test(NAME native_head_test COMMAND native_head_test)
    set_tests_properties(native_head_test PROPERTIES SKIP_RETURN_CODE 77)
    set_tests_properties(weights_test PROPERTIES SKIP_RETURN_CODE 77)
    add_test(NAME prefill_budget_test COMMAND prefill_budget_test)
    add_test(NAME vision_records_test COMMAND vision_records_test)
    add_test(NAME tokens_file_test COMMAND tokens_file_test)
    add_test(NAME serve_input_test COMMAND serve_input_test)
    add_test(NAME model_family_test COMMAND model_family_test)
    add_test(NAME pack_embed_test COMMAND pack_embed_test)
    add_test(NAME pack_hadamard_test COMMAND pack_hadamard_test)
    add_test(NAME arena_read_test COMMAND arena_read_test)
    add_test(NAME kv_elastic_clear_test COMMAND kv_elastic_clear_test)
    set_tests_properties(kv_elastic_clear_test PROPERTIES SKIP_RETURN_CODE 77)
    add_test(NAME control_vector_test COMMAND control_vector_test)
    add_test(NAME hy4_file_check_test COMMAND hy4_file_check_test)
    add_test(NAME inkling2_file_check_test COMMAND inkling2_file_check_test)
    add_test(NAME mtp_tensors_test COMMAND mtp_tensors_test)
    add_test(NAME inkling2_marks_test COMMAND inkling2_marks_test)
    add_test(NAME adaptive_policy_test COMMAND adaptive_policy_test)
    add_test(NAME adaptive_guard_test COMMAND adaptive_guard_test)
    add_test(NAME transfer_policy_test COMMAND transfer_policy_test)
    add_test(NAME split_stages_test COMMAND split_stages_test)
    add_test(NAME peer_pick_test COMMAND peer_pick_test)
    add_test(NAME gemm_plan_test COMMAND gemm_plan_test)
    add_test(NAME deterministic_adapt_help COMMAND lamina-engine --deterministic-adapt --help-all)
    set_tests_properties(deterministic_adapt_help PROPERTIES
                         PASS_REGULAR_EXPRESSION "--deterministic-adapt")
  endif()

  # A kernel test: a program calling the CUDA runtime, linked with lamina_kernels (and LIBS), and the ctest test
  # running it with ARGS (none with NO_TEST). A host .cpp gets the toolkit's headers and cudart explicitly: enabling
  # the CUDA language gives them to .cu sources only.
  function(lamina_kernel_test name source)
    cmake_parse_arguments(PARSE_ARGV 2 T "NO_TEST" "" "LIBS;ARGS")
    add_executable(${name} ${source})
    target_include_directories(${name} PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
    target_link_libraries(${name} PRIVATE lamina_kernels ${T_LIBS} CUDA::cudart_static)
    if(NOT T_NO_TEST)
      add_test(NAME ${name} COMMAND ${name} ${T_ARGS})
    endif()
  endfunction()

  # every format's FP16 from dequant_f16's wide and narrow kernels and the experts' iq_dequant_f16: the same bytes
  lamina_kernel_test(dequant_identity tests/kernels/dequant_identity.cu)
  lamina_kernel_test(iq_parity tests/kernels/iq_parity.cpp NO_TEST)
  lamina_kernel_test(shared_expert_parity tests/kernels/shared_expert_parity.cpp ARGS --selftest)
  lamina_kernel_test(gr_parity tests/kernels/gr_parity.cpp ARGS --selftest)
  lamina_kernel_test(draft_proxy_parity tests/kernels/draft_proxy_parity.cpp ARGS --selftest)
  lamina_kernel_test(gdn_parity tests/kernels/gdn_parity.cpp ARGS --selftest)
  lamina_kernel_test(sampler_parity tests/kernels/sampler_parity.cpp ARGS --selftest)
  set_tests_properties(sampler_parity PROPERTIES ENVIRONMENT "LAMINA_OLD_SAMPLER=0;LAMINA_SAMPLER_ONE_BLOCK=0")
  # the same fixtures on the other two sampled paths: the one-block kernel and the 0.1.20 kernel
  add_test(NAME sampler_parity_one_block COMMAND sampler_parity --selftest)
  set_tests_properties(sampler_parity_one_block PROPERTIES ENVIRONMENT "LAMINA_OLD_SAMPLER=0;LAMINA_SAMPLER_ONE_BLOCK=1")
  add_test(NAME sampler_parity_old COMMAND sampler_parity --selftest)
  set_tests_properties(sampler_parity_old PROPERTIES ENVIRONMENT "LAMINA_OLD_SAMPLER=1;LAMINA_SAMPLER_ONE_BLOCK=0")

  lamina_kernel_test(rope_parity tests/kernels/rope_parity.cpp ARGS --selftest)
  lamina_kernel_test(quantize_act_parity tests/kernels/quantize_act_parity.cpp ARGS --selftest)
  # the Q2_0 blob experts' activation quantizer against the CPU pool's (its x86 kernels), byte for byte
  if(LAMINA_CPU_X86)
    lamina_kernel_test(q8_0_scaled_parity tests/kernels/q8_0_scaled_parity.cpp LIBS lamina_kernels_cpu)
  endif()
  lamina_kernel_test(qsa_parity tests/kernels/qsa_parity.cpp ARGS --selftest)

  # ---- the PLE n-gram hash, the IQ4_NL table read, and the PLE block ----
  # `ngram.cpp` is host-only but lives in `lamina_kernels` because `ple.cu` shares its geometry constants, and
  # splitting them across two libraries would only add a layer.
  #
  # The pack, the original GGUF and the ggml capture are all REQUIRED inputs: this test's oracles are real
  # artifacts, so the working directory is pinned to the source tree and a missing input is a hard error
  # INSIDE the test.  A test that passes by finding nothing to compare is the failure mode this project keeps
  # re-learning.
  lamina_kernel_test(kv_q8_parity tests/kernels/kv_q8_parity.cpp)
  # q8_0_code, the q8_0 K/V cells' quantizer, bitwise against ggml-cuda's from a file of either mode: the test's own
  # without --use_fast_math (the qwen35 path's), q8_0_code_fm.cu with it (Hy4-flash's, Inkling 2's and ggml-cuda's)
  lamina_kernel_test(q8_0_code_test tests/kernels/q8_0_code_test.cu)
  target_sources(q8_0_code_test PRIVATE tests/kernels/q8_0_code_fm.cu)
  set_source_files_properties(tests/kernels/q8_0_code_fm.cu PROPERTIES COMPILE_OPTIONS "--use_fast_math")
  set_tests_properties(q8_0_code_test PROPERTIES SKIP_RETURN_CODE 77)   # no device
  # The draft layer's Q2_0 experts (moe_grouped_s2) against FP64 from ggml's reading of the GGUF blocks, stage by stage;
  # a token alone bitwise its window's rows.  Again through SwiGLU's and the quantizer's two launches.
  lamina_kernel_test(s2_expert_parity tests/kernels/s2_expert_parity.cpp LIBS ggml-base)
  add_test(NAME s2_expert_parity_two_launches COMMAND s2_expert_parity)
  set_tests_properties(s2_expert_parity s2_expert_parity_two_launches PROPERTIES SKIP_RETURN_CODE 77)   # no device
  set_tests_properties(s2_expert_parity_two_launches PROPERTIES ENVIRONMENT "LAMINA_S2_SWIGLU_Q8=0")

  # The control vector's kernel: against FP64, and bitwise against the writes and the norm it stands in for (synthetic)
  lamina_kernel_test(cvec_parity tests/kernels/cvec_parity.cpp LIBS lamina_prefill ARGS --selftest)

  # The verify window's batched kernels vs the per-token kernel sequences they replace, bitwise (synthetic data).
  lamina_kernel_test(verify_parity tests/kernels/verify_parity.cpp LIBS lamina_prefill lamina_kernels_cpu ARGS --selftest)
  # A failed window's release while a GPU tier's share lands after it: the graph runs to its end (release_flags).
  lamina_kernel_test(flag_release_test tests/kernels/flag_release_test.cu)
  set_tests_properties(flag_release_test PROPERTIES SKIP_RETURN_CODE 77)   # no device
  # copy_from_mapped at every count, a tail of one to three floats too, both ways (the split head's logits)
  lamina_kernel_test(mapped_copy_test tests/kernels/mapped_copy_test.cu)
  set_tests_properties(mapped_copy_test PROPERTIES SKIP_RETURN_CODE 77)   # no device
  # the DFlash2 drafter's kernels against host arithmetic of llama.cpp's graph and walk
  lamina_kernel_test(dflash_test tests/kernels/dflash_test.cu)
  set_tests_properties(dflash_test PROPERTIES SKIP_RETURN_CODE 77)   # no device
  # the kernels' errors thrown to their callers (a refused argument, a launch's check), the device working after them
  lamina_kernel_test(kernel_errors_test tests/kernels/kernel_errors_test.cu LIBS lamina_prefill)
  set_tests_properties(kernel_errors_test PROPERTIES SKIP_RETURN_CODE 77)   # no device
  # the prompt path's router against an FP64 reference at each routing: ties, one lane's picks, masked experts
  lamina_kernel_test(route_parity tests/prefill/route_parity.cpp LIBS lamina_prefill)
  set_tests_properties(route_parity PROPERTIES SKIP_RETURN_CODE 77)   # no device
  # a capture's end (graph_capture.hpp): a graph that runs; each failure the step's, no error left for the next launch
  lamina_kernel_test(graph_capture_test tests/core/graph_capture_test.cpp LIBS lamina_core)
  set_tests_properties(graph_capture_test PROPERTIES SKIP_RETURN_CODE 77)   # no device
  # a graph written out node by node (graph_dump.hpp): kernels given their argument pointers and a packed buffer
  lamina_kernel_test(graph_dump_test tests/core/graph_dump_test.cu LIBS lamina_core)
  set_tests_properties(graph_dump_test PROPERTIES SKIP_RETURN_CODE 77)   # no device
  lamina_kernel_test(cuda_owners_test tests/core/cuda_owners_test.cpp LIBS lamina_core)
  set_tests_properties(cuda_owners_test PROPERTIES SKIP_RETURN_CODE 77)   # no device
  # OnDevice on a thread that chose no GPU, and the fault probe there: no context made on GPU 0
  lamina_kernel_test(on_device_test tests/core/on_device_test.cpp LIBS lamina_core)
  set_tests_properties(on_device_test PROPERTIES SKIP_RETURN_CODE 77)   # no device
  # a request's logit_bias: the GEN key parsed and checked (gen_fits), BiasRow's device row request after request
  lamina_kernel_test(logit_bias_test tests/core/logit_bias_test.cpp LIBS lamina_serve_io lamina_core)
  # a profile's sized slots: a fill and a read back bounded by their own slot, not by the largest
  lamina_kernel_test(expert_cache_test tests/core/expert_cache_test.cpp LIBS lamina_engine)
  set_tests_properties(expert_cache_test PROPERTIES SKIP_RETURN_CODE 77)   # no device
  # a virtual memory range on its own card whichever card is current at its map
  lamina_kernel_test(vmm_test tests/core/vmm_test.cpp LIBS lamina_core)
  set_tests_properties(vmm_test PROPERTIES SKIP_RETURN_CODE 77)   # fewer than two GPUs

  # The QSA block scores and top-k against the kernels they replaced, kept in the test: bitwise (synthetic data).
  lamina_kernel_test(qsa_select_parity tests/kernels/qsa_select_parity.cu)
  # The MMVQ of 2..8 tokens from interleaved activations against native_mmvq: bitwise (synthetic matrices); the tensor
  # cores' products (native_mma, native_mma_q8_0's jobs) within their tolerance.
  lamina_kernel_test(mmvq_il_parity tests/kernels/mmvq_il_parity.cu)
  # The qwen35 path's LoRA kernels against FP64, a row alone bitwise its window's (synthetic sites).
  lamina_kernel_test(lora_parity tests/kernels/lora_parity.cu)
  # The qwen35 path's decode kernels (the norms with their q8_1 images, the MoE block's end, the router and grouping in
  # one launch) against the kernels they replace: bitwise (synthetic rows).
  lamina_kernel_test(q36k_parity tests/kernels/q36k_parity.cu)
  set_tests_properties(q36k_parity PROPERTIES SKIP_RETURN_CODE 77)   # no device
  # The qwen35 path's prompt attention against FP64 (the FP16 cache and q8_0 rows, both models' heads, chunks at the
  # start and deep); --bench times it.
  lamina_kernel_test(q36_fa_parity tests/kernels/q36_fa_parity.cu)
  set_tests_properties(q36_fa_parity PROPERTIES SKIP_RETURN_CODE 77)   # no device
  # The matrix products (halves and BF16 on the tensor cores, floats) against FP64 at shapes that take every form:
  # tiles past the rows and the outputs, K split, ragged and unaligned, the grouped launch; bitwise from run to run.
  lamina_kernel_test(gemm_parity tests/kernels/gemm_parity.cu)
  set_tests_properties(gemm_parity PROPERTIES SKIP_RETURN_CODE 77)   # no device, or one before sm_80

  # native_mmvq's multi_exact contract, bitwise: a T-column call against T single-column calls on the same Q8_1
  # bytes, with the flag off as the negative control (synthetic, GPU, no model; the control assumes 32-lane warps)
  lamina_kernel_test(mmvq_multi_parity tests/kernels/mmvq_multi_parity.cpp)
  # Several Q8_0 products in one launch (native_mmvq_jobs) against a launch each: bitwise.
  lamina_kernel_test(mmvq_jobs_parity tests/kernels/mmvq_jobs_parity.cpp)
  # A checkpoint inside an Inkling 2 prompt chunk (its window ring and convolution states at a row) against the state
  # a chunk that ends at that row leaves: bitwise (synthetic cells and rows).
  lamina_kernel_test(ink_marks_parity tests/inkling2/marks_parity.cu)
  set_tests_properties(ink_marks_parity PROPERTIES SKIP_RETURN_CODE 77)   # no device

  # Working-set lock of a host region (CPU only).
  add_executable(platform_memory_test tests/platform/memory_test.cpp)
  target_link_libraries(platform_memory_test PRIVATE lamina_core CUDA::cudart_static)
  add_test(NAME platform_memory_test COMMAND platform_memory_test)
  set_tests_properties(platform_memory_test PROPERTIES SKIP_RETURN_CODE 77)   # a lock ulimit -l does not allow

  # The prompt cache's disk tier: a process's folder, the folders of ended ones, unbuffered files (CPU only).
  add_executable(platform_spill_test tests/platform/spill_test.cpp)
  target_link_libraries(platform_spill_test PRIVATE lamina_core CUDA::cudart_static)
  add_test(NAME platform_spill_test COMMAND platform_spill_test)

  # Threads whose exceptions come back to the caller: the loaders' worker pools (CPU only).
  add_executable(platform_workers_test tests/platform/workers_test.cpp)
  target_include_directories(platform_workers_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(platform_workers_test PRIVATE Threads::Threads)
  add_test(NAME platform_workers_test COMMAND platform_workers_test)

  # What the engine gives back for Windows' VRAM budget and takes back once it recovers (CPU only).
  add_executable(vram_budget_test tests/platform/vram_budget_test.cpp)
  target_include_directories(vram_budget_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  add_test(NAME vram_budget_test COMMAND vram_budget_test)

  # The n-gram table read straight from the SSD. The selftest needs only the CPU and a temp file.
  add_executable(ple_reader_test tests/ngram/ple_reader_test.cpp)
  target_include_directories(ple_reader_test PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
  target_link_libraries(ple_reader_test PRIVATE lamina_kernels CUDA::cudart_static)
  add_test(NAME ple_reader_selftest COMMAND ple_reader_test --selftest)
  # The n-gram hash's rules, each against its rival reading (CPU only)
  add_executable(ngram_rows_test tests/ngram/ngram_rows_test.cpp)
  target_include_directories(ngram_rows_test PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
  target_link_libraries(ngram_rows_test PRIVATE lamina_kernels CUDA::cudart_static)
  add_test(NAME ngram_rows_test COMMAND ngram_rows_test)
endif()

# Speculation components that need no GPU.
add_library(lamina_spec STATIC src/spec/suffix_drafter.cpp)
target_include_directories(lamina_spec PUBLIC include)
add_executable(suffix_drafter_test tests/spec/suffix_drafter_test.cpp)
target_link_libraries(suffix_drafter_test PRIVATE lamina_spec)
add_test(NAME suffix_drafter_test COMMAND suffix_drafter_test)
# --gpu's cards, the units of the engine's sizes and times and its options' help (the engine's parser and the server's
# config and help)
add_library(lamina_cards STATIC src/program/gpu_cards.cpp src/program/options.cpp)
target_include_directories(lamina_cards PUBLIC include)
add_executable(gpu_cards_test tests/core/gpu_cards_test.cpp)
target_link_libraries(gpu_cards_test PRIVATE lamina_cards)
add_test(NAME gpu_cards_test COMMAND gpu_cards_test)
if(LAMINA_BUILD_TESTS)
  # the f32 -> bf16 rounding against ggml's, NaN included, over every f32 bit pattern (header-only, CPU)
  add_executable(bf16_bits_test tests/kernels/bf16_bits_test.cpp)
  target_include_directories(bf16_bits_test PRIVATE include)
  add_test(NAME bf16_bits_test COMMAND bf16_bits_test)
  # Flash-Next's read of a prompt: its batched part, its checkpoints, the first decode window (header-only, CPU)
  add_executable(prompt_plan_test tests/core/prompt_plan_test.cpp)
  target_include_directories(prompt_plan_test PRIVATE include)
  add_test(NAME prompt_plan_test COMMAND prompt_plan_test)
endif()

# ---- lamina_kernels_cpu ----
#
# A SEPARATE LIBRARY from `lamina_kernels`, and `/arch:AVX512` is set on the SOURCE rather than on the target
# so that the flag applies only to the TU that needs it.  Both parts matter:
#
#   * the CPU expert kernel uses `_mm256_dpbusd_epi32` (AVX512-VNNI) and `_mm256_multishift_epi64_epi8`
#     (AVX512-VBMI); without the flag MSVC reports undeclared intrinsics and never mentions AVX-512;
#   * a TU compiled WITH `/arch:AVX512` may use AVX-512 in ANY of its code, so the scalar fallback and the
#     test drivers must NOT be in it - otherwise the fallback is not a fallback, it is the same bet with
#     worse opt-out.
# The x86 kernels exist on x86-64 only (LAMINA_CPU_X86); the pool and the probes build everywhere.
add_library(lamina_kernels_cpu STATIC src/kernels/cpu/pool.cpp src/kernels/cpu/expert_layout.cpp
            src/kernels/cpu/hadamard.cpp src/kernels/cpu/q8_0_rows.cpp)
target_include_directories(lamina_kernels_cpu PUBLIC include)
if(LAMINA_CPU_X86)
  target_sources(lamina_kernels_cpu PRIVATE src/kernels/cpu/expert.cpp src/kernels/cpu/q2_avx2.cpp)
  # Only the kernel files get the AVX-512 / AVX2 flags; the pool and the probe run on any x86-64,
  # and the engine picks the kernels at run time (cpu_avx512_ok).
  if(MSVC)
    set_source_files_properties(src/kernels/cpu/expert.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX512")
    set_source_files_properties(src/kernels/cpu/q2_avx2.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
  else()
    # GCC/Clang spell it differently, and `-mavx512vnni` alone is not enough: VBMI is a separate feature bit.
    set_source_files_properties(src/kernels/cpu/expert.cpp
                                PROPERTIES COMPILE_OPTIONS "-mavx512f;-mavx512bw;-mavx512vl;-mavx512dq;-mavx512vnni;-mavx512vbmi;-mf16c;-mfma")
    set_source_files_properties(src/kernels/cpu/q2_avx2.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c")
  endif()
  # AVX-VNNI (Alder Lake, Zen 5 and later): the AVX-2 i-quant kernels' vpdpwssd / vpdpbusd copies (iq_avx2.cpp;
  # iq_avx2_rows.inl), taken at run time where cpu_avxvnni_ok(); the same integer sums.  GCC and Clang compile
  # only those functions with target("avxvnni"), MSVC takes the intrinsics under /arch:AVX2.  A compiler without them
  # (GCC < 11, Clang < 12) builds the files without the copies.  (Upstream's, b211ba17.)
  include(CheckCXXSourceCompiles)
  if(MSVC)
    set(CMAKE_REQUIRED_FLAGS "/arch:AVX2")
  else()
    set(CMAKE_REQUIRED_FLAGS "-mavx2 -mfma -mf16c")
  endif()
  check_cxx_source_compiles([=[
#include <immintrin.h>
#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avxvnni")))
#endif
static __m256i dots(__m256i a, __m256i b) { return _mm256_dpbusd_avx_epi32(_mm256_dpwssd_avx_epi32(a, a, b), a, b); }
int main() {
    volatile int x = 1;
    return _mm256_extract_epi32(dots(_mm256_set1_epi32(x), _mm256_set1_epi32(x)), 0) == 0;
}
]=] LAMINA_HAVE_AVXVNNI_INTRINSICS)
  unset(CMAKE_REQUIRED_FLAGS)
  if(LAMINA_HAVE_AVXVNNI_INTRINSICS)
    set(_lamina_avxvnni LAMINA_AVXVNNI=1)
  else()
    set(_lamina_avxvnni LAMINA_AVXVNNI=0)
  endif()
endif()
find_package(Threads REQUIRED)
target_link_libraries(lamina_kernels_cpu PUBLIC Threads::Threads)
# The expert pool against serial runs, on synthetic native experts (`--stress`: idle gaps that put the workers to
# sleep).
add_executable(pool_test tests/kernels/cpu/pool_test.cpp)
target_link_libraries(pool_test PRIVATE lamina_kernels_cpu)

# ---- ggml ----
#
# The CPU computes a native expert with ggml-cpu's own dot products (`ggml_get_type_traits_cpu`), so an IQ
# weight means exactly what it means in llama.cpp; the prompt path's MMQ, the image encoder's CPU path, the server's
# text layer and the other model paths build on the same tree.  ggml is built static: a local tree with
# -DLAMINA_GGML_DIR=..., otherwise third_party/ggml-src at the pinned commit (cmake/lamina_deps.cmake downloads it when
# it is not there).
set(LAMINA_GGML_DIR "" CACHE PATH
    "ggml tree to build: ggml-org/ggml's, or a llama.cpp checkout's (its ggml/) (empty: third_party/ggml-src at the pinned commit, downloaded when missing)")
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/lamina_deps.cmake)

# The libraries vendored as released (third_party/<name>/VERSION.txt): their warnings are not the build's.
# nlohmann/json and stb_image are headers alone; cpp-httplib is the server's, with llama-server's settings for its
# limits.  Lamina's outgoing HTTPS: WinHTTP on Windows (no OpenSSL DLLs beside it), OpenSSL 3 through cpp-httplib
# elsewhere.
add_library(nlohmann INTERFACE)
target_include_directories(nlohmann SYSTEM INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/third_party/nlohmann-json)
add_library(cpp-httplib STATIC EXCLUDE_FROM_ALL third_party/cpp-httplib/httplib.cpp)
target_include_directories(cpp-httplib SYSTEM PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/third_party/cpp-httplib)
target_compile_features(cpp-httplib PRIVATE cxx_std_17)
target_compile_options(cpp-httplib PRIVATE $<IF:$<CXX_COMPILER_ID:MSVC>,/w,-w>)
target_compile_definitions(cpp-httplib PRIVATE
  CPPHTTPLIB_FORM_URL_ENCODED_PAYLOAD_MAX_LENGTH=1048576   # a form's body up to 1 MiB
  CPPHTTPLIB_LISTEN_BACKLOG=512
  CPPHTTPLIB_REQUEST_URI_MAX_LENGTH=32768
  CPPHTTPLIB_TCP_NODELAY=1)
find_package(Threads REQUIRED)
target_link_libraries(cpp-httplib PRIVATE Threads::Threads)
if(WIN32 AND NOT MSVC)
  target_link_libraries(cpp-httplib PUBLIC ws2_32 crypt32)
endif()
if(NOT WIN32)
  find_package(OpenSSL 3.0)
  if(OpenSSL_FOUND)
    target_compile_definitions(cpp-httplib PUBLIC CPPHTTPLIB_OPENSSL_SUPPORT)
    target_link_libraries(cpp-httplib PUBLIC OpenSSL::SSL OpenSSL::Crypto)
  else()
    message(WARNING "OpenSSL 3 not found: the server's outgoing HTTPS (model downloads, remote MCP servers) is off")
  endif()
endif()

enable_language(C)
set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
set(GGML_STATIC ON CACHE BOOL "" FORCE)
set(GGML_CUDA OFF CACHE BOOL "" FORCE)
set(GGML_OPENMP OFF CACHE BOOL "" FORCE)
set(GGML_BACKEND_DL OFF CACHE BOOL "" FORCE)
# ggml's CPU matrix products through its llamafile kernels, as llama.cpp's own top level turns them on (ggml's
# CMake alone leaves them off): the image encoder's CPU path computes with them (src/vision/ggml_encoder.cpp)
set(GGML_LLAMAFILE ON CACHE BOOL "" FORCE)
set(GGML_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(GGML_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
# no compiler launcher of ggml's choosing for every target (it sets one when it finds ccache):
# CMAKE_<LANG>_COMPILER_LAUNCHER names one
set(GGML_CCACHE OFF CACHE BOOL "" FORCE)
if(LAMINA_PORTABLE)
  include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/lamina_ggml_portable.cmake)
  lamina_ggml_portable()
else()
  set(GGML_NATIVE ON CACHE BOOL "" FORCE)
endif()
if(NOT LAMINA_GGML_DIR)
  lamina_ggml(_lamina_ggml)
elseif(EXISTS "${LAMINA_GGML_DIR}/ggml/include/ggml.h")   # a llama.cpp checkout
  set(_lamina_ggml ${LAMINA_GGML_DIR}/ggml)
else()
  set(_lamina_ggml ${LAMINA_GGML_DIR})
endif()
# ggml's install rules are its libraries' and headers', none of Lamina's
set(CMAKE_SKIP_INSTALL_RULES ON)
set(CMAKE_PROJECT_ggml_INCLUDE_BEFORE ${CMAKE_CURRENT_SOURCE_DIR}/cmake/lamina_ggml_policies.cmake)
add_subdirectory(${_lamina_ggml} ${CMAKE_BINARY_DIR}/ggml EXCLUDE_FROM_ALL)
set(CMAKE_SKIP_INSTALL_RULES OFF)
if(MSVC)   # ggml-cpu's `#pragma GCC unroll`, which cl does not know (C4068)
  target_compile_options(ggml-cpu PRIVATE /wd4068)
endif()
# part of lamina_kernels_cpu (the pool calls these and they call its CPU probe: one library, so GNU ld's
# one-pass static linking has no cycle to resolve)
target_sources(lamina_kernels_cpu PRIVATE src/kernels/cpu/native_expert.cpp src/kernels/cpu/tq_cpu.cpp)
target_include_directories(lamina_kernels_cpu PRIVATE third_party/ggml third_party/ggml-tq)
if(LAMINA_CPU_X86)
  target_sources(lamina_kernels_cpu PRIVATE src/kernels/cpu/iq_avx512.cpp src/kernels/cpu/iq_avx2.cpp
                                           src/kernels/cpu/nvfp4_avx2.cpp src/kernels/cpu/mxfp4_avx2.cpp
                                           src/kernels/cpu/tq_avx2.cpp
                                           src/kernels/cpu/tq_avx512.cpp)
  if(MSVC)
    set_source_files_properties(src/kernels/cpu/iq_avx512.cpp src/kernels/cpu/tq_avx512.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX512")
    set_source_files_properties(src/kernels/cpu/iq_avx2.cpp src/kernels/cpu/tq_avx2.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
    set_source_files_properties(src/kernels/cpu/nvfp4_avx2.cpp src/kernels/cpu/mxfp4_avx2.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
  else()
    set_source_files_properties(src/kernels/cpu/iq_avx512.cpp src/kernels/cpu/tq_avx512.cpp PROPERTIES COMPILE_OPTIONS
                                "-mavx512f;-mavx512bw;-mavx512vl;-mavx512dq;-mavx512vnni;-mavx512vbmi;-mf16c;-mfma")
    set_source_files_properties(src/kernels/cpu/iq_avx2.cpp src/kernels/cpu/tq_avx2.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c")
    set_source_files_properties(src/kernels/cpu/nvfp4_avx2.cpp src/kernels/cpu/mxfp4_avx2.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c")
  endif()
  set_property(SOURCE src/kernels/cpu/iq_avx2.cpp APPEND PROPERTY COMPILE_DEFINITIONS ${_lamina_avxvnni})
endif()
target_link_libraries(lamina_kernels_cpu PUBLIC ggml-cpu ggml-base)
if(TARGET ple_reader_test)   # the PLE table's rows against ggml's to_float
  target_link_libraries(ple_reader_test PRIVATE ggml-base)
endif()
target_link_libraries(gguf_reader_test PRIVATE ggml-base)   # ggml's type table
target_compile_definitions(gguf_reader_test PRIVATE LAMINA_GGUF_TEST_GGML=1)
if(LAMINA_BUILD_TESTS)   # YaRN's correction dims against ggml's
  add_executable(rope_scaling_test tests/kernels/rope_scaling_test.cpp)
  target_include_directories(rope_scaling_test PRIVATE include)
  target_link_libraries(rope_scaling_test PRIVATE ggml-base)
  add_test(NAME rope_scaling_test COMMAND rope_scaling_test)
  add_executable(launch_spans_test tests/kernels/launch_spans_test.cpp)   # the wrappers' buffer checks
  target_include_directories(launch_spans_test PRIVATE include)
  add_test(NAME launch_spans_test COMMAND launch_spans_test)
endif()
if(LAMINA_CPU_X86)
  # the programs' CPU check at their start (src/platform/cpu_floor.cpp): this CPU meets the build's floor, and
  # LAMINA_FORCE_ISA, which caps the engine's own probes, leaves it alone
  add_executable(cpu_floor_test tests/core/cpu_floor_test.cpp)
  target_link_libraries(cpu_floor_test PRIVATE lamina_kernels_cpu)
  add_test(NAME cpu_floor_test COMMAND cpu_floor_test)
  # the AVX-2 expert kernels' variants (iq_avx2.cpp, with AVX-VNNI where the CPU has it; q2_avx2.cpp's rows) bit for
  # bit against each other at 1..8 tokens and against ggml-cpu's dot, on random blocks; --bench: ms per expert on one
  # thread, the weights streamed from DRAM
  add_executable(iq_avx2_parity tests/kernels/cpu/iq_avx2_parity.cpp)
  target_link_libraries(iq_avx2_parity PRIVATE lamina_kernels_cpu)
  add_test(NAME iq_avx2_parity COMMAND iq_avx2_parity)
  # the AVX-2 Q8_K activation quantizer against ggml's, byte for byte (--bench: its time)
  add_executable(q8k_quant_parity tests/kernels/cpu/q8k_quant_parity.cpp)
  target_link_libraries(q8k_quant_parity PRIVATE lamina_kernels_cpu)
  add_test(NAME q8k_quant_parity COMMAND q8k_quant_parity)
  # the weights' Q8_0 quantizer (kernels/cpu/q8_0_rows) against ggml_quantize_chunk, byte for byte
  add_executable(q8_0_rows_test tests/kernels/cpu/q8_0_rows_test.cpp)
  target_link_libraries(q8_0_rows_test PRIVATE lamina_kernels_cpu)
  add_test(NAME q8_0_rows_test COMMAND q8_0_rows_test)
  # f16_bits.hpp's conversions against the CPU's F16C over every fp16 and every f32 pattern, and dequant.hpp's
  add_executable(f16_bits_test tests/kernels/f16_bits_test.cpp)
  target_include_directories(f16_bits_test PRIVATE include)
  add_test(NAME f16_bits_test COMMAND f16_bits_test)
endif()
if(LAMINA_ENABLE_CUDA)
  # llama.cpp's MMQ kernels (ggml-cuda, MIT) for the prompt path's experts, from the same ggml tree: mmq.cuh's
  # instances for the expert types of ISTA-DASLab's and unsloth's files and the quantizer, with the few host
  # symbols of ggml-cuda.cu they use in src/prefill/ggml_cuda_host.cu
  set(_lamina_gg ${_lamina_ggml})
  set(_lamina_mmq ${_lamina_gg}/src/ggml-cuda)
  # An overlay of the pinned ggml-cuda headers, written at configure time (cmake/lamina_ggml_tq_overlay.cmake): Gyro-L's
  # trellis types added, the MMQ kernels a CUDA build never launches left out, every MMQ instance compiled from it; off
  # with a message on another ggml tree (trellis prompts then read in FP16, ggml's instances built from its own files)
  include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/lamina_ggml_tq_overlay.cmake)
  set(_lamina_tq_dir ${CMAKE_BINARY_DIR}/ggml-tq-overlay)
  lamina_ggml_tq_overlay(${_lamina_gg} ${_lamina_tq_dir})
  set(_lamina_quantize_cu ${_lamina_mmq}/quantize.cu)
  set(_lamina_mmq_inst ${_lamina_mmq}/template-instances)
  if(LAMINA_TQ_OVERLAY_OK)
    set(_lamina_quantize_cu ${_lamina_tq_dir}/quantize.cu)   # it includes mmq.cuh
    set(_lamina_mmq_inst ${_lamina_tq_dir}/template-instances)
  endif()
  add_library(lamina_mmq STATIC src/prefill/moe_mmq.cu src/prefill/ggml_cuda_host.cu ${_lamina_quantize_cu})
  foreach(_t q2_0 iq1_s iq2_xxs iq2_xs iq2_s iq3_xxs iq3_s iq4_nl iq4_xs q3_k q4_k q5_k q6_k q5_0 q5_1 q8_0)
    target_sources(lamina_mmq PRIVATE ${_lamina_mmq_inst}/mmq-instance-${_t}.cu)
  endforeach()
  # NVFP4 and MXFP4 (Inkling 2 Mini's experts): their instances hold the RTX 50's FP4 tensor-core instructions,
  # which assemble for the arch-specific 12Xa alone, so these two files are built for 12Xa where the build names 12X
  # (llama.cpp's ggml-cuda rewrite).  12Xa runs on that compute capability alone: a build that names 12.0 with its PTX
  # (for later GPUs: the portable preset) takes 121a-real too, the DGX Spark's GB10 (as llama.cpp's releases);
  # fp4_probe.cu, built the same way, tells the engine where the code does not load.
  add_library(lamina_mmq_fp4 OBJECT ${_lamina_mmq_inst}/mmq-instance-mxfp4.cu ${_lamina_mmq_inst}/mmq-instance-nvfp4.cu
                                    src/prefill/fp4_probe.cu)
  set(_lamina_fp4_archs "")
  set(_lamina_fp4_later FALSE)
  foreach(_a ${CMAKE_CUDA_ARCHITECTURES})
    if(_a MATCHES "^120(-virtual)?$")
      set(_lamina_fp4_later TRUE)
    endif()
    string(REGEX REPLACE "^(12[0-9])((-real|-virtual)?)$" "\\1a\\2" _a "${_a}")
    list(APPEND _lamina_fp4_archs ${_a})
  endforeach()
  if(_lamina_fp4_later AND NOT "121a-real" IN_LIST _lamina_fp4_archs AND NOT "121a" IN_LIST _lamina_fp4_archs)
    list(APPEND _lamina_fp4_archs 121a-real)
  endif()
  set_target_properties(lamina_mmq_fp4 PROPERTIES CUDA_ARCHITECTURES "${_lamina_fp4_archs}")
  target_sources(lamina_mmq PRIVATE $<TARGET_OBJECTS:lamina_mmq_fp4>)
  if(LAMINA_TQ_OVERLAY_OK)
    foreach(_t tqp5 tqp6 tqp7)
      target_sources(lamina_mmq PRIVATE ${_lamina_mmq_inst}/mmq-instance-${_t}.cu)
    endforeach()
    target_include_directories(lamina_mmq BEFORE PRIVATE ${_lamina_tq_dir} ${_lamina_tq_dir}/include)
    target_compile_definitions(lamina_mmq PRIVATE LAMINA_MMQ_TQP=1)
    target_include_directories(lamina_mmq_fp4 BEFORE PRIVATE ${_lamina_tq_dir} ${_lamina_tq_dir}/include)
  endif()
  # MMQ with a pointer per expert (src/prefill/moe_mmq_tab.cuh, upstream's copy of mmq.cuh's scheduler): the prompt
  # experts read in place.  The copy mirrors mmq.cuh from mul_mat_q_process_tile through mul_mat_q_case; another
  # ggml tree (another fingerprint of that text) leaves it out, and the experts are gathered as before.  The
  # gate/up and down types of ISTA-DASLab's IQ3_S and unsloth's files, one TU each.
  file(READ ${_lamina_mmq}/mmq.cuh _lamina_mmq_src)
  string(REPLACE "\r\n" "\n" _lamina_mmq_src "${_lamina_mmq_src}")
  string(FIND "${_lamina_mmq_src}" "static __device__ __forceinline__ void mul_mat_q_process_tile" _lamina_tab_a)
  string(FIND "${_lamina_mmq_src}" "#define DECL_MMQ_CASE" _lamina_tab_b)
  set(_lamina_tab_hash "")
  if(_lamina_tab_a GREATER -1 AND _lamina_tab_b GREATER _lamina_tab_a)
    math(EXPR _lamina_tab_len "${_lamina_tab_b} - ${_lamina_tab_a}")
    string(SUBSTRING "${_lamina_mmq_src}" ${_lamina_tab_a} ${_lamina_tab_len} _lamina_tab_region)
    string(SHA256 _lamina_tab_hash "${_lamina_tab_region}")
  endif()
  unset(_lamina_mmq_src)
  unset(_lamina_tab_region)
  if(_lamina_tab_hash STREQUAL "1d00d9d32b336a6dc4b965db2a9f28c9547c6c83b106b63966c01fd1d0c68cfc")   # ggml 4b326040
    set(_lamina_tab_cuh ${CMAKE_CURRENT_SOURCE_DIR}/src/prefill/moe_mmq_tab.cuh)
    set(_lamina_tab_types iq2_s iq3_xxs iq3_s iq4_xs q4_k q5_k q2_0 iq4_nl q5_0 q5_1 q8_0)
    if(LAMINA_TQ_OVERLAY_OK)
      list(APPEND _lamina_tab_types tqp5 tqp6 tqp7)
    endif()
    foreach(_t ${_lamina_tab_types})
      string(TOUPPER ${_t} _lamina_tab_T)
      configure_file(src/prefill/mmq_tab_instance.cu.in ${CMAKE_BINARY_DIR}/mmq_tab/mmq-tab-${_t}.cu @ONLY)
      target_sources(lamina_mmq PRIVATE ${CMAKE_BINARY_DIR}/mmq_tab/mmq-tab-${_t}.cu)
    endforeach()
    target_compile_definitions(lamina_mmq PRIVATE LAMINA_MMQ_TAB=1)
  else()
    message(STATUS "pointer-table MMQ left out: mmq.cuh's scheduler differs from the mirrored one (${_lamina_tab_hash})")
  endif()
  target_include_directories(lamina_mmq PRIVATE ${_lamina_gg}/include ${_lamina_gg}/src ${_lamina_mmq}
                             PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_compile_options(lamina_mmq PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda -use_fast_math>)
  target_include_directories(lamina_mmq_fp4 PRIVATE ${_lamina_gg}/include ${_lamina_gg}/src ${_lamina_mmq})
  target_compile_options(lamina_mmq_fp4 PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda -use_fast_math>)
  if(MSVC)
    target_compile_options(lamina_mmq PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/bigobj>)
    target_compile_options(lamina_mmq_fp4 PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/bigobj>)
  endif()
  # ggml-cuda's headers name a few of cuBLAS's types and functions (a handle its context could make); the engine
  # calls none of them and links no cuBLAS.  A CUDA toolkit installed without it (NVIDIA's redistributable
  # components: the build needs nvcc, the runtime and their headers) gets those declarations from
  # src/prefill/cublas_names; one that has cublas_v2.h uses its own.
  set(_lamina_cublas_h OFF)
  foreach(_d ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
    if(EXISTS "${_d}/cublas_v2.h")
      set(_lamina_cublas_h ON)
    endif()
  endforeach()
  if(NOT _lamina_cublas_h OR LAMINA_CUBLAS_NAMES)
    message(STATUS "Lamina: cuBLAS's names for ggml-cuda's headers from src/prefill/cublas_names")
    target_include_directories(lamina_mmq PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/prefill/cublas_names)
    target_include_directories(lamina_mmq_fp4 PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/prefill/cublas_names)
  endif()
  target_link_libraries(lamina_mmq PUBLIC ggml-base CUDA::cudart_static)
  target_link_libraries(lamina_mmq_fp4 PRIVATE ggml-base)
  target_link_libraries(lamina_prefill PUBLIC lamina_mmq)
  target_link_libraries(lamina_engine PUBLIC lamina_mmq)   # the verify window's projections at 7-8 tokens

  # ---- lamina_vision: the image encoder (include/lamina/vision), a part of lamina ----
  # A picture's rows from a model's projector file: on a GPU the engine's own kernels (cuda_encoder.cu: tensor-core
  # products, MMQ for a Q8_0 projector, a tensor-core attention kernel), on the CPU a ggml graph on ggml's CPU
  # backend (ggml_encoder.cpp); pictures decoded by stb_image (third_party/stb).  LAMINA_BUILD_VISION=OFF
  # leaves it out: such a server reads no pictures, and refuses a config that has a "vision" section.
  option(LAMINA_BUILD_VISION "build the image encoder into lamina" ON)
  if(LAMINA_BUILD_VISION)
    # libwebp's decoder (BSD-3-Clause; third_party/libwebp/VERSION.txt): WebP pictures, still and animated.  Its own
    # SIMD choice (cpu.h): SSE2 on x86-64 and NEON on arm64 always, SSE4.1 and AVX2 under MSVC by the CPU at run
    # time; its warnings are not the build's
    enable_language(C)
    file(GLOB _lamina_webp_c CONFIGURE_DEPENDS third_party/libwebp/src/*/*.c)
    add_library(lamina_webp STATIC ${_lamina_webp_c})
    target_include_directories(lamina_webp SYSTEM PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/third_party/libwebp)
    add_library(lamina_vision STATIC src/vision/image.cpp src/vision/projector.cpp src/vision/video.cpp src/vision/ggml_encoder.cpp
                                     src/vision/encoder.cpp src/vision/cuda_encoder.cu src/vision/webp.cpp)
    target_include_directories(lamina_vision PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
    # vendored headers: their warnings are not the build's (stb_image's code compiles in these files)
    target_include_directories(lamina_vision SYSTEM PRIVATE third_party/stb)
    target_link_libraries(lamina_vision PUBLIC lamina_mmq lamina_kernels lamina_kernels_cpu ggml CUDA::cudart_static
                                        PRIVATE lamina_webp)
    # the encoder as a program over picture files (READY, ENC <picture> <rows file>), for comparing its rows
    add_executable(vision_rows tools/vision/vision_rows.cpp)
    target_link_libraries(vision_rows PRIVATE lamina_vision)
  endif()
  # the prompt path's routed-expert products by format at the engine's shapes (a bench, not a test)
  add_executable(mmq_expert_bench tests/prefill/mmq_expert_bench.cpp)
  target_include_directories(mmq_expert_bench PRIVATE ${_lamina_gg}/include)
  target_link_libraries(mmq_expert_bench PRIVATE lamina_mmq lamina_kernels CUDA::cudart_static)
  # the prompt experts' q8_1 inputs in one kernel each, byte for byte the pairs they replace (--bench: both forms)
  add_executable(mmq_quant_parity tests/prefill/mmq_quant_parity.cu)
  target_include_directories(mmq_quant_parity PRIVATE ${_lamina_gg}/include)
  target_link_libraries(mmq_quant_parity PRIVATE lamina_prefill lamina_mmq CUDA::cudart_static)
  add_test(NAME mmq_quant_parity COMMAND mmq_quant_parity)
  # the prompt experts' gate/up product read in place (the pointer-table MMQ) byte for byte the gathered one
  add_executable(mmq_tab_parity tests/prefill/mmq_tab_parity.cu)
  target_include_directories(mmq_tab_parity PRIVATE ${_lamina_gg}/include)
  target_link_libraries(mmq_tab_parity PRIVATE lamina_mmq CUDA::cudart_static)
  add_test(NAME mmq_tab_parity COMMAND mmq_tab_parity)
  set_tests_properties(mmq_tab_parity PROPERTIES SKIP_RETURN_CODE 77)
  # an MMQ MoE launch's reads of its row map stay within mmq::ids_table_rows: each map ends at an address that is
  # not mapped (lamina_engine's VmmRange), where a read past it faults
  add_executable(mmq_ident_margin tests/prefill/mmq_ident_margin.cu)
  target_include_directories(mmq_ident_margin PRIVATE ${_lamina_gg}/include)
  target_link_libraries(mmq_ident_margin PRIVATE lamina_mmq lamina_engine CUDA::cudart_static)
  add_test(NAME mmq_ident_margin COMMAND mmq_ident_margin)
  set_tests_properties(mmq_ident_margin PROPERTIES SKIP_RETURN_CODE 77)
  add_executable(native_expert_parity tests/kernels/native_expert_parity.cpp)
  target_include_directories(native_expert_parity PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
  target_link_libraries(native_expert_parity PRIVATE lamina_engine lamina_kernels lamina_kernels_cpu lamina_artifact
                        CUDA::cudart_static)
  add_test(NAME native_expert_parity_k_quants COMMAND native_expert_parity --synthetic q4_K/q5_1 q5_K/q8_0)
  add_test(NAME native_expert_parity_q5_0 COMMAND native_expert_parity --synthetic iq4_xs/q5_0 iq3_xxs/q5_0 iq2_s/q5_0)
  add_test(NAME native_expert_parity_trellis COMMAND native_expert_parity --synthetic tqp5/tqp5 tqp6/tqp6 tqp7/tqp7)
  add_test(NAME native_expert_parity_fp_rows COMMAND native_expert_parity --synthetic nvfp4/nvfp4 mxfp4/mxfp4 bf16/bf16)
  # --expert-math exact's expf: the CPU pool's (lamina_kernels_cpu) against the GPU's, over every float
  add_executable(swiglu_expf_parity tests/kernels/swiglu_expf_parity.cu)
  target_link_libraries(swiglu_expf_parity PRIVATE lamina_kernels_cpu CUDA::cudart_static)
  add_test(NAME swiglu_expf_parity COMMAND swiglu_expf_parity)
  # The grouped native expert kernels against the ones they replaced, kept in the test: bitwise (synthetic experts).
  add_executable(expert_grouped_parity tests/kernels/expert_grouped_parity.cu)
  target_include_directories(expert_grouped_parity PRIVATE third_party/ggml third_party/ggml-tq src/kernels/cuda)
  target_link_libraries(expert_grouped_parity PRIVATE lamina_kernels lamina_kernels_cpu CUDA::cudart_static)
  add_test(NAME expert_grouped_parity COMMAND expert_grouped_parity)
  add_executable(nemo_prompt_parity tests/kernels/nemo_prompt_parity.cpp)
  target_include_directories(nemo_prompt_parity PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES} src/nemochonk)
  target_link_libraries(nemo_prompt_parity PRIVATE lamina_nemochonk lamina_kernels lamina_kernels_cpu CUDA::cudart_static)
  add_test(NAME nemo_prompt_parity COMMAND nemo_prompt_parity)
  add_executable(test_mxfp4_parity tests/kernels/test_mxfp4_parity.cu)
  target_link_libraries(test_mxfp4_parity PRIVATE lamina_kernels CUDA::cudart_static)
  add_test(NAME test_mxfp4_parity COMMAND test_mxfp4_parity)
  # NVFP4 matrices against halves on the FP16 tensor cores (a prompt chunk's experts), against the host's sums.
  add_executable(nvfp4_gemm_parity tests/kernels/nvfp4_gemm_parity.cu)
  target_link_libraries(nvfp4_gemm_parity PRIVATE lamina_kernels CUDA::cudart_static)
  add_test(NAME nvfp4_gemm_parity COMMAND nvfp4_gemm_parity)

  # Qwen3.6-35B-A3B (GGUF architecture qwen35moe): its own engine path, a library `lamina-engine` switches to for
  # such a model (the family switch at the top of its main) and lamina-q36 wraps on its own; the experts that do not
  # fit in VRAM run on the CPU pool.  lamina-q36ref: the reference path tools/qwen35/ checks against llama.cpp.
  add_library(lamina_qwen35 STATIC src/qwen35/q36_engine.cu src/qwen35/q36_engine.cpp
              src/qwen35/q36_serve.cpp src/qwen35/q36_load.cpp)
  target_include_directories(lamina_qwen35 PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include
                             PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
  target_link_libraries(lamina_qwen35 PRIVATE lamina_prefill lamina_kernels lamina_kernels_cpu lamina_serve_io
                        lamina_spec CUDA::cudart_static)
  add_executable(lamina-q36 src/qwen35/q36_main.cpp)
  target_link_libraries(lamina-q36 PRIVATE lamina_qwen35 CUDA::cudart_static)
  target_link_libraries(lamina_program PUBLIC lamina_qwen35)
  target_compile_definitions(lamina_program PRIVATE LAMINA_HAVE_QWEN35=1)
  add_executable(lamina-q36ref src/qwen35/q36ref.cu)
  target_include_directories(lamina-q36ref PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(lamina-q36ref PRIVATE lamina_kernels CUDA::cudart_static)

  # A safetensors file's header and tensors: the checkpoints' drafters (Hy4-flash's DFly2, Inkling 2's mtp.safetensors)
  add_library(lamina_safetensors STATIC src/core/safetensors.cpp)
  target_include_directories(lamina_safetensors PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(lamina_safetensors PRIVATE nlohmann)
  if(LAMINA_BUILD_TESTS)   # its header's checks (CPU only)
    add_executable(safetensors_test tests/core/safetensors_test.cpp)
    target_link_libraries(safetensors_test PRIVATE lamina_safetensors)
    add_test(NAME safetensors_test COMMAND safetensors_test)
  endif()

  # Hy4-flash (GGUF architecture hy_v4_flash): its own engine path, a library `lamina-engine` switches to for such a
  # model as it does for Qwen3.6, and lamina-hy4 wraps on its own.  Fast math as ggml-cuda (llama.cpp's PR, the
  # reference).
  add_library(lamina_hy4 STATIC src/hy4/hy4_engine.cu src/hy4/hy4_engine.cpp src/hy4/hy4_slots.cpp
              src/hy4/hy4_serve.cpp src/hy4/hy4_load.cpp src/hy4/hy4_dfly_file.cpp)
  target_include_directories(lamina_hy4 PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include
                             PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
  target_link_libraries(lamina_hy4 PRIVATE lamina_core lamina_kernels lamina_kernels_cpu lamina_serve_io lamina_spec
                        lamina_engine lamina_mmq lamina_safetensors nlohmann CUDA::cudart_static)
  target_compile_options(lamina_hy4 PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--use_fast_math>)
  add_executable(lamina-hy4 src/hy4/hy4_main.cpp)
  target_link_libraries(lamina-hy4 PRIVATE lamina_hy4 CUDA::cudart_static)
  target_link_libraries(lamina_program PUBLIC lamina_hy4)
  target_compile_definitions(lamina_program PRIVATE LAMINA_HAVE_HY4=1)

  # Mistral 5 / NemoChonk Nano (GGUF architecture nemochonk): 3-tier MoE (GPU0 + peer GPU1 + CPU AVX2) + MTP.
  add_library(lamina_nemochonk STATIC src/nemochonk/nemo_kernels.cu src/nemochonk/nemo_attn.cu
              src/nemochonk/nemo_load.cpp src/nemochonk/nemo_engine.cpp src/nemochonk/nemo_serve.cpp)
  target_include_directories(lamina_nemochonk PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include
                             PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
  target_link_libraries(lamina_nemochonk PRIVATE lamina_core lamina_kernels lamina_kernels_cpu lamina_serve_io lamina_spec
                        lamina_engine CUDA::cudart_static)
  target_compile_options(lamina_nemochonk PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--use_fast_math>)
  target_link_libraries(lamina_program PUBLIC lamina_nemochonk)
  target_compile_definitions(lamina_program PRIVATE LAMINA_HAVE_NEMOCHONK=1)

  # Inkling 2 (GGUF architectures inkling2 and inkling2_loop): its own engine path, a library `lamina-engine` switches
  # to for such a model, and lamina-inkling2 wraps on its own.  Fast math as ggml-cuda (llama.cpp, the reference).
  add_library(lamina_inkling2 STATIC src/inkling2/inkling2_engine.cu src/inkling2/inkling2_engine.cpp
              src/inkling2/inkling2_cards.cpp src/inkling2/inkling2_experts.cpp
              src/inkling2/inkling2_lots.cpp src/inkling2/inkling2_state.cpp
              src/inkling2/inkling2_serve.cpp src/inkling2/inkling2_marks.cpp src/inkling2/inkling2_load.cpp)
  target_include_directories(lamina_inkling2 PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include
                             PRIVATE ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
  target_link_libraries(lamina_inkling2 PRIVATE lamina_core lamina_engine lamina_kernels lamina_kernels_cpu
                        lamina_serve_io lamina_cards lamina_mmq lamina_spec lamina_safetensors CUDA::cudart_static)
  target_compile_options(lamina_inkling2 PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--use_fast_math>)
  add_executable(lamina-inkling2 src/inkling2/inkling2_main.cpp)
  target_link_libraries(lamina-inkling2 PRIVATE lamina_inkling2 CUDA::cudart_static)
  target_link_libraries(lamina_program PUBLIC lamina_inkling2)
  target_compile_definitions(lamina_program PRIVATE LAMINA_HAVE_INKLING2=1)
endif()

if(LAMINA_BUILD_TESTS)
  # the device dequantizers vs the artifact's CPU dequantizers on the real shards (not a ctest: needs
  # the 38 GB model; run it by hand)
  if(LAMINA_ENABLE_CUDA)
    add_executable(dequant_f16_test tests/kernels/dequant_f16_test.cpp)
    target_link_libraries(dequant_f16_test PRIVATE lamina_kernels lamina_artifact CUDA::cudart_static)
  endif()

  add_test(NAME pool_test COMMAND pool_test --selftest)
  add_test(NAME pool_stress COMMAND pool_test --stress)
  add_test(NAME pool_placement COMMAND pool_test --placement)
endif()

if(LAMINA_BUILD_TESTS)
  enable_testing()
endif()

# ---- lamina: the server --------------------------------------------------
# The HTTP server: the OpenAI, Anthropic and Responses APIs and the web app, with the engine on a thread of its own
# (lamina_program through in-process channels). lamina_text is its text layer (no GPU): the tokenizer, the chat
# template (Jinja, vendored from llama.cpp's common/jinja), the request conversions, the output parser and the
# response formats' checks; lamina-check runs it on JSON-lines cases.
if(TARGET cpp-httplib AND TARGET ggml-base)
  file(GLOB _lamina_jinja CONFIGURE_DEPENDS src/server/vendor/jinja/*.cpp)
  add_library(lamina_jinja STATIC ${_lamina_jinja} src/server/vendor/common/json.cpp
                                  src/server/vendor/common/unicode.cpp)
  target_include_directories(lamina_jinja SYSTEM PUBLIC src/server/vendor PRIVATE src/server/vendor/common)
  target_link_libraries(lamina_jinja PUBLIC nlohmann)
  if(MSVC)
    target_compile_options(lamina_jinja PRIVATE /w /utf-8 /bigobj)
  else()
    target_compile_options(lamina_jinja PRIVATE -w)
  endif()
  # the code point tables (src/server/unicode_tables.inc: tools/unicode_tables.py), the pre-tokenizers and the SHA-256
  # (the image cache's keys) are its own; so are the response formats' checks (structured.cpp) and the Python-compatible
  # layer they run on (Python's values, json, re, urllib.parse and jsonschema; their tables: tools/structured_tables.py)
  add_library(lamina_text STATIC src/server/json.cpp src/server/log.cpp src/server/tokenizer.cpp src/server/dialect.cpp
                                 src/server/frontend.cpp src/server/pretokenize.cpp src/server/unicode.cpp
                                 src/server/sha256.cpp src/server/structured.cpp src/server/py_value.cpp
                                 src/server/py_json.cpp src/server/py_re.cpp src/server/py_url.cpp
                                 src/server/jsonschema.cpp)
  target_include_directories(lamina_text PUBLIC src/server)
  target_link_libraries(lamina_text PUBLIC lamina_jinja nlohmann ggml-base)
  add_executable(lamina-check src/server/check.cpp)
  target_link_libraries(lamina-check PRIVATE lamina_text)
  # a tool call's parameter values against the tool's schema, whole and streamed (CPU only)
  add_executable(tool_args_test tests/server/tool_args_test.cpp)
  target_link_libraries(tool_args_test PRIVATE lamina_text)
  add_test(NAME tool_args_test COMMAND tool_args_test)
  add_executable(block_form_test tests/server/block_form_test.cpp)
  target_link_libraries(block_form_test PRIVATE lamina_text)
  add_test(NAME block_form_test COMMAND block_form_test)
  # Qwen's chat form under Qwen4's and Qwen3.5's templates: flavor, effort, replies, late system messages (CPU only)
  add_executable(qwen_form_test tests/server/qwen_form_test.cpp)
  target_link_libraries(qwen_form_test PRIVATE lamina_text)
  add_test(NAME qwen_form_test COMMAND qwen_form_test)
  # the output parser fed in pieces against the reply whole, both chat forms (CPU only)
  add_executable(output_parser_test tests/server/output_parser_test.cpp)
  target_link_libraries(output_parser_test PRIVATE lamina_text)
  add_test(NAME output_parser_test COMMAND output_parser_test)
  # the Python-compatible layer against Python's jsonschema over the JSON-Schema-Test-Suite (tests/server/
  # jsonschema_suite.jsonl: tools/jsonschema_suite.py) (CPU only)
  add_test(NAME jsonschema_suite COMMAND lamina-check expect
           ${CMAKE_CURRENT_SOURCE_DIR}/tests/server/jsonschema_suite.jsonl)
  # the pre-tokenizers and the code point tables against llama.cpp's src/unicode.cpp, this test's alone (CPU only;
  # downloaded with the tests: cmake/lamina_deps.cmake)
  if(LAMINA_BUILD_TESTS)
    lamina_llama_ref(_lamina_llama_ref)
  endif()
  if(_lamina_llama_ref)
    add_library(llama_unicode_ref STATIC ${_lamina_llama_ref}/src/unicode.cpp ${_lamina_llama_ref}/src/unicode-data.cpp)
    target_include_directories(llama_unicode_ref PUBLIC ${_lamina_llama_ref})
    if(MSVC)
      target_compile_options(llama_unicode_ref PRIVATE /w /utf-8)
    else()
      target_compile_options(llama_unicode_ref PRIVATE -w)
    endif()
    add_executable(pretokenize_parity tests/server/pretokenize_parity.cpp)
    target_link_libraries(pretokenize_parity PRIVATE lamina_text llama_unicode_ref)
    add_test(NAME pretokenize_parity COMMAND pretokenize_parity)
  endif()
  # the tokenizer on a synthetic vocabulary: inkling2's and qwen4's pieces that are tokens (CPU only)
  add_executable(tokenizer_test tests/server/tokenizer_test.cpp)
  target_link_libraries(tokenizer_test PRIVATE lamina_text lamina_artifact)
  add_test(NAME tokenizer_test COMMAND tokenizer_test)
  # the SHA-256 against FIPS 180-4's examples and every padding case, the base64 encoder against RFC 4648's (CPU only)
  add_executable(sha256_base64_test tests/server/sha256_base64_test.cpp)
  target_link_libraries(sha256_base64_test PRIVATE lamina_text)
  add_test(NAME sha256_base64_test COMMAND sha256_base64_test)
  if(TARGET lamina_program)
    # the web app and the presets (examples/*.json: -m) inside the binary
    lamina_embed(${CMAKE_CURRENT_BINARY_DIR}/web_assets.cpp ${CMAKE_CURRENT_SOURCE_DIR}/src/server/web * web_asset
                 "Embedding the web app")
    lamina_embed(${CMAKE_CURRENT_BINARY_DIR}/presets.cpp ${CMAKE_CURRENT_SOURCE_DIR}/examples *.json preset_file
                 "Embedding the presets")
    # bench's agent session: the clone's README and docs as the Python benchmark read them, frozen
    lamina_embed(${CMAKE_CURRENT_BINARY_DIR}/bench_files.cpp ${CMAKE_CURRENT_SOURCE_DIR}/data bench-agent-files.json
                 bench_file "Embedding the benchmark's texts")
    add_library(lamina_server_core STATIC src/server/api.cpp src/server/bench.cpp src/server/config.cpp
                src/server/engine.cpp src/server/engine_batch.cpp src/server/family.cpp src/server/http_anthropic.cpp src/server/http_client.cpp src/server/http_exchange.cpp
                src/server/http_openai.cpp src/server/http_responses.cpp src/server/http_server.cpp
                src/server/images.cpp src/server/keepawake.cpp src/server/mcp.cpp src/server/media_cache.cpp src/server/model_config.cpp
                src/server/net.cpp src/server/params.cpp src/server/process.cpp src/server/prometheus.cpp src/server/remote_model.cpp
                src/server/responses.cpp src/server/runconfig.cpp src/server/service.cpp src/server/service_run.cpp
                src/server/telemetry.cpp src/server/video.cpp src/server/vision.cpp ${CMAKE_CURRENT_BINARY_DIR}/web_assets.cpp
                ${CMAKE_CURRENT_BINARY_DIR}/presets.cpp ${CMAKE_CURRENT_BINARY_DIR}/bench_files.cpp)
    target_include_directories(lamina_server_core PUBLIC src/server)
    # stb_image (a vendored header: its warnings are not the build's, LAMINA_WERROR)
    target_include_directories(lamina_server_core SYSTEM PUBLIC third_party/stb)
    target_link_libraries(lamina_server_core PUBLIC lamina_text cpp-httplib lamina_program)
    if(TARGET lamina_vision)   # the image encoder, in the server's process (src/server/vision.cpp)
      target_link_libraries(lamina_server_core PUBLIC lamina_vision)
      target_compile_definitions(lamina_server_core PRIVATE LAMINA_VISION=1)
    endif()
    if(WIN32)
      target_link_libraries(lamina_server_core PUBLIC winhttp ws2_32 ole32 windowscodecs shell32)
    else()
      find_package(Threads REQUIRED)
      target_link_libraries(lamina_server_core PUBLIC Threads::Threads ${CMAKE_DL_LIBS})
    endif()
    add_executable(lamina src/server/main.cpp src/platform/cpu_floor.cpp)
    target_link_libraries(lamina PRIVATE lamina_server_core)
    # -m's config pieces: the presets, the main GPU, the command line's engine options, projectors (CPU only)
    add_executable(model_config_test tests/server/model_config_test.cpp)
    target_link_libraries(model_config_test PRIVATE lamina_server_core)
    add_test(NAME model_config_test COMMAND model_config_test)
    # the settings table: the command line's options into the config's keys, over the file's (CPU only)
    add_executable(params_test tests/server/params_test.cpp)
    target_link_libraries(params_test PRIVATE lamina_server_core)
    add_test(NAME params_test COMMAND params_test)
    # the admission gates: a line's order, its waits, cancels and deadlines, the short-first tier (CPU only)
    add_executable(fifo_gate_test tests/server/fifo_gate_test.cpp)
    target_link_libraries(fifo_gate_test PRIVATE lamina_server_core)
    add_test(NAME fifo_gate_test COMMAND fifo_gate_test)
    # the batch path's wait for the control lines while the engine starts again: kept, beating, asleep (CPU only)
    add_executable(queue_restart_test tests/server/queue_restart_test.cpp)
    target_link_libraries(queue_restart_test PRIVATE lamina_server_core)
    add_test(NAME queue_restart_test COMMAND queue_restart_test)
    # the batch path's line for a free slot against a scripted engine: the front claims, the rest sleep (CPU only)
    add_executable(queue_slot_test tests/server/queue_slot_test.cpp)
    target_link_libraries(queue_slot_test PRIVATE lamina_server_core)
    add_test(NAME queue_slot_test COMMAND queue_slot_test)
    # lamina bench against a scripted server of its own: the suite, the report, the redaction, the comparison (CPU only)
    add_executable(bench_test tests/server/bench_test.cpp)
    target_link_libraries(bench_test PRIVATE lamina_server_core)
    add_test(NAME bench_test COMMAND bench_test)
    add_executable(remote_model_test tests/server/remote_model_test.cpp)
    target_link_libraries(remote_model_test PRIVATE lamina_server_core)
    add_test(NAME remote_model_test COMMAND remote_model_test)
    # a picture's or video's file as a request names it: paths, file:// URLs, network shares, device paths (CPU only)
    add_executable(media_path_test tests/server/media_path_test.cpp)
    target_link_libraries(media_path_test PRIVATE lamina_server_core)
    add_test(NAME media_path_test COMMAND media_path_test)
    # the cache folder of pictures and videos by their hash: kept, found, pruned to its size, others' files left alone
    add_executable(media_cache_test tests/server/media_cache_test.cpp)
    target_link_libraries(media_cache_test PRIVATE lamina_server_core)
    add_test(NAME media_cache_test COMMAND media_cache_test)
    # an MCP tool result as the model's content parts: text, pictures and videos, a link's media fragment, the cap
    # (CPU only)
    add_executable(mcp_result_test tests/server/mcp_result_test.cpp)
    target_link_libraries(mcp_result_test PRIVATE lamina_server_core)
    add_test(NAME mcp_result_test COMMAND mcp_result_test)
    # ffmpeg's and ffprobe's -version reports: 5.1 or newer, a release by its number, a git build by its libavutil
    add_executable(ffmpeg_version_test tests/server/ffmpeg_version_test.cpp)
    target_link_libraries(ffmpeg_version_test PRIVATE lamina_server_core)
    add_test(NAME ffmpeg_version_test COMMAND ffmpeg_version_test)
    # pictures and videos as the processors read them: transparent parts on white, ffmpeg's formats with alpha (CPU
    # only; the encoder's decoder, so with the image encoder alone)
    if(TARGET lamina_vision)
      add_executable(media_formats_test tests/server/media_formats_test.cpp)
      target_link_libraries(media_formats_test PRIVATE lamina_server_core)
      add_test(NAME media_formats_test COMMAND media_formats_test)
    endif()
    # HTTP dates and a stored reply's freshness: a picture's or video's URL asked for again only once stale (CPU only)
    add_executable(http_fresh_test tests/server/http_fresh_test.cpp)
    target_link_libraries(http_fresh_test PRIVATE lamina_server_core)
    add_test(NAME http_fresh_test COMMAND http_fresh_test)
    # the engine adapter against a scripted engine on its thread: the line protocol's two halves (CPU only)
    add_executable(engine_peer_test tests/server/engine_peer_test.cpp)
    target_link_libraries(engine_peer_test PRIVATE lamina_server_core)
    add_test(NAME engine_peer_test COMMAND engine_peer_test)
    # GET /metrics' Prometheus text from the server's record: the batch slots by state (CPU only)
    add_executable(prometheus_test tests/server/prometheus_test.cpp)
    target_link_libraries(prometheus_test PRIVATE lamina_server_core)
    add_test(NAME prometheus_test COMMAND prometheus_test)
    # the releases' programs: the server, with the engine in its process (the engine alone, `lamina-engine`, is for
    # tests and measurements and stays in the build folder)
    install(TARGETS lamina RUNTIME DESTINATION . COMPONENT lamina)
    if(WIN32)
      install(PROGRAMS download-draft-layer.bat DESTINATION . COMPONENT lamina)
    else()
      install(PROGRAMS download-draft-layer.sh DESTINATION . COMPONENT lamina)
    endif()
    install(FILES LICENSE DESTINATION . COMPONENT lamina)
    install(FILES ${_lamina_ggml}/LICENSE DESTINATION . RENAME LICENSE-ggml COMPONENT lamina)
    install(FILES src/server/vendor/LICENSE-llama.cpp DESTINATION . COMPONENT lamina)   # its Jinja
    install(FILES third_party/cpp-httplib/LICENSE DESTINATION . RENAME LICENSE-cpp-httplib
            COMPONENT lamina)
    install(FILES third_party/nlohmann-json/LICENSE.MIT DESTINATION . RENAME LICENSE-jsonhpp COMPONENT lamina)
    if(TARGET lamina_webp)
      install(FILES third_party/libwebp/COPYING DESTINATION . RENAME LICENSE-libwebp COMPONENT lamina)
      install(FILES third_party/libwebp/PATENTS DESTINATION . RENAME PATENTS-libwebp COMPONENT lamina)
    endif()
    install(FILES src/server/web/fonts/OFL.txt DESTINATION . RENAME LICENSE-Outfit COMPONENT lamina)

    # NVIDIA's license, for the CUDA runtime linked into the server
    get_filename_component(_lamina_cuda_root "${CUDAToolkit_BIN_DIR}" DIRECTORY)
    foreach(_f LICENSE EULA.txt)   # NVIDIA's redistributable archives hold LICENSE, its installer EULA.txt
      if(EXISTS "${_lamina_cuda_root}/${_f}")
        install(FILES "${_lamina_cuda_root}/${_f}" DESTINATION . RENAME LICENSE-cuda COMPONENT lamina)
        break()
      endif()
    endforeach()
  endif()
endif()

# The tests that need no GPU (nor a CUDA driver): `ctest -L cpu`, what CI runs (.github/workflows/build.yml)
if(LAMINA_BUILD_TESTS)
  foreach(_t suffix_drafter_test gpu_cards_test bf16_bits_test prompt_plan_test tool_args_test block_form_test
 qwen_form_test output_parser_test jsonschema_suite pool_test pool_stress pool_placement iq_avx2_parity q8k_quant_parity draft_pass_test
             adaptive_policy_test adaptive_guard_test transfer_policy_test split_stages_test gemm_plan_test expert_profile_save_test prompt_cache_spread_test prompt_cache_poison_test prompt_cache_ahead_test conversation_cache_test disk_tier_test
             layout_test gguf_loader_test gpu_select_test boot_cache_test native_dense_test
             control_vector_test hy4_file_check_test inkling2_file_check_test mtp_tensors_test inkling2_marks_test model_family_test gguf_reader_test pack_embed_test pack_hadamard_test
             arena_read_test tokens_file_test serve_input_test vision_records_test deterministic_adapt_help platform_memory_test
             platform_spill_test platform_workers_test safetensors_test pretokenize_parity tokenizer_test
             sha256_base64_test
             ple_reader_selftest model_config_test params_test fifo_gate_test queue_restart_test queue_slot_test bench_test remote_model_test media_path_test media_cache_test mcp_result_test ffmpeg_version_test media_formats_test http_fresh_test
             engine_peer_test prometheus_test
             cpu_floor_test q8_0_rows_test f16_bits_test peer_pick_test prefill_budget_test rope_scaling_test
             launch_spans_test ngram_rows_test vram_budget_test)
    if(TEST ${_t})
      set_tests_properties(${_t} PROPERTIES LABELS cpu)
    endif()
  endforeach()
endif()

# Without LAMINA_BUILD_TESTS the default target builds the two programs (lamina-engine, lamina): the tests,
# parity checks, benches and tools build by name (cmake --build <build> --target <name>)
get_property(_lamina_targets DIRECTORY PROPERTY BUILDSYSTEM_TARGETS)
foreach(_t IN LISTS _lamina_targets)
  get_target_property(_type ${_t} TYPE)
  if(NOT _type STREQUAL "EXECUTABLE" OR _t MATCHES "^lamina(-engine)?$")
    continue()
  elseif(NOT LAMINA_BUILD_TESTS)
    set_target_properties(${_t} PROPERTIES EXCLUDE_FROM_ALL ON)
  endif()
endforeach()

# The warnings (lamina_warnings) on every target here but the vendored code's, built as released: cpp-httplib,
# llama.cpp's Jinja and unicode tables, libwebp, ggml-cuda's MMQ (with the engine's files that include its headers)
foreach(_t IN LISTS _lamina_targets)
  get_target_property(_type ${_t} TYPE)
  if(_type MATCHES "^(EXECUTABLE|STATIC_LIBRARY|SHARED_LIBRARY|MODULE_LIBRARY|OBJECT_LIBRARY)$" AND
     NOT _t MATCHES "^(cpp-httplib|lamina_jinja|llama_unicode_ref|lamina_webp|lamina_mmq|lamina_mmq_fp4)$")
    target_link_libraries(${_t} PRIVATE lamina_warnings)
  endif()
endforeach()

# Windows: every program here runs with UTF-8 as its code page (cmake/utf8.manifest)
if(MSVC)
  foreach(_t IN LISTS _lamina_targets)
    get_target_property(_type ${_t} TYPE)
    if(_type STREQUAL "EXECUTABLE")
      target_sources(${_t} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/cmake/utf8.manifest)
    endif()
  endforeach()
endif()
