cmake_minimum_required(VERSION 3.20)
project(dsv41_engine VERSION 0.1.0 LANGUAGES CXX)

# AVX2 for host code only.
#
# Must NOT reach nvcc: it treats /arch:AVX2 as an input file and fails with
#   nvcc fatal: A single input file is required for a non-link phase
# so the flag goes through the CXX-only variable instead of
# add_compile_options (which also covers CUDA).
# ★ 必须用 ${CMAKE_CXX_FLAGS} 追加，不能直接赋值 —— 直接赋值会把
#   CMake 默认的 /EHsc /W3 /MD 冲掉，实测编译出现 C4530
#   （使用了 C++ 异常处理程序，但未启用展开语义）。
if(MSVC)
  set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} /arch:AVX2")
else()
  set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -mavx2 -mfma")
endif()


# 构建开关必须在使用前定义（dsv41_core 依赖它决定是否启用 GPU 分支）
option(DSV41_WITH_CUDA "构建 CUDA 后端" ON)

# ---------------------------------------------------------------------------
# 纯 CPU 构建（DSV41_WITH_CUDA=OFF）：目前**编不过**。
#
# 与其让人在几十条 C1083 / C3861 里自己猜，这里在配置阶段就把话说清楚。
#
# 已经解决的部分：
#   include/cuda/cuda_compat.hpp 让 include/cuda/*.cuh 在没有 CUDA 头时也能被
#   宿主 .cpp 包含（CUDA ON 时原样转发 <cuda_runtime.h>，零行为变化）。
#
# 还没解决的部分：下面这些文件**直接调用 CUDA API** 而没有包 #ifdef。
#   引擎（4 个）：
#     src/expert_stream.cpp     cudaMalloc/cudaMemcpy/cudaEvent*/cudaStream* 约 189 处
#     src/gpu_weights.cpp       cudaGetDeviceProperties/cudaMalloc 等约 128 处
#     src/expert_resident.cpp   cudaEvent*/cudaMemcpy 等约 53 处
#     src/transformer.cpp       cudaMemGetInfo/cudaMalloc 等约 23 处
#   工具（10 个）：
#     tools/test_expert_resident.cpp  tools/test_heat_fill.cpp  tools/test_iq2_gpu.cpp
#     tools/diag_es_breakdown.cpp     tools/diag_expert_parts.cpp
#     tools/diag_expert_speed.cpp     tools/diag_gemv_bench.cpp
#     tools/diag_iq1s_gpu.cpp         tools/diag_matvec_overhead.cpp
#     tools/diag_q5k_check.cpp
#
# 要真支持纯 CPU 构建，得做其中之一：
#   (a) 把这些调用点逐个包进 #ifdef DSV41_WITH_CUDA（约 396 处调用点，是个真活）；或
#   (b) 在存储/流抽象层后面提供**真实的** CPU 实现。
# 注意：把 cudaMalloc 之类桩成 no-op 返回成功是假实现 —— 编译能过、行为是错的，
# 不要走那条路。
# ---------------------------------------------------------------------------
if(NOT DSV41_WITH_CUDA)
  message(WARNING
    "PIE: DSV41_WITH_CUDA=OFF —— 纯 CPU 构建目前不受支持，编译阶段会失败（配置可以过）。\n"
    "     头文件层已解决（include/cuda/cuda_compat.hpp），剩下的是源码层：14 个文件直接调用 CUDA API 且未包 #ifdef。\n"
    "       引擎 4 个: src/expert_stream.cpp (~189 处)  src/gpu_weights.cpp (~128)\n"
    "                  src/expert_resident.cpp (~53)   src/transformer.cpp (~23)\n"
    "       工具 10 个: tools/test_expert_resident.cpp  tools/test_heat_fill.cpp\n"
    "                   tools/test_iq2_gpu.cpp         tools/diag_es_breakdown.cpp\n"
    "                   tools/diag_expert_parts.cpp    tools/diag_expert_speed.cpp\n"
    "                   tools/diag_gemv_bench.cpp     tools/diag_iq1s_gpu.cpp\n"
    "                   tools/diag_matvec_overhead.cpp tools/diag_q5k_check.cpp\n"
    "     要真支持：把这些调用点包进 #ifdef（约 396 处），或在存储/流抽象层提供真实 CPU 实现。\n"
    "     不要用 no-op 桩函数糊过去 —— 编译能过但行为是错的。\n"
    "     先按默认 DSV41_WITH_CUDA=ON 构建；详见 docs/RELEASE.md「已知限制」第 1 条。")
endif()

# ---------------------------------------------------------------------------
# CUDA 架构
#
# 优先级：
#   1. -DDSV41_CUDA_ARCH="61;75"   显式指定（分号分隔，可同时支持多代卡）
#   2. nvidia-smi 探测本机所有 GPU 的 compute_cap，去重后用
#   3. 都失败 -> "61;75"（Pascal + Turing，覆盖面最广）
#
# 支持的架构范围：sm_60 ~ sm_90。
#   代码里**没有** sm_80+ 才有的特性（无 cp.async / __nv_bfloat16 / cluster），
#   也**没有** Tensor Core（无 wmma / mma_sync），**没有** __dp4a，
#   所以 sm_60（P100）、sm_61（GTX 10xx）都能编译运行。
#   注意：消费级 Pascal 的 FP16 只有 1/64 速率，但引擎的 kernel 不做 FP16 算术
#   （只有一处 __half2float 转换），所以不受影响。
# ---------------------------------------------------------------------------
set(DSV41_CUDA_ARCH "" CACHE STRING
    "CUDA 架构列表（分号分隔的 sm_XX 的 XX 部分，如 \"61;75\"）；留空则自动探测")

if(DSV41_WITH_CUDA AND DSV41_CUDA_ARCH STREQUAL "")
  # 尝试用 nvidia-smi 探测（找不到就静默跳过，不报错）
  execute_process(
    COMMAND nvidia-smi --query-gpu=compute_cap --format=csv,noheader
    OUTPUT_VARIABLE _pie_caps
    ERROR_QUIET
    RESULT_VARIABLE _pie_smi_rc
    TIMEOUT 5)

  if(_pie_smi_rc EQUAL 0 AND _pie_caps)
    string(REGEX MATCHALL "[0-9]+\.[0-9]+" _pie_cap_list "${_pie_caps}")
    set(_pie_archs "")
    foreach(_cap IN LISTS _pie_cap_list)
      string(REPLACE "." "" _arch "${_cap}")
      list(APPEND _pie_archs "${_arch}")
    endforeach()
    if(_pie_archs)
      list(REMOVE_DUPLICATES _pie_archs)
      list(SORT _pie_archs)
      set(DSV41_CUDA_ARCH "${_pie_archs}")
      message(STATUS "PIE: 探测到 GPU compute_cap -> CUDA 架构 ${DSV41_CUDA_ARCH}")
    endif()
  endif()

  if(DSV41_CUDA_ARCH STREQUAL "")
    set(DSV41_CUDA_ARCH "61;75")
    message(STATUS "PIE: 未探测到 GPU，CUDA 架构回退为 ${DSV41_CUDA_ARCH}（Pascal + Turing）")
  endif()
endif()

# ---------------------------------------------------------------------------
# 检查请求的架构是否被当前 nvcc 支持
#
# CUDA 13.0 起移除了 Maxwell / Pascal / Volta：nvcc 只认 75 及以上。
# 引擎代码本身兼容 Pascal（无 sm_80 特性、无 Tensor Core、无 __dp4a），
# 所以「支持 Pascal」= 用 CUDA 12.8 或更早的工具链构建。
# ---------------------------------------------------------------------------
if(DSV41_WITH_CUDA)
  execute_process(
    COMMAND nvcc --list-gpu-arch
    OUTPUT_VARIABLE _pie_list
    ERROR_QUIET
    RESULT_VARIABLE _pie_list_rc)

  if(_pie_list_rc EQUAL 0 AND _pie_list)
    set(_pie_supported "")
    string(REGEX MATCHALL "compute_[0-9]+" _pie_items "${_pie_list}")
    foreach(_it IN LISTS _pie_items)
      string(REPLACE "compute_" "" _num "${_it}")
      list(APPEND _pie_supported "${_num}")
    endforeach()

    set(_pie_keep "")
    set(_pie_dropped "")
    set(_pie_invalid "")
    # 先筛掉明显非法的值（不是纯数字）——否则把 75 打成 abc 时，会看到
    # "所有请求的架构都不被支持，请安装 CUDA 12.8"，误导性极强。
    foreach(_a IN LISTS DSV41_CUDA_ARCH)
      if(NOT _a MATCHES "^[0-9]+$")
        list(APPEND _pie_invalid "${_a}")
      endif()
    endforeach()
    if(_pie_invalid)
      message(FATAL_ERROR
        "PIE: DSV41_CUDA_ARCH 里有非法值 [${_pie_invalid}]。"
        "      期望形如 75 或 61;75 的两位数字（sm_XX 的 XX 部分，分号分隔）。")
    endif()
    foreach(_a IN LISTS DSV41_CUDA_ARCH)
      if(_a IN_LIST _pie_supported)
        list(APPEND _pie_keep "${_a}")
      else()
        list(APPEND _pie_dropped "${_a}")
      endif()
    endforeach()

    if(_pie_dropped)
      string(REPLACE ";" " " _pie_dropped_str "${_pie_dropped}")
      string(REPLACE ";" " " _pie_sup_str "${_pie_supported}")
      message(WARNING
        "PIE: 当前 CUDA 不支持架构 [${_pie_dropped_str}]，已从列表移除。\n"
        "      本机 nvcc 支持：[${_pie_sup_str}]\n"
        "      若目标是 Pascal（GTX 10xx / P100，sm_60/61/62）或 Maxwell/Volta，\n"
        "      CUDA 13.x 已移除这些架构 —— 请改用 CUDA 12.8 或更早的工具链构建：\n"
        "        cmake -B build -DDSV41_CUDA_ARCH=61 -DCMAKE_CUDA_COMPILER=<CUDA12.8>/bin/nvcc")
    endif()

    if(NOT _pie_keep)
      message(FATAL_ERROR
        "PIE: 所有请求的架构都不被当前 CUDA 支持（请求 [${DSV41_CUDA_ARCH}]）。\n"
        "      请安装 CUDA 12.8 或更早版本，或用 -DDSV41_CUDA_ARCH 指定受支持的架构。")
    endif()
    set(DSV41_CUDA_ARCH "${_pie_keep}")
  endif()
endif()

if(DSV41_WITH_CUDA)
  message(STATUS "PIE: CUDA_ARCHITECTURES = ${DSV41_CUDA_ARCH}")
else()
  message(STATUS "PIE: DSV41_WITH_CUDA=OFF -> 纯 CPU 构建，不编译 CUDA 后端")
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# 编译选项必须按语言分别处理。
#
# 坑 1：add_compile_options 会把参数塞给所有语言，包括 CUDA。
#   nvcc 不认识 /W4 /utf-8，会把它们当成输入文件，报
#     nvcc fatal : A single input file is required for a non-link phase
#
# 坑 2：给 CUDA 传 /utf-8 必须写成 -Xcompiler=/utf-8。
#   裸 /utf-8 同样会被 nvcc 当成绝对路径输入文件。
#   而 CUDA 源码里有中文注释，在 chcp 936 环境下不传 /utf-8 会出问题，
#   所以不能只给 CXX 加、把 CUDA 漏掉。
if(MSVC)
  add_compile_options($<$<COMPILE_LANGUAGE:CXX>:/W4>)
  add_compile_options($<$<COMPILE_LANGUAGE:CXX>:/utf-8>)
  # CUDA：只转交 /utf-8，不加 /W4（nvcc 的警告集不同，/W4 会淹没真正的问题）
  add_compile_options($<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8>)
else()
  add_compile_options($<$<COMPILE_LANGUAGE:CXX>:-Wall>)
  add_compile_options($<$<COMPILE_LANGUAGE:CXX>:-Wextra>)
  add_compile_options($<$<COMPILE_LANGUAGE:CXX>:-Wpedantic>)
endif()

# ---------------------------------------------------------------------------
# 纯 CPU 核心：配置、放置、预取。
# 这一部分不依赖 CUDA，可在任何机器上编译运行。
# ---------------------------------------------------------------------------
add_library(dsv41_core STATIC
  src/attention_forward.cpp
  src/block_forward.cpp
  src/csa2.cpp
  src/csa2_compress.cpp
  src/dequant.cpp
  src/engram.cpp
  src/engram_forward.cpp
  src/engram_hash.cpp
  src/engram_meta.cpp
  src/expert_layout.cpp
  src/expert_stream.cpp
  src/expert_cache.cpp
  src/cpu_stream_iq1s.cpp
  src/cpu_stream_iq2.cpp
    src/cpu_stream.cpp
    src/expert_planner.cpp
    src/expert_heat.cpp
  src/expert_resident.cpp
  src/expert_resident_refresh.cpp
  src/expert_slice.cpp
  src/gguf_loader.cpp
  src/layer_pipeline.cpp
  src/fp8.cpp
  src/gpu_weights.cpp
  src/gsq_rco.cpp
  src/kv_cache.cpp
  src/linear.cpp
  src/mhc.cpp
  src/moe.cpp
  src/moe_forward.cpp
  src/ops.cpp
  src/placement.cpp
  src/prefill.cpp
  src/sampling.cpp
  src/sharded_moe.cpp
  src/spec_decode.cpp
  src/spec_generate.cpp
  src/spec_prefetch.cpp
  src/tier_model.cpp
  src/tier_scheduler.cpp
  src/transformer.cpp
  src/tokenizer.cpp
  src/safetensors.cpp
  src/dspark_meta.cpp
)
target_include_directories(dsv41_core PUBLIC include)
# gpu_weights.cpp 用 DSV41_WITH_CUDA 宏选择编译分支；
# 开启时还要链接 dsv41_cuda 提供 gemv_* 符号。
#
# 依赖方向：core -> cuda（单向）。dsv41_cuda 只依赖 CUDA 运行时与公共头文件，
# 不链接 dsv41_core，因此不构成循环。目标 dsv41_cuda 在下方定义，
# CMake 允许前向引用目标名，只要最终存在。
if(DSV41_WITH_CUDA)
  target_compile_definitions(dsv41_core PUBLIC DSV41_WITH_CUDA=1)
  target_link_libraries(dsv41_core PUBLIC dsv41_cuda)
endif()

# ---------------------------------------------------------------------------
# tools/ 下的 target 用这个宏创建
#
# 开发仓库有全部诊断工具；公开仓库按需剔除了一部分（例如硬件探测类）。
# 源文件不存在时跳过该 target，而不是让 configure 直接失败 —— 这样同一个
# CMakeLists 在两个仓库都能用，不需要各维护一份（踩过：靠两份不同文件，
# 每次同步都会被覆盖回去）。
# ---------------------------------------------------------------------------
function(pie_add_tool name)
  set(_missing "")
  foreach(_s IN LISTS ARGN)
    if(NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${_s}")
      list(APPEND _missing "${_s}")
    endif()
  endforeach()
  if(_missing)
    message(STATUS "PIE: 跳过 target ${name}（源文件不存在: ${_missing}）")
    return()
  endif()
  add_executable(${name} ${ARGN})
endfunction()

pie_add_tool(dsv41_verify tools/verify.cpp)
if(TARGET dsv41_verify)
target_link_libraries(dsv41_verify PRIVATE dsv41_core)
endif()

pie_add_tool(dsv41_test tools/test_core.cpp)
if(TARGET dsv41_test)
target_link_libraries(dsv41_test PRIVATE dsv41_core)
endif()

# 真实文件测试：需要外部给出分片路径，不参与 ctest 自动运行
pie_add_tool(dsv41_load_test tools/test_loader.cpp)
if(TARGET dsv41_load_test)
target_link_libraries(dsv41_load_test PRIVATE dsv41_core)
endif()

pie_add_tool(dsv41_ops_test tools/test_ops.cpp)
if(TARGET dsv41_ops_test)
target_link_libraries(dsv41_ops_test PRIVATE dsv41_core)
endif()
add_test(NAME ops_selftest COMMAND dsv41_ops_test)

pie_add_tool(dsv41_mhc_test tools/test_mhc.cpp)
if(TARGET dsv41_mhc_test)
target_link_libraries(dsv41_mhc_test PRIVATE dsv41_core)
endif()
add_test(NAME mhc_selftest COMMAND dsv41_mhc_test)

pie_add_tool(dsv41_csa_test tools/test_csa2.cpp)
if(TARGET dsv41_csa_test)
target_link_libraries(dsv41_csa_test PRIVATE dsv41_core)
endif()
add_test(NAME csa_selftest COMMAND dsv41_csa_test)

pie_add_tool(dsv41_pipeline_test tools/test_pipeline.cpp)
if(TARGET dsv41_pipeline_test)
target_link_libraries(dsv41_pipeline_test PRIVATE dsv41_core)
endif()
add_test(NAME pipeline_selftest COMMAND dsv41_pipeline_test)

pie_add_tool(dsv41_sched_test tools/test_scheduler.cpp)
if(TARGET dsv41_sched_test)
target_link_libraries(dsv41_sched_test PRIVATE dsv41_core)
endif()
add_test(NAME sched_selftest COMMAND dsv41_sched_test)

pie_add_tool(dsv41_dequant_test tools/test_dequant.cpp)
if(TARGET dsv41_dequant_test)
target_link_libraries(dsv41_dequant_test PRIVATE dsv41_core)
endif()
add_test(NAME dequant_selftest COMMAND dsv41_dequant_test)

pie_add_tool(dsv41_linear_test tools/test_linear.cpp)
if(TARGET dsv41_linear_test)
target_link_libraries(dsv41_linear_test PRIVATE dsv41_core)
endif()

pie_add_tool(dsv41_kvc_test tools/test_kv_cache.cpp)
if(TARGET dsv41_kvc_test)
target_link_libraries(dsv41_kvc_test PRIVATE dsv41_core)
endif()
add_test(NAME kvc_selftest COMMAND dsv41_kvc_test)

pie_add_tool(dsv41_fp8_test tools/test_fp8.cpp)
if(TARGET dsv41_fp8_test)
target_link_libraries(dsv41_fp8_test PRIVATE dsv41_core)
endif()
add_test(NAME fp8_selftest COMMAND dsv41_fp8_test)

pie_add_tool(dsv41_sharded_test tools/test_sharded.cpp)
if(TARGET dsv41_sharded_test)
target_link_libraries(dsv41_sharded_test PRIVATE dsv41_core)
endif()
add_test(NAME sharded_selftest COMMAND dsv41_sharded_test)

pie_add_tool(dsv41_spec_test tools/test_spec_decode.cpp)
if(TARGET dsv41_spec_test)
target_link_libraries(dsv41_spec_test PRIVATE dsv41_core)
endif()

# 投机生成：纯逻辑部分秒级；给分片路径后跑真实模型（很慢，不入 ctest）
pie_add_tool(dsv41_specgen_test tools/test_spec_generate.cpp)
if(TARGET dsv41_specgen_test)
target_link_libraries(dsv41_specgen_test PRIVATE dsv41_core)
endif()

# 分阶段诊断：定位 spec_generate 崩在哪一步（--stage 0/1/2）
pie_add_tool(dsv41_specgen_probe tools/probe_spec_generate.cpp)
if(TARGET dsv41_specgen_probe)
target_link_libraries(dsv41_specgen_probe PRIVATE dsv41_core)
endif()

# 预算/窗口边界的纯逻辑测试：不需要模型，毫秒级，可进 ctest
pie_add_tool(dsv41_specbudget_test tools/test_spec_budget.cpp)
if(TARGET dsv41_specbudget_test)
target_link_libraries(dsv41_specbudget_test PRIVATE dsv41_core)
endif()
add_test(NAME specbudget_selftest COMMAND dsv41_specbudget_test)

pie_add_tool(dsv41_engram_fwd_test tools/test_engram_forward.cpp)
if(TARGET dsv41_engram_fwd_test)
target_link_libraries(dsv41_engram_fwd_test PRIVATE dsv41_core)
endif()

pie_add_tool(dsv41_prefill_test tools/test_prefill.cpp)
if(TARGET dsv41_prefill_test)
target_link_libraries(dsv41_prefill_test PRIVATE dsv41_core)
endif()

pie_add_tool(dsv41_compress_test tools/test_compress.cpp)
if(TARGET dsv41_compress_test)
target_link_libraries(dsv41_compress_test PRIVATE dsv41_core)
endif()

pie_add_tool(dsv41_attn_test tools/test_attn.cpp)
if(TARGET dsv41_attn_test)
target_link_libraries(dsv41_attn_test PRIVATE dsv41_core)
endif()

pie_add_tool(dsv41_moe_test tools/test_moe_forward.cpp)
if(TARGET dsv41_moe_test)
target_link_libraries(dsv41_moe_test PRIVATE dsv41_core)
endif()

# 端到端：需要真实 GGUF，极慢，不加入 ctest
pie_add_tool(dsv41_e2e_test tools/test_e2e.cpp)
if(TARGET dsv41_e2e_test)
target_link_libraries(dsv41_e2e_test PRIVATE dsv41_core)
endif()

# engram 哈希需要真实 GGUF 的元数据数组，外部传路径
pie_add_tool(dsv41_engram_test tools/test_engram_hash.cpp)
if(TARGET dsv41_engram_test)
target_link_libraries(dsv41_engram_test PRIVATE dsv41_core)
endif()

# 真实元数据测试：需要外部给出分片路径
pie_add_tool(dsv41_meta_test tools/test_real_meta.cpp)
if(TARGET dsv41_meta_test)
target_link_libraries(dsv41_meta_test PRIVATE dsv41_core)
endif()

enable_testing()
add_test(NAME core_selftest COMMAND dsv41_test)

# ---------------------------------------------------------------------------
# CUDA 后端
#
# 只编译实际存在的源文件。三值量化（TQ1_0/TQ2_0）留口不做。
# 架构 75 对应本机 CMP 40HX（compute_cap 7.5，Turing）。
# 换卡时改 DSV41_CUDA_ARCH。
# ---------------------------------------------------------------------------

if(DSV41_WITH_CUDA)
  enable_language(CUDA)
  # 必须显式 find_package：enable_language(CUDA) 只填充编译器/库路径变量，
  # 不会创建 CUDA::cudart 这类导入目标。缺了这行 target_link_libraries
  # 会报 "Target dsv41_cuda links to CUDA::cudart but the target was not found"。
  find_package(CUDAToolkit REQUIRED)
  add_library(dsv41_cuda STATIC
    src/cuda/expert_mover.cu
    src/cuda/gemv_f32.cu
    src/cuda/gemv_iq2.cu
    src/cuda/gemv_q8.cu
  src/cuda/gemv_qk.cu
  src/cuda/gemv_q6k_multi.cu
    src/cuda/iq1s.cu
    src/cuda/moe_kernels.cu
  )
  target_include_directories(dsv41_cuda PUBLIC include)
  target_link_libraries(dsv41_cuda PUBLIC CUDA::cudart)
  # dsv41_cuda 自己的 .cu 也必须看到这个宏：
  # include/cuda/cuda_compat.hpp 靠它决定「转发真 CUDA 头」还是「给占位类型」。
  # 之前只有 dsv41_core 定义了这个宏，结果 nvcc 编译 dsv41_cuda 时走了占位分支，
  # 与 <cuda_runtime.h> 里已有的 cudaStream_t / dim3 / cudaError_t 撞成
  # "invalid redeclaration of type name"。PUBLIC 让链接 dsv41_cuda 的工具也拿到。
  target_compile_definitions(dsv41_cuda PUBLIC DSV41_WITH_CUDA=1)
  set_target_properties(dsv41_cuda PROPERTIES
    CUDA_ARCHITECTURES "${DSV41_CUDA_ARCH}"
    CUDA_STANDARD 17
  )

  pie_add_tool(dsv41_cuda_test tools/test_cuda.cpp)
  if(TARGET dsv41_cuda_test)
  target_link_libraries(dsv41_cuda_test PRIVATE dsv41_cuda)
  set_target_properties(dsv41_cuda_test PROPERTIES CUDA_ARCHITECTURES "${DSV41_CUDA_ARCH}")
  endif()

  pie_add_tool(dsv41_mover_test tools/test_mover.cpp)
  if(TARGET dsv41_mover_test)
  target_link_libraries(dsv41_mover_test PRIVATE dsv41_cuda)
  set_target_properties(dsv41_mover_test PROPERTIES CUDA_ARCHITECTURES "${DSV41_CUDA_ARCH}")
  endif()
  add_test(NAME mover_selftest COMMAND dsv41_mover_test)

  pie_add_tool(dsv41_gpu_store_test tools/test_gpu_store.cpp)
  if(TARGET dsv41_gpu_store_test)
  target_link_libraries(dsv41_gpu_store_test PRIVATE dsv41_core dsv41_cuda)
  set_target_properties(dsv41_gpu_store_test PROPERTIES CUDA_ARCHITECTURES "${DSV41_CUDA_ARCH}")
  endif()

  pie_add_tool(dsv41_qk_test tools/test_gemv_qk.cpp)
  if(TARGET dsv41_qk_test)
  target_link_libraries(dsv41_qk_test PRIVATE dsv41_core dsv41_cuda)
  set_target_properties(dsv41_qk_test PROPERTIES CUDA_ARCHITECTURES "${DSV41_CUDA_ARCH}")
  endif()

  # GEMV 独立基准：Q6_K / Q5_K / Q8_0 / IQ1_S，合成权重，不依赖 GGUF，
  # 直接调引擎的 dispatch 入口，所以测的就是引擎实际走的路径。
  # 目标名加 _cu 后缀：已有的 diag_gemv_bench(tools/diag_gemv_bench.cpp)
  # 需要真实 GGUF，两者不是一回事，CMake 也不允许同名目标。
  pie_add_tool(diag_gemv_bench_cu tools/diag_gemv_bench.cu)
  if(TARGET diag_gemv_bench_cu)
  target_link_libraries(diag_gemv_bench_cu PRIVATE dsv41_cuda)
  set_target_properties(diag_gemv_bench_cu PROPERTIES
    CUDA_ARCHITECTURES "${DSV41_CUDA_ARCH}")
  endif()
endif()

# 部分验证：只需 part1+part2，验证可加载层的前向链路
pie_add_tool(diag_partial tools/diag_partial.cpp)
if(TARGET diag_partial)
target_link_libraries(diag_partial PRIVATE dsv41_core)
endif()
# ---------------------------------------------------------------------------
# 诊断工具：不属于产品，只用于性能与正确性验证
# ---------------------------------------------------------------------------
pie_add_tool(diag_gpu_compare tools/diag_gpu_compare.cpp)
if(TARGET diag_gpu_compare)
target_link_libraries(diag_gpu_compare PRIVATE dsv41_core)
endif()

pie_add_tool(diag_matvec_speed tools/diag_matvec_speed.cpp)
if(TARGET diag_matvec_speed)
target_link_libraries(diag_matvec_speed PRIVATE dsv41_core)
endif()

pie_add_tool(diag_expert_speed tools/diag_expert_speed.cpp)
if(TARGET diag_expert_speed)
target_link_libraries(diag_expert_speed PRIVATE dsv41_core)
endif()



pie_add_tool(diag_es_breakdown tools/diag_es_breakdown.cpp)
if(TARGET diag_es_breakdown)
target_link_libraries(diag_es_breakdown PRIVATE dsv41_core)
endif()
pie_add_tool(diag_valid tools/diag_valid.cpp)
if(TARGET diag_valid)
target_link_libraries(diag_valid PRIVATE dsv41_core)
endif()

pie_add_tool(diag_stage tools/diag_stage.cpp)
if(TARGET diag_stage)
target_link_libraries(diag_stage PRIVATE dsv41_core)
endif()


pie_add_tool(diag_all_layers tools/diag_all_layers.cpp)
if(TARGET diag_all_layers)
target_link_libraries(diag_all_layers PRIVATE dsv41_core)
endif()

pie_add_tool(dsv41_iq2_test tools/test_iq2_gpu.cpp)
if(TARGET dsv41_iq2_test)
target_link_libraries(dsv41_iq2_test PRIVATE dsv41_core)
endif()

pie_add_tool(diag_tiering tools/diag_tiering.cpp)
if(TARGET diag_tiering)
target_link_libraries(diag_tiering PRIVATE dsv41_core)
endif()

pie_add_tool(dsv41_engram_real_test tools/test_engram_real.cpp)
if(TARGET dsv41_engram_real_test)
target_link_libraries(dsv41_engram_real_test PRIVATE dsv41_core)
endif()

pie_add_tool(diag_engram_cost tools/diag_engram_cost.cpp)
if(TARGET diag_engram_cost)
target_link_libraries(diag_engram_cost PRIVATE dsv41_core)
endif()

pie_add_tool(diag_engram_effect tools/diag_engram_effect.cpp)
if(TARGET diag_engram_effect)
target_link_libraries(diag_engram_effect PRIVATE dsv41_core)
endif()

pie_add_tool(diag_shards tools/diag_shards.cpp)
if(TARGET diag_shards)
target_link_libraries(diag_shards PRIVATE dsv41_core)
endif()

pie_add_tool(diag_engram_wkv tools/diag_engram_wkv.cpp)
if(TARGET diag_engram_wkv)
target_link_libraries(diag_engram_wkv PRIVATE dsv41_core)
endif()
pie_add_tool(diag_engram_gate tools/diag_engram_gate.cpp)
if(TARGET diag_engram_gate)
target_link_libraries(diag_engram_gate PRIVATE dsv41_core)
endif()

pie_add_tool(diag_engram_calib tools/diag_engram_calib.cpp)
if(TARGET diag_engram_calib)
target_link_libraries(diag_engram_calib PRIVATE dsv41_core)
endif()

pie_add_tool(diag_engram_rstd tools/diag_engram_rstd.cpp)
if(TARGET diag_engram_rstd)
target_link_libraries(diag_engram_rstd PRIVATE dsv41_core)
endif()

pie_add_tool(dsv41_gsq_test tools/test_gsq.cpp)
if(TARGET dsv41_gsq_test)
target_link_libraries(dsv41_gsq_test PRIVATE dsv41_core)
endif()
pie_add_tool(dsv41_q20_test tools/test_q2_0.cpp)
if(TARGET dsv41_q20_test)
target_link_libraries(dsv41_q20_test PRIVATE dsv41_core)
endif()

pie_add_tool(dsv41_iqgsq_test tools/test_iq_gsq.cpp)
if(TARGET dsv41_iqgsq_test)
target_link_libraries(dsv41_iqgsq_test PRIVATE dsv41_core)
endif()

pie_add_tool(dsv41_enmeta_test tools/test_engram_meta.cpp)
if(TARGET dsv41_enmeta_test)
target_link_libraries(dsv41_enmeta_test PRIVATE dsv41_core)
endif()

pie_add_tool(dsv41_mxfp4_test tools/test_mxfp4.cpp)
if(TARGET dsv41_mxfp4_test)
target_link_libraries(dsv41_mxfp4_test PRIVATE dsv41_core)
endif()


pie_add_tool(diag_token_text tools/diag_token_text.cpp)
if(TARGET diag_token_text)
target_link_libraries(diag_token_text PRIVATE dsv41_core)
endif()

pie_add_tool(diag_attn_sink tools/diag_attn_sink.cpp)
if(TARGET diag_attn_sink)
target_link_libraries(diag_attn_sink PRIVATE dsv41_core)
endif()

pie_add_tool(diag_numa tools/diag_numa.cpp)
if(TARGET diag_numa)
target_link_libraries(diag_numa PRIVATE dsv41_cuda)
endif()

pie_add_tool(diag_iq1s_dump tools/diag_iq1s_dump.cpp)
if(TARGET diag_iq1s_dump)
target_link_libraries(diag_iq1s_dump PRIVATE dsv41_core)
endif()

pie_add_tool(diag_attn_context tools/diag_attn_context.cpp)
if(TARGET diag_attn_context)
target_link_libraries(diag_attn_context PRIVATE dsv41_core)
endif()

pie_add_tool(diag_logits_shape tools/diag_logits_shape.cpp)
if(TARGET diag_logits_shape)
target_link_libraries(diag_logits_shape PRIVATE dsv41_core)
endif()

pie_add_tool(diag_output_chain tools/diag_output_chain.cpp)
if(TARGET diag_output_chain)
target_link_libraries(diag_output_chain PRIVATE dsv41_core)
endif()

pie_add_tool(diag_f2h tools/diag_f2h.cpp)
if(TARGET diag_f2h)
target_link_libraries(diag_f2h PRIVATE dsv41_core)
endif()

pie_add_tool(diag_kv_quant tools/diag_kv_quant.cpp)
if(TARGET diag_kv_quant)
target_link_libraries(diag_kv_quant PRIVATE dsv41_core)
endif()

pie_add_tool(diag_dispatch_check tools/diag_dispatch_check.cpp)
if(TARGET diag_dispatch_check)
target_link_libraries(diag_dispatch_check PRIVATE dsv41_core)
endif()

pie_add_tool(diag_iq1s_fused tools/diag_iq1s_fused.cpp)
if(TARGET diag_iq1s_fused)
target_link_libraries(diag_iq1s_fused PRIVATE dsv41_core)
endif()

pie_add_tool(diag_cpu_stream tools/diag_cpu_stream.cpp)
if(TARGET diag_cpu_stream)
target_link_libraries(diag_cpu_stream PRIVATE dsv41_core)
endif()

pie_add_tool(diag_warmup tools/diag_warmup.cpp)
if(TARGET diag_warmup)
target_link_libraries(diag_warmup PRIVATE dsv41_core)
endif()

pie_add_tool(diag_planner tools/diag_planner.cpp)
if(TARGET diag_planner)
target_link_libraries(diag_planner PRIVATE dsv41_core)
endif()

pie_add_tool(diag_layer_matrix tools/diag_layer_matrix.cpp)
if(TARGET diag_layer_matrix)
target_link_libraries(diag_layer_matrix PRIVATE dsv41_core)
endif()

pie_add_tool(diag_embed tools/diag_embed.cpp)
if(TARGET diag_embed)
target_link_libraries(diag_embed PRIVATE dsv41_core)
endif()

pie_add_tool(diag_iq3xxs_check tools/diag_iq3xxs_check.cpp)
if(TARGET diag_iq3xxs_check)
target_link_libraries(diag_iq3xxs_check PRIVATE dsv41_core)
endif()

pie_add_tool(diag_iq1s_valuerange tools/diag_iq1s_valuerange.cpp)
if(TARGET diag_iq1s_valuerange)
target_link_libraries(diag_iq1s_valuerange PRIVATE dsv41_core)
endif()

pie_add_tool(diag_iq1s_block tools/diag_iq1s_block.cpp)
if(TARGET diag_iq1s_block)
target_link_libraries(diag_iq1s_block PRIVATE dsv41_core)
endif()

pie_add_tool(diag_iq1s_vs_official tools/diag_iq1s_vs_official.cpp)
if(TARGET diag_iq1s_vs_official)
target_link_libraries(diag_iq1s_vs_official PRIVATE dsv41_core)
endif()

pie_add_tool(diag_hc_cols tools/diag_hc_cols.cpp)
if(TARGET diag_hc_cols)
target_link_libraries(diag_hc_cols PRIVATE dsv41_core)
endif()

pie_add_tool(diag_hc_fn tools/diag_hc_fn.cpp)
if(TARGET diag_hc_fn)
target_link_libraries(diag_hc_fn PRIVATE dsv41_core)
endif()

pie_add_tool(diag_breakdown tools/diag_breakdown.cpp)
if(TARGET diag_breakdown)
target_link_libraries(diag_breakdown PRIVATE dsv41_core)
endif()

pie_add_tool(dsv41_ecache_test tools/test_expert_cache.cpp)
if(TARGET dsv41_ecache_test)
target_link_libraries(dsv41_ecache_test PRIVATE dsv41_core)
endif()

pie_add_tool(dsv41_eres_test tools/test_expert_resident.cpp)
if(TARGET dsv41_eres_test)
target_link_libraries(dsv41_eres_test PRIVATE dsv41_core)
endif()

pie_add_tool(diag_rest tools/diag_rest.cpp)
if(TARGET diag_rest)
target_link_libraries(diag_rest PRIVATE dsv41_core)
endif()

pie_add_tool(diag_profile tools/diag_profile.cpp)
if(TARGET diag_profile)
target_link_libraries(diag_profile PRIVATE dsv41_core)
endif()

pie_add_tool(diag_route tools/diag_route.cpp)
if(TARGET diag_route)
target_link_libraries(diag_route PRIVATE dsv41_core)
endif()

pie_add_tool(diag_gemv_bench tools/diag_gemv_bench.cpp)
if(TARGET diag_gemv_bench)
target_link_libraries(diag_gemv_bench PRIVATE dsv41_core)
endif()

# 只有 .cu 源的目标：纯 CPU 构建下整体跳过（否则 linker language 无法确定）
if(DSV41_WITH_CUDA)
  pie_add_tool(dsv41_q6kstrat_test tools/test_q6k_strategy.cu)
  if(TARGET dsv41_q6kstrat_test)
  target_link_libraries(dsv41_q6kstrat_test PRIVATE dsv41_core)
  endif()
endif()

pie_add_tool(diag_pcie tools/diag_pcie.cpp)
if(TARGET diag_pcie)
target_link_libraries(diag_pcie PRIVATE dsv41_core)
endif()

pie_add_tool(diag_expert_parts tools/diag_expert_parts.cpp)
if(TARGET diag_expert_parts)
target_link_libraries(diag_expert_parts PRIVATE dsv41_core)
endif()

pie_add_tool(diag_matvec_overhead tools/diag_matvec_overhead.cpp)
if(TARGET diag_matvec_overhead)
target_link_libraries(diag_matvec_overhead PRIVATE dsv41_core)
endif()

pie_add_tool(diag_shared_expert tools/diag_shared_expert.cpp)
if(TARGET diag_shared_expert)
target_link_libraries(diag_shared_expert PRIVATE dsv41_core)
endif()

pie_add_tool(diag_contention tools/diag_contention.cpp)
if(TARGET diag_contention)
target_link_libraries(diag_contention PRIVATE dsv41_core)
endif()

pie_add_tool(dsv41_dual_test tools/test_dual_unit.cpp)
if(TARGET dsv41_dual_test)
target_link_libraries(dsv41_dual_test PRIVATE dsv41_core)
endif()

pie_add_tool(dsv41_rolesplit_test tools/test_role_split.cpp)
if(TARGET dsv41_rolesplit_test)
target_link_libraries(dsv41_rolesplit_test PRIVATE dsv41_core)
endif()

pie_add_tool(dsv41_heatfill_test tools/test_heat_fill.cpp)
if(TARGET dsv41_heatfill_test)
target_link_libraries(dsv41_heatfill_test PRIVATE dsv41_core)
endif()

pie_add_tool(diag_attn_parts tools/diag_attn_parts.cpp)
if(TARGET diag_attn_parts)
target_link_libraries(diag_attn_parts PRIVATE dsv41_core)
endif()

pie_add_tool(diag_tensorcore tools/diag_tensorcore.cu)
if(TARGET diag_tensorcore)
set_target_properties(diag_tensorcore PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
target_link_libraries(diag_tensorcore PRIVATE dsv41_core)
endif()

pie_add_tool(diag_tc2 tools/diag_tc2.cu)
if(TARGET diag_tc2)
target_link_libraries(diag_tc2 PRIVATE dsv41_core)
endif()

pie_add_tool(diag_determinism tools/diag_determinism.cpp)
if(TARGET diag_determinism)
target_link_libraries(diag_determinism PRIVATE dsv41_core)
endif()

pie_add_tool(diag_dual_pcie tools/diag_dual_pcie.cu)
if(TARGET diag_dual_pcie)
target_link_libraries(diag_dual_pcie PRIVATE dsv41_core)
endif()

pie_add_tool(diag_multi_dev tools/diag_multi_dev.cu)
if(TARGET diag_multi_dev)
target_link_libraries(diag_multi_dev PRIVATE dsv41_core)
endif()

pie_add_tool(diag_tc_gemv tools/diag_tc_gemv.cu)
if(TARGET diag_tc_gemv)
target_link_libraries(diag_tc_gemv PRIVATE dsv41_core)
endif()

pie_add_tool(diag_h2d_pinned tools/diag_h2d_pinned.cu)
if(TARGET diag_h2d_pinned)
target_link_libraries(diag_h2d_pinned PRIVATE dsv41_cuda)
endif()

pie_add_tool(diag_h2d_small tools/diag_h2d_small.cu)
if(TARGET diag_h2d_small)
target_link_libraries(diag_h2d_small PRIVATE dsv41_core)
endif()

pie_add_tool(dsv41_st_test tools/test_safetensors.cpp)
if(TARGET dsv41_st_test)
target_link_libraries(dsv41_st_test PRIVATE dsv41_core)
endif()

pie_add_tool(dsv41_dsmeta_test tools/test_dspark_meta.cpp)
if(TARGET dsv41_dsmeta_test)
target_link_libraries(dsv41_dsmeta_test PRIVATE dsv41_core)
endif()

pie_add_tool(diag_clock_mode tools/diag_clock_mode.cu)
if(TARGET diag_clock_mode)
target_link_libraries(diag_clock_mode PRIVATE dsv41_core)
endif()

pie_add_tool(diag_clock_memcpy tools/diag_clock_memcpy.cu)
if(TARGET diag_clock_memcpy)
target_link_libraries(diag_clock_memcpy PRIVATE dsv41_core)
endif()

pie_add_tool(diag_clock_malloc tools/diag_clock_malloc.cu)
if(TARGET diag_clock_malloc)
target_link_libraries(diag_clock_malloc PRIVATE dsv41_core)
endif()

pie_add_tool(diag_clock_highmem tools/diag_clock_highmem.cu)
if(TARGET diag_clock_highmem)
target_link_libraries(diag_clock_highmem PRIVATE dsv41_core)
endif()

# 只有 .cu 源的目标：纯 CPU 构建下整体跳过（否则 linker language 无法确定）
if(DSV41_WITH_CUDA)
  pie_add_tool(dsv41_q6k_mr_test tools/test_q6k_multirow.cu)
  if(TARGET dsv41_q6k_mr_test)
  target_link_libraries(dsv41_q6k_mr_test PRIVATE dsv41_cuda)
  endif()
endif()

# 只有 .cu 源的目标：纯 CPU 构建下整体跳过（否则 linker language 无法确定）
if(DSV41_WITH_CUDA)
  pie_add_tool(diag_iq1s_verify tools/diag_iq1s_verify.cu)
  if(TARGET diag_iq1s_verify)
  target_link_libraries(diag_iq1s_verify PRIVATE dsv41_cuda)
  endif()
endif()

# IQ1_S 三路对照：CPU 参考 / CPU 融合 / GPU，用真实 GGUF 权重
pie_add_tool(diag_iq1s_gpu tools/diag_iq1s_gpu.cpp)
if(TARGET diag_iq1s_gpu)
target_link_libraries(diag_iq1s_gpu PRIVATE dsv41_core)
endif()

pie_add_tool(diag_tensor_shape tools/diag_tensor_shape.cpp)
if(TARGET diag_tensor_shape)
target_link_libraries(diag_tensor_shape PRIVATE dsv41_core)
endif()

# ---------------------------------------------------------------------------
# 路由归因基准（独立 main）：拆 moe_route_ms，并实测各优化候选
# ---------------------------------------------------------------------------
pie_add_tool(diag_route_bench tools/diag_route_bench.cpp)
if(TARGET diag_route_bench)
target_link_libraries(diag_route_bench PRIVATE dsv41_core)
endif()

# ---------------------------------------------------------------------------
# IQ1_S GEMV 基准：旧 warp kernel 基线 / (WPR,R) tile 网格 / 逐元素数值比对
# 需要 CUDA 后端，所以放在 if 里（上面那份 CUDA 段在文件中部，这里追加不冲突）
# ---------------------------------------------------------------------------
if(DSV41_WITH_CUDA)
  pie_add_tool(diag_iq1s_bench tools/diag_iq1s_bench.cu)
  if(TARGET diag_iq1s_bench)
  target_link_libraries(diag_iq1s_bench PRIVATE dsv41_cuda)
  set_target_properties(diag_iq1s_bench PROPERTIES
    CUDA_ARCHITECTURES "${DSV41_CUDA_ARCH}")
  endif()
endif()

# ===========================================================================
# 诊断基准（2026-11-22 追加，只追加 target，不改动已有目标）
#
# diag_expert_h2d     : 专家权重 H2D 传输效率。直接从 mmap 的 GGUF 文件页里
#                       拷 2.25/2.88 MiB 到显存，报实测 GB/s 与占 PCIe 峰值百分比；
#                       并对照 pinned 堆 / 未 pin 堆 / 一次大拷贝 vs 拆 24 份。
#                       支持 --cold（跳过预热，测页冷）与 --win MiB（预热窗口）。
#                       结论：碎片化不影响效率（60 MiB 单次 = 24×2.5 MiB），
#                       真正决定速度的是文件页是否驻留。
#
# diag_moe_struct     : use_mt 的「逐专家 2 次 cudaSetDevice + 3 次 H2D
#                       + 4 次 cudaStreamSynchronize + 3 次 D2H」结构
#                       与 forward_batch「整层入队、层末 1 次同步」结构的
#                       纯结构开销对比（kernel 用 cudaMemsetAsync 代替，
#                       所以不含 GEMV 算力）。
#
# diag_iq1s_gridcheck : ★ 检查 gemv_iq1s 里 `&kIQ1SGridCuda[0][0]`
#                       在 host 代码里算出来的是不是设备地址。
#                       实测是**主机**地址（type=0），而真实设备地址要用
#                       cudaGetSymbolAddress 取 —— kernel 拿它做 __ldg
#                       必然 illegal memory access。
#
# diag_iq1s_smoke     : IQ1_S GEMV 冒烟（全合成显存，不依赖 GGUF）。
# ===========================================================================
if(DSV41_WITH_CUDA)
  pie_add_tool(diag_expert_h2d tools/diag_expert_h2d.cpp)
  if(TARGET diag_expert_h2d)
  target_link_libraries(diag_expert_h2d PRIVATE CUDA::cudart)
  endif()

  pie_add_tool(diag_moe_struct tools/diag_moe_struct.cpp)
  if(TARGET diag_moe_struct)
  target_link_libraries(diag_moe_struct PRIVATE CUDA::cudart)
  endif()

  pie_add_tool(diag_iq1s_smoke tools/diag_iq1s_smoke.cpp)
  if(TARGET diag_iq1s_smoke)
  target_link_libraries(diag_iq1s_smoke PRIVATE dsv41_cuda)
  endif()

  pie_add_tool(diag_iq1s_gridcheck tools/diag_iq1s_gridcheck.cu)
  if(TARGET diag_iq1s_gridcheck)
  target_include_directories(diag_iq1s_gridcheck PRIVATE src/cuda)
  target_link_libraries(diag_iq1s_gridcheck PRIVATE CUDA::cudart)
  set_target_properties(diag_iq1s_gridcheck PROPERTIES
    CUDA_ARCHITECTURES "${DSV41_CUDA_ARCH}")
  endif()
endif()

# --- diag_moe_bench：MoE 低方差基准（固定 6 专家反复跑，页全热）---
pie_add_tool(diag_moe_bench tools/diag_moe_bench.cpp)
if(TARGET diag_moe_bench)
target_link_libraries(diag_moe_bench PRIVATE dsv41_core dsv41_cuda cudart)
endif()

# --- diag_engram_rt: engram lookup RT Core feasibility (GGUF inventory / access pattern / PCIe math) ---
pie_add_tool(diag_engram_rt tools/diag_engram_rt.cpp)
if(TARGET diag_engram_rt)
target_link_libraries(diag_engram_rt PRIVATE dsv41_core)
endif()

# --- diag_engram_rt_gpu: lower bound if engram were offloaded (launch overhead / H2D / resident gather) ---
pie_add_tool(diag_engram_rt_gpu tools/diag_engram_rt_gpu.cu)
if(TARGET diag_engram_rt_gpu)
target_link_libraries(diag_engram_rt_gpu PRIVATE dsv41_core dsv41_cuda cudart)
endif()

# ===========================================================================
# IQ2_XS / IQ2_S / IQ3_XXS 的 GPU GEMV（追加，不改上面的 add_library 块）
#
# 为什么用 target_sources 追加而不是改 dsv41_cuda 的源文件列表：
#   这里只做「加一个 .cu」，不动已有构建配置，diff 更小、回滚更容易。
# ===========================================================================
if(DSV41_WITH_CUDA)
  target_sources(dsv41_cuda PRIVATE src/cuda/gemv_iq2xs.cu)

  # 单元测试：真实 GGUF 权重 + CPU 反量化（dequant.cpp）作真值
  #   IQ2_XS (17) / IQ2_S (22) / IQ3_XXS (18)
  #   GEMV 与「反量化 + double 点积」的 L2 相对误差应 < 1e-6
  pie_add_tool(dsv41_iq2xs_test tools/test_iq2xs_gpu.cpp)
  if(TARGET dsv41_iq2xs_test)
  target_link_libraries(dsv41_iq2xs_test PRIVATE dsv41_core dsv41_cuda)
  set_target_properties(dsv41_iq2xs_test PROPERTIES
    CUDA_ARCHITECTURES "${DSV41_CUDA_ARCH}")
  endif()
endif()

# ===========================================================================
# Engram 数值正确性检查（追加，不改任何已有 target）
#
# 逐位对比：引擎的 dequant_row / gemv 与「照抄 llama.cpp 的独立参考实现」。
# 覆盖 Q5_K(13) / Q6_K(14) / BF16(30) / IQ4_NL(20)，并检查 engram 哈希
# 元数据的自洽性与每层行号落在哪张表。
# ===========================================================================
pie_add_tool(diag_q5k_check tools/diag_q5k_check.cpp)
if(TARGET diag_q5k_check)
target_link_libraries(diag_q5k_check PRIVATE dsv41_core)
endif()
if(DSV41_WITH_CUDA)
  target_link_libraries(diag_q5k_check PRIVATE dsv41_cuda)
endif()

# ============================================================================
# pie_server —— OpenAI 兼容服务 + WebUI（使用脚手架，不是测试脚手架）
# ============================================================================
add_executable(pie_server
  tools/pie_server.cpp
  src/server/json_value.cpp
  src/server/http_server.cpp
  src/server/pie_service.cpp
  src/server/openai_routes.cpp)
target_link_libraries(pie_server PRIVATE dsv41_core dsv41_cuda)

if(WIN32)
  target_link_libraries(pie_server PRIVATE ws2_32)
endif()

# 把 WebUI 复制到可执行文件旁边，这样直接运行就能用。
# 目录不存在时（例如只镜像了 cpp/ 的构建目录）跳过，不让构建失败。
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../webui")
  add_custom_command(TARGET pie_server POST_BUILD
    COMMAND "${CMAKE_COMMAND}" -E copy_directory
            "${CMAKE_CURRENT_SOURCE_DIR}/../webui"
            "$<TARGET_FILE_DIR:pie_server>/webui"
    COMMENT "复制 WebUI 到输出目录")
endif()

# --- diag_cpu_prefetch：通用反量化路径的预取有效性 + 瓶颈判定 ---
pie_add_tool(diag_cpu_prefetch tools/diag_cpu_prefetch.cpp)
if(TARGET diag_cpu_prefetch)
target_link_libraries(diag_cpu_prefetch PRIVATE dsv41_core)
endif()

pie_add_tool(test_cpu_pool tools/test_cpu_pool.cpp)
if(TARGET test_cpu_pool)
target_link_libraries(test_cpu_pool PRIVATE dsv41_core)
endif()

# --- diag_h2d_stage：mmap 直搬 vs 先 memcpy 到 pinned 再搬 ---
if(DSV41_WITH_CUDA)
  pie_add_tool(diag_h2d_stage tools/diag_h2d_stage.cu)
  if(TARGET diag_h2d_stage)
  target_link_libraries(diag_h2d_stage PRIVATE dsv41_core)
  set_target_properties(diag_h2d_stage PROPERTIES
                        CUDA_ARCHITECTURES "${DSV41_CUDA_ARCH}")
  endif()
endif()
