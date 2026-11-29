# ============================================================================
# Potato Inference Engine (PIE) —— alpha 发布版构建
#
# 构建四个目标：
#   1. dsv41_core / dsv41_cuda  引擎静态库
#   2. pie_server               OpenAI 兼容 HTTP 服务（附 WebUI）
#   3. dsv41_verify             放置/分层可行性验证（不需要模型权重）
#   4. dsv41_test               核心逻辑自检（不需要模型、不占 GPU）
#
# 要求：Windows x64 + MSVC + CUDA + CMake >= 3.20；CPU 必须支持 AVX2/FMA。
# 纯 CPU 构建不在 alpha 支持范围内（引擎多处直接调用 CUDA API）。
# ============================================================================
cmake_minimum_required(VERSION 3.20)
project(potato_inference_engine VERSION 1.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# AVX2 只给宿主代码。
# 必须用 ${CMAKE_CXX_FLAGS} 追加：直接赋值会把 CMake 默认的 /EHsc 冲掉，
# 编译期报 C4530（用了异常处理但没有展开语义）。
# 也不能写进 add_compile_options —— 那会同时传给 nvcc，而 nvcc 把 /arch:AVX2
# 当成输入文件名，报 "A single input file is required for a non-link phase"。
if(MSVC)
  set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} /arch:AVX2")
else()
  set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -mavx2 -mfma")
endif()

# ---------------------------------------------------------------------------
# CUDA 架构
#   1. -DDSV41_CUDA_ARCH="75" / "61;75"  显式指定
#   2. nvidia-smi 自动探测本机 GPU
#   3. 回退 75
# 当前 nvcc 不支持的架构会被剔除并告警（CUDA 13 起没有 sm_60/61/62）。
# ---------------------------------------------------------------------------
set(DSV41_CUDA_ARCH "" CACHE STRING "CUDA 架构（sm_XX 的 XX，分号分隔）；留空自动探测")

if(DSV41_CUDA_ARCH STREQUAL "")
  execute_process(
    COMMAND nvidia-smi --query-gpu=compute_cap --format=csv,noheader
    OUTPUT_VARIABLE _pie_caps ERROR_QUIET RESULT_VARIABLE _pie_smi_rc TIMEOUT 5)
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
    set(DSV41_CUDA_ARCH "75")
    message(STATUS "PIE: 未探测到 GPU，CUDA 架构回退为 75")
  endif()
endif()

enable_language(CUDA)
find_package(CUDAToolkit REQUIRED)

execute_process(
  COMMAND nvcc --list-gpu-arch
  OUTPUT_VARIABLE _pie_list ERROR_QUIET RESULT_VARIABLE _pie_list_rc)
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
  foreach(_a IN LISTS DSV41_CUDA_ARCH)
    if(NOT _a MATCHES "^[0-9]+$")
      list(APPEND _pie_invalid "${_a}")
    elseif(_a IN_LIST _pie_supported)
      list(APPEND _pie_keep "${_a}")
    else()
      list(APPEND _pie_dropped "${_a}")
    endif()
  endforeach()

  if(_pie_invalid)
    message(FATAL_ERROR
      "PIE: DSV41_CUDA_ARCH 里有非法值 [${_pie_invalid}]。"
      "      期望形如 75 或 61;75 的两位数字（sm_XX 的 XX 部分）。")
  endif()
  if(_pie_dropped)
    string(REPLACE ";" " " _pie_dropped_str "${_pie_dropped}")
    string(REPLACE ";" " " _pie_sup_str "${_pie_supported}")
    message(WARNING
      "PIE: 当前 nvcc 不支持架构 [${_pie_dropped_str}]，已剔除。"
      "      本机 nvcc 支持：[${_pie_sup_str}]。"
      "      CUDA 13 起不再支持 sm_60/61/62（Pascal）；要支持需 CUDA 12.8 或更早。")
  endif()
  if(NOT _pie_keep)
    message(FATAL_ERROR
      "PIE: 所有请求的架构都不被当前 nvcc 支持（请求 [${DSV41_CUDA_ARCH}]）。")
  endif()
  set(DSV41_CUDA_ARCH "${_pie_keep}")
endif()

message(STATUS "PIE: CUDA_ARCHITECTURES = ${DSV41_CUDA_ARCH}")

# CUDA 源码里有中文注释：/utf-8 必须用 -Xcompiler 转交，裸 /utf-8 会被 nvcc
# 当成输入文件名。
if(MSVC)
  add_compile_options($<$<COMPILE_LANGUAGE:CXX>:/W3>)
  add_compile_options($<$<COMPILE_LANGUAGE:CXX>:/utf-8>)
  add_compile_options($<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8>)
else()
  add_compile_options($<$<COMPILE_LANGUAGE:CXX>:-Wall>)
endif()

# ---------------------------------------------------------------------------
# GPU kernel 库
# ---------------------------------------------------------------------------
add_library(dsv41_cuda STATIC
  src/cuda/expert_mover.cu
  src/cuda/expert_pipeline.cu
  src/cuda/gemv_f32.cu
  src/cuda/gemv_iq2.cu
  src/cuda/gemv_iq2xs.cu
  src/cuda/gemv_q6k_multi.cu
  src/cuda/gemv_q8.cu
  src/cuda/gemv_qk.cu
  src/cuda/iq1s.cu
  src/cuda/moe_kernels.cu
)
target_include_directories(dsv41_cuda PUBLIC include)
target_link_libraries(dsv41_cuda PUBLIC CUDA::cudart)
# .cu 与宿主代码都必须看到这个宏：头文件用它决定是否包含 CUDA 运行时。
target_compile_definitions(dsv41_cuda PUBLIC DSV41_WITH_CUDA=1)
set_target_properties(dsv41_cuda PROPERTIES
  CUDA_ARCHITECTURES "${DSV41_CUDA_ARCH}"
  CUDA_STANDARD 17
)

# ---------------------------------------------------------------------------
# 宿主引擎 + 服务
# ---------------------------------------------------------------------------
add_library(dsv41_core STATIC
  src/attention_forward.cpp
  src/block_forward.cpp
  src/cpu_stream.cpp
  src/cpu_stream_iq1s.cpp
  src/cpu_stream_iq2.cpp
  src/csa2.cpp
  src/csa2_compress.cpp
  src/dequant.cpp
  src/dspark_meta.cpp
  src/engram.cpp
  src/engram_forward.cpp
  src/engram_hash.cpp
  src/engram_meta.cpp
  src/expert_cache.cpp
  src/expert_heat.cpp
  src/expert_layout.cpp
  src/expert_planner.cpp
  src/expert_resident.cpp
  src/expert_resident_refresh.cpp
  src/expert_slice.cpp
  src/expert_stream.cpp
  src/fp8.cpp
  src/gguf_loader.cpp
  src/gpu_weights.cpp
  src/gsq_rco.cpp
  src/kv_cache.cpp
  src/layer_pipeline.cpp
  src/linear.cpp
  src/mhc.cpp
  src/moe.cpp
  src/moe_forward.cpp
  src/ops.cpp
  src/placement.cpp
  src/prefill.cpp
  src/safetensors.cpp
  src/sampling.cpp
  src/sharded_moe.cpp
  src/spec_decode.cpp
  src/spec_generate.cpp
  src/spec_prefetch.cpp
  src/tier_model.cpp
  src/tier_scheduler.cpp
  src/tokenizer.cpp
  src/transformer.cpp
  src/server/http_server.cpp
  src/server/json_value.cpp
  src/server/openai_routes.cpp
  src/server/pie_service.cpp
)
target_include_directories(dsv41_core PUBLIC include)
target_compile_definitions(dsv41_core PUBLIC DSV41_WITH_CUDA=1)
target_link_libraries(dsv41_core PUBLIC dsv41_cuda)
# http_server.cpp 用 Winsock2（socket/bind/listen/accept/send/recv…），符号在 ws2_32。
# PUBLIC：链接 dsv41_core 的可执行文件也要拿到。
if(WIN32)
  target_link_libraries(dsv41_core PUBLIC ws2_32)
endif()

# ---------------------------------------------------------------------------
# 可执行文件
# ---------------------------------------------------------------------------
add_executable(pie_server app/pie_server.cpp)
target_link_libraries(pie_server PRIVATE dsv41_core)

# 自证用：两者都不需要模型权重、不占 GPU
add_executable(dsv41_test tools/test_core.cpp)
target_link_libraries(dsv41_test PRIVATE dsv41_core)

add_executable(dsv41_verify tools/verify.cpp)
target_link_libraries(dsv41_verify PRIVATE dsv41_core)

# ---------------------------------------------------------------------------
# 安装：可执行文件 + WebUI 静态资源
# ---------------------------------------------------------------------------
install(TARGETS pie_server dsv41_test dsv41_verify RUNTIME DESTINATION .)
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../webui")
  install(DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/../webui/" DESTINATION webui)
endif()
