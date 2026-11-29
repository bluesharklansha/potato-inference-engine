// ============================================================================
// cuda_compat.hpp —— CUDA 头的最小兼容层
//
// 为什么需要：
//   include/cuda/*.cuh 里的 kernel 声明用到 cudaStream_t / cudaError_t / dim3，
//   而这些头文件会被**宿主 .cpp** 包含（expert_stream.cpp、gpu_weights.cpp 等）。
//   如果它们无条件 #include <cuda_runtime.h>，那么 -DDSV41_WITH_CUDA=OFF 的
//   纯 CPU 构建会在每一个包含它们的 .cpp 上直接
//       fatal error C1083: 无法打开包括文件: "cuda_runtime.h"
//
// 做法：
//   开了 CUDA 后端 -> 原样转发 <cuda_runtime.h>（零行为变化）
//   没开          -> 只提供占位类型，让**声明**能通过编译；纯 CPU 构建下
//                    所有 GPU 路径都不可达（GpuWeightStore::ensure() 恒返回 nullptr）。
//
// 边界：
//   本文件只提供「让声明通过」所需的最小类型，不含任何 kernel、不做任何计算。
//   占位分支只在 DSV41_WITH_CUDA 未定义时生效，与真的 cuda_runtime.h
//   不会出现在同一个编译单元里（该宏由 CMake 在开 CUDA 时定义）。
// ============================================================================
#pragma once

#ifdef DSV41_WITH_CUDA

#include <cuda_runtime.h>

#else  // 纯 CPU 构建

#include <cstddef>
#include <cstdint>

#ifndef DSV41_CUDA_COMPAT_TYPES
#define DSV41_CUDA_COMPAT_TYPES

// 不透明句柄：CPU 构建下不会被解引用
using cudaStream_t = void*;
using cudaEvent_t  = void*;

// kernel 启动配置。CPU 构建下只用于函数签名。
struct dim3 {
    unsigned int x, y, z;
    constexpr dim3(unsigned int vx = 1, unsigned int vy = 1, unsigned int vz = 1)
        : x(vx), y(vy), z(vz) {}
};

// 错误码：调用点通常只判断 == cudaSuccess / != cudaSuccess
enum cudaError_t {
    cudaSuccess               = 0,
    cudaErrorInvalidValue     = 1,
    cudaErrorMemoryAllocation = 2,
    cudaErrorInitializationError = 3,
    cudaErrorNotSupported     = 4
};

#endif  // DSV41_CUDA_COMPAT_TYPES
#endif  // DSV41_WITH_CUDA
