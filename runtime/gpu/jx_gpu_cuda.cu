/* SPDX-License-Identifier: MIT OR Apache-2.0 */
/* Copyright (c) 2026-2027 Fedor Breugem (War Ants) */
/* JNX runtime exception: programs produced by the jinx compiler that contain or link */
/* this runtime code may be distributed under any terms without including the JNX */
/* license text or notice. See RUNTIME-EXCEPTION.md. */

/* jx_gpu_cuda.cu — NVIDIA CUDA-backend voor de uniforme JNX GPU-API.
   Tiled matmul (16x16) en vec_add. Elke CUDA-call wordt gecontroleerd.
   Compileren (zodra CUDA Toolkit/nvcc aanwezig is):
     nvcc -O3 -shared -Xcompiler -fPIC jx_gpu_cuda.cu jx_gpu_cpu.c -DJX_GPU_INTERNAL_ONLY -o libjinx_gpu_cuda.so
   Op deze Windows-desktop (RTX 3060) ontbrak nvcc op 2026-12-27; deze bron is klaar maar niet live uitgevoerd. */
#include "jx_gpu.h"
#include "jx_gpu_validate.h"

#include <cuda_runtime.h>
#include <stdio.h>
#include <string.h>

extern "C" int jx_gpu_cpu_matmul_f32(const float *A, const float *B, float *C, int M, int N, int K);
extern "C" int jx_gpu_cpu_vec_add_f32(const float *A, const float *B, float *C, size_t n);

#define JX_CUDA_TILE 16

static int g_cuda_tried = 0;
static int g_cuda_ready = 0;
static char g_cuda_name[128];
static uint64_t g_cuda_vram_mb = 0;

static int cuda_check(cudaError_t err, const char *where) {
    if (err == cudaSuccess) return JX_GPU_OK;
    fprintf(stderr, "cuda %s: %s\n", where, cudaGetErrorString(err));
    return JX_GPU_ERR_BACKEND;
}

static int cuda_init(void) {
    int count = 0;
    cudaError_t err;
    struct cudaDeviceProp prop;
    if (g_cuda_tried) return g_cuda_ready ? JX_GPU_OK : JX_GPU_ERR_DEVICE;
    g_cuda_tried = 1;
    err = cudaGetDeviceCount(&count);
    if (err != cudaSuccess || count < 1) return JX_GPU_ERR_DEVICE;
    err = cudaSetDevice(0);
    if (err != cudaSuccess) return JX_GPU_ERR_DEVICE;
    memset(&prop, 0, sizeof(prop));
    err = cudaGetDeviceProperties(&prop, 0);
    if (err != cudaSuccess) return JX_GPU_ERR_DEVICE;
    jx_gpu_copy_name(g_cuda_name, sizeof(g_cuda_name), prop.name);
    g_cuda_vram_mb = (uint64_t)(prop.totalGlobalMem / (1024ull * 1024ull));
    g_cuda_ready = 1;
    return JX_GPU_OK;
}

__global__ void jx_cuda_vec_add(const float *A, const float *B, float *C, unsigned int n) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) C[i] = A[i] + B[i];
}

__global__ void jx_cuda_matmul_f32(const float *A, const float *B, float *C, int M, int N, int K) {
    __shared__ float As[JX_CUDA_TILE][JX_CUDA_TILE];
    __shared__ float Bs[JX_CUDA_TILE][JX_CUDA_TILE];
    int row = (int)(blockIdx.y * JX_CUDA_TILE + threadIdx.y);
    int col = (int)(blockIdx.x * JX_CUDA_TILE + threadIdx.x);
    float acc = 0.0f;
    int tiles = (K + JX_CUDA_TILE - 1) / JX_CUDA_TILE;
    int t, kk;
    for (t = 0; t < tiles; t++) {
        int aCol = t * JX_CUDA_TILE + (int)threadIdx.x;
        int bRow = t * JX_CUDA_TILE + (int)threadIdx.y;
        As[threadIdx.y][threadIdx.x] = (row < M && aCol < K) ? A[(size_t)row * (size_t)K + (size_t)aCol] : 0.0f;
        Bs[threadIdx.y][threadIdx.x] = (bRow < K && col < N) ? B[(size_t)bRow * (size_t)N + (size_t)col] : 0.0f;
        __syncthreads();
        for (kk = 0; kk < JX_CUDA_TILE; kk++) acc += As[threadIdx.y][kk] * Bs[kk][threadIdx.x];
        __syncthreads();
    }
    if (row < M && col < N) C[(size_t)row * (size_t)N + (size_t)col] = acc;
}

extern "C" const char *jx_gpu_strerror(int code) {
    return jx_gpu_strerror_impl(code);
}

extern "C" int jx_gpu_info(jx_gpu_info_t *out) {
    if (out == NULL) return JX_GPU_ERR_NULL;
    memset(out, 0, sizeof(*out));
    if (cuda_init() != JX_GPU_OK) {
        jx_gpu_copy_name(out->backend, sizeof(out->backend), "cpu-fallback");
        jx_gpu_copy_name(out->device, sizeof(out->device), "host-cpu");
        out->available = 0;
        return JX_GPU_OK;
    }
    jx_gpu_copy_name(out->backend, sizeof(out->backend), "cuda");
    jx_gpu_copy_name(out->device, sizeof(out->device), g_cuda_name);
    out->vram_mb = g_cuda_vram_mb;
    out->available = 1;
    return JX_GPU_OK;
}

extern "C" int jx_gpu_vec_add_f32(const float *A, const float *B, float *C, size_t n) {
    int empty = 0;
    int rc = jx_gpu_check_vec_add(A, B, C, n, &empty);
    float *dA = NULL, *dB = NULL, *dC = NULL;
    size_t bytes;
    unsigned int threads = 256;
    unsigned int blocks;
    if (rc != JX_GPU_OK) return rc;
    if (empty) return JX_GPU_OK;
    if (cuda_init() != JX_GPU_OK) return jx_gpu_cpu_vec_add_f32(A, B, C, n);

    bytes = n * sizeof(float);
    if (cuda_check(cudaMalloc((void **)&dA, bytes), "malloc A") != JX_GPU_OK) goto fail;
    if (cuda_check(cudaMalloc((void **)&dB, bytes), "malloc B") != JX_GPU_OK) goto fail;
    if (cuda_check(cudaMalloc((void **)&dC, bytes), "malloc C") != JX_GPU_OK) goto fail;
    if (cuda_check(cudaMemcpy(dA, A, bytes, cudaMemcpyHostToDevice), "H2D A") != JX_GPU_OK) goto fail;
    if (cuda_check(cudaMemcpy(dB, B, bytes, cudaMemcpyHostToDevice), "H2D B") != JX_GPU_OK) goto fail;

    blocks = (unsigned int)((n + threads - 1u) / threads);
    jx_cuda_vec_add<<<blocks, threads>>>(dA, dB, dC, (unsigned int)n);
    if (cuda_check(cudaGetLastError(), "vec_add launch") != JX_GPU_OK) goto fail;
    if (cuda_check(cudaDeviceSynchronize(), "vec_add sync") != JX_GPU_OK) goto fail;
    if (cuda_check(cudaMemcpy(C, dC, bytes, cudaMemcpyDeviceToHost), "D2H C") != JX_GPU_OK) goto fail;

    cudaFree(dA);
    cudaFree(dB);
    cudaFree(dC);
    return JX_GPU_OK;
fail:
    if (dA) cudaFree(dA);
    if (dB) cudaFree(dB);
    if (dC) cudaFree(dC);
    return JX_GPU_ERR_BACKEND;
}

extern "C" int jx_gpu_matmul_f32(const float *A, const float *B, float *C, int M, int N, int K) {
    size_t na = 0, nb = 0, nc = 0;
    int empty = 0;
    int rc = jx_gpu_check_matmul(A, B, C, M, N, K, &na, &nb, &nc, &empty);
    float *dA = NULL, *dB = NULL, *dC = NULL;
    dim3 block(JX_CUDA_TILE, JX_CUDA_TILE, 1);
    dim3 grid;
    if (rc != JX_GPU_OK) return rc;
    if (empty) return JX_GPU_OK;
    if (cuda_init() != JX_GPU_OK) return jx_gpu_cpu_matmul_f32(A, B, C, M, N, K);

    if (cuda_check(cudaMalloc((void **)&dA, na * sizeof(float)), "malloc A") != JX_GPU_OK) goto fail;
    if (cuda_check(cudaMalloc((void **)&dB, nb * sizeof(float)), "malloc B") != JX_GPU_OK) goto fail;
    if (cuda_check(cudaMalloc((void **)&dC, nc * sizeof(float)), "malloc C") != JX_GPU_OK) goto fail;
    if (cuda_check(cudaMemcpy(dA, A, na * sizeof(float), cudaMemcpyHostToDevice), "H2D A") != JX_GPU_OK) goto fail;
    if (cuda_check(cudaMemcpy(dB, B, nb * sizeof(float), cudaMemcpyHostToDevice), "H2D B") != JX_GPU_OK) goto fail;

    grid.x = (unsigned int)((N + JX_CUDA_TILE - 1) / JX_CUDA_TILE);
    grid.y = (unsigned int)((M + JX_CUDA_TILE - 1) / JX_CUDA_TILE);
    grid.z = 1;
    jx_cuda_matmul_f32<<<grid, block>>>(dA, dB, dC, M, N, K);
    if (cuda_check(cudaGetLastError(), "matmul launch") != JX_GPU_OK) goto fail;
    if (cuda_check(cudaDeviceSynchronize(), "matmul sync") != JX_GPU_OK) goto fail;
    if (cuda_check(cudaMemcpy(C, dC, nc * sizeof(float), cudaMemcpyDeviceToHost), "D2H C") != JX_GPU_OK) goto fail;

    cudaFree(dA);
    cudaFree(dB);
    cudaFree(dC);
    return JX_GPU_OK;
fail:
    if (dA) cudaFree(dA);
    if (dB) cudaFree(dB);
    if (dC) cudaFree(dC);
    return JX_GPU_ERR_BACKEND;
}
