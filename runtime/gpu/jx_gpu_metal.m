/* SPDX-License-Identifier: MIT OR Apache-2.0 */
/* Copyright (c) 2026-2027 Fedor Breugem (War Ants) */
/* JNX runtime exception: programs produced by the jinx compiler that contain or link */
/* this runtime code may be distributed under any terms without including the JNX */
/* license text or notice. See RUNTIME-EXCEPTION.md. */

/* jx_gpu_metal.m — echte Apple Metal compute-backend voor de JNX GPU-API.
   Shaders staan in deze bron en worden runtime gecompileerd met newLibraryWithSource.
   Geen externe dependencies buiten Metal.framework en Foundation.framework. */
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "jx_gpu.h"
#include "jx_gpu_validate.h"

#include <stdio.h>
#include <string.h>

int jx_gpu_cpu_matmul_f32(const float *A, const float *B, float *C, int M, int N, int K);
int jx_gpu_cpu_vec_add_f32(const float *A, const float *B, float *C, size_t n);

static NSString *const kJXMetalSource =
    @"#include <metal_stdlib>\n"
     "using namespace metal;\n"
     "kernel void jx_vec_add(device const float *A [[buffer(0)]],\n"
     "                      device const float *B [[buffer(1)]],\n"
     "                      device float *C [[buffer(2)]],\n"
     "                      constant uint &n [[buffer(3)]],\n"
     "                      uint gid [[thread_position_in_grid]]) {\n"
     "    if (gid < n) C[gid] = A[gid] + B[gid];\n"
     "}\n"
     "kernel void jx_matmul_f32(device const float *A [[buffer(0)]],\n"
     "                          device const float *B [[buffer(1)]],\n"
     "                          device float *C [[buffer(2)]],\n"
     "                          constant uint4 &dims [[buffer(3)]],\n"
     "                          uint2 tid [[thread_position_in_threadgroup]],\n"
     "                          uint2 gid [[thread_position_in_grid]]) {\n"
     "    threadgroup float As[64][16];\n"
     "    threadgroup float Bs[16][64];\n"
     "    uint M = dims.x;\n"
     "    uint N = dims.y;\n"
     "    uint K = dims.z;\n"
     "    uint tile_row = (gid.y / 16u) * 64u;\n"
     "    uint tile_col = (gid.x / 16u) * 64u;\n"
     "    uint lane = tid.y * 16u + tid.x;\n"
     "    uint r0 = tid.y * 4u;\n"
     "    uint c0 = tid.x * 4u;\n"
     "    float acc[4][4];\n"
     "    for (uint r = 0; r < 4u; r++) { for (uint c = 0; c < 4u; c++) { acc[r][c] = 0.0f; } }\n"
     "    uint tiles = (K + 15u) / 16u;\n"
     "    for (uint t = 0; t < tiles; t++) {\n"
     "        uint k_base = t * 16u;\n"
     "        for (uint i = lane; i < 1024u; i += 256u) {\n"
     "            uint r = i / 16u;\n"
     "            uint c = i % 16u;\n"
     "            uint arow = tile_row + r;\n"
     "            uint acol = k_base + c;\n"
     "            As[r][c] = (arow < M && acol < K) ? A[arow * K + acol] : 0.0f;\n"
     "        }\n"
     "        for (uint i = lane; i < 1024u; i += 256u) {\n"
     "            uint r = i / 64u;\n"
     "            uint c = i % 64u;\n"
     "            uint brow = k_base + r;\n"
     "            uint bcol = tile_col + c;\n"
     "            Bs[r][c] = (brow < K && bcol < N) ? B[brow * N + bcol] : 0.0f;\n"
     "        }\n"
     "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
     "        for (uint kk = 0; kk < 16u; kk++) {\n"
     "            float a[4];\n"
     "            float b[4];\n"
     "            for (uint r = 0; r < 4u; r++) { a[r] = As[r0 + r][kk]; }\n"
     "            for (uint c = 0; c < 4u; c++) { b[c] = Bs[kk][c0 + c]; }\n"
     "            for (uint r = 0; r < 4u; r++) { for (uint c = 0; c < 4u; c++) { acc[r][c] += a[r] * b[c]; } }\n"
     "        }\n"
     "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
     "    }\n"
     "    for (uint r = 0; r < 4u; r++) {\n"
     "        uint orow = tile_row + r0 + r;\n"
     "        if (orow >= M) { continue; }\n"
     "        for (uint c = 0; c < 4u; c++) {\n"
     "            uint ocol = tile_col + c0 + c;\n"
     "            if (ocol < N) { C[orow * N + ocol] = acc[r][c]; }\n"
     "        }\n"
     "    }\n"
     "}\n";

typedef struct {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLComputePipelineState> vec_add;
    id<MTLComputePipelineState> matmul;
    int ready;
    char device_name[128];
    uint64_t vram_mb;
} jx_metal_ctx;

static jx_metal_ctx g_metal;
static int g_metal_tried = 0;

static int metal_init(void) {
    if (g_metal_tried) return g_metal.ready ? JX_GPU_OK : JX_GPU_ERR_DEVICE;
    g_metal_tried = 1;
    g_metal.device = nil;
    g_metal.queue = nil;
    g_metal.vec_add = nil;
    g_metal.matmul = nil;
    g_metal.ready = 0;
    g_metal.device_name[0] = '\0';
    g_metal.vram_mb = 0;

    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (dev == nil) return JX_GPU_ERR_DEVICE;
        id<MTLCommandQueue> q = [dev newCommandQueue];
        if (q == nil) return JX_GPU_ERR_DEVICE;

        NSError *err = nil;
        MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
        id<MTLLibrary> lib = [dev newLibraryWithSource:kJXMetalSource options:opts error:&err];
        if (lib == nil) {
            if (err != nil) fprintf(stderr, "metal library: %s\n", [[err localizedDescription] UTF8String]);
            return JX_GPU_ERR_BACKEND;
        }
        id<MTLFunction> fadd = [lib newFunctionWithName:@"jx_vec_add"];
        id<MTLFunction> fmm = [lib newFunctionWithName:@"jx_matmul_f32"];
        if (fadd == nil || fmm == nil) return JX_GPU_ERR_BACKEND;

        err = nil;
        id<MTLComputePipelineState> padd = [dev newComputePipelineStateWithFunction:fadd error:&err];
        if (padd == nil) return JX_GPU_ERR_BACKEND;
        err = nil;
        id<MTLComputePipelineState> pmm = [dev newComputePipelineStateWithFunction:fmm error:&err];
        if (pmm == nil) return JX_GPU_ERR_BACKEND;

        g_metal.device = dev;
        g_metal.queue = q;
        g_metal.vec_add = padd;
        g_metal.matmul = pmm;
        const char *name = [[dev name] UTF8String];
        jx_gpu_copy_name(g_metal.device_name, sizeof(g_metal.device_name), name ? name : "Apple GPU");
        uint64_t bytes = (uint64_t)[dev recommendedMaxWorkingSetSize];
        g_metal.vram_mb = bytes / (1024ull * 1024ull);
        g_metal.ready = 1;
    }
    return JX_GPU_OK;
}

static int metal_finish(id<MTLCommandBuffer> cb) {
    if (cb == nil) return JX_GPU_ERR_BACKEND;
    [cb commit];
    [cb waitUntilCompleted];
    if ([cb status] == MTLCommandBufferStatusError) {
        NSError *err = [cb error];
        if (err != nil) fprintf(stderr, "metal command: %s\n", [[err localizedDescription] UTF8String]);
        return JX_GPU_ERR_BACKEND;
    }
    return JX_GPU_OK;
}

const char *jx_gpu_strerror(int code) {
    return jx_gpu_strerror_impl(code);
}

int jx_gpu_info(jx_gpu_info_t *out) {
    if (out == NULL) return JX_GPU_ERR_NULL;
    memset(out, 0, sizeof(*out));
    if (metal_init() != JX_GPU_OK) {
        jx_gpu_copy_name(out->backend, sizeof(out->backend), "cpu-fallback");
        jx_gpu_copy_name(out->device, sizeof(out->device), "host-cpu");
        out->available = 0;
        return JX_GPU_OK;
    }
    jx_gpu_copy_name(out->backend, sizeof(out->backend), "metal");
    jx_gpu_copy_name(out->device, sizeof(out->device), g_metal.device_name);
    out->vram_mb = g_metal.vram_mb;
    out->available = 1;
    return JX_GPU_OK;
}

int jx_gpu_vec_add_f32(const float *A, const float *B, float *C, size_t n) {
    int empty = 0;
    int rc = jx_gpu_check_vec_add(A, B, C, n, &empty);
    if (rc != JX_GPU_OK) return rc;
    if (empty) return JX_GPU_OK;
    if (metal_init() != JX_GPU_OK) return jx_gpu_cpu_vec_add_f32(A, B, C, n);

    @autoreleasepool {
        size_t bytes = n * sizeof(float);
        id<MTLBuffer> ba = [g_metal.device newBufferWithBytes:A length:bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bb = [g_metal.device newBufferWithBytes:B length:bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> bc = [g_metal.device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        if (ba == nil || bb == nil || bc == nil) return JX_GPU_ERR_BACKEND;

        uint32_t nn = (uint32_t)n;
        id<MTLCommandBuffer> cb = [g_metal.queue commandBuffer];
        if (cb == nil) return JX_GPU_ERR_BACKEND;
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) return JX_GPU_ERR_BACKEND;
        [enc setComputePipelineState:g_metal.vec_add];
        [enc setBuffer:ba offset:0 atIndex:0];
        [enc setBuffer:bb offset:0 atIndex:1];
        [enc setBuffer:bc offset:0 atIndex:2];
        [enc setBytes:&nn length:sizeof(nn) atIndex:3];

        NSUInteger tg = g_metal.vec_add.maxTotalThreadsPerThreadgroup;
        if (tg > 256) tg = 256;
        if (tg < 1) tg = 1;
        MTLSize threads = MTLSizeMake((NSUInteger)n, 1, 1);
        MTLSize group = MTLSizeMake(tg, 1, 1);
        [enc dispatchThreads:threads threadsPerThreadgroup:group];
        [enc endEncoding];
        rc = metal_finish(cb);
        if (rc != JX_GPU_OK) return rc;
        memcpy(C, [bc contents], bytes);
    }
    return JX_GPU_OK;
}

int jx_gpu_matmul_f32(const float *A, const float *B, float *C, int M, int N, int K) {
    size_t na = 0, nb = 0, nc = 0;
    int empty = 0;
    int rc = jx_gpu_check_matmul(A, B, C, M, N, K, &na, &nb, &nc, &empty);
    if (rc != JX_GPU_OK) return rc;
    if (empty) return JX_GPU_OK;
    if (metal_init() != JX_GPU_OK) return jx_gpu_cpu_matmul_f32(A, B, C, M, N, K);

    @autoreleasepool {
        id<MTLBuffer> ba = [g_metal.device newBufferWithBytes:A length:na * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bb = [g_metal.device newBufferWithBytes:B length:nb * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bc = [g_metal.device newBufferWithLength:nc * sizeof(float) options:MTLResourceStorageModeShared];
        if (ba == nil || bb == nil || bc == nil) return JX_GPU_ERR_BACKEND;

        uint32_t dims[4] = {(uint32_t)M, (uint32_t)N, (uint32_t)K, 0};
        id<MTLCommandBuffer> cb = [g_metal.queue commandBuffer];
        if (cb == nil) return JX_GPU_ERR_BACKEND;
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) return JX_GPU_ERR_BACKEND;
        [enc setComputePipelineState:g_metal.matmul];
        [enc setBuffer:ba offset:0 atIndex:0];
        [enc setBuffer:bb offset:0 atIndex:1];
        [enc setBuffer:bc offset:0 atIndex:2];
        [enc setBytes:dims length:sizeof(dims) atIndex:3];

        NSUInteger gx = ((NSUInteger)N + 63u) / 64u;
        NSUInteger gy = ((NSUInteger)M + 63u) / 64u;
        MTLSize groups = MTLSizeMake(gx, gy, 1);
        MTLSize group = MTLSizeMake(16, 16, 1);
        [enc dispatchThreadgroups:groups threadsPerThreadgroup:group];
        [enc endEncoding];
        rc = metal_finish(cb);
        if (rc != JX_GPU_OK) return rc;
        memcpy(C, [bc contents], nc * sizeof(float));
    }
    return JX_GPU_OK;
}
