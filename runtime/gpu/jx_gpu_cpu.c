/* SPDX-License-Identifier: MIT OR Apache-2.0 */
/* Copyright (c) 2026-2027 Fedor Breugem (War Ants) */
/* JNX runtime exception: programs produced by the jinx compiler that contain or link */
/* this runtime code may be distributed under any terms without including the JNX */
/* license text or notice. See RUNTIME-EXCEPTION.md. */

/* jx_gpu_cpu.c — CPU-fallback voor de uniforme JNX GPU-API (pure C11, zero-dep).
   Publieke symbolen alleen als JX_GPU_INTERNAL_ONLY niet is gezet, zodat Metal/CUDA
   dezelfde CPU-kernels als referentie kunnen meelinken. */
#include "jx_gpu.h"
#include "jx_gpu_validate.h"

#include <stdio.h>
#include <string.h>

const char *jx_gpu_cpu_strerror(int code) {
    return jx_gpu_strerror_impl(code);
}

int jx_gpu_cpu_matmul_f32(const float *A, const float *B, float *C, int M, int N, int K) {
    size_t na = 0, nb = 0, nc = 0;
    int empty = 0;
    int rc = jx_gpu_check_matmul(A, B, C, M, N, K, &na, &nb, &nc, &empty);
    int i, j, p;
    (void)na;
    (void)nb;
    if (rc != JX_GPU_OK) return rc;
    if (empty) return JX_GPU_OK;

    /* Geblokkeerde i-k-j zodat B en C cache-vriendelijk worden gelezen. */
    for (i = 0; i < M; i++) {
        float *crow = C + (size_t)i * (size_t)N;
        for (j = 0; j < N; j++) crow[j] = 0.0f;
        for (p = 0; p < K; p++) {
            float a = A[(size_t)i * (size_t)K + (size_t)p];
            const float *brow = B + (size_t)p * (size_t)N;
            for (j = 0; j < N; j++) crow[j] += a * brow[j];
        }
    }
    return JX_GPU_OK;
}

int jx_gpu_cpu_vec_add_f32(const float *A, const float *B, float *C, size_t n) {
    int empty = 0;
    int rc = jx_gpu_check_vec_add(A, B, C, n, &empty);
    size_t i;
    if (rc != JX_GPU_OK) return rc;
    if (empty) return JX_GPU_OK;
    for (i = 0; i < n; i++) C[i] = A[i] + B[i];
    return JX_GPU_OK;
}

int jx_gpu_cpu_info(jx_gpu_info_t *out) {
    if (out == NULL) return JX_GPU_ERR_NULL;
    memset(out, 0, sizeof(*out));
    jx_gpu_copy_name(out->backend, sizeof(out->backend), "cpu-fallback");
    jx_gpu_copy_name(out->device, sizeof(out->device), "host-cpu");
    out->vram_mb = 0;
    out->available = 1;
    return JX_GPU_OK;
}

#ifndef JX_GPU_INTERNAL_ONLY

const char *jx_gpu_strerror(int code) {
    return jx_gpu_cpu_strerror(code);
}

int jx_gpu_info(jx_gpu_info_t *out) {
    return jx_gpu_cpu_info(out);
}

int jx_gpu_matmul_f32(const float *A, const float *B, float *C, int M, int N, int K) {
    return jx_gpu_cpu_matmul_f32(A, B, C, M, N, K);
}

int jx_gpu_vec_add_f32(const float *A, const float *B, float *C, size_t n) {
    return jx_gpu_cpu_vec_add_f32(A, B, C, n);
}

#endif
