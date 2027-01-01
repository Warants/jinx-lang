/* SPDX-License-Identifier: MIT OR Apache-2.0 */
/* Copyright (c) 2026-2027 Fedor Breugem (War Ants) */
/* JNX runtime exception: programs produced by the jinx compiler that contain or link */
/* this runtime code may be distributed under any terms without including the JNX */
/* license text or notice. See RUNTIME-EXCEPTION.md. */

/* jx_gpu.h — uniforme, zero-dependency GPU-API voor JNX (pure C-ABI).
   Backends: "metal" (Apple Silicon), "cuda" (NVIDIA), "cpu-fallback".
   Matrices zijn row-major float32:
     A is M x K, B is K x N, C is M x N, C = A * B.
   Alle publieke functies controleren NULL, negatieve afmetingen en size_t-overflow
   voordat er geheugen wordt gelezen of geschreven. */
#ifndef JX_GPU_H
#define JX_GPU_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum {
    JX_GPU_OK = 0,
    JX_GPU_ERR_NULL = 1,       /* verplichte pointer is NULL */
    JX_GPU_ERR_DIM = 2,        /* negatieve of ongeldige afmeting */
    JX_GPU_ERR_OVERFLOW = 3,   /* elementtelling of bytetelling loopt over */
    JX_GPU_ERR_DEVICE = 4,     /* geen bruikbaar GPU-apparaat */
    JX_GPU_ERR_BACKEND = 5,    /* compileren, alloceren of uitvoeren mislukt */
    JX_GPU_ERR_LIMIT = 6       /* afmeting boven de veiligheidslimiet */
};

/* Bovengrens per dimensie, zodat indexberekeningen binnen 32-bit kernels blijven
   en host-buffers niet ongemerkt gigantisch worden geclaimd. */
#define JX_GPU_MAX_DIM 65536

typedef struct {
    char backend[32];     /* "metal", "cuda" of "cpu-fallback" */
    char device[128];     /* apparaatnaam */
    uint64_t vram_mb;     /* beschikbaar geheugen in MiB; 0 als onbekend */
    int available;        /* 1 als deze backend echt rekent, anders 0 */
} jx_gpu_info_t;

const char *jx_gpu_strerror(int code);

/* Vult *out. Geeft JX_GPU_OK of JX_GPU_ERR_NULL. */
int jx_gpu_info(jx_gpu_info_t *out);

/* C = A * B. A: M*K, B: K*N, C: M*N floats, row-major.
   M, N of K gelijk aan 0 is een lege operatie (pointers mogen dan NULL zijn). */
int jx_gpu_matmul_f32(const float *A, const float *B, float *C, int M, int N, int K);

/* C[i] = A[i] + B[i] voor i in [0, n). n == 0 is een lege operatie. */
int jx_gpu_vec_add_f32(const float *A, const float *B, float *C, size_t n);

#ifdef __cplusplus
}
#endif

#endif
