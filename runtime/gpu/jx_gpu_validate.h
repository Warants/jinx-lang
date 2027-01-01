/* SPDX-License-Identifier: MIT OR Apache-2.0 */
/* Copyright (c) 2026-2027 Fedor Breugem (War Ants) */
/* JNX runtime exception: programs produced by the jinx compiler that contain or link */
/* this runtime code may be distributed under any terms without including the JNX */
/* license text or notice. See RUNTIME-EXCEPTION.md. */

/* jx_gpu_validate.h — gedeelde, inline veiligheidscontroles voor alle backends. */
#ifndef JX_GPU_VALIDATE_H
#define JX_GPU_VALIDATE_H

#include "jx_gpu.h"
#include <stdint.h>

static inline const char *jx_gpu_strerror_impl(int code) {
    switch (code) {
    case JX_GPU_OK: return "ok";
    case JX_GPU_ERR_NULL: return "NULL-pointer";
    case JX_GPU_ERR_DIM: return "ongeldige afmeting";
    case JX_GPU_ERR_OVERFLOW: return "size_t-overflow";
    case JX_GPU_ERR_DEVICE: return "geen GPU-apparaat";
    case JX_GPU_ERR_BACKEND: return "backendfout";
    case JX_GPU_ERR_LIMIT: return "afmeting boven limiet";
    default: return "onbekende fout";
    }
}

static inline int jx_gpu_mul_size(size_t a, size_t b, size_t *out) {
    if (out == NULL) return JX_GPU_ERR_NULL;
    if (a != 0 && b > SIZE_MAX / a) return JX_GPU_ERR_OVERFLOW;
    *out = a * b;
    return JX_GPU_OK;
}

/* Controleert matmul-argumenten. Bij succes staan de elementaantallen in *na, *nb, *nc.
   Lege operatie (een dimensie 0) zet *empty op 1. */
static inline int jx_gpu_check_matmul(const float *A, const float *B, float *C,
                                      int M, int N, int K,
                                      size_t *na, size_t *nb, size_t *nc, int *empty) {
    size_t m, n, k, mk, kn, mn, bytes;
    int rc;
    if (na == NULL || nb == NULL || nc == NULL || empty == NULL) return JX_GPU_ERR_NULL;
    *na = *nb = *nc = 0;
    *empty = 0;
    if (M < 0 || N < 0 || K < 0) return JX_GPU_ERR_DIM;
    if (M > JX_GPU_MAX_DIM || N > JX_GPU_MAX_DIM || K > JX_GPU_MAX_DIM) return JX_GPU_ERR_LIMIT;
    if (M == 0 || N == 0 || K == 0) {
        *empty = 1;
        return JX_GPU_OK;
    }
    if (A == NULL || B == NULL || C == NULL) return JX_GPU_ERR_NULL;
    m = (size_t)M;
    n = (size_t)N;
    k = (size_t)K;
    rc = jx_gpu_mul_size(m, k, &mk);
    if (rc != JX_GPU_OK) return rc;
    rc = jx_gpu_mul_size(k, n, &kn);
    if (rc != JX_GPU_OK) return rc;
    rc = jx_gpu_mul_size(m, n, &mn);
    if (rc != JX_GPU_OK) return rc;
    rc = jx_gpu_mul_size(mk, sizeof(float), &bytes);
    if (rc != JX_GPU_OK) return rc;
    rc = jx_gpu_mul_size(kn, sizeof(float), &bytes);
    if (rc != JX_GPU_OK) return rc;
    rc = jx_gpu_mul_size(mn, sizeof(float), &bytes);
    if (rc != JX_GPU_OK) return rc;
    *na = mk;
    *nb = kn;
    *nc = mn;
    return JX_GPU_OK;
}

static inline int jx_gpu_check_vec_add(const float *A, const float *B, float *C, size_t n, int *empty) {
    size_t bytes;
    if (empty == NULL) return JX_GPU_ERR_NULL;
    *empty = 0;
    if (n == 0) {
        *empty = 1;
        return JX_GPU_OK;
    }
    if (A == NULL || B == NULL || C == NULL) return JX_GPU_ERR_NULL;
    if (n > SIZE_MAX / sizeof(float)) return JX_GPU_ERR_OVERFLOW;
    bytes = n * sizeof(float);
    (void)bytes;
    /* Kernel-indexen zijn 32-bit; weiger grotere vectoren in plaats van af te kappen. */
    if (n > (size_t)UINT32_MAX) return JX_GPU_ERR_LIMIT;
    return JX_GPU_OK;
}

static inline void jx_gpu_copy_name(char *dst, size_t dst_len, const char *src) {
    size_t i = 0;
    if (dst == NULL || dst_len == 0) return;
    if (src == NULL) src = "";
    while (src[i] != '\0' && i + 1 < dst_len) {
        dst[i] = src[i];
        i++;
    }
    dst[i] = '\0';
}

#endif
