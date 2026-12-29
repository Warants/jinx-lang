#define _POSIX_C_SOURCE 200809L
/* bench_gpu.c — test- en benchmarkrunner voor de JNX GPU-API.
   Meet de volledige publieke aanroep (inclusief bufferkopieën), vergelijkt met een
   onafhankelijke CPU-referentie en controleert NULL-, dimensie- en overflow-fouten. */
#include "jx_gpu.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
static double now_ms(void) {
    LARGE_INTEGER freq, cnt;
    QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&cnt);
    return (double)cnt.QuadPart * 1000.0 / (double)freq.QuadPart;
}
#else
#include <time.h>
static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1e6;
}
#endif

static int cmp_double(const void *a, const void *b) {
    double da = *(const double *)a;
    double db = *(const double *)b;
    return (da > db) - (da < db);
}

static void ref_matmul(const float *A, const float *B, float *C, int M, int N, int K) {
    int i, j, p;
    for (i = 0; i < M; i++) {
        for (j = 0; j < N; j++) {
            double acc = 0.0;
            for (p = 0; p < K; p++) {
                acc += (double)A[(size_t)i * (size_t)K + (size_t)p] *
                       (double)B[(size_t)p * (size_t)N + (size_t)j];
            }
            C[(size_t)i * (size_t)N + (size_t)j] = (float)acc;
        }
    }
}

static float max_abs_err(const float *got, const float *ref, size_t n) {
    float m = 0.0f;
    size_t i;
    for (i = 0; i < n; i++) {
        float d = fabsf(got[i] - ref[i]);
        if (d > m) m = d;
    }
    return m;
}

static void fill(float *x, size_t n, unsigned seed) {
    size_t i;
    for (i = 0; i < n; i++) {
        seed = seed * 1664525u + 1013904223u;
        x[i] = ((float)(seed >> 8) / 16777216.0f) * 2.0f - 1.0f;
    }
}

static int failures = 0;

static void expect_rc(const char *name, int got, int want) {
    if (got != want) {
        printf("FAIL %s: kreeg %d (%s), verwacht %d (%s)\n",
               name, got, jx_gpu_strerror(got), want, jx_gpu_strerror(want));
        failures++;
    } else {
        printf("PASS %s\n", name);
    }
}

static int safety_tests(void) {
    float a[4] = {1, 2, 3, 4};
    float b[4] = {5, 6, 7, 8};
    float c[4] = {0, 0, 0, 0};
    jx_gpu_info_t info;
    expect_rc("info NULL", jx_gpu_info(NULL), JX_GPU_ERR_NULL);
    expect_rc("info ok", jx_gpu_info(&info), JX_GPU_OK);
    printf("INFO backend=%s device=%s vram_mb=%llu available=%d\n",
           info.backend, info.device, (unsigned long long)info.vram_mb, info.available);

    expect_rc("matmul NULL A", jx_gpu_matmul_f32(NULL, b, c, 2, 2, 2), JX_GPU_ERR_NULL);
    expect_rc("matmul NULL B", jx_gpu_matmul_f32(a, NULL, c, 2, 2, 2), JX_GPU_ERR_NULL);
    expect_rc("matmul NULL C", jx_gpu_matmul_f32(a, b, NULL, 2, 2, 2), JX_GPU_ERR_NULL);
    expect_rc("matmul negatief", jx_gpu_matmul_f32(a, b, c, -1, 2, 2), JX_GPU_ERR_DIM);
    expect_rc("matmul limiet", jx_gpu_matmul_f32(a, b, c, JX_GPU_MAX_DIM + 1, 1, 1), JX_GPU_ERR_LIMIT);
    expect_rc("matmul leeg", jx_gpu_matmul_f32(NULL, NULL, NULL, 0, 4, 4), JX_GPU_OK);
    expect_rc("vec NULL", jx_gpu_vec_add_f32(NULL, b, c, 4), JX_GPU_ERR_NULL);
    expect_rc("vec leeg", jx_gpu_vec_add_f32(NULL, NULL, NULL, 0), JX_GPU_OK);

    /* Kleine bekende matmul: [[1,2],[3,4]] * [[5,6],[7,8]] = [[19,22],[43,50]] */
    {
        float A[4] = {1, 2, 3, 4};
        float B[4] = {5, 6, 7, 8};
        float C[4] = {0, 0, 0, 0};
        int rc = jx_gpu_matmul_f32(A, B, C, 2, 2, 2);
        if (rc != JX_GPU_OK || fabsf(C[0] - 19) > 1e-5f || fabsf(C[1] - 22) > 1e-5f ||
            fabsf(C[2] - 43) > 1e-5f || fabsf(C[3] - 50) > 1e-5f) {
            printf("FAIL kleine matmul rc=%d C=[%g %g %g %g]\n", rc, C[0], C[1], C[2], C[3]);
            failures++;
        } else {
            printf("PASS kleine matmul\n");
        }
    }
    {
        float A[4] = {1, 2, 3, 4};
        float B[4] = {5, 6, 7, 8};
        float C[4] = {0, 0, 0, 0};
        int rc = jx_gpu_vec_add_f32(A, B, C, 4);
        if (rc != JX_GPU_OK || C[0] != 6 || C[1] != 8 || C[2] != 10 || C[3] != 12) {
            printf("FAIL kleine vec_add rc=%d\n", rc);
            failures++;
        } else {
            printf("PASS kleine vec_add\n");
        }
    }
    /* Niet-vierkant en niet-veelvoud van 16, zodat tegelranden worden geraakt. */
    {
        int M = 17, N = 19, K = 23;
        size_t na = (size_t)M * (size_t)K, nb = (size_t)K * (size_t)N, nc = (size_t)M * (size_t)N;
        float *A = (float *)malloc(na * sizeof(float));
        float *B = (float *)malloc(nb * sizeof(float));
        float *C = (float *)malloc(nc * sizeof(float));
        float *R = (float *)malloc(nc * sizeof(float));
        float err;
        int rc;
        if (!A || !B || !C || !R) {
            printf("FAIL alloc randgeval\n");
            failures++;
        } else {
            fill(A, na, 1);
            fill(B, nb, 2);
            rc = jx_gpu_matmul_f32(A, B, C, M, N, K);
            ref_matmul(A, B, R, M, N, K);
            err = max_abs_err(C, R, nc);
            if (rc != JX_GPU_OK || err > 1e-3f) {
                printf("FAIL rand 17x19x23 rc=%d max_abs_err=%g\n", rc, err);
                failures++;
            } else {
                printf("PASS rand 17x19x23 max_abs_err=%.9g\n", err);
            }
        }
        free(A); free(B); free(C); free(R);
    }
    return failures;
}

static int bench_matmul(int n, int warmup, int iters) {
    size_t elems = (size_t)n * (size_t)n;
    float *A = (float *)malloc(elems * sizeof(float));
    float *B = (float *)malloc(elems * sizeof(float));
    float *C = (float *)malloc(elems * sizeof(float));
    float *R = (float *)malloc(elems * sizeof(float));
    double *times = (double *)malloc((size_t)iters * sizeof(double));
    int i, rc;
    float err;
    double median, gflops;
    if (!A || !B || !C || !R || !times) {
        printf("FAIL alloc matmul %d\n", n);
        free(A); free(B); free(C); free(R); free(times);
        return 1;
    }
    fill(A, elems, 7u + (unsigned)n);
    fill(B, elems, 11u + (unsigned)n);
    for (i = 0; i < warmup; i++) {
        rc = jx_gpu_matmul_f32(A, B, C, n, n, n);
        if (rc != JX_GPU_OK) {
            printf("FAIL warmup matmul %d rc=%d %s\n", n, rc, jx_gpu_strerror(rc));
            free(A); free(B); free(C); free(R); free(times);
            return 1;
        }
    }
    for (i = 0; i < iters; i++) {
        double t0 = now_ms();
        rc = jx_gpu_matmul_f32(A, B, C, n, n, n);
        double t1 = now_ms();
        if (rc != JX_GPU_OK) {
            printf("FAIL matmul %d rc=%d %s\n", n, rc, jx_gpu_strerror(rc));
            free(A); free(B); free(C); free(R); free(times);
            return 1;
        }
        times[i] = t1 - t0;
    }
    qsort(times, (size_t)iters, sizeof(double), cmp_double);
    median = times[iters / 2];
    ref_matmul(A, B, R, n, n, n);
    err = max_abs_err(C, R, elems);
    gflops = (median > 0.0) ? (2.0 * (double)n * (double)n * (double)n) / (median * 1e6) : 0.0;
    printf("BENCH matmul_f32 %dx%d mediaan_ms=%.4f min_ms=%.4f max_ms=%.4f GFLOP/s=%.3f max_abs_err=%.9g iters=%d\n",
           n, n, median, times[0], times[iters - 1], gflops, err, iters);
    if (err > 1e-3f) {
        printf("FAIL matmul %d max_abs_err %.9g > 1e-3\n", n, err);
        free(A); free(B); free(C); free(R); free(times);
        return 1;
    }
    free(A); free(B); free(C); free(R); free(times);
    return 0;
}

static int bench_vec(size_t n, int warmup, int iters) {
    float *A = (float *)malloc(n * sizeof(float));
    float *B = (float *)malloc(n * sizeof(float));
    float *C = (float *)malloc(n * sizeof(float));
    double *times = (double *)malloc((size_t)iters * sizeof(double));
    size_t i;
    int k, rc;
    float err = 0.0f;
    double median;
    if (!A || !B || !C || !times) {
        printf("FAIL alloc vec\n");
        free(A); free(B); free(C); free(times);
        return 1;
    }
    fill(A, n, 3);
    fill(B, n, 5);
    for (k = 0; k < warmup; k++) {
        rc = jx_gpu_vec_add_f32(A, B, C, n);
        if (rc != JX_GPU_OK) {
            printf("FAIL warmup vec rc=%d\n", rc);
            free(A); free(B); free(C); free(times);
            return 1;
        }
    }
    for (k = 0; k < iters; k++) {
        double t0 = now_ms();
        rc = jx_gpu_vec_add_f32(A, B, C, n);
        double t1 = now_ms();
        if (rc != JX_GPU_OK) {
            printf("FAIL vec rc=%d\n", rc);
            free(A); free(B); free(C); free(times);
            return 1;
        }
        times[k] = t1 - t0;
    }
    for (i = 0; i < n; i++) {
        float d = fabsf(C[i] - (A[i] + B[i]));
        if (d > err) err = d;
    }
    qsort(times, (size_t)iters, sizeof(double), cmp_double);
    median = times[iters / 2];
    printf("BENCH vec_add_f32 n=%zu mediaan_ms=%.4f min_ms=%.4f max_ms=%.4f max_abs_err=%.9g iters=%d\n",
           n, median, times[0], times[iters - 1], err, iters);
    free(A); free(B); free(C); free(times);
    return err > 1e-6f ? 1 : 0;
}

int main(void) {
    int rc = 0;
    safety_tests();
    rc |= bench_matmul(512, 2, 7);
    rc |= bench_matmul(1024, 2, 5);
    rc |= bench_vec(1u << 20, 2, 7);
    if (failures) rc = 1;
    printf("RESULTAAT %s\n", rc == 0 ? "PASS" : "FAIL");
    return rc;
}
