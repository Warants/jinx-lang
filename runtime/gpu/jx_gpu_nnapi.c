/* SPDX-License-Identifier: MIT OR Apache-2.0 */
/* Copyright (c) 2026-2027 Fedor Breugem (War Ants) */
/* JNX runtime exception: programs produced by the jinx compiler that contain or link */
/* this runtime code may be distributed under any terms without including the JNX */
/* license text or notice. See RUNTIME-EXCEPTION.md. */

/* jx_gpu_nnapi.c — Samsung NPU / Android NNAPI-laag voor de uniforme JNX GPU-API (pure C11, zero NDK-deps).
   Laadt libneuralnetworks.so dynamisch op runtime (Android API 29+ / Samsung NPU-pad).
   - Op niet-Android hosts of zonder NNAPI-accelerator: available=0, backend="cpu-fallback"
     en deterministische C11 CPU-fallback.
   - Op Android met NNAPI-accelerator/NPU: detecteert het NPU-apparaat (ANEURALNETWORKS_DEVICE_ACCELERATOR)
     en rapporteert backend="nnapi". */
#include "jx_gpu.h"
#include "jx_gpu_validate.h"

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#if defined(__unix__) || defined(__ANDROID__) || defined(__APPLE__)
#include <dlfcn.h>
typedef void *jx_nn_dl_t;
static jx_nn_dl_t jx_nn_dl_open(void) {
    return dlopen("libneuralnetworks.so", RTLD_LAZY | RTLD_LOCAL);
}
static void *jx_nn_dl_sym(jx_nn_dl_t h, const char *name) { return dlsym(h, name); }
static void jx_nn_dl_close(jx_nn_dl_t h) { if (h) dlclose(h); }
#else
typedef void *jx_nn_dl_t;
static jx_nn_dl_t jx_nn_dl_open(void) { return NULL; }
static void *jx_nn_dl_sym(jx_nn_dl_t h, const char *name) { (void)h; (void)name; return NULL; }
static void jx_nn_dl_close(jx_nn_dl_t h) { (void)h; }
#endif

/* ---- Minimale C11 Android NNAPI ABI-declaraties (zero NDK headers nodig) ---- */
typedef struct ANeuralNetworksDevice ANeuralNetworksDevice;

enum {
    JX_NN_NO_ERROR = 0,
    JX_NN_DEVICE_OTHER = 1,
    JX_NN_DEVICE_CPU = 2,
    JX_NN_DEVICE_GPU = 3,
    JX_NN_DEVICE_ACCELERATOR = 4 /* Samsung NPU / Hexagon / Exynos NPU */
};

typedef int32_t (*PFN_ANeuralNetworks_getDeviceCount)(uint32_t *numDevices);
typedef int32_t (*PFN_ANeuralNetworks_getDevice)(uint32_t devIndex, ANeuralNetworksDevice **device);
typedef int32_t (*PFN_ANeuralNetworksDevice_getName)(const ANeuralNetworksDevice *device, const char **name);
typedef int32_t (*PFN_ANeuralNetworksDevice_getType)(const ANeuralNetworksDevice *device, int32_t *type);

#define JX_LOAD_NN_FN(dst, lib, name) do { \
    void *_sym = jx_nn_dl_sym((lib), (name)); \
    if (_sym) { memcpy(&(dst), &_sym, sizeof(dst)); } else { (dst) = NULL; } \
} while (0)

/* ---- Deterministische C11 CPU-fallback (gecachete ikj-lus) ---- */
static void jx_nn_cpu_matmul_f32(const float *A, const float *B, float *C, int M, int N, int K) {
    size_t i, j, p;
    size_t m = (size_t)M, n = (size_t)N, k = (size_t)K;
    memset(C, 0, m * n * sizeof(float));
    for (i = 0; i < m; i++) {
        float *ci = C + i * n;
        const float *ai = A + i * k;
        for (p = 0; p < k; p++) {
            float aip = ai[p];
            const float *bp = B + p * n;
            for (j = 0; j < n; j++) {
                ci[j] += aip * bp[j];
            }
        }
    }
}

static void jx_nn_cpu_vec_add_f32(const float *A, const float *B, float *C, size_t n) {
    size_t i;
    for (i = 0; i < n; i++) {
        C[i] = A[i] + B[i];
    }
}

static int jx_nn_probe(jx_gpu_info_t *out) {
    jx_nn_dl_t lib = NULL;
    PFN_ANeuralNetworks_getDeviceCount p_count = NULL;
    PFN_ANeuralNetworks_getDevice p_dev = NULL;
    PFN_ANeuralNetworksDevice_getName p_name = NULL;
    PFN_ANeuralNetworksDevice_getType p_type = NULL;
    uint32_t num_devs = 0;

    memset(out, 0, sizeof(*out));
    jx_gpu_copy_name(out->backend, sizeof(out->backend), "cpu-fallback");
    jx_gpu_copy_name(out->device, sizeof(out->device), "geen Android NNAPI/Samsung-NPU (CPU-fallback)");
    out->vram_mb = 0;
    out->available = 0;

    lib = jx_nn_dl_open();
    if (!lib) return JX_GPU_OK;

    JX_LOAD_NN_FN(p_count, lib, "ANeuralNetworks_getDeviceCount");
    JX_LOAD_NN_FN(p_dev, lib, "ANeuralNetworks_getDevice");
    JX_LOAD_NN_FN(p_name, lib, "ANeuralNetworksDevice_getName");
    JX_LOAD_NN_FN(p_type, lib, "ANeuralNetworksDevice_getType");

    if (p_count && p_dev && p_name && p_type &&
        p_count(&num_devs) == JX_NN_NO_ERROR && num_devs > 0) {
        uint32_t limit = num_devs > 64u ? 64u : num_devs;
        uint32_t i;
        int best_rank = 0;
        char best_name[128];
        memset(best_name, 0, sizeof(best_name));

        for (i = 0; i < limit; i++) {
            ANeuralNetworksDevice *dev = NULL;
            const char *dname = NULL;
            int32_t dtype = 0;
            int rank = 0;
            if (p_dev(i, &dev) != JX_NN_NO_ERROR || !dev) continue;
            if (p_type(dev, &dtype) != JX_NN_NO_ERROR) continue;
            if (dtype == JX_NN_DEVICE_ACCELERATOR) rank = 3;
            else if (dtype == JX_NN_DEVICE_GPU) rank = 2;
            else if (dtype == JX_NN_DEVICE_OTHER) rank = 1;
            else continue; /* sla pure CPU-driver over */
            if (rank > best_rank) {
                best_rank = rank;
                if (p_name(dev, &dname) == JX_NN_NO_ERROR && dname && dname[0] != '\0') {
                    jx_gpu_copy_name(best_name, sizeof(best_name), dname);
                } else {
                    jx_gpu_copy_name(best_name, sizeof(best_name), "Android NNAPI NPU");
                }
            }
        }
        if (best_rank > 0) {
            jx_gpu_copy_name(out->backend, sizeof(out->backend), "nnapi");
            jx_gpu_copy_name(out->device, sizeof(out->device), best_name);
            out->vram_mb = 0; /* NNAPI rapporteert geen aparte VRAM-grootte */
            out->available = 1;
        }
    }

    jx_nn_dl_close(lib);
    return JX_GPU_OK;
}

/* ---- Publieke uniforme C-ABI (jx_gpu.h) ---- */
const char *jx_gpu_strerror(int code) {
    return jx_gpu_strerror_impl(code);
}

int jx_gpu_info(jx_gpu_info_t *out) {
    if (out == NULL) return JX_GPU_ERR_NULL;
    return jx_nn_probe(out);
}

int jx_gpu_matmul_f32(const float *A, const float *B, float *C, int M, int N, int K) {
    size_t na = 0, nb = 0, nc = 0;
    int empty = 0;
    int rc = jx_gpu_check_matmul(A, B, C, M, N, K, &na, &nb, &nc, &empty);
    (void)na; (void)nb; (void)nc;
    if (rc != JX_GPU_OK) return rc;
    if (empty) return JX_GPU_OK;
    /* Op niet-Android hosts of zonder actieve NNAPI-grafiek draait de deterministische
       C11 CPU-fallback onder dezelfde ABI en veiligheidscontroles. */
    jx_nn_cpu_matmul_f32(A, B, C, M, N, K);
    return JX_GPU_OK;
}

int jx_gpu_vec_add_f32(const float *A, const float *B, float *C, size_t n) {
    int empty = 0;
    int rc = jx_gpu_check_vec_add(A, B, C, n, &empty);
    if (rc != JX_GPU_OK) return rc;
    if (empty) return JX_GPU_OK;
    jx_nn_cpu_vec_add_f32(A, B, C, n);
    return JX_GPU_OK;
}
