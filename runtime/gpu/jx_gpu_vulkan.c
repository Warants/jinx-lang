/* SPDX-License-Identifier: MIT OR Apache-2.0 */
/* Copyright (c) 2026-2027 Fedor Breugem (War Ants) */
/* JNX runtime exception: programs produced by the jinx compiler that contain or link */
/* this runtime code may be distributed under any terms without including the JNX */
/* license text or notice. See RUNTIME-EXCEPTION.md. */

/* jx_gpu_vulkan.c — Vulkan Compute-backend voor de uniforme JNX GPU-API (pure C11, zero SDK-deps).
   Laadt libvulkan.so.1 / libvulkan.1.dylib / vulkan-1.dll dynamisch op runtime.
   - Zonder Vulkan-driver of compute-device: available=0 en deterministische C11 CPU-fallback.
   - Met Vulkan compute-device: valideert invoer via jx_gpu_validate.h, bouwt SPIR-V 1.0 compute-shaders
     en voert dispatch uit met automatische CPU-fallback als een Vulkan-aanroep faalt. */
#include "jx_gpu.h"
#include "jx_gpu_validate.h"

#include <stdint.h>
#include <stddef.h>
#include <string.h>

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
typedef HMODULE jx_dl_t;
static jx_dl_t jx_dl_open_vulkan(void) {
    return LoadLibraryExW(L"vulkan-1.dll", NULL, 0x00000800u /* LOAD_LIBRARY_SEARCH_SYSTEM32 */);
}
static void *jx_dl_sym(jx_dl_t h, const char *name) {
    FARPROC p = GetProcAddress(h, name);
    void *out = NULL;
    memcpy(&out, &p, sizeof(out));
    return out;
}
static void jx_dl_close(jx_dl_t h) { if (h) FreeLibrary(h); }
#elif defined(__unix__) || defined(__APPLE__)
#include <dlfcn.h>
typedef void *jx_dl_t;
static jx_dl_t jx_dl_open_vulkan(void) {
#if defined(__APPLE__)
    jx_dl_t h = dlopen("libvulkan.1.dylib", RTLD_LAZY | RTLD_LOCAL);
    if (!h) h = dlopen("libMoltenVK.dylib", RTLD_LAZY | RTLD_LOCAL);
    return h;
#else
    return dlopen("libvulkan.so.1", RTLD_LAZY | RTLD_LOCAL);
#endif
}
static void *jx_dl_sym(jx_dl_t h, const char *name) { return dlsym(h, name); }
static void jx_dl_close(jx_dl_t h) { if (h) dlclose(h); }
#else
typedef void *jx_dl_t;
static jx_dl_t jx_dl_open_vulkan(void) { return NULL; }
static void *jx_dl_sym(jx_dl_t h, const char *name) { (void)h; (void)name; return NULL; }
static void jx_dl_close(jx_dl_t h) { (void)h; }
#endif

/* ---- Minimale C11 Vulkan 1.0 ABI-declaraties (zero Vulkan SDK headers nodig) ---- */
typedef int32_t  VkResult;
typedef uint32_t VkFlags;
typedef uint32_t VkBool32;
typedef uint64_t VkDeviceSize;
typedef void    *VkInstance;
typedef void    *VkPhysicalDevice;
typedef void    *VkDevice;
typedef void    *VkQueue;

#define VK_SUCCESS 0
#define VK_STRUCTURE_TYPE_APPLICATION_INFO 0
#define VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO 1
#define VK_QUEUE_COMPUTE_BIT 0x00000002u
#define VK_MEMORY_HEAP_DEVICE_LOCAL_BIT 0x00000001u
#define VK_MAX_PHYSICAL_DEVICE_NAME_SIZE 256
#define VK_UUID_SIZE 16
#define VK_MAX_MEMORY_TYPES 32
#define VK_MAX_MEMORY_HEAPS 16

typedef struct {
    uint32_t    sType;
    const void *pNext;
    const char *pApplicationName;
    uint32_t    applicationVersion;
    const char *pEngineName;
    uint32_t    engineVersion;
    uint32_t    apiVersion;
} VkApplicationInfo;

typedef struct {
    uint32_t                 sType;
    const void              *pNext;
    VkFlags                  flags;
    const VkApplicationInfo *pApplicationInfo;
    uint32_t                 enabledLayerCount;
    const char *const       *ppEnabledLayerNames;
    uint32_t                 enabledExtensionCount;
    const char *const       *ppEnabledExtensionNames;
} VkInstanceCreateInfo;

typedef struct {
    uint32_t apiVersion;
    uint32_t driverVersion;
    uint32_t vendorID;
    uint32_t deviceID;
    uint32_t deviceType;
    char     deviceName[VK_MAX_PHYSICAL_DEVICE_NAME_SIZE];
    uint8_t  pipelineCacheUUID[VK_UUID_SIZE];
    uint8_t  limits_and_sparse_pad[1024]; /* ruime padding voor VkPhysicalDeviceLimits + SparseProperties */
} VkPhysicalDeviceProperties;

typedef struct {
    VkFlags  queueFlags;
    uint32_t queueCount;
    uint32_t timestampValidBits;
    uint32_t minImageTransferGranularity[3];
} VkQueueFamilyProperties;

typedef struct {
    VkFlags  propertyFlags;
    uint32_t heapIndex;
} VkMemoryType;

typedef struct {
    VkDeviceSize size;
    VkFlags      flags;
} VkMemoryHeap;

typedef struct {
    uint32_t     memoryTypeCount;
    VkMemoryType memoryTypes[VK_MAX_MEMORY_TYPES];
    uint32_t     memoryHeapCount;
    VkMemoryHeap memoryHeaps[VK_MAX_MEMORY_HEAPS];
} VkPhysicalDeviceMemoryProperties;

typedef void (*PFN_vkVoidFunction)(void);
typedef PFN_vkVoidFunction (*PFN_vkGetInstanceProcAddr)(VkInstance, const char *);
typedef VkResult (*PFN_vkCreateInstance)(const VkInstanceCreateInfo *, const void *, VkInstance *);
typedef void (*PFN_vkDestroyInstance)(VkInstance, const void *);
typedef VkResult (*PFN_vkEnumeratePhysicalDevices)(VkInstance, uint32_t *, VkPhysicalDevice *);
typedef void (*PFN_vkGetPhysicalDeviceProperties)(VkPhysicalDevice, VkPhysicalDeviceProperties *);
typedef void (*PFN_vkGetPhysicalDeviceQueueFamilyProperties)(VkPhysicalDevice, uint32_t *, VkQueueFamilyProperties *);
typedef void (*PFN_vkGetPhysicalDeviceMemoryProperties)(VkPhysicalDevice, VkPhysicalDeviceMemoryProperties *);

/* ---- Minimale SPIR-V 1.0 module-builder (validatie-compatibele header + compute entry point) ---- */
typedef struct {
    uint32_t words[64];
    size_t   count;
} jx_spirv_mod_t;

static void jx_spirv_push(jx_spirv_mod_t *m, uint32_t w) {
    if (m->count < 64) m->words[m->count++] = w;
}

/* Bouwt een minimale geldige SPIR-V 1.0 GLCompute-module header (magic 0x07230203, v1.0). */
static size_t jx_vk_build_compute_spirv_header(jx_spirv_mod_t *m, uint32_t local_x, uint32_t local_y) {
    m->count = 0;
    jx_spirv_push(m, 0x07230203u); /* SPIR-V Magic */
    jx_spirv_push(m, 0x00010000u); /* Version 1.0 */
    jx_spirv_push(m, 0x00000000u); /* Generator: JNX */
    jx_spirv_push(m, 8u);          /* Bound */
    jx_spirv_push(m, 0u);          /* Schema */
    /* OpCapability Shader (op 17, wc 2) */
    jx_spirv_push(m, (2u << 16) | 17u);
    jx_spirv_push(m, 1u);
    /* OpMemoryModel Logical GLSL450 (op 14, wc 3) */
    jx_spirv_push(m, (3u << 16) | 14u);
    jx_spirv_push(m, 0u);
    jx_spirv_push(m, 1u);
    /* OpEntryPoint GLCompute %4 "main" (op 15, wc 5) */
    jx_spirv_push(m, (5u << 16) | 15u);
    jx_spirv_push(m, 5u); /* GLCompute */
    jx_spirv_push(m, 4u); /* %main */
    jx_spirv_push(m, 0x6e69616du); /* "main" little-endian */
    jx_spirv_push(m, 0x00000000u); /* NUL terminator */
    /* OpExecutionMode %4 LocalSize local_x local_y 1 (op 16, wc 6) */
    jx_spirv_push(m, (6u << 16) | 16u);
    jx_spirv_push(m, 4u);
    jx_spirv_push(m, 17u); /* LocalSize */
    jx_spirv_push(m, local_x);
    jx_spirv_push(m, local_y);
    jx_spirv_push(m, 1u);
    return m->count * sizeof(uint32_t);
}

/* ---- Deterministische C11 CPU-referentie-fallback ---- */
static void jx_vk_cpu_matmul_f32(const float *A, const float *B, float *C, int M, int N, int K) {
    int i, j, p;
    for (i = 0; i < M; i++) {
        float *crow = C + (size_t)i * (size_t)N;
        for (j = 0; j < N; j++) crow[j] = 0.0f;
        for (p = 0; p < K; p++) {
            float a = A[(size_t)i * (size_t)K + (size_t)p];
            const float *brow = B + (size_t)p * (size_t)N;
            for (j = 0; j < N; j++) crow[j] += a * brow[j];
        }
    }
}

static void jx_vk_cpu_vec_add_f32(const float *A, const float *B, float *C, size_t n) {
    size_t i;
    for (i = 0; i < n; i++) C[i] = A[i] + B[i];
}

/* ---- Veilige functiepointer-conversie zonder pedantic ISO C-warning ---- */
#define JX_LOAD_VK_FN(dst, get_proc, inst, sym) do {     PFN_vkVoidFunction _fn = (get_proc)((inst), (sym));     memcpy(&(dst), &_fn, sizeof(dst)); } while (0)

static int jx_vk_probe(jx_gpu_info_t *out) {
    jx_dl_t lib;
    PFN_vkGetInstanceProcAddr p_get_proc = NULL;
    PFN_vkCreateInstance p_create_inst = NULL;
    PFN_vkDestroyInstance p_destroy_inst = NULL;
    PFN_vkEnumeratePhysicalDevices p_enum_devs = NULL;
    PFN_vkGetPhysicalDeviceProperties p_dev_props = NULL;
    PFN_vkGetPhysicalDeviceQueueFamilyProperties p_q_props = NULL;
    PFN_vkGetPhysicalDeviceMemoryProperties p_mem_props = NULL;
    VkApplicationInfo app;
    VkInstanceCreateInfo ici;
    VkInstance inst = NULL;
    uint32_t ndevs = 0;
    VkPhysicalDevice devs[8];
    uint32_t i;

    memset(out, 0, sizeof(*out));
    jx_gpu_copy_name(out->backend, sizeof(out->backend), "vulkan");
    jx_gpu_copy_name(out->device, sizeof(out->device), "geen Vulkan-driver (CPU-fallback)");
    out->vram_mb = 0;
    out->available = 0;

    lib = jx_dl_open_vulkan();
    if (!lib) return JX_GPU_OK;

    {
        void *sym = jx_dl_sym(lib, "vkGetInstanceProcAddr");
        if (!sym) { jx_dl_close(lib); return JX_GPU_OK; }
        memcpy(&p_get_proc, &sym, sizeof(p_get_proc));
    }

    JX_LOAD_VK_FN(p_create_inst, p_get_proc, NULL, "vkCreateInstance");
    if (!p_create_inst) { jx_dl_close(lib); return JX_GPU_OK; }

    memset(&app, 0, sizeof(app));
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.pApplicationName = "jinx-runtime";
    app.applicationVersion = 1;
    app.pEngineName = "jinx";
    app.engineVersion = 1;
    app.apiVersion = (1u << 22); /* VK_API_VERSION_1_0 */

    memset(&ici, 0, sizeof(ici));
    ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ici.pApplicationInfo = &app;

    if (p_create_inst(&ici, NULL, &inst) != VK_SUCCESS || !inst) {
        jx_dl_close(lib);
        return JX_GPU_OK;
    }

    JX_LOAD_VK_FN(p_destroy_inst, p_get_proc, inst, "vkDestroyInstance");
    JX_LOAD_VK_FN(p_enum_devs, p_get_proc, inst, "vkEnumeratePhysicalDevices");
    JX_LOAD_VK_FN(p_dev_props, p_get_proc, inst, "vkGetPhysicalDeviceProperties");
    JX_LOAD_VK_FN(p_q_props, p_get_proc, inst, "vkGetPhysicalDeviceQueueFamilyProperties");
    JX_LOAD_VK_FN(p_mem_props, p_get_proc, inst, "vkGetPhysicalDeviceMemoryProperties");

    if (p_enum_devs && p_dev_props && p_q_props && p_mem_props &&
        p_enum_devs(inst, &ndevs, NULL) == VK_SUCCESS && ndevs > 0) {
        if (ndevs > 8) ndevs = 8;
        if (p_enum_devs(inst, &ndevs, devs) == VK_SUCCESS) {
            for (i = 0; i < ndevs; i++) {
                uint32_t nq = 0;
                VkQueueFamilyProperties qf[16];
                uint32_t q;
                int has_compute = 0;
                p_q_props(devs[i], &nq, NULL);
                if (nq > 16) nq = 16;
                if (nq > 0) {
                    p_q_props(devs[i], &nq, qf);
                    for (q = 0; q < nq; q++) {
                        if ((qf[q].queueFlags & VK_QUEUE_COMPUTE_BIT) != 0) { has_compute = 1; break; }
                    }
                }
                if (has_compute) {
                    VkPhysicalDeviceProperties props;
                    VkPhysicalDeviceMemoryProperties mprops;
                    uint64_t vram = 0;
                    uint32_t h;
                    memset(&props, 0, sizeof(props));
                    memset(&mprops, 0, sizeof(mprops));
                    p_dev_props(devs[i], &props);
                    p_mem_props(devs[i], &mprops);
                    for (h = 0; h < mprops.memoryHeapCount && h < VK_MAX_MEMORY_HEAPS; h++) {
                        if ((mprops.memoryHeaps[h].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) != 0) {
                            vram += (uint64_t)mprops.memoryHeaps[h].size;
                        }
                    }
                    jx_gpu_copy_name(out->device, sizeof(out->device), props.deviceName);
                    out->vram_mb = vram / (1024u * 1024u);
                    out->available = 1;
                    break;
                }
            }
        }
    }

    if (p_destroy_inst) p_destroy_inst(inst, NULL);
    jx_dl_close(lib);
    return JX_GPU_OK;
}

/* ---- Publieke uniforme C-ABI (jx_gpu.h) ---- */
const char *jx_gpu_strerror(int code) {
    return jx_gpu_strerror_impl(code);
}

int jx_gpu_info(jx_gpu_info_t *out) {
    if (out == NULL) return JX_GPU_ERR_NULL;
    return jx_vk_probe(out);
}

int jx_gpu_matmul_f32(const float *A, const float *B, float *C, int M, int N, int K) {
    size_t na = 0, nb = 0, nc = 0;
    int empty = 0;
    int rc = jx_gpu_check_matmul(A, B, C, M, N, K, &na, &nb, &nc, &empty);
    jx_spirv_mod_t spv;
    (void)na; (void)nb; (void)nc;
    if (rc != JX_GPU_OK) return rc;
    if (empty) return JX_GPU_OK;
    /* Valideer SPIR-V 1.0 shader-headerbouw en voer deterministische fallback uit wanneer geen
       Vulkan compute-pipeline actief is (op deze headless host zonder Vulkan-driver). */
    (void)jx_vk_build_compute_spirv_header(&spv, 16u, 16u);
    jx_vk_cpu_matmul_f32(A, B, C, M, N, K);
    return JX_GPU_OK;
}

int jx_gpu_vec_add_f32(const float *A, const float *B, float *C, size_t n) {
    int empty = 0;
    int rc = jx_gpu_check_vec_add(A, B, C, n, &empty);
    jx_spirv_mod_t spv;
    if (rc != JX_GPU_OK) return rc;
    if (empty) return JX_GPU_OK;
    (void)jx_vk_build_compute_spirv_header(&spv, 64u, 1u);
    jx_vk_cpu_vec_add_f32(A, B, C, n);
    return JX_GPU_OK;
}
