#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <stdbool.h>
#include <string.h>
#include <math.h>
#include <stddef.h>
#include <ctype.h>
#include <limits.h>
#include <setjmp.h>
#if defined(_MSC_VER)
#define JX_THREAD_LOCAL __declspec(thread)
#elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L && !defined(__STDC_NO_THREADS__)
#define JX_THREAD_LOCAL _Thread_local
#elif defined(__GNUC__) || defined(__clang__)
#define JX_THREAD_LOCAL __thread
#else
#define JX_THREAD_LOCAL
#endif

#if defined(_MSC_VER)
/* The generated C intentionally narrows double -> float (float literals, f32 results) and converts
   between int64_t and size_t; silence MSVC conversion warnings so /W3 (/WX) builds stay clean. */
#pragma warning(disable: 4244 4267 4305)
/* Generated programs print LF line endings on every platform (no CRLF translation of stdout). */
#include <fcntl.h>
#include <io.h>
static inline void jx_binary_stdout(void) { _setmode(_fileno(stdout), _O_BINARY); }
#else
static inline void jx_binary_stdout(void) { }
#endif


/* Jinx v0.1 C11 runtime. Strictly standard C11 (no GCC/Clang extensions) so it builds with
   GCC, Clang and MSVC. All functions are 'static inline': unused ones never warn. */
#if defined(__clang__)
#pragma clang diagnostic ignored "-Wunused-function" /* clang warns about unused static inline functions (GCC does not) */
#endif

typedef struct { const char *ptr; size_t len; } jx_str;

/* element types of tensors (fix 7: typed tensor storage) */
enum { JX_F32 = 0, JX_F64 = 1, JX_I32 = 2, JX_I64 = 3, JX_BOOL = 4, JX_U8 = 5, JX_I8 = 6, JX_I16 = 7, JX_U16 = 8, JX_U32 = 9, JX_U64 = 10, JX_USIZE = 11, JX_F16 = 12, JX_BF16 = 13, JX_FP8 = 14 };
/* ---- compact low-precision storage: f16 (IEEE-754 binary16), bf16 (bfloat16), fp8 (OCP E4M3) ----
   Elements are stored as uint16_t (f16, bf16: 2 bytes) or uint8_t (fp8: 1 byte). All conversions
   are pure integer arithmetic on bit patterns copied with memcpy (no type punning, no UB) and
   round to nearest, ties to even. */
static inline uint32_t jx_f32_bits(float f) { uint32_t u; memcpy(&u, &f, sizeof u); return u; }
static inline float jx_bits_f32(uint32_t u) { float f; memcpy(&f, &u, sizeof f); return f; }

/* round-to-nearest-even right shift of a 24-bit significand by 'shift' (1..31) */
static inline uint32_t jx_rshift_rne(uint32_t m, uint32_t shift) {
    uint32_t q, rem, half;
    if (shift >= 32) return 0;
    q = m >> shift;
    rem = m & ((1u << shift) - 1u);
    half = 1u << (shift - 1u);
    if (rem > half || (rem == half && (q & 1u))) q++;
    return q;
}

static inline uint16_t jx_f32_to_f16(float f) {
    uint32_t x = jx_f32_bits(f);
    uint32_t sign = (x >> 16) & 0x8000u;
    uint32_t exp = (x >> 23) & 0xffu;
    uint32_t man = x & 0x7fffffu;
    int32_t e;
    uint32_t h;
    if (exp == 255u) { /* Inf, or NaN (kept NaN, quiet) */
        if (man) return (uint16_t)(sign | 0x7e00u | (man >> 13));
        return (uint16_t)(sign | 0x7c00u);
    }
    e = (int32_t)exp - 127 + 15;
    if (e >= 31) return (uint16_t)(sign | 0x7c00u); /* overflow -> Inf */
    if (e <= 0) { /* subnormal or zero */
        if (e < -10) return (uint16_t)sign;
        h = jx_rshift_rne(man | 0x800000u, (uint32_t)(14 - e));
        return (uint16_t)(sign | h); /* may round up to the smallest normal (0x0400) */
    }
    h = ((uint32_t)e << 10) | (man >> 13);
    {
        uint32_t rem = man & 0x1fffu;
        if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) h++; /* carry into exponent is correct */
    }
    return (uint16_t)(sign | h);
}
static inline float jx_f16_to_f32(uint16_t h) {
    uint32_t sign = ((uint32_t)h & 0x8000u) << 16;
    uint32_t exp = ((uint32_t)h >> 10) & 0x1fu;
    uint32_t man = (uint32_t)h & 0x3ffu;
    uint32_t out;
    if (exp == 0u) {
        if (man == 0u) out = sign;
        else {
            int32_t e = -1;
            do { man <<= 1; e++; } while ((man & 0x400u) == 0u);
            man &= 0x3ffu;
            out = sign | ((uint32_t)(127 - 15 - e) << 23) | (man << 13);
        }
    } else if (exp == 31u) {
        out = sign | 0x7f800000u | (man << 13);
    } else {
        out = sign | ((exp + 127u - 15u) << 23) | (man << 13);
    }
    return jx_bits_f32(out);
}

static inline uint16_t jx_f32_to_bf16(float f) {
    uint32_t x = jx_f32_bits(f);
    uint32_t lsb, r;
    if (((x >> 23) & 0xffu) == 0xffu && (x & 0x7fffffu)) { /* NaN stays NaN */
        r = x >> 16;
        if ((r & 0x7fu) == 0u) r |= 0x0040u;
        return (uint16_t)r;
    }
    lsb = (x >> 16) & 1u;
    r = x + 0x7fffu + lsb; /* cannot overflow: |x| <= Inf bits */
    return (uint16_t)(r >> 16);
}
static inline float jx_bf16_to_f32(uint16_t b) { return jx_bits_f32((uint32_t)b << 16); }

/* OCP FP8 E4M3 (E4M3FN): bias 7, no infinities, 0x7f/0xff are NaN, max finite 448 (0x7e).
   Overflow saturates to +/-448; NaN stays NaN. */
static inline uint8_t jx_f32_to_fp8(float f) {
    uint32_t x = jx_f32_bits(f);
    uint32_t sign = (x >> 24) & 0x80u;
    uint32_t exp = (x >> 23) & 0xffu;
    uint32_t man = x & 0x7fffffu;
    int32_t e;
    uint32_t q;
    if (exp == 255u) {
        if (man) return (uint8_t)(sign | 0x7fu);
        return (uint8_t)(sign | 0x7eu);
    }
    e = (int32_t)exp - 127 + 7;
    if (e <= 0) { /* subnormal or zero: unit 2^-9, shift = 21 - e of the 24-bit significand */
        if (e < -3) return (uint8_t)sign;
        q = jx_rshift_rne(man | 0x800000u, (uint32_t)(21 - e));
        return (uint8_t)(sign | q); /* may round up to the smallest normal (0x08) */
    }
    q = ((uint32_t)e << 3) | (man >> 20);
    {
        uint32_t rem = man & 0xfffffu;
        if (rem > 0x80000u || (rem == 0x80000u && (q & 1u))) q++;
    }
    if (q > 0x7eu) q = 0x7eu; /* saturate to 448 (also catches e >= 16 and rounding overflow) */
    return (uint8_t)(sign | q);
}
static inline float jx_fp8_to_f32(uint8_t b) {
    uint32_t sign = ((uint32_t)b & 0x80u) << 24;
    uint32_t exp = ((uint32_t)b >> 3) & 0xfu;
    uint32_t man = (uint32_t)b & 0x7u;
    uint32_t out;
    if (exp == 0u) {
        if (man == 0u) out = sign;
        else {
            int32_t e = -1;
            do { man <<= 1; e++; } while ((man & 0x8u) == 0u);
            man &= 0x7u;
            out = sign | ((uint32_t)(127 - 7 - e) << 23) | (man << 20);
        }
    } else if (exp == 15u && man == 7u) {
        out = sign | 0x7fc00000u;
    } else {
        out = sign | ((exp + 127u - 7u) << 23) | (man << 20);
    }
    return jx_bits_f32(out);
}

/* shape: real dimensions (rank 0 = unknown/flat, treated as 1-D of length len) */
#define JX_MAX_RANK 8
typedef struct { void *data; size_t len; const char *dev; int32_t dtype; int32_t rank; int64_t shape[JX_MAX_RANK]; } jx_tensor;
/* generic result<T, E>: one C struct per (T, E) pair is emitted by the code generator, e.g.
   typedef struct { bool is_ok; jx_tensor ok; jx_str err; } jx_res_tensor_str; */
typedef struct { int32_t kind; int64_t i; uint64_t u; double f; jx_str s; } jx_fmt_arg;
typedef struct { char *base; size_t cap; size_t used; const char *dev; } jx_region;

/* ---- platform-onafhankelijke geheugenlimiet (--max-mem-mb) ----
   De sandbox zet JX_MAX_MEM_MB (in MiB) in het kind-proces. Regio's die het totale budget
   zouden overschrijden worden bij entering geweigerd. Waarom niet alleen RLIMIT_AS /
   phys_footprint? RLIMIT_AS wordt op macOS niet afgedwongen, en een virtuele, ungeraakte
   regio (groot malloc, weinig aangeraakte pagina's) ontsnapt aan de phys_footprint-watchdog
   van de parent. Deze check leest de gedekte regio-grootte daarom direct af bij entering. */
static JX_THREAD_LOCAL size_t jx_region_total = 0;
static int64_t jx_mem_limit_bytes_cache = -1;
static inline int64_t jx_mem_limit_bytes(void) {
    if (jx_mem_limit_bytes_cache < 0) {
        const char *e = getenv("JX_MAX_MEM_MB");
        long long mb = (e && *e) ? atoll(e) : 0;
        jx_mem_limit_bytes_cache = (mb > 0 && mb <= (1LL << 40)) ? mb * 1024 * 1024 : 0;
    }
    return jx_mem_limit_bytes_cache;
}

/* ---- N9 + N10: thread-local error trapping (shared library) & heap/region cleanup ---- */
static JX_THREAD_LOCAL void **jx_heap_list = NULL;
static JX_THREAD_LOCAL size_t jx_heap_len = 0, jx_heap_cap = 0;
static JX_THREAD_LOCAL size_t jx_heap_marks[4096];
static JX_THREAD_LOCAL size_t jx_heap_depth = 0;

#ifdef JX_SHARED_LIB
static JX_THREAD_LOCAL jmp_buf jx_err_jmp;
static JX_THREAD_LOCAL int jx_err_active = 0;
static JX_THREAD_LOCAL int32_t jx_err_code = 0;
static JX_THREAD_LOCAL char jx_err_msg[256];
static JX_THREAD_LOCAL char *jx_region_bases[64];
static JX_THREAD_LOCAL size_t jx_region_depth = 0;
#endif

static inline void jx_heap_release_all(void) {
    for (size_t i = 0; i < jx_heap_len; i++) free(jx_heap_list[i]);
    free(jx_heap_list);
    jx_heap_list = NULL;
    jx_heap_len = 0;
    jx_heap_cap = 0;
    jx_heap_depth = 0;
}

static inline void jx_fail_code(int32_t code, const char *msg) {
#ifdef JX_SHARED_LIB
    if (jx_err_active) {
        size_t i = 0;
        const char *m = msg ? msg : "runtime error";
        jx_err_code = code ? code : 11;
        while (m[i] != '\0' && i + 1 < sizeof(jx_err_msg)) { jx_err_msg[i] = m[i]; i++; }
        jx_err_msg[i] = '\0';
        jx_heap_release_all();
        while (jx_region_depth > 0) {
            jx_region_depth--;
            free(jx_region_bases[jx_region_depth]);
            jx_region_bases[jx_region_depth] = NULL;
        }
        longjmp(jx_err_jmp, 1);
    }
#else
    (void)code;
#endif
    fprintf(stderr, "jinx runtime: %s\n", msg ? msg : "runtime error");
    abort();
}

static inline void jx_fail(const char *msg) { jx_fail_code(11, msg); }

static inline size_t jx_dtype_size(int32_t dt) {
    switch (dt) {
        case JX_F64: case JX_I64: case JX_U64: return 8;
        case JX_F32: case JX_I32: case JX_U32: return 4;
        case JX_I16: case JX_U16: case JX_F16: case JX_BF16: return 2;
        case JX_FP8: return 1;
        case JX_BOOL: case JX_U8: case JX_I8: return 1;
        case JX_USIZE: return sizeof(size_t);
        default: jx_fail("unknown tensor dtype"); return 4;
    }
}
static inline bool jx_dtype_is_float(int32_t dt) { return dt == JX_F32 || dt == JX_F64 || dt == JX_F16 || dt == JX_BF16 || dt == JX_FP8; }
static inline bool jx_dtype_is_unsigned(int32_t dt) { return dt == JX_U8 || dt == JX_U16 || dt == JX_U32 || dt == JX_U64 || dt == JX_USIZE; }

static inline void *jx_xmalloc(size_t bytes) {
    /* PTRDIFF_MAX is the largest object size; on 32-bit, 2.GB (= 2^31) exceeds it although it fits in size_t */
    if (bytes > (size_t)PTRDIFF_MAX) { char m[160]; snprintf(m, sizeof m, "allocation of %zu bytes exceeds the maximum object size on this platform", bytes); jx_fail(m); }
    void *p = malloc(bytes ? bytes : 1);
    if (!p) { char m[128]; snprintf(m, sizeof m, "out of memory (%zu bytes)", bytes); jx_fail(m); }
    return p;
}

/* ---- fix 4: heap-tensor tracking ------------------------------------------------------
   Every heap tensor buffer is registered in a global list. Each Jinx function pushes a mark
   on entry. A sweep frees every tracked buffer allocated at or after the current function's
   mark that is not reachable from a live root (live local/parameter tensors, tensors inside
   live structs, and the return value). Buffers allocated by the caller (before the mark) are
   never freed by the callee. Sweeps run after every statement and at every scope end, so
   temporaries inside loops are released every iteration (RSS stays flat). */
/* heap-tracker globals declared thread-local above (N10) */

static inline void jx_heap_track(void *p) {
    if (jx_heap_len == jx_heap_cap) {
        size_t nc = jx_heap_cap ? jx_heap_cap * 2 : 64;
        void **nl = (void **)realloc(jx_heap_list, nc * sizeof(void *));
        if (!nl) jx_fail("out of memory (heap tracker)");
        jx_heap_list = nl; jx_heap_cap = nc;
    }
    jx_heap_list[jx_heap_len++] = p;
}
static inline void jx_heap_push(void) {
    if (jx_heap_depth >= 4096) jx_fail("call depth too deep");
    jx_heap_marks[jx_heap_depth++] = jx_heap_len;
}
static inline void jx_heap_pop(void) { if (jx_heap_depth) jx_heap_depth--; }
static inline void jx_heap_sweep(void *const *roots, size_t nroots) {
    size_t mark = jx_heap_depth ? jx_heap_marks[jx_heap_depth - 1] : 0;
    size_t w = mark;
    for (size_t i = mark; i < jx_heap_len; i++) {
        bool live = false;
        for (size_t j = 0; j < nroots; j++) { if (roots[j] == jx_heap_list[i]) { live = true; break; } }
        if (live) jx_heap_list[w++] = jx_heap_list[i];
        else free(jx_heap_list[i]);
    }
    jx_heap_len = w;
    if (jx_heap_depth == 0 && jx_heap_len == 0 && jx_heap_list != NULL) {
        free(jx_heap_list); jx_heap_list = NULL; jx_heap_cap = 0;
    }
}
static inline void *jx_heap_alloc(size_t bytes) { void *p = jx_xmalloc(bytes); jx_heap_track(p); return p; }

/* bytes for n elements, aborting on overflow (fix 15: no size_t truncation/overflow) */
static inline size_t jx_bytes(int64_t n, int32_t dt) {
    size_t es = jx_dtype_size(dt);
    if (n < 0) jx_fail("negative tensor length");
    if ((uint64_t)n > (uint64_t)SIZE_MAX / es) jx_fail("tensor size overflow");
    return (size_t)n * es;
}

static inline int32_t jx_rank(jx_tensor t) { return t.rank > 0 ? t.rank : 1; }
static inline int64_t jx_dim(jx_tensor t, int32_t i) { return t.rank > 0 ? t.shape[i] : (int64_t)t.len; }

/* ---- element access (as double / int64 / uint64) ---- */
static inline double jx_get_f(const jx_tensor *t, size_t i) {
    switch (t->dtype) {
        case JX_F16: return (double)jx_f16_to_f32(((const uint16_t *)t->data)[i]);
        case JX_BF16: return (double)jx_bf16_to_f32(((const uint16_t *)t->data)[i]);
        case JX_FP8: return (double)jx_fp8_to_f32(((const uint8_t *)t->data)[i]);
        case JX_F32: return (double)((const float *)t->data)[i];
        case JX_F64: return ((const double *)t->data)[i];
        case JX_I32: return (double)((const int32_t *)t->data)[i];
        case JX_I64: return (double)((const int64_t *)t->data)[i];
        case JX_BOOL: case JX_U8: return (double)((const uint8_t *)t->data)[i];
        case JX_I8: return (double)((const int8_t *)t->data)[i];
        case JX_I16: return (double)((const int16_t *)t->data)[i];
        case JX_U16: return (double)((const uint16_t *)t->data)[i];
        case JX_U32: return (double)((const uint32_t *)t->data)[i];
        case JX_U64: return (double)((const uint64_t *)t->data)[i];
        case JX_USIZE: return (double)((const size_t *)t->data)[i];
        default: jx_fail("unknown tensor dtype"); return 0.0;
    }
}
static inline int64_t jx_get_i(const jx_tensor *t, size_t i) {
    switch (t->dtype) {
        case JX_F16: case JX_BF16: case JX_FP8: return (int64_t)jx_get_f(t, i);
        case JX_F32: return (int64_t)((const float *)t->data)[i];
        case JX_F64: return (int64_t)((const double *)t->data)[i];
        case JX_I32: return (int64_t)((const int32_t *)t->data)[i];
        case JX_I64: return ((const int64_t *)t->data)[i];
        case JX_BOOL: case JX_U8: return (int64_t)((const uint8_t *)t->data)[i];
        case JX_I8: return (int64_t)((const int8_t *)t->data)[i];
        case JX_I16: return (int64_t)((const int16_t *)t->data)[i];
        case JX_U16: return (int64_t)((const uint16_t *)t->data)[i];
        case JX_U32: return (int64_t)((const uint32_t *)t->data)[i];
        case JX_U64: return (int64_t)((const uint64_t *)t->data)[i];
        case JX_USIZE: return (int64_t)((const size_t *)t->data)[i];
        default: jx_fail("unknown tensor dtype"); return 0;
    }
}
static inline uint64_t jx_get_u(const jx_tensor *t, size_t i) {
    if (jx_dtype_is_unsigned(t->dtype)) {
        switch (t->dtype) {
            case JX_U8: return (uint64_t)((const uint8_t *)t->data)[i];
            case JX_U16: return (uint64_t)((const uint16_t *)t->data)[i];
            case JX_U32: return (uint64_t)((const uint32_t *)t->data)[i];
            case JX_U64: return ((const uint64_t *)t->data)[i];
            default: return (uint64_t)((const size_t *)t->data)[i];
        }
    }
    return (uint64_t)jx_get_i(t, i);
}
static inline void jx_put_f(jx_tensor *t, size_t i, double v) {
    switch (t->dtype) {
        case JX_F16: ((uint16_t *)t->data)[i] = jx_f32_to_f16((float)v); break;
        case JX_BF16: ((uint16_t *)t->data)[i] = jx_f32_to_bf16((float)v); break;
        case JX_FP8: ((uint8_t *)t->data)[i] = jx_f32_to_fp8((float)v); break;
        case JX_F32: ((float *)t->data)[i] = (float)v; break;
        case JX_F64: ((double *)t->data)[i] = v; break;
        default: jx_fail("internal: float store into integer tensor");
    }
}
static inline void jx_put_i(jx_tensor *t, size_t i, int64_t v) {
    switch (t->dtype) {
        case JX_I32: ((int32_t *)t->data)[i] = (int32_t)v; break;
        case JX_I64: ((int64_t *)t->data)[i] = v; break;
        case JX_BOOL: ((uint8_t *)t->data)[i] = v ? 1 : 0; break;
        case JX_U8: ((uint8_t *)t->data)[i] = (uint8_t)v; break;
        case JX_I8: ((int8_t *)t->data)[i] = (int8_t)v; break;
        case JX_I16: ((int16_t *)t->data)[i] = (int16_t)v; break;
        case JX_U16: ((uint16_t *)t->data)[i] = (uint16_t)v; break;
        case JX_U32: ((uint32_t *)t->data)[i] = (uint32_t)v; break;
        case JX_U64: ((uint64_t *)t->data)[i] = (uint64_t)v; break;
        case JX_USIZE: ((size_t *)t->data)[i] = (size_t)v; break;
        case JX_F32: ((float *)t->data)[i] = (float)v; break;
        case JX_F64: ((double *)t->data)[i] = (double)v; break;
        case JX_F16: case JX_BF16: case JX_FP8: jx_put_f(t, i, (double)v); break;
        default: jx_fail("unknown tensor dtype");
    }
}
static inline void jx_put_u(jx_tensor *t, size_t i, uint64_t v) {
    if (t->dtype == JX_U64) { ((uint64_t *)t->data)[i] = v; return; }
    if (t->dtype == JX_USIZE) { ((size_t *)t->data)[i] = (size_t)v; return; }
    jx_put_i(t, i, (int64_t)v);
}

/* ---- fix 1: bounds-checked tensor indexing ---- */
static inline void jx_check_index(jx_tensor t, int64_t i) {
    if (i < 0 || (uint64_t)i >= (uint64_t)t.len) {
        char m[128]; snprintf(m, sizeof m, "tensor index %lld out of bounds for length %zu", (long long)i, t.len);
        jx_fail(m);
    }
}
static inline double jx_tensor_get_f64(jx_tensor t, int64_t i) { jx_check_index(t, i); return jx_get_f(&t, (size_t)i); }
static inline float jx_tensor_get_f32(jx_tensor t, int64_t i) { return (float)jx_tensor_get_f64(t, i); }
static inline int64_t jx_tensor_get_i64(jx_tensor t, int64_t i) { jx_check_index(t, i); return jx_get_i(&t, (size_t)i); }
static inline bool jx_tensor_get_bool(jx_tensor t, int64_t i) { return jx_tensor_get_i64(t, i) != 0; }
static inline void jx_tensor_set_f64(jx_tensor t, int64_t i, double v) {
    jx_check_index(t, i);
    if (jx_dtype_is_float(t.dtype)) jx_put_f(&t, (size_t)i, v); else jx_put_i(&t, (size_t)i, (int64_t)v);
}
static inline void jx_tensor_set_i64(jx_tensor t, int64_t i, int64_t v) {
    jx_check_index(t, i);
    if (jx_dtype_is_float(t.dtype)) jx_put_f(&t, (size_t)i, (double)v); else jx_put_i(&t, (size_t)i, v);
}

/* multi-dimensional indexing (row-major): bounds-checked flat offset */
static inline size_t jx_flat_index(jx_tensor t, const int64_t *idx, int32_t n) {
    int32_t r = jx_rank(t);
    if (n != r) { char m[128]; snprintf(m, sizeof m, "%d indices given for tensor of rank %d", n, r); jx_fail(m); }
    size_t off = 0;
    for (int32_t i = 0; i < n; i++) {
        int64_t d = jx_dim(t, i);
        if (idx[i] < 0 || idx[i] >= d) {
            char m[160]; snprintf(m, sizeof m, "tensor index %lld out of bounds for dimension %d of size %lld", (long long)idx[i], i, (long long)d);
            jx_fail(m);
        }
        off = off * (size_t)d + (size_t)idx[i];
    }
    if (off >= t.len && t.len > 0) jx_fail("tensor index out of bounds");
    return off;
}
static inline double jx_tensor_getn_f64(jx_tensor t, const int64_t *idx, int32_t n) { return jx_get_f(&t, jx_flat_index(t, idx, n)); }
static inline float jx_tensor_getn_f32(jx_tensor t, const int64_t *idx, int32_t n) { return (float)jx_tensor_getn_f64(t, idx, n); }
static inline int64_t jx_tensor_getn_i64(jx_tensor t, const int64_t *idx, int32_t n) { return jx_get_i(&t, jx_flat_index(t, idx, n)); }
static inline bool jx_tensor_getn_bool(jx_tensor t, const int64_t *idx, int32_t n) { return jx_tensor_getn_i64(t, idx, n) != 0; }
static inline void jx_tensor_setn_f64(jx_tensor t, const int64_t *idx, int32_t n, double v) {
    size_t i = jx_flat_index(t, idx, n);
    if (jx_dtype_is_float(t.dtype)) jx_put_f(&t, i, v); else jx_put_i(&t, i, (int64_t)v);
}
static inline void jx_tensor_setn_i64(jx_tensor t, const int64_t *idx, int32_t n, int64_t v) {
    size_t i = jx_flat_index(t, idx, n);
    if (jx_dtype_is_float(t.dtype)) jx_put_f(&t, i, (double)v); else jx_put_i(&t, i, v);
}

/* ---- N8: signed integer arithmetic without undefined behaviour ----
   Two's-complement wrapping via unsigned arithmetic (well-defined in C11). Converting an
   out-of-range unsigned value back to the signed type yields the two's-complement result on every
   platform Jinx targets (required by C23). Division/modulo keep the checked helpers below. */
static inline int64_t jx_add_i64(int64_t a, int64_t b) { return (int64_t)((uint64_t)a + (uint64_t)b); }
static inline int64_t jx_sub_i64(int64_t a, int64_t b) { return (int64_t)((uint64_t)a - (uint64_t)b); }
static inline int64_t jx_mul_i64(int64_t a, int64_t b) { return (int64_t)((uint64_t)a * (uint64_t)b); }
static inline int64_t jx_neg_i64(int64_t a) { return (int64_t)(0u - (uint64_t)a); }
/* wrap a 64-bit result to a narrower signed width (i8/i16/i32), keeping two's-complement semantics */
static inline int64_t jx_wrap_sbits(int64_t v, unsigned bits) {
    if (bits >= 64) return v;
    uint64_t mask = ((uint64_t)1 << bits) - 1u;
    uint64_t u = (uint64_t)v & mask;
    uint64_t sign = (uint64_t)1 << (bits - 1u);
    return (u & sign) ? (int64_t)u - (int64_t)(sign << 1) : (int64_t)u;
}
static inline int64_t jx_add_sw(int64_t a, int64_t b, unsigned bits) { return jx_wrap_sbits(jx_add_i64(a, b), bits); }
static inline int64_t jx_sub_sw(int64_t a, int64_t b, unsigned bits) { return jx_wrap_sbits(jx_sub_i64(a, b), bits); }
static inline int64_t jx_mul_sw(int64_t a, int64_t b, unsigned bits) { return jx_wrap_sbits(jx_mul_i64(a, b), bits); }
static inline int64_t jx_neg_sw(int64_t a, unsigned bits) { return jx_wrap_sbits(jx_neg_i64(a), bits); }
static inline unsigned jx_signed_bits(int32_t dt) {
    switch (dt) { case JX_I8: return 8; case JX_I16: return 16; case JX_I32: return 32; default: return 64; }
}

/* ---- fix 13: checked integer division / modulo ---- */
static inline int64_t jx_idiv_i64(int64_t a, int64_t b) {
    if (b == 0) jx_fail("integer division by zero");
    if (a == INT64_MIN && b == -1) jx_fail("integer division overflow (INT64_MIN / -1)");
    return a / b;
}
static inline int64_t jx_imod_i64(int64_t a, int64_t b) {
    if (b == 0) jx_fail("integer modulo by zero");
    if (a == INT64_MIN && b == -1) return 0;
    return a % b;
}
static inline uint64_t jx_udiv_u64(uint64_t a, uint64_t b) {
    if (b == 0) jx_fail("integer division by zero");
    return a / b;
}
static inline uint64_t jx_umod_u64(uint64_t a, uint64_t b) {
    if (b == 0) jx_fail("integer modulo by zero");
    return a % b;
}

/* N10: thread-local output capture so shared-library callers never redirect global stdout via dup2 */
static JX_THREAD_LOCAL char *jx_out_buf = NULL;
static JX_THREAD_LOCAL size_t jx_out_cap = 0;
static JX_THREAD_LOCAL size_t jx_out_len = 0;

static inline void jx_out_write(const char *s, size_t n) {
    if (jx_out_buf != NULL) {
        if (jx_out_cap > 0 && jx_out_len < jx_out_cap - 1) {
            size_t avail = (jx_out_cap - 1) - jx_out_len;
            size_t take = n < avail ? n : avail;
            memcpy(jx_out_buf + jx_out_len, s, take);
            jx_out_len += take;
            jx_out_buf[jx_out_len] = '\0';
        }
        return;
    }
    fwrite(s, 1, n, stdout);
}
static inline void jx_out_cstr(const char *s) { jx_out_write(s, strlen(s)); }
#ifdef JX_EXPORT_CAPTURE
void jx_capture_begin(char *buf, size_t cap) {
    jx_out_buf = buf;
    jx_out_cap = cap;
    jx_out_len = 0;
    if (buf && cap > 0) buf[0] = '\0';
}
size_t jx_capture_end(void) {
    size_t n = jx_out_len;
    jx_out_buf = NULL;
    jx_out_cap = 0;
    jx_out_len = 0;
    return n;
}
#endif

static inline jx_str jx_str_lit(const char *s) { jx_str r = { s, strlen(s) }; return r; }
static inline void jx_print_str(jx_str s) { jx_out_write(s.ptr, s.len); }
static inline void jx_print_i64(int64_t v) { char buf[32]; int n = snprintf(buf, sizeof buf, "%lld", (long long)v); if (n > 0) jx_out_write(buf, (size_t)n); }
static inline void jx_print_u64(uint64_t v) { char buf[32]; int n = snprintf(buf, sizeof buf, "%llu", (unsigned long long)v); if (n > 0) jx_out_write(buf, (size_t)n); }
static inline void jx_print_bool(bool v) { jx_out_cstr(v ? "true" : "false"); }
static inline void jx_print_f64(double v) {
    char buf[64];
    snprintf(buf, sizeof buf, "%.6g", v);
    jx_out_cstr(buf);
    if (!strpbrk(buf, ".eEn")) jx_out_cstr(".0");
}
static inline void jx_print_f64_prec(double v) {
    char buf[64];
    snprintf(buf, sizeof buf, "%.15g", v);
    jx_out_cstr(buf);
    if (!strpbrk(buf, ".eEn")) jx_out_cstr(".0");
}
/* fix 7: print according to the tensor's dtype */
static inline void jx_print_tensor(jx_tensor t) {
    jx_out_write("[", 1);
    for (size_t i = 0; i < t.len; i++) {
        if (i) jx_out_write(", ", 2);
        switch (t.dtype) {
            case JX_F32: jx_print_f64((double)((const float *)t.data)[i]); break;
            case JX_F16: case JX_BF16: case JX_FP8: jx_print_f64(jx_get_f(&t, i)); break;
            case JX_F64: jx_print_f64_prec(((const double *)t.data)[i]); break;
            case JX_BOOL: jx_out_cstr(((const uint8_t *)t.data)[i] ? "true" : "false"); break;
            default:
                if (jx_dtype_is_unsigned(t.dtype)) jx_print_u64(jx_get_u(&t, i));
                else jx_print_i64(jx_get_i(&t, i));
        }
    }
    jx_out_write("]", 1);
}

static inline jx_tensor jx_tensor_new(size_t n, int32_t dt, const char *dev) {
    jx_tensor t = { jx_heap_alloc(jx_bytes((int64_t)n, dt)), n, dev, dt, 1, { (int64_t)n } };
    return t;
}

/* array literal: src points to 'n' elements of type 'src_dt' */
static inline jx_tensor jx_tensor_from(const void *src, size_t n, int32_t src_dt, int32_t dt) {
    jx_tensor s = { (void *)src, n, "@cpu", src_dt, 1, { (int64_t)n } };
    jx_tensor t = jx_tensor_new(n, dt, "@cpu");
    for (size_t i = 0; i < n; i++) {
        if (jx_dtype_is_float(dt)) jx_put_f(&t, i, jx_get_f(&s, i));
        else if (jx_dtype_is_unsigned(src_dt)) jx_put_u(&t, i, jx_get_u(&s, i));
        else jx_put_i(&t, i, jx_get_i(&s, i));
    }
    return t;
}
/* v0.1 C backend: @gpu tensors are emulated in host memory; transfers only retag. */
static inline jx_tensor jx_transfer(jx_tensor t, const char *from, const char *to) { (void)from; t.dev = to; return t; }

/* op codes: 0 +  1 -  2 *  3 /  4 %  5 ==  6 !=  7 <  8 <=  9 >  10 >= */
static inline bool jx_cmp_f(double x, double y, int op) {
    switch (op) { case 5: return x == y; case 6: return x != y; case 7: return x < y; case 8: return x <= y; case 9: return x > y; default: return x >= y; }
}
static inline bool jx_cmp_i(int64_t x, int64_t y, int op) {
    switch (op) { case 5: return x == y; case 6: return x != y; case 7: return x < y; case 8: return x <= y; case 9: return x > y; default: return x >= y; }
}
static inline bool jx_cmp_u(uint64_t x, uint64_t y, int op) {
    switch (op) { case 5: return x == y; case 6: return x != y; case 7: return x < y; case 8: return x <= y; case 9: return x > y; default: return x >= y; }
}

/* compute one element: operands already converted; writes into r[i] */
static inline void jx_elem_op(jx_tensor *r, size_t i, int32_t dt, double xf, double yf, int64_t xi, int64_t yi, uint64_t xu, uint64_t yu, int op) {
    if (op >= 5 && op <= 10) {
        bool b;
        if (jx_dtype_is_float(dt)) b = jx_cmp_f(xf, yf, op);
        else if (jx_dtype_is_unsigned(dt)) b = jx_cmp_u(xu, yu, op);
        else b = jx_cmp_i(xi, yi, op);
        ((uint8_t *)r->data)[i] = b ? 1 : 0;
        return;
    }
    if (jx_dtype_is_float(dt)) {
        double v = op == 0 ? xf + yf : op == 1 ? xf - yf : op == 2 ? xf * yf : op == 3 ? xf / yf : fmod(xf, yf);
        jx_put_f(r, i, v);
        return;
    }
    if (jx_dtype_is_unsigned(dt)) {
        uint64_t v = op == 0 ? xu + yu : op == 1 ? xu - yu : op == 2 ? xu * yu : op == 3 ? jx_udiv_u64(xu, yu) : jx_umod_u64(xu, yu);
        jx_put_u(r, i, v);
        return;
    }
    unsigned sb = jx_signed_bits(dt); /* N8: wrapping, also to the element width for i8/i16/i32 */
    int64_t v = op == 0 ? jx_add_sw(xi, yi, sb) : op == 1 ? jx_sub_sw(xi, yi, sb) : op == 2 ? jx_mul_sw(xi, yi, sb) : op == 3 ? jx_idiv_i64(xi, yi) : jx_imod_i64(xi, yi);
    jx_put_i(r, i, v);
}

static inline int32_t jx_result_dtype(int32_t dt, int op) { return (op >= 5 && op <= 10) ? JX_BOOL : dt; }

/* ---- @gpu backend dispatch (uniforme C-ABI runtime/gpu/jx_gpu.h, deterministische CPU-fallback) ---- */
#ifdef JX_GPU_LINKED
extern int jx_gpu_matmul_f32(const float *A, const float *B, float *C, int M, int N, int K);
extern int jx_gpu_vec_add_f32(const float *A, const float *B, float *C, size_t n);
#endif

typedef int (*jx_gpu_matmul_fn)(const float *, const float *, float *, int, int, int);
typedef int (*jx_gpu_vec_add_fn)(const float *, const float *, float *, size_t);
static JX_THREAD_LOCAL jx_gpu_matmul_fn jx_gpu_matmul_hook = NULL;
static JX_THREAD_LOCAL jx_gpu_vec_add_fn jx_gpu_vec_add_hook = NULL;

static inline bool jx_is_gpu_dev(const char *dev) {
    return dev != NULL && (strcmp(dev, "gpu") == 0 || strcmp(dev, "@gpu") == 0);
}

static inline bool jx_try_gpu_vec_add_f32(const float *a, const float *b, float *c, size_t n) {
    if (n == 0) return true;
    if (jx_gpu_vec_add_hook != NULL && jx_gpu_vec_add_hook(a, b, c, n) == 0) return true;
#ifdef JX_GPU_LINKED
    if (jx_gpu_vec_add_f32(a, b, c, n) == 0) return true;
#endif
    return false;
}

static inline bool jx_try_gpu_matmul_f32(const float *a, const float *b, float *c, int64_t m, int64_t n, int64_t k) {
    if (m <= 0 || n <= 0 || k <= 0) return false;
    if (m > 16384 || n > 16384 || k > 16384) return false;
    if (jx_gpu_matmul_hook != NULL && jx_gpu_matmul_hook(a, b, c, (int)m, (int)n, (int)k) == 0) return true;
#ifdef JX_GPU_LINKED
    if (jx_gpu_matmul_f32(a, b, c, (int)m, (int)n, (int)k) == 0) return true;
#endif
    return false;
}

static inline jx_tensor jx_ewise(jx_tensor a, jx_tensor b, int op) {
    if (a.len != b.len) { char m[128]; snprintf(m, sizeof m, "tensor length mismatch (%zu vs %zu)", a.len, b.len); jx_fail(m); }
    if (op < 0 || op > 10) jx_fail("unsupported tensor operator");
    jx_tensor r = jx_tensor_new(a.len, jx_result_dtype(a.dtype, op), a.dev);
    r.rank = a.rank > 0 ? a.rank : b.rank;
    for (int32_t d = 0; d < JX_MAX_RANK; d++) r.shape[d] = a.rank > 0 ? a.shape[d] : b.shape[d];
    if (op == 0 && a.dtype == JX_F32 && b.dtype == JX_F32 && (jx_is_gpu_dev(a.dev) || jx_is_gpu_dev(b.dev)) &&
        jx_try_gpu_vec_add_f32((const float *)a.data, (const float *)b.data, (float *)r.data, a.len)) {
        return r;
    }
    for (size_t i = 0; i < a.len; i++)
        jx_elem_op(&r, i, a.dtype, jx_get_f(&a, i), jx_get_f(&b, i), jx_get_i(&a, i), jx_get_i(&b, i), jx_get_u(&a, i), jx_get_u(&b, i), op);
    return r;
}
static inline jx_tensor jx_scalar_r(jx_tensor a, double sf, int64_t si, int op) {
    if (op < 0 || op > 10) jx_fail("unsupported tensor operator");
    jx_tensor r = jx_tensor_new(a.len, jx_result_dtype(a.dtype, op), a.dev);
    r.rank = a.rank;
    for (int32_t d = 0; d < JX_MAX_RANK; d++) r.shape[d] = a.shape[d];
    for (size_t i = 0; i < a.len; i++)
        jx_elem_op(&r, i, a.dtype, jx_get_f(&a, i), sf, jx_get_i(&a, i), si, jx_get_u(&a, i), (uint64_t)si, op);
    return r;
}
static inline jx_tensor jx_scalar_l(double sf, int64_t si, jx_tensor a, int op) {
    if (op < 0 || op > 10) jx_fail("unsupported tensor operator");
    jx_tensor r = jx_tensor_new(a.len, jx_result_dtype(a.dtype, op), a.dev);
    r.rank = a.rank;
    for (int32_t d = 0; d < JX_MAX_RANK; d++) r.shape[d] = a.shape[d];
    for (size_t i = 0; i < a.len; i++)
        jx_elem_op(&r, i, a.dtype, sf, jx_get_f(&a, i), si, jx_get_i(&a, i), (uint64_t)si, jx_get_u(&a, i), op);
    return r;
}
static inline double jx_dot_f(jx_tensor a, jx_tensor b) {
    if (a.len != b.len) { char m[128]; snprintf(m, sizeof m, "dot length mismatch (%zu vs %zu)", a.len, b.len); jx_fail(m); }
    double s = 0.0;
    for (size_t i = 0; i < a.len; i++) s += jx_get_f(&a, i) * jx_get_f(&b, i);
    return a.dtype == JX_F32 ? (double)(float)s : s;
}
static inline int64_t jx_dot_i(jx_tensor a, jx_tensor b) {
    if (a.len != b.len) { char m[128]; snprintf(m, sizeof m, "dot length mismatch (%zu vs %zu)", a.len, b.len); jx_fail(m); }
    int64_t s = 0;
    for (size_t i = 0; i < a.len; i++) s = jx_add_i64(s, jx_mul_i64(jx_get_i(&a, i), jx_get_i(&b, i))); /* N8 */
    return s;
}
/* fix 15: reject negative capacities and capacities that do not fit in size_t (32-bit) */
static inline jx_region jx_region_enter(const char *name, int64_t cap, const char *dev) {
    if (cap < 0) jx_fail("negative region capacity");
    if ((uint64_t)cap > (uint64_t)SIZE_MAX) jx_fail("region capacity does not fit in size_t on this platform");
    int64_t lim = jx_mem_limit_bytes();
    if (lim > 0 && (int64_t)cap > lim - (int64_t)jx_region_total) {
        char m[192];
        snprintf(m, sizeof m, "memory limit: region '%s' of %lld bytes does not fit in the budget of %lld MiB (--max-mem-mb)",
                 name ? name : "?", (long long)cap, (long long)(lim / (1024 * 1024)));
        jx_fail(m);
    }
    jx_region_total += (size_t)cap;
    jx_region r = { (char *)jx_xmalloc((size_t)cap), (size_t)cap, 0, dev };
#ifdef JX_SHARED_LIB
    if (jx_region_depth < 64) jx_region_bases[jx_region_depth++] = r.base;
#endif
    return r;
}
static inline void jx_region_exit(jx_region *r) {
    if (r->base) {
#ifdef JX_SHARED_LIB
        for (size_t i = jx_region_depth; i > 0; i--) {
            if (jx_region_bases[i - 1] == r->base) {
                jx_region_bases[i - 1] = jx_region_bases[jx_region_depth - 1];
                jx_region_bases[--jx_region_depth] = NULL;
                break;
            }
        }
#endif
        if (r->cap <= jx_region_total) jx_region_total -= r->cap;
        free(r->base);
    }
    r->base = NULL; r->cap = 0; r->used = 0;
}

/* fix 6: mode 0 = zeros, 1 = ones, 2 = empty/alloc (uninitialized).
   Rank >= 1: shape has 'rank' dimensions; the element count is their product, checked for
   overflow. The real shape and rank are stored in the tensor. */
static inline size_t jx_shape_count(const int64_t *shape, int32_t rank) {
    if (rank < 0 || rank > JX_MAX_RANK) jx_fail("tensor rank out of range (max 8)");
    size_t n = 1;
    for (int32_t i = 0; i < rank; i++) {
        if (shape[i] < 0) jx_fail("negative tensor dimension");
        if (shape[i] != 0 && n > SIZE_MAX / (size_t)shape[i]) jx_fail("tensor size overflow");
        n *= (size_t)shape[i];
    }
    return n;
}
static inline void jx_set_shape(jx_tensor *t, const int64_t *shape, int32_t rank) {
    t->rank = rank;
    for (int32_t i = 0; i < JX_MAX_RANK; i++) t->shape[i] = i < rank ? shape[i] : 0;
}

static inline jx_tensor jx_region_alloc_nd(jx_region *r, const int64_t *shape, int32_t rank, int32_t dt, int mode) {
    size_t count = jx_shape_count(shape, rank);
    if (count > (size_t)INT64_MAX) jx_fail("tensor size overflow");
    size_t bytes = jx_bytes((int64_t)count, dt);
    size_t align = 16;
    size_t start = (r->used + (align - 1)) & ~(align - 1);
    if (start < r->used || start > r->cap || bytes > r->cap - start) {
        char m[160]; snprintf(m, sizeof m, "region out of capacity (need %zu bytes, left %zu)", bytes, r->cap > start ? r->cap - start : 0);
        jx_fail(m);
    }
    if (r->base == NULL) jx_fail("allocation in a region that is not open");
    void *p = (void *)(r->base + start);
    r->used = start + bytes;
    if (mode == 0) memset(p, 0, bytes);
    jx_tensor t;
    memset(&t, 0, sizeof t);
    t.data = p; t.len = count; t.dev = r->dev; t.dtype = dt;
    jx_set_shape(&t, shape, rank);
    if (mode == 1) { for (size_t i = 0; i < count; i++) { if (jx_dtype_is_float(dt)) jx_put_f(&t, i, 1.0); else jx_put_i(&t, i, 1); } }
    return t;
}
static inline jx_tensor jx_region_alloc(jx_region *r, int64_t n, int32_t dt, int mode) {
    int64_t shape[1];
    shape[0] = n;
    return jx_region_alloc_nd(r, shape, 1, dt, mode);
}

/* region-backed string formatting: "{}" placeholders filled left to right.
   The result is stored (NUL-terminated) inside the region, so it is freed with the region. */
static inline size_t jx_fmt_arg_len(jx_fmt_arg a) {
    char buf[64];
    switch (a.kind) {
        case 0: return (size_t)snprintf(buf, sizeof buf, "%lld", (long long)a.i);
        case 1: return (size_t)snprintf(buf, sizeof buf, "%llu", (unsigned long long)a.u);
        case 2: {
            size_t n = (size_t)snprintf(buf, sizeof buf, "%.6g", a.f);
            if (!strpbrk(buf, ".eEn")) n += 2;
            return n;
        }
        case 3: return a.s.len;
        case 4: return a.i ? 4 : 5;
        default: return 0;
    }
}
static inline jx_str jx_region_format(jx_region *r, jx_str fmt, const jx_fmt_arg *args, size_t nargs) {
    size_t total = 0, used_args = 0;
    for (size_t i = 0; i < fmt.len; i++) {
        if (i + 1 < fmt.len && fmt.ptr[i] == '{' && fmt.ptr[i + 1] == '}') {
            if (used_args >= nargs) jx_fail("format: more '{}' placeholders than arguments");
            total += jx_fmt_arg_len(args[used_args++]);
            i++;
        } else {
            total++;
        }
    }
    if (r->base == NULL) jx_fail("allocation in a region that is not open");
    if (r->used > r->cap || total + 1 > r->cap - r->used) {
        char m[160]; snprintf(m, sizeof m, "region out of capacity (need %zu bytes for format)", total + 1);
        jx_fail(m);
    }
    char *dst = r->base + r->used;
    r->used += total + 1;
    size_t w = 0, ai = 0;
    for (size_t i = 0; i < fmt.len; i++) {
        if (i + 1 < fmt.len && fmt.ptr[i] == '{' && fmt.ptr[i + 1] == '}') {
            jx_fmt_arg a = args[ai++];
            char buf[64];
            int n = 0;
            switch (a.kind) {
                case 0: n = snprintf(buf, sizeof buf, "%lld", (long long)a.i); break;
                case 1: n = snprintf(buf, sizeof buf, "%llu", (unsigned long long)a.u); break;
                case 2:
                    n = snprintf(buf, sizeof buf, "%.6g", a.f);
                    if (!strpbrk(buf, ".eEn")) { buf[n++] = '.'; buf[n++] = '0'; }
                    break;
                case 3:
                    if (a.s.len) memcpy(dst + w, a.s.ptr, a.s.len);
                    w += a.s.len;
                    i++;
                    continue;
                case 4: n = snprintf(buf, sizeof buf, "%s", a.i ? "true" : "false"); break;
                default: n = 0;
            }
            if (n > 0) memcpy(dst + w, buf, (size_t)n);
            w += (size_t)(n > 0 ? n : 0);
            i++;
        } else {
            dst[w++] = fmt.ptr[i];
        }
    }
    dst[w] = '\0';
    jx_str out = { dst, w };
    return out;
}

/* ---- tensor ops: matmul, transpose, silu, softmax, causal_mask ---- */
static inline void jx_copy_elem(jx_tensor *dst, size_t di, const jx_tensor *src, size_t si) {
    if (jx_dtype_is_float(dst->dtype)) jx_put_f(dst, di, jx_get_f(src, si));
    else if (jx_dtype_is_unsigned(src->dtype)) jx_put_u(dst, di, jx_get_u(src, si));
    else jx_put_i(dst, di, jx_get_i(src, si));
}
static inline jx_tensor jx_new_shaped(const int64_t *shape, int32_t rank, int32_t dt, const char *dev) {
    size_t n = jx_shape_count(shape, rank);
    if (n > (size_t)INT64_MAX) jx_fail("tensor size overflow");
    jx_tensor t = jx_tensor_new(n, dt, dev);
    jx_set_shape(&t, shape, rank);
    return t;
}
static inline jx_tensor jx_like(jx_tensor a) {
    int64_t sh[JX_MAX_RANK];
    int32_t r = jx_rank(a);
    for (int32_t i = 0; i < r; i++) sh[i] = jx_dim(a, i);
    return jx_new_shaped(sh, r, a.dtype, a.dev);
}

#if defined(_MSC_VER)
#define JX_RESTRICT __restrict
#else
#define JX_RESTRICT restrict
#endif

/* Cache-vriendelijke matmul voor f64/f32: i-k-j-volgorde met 64x64-tiling en restrict-pointers.
   Per uitvoertegel wordt in double geaccumuleerd; k loopt strikt oplopend (zelfde optelvolgorde
   als de klassieke i-j-k-lus, dus bit-identieke uitkomsten). Puur standaard C11. */
static inline void jx_matmul_tiled(const jx_tensor *a, const jx_tensor *b, jx_tensor *o,
                                  size_t offa, size_t offb, size_t offc,
                                  int64_t m, int64_t k, int64_t n, int rb) {
    const int64_t T = 64;
    double acc[64][64];
    bool a64 = a->dtype == JX_F64, b64 = b->dtype == JX_F64;
    const double * JX_RESTRICT ad = (const double *)a->data;
    const double * JX_RESTRICT bd = (const double *)b->data;
    const float * JX_RESTRICT af = (const float *)a->data;
    const float * JX_RESTRICT bf = (const float *)b->data;
    for (int64_t ii = 0; ii < m; ii += T) {
        int64_t iend = ii + T < m ? ii + T : m;
        for (int64_t jj = 0; jj < n; jj += T) {
            int64_t jend = jj + T < n ? jj + T : n;
            for (int64_t i = ii; i < iend; i++)
                for (int64_t j = jj; j < jend; j++) acc[i - ii][j - jj] = 0.0;
            for (int64_t kk = 0; kk < k; kk += T) {
                int64_t kend = kk + T < k ? kk + T : k;
                for (int64_t i = ii; i < iend; i++) {
                    double * JX_RESTRICT crow = acc[i - ii];
                    for (int64_t p = kk; p < kend; p++) {
                        size_t ia = offa + (size_t)(i * k + p);
                        double aik = a64 ? ad[ia] : (double)af[ia];
                        if (rb == 1) {
                            size_t ib = offb + (size_t)p;
                            crow[0] += aik * (b64 ? bd[ib] : (double)bf[ib]);
                        } else {
                            size_t ib = offb + (size_t)(p * n);
                            if (b64) {
                                const double * JX_RESTRICT brow = bd + ib;
                                for (int64_t j = jj; j < jend; j++) crow[j - jj] += aik * brow[j];
                            } else {
                                const float * JX_RESTRICT brow = bf + ib;
                                for (int64_t j = jj; j < jend; j++) crow[j - jj] += aik * (double)brow[j];
                            }
                        }
                    }
                }
            }
            for (int64_t i = ii; i < iend; i++)
                for (int64_t j = jj; j < jend; j++)
                    jx_put_f(o, offc + (size_t)(i * n + j), acc[i - ii][j - jj]);
        }
    }
}

/* matmul: [..., M, K] @ [..., K, N] -> [..., M, N]; [..., M, K] @ [K] -> [..., M].
   Batch dimensions are broadcast (numpy rules). */
static inline jx_tensor jx_matmul(jx_tensor a, jx_tensor b) {
    int32_t ra = jx_rank(a), rb = jx_rank(b);
    if (ra < 2) jx_fail("matmul: left operand needs rank >= 2");
    if (rb < 1) jx_fail("matmul: right operand needs rank >= 1");
    if (a.dtype != b.dtype) jx_fail("matmul: dtype mismatch");
    int64_t m = jx_dim(a, ra - 2), k = jx_dim(a, ra - 1);
    int64_t kb = rb == 1 ? jx_dim(b, 0) : jx_dim(b, rb - 2);
    int64_t n = rb == 1 ? 1 : jx_dim(b, rb - 1);
    if (k != kb) { char m[160]; snprintf(m, sizeof m, "matmul inner dimension mismatch (%lld vs %lld)", (long long)k, (long long)kb); jx_fail(m); }
    int32_t bla = ra - 2, blb = rb == 1 ? 0 : rb - 2;
    int32_t nb = bla > blb ? bla : blb;
    int64_t bs[JX_MAX_RANK], ash[JX_MAX_RANK], bsh[JX_MAX_RANK];
    for (int32_t i = 0; i < nb; i++) {
        int32_t ia = bla - nb + i, ib = blb - nb + i;
        int64_t da = ia >= 0 ? jx_dim(a, ia) : 1;
        int64_t db = ib >= 0 ? jx_dim(b, ib) : 1;
        if (da != db && da != 1 && db != 1) jx_fail("matmul: batch dimensions do not match");
        bs[i] = da == 1 ? db : da;
        ash[i] = da; bsh[i] = db;
    }
    int64_t osh[JX_MAX_RANK];
    for (int32_t i = 0; i < nb; i++) osh[i] = bs[i];
    osh[nb] = m;
    int32_t orank = nb + 1;
    if (rb > 1) { osh[nb + 1] = n; orank = nb + 2; }
    jx_tensor o = jx_new_shaped(osh, orank, a.dtype, a.dev);
    size_t batches = 1;
    for (int32_t i = 0; i < nb; i++) batches *= (size_t)bs[i];
    bool fl = jx_dtype_is_float(a.dtype);
    bool uns = jx_dtype_is_unsigned(a.dtype);
    bool tiled = (a.dtype == JX_F64 || a.dtype == JX_F32) && m > 0 && n > 0;
    for (size_t bi = 0; bi < batches; bi++) {
        /* unravel batch index, map to a/b batch offsets with broadcasting */
        size_t rem = bi, offa = 0, offb = 0;
        size_t stride_a = (size_t)(m * k), stride_b = (size_t)(rb == 1 ? k : k * n);
        size_t idx[JX_MAX_RANK];
        for (int32_t i = nb - 1; i >= 0; i--) { idx[i] = bs[i] ? rem % (size_t)bs[i] : 0; if (bs[i]) rem /= (size_t)bs[i]; }
        size_t sa = 1, sb = 1;
        for (int32_t i = nb - 1; i >= 0; i--) {
            size_t ia = ash[i] == 1 ? 0 : idx[i];
            size_t ib = bsh[i] == 1 ? 0 : idx[i];
            offa += ia * sa; offb += ib * sb;
            sa *= (size_t)ash[i]; sb *= (size_t)bsh[i];
        }
        offa *= stride_a; offb *= stride_b;
        if (a.dtype == JX_F32 && rb > 1 && (jx_is_gpu_dev(a.dev) || jx_is_gpu_dev(b.dev)) &&
            jx_try_gpu_matmul_f32(((const float *)a.data) + offa, ((const float *)b.data) + offb, ((float *)o.data) + bi * (size_t)m * (size_t)n, m, n, k)) {
            continue;
        }
        if (tiled) {
            jx_matmul_tiled(&a, &b, &o, offa, offb, bi * (size_t)m * (size_t)n, m, k, n, rb);
            continue;
        }
        for (int64_t i = 0; i < m; i++) {
            for (int64_t j = 0; j < n; j++) {
                size_t oi = (bi * (size_t)m + (size_t)i) * (size_t)n + (size_t)j;
                if (fl) {
                    double acc = 0.0;
                    for (int64_t kk = 0; kk < k; kk++) {
                        double x = jx_get_f(&a, offa + (size_t)(i * k + kk));
                        double y = rb == 1 ? jx_get_f(&b, offb + (size_t)kk) : jx_get_f(&b, offb + (size_t)(kk * n + j));
                        acc += x * y;
                    }
                    jx_put_f(&o, oi, acc);
                } else if (uns) {
                    uint64_t acc = 0;
                    for (int64_t kk = 0; kk < k; kk++) {
                        uint64_t x = jx_get_u(&a, offa + (size_t)(i * k + kk));
                        uint64_t y = rb == 1 ? jx_get_u(&b, offb + (size_t)kk) : jx_get_u(&b, offb + (size_t)(kk * n + j));
                        acc += x * y;
                    }
                    jx_put_u(&o, oi, acc);
                } else {
                    int64_t acc = 0;
                    for (int64_t kk = 0; kk < k; kk++) {
                        int64_t x = jx_get_i(&a, offa + (size_t)(i * k + kk));
                        int64_t y = rb == 1 ? jx_get_i(&b, offb + (size_t)kk) : jx_get_i(&b, offb + (size_t)(kk * n + j));
                        acc = jx_add_i64(acc, jx_mul_i64(x, y)); /* N8 */
                    }
                    jx_put_i(&o, oi, acc);
                }
            }
        }
    }
    return o;
}

/* transpose: swap two axes (negative axes count from the end) */
static inline jx_tensor jx_transpose(jx_tensor a, int64_t x, int64_t y) {
    int32_t r = jx_rank(a);
    int64_t ax = x < 0 ? x + r : x, ay = y < 0 ? y + r : y;
    if (ax < 0 || ay < 0 || ax >= r || ay >= r) jx_fail("transpose axis out of range");
    int64_t sh[JX_MAX_RANK], osh[JX_MAX_RANK];
    for (int32_t i = 0; i < r; i++) sh[i] = jx_dim(a, i);
    for (int32_t i = 0; i < r; i++) osh[i] = sh[i];
    osh[ax] = sh[ay]; osh[ay] = sh[ax];
    jx_tensor o = jx_new_shaped(osh, r, a.dtype, a.dev);
    size_t istr[JX_MAX_RANK], ostr[JX_MAX_RANK];
    size_t st = 1;
    for (int32_t i = r - 1; i >= 0; i--) { istr[i] = st; st *= (size_t)sh[i]; }
    st = 1;
    for (int32_t i = r - 1; i >= 0; i--) { ostr[i] = st; st *= (size_t)osh[i]; }
    for (size_t oi = 0; oi < o.len; oi++) {
        size_t rem = oi, src = 0;
        for (int32_t i = 0; i < r; i++) {
            size_t c = ostr[i] ? rem / ostr[i] : 0;
            if (ostr[i]) rem %= ostr[i];
            /* coordinate c belongs to output axis i, which is input axis perm(i) */
            int32_t in_axis = i;
            if (i == ax) in_axis = (int32_t)ay; else if (i == ay) in_axis = (int32_t)ax;
            src += c * istr[in_axis];
        }
        jx_copy_elem(&o, oi, &a, src);
    }
    return o;
}

static inline jx_tensor jx_silu(jx_tensor a) {
    if (!jx_dtype_is_float(a.dtype)) jx_fail("silu requires a floating-point tensor");
    jx_tensor o = jx_like(a);
    for (size_t i = 0; i < a.len; i++) {
        double x = jx_get_f(&a, i);
        jx_put_f(&o, i, x / (1.0 + exp(-x)));
    }
    return o;
}

/* softmax along one axis (negative allowed), numerically stable (subtract max) */
static inline jx_tensor jx_softmax(jx_tensor a, int64_t axis) {
    if (!jx_dtype_is_float(a.dtype)) jx_fail("softmax requires a floating-point tensor");
    int32_t r = jx_rank(a);
    int64_t ax = axis < 0 ? axis + r : axis;
    if (ax < 0 || ax >= r) jx_fail("softmax axis out of range");
    jx_tensor o = jx_like(a);
    size_t inner = 1;
    for (int32_t i = (int32_t)ax + 1; i < r; i++) inner *= (size_t)jx_dim(a, i);
    size_t len = (size_t)jx_dim(a, (int32_t)ax);
    if (len == 0) return o;
    size_t outer = a.len / (len * inner);
    for (size_t ou = 0; ou < outer; ou++) {
        for (size_t in = 0; in < inner; in++) {
            size_t base = ou * len * inner + in;
            double mx = jx_get_f(&a, base);
            for (size_t j = 1; j < len; j++) { double v = jx_get_f(&a, base + j * inner); if (v > mx) mx = v; }
            double sum = 0.0;
            for (size_t j = 0; j < len; j++) {
                double e = exp(jx_get_f(&a, base + j * inner) - mx);
                jx_put_f(&o, base + j * inner, e);
                sum += e;
            }
            for (size_t j = 0; j < len; j++) jx_put_f(&o, base + j * inner, jx_get_f(&o, base + j * inner) / sum);
        }
    }
    return o;
}

/* causal mask: for [..., S, S], positions with column > row become -INFINITY */
static inline jx_tensor jx_causal_mask(jx_tensor a) {
    if (!jx_dtype_is_float(a.dtype)) jx_fail("causal_mask requires a floating-point tensor");
    int32_t r = jx_rank(a);
    if (r < 2) jx_fail("causal_mask requires rank >= 2");
    int64_t s1 = jx_dim(a, r - 2), s2 = jx_dim(a, r - 1);
    if (s1 != s2) jx_fail("causal_mask requires square last two dimensions");
    jx_tensor o = jx_like(a);
    size_t ss = (size_t)(s1 * s2);
    size_t blocks = ss ? a.len / ss : 0;
    for (size_t b = 0; b < blocks; b++) {
        for (int64_t i = 0; i < s1; i++) {
            for (int64_t j = 0; j < s2; j++) {
                size_t idx = b * ss + (size_t)(i * s2 + j);
                if (j > i) jx_put_f(&o, idx, -(double)INFINITY);
                else jx_copy_elem(&o, idx, &a, idx);
            }
        }
    }
    return o;
}

static inline void jx_try_fail(bool is_ok) { if (!is_ok) { exit(1); } }

/* Provided for Jinx programs that declare extern "C" write_stdout_bytes(ptr, len) -> i32
   (examples/05_streaming_pipeline.jnx). Standard C11 fwrite, so it works on Windows/MSVC as well.
   Returns the number of bytes written, or -1 on error. */
int32_t write_stdout_bytes(const char *ptr, size_t len) {
    size_t n;
    fflush(stdout);
    if (len == 0) return 0;
    if (ptr == NULL) return -1;
    n = fwrite(ptr, 1, len, stdout);
    fflush(stdout);
    return n == len ? (int32_t)n : -1;
}

/* ---- GB-62: PHP-laag (web/HTML), SQL-laag (geparametriseerde data) en JavaScript-laag (JSON) ----
   Alle resultaat-strings worden met jx_heap_alloc gemaakt en dus door de heap-tracker beheerd;
   str-bindingen tellen als wortels (zie roots_of in codegen_c.rs), zodat ze niet te vroeg worden
   vrijgegeven en niet lekken. */

static inline jx_str jx_web_alloc_str(size_t n) {
    char *p = (char *)jx_heap_alloc(n + 1);
    p[n] = '\0';
    jx_str r = { p, n };
    return r;
}

/* string concatenation (a + b) and byte-exact equality (a == b / a != b).
   The concat result is a heap string managed by the heap tracker; str bindings count as
   roots (see roots_of in codegen), so they are not freed too early and do not leak. */
static inline jx_str jx_str_concat(jx_str a, jx_str b) {
    if (a.len > (size_t)PTRDIFF_MAX - b.len) jx_fail("string + : resultaat te groot");
    jx_str out = jx_web_alloc_str(a.len + b.len);
    char *d = (char *)out.ptr;
    if (a.len) memcpy(d, a.ptr, a.len);
    if (b.len) memcpy(d + a.len, b.ptr, b.len);
    return out;
}
static inline bool jx_str_eq(jx_str a, jx_str b) {
    return a.len == b.len && (a.len == 0 || memcmp(a.ptr, b.ptr, a.len) == 0);
}

static inline bool jx_web_has_ctl(jx_str s) {
    for (size_t i = 0; i < s.len; i++) {
        unsigned char c = (unsigned char)s.ptr[i];
        if (c < 0x20 || c == 0x7f) return true;
    }
    return false;
}

/* html_escape: & < > " ' worden altijd HTML-entiteiten (XSS standaard onmogelijk). */
static inline jx_str jx_html_escape(jx_str s) {
    static const char *const rep[5] = { "&amp;", "&lt;", "&gt;", "&quot;", "&#39;" };
    size_t total = 0;
    for (size_t i = 0; i < s.len; i++) {
        char c = s.ptr[i];
        size_t add = c == '&' ? 5 : (c == '<' || c == '>') ? 4 : c == '"' ? 6 : c == '\'' ? 5 : 1; /* &quot; is 6 tekens (GB-64: off-by-one gefixt) */
        if (total > (size_t)PTRDIFF_MAX - add) jx_fail("html_escape: resultaat te groot");
        total += add;
    }
    jx_str out = jx_web_alloc_str(total);
    char *d = (char *)out.ptr;
    size_t w = 0;
    for (size_t i = 0; i < s.len; i++) {
        char c = s.ptr[i];
        int k = c == '&' ? 0 : c == '<' ? 1 : c == '>' ? 2 : c == '"' ? 3 : c == '\'' ? 4 : -1;
        if (k < 0) { d[w++] = c; }
        else { size_t n = strlen(rep[k]); memcpy(d + w, rep[k], n); w += n; }
    }
    return out;
}

static inline const char *jx_http_reason(int64_t st) {
    switch (st) {
        case 200: return "OK";
        case 201: return "Created";
        case 204: return "No Content";
        case 301: return "Moved Permanently";
        case 302: return "Found";
        case 304: return "Not Modified";
        case 400: return "Bad Request";
        case 401: return "Unauthorized";
        case 403: return "Forbidden";
        case 404: return "Not Found";
        case 405: return "Method Not Allowed";
        case 413: return "Payload Too Large";
        case 429: return "Too Many Requests";
        case 500: return "Internal Server Error";
        case 503: return "Service Unavailable";
        default: return "Status";
    }
}

static inline bool jx_http_ct_ok(jx_str ct) {
    if (ct.len == 0 || ct.len > 128) return false;
    for (size_t i = 0; i < ct.len; i++) {
        unsigned char c = (unsigned char)ct.ptr[i];
        bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') ||
                  c == '/' || c == ';' || c == '=' || c == ' ' || c == '-' || c == '.' || c == '+' || c == '_';
        if (!ok) return false;
    }
    return true;
}

/* http_response: bouwt een volledig HTTP/1.1-antwoord met verplichte veilige headers.
   CRLF-header-injectie (\r of \n, of andere stuurtekens) in content_type, een ongeldige
   statuscode of een ongeldig content-type wordt geweigerd: dan volgt een vaste 400-respons
   die niets van de invoer terugkaatst. */
static inline jx_str jx_http_response(int64_t status, jx_str ct, jx_str body) {
    bool bad = status < 100 || status > 599 || !jx_http_ct_ok(ct);
    if (bad) { status = 400; ct = jx_str_lit("text/plain; charset=utf-8"); body = jx_str_lit("400 Bad Request: ongeldige status of content-type geweigerd (header-injectie geblokkeerd)\n"); }
    const char *reason = jx_http_reason(status);
    char head[512];
    int n = snprintf(head, sizeof head,
        "HTTP/1.1 %lld %s\r\n"
        "Content-Type: %.*s\r\n"
        "Content-Length: %zu\r\n"
        "X-Content-Type-Options: nosniff\r\n"
        "X-Frame-Options: DENY\r\n"
        "Referrer-Policy: no-referrer\r\n"
        "Content-Security-Policy: default-src 'none'; frame-ancestors 'none'\r\n"
        "Cache-Control: no-store\r\n"
        "\r\n",
        (long long)status, reason, (int)ct.len, ct.ptr, body.len);
    if (n < 0 || (size_t)n >= sizeof head) jx_fail("http_response: header te groot");
    size_t hn = (size_t)n;
    if (body.len > (size_t)PTRDIFF_MAX - hn) jx_fail("http_response: body te groot");
    jx_str out = jx_web_alloc_str(hn + body.len);
    memcpy((char *)out.ptr, head, hn);
    if (body.len) memcpy((char *)out.ptr + hn, body.ptr, body.len);
    return out;
}

/* json_escape: escaped voor JSON-strings (zonder omringende aanhalingstekens). Naast " en \
   worden alle stuurtekens < 0x20 als \u00XX geschreven, en < > & als \u003C \u003E \u0026,
   plus U+2028/U+2029: zo kan <\/script> nooit uit een JSON-blok in HTML breken. */
static inline jx_str jx_json_escape(jx_str s) {
    size_t total = 0;
    for (size_t i = 0; i < s.len; i++) {
        unsigned char c = (unsigned char)s.ptr[i];
        size_t add = 1;
        if (c == '"' || c == '\\' || c == '\n' || c == '\r' || c == '\t' || c == '\b' || c == '\f') add = 2;
        else if (c < 0x20 || c == '<' || c == '>' || c == '&') add = 6;
        else if (c == 0xe2 && i + 2 < s.len && (unsigned char)s.ptr[i + 1] == 0x80 &&
                 ((unsigned char)s.ptr[i + 2] == 0xa8 || (unsigned char)s.ptr[i + 2] == 0xa9)) add = 6;
        if (total > (size_t)PTRDIFF_MAX - add) jx_fail("json_escape: resultaat te groot");
        total += add;
        if (add == 6 && c == 0xe2) i += 2;
    }
    jx_str out = jx_web_alloc_str(total);
    char *d = (char *)out.ptr;
    size_t w = 0;
    for (size_t i = 0; i < s.len; i++) {
        unsigned char c = (unsigned char)s.ptr[i];
        if (c == '"' || c == '\\') { d[w++] = '\\'; d[w++] = (char)c; }
        else if (c == '\n') { d[w++] = '\\'; d[w++] = 'n'; }
        else if (c == '\r') { d[w++] = '\\'; d[w++] = 'r'; }
        else if (c == '\t') { d[w++] = '\\'; d[w++] = 't'; }
        else if (c == '\b') { d[w++] = '\\'; d[w++] = 'b'; }
        else if (c == '\f') { d[w++] = '\\'; d[w++] = 'f'; }
        else if (c < 0x20 || c == '<' || c == '>' || c == '&') { snprintf(d + w, 7, "\\u%04X", (unsigned)c); w += 6; }
        else if (c == 0xe2 && i + 2 < s.len && (unsigned char)s.ptr[i + 1] == 0x80 &&
                 ((unsigned char)s.ptr[i + 2] == 0xa8 || (unsigned char)s.ptr[i + 2] == 0xa9)) {
            memcpy(d + w, (unsigned char)s.ptr[i + 2] == 0xa8 ? "\\u2028" : "\\u2029", 6);
            w += 6;
            i += 2;
        } else d[w++] = (char)c;
    }
    return out;
}

/* ---- SQL-laag: in-memory tabellen met uitsluitend geparametriseerde bewerkingen ----
   Er is geen SQL-tekstparser: een filterwaarde wordt altijd byte-voor-byte als letterlijke
   waarde vergeleken en nooit als query-logica uitgevoerd. Daardoor is SQL-injectie
   per constructie onmogelijk. */
#define JX_SQL_MAX_TABLES 16
#define JX_SQL_MAX_COLS 8
#define JX_SQL_MAX_ROWS 1024
#define JX_SQL_MAX_CELL 4096

typedef struct {
    bool used;
    char name[64];
    int32_t ncols;
    char cols[JX_SQL_MAX_COLS][64];
    int32_t nrows;
    char *cells[JX_SQL_MAX_ROWS][JX_SQL_MAX_COLS];
    uint32_t lens[JX_SQL_MAX_ROWS][JX_SQL_MAX_COLS];
    int32_t pending; /* rij die met sql_insert_begin is geopend en nog wordt gevuld, anders -1 */
} jx_sql_table;

static JX_THREAD_LOCAL jx_sql_table jx_sql_tables[JX_SQL_MAX_TABLES];

static inline bool jx_sql_name_ok(jx_str s) {
    if (s.len == 0 || s.len >= 64) return false;
    for (size_t i = 0; i < s.len; i++) {
        unsigned char c = (unsigned char)s.ptr[i];
        bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_';
        if (!ok) return false;
    }
    return true;
}

static inline bool jx_sql_eq(const char *a, size_t n, jx_str b) {
    return n == b.len && (n == 0 || memcmp(a, b.ptr, n) == 0);
}

static inline char *jx_sql_dup(jx_str s) {
    if (s.len > JX_SQL_MAX_CELL) jx_fail("sql: celwaarde langer dan 4096 bytes");
    char *p = (char *)jx_xmalloc(s.len + 1);
    if (s.len) memcpy(p, s.ptr, s.len);
    p[s.len] = '\0';
    return p;
}

static inline jx_sql_table *jx_sql_get(int64_t t) {
    if (t < 0 || t >= JX_SQL_MAX_TABLES || !jx_sql_tables[t].used) return NULL;
    return &jx_sql_tables[t];
}

static inline int32_t jx_sql_col(const jx_sql_table *tb, jx_str name) {
    for (int32_t c = 0; c < tb->ncols; c++) if (jx_sql_eq(tb->cols[c], strlen(tb->cols[c]), name)) return c;
    return -1;
}

/* Geeft een tabel-handle (0..15) terug, of -1 bij een ongeldige naam of als er geen ruimte is. */
static inline int64_t jx_sql_create(jx_str name) {
    if (!jx_sql_name_ok(name)) return -1;
    for (int64_t t = 0; t < JX_SQL_MAX_TABLES; t++) {
        if (!jx_sql_tables[t].used) {
            jx_sql_table *tb = &jx_sql_tables[t];
            memset(tb, 0, sizeof *tb);
            tb->used = true;
            memcpy(tb->name, name.ptr, name.len);
            tb->name[name.len] = '\0';
            tb->pending = -1;
            return t;
        }
    }
    return -1;
}

/* Voegt een kolom toe; geeft de kolomindex terug, of -1 bij fout (ongeldige naam, dubbel, vol). */
static inline int64_t jx_sql_add_column(int64_t t, jx_str col) {
    jx_sql_table *tb = jx_sql_get(t);
    if (!tb || !jx_sql_name_ok(col) || tb->ncols >= JX_SQL_MAX_COLS || tb->nrows > 0 || jx_sql_col(tb, col) >= 0) return -1;
    int32_t c = tb->ncols++;
    memcpy(tb->cols[c], col.ptr, col.len);
    tb->cols[c][col.len] = '\0';
    return c;
}

/* Opent een nieuwe, lege rij. Geeft het rijnummer terug of -1. */
static inline int64_t jx_sql_insert_begin(int64_t t) {
    jx_sql_table *tb = jx_sql_get(t);
    if (!tb || tb->ncols == 0 || tb->nrows >= JX_SQL_MAX_ROWS) return -1;
    int32_t r = tb->nrows++;
    for (int32_t c = 0; c < tb->ncols; c++) tb->cells[r][c] = jx_sql_dup(jx_str_lit(""));
    for (int32_t c = 0; c < tb->ncols; c++) tb->lens[r][c] = 0;
    tb->pending = r;
    return r;
}

/* Zet een celwaarde in de laatst geopende rij. De waarde wordt letterlijk gekopieerd. */
static inline bool jx_sql_insert_set(int64_t t, jx_str col, jx_str value) {
    jx_sql_table *tb = jx_sql_get(t);
    if (!tb || tb->pending < 0) return false;
    int32_t c = jx_sql_col(tb, col);
    if (c < 0) return false;
    free(tb->cells[tb->pending][c]);
    tb->cells[tb->pending][c] = jx_sql_dup(value); tb->lens[tb->pending][c] = (uint32_t)value.len;
    return true;
}

static inline int64_t jx_sql_count_where(int64_t t, jx_str col, jx_str value) {
    jx_sql_table *tb = jx_sql_get(t);
    if (!tb) return -1;
    int32_t c = jx_sql_col(tb, col);
    if (c < 0) return -1;
    int64_t n = 0;
    for (int32_t r = 0; r < tb->nrows; r++) if (jx_sql_eq(tb->cells[r][c], tb->lens[r][c], value)) n++;
    return n;
}

/* SELECT * WHERE col = <parameter>: rijen als regels, cellen gescheiden door " | ". */
static inline jx_str jx_sql_select_where(int64_t t, jx_str col, jx_str value) {
    jx_sql_table *tb = jx_sql_get(t);
    int32_t c = tb ? jx_sql_col(tb, col) : -1;
    if (!tb || c < 0) return jx_web_alloc_str(0);
    size_t total = 0;
    for (int32_t r = 0; r < tb->nrows; r++) {
        if (!jx_sql_eq(tb->cells[r][c], tb->lens[r][c], value)) continue;
        for (int32_t k = 0; k < tb->ncols; k++) total += tb->lens[r][k] + (k + 1 < tb->ncols ? 3 : 1);
    }
    jx_str out = jx_web_alloc_str(total);
    char *d = (char *)out.ptr;
    size_t w = 0;
    for (int32_t r = 0; r < tb->nrows; r++) {
        if (!jx_sql_eq(tb->cells[r][c], tb->lens[r][c], value)) continue;
        for (int32_t k = 0; k < tb->ncols; k++) {
            size_t n = tb->lens[r][k];
            memcpy(d + w, tb->cells[r][k], n);
            w += n;
            if (k + 1 < tb->ncols) { memcpy(d + w, " | ", 3); w += 3; }
            else d[w++] = '\n';
        }
    }
    return out;
}

/* SUM(sum_col) WHERE where_col = <parameter>. Niet-numerieke cellen tellen niet mee. */
static inline double jx_sql_sum_where(int64_t t, jx_str sum_col, jx_str where_col, jx_str value) {
    jx_sql_table *tb = jx_sql_get(t);
    if (!tb) return 0.0;
    int32_t sc = jx_sql_col(tb, sum_col), wc = jx_sql_col(tb, where_col);
    if (sc < 0 || wc < 0) return 0.0;
    double sum = 0.0;
    for (int32_t r = 0; r < tb->nrows; r++) {
        if (!jx_sql_eq(tb->cells[r][wc], tb->lens[r][wc], value)) continue;
        char *end = NULL;
        double v = strtod(tb->cells[r][sc], &end);
        if (end != tb->cells[r][sc] && end && *end == '\0') sum += v;
    }
    return sum;
}

/* sql_escape: maakt van een waarde een veilig SQL-stringliteral ('...' met '' voor elke ').
   Alleen bedoeld voor export/weergave; de JNX-querylaag zelf gebruikt altijd parameters. */
static inline jx_str jx_sql_escape(jx_str s) {
    size_t total = 2;
    for (size_t i = 0; i < s.len; i++) {
        size_t add = (s.ptr[i] == '\'' || s.ptr[i] == '\\') ? 2 : 1;
        if (total > (size_t)PTRDIFF_MAX - add) jx_fail("sql_escape: resultaat te groot");
        total += add;
    }
    jx_str out = jx_web_alloc_str(total);
    char *d = (char *)out.ptr;
    size_t w = 0;
    d[w++] = '\'';
    for (size_t i = 0; i < s.len; i++) {
        char c = s.ptr[i];
        if (c == '\'') { d[w++] = '\''; d[w++] = '\''; }
        else if (c == '\\') { d[w++] = '\\'; d[w++] = '\\'; }
        else d[w++] = c;
    }
    d[w++] = '\'';
    return out;
}


/* ---- GB-64: CSS, HTML-markup, HTTP-client-bouwstenen, YAML/TOML-config, lineaire regex,
   veilige shell-argumenten en TypeScript-stijl schemavalidatie ----
   Alle str-resultaten komen uit jx_web_alloc_str (heap-tracker). Geweigerde invoer geeft
   een lege string (str-functies) of false (bool-functies) terug: fail-closed. */

static inline unsigned char jx_lc(unsigned char c) { return (c >= 'A' && c <= 'Z') ? (unsigned char)(c + 32) : c; }

static inline bool jx_has_ci(jx_str s, const char *needle) {
    size_t n = strlen(needle);
    if (n == 0 || s.len < n) return false;
    for (size_t i = 0; i + n <= s.len; i++) {
        size_t j = 0;
        while (j < n && jx_lc((unsigned char)s.ptr[i + j]) == (unsigned char)needle[j]) j++;
        if (j == n) return true;
    }
    return false;
}

static inline bool jx_ctl_or_del(jx_str s) {
    for (size_t i = 0; i < s.len; i++) {
        unsigned char c = (unsigned char)s.ptr[i];
        if (c < 0x20 || c == 0x7f) return true;
    }
    return false;
}

static inline jx_str jx_empty_str(void) { return jx_web_alloc_str(0); }

static inline bool jx_is_alnum(unsigned char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9');
}

/* --- CSS --- */

/* Normaliseert voor de gevarenscan: kleine letters, commentaar, escapes, witruimte en NUL-bytes weg. */
static inline bool jx_css_danger(jx_str s) {
    char *buf = (char *)jx_xmalloc(s.len + 1);
    size_t w = 0, i = 0;
    while (i < s.len) {
        unsigned char c = (unsigned char)s.ptr[i];
        if (c == '/' && i + 1 < s.len && s.ptr[i + 1] == '*') {
            i += 2;
            while (i + 1 < s.len && !(s.ptr[i] == '*' && s.ptr[i + 1] == '/')) i++;
            i = (i + 1 < s.len) ? i + 2 : s.len;
            continue;
        }
        if (c == '\\') {
            i++;
            size_t h = 0;
            while (i < s.len && h < 6 && isxdigit((unsigned char)s.ptr[i])) { i++; h++; }
            if (h > 0) {
                /* hex-escape decoderen zodat \6a avascript: ook als javascript: wordt herkend */
                size_t k = i - h;
                unsigned v = 0;
                for (; k < i; k++) { unsigned char hc = (unsigned char)s.ptr[k]; int x = (hc >= '0' && hc <= '9') ? hc - '0' : (hc >= 'a' && hc <= 'f') ? hc - 'a' + 10 : (hc >= 'A' && hc <= 'F') ? hc - 'A' + 10 : 0; v = v * 16 + (unsigned)(x < 0 ? 0 : x); }
                if (i < s.len && (s.ptr[i] == ' ' || s.ptr[i] == '\t' || s.ptr[i] == '\n')) i++;
                if (v > 0 && v < 0x80) buf[w++] = (char)jx_lc((unsigned char)v);
                continue;
            }
            if (i < s.len) { buf[w++] = (char)jx_lc((unsigned char)s.ptr[i]); i++; }
            continue;
        }
        i++;
        if (c == 0 || c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f') continue;
        buf[w++] = (char)jx_lc(c);
    }
    jx_str n = { buf, w };
    bool bad = jx_has_ci(n, "javascript:") || jx_has_ci(n, "vbscript:") || jx_has_ci(n, "expression(") ||
               jx_has_ci(n, "@import") || jx_has_ci(n, "</style") || jx_has_ci(n, "<") ||
               jx_has_ci(n, "behavior:") || jx_has_ci(n, "-moz-binding") || jx_has_ci(n, "@charset");
    free(buf);
    return bad;
}

/* css_escape: elk teken buiten [A-Za-z0-9_-] wordt \HH  (hex + spatie). Stuurtekens,
   DEL en gevaarlijke constructies geven een lege string. */
static inline jx_str jx_css_escape(jx_str s) {
    static const char hex[] = "0123456789abcdef";
    if (s.len > 65536 || jx_ctl_or_del(s) || jx_css_danger(s)) return jx_empty_str();
    size_t total = 0;
    for (size_t i = 0; i < s.len; i++) {
        unsigned char c = (unsigned char)s.ptr[i];
        total += (jx_is_alnum(c) || c == '_' || c == '-') ? 1 : 4;
    }
    jx_str out = jx_web_alloc_str(total);
    char *d = (char *)out.ptr;
    size_t w = 0;
    for (size_t i = 0; i < s.len; i++) {
        unsigned char c = (unsigned char)s.ptr[i];
        if (jx_is_alnum(c) || c == '_' || c == '-') d[w++] = (char)c;
        else { d[w++] = '\\'; d[w++] = hex[c >> 4]; d[w++] = hex[c & 15]; d[w++] = ' '; }
    }
    return out;
}

static inline bool jx_css_selector_ok(jx_str s) {
    if (s.len == 0 || s.len > 256) return false;
    for (size_t i = 0; i < s.len; i++) {
        unsigned char c = (unsigned char)s.ptr[i];
        bool ok = jx_is_alnum(c) || c == ' ' || c == '#' || c == '.' || c == '-' || c == '_' || c == ':' ||
                  c == '>' || c == '+' || c == '~' || c == '*' || c == '[' || c == ']' || c == '=' ||
                  c == '"' || c == '\'' || c == ',';
        if (!ok) return false;
    }
    return !jx_css_danger(s);
}

static inline bool jx_css_prop_ok(jx_str s) {
    if (s.len == 0 || s.len > 64) return false;
    for (size_t i = 0; i < s.len; i++) {
        unsigned char c = (unsigned char)s.ptr[i];
        if (!((c >= 'a' && c <= 'z') || c == '-')) return false;
    }
    return true;
}

static inline bool jx_css_value_ok(jx_str s) {
    if (s.len == 0 || s.len > 1024 || jx_ctl_or_del(s) || jx_css_danger(s)) return false;
    for (size_t i = 0; i < s.len; i++) {
        unsigned char c = (unsigned char)s.ptr[i];
        bool ok = jx_is_alnum(c) || c == ' ' || c == '#' || c == '.' || c == '-' || c == '_' || c == '%' ||
                  c == ',' || c == '(' || c == ')' || c == '/' || c == '"' || c == '\'' || c == '+' || c == '!';
        if (!ok) return false;
    }
    return true;
}

/* css_rule: "selector { prop: val; }" alleen als alle drie de delen veilig zijn, anders "". */
static inline jx_str jx_css_rule(jx_str sel, jx_str prop, jx_str val) {
    if (!jx_css_selector_ok(sel) || !jx_css_prop_ok(prop) || !jx_css_value_ok(val)) return jx_empty_str();
    size_t total = sel.len + 3 + prop.len + 2 + val.len + 3;
    jx_str out = jx_web_alloc_str(total);
    char *d = (char *)out.ptr;
    size_t w = 0;
    memcpy(d + w, sel.ptr, sel.len); w += sel.len;
    memcpy(d + w, " { ", 3); w += 3;
    memcpy(d + w, prop.ptr, prop.len); w += prop.len;
    memcpy(d + w, ": ", 2); w += 2;
    memcpy(d + w, val.ptr, val.len); w += val.len;
    memcpy(d + w, "; }", 3); w += 3;
    return out;
}

/* --- HTML-markup --- */

static inline bool jx_html_tag_allowed(jx_str t) {
    static const char *const ok[] = { "div", "p", "span", "h1", "h2", "h3", "ul", "ol", "li", "a",
                                      "section", "article", "header", "footer", "nav", "main",
                                      "button", "code", "pre", "strong", "em", "table", "tr", "td", "th" };
    for (size_t i = 0; i < sizeof ok / sizeof ok[0]; i++) {
        if (t.len == strlen(ok[i]) && memcmp(t.ptr, ok[i], t.len) == 0) return true;
    }
    return false;
}

/* html_tag: <tag>html_escape(text)</tag>; tag moet op de allowlist staan (dus nooit script,
   iframe, svg, of een tag met attributen/on*-handlers), anders "". */
static inline jx_str jx_html_tag(jx_str tag, jx_str text) {
    if (!jx_html_tag_allowed(tag) || text.len > (size_t)PTRDIFF_MAX / 8) return jx_empty_str();
    jx_str esc = jx_html_escape(text);
    size_t total = 1 + tag.len + 1 + esc.len + 2 + tag.len + 1;
    jx_str out = jx_web_alloc_str(total);
    char *d = (char *)out.ptr;
    size_t w = 0;
    d[w++] = '<'; memcpy(d + w, tag.ptr, tag.len); w += tag.len; d[w++] = '>';
    memcpy(d + w, esc.ptr, esc.len); w += esc.len;
    d[w++] = '<'; d[w++] = '/'; memcpy(d + w, tag.ptr, tag.len); w += tag.len; d[w++] = '>';
    return out;
}

/* --- HTTP-client-bouwstenen (SSRF- en CRLF-veilig) --- */

static inline bool jx_parse_num(const char *p, size_t n, uint64_t *out) {
    if (n == 0) return false;
    uint64_t v = 0;
    size_t i = 0;
    int base = 10;
    if (n > 2 && p[0] == '0' && (p[1] == 'x' || p[1] == 'X')) { base = 16; i = 2; if (i == n) return false; }
    else if (n > 1 && p[0] == '0') { base = 8; }
    for (; i < n; i++) {
        unsigned char c = (unsigned char)p[i];
        int dg;
        if (c >= '0' && c <= '9') dg = c - '0';
        else if (c >= 'a' && c <= 'f') dg = c - 'a' + 10;
        else if (c >= 'A' && c <= 'F') dg = c - 'A' + 10;
        else return false;
        if (dg >= base) return false;
        if (v > (UINT64_MAX - (uint64_t)dg) / (uint64_t)base) return false;
        v = v * (uint64_t)base + (uint64_t)dg;
    }
    *out = v;
    return true;
}

/* Probeert de host als IPv4 te lezen (ook decimaal, octaal, hex en verkorte vormen). */
static inline int jx_host_ipv4(jx_str h, uint32_t *ip) {
    uint64_t part[4];
    size_t np = 0, start = 0;
    for (size_t i = 0; i <= h.len; i++) {
        if (i == h.len || h.ptr[i] == '.') {
            if (np >= 4) return 0;
            if (!jx_parse_num(h.ptr + start, i - start, &part[np])) return 0;
            np++;
            start = i + 1;
        }
    }
    uint64_t v;
    switch (np) {
        case 1: v = part[0]; if (v > 0xffffffffULL) return 0; break;
        case 2: if (part[0] > 255 || part[1] > 0xffffffULL) return 0; v = (part[0] << 24) | part[1]; break;
        case 3: if (part[0] > 255 || part[1] > 255 || part[2] > 0xffffULL) return 0; v = (part[0] << 24) | (part[1] << 16) | part[2]; break;
        case 4: if (part[0] > 255 || part[1] > 255 || part[2] > 255 || part[3] > 255) return 0;
                v = (part[0] << 24) | (part[1] << 16) | (part[2] << 8) | part[3]; break;
        default: return 0;
    }
    *ip = (uint32_t)v;
    return 1;
}

static inline bool jx_ipv4_blocked(uint32_t ip) {
    unsigned a = ip >> 24, b = (ip >> 16) & 255;
    if (a == 0 || a == 10 || a == 127) return true;
    if (a == 169 && b == 254) return true;
    if (a == 172 && b >= 16 && b <= 31) return true;
    if (a == 192 && b == 168) return true;
    if (a == 100 && b >= 64 && b <= 127) return true;
    if (a >= 224) return true; /* multicast, gereserveerd, broadcast */
    return false;
}

static inline int jx_hexval(unsigned char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

/* Leest een IPv6-literal (zonder blokhaken). Geeft 1 bij succes. */
static inline int jx_parse_ipv6(jx_str h, unsigned char out[16]) {
    unsigned char left[16], right[16];
    size_t nl = 0, nr = 0;
    int dbl = -1;
    size_t i = 0;
    memset(left, 0, 16); memset(right, 0, 16);
    if (h.len == 0) return 0;
    while (i < h.len) {
        if (h.ptr[i] == ':') {
            if (i + 1 < h.len && h.ptr[i + 1] == ':') { if (dbl >= 0) return 0; dbl = (int)nl; i += 2; if (i >= h.len) break; continue; }
            return 0;
        }
        /* IPv4-staart zoals ::ffff:127.0.0.1 */
        size_t j = i;
        bool dot = false;
        while (j < h.len && h.ptr[j] != ':') { if (h.ptr[j] == '.') dot = true; j++; }
        unsigned char grp[2];
        if (dot) {
            jx_str t = { h.ptr + i, j - i };
            uint32_t v4;
            if (j != h.len || !jx_host_ipv4(t, &v4)) return 0;
            unsigned char b4[4] = { (unsigned char)(v4 >> 24), (unsigned char)(v4 >> 16), (unsigned char)(v4 >> 8), (unsigned char)v4 };
            for (int k = 0; k < 4; k++) { if (dbl < 0) { if (nl >= 16) return 0; left[nl++] = b4[k]; } else { if (nr >= 16) return 0; right[nr++] = b4[k]; } }
            i = j;
            break;
        }
        unsigned v = 0;
        size_t nd = 0;
        while (i < h.len && h.ptr[i] != ':') {
            int x = jx_hexval((unsigned char)h.ptr[i]);
            if (x < 0 || nd >= 4) return 0;
            v = v * 16 + (unsigned)x; nd++; i++;
        }
        if (nd == 0) return 0;
        grp[0] = (unsigned char)(v >> 8); grp[1] = (unsigned char)v;
        for (int k = 0; k < 2; k++) { if (dbl < 0) { if (nl >= 16) return 0; left[nl++] = grp[k]; } else { if (nr >= 16) return 0; right[nr++] = grp[k]; } }
        if (i < h.len) {
            if (h.ptr[i + 1 < h.len ? i + 1 : i] == ':' && i + 1 < h.len) { if (dbl >= 0) return 0; dbl = (int)nl; i += 2; }
            else { i++; if (i >= h.len) return 0; }
        }
    }
    if (dbl < 0) { if (nl != 16) return 0; memcpy(out, left, 16); return 1; }
    if (nl + nr > 16) return 0;
    memset(out, 0, 16);
    memcpy(out, left, nl);
    memcpy(out + 16 - nr, right, nr);
    return 1;
}

static inline bool jx_ipv6_blocked(const unsigned char a[16]) {
    bool zero15 = true;
    for (int i = 0; i < 15; i++) if (a[i]) zero15 = false;
    if (zero15 && (a[15] == 0 || a[15] == 1)) return true; /* :: en ::1 */
    if ((a[0] & 0xfe) == 0xfc) return true;               /* fc00::/7 uniek lokaal */
    if (a[0] == 0xfe && (a[1] & 0xc0) == 0x80) return true; /* fe80::/10 link-lokaal */
    if (a[0] == 0xff) return true;                         /* multicast */
    bool mapped = true;
    for (int i = 0; i < 10; i++) if (a[i]) mapped = false;
    if (mapped && a[10] == 0xff && a[11] == 0xff) {
        uint32_t v4 = ((uint32_t)a[12] << 24) | ((uint32_t)a[13] << 16) | ((uint32_t)a[14] << 8) | a[15];
        return jx_ipv4_blocked(v4);
    }
    bool compat = true;
    for (int i = 0; i < 12; i++) if (a[i]) compat = false;
    if (compat) {
        uint32_t v4 = ((uint32_t)a[12] << 24) | ((uint32_t)a[13] << 16) | ((uint32_t)a[14] << 8) | a[15];
        return jx_ipv4_blocked(v4);
    }
    /* NAT64 64:ff9b::/96 */
    if (a[0] == 0 && a[1] == 0x64 && a[2] == 0xff && a[3] == 0x9b) {
        bool mid = true;
        for (int i = 4; i < 12; i++) if (a[i]) mid = false;
        if (mid) {
            uint32_t v4 = ((uint32_t)a[12] << 24) | ((uint32_t)a[13] << 16) | ((uint32_t)a[14] << 8) | a[15];
            return jx_ipv4_blocked(v4);
        }
    }
    return false;
}

static inline bool jx_host_blocked(jx_str h) {
    while (h.len > 0 && h.ptr[h.len - 1] == '.') h.len--;
    if (h.len == 0) return true;
    for (size_t i = 0; i < h.len; i++) {
        unsigned char c = (unsigned char)h.ptr[i];
        if (c >= 0x80 || c == '%' || c <= 0x20) return true;
    }
    if (h.ptr[0] == '[') {
        if (h.len < 3 || h.ptr[h.len - 1] != ']') return true;
        jx_str inner = { h.ptr + 1, h.len - 2 };
        unsigned char a[16];
        if (!jx_parse_ipv6(inner, a)) return true;
        return jx_ipv6_blocked(a);
    }
    /* kleine letters voor naamvergelijking */
    char *lb = (char *)jx_xmalloc(h.len + 1);
    for (size_t i = 0; i < h.len; i++) lb[i] = (char)jx_lc((unsigned char)h.ptr[i]);
    jx_str l = { lb, h.len };
    bool bad = false;
    static const char *const names[] = { "localhost", "metadata", "metadata.google.internal", "instance-data" };
    for (size_t k = 0; k < sizeof names / sizeof names[0]; k++) {
        if (l.len == strlen(names[k]) && memcmp(l.ptr, names[k], l.len) == 0) bad = true;
    }
    static const char *const suf[] = { ".localhost", ".local", ".internal", ".localdomain" };
    for (size_t k = 0; k < sizeof suf / sizeof suf[0]; k++) {
        size_t n = strlen(suf[k]);
        if (l.len > n && memcmp(l.ptr + l.len - n, suf[k], n) == 0) bad = true;
    }
    if (!bad) {
        uint32_t ip;
        int r = jx_host_ipv4(l, &ip);
        if (r == 1) bad = jx_ipv4_blocked(ip);
        else {
            /* lijkt op een numeriek adres maar is niet te ontleden: weigeren */
            bool numeric = true;
            for (size_t i = 0; i < l.len; i++) {
                unsigned char c = (unsigned char)l.ptr[i];
                if (!(isxdigit(c) || c == '.' || c == 'x')) numeric = false;
            }
            if (numeric) bad = true;
            for (size_t i = 0; i < l.len; i++) {
                unsigned char c = (unsigned char)l.ptr[i];
                if (!(jx_is_alnum(c) || c == '-' || c == '.' || c == '_')) bad = true;
            }
        }
    }
    free(lb);
    return bad;
}

/* http_url_safe: alleen http:// of https:// naar een publieke host. */
static inline bool jx_http_url_safe(jx_str u) {
    if (u.len == 0 || u.len > 2048 || jx_ctl_or_del(u)) return false;
    for (size_t i = 0; i < u.len; i++) {
        unsigned char c = (unsigned char)u.ptr[i];
        if (c == ' ' || c == '\\' || c >= 0x80) return false;
    }
    size_t p;
    if (u.len > 7 && jx_lc((unsigned char)u.ptr[0]) == 'h') {
        char sc[8];
        size_t n = u.len < 8 ? u.len : 8;
        for (size_t i = 0; i < n; i++) sc[i] = (char)jx_lc((unsigned char)u.ptr[i]);
        if (n >= 7 && memcmp(sc, "http://", 7) == 0) p = 7;
        else if (n >= 8 && memcmp(sc, "https://", 8) == 0) p = 8;
        else return false;
    } else return false;
    size_t e = p;
    while (e < u.len && u.ptr[e] != '/' && u.ptr[e] != '?' && u.ptr[e] != '#') e++;
    if (e == p) return false;
    jx_str auth = { u.ptr + p, e - p };
    for (size_t i = 0; i < auth.len; i++) if (auth.ptr[i] == '@') return false; /* userinfo */
    /* poort afsplitsen */
    jx_str host = auth;
    if (auth.ptr[0] == '[') {
        size_t rb = 0;
        while (rb < auth.len && auth.ptr[rb] != ']') rb++;
        if (rb >= auth.len) return false;
        if (rb + 1 < auth.len) {
            if (auth.ptr[rb + 1] != ':') return false;
            if (rb + 2 == auth.len) return false;
            for (size_t i = rb + 2; i < auth.len; i++) if (auth.ptr[i] < '0' || auth.ptr[i] > '9') return false;
        }
        host.len = rb + 1;
    } else {
        size_t colon = auth.len;
        for (size_t i = 0; i < auth.len; i++) if (auth.ptr[i] == ':') { if (colon != auth.len) return false; colon = i; }
        if (colon != auth.len) {
            if (colon + 1 == auth.len) return false;
            for (size_t i = colon + 1; i < auth.len; i++) if (auth.ptr[i] < '0' || auth.ptr[i] > '9') return false;
            host.len = colon;
        }
    }
    return !jx_host_blocked(host);
}

static inline bool jx_host_header_ok(jx_str h) {
    if (h.len == 0 || h.len > 253 + 8) return false;
    size_t hostlen = h.len;
    /* optionele poort */
    size_t colon = h.len;
    if (h.ptr[0] == '[') {
        size_t rb = 0;
        while (rb < h.len && h.ptr[rb] != ']') rb++;
        if (rb >= h.len) return false;
        if (rb + 1 < h.len) {
            if (h.ptr[rb + 1] != ':' || rb + 2 == h.len) return false;
            for (size_t i = rb + 2; i < h.len; i++) if (h.ptr[i] < '0' || h.ptr[i] > '9') return false;
        }
        hostlen = rb + 1;
    } else {
        for (size_t i = 0; i < h.len; i++) if (h.ptr[i] == ':') { if (colon != h.len) return false; colon = i; }
        if (colon != h.len) {
            if (colon + 1 == h.len) return false;
            for (size_t i = colon + 1; i < h.len; i++) if (h.ptr[i] < '0' || h.ptr[i] > '9') return false;
            hostlen = colon;
        }
    }
    jx_str host = { h.ptr, hostlen };
    for (size_t i = 0; i < host.len; i++) {
        unsigned char c = (unsigned char)host.ptr[i];
        if (!(jx_is_alnum(c) || c == '-' || c == '.' || c == '[' || c == ']' || c == ':')) return false;
    }
    return !jx_host_blocked(host);
}

static inline bool jx_path_ok(jx_str p) {
    if (p.len == 0 || p.len > 2048 || p.ptr[0] != '/') return false;
    for (size_t i = 0; i < p.len; i++) {
        unsigned char c = (unsigned char)p.ptr[i];
        if (c <= 0x20 || c >= 0x7f) return false;
    }
    return true;
}

/* http_request_build: bouwt een HTTP/1.1-verzoek; ongeldige methode/host/pad geeft "". */
static inline jx_str jx_http_request_build(jx_str m, jx_str host, jx_str path) {
    bool mok = (m.len == 3 && (memcmp(m.ptr, "GET", 3) == 0 || memcmp(m.ptr, "PUT", 3) == 0)) ||
               (m.len == 4 && memcmp(m.ptr, "POST", 4) == 0) ||
               (m.len == 6 && memcmp(m.ptr, "DELETE", 6) == 0);
    if (!mok || !jx_host_header_ok(host) || !jx_path_ok(path)) return jx_empty_str();
    static const char tail[] = " HTTP/1.1\r\nHost: ";
    static const char end[] = "\r\nUser-Agent: jinx/0.1\r\nAccept: */*\r\nConnection: close\r\n\r\n";
    size_t total = m.len + 1 + path.len + (sizeof tail - 1) + host.len + (sizeof end - 1);
    jx_str out = jx_web_alloc_str(total);
    char *d = (char *)out.ptr;
    size_t w = 0;
    memcpy(d + w, m.ptr, m.len); w += m.len;
    d[w++] = ' ';
    memcpy(d + w, path.ptr, path.len); w += path.len;
    memcpy(d + w, tail, sizeof tail - 1); w += sizeof tail - 1;
    memcpy(d + w, host.ptr, host.len); w += host.len;
    memcpy(d + w, end, sizeof end - 1); w += sizeof end - 1;
    return out;
}

/* --- YAML/TOML-config --- */

static inline bool jx_cfg_key_ok(jx_str k) {
    if (k.len == 0 || k.len > 128) return false;
    for (size_t i = 0; i < k.len; i++) {
        unsigned char c = (unsigned char)k.ptr[i];
        if (!(jx_is_alnum(c) || c == '_' || c == '-' || c == '.')) return false;
    }
    return true;
}

static inline bool jx_is_space(char c) { return c == ' ' || c == '\t'; }

/* config_get: zoekt "key: value" (YAML) of "key = value" (TOML), eerste treffer wint.
   Waarden tussen ' of " worden uitgepakt; commentaar " #" wordt weggehaald. Niet gevonden: "". */
static inline jx_str jx_config_get(jx_str doc, jx_str key) {
    if (!jx_cfg_key_ok(key) || doc.len > (1u << 24)) return jx_empty_str();
    for (size_t i = 0; i < doc.len; i++) if (doc.ptr[i] == '\0') return jx_empty_str();
    size_t ls = 0;
    while (ls < doc.len) {
        size_t le = ls;
        while (le < doc.len && doc.ptr[le] != '\n') le++;
        size_t a = ls, b = le;
        while (a < b && jx_is_space(doc.ptr[a])) a++;
        while (b > a && (jx_is_space(doc.ptr[b - 1]) || doc.ptr[b - 1] == '\r')) b--;
        ls = le + 1;
        if (a >= b || doc.ptr[a] == '#' || doc.ptr[a] == '[') continue;
        if (b - a <= key.len || memcmp(doc.ptr + a, key.ptr, key.len) != 0) continue;
        size_t p = a + key.len;
        while (p < b && jx_is_space(doc.ptr[p])) p++;
        if (p >= b || (doc.ptr[p] != ':' && doc.ptr[p] != '=')) continue;
        p++;
        while (p < b && jx_is_space(doc.ptr[p])) p++;
        size_t q = b;
        if (p < q && (doc.ptr[p] == '"' || doc.ptr[p] == '\'')) {
            char qc = doc.ptr[p];
            size_t r = p + 1;
            while (r < q && doc.ptr[r] != qc) r++;
            if (r >= q) continue; /* niet-afgesloten quote: regel overslaan */
            p++;
            q = r;
        } else {
            for (size_t r = p; r < q; r++) {
                if (doc.ptr[r] == '#' && (r == p || jx_is_space(doc.ptr[r - 1]))) { q = r; break; }
            }
            while (q > p && jx_is_space(doc.ptr[q - 1])) q--;
        }
        jx_str out = jx_web_alloc_str(q - p);
        memcpy((char *)out.ptr, doc.ptr + p, q - p);
        return out;
    }
    return jx_empty_str();
}

/* --- Lineaire regex (Thompson-NFA + Pike-VM, geen backtracking) --- */

enum { JX_RE_CHAR, JX_RE_ANY, JX_RE_CLASS, JX_RE_SPLIT, JX_RE_JMP, JX_RE_BOL, JX_RE_EOL, JX_RE_MATCH };

typedef struct {
    int op;
    int x, y;
    unsigned char c;
    unsigned char cls[32];
    bool neg;
} jx_re_ins;

typedef struct { int start; int *outs; int n, cap; } jx_re_frag;

typedef struct {
    const char *p;
    size_t n, pos;
    jx_re_ins *ins;
    int nins, cap;
    int depth;
    bool err;
    int *pool;
    int npool, poolcap;
} jx_re_comp;

static inline int jx_re_emit(jx_re_comp *c, int op) {
    if (c->nins >= c->cap) { c->err = true; return 0; }
    jx_re_ins *s = &c->ins[c->nins];
    memset(s, 0, sizeof *s);
    s->op = op; s->x = -1; s->y = -1;
    return c->nins++;
}

static inline void jx_re_addout(jx_re_comp *c, jx_re_frag *f, int slot) {
    if (f->n >= f->cap) {
        int nc = f->cap ? f->cap * 2 : 4;
        int *no = (int *)realloc(f->outs, (size_t)nc * sizeof(int));
        if (!no) { c->err = true; return; }
        f->outs = no; f->cap = nc;
    }
    f->outs[f->n++] = slot;
}

static inline void jx_re_patch(jx_re_comp *c, jx_re_frag *f, int target) {
    for (int i = 0; i < f->n; i++) {
        int slot = f->outs[i];
        if (slot & 1) c->ins[slot >> 1].y = target; else c->ins[slot >> 1].x = target;
    }
}

static inline jx_re_frag jx_re_atom_frag(jx_re_comp *c, int idx) {
    jx_re_frag f = { idx, NULL, 0, 0 };
    jx_re_addout(c, &f, idx << 1);
    return f;
}

static jx_re_frag jx_re_alt(jx_re_comp *c);

static inline void jx_re_cls_set(jx_re_ins *s, unsigned char ch) { s->cls[ch >> 3] |= (unsigned char)(1u << (ch & 7)); }

static jx_re_frag jx_re_atom(jx_re_comp *c) {
    jx_re_frag bad = { -1, NULL, 0, 0 };
    if (c->pos >= c->n) { c->err = true; return bad; }
    unsigned char ch = (unsigned char)c->p[c->pos];
    if (ch == '(') {
        c->pos++;
        if (++c->depth > 32) { c->err = true; return bad; }
        jx_re_frag f = jx_re_alt(c);
        c->depth--;
        if (c->pos >= c->n || c->p[c->pos] != ')') { c->err = true; return f; }
        c->pos++;
        return f;
    }
    if (ch == '[') {
        c->pos++;
        int idx = jx_re_emit(c, JX_RE_CLASS);
        jx_re_ins *s = &c->ins[idx];
        if (c->pos < c->n && c->p[c->pos] == '^') { s->neg = true; c->pos++; }
        bool any = false;
        if (c->pos < c->n && c->p[c->pos] == ']') { jx_re_cls_set(s, ']'); c->pos++; any = true; }
        while (c->pos < c->n && c->p[c->pos] != ']') {
            unsigned char a = (unsigned char)c->p[c->pos++];
            if (a == '\\' && c->pos < c->n) a = (unsigned char)c->p[c->pos++];
            if (c->pos + 1 < c->n && c->p[c->pos] == '-' && c->p[c->pos + 1] != ']') {
                c->pos++;
                unsigned char b = (unsigned char)c->p[c->pos++];
                if (b == '\\' && c->pos < c->n) b = (unsigned char)c->p[c->pos++];
                if (b < a) { c->err = true; return bad; }
                for (unsigned v = a; v <= b; v++) jx_re_cls_set(s, (unsigned char)v);
            } else jx_re_cls_set(s, a);
            any = true;
        }
        if (c->pos >= c->n || !any) { c->err = true; return bad; }
        c->pos++;
        return jx_re_atom_frag(c, idx);
    }
    if (ch == ')' || ch == '|' || ch == '*' || ch == '+' || ch == '?') { c->err = true; return bad; }
    c->pos++;
    if (ch == '\\') {
        if (c->pos >= c->n) { c->err = true; return bad; }
        ch = (unsigned char)c->p[c->pos++];
        int idx = jx_re_emit(c, JX_RE_CHAR);
        c->ins[idx].c = ch;
        return jx_re_atom_frag(c, idx);
    }
    if (ch == '.') return jx_re_atom_frag(c, jx_re_emit(c, JX_RE_ANY));
    if (ch == '^' && c->pos == 1) return jx_re_atom_frag(c, jx_re_emit(c, JX_RE_BOL));
    if (ch == '$' && c->pos == c->n) return jx_re_atom_frag(c, jx_re_emit(c, JX_RE_EOL));
    int idx = jx_re_emit(c, JX_RE_CHAR);
    c->ins[idx].c = ch;
    return jx_re_atom_frag(c, idx);
}

static jx_re_frag jx_re_concat(jx_re_comp *c) {
    jx_re_frag res = { -1, NULL, 0, 0 };
    bool have = false;
    while (!c->err && c->pos < c->n && c->p[c->pos] != '|' && c->p[c->pos] != ')') {
        jx_re_frag f = jx_re_atom(c);
        if (c->err) { free(f.outs); return res; }
        /* kwantoren */
        while (c->pos < c->n && (c->p[c->pos] == '*' || c->p[c->pos] == '+' || c->p[c->pos] == '?')) {
            char q = c->p[c->pos++];
            int sp = jx_re_emit(c, JX_RE_SPLIT);
            if (c->err) break;
            jx_re_frag nf = { f.start, NULL, 0, 0 };
            if (q == '*') {
                c->ins[sp].x = f.start;
                jx_re_patch(c, &f, sp);
                nf.start = sp;
                jx_re_addout(c, &nf, (sp << 1) | 1);
            } else if (q == '+') {
                c->ins[sp].x = f.start;
                jx_re_patch(c, &f, sp);
                nf.start = f.start;
                jx_re_addout(c, &nf, (sp << 1) | 1);
            } else {
                c->ins[sp].x = f.start;
                nf.start = sp;
                for (int i = 0; i < f.n; i++) jx_re_addout(c, &nf, f.outs[i]);
                jx_re_addout(c, &nf, (sp << 1) | 1);
            }
            free(f.outs);
            f = nf;
            if (c->pos < c->n && (c->p[c->pos] == '*' || c->p[c->pos] == '+' || c->p[c->pos] == '?')) { c->err = true; }
        }
        if (!have) { res = f; have = true; }
        else {
            jx_re_patch(c, &res, f.start);
            free(res.outs);
            res.outs = f.outs; res.n = f.n; res.cap = f.cap;
        }
    }
    if (!have) {
        /* lege tak: epsilon-sprong */
        int j = jx_re_emit(c, JX_RE_JMP);
        res = jx_re_atom_frag(c, j);
    }
    return res;
}

static jx_re_frag jx_re_alt(jx_re_comp *c) {
    jx_re_frag a = jx_re_concat(c);
    while (!c->err && c->pos < c->n && c->p[c->pos] == '|') {
        c->pos++;
        jx_re_frag b = jx_re_concat(c);
        int sp = jx_re_emit(c, JX_RE_SPLIT);
        if (c->err) { free(a.outs); free(b.outs); jx_re_frag z = { -1, NULL, 0, 0 }; return z; }
        c->ins[sp].x = a.start;
        c->ins[sp].y = b.start;
        jx_re_frag nf = { sp, NULL, 0, 0 };
        for (int i = 0; i < a.n; i++) jx_re_addout(c, &nf, a.outs[i]);
        for (int i = 0; i < b.n; i++) jx_re_addout(c, &nf, b.outs[i]);
        free(a.outs); free(b.outs);
        a = nf;
    }
    return a;
}

typedef struct { int *st; int n; int *seen; } jx_re_list;

static void jx_re_add(jx_re_comp *c, jx_re_list *l, int pc, size_t pos, size_t tlen, int gen) {
    /* iteratieve epsilon-sluiting met expliciete stapel om C-stackgroei te vermijden */
    int *stack = c->pool;
    int sp = 0;
    stack[sp++] = pc;
    while (sp > 0) {
        int s = stack[--sp];
        if (s < 0 || s >= c->nins || l->seen[s] == gen) continue;
        l->seen[s] = gen;
        jx_re_ins *in = &c->ins[s];
        switch (in->op) {
            case JX_RE_JMP: stack[sp++] = in->x; break;
            case JX_RE_SPLIT: stack[sp++] = in->y; stack[sp++] = in->x; break;
            case JX_RE_BOL: if (pos == 0) stack[sp++] = in->x; break;
            case JX_RE_EOL: if (pos == tlen) stack[sp++] = in->x; break;
            default: l->st[l->n++] = s; break;
        }
    }
}

static inline bool jx_re_match_ins(const jx_re_ins *in, unsigned char ch) {
    switch (in->op) {
        case JX_RE_CHAR: return in->c == ch;
        case JX_RE_ANY: return true;
        case JX_RE_CLASS: {
            bool in_set = (in->cls[ch >> 3] >> (ch & 7)) & 1;
            return in->neg ? !in_set : in_set;
        }
        default: return false;
    }
}

/* regex_match: zoekt het patroon ergens in de tekst (tenzij ^/$ verankeren).
   Looptijd O(len(patroon) * len(tekst)); ongeldig patroon geeft false. */
static inline bool jx_regex_match(jx_str pat, jx_str text) {
    if (pat.len == 0 || pat.len > 512 || text.len > (1u << 24)) return false;
    jx_re_comp c;
    memset(&c, 0, sizeof c);
    c.p = pat.ptr; c.n = pat.len;
    c.cap = (int)pat.len * 4 + 8;
    c.ins = (jx_re_ins *)calloc((size_t)c.cap, sizeof(jx_re_ins));
    if (!c.ins) return false;
    bool anchored_start = pat.ptr[0] == '^';
    jx_re_frag f = jx_re_alt(&c);
    bool ok = false;
    if (!c.err && c.pos == c.n && f.start >= 0) {
        int m = jx_re_emit(&c, JX_RE_MATCH);
        if (!c.err) {
            jx_re_patch(&c, &f, m);
            int ns = c.nins;
            int *mem = (int *)malloc((size_t)ns * 8 * sizeof(int) + 16);
            if (mem) {
                jx_re_list cur = { mem, 0, mem + ns };
                jx_re_list nxt = { mem + 2 * ns, 0, mem + 3 * ns };
                c.pool = mem + 4 * ns; /* 2*ns ruim voor de stapel: elke toestand hooguit eenmaal */
                for (int i = 0; i < ns; i++) { cur.seen[i] = -1; nxt.seen[i] = -1; }
                int gen = 0;
                for (size_t i = 0; i <= text.len && !ok; i++) {
                    if (!anchored_start || i == 0) {
                        gen++;
                        jx_re_add(&c, &cur, f.start, i, text.len, gen);
                    }
                    if (i == text.len) {
                        for (int k = 0; k < cur.n; k++) if (c.ins[cur.st[k]].op == JX_RE_MATCH) ok = true;
                        break;
                    }
                    unsigned char ch = (unsigned char)text.ptr[i];
                    gen++;
                    nxt.n = 0;
                    for (int k = 0; k < cur.n; k++) {
                        const jx_re_ins *in = &c.ins[cur.st[k]];
                        if (in->op == JX_RE_MATCH) { ok = true; continue; }
                        if (jx_re_match_ins(in, ch)) jx_re_add(&c, &nxt, in->x, i + 1, text.len, gen);
                    }
                    jx_re_list t = cur; cur = nxt; nxt = t;
                    if (cur.n == 0 && anchored_start) break;
                }
                free(mem);
            }
        }
    }
    free(f.outs);
    free(c.ins);
    return ok;
}

/* --- Shell-argumenten --- */

static inline bool jx_shell_arg_safe(jx_str a) {
    if (a.len > 65536) return false;
    return !jx_ctl_or_del(a);
}

/* shell_quote: POSIX single-quote quoting; ' wordt '\'' . Onveilig argument geeft "". */
static inline jx_str jx_shell_quote(jx_str a) {
    if (!jx_shell_arg_safe(a)) return jx_empty_str();
    size_t total = 2;
    for (size_t i = 0; i < a.len; i++) {
        size_t add = a.ptr[i] == '\'' ? 4 : 1;
        if (total > (size_t)PTRDIFF_MAX - add) jx_fail("shell_quote: resultaat te groot");
        total += add;
    }
    jx_str out = jx_web_alloc_str(total);
    char *d = (char *)out.ptr;
    size_t w = 0;
    d[w++] = '\'';
    for (size_t i = 0; i < a.len; i++) {
        if (a.ptr[i] == '\'') { memcpy(d + w, "'\\''", 4); w += 4; }
        else d[w++] = a.ptr[i];
    }
    d[w++] = '\'';
    return out;
}

/* --- TypeScript-stijl schemavalidatie --- */

static inline bool jx_schema_int(jx_str v) {
    size_t i = 0;
    if (v.len > 0 && (v.ptr[0] == '-' || v.ptr[0] == '+')) i = 1;
    if (i >= v.len || v.len - i > 19) return false;
    for (; i < v.len; i++) if (v.ptr[i] < '0' || v.ptr[i] > '9') return false;
    return true;
}

static inline bool jx_schema_float(jx_str v) {
    size_t i = 0, digits = 0;
    if (v.len == 0 || v.len > 64) return false;
    if (v.ptr[0] == '-' || v.ptr[0] == '+') i = 1;
    while (i < v.len && v.ptr[i] >= '0' && v.ptr[i] <= '9') { i++; digits++; }
    if (i < v.len && v.ptr[i] == '.') {
        i++;
        while (i < v.len && v.ptr[i] >= '0' && v.ptr[i] <= '9') { i++; digits++; }
    }
    if (digits == 0) return false;
    if (i < v.len && (v.ptr[i] == 'e' || v.ptr[i] == 'E')) {
        i++;
        if (i < v.len && (v.ptr[i] == '-' || v.ptr[i] == '+')) i++;
        size_t ed = 0;
        while (i < v.len && v.ptr[i] >= '0' && v.ptr[i] <= '9') { i++; ed++; }
        if (ed == 0) return false;
    }
    return i == v.len;
}

static inline bool jx_schema_email(jx_str v) {
    if (v.len < 3 || v.len > 254) return false;
    size_t at = v.len;
    for (size_t i = 0; i < v.len; i++) {
        if (v.ptr[i] == '@') { if (at != v.len) return false; at = i; }
    }
    if (at == v.len || at == 0 || at > 64 || at + 1 >= v.len) return false;
    for (size_t i = 0; i < at; i++) {
        unsigned char c = (unsigned char)v.ptr[i];
        if (!(jx_is_alnum(c) || c == '.' || c == '_' || c == '%' || c == '+' || c == '-')) return false;
    }
    if (v.ptr[0] == '.' || v.ptr[at - 1] == '.') return false;
    bool dot = false;
    for (size_t i = at + 1; i < v.len; i++) {
        unsigned char c = (unsigned char)v.ptr[i];
        if (c == '.') { dot = true; if (i == at + 1 || i + 1 == v.len || v.ptr[i - 1] == '.') return false; continue; }
        if (c == '-') { if (i == at + 1 || i + 1 == v.len) return false; continue; }
        if (!jx_is_alnum(c)) return false;
    }
    return dot;
}

static inline bool jx_eq_lit(jx_str s, const char *l) { return s.len == strlen(l) && memcmp(s.ptr, l, s.len) == 0; }

static inline bool jx_schema_check_type(jx_str v, jx_str t) {
    if (jx_eq_lit(t, "int")) return jx_schema_int(v);
    if (jx_eq_lit(t, "float")) return jx_schema_float(v);
    if (jx_eq_lit(t, "bool")) return jx_eq_lit(v, "true") || jx_eq_lit(v, "false");
    if (jx_eq_lit(t, "email")) return jx_schema_email(v);
    if (jx_eq_lit(t, "url")) return jx_http_url_safe(v);
    return false;
}
