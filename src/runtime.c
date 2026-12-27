#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <stdbool.h>
#include <string.h>
#include <math.h>

/* Jinx v0.1 C11 runtime. Strictly standard C11 (no GCC/Clang extensions) so it builds with
   GCC, Clang and MSVC. All functions are 'static inline': unused ones never warn. */

typedef struct { const char *ptr; size_t len; } jx_str;

/* element types of tensors (fix 7: typed tensor storage) */
enum { JX_F32 = 0, JX_F64 = 1, JX_I32 = 2, JX_I64 = 3, JX_BOOL = 4, JX_U8 = 5, JX_I8 = 6, JX_I16 = 7, JX_U16 = 8, JX_U32 = 9, JX_U64 = 10, JX_USIZE = 11 };
typedef struct { void *data; size_t len; const char *dev; int32_t dtype; } jx_tensor;
typedef struct { char *base; size_t cap; size_t used; const char *dev; } jx_region;
typedef struct { bool is_ok; size_t ok; jx_str err; } jx_result;

static inline void jx_fail(const char *msg) { fprintf(stderr, "jinx runtime: %s\n", msg); abort(); }

static inline size_t jx_dtype_size(int32_t dt) {
    switch (dt) {
        case JX_F64: case JX_I64: case JX_U64: return 8;
        case JX_F32: case JX_I32: case JX_U32: return 4;
        case JX_I16: case JX_U16: return 2;
        case JX_BOOL: case JX_U8: case JX_I8: return 1;
        case JX_USIZE: return sizeof(size_t);
        default: jx_fail("unknown tensor dtype"); return 4;
    }
}
static inline bool jx_dtype_is_float(int32_t dt) { return dt == JX_F32 || dt == JX_F64; }
static inline bool jx_dtype_is_unsigned(int32_t dt) { return dt == JX_U8 || dt == JX_U16 || dt == JX_U32 || dt == JX_U64 || dt == JX_USIZE; }

static inline void *jx_xmalloc(size_t bytes) {
    void *p = malloc(bytes ? bytes : 1);
    if (!p) { fprintf(stderr, "jinx runtime: out of memory (%zu bytes)\n", bytes); abort(); }
    return p;
}

/* ---- fix 4: heap-tensor tracking ------------------------------------------------------
   Every heap tensor buffer is registered in a global list. Each Jinx function pushes a mark
   on entry. A sweep frees every tracked buffer allocated at or after the current function's
   mark that is not reachable from a live root (live local/parameter tensors, tensors inside
   live structs, and the return value). Buffers allocated by the caller (before the mark) are
   never freed by the callee. Sweeps run after every statement and at every scope end, so
   temporaries inside loops are released every iteration (RSS stays flat). */
static void **jx_heap_list = NULL;
static size_t jx_heap_len = 0, jx_heap_cap = 0;
static size_t jx_heap_marks[4096];
static size_t jx_heap_depth = 0;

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
}
static inline void *jx_heap_alloc(size_t bytes) { void *p = jx_xmalloc(bytes); jx_heap_track(p); return p; }

/* bytes for n elements, aborting on overflow (fix 15: no size_t truncation/overflow) */
static inline size_t jx_bytes(int64_t n, int32_t dt) {
    size_t es = jx_dtype_size(dt);
    if (n < 0) jx_fail("negative tensor length");
    if ((uint64_t)n > (uint64_t)SIZE_MAX / es) jx_fail("tensor size overflow");
    return (size_t)n * es;
}

/* ---- element access (as double / int64 / uint64) ---- */
static inline double jx_get_f(const jx_tensor *t, size_t i) {
    switch (t->dtype) {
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
        fprintf(stderr, "jinx runtime: tensor index %lld out of bounds for length %zu\n", (long long)i, t.len);
        abort();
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

static inline jx_str jx_str_lit(const char *s) { jx_str r = { s, strlen(s) }; return r; }
static inline void jx_print_str(jx_str s) { fwrite(s.ptr, 1, s.len, stdout); }
static inline void jx_print_i64(int64_t v) { printf("%lld", (long long)v); }
static inline void jx_print_u64(uint64_t v) { printf("%llu", (unsigned long long)v); }
static inline void jx_print_bool(bool v) { fputs(v ? "true" : "false", stdout); }
static inline void jx_print_f64(double v) {
    char buf[64];
    snprintf(buf, sizeof buf, "%.6g", v);
    fputs(buf, stdout);
    if (!strpbrk(buf, ".eEn")) fputs(".0", stdout);
}
static inline void jx_print_f64_prec(double v) {
    char buf[64];
    snprintf(buf, sizeof buf, "%.15g", v);
    fputs(buf, stdout);
    if (!strpbrk(buf, ".eEn")) fputs(".0", stdout);
}
/* fix 7: print according to the tensor's dtype */
static inline void jx_print_tensor(jx_tensor t) {
    fputc('[', stdout);
    for (size_t i = 0; i < t.len; i++) {
        if (i) fputs(", ", stdout);
        switch (t.dtype) {
            case JX_F32: jx_print_f64((double)((const float *)t.data)[i]); break;
            case JX_F64: jx_print_f64_prec(((const double *)t.data)[i]); break;
            case JX_BOOL: fputs(((const uint8_t *)t.data)[i] ? "true" : "false", stdout); break;
            default:
                if (jx_dtype_is_unsigned(t.dtype)) jx_print_u64(jx_get_u(&t, i));
                else jx_print_i64(jx_get_i(&t, i));
        }
    }
    fputc(']', stdout);
}

static inline jx_tensor jx_tensor_new(size_t n, int32_t dt, const char *dev) {
    jx_tensor t = { jx_heap_alloc(jx_bytes((int64_t)n, dt)), n, dev, dt };
    return t;
}

/* array literal: src points to 'n' elements of type 'src_dt' */
static inline jx_tensor jx_tensor_from(const void *src, size_t n, int32_t src_dt, int32_t dt) {
    jx_tensor s = { (void *)src, n, "@cpu", src_dt };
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
    int64_t v = op == 0 ? xi + yi : op == 1 ? xi - yi : op == 2 ? xi * yi : op == 3 ? jx_idiv_i64(xi, yi) : jx_imod_i64(xi, yi);
    jx_put_i(r, i, v);
}

static inline int32_t jx_result_dtype(int32_t dt, int op) { return (op >= 5 && op <= 10) ? JX_BOOL : dt; }

static inline jx_tensor jx_ewise(jx_tensor a, jx_tensor b, int op) {
    if (a.len != b.len) { fprintf(stderr, "jinx runtime: tensor length mismatch (%zu vs %zu)\n", a.len, b.len); abort(); }
    if (op < 0 || op > 10) jx_fail("unsupported tensor operator");
    jx_tensor r = jx_tensor_new(a.len, jx_result_dtype(a.dtype, op), a.dev);
    for (size_t i = 0; i < a.len; i++)
        jx_elem_op(&r, i, a.dtype, jx_get_f(&a, i), jx_get_f(&b, i), jx_get_i(&a, i), jx_get_i(&b, i), jx_get_u(&a, i), jx_get_u(&b, i), op);
    return r;
}
static inline jx_tensor jx_scalar_r(jx_tensor a, double sf, int64_t si, int op) {
    if (op < 0 || op > 10) jx_fail("unsupported tensor operator");
    jx_tensor r = jx_tensor_new(a.len, jx_result_dtype(a.dtype, op), a.dev);
    for (size_t i = 0; i < a.len; i++)
        jx_elem_op(&r, i, a.dtype, jx_get_f(&a, i), sf, jx_get_i(&a, i), si, jx_get_u(&a, i), (uint64_t)si, op);
    return r;
}
static inline jx_tensor jx_scalar_l(double sf, int64_t si, jx_tensor a, int op) {
    if (op < 0 || op > 10) jx_fail("unsupported tensor operator");
    jx_tensor r = jx_tensor_new(a.len, jx_result_dtype(a.dtype, op), a.dev);
    for (size_t i = 0; i < a.len; i++)
        jx_elem_op(&r, i, a.dtype, sf, jx_get_f(&a, i), si, jx_get_i(&a, i), (uint64_t)si, jx_get_u(&a, i), op);
    return r;
}
static inline double jx_dot_f(jx_tensor a, jx_tensor b) {
    if (a.len != b.len) { fprintf(stderr, "jinx runtime: dot length mismatch (%zu vs %zu)\n", a.len, b.len); abort(); }
    double s = 0.0;
    for (size_t i = 0; i < a.len; i++) s += jx_get_f(&a, i) * jx_get_f(&b, i);
    return a.dtype == JX_F32 ? (double)(float)s : s;
}
static inline int64_t jx_dot_i(jx_tensor a, jx_tensor b) {
    if (a.len != b.len) { fprintf(stderr, "jinx runtime: dot length mismatch (%zu vs %zu)\n", a.len, b.len); abort(); }
    int64_t s = 0;
    for (size_t i = 0; i < a.len; i++) s += jx_get_i(&a, i) * jx_get_i(&b, i);
    return s;
}
static inline jx_tensor jx_matmul(jx_tensor a, jx_tensor b) {
    (void)a; (void)b;
    jx_fail("matmul is not implemented yet in the v0.1 C11 backend");
    return a;
}
static inline jx_tensor jx_transpose(jx_tensor a, int64_t x, int64_t y) {
    (void)x; (void)y;
    jx_fail("transpose is not implemented yet in the v0.1 C11 backend");
    return a;
}
/* fix 15: reject negative capacities and capacities that do not fit in size_t (32-bit) */
static inline jx_region jx_region_enter(const char *name, int64_t cap, const char *dev) {
    (void)name;
    if (cap < 0) jx_fail("negative region capacity");
    if ((uint64_t)cap > (uint64_t)SIZE_MAX) jx_fail("region capacity does not fit in size_t on this platform");
    jx_region r = { (char *)jx_xmalloc((size_t)cap), (size_t)cap, 0, dev };
    return r;
}
static inline void jx_region_exit(jx_region *r) { free(r->base); r->base = NULL; r->cap = 0; r->used = 0; }

/* fix 6: mode 0 = zeros, 1 = ones, 2 = empty/alloc (uninitialized) */
static inline jx_tensor jx_region_alloc(jx_region *r, int64_t n, int32_t dt, int mode) {
    size_t bytes = jx_bytes(n, dt);
    size_t align = 16;
    size_t start = (r->used + (align - 1)) & ~(align - 1);
    if (start < r->used || start > r->cap || bytes > r->cap - start) {
        fprintf(stderr, "jinx runtime: region out of capacity (need %zu bytes, left %zu)\n", bytes, r->cap > start ? r->cap - start : 0);
        abort();
    }
    if (r->base == NULL) jx_fail("allocation in a region that is not open");
    void *p = (void *)(r->base + start);
    r->used = start + bytes;
    if (mode == 0) memset(p, 0, bytes);
    jx_tensor t = { p, (size_t)n, r->dev, dt };
    if (mode == 1) { for (size_t i = 0; i < (size_t)n; i++) { if (jx_dtype_is_float(dt)) jx_put_f(&t, i, 1.0); else jx_put_i(&t, i, 1); } }
    return t;
}
static inline jx_result jx_ok_usize(size_t v) { jx_result r = { true, v, { NULL, 0 } }; return r; }
static inline jx_result jx_err_str(jx_str e) { jx_result r = { false, 0, e }; return r; }
static inline size_t jx_try(jx_result r) { if (!r.is_ok) { exit(1); } return r.ok; }
