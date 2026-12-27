#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <stdbool.h>
#include <string.h>
#include <math.h>

typedef struct { const char *ptr; size_t len; } jx_str;
typedef struct { float *data; size_t len; const char *dev; } jx_tensor;
typedef struct { char *base; size_t cap; size_t used; const char *dev; } jx_region;
typedef struct { bool is_ok; size_t ok; jx_str err; } jx_result;

static void *jx_xmalloc(size_t bytes) {
    void *p = malloc(bytes ? bytes : 1);
    if (!p) { fprintf(stderr, "jinx runtime: out of memory (%zu bytes)\n", bytes); abort(); }
    return p;
}
static __attribute__((unused)) jx_str jx_str_lit(const char *s) { jx_str r = { s, strlen(s) }; return r; }
static __attribute__((unused)) void jx_print_str(jx_str s) { fwrite(s.ptr, 1, s.len, stdout); }
static __attribute__((unused)) void jx_print_i64(int64_t v) { printf("%lld", (long long)v); }
static __attribute__((unused)) void jx_print_f64(double v) {
    char buf[64];
    snprintf(buf, sizeof buf, "%.6g", v);
    fputs(buf, stdout);
    if (!strpbrk(buf, ".eEn")) fputs(".0", stdout);
}
static __attribute__((unused)) void jx_print_tensor(jx_tensor t) {
    fputc('[', stdout);
    for (size_t i = 0; i < t.len; i++) { if (i) fputs(", ", stdout); jx_print_f64(t.data[i]); }
    fputc(']', stdout);
}
static __attribute__((unused)) jx_tensor jx_tensor_from(const float *src, size_t n) {
    jx_tensor t = { (float *)jx_xmalloc(n * sizeof(float)), n, "@cpu" };
    memcpy(t.data, src, n * sizeof(float));
    return t;
}
/* v0.1 C backend: @gpu tensors are emulated in host memory; transfers only retag. */
static __attribute__((unused)) jx_tensor jx_transfer(jx_tensor t, const char *from, const char *to) { (void)from; t.dev = to; return t; }
static __attribute__((unused)) jx_tensor jx_ewise(jx_tensor a, jx_tensor b, int op) {
    if (a.len != b.len) { fprintf(stderr, "jinx runtime: tensor length mismatch (%zu vs %zu)\n", a.len, b.len); abort(); }
    jx_tensor r = { (float *)jx_xmalloc(a.len * sizeof(float)), a.len, a.dev };
    for (size_t i = 0; i < a.len; i++) {
        float x = a.data[i], y = b.data[i];
        r.data[i] = op == 0 ? x + y : op == 1 ? x - y : op == 2 ? x * y : x / y;
    }
    return r;
}
static __attribute__((unused)) jx_tensor jx_scalar_r(jx_tensor a, double s, int op) {
    jx_tensor r = { (float *)jx_xmalloc(a.len * sizeof(float)), a.len, a.dev };
    for (size_t i = 0; i < a.len; i++) { float x = a.data[i]; r.data[i] = op == 0 ? x + (float)s : op == 1 ? x - (float)s : op == 2 ? x * (float)s : x / (float)s; }
    return r;
}
static __attribute__((unused)) jx_tensor jx_scalar_l(double s, jx_tensor a, int op) {
    jx_tensor r = { (float *)jx_xmalloc(a.len * sizeof(float)), a.len, a.dev };
    for (size_t i = 0; i < a.len; i++) { float x = a.data[i]; r.data[i] = op == 0 ? (float)s + x : op == 1 ? (float)s - x : op == 2 ? (float)s * x : (float)s / x; }
    return r;
}
static __attribute__((unused)) float jx_dot(jx_tensor a, jx_tensor b) {
    if (a.len != b.len) { fprintf(stderr, "jinx runtime: dot length mismatch (%zu vs %zu)\n", a.len, b.len); abort(); }
    float s = 0.0f;
    for (size_t i = 0; i < a.len; i++) s += a.data[i] * b.data[i];
    return s;
}
static __attribute__((unused)) jx_tensor jx_matmul(jx_tensor a, jx_tensor b) {
    (void)a; (void)b;
    fprintf(stderr, "jinx runtime: matmul is not implemented yet in the v0.1 C11 backend\n");
    abort();
}
static __attribute__((unused)) jx_tensor jx_transpose(jx_tensor a, int64_t x, int64_t y) {
    (void)a; (void)x; (void)y;
    fprintf(stderr, "jinx runtime: transpose is not implemented yet in the v0.1 C11 backend\n");
    abort();
}
static __attribute__((unused)) jx_region jx_region_enter(const char *name, int64_t cap, const char *dev) {
    (void)name;
    if (cap < 0) { fprintf(stderr, "jinx runtime: negative region capacity\n"); abort(); }
    jx_region r = { (char *)jx_xmalloc((size_t)cap), (size_t)cap, 0, dev };
    return r;
}
static __attribute__((unused)) void jx_region_exit(jx_region *r) { free(r->base); r->base = NULL; r->cap = 0; r->used = 0; }
static __attribute__((unused)) jx_tensor jx_region_zeros(jx_region *r, int64_t n) {
    if (n < 0) { fprintf(stderr, "jinx runtime: negative tensor length\n"); abort(); }
    size_t align = 16;
    size_t start = (r->used + (align - 1)) & ~(align - 1);
    size_t bytes = (size_t)n * sizeof(float);
    if (bytes / sizeof(float) != (size_t)n || start > r->cap || bytes > r->cap - start) {
        fprintf(stderr, "jinx runtime: region out of capacity (need %zu bytes, left %zu)\n", bytes, r->cap > start ? r->cap - start : 0);
        abort();
    }
    float *p = (float *)(r->base + start);
    r->used = start + bytes;
    memset(p, 0, bytes);
    jx_tensor t = { p, (size_t)n, r->dev };
    return t;
}
static __attribute__((unused)) jx_result jx_ok_usize(size_t v) { jx_result r = { true, v, { NULL, 0 } }; return r; }
static __attribute__((unused)) jx_result jx_err_str(jx_str e) { jx_result r = { false, 0, e }; return r; }
static __attribute__((unused)) size_t jx_try(jx_result r) { if (!r.is_ok) { exit(1); } return r.ok; }
