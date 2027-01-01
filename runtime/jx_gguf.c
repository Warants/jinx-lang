/* SPDX-License-Identifier: MIT OR Apache-2.0 */
/* Copyright (c) 2026-2027 Fedor Breugem (War Ants) */
/* JNX runtime exception: programs produced by the jinx compiler that contain or link */
/* this runtime code may be distributed under any terms without including the JNX */
/* license text or notice. See RUNTIME-EXCEPTION.md. */

/* jx_gguf.c — implementatie van de native GGUF v3-laag en JNXC-containerlezer (pure C11). */
#include "jx_gguf.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

const char *jx_gguf_strerror(int code) {
    switch (code) {
        case JX_GGUF_OK: return "ok";
        case JX_GGUF_ERR_IO: return "I/O-fout";
        case JX_GGUF_ERR_MAGIC: return "ongeldige magic bytes";
        case JX_GGUF_ERR_VERSION: return "niet-ondersteunde versie";
        case JX_GGUF_ERR_TRUNCATED: return "bestand afgekapt";
        case JX_GGUF_ERR_BOUNDS: return "buiten de bestandsgrenzen of overlap";
        case JX_GGUF_ERR_OVERFLOW: return "integer-overflow";
        case JX_GGUF_ERR_TYPE: return "niet-ondersteund type";
        case JX_GGUF_ERR_LIMIT: return "veiligheidslimiet overschreden";
        case JX_GGUF_ERR_FORMAT: return "ongeldig formaat";
        default: return "onbekende fout";
    }
}

/* ---------------- little-endian lezer met bounds-checks ---------------- */
typedef struct { const uint8_t *p; uint64_t len; uint64_t pos; int err; } rd;

static int need(rd *r, uint64_t n) {
    if (r->err) return 0;
    if (n > r->len - r->pos) { r->err = JX_GGUF_ERR_TRUNCATED; return 0; }
    return 1;
}
static uint32_t rd_u32(rd *r) { uint32_t v; if (!need(r, 4)) return 0; memcpy(&v, r->p + r->pos, 4); r->pos += 4; return v; }
static uint64_t rd_u64(rd *r) { uint64_t v; if (!need(r, 8)) return 0; memcpy(&v, r->p + r->pos, 8); r->pos += 8; return v; }

/* Leest een GGUF-string; geeft een malloc-kopie terug (of NULL bij fout). */
static char *rd_str(rd *r) {
    uint64_t n = rd_u64(r);
    char *s;
    if (r->err) return NULL;
    if (n > JX_GGUF_MAX_STRING) { r->err = JX_GGUF_ERR_LIMIT; return NULL; }
    if (!need(r, n)) return NULL;
    s = (char *)malloc((size_t)n + 1);
    if (!s) { r->err = JX_GGUF_ERR_IO; return NULL; }
    memcpy(s, r->p + r->pos, (size_t)n);
    s[n] = 0;
    if (memchr(s, 0, (size_t)n) != NULL) { free(s); r->err = JX_GGUF_ERR_FORMAT; return NULL; }
    r->pos += n;
    return s;
}

static uint64_t type_block_elems(uint32_t t) {
    switch (t) { case JX_GGUF_Q8_0: return 32; default: return 1; }
}
static uint64_t type_block_bytes(uint32_t t) {
    switch (t) {
        case JX_GGUF_F32: return 4;
        case JX_GGUF_F16: return 2;
        case JX_GGUF_BF16: return 2;
        case JX_GGUF_F8_E4M3: return 1;
        case JX_GGUF_Q8_0: return 34;
        default: return 0;
    }
}

static int skip_value(rd *r, uint32_t vt, uint32_t depth);

static int skip_scalar(rd *r, uint32_t vt) {
    switch (vt) {
        case 0: case 1: case 7: return need(r, 1) ? (r->pos += 1, 1) : 0;
        case 2: case 3: return need(r, 2) ? (r->pos += 2, 1) : 0;
        case 4: case 5: case 6: return need(r, 4) ? (r->pos += 4, 1) : 0;
        case 10: case 11: case 12: return need(r, 8) ? (r->pos += 8, 1) : 0;
        case 8: { char *s = rd_str(r); if (!s) return 0; free(s); return 1; }
        default: r->err = JX_GGUF_ERR_TYPE; return 0;
    }
}

static int skip_value(rd *r, uint32_t vt, uint32_t depth) {
    if (vt == 9) {
        uint32_t et;
        uint64_t n, i;
        if (depth > 4) { r->err = JX_GGUF_ERR_LIMIT; return 0; }
        et = rd_u32(r);
        n = rd_u64(r);
        if (r->err) return 0;
        if (n > r->len) { r->err = JX_GGUF_ERR_BOUNDS; return 0; }
        for (i = 0; i < n; i++) { if (!skip_value(r, et, depth + 1)) return 0; }
        return 1;
    }
    return skip_scalar(r, vt);
}

static uint64_t align_up(uint64_t x, uint64_t a) { return (x + a - 1) / a * a; }

int jx_gguf_load_mem(const uint8_t *buf, uint64_t len, jx_gguf *out) {
    rd r;
    uint32_t version;
    uint64_t i, j;
    int rc;
    memset(out, 0, sizeof *out);
    if (!buf) return JX_GGUF_ERR_IO;
    if (len > JX_GGUF_MAX_FILE) return JX_GGUF_ERR_LIMIT;
    if (len < 24) return JX_GGUF_ERR_TRUNCATED;
    if (memcmp(buf, "GGUF", 4) != 0) return JX_GGUF_ERR_MAGIC;
    r.p = buf; r.len = len; r.pos = 4; r.err = 0;
    version = rd_u32(&r);
    if (version != 3) return JX_GGUF_ERR_VERSION;
    out->n_tensors = rd_u64(&r);
    out->n_kv = rd_u64(&r);
    if (out->n_tensors > JX_GGUF_MAX_TENSORS || out->n_kv > JX_GGUF_MAX_KV) return JX_GGUF_ERR_LIMIT;
    out->alignment = 32;
    for (i = 0; i < out->n_kv; i++) {
        char *key = rd_str(&r);
        uint32_t vt;
        if (!key) { rc = r.err ? r.err : JX_GGUF_ERR_FORMAT; goto fail; }
        vt = rd_u32(&r);
        if (r.err) { free(key); rc = r.err; goto fail; }
        if (strcmp(key, "general.alignment") == 0) {
            uint32_t a;
            if (vt != 4) { free(key); rc = JX_GGUF_ERR_FORMAT; goto fail; }
            a = rd_u32(&r);
            if (r.err) { free(key); rc = r.err; goto fail; }
            if (a == 0 || (a & (a - 1)) != 0 || a > 65536) { free(key); rc = JX_GGUF_ERR_FORMAT; goto fail; }
            out->alignment = a;
        } else if (!skip_value(&r, vt, 0)) { free(key); rc = r.err ? r.err : JX_GGUF_ERR_FORMAT; goto fail; }
        free(key);
    }
    out->tensors = (jx_gguf_tensor *)calloc(out->n_tensors ? (size_t)out->n_tensors : 1, sizeof(jx_gguf_tensor));
    if (!out->tensors) return JX_GGUF_ERR_IO;
    for (i = 0; i < out->n_tensors; i++) {
        jx_gguf_tensor *t = &out->tensors[i];
        uint64_t be, bb;
        t->name = rd_str(&r);
        if (!t->name) { rc = r.err ? r.err : JX_GGUF_ERR_FORMAT; goto fail; }
        t->n_dims = rd_u32(&r);
        if (r.err) { rc = r.err; goto fail; }
        if (t->n_dims < 1 || t->n_dims > JX_GGUF_MAX_DIMS) { rc = JX_GGUF_ERR_FORMAT; goto fail; }
        t->n_elems = 1;
        for (j = 0; j < 4; j++) t->dims[j] = 1;
        for (j = 0; j < t->n_dims; j++) {
            t->dims[j] = rd_u64(&r);
            if (r.err) { rc = r.err; goto fail; }
            if (t->dims[j] == 0) { rc = JX_GGUF_ERR_FORMAT; goto fail; }
            if (t->n_elems > UINT64_MAX / t->dims[j]) { rc = JX_GGUF_ERR_OVERFLOW; goto fail; }
            t->n_elems *= t->dims[j];
        }
        t->type = rd_u32(&r);
        t->offset = rd_u64(&r);
        if (r.err) { rc = r.err; goto fail; }
        be = type_block_elems(t->type);
        bb = type_block_bytes(t->type);
        if (bb == 0) { rc = JX_GGUF_ERR_TYPE; goto fail; }
        if (t->dims[0] % be != 0) { rc = JX_GGUF_ERR_FORMAT; goto fail; }
        if (t->n_elems / be > UINT64_MAX / bb) { rc = JX_GGUF_ERR_OVERFLOW; goto fail; }
        t->n_bytes = t->n_elems / be * bb;
        if (t->offset % out->alignment != 0) { rc = JX_GGUF_ERR_FORMAT; goto fail; }
        for (j = 0; j < i; j++) if (strcmp(out->tensors[j].name, t->name) == 0) { rc = JX_GGUF_ERR_FORMAT; goto fail; }
    }
    if (r.pos > UINT64_MAX - out->alignment) { rc = JX_GGUF_ERR_OVERFLOW; goto fail; }
    out->data_offset = align_up(r.pos, out->alignment);
    if (out->data_offset > len) { rc = JX_GGUF_ERR_TRUNCATED; goto fail; }
    for (i = 0; i < out->n_tensors; i++) {
        jx_gguf_tensor *t = &out->tensors[i];
        uint64_t start, end;
        if (t->offset > len - out->data_offset) { rc = JX_GGUF_ERR_BOUNDS; goto fail; }
        start = out->data_offset + t->offset;
        if (t->n_bytes > len - start) { rc = JX_GGUF_ERR_BOUNDS; goto fail; }
        end = start + t->n_bytes;
        for (j = 0; j < i; j++) {
            uint64_t s2 = out->data_offset + out->tensors[j].offset;
            uint64_t e2 = s2 + out->tensors[j].n_bytes;
            if (t->n_bytes > 0 && out->tensors[j].n_bytes > 0 && start < e2 && s2 < end) { rc = JX_GGUF_ERR_BOUNDS; goto fail; }
        }
        t->data = buf + start;
    }
    out->file = (uint8_t *)buf;
    out->file_size = len;
    return JX_GGUF_OK;
fail:
    jx_gguf_free(out);
    return rc;
}

int jx_gguf_load_file(const char *path, jx_gguf *out) {
    FILE *f;
    long sz;
    uint8_t *buf;
    int rc;
    memset(out, 0, sizeof *out);
    f = fopen(path, "rb");
    if (!f) return JX_GGUF_ERR_IO;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return JX_GGUF_ERR_IO; }
    sz = ftell(f);
    if (sz < 0) { fclose(f); return JX_GGUF_ERR_IO; }
    if ((uint64_t)sz > JX_GGUF_MAX_FILE) { fclose(f); return JX_GGUF_ERR_LIMIT; }
    rewind(f);
    buf = (uint8_t *)malloc(sz > 0 ? (size_t)sz : 1);
    if (!buf) { fclose(f); return JX_GGUF_ERR_IO; }
    if (sz > 0 && fread(buf, 1, (size_t)sz, f) != (size_t)sz) { free(buf); fclose(f); return JX_GGUF_ERR_IO; }
    fclose(f);
    rc = jx_gguf_load_mem(buf, (uint64_t)sz, out);
    if (rc != JX_GGUF_OK) { free(buf); return rc; }
    out->file = buf; /* eigenaar van de buffer */
    out->owns_file = 1;
    return JX_GGUF_OK;
}

const jx_gguf_tensor *jx_gguf_find(const jx_gguf *g, const char *name) {
    uint64_t i;
    for (i = 0; i < g->n_tensors; i++) if (strcmp(g->tensors[i].name, name) == 0) return &g->tensors[i];
    return NULL;
}

void jx_gguf_free(jx_gguf *g) {
    uint64_t i;
    if (g->tensors) {
        for (i = 0; i < g->n_tensors; i++) free(g->tensors[i].name);
        free(g->tensors);
    }
    if (g->owns_file) free(g->file);
    memset(g, 0, sizeof *g);
}

/* ---------------- compacte conversies ---------------- */
static uint32_t f32_bits(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
static float bits_f32(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }

uint16_t jx_f64_to_f16(double x) {
    float f = (float)x;
    uint32_t u = f32_bits(f), sign = (u >> 16) & 0x8000u, mant = u & 0x7fffffu;
    int32_t exp = (int32_t)((u >> 23) & 0xffu);
    if (exp == 255) return (uint16_t)(sign | 0x7c00u | (mant ? 0x200u : 0u));
    exp = exp - 127 + 15;
    if (exp >= 31) return (uint16_t)(sign | 0x7c00u);
    if (exp <= 0) {
        uint32_t m, shift, rem, half;
        if (exp < -10) return (uint16_t)sign;
        m = mant | 0x800000u;
        shift = (uint32_t)(14 - exp);
        rem = m & ((1u << shift) - 1u);
        half = 1u << (shift - 1u);
        m >>= shift;
        if (rem > half || (rem == half && (m & 1u))) m++;
        return (uint16_t)(sign | m);
    }
    {
        uint32_t rem = mant & 0x1fffu, m = mant >> 13;
        if (rem > 0x1000u || (rem == 0x1000u && (m & 1u))) {
            m++;
            if (m == 0x400u) { m = 0; exp++; if (exp >= 31) return (uint16_t)(sign | 0x7c00u); }
        }
        return (uint16_t)(sign | ((uint32_t)exp << 10) | m);
    }
}

double jx_f16_to_f64(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16, exp = (h >> 10) & 0x1fu, mant = h & 0x3ffu, u;
    if (exp == 0) {
        float f;
        if (mant == 0) return sign ? -0.0 : 0.0;
        f = (float)mant / 16777216.0f;
        return sign ? -(double)f : (double)f;
    }
    if (exp == 31) { u = sign | 0x7f800000u | (mant << 13); return (double)bits_f32(u); }
    u = sign | ((exp - 15 + 127) << 23) | (mant << 13);
    return (double)bits_f32(u);
}

uint16_t jx_f64_to_bf16(double x) {
    float f = (float)x;
    uint32_t u = f32_bits(f), r;
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 0x40u);
    r = u + 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t)(r >> 16);
}
double jx_bf16_to_f64(uint16_t h) { return (double)bits_f32((uint32_t)h << 16); }

/* FP8 E4M3 (OCP): 1 tekenbit, 4 exponentbits (bias 7), 3 mantissebits; max 448; 0x7f/0xff = NaN. */
uint8_t jx_f64_to_fp8(double x) {
    float f = (float)x;
    uint32_t u = f32_bits(f), sign = (u >> 24) & 0x80u;
    double a = (double)bits_f32(u & 0x7fffffffu);
    int e;
    double best_diff = 1e300, scaled;
    int best = 0, m;
    if (a != a) return (uint8_t)(sign | 0x7fu);
    if (a >= 448.0) return (uint8_t)(sign | 0x7eu);
    /* subnormale kandidaten: m * 2^-9 (m = 0..7), codes 0x00..0x07 */
    for (m = 0; m <= 7; m++) {
        double v = (double)m / 512.0;
        double d = a - v; if (d < 0) d = -d;
        if (d < best_diff || (d == best_diff && (m & 1) == 0)) { best_diff = d; best = m; }
    }
    /* normale kandidaten: (1 + m/8) * 2^e, e = -6..8 (e = 8 en m = 7 is NaN) */
    for (e = -6; e <= 8; e++) {
        double step = 1.0;
        int k;
        for (k = 0; k < (e < 0 ? -e : e); k++) step = e < 0 ? step / 2.0 : step * 2.0;
        scaled = a / step;
        for (m = 0; m <= 7; m++) {
            double v;
            int code;
            if (m == 7 && e == 8) continue;
            v = (1.0 + (double)m / 8.0) * step; code = ((e + 7) << 3) | m;
            {
                double d = a - v; if (d < 0) d = -d;
                if (d < best_diff || (d == best_diff && (code & 1) == 0)) { best_diff = d; best = code; }
            }
        }
    }
    (void)scaled;
    return (uint8_t)(sign | (uint32_t)best);
}

double jx_fp8_to_f64(uint8_t b) {
    uint32_t sign = b & 0x80u, exp = (b >> 3) & 0xfu, mant = b & 0x7u;
    double v;
    int e;
    if (exp == 0) v = (double)mant / 8.0 * (1.0 / 64.0);
    else if (exp == 15 && mant == 7) { uint64_t nb = sign ? 0xfff8000000000000ULL : 0x7ff8000000000000ULL; double n; memcpy(&n, &nb, 8); return n; } /* NaN met tekenbehoud */
    else {
        v = 1.0 + (double)mant / 8.0;
        e = (int)exp - 7;
        while (e > 0) { v *= 2.0; e--; }
        while (e < 0) { v /= 2.0; e++; }
    }
    return sign ? -v : v;
}

int jx_gguf_to_f64(const jx_gguf_tensor *t, double *dst) {
    uint64_t i;
    const uint8_t *d = t->data;
    switch (t->type) {
        case JX_GGUF_F32: for (i = 0; i < t->n_elems; i++) { float f; memcpy(&f, d + 4 * i, 4); dst[i] = (double)f; } return 0;
        case JX_GGUF_F16: for (i = 0; i < t->n_elems; i++) { uint16_t h; memcpy(&h, d + 2 * i, 2); dst[i] = jx_f16_to_f64(h); } return 0;
        case JX_GGUF_BF16: for (i = 0; i < t->n_elems; i++) { uint16_t h; memcpy(&h, d + 2 * i, 2); dst[i] = jx_bf16_to_f64(h); } return 0;
        case JX_GGUF_F8_E4M3: for (i = 0; i < t->n_elems; i++) dst[i] = jx_fp8_to_f64(d[i]); return 0;
        case JX_GGUF_Q8_0: {
            uint64_t nb = t->n_elems / 32, b;
            for (b = 0; b < nb; b++) {
                const uint8_t *blk = d + b * 34;
                uint16_t hs; double sc;
                memcpy(&hs, blk, 2);
                sc = jx_f16_to_f64(hs);
                for (i = 0; i < 32; i++) dst[b * 32 + i] = sc * (double)(int8_t)blk[2 + i];
            }
            return 0;
        }
        default: return JX_GGUF_ERR_TYPE;
    }
}

/* ---------------- schrijver ---------------- */
static void wr_u32(FILE *f, uint32_t v) { uint8_t b[4]; b[0] = (uint8_t)v; b[1] = (uint8_t)(v >> 8); b[2] = (uint8_t)(v >> 16); b[3] = (uint8_t)(v >> 24); fwrite(b, 1, 4, f); }
static void wr_u64(FILE *f, uint64_t v) { uint8_t b[8]; int i; for (i = 0; i < 8; i++) b[i] = (uint8_t)(v >> (8 * i)); fwrite(b, 1, 8, f); }
static void wr_str(FILE *f, const char *s) { uint64_t n = strlen(s); wr_u64(f, n); fwrite(s, 1, (size_t)n, f); }
static uint64_t str_size(const char *s) { return 8 + strlen(s); }

int jx_gguf_write_file(const char *path, const jx_gguf_write_tensor *ts, uint64_t n) {
    FILE *f = fopen(path, "wb");
    uint64_t i, pos, off = 0;
    if (!f) return JX_GGUF_ERR_IO;
    fwrite("GGUF", 1, 4, f);
    wr_u32(f, 3);
    wr_u64(f, n);
    wr_u64(f, 1);
    wr_str(f, "general.alignment");
    wr_u32(f, 4);
    wr_u32(f, 32);
    pos = 24 + str_size("general.alignment") + 4 + 4;
    for (i = 0; i < n; i++) {
        uint64_t j;
        wr_str(f, ts[i].name);
        wr_u32(f, ts[i].n_dims);
        for (j = 0; j < ts[i].n_dims; j++) wr_u64(f, ts[i].dims[j]);
        wr_u32(f, ts[i].type);
        wr_u64(f, off);
        pos += str_size(ts[i].name) + 4 + 8 * ts[i].n_dims + 4 + 8;
        off = align_up(off + ts[i].n_bytes, 32);
    }
    {
        uint64_t data_start = align_up(pos, 32), k;
        for (k = pos; k < data_start; k++) fputc(0, f);
        off = 0;
        for (i = 0; i < n; i++) {
            uint64_t end = off + ts[i].n_bytes, next = align_up(end, 32), k2;
            fwrite(ts[i].data, 1, (size_t)ts[i].n_bytes, f);
            if (i + 1 < n) for (k2 = end; k2 < next; k2++) fputc(0, f);
            off = next;
        }
    }
    if (fclose(f) != 0) return JX_GGUF_ERR_IO;
    return JX_GGUF_OK;
}

/* ---------------- SHA-256 (FIPS 180-4) ---------------- */
static const uint32_t SHA_K[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u };

static uint32_t rotr(uint32_t x, uint32_t n) { return (x >> n) | (x << (32 - n)); }

static void sha_block(uint32_t h[8], const uint8_t *p) {
    uint32_t w[64], a, b, c, d, e, f, g, hh, t1, t2;
    int i;
    for (i = 0; i < 16; i++) w[i] = ((uint32_t)p[4 * i] << 24) | ((uint32_t)p[4 * i + 1] << 16) | ((uint32_t)p[4 * i + 2] << 8) | p[4 * i + 3];
    for (i = 16; i < 64; i++) {
        uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
        uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    a = h[0]; b = h[1]; c = h[2]; d = h[3]; e = h[4]; f = h[5]; g = h[6]; hh = h[7];
    for (i = 0; i < 64; i++) {
        uint32_t s1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
        uint32_t ch = (e & f) ^ (~e & g);
        t1 = hh + s1 + ch + SHA_K[i] + w[i];
        {
            uint32_t s0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            t2 = s0 + maj;
        }
        hh = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
    }
    h[0] += a; h[1] += b; h[2] += c; h[3] += d; h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
}

void jx_sha256(const uint8_t *data, uint64_t len, uint8_t out[32]) {
    uint32_t h[8] = { 0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au, 0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u };
    uint64_t full = len / 64, i, rem = len % 64, bitlen = len * 8;
    uint8_t tail[128];
    size_t tlen;
    for (i = 0; i < full; i++) sha_block(h, data + i * 64);
    memcpy(tail, data + full * 64, (size_t)rem);
    tail[rem] = 0x80;
    tlen = (rem < 56) ? 64 : 128;
    memset(tail + rem + 1, 0, tlen - rem - 1);
    for (i = 0; i < 8; i++) tail[tlen - 1 - i] = (uint8_t)(bitlen >> (8 * i));
    sha_block(h, tail);
    if (tlen == 128) sha_block(h, tail + 64);
    for (i = 0; i < 8; i++) { out[4 * i] = (uint8_t)(h[i] >> 24); out[4 * i + 1] = (uint8_t)(h[i] >> 16); out[4 * i + 2] = (uint8_t)(h[i] >> 8); out[4 * i + 3] = (uint8_t)h[i]; }
}

/* ---------------- JNXC v1.0 container ---------------- */
static uint16_t le16(const uint8_t *p) { return (uint16_t)(p[0] | (p[1] << 8)); }
static uint32_t le32(const uint8_t *p) { return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24); }
static uint64_t le64(const uint8_t *p) { return (uint64_t)le32(p) | ((uint64_t)le32(p + 4) << 32); }

static int ct_equal32(const uint8_t *a, const uint8_t *b) { uint8_t d = 0; int i; for (i = 0; i < 32; i++) d |= (uint8_t)(a[i] ^ b[i]); return d == 0; }

int jx_jnxc_find_section(const uint8_t *buf, uint64_t len, uint32_t kind, const uint8_t **data, uint64_t *dlen) {
    uint32_t flags, count, hsize, i;
    uint64_t fsize, header;
    uint8_t *copy, digest[32];
    int found = 0;
    if (!buf || len < 64) return JX_GGUF_ERR_TRUNCATED;
    if (memcmp(buf, "JNXFILE", 8) != 0) return JX_GGUF_ERR_MAGIC;
    if (le16(buf + 8) != 1) return JX_GGUF_ERR_VERSION;
    flags = le32(buf + 12);
    if (flags & ~7u) return JX_GGUF_ERR_FORMAT;
    count = le32(buf + 16);
    hsize = le32(buf + 20);
    fsize = le64(buf + 24);
    if (count > 1024) return JX_GGUF_ERR_LIMIT;
    header = 64 + 32 * (uint64_t)count;
    if (hsize != header) return JX_GGUF_ERR_FORMAT;
    if (fsize != len) return JX_GGUF_ERR_FORMAT;
    if (header > len) return JX_GGUF_ERR_TRUNCATED;
    copy = (uint8_t *)malloc((size_t)len);
    if (!copy) return JX_GGUF_ERR_IO;
    memcpy(copy, buf, (size_t)len);
    memset(copy + 32, 0, 32);
    jx_sha256(copy, len, digest);
    free(copy);
    if (!ct_equal32(digest, buf + 32)) return JX_GGUF_ERR_FORMAT;
    for (i = 0; i < count; i++) {
        const uint8_t *e = buf + 64 + 32 * (uint64_t)i;
        uint32_t k = le32(e), sf = le32(e + 4);
        uint64_t off = le64(e + 8), sz = le64(e + 16), j;
        if (le64(e + 24) != 0 || sf != 0) return JX_GGUF_ERR_FORMAT;
        if (k < 1 || k > 5) return JX_GGUF_ERR_FORMAT;
        if (off < header || off > len || sz > len - off) return JX_GGUF_ERR_BOUNDS;
        if (off % 8 != 0) return JX_GGUF_ERR_FORMAT;
        for (j = 0; j < i; j++) {
            const uint8_t *p = buf + 64 + 32 * j;
            uint64_t po = le64(p + 8), ps = le64(p + 16);
            if (le32(p) == k) return JX_GGUF_ERR_FORMAT;
            if (sz > 0 && ps > 0 && off < po + ps && po < off + sz) return JX_GGUF_ERR_BOUNDS;
        }
        if (k == kind) { *data = buf + off; *dlen = sz; found = 1; }
    }
    return found ? JX_GGUF_OK : JX_GGUF_ERR_BOUNDS;
}

static void put16(uint8_t *p, uint16_t v) { p[0] = (uint8_t)v; p[1] = (uint8_t)(v >> 8); }
static void put32(uint8_t *p, uint32_t v) { int i; for (i = 0; i < 4; i++) p[i] = (uint8_t)(v >> (8 * i)); }
static void put64(uint8_t *p, uint64_t v) { int i; for (i = 0; i < 8; i++) p[i] = (uint8_t)(v >> (8 * i)); }

int jx_jnxc_write_file(const char *path, const char *source, const uint8_t *weights, uint64_t wlen, const uint8_t *gguf, uint64_t glen, const char *profile) {
    uint32_t kinds[4]; const uint8_t *ptrs[4]; uint64_t sizes[4]; uint32_t n = 0, flags = 0, i;
    uint64_t header, pos, total;
    uint8_t *out, digest[32];
    FILE *f;
    kinds[n] = JX_SEC_SOURCE; ptrs[n] = (const uint8_t *)source; sizes[n] = strlen(source); n++;
    if (weights) { kinds[n] = JX_SEC_WEIGHTS; ptrs[n] = weights; sizes[n] = wlen; n++; flags |= 4; }
    if (gguf) { kinds[n] = JX_SEC_GGUF; ptrs[n] = gguf; sizes[n] = glen; n++; flags |= 2; }
    if (profile) { kinds[n] = JX_SEC_PROFILE; ptrs[n] = (const uint8_t *)profile; sizes[n] = strlen(profile); n++; }
    header = 64 + 32 * (uint64_t)n;
    total = header;
    for (i = 0; i < n; i++) { total = (total + 7) / 8 * 8 + sizes[i]; }
    out = (uint8_t *)calloc((size_t)total, 1);
    if (!out) return JX_GGUF_ERR_IO;
    memcpy(out, "JNXFILE", 8);
    put16(out + 8, 1); put16(out + 10, 0);
    put32(out + 12, flags); put32(out + 16, n); put32(out + 20, (uint32_t)header); put64(out + 24, total);
    pos = header;
    for (i = 0; i < n; i++) {
        uint8_t *e = out + 64 + 32 * (uint64_t)i;
        pos = (pos + 7) / 8 * 8;
        put32(e, kinds[i]); put32(e + 4, 0); put64(e + 8, pos); put64(e + 16, sizes[i]); put64(e + 24, 0);
        memcpy(out + pos, ptrs[i], (size_t)sizes[i]);
        pos += sizes[i];
    }
    jx_sha256(out, total, digest);
    memcpy(out + 32, digest, 32);
    f = fopen(path, "wb");
    if (!f) { free(out); return JX_GGUF_ERR_IO; }
    if (fwrite(out, 1, (size_t)total, f) != (size_t)total) { fclose(f); free(out); return JX_GGUF_ERR_IO; }
    fclose(f);
    free(out);
    return JX_GGUF_OK;
}
