/* tests/fuzz_gguf_container.c — deterministische defensieve fuzzer voor
   runtime/jx_gguf.c (jx_gguf_load_mem, jx_gguf_find, jx_gguf_to_f64, jx_jnxc_find_section).
   Compileer en draai met:
     gcc -std=c11 -O1 -g -Wall -Wextra -Wpedantic -Werror \
         -fsanitize=address,undefined,leak -fno-sanitize-recover=all \
         tests/fuzz_gguf_container.c runtime/jx_gguf.c -o /tmp/fuzz_gguf -lm
*/
#include "../runtime/jx_gguf.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint64_t rng_state = 0x4A4E5846555A5A31ULL; /* "JNXFUZZ1" */

static uint64_t rng_next(void) {
    uint64_t x = rng_state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    rng_state = x;
    return x * 2685821657736338717ULL;
}

static void put_u32(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)((v >> 24) & 0xFFu);
}

static void put_u64(uint8_t *p, uint64_t v) {
    int i;
    for (i = 0; i < 8; i++) p[i] = (uint8_t)((v >> (i * 8)) & 0xFFu);
}

static uint8_t *read_all(const char *path, uint64_t *out_len) {
    FILE *f = fopen(path, "rb");
    long sz;
    uint8_t *buf;
    if (!f) return NULL;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return NULL; }
    sz = ftell(f);
    if (sz < 0) { fclose(f); return NULL; }
    rewind(f);
    buf = (uint8_t *)malloc((size_t)(sz > 0 ? sz : 1));
    if (!buf) { fclose(f); return NULL; }
    if (sz > 0 && fread(buf, 1, (size_t)sz, f) != (size_t)sz) {
        free(buf);
        fclose(f);
        return NULL;
    }
    fclose(f);
    *out_len = (uint64_t)sz;
    return buf;
}

static void exercise_gguf(const uint8_t *buf, uint64_t len, uint64_t *ok_count, uint64_t *err_count) {
    jx_gguf g;
    int rc = jx_gguf_load_mem(buf, len, &g);
    if (rc == JX_GGUF_OK) {
        uint64_t i;
        (*ok_count)++;
        (void)jx_gguf_find(&g, "w0");
        (void)jx_gguf_find(&g, "nonexistent");
        for (i = 0; i < g.n_tensors && i < 4; i++) {
            const jx_gguf_tensor *t = &g.tensors[i];
            if (t->n_elems > 0 && t->n_elems <= 4096) {
                double *dst = (double *)malloc((size_t)t->n_elems * sizeof(double));
                if (dst) {
                    (void)jx_gguf_to_f64(t, dst);
                    free(dst);
                }
            }
        }
        jx_gguf_free(&g);
    } else {
        (*err_count)++;
    }
}

static void exercise_jnxc(const uint8_t *buf, uint64_t len, uint64_t *ok_count, uint64_t *err_count) {
    static const uint32_t kinds[7] = { 0, JX_SEC_SOURCE, JX_SEC_WEIGHTS, JX_SEC_GGUF, JX_SEC_PROFILE, JX_SEC_SIGNATURE, 0xFFFFFFFFu };
    int k;
    int any_ok = 0;
    for (k = 0; k < 7; k++) {
        const uint8_t *data = NULL;
        uint64_t dlen = 0;
        int rc = jx_jnxc_find_section(buf, len, kinds[k], &data, &dlen);
        if (rc == JX_GGUF_OK) {
            any_ok = 1;
            /* Controleer dat teruggegeven slice strikt binnen buf ligt. */
            if (dlen > 0 && (data < buf || (uint64_t)(data - buf) + dlen > len)) {
                fprintf(stderr, "FATAL: jx_jnxc_find_section out-of-bounds slice!\n");
                exit(99);
            }
        }
    }
    if (any_ok) (*ok_count)++; else (*err_count)++;
}

static void mutate_buf(uint8_t *buf, uint64_t *len, uint64_t cap) {
    uint64_t mode = rng_next() % 7;
    if (*len == 0) {
        *len = (rng_next() % 64) + 1;
        if (*len > cap) *len = cap;
        for (uint64_t i = 0; i < *len; i++) buf[i] = (uint8_t)(rng_next() & 0xFFu);
        return;
    }
    if (mode == 0) {
        /* 1..4 bitflips */
        uint64_t n = (rng_next() % 4) + 1;
        for (uint64_t i = 0; i < n; i++) {
            uint64_t pos = rng_next() % (*len);
            buf[pos] ^= (uint8_t)(1u << (rng_next() & 7u));
        }
    } else if (mode == 1) {
        /* Truncatie */
        *len = rng_next() % (*len);
    } else if (mode == 2) {
        /* Injecteer grenswaarde u64 (UINT64_MAX, 0x80000000, 65537, 0) */
        static const uint64_t vals[6] = {
            0ULL, 1ULL, 65537ULL, 0x7FFFFFFFULL, 0x8000000000000000ULL, 0xFFFFFFFFFFFFFFFFULL
        };
        if (*len >= 8) {
            uint64_t pos = rng_next() % (*len - 7);
            put_u64(buf + pos, vals[rng_next() % 6]);
        }
    } else if (mode == 3) {
        /* Injecteer grenswaarde u32 */
        static const uint32_t vals[6] = { 0u, 3u, 5u, 99u, 0x7FFFFFFFu, 0xFFFFFFFFu };
        if (*len >= 4) {
            uint64_t pos = rng_next() % (*len - 3);
            put_u32(buf + pos, vals[rng_next() % 6]);
        }
    } else if (mode == 4) {
        /* Verleng met willekeurige bytes */
        uint64_t add = (rng_next() % 64) + 1;
        if (*len + add > cap) add = cap - *len;
        for (uint64_t i = 0; i < add; i++) buf[*len + i] = (uint8_t)(rng_next() & 0xFFu);
        *len += add;
    } else if (mode == 5) {
        /* Overschrijf een blok met 0xFF of 0x00 */
        uint64_t pos = rng_next() % (*len);
        uint64_t n = (rng_next() % 32) + 1;
        if (pos + n > *len) n = *len - pos;
        memset(buf + pos, (rng_next() & 1u) ? 0xFF : 0x00, (size_t)n);
    } else {
        /* Volledig willekeurige buffer */
        uint64_t n = rng_next() % 256;
        if (n > cap) n = cap;
        for (uint64_t i = 0; i < n; i++) buf[i] = (uint8_t)(rng_next() & 0xFFu);
        *len = n;
    }
}

int main(void) {
    const char *tmp_gguf = "/tmp/jinx_fuzz_seed.gguf";
    const char *tmp_jnxc = "/tmp/jinx_fuzz_seed.jnxc";
    float wdata[8] = { 1.0f, -2.0f, 3.5f, 0.25f, -0.5f, 4.0f, 0.0f, 1.5f };
    jx_gguf_write_tensor wt[2];
    uint8_t *seed_gguf = NULL, *seed_jnxc = NULL;
    uint64_t seed_gguf_len = 0, seed_jnxc_len = 0;
    uint64_t gguf_ok = 0, gguf_err = 0, jnxc_ok = 0, jnxc_err = 0;
    uint64_t total_cases = 0;
    uint64_t cap = 16384;
    uint8_t *work = (uint8_t *)malloc((size_t)cap);
    if (!work) return 2;

    memset(wt, 0, sizeof(wt));
    wt[0].name = "w0";
    wt[0].type = JX_GGUF_F32;
    wt[0].n_dims = 2;
    wt[0].dims[0] = 2; wt[0].dims[1] = 2;
    wt[0].data = wdata;
    wt[0].n_bytes = 4 * sizeof(float);

    wt[1].name = "w1";
    wt[1].type = JX_GGUF_F32;
    wt[1].n_dims = 1;
    wt[1].dims[0] = 4;
    wt[1].data = wdata + 4;
    wt[1].n_bytes = 4 * sizeof(float);

    if (jx_gguf_write_file(tmp_gguf, wt, 2) != JX_GGUF_OK) {
        fprintf(stderr, "FAIL: kan seed GGUF niet schrijven\n");
        free(work);
        return 2;
    }
    seed_gguf = read_all(tmp_gguf, &seed_gguf_len);
    if (!seed_gguf || seed_gguf_len == 0 || seed_gguf_len > cap - 256) {
        fprintf(stderr, "FAIL: kan seed GGUF niet lezen\n");
        free(seed_gguf);
        free(work);
        return 2;
    }
    if (jx_jnxc_write_file(tmp_jnxc, "fn main() { print(1) }", (const uint8_t *)wdata, sizeof(wdata),
                           seed_gguf, seed_gguf_len, "cpu") != JX_GGUF_OK) {
        fprintf(stderr, "FAIL: kan seed JNXC niet schrijven\n");
        free(seed_gguf);
        free(work);
        return 2;
    }
    seed_jnxc = read_all(tmp_jnxc, &seed_jnxc_len);
    remove(tmp_gguf);
    remove(tmp_jnxc);
    if (!seed_jnxc || seed_jnxc_len == 0 || seed_jnxc_len > cap - 256) {
        fprintf(stderr, "FAIL: kan seed JNXC niet lezen\n");
        free(seed_gguf);
        free(seed_jnxc);
        free(work);
        return 2;
    }

    /* 1. Basischecks: geldige seeds moeten slagen, NULL/leeg moet falen */
    exercise_gguf(seed_gguf, seed_gguf_len, &gguf_ok, &gguf_err);
    exercise_jnxc(seed_jnxc, seed_jnxc_len, &jnxc_ok, &jnxc_err);
    if (gguf_ok != 1 || jnxc_ok != 1) {
        fprintf(stderr, "FAIL: geldige seeds werden niet geaccepteerd (gguf_ok=%llu jnxc_ok=%llu)\n",
                (unsigned long long)gguf_ok, (unsigned long long)jnxc_ok);
        free(seed_gguf); free(seed_jnxc); free(work);
        return 3;
    }
    exercise_gguf(NULL, 0, &gguf_ok, &gguf_err);
    exercise_jnxc(NULL, 0, &jnxc_ok, &jnxc_err);
    total_cases += 4;

    /* 2. Expliciete grenswaarde-cases op GGUF-header (enorme counts, foute versie, overflow) */
    {
        uint8_t hdr[64];
        memset(hdr, 0, sizeof(hdr));
        memcpy(hdr, "GGUF", 4);
        put_u32(hdr + 4, 3u);
        put_u64(hdr + 8, 0xFFFFFFFFFFFFFFFFULL);  /* tensor_count overflow */
        put_u64(hdr + 16, 0ULL);
        exercise_gguf(hdr, sizeof(hdr), &gguf_ok, &gguf_err);

        put_u64(hdr + 8, 0ULL);
        put_u64(hdr + 16, 0xFFFFFFFFFFFFFFFFULL); /* kv_count overflow */
        exercise_gguf(hdr, sizeof(hdr), &gguf_ok, &gguf_err);

        put_u32(hdr + 4, 2u); /* foute versie */
        put_u64(hdr + 16, 0ULL);
        exercise_gguf(hdr, sizeof(hdr), &gguf_ok, &gguf_err);

        /* Truncatie van elke lengte 0..min(seed_gguf_len, 128) */
        for (uint64_t t = 0; t < seed_gguf_len && t < 128; t++) {
            exercise_gguf(seed_gguf, t, &gguf_ok, &gguf_err);
            total_cases++;
        }
        /* Truncatie van JNXC 0..min(seed_jnxc_len, 128) */
        for (uint64_t t = 0; t < seed_jnxc_len && t < 128; t++) {
            exercise_jnxc(seed_jnxc, t, &jnxc_ok, &jnxc_err);
            total_cases++;
        }
        total_cases += 3;
    }

    /* 3. 3.000 gemuteerde GGUF-inputs */
    for (int i = 0; i < 3000; i++) {
        uint64_t len = seed_gguf_len;
        memcpy(work, seed_gguf, (size_t)len);
        mutate_buf(work, &len, cap);
        if ((i % 3) == 0) mutate_buf(work, &len, cap); /* dubbele mutatie */
        exercise_gguf(work, len, &gguf_ok, &gguf_err);
        total_cases++;
    }

    /* 4. 3.000 gemuteerde JNXC-container-inputs */
    for (int i = 0; i < 3000; i++) {
        uint64_t len = seed_jnxc_len;
        memcpy(work, seed_jnxc, (size_t)len);
        mutate_buf(work, &len, cap);
        if ((i % 3) == 0) mutate_buf(work, &len, cap);
        exercise_jnxc(work, len, &jnxc_ok, &jnxc_err);
        total_cases++;
    }

    printf("FUZZ_C_PASS total=%llu gguf_ok=%llu gguf_err=%llu jnxc_ok=%llu jnxc_err=%llu\n",
           (unsigned long long)total_cases,
           (unsigned long long)gguf_ok, (unsigned long long)gguf_err,
           (unsigned long long)jnxc_ok, (unsigned long long)jnxc_err);

    free(seed_gguf);
    free(seed_jnxc);
    free(work);
    return 0;
}
