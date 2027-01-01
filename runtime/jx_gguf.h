/* SPDX-License-Identifier: MIT OR Apache-2.0 */
/* Copyright (c) 2026-2027 Fedor Breugem (War Ants) */
/* JNX runtime exception: programs produced by the jinx compiler that contain or link */
/* this runtime code may be distributed under any terms without including the JNX */
/* license text or notice. See RUNTIME-EXCEPTION.md. */

/* jx_gguf.h — native, zero-dependency GGUF v3-laag voor Jinx (pure C11).
   Leest en schrijft echte GGUF v3-bestanden (magic "GGUF", version 3) met strikte
   bounds-/overflow-controles, en ondersteunt F32, F16, BF16, FP8 E4M3 en Q8_0-blokken.
   Daarnaast: het single-file JNX-containerformaat (JNXC v1.0, zie SPEC.md) om dezelfde
   gewichten embedded in één bestand/binary te bewaren. */
#ifndef JX_GGUF_H
#define JX_GGUF_H
#include <stdint.h>
#include <stddef.h>

enum { JX_GGUF_F32 = 0, JX_GGUF_F16 = 1, JX_GGUF_Q8_0 = 8, JX_GGUF_BF16 = 30, JX_GGUF_F8_E4M3 = 43 };

enum {
    JX_GGUF_OK = 0,
    JX_GGUF_ERR_IO = 1,          /* bestand niet te openen/lezen */
    JX_GGUF_ERR_MAGIC = 2,       /* magic != "GGUF" */
    JX_GGUF_ERR_VERSION = 3,     /* versie != 3 */
    JX_GGUF_ERR_TRUNCATED = 4,   /* onverwacht einde van bestand */
    JX_GGUF_ERR_BOUNDS = 5,      /* offset/grootte buiten bestand of overlap */
    JX_GGUF_ERR_OVERFLOW = 6,    /* telling/grootte loopt over */
    JX_GGUF_ERR_TYPE = 7,        /* niet-ondersteund type */
    JX_GGUF_ERR_LIMIT = 8,       /* telling boven de veiligheidslimiet */
    JX_GGUF_ERR_FORMAT = 9       /* ongeldige metadata/alignment/container */
};

#define JX_GGUF_MAX_TENSORS 65536u
#define JX_GGUF_MAX_KV 65536u
#define JX_GGUF_MAX_DIMS 4u
#define JX_GGUF_MAX_STRING (16u * 1024u * 1024u)
#define JX_GGUF_MAX_FILE ((uint64_t)64 * 1024 * 1024 * 1024)

typedef struct {
    char *name;
    uint32_t n_dims;
    uint64_t dims[4];
    uint32_t type;
    uint64_t offset;     /* relatief t.o.v. het begin van de datasektie */
    uint64_t n_elems;
    uint64_t n_bytes;
    const uint8_t *data; /* wijst in gg->file */
} jx_gguf_tensor;

typedef struct {
    uint8_t *file;
    uint64_t file_size;
    uint64_t n_tensors;
    uint64_t n_kv;
    uint32_t alignment;
    uint64_t data_offset;
    jx_gguf_tensor *tensors;
    int owns_file;       /* 1 als de buffer door jx_gguf_load_file is gealloceerd */
} jx_gguf;

const char *jx_gguf_strerror(int code);
int jx_gguf_load_mem(const uint8_t *buf, uint64_t len, jx_gguf *out);
int jx_gguf_load_file(const char *path, jx_gguf *out);
const jx_gguf_tensor *jx_gguf_find(const jx_gguf *g, const char *name);
void jx_gguf_free(jx_gguf *g);
/* Zet tensor om naar f64 (compacte opslag f16/bf16/fp8/Q8_0 -> f64). dst heeft n_elems doubles. */
int jx_gguf_to_f64(const jx_gguf_tensor *t, double *dst);

/* Schrijver voor de deterministische test-MLP. */
typedef struct { const char *name; uint32_t type; uint32_t n_dims; uint64_t dims[4]; const void *data; uint64_t n_bytes; } jx_gguf_write_tensor;
int jx_gguf_write_file(const char *path, const jx_gguf_write_tensor *ts, uint64_t n);

/* Compacte conversies (zelfde afronding als de Jinx-runtime: round-to-nearest-even). */
uint16_t jx_f64_to_f16(double x);
double jx_f16_to_f64(uint16_t h);
uint16_t jx_f64_to_bf16(double x);
double jx_bf16_to_f64(uint16_t h);
uint8_t jx_f64_to_fp8(double x);
double jx_fp8_to_f64(uint8_t b);

/* ---- single-file JNX-container (JNXC v1.0) ---- */
enum { JX_SEC_SOURCE = 1, JX_SEC_WEIGHTS = 2, JX_SEC_GGUF = 3, JX_SEC_PROFILE = 4, JX_SEC_SIGNATURE = 5 };
/* Valideert magic, versie, sectietabel, grenzen en de SHA-256 checksum.
   Geeft bij succes via data/dlen de sectie van het gevraagde type terug (wijst in buf). */
int jx_jnxc_find_section(const uint8_t *buf, uint64_t len, uint32_t kind, const uint8_t **data, uint64_t *dlen);
int jx_jnxc_write_file(const char *path, const char *source, const uint8_t *weights, uint64_t wlen, const uint8_t *gguf, uint64_t glen, const char *profile);
void jx_sha256(const uint8_t *data, uint64_t len, uint8_t out[32]);
#endif
