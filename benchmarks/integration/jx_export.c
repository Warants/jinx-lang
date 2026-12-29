/* jx_export.c — exporteert de gecompileerde Jinx MLP (mlp_bench.jnx -> C11) als thread-safe C-ABI.
   N10: gebruikt thread-local output-capture uit src/runtime.c (geen dup2, geen procesbrede stdout-race,
   en volledig MSVC-compatibel zonder <unistd.h>). N15: uniforme geversioneerde jx_buf_t (v1001). */
#include "jx_abi.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int jx_mlp_main(void);
void jx_capture_begin(char *buf, size_t cap);
size_t jx_capture_end(void);

JX_EXPORT int32_t jx_abi_version(void) { return (int32_t)JX_ABI_VERSION_CURRENT; }

static size_t jx_abi_dtype_size(int32_t dtype) {
    switch (dtype) {
        case JX_ABI_DTYPE_F32: return 4;
        case JX_ABI_DTYPE_F64: return 8;
        case JX_ABI_DTYPE_F16: return 2;
        case JX_ABI_DTYPE_BF16: return 2;
        case JX_ABI_DTYPE_FP8: return 1;
        default: return 0;
    }
}

JX_EXPORT int32_t jx_abi_validate_buf(const jx_buf_t *buf) {
    int32_t d;
    uint64_t product = 1;
    size_t es;
    if (!buf) return JX_ERR_NULL;
    if (buf->abi_version != JX_ABI_VERSION_CURRENT || buf->struct_size != (uint32_t)sizeof(jx_buf_t)) {
        return JX_ERR_ABI_MISMATCH;
    }
    if (!buf->data) return JX_ERR_NULL;
    es = jx_abi_dtype_size(buf->dtype);
    if (es == 0) return JX_ERR_DTYPE;
    if (buf->ndim < 1 || buf->ndim > 8) return JX_ERR_SHAPE;
    for (d = 0; d < buf->ndim; d++) {
        uint64_t dim = (uint64_t)buf->dims[d];
        if (buf->dims[d] <= 0) return JX_ERR_SHAPE;
        if (product > UINT64_MAX / dim) return JX_ERR_OVERFLOW;
        product *= dim;
    }
    if (buf->len <= 0 || (uint64_t)buf->len != product) return JX_ERR_SHAPE;
    if (product > (uint64_t)SIZE_MAX / (uint64_t)es) return JX_ERR_OVERFLOW;
    if (buf->bytes < 0 || (uint64_t)buf->bytes < product * (uint64_t)es) return JX_ERR_BYTES;
    return JX_OK;
}

static int32_t run_mlp(double *dst) {
    char buf[512];
    jx_capture_begin(buf, sizeof buf);
    jx_mlp_main();
    (void)jx_capture_end();
    char *p = strchr(buf, '[');
    if (!p) return JX_ERR_IO;
    p++;
    for (int i = 0; i < 3; i++) {
        char *end;
        dst[i] = strtod(p, &end);
        if (end == p) return JX_ERR_IO;
        p = end;
        while (*p == ',' || *p == ' ') p++;
    }
    return JX_OK;
}

JX_EXPORT int32_t jx_mlp_checksum(jx_buf_t *out) {
    int32_t rc = jx_abi_validate_buf(out);
    if (rc != JX_OK) return rc;
    if (out->dtype != JX_ABI_DTYPE_F64) return JX_ERR_DTYPE;
    if (out->len < 3 || out->bytes < 3 * 8) return JX_ERR_SHAPE;
    return run_mlp((double *)out->data);
}

JX_EXPORT int32_t jx_mlp_checksum_copy(double **out_copy, int64_t *len) {
    if (!out_copy || !len) return JX_ERR_NULL;
    double tmp[3];
    int32_t rc = run_mlp(tmp);
    if (rc != JX_OK) return rc;
    double *c = (double *)malloc(3 * sizeof(double));
    if (!c) return JX_ERR_NULL;
    memcpy(c, tmp, sizeof tmp);
    *out_copy = c;
    *len = 3;
    return JX_OK;
}

static int32_t plugin_invoke_impl(jx_plugin *self, int32_t opcode, jx_buf_t *out) {
    if (!self || !self->loaded) return JX_ERR_NOT_LOADED;
    if (opcode != 1) return JX_ERR_UNKNOWN_OP;
    return jx_mlp_checksum(out);
}
JX_EXPORT int32_t jx_plugin_init(jx_plugin **out, int32_t host_abi) {
    if (!out) return JX_ERR_NULL;
    if (host_abi != jx_abi_version()) return JX_ERR_ABI_MISMATCH;
    jx_plugin *p = (jx_plugin *)calloc(1, sizeof(jx_plugin));
    if (!p) return JX_ERR_NULL;
    p->abi = host_abi; p->loaded = 1; p->invoke = plugin_invoke_impl;
    *out = p;
    return JX_OK;
}
JX_EXPORT int32_t jx_plugin_invoke(jx_plugin *p, int32_t opcode, jx_buf_t *out) {
    return plugin_invoke_impl(p, opcode, out);
}
JX_EXPORT void jx_plugin_free(jx_plugin *p) { if (p) { p->loaded = 0; free(p); } }
