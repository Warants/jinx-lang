/* jx_abi.h — uniforme, geversioneerde C-ABI van Jinx (v1.1 / 1001). Puur standaard C11. */
#ifndef JX_ABI_H
#define JX_ABI_H
#include <stdint.h>
#include <stddef.h>
#if defined(_WIN32)
#define JX_EXPORT __declspec(dllexport)
#else
#define JX_EXPORT __attribute__((visibility("default")))
#endif
#ifdef __cplusplus
extern "C" {
#endif

#define JX_ABI_VERSION_CURRENT 1001u

enum { JX_OK = 0, JX_ERR_ABI_MISMATCH = 1, JX_ERR_DTYPE = 2, JX_ERR_SHAPE = 3, JX_ERR_NULL = 4,
       JX_ERR_NOT_LOADED = 5, JX_ERR_UNKNOWN_OP = 6, JX_ERR_BYTES = 7, JX_ERR_IO = 8,
       JX_ERR_OVERFLOW = 9, JX_ERR_NO_MAIN = 10, JX_ERR_RUNTIME = 11 };
enum { JX_ABI_DTYPE_F32 = 0, JX_ABI_DTYPE_F64 = 1, JX_ABI_DTYPE_F16 = 2, JX_ABI_DTYPE_BF16 = 3, JX_ABI_DTYPE_FP8 = 4 };

/* Uniforme zero-copy bufferbeschrijving (identiek aan jinx build --shared, N15):
   abi_version moet JX_ABI_VERSION_CURRENT (1001) zijn en struct_size moet sizeof(jx_buf_t) zijn. */
typedef struct {
    uint32_t abi_version;  /* JX_ABI_VERSION_CURRENT (1001) */
    uint32_t struct_size;  /* sizeof(jx_buf_t) */
    void *data;
    int64_t len;           /* aantal elementen */
    int64_t bytes;         /* aantal bytes */
    int32_t dtype;         /* JX_ABI_DTYPE_* */
    int32_t ndim;          /* aantal dimensies (1..8) */
    int64_t dims[8];       /* dimensies; elke dimensie > 0 */
} jx_buf_t;

JX_EXPORT int32_t jx_abi_version(void);                 /* 1001 = v1.1 */
JX_EXPORT int32_t jx_abi_validate_buf(const jx_buf_t *buf);
/* Voert de Jinx MLP-stap uit en schrijft 3 checksum-doubles naar out (len >= 3). */
JX_EXPORT int32_t jx_mlp_checksum(jx_buf_t *out);
/* Als hierboven, maar alloceert en kopieert per aanroep een nieuwe buffer ("voor"-variant). */
JX_EXPORT int32_t jx_mlp_checksum_copy(double **out_copy, int64_t *len);

/* Plugin-contract */
typedef struct jx_plugin {
    int32_t abi;
    int32_t loaded;
    int32_t (*invoke)(struct jx_plugin *self, int32_t opcode, jx_buf_t *out);
} jx_plugin;
JX_EXPORT int32_t jx_plugin_init(jx_plugin **out, int32_t host_abi);
JX_EXPORT int32_t jx_plugin_invoke(jx_plugin *p, int32_t opcode, jx_buf_t *out);
JX_EXPORT void jx_plugin_free(jx_plugin *p);
#ifdef __cplusplus
}
#endif
#endif
