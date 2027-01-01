/* noop_lib.c — no-op transportfunctie voor de pure transport-overhead benchmark (pure C11). */
#include <stdint.h>
#include <stddef.h>
int32_t jx_noop_sum(const uint8_t *buf, int64_t len, double *out) {
    double s = 0.0;
    int64_t i;
    if (!buf || !out || len <= 0) return 4;
    for (i = 0; i < len; i++) s += buf[i];
    *out = s;
    return 0;
}
