/* bench_native.c — directe native aanroep, C-ABI via dlopen en plugin-laden.
   Gebruik: bench_native <modus> <calls>
   modi: native | cabi_copy | cabi_zero | plugin_load | plugin_invoke
   Uitvoer: ms_per_call totaal_s checksum... (plugin_load: ms per laadbeurt) */
#define _GNU_SOURCE
#include "jx_abi.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <dlfcn.h>
#include <limits.h>
#include "../../runtime/jx_plugin_load.h"
#include <time.h>


/* W1: plugins alleen via absoluut, gecanoniseerd pad en met SHA-256-pin laden (runtime/jx_plugin_load.c).
 * De benchmark bepaalt bij de eerste keer het canonieke pad en de pin; elke volgende laadbeurt wordt
 * tegen die pin gecontroleerd. Een relatief pad bereikt dlopen dus nooit. */
static char g_lib_path[4096];
static char g_lib_pin[65];
static void *load_verified(const char *rel) {
    if (!g_lib_pin[0]) {
        if (!realpath(rel, g_lib_path) || jx_plugin_sha256_file(g_lib_path, g_lib_pin) != 0) { fprintf(stderr, "plugin-pad of pin kan niet worden bepaald: %s\n", rel); return NULL; }
    }
    int err = 0;
    void *h = jx_plugin_load_verified(g_lib_path, g_lib_pin, &err);
    if (!h) fprintf(stderr, "plugin geweigerd (%d): %s\n", err, jx_plugin_strerror(err));
    return h;
}

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }

int main(int argc, char **argv) {
    if (argc < 3) return 2;
    const char *mode = argv[1];
    int calls = atoi(argv[2]);
    double out[3] = {0, 0, 0};
    jx_buf_t buf = { JX_ABI_VERSION_CURRENT, (uint32_t)sizeof(jx_buf_t), out, 3, 24, JX_ABI_DTYPE_F64, 1, { 3, 0, 0, 0, 0, 0, 0, 0 } };
    double t0, t1;
    if (strcmp(mode, "native") == 0) {
        t0 = now();
        for (int i = 0; i < calls; i++) if (jx_mlp_checksum(&buf) != JX_OK) return 1;
        t1 = now();
    } else if (strcmp(mode, "cabi_copy") == 0) {
        t0 = now();
        for (int i = 0; i < calls; i++) {
            void *h = load_verified("./build/libjinx_mlp.so");
            if (!h) { fprintf(stderr, "%s\n", dlerror()); return 1; }
            int32_t (*ver)(void) = (int32_t (*)(void))dlsym(h, "jx_abi_version");
            int32_t (*f)(double **, int64_t *) = (int32_t (*)(double **, int64_t *))dlsym(h, "jx_mlp_checksum_copy");
            if (!ver || ver() != (int32_t)JX_ABI_VERSION_CURRENT || !f) return 1;
            double *c; int64_t n;
            if (f(&c, &n) != JX_OK) return 1;
            memcpy(out, c, 24);
            free(c);
            jx_plugin_close(h);
        }
        t1 = now();
    } else if (strcmp(mode, "cabi_zero") == 0) {
        t0 = now();
        void *h = load_verified("./build/libjinx_mlp.so");
        if (!h) { fprintf(stderr, "%s\n", dlerror()); return 1; }
        int32_t (*ver)(void) = (int32_t (*)(void))dlsym(h, "jx_abi_version");
        int32_t (*f)(jx_buf_t *) = (int32_t (*)(jx_buf_t *))dlsym(h, "jx_mlp_checksum");
        if (!ver || ver() != (int32_t)JX_ABI_VERSION_CURRENT || !f) return 1;
        for (int i = 0; i < calls; i++) if (f(&buf) != JX_OK) return 1;
        jx_plugin_close(h);
        t1 = now();
    } else if (strcmp(mode, "plugin_invoke") == 0) {
        t0 = now();
        void *h = load_verified("./build/libjinx_mlp.so");
        int32_t (*init)(jx_plugin **, int32_t) = (int32_t (*)(jx_plugin **, int32_t))dlsym(h, "jx_plugin_init");
        int32_t (*inv)(jx_plugin *, int32_t, jx_buf_t *) = (int32_t (*)(jx_plugin *, int32_t, jx_buf_t *))dlsym(h, "jx_plugin_invoke");
        void (*fr)(jx_plugin *) = (void (*)(jx_plugin *))dlsym(h, "jx_plugin_free");
        jx_plugin *p = NULL;
        if (init(&p, (int32_t)JX_ABI_VERSION_CURRENT) != JX_OK) return 1;
        for (int i = 0; i < calls; i++) if (inv(p, 1, &buf) != JX_OK) return 1;
        fr(p);
        jx_plugin_close(h);
        t1 = now();
    } else if (strcmp(mode, "plugin_load") == 0) {
        t0 = now();
        for (int i = 0; i < calls; i++) {
            void *h = load_verified("./build/libjinx_mlp.so");
            int32_t (*init)(jx_plugin **, int32_t) = (int32_t (*)(jx_plugin **, int32_t))dlsym(h, "jx_plugin_init");
            void (*fr)(jx_plugin *) = (void (*)(jx_plugin *))dlsym(h, "jx_plugin_free");
            jx_plugin *p = NULL;
            if (init(&p, (int32_t)JX_ABI_VERSION_CURRENT) != JX_OK) return 1;
            fr(p);
            jx_plugin_close(h);
        }
        t1 = now();
        /* checksum via eenmalige invoke zodat ook dit pad gecontroleerd wordt */
        void *h = load_verified("./build/libjinx_mlp.so");
        int32_t (*init)(jx_plugin **, int32_t) = (int32_t (*)(jx_plugin **, int32_t))dlsym(h, "jx_plugin_init");
        jx_plugin *p = NULL; init(&p, (int32_t)JX_ABI_VERSION_CURRENT);
        p->invoke(p, 1, &buf);
    } else return 2;
    printf("%.6f %.6f [%.15g, %.15g, %.15g]\n", (t1 - t0) * 1000.0 / calls, t1 - t0, out[0], out[1], out[2]);
    return 0;
}
