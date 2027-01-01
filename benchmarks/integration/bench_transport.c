/* bench_transport.c — pure transport-overhead (no-op) los van het MLP-rekenwerk.
   Gebruik: bench_transport <direct|dlopen|pijp> <bytes>
   De no-op valideert de buffer (NULL, lengte) en geeft een checksum (som van alle bytes) terug,
   zonder modelberekening. Uitvoer: us_per_call checksum */
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <limits.h>
#include <dlfcn.h>
#include "../../runtime/jx_plugin_load.h"
#include <time.h>
#include <unistd.h>
#include <sys/wait.h>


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

/* no-op in de gedeelde bibliotheek: alleen validatie + som */
int32_t jx_noop_sum(const uint8_t *buf, int64_t len, double *out);

static int64_t calls_for(int64_t bytes) { if (bytes <= 1024) return 20000; if (bytes <= 1024 * 1024) return 2000; return 200; }

int main(int argc, char **argv) {
    if (argc < 3) return 2;
    const char *mode = argv[1];
    int64_t bytes = atoll(argv[2]);
    int64_t calls = calls_for(bytes);
    uint8_t *buf = (uint8_t *)malloc((size_t)bytes);
    if (!buf) return 1;
    for (int64_t i = 0; i < bytes; i++) buf[i] = (uint8_t)(i % 251);
    double sum = 0.0, t0, t1;
    if (strcmp(mode, "direct") == 0) {
        t0 = now();
        for (int64_t c = 0; c < calls; c++) { double s = 0; if (jx_noop_sum(buf, bytes, &s) != 0) return 1; sum = s; }
        t1 = now();
    } else if (strcmp(mode, "dlopen") == 0) {
        void *h = load_verified("./build/libnoop.so");
        if (!h) { fprintf(stderr, "%s\n", dlerror()); return 1; }
        int32_t (*f)(const uint8_t *, int64_t, double *) = (int32_t (*)(const uint8_t *, int64_t, double *))dlsym(h, "jx_noop_sum");
        if (!f) return 1;
        t0 = now();
        for (int64_t c = 0; c < calls; c++) { double s = 0; if (f(buf, bytes, &s) != 0) return 1; sum = s; }
        t1 = now();
        jx_plugin_close(h);
    } else if (strcmp(mode, "pijp") == 0) {
        /* IPC: buffer door een pipe naar een kindproces, kind stuurt alleen de som terug */
        int to_child[2], from_child[2];
        if (pipe(to_child) || pipe(from_child)) return 1;
        pid_t pid = fork();
        if (pid == 0) {
            close(to_child[1]);
            close(from_child[0]);
            uint8_t *b = (uint8_t *)malloc((size_t)bytes);
            for (;;) {
                int64_t got = 0;
                while (got < bytes) { ssize_t n = read(to_child[0], b + got, (size_t)(bytes - got)); if (n <= 0) { free(b); _exit(0); } got += n; }
                double s = 0; for (int64_t i = 0; i < bytes; i++) s += b[i];
                if (write(from_child[1], &s, sizeof s) != (ssize_t)sizeof s) _exit(1);
            }
        }
        close(to_child[0]);
        close(from_child[1]);
        t0 = now();
        for (int64_t c = 0; c < calls; c++) {
            int64_t sent = 0;
            while (sent < bytes) { ssize_t n = write(to_child[1], buf + sent, (size_t)(bytes - sent)); if (n <= 0) return 1; sent += n; }
            if (read(from_child[0], &sum, sizeof sum) != (ssize_t)sizeof sum) return 1;
        }
        t1 = now();
        close(to_child[1]);
        waitpid(pid, NULL, 0);
    } else return 2;
    printf("%.4f %.1f\n", (t1 - t0) * 1e6 / (double)calls, sum);
    free(buf);
    return 0;
}
