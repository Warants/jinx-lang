/* mlp_gguf.c — deterministische test-MLP met compacte f16/bf16-gewichten.
   Modi:
     gen <model.gguf> <model.jnxc> <embedded_weights.h>
         schrijft een echt GGUF v3-bestand, een single-file JNX-container en een C-header
         met dezelfde compacte gewichten (voor de embedded binary).
     loose <model.gguf>      losse-GGUF-aanpak: bestand openen, header/metadata parsen, gewichten lezen, MLP draaien
     container <model.jnxc>  single-file container: bestand openen, SHA-256 + secties valideren, gewichten lezen, MLP draaien
     embedded                embedded single-file: gewichten staan als bytes in de binary zelf (nul externe bestanden)
   Uitvoer: checksum [x[0,0], som(x), gewogen som(x)] (zelfde definitie als benchmarks/mlp_bench.jnx). */
#include "../../runtime/jx_gguf.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

enum { B = 128, D = 256, H = 128, ITERS = 10 };

static double w1_formula(int i, int j) { return (double)((i * 5 + j * 11) % 13) / 64.0 - 0.09375; }
static double w2_formula(int i, int j) { return (double)((i * 3 + j * 2) % 11) / 64.0 - 0.078125; }
static double x_formula(int i, int j) { return (double)((i * 7 + j * 3) % 17) / 16.0 - 0.5; }

/* Gewichtenblob: kop "JXW1", dan w1 als f16 [D*H], w2 als bf16 [H*D], x0 als f16 [B*D]. */
static uint64_t blob_size(void) { return 8 + (uint64_t)D * H * 2 + (uint64_t)H * D * 2 + (uint64_t)B * D * 2; }

static void make_blob(uint8_t *blob, const uint16_t *w1, const uint16_t *w2, const uint16_t *x0) {
    memcpy(blob, "JXW1\x01\x00\x00\x00", 8);
    memcpy(blob + 8, w1, (size_t)D * H * 2);
    memcpy(blob + 8 + D * H * 2, w2, (size_t)H * D * 2);
    memcpy(blob + 8 + D * H * 2 + H * D * 2, x0, (size_t)B * D * 2);
}

static int blob_decode(const uint8_t *blob, uint64_t len, double *w1, double *w2, double *x) {
    uint64_t i;
    if (len != blob_size() || memcmp(blob, "JXW1", 4) != 0) return -1;
    for (i = 0; i < (uint64_t)D * H; i++) { uint16_t h; memcpy(&h, blob + 8 + 2 * i, 2); w1[i] = jx_f16_to_f64(h); }
    for (i = 0; i < (uint64_t)H * D; i++) { uint16_t h; memcpy(&h, blob + 8 + D * H * 2 + 2 * i, 2); w2[i] = jx_bf16_to_f64(h); }
    for (i = 0; i < (uint64_t)B * D; i++) { uint16_t h; memcpy(&h, blob + 8 + D * H * 2 + H * D * 2 + 2 * i, 2); x[i] = jx_f16_to_f64(h); }
    return 0;
}

static void matmul(const double *a, const double *b, double *c, int m, int k, int n) {
    int i, p, j;
    for (i = 0; i < m * n; i++) c[i] = 0.0;
    for (i = 0; i < m; i++)
        for (p = 0; p < k; p++) {
            double av = a[i * k + p];
            for (j = 0; j < n; j++) c[i * n + j] += av * b[p * n + j];
        }
}

static void run_mlp(double *x, const double *w1, const double *w2) {
    static double h[B * H], y[B * D];
    int it, i;
    for (it = 0; it < ITERS; it++) {
        matmul(x, w1, h, B, D, H);
        for (i = 0; i < B * H; i++) h[i] = h[i] / (1.0 + exp(-h[i]));
        matmul(h, w2, y, B, H, D);
        for (i = 0; i < B * D; i++) x[i] = x[i] + 0.125 * y[i];
    }
}

static void print_checksum(const double *x) {
    double s = 0.0, w = 0.0;
    int i, j;
    for (i = 0; i < B; i++)
        for (j = 0; j < D; j++) { double v = x[i * D + j]; s += v; w += v * (double)(i * D + j + 1); }
    printf("checksum [%.15g, %.15g, %.15g]\n", x[0], s, w);
}

static int gen(const char *gguf_path, const char *jnxc_path, const char *hdr_path) {
    static uint16_t w1[D * H], w2[H * D], x0[B * D];
    int i, j;
    uint8_t *blob = (uint8_t *)malloc((size_t)blob_size());
    FILE *f, *g;
    long sz;
    uint8_t *gbuf;
    jx_gguf_write_tensor ts[3];
    if (!blob) return 1;
    for (i = 0; i < D; i++) for (j = 0; j < H; j++) w1[i * H + j] = jx_f64_to_f16(w1_formula(i, j));
    for (i = 0; i < H; i++) for (j = 0; j < D; j++) w2[i * D + j] = jx_f64_to_bf16(w2_formula(i, j));
    for (i = 0; i < B; i++) for (j = 0; j < D; j++) x0[i * D + j] = jx_f64_to_f16(x_formula(i, j));
    ts[0].name = "mlp.w1"; ts[0].type = JX_GGUF_F16; ts[0].n_dims = 2; ts[0].dims[0] = H; ts[0].dims[1] = D; ts[0].data = w1; ts[0].n_bytes = (uint64_t)D * H * 2;
    ts[1].name = "mlp.w2"; ts[1].type = JX_GGUF_BF16; ts[1].n_dims = 2; ts[1].dims[0] = D; ts[1].dims[1] = H; ts[1].data = w2; ts[1].n_bytes = (uint64_t)H * D * 2;
    ts[2].name = "mlp.x0"; ts[2].type = JX_GGUF_F16; ts[2].n_dims = 2; ts[2].dims[0] = D; ts[2].dims[1] = B; ts[2].data = x0; ts[2].n_bytes = (uint64_t)B * D * 2;
    if (jx_gguf_write_file(gguf_path, ts, 3) != 0) { fprintf(stderr, "schrijven van %s mislukt\n", gguf_path); free(blob); return 1; }
    make_blob(blob, w1, w2, x0);
    g = fopen(gguf_path, "rb");
    if (!g) { free(blob); return 1; }
    fseek(g, 0, SEEK_END); sz = ftell(g); rewind(g);
    gbuf = (uint8_t *)malloc((size_t)sz);
    if (!gbuf || fread(gbuf, 1, (size_t)sz, g) != (size_t)sz) { fclose(g); free(blob); free(gbuf); return 1; }
    fclose(g);
    if (jx_jnxc_write_file(jnxc_path, "// embedded_mlp: runtime-logica (deterministische test-MLP, zie embedded_mlp.jnx)\n", blob, blob_size(), gbuf, (uint64_t)sz, "profiel=cpu;hardware=abstractie;doelen=samsung,windows,mac\n") != 0) { free(blob); free(gbuf); return 1; }
    free(gbuf);
    f = fopen(hdr_path, "w");
    if (!f) { free(blob); return 1; }
    fprintf(f, "/* Automatisch gegenereerd door mlp_gguf gen: compacte f16/bf16-gewichten embedded in de binary. */\nstatic const unsigned char jx_embedded_weights[] = {\n");
    for (i = 0; (uint64_t)i < blob_size(); i++) fprintf(f, "%u,%s", blob[i], (i % 24 == 23) ? "\n" : "");
    fprintf(f, "\n};\n");
    fclose(f);
    free(blob);
    printf("gegenereerd: %s, %s, %s\n", gguf_path, jnxc_path, hdr_path);
    return 0;
}

static int from_gguf(const char *path, double *w1, double *w2, double *x) {
    jx_gguf g;
    const jx_gguf_tensor *a, *b, *c;
    int rc = jx_gguf_load_file(path, &g);
    if (rc != JX_GGUF_OK) { fprintf(stderr, "GGUF-fout: %s\n", jx_gguf_strerror(rc)); return 1; }
    a = jx_gguf_find(&g, "mlp.w1"); b = jx_gguf_find(&g, "mlp.w2"); c = jx_gguf_find(&g, "mlp.x0");
    if (!a || !b || !c || a->n_elems != (uint64_t)D * H || b->n_elems != (uint64_t)H * D || c->n_elems != (uint64_t)B * D) { fprintf(stderr, "GGUF: verwachte MLP-tensoren ontbreken\n"); jx_gguf_free(&g); return 1; }
    if (jx_gguf_to_f64(a, w1) || jx_gguf_to_f64(b, w2) || jx_gguf_to_f64(c, x)) { jx_gguf_free(&g); return 1; }
    jx_gguf_free(&g);
    return 0;
}

static uint8_t *read_all(const char *path, uint64_t *len) {
    FILE *f = fopen(path, "rb");
    long sz;
    uint8_t *buf;
    if (!f) return NULL;
    fseek(f, 0, SEEK_END); sz = ftell(f); rewind(f);
    if (sz < 0) { fclose(f); return NULL; }
    buf = (uint8_t *)malloc(sz > 0 ? (size_t)sz : 1);
    if (!buf || (sz > 0 && fread(buf, 1, (size_t)sz, f) != (size_t)sz)) { fclose(f); free(buf); return NULL; }
    fclose(f);
    *len = (uint64_t)sz;
    return buf;
}

static int from_container(const char *path, double *w1, double *w2, double *x) {
    uint64_t len = 0, wl = 0;
    uint8_t *buf = read_all(path, &len);
    const uint8_t *w = NULL;
    int rc;
    if (!buf) { fprintf(stderr, "kan %s niet lezen\n", path); return 1; }
    rc = jx_jnxc_find_section(buf, len, JX_SEC_WEIGHTS, &w, &wl);
    if (rc != JX_GGUF_OK) { fprintf(stderr, "JNX-container ongeldig: %s\n", jx_gguf_strerror(rc)); free(buf); return 1; }
    if (blob_decode(w, wl, w1, w2, x) != 0) { fprintf(stderr, "JNX-container: gewichtensectie ongeldig\n"); free(buf); return 1; }
    free(buf);
    return 0;
}

#ifdef JX_EMBEDDED
#include "embedded_weights.h"
#endif

int main(int argc, char **argv) {
    static double w1[D * H], w2[H * D], x[B * D];
    if (argc < 2) { fprintf(stderr, "gebruik: mlp_gguf gen|loose|container|embedded ...\n"); return 2; }
    if (strcmp(argv[1], "gen") == 0 && argc == 5) return gen(argv[2], argv[3], argv[4]);
    if (strcmp(argv[1], "loose") == 0 && argc == 3) { if (from_gguf(argv[2], w1, w2, x)) return 1; }
    else if (strcmp(argv[1], "container") == 0 && argc == 3) { if (from_container(argv[2], w1, w2, x)) return 1; }
#ifdef JX_EMBEDDED
    else if (strcmp(argv[1], "embedded") == 0 && argc == 2) { if (blob_decode(jx_embedded_weights, sizeof jx_embedded_weights, w1, w2, x) != 0) return 1; }
#endif
    else { fprintf(stderr, "onbekende modus\n"); return 2; }
    if (!getenv("JX_LOAD_ONLY")) run_mlp(x, w1, w2);
    if (getenv("JX_LOAD_ONLY")) {
        double a = 0.0; int i;
        for (i = 0; i < D * H; i++) a += w1[i];
        for (i = 0; i < H * D; i++) a += w2[i];
        for (i = 0; i < B * D; i++) a += x[i];
        printf("checksum [%.15g, %.15g, %.15g]\n", a, a, a);
        return 0;
    }
    print_checksum(x);
    return 0;
}
