// mlp_bench.cpp — exact dezelfde berekening als mlp_bench.jnx (C++17, kale loops, f64).
// Matmul: i-j-k-volgorde met double-accumulator, zoals de Jinx C11-runtime.
#include <cmath>
#include <cstdio>
#include <vector>

static const int B = 128, D = 256, H = 128, ITERS = 10;

// C[M,N] = A[M,K] @ Bm[K,N]
static void matmul(const std::vector<double>& A, const std::vector<double>& Bm,
                   std::vector<double>& C, int M, int K, int N) {
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) {
            double acc = 0.0;
            for (int k = 0; k < K; k++) acc += A[i * K + k] * Bm[k * N + j];
            C[i * N + j] = acc;
        }
    }
}

int main() {
    std::vector<double> x(B * D), w1(D * H), w2(H * D);
    std::vector<double> h(B * H), y(B * D);
    for (int i = 0; i < B; i++)
        for (int j = 0; j < D; j++)
            x[i * D + j] = (double)((i * 7 + j * 3) % 17) / 16.0 - 0.5;
    for (int i = 0; i < D; i++)
        for (int j = 0; j < H; j++)
            w1[i * H + j] = (double)((i * 5 + j * 11) % 13) / 64.0 - 0.09375;
    for (int i = 0; i < H; i++)
        for (int j = 0; j < D; j++)
            w2[i * D + j] = (double)((i * 3 + j * 2) % 11) / 64.0 - 0.078125;
    for (int it = 0; it < ITERS; it++) {
        matmul(x, w1, h, B, D, H);
        for (int n = 0; n < B * H; n++) h[n] = h[n] / (1.0 + std::exp(-h[n]));
        matmul(h, w2, y, B, H, D);
        for (int n = 0; n < B * D; n++) x[n] = x[n] + y[n] * 0.125;
    }
    double s = 0.0, wsum = 0.0;
    for (int i = 0; i < B; i++)
        for (int j = 0; j < D; j++) {
            double v = x[i * D + j];
            s = s + v;
            wsum = wsum + v * (double)(i * D + j + 1);
        }
    std::printf("checksum [%.15g, %.15g, %.15g]\n", x[0], s, wsum);
    return 0;
}
