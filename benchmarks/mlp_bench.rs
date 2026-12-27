// mlp_bench.rs — exact dezelfde berekening als mlp_bench.jnx (Rust, kale loops, f64).
// Matmul: i-j-k-volgorde met f64-accumulator, zoals de Jinx C11-runtime.
const B: usize = 128;
const D: usize = 256;
const H: usize = 128;
const ITERS: usize = 10;

// c[m,n] = a[m,k] @ b[k,n]
fn matmul(a: &[f64], b: &[f64], c: &mut [f64], m: usize, k: usize, n: usize) {
    for i in 0..m {
        for j in 0..n {
            let mut acc = 0.0f64;
            for kk in 0..k {
                acc += a[i * k + kk] * b[kk * n + j];
            }
            c[i * n + j] = acc;
        }
    }
}

fn main() {
    let mut x = vec![0.0f64; B * D];
    let mut w1 = vec![0.0f64; D * H];
    let mut w2 = vec![0.0f64; H * D];
    let mut h = vec![0.0f64; B * H];
    let mut y = vec![0.0f64; B * D];
    for i in 0..B {
        for j in 0..D {
            x[i * D + j] = ((i * 7 + j * 3) % 17) as f64 / 16.0 - 0.5;
        }
    }
    for i in 0..D {
        for j in 0..H {
            w1[i * H + j] = ((i * 5 + j * 11) % 13) as f64 / 64.0 - 0.09375;
        }
    }
    for i in 0..H {
        for j in 0..D {
            w2[i * D + j] = ((i * 3 + j * 2) % 11) as f64 / 64.0 - 0.078125;
        }
    }
    for _ in 0..ITERS {
        matmul(&x, &w1, &mut h, B, D, H);
        for n in 0..B * H {
            h[n] = h[n] / (1.0 + (-h[n]).exp());
        }
        matmul(&h, &w2, &mut y, B, H, D);
        for n in 0..B * D {
            x[n] = x[n] + y[n] * 0.125;
        }
    }
    let mut s = 0.0f64;
    let mut wsum = 0.0f64;
    for i in 0..B {
        for j in 0..D {
            let v = x[i * D + j];
            s = s + v;
            wsum = wsum + v * (i * D + j + 1) as f64;
        }
    }
    println!("checksum [{:.14e}, {:.14e}, {:.14e}]", x[0], s, wsum);
}
