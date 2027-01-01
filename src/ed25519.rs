// Ed25519 (RFC 8032), pure Rust std, zero-dep.
// Veld F_p met p = 2^255 - 19 in 5 ledematen van 51 bits; Edwards-punten in extended coordinates.
// Verificatie is strikt: S moet canoniek zijn (S < L) en publieke sleutel/R mogen geen kleine orde hebben.
use crate::sha512::sha512;

type Fe = [u64; 5];
const MASK51: u64 = (1u64 << 51) - 1;

fn fe_from_bytes(b: &[u8; 32]) -> Fe {
    let load = |o: usize| -> u64 { let mut a = [0u8; 8]; a.copy_from_slice(&b[o..o + 8]); u64::from_le_bytes(a) };
    [
        load(0) & MASK51,
        (load(6) >> 3) & MASK51,
        (load(12) >> 6) & MASK51,
        (load(19) >> 1) & MASK51,
        (load(24) >> 12) & MASK51,
    ]
}

fn fe_carry(mut t: [u128; 5]) -> Fe {
    for _ in 0..2 {
        for i in 0..4 {
            let c = t[i] >> 51;
            t[i] &= MASK51 as u128;
            t[i + 1] += c;
        }
        let c = t[4] >> 51;
        t[4] &= MASK51 as u128;
        t[0] += c * 19;
    }
    [t[0] as u64, t[1] as u64, t[2] as u64, t[3] as u64, t[4] as u64]
}

fn fe_add(a: &Fe, b: &Fe) -> Fe {
    // som < 2^52 per lidmaat na eerdere reductie; draag 1 door
    let mut t = [0u128; 5];
    for i in 0..5 { t[i] = a[i] as u128 + b[i] as u128; }
    fe_carry(t)
}

fn fe_sub(a: &Fe, b: &Fe) -> Fe {
    // tel 2p op om negatieve waarden te vermijden
    const P2: [u64; 5] = [0xFFFFFFFFFFFDA, 0xFFFFFFFFFFFFE, 0xFFFFFFFFFFFFE, 0xFFFFFFFFFFFFE, 0xFFFFFFFFFFFFE];
    let mut t = [0u128; 5];
    for i in 0..5 { t[i] = a[i] as u128 + P2[i] as u128 - b[i] as u128; }
    fe_carry(t)
}

fn fe_mul(a: &Fe, b: &Fe) -> Fe {
    let a: [u128; 5] = [a[0] as u128, a[1] as u128, a[2] as u128, a[3] as u128, a[4] as u128];
    let b: [u128; 5] = [b[0] as u128, b[1] as u128, b[2] as u128, b[3] as u128, b[4] as u128];
    let b1 = b[1] * 19; let b2 = b[2] * 19; let b3 = b[3] * 19; let b4 = b[4] * 19;
    let t = [
        a[0] * b[0] + a[1] * b4 + a[2] * b3 + a[3] * b2 + a[4] * b1,
        a[0] * b[1] + a[1] * b[0] + a[2] * b4 + a[3] * b3 + a[4] * b2,
        a[0] * b[2] + a[1] * b[1] + a[2] * b[0] + a[3] * b4 + a[4] * b3,
        a[0] * b[3] + a[1] * b[2] + a[2] * b[1] + a[3] * b[0] + a[4] * b4,
        a[0] * b[4] + a[1] * b[3] + a[2] * b[2] + a[3] * b[1] + a[4] * b[0],
    ];
    fe_carry(t)
}

fn fe_sq(a: &Fe) -> Fe { fe_mul(a, a) }

fn fe_to_bytes(a: &Fe) -> [u8; 32] {
    let mut t = fe_carry([a[0] as u128, a[1] as u128, a[2] as u128, a[3] as u128, a[4] as u128]);
    // volledig reduceren modulo p: trek p af als t >= p
    for _ in 0..2 {
        let mut q = (t[0] + 19) >> 51;
        q = (t[1] + q) >> 51;
        q = (t[2] + q) >> 51;
        q = (t[3] + q) >> 51;
        q = (t[4] + q) >> 51;
        t[0] += 19 * q;
        for i in 0..4 { let c = t[i] >> 51; t[i] &= MASK51; t[i + 1] += c; }
        t[4] &= MASK51;
    }
    let mut out = [0u8; 32];
    let v: u128 = (t[0] as u128) | ((t[1] as u128) << 51) | ((t[2] as u128) << 102);
    out[0..16].copy_from_slice(&v.to_le_bytes());
    let v2: u128 = ((t[2] as u128) >> 26) | ((t[3] as u128) << 25) | ((t[4] as u128) << 76);
    out[16..32].copy_from_slice(&v2.to_le_bytes());
    out
}

fn fe_is_zero(a: &Fe) -> bool { fe_to_bytes(a) == [0u8; 32] }
fn fe_eq(a: &Fe, b: &Fe) -> bool { fe_to_bytes(a) == fe_to_bytes(b) }
fn fe_neg(a: &Fe) -> Fe { fe_sub(&[0; 5], a) }
fn fe_is_negative(a: &Fe) -> bool { fe_to_bytes(a)[0] & 1 == 1 }

fn fe_pow(a: &Fe, e: &[u8; 32]) -> Fe {
    // e little-endian
    let mut r: Fe = [1, 0, 0, 0, 0];
    for i in (0..256).rev() {
        r = fe_sq(&r);
        if (e[i / 8] >> (i % 8)) & 1 == 1 { r = fe_mul(&r, a); }
    }
    r
}

fn fe_invert(a: &Fe) -> Fe {
    // a^(p-2)
    let mut e = [0xffu8; 32];
    e[0] = 0xeb; e[31] = 0x7f;
    fe_pow(a, &e)
}

const D: Fe = {
    // d = -121665/121666 mod p (constante uit RFC 8032), ledematen
    [0x34dca135978a3, 0x1a8283b156ebd, 0x5e7a26001c029, 0x739c663a03cbb, 0x52036cee2b6ff]
};
fn d2() -> Fe { fe_add(&D, &D) }
const SQRT_M1: Fe = [0x61b274a0ea0b0, 0x0d5a5fc8f189d, 0x7ef5e9cbd0c60, 0x78595a6804c9e, 0x2b8324804fc1d];

#[derive(Clone, Copy)]
struct Pt { x: Fe, y: Fe, z: Fe, t: Fe }

fn pt_identity() -> Pt { Pt { x: [0; 5], y: [1, 0, 0, 0, 0], z: [1, 0, 0, 0, 0], t: [0; 5] } }

fn pt_add(p: &Pt, q: &Pt) -> Pt {
    let a = fe_mul(&fe_sub(&p.y, &p.x), &fe_sub(&q.y, &q.x));
    let b = fe_mul(&fe_add(&p.y, &p.x), &fe_add(&q.y, &q.x));
    let c = fe_mul(&fe_mul(&p.t, &q.t), &d2());
    let d = fe_mul(&fe_mul(&p.z, &q.z), &[2, 0, 0, 0, 0]);
    let e = fe_sub(&b, &a);
    let f = fe_sub(&d, &c);
    let g = fe_add(&d, &c);
    let h = fe_add(&b, &a);
    Pt { x: fe_mul(&e, &f), y: fe_mul(&g, &h), t: fe_mul(&e, &h), z: fe_mul(&f, &g) }
}

fn pt_double(p: &Pt) -> Pt {
    let a = fe_sq(&p.x);
    let b = fe_sq(&p.y);
    let c = fe_mul(&[2, 0, 0, 0, 0], &fe_sq(&p.z));
    let d = fe_neg(&a); // a = -1
    let e = fe_sub(&fe_sub(&fe_sq(&fe_add(&p.x, &p.y)), &a), &b);
    let g = fe_add(&d, &b);
    let f = fe_sub(&g, &c);
    let h = fe_sub(&d, &b);
    Pt { x: fe_mul(&e, &f), y: fe_mul(&g, &h), t: fe_mul(&e, &h), z: fe_mul(&f, &g) }
}

fn pt_mul(p: &Pt, s: &[u8; 32]) -> Pt {
    let mut r = pt_identity();
    for i in (0..256).rev() {
        r = pt_double(&r);
        if (s[i / 8] >> (i % 8)) & 1 == 1 { r = pt_add(&r, p); }
    }
    r
}

fn pt_eq(p: &Pt, q: &Pt) -> bool {
    fe_eq(&fe_mul(&p.x, &q.z), &fe_mul(&q.x, &p.z)) && fe_eq(&fe_mul(&p.y, &q.z), &fe_mul(&q.y, &p.z))
}

fn pt_is_small_order(p: &Pt) -> bool {
    let mut r = *p;
    for _ in 0..3 { r = pt_double(&r); }
    pt_eq(&r, &pt_identity())
}

fn base() -> Pt {
    // By = 4/5, Bx positief
    let by = fe_mul(&[4, 0, 0, 0, 0], &fe_invert(&[5, 0, 0, 0, 0]));
    let bx = match recover_x(&by, 0) { Some(x) => x, None => [0; 5] };
    Pt { x: bx, y: by, t: fe_mul(&bx, &by), z: [1, 0, 0, 0, 0] }
}

/// Herstelt x uit y en het tekenbit. None als y geen punt op de curve codeert.
fn recover_x(y: &Fe, sign: u8) -> Option<Fe> {
    let y2 = fe_sq(y);
    let u = fe_sub(&y2, &[1, 0, 0, 0, 0]);
    let v = fe_add(&fe_mul(&D, &y2), &[1, 0, 0, 0, 0]);
    // x = u v^3 (u v^7)^((p-5)/8)
    let v3 = fe_mul(&fe_sq(&v), &v);
    let v7 = fe_mul(&fe_sq(&v3), &v);
    let uv7 = fe_mul(&u, &v7);
    let mut e = [0xffu8; 32];
    e[0] = 0xfd; e[31] = 0x0f; // (p-5)/8 = 2^252 - 3
    let mut x = fe_mul(&fe_mul(&u, &v3), &fe_pow(&uv7, &e));
    let vx2 = fe_mul(&v, &fe_sq(&x));
    if !fe_eq(&vx2, &u) {
        if fe_eq(&vx2, &fe_neg(&u)) { x = fe_mul(&x, &SQRT_M1); } else { return None; }
    }
    if fe_is_zero(&x) && sign == 1 { return None; }
    if (fe_is_negative(&x) as u8) != sign { x = fe_neg(&x); }
    Some(x)
}

fn pt_decode(b: &[u8; 32]) -> Option<Pt> {
    let mut yb = *b;
    let sign = yb[31] >> 7;
    yb[31] &= 0x7f;
    // canonieke codering: y < p
    let y = fe_from_bytes(&yb);
    if fe_to_bytes(&y) != yb { return None; }
    let x = recover_x(&y, sign)?;
    Some(Pt { x, y, t: fe_mul(&x, &y), z: [1, 0, 0, 0, 0] })
}

fn pt_encode(p: &Pt) -> [u8; 32] {
    let zi = fe_invert(&p.z);
    let x = fe_mul(&p.x, &zi);
    let y = fe_mul(&p.y, &zi);
    let mut out = fe_to_bytes(&y);
    out[31] |= (fe_is_negative(&x) as u8) << 7;
    out
}

// ---------------- scalairen modulo L ----------------
// L = 2^252 + 27742317777372353535851937790883648493
const L: [u64; 4] = [0x5812631a5cf5d3ed, 0x14def9dea2f79cd6, 0x0000000000000000, 0x1000000000000000];

fn sc_from_bytes64(b: &[u8; 64]) -> [u64; 8] {
    let mut r = [0u64; 8];
    for i in 0..8 { let mut a = [0u8; 8]; a.copy_from_slice(&b[8 * i..8 * i + 8]); r[i] = u64::from_le_bytes(a); }
    r
}

fn ge_l(s: &[u64; 4]) -> bool {
    for i in (0..4).rev() { if s[i] != L[i] { return s[i] > L[i]; } }
    true
}

fn sub_l(s: &mut [u64; 4]) {
    let mut borrow = 0i128;
    for i in 0..4 {
        let d = s[i] as i128 - L[i] as i128 - borrow;
        if d < 0 { s[i] = (d + (1i128 << 64)) as u64; borrow = 1; } else { s[i] = d as u64; borrow = 0; }
    }
}

/// Reduceert een 512-bits getal modulo L (bitsgewijs, eenvoudig en constant qua structuur).
fn sc_reduce(n: &[u64; 8]) -> [u8; 32] {
    let mut r = [0u64; 5]; // r < 2L, dus 5 ledematen ruim voldoende
    for bit in (0..512).rev() {
        // r <<= 1
        let mut carry = 0u64;
        for x in r.iter_mut() { let nc = *x >> 63; *x = (*x << 1) | carry; carry = nc; }
        r[0] |= (n[bit / 64] >> (bit % 64)) & 1;
        // while r >= L: r -= L
        loop {
            let mut ge = r[4] > 0;
            if !ge {
                let s = [r[0], r[1], r[2], r[3]];
                ge = ge_l(&s);
            }
            if !ge { break; }
            let mut borrow = 0i128;
            for i in 0..4 {
                let d = r[i] as i128 - L[i] as i128 - borrow;
                if d < 0 { r[i] = (d + (1i128 << 64)) as u64; borrow = 1; } else { r[i] = d as u64; borrow = 0; }
            }
            r[4] = (r[4] as i128 - borrow) as u64;
        }
    }
    let mut out = [0u8; 32];
    for i in 0..4 { out[8 * i..8 * i + 8].copy_from_slice(&r[i].to_le_bytes()); }
    out
}

fn sc_muladd(a: &[u8; 32], b: &[u8; 32], c: &[u8; 32]) -> [u8; 32] {
    // (a*b + c) mod L
    let mut aw = [0u64; 4]; let mut bw = [0u64; 4];
    for i in 0..4 { let mut x = [0u8; 8]; x.copy_from_slice(&a[8 * i..8 * i + 8]); aw[i] = u64::from_le_bytes(x); x.copy_from_slice(&b[8 * i..8 * i + 8]); bw[i] = u64::from_le_bytes(x); }
    let mut prod = [0u128; 8];
    for i in 0..4 { let mut carry = 0u128; for j in 0..4 { let t = prod[i + j] + aw[i] as u128 * bw[j] as u128 + carry; prod[i + j] = t & 0xffff_ffff_ffff_ffff; carry = t >> 64; } prod[i + 4] += carry; }
    let mut carry = 0u128;
    for i in 0..4 { let mut x = [0u8; 8]; x.copy_from_slice(&c[8 * i..8 * i + 8]); let t = prod[i] + u64::from_le_bytes(x) as u128 + carry; prod[i] = t & 0xffff_ffff_ffff_ffff; carry = t >> 64; }
    let mut k = 4;
    while carry > 0 && k < 8 { let t = prod[k] + carry; prod[k] = t & 0xffff_ffff_ffff_ffff; carry = t >> 64; k += 1; }
    let mut n = [0u64; 8];
    for i in 0..8 { n[i] = prod[i] as u64; }
    sc_reduce(&n)
}

fn clamp(h: &mut [u8; 32]) { h[0] &= 248; h[31] &= 127; h[31] |= 64; }

pub fn public_key(seed: &[u8; 32]) -> [u8; 32] {
    let h = sha512(&[seed]);
    let mut a = [0u8; 32]; a.copy_from_slice(&h[..32]); clamp(&mut a);
    pt_encode(&pt_mul(&base(), &a))
}

pub fn sign(seed: &[u8; 32], msg: &[u8]) -> [u8; 64] {
    let h = sha512(&[seed]);
    let mut a = [0u8; 32]; a.copy_from_slice(&h[..32]); clamp(&mut a);
    let pk = pt_encode(&pt_mul(&base(), &a));
    let r = sha512(&[&h[32..], msg]);
    let r = sc_reduce(&sc_from_bytes64(&r));
    let rr = pt_encode(&pt_mul(&base(), &r));
    let k = sc_reduce(&sc_from_bytes64(&sha512(&[&rr, &pk, msg])));
    let s = sc_muladd(&k, &a, &r);
    let mut sig = [0u8; 64];
    sig[..32].copy_from_slice(&rr);
    sig[32..].copy_from_slice(&s);
    sig
}

/// Strikte verificatie: [S]B == R + [k]A, met S < L en A, R niet van kleine orde.
pub fn verify(pk: &[u8; 32], msg: &[u8], sig: &[u8; 64]) -> bool {
    let mut sb = [0u8; 32]; sb.copy_from_slice(&sig[32..]);
    let mut sw = [0u64; 4];
    for i in 0..4 { let mut x = [0u8; 8]; x.copy_from_slice(&sb[8 * i..8 * i + 8]); sw[i] = u64::from_le_bytes(x); }
    if ge_l(&sw) { return false; } // niet-canonieke S
    let a = match pt_decode(pk) { Some(p) => p, None => return false };
    let mut rb = [0u8; 32]; rb.copy_from_slice(&sig[..32]);
    let r = match pt_decode(&rb) { Some(p) => p, None => return false };
    if pt_is_small_order(&a) || pt_is_small_order(&r) { return false; }
    let k = sc_reduce(&sc_from_bytes64(&sha512(&[&rb, pk, msg])));
    let lhs = pt_mul(&base(), &sb);
    let rhs = pt_add(&r, &pt_mul(&a, &k));
    let _ = &mut sb;
    pt_eq(&lhs, &rhs)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn h(s: &str) -> Vec<u8> { crate::sha256::unhex(s).unwrap_or_default() }
    fn arr32(v: &[u8]) -> [u8; 32] { let mut a = [0u8; 32]; a.copy_from_slice(v); a }
    fn arr64(v: &[u8]) -> [u8; 64] { let mut a = [0u8; 64]; a.copy_from_slice(v); a }

    const V: [(&str, &str, &str, &str); 3] = [
        ("9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60", "d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a", "",
         "e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e065224901555fb8821590a33bacc61e39701cf9b46bd25bf5f0595bbe24655141438e7a100b"),
        ("4ccd089b28ff96da9db6c346ec114e0f5b8a319f35aba624da8cf6ed4fb8a6fb", "3d4017c3e843895a92b70aa74d1b7ebc9c982ccf2ec4968cc0cd55f12af4660c", "72",
         "92a009a9f0d4cab8720e820b5f642540a2b27b5416503f8fb3762223ebdb69da085ac1e43e15996e458f3613d0f11d8c387b2eaeb4302aeeb00d291612bb0c00"),
        ("c5aa8df43f9f837bedb7442f31dcb7b166d38535076f094b85ce3a2e0b4458f7", "fc51cd8e6218a1a38da47ed00230f0580816ed13ba3303ac5deb911548908025", "af82",
         "6291d657deec24024827e69c3abe01a30ce548a284743a445e3680d7db5ac3ac18ff9b538d16f290ae67f760984dc6594a7c15e9716ed28dc027beceea1ec40a"),
    ];

    #[test]
    fn rfc8032_vectors_1_2_3() {
        for (i, (sk, pk, msg, sig)) in V.iter().enumerate() {
            let seed = arr32(&h(sk));
            let m = h(msg);
            assert_eq!(public_key(&seed).to_vec(), h(pk), "publieke sleutel vector {}", i + 1);
            assert_eq!(sign(&seed, &m).to_vec(), h(sig), "handtekening vector {}", i + 1);
            assert!(verify(&arr32(&h(pk)), &m, &arr64(&h(sig))), "verificatie vector {}", i + 1);
        }
    }

    #[test]
    fn rejects_tampered_and_noncanonical() {
        let (_, pk, msg, sig) = V[1];
        let p = arr32(&h(pk));
        let m = h(msg);
        let mut s = arr64(&h(sig));
        s[10] ^= 1;
        assert!(!verify(&p, &m, &s), "gemanipuleerde handtekening moet worden geweigerd");
        let s0 = arr64(&h(sig));
        assert!(!verify(&p, b"x", &s0), "ander bericht moet worden geweigerd");
        // S + L (niet-canoniek) moet worden geweigerd
        let mut sw = [0u64; 4];
        for i in 0..4 { let mut x = [0u8; 8]; x.copy_from_slice(&s0[32 + 8 * i..40 + 8 * i]); sw[i] = u64::from_le_bytes(x); }
        let mut carry = 0u128;
        for i in 0..4 { let t = sw[i] as u128 + L[i] as u128 + carry; sw[i] = t as u64; carry = t >> 64; }
        let mut nc = s0;
        for i in 0..4 { nc[32 + 8 * i..40 + 8 * i].copy_from_slice(&sw[i].to_le_bytes()); }
        assert!(!verify(&p, &m, &nc), "niet-canonieke S >= L moet worden geweigerd");
        // S precies L
        let mut sl = s0;
        for i in 0..4 { sl[32 + 8 * i..40 + 8 * i].copy_from_slice(&L[i].to_le_bytes()); }
        assert!(!verify(&p, &m, &sl));
        let _ = sub_l;
    }

    #[test]
    fn rejects_small_order() {
        // identiteitspunt (kleine orde) als publieke sleutel: 01 00..00
        let mut id = [0u8; 32]; id[0] = 1;
        let sig = arr64(&h(V[0].3));
        assert!(!verify(&id, b"", &sig));
    }
}
