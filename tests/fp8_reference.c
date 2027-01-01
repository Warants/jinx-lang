/* Exhaustieve referentietest voor OCP FP8 E4M3FN (alle 256 bytewaarden) + afronding van jx_f32_to_fp8.
   Compileren met: -std=c11 -Wall -Wextra -Werror -fsanitize=address,undefined */
#include "runtime.c"
#include <stdio.h>
#include <math.h>

static uint32_t bits_of(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
static float from_bits(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }

/* Referentie volgens OCP FP8: (-1)^s * 2^(e-7) * (1 + m/8) normaal, (-1)^s * 2^-6 * (m/8) subnormaal. */
static double ref_value(uint8_t b, int *is_nan) {
    int s = (b >> 7) & 1, e = (b >> 3) & 15, m = b & 7;
    double v;
    *is_nan = 0;
    if (e == 0) v = ldexp((double)m / 8.0, -6);
    else if (e == 15 && m == 7) { *is_nan = 1; return 0.0; }
    else v = ldexp(1.0 + (double)m / 8.0, e - 7);
    return s ? -v : v;
}

static int fails = 0;
#define CHECK(cond, ...) do { if (!(cond)) { fails++; printf("FOUT: " __VA_ARGS__); printf("\n"); } } while (0)

int main(void) {
    int b, nan_count = 0;
    for (b = 0; b < 256; b++) {
        int is_nan;
        double want = ref_value((uint8_t)b, &is_nan);
        float got = jx_fp8_to_f32((uint8_t)b);
        if (is_nan) {
            nan_count++;
            CHECK(isnan(got), "0x%02x moet NaN zijn", b);
            CHECK(!!signbit(got) == ((b >> 7) & 1), "0x%02x NaN-teken", b);
        } else {
            float wf = (float)want;
            CHECK(bits_of(got) == bits_of(wf), "0x%02x: kreeg %a (0x%08x), verwacht %a (0x%08x)", b, got, bits_of(got), wf, bits_of(wf));
        }
        /* round-trip: decoderen en opnieuw coderen geeft dezelfde byte (NaN blijft NaN met teken) */
        {
            uint8_t rt = jx_f32_to_fp8(got);
            if (is_nan) CHECK(rt == (uint8_t)b, "round-trip NaN 0x%02x -> 0x%02x", b, rt);
            else CHECK(rt == (uint8_t)b, "round-trip 0x%02x -> 0x%02x", b, rt);
        }
    }
    CHECK(nan_count == 2, "precies twee NaN-codes verwacht, kreeg %d", nan_count);
    CHECK(jx_fp8_to_f32(0x7e) == 448.0f && jx_fp8_to_f32(0xfe) == -448.0f, "0x7e/0xfe moeten +/-448 zijn");
    CHECK(bits_of(jx_fp8_to_f32(0x00)) == 0x00000000u && bits_of(jx_fp8_to_f32(0x80)) == 0x80000000u, "0x00/0x80 moeten +/-0.0 zijn");
    CHECK(jx_fp8_to_f32(0x01) == ldexp(1.0, -9) && jx_fp8_to_f32(0x08) == ldexp(1.0, -6), "kleinste subnormaal/normaal");

    /* ties-to-even normaal: midden tussen 1.0 (0x38, even) en 1.125 (0x39) = 1.0625 -> 0x38 */
    CHECK(jx_f32_to_fp8(1.0625f) == 0x38, "tie 1.0625 -> 0x%02x (verwacht 0x38)", jx_f32_to_fp8(1.0625f));
    /* midden tussen 1.125 (0x39, oneven) en 1.25 (0x3a) = 1.1875 -> 0x3a */
    CHECK(jx_f32_to_fp8(1.1875f) == 0x3a, "tie 1.1875 -> 0x%02x (verwacht 0x3a)", jx_f32_to_fp8(1.1875f));
    CHECK(jx_f32_to_fp8(nextafterf(1.0625f, 2.0f)) == 0x39, "net boven tie");
    CHECK(jx_f32_to_fp8(nextafterf(1.0625f, 0.0f)) == 0x38, "net onder tie");
    /* ties-to-even subnormaal: eenheid 2^-9; midden tussen 0x06 (even) en 0x07 = 6.5/512 -> 0x06 */
    CHECK(jx_f32_to_fp8((float)(6.5 / 512.0)) == 0x06, "subnormale tie 6.5/512 -> 0x%02x", jx_f32_to_fp8((float)(6.5 / 512.0)));
    /* midden tussen 0x07 en 0x08 = 7.5/512 -> 0x08 (even) */
    CHECK(jx_f32_to_fp8((float)(7.5 / 512.0)) == 0x08, "subnormale tie 7.5/512 (0x07 -> 0x08) -> 0x%02x", jx_f32_to_fp8((float)(7.5 / 512.0)));
    CHECK(jx_f32_to_fp8((float)(0.5 / 512.0)) == 0x00, "subnormale tie 0.5/512 -> 0x%02x", jx_f32_to_fp8((float)(0.5 / 512.0)));
    /* overflow / Inf satureren naar +/-448 */
    CHECK(jx_f32_to_fp8(448.0f) == 0x7e && jx_f32_to_fp8(464.0f) == 0x7e, "464 is tie naar even 448");
    CHECK(jx_f32_to_fp8(465.0f) == 0x7e && jx_f32_to_fp8(1e30f) == 0x7e, "overflow -> 448");
    CHECK(jx_f32_to_fp8(INFINITY) == 0x7e && jx_f32_to_fp8(-INFINITY) == 0xfe, "Inf -> +/-448");
    CHECK(jx_f32_to_fp8(-1e30f) == 0xfe, "-overflow -> -448");
    /* underflow met tekenbehoud */
    CHECK(jx_f32_to_fp8(-1e-30f) == 0x80, "negatieve underflow -> -0 (0x80), kreeg 0x%02x", jx_f32_to_fp8(-1e-30f));
    CHECK(jx_f32_to_fp8(1e-30f) == 0x00, "positieve underflow -> +0");
    CHECK(jx_f32_to_fp8(-0.0f) == 0x80 && jx_f32_to_fp8(0.0f) == 0x00, "-0.0/+0.0 behouden teken");
    /* NaN-behoud met teken */
    CHECK(jx_f32_to_fp8(NAN) == 0x7f, "NaN -> 0x7f, kreeg 0x%02x", jx_f32_to_fp8(NAN));
    CHECK(jx_f32_to_fp8(-NAN) == 0xff, "-NaN -> 0xff, kreeg 0x%02x", jx_f32_to_fp8(-NAN));
    CHECK(jx_f32_to_fp8(from_bits(0x7fa00000u)) == 0x7f, "NaN-payload");
    if (fails) { printf("FP8: %d fouten\n", fails); return 1; }
    printf("FP8: alle 256 waarden bit-identiek aan de OCP E4M3FN-referentie; round-trip, ties-to-even, saturatie, underflow en NaN correct\n");
    return 0;
}
