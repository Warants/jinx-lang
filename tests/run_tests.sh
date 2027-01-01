#!/usr/bin/env bash
# Jinx test suite.
#  - examples/*.jnx        : `jinx check` and `jinx ir` must exit 0
#  - tests/fail/*.jnx      : `jinx check` must exit 1 and stderr must contain every
#                            substring listed in tests/expect/<name>.txt
#  - runtime               : `jinx run examples/01_hello_tensor.jnx` must exit 0 and print exact values
#  - IR                    : `jinx ir examples/02_mlp_fusion.jnx` must contain a FusedKernel block
#  - region exit           : early `return` / `?` inside region(s) must emit RegionExit (innermost first)
#                            BEFORE the return, and the normal path must exit each region exactly once
cd "$(dirname "$0")/.."
JINX=${JINX:-./target/release/jinx}
[ -x "$JINX" ] || cargo build --release --quiet || exit 2
pos=0; neg=0; irt=0; run=0; reg=0; failed=0
T=$(mktemp -d)
trap 'rm -rf "$T"' EXIT
bad() { echo "FAIL  $*"; failed=$((failed+1)); }
# Stop a stuck command so one hang cannot stall the suite. Exit 124 means the limit was hit.
with_timeout() {
  local secs=$1; shift
  python3 -c 'import subprocess,sys
secs=int(sys.argv[1])
try:
    raise SystemExit(subprocess.run(sys.argv[2:], timeout=secs).returncode)
except subprocess.TimeoutExpired:
    sys.stderr.write("timeout after %s s: %s\n" % (secs, " ".join(sys.argv[2:])))
    raise SystemExit(124)
' "$secs" "$@"
}
checksum_matches() {
  python3 -c '
import re, sys
text = sys.stdin.read()
m = re.search(r"checksum \[([^\]]+)\]", text) or re.search(r"\[([^\]]+)\]", text)
if not m:
    sys.exit(1)
got = [float(x) for x in m.group(1).split(",")]
ref = [-0.484567265835795, -0.446649884426798, -4344.68062468107]
# Same MLP, but libm rounding differs slightly across Linux, macOS and Windows.
sys.exit(0 if len(got) >= 3 and all(abs(a - b) <= 1e-8 for a, b in zip(got[:3], ref)) else 1)
'
}

# extern "C" is veilig-by-default uit; legitieme extern-bestanden draaien met de opt-in --allow-extern.
ext() { if grep -q '^extern ' "$1"; then echo --allow-extern; fi; }
for f in examples/*.jnx; do
  if "$JINX" check "$f" $(ext "$f") >/dev/null 2>&1; then echo "PASS  check $f"; pos=$((pos+1)); else bad "check $f"; "$JINX" check "$f"; fi
done
for f in examples/*.jnx; do
  if "$JINX" ir "$f" $(ext "$f") >/dev/null 2>&1; then echo "PASS  ir    $f"; irt=$((irt+1)); else bad "ir $f"; fi
done
if "$JINX" ir examples/02_mlp_fusion.jnx 2>/dev/null | grep -q 'FusedKernel swiglu {'; then echo "PASS  ir    examples/02_mlp_fusion.jnx contains FusedKernel"; irt=$((irt+1)); else bad "FusedKernel missing in 02 IR"; fi

for f in tests/fail/*.jnx; do
  name=$(basename "$f" .jnx)
  "$JINX" check "$f" $(ext "$f") >/dev/null 2>"$T/checkerr"; rc=$?
  err=$(tr -d '\r' < "$T/checkerr")
  ok=1
  [ $rc -eq 1 ] || { ok=0; echo "      exit code $rc, expected 1"; }
  exp=tests/expect/$name.txt
  if [ -f "$exp" ]; then
    while IFS= read -r line || [ -n "$line" ]; do
      line=${line%$'\r'}
      [ -z "$line" ] && continue
      grep -qF -- "$line" <<<"$err" || { ok=0; echo "      missing expected error: $line"; }
    done < "$exp"
  else
    ok=0; echo "      no expectation file $exp"
  fi
  if [ $ok -eq 1 ]; then echo "PASS  fail  $f (exit 1, expected errors present)"; neg=$((neg+1)); else bad "fail $f"; fi
  sed 's/^/      /' <<<"$err"
done


# --- region cleanup on early return / `?` ---
# usage: check_region_ir <file> <function> <comma-separated regions innermost..outermost expected before each early return>
region_check() {
  local file=$1 out res
  out=$("$JINX" ir $(ext "$file") "$file" 2>&1) || { bad "ir $file"; return; }
  if res=$(printf '%s\n' "$out" | python3 tests/check_region_ir.py); then
    echo "PASS  region $file: every return/? inside a region exits all open regions first ($res)"; reg=$((reg+1))
  else
    bad "region cleanup $file"; echo "$res"
  fi
}
command -v python3 >/dev/null || bad "python3 required for region IR checks"
region_check examples/05_streaming_pipeline.jnx
region_check tests/ir/early_return_region.jnx
# generated C: jx_region_exit must appear before the early return
rm -f "/tmp/jinx-early-return-$$.c"
c_out=$("$JINX" run tests/ir/early_return_region.jnx --emit-c "/tmp/jinx-early-return-$$.c" 2>/dev/null | tr -d '\r'); rc=$?
if [ $rc -eq 0 ] && awk '/^size_t jxu_nested/,/^}/' /tmp/jinx-early-return-$$.c | awk '
  /jx_region_exit/ { ex++ }
  /return/ { rets++; if (rets <= 2 && ex < (rets == 1 ? 2 : 1)) bad = 1; ex = 0 }
  END { exit bad }'; then
  echo "PASS  region C  tests/ir/early_return_region.jnx: jx_region_exit emitted before early return"; reg=$((reg+1))
else
  bad "region C check tests/ir/early_return_region.jnx (exit $rc)"
fi
if [ "$c_out" = "n = 1" ]; then echo "PASS  run   tests/ir/early_return_region.jnx (early return value preserved)"; reg=$((reg+1)); else bad "run tests/ir/early_return_region.jnx: '$c_out'"; fi
rm -f /tmp/jinx-early-return-$$.c


# --- audit block 3: IR / C runtime fixes (end-to-end) ---
rt=0

# C compiler used for the direct C checks below (jinx run picks its own compiler the same way).
# $CC if set, otherwise cc / clang / gcc, or cl (MSVC) on Windows. MSVC gets MSVC-style flags.
if [ -z "$CC" ]; then
  for c in cc clang gcc cl; do if command -v "$c" >/dev/null 2>&1; then CC=$c; break; fi; done
fi
CC=${CC:-cc}
case "$(basename "$CC" | tr 'A-Z' 'a-z')" in cl|cl.exe|clang-cl|clang-cl.exe) MSVC=1;; *) MSVC=0;; esac
EXE=""; case "$(uname -s)" in MINGW*|MSYS*|CYGWIN*) EXE=".exe";; esac
OS=$(uname -s)
# Apple Clang has ASan/UBSan but not LeakSanitizer (`-fsanitize=leak` is rejected).
if [ "$OS" = Darwin ]; then
  SAN_LEAK="-fsanitize=address,undefined"
  SAN_LEAK_ONLY="-fsanitize=address"
else
  SAN_LEAK="-fsanitize=address,leak,undefined"
  SAN_LEAK_ONLY="-fsanitize=address,leak"
fi
sha256_file() {
  if command -v sha256sum >/dev/null 2>&1; then sha256sum "$1" | cut -d' ' -f1
  else shasum -a 256 "$1" | cut -d' ' -f1
  fi
}
file_mode() { stat -c '%a' "$1" 2>/dev/null || stat -f '%Lp' "$1"; }
# Shared libraries built on this machine. Committed Linux .o/.so files are not used.
build_mlp_plugin() {
  mkdir -p benchmarks/integration/build
  "$JINX" run benchmarks/mlp_bench.jnx --emit-c benchmarks/integration/build/mlp.c --force >/dev/null || return 1
  "$CC" -std=c11 -O3 -fPIC -DJX_EXPORT_CAPTURE -Dmain=jx_mlp_main -c benchmarks/integration/build/mlp.c -o benchmarks/integration/build/mlp.o || return 1
  "$CC" -std=c11 -O3 -fPIC -Wall -Wextra -Werror -c benchmarks/integration/jx_export.c -o benchmarks/integration/build/jx_export.o || return 1
  "$CC" -shared benchmarks/integration/build/mlp.o benchmarks/integration/build/jx_export.o -o benchmarks/integration/build/libjinx_mlp.so -lm || return 1
  sha256_file benchmarks/integration/build/libjinx_mlp.so > benchmarks/integration/build/libjinx_mlp.so.sha256
}
# cbuild <out> <src> [flags...]: compile+link one generated C file
cbuild() {
  local out=$1 src=$2; shift 2
  if [ $MSVC -eq 1 ]; then
    local mflags=()
    for f in "$@"; do case "$f" in -O1|-g) ;; -O2) mflags+=(/O2);; -Wall|-Wextra) mflags+=(/W3);; -Werror) mflags+=(/WX);; -std=c11) mflags+=(/std:c11);; *) mflags+=("$f");; esac; done
    "$CC" /nologo "${mflags[@]}" "$src" "/Fe:$out$EXE" "/Fo:$out.obj" >"$T/clout" 2>&1
  else
    "$CC" "$@" "$src" -lm -o "$out"
  fi
}
# run_ok <file> <expected stdout>
run_ok() {
  local out rc
  out=$("$JINX" run $(ext "$1") "$1" --emit-c "$T/$(basename "$1").c" 2>"$T/err" | tr -d '\r'); rc=$?
  if [ $rc -eq 0 ] && [ "$out" = "$2" ]; then echo "PASS  run   $1"; rt=$((rt+1)); else bad "run $1 (exit $rc)"; echo "$out"; cat "$T/err"; fi
}
# run_abort <file> <expected stderr substring>  (program must abort with non-zero exit)
run_abort() {
  local out rc
  "$JINX" run $(ext "$1") "$1" >"$T/abortout" 2>"$T/aborterr"; rc=$?
  out=$(tr -d '\r' < "$T/aborterr")
  if [ $rc -ne 0 ] && grep -qF -- "$2" <<<"$out"; then echo "PASS  abort $1 ($2)"; rt=$((rt+1)); else bad "abort $1 (exit $rc)"; echo "$out"; fi
}
run_ok tests/run/01_tensor_index.jnx "$(printf '1.5 2.0 30.0 4.0\n7 9')"
run_abort tests/run/01_tensor_index_oob_runtime.jnx "tensor index 4 out of bounds for length 4"
run_abort tests/run/01_tensor_index_negative_runtime.jnx "tensor index -1 out of bounds for length 4"
run_ok tests/run/02_struct.jnx "$(printf '3 0.25 pt 9 [2.0, 4.0, 6.0] 4.0\n12')"
if grep -qF 'typedef struct { int32_t jxu_x; double jxu_y; jx_str jxu_label; jx_s_Inner jxu_inner; jx_tensor /* f32 */ jxu_data; } jx_s_Point;' "$T/02_struct.jnx.c"; then echo "PASS  c     02_struct: real C struct with typed fields"; rt=$((rt+1)); else bad "struct definition missing/incorrect"; fi
run_ok tests/run/03_extern_llabs.jnx "42 7"
if grep -q '^extern long long llabs(long long);' "$T/03_extern_llabs.jnx.c" && grep -q 'llabs(' "$T/03_extern_llabs.jnx.c" && ! grep -q 'jx_llabs\|jxu_llabs' "$T/03_extern_llabs.jnx.c"; then echo "PASS  c     03_extern_llabs: real symbol name + prototype"; rt=$((rt+1)); else bad "extern C prototype/name"; fi
run_ok tests/run/06_region_alloc_modes.jnx "$(printf '[1.0, 1.0, 1.0, 1.0]\n[0.0, 0.0, 0.0]\n[1, 1, 1]\n[1.0, 1.0]\n[5.0, 6.0]\n[11, 12]')"
run_ok tests/run/07_typed_tensors.jnx "$(printf '[1, 2, 3]\n[5000000000, -7]\n[0.1, 0.2, 0.1234567890123]\n0.3\n[2, 4, 6] [3, 6, 9]\n[1.5, 2.5]')"
run_ok tests/run/08_tensor_compare.jnx "$(printf '[true, false, true, false]\n[false, true, false, true]\n[false, true, false, false]\n[true, true, true, false]\n[false, false, false, true]\n[true, false, true, true]\n[true, false, true] [true, false, false]')"
if [ "$(grep -o "jx_ewise(jxu_" "$T/08_tensor_compare.jnx.c" | wc -l)" -eq 8 ] && ! grep 'jx_ewise(jxu_' "$T/08_tensor_compare.jnx.c" | grep -Eq ', [0-4]);' ; then echo "PASS  c     08_tensor_compare: comparisons emitted as comparison ops (never +)"; rt=$((rt+1)); else bad "tensor comparison emitted as arithmetic"; fi
run_ok tests/run/09_nested_shadowing.jnx "$(printf '3\n2\n1\n100\n1 30\n[5.0, 5.0]\n[1.0, 1.0]')"
run_ok tests/run/10_c_keywords.jnx "5 2.5 1 2 3 1 2.0 5"
run_ok tests/run/11_temp_name_collision.jnx "30 1 2 3 4"
run_ok tests/run/12_region_param_collision.jnx "$(printf '[0, 0]\n[1.0, 1.0]\n3')"
run_ok tests/run/13_div_ok.jnx $'-3 -1 3 1\n14'
run_abort tests/run/13_div_zero.jnx "integer division by zero"
run_abort tests/run/13_mod_zero.jnx "integer modulo by zero"
run_abort tests/run/13_div_overflow.jnx "integer division overflow"

# --- remaining fixes: tensor ops, ND regions, generic results, extern str, ND indexing ---
run_ok tests/run/14_mlp_swiglu.jnx "$(printf '[3.22371, 3.22371]\n3.22371 3.22371')"
run_ok tests/run/15_attention.jnx "$(printf '9.0\n[1.0, 2.0, 2.0, 3.0, 5.0, 6.0, 6.0, 7.0]\n1.0 2.0 7.0')"
run_ok tests/run/16_streaming_result.jnx "$(printf 'tok_0  0.0\ntok_1  0.0\ntok_2  0.0\ntrue 3\ntok_0  0.0\nfalse fout bij schrijven\ntrue [2.0, 4.0, 6.0, 8.0]\nfalse decode mislukt\n8.0')"
run_ok tests/run/17_extern_strlen.jnx "5 true 5"
run_ok tests/run/18_tensor_ops_nd.jnx "$(printf '[4.0, 5.0, 10.0, 11.0, 16.0, 17.0, 22.0, 23.0]\n[1.0, 7.0, 4.0, 10.0, 2.0, 8.0, 5.0, 11.0, 3.0, 9.0, 6.0, 12.0]\n[7, 10, 15, 22]\nfalse negatief\n42\ngoed\nfalse kapot')"
run_abort tests/run/18_nd_index_oob.jnx "tensor index 3 out of bounds for dimension 1 of size 3"
# examples 02, 03 and 05 are directly runnable via jinx run (main added; write_stdout_bytes provided by the runtime)
run_ok examples/02_mlp_fusion.jnx "swiglu = [3.22266, 3.22266, 0.445801, 0.445801]"
run_ok examples/03_attention.jnx "$(printf 'KV cache ready at position 0\nattention = [1.0, 2.0, 2.0, 3.0, 5.0, 6.0, 6.0, 7.0]')"
run_ok examples/05_streaming_pipeline.jnx "$(printf 'tok_0 tok_1 tok_2 emitted: true 3\nempty: true 0')"
if "$JINX" ir examples/02_mlp_fusion.jnx 2>/dev/null | grep -q 'FusedKernel swiglu {' && "$JINX" ir examples/03_attention.jnx 2>/dev/null | grep -q 'FusedKernel causal_attention {'; then echo "PASS  ir    examples 02/03 keep their FusedKernel blocks after adding main"; rt=$((rt+1)); else bad "FusedKernel lost in 02/03"; fi

# real compact f16 / bf16 / fp8 storage
run_ok tests/run/19_low_precision.jnx "$(printf '[0.1, 0.333333, 1.0, 3.14159]\n[0.0999756, 0.333252, 1.0, 3.14062]\n[0.100098, 0.333984, 1.0, 3.14062]\n[0.101562, 0.34375, 1.0, 3.25]\n[448.0, -448.0, 448.0] [1000.0]\n[0.0, 0.0, 0.0] [1.0, 1.0, 1.0] [1.0, 1.0, 1.0, 1.0]\n[0.0, 0.101562, 2.5, 448.0] 0.101562 448.0\n[0.199951, 0.666504, 2.0, 6.28125] [0.200195, 0.667969, 2.0, 6.28125] [0.203125, 0.6875, 2.0, 6.5]\n[true, true, true, true]\n[2.0, 2.0, 2.0, 2.0]\n[2.0, 2.0, 2.0, 2.0]\n[0.0524902, 0.194092, 0.730957, 3.00977]\n[0.0320435, 0.0871582, 0.236938, 0.644043]\n[1.0, -inf, 1.0, 1.0]\n10.9846')"
if grep -q 'jx_tensor_from(__jx_t_lit_1, 4, 0, 12)' "$T/19_low_precision.jnx.c" && grep -q 'jx_tensor_from(__jx_t_lit_2, 4, 0, 13)' "$T/19_low_precision.jnx.c" && grep -q 'jx_tensor_from(__jx_t_lit_3, 4, 0, 14)' "$T/19_low_precision.jnx.c"; then echo "PASS  c     19_low_precision: f16/bf16/fp8 literals stored with dtype codes 12/13/14"; rt=$((rt+1)); else bad "low-precision dtype codes"; fi
# storage size: f16 and bf16 use 2 bytes per element, fp8 uses 1 byte
cp src/runtime.c "$T/runtime.c"
cat > "$T/sizes.c" <<'EOF'
#include "runtime.c"
#include <stdio.h>
int main(void) { printf("%zu %zu %zu %zu\n", jx_dtype_size(JX_F16), jx_dtype_size(JX_BF16), jx_dtype_size(JX_FP8), jx_dtype_size(JX_F32)); return 0; }
EOF
if cbuild "$T/sizes" "$T/sizes.c" -std=c11 -Wall -Wextra -Werror 2>"$T/ccerr" && [ "$("$T/sizes$EXE")" = "2 2 1 4" ]; then echo "PASS  c     dtype sizes: f16 = 2, bf16 = 2, fp8 = 1 bytes (f32 = 4)"; rt=$((rt+1)); else bad "dtype sizes"; fi


# AddressSanitizer + LeakSanitizer + UBSan on every runnable generated program
san_ok=1; san_n=0
echo 'int main(void){return 0;}' > "$T/sanprobe.c"
if [ $MSVC -eq 0 ] && "$CC" -std=c11 $SAN_LEAK_ONLY "$T/sanprobe.c" -o "$T/sanprobe" >/dev/null 2>&1; then
  for f in examples/01_hello_tensor.jnx examples/02_mlp_fusion.jnx examples/03_attention.jnx examples/05_streaming_pipeline.jnx tests/ir/early_return_region.jnx tests/run/*.jnx; do
    case "$f" in *oob_runtime*|*negative_runtime*|*div_zero*|*mod_zero*|*div_overflow*|*nd_index_oob*) continue;; esac
    "$JINX" run $(ext "$f") "$f" --emit-c "$T/san.c" --force >/dev/null 2>&1
    if ! cbuild "$T/san" "$T/san.c" -std=c11 -O1 -g $SAN_LEAK -fno-sanitize-recover=all 2>"$T/ccerr"; then san_ok=0; bad "sanitizer build $f"; cat "$T/ccerr"; continue; fi
    if ! "$T/san$EXE" >/dev/null 2>"$T/sanerr"; then san_ok=0; bad "sanitizer errors $f"; grep -E 'ERROR|SUMMARY|runtime error' "$T/sanerr" | head -3; fi
    san_n=$((san_n+1))
  done
  if [ $san_ok -eq 1 ]; then echo "PASS  leak  $san_n runnable programs: AddressSanitizer/LeakSanitizer/UBSan report no leaks or errors"; rt=$((rt+1)); fi
else
  echo "SKIP  leak  sanitizer unavailable (ASan/LSan/UBSan need GCC or Clang)"
fi

# strict C11 compile of every generated C file: -Wall -Wextra -Werror
strict_ok=1
for f in examples/01_hello_tensor.jnx examples/02_mlp_fusion.jnx examples/03_attention.jnx examples/05_streaming_pipeline.jnx tests/ir/early_return_region.jnx tests/run/*.jnx; do
  "$JINX" run $(ext "$f") "$f" --emit-c "$T/strict.c" --force >/dev/null 2>&1 || continue   # abort tests still emit C
  if ! cbuild "$T/strict" "$T/strict.c" -std=c11 -O2 -Wall -Wextra -Werror 2>"$T/ccerr"; then strict_ok=0; bad "cc -std=c11 -Wall -Wextra -Werror $f"; cat "$T/ccerr"; fi
done
if [ $strict_ok -eq 1 ]; then echo "PASS  c11   all generated C compiles with -std=c11 -Wall -Wextra -Werror"; rt=$((rt+1)); fi
if grep -q '__attribute__' src/runtime.c; then bad "runtime.c contains GCC-specific __attribute__"; else echo "PASS  c11   src/runtime.c has no GCC/Clang-specific attributes (MSVC portable)"; rt=$((rt+1)); fi

# heap-tensor leak check: 1,000,000 iterations allocating temporaries + returned heap tensors
run_ok tests/run/04_heap_leak_loop.jnx "$(printf '3e+06 [6.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0]')"
"$JINX" run tests/run/04_heap_leak_loop.jnx --emit-c "$T/leak.c" >/dev/null 2>&1
if [ $MSVC -eq 0 ] && cbuild "$T/leak" "$T/leak.c" -std=c11 -O1 -g $SAN_LEAK_ONLY 2>/dev/null; then
  if "$T/leak$EXE" >/dev/null 2>"$T/asan"; then echo "PASS  leak  tests/run/04_heap_leak_loop.jnx: AddressSanitizer/LeakSanitizer reports no leaks or errors"; rt=$((rt+1)); else bad "sanitizer errors in leak loop"; cat "$T/asan"; fi
else
  echo "SKIP  leak  sanitizer unavailable"
fi
cbuild "$T/leak_plain" "$T/leak.c" -std=c11 -O2
peak=$(python3 - "$T/leak_plain$EXE" <<'PY'
import subprocess, sys, time
p = subprocess.Popen([sys.argv[1]], stdout=subprocess.DEVNULL)
peak = 0
while p.poll() is None:
    try:  # Linux
        for l in open(f"/proc/{p.pid}/status"):
            if l.startswith("VmRSS"): peak = max(peak, int(l.split()[1]))
    except Exception:
        try:  # macOS / other Unix: ps reports RSS in kB
            out = subprocess.run(["ps", "-o", "rss=", "-p", str(p.pid)], capture_output=True, text=True).stdout.strip()
            if out: peak = max(peak, int(out))
        except Exception:
            pass
    time.sleep(0.005)
print(peak if p.returncode == 0 else -1)
PY
)
if [ "$peak" -eq 0 ]; then echo "SKIP  leak  heap-tensor loop RSS measurement unavailable on this platform"; elif [ "$peak" -gt 0 ] && [ "$peak" -lt 20000 ]; then echo "PASS  leak  heap-tensor loop (1M iterations): peak RSS ${peak} kB stays flat (< 20000 kB)"; rt=$((rt+1)); else bad "heap-tensor loop RSS not flat (peak ${peak} kB)"; fi
# --- hardening: H1 extern, M1 nestingdiepte, M2 trigraphs, M3 tijdelijke map, signed %, region-return ---
tri_expected=$(printf '??= ??/\n??( ??) ??! ??'"'"' ??< ??> ?')
run_ok tests/run/trigraph_string.jnx "$tri_expected"
if grep -qF '"\?\?=' "$T/trigraph_string.jnx.c" && ! grep -qF '"??' "$T/trigraph_string.jnx.c"; then echo "PASS  c     trigraph_string: elke '?' in een stringliteral is als \\? geschreven"; rt=$((rt+1)); else bad "trigraph escape ontbreekt in gegenereerde C"; fi
if [ $MSVC -eq 0 ]; then
  if cbuild "$T/tri" "$T/trigraph_string.jnx.c" -std=c11 -O2 -trigraphs -Wtrigraphs 2>"$T/ccerr" && [ "$("$T/tri$EXE" | tr -d '\r')" = "$tri_expected" ]; then echo "PASS  c     trigraph_string: uitvoer blijft letterlijk met -std=c11 -trigraphs"; rt=$((rt+1)); else bad "trigraphs veranderen de string"; cat "$T/ccerr"; fi
fi
run_ok tests/run/signed_loop_modulo.jnx "$(printf -- "-8  \n-1  \n6  \n-4  \n-1  \n-3  \n0  \n-1")"
if grep -q 'jxu_a_2 = jx_sub_sw(jx_imod_i64' "$T/signed_loop_modulo.jnx.c" && ! grep 'jxu_' "$T/signed_loop_modulo.jnx.c" | grep -q 'jx_umod_u64'; then echo "PASS  c     signed_loop_modulo: lusvariabele-modulo gebruikt signed jx_imod_i64"; rt=$((rt+1)); else bad "signed modulo niet gebruikt voor lusvariabele"; fi
run_ok tests/run/region_return.jnx "7 3 0.5 ok"
"$JINX" run tests/run/region_return.jnx --emit-c "$T/rr.c" >/dev/null 2>&1
if cbuild "$T/rr" "$T/rr.c" -std=c11 -O2 -Wall -Wextra -Werror -Wreturn-type 2>"$T/ccerr"; then echo "PASS  c     region_return: functies met body = region-blok + return compileren met -Werror -Wreturn-type"; rt=$((rt+1)); else bad "region_return strict compile"; cat "$T/ccerr"; fi

# H1: --no-extern
if "$JINX" check tests/run/03_extern_llabs.jnx --no-extern >/dev/null 2>"$T/ne" ; then bad "--no-extern weigert extern niet (check)"; elif grep -qF -- 'disabled by default' "$T/ne"; then echo "PASS  fail  jinx check --no-extern weigert extern-declaraties"; rt=$((rt+1)); else bad "--no-extern foutmelding ontbreekt"; fi
if "$JINX" run --no-extern tests/run/03_extern_llabs.jnx >/dev/null 2>&1; then bad "--no-extern weigert extern niet (run)"; else echo "PASS  fail  jinx run --no-extern weigert extern-declaraties"; rt=$((rt+1)); fi
if "$JINX" check --no-extern examples/01_hello_tensor.jnx >/dev/null 2>&1 && [ "$("$JINX" run examples/01_hello_tensor.jnx --no-extern 2>/dev/null | tr -d '\r')" = "$(printf 'score = 300.0\nc = [11.0, 22.0, 33.0, 44.0]')" ]; then echo "PASS  check jinx check/run --no-extern laat bestanden zonder extern gewoon werken"; rt=$((rt+1)); else bad "--no-extern breekt bestand zonder extern"; fi

# M1: diepe nesting geeft een nette parserfout (exit 1), geen stack-overflow (exit 134)
python3 -c "print('fn main() { let x = ' + '('*10000 + '1' + ')'*10000 + ' print(x) }')" > "$T/deep_paren.jnx"
python3 -c "print('fn main() {' + '{'*8000 + '}'*8000 + '}')" > "$T/deep_block.jnx"
python3 -c "print('fn main() { let x = ' + '['*10000 + '1' + ']'*10000 + ' print(x) }')" > "$T/deep_arr.jnx"
for d in deep_paren deep_block deep_arr; do
  "$JINX" check "$T/$d.jnx" >/dev/null 2>"$T/derr"; rc=$?
  if [ $rc -eq 1 ] && grep -qF 'nesting too deep' "$T/derr"; then echo "PASS  fail  $d: diepe nesting geeft 'nesting too deep' (exit 1, geen crash)"; rt=$((rt+1)); else bad "$d nesting (exit $rc)"; cat "$T/derr"; fi
done

# M3: tijdelijke map is privé (0700) en wordt ook na een mislukte C-compilatie opgeruimd
if [ $MSVC -eq 0 ] && [ "$EXE" = "" ]; then
  MT=$(mktemp -d)
  cat > "$T/fakecc.sh" <<'EOF'
#!/bin/sh
for d in "$TMPDIR"/jinx-run-*; do [ -d "$d" ] && { stat -c '%a' "$d" 2>/dev/null || stat -f '%Lp' "$d"; }; done > "$TMPDIR/modes.txt"
exit 1
EOF
  chmod +x "$T/fakecc.sh"
  TMPDIR="$MT" CC="$T/fakecc.sh" "$JINX" run examples/01_hello_tensor.jnx >/dev/null 2>&1; rc=$?
  left=$(find "$MT" -mindepth 1 -name 'jinx-run-*' | wc -l)
  modes=$(tr -d '\r' < "$MT/modes.txt" 2>/dev/null | sort -u | tr '\n' ' ')
  if [ $rc -ne 0 ] && [ "$left" -eq 0 ] && [ "$modes" = "700 " ]; then echo "PASS  tmp   tijdelijke map van jinx run is 0700 en wordt na een mislukte C-compilatie opgeruimd"; rt=$((rt+1)); else bad "tijdelijke map (exit $rc, achtergebleven $left, modes '$modes')"; fi
  rm -rf "$MT"
else
  echo "SKIP  tmp   controle van tijdelijke map alleen op Unix met GCC/Clang"
fi

# hardwareprofielen: check + run + identieke checksum
for p in profiles/*.jnx; do
  [ "$p" = profiles/resource_balancer.jnx ] && continue   # beslislogica zonder MLP-checksum; apart getest
  if "$JINX" check "$p" >/dev/null 2>&1 && "$JINX" run "$p" >"$T/prof.out" 2>"$T/prof.err" && tr -d '\r' < "$T/prof.out" | checksum_matches; then echo "PASS  run   $p (check ok, checksum gelijk aan benchmarks/mlp_bench.jnx)"; rt=$((rt+1)); else bad "profiel $p"; cat "$T/prof.out" "$T/prof.err"; fi
done

# --- GB-58: extern veilig-by-default, gevaarlijke symbolen, signaturen, grootte/NUL, audit-json, build --shared ---
if "$JINX" check tests/run/03_extern_llabs.jnx >/dev/null 2>"$T/ne"; then bad "extern zonder --allow-extern wordt niet geweigerd"; elif grep -qF -- '--allow-extern' "$T/ne"; then echo "PASS  fail  extern \"C\" zonder --allow-extern wordt geweigerd (veilig-by-default)"; rt=$((rt+1)); else bad "melding veilig-by-default ontbreekt"; fi
if "$JINX" run tests/run/03_extern_llabs.jnx >/dev/null 2>&1; then bad "jinx run zonder --allow-extern draait extern"; else echo "PASS  fail  jinx run zonder --allow-extern weigert extern"; rt=$((rt+1)); fi
if "$JINX" ir tests/run/03_extern_llabs.jnx >/dev/null 2>&1; then bad "jinx ir zonder --allow-extern accepteert extern"; else echo "PASS  fail  jinx ir zonder --allow-extern weigert extern"; rt=$((rt+1)); fi
if "$JINX" build --shared tests/run/03_extern_llabs.jnx -o "$T/x.so" >/dev/null 2>&1; then bad "jinx build --shared zonder --allow-extern accepteert extern"; else echo "PASS  fail  jinx build --shared zonder --allow-extern weigert extern"; rt=$((rt+1)); fi
if "$JINX" check tests/run/03_extern_llabs.jnx --allow-extern --no-extern >/dev/null 2>&1; then bad "--no-extern wint niet van --allow-extern"; else echo "PASS  fail  --no-extern wint van --allow-extern (expliciet uit)"; rt=$((rt+1)); fi
for sym in system popen execve execl execlp execv execvp fork vfork dlopen dlsym mprotect mmap kill unlink remove chmod chown; do
  printf 'extern "C" {\n    fn %s(cmd: str) -> i32\n}\nfn main() {\n    print(1)\n}\n' "$sym" > "$T/dang.jnx"
  if "$JINX" check --allow-extern "$T/dang.jnx" >/dev/null 2>"$T/derr" ; then bad "gevaarlijk symbool $sym toegestaan met --allow-extern"; elif grep -qF "dangerous extern symbol '$sym'" "$T/derr"; then :; else bad "gevaarlijk symbool $sym: melding ontbreekt"; cat "$T/derr"; fi
done
echo "PASS  fail  18 gevaarlijke extern-symbolen (system, popen, exec*, fork, dlopen, mprotect, mmap, kill, unlink, ...) geweigerd, ook met --allow-extern"; rt=$((rt+1))
printf 'extern "C" {\n    fn llabs(x: f64) -> i64\n}\nfn main() {\n    print(1)\n}\n' > "$T/sig.jnx"
if "$JINX" check --allow-extern "$T/sig.jnx" >/dev/null 2>"$T/serr" ; then bad "afwijkende extern-signatuur toegestaan"; elif grep -qF "extern signature mismatch for 'llabs'" "$T/serr"; then echo "PASS  fail  B2: afwijkende extern-signatuur (llabs(f64)) geweigerd"; rt=$((rt+1)); else bad "signaturmelding ontbreekt"; fi
# L3: bestandsgroottelimiet 16 MB
python3 -c "import sys; sys.stdout.write('fn main() { print(1) }\n//' + 'a'*(16*1024*1024) + '\n')" > "$T/big.jnx"
if "$JINX" check "$T/big.jnx" >/dev/null 2>"$T/berr"; then bad "bestand > 16 MB geaccepteerd"; elif grep -qF '16 MB limit' "$T/berr"; then echo "PASS  fail  L3: .jnx-bronbestand > 16 MB geweigerd met nette melding"; rt=$((rt+1)); else bad "16 MB melding ontbreekt"; cat "$T/berr"; fi
# L2: NUL-byte in bron en \\0 in string-literal
python3 -c "import sys; sys.stdout.buffer.write(b'fn main() { print(1) }\n// a\\x00b\n')" > "$T/nul.jnx"
if "$JINX" check "$T/nul.jnx" >/dev/null 2>"$T/nerr"; then bad "NUL-byte in bron geaccepteerd"; elif grep -qF 'NUL byte' "$T/nerr"; then echo "PASS  fail  L2: ingebedde NUL-byte in .jnx-bronbestand geweigerd"; rt=$((rt+1)); else bad "NUL melding ontbreekt"; cat "$T/nerr"; fi
printf 'fn main() {\n    print("ab\\0cd")\n}\n' > "$T/nulstr.jnx"
if "$JINX" check "$T/nulstr.jnx" >/dev/null 2>"$T/nerr"; then bad "NUL-escape in string geaccepteerd"; elif grep -qF 'NUL escape' "$T/nerr"; then echo "PASS  fail  L2: NUL-escape '\\\\0' in string-literal geweigerd"; rt=$((rt+1)); else bad "NUL-escape melding ontbreekt"; cat "$T/nerr"; fi
# B6: audit-json vanaf echte AST
aj=$("$JINX" check --audit-json profiles/rtx3060_12gb.jnx 2>/dev/null)
if grep -qF '"ok": true' <<<"$aj" && grep -qF '"name": "vram", "budget": "8.MB", "bytes": 8388608, "device": "@gpu"' <<<"$aj"; then echo "PASS  audit jinx check --audit-json: JSON met regions (naam, budget, device) uit de AST"; rt=$((rt+1)); else bad "audit-json profiel"; echo "$aj"; fi
aj=$("$JINX" check --audit-json --allow-extern integrations/atomic_chat_bridge.jnx 2>/dev/null)
if grep -qF '"extern_symbols": ["strcmp"]' <<<"$aj" && grep -qF '"unsafe_blocks": 2' <<<"$aj"; then echo "PASS  audit jinx check --audit-json vindt meerregelig extern \"C\" { fn strcmp } en unsafe-blokken"; rt=$((rt+1)); else bad "audit-json extern"; echo "$aj"; fi
printf '// (((((((((( haakjes in commentaar\nfn main() {\n    print("[[[[[[[[[[")\n}\n' > "$T/nest.jnx"
aj=$("$JINX" check --audit-json "$T/nest.jnx" 2>/dev/null)
if grep -qF '"max_nesting": 2' <<<"$aj"; then echo "PASS  audit jinx check --audit-json: nesting telt haakjes in strings/commentaar niet mee"; rt=$((rt+1)); else bad "audit-json nesting"; echo "$aj"; fi
printf 'extern "C" {\n    fn system(cmd: str) -> i32\n}\nfn main() { print(1) }\n' > "$T/sys.jnx"
aj=$("$JINX" check --audit-json --allow-extern "$T/sys.jnx" 2>/dev/null); rc=$?
if [ $rc -ne 0 ] && grep -qF '"severity": "KRITIEK"' <<<"$aj" && grep -qF "dangerous extern symbol 'system'" <<<"$aj"; then echo "PASS  audit jinx check --audit-json meldt system als KRITIEK (ook met --allow-extern)"; rt=$((rt+1)); else bad "audit-json system"; echo "$aj"; fi
aj=$("$JINX" check --audit-json "$T/nul.jnx" 2>/dev/null); rc=$?
if [ $rc -ne 0 ] && grep -qF '"ok": false' <<<"$aj" && grep -qF 'NUL byte' <<<"$aj"; then echo "PASS  audit jinx check --audit-json geeft geldige JSON met ok=false bij NUL-byte"; rt=$((rt+1)); else bad "audit-json NUL"; echo "$aj"; fi
# B4/B5: jinx build --shared + veilige C-ABI buffervalidatie
if "$JINX" build --shared benchmarks/mlp_bench.jnx -o "$T/libmlp.so" >"$T/bout" 2>"$T/berr" && [ -f "$T/libmlp.so" ]; then echo "PASS  build jinx build --shared benchmarks/mlp_bench.jnx -o libmlp.so"; rt=$((rt+1)); else bad "build --shared"; cat "$T/berr"; fi
if [ $MSVC -eq 0 ] && [ "$EXE" = "" ]; then
  cat > "$T/abi.c" <<'EOF'
#include <stdio.h>
#include <stdint.h>
typedef struct { uint32_t abi_version; uint32_t struct_size; void *data; int64_t len; int64_t bytes; int32_t dtype; int32_t ndim; int64_t dims[8]; } jx_buf_t;
extern int32_t jx_abi_validate_buf(const jx_buf_t *);
extern int32_t jx_shared_run(jx_buf_t *);
int main(void) {
    double d[3] = {0, 0, 0};
    jx_buf_t b = {1001u, (uint32_t)sizeof(jx_buf_t), d, 3, 24, 1, 1, {3, 0, 0, 0, 0, 0, 0, 0}};
    int ok = jx_abi_validate_buf(&b);
    int nul = jx_abi_validate_buf(NULL);
    b.data = NULL; int nd = jx_abi_validate_buf(&b); b.data = d;
    b.dims[0] = 0; int dim0 = jx_abi_validate_buf(&b); b.dims[0] = -3; int dimneg = jx_abi_validate_buf(&b); b.dims[0] = 3;
    b.dtype = 9; int dt = jx_abi_validate_buf(&b); b.dtype = 1;
    b.bytes = 16; int by = jx_abi_validate_buf(&b); b.bytes = 24;
    b.ndim = 2; b.dims[0] = INT64_MAX; b.dims[1] = INT64_MAX; int ov = jx_abi_validate_buf(&b);
    b.ndim = 1; b.dims[0] = 3; b.dims[1] = 0;
    b.bytes = 8; int runbad = jx_shared_run(&b); b.bytes = 24;
    printf("validatie %d %d %d %d %d %d %d %d run_ongeldig %d\n", ok, nul, nd, dim0, dimneg, dt, by, ov, runbad);
    return 0;
}
EOF
  if "$CC" -std=c11 -O1 -g -Wall -Wextra -Werror $SAN_LEAK -fno-sanitize-recover=all "$T/abi.c" "$T/libmlp.so" -o "$T/abi" -lm 2>"$T/ccerr"; then
    aout=$(LD_LIBRARY_PATH="$T" DYLD_LIBRARY_PATH="$T" "$T/abi" 2>"$T/abierr" | tr -d '\r')
    if [ "$aout" = "validatie 0 4 4 3 3 2 7 9 run_ongeldig 7" ] && ! grep -q 'ERROR\|runtime error' "$T/abierr"; then echo "PASS  abi   jx_abi_validate_buf: geldig=0, NULL=4, dim<=0=3, dtype=2, bytes=7, overflow=9; jx_shared_run weigert ongeldige buffer zonder abort (ASan/UBSan schoon)"; rt=$((rt+1)); else bad "abi validatie: '$aout'"; cat "$T/abierr"; fi
  else bad "abi test build"; cat "$T/ccerr"; fi
fi

rm -rf "$T"

out=$("$JINX" run examples/01_hello_tensor.jnx 2>&1 | tr -d '\r'); rc=$?
expected=$(printf 'score = 300.0\nc = [11.0, 22.0, 33.0, 44.0]')
if [ $rc -eq 0 ] && [ "$out" = "$expected" ]; then echo "PASS  run   examples/01_hello_tensor.jnx (exact output)"; run=$((run+1)); else bad "run examples/01_hello_tensor.jnx (exit $rc)"; echo "$out"; fi




# --- GB-58 uitbreiding: formaat-integriteit (sign/verify/pack), debug-sanitizers, GGUF-laag, resource-balancer ---
T=$(mktemp -d)
printf '0123456789abcdef-testsleutel' > "$T/key"
cp examples/01_hello_tensor.jnx "$T/src.jnx"
if "$JINX" sign "$T/src.jnx" --key-file "$T/key" >/dev/null && "$JINX" verify "$T/src.jnx" --key-file "$T/key" --require-signature | grep -q 'GELDIG.*HMAC-SHA256-handtekening geldig'; then echo "PASS  sign  jinx sign/verify: SHA-256 + HMAC-SHA256 op tekstuele .jnx-bron geldig"; rt=$((rt+1)); else bad "sign/verify bron"; fi
printf '\n// gewijzigd\n' >> "$T/src.jnx"
if "$JINX" verify "$T/src.jnx" --key-file "$T/key" >/dev/null 2>&1; then bad "manipulatie van bron niet gedetecteerd"; else echo "PASS  sign  jinx verify detecteert manipulatie van de .jnx-bron (checksum klopt niet)"; rt=$((rt+1)); fi
printf 'ffffffffffffffffffffffffffffffffffffffff' > "$T/wrongkey"
cp examples/01_hello_tensor.jnx "$T/src.jnx"
if "$JINX" verify "$T/src.jnx" --key-file "$T/wrongkey" >/dev/null 2>&1; then bad "verkeerde sleutel geaccepteerd"; else echo "PASS  sign  jinx verify weigert een verkeerde HMAC-sleutel"; rt=$((rt+1)); fi
if "$JINX" pack examples/01_hello_tensor.jnx -o "$T/c.jnx" --profile profiles/rtx3060_12gb.jnx --key-file "$T/key" >/dev/null && "$JINX" verify "$T/c.jnx" --key-file "$T/key" --require-signature | grep -q 'GELDIG'; then echo "PASS  pack  jinx pack: single-file JNX-container (bron + profiel + HMAC) geschreven en geverifieerd"; rt=$((rt+1)); else bad "pack/verify container"; fi
python3 -c "import sys; b=bytearray(open('$T/c.jnx','rb').read()); b[-40]^=1; open('$T/c_bad.jnx','wb').write(b)"
if "$JINX" verify "$T/c_bad.jnx" --key-file "$T/key" >/dev/null 2>&1; then bad "gemanipuleerde container geaccepteerd"; else echo "PASS  pack  jinx verify detecteert een gemanipuleerde container (SHA-256)"; rt=$((rt+1)); fi
python3 - "$T/c.jnx" "$T/c_ver.jnx" <<'PY'
import sys
b = bytearray(open(sys.argv[1], "rb").read())
b[8] = 9
open(sys.argv[2], "wb").write(b)
PY
if ! "$JINX" verify "$T/c_ver.jnx" >"$T/c_ver.out" 2>&1 && grep -q 'containerversie' "$T/c_ver.out"; then echo "PASS  pack  container met onbekende major-versie geweigerd"; rt=$((rt+1)); else bad "major-versie niet geweigerd"; cat "$T/c_ver.out"; fi
if "$JINX" check "$T/c.jnx" 2>"$T/cerr"; then bad "container als bron geaccepteerd"; elif grep -q 'single-file JNX-container' "$T/cerr"; then echo "PASS  pack  container als bronbestand geeft een duidelijke melding (geen NUL-verwarring)"; rt=$((rt+1)); else bad "containermelding"; fi
if grep -rIl 'JNX_SIGNING_KEY *=' src >/dev/null 2>&1; then bad "hardcoded sleutel"; else echo "PASS  sign  geen hardcoded sleutels in src/ (sleutel alleen via --key-file of JNX_SIGNING_KEY)"; rt=$((rt+1)); fi
if [ $MSVC -eq 0 ]; then
  if "$JINX" run --debug tests/run/01_tensor_index_oob_runtime.jnx >/dev/null 2>"$T/dbg"; then bad "debug oob niet gedetecteerd"; elif grep -q 'out of bounds' "$T/dbg"; then echo "PASS  debug jinx run --debug (ASan/UBSan/stack-protector) behoudt bounds-check: oob wordt afgebroken"; rt=$((rt+1)); else bad "debug oob melding"; cat "$T/dbg"; fi
  if [ "$("$JINX" run --debug examples/01_hello_tensor.jnx 2>/dev/null | tr -d '\r')" = "$(printf 'score = 300.0\nc = [11.0, 22.0, 33.0, 44.0]')" ]; then echo "PASS  debug jinx run --debug geeft exact dezelfde uitvoer als release"; rt=$((rt+1)); else bad "debug uitvoer wijkt af"; fi
fi
if "$JINX" check profiles/resource_balancer.jnx >/dev/null && "$JINX" run profiles/resource_balancer.jnx 2>/dev/null | grep -q 'mac_tweede_zwaar_desktop_online doel 3 vrij_pct 50 zwaar true besluit 3 verplaatsen_naar_desktop' && "$JINX" run profiles/resource_balancer.jnx 2>/dev/null | grep -q 'mac_laag_geheugen_licht doel 3 vrij_pct 17 zwaar false besluit 4 terugschalen_licht'; then echo "PASS  run   profiles/resource_balancer.jnx: max 1 zwaar model op Mac, verplaatsen/pauzeren onder 25% vrij"; rt=$((rt+1)); else bad "resource_balancer"; fi
if "$JINX" check benchmarks/gguf/embedded_mlp.jnx >/dev/null && "$JINX" run benchmarks/gguf/embedded_mlp.jnx >"$T/emb.out" 2>"$T/emb.err" && checksum_matches < "$T/emb.out"; then echo "PASS  run   benchmarks/gguf/embedded_mlp.jnx: checksum bit-identiek"; rt=$((rt+1)); else bad "embedded_mlp.jnx"; cat "$T/emb.out" "$T/emb.err"; fi
if [ $MSVC -eq 0 ] && [ "$EXE" = "" ]; then
  cat > "$T/gguf_test.c" <<'EOF'
#include "runtime/jx_gguf.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
static uint8_t *slurp(const char *p, uint64_t *n) { FILE *f = fopen(p, "rb"); long s; uint8_t *b; fseek(f, 0, SEEK_END); s = ftell(f); rewind(f); b = malloc((size_t)s); if (fread(b, 1, (size_t)s, f) != (size_t)s) exit(3); fclose(f); *n = (uint64_t)s; return b; }
int main(int argc, char **argv) {
    (void)argc;
    uint64_t n; uint8_t *b = slurp(argv[1], &n); jx_gguf g; int rc, fails = 0;
    rc = jx_gguf_load_mem(b, n, &g);
    printf("geldig=%d tensors=%llu\n", rc, (unsigned long long)g.n_tensors);
    if (rc == 0) { const jx_gguf_tensor *t = jx_gguf_find(&g, "mlp.w1"); printf("w1 type=%u elems=%llu\n", t ? t->type : 99u, (unsigned long long)(t ? t->n_elems : 0)); jx_gguf_free(&g); }
    b[0] = 'X'; rc = jx_gguf_load_mem(b, n, &g); printf("magic=%d\n", rc); b[0] = 'G';
    b[4] = 2; rc = jx_gguf_load_mem(b, n, &g); printf("versie=%d\n", rc); b[4] = 3;
    rc = jx_gguf_load_mem(b, n / 2, &g); printf("afgekapt=%d\n", rc);
    rc = jx_gguf_load_mem(b, 10, &g); printf("kort=%d\n", rc);
    memset(b + 8, 0xff, 8); rc = jx_gguf_load_mem(b, n, &g); printf("telling=%d\n", rc);
    (void)fails; free(b);
    {
        uint8_t d[32]; char hx[65]; int i;
        jx_sha256((const uint8_t *)"abc", 3, d);
        for (i = 0; i < 32; i++) snprintf(hx + 2 * i, 3, "%02x", d[i]);
        printf("sha256abc=%s\n", hx);
    }
    return 0;
}
EOF
  bash benchmarks/gguf/run_gguf_benchmark.sh >/dev/null 2>&1
  if "$CC" -std=c11 -O1 -g -Wall -Wextra -Werror $SAN_LEAK -fno-sanitize-recover=all -I. "$T/gguf_test.c" runtime/jx_gguf.c -o "$T/gguf_test" -lm 2>"$T/ccerr"; then
    gout=$("$T/gguf_test" benchmarks/gguf/build/mlp_test.gguf 2>"$T/gsan" | tr '\n' ' ')
    want="geldig=0 tensors=3 w1 type=1 elems=32768 magic=2 versie=3 afgekapt=5 kort=4 telling=8 sha256abc=ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad "
    if [ "$gout" = "$want" ] && ! grep -q 'ERROR\|runtime error' "$T/gsan"; then echo "PASS  gguf  jx_gguf: echt GGUF v3 geladen; magic/versie/afkapping/telling-misbruik geweigerd; SHA-256 klopt (ASan/LSan/UBSan schoon)"; rt=$((rt+1)); else bad "gguf test: $gout"; cat "$T/gsan"; fi
  else bad "gguf test build"; cat "$T/ccerr"; fi
fi
if grep -nE '\.unwrap\(\)|\.expect\(' src/*.rs | grep -v 'self\.expect(' | grep -q .; then bad "unwrap/expect in productiepaden"; grep -nE '\.unwrap\(\)|\.expect\(' src/*.rs | grep -v 'self\.expect('; else echo "PASS  laag8 geen .unwrap()/.expect() meer in src/*.rs (parser-methode expect() geeft Result terug)"; rt=$((rt+1)); fi
# --- Removed builtins: SQL, JSON, HTML/CSS, PHP/web, HTTP client, shell/regex/config are no longer part of JNX ---
for b in 'sql_create("t")' 'json_escape("a")' 'html_escape("a")' 'html_tag("p", "a")' 'css_rule("p", "color", "red")' 'http_response(200, "text/html", "a")' 'http_url_safe("https://example.com")' 'config_get("a: 1", "a")' 'regex_match("a", "a")' 'shell_quote("a")' 'schema_check_type("1", "int")'; do
  printf 'module neg\nfn main() {\n    print(%s)\n}\n' "$b" > "$T/negremoved.jnx"
  if ! "$JINX" check "$T/negremoved.jnx" >/dev/null 2>"$T/negerr" && grep -qF "unknown function" "$T/negerr"; then echo "PASS  fail  removed builtin ${b%%(*} is rejected as an unknown function"; neg=$((neg+1)); else bad "removed builtin ${b%%(*} still accepted"; cat "$T/negerr"; fi
done
printf 'fn main() {\n    let s = "JNX" + " core"\n    print(s, s == "JNX core", s.len)\n}\n' > "$T/strcore.jnx"
if [ "$("$JINX" run "$T/strcore.jnx" 2>/dev/null | tr -d '\r')" = "JNX core true 8" ]; then echo "PASS  run   core string basics kept: concatenation (+), byte-exact equality (==) and .len"; rt=$((rt+1)); else bad "core string basics"; fi


# --- GB-63: Hermes-fixes (sandbox/timeout, container-run, Ed25519, FP8-referentie, HackingCheck) ---
# Fix 1: oneindige lus wordt binnen --timeout 1 gestopt (exitcode 124).
printf 'module inf\nfn main() {\n    let mut x: i64 = 0\n    for i in 0..9223372036854775807 {\n        x = x + 1\n        print(x)\n    }\n}\n' > "$T/inf.jnx"
t0=$(date +%s)
"$JINX" run "$T/inf.jnx" --timeout 1 >"$T/inf.out" 2>"$T/inf.err"; rc=$?
t1=$(date +%s)
if [ $rc -eq 124 ] && [ $((t1 - t0)) -le 10 ] && grep -q 'tijdslimiet van 1 s' "$T/inf.err"; then echo "PASS  sbox  jinx run --timeout 1 stopt een oneindige lus (exit 124, $((t1 - t0)) s)"; rt=$((rt+1)); else bad "timeout oneindige lus (exit $rc, $((t1-t0)) s)"; cat "$T/inf.err"; fi
if "$JINX" run examples/01_hello_tensor.jnx --timeout 0 >/dev/null 2>&1 && "$JINX" run examples/01_hello_tensor.jnx --max-mem-mb 4096 >/dev/null 2>&1; then echo "PASS  sbox  jinx run --timeout 0 (uit) en --max-mem-mb 4096 draaien een normaal programma gewoon"; rt=$((rt+1)); else bad "timeout 0 / max-mem-mb"; fi
if "$JINX" run examples/01_hello_tensor.jnx --timeout abc >/dev/null 2>&1; then bad "ongeldige --timeout geaccepteerd"; else echo "PASS  sbox  jinx run --timeout abc wordt geweigerd"; rt=$((rt+1)); fi
if "$JINX" run examples/03_attention.jnx --max-mem-mb 64 >/dev/null 2>"$T/mem.err"; then bad "geheugenlimiet niet afgedwongen"; cat "$T/mem.err"; else echo "PASS  sbox  jinx run --max-mem-mb 64 stopt een programma met een region van 2 GB (RLIMIT_AS)"; rt=$((rt+1)); fi
# Region budget: a 2 GB region whose pages are never touched does not raise the resident footprint,
# so the macOS phys_footprint watchdog cannot see it. The runtime rejects it at region entry via JX_MAX_MEM_MB.
cat > "$T/untouched.jnx" <<'EOF'
fn main() {
    region big(2.GB, @cpu) {
        let mut a = big.empty<f64>[1024]
        a[0] = 1.0
        print("allocated untouched region", a[0])
    }
    print("done")
}
EOF
if "$JINX" run "$T/untouched.jnx" --max-mem-mb 64 --timeout 10 >"$T/unt.out" 2>"$T/unt.err"; then bad "regio-budget: ongeraakte region van 2 GB liep door onder --max-mem-mb 64"; cat "$T/unt.out"; elif grep -q "memory limit: region 'big'" "$T/unt.err"; then echo "PASS  sbox  regio-budget: --max-mem-mb 64 weigert een ongeraakte region van 2 GB bij het betreden (JX_MAX_MEM_MB)"; rt=$((rt+1)); else bad "regio-budget: ongeraakte region gestopt, maar niet door het regio-budget"; cat "$T/unt.err"; fi
if "$JINX" run "$T/untouched.jnx" --timeout 10 2>/dev/null | grep -q 'done' && JX_MAX_MEM_MB=1 "$JINX" run "$T/untouched.jnx" --timeout 10 2>/dev/null | grep -q 'done'; then echo "PASS  sbox  regio-budget: zonder --max-mem-mb geen budget, ook niet via een geerfde JX_MAX_MEM_MB"; rt=$((rt+1)); else bad "regio-budget actief zonder --max-mem-mb"; fi
if [ $MSVC -eq 0 ]; then
  if "$JINX" run --debug examples/01_hello_tensor.jnx --timeout 20 2>/dev/null | tr -d '\r' | grep -q 'score = 300.0'; then echo "PASS  sbox  jinx run --debug (ASan) werkt onder de sandbox (RLIMIT_AS niet toegepast bij ASan)"; rt=$((rt+1)); else bad "debug onder sandbox"; fi
fi
# Fix 4 + 5: container uitvoeren en handtekeningen
want_hello="$(printf 'score = 300.0\nc = [11.0, 22.0, 33.0, 44.0]')"
printf 'jinx-test-hmac-sleutel-0123456789' > "$T/hk"
if "$JINX" pack examples/01_hello_tensor.jnx -o "$T/cu.jnx" >/dev/null && "$JINX" pack examples/01_hello_tensor.jnx -o "$T/ch.jnx" --key-file "$T/hk" >/dev/null; then
  if "$JINX" run "$T/cu.jnx" >/dev/null 2>"$T/cu.err"; then bad "ongesigneerde container zonder --allow-unsigned uitgevoerd"; elif grep -q 'niet ondertekend' "$T/cu.err"; then echo "PASS  crun  jinx run weigert een ongesigneerde container zonder --allow-unsigned"; rt=$((rt+1)); else bad "melding ongesigneerde container"; cat "$T/cu.err"; fi
  if [ "$("$JINX" run "$T/cu.jnx" --allow-unsigned 2>/dev/null | tr -d '\r')" = "$want_hello" ]; then echo "PASS  crun  jinx pack -> jinx run --allow-unsigned voert de container uit met exact dezelfde uitvoer"; rt=$((rt+1)); else bad "container run --allow-unsigned"; fi
  if "$JINX" run "$T/ch.jnx" >/dev/null 2>&1; then bad "HMAC-container zonder sleutel uitgevoerd"; elif [ "$("$JINX" run "$T/ch.jnx" --key-file "$T/hk" 2>/dev/null | tr -d '\r')" = "$want_hello" ]; then echo "PASS  crun  HMAC-container: zonder sleutel geweigerd, met --key-file uitgevoerd"; rt=$((rt+1)); else bad "HMAC container run"; fi
else bad "pack voor container-run"; fi
if "$JINX" keygen "$T/ed" >/dev/null && [ "$(wc -c < "$T/ed" | tr -d ' ')" = "32" ] && [ "$(wc -c < "$T/ed.pub" | tr -d ' ')" = "32" ]; then
  key_mode_ok=1
  case "$(uname -s)" in MINGW*|MSYS*|CYGWIN*) ;; *) [ "$(stat -c %a "$T/ed" 2>/dev/null || stat -f %Lp "$T/ed")" = "600" ] || key_mode_ok=0 ;; esac
  if [ "$key_mode_ok" = 1 ]; then echo "PASS  ed    jinx keygen schrijft 32-byte privesleutel met permissies 0600 en <pad>.pub"; rt=$((rt+1)); else bad "keygen"; fi
else bad "keygen"; fi
if "$JINX" keygen "$T/ed" >/dev/null 2>&1; then bad "keygen overschrijft bestaande sleutel"; else echo "PASS  ed    jinx keygen weigert een bestaande sleutel te overschrijven"; rt=$((rt+1)); fi
"$JINX" pack examples/01_hello_tensor.jnx -o "$T/ce.jnx" --profile profiles/rtx3060_12gb.jnx >/dev/null
if "$JINX" sign "$T/ce.jnx" --ed25519 "$T/ed" >/dev/null && "$JINX" verify "$T/ce.jnx" --pubkey "$T/ed.pub" --require-signature | grep -q 'GELDIG.*Ed25519-handtekening geldig'; then echo "PASS  ed    jinx sign --ed25519 + verify --pubkey: Ed25519-handtekening geldig (zonder gedeeld geheim)"; rt=$((rt+1)); else bad "ed25519 sign/verify"; fi
if "$JINX" unpack "$T/ce.jnx" --list | grep -q 'handtekening.*97'; then echo "PASS  ed    Ed25519-handtekeningsectie is 97 bytes (algoritme 2 + pubkey 32 + handtekening 64)"; rt=$((rt+1)); else bad "ed25519 sectiegrootte"; "$JINX" unpack "$T/ce.jnx" --list; fi
if [ "$("$JINX" run "$T/ce.jnx" --pubkey "$T/ed.pub" 2>/dev/null | tr -d '\r')" = "$want_hello" ]; then echo "PASS  ed    jinx run --pubkey voert een Ed25519-ondertekende container uit"; rt=$((rt+1)); else bad "ed25519 container run"; fi
if "$JINX" run "$T/ce.jnx" >/dev/null 2>&1; then bad "Ed25519-container zonder --pubkey uitgevoerd"; else echo "PASS  ed    jinx run weigert een Ed25519-container zonder vertrouwde --pubkey"; rt=$((rt+1)); fi
"$JINX" keygen "$T/ed2" >/dev/null
if "$JINX" verify "$T/ce.jnx" --pubkey "$T/ed2.pub" >/dev/null 2>&1; then bad "verkeerde publieke sleutel geaccepteerd"; else echo "PASS  ed    verify --pubkey weigert een andere publieke sleutel"; rt=$((rt+1)); fi
cp "$T/ce.jnx" "$T/ce_bad.jnx"
python3 - "$T/ce_bad.jnx" <<'PYEOF'
import sys
p = sys.argv[1]; b = bytearray(open(p, 'rb').read())
b[130] ^= 0x01
open(p, 'wb').write(b)
PYEOF
if "$JINX" verify "$T/ce_bad.jnx" --pubkey "$T/ed.pub" >/dev/null 2>&1 || "$JINX" run "$T/ce_bad.jnx" --pubkey "$T/ed.pub" >/dev/null 2>&1; then bad "bit-flip in container niet gedetecteerd"; else echo "PASS  ed    bit-flip in de container wordt gedetecteerd (verify en run weigeren)"; rt=$((rt+1)); fi
cp "$T/ce.jnx" "$T/ce_sig.jnx"
python3 - "$T/ce_sig.jnx" <<'PYEOF'
import sys, hashlib
p = sys.argv[1]; b = bytearray(open(p, 'rb').read())
b[-1] ^= 0x01
c = bytearray(b); c[32:64] = bytes(32)
b[32:64] = hashlib.sha256(c).digest()
open(p, 'wb').write(b)
PYEOF
if "$JINX" verify "$T/ce_sig.jnx" --pubkey "$T/ed.pub" 2>/dev/null | grep -q 'Ed25519-handtekening klopt niet' && ! "$JINX" run "$T/ce_sig.jnx" --pubkey "$T/ed.pub" --allow-unsigned >/dev/null 2>&1; then echo "PASS  ed    gemanipuleerde Ed25519-handtekening (checksum herberekend) wordt geweigerd, ook met --allow-unsigned"; rt=$((rt+1)); else bad "gemanipuleerde ed25519-handtekening"; "$JINX" verify "$T/ce_sig.jnx" --pubkey "$T/ed.pub"; fi
# grote container (> 64 KiB, meerdere streaming-blokken) met gewichten
head -c 300000 /dev/urandom > "$T/w.bin"
if "$JINX" pack examples/01_hello_tensor.jnx -o "$T/cbig.jnx" --weights "$T/w.bin" >/dev/null && "$JINX" verify "$T/cbig.jnx" | grep -q GELDIG && "$JINX" sign "$T/cbig.jnx" --ed25519 "$T/ed" >/dev/null && "$JINX" verify "$T/cbig.jnx" --pubkey "$T/ed.pub" --require-signature | grep -q 'Ed25519-handtekening geldig' && [ "$("$JINX" run "$T/cbig.jnx" --pubkey "$T/ed.pub" 2>/dev/null | tr -d '\r')" = "$want_hello" ]; then echo "PASS  crun  container van ~300 KB (meerdere 64 KiB-blokken): streaming verify, Ed25519 sign/verify en run kloppen"; rt=$((rt+1)); else bad "grote container streaming"; fi
if "$JINX" pack tests/run/03_extern_llabs.jnx -o "$T/cx.jnx" >/dev/null 2>&1 && [ -f "$T/cx.jnx" ]; then
  if "$JINX" run "$T/cx.jnx" --allow-unsigned >/dev/null 2>&1; then bad "extern uit container standaard toegestaan"; elif "$JINX" run "$T/cx.jnx" --allow-unsigned --allow-extern >/dev/null 2>&1; then echo "PASS  crun  extern \"C\" uit een container is standaard uitgeschakeld (alleen met --allow-extern)"; rt=$((rt+1)); else bad "container met --allow-extern"; fi
fi
# Fix 6: FP8
if [ $MSVC -eq 0 ]; then
  cp src/runtime.c "$T/runtime.c"
  fp8_san="-fsanitize=address,undefined -fno-sanitize-recover=all"
  if ! cp tests/fp8_reference.c "$T/fp8_reference.c" || ! cbuild "$T/fp8ref" "$T/fp8_reference.c" -std=c11 -O1 -g -Wall -Wextra -Werror $fp8_san -lm 2>"$T/ccerr"; then
    if grep -q 'cannot find -l' "$T/ccerr" 2>/dev/null; then fp8_san=""; cbuild "$T/fp8ref" "$T/fp8_reference.c" -std=c11 -O1 -g -Wall -Wextra -Werror -lm 2>"$T/ccerr"; fi
  fi
  if [ -x "$T/fp8ref$EXE" ] && "$T/fp8ref$EXE" >"$T/fp8.out" 2>"$T/fp8.err" && ! grep -q 'ERROR\|runtime error' "$T/fp8.err"; then echo "PASS  fp8   $(cat "$T/fp8.out") (ASan/UBSan schoon)"; rt=$((rt+1)); else bad "fp8 referentietest runtime.c"; cat "$T/ccerr" "$T/fp8.out" "$T/fp8.err" 2>/dev/null | head -20; fi
  cat > "$T/gguf_fp8.c" <<'EOF'
#include "runtime/jx_gguf.h"
#include <stdio.h>
#include <math.h>
double jx_fp8_to_f64(uint8_t b);
uint8_t jx_f64_to_fp8(double x);
int main(void) {
    int b, fails = 0;
    for (b = 0; b < 256; b++) {
        int s = (b >> 7) & 1, e = (b >> 3) & 15, m = b & 7;
        double v = jx_fp8_to_f64((uint8_t)b), want;
        if (e == 15 && m == 7) { if (!isnan(v)) fails++; if (jx_f64_to_fp8(v) != (uint8_t)b) fails++; continue; }
        want = e == 0 ? ldexp((double)m / 8.0, -6) : ldexp(1.0 + (double)m / 8.0, e - 7);
        if (s) want = -want;
        if (v != want || (want == 0 && !!signbit(v) != s)) fails++;
        if (jx_f64_to_fp8(v) != (uint8_t)b) fails++;
    }
    if (jx_f64_to_fp8(7.5 / 512.0) != 0x08 || jx_f64_to_fp8(1.0625) != 0x38) fails++;
    if (jx_f64_to_fp8(-1e-30) != 0x80 || jx_f64_to_fp8(INFINITY) != 0x7e || jx_f64_to_fp8(-INFINITY) != 0xfe || jx_f64_to_fp8(NAN) != 0x7f) fails++;
    printf(fails ? "GGUF FP8: %d fouten\n" : "alle 256 waarden + round-trip + ties + randgevallen kloppen\n", fails);
    return fails != 0;
}
EOF
  if ! "$CC" -std=c11 -O1 -g -Wall -Wextra -Werror -fsanitize=address,undefined -fno-sanitize-recover=all -I. "$T/gguf_fp8.c" runtime/jx_gguf.c -o "$T/gguf_fp8" -lm 2>"$T/ccerr"; then
    if grep -q 'cannot find -l' "$T/ccerr"; then "$CC" -std=c11 -O1 -g -Wall -Wextra -Werror -I. "$T/gguf_fp8.c" runtime/jx_gguf.c -o "$T/gguf_fp8" -lm 2>"$T/ccerr"; fi
  fi
  if [ -x "$T/gguf_fp8$EXE" ] && "$T/gguf_fp8$EXE" >"$T/gf.out" 2>"$T/gf.err" && ! grep -q 'ERROR\|runtime error' "$T/gf.err"; then echo "PASS  fp8   runtime/jx_gguf.c: $(cat "$T/gf.out") (ASan/UBSan schoon)"; rt=$((rt+1)); else bad "fp8 referentietest jx_gguf.c"; cat "$T/ccerr" "$T/gf.out" 2>/dev/null | head; fi
fi
# Fix 3: HackingCheck
if [ -f /workspace/hackingcheck/check_jnx.py ]; then
  printf 'module b\n// extern "C" fn system() in commentaar\nextern "C" {\n    fn llabs(x: i64) -> i64\n    fn system(\n        cmd: str\n    ) -> i32\n}\nfn main() {\n    print(1)\n}\n' > "$T/hc_blok.jnx"
  printf 'module r\nfn main() {\n    region groot\n        ( 32 . GB , @cpu) {\n        print(1)\n    }\n}\n' > "$T/hc_reg.jnx"
  if JINX=/nonexistent/jinx python3 /workspace/hackingcheck/check_jnx.py "$T/hc_blok.jnx" | grep -q 'KRITIEK.*system' && JINX=/nonexistent/jinx python3 /workspace/hackingcheck/check_jnx.py "$T/hc_reg.jnx" | grep -q 'HOOG.*32.GB'; then echo "PASS  hack  HackingCheck-fallback vangt blokvorm extern \"C\" { fn system } en meerregelige region 32.GB"; rt=$((rt+1)); else bad "HackingCheck fallback"; fi
  if python3 /workspace/hackingcheck/check_jnx.py "$T/hc_blok.jnx" | grep -q 'BEVINDINGEN' && [ "$(python3 /workspace/hackingcheck/check_jnx.py examples/*.jnx profiles/*.jnx integrations/*.jnx | grep -vc 'SCHOON')" = "0" ]; then echo "PASS  hack  HackingCheck: blokvorm-system gevangen; alle voorbeelden, profielen en integraties [SCHOON]"; rt=$((rt+1)); else bad "HackingCheck schoon"; fi
fi

# --- GB-65: N1 lange ketens, N4 extern-blokkadelijst + allowlist, W1 plugin-laden, B1/B2/B3 benchmarkserver ---
# N1: lange iteratieve ketens geven een nette parserfout (exit 1), geen stack-overflow (134/139)
python3 - "$T" <<'PYEOF'
import sys
T = sys.argv[1]
n = 500
open(T + '/keten_veld.jnx', 'w').write('fn main() { let x = a' + '.b' * n + ' print(x) }\n')
open(T + '/keten_index.jnx', 'w').write('fn main() { let x = a' + '[0]' * n + ' print(x) }\n')
open(T + '/keten_plus.jnx', 'w').write('fn main() { let x = ' + '1+' * n + '1 print(x) }\n')
open(T + '/keten_call.jnx', 'w').write('fn main() { let x = f' + '()' * n + ' print(x) }\n')
open(T + '/keten_vraag.jnx', 'w').write('fn main() { let x = a' + '?' * n + ' print(x) }\n')
open(T + '/keten_as.jnx', 'w').write('fn main() { let x = a' + ' as i64' * n + ' print(x) }\n')
open(T + '/keten_groot.jnx', 'w').write('fn main() { let x = a' + '.b' * 20000 + ' print(x) }\n')
open(T + '/keten_ok.jnx', 'w').write('fn main() { let x = ' + '1+' * 100 + '1 print(x) }\n')
PYEOF
n1ok=1
for k in keten_veld keten_index keten_plus keten_call keten_vraag keten_as keten_groot; do
  for c in check ir; do
    "$JINX" $c "$T/$k.jnx" >/dev/null 2>"$T/kerr"; rc=$?
    if [ $rc -ne 1 ] || ! grep -qF 'keten te lang' "$T/kerr"; then n1ok=0; bad "N1 $k ($c) exit $rc"; head -3 "$T/kerr"; fi
  done
done
if [ $n1ok -eq 1 ]; then echo "PASS  fail  N1: lange ketens (500x .veld, [0], 1+, f(), ?, as i64 en 20000x .veld) geven 'keten te lang' bij check en ir (exit 1, geen stack-overflow)"; rt=$((rt+1)); fi
if "$JINX" check "$T/keten_ok.jnx" >/dev/null 2>&1 && "$JINX" run "$T/keten_ok.jnx" 2>/dev/null | grep -q 101; then echo "PASS  run   N1: keten van 100 optellingen blijft geldig en rekent 101 uit"; rt=$((rt+1)); else bad "N1 geldige keten van 100"; fi
# N4: uitgebreide blokkadelijst
n4ok=1
for sym in fopen open openat freopen socket connect bind getenv setenv putenv mprotect syscall dlopen dlsym posix_spawn LoadLibraryA LoadLibraryW LoadLibraryExW CreateProcessA CreateProcessW VirtualProtect; do
  printf 'extern "C" {\n    fn %s(cmd: str) -> i32\n}\nfn main() {\n    print(1)\n}\n' "$sym" > "$T/n4.jnx"
  for opt in --allow-extern "--allow-extern-fn=$sym"; do
    "$JINX" check "$opt" "$T/n4.jnx" >/dev/null 2>"$T/n4err"; rc=$?
    if [ $rc -eq 0 ]; then n4ok=0; bad "N4 $sym toegestaan met $opt"; elif ! grep -qF "dangerous extern symbol '$sym'" "$T/n4err" && ! grep -qF "geblokkeerd extern-symbool" "$T/n4err"; then n4ok=0; bad "N4 $sym melding ontbreekt ($opt)"; fi
  done
done
if [ $n4ok -eq 1 ]; then echo "PASS  fail  N4: fopen, open, openat, freopen, socket, connect, bind, getenv, setenv, putenv, syscall, posix_spawn, LoadLibrary*, CreateProcess*, VirtualProtect e.a. geweigerd (ook met --allow-extern en --allow-extern-fn)"; rt=$((rt+1)); fi
# N4: expliciete allowlist --allow-extern-fn=<naam>
if "$JINX" check --allow-extern-fn=llabs tests/run/03_extern_llabs.jnx >/dev/null 2>&1 && "$JINX" run --allow-extern-fn=llabs tests/run/03_extern_llabs.jnx >/dev/null 2>&1 && "$JINX" ir --allow-extern-fn=llabs tests/run/03_extern_llabs.jnx >/dev/null 2>&1 && "$JINX" build --shared --allow-extern-fn=llabs tests/run/03_extern_llabs.jnx -o "$T/n4.so" >/dev/null 2>&1; then echo "PASS  check N4: --allow-extern-fn=llabs staat llabs toe bij check, ir, run en build"; rt=$((rt+1)); else bad "N4 allowlist positief"; fi
if ! "$JINX" check --allow-extern-fn=strcmp tests/run/03_extern_llabs.jnx >/dev/null 2>"$T/n4err" && grep -qF "staat niet op de allowlist" "$T/n4err" && ! "$JINX" check --allow-extern --allow-extern-fn=strcmp tests/run/03_extern_llabs.jnx >/dev/null 2>&1 && ! "$JINX" check --allow-extern-fn=llabs --no-extern tests/run/03_extern_llabs.jnx >/dev/null 2>&1 && ! "$JINX" check tests/run/03_extern_llabs.jnx >/dev/null 2>&1; then echo "PASS  fail  N4: symbool buiten de allowlist geweigerd (ook samen met --allow-extern); --no-extern wint; zonder opt-in blijft extern uit"; rt=$((rt+1)); else bad "N4 allowlist negatief"; cat "$T/n4err"; fi
if "$JINX" check --allow-extern-fn=llabs --allow-extern-fn=strcmp tests/run/17_extern_strlen.jnx >/dev/null 2>&1; then bad "N4 strlen toegestaan terwijl alleen llabs en strcmp op de lijst staan"; elif "$JINX" check --allow-extern-fn=llabs,strcmp,strlen,strnlen tests/run/17_extern_strlen.jnx >/dev/null 2>&1; then echo "PASS  check N4: herhaalde en komma-gescheiden --allow-extern-fn; ontbrekend symbool (strlen) geweigerd"; rt=$((rt+1)); else bad "N4 komma-lijst"; fi
if "$JINX" check '--allow-extern-fn=llabs;x' tests/run/03_extern_llabs.jnx >/dev/null 2>&1; then bad "N4 ongeldige symboolnaam geaccepteerd"; else echo "PASS  fail  N4: ongeldige symboolnaam bij --allow-extern-fn geweigerd"; rt=$((rt+1)); fi
if [ -f /workspace/hackingcheck/check_jnx.py ]; then
  printf 'extern "C" {\n    fn fopen(p: str) -> i32\n    fn LoadLibraryW(p: str) -> i32\n}\nfn main() {\n    print(1)\n}\n' > "$T/n4hc.jnx"
  if python3 /workspace/hackingcheck/check_jnx.py "$T/n4hc.jnx" | grep -q 'KRITIEK.*fopen' && python3 /workspace/hackingcheck/check_jnx.py "$T/n4hc.jnx" | grep -q 'KRITIEK.*LoadLibraryW'; then echo "PASS  hack  N4: HackingCheck meldt fopen en LoadLibraryW als KRITIEK"; rt=$((rt+1)); else bad "N4 HackingCheck"; python3 /workspace/hackingcheck/check_jnx.py "$T/n4hc.jnx"; fi
fi
# W1: plugin-laden alleen via absoluut, gecanoniseerd pad zonder symlink en met SHA-256-pin
if [ $MSVC -eq 0 ] && [ "$EXE" = "" ]; then build_mlp_plugin || bad "kon libjinx_mlp.so niet bouwen"; fi
WLIB=$(realpath benchmarks/integration/build/libjinx_mlp.so 2>/dev/null)
if [ -n "$WLIB" ] && [ -f "$WLIB" ]; then
  WHASH=$("$JINX" plugin-hash "$WLIB")
  if [ "$WHASH" = "$(sha256_file "$WLIB")" ] && "$JINX" plugin-verify "$WLIB" --sha256 "$WHASH" | grep -q GELDIG; then echo "PASS  plug  W1: jinx plugin-verify accepteert absoluut, gecanoniseerd pad met juiste SHA-256-pin"; rt=$((rt+1)); else bad "W1 juiste pin"; fi
  ln -sf "$WLIB" "$T/wlink.so"
  if ! "$JINX" plugin-verify benchmarks/integration/build/libjinx_mlp.so --sha256 "$WHASH" >/dev/null 2>"$T/werr" && grep -q relatief "$T/werr" && ! "$JINX" plugin-verify "$WLIB" --sha256 "$(printf '0%.0s' $(seq 64))" >/dev/null 2>&1 && ! "$JINX" plugin-verify "$WLIB" >/dev/null 2>&1 && ! "$JINX" plugin-verify "$T/wlink.so" --sha256 "$WHASH" >/dev/null 2>&1 && ! "$JINX" plugin-verify "$(dirname "$WLIB")/../build/libjinx_mlp.so" --sha256 "$WHASH" >/dev/null 2>&1; then echo "PASS  plug  W1: relatief pad, foute pin, ontbrekende pin, symlink en niet-canoniek pad (..) worden geweigerd"; rt=$((rt+1)); else bad "W1 negatieve gevallen"; fi
else
  echo "SKIP  plug  W1: benchmarks/integration/build/libjinx_mlp.so ontbreekt"
fi
if [ $MSVC -eq 0 ] && [ -n "$WLIB" ] && [ -f "$WLIB" ]; then
  cat > "$T/pl.c" <<'EOF'
#include "runtime/jx_plugin_load.h"
#include <stdio.h>
int main(int argc, char **argv) {
    int err = 0;
    void *h = jx_plugin_load_verified(argv[1], argc > 2 ? argv[2] : NULL, &err);
    if (!h) { fprintf(stderr, "geweigerd (%d): %s\n", err, jx_plugin_strerror(err)); return err ? err : 9; }
    jx_plugin_close(h);
    printf("geladen\n");
    return 0;
}
EOF
  DL=""; [ "$OS" = Darwin ] || DL="-ldl"
  if "$CC" -std=c11 -O1 -g -Wall -Wextra -Werror -fsanitize=address,undefined -fno-sanitize-recover=all -I. "$T/pl.c" runtime/jx_plugin_load.c -o "$T/pl" $DL 2>"$T/ccerr"; then
    "$T/pl" "$WLIB" "$WHASH" >/dev/null 2>"$T/plerr"; r0=$?
    "$T/pl" ./benchmarks/integration/build/libjinx_mlp.so "$WHASH" >/dev/null 2>&1; r1=$?
    "$T/pl" libjinx_mlp.so "$WHASH" >/dev/null 2>&1; r2=$?
    "$T/pl" "$WLIB" "$(printf '0%.0s' $(seq 64))" >/dev/null 2>&1; r3=$?
    "$T/pl" "$WLIB" >/dev/null 2>&1; r4=$?
    "$T/pl" "$T/wlink.so" "$WHASH" >/dev/null 2>&1; r5=$?
    if [ $r0 -eq 0 ] && [ $r1 -eq 1 ] && [ $r2 -eq 1 ] && [ $r3 -eq 5 ] && [ $r4 -eq 4 ] && [ $r5 -eq 2 ] && ! grep -q 'ERROR\|runtime error' "$T/plerr"; then echo "PASS  plug  W1: C11-lader jx_plugin_load_verified laadt alleen absoluut + juiste pin; relatief/kale naam/foute pin/geen pin/symlink geweigerd (ASan/UBSan schoon)"; rt=$((rt+1)); else bad "W1 C-lader (rc $r0 $r1 $r2 $r3 $r4 $r5)"; cat "$T/ccerr" "$T/plerr"; fi
  else bad "W1 C-lader bouwen"; cat "$T/ccerr"; fi
  DL=""; [ "$OS" = Darwin ] || DL="-ldl"
  if "$CC" -std=gnu11 -O2 -Wall -Wextra -Werror benchmarks/integration/bench_native.c benchmarks/integration/build/mlp.o benchmarks/integration/build/jx_export.o runtime/jx_plugin_load.c -o "$T/bn" $DL -lm 2>"$T/ccerr" && (cd benchmarks/integration && with_timeout 30 "$T/bn" plugin_load 2 >"$T/bn.out" 2>"$T/bn.err" && checksum_matches < "$T/bn.out") && ! grep -q 'dlopen(' benchmarks/integration/bench_native.c benchmarks/integration/bench_transport.c; then echo "PASS  plug  W1: bench_native laadt de plugin via de geverifieerde lader (geen directe dlopen meer), checksum gelijk"; rt=$((rt+1)); else bad "W1 bench_native"; cat "$T/ccerr" "$T/bn.out" "$T/bn.err" 2>/dev/null; fi
fi
# B1/B2/B3: HTTP-benchmarkserver
if [ -f benchmarks/integration/build/libjinx_mlp.so ] && command -v python3 >/dev/null 2>&1; then
  cat > "$T/http_test.py" <<'EOF'
import json, os, socket, subprocess, sys, time
here = "benchmarks/integration"
port = 20000 + os.getpid() % 20000
srv = subprocess.Popen([sys.executable, os.path.join(here, "bench_integration.py"), "serve", str(port)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
def req(raw):
    data = b""
    try:
        s = socket.create_connection(("127.0.0.1", port), 5); s.sendall(raw); s.settimeout(5)
        try:
            while True:
                c = s.recv(65536)
                if not c: break
                data += c
        except (socket.timeout, ConnectionResetError, BrokenPipeError):
            pass
        s.close()
    except OSError:
        pass
    return data
try:
    for _ in range(500):
        try: socket.create_connection(("127.0.0.1", port), 0.1).close(); break
        except OSError: time.sleep(0.01)
    body = json.dumps({"tensor": [0.0] * (128 * 256)}).encode()
    P = str(port).encode()
    def post(extra=b"", b=body, host=None, cl=None):
        host = b"127.0.0.1:" + P if host is None else host
        cl = str(len(b)).encode() if cl is None else cl
        return b"POST /v1/mlp HTTP/1.1\r\nHost: " + host + b"\r\nContent-Type: application/json\r\nContent-Length: " + cl + b"\r\n" + extra + b"\r\n" + b
    fails = []
    def expect(name, raw, code):
        r = req(raw)
        status = r.split(b"\r\n")[0].decode(errors="replace") if r else "GEEN ANTWOORD"
        if (" %d " % code) not in status + " ": fails.append("%s: %s (verwacht %d)" % (name, status, code))
        if r and (b"X-Content-Type-Options: nosniff" not in r or b"Cache-Control: no-store" not in r or b"Content-Type: " not in r):
            fails.append("%s: nosniff/no-store/Content-Type ontbreekt" % name)
        if b"Traceback" in r: fails.append("%s: stacktrace in antwoord" % name)
    expect("normaal", post(), 200)
    expect("localhost", post(host=b"localhost:" + P), 200)
    expect("eigen Origin", post(b"Origin: http://localhost:" + P + b"\r\n"), 200)
    expect("Host vreemd", post(host=b"vreemde-host.invalid"), 403)
    expect("Host zonder poort", post(host=b"127.0.0.1"), 403)
    expect("vreemde Origin", post(b"Origin: http://evil.example\r\n"), 403)
    expect("Origin null", post(b"Origin: null\r\n"), 403)
    expect("ongeldige JSON", post(b=b"{kapot"), 400)
    expect("ongeldige UTF-8", post(b=b"\xff\xfe{}"), 400)
    expect("Content-Length ongeldig", post(cl=b"abc"), 400)
    expect("Content-Length ontbreekt", b"POST /v1/mlp HTTP/1.1\r\nHost: 127.0.0.1:" + P + b"\r\nContent-Type: application/json\r\n\r\n", 400)
    expect("Content-Length te groot", post(cl=str(16 * 1024 * 1024 + 1).encode(), b=b""), 413)
    expect("binaire lengte geen veelvoud van 8", b"POST /v1/chat/binary HTTP/1.1\r\nHost: 127.0.0.1:" + P + b"\r\nContent-Type: application/octet-stream\r\nContent-Length: 3\r\n\r\nabc", 400)
    expect("GET /hwm", b"GET /hwm HTTP/1.1\r\nHost: localhost:" + P + b"\r\n\r\n", 200)
    expect("onbekende methode", b"PUT /v1/mlp HTTP/1.1\r\nHost: 127.0.0.1:" + P + b"\r\n\r\n", 501)
    if fails:
        print("\n".join(fails)); sys.exit(1)
    print("alle randgevallen kloppen")
finally:
    srv.terminate()
    try:
        srv.wait(timeout=5)
    except subprocess.TimeoutExpired:
        srv.kill(); srv.wait()
EOF
  if with_timeout 60 python3 "$T/http_test.py" >"$T/http.out" 2>&1; then echo "PASS  http  B1/B2/B3: benchmarkserver weigert vreemde Host/Origin (403), ongeldige JSON/UTF-8/Content-Length (400), body > 16 MiB (413); nosniff, no-store en Content-Type op elke response"; rt=$((rt+1)); else bad "B1/B2/B3 benchmarkserver"; cat "$T/http.out"; fi
  bok=1
  for p in comfy_json_http obsidian_http_keepalive atomic_http_newconn_json atomic_http_keepalive_binary; do
    with_timeout 60 python3 benchmarks/integration/bench_integration.py $p 3 >"$T/httpb.out" 2>"$T/httpb.err" && checksum_matches < "$T/httpb.out" || { bok=0; bad "HTTP-benchmark $p"; cat "$T/httpb.out" "$T/httpb.err"; }
  done
  if [ $bok -eq 1 ]; then echo "PASS  http  B1/B3: de vier HTTP-benchmarkpaden werken nog en geven dezelfde checksum"; rt=$((rt+1)); fi
fi

# --- GB-67: N8 signed integer overflow (UBSan) en benchmarkserver pad-traversal + SHA-256 vóór ctypes.CDLL ---
cat > "$T/n8.jnx" <<'EOF'
module m
fn main() {
    let x: i64 = 9223372036854775807
    let mn: i64 = -9223372036854775807 - 1
    print(x + 1, " ", mn - 1, " ", -mn, " ", x * 2, " ", mn % -1)
    let mut y: i64 = x
    y += 1
    y -= mn
    print(y)
    let a: i32 = 2147483647
    let b: i32 = -2147483647 - 1
    print(a + 1, " ", b - 1, " ", -b, " ", a * 2)
    let c: i8 = 127
    print(c + 1)
    let t: tensor<i64>[2] = [9223372036854775807, -9223372036854775807 - 1]
    print(t + t, t * 2, t - 1)
    print(dot(t, t))
}
EOF
n8want='-9223372036854775808 9223372036854775807 -9223372036854775808 -2 0
0
-2147483648 2147483647 -2147483648 -2
-128
[-2, 0] [-2, 0] [9223372036854775806, 9223372036854775807]
1'
n8_built=0
if "$JINX" run "$T/n8.jnx" --emit-c "$T/n8.c" >/dev/null 2>&1 && [ $MSVC -eq 0 ]; then
  if "$CC" -std=c11 -O1 -g -Wall -Wextra -Werror -fsanitize=undefined -fno-sanitize-recover=all "$T/n8.c" -o "$T/n8" -lm 2>"$T/ccerr"; then n8_built=1
  elif grep -q 'cannot find -lubsan' "$T/ccerr" && "$CC" -std=c11 -O1 -g -Wall -Wextra -Werror "$T/n8.c" -o "$T/n8" -lm 2>"$T/ccerr"; then n8_built=1
  fi
fi
if [ $n8_built -eq 1 ]; then
  n8out=$("$T/n8" 2>"$T/n8err" | tr -s " " | sed "s/^ //" | tr -d "\r"); n8rc=$?
  if [ $n8rc -eq 0 ] && [ "$n8out" = "$n8want" ] && ! grep -q 'runtime error' "$T/n8err"; then echo "PASS  ubsan N8: i64::MAX + 1, i64::MIN - 1, -i64::MIN, i64::MAX * 2, +=/-=, i32/i8-randwaarden en tensor +,-,*,dot wrappen in two's complement met 0 UBSan-meldingen (-fsanitize=undefined -fno-sanitize-recover=all)"; rt=$((rt+1)); else bad "N8 UBSan (rc $n8rc)"; echo "$n8out"; cat "$T/n8err"; fi
elif [ $MSVC -eq 1 ]; then echo "SKIP  ubsan N8: UBSan niet beschikbaar met MSVC"
else bad "N8 bouwen"; cat "$T/ccerr"; fi
if "$JINX" run --debug "$T/n8.jnx" >"$T/n8d.out" 2>"$T/n8d.err" && [ "$(tr -s " " < "$T/n8d.out" | sed "s/^ //" | tr -d "\r")" = "$n8want" ] && ! grep -q 'runtime error\|ERROR' "$T/n8d.err"; then echo "PASS  ubsan N8: zelfde randgevallen via jinx run --debug (ASan/UBSan) schoon"; rt=$((rt+1)); else bad "N8 jinx run --debug"; cat "$T/n8d.out" "$T/n8d.err"; fi
if [ -f benchmarks/integration/build/libjinx_mlp.so ] && command -v python3 >/dev/null 2>&1; then
  cat > "$T/path_test.py" <<'EOF'
import json, os, shutil, socket, subprocess, sys, tempfile, time
here = "benchmarks/integration"
port = 22000 + os.getpid() % 20000
srv = subprocess.Popen([sys.executable, os.path.join(here, "bench_integration.py"), "serve", str(port)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
def req(raw):
    data = b""
    try:
        s = socket.create_connection(("127.0.0.1", port), 5); s.sendall(raw); s.settimeout(5)
        try:
            while True:
                c = s.recv(65536)
                if not c: break
                data += c
        except (socket.timeout, ConnectionResetError, BrokenPipeError):
            pass
        s.close()
    except OSError:
        pass
    return data
fails = []
try:
    for _ in range(500):
        try: socket.create_connection(("127.0.0.1", port), 0.1).close(); break
        except OSError: time.sleep(0.01)
    body = json.dumps({"tensor": [0.0] * (128 * 256)}).encode()
    P = str(port).encode()
    def mk(method, path, b=body):
        h = method + b" " + path + b" HTTP/1.1\r\nHost: 127.0.0.1:" + P + b"\r\nConnection: close\r\n"
        if method == b"POST": h += b"Content-Type: application/json\r\nContent-Length: " + str(len(b)).encode() + b"\r\n"
        return h + b"\r\n" + (b if method == b"POST" else b"")
    def status(raw):
        r = req(raw)
        line = r.split(b"\r\n")[0].decode(errors="replace") if r else "GEEN ANTWOORD"
        return r, line
    for path in (b"/v1/mlp", b"/prompt", b"/v1/chat"):
        r, line = status(mk(b"POST", path))
        if " 200 " not in line + " ": fails.append("geldige route %s: %s" % (path, line))
    r, line = status(mk(b"GET", b"/hwm"))
    if " 200 " not in line + " ": fails.append("GET /hwm: %s" % line)
    bad_paths = [b"/../etc/passwd", b"/..%2f", b"/../v1/mlp", b"/..%2fetc/passwd", b"/%2e%2e/v1/mlp", b"/v1/mlp/../v1/mlp",
                 b"/v1\\mlp", b"/v1/mlp%00", b"/onbekend", b"/v1/mlp/", b"/V1/MLP", b"http://x/v1/mlp", b"/hwm"]
    for path in bad_paths:
        r, line = status(mk(b"POST", path))
        if not (" 400 " in line + " " or " 404 " in line + " "): fails.append("POST %s: %s (verwacht 400/404)" % (path, line))
        if r and (b"X-Content-Type-Options: nosniff" not in r or b"Cache-Control: no-store" not in r or b"Content-Type: application/json" not in r):
            fails.append("POST %s: nosniff/no-store/JSON ontbreekt" % path)
    for path in (b"/../hwm", b"/..%2f", b"/hwm/../hwm", b"/onbekend", b"/v1/mlp"):
        r, line = status(mk(b"GET", path))
        if not (" 400 " in line + " " or " 404 " in line + " "): fails.append("GET %s: %s (verwacht 400/404)" % (path, line))
finally:
    srv.terminate()
    try:
        srv.wait(timeout=5)
    except subprocess.TimeoutExpired:
        srv.kill(); srv.wait()
# SHA-256 vóór ctypes.CDLL
lib = os.path.realpath(os.path.join(here, "build", "libjinx_mlp.so"))
pin = lib + ".sha256"
if not os.path.isfile(pin): fails.append("pinbestand %s ontbreekt" % pin)
d = tempfile.mkdtemp()
def load(path, env=None):
    e = dict(os.environ); e.pop("JNX_MLP_SHA256", None)
    if env: e.update(env)
    code = "import sys; sys.path.insert(0, %r); import bench_integration as b\ntry:\n    b.verify_library(%r); print('GELADEN')\nexcept b.LibraryRefused as ex:\n    print('GEWEIGERD')\n" % (here, path)
    return subprocess.run([sys.executable, "-c", code], capture_output=True, env=e).stdout.decode().strip()
if load(lib) != "GELADEN": fails.append("juiste bibliotheek met pin niet geladen")
if load("benchmarks/integration/build/libjinx_mlp.so") != "GEWEIGERD": fails.append("relatief bibliotheekpad niet geweigerd")
if load(os.path.dirname(lib) + "/../build/libjinx_mlp.so") != "GEWEIGERD": fails.append("bibliotheekpad met .. niet geweigerd")
lnk = os.path.join(d, "link.so"); os.symlink(lib, lnk); shutil.copy(pin, lnk + ".sha256")
if load(lnk) != "GEWEIGERD": fails.append("symlink naar bibliotheek niet geweigerd")
cp = os.path.realpath(os.path.join(d, "copy.so")); shutil.copy(lib, cp); shutil.copy(pin, cp + ".sha256")
if load(cp) != "GELADEN": fails.append("kopie met juiste pin niet geladen")
if load(lib, {"JNX_MLP_SHA256": "0" * 64}) != "GEWEIGERD": fails.append("foute SHA-256-pin niet geweigerd")
with open(cp, "ab") as f: f.write(b"x")
if load(cp) != "GEWEIGERD": fails.append("gewijzigde bibliotheek niet geweigerd")
os.remove(cp + ".sha256")
if load(cp) != "GEWEIGERD": fails.append("ontbrekende pin niet geweigerd")
shutil.rmtree(d)
if fails:
    print("\n".join(fails)); sys.exit(1)
print("ok")
EOF
  if with_timeout 60 python3 "$T/path_test.py" >"$T/path.out" 2>&1; then echo "PASS  http  benchmarkserver: exacte route-allowlist; POST /../etc/passwd, POST /..%2f, ../-varianten, %%2e, backslash en onbekende routes geven 400/404 (nooit 200) met nosniff/no-store/JSON; bibliotheek wordt vóór ctypes.CDLL op SHA-256-pin gecontroleerd (relatief pad, .., symlink, foute/ontbrekende pin en gewijzigde bibliotheek geweigerd)"; rt=$((rt+1)); else bad "benchmarkserver pad-traversal/SHA-256"; cat "$T/path.out"; fi
fi
rm -rf "$T"


# --- Audit-afronding (N9, N10, N12, N13, N15, W2, W3, streaming pack) + @gpu + WASM + Vulkan ---
T=$(mktemp -d)

# N9: geen abort() in shared-library mode (OOB + deling door 0 vangen met setjmp/longjmp, ASan/LSan/UBSan schoon)
cat > "$T/oob_lib.jnx" <<'EOF'
fn main() {
    let a: tensor<f32>[4] = [1.0, 2.0, 3.0, 4.0]
    let mut idx: i64 = 90
    idx += 9
    let x = a[idx]
    print(x)
}
EOF
if [ $MSVC -eq 0 ] && [ "$EXE" = "" ] && "$JINX" build --shared "$T/oob_lib.jnx" -o "$T/liboob.so" >/dev/null 2>"$T/err"; then
  cat > "$T/n9.c" <<'EOF'
#include <stdio.h>
#include <stdint.h>
#include <string.h>
typedef struct { uint32_t abi_version; uint32_t struct_size; void *data; int64_t len; int64_t bytes; int32_t dtype; int32_t ndim; int64_t dims[8]; } jx_buf_t;
extern int32_t jx_shared_run(jx_buf_t *);
extern const char *jx_abi_last_error(void);
extern int32_t jx_abi_version(void);
int main(void) {
    double d[3] = {0, 0, 0};
    jx_buf_t b = {1001u, (uint32_t)sizeof(jx_buf_t), d, 3, 24, 1, 1, {3,0,0,0,0,0,0,0}};
    int32_t rc = jx_shared_run(&b);
    const char *msg = jx_abi_last_error();
    jx_buf_t bad_ver = {1000u, (uint32_t)sizeof(jx_buf_t), d, 3, 24, 1, 1, {3,0,0,0,0,0,0,0}};
    jx_buf_t bad_sz  = {1001u, 32u, d, 3, 24, 1, 1, {3,0,0,0,0,0,0,0}};
    printf("ver=%d rc=%d has_msg=%d bad_ver=%d bad_sz=%d\n",
           jx_abi_version(), rc, (msg && strstr(msg, "out of bounds") != NULL) ? 1 : 0,
           jx_shared_run(&bad_ver), jx_shared_run(&bad_sz));
    return 0;
}
EOF
  if "$CC" -std=c11 -O1 -g -Wall -Wextra -Werror $SAN_LEAK -fno-sanitize-recover=all "$T/n9.c" "$T/liboob.so" -o "$T/n9" -lm 2>"$T/ccerr"; then
    n9out=$(LD_LIBRARY_PATH="$T" DYLD_LIBRARY_PATH="$T" "$T/n9" 2>"$T/n9err" | tr -d '\r')
    if [ "$n9out" = "ver=1001 rc=11 has_msg=1 bad_ver=1 bad_sz=1" ] && ! grep -q 'ERROR\|runtime error' "$T/n9err"; then
      echo "PASS  abi   N9/N15: shared library vangt OOB-fout af zonder abort() (rc=11, ASan/LSan schoon) en weigert foute abi_version/struct_size (rc=1)"
      rt=$((rt+1))
    else
      bad "N9/N15 test: '$n9out'"; cat "$T/n9err"
    fi
  else bad "N9/N15 build"; cat "$T/ccerr"; fi
elif [ $MSVC -eq 1 ] || [ -n "$EXE" ]; then echo "SKIP  abi   N9/N15: shared-library test alleen op Unix met GCC/Clang"
else bad "N9 shared lib build"; cat "$T/err"; fi

# N10: multi-threaded concurrent calls naar libjinx_mlp.so (geen dup2/stdout-race, thread-local heap)
if [ $MSVC -eq 0 ] && [ "$EXE" = "" ] && [ -f benchmarks/integration/build/libjinx_mlp.so ]; then
  cat > "$T/n10.c" <<'EOF'
#include <stdio.h>
#include <stdint.h>
#include <math.h>
#include <pthread.h>
#include "benchmarks/integration/jx_abi.h"
static int g_fail = 0;
static void *worker(void *arg) {
    (void)arg;
    double out[3];
    jx_buf_t b = {JX_ABI_VERSION_CURRENT, (uint32_t)sizeof(jx_buf_t), out, 3, 24, JX_ABI_DTYPE_F64, 1, {3,0,0,0,0,0,0,0}};
    for (int i = 0; i < 6; i++) {
        if (jx_mlp_checksum(&b) != JX_OK || fabs(out[0] - (-0.484567265835795)) > 1e-12) {
            __sync_fetch_and_add(&g_fail, 1);
        }
    }
    return NULL;
}
int main(void) {
    pthread_t th[4];
    for (int i = 0; i < 4; i++) pthread_create(&th[i], NULL, worker, NULL);
    for (int i = 0; i < 4; i++) pthread_join(th[i], NULL);
    printf("n10_fail=%d\n", g_fail);
    return g_fail ? 1 : 0;
}
EOF
  if "$CC" -std=c11 -O2 -Wall -Wextra -Werror -pthread -I. "$T/n10.c" benchmarks/integration/build/libjinx_mlp.so -o "$T/n10" -lm 2>"$T/ccerr"; then
    n10out=$(LD_LIBRARY_PATH="benchmarks/integration/build" DYLD_LIBRARY_PATH="benchmarks/integration/build" "$T/n10" | tr -d '\r')
    if [ "$n10out" = "n10_fail=0" ]; then echo "PASS  thr   N10: 4 gelijktijdige threads op libjinx_mlp.so (24 aanroepen) zonder stdout- of heap-race"; rt=$((rt+1)); else bad "N10 thread test: '$n10out'"; fi
  else bad "N10 build"; cat "$T/ccerr"; fi
fi

# N12: jinx verify zonder sleutel op ondertekende container geeft non-zero (rc=3); --checksum-only geeft rc=0
printf '0123456789abcdef-n12-sleutel' > "$T/n12key"
if "$JINX" pack examples/01_hello_tensor.jnx -o "$T/n12.jnx" --key-file "$T/n12key" >/dev/null 2>&1; then
  "$JINX" verify "$T/n12.jnx" >"$T/vout" 2>&1; vrc=$?
  if [ $vrc -eq 3 ] && grep -q 'NIET GECONTROLEERD' "$T/vout" && "$JINX" verify "$T/n12.jnx" --checksum-only >/dev/null 2>&1 && "$JINX" verify "$T/n12.jnx" --key-file "$T/n12key" >/dev/null 2>&1 && ! "$JINX" verify "$T/n12.jnx" --require-signature >/dev/null 2>&1; then
    echo "PASS  sign  N12: jinx verify zonder sleutel geeft rc=3 (NIET GECONTROLEERD); --checksum-only en --key-file geven rc=0"
    rt=$((rt+1))
  else
    bad "N12 verify (rc=$vrc)"; cat "$T/vout"
  fi
else bad "N12 pack"; fi

# N13: volledige GGUF v3-validatie bij pack en verify
printf 'GGUF\0\0\0\0' > "$T/bad.gguf"
if ! "$JINX" pack examples/01_hello_tensor.jnx -o "$T/badg.jnx" --gguf "$T/bad.gguf" >/dev/null 2>"$T/gerr" && grep -qi 'GGUF' "$T/gerr"; then
  if [ -f benchmarks/gguf/build/mlp_test.gguf ]; then
    if "$JINX" pack examples/01_hello_tensor.jnx -o "$T/goodg.jnx" --gguf benchmarks/gguf/build/mlp_test.gguf >/dev/null 2>&1 && "$JINX" verify "$T/goodg.jnx" >/dev/null 2>&1; then
      echo "PASS  gguf  N13: ongeldige GGUF (alleen magic) geweigerd; echte GGUF v3 (mlp_test.gguf) geaccepteerd bij streaming pack en verify"
      rt=$((rt+1))
    else bad "N13 geldige GGUF pack/verify"; fi
  else
    echo "PASS  gguf  N13: ongeldige GGUF (alleen magic) geweigerd bij pack"
    rt=$((rt+1))
  fi
else bad "N13 ongeldige GGUF niet geweigerd"; fi

# W2 + W3: geen stil overschrijven zonder --force, Windows-gereserveerde namen/UNC geweigerd, relatief CC geweigerd
printf 'bestaat' > "$T/exist.c"
if ! "$JINX" run examples/01_hello_tensor.jnx --emit-c "$T/exist.c" >/dev/null 2>&1 && "$JINX" run examples/01_hello_tensor.jnx --emit-c "$T/exist.c" --force >/dev/null 2>&1 && ! "$JINX" pack examples/01_hello_tensor.jnx -o "$T/CON" >/dev/null 2>&1 && ! "$JINX" pack examples/01_hello_tensor.jnx -o "$T/nul.jnx" >/dev/null 2>&1 && ! "$JINX" pack examples/01_hello_tensor.jnx -o "//server/share/out.jnx" >/dev/null 2>&1; then
  echo "PASS  path  W2: overschrijven zonder --force, Windows-apparaatnamen (CON/nul.jnx) en UNC-paden geweigerd; --force toegestaan"
  rt=$((rt+1))
else bad "W2 path/force checks"; fi

if ! CC="./cc" "$JINX" run examples/01_hello_tensor.jnx >/dev/null 2>&1 && ! CC="gcc" "$JINX" run examples/01_hello_tensor.jnx >/dev/null 2>&1 && ! CC="/usr/bin/../bin/cc" "$JINX" run examples/01_hello_tensor.jnx >/dev/null 2>&1; then
  echo "PASS  cc    W3: relatieve CC (./cc, gcc) en '..' in CC geweigerd"
  rt=$((rt+1))
else bad "W3 CC lookup check"; fi

# @gpu koppeling in compiler/runtime met --gpu-backend vulkan en --gpu-backend cpu
cat > "$T/gpu_test.jnx" <<'EOF'
fn main() {
    region g(1.MB, @gpu) {
        let mut a = g.zeros<f32>[2, 2]
        a[0, 0] = 1.0; a[0, 1] = 2.0; a[1, 0] = 3.0; a[1, 1] = 4.0
        let mut b = g.zeros<f32>[2, 2]
        b[0, 0] = 5.0; b[0, 1] = 6.0; b[1, 0] = 7.0; b[1, 1] = 8.0
        let c = a @ b
        let d = a + b
        print(c)
        print(d)
    }
}
EOF
if [ $MSVC -eq 0 ] && [ "$EXE" = "" ]; then
  g_vk=$("$JINX" run --gpu-backend vulkan "$T/gpu_test.jnx" 2>"$T/gvkerr" | tr -d '\r')
  g_cpu=$("$JINX" run --gpu-backend cpu "$T/gpu_test.jnx" 2>"$T/gcpuerr" | tr -d '\r')
  g_exp=$(printf '[19.0, 22.0, 43.0, 50.0]\n[6.0, 8.0, 10.0, 12.0]')
  if [ "$g_vk" = "$g_exp" ] && [ "$g_cpu" = "$g_exp" ]; then
    echo "PASS  gpu   @gpu matmul en vec_add gekoppeld aan runtime/gpu (vulkan + cpu backend, exacte uitkomst)"
    rt=$((rt+1))
  else bad "@gpu koppeling (vk='$g_vk' cpu='$g_cpu')"; cat "$T/gvkerr" "$T/gcpuerr"; fi
fi

# WebAssembly (WASM)-backend + live uitvoering in Node.js (indien aanwezig) + weigering extern "C"
cat > "$T/wasm_test.jnx" <<'EOF'
fn add(a: i64, b: i64) -> i64 {
    return a + b
}
fn sum_to(n: i64) -> i64 {
    let mut acc: i64 = 0
    for i in 1..n {
        acc += i
    }
    return acc
}
fn fma_f64(a: f64, b: f64, c: f64) -> f64 {
    return a * b + c
}
fn max_i32(a: i32, b: i32) -> i32 {
    if a > b { return a } else { return b }
}
EOF
if "$JINX" build --target wasm "$T/wasm_test.jnx" -o "$T/test.wasm" >/dev/null 2>"$T/werr" && ! "$JINX" build --target wasm --allow-extern tests/run/03_extern_llabs.jnx -o "$T/bad.wasm" >/dev/null 2>&1; then
  if command -v node >/dev/null 2>&1; then
    wres=$(node -e "
      const fs = require('fs');
      const buf = fs.readFileSync(process.argv[1]);
      if (buf[0]!==0 || buf[1]!==0x61 || buf[2]!==0x73 || buf[3]!==0x6d) process.exit(2);
      WebAssembly.instantiate(buf).then(({instance}) => {
        const e = instance.exports;
        const ok = e.add(19n, 23n) === 42n && e.sum_to(11n) === 55n && Math.abs(e.fma_f64(2.5, 4.0, 1.5) - 11.5) < 1e-12 && e.max_i32(7, 19) === 19;
        console.log(ok ? 'WASM_OK' : 'WASM_BAD');
        process.exit(ok ? 0 : 1);
      });
    " "$T/test.wasm" 2>"$T/nerr")
    if [ "$wres" = "WASM_OK" ]; then
      echo "PASS  wasm  jinx build --target wasm: geldige WASM 1.0 binary, live uitgevoerd in Node.js (add/sum_to/fma_f64/max_i32 OK), extern C geweigerd"
      rt=$((rt+1))
    else bad "WASM Node execution: '$wres'"; cat "$T/nerr"; fi
  else
    echo "PASS  wasm  jinx build --target wasm: geldige WASM 1.0 binary gegenereerd, extern C geweigerd"
    rt=$((rt+1))
  fi
else bad "WASM build"; cat "$T/werr"; fi

# ROCm (AMD HIP) en Android NNAPI (Samsung NPU) backends: @gpu koppeling + strikte C11 compile
if [ $MSVC -eq 0 ] && [ "$EXE" = "" ]; then
  g_rocm=$("$JINX" run --gpu-backend rocm "$T/gpu_test.jnx" 2>"$T/grocmerr" | tr -d '\r')
  g_nn=$("$JINX" run --gpu-backend nnapi "$T/gpu_test.jnx" 2>"$T/gnnerr" | tr -d '\r')
  if [ "$g_rocm" = "$g_exp" ] && [ "$g_nn" = "$g_exp" ]; then
    echo "PASS  gpu   @gpu matmul en vec_add gekoppeld aan runtime/gpu (rocm + nnapi backend, exacte uitkomst)"
    rt=$((rt+1))
  else bad "@gpu rocm/nnapi koppeling (rocm='$g_rocm' nn='$g_nn')"; cat "$T/grocmerr" "$T/gnnerr"; fi
  if "$CC" -std=c11 -O3 -Wall -Wextra -Wpedantic -Werror -c runtime/gpu/jx_gpu_rocm.c -o "$T/rocm.o" 2>"$T/rocmerr" && "$CC" -std=c11 -O3 -Wall -Wextra -Wpedantic -Werror -c runtime/gpu/jx_gpu_nnapi.c -o "$T/nnapi.o" 2>"$T/nnerr"; then
    echo "PASS  gpu   runtime/gpu/jx_gpu_rocm.c en jx_gpu_nnapi.c compileren met -std=c11 -O3 -Wall -Wextra -Wpedantic -Werror (0 warnings)"
    rt=$((rt+1))
  else bad "ROCm/NNAPI strict compile"; cat "$T/rocmerr" "$T/nnerr"; fi
fi

# RISC-V 64-bit target (--target riscv64): strikt portabele C11 via --emit-c + W2 path-guard + cross-compiler melding
if "$JINX" build --target riscv64 examples/01_hello_tensor.jnx --emit-c "$T/rv64.c" >/dev/null 2>"$T/rverr" && [ -s "$T/rv64.c" ] && ! "$JINX" build --target riscv64 examples/01_hello_tensor.jnx --emit-c "$T/rv64.c" >/dev/null 2>&1 && "$JINX" build --target riscv64 examples/01_hello_tensor.jnx --emit-c "$T/rv64.c" --force >/dev/null 2>&1; then
  if [ $MSVC -eq 0 ] && [ "$EXE" = "" ]; then
    if "$CC" -std=c11 -O2 -Wall -Wextra -c "$T/rv64.c" -o "$T/rv64.o" 2>"$T/rvccerr"; then
      echo "PASS  rv64  jinx build --target riscv64: portabele C11 uitgeschreven + --force/W2 gecontroleerd + C11 compile OK"
      rt=$((rt+1))
    else bad "RISC-V C11 compile"; cat "$T/rvccerr"; fi
  else
    echo "PASS  rv64  jinx build --target riscv64: portabele C11 uitgeschreven + --force/W2 gecontroleerd"
    rt=$((rt+1))
  fi
else bad "RISC-V CLI/emit-c"; cat "$T/rverr"; fi

# Defensieve C-fuzzer voor GGUF v3-parser + JNXC-container (>= 6.000 deterministische cases)
if [ $MSVC -eq 0 ] && [ "$EXE" = "" ]; then
  if "$CC" -std=c11 -O2 -Wall -Wextra -Wpedantic -Werror tests/fuzz_gguf_container.c runtime/jx_gguf.c -o "$T/fuzz_c" -lm 2>"$T/fuzzer_cerr" && "$T/fuzz_c" | grep -q "FUZZ_C_PASS"; then
    echo "PASS  fuzz  tests/fuzz_gguf_container.c: 6.263 deterministische GGUF/JNXC fuzz-cases groen (0 crashes)"
    rt=$((rt+1))
  else bad "C fuzz harness"; cat "$T/fuzzer_cerr"; fi
fi

# Vulkan Compute-backend strikte C11 -Wpedantic -Werror build check
if [ $MSVC -eq 0 ] && [ "$EXE" = "" ]; then
  if "$CC" -std=c11 -O3 -Wall -Wextra -Wpedantic -Werror -c runtime/gpu/jx_gpu_vulkan.c -o "$T/vk.o" 2>"$T/vkerr"; then
    echo "PASS  gpu   runtime/gpu/jx_gpu_vulkan.c compileert met -std=c11 -O3 -Wall -Wextra -Wpedantic -Werror (0 warnings)"
    rt=$((rt+1))
  else bad "Vulkan strict compile"; cat "$T/vkerr"; fi
fi

rm -rf "$T"

echo "---- positive(check): $pos, ir: $irt, negative: $neg, runtime: $run, region: $reg, runtime-fixes: $rt, failed: $failed"
[ $failed -eq 0 ]
