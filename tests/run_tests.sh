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

for f in examples/*.jnx; do
  if "$JINX" check "$f" >/dev/null 2>&1; then echo "PASS  check $f"; pos=$((pos+1)); else bad "check $f"; "$JINX" check "$f"; fi
done
for f in examples/*.jnx; do
  if "$JINX" ir "$f" >/dev/null 2>&1; then echo "PASS  ir    $f"; irt=$((irt+1)); else bad "ir $f"; fi
done
if "$JINX" ir examples/02_mlp_fusion.jnx 2>/dev/null | grep -q 'FusedKernel swiglu {'; then echo "PASS  ir    examples/02_mlp_fusion.jnx contains FusedKernel"; irt=$((irt+1)); else bad "FusedKernel missing in 02 IR"; fi

for f in tests/fail/*.jnx; do
  name=$(basename "$f" .jnx)
  "$JINX" check "$f" >/dev/null 2>"$T/checkerr"; rc=$?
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
  out=$("$JINX" ir "$file" 2>&1) || { bad "ir $file"; return; }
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
c_out=$("$JINX" run tests/ir/early_return_region.jnx --emit-c "$T/early-return.c" 2>/dev/null | tr -d '\r'); rc=$?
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
  out=$("$JINX" run "$1" --emit-c "$T/$(basename "$1").c" 2>"$T/err" | tr -d '\r'); rc=$?
  if [ $rc -eq 0 ] && [ "$out" = "$2" ]; then echo "PASS  run   $1"; rt=$((rt+1)); else bad "run $1 (exit $rc)"; echo "$out"; cat "$T/err"; fi
}
# run_abort <file> <expected stderr substring>  (program must abort with non-zero exit)
run_abort() {
  local out rc
  "$JINX" run "$1" >"$T/abortout" 2>"$T/aborterr"; rc=$?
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
run_ok examples/03_attention.jnx "$(printf 'KV-cache klaar op positie 0\nattention = [1.0, 2.0, 2.0, 3.0, 5.0, 6.0, 6.0, 7.0]')"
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
if [ $MSVC -eq 0 ] && "$CC" -std=c11 -fsanitize=address,leak "$T/sanprobe.c" -o "$T/sanprobe" >/dev/null 2>&1; then
  for f in examples/01_hello_tensor.jnx examples/02_mlp_fusion.jnx examples/03_attention.jnx examples/05_streaming_pipeline.jnx tests/ir/early_return_region.jnx tests/run/*.jnx; do
    case "$f" in *oob_runtime*|*negative_runtime*|*div_zero*|*mod_zero*|*div_overflow*|*nd_index_oob*) continue;; esac
    "$JINX" run "$f" --emit-c "$T/san.c" >/dev/null 2>&1
    if ! cbuild "$T/san" "$T/san.c" -std=c11 -O1 -g -fsanitize=address,leak,undefined -fno-sanitize-recover=all 2>"$T/ccerr"; then san_ok=0; bad "sanitizer build $f"; cat "$T/ccerr"; continue; fi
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
  "$JINX" run "$f" --emit-c "$T/strict.c" >/dev/null 2>&1 || continue   # abort tests still emit C
  if ! cbuild "$T/strict" "$T/strict.c" -std=c11 -O2 -Wall -Wextra -Werror 2>"$T/ccerr"; then strict_ok=0; bad "cc -std=c11 -Wall -Wextra -Werror $f"; cat "$T/ccerr"; fi
done
if [ $strict_ok -eq 1 ]; then echo "PASS  c11   all generated C compiles with -std=c11 -Wall -Wextra -Werror"; rt=$((rt+1)); fi
if grep -q '__attribute__' src/runtime.c; then bad "runtime.c contains GCC-specific __attribute__"; else echo "PASS  c11   src/runtime.c has no GCC/Clang-specific attributes (MSVC portable)"; rt=$((rt+1)); fi

# heap-tensor leak check: 1,000,000 iterations allocating temporaries + returned heap tensors
run_ok tests/run/04_heap_leak_loop.jnx "$(printf '3e+06 [6.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0]')"
"$JINX" run tests/run/04_heap_leak_loop.jnx --emit-c "$T/leak.c" >/dev/null 2>&1
if [ $MSVC -eq 0 ] && cbuild "$T/leak" "$T/leak.c" -std=c11 -O1 -g -fsanitize=address,leak 2>/dev/null; then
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
rm -rf "$T"

out=$("$JINX" run examples/01_hello_tensor.jnx 2>&1 | tr -d '\r'); rc=$?
expected=$(printf 'score = 300.0\nc = [11.0, 22.0, 33.0, 44.0]')
if [ $rc -eq 0 ] && [ "$out" = "$expected" ]; then echo "PASS  run   examples/01_hello_tensor.jnx (exact output)"; run=$((run+1)); else bad "run examples/01_hello_tensor.jnx (exit $rc)"; echo "$out"; fi

echo "---- positive(check): $pos, ir: $irt, negative: $neg, runtime: $run, region: $reg, runtime-fixes: $rt, failed: $failed"
[ $failed -eq 0 ]
