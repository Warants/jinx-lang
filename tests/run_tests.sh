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
  err=$("$JINX" check "$f" 2>&1 >/dev/null); rc=$?
  ok=1
  [ $rc -eq 1 ] || { ok=0; echo "      exit code $rc, expected 1"; }
  exp=tests/expect/$name.txt
  if [ -f "$exp" ]; then
    while IFS= read -r line; do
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
c_out=$("$JINX" run tests/ir/early_return_region.jnx --emit-c /tmp/jinx-early-return-$$.c 2>/dev/null); rc=$?
if [ $rc -eq 0 ] && awk '/^size_t jx_nested/,/^}/' /tmp/jinx-early-return-$$.c | awk '
  /jx_region_exit/ { ex++ }
  /return/ { rets++; if (rets <= 2 && ex < (rets == 1 ? 2 : 1)) bad = 1; ex = 0 }
  END { exit bad }'; then
  echo "PASS  region C  tests/ir/early_return_region.jnx: jx_region_exit emitted before early return"; reg=$((reg+1))
else
  bad "region C check tests/ir/early_return_region.jnx (exit $rc)"
fi
if [ "$c_out" = "n = 1" ]; then echo "PASS  run   tests/ir/early_return_region.jnx (early return value preserved)"; reg=$((reg+1)); else bad "run tests/ir/early_return_region.jnx: '$c_out'"; fi
rm -f /tmp/jinx-early-return-$$.c

out=$("$JINX" run examples/01_hello_tensor.jnx 2>&1); rc=$?
expected=$(printf 'score = 300.0\nc = [11.0, 22.0, 33.0, 44.0]')
if [ $rc -eq 0 ] && [ "$out" = "$expected" ]; then echo "PASS  run   examples/01_hello_tensor.jnx (exact output)"; run=$((run+1)); else bad "run examples/01_hello_tensor.jnx (exit $rc)"; echo "$out"; fi

echo "---- positive(check): $pos, ir: $irt, negative: $neg, runtime: $run, region: $reg, failed: $failed"
[ $failed -eq 0 ]
