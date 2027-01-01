#!/usr/bin/env bash
# run_benchmarks.sh — eerlijke, reproduceerbare benchmark: JNX (.jnx) vs C++, Rust, Python+NumPy en Blood (als blood is geinstalleerd).
# Meet per variant: compile-tijd, bestandsgrootte, mediaan-runtime van 3 runs, piek-RSS,
# en vergelijkt de checksums (eerste element, som, gewogen som) automatisch.
# Uitvoer: results/results.csv, results/results.md en results/omgeving.txt
set -u
cd "$(dirname "$0")"
ROOT=$(cd .. && pwd)
PY=${PY:-python3}   # Python met NumPy (bijv. PY=/pad/naar/venv/bin/python)
JNX=${JNX:-${JINX:-$ROOT/target/release/jnx}}
OUT=results
mkdir -p "$OUT" build
rm -f build/*

[ -x "$JNX" ] || (cd "$ROOT" && cargo build --release --quiet) || { echo "jnx compiler ontbreekt"; exit 2; }

fsize() { stat -c %s "$1" 2>/dev/null || stat -f %z "$1" 2>/dev/null || echo n.v.t.; }
now() { "$PY" -c 'import time; print(time.perf_counter())'; }

# run_measured <cmd...>: print "wall_seconds piek_rss_kb exitcode"; stdout van het commando -> $OUT/last.out
run_measured() {
  "$PY" - "$OUT/last.out" "$@" <<'PY'
import os, sys, time
out = sys.argv[1]; cmd = sys.argv[2:]
fd = os.open(out, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
t = time.perf_counter()
pid = os.fork()
if pid == 0:
    os.dup2(fd, 1)
    try:
        os.execvp(cmd[0], cmd)
    except OSError:
        os._exit(127)
_, status, ru = os.wait4(pid, 0)
el = time.perf_counter() - t
print("%.6f %d %d" % (el, ru.ru_maxrss, os.waitstatus_to_exitcode(status)))
PY
}
median3() { printf '%s\n' "$@" | sort -g | sed -n 2p; }

# compile_time <cmd...>: seconden, minimum van 2 compilaties
compile_time() {
  local s e a b
  s=$(now); "$@" >"$OUT/cc.log" 2>&1 || { echo "COMPILEFOUT: $*" >&2; cat "$OUT/cc.log" >&2; exit 1; }; e=$(now)
  a=$("$PY" -c "print($e - $s)")
  s=$(now); "$@" >"$OUT/cc.log" 2>&1; e=$(now)
  b=$("$PY" -c "print($e - $s)")
  "$PY" -c "print(min($a, $b))"
}

NAMES=(); CTIME=(); SIZE=(); STRIP=(); RT=(); RSS=(); CHK=()

# bench <naam> <compile-tijd> <bestand> <run-commando...>
bench() {
  local name=$1 ct=$2 file=$3; shift 3
  local ts=() rs=() line t r rc chk="" k
  for k in 1 2 3; do
    line=$(run_measured "$@"); read -r t r rc <<<"$line"
    [ "$rc" = 0 ] || { echo "FOUT: $name exit $rc"; exit 1; }
    ts+=("$t"); rs+=("$r")
    chk=$(tr -d '\r' < "$OUT/last.out" | grep '^checksum' | sed 's/^checksum //')
  done
  local size strip
  size=$(stat -c %s "$file" 2>/dev/null || stat -f %z "$file")
  cp "$file" build/strip_tmp; strip build/strip_tmp 2>/dev/null; strip=$(stat -c %s build/strip_tmp 2>/dev/null || stat -f %z build/strip_tmp); rm -f build/strip_tmp
  NAMES+=("$name"); CTIME+=("$ct"); SIZE+=("$size"); STRIP+=("$strip")
  RT+=("$(median3 "${ts[@]}")"); RSS+=("$(median3 "${rs[@]}")"); CHK+=("$chk")
  echo "  $name: compile=${ct}s grootte=${size}B runs=${ts[*]} rss_kb=${rs[*]} $chk"
}

echo "== Jinx: C11 genereren =="
"$JNX" run mlp_bench.jnx --emit-c build/mlp_bench_gen.c > "$OUT/jinx_emit.log" 2>&1 || { echo "jnx run faalde"; cat "$OUT/jinx_emit.log"; exit 1; }

echo "== Compileren =="
T_CC_O2=$(compile_time cc -std=c11 -O2 -Wall -Wextra build/mlp_bench_gen.c -o build/jnx_o2 -lm)
T_CC_O3=$(compile_time cc -std=c11 -O3 build/mlp_bench_gen.c -o build/jnx_o3 -lm)
T_CPP=$(compile_time c++ -std=c++17 -O3 mlp_bench.cpp -o build/cpp_o3)
T_RS=$(compile_time rustc -C opt-level=3 mlp_bench.rs -o build/rust_o3)

# Wandtijd van 'jnx run --emit-c' (codegen + cc -O3 + uitvoeren), mediaan van 3
TG=()
for k in 1 2 3; do
  s=$(now); JNX_NO_CACHE=1 "$JNX" run mlp_bench.jnx --emit-c build/mlp_bench_gen.c --force > /dev/null 2>&1; e=$(now)
  TG+=("$("$PY" -c "print($e - $s)")")
done
T_JINX_TOTAL=$(median3 "${TG[@]}")

echo "== Draaien (3 runs per variant) =="
bench "JNX (jnx run, cc -O3)" "0" build/jnx_o3 ./build/jnx_o3
bench "JNX (gegenereerde C11, cc/gcc -O3)" "$T_CC_O3" build/jnx_o3 ./build/jnx_o3
T_CLANG_O3=$(compile_time clang -std=c11 -O3 build/mlp_bench_gen.c -o build/jnx_clang_o3 -lm)
bench "JNX (gegenereerde C11, clang -O3)" "$T_CLANG_O3" build/jnx_clang_o3 ./build/jnx_clang_o3
bench "C++17 (c++/clang++ -O3)" "$T_CPP" build/cpp_o3 ./build/cpp_o3
bench "Rust (rustc -C opt-level=3)" "$T_RS" build/rust_o3 ./build/rust_o3
if "$PY" -c 'import numpy' 2>/dev/null; then
  bench "Python + NumPy" "n.v.t." mlp_bench.py "$PY" mlp_bench.py
else
  echo "NumPy niet geinstalleerd: Python + NumPy niet gemeten"
fi
if command -v blood >/dev/null 2>&1 && [ -f blood/mlp_bench.blood ]; then
  T_BLOOD=$(compile_time sh -c 'cd blood && blood build --release -o mlp_bench')
  bench "Blood (blood build --release)" "$T_BLOOD" blood/mlp_bench ./blood/mlp_bench
else
  echo "blood niet geinstalleerd: Blood niet gemeten"
fi

# Jinx-compile-tijd = codegen + C-compilatie; codegen = wandtijd 'jnx run --emit-c' - runtime van de -O3-binary
RT_O2=${RT[0]}
# 'jnx run --emit-c' doet zelf ook cc -O3 en voert uit, dus codegen = wandtijd - cc -O3 - runtime
# Die aftreksom valt binnen de meetruis (kan negatief worden), daarom meten we de frontend
# (lezen, parsen, checken, IR) direct met 'jnx ir' op hetzelfde bestand, mediaan van 5.
TF=()
for k in 1 2 3 4 5; do
  s=$(now); "$JNX" ir mlp_bench.jnx > /dev/null 2>&1; e=$(now)
  TF+=("$("$PY" -c "print($e - $s)")")
done
T_CODEGEN=$(printf '%s\n' "${TF[@]}" | sort -g | sed -n 3p)
T_CODEGEN_DIFF=$("$PY" -c "print($T_JINX_TOTAL - $T_CC_O3 - $RT_O2)")
for i in "${!NAMES[@]}"; do [[ ${NAMES[$i]} == "JNX (gegenereerde C11, clang -O3)" ]] && CTIME[$i]=$("$PY" -c "print($T_CODEGEN + $T_CLANG_O3)"); done
CTIME[0]=$("$PY" -c "print($T_CODEGEN + $T_CC_O3)")
CTIME[1]=$("$PY" -c "print($T_CODEGEN + $T_CC_O3)")

REFI=0; for i in "${!NAMES[@]}"; do [[ ${NAMES[$i]} == C++* ]] && REFI=$i; done
echo "== Checksums vergelijken (referentie: ${NAMES[$REFI]}) =="
REF=${CHK[$REFI]}
STATUS=(); ALL_OK=1
for i in "${!NAMES[@]}"; do
  st=$("$PY" - "$REF" "${CHK[$i]}" <<'PY'
import sys, re
num = r'[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?'
a = [float(x) for x in re.findall(num, sys.argv[1])]
b = [float(x) for x in re.findall(num, sys.argv[2])]
ok = len(a) == 3 and len(b) == 3 and all(abs(x - y) <= 1e-9 * max(1.0, abs(x)) for x, y in zip(a, b))
exact = a == b
print(("gelijk" if ok else "AFWIJKING") + (" (identiek)" if exact else " (binnen rel. tol. 1e-9)" if ok else ""))
PY
)
  STATUS+=("$st"); [[ $st == gelijk* ]] || ALL_OK=0
  echo "  ${NAMES[$i]}: ${CHK[$i]} -> $st"
done

{
echo "naam,compile_s,grootte_bytes,grootte_gestript_bytes,mediaan_runtime_s,piek_rss_kb,checksum,checksum_status"
for i in "${!NAMES[@]}"; do
  echo "${NAMES[$i]},${CTIME[$i]},${SIZE[$i]},${STRIP[$i]},${RT[$i]},${RSS[$i]},\"${CHK[$i]}\",${STATUS[$i]}"
done
} > "$OUT/results.csv"

{
echo "| Variant | Compile-tijd (s) | Bestandsgrootte (bytes) | Gestript (bytes) | Mediaan runtime (s) | Piek-RSS (KiB) | Checksum [x[0,0], som, gewogen som] | Checksum |"
echo "|---|---:|---:|---:|---:|---:|---|---|"
for i in "${!NAMES[@]}"; do
  ct=$("$PY" -c "v='${CTIME[$i]}'
try: print('%.3f' % float(v))
except ValueError: print(v)")
  printf '| %s | %s | %s | %s | %.4f | %s | %s | %s |\n' "${NAMES[$i]}" "$ct" "${SIZE[$i]}" "${STRIP[$i]}" "${RT[$i]}" "${RSS[$i]}" "${CHK[$i]}" "${STATUS[$i]}"
done
} > "$OUT/results.md"

{
echo "datum: $(date '+%Y-%m-%d %H:%M %Z')"
echo "cpu: $(lscpu 2>/dev/null | sed -n 's/^Model name: *//p')$(sysctl -n machdep.cpu.brand_string 2>/dev/null) ($(nproc 2>/dev/null || sysctl -n hw.logicalcpu) logische CPUs)"
echo "os: $(uname -srmo)"
echo "cc: $(cc --version | head -1)"
echo "c++: $(c++ --version | head -1)"
echo "rustc: $(rustc --version)"
echo "python: $("$PY" --version 2>&1) ($PY)"
echo "numpy: $("$PY" -c 'import numpy; print(numpy.__version__)' 2>/dev/null || echo 'niet geinstalleerd')"
echo "blood: $(blood --version 2>/dev/null || echo 'niet geinstalleerd')"
echo "jinx_frontend_s (mediaan van 5x jnx ir): $T_CODEGEN"
echo "jinx_codegen_via_aftrek_s (wandtijd emit-c - cc -O3 - runtime; binnen meetruis): $T_CODEGEN_DIFF"
TI=()
for k in 1 2 3; do
  TI+=("$(run_measured "$PY" -c 'import numpy' | cut -d' ' -f1)")
done
echo "python_import_numpy_s (mediaan van 3): $(median3 "${TI[@]}")"
TI=()
for k in 1 2 3; do
  TI+=("$(run_measured "$PY" -c 'pass' | cut -d' ' -f1)")
done
echo "python_start_s (mediaan van 3): $(median3 "${TI[@]}")"
echo "jinx_run_emitc_wall_s: $T_JINX_TOTAL"
echo "cc_O2_op_gegenereerde_C_s: $T_CC_O2"
echo "cc_O3_op_gegenereerde_C_s: $T_CC_O3"
echo "clang_O3_op_gegenereerde_C_s: $T_CLANG_O3"
echo "clang: $(clang --version | head -1)"
echo "bronbestand_bytes: jnx=$(fsize mlp_bench.jnx) cpp=$(fsize mlp_bench.cpp) rs=$(fsize mlp_bench.rs) py=$(fsize mlp_bench.py) blood=$(fsize blood/mlp_bench.blood) gegenereerde_c=$(fsize build/mlp_bench_gen.c)"
echo "nvidia-smi: $(command -v nvidia-smi || echo niet aanwezig)"
echo "nvcc: $(command -v nvcc || echo niet aanwezig)"
echo "mojo: $(command -v mojo || echo niet aanwezig)"
echo "checksums_alle_gelijk: $ALL_OK"
} > "$OUT/omgeving.txt"

echo
cat "$OUT/results.md"
echo
cat "$OUT/omgeving.txt"
[ "$ALL_OK" = 1 ] || { echo "CHECKSUMS KOMEN NIET OVEREEN"; exit 1; }
echo "OK: alle checksums komen overeen."
