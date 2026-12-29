#!/usr/bin/env bash
# run_integration_benchmarks.sh — meet latency (ms/call), throughput (calls/s) en piek-RSS (MiB)
# voor alle integratiepaden, mediaan van 3 rondes, en controleert alle checksums.
set -u
cd "$(dirname "$0")"
ROOT=$(cd ../.. && pwd)
JINX=$ROOT/bin/jinx
CALLS=${CALLS:-20}
mkdir -p build results

echo "== Bouwen: Jinx MLP -> C11 -> gedeelde bibliotheek + native binary =="
"$JINX" run ../mlp_bench.jnx --emit-c build/mlp.c --force >/dev/null
gcc -std=c11 -O3 -fPIC -DJX_EXPORT_CAPTURE -Dmain=jx_mlp_main -c build/mlp.c -o build/mlp.o
gcc -std=c11 -O3 -fPIC -Wall -Wextra -Werror -c jx_export.c -o build/jx_export.o
gcc -shared build/mlp.o build/jx_export.o -o build/libjinx_mlp.so -lm
# SHA-256-pin voor bench_integration.py: de bibliotheek wordt vóór ctypes.CDLL tegen deze hash gecontroleerd.
sha256sum build/libjinx_mlp.so | cut -d" " -f1 > build/libjinx_mlp.so.sha256
gcc -std=gnu11 -O3 -Wall -Wextra bench_native.c ../../runtime/jx_plugin_load.c build/mlp.o build/jx_export.o -o build/bench_native -ldl -lm
gcc -std=c11 -O3 build/mlp.c -o build/mlp_bin -lm
clang -std=c11 -O3 build/mlp.c -o build/mlp_bin_clang -lm
x86_64-w64-mingw32-gcc -std=c11 -O3 build/mlp.c -o build/mlp_win.exe -lm && echo "mingw-w64 cross-compile: ok"

python3 - "$CALLS" <<'PY'
import os, sys, subprocess, json, re, statistics
calls = int(sys.argv[1])
paths = [
 ("Native Jinx-aanroep (baseline, in-process)", ["./build/bench_native", "native"]),
 ("C-ABI dlopen vóór (per aanroep laden + allocatie/kopie)", ["./build/bench_native", "cabi_copy"]),
 ("C-ABI dlopen ná (eenmalig laden, hergebruikte zero-copy buffer)", ["./build/bench_native", "cabi_zero"]),
 ("Plugin laden (dlopen + init + free, eenmalige laadkosten)", ["./build/bench_native", "plugin_load"]),
 ("Plugin invoke (geladen plugin, herhaalde aanroep)", ["./build/bench_native", "plugin_invoke"]),
 ("Python ctypes C-ABI vóór (per aanroep allocatie/kopie)", ["python3", "bench_integration.py", "ctypes_copy"]),
 ("ComfyUI ná: Python ctypes C-ABI zero-copy buffer", ["python3", "bench_integration.py", "ctypes_zero"]),
 ("Obsidian vóór: per actie subprocess + JSON/tekstuitvoer", ["python3", "bench_integration.py", "subprocess_json"]),
 ("ComfyUI vóór: Python JSON/HTTP + JSON-float-array (nieuwe connectie)", ["python3", "bench_integration.py", "comfy_json_http"]),
 ("Obsidian ná: persistente lokale HTTP keep-alive brug (JSON)", ["python3", "bench_integration.py", "obsidian_http_keepalive"]),
 ("Atomic Chat vóór: per bericht JSON/HTTP nieuwe connectie", ["python3", "bench_integration.py", "atomic_http_newconn_json"]),
 ("Atomic Chat ná: keep-alive + binaire payload (octet-stream)", ["python3", "bench_integration.py", "atomic_http_keepalive_binary"]),
]
def measure(cmd):
    pid = os.fork()
    if pid == 0:
        os.execvp(cmd[0], cmd)
    _, st, ru = os.wait4(pid, 0)
    return ru.ru_maxrss, os.waitstatus_to_exitcode(st)
REF = [-0.484567265835795, -0.446649884426798, -4344.68062468107]
rows = []; all_ok = True
for name, cmd in paths:
    ms = []; rss = []; chk = None; srv = 0
    for r in range(3):
        out = subprocess.run(cmd + [str(calls)], capture_output=True, text=True, check=True).stdout.split()
        # ru_maxrss via aparte meting in eigen kind
        p = subprocess.run(["python3", "-c", """
import os,sys
pid=os.fork()
if pid==0:
    fd=os.open(os.devnull,os.O_WRONLY); os.dup2(fd,1); os.execvp(sys.argv[1],sys.argv[1:])
_,st,ru=os.wait4(pid,0)
print(ru.ru_maxrss, os.waitstatus_to_exitcode(st))
"""] + cmd + [str(calls)], capture_output=True, text=True, check=True).stdout.split()
        rss.append(int(p[0]))
        ms.append(float(out[0]))
        chk = [float(v) for v in re.findall(r'[-+]?\d+\.?\d*(?:e[-+]?\d+)?', " ".join(out[2:5]))]
        srv = int(out[5]) if len(out) > 5 else 0
    m = statistics.median(ms)
    ok = len(chk) == 3 and all(abs(a-b) <= 1e-12 for a, b in zip(chk, REF))
    all_ok &= ok
    rows.append(dict(pad=name, ms=m, cps=1000.0/m, rss_kb=statistics.median(rss), srv_kb=srv, chk=chk, ok=ok))
    print(f"  {name}: {m:.4f} ms/call, {1000.0/m:.2f} calls/s, rss {statistics.median(rss)} KiB, server {srv} KiB, ok={ok}")
with open("results/integration_results.json", "w") as f:
    json.dump(rows, f, indent=1, ensure_ascii=False)
with open("results/integration_results.md", "w") as f:
    f.write("| Pad | Latency (ms/call) | Throughput (calls/s) | Piek-RSS client (MiB) | Piek-RSS server (MiB) | Checksum | Status |\n|---|---:|---:|---:|---:|---|---|\n")
    for r in rows:
        c = "[" + ", ".join(repr(v) for v in r["chk"]) + "]"
        s = "%.2f" % (r["srv_kb"]/1024) if r["srv_kb"] else "—"
        f.write(f'| {r["pad"]} | {r["ms"]:.4f} | {r["cps"]:.2f} | {r["rss_kb"]/1024:.2f} | {s} | {c} | {"gelijk (identiek)" if r["ok"] else "AFWIJKING"} |\n')
print("checksums_alle_gelijk:", int(all_ok))
sys.exit(0 if all_ok else 1)
PY
rc=$?
echo
cat results/integration_results.md
# exitcode wordt na de transportmeting teruggegeven

# --- Pure transport-overhead (no-op) met 1 KB / 1 MB / 16 MB buffer, los van de ~32 ms MLP ---
echo
echo "== Pure transport-overhead (no-op) =="
gcc -std=c11 -O3 -Wall -Wextra -Werror -fPIC -shared noop_lib.c -o build/libnoop.so
gcc -std=c11 -O3 -Wall -Wextra -Werror bench_transport.c build/libnoop.so -o build/bench_transport -ldl
python3 - <<'PY'
import os, subprocess, statistics, ctypes
rows = []
def measure(cmd):
    vals, chk = [], None
    for _ in range(5):
        pid = os.fork()
        if pid == 0:
            fd = os.open("/tmp/jx_tr.txt", os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644); os.dup2(fd, 1); os.execvp(cmd[0], cmd)
        _, st, ru = os.wait4(pid, 0)
        a = open("/tmp/jx_tr.txt").read().split(); vals.append(float(a[0])); chk = a[1]
    return statistics.median(vals), statistics.median([0]), chk
names = {"direct": "Directe C-aanroep (in-process)", "dlopen": "C-ABI via dlopen (eenmalig geladen)", "pijp": "IPC via pipe (heen buffer, terug som)"}
for b, label in [(1024, "1 KB"), (1048576, "1 MB"), (16777216, "16 MB")]:
    ref = None
    for m in ["direct", "dlopen", "pijp"]:
        us, _, chk = measure(["./build/bench_transport", m, str(b)])
        ref = ref or chk
        rows.append((names[m], label, us, chk, chk == ref))
    # Python ctypes -> zelfde no-op in de gedeelde bibliotheek
    lib = ctypes.CDLL("./build/libnoop.so")
    lib.jx_noop_sum.argtypes = [ctypes.c_char_p, ctypes.c_int64, ctypes.POINTER(ctypes.c_double)]
    buf = ctypes.create_string_buffer(bytes(i % 251 for i in range(b)), b)
    calls = 20000 if b <= 1024 else (2000 if b <= 1048576 else 200)
    import time
    vals = []
    for _ in range(5):
        out = ctypes.c_double(0)
        t = time.perf_counter()
        for _ in range(calls): lib.jx_noop_sum(buf, b, ctypes.byref(out))