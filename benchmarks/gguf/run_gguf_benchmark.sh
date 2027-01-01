#!/usr/bin/env bash
# run_gguf_benchmark.sh — eerlijke vergelijking: losse GGUF-aanpak vs embedded single-file .jnx.
# Per variant: mediaan van 5 runs, wandtijd (hele proces, inclusief laden), piek-RSS, checksum.
#   1. losse GGUF      : GGUF v3-bestand openen, header/metadata parsen, gewichten lezen, MLP draaien
#   1b. JNX-container  : single-file .jnx-container openen, SHA-256 + secties valideren, MLP draaien
#   2. embedded        : gewichten + runtime-logica in één binary, nul externe bestanden
#   2b. jinx run       : embedded_mlp.jnx (één .jnx-bronbestand, inclusief compilatie door jinx run)
set -u
cd "$(dirname "$0")"
mkdir -p build
FLAGS="-std=c11 -O3 -Wall -Wextra -Werror"
gcc $FLAGS mlp_gguf.c ../../runtime/jx_gguf.c -o build/mlp_gguf -lm || exit 2
./build/mlp_gguf gen build/mlp_test.gguf build/embedded_mlp.jnxc build/embedded_weights.h || exit 2
gcc $FLAGS -DJX_EMBEDDED -Ibuild mlp_gguf.c ../../runtime/jx_gguf.c -o build/mlp_embedded -lm || exit 2
if command -v clang >/dev/null; then
  clang $FLAGS mlp_gguf.c ../../runtime/jx_gguf.c -o build/mlp_gguf_clang -lm && clang $FLAGS -DJX_EMBEDDED -Ibuild mlp_gguf.c ../../runtime/jx_gguf.c -o build/mlp_embedded_clang -lm && echo "clang -O3 builds: ok"
fi

python3 - <<'PY'
import subprocess, os, statistics, re, time
REF = [-0.484567265835795, -0.446649884426798, -4344.68062468107]
cases = [
 ("1. Losse GGUF-aanpak (gcc -O3)", ["./build/mlp_gguf", "loose", "build/mlp_test.gguf"]),
 ("1b. Single-file JNX-container met SHA-256-controle (gcc -O3)", ["./build/mlp_gguf", "container", "build/embedded_mlp.jnxc"]),
 ("2. Embedded single-file binary (gcc -O3)", ["./build/mlp_embedded", "embedded"]),
 ("1. Losse GGUF-aanpak (clang -O3)", ["./build/mlp_gguf_clang", "loose", "build/mlp_test.gguf"]),
 ("2. Embedded single-file binary (clang -O3)", ["./build/mlp_embedded_clang", "embedded"]),
 ("2b. embedded_mlp.jnx via jinx run (incl. C-compilatie)", ["../../target/release/jinx", "run", "embedded_mlp.jnx"]),
]
def once(cmd):
    t = time.perf_counter()
    pid = os.fork()
    if pid == 0:
        fd = os.open("/tmp/jx_gguf_out.txt", os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
        os.dup2(fd, 1)
        os.execvp(cmd[0], cmd)
    _, st, ru = os.wait4(pid, 0)
    el = time.perf_counter() - t
    out = open("/tmp/jx_gguf_out.txt").read()
    return el, ru.ru_maxrss, os.waitstatus_to_exitcode(st), out
rows = []
all_ok = True
for name, cmd in cases:
    if not os.path.exists(cmd[0]):
        continue
    ts, rs, chk = [], [], None
    for _ in range(5):
        el, rss, rc, out = once(cmd)
        assert rc == 0, (name, rc, out)
        ts.append(el); rs.append(rss)
        chk = [float(v) for v in re.findall(r'[-+]?\d+\.\d+', out.split("checksum")[1])][:3]
    ok = len(chk) == 3 and all(abs(a - b) <= 1e-12 for a, b in zip(chk, REF))
    all_ok &= ok
    rows.append((name, statistics.median(ts), statistics.median(rs), chk, ok))
    print("%s: %.3f ms, RSS %d KiB, ok=%s" % (name, statistics.median(ts)*1000, statistics.median(rs), ok))
# Alleen laden/decoderen (zonder MLP-rekenwerk), mediaan van 15 runs
load_rows = []
env = dict(os.environ); env["JX_LOAD_ONLY"] = "1"
for name, cmd in cases[:3] + cases[3:5]:
    if not os.path.exists(cmd[0]):
        continue
    ts, rs = [], []
    for _ in range(15):
        t = time.perf_counter()
        pid = os.fork()
        if pid == 0:
            fd = os.open("/tmp/jx_gguf_out.txt", os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
            os.dup2(fd, 1)
            os.execvpe(cmd[0], cmd, env)
        _, st, ru = os.wait4(pid, 0)
        ts.append(time.perf_counter() - t); rs.append(ru.ru_maxrss)
    out = open("/tmp/jx_gguf_out.txt").read().strip()
    load_rows.append((name, statistics.median(ts), statistics.median(rs), out))
    print("laden %s: %.3f ms %s" % (name, statistics.median(ts)*1000, out))
load_ok = len(set(r[3] for r in load_rows)) == 1
all_ok &= load_ok
sizes = dict((p, os.path.getsize(p)) for p in ["build/mlp_test.gguf", "build/embedded_mlp.jnxc", "build/mlp_gguf", "build/mlp_embedded", "embedded_mlp.jnx"])
BT = chr(96)
with open("GGUF_RESULTS.md", "w") as f:
    f.write("# GGUF-benchmark: losse GGUF-aanpak vs embedded single-file " + BT + ".jnx" + BT + "\n\n")
    f.write("Gemeten op de Linux x86_64-box (CPU), mediaan van 5 runs. Wandtijd = hele proces inclusief openen/parsen/laden. Geen metingen op Mac, Windows of Samsung.\n\n")
    f.write("| Variant | Wandtijd mediaan (ms) | Piek-RSS (MiB) | Checksum | Bit-identiek |\n|---|---:|---:|---|---|\n")
    for name, t, rss, chk, ok in rows:
        f.write("| %s | %.3f | %.2f | [%s] | %s |\n" % (name, t*1000, rss/1024, ", ".join(repr(v) for v in chk), "ja" if ok else "NEE"))
    d = dict((r[0], r[1]) for r in rows)
    l = d.get("1. Losse GGUF-aanpak (gcc -O3)"); e = d.get("2. Embedded single-file binary (gcc -O3)")
    if l and e:
        f.write("\nVerschil gcc -O3: embedded is %.2fx zo snel als los; absoluut verschil %.3f ms (los %.3f ms, embedded %.3f ms).\n" % (l/e, (l-e)*1000, l*1000, e*1000))
    f.write("\n## Alleen laden en decoderen (zonder MLP-rekenwerk), mediaan van 15 runs\n\n")
    f.write("| Variant | Wandtijd mediaan (ms) | Piek-RSS (MiB) | Gewichten-checksum |\n|---|---:|---:|---|\n")
    for name, t, rss, out in load_rows:
        f.write("| %s | %.3f | %.2f | %s |\n" % (name, t*1000, rss/1024, out.replace("checksum ", "")))
    f.write("\nGewichten-checksums bij alleen laden allemaal gelijk: %s.\n" % ("ja" if load_ok else "NEE"))
    f.write("\nBestandsgroottes (bytes):\n\n| Bestand | Bytes |\n|---|---:|\n")
    for p, sz in sizes.items():
        f.write("| " + BT + p + BT + " | %d |\n" % sz)
    f.write("\nEerlijke kanttekening: de test-MLP is klein (~197 KB gewichten); het verschil is vooral laad-/parse-overhead plus processtart en kan deels binnen de meetruis vallen. " + BT + "jinx run" + BT + " bevat ook de C-compilatie en is daarom niet direct vergelijkbaar.\n")
print("checksums_alle_gelijk:", int(all_ok))
PY
