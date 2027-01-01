#!/usr/bin/env python3
"""Integratie-benchmarks: bestaande app-patronen (ComfyUI, Obsidian, Atomic Chat) tegenover Jinx.
Alle paden voeren dezelfde Jinx MLP-stap uit (mlp_bench.jnx, gecompileerd naar libjinx_mlp.so / mlp_bin).
Gebruik: bench_integration.py <pad> <calls>
Uitvoer: ms_per_call totaal_s [checksum] piek_rss_server_kb
"""
import ctypes, hashlib, http.client, json, os, stat, struct, subprocess, sys, time, socket
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import threading

HERE = os.path.dirname(os.path.abspath(__file__))
LIB = os.path.join(HERE, "build", "libjinx_mlp.so")
BIN = os.path.join(HERE, "build", "mlp_bin")
N_IN = 128 * 256  # invoertensor van de MLP-stap

JX_ABI_VERSION_CURRENT = 1001

class Buf(ctypes.Structure):
    _fields_ = [
        ("abi_version", ctypes.c_uint32),
        ("struct_size", ctypes.c_uint32),
        ("data", ctypes.c_void_p),
        ("len", ctypes.c_int64),
        ("bytes", ctypes.c_int64),
        ("dtype", ctypes.c_int32),
        ("ndim", ctypes.c_int32),
        ("dims", ctypes.c_int64 * 8),
    ]

_lib = None

class LibraryRefused(Exception):
    """De bibliotheek is geweigerd vóór het laden (pad, symlink of SHA-256)."""

def _sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()

def verify_library(path=LIB):
    """W1/benchmark: controleer de bibliotheek vóór ctypes.CDLL.
    - alleen een absoluut pad zonder '..';
    - het pad zelf en geen enkele mapcomponent mag een symlink zijn (realpath moet gelijk zijn);
    - het moet een gewoon bestand zijn;
    - de SHA-256 moet gelijk zijn aan de pin: JNX_MLP_SHA256 (expliciete pin) of anders het
      pinbestand <bibliotheek>.sha256 dat door run_integration_benchmarks.sh bij het bouwen wordt geschreven.
    Geeft het gecontroleerde absolute pad terug (geladen via /proc/self/fd op Linux, zodat het
    bestand tussen controle en laden niet verwisseld kan worden)."""
    if not os.path.isabs(path) or ".." in path.split(os.sep):
        raise LibraryRefused("bibliotheekpad moet absoluut en canoniek zijn: %r" % path)
    real = os.path.realpath(path)
    if real != path or os.path.islink(path):
        raise LibraryRefused("bibliotheekpad is een symlink of niet canoniek: %r" % path)
    try:
        st = os.lstat(path)
    except OSError:
        raise LibraryRefused("bibliotheek niet gevonden: %r (eerst run_integration_benchmarks.sh draaien)" % path)
    if not stat.S_ISREG(st.st_mode):
        raise LibraryRefused("bibliotheek is geen gewoon bestand: %r" % path)
    pin = os.environ.get("JNX_MLP_SHA256", "").strip().lower()
    if not pin:
        pinfile = path + ".sha256"
        if os.path.islink(pinfile) or not os.path.isfile(pinfile):
            raise LibraryRefused("geen SHA-256-pin: %s ontbreekt (bouw met run_integration_benchmarks.sh of zet JNX_MLP_SHA256)" % pinfile)
        with open(pinfile) as f:
            parts = f.read(256).split()
            pin = parts[0].lower() if parts else ""
    if len(pin) != 64 or any(c not in "0123456789abcdef" for c in pin):
        raise LibraryRefused("SHA-256-pin is ongeldig")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
    fd = os.open(path, flags)
    try:
        h = hashlib.sha256()
        while True:
            chunk = os.read(fd, 65536)
            if not chunk:
                break
            h.update(chunk)
        if not hashlib_eq(h.hexdigest(), pin):
            raise LibraryRefused("SHA-256 van de bibliotheek komt niet overeen met de pin")
        if sys.platform.startswith("linux") and os.path.exists("/proc/self/fd/%d" % fd):
            loaded = ctypes.CDLL("/proc/self/fd/%d" % fd)
        else:
            loaded = ctypes.CDLL(path)
    finally:
        os.close(fd)
    return loaded

def hashlib_eq(a, b):
    import hmac
    return hmac.compare_digest(a.encode(), b.encode())

def lib():
    global _lib
    if _lib is None:
        _lib = verify_library(LIB)
        _lib.jx_mlp_checksum.argtypes = [ctypes.POINTER(Buf)]
        _lib.jx_mlp_checksum.restype = ctypes.c_int32
        _lib.jx_mlp_checksum_copy.argtypes = [ctypes.POINTER(ctypes.POINTER(ctypes.c_double)), ctypes.POINTER(ctypes.c_int64)]
        _lib.jx_mlp_checksum_copy.restype = ctypes.c_int32
    return _lib

def mlp_zero(out):
    dims = (ctypes.c_int64 * 8)(3, 0, 0, 0, 0, 0, 0, 0)
    b = Buf(JX_ABI_VERSION_CURRENT, ctypes.sizeof(Buf), ctypes.cast(out, ctypes.c_void_p), 3, 24, 1, 1, dims)
    rc = lib().jx_mlp_checksum(ctypes.byref(b))
    if rc != 0: raise RuntimeError(rc)
    return [out[0], out[1], out[2]]

def mlp_copy():
    p = ctypes.POINTER(ctypes.c_double)(); n = ctypes.c_int64()
    rc = lib().jx_mlp_checksum_copy(ctypes.byref(p), ctypes.byref(n))
    if rc != 0: raise RuntimeError(rc)
    r = [p[0], p[1], p[2]]
    ctypes.CDLL(None).free(p)
    return r

def input_tensor():
    return [((i * 7 + j * 3) % 17) / 16.0 - 0.5 for i in range(128) for j in range(256)]

def hwm_kb():
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1])
    except OSError:
        pass
    # macOS has no /proc. ru_maxrss is bytes on Darwin and kilobytes on Linux.
    import resource
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return int(rss // 1024)
    return int(rss)

# Optimalisatie: TCP_NODELAY op server en client voorkomt de Nagle/delayed-ACK-vertraging
# (~40 ms per verzoek) op persistente keep-alive-verbindingen.
from socketserver import TCPServer
class NoDelayServer(ThreadingHTTPServer):
    def get_request(self):
        sock, addr = TCPServer.get_request(self)
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        return sock, addr

MAX_BODY_BYTES = 16 * 1024 * 1024  # B3: harde bovengrens voor de request-body

class Handler(BaseHTTPRequestHandler):
    """B1/B2/B3: lokale benchmarkserver, alleen voor loopback.
    - Host moet exact 127.0.0.1:<poort> of localhost:<poort> zijn (anders 403; tegen DNS-rebinding);
    - een aanwezige Origin moet exact http://127.0.0.1:<poort> of http://localhost:<poort> zijn (anders 403);
    - Content-Length is verplicht en moet een getal zijn (anders 400) en <= 16 MiB (anders 413);
    - ongeldige JSON/UTF-8, ontbrekend veld of binaire lengte die geen veelvoud van 8 is geeft 400 (JSON, zonder stacktrace);
    - elke response krijgt X-Content-Type-Options: nosniff, Cache-Control: no-store en een expliciete Content-Type."""
    protocol_version = "HTTP/1.1"
    server_port = 0
    def log_message(self, *a): pass
    def _send(self, code, body, ctype):
        if isinstance(body, str): body = body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cache-Control", "no-store")
        if self.close_connection:
            self.send_header("Connection", "close")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)
    def _error(self, code, msg):
        # Bij een fout wordt de verbinding gesloten: de body is mogelijk niet (volledig) gelezen.
        self.close_connection = True
        self._send(code, json.dumps({"fout": msg}), "application/json")
    def send_error(self, code, message=None, explain=None):
        # Ook de standaardfouten (501 voor onbekende methoden, 404) als JSON met beveiligingsheaders.
        self._error(code, message or self.responses.get(code, ("fout",))[0])
    def _guard(self):
        port = self.server.server_address[1]
        hosts = self.headers.get_all("Host") or []
        allowed_hosts = ("127.0.0.1:%d" % port, "localhost:%d" % port)
        if len(hosts) != 1 or hosts[0].strip().lower() not in allowed_hosts:
            self._error(403, "Host-header ontbreekt of is niet toegestaan")
            return False
        origins = self.headers.get_all("Origin") or []
        if origins:
            allowed_origins = ("http://127.0.0.1:%d" % port, "http://localhost:%d" % port)
            if len(origins) != 1 or origins[0].strip().lower() not in allowed_origins:
                self._error(403, "Origin-header is niet toegestaan")
                return False
        return True
    POST_ROUTES = ("/prompt", "/v1/mlp", "/v1/chat", "/v1/chat/binary")
    GET_ROUTES = ("/hwm",)
    def _route(self, allowed):
        """Exacte route-allowlist: het pad zonder query/fragment moet exact een toegestane route zijn.
        Paden met '..', '%', '\\', NUL, '//', of die niet met '/' beginnen worden geweigerd (400);
        een onbekende route geeft 404. Nooit normaliseren."""
        raw = self.path
        if not raw.startswith("/") or raw.startswith("//"):
            self._error(400, "ongeldig pad"); return None
        if ".." in raw or "%" in raw or "\\" in raw or "\x00" in raw or "\\" in raw:
            self._error(400, "pad bevat niet-toegestane tekens"); return None
        route = raw.split("?", 1)[0].split("#", 1)[0]
        if route not in allowed:
            self._error(404, "onbekende route"); return None
        return route
    def do_POST(self):
        if not self._guard(): return
        route = self._route(self.POST_ROUTES)
        if route is None: return
        cl = self.headers.get_all("Content-Length") or []
        if len(cl) != 1 or not cl[0].strip().isdigit():
            self._error(400, "Content-Length ontbreekt of is ongeldig"); return
        n = int(cl[0].strip())
        if n > MAX_BODY_BYTES:
            self._error(413, "body groter dan 16 MiB"); return
        if self.headers.get("Transfer-Encoding"):
            self._error(400, "Transfer-Encoding wordt niet ondersteund"); return
        body = self.rfile.read(n)
        if len(body) != n:
            self._error(400, "body korter dan Content-Length"); return
        ctype = self.headers.get("Content-Type", "").split(";")[0].strip().lower()
        try:
            if ctype == "application/octet-stream":
                if len(body) % 8 != 0:
                    self._error(400, "binaire body heeft een lengte die geen veelvoud van 8 is"); return
                vals = struct.unpack("<%dd" % (len(body) // 8), body)  # binaire tensor
            elif ctype == "application/json":
                obj = json.loads(body.decode("utf-8"))
                if not isinstance(obj, dict) or "tensor" not in obj:
                    self._error(400, "JSON-object met veld 'tensor' verwacht"); return
                vals = obj["tensor"]
                if not isinstance(vals, list):
                    self._error(400, "veld 'tensor' moet een lijst zijn"); return
            else:
                self._error(415, "Content-Type moet application/json of application/octet-stream zijn"); return
        except (ValueError, UnicodeDecodeError, RecursionError):
            self._error(400, "ongeldige JSON- of UTF-8-body"); return
        if len(vals) != N_IN:
            self._error(400, "tensor heeft een onjuiste lengte"); return
        try:
            req_out = (ctypes.c_double * 3)()
            cs = mlp_zero(req_out)
        except Exception:
            self._error(500, "interne fout bij de berekening"); return
        if route == "/v1/chat/binary":
            self._send(200, struct.pack("<3d", *cs), "application/octet-stream")
        else:
            self._send(200, json.dumps({"checksum": cs}).encode(), "application/json")
    def do_GET(self):
        if not self._guard(): return
        if self._route(self.GET_ROUTES) is not None:
            self._send(200, str(hwm_kb()).encode(), "text/plain; charset=utf-8")
        else:
            self._error(404, "onbekend pad")

def serve(port):
    try:
        lib()
    except LibraryRefused as ex:
        sys.stderr.write("benchmarkserver: bibliotheek geweigerd: %s\n" % ex)
        raise SystemExit(3)
    # B1: strikt op loopback binden.
    NoDelayServer(("127.0.0.1", port), Handler).serve_forever()


_OrigConn = http.client.HTTPConnection
class HTTPConnection(_OrigConn):
    def connect(self):
        super().connect()
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
http.client.HTTPConnection = HTTPConnection

def wait_port(port):
    for _ in range(500):
        try:
            socket.create_connection(("127.0.0.1", port), 0.1).close(); return
        except OSError:
            time.sleep(0.01)
    raise RuntimeError("server start niet")

def server_hwm(port):
    c = http.client.HTTPConnection("127.0.0.1", port); c.request("GET", "/hwm")
    v = int(c.getresponse().read()); c.close(); return v

def main():
    path, calls = sys.argv[1], int(sys.argv[2])
    x = input_tensor()
    cs = None; srv_hwm = 0
    port = 18000 + os.getpid() % 20000
    srv = None
    if path in ("comfy_json_http", "obsidian_http_keepalive", "atomic_http_newconn_json", "atomic_http_keepalive_binary"):
        srv = subprocess.Popen([sys.executable, __file__, "serve", str(port)])
        wait_port(port)
    t0 = time.perf_counter()
    if path == "ctypes_copy":
        dll = lib()
        for _ in range(calls):
            h = verify_library(LIB)  # per aanroep laden, telkens eerst SHA-256 controleren
            cs = mlp_copy()      # per aanroep allocatie + kopie
            del h
    elif path == "ctypes_zero":
        out = (ctypes.c_double * 3)()
        lib()
        for _ in range(calls):
            cs = mlp_zero(out)
    elif path == "subprocess_json":
        # Obsidian-patroon "voor": per actie een nieuw proces starten en JSON/tekstuitvoer lezen
        for _ in range(calls):
            r = subprocess.run([BIN], capture_output=True, check=True)
            txt = r.stdout.decode().strip()
            cs = json.loads(txt[txt.index("["):])
    elif path == "comfy_json_http":
        payload = json.dumps({"tensor": x}).encode()
        for _ in range(calls):
            c = http.client.HTTPConnection("127.0.0.1", port)
            c.request("POST", "/prompt", payload, {"Content-Type": "application/json"})
            cs = json.loads(c.getresponse().read())["checksum"]
            c.close()
    elif path == "obsidian_http_keepalive":
        payload = json.dumps({"tensor": x}).encode()
        c = http.client.HTTPConnection("127.0.0.1", port)
        for _ in range(calls):
            c.request("POST", "/v1/mlp", payload, {"Content-Type": "application/json"})
            cs = json.loads(c.getresponse().read())["checksum"]
        c.close()
    elif path == "atomic_http_newconn_json":
        payload = json.dumps({"tensor": x}).encode()
        for _ in range(calls):
            c = http.client.HTTPConnection("127.0.0.1", port)
            c.request("POST", "/v1/chat", payload, {"Content-Type": "application/json", "Connection": "close"})
            cs = json.loads(c.getresponse().read())["checksum"]
            c.close()
    elif path == "atomic_http_keepalive_binary":
        payload = struct.pack("<%dd" % N_IN, *x)
        c = http.client.HTTPConnection("127.0.0.1", port)
        for _ in range(calls):
            c.request("POST", "/v1/chat/binary", payload, {"Content-Type": "application/octet-stream"})
            cs = list(struct.unpack("<3d", c.getresponse().read()))
        c.close()
    else:
        raise SystemExit("onbekend pad")
    t1 = time.perf_counter()
    if srv:
        srv_hwm = server_hwm(port)
        srv.terminate(); srv.wait()
    print("%.6f %.6f [%.15g, %.15g, %.15g] %d" % ((t1 - t0) * 1000.0 / calls, t1 - t0, cs[0], cs[1], cs[2], srv_hwm))

if __name__ == "__main__":
    try:
        if sys.argv[1] == "serve":
            serve(int(sys.argv[2]))
        else:
            main()
    except LibraryRefused as ex:
        sys.stderr.write("benchmark: bibliotheek geweigerd: %s\n" % ex)
        raise SystemExit(3)
