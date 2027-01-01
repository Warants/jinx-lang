#![allow(dead_code)]
mod ast;
mod check;
mod codegen_c;
mod codegen_wasm;
mod ir;
mod lexer;
mod parser;
mod audit;
mod sha256;
mod container;
mod sha512;
mod ed25519;
mod sandbox;
mod win_temp;
mod plugin;

use std::process::{exit, Command};

/// M3: exclusieve, privé tijdelijke map (Unix: mode 0700). `create_dir` faalt als het pad al
/// bestaat (ook als het een symlink is), dus een aanvaller kan de map niet vooraf klaarzetten.
/// De Drop-guard ruimt de map altijd op; `run_in_temp` gebruikt geen `exit()` zolang de guard leeft.
struct TempDir { path: std::path::PathBuf }

impl TempDir {
    fn new_exclusive() -> std::io::Result<TempDir> {
        let base = std::env::temp_dir();
        let mut last_err = None;
        for attempt in 0..64u32 {
            let nanos = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0);
            let salt = { let x = Box::new(0u8); (&*x as *const u8 as usize) ^ (attempt as usize).wrapping_mul(0x9E37_79B9) };
            let path = base.join(format!("jnx-run-{}-{}-{:x}-{}", std::process::id(), nanos, salt, attempt));
            let created = {
                #[cfg(windows)]
                { win_temp::create_private_dir(&base, &path) }
                #[cfg(not(windows))]
                {
                    let mut b = std::fs::DirBuilder::new();
                    #[cfg(unix)]
                    { use std::os::unix::fs::DirBuilderExt; b.mode(0o700); }
                    b.create(&path)
                }
            };
            match created {
                Ok(()) => return Ok(TempDir { path }),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => { last_err = Some(e); continue; }
                Err(e) => return Err(e),
            }
        }
        Err(last_err.unwrap_or_else(|| std::io::Error::new(std::io::ErrorKind::AlreadyExists, "cannot create unique temp dir")))
    }
}

impl Drop for TempDir {
    fn drop(&mut self) { let _ = std::fs::remove_dir_all(&self.path); }
}

/// W2: valideert een uitvoerpad tegen Windows-gereserveerde apparaatnamen, UNC-paden,
/// NUL-bytes en onbedoeld overschrijven (zonder `--force`).
pub fn validate_output_path(path: &str, force: bool) -> Result<(), String> {
    if path.is_empty() { return Err("uitvoerpad mag niet leeg zijn".into()); }
    if path.as_bytes().contains(&0) { return Err("uitvoerpad bevat een NUL-byte".into()); }
    if path.starts_with(r"\\") || path.starts_with("//") {
        return Err(format!("UNC-uitvoerpad '{}' is niet toegestaan", path));
    }
    const RESERVED: &[&str] = &[
        "CON", "PRN", "AUX", "NUL",
        "COM0", "COM1", "COM2", "COM3", "COM4", "COM5", "COM6", "COM7", "COM8", "COM9",
        "LPT0", "LPT1", "LPT2", "LPT3", "LPT4", "LPT5", "LPT6", "LPT7", "LPT8", "LPT9",
    ];
    for seg in path.split(['/', '\\']) {
        if seg.is_empty() || seg == "." || seg == ".." { continue; }
        let trimmed = seg.trim_end_matches([' ', '.']);
        let stem = trimmed.split('.').next().unwrap_or("");
        let up = stem.to_ascii_uppercase();
        if RESERVED.contains(&up.as_str()) {
            return Err(format!("uitvoerpad '{}' gebruikt de gereserveerde Windows-apparaatnaam '{}'", path, stem));
        }
    }
    if !force && std::path::Path::new(path).exists() {
        return Err(format!("uitvoerbestand '{}' bestaat al (gebruik --force om te overschrijven)", path));
    }
    Ok(())
}

/// W3: lost een C-compiler veilig op naar een absoluut, bestaand bestandspad.
/// - Als `cc_env` is gezet: moet een absoluut pad zonder '..' zijn (geen relatieve './cc' of werkmap-lookup).
/// - Anders: scant alleen absolute mappen uit `path_env` (slaat lege en relatieve mappen zoals '.' over).
fn resolve_cc_from(cc_env: Option<&str>, path_env: Option<&std::ffi::OsStr>, candidates: &[&str]) -> Result<(std::path::PathBuf, bool), String> {
    let resolved = if let Some(raw) = cc_env.map(str::trim).filter(|s| !s.is_empty()) {
        let p = std::path::PathBuf::from(raw);
        if !p.is_absolute() {
            return Err(format!("CC='{}' moet een absoluut pad naar de C-compiler zijn (relatieve paden en werkmap-lookup zijn geweigerd)", raw));
        }
        if p.components().any(|c| matches!(c, std::path::Component::ParentDir)) {
            return Err(format!("CC='{}' mag geen '..'-segmenten bevatten", raw));
        }
        if !p.is_file() {
            return Err(format!("CC='{}' bestaat niet of is geen gewoon bestand", raw));
        }
        p
    } else {
        let path_val = path_env.ok_or_else(|| "PATH ontbreekt en CC is niet gezet; kan geen C-compiler vinden".to_string())?;
        let exts: &[&str] = if cfg!(windows) { &["", ".exe", ".cmd", ".bat"] } else { &[""] };
        let mut found: Option<std::path::PathBuf> = None;
        'outer: for name in candidates {
            for dir in std::env::split_paths(path_val) {
                if dir.as_os_str().is_empty() || !dir.is_absolute() { continue; }
                for ext in exts {
                    let cand = dir.join(format!("{}{}", name, ext));
                    if cand.is_file() {
                        found = Some(cand);
                        break 'outer;
                    }
                }
            }
        }
        found.ok_or_else(|| "geen C11-compiler gevonden op absolute PATH-mappen (installeer cc/clang/gcc/cl of zet CC=<absoluut pad>)".to_string())?
    };
    let base = resolved.file_name().map(|f| f.to_string_lossy().to_ascii_lowercase()).unwrap_or_default();
    let msvc = base == "cl" || base == "cl.exe" || base.starts_with("clang-cl");
    Ok((resolved, msvc))
}

/// Kiest de C-compiler veilig (W3): absoluut $CC of eerste compiler op absolute PATH-mappen (nooit '.').
fn choose_cc() -> Result<(std::path::PathBuf, bool), String> {
    let candidates: &[&str] = if cfg!(windows) { &["cl", "clang", "gcc", "cc"] } else { &["cc", "clang", "gcc"] };
    let cc_env = std::env::var("CC").ok();
    let path_env = std::env::var_os("PATH");
    resolve_cc_from(cc_env.as_deref(), path_env.as_deref(), candidates)
}

/// Zoekt het bronbestand van een optionele GPU-backend onder `runtime/gpu/` naast het project of executable.
fn resolve_gpu_backend_source(backend: &str) -> Result<std::path::PathBuf, String> {
    let fname = match backend {
        "cpu" => "jx_gpu_cpu.c",
        "metal" => "jx_gpu_metal.m",
        "vulkan" => "jx_gpu_vulkan.c",
        "rocm" => "jx_gpu_rocm.c",
        "nnapi" => "jx_gpu_nnapi.c",
        other => return Err(format!("onbekende --gpu-backend '{}' (ondersteund: cpu, metal, vulkan, rocm, nnapi)", other)),
    };
    // Kandidaat-bases: de werkmap en elke bovenliggende map van het (symlink → reële)
    // executable-pad, zodat runtime/gpu/ gevonden wordt ongeacht waar jnx vandaan wordt
    // aangeroepen (bijv. via een symlink in ~/.local/bin).
    let mut bases: Vec<std::path::PathBuf> = Vec::new();
    if let Ok(cwd) = std::env::current_dir() { bases.push(cwd); }
    if let Ok(exe) = std::env::current_exe() {
        let real = std::fs::canonicalize(&exe).unwrap_or_else(|_| exe.clone());
        let mut dir = if real.is_file() { real.parent().map(|p| p.to_path_buf()) } else { Some(real) };
        while let Some(d) = dir {
            bases.push(d.clone());
            dir = d.parent().map(|p| p.to_path_buf());
        }
    }
    for b in bases {
        let cand = b.join("runtime").join("gpu").join(fname);
        if cand.is_file() { return Ok(cand); }
    }
    Err(format!("kan runtime/gpu/{} niet vinden voor --gpu-backend {}", fname, backend))
}

/// L3: maximale grootte van een .jnx-bronbestand (16 MiB).
const MAX_SOURCE_BYTES: u64 = 16 * 1024 * 1024;

/// Expandeert `include "path"`-directives tekstueel (C-stijl), recursief, met include-once-
/// semantiek: een bestand dat meer dan één keer (of cyclich) wordt opgenomen, wordt maar bij
/// zijn eerste voorkoming uitgevouwd. Het `module`-statement van het opgenomen bestand wordt
/// verwijderd, omdat een programma één module heeft. Pad-lossolutie gebeurt relatief t.o.t.
/// de map van het includerende bestand.
fn expand_includes(src: &str, base_dir: &std::path::Path, visited: &mut Vec<std::path::PathBuf>, depth: usize) -> Result<String, String> {
    const MAX_DEPTH: usize = 32;
    if depth > MAX_DEPTH { return Err(format!("include-te diep (>{})", MAX_DEPTH)); }
    let mut out = String::with_capacity(src.len());
    for line in src.lines() {
        let trimmed = line.trim();
        let is_kw = trimmed == "include" || (trimmed.starts_with("include") && trimmed[7..].starts_with(|c: char| c.is_whitespace()));
        if is_kw {
            let rest = if trimmed.len() > 7 { trimmed[7..].trim() } else { "" };
            if let Some(start) = rest.find('"') {
                if let Some(rel_end) = rest[start + 1..].find('"') {
                    let rel = &rest[start + 1..start + 1 + rel_end];
                    let path = base_dir.join(rel);
                    let canon = std::fs::canonicalize(&path).unwrap_or_else(|_| path.clone());
                    if visited.contains(&canon) { continue; } // include-once / zykel: overslaan
                    let inc_src = match std::fs::read_to_string(&path) {
                        Ok(s) => s,
                        Err(e) => return Err(format!("kan include '{}' niet lezen: {}", rel, e)),
                    };
                    visited.push(canon);
                    // Verwijder het eigen `module ...`-statement van het opgenomen bestand.
                    let mut module_removed = false;
                    let mut sub = String::with_capacity(inc_src.len());
                    for l in inc_src.lines() {
                        let lt = l.trim();
                        let is_module = lt == "module" || (lt.starts_with("module") && lt[6..].starts_with(|c: char| c.is_whitespace()));
                        if !module_removed && is_module { module_removed = true; continue; }
                        sub.push_str(l);
                        sub.push('\n');
                    }
                    let inc_dir = path.parent().unwrap_or(base_dir);
                    let expanded = expand_includes(&sub, inc_dir, visited, depth + 1)?;
                    out.push_str(&expanded);
                    continue;
                }
            }
            // `include` zonder geldige string-literal: laat de regel zoals hij is (wordt een parse-fout).
        }
        out.push_str(line);
        out.push('\n');
    }
    Ok(out)
}

/// Leest en parseert een .jnx-bestand. Geeft ook de tokenstroom terug (voor de AST-audit).
fn load_full(path: &str) -> (ast::Module, Vec<lexer::Token>) {
    let meta = match std::fs::metadata(path) {
        Ok(m) => m,
        Err(e) => { eprintln!("jnx: cannot read {}: {}", path, e); exit(2); }
    };
    if meta.is_file() && meta.len() > MAX_SOURCE_BYTES {
        eprintln!("jnx: {}: error: source file is {} bytes, which exceeds the 16 MB limit ({} bytes)", path, meta.len(), MAX_SOURCE_BYTES);
        exit(1);
    }
    let bytes = match std::fs::read(path) {
        Ok(b) => b,
        Err(e) => { eprintln!("jnx: cannot read {}: {}", path, e); exit(2); }
    };
    if bytes.len() as u64 > MAX_SOURCE_BYTES {
        eprintln!("jnx: {}: error: source file is {} bytes, which exceeds the 16 MB limit ({} bytes)", path, bytes.len(), MAX_SOURCE_BYTES);
        exit(1);
    }
    if bytes.len() >= 8 && bytes[..8] == container::MAGIC {
        eprintln!("jnx: {}: error: dit is een single-file JNX-container; controleer met 'jnx verify' of bekijk met 'jnx unpack --list'", path);
        exit(1);
    }
    // L2: ingebedde NUL-bytes worden geweigerd (geen stille C-string-truncatie).
    if let Some(pos) = bytes.iter().position(|b| *b == 0) {
        let line = bytes[..pos].iter().filter(|b| **b == b'\n').count() + 1;
        let col = pos - bytes[..pos].iter().rposition(|b| *b == b'\n').map(|i| i + 1).unwrap_or(0) + 1;
        eprintln!("{}:{}:{}: error: NUL byte (\\0) is not allowed in .jnx source", path, line, col);
        exit(1);
    }
    let src = match String::from_utf8(bytes) {
        Ok(s) => s,
        Err(e) => { eprintln!("jnx: cannot read {}: source is not valid UTF-8 ({})", path, e); exit(2); }
    };
    // Vouw `include "..."`-directives uit vóór het lexen (C-stijl, recursief, include-once).
    let base_dir = std::path::Path::new(path).parent()
        .map(|p| p.to_path_buf())
        .unwrap_or_else(|| std::path::PathBuf::from("."));
    let root_canon = std::fs::canonicalize(path).unwrap_or_else(|_| std::path::PathBuf::from(path));
    let mut visited = vec![root_canon];
    let src = match expand_includes(&src, &base_dir, &mut visited, 0) {
        Ok(s) => s,
        Err(e) => { eprintln!("{}: error: {}", path, e); exit(1); }
    };
    let toks = match lexer::Lexer::new(&src).lex() {
        Ok(t) => t,
        Err((sp, msg)) => { eprintln!("{}:{}:{}: error: {}", path, sp.line, sp.col, msg); exit(1); }
    };
    match parser::parse(toks.clone()) {
        Ok(m) => (m, toks),
        Err(e) => { eprintln!("{}:{}:{}: error: {}", path, e.span.line, e.span.col, e.msg); exit(1); }
    }
}

/// N4: expliciete allowlist van extern-symbolen (`--allow-extern-fn=<naam>`), of `None`.
static EXTERN_FNS: std::sync::OnceLock<Option<Vec<String>>> = std::sync::OnceLock::new();
fn extern_fns() -> Option<&'static [String]> { EXTERN_FNS.get().and_then(|o| o.as_deref()) }

fn check_or_exit(path: &str, m: &ast::Module, allow_extern: bool) {
    let errs = check::check_with_extern_fns(m, allow_extern, extern_fns());
    for d in &errs { eprintln!("{}:{}:{}: error: {}", path, d.span.line, d.span.col, d.msg); }
    if !errs.is_empty() {
        eprintln!("{}: {} error{}", path, errs.len(), if errs.len() == 1 { "" } else { "s" });
        exit(1);
    }
}


fn usage() -> ! {
    eprintln!("usage: jnx check <file.jnx> [--allow-extern] [--no-extern] [--audit-json]\n       jnx ast <file.jnx>\n       jnx ir <file.jnx> [--allow-extern] [--no-extern]\n       jnx run <file.jnx|container.jnx> [--emit-c <out.c>] [--allow-extern] [--no-extern] [--timeout <sec>] [--max-mem-mb <MiB>] [--allow-unsigned] [--pubkey <pub>] [--key-file <sleutel>]\n       jnx keygen <pad>\n       jnx sign <container.jnx> --ed25519 <privesleutel>\n       jnx verify <container.jnx> --pubkey <pub>\n       jnx build --shared <file.jnx> -o <lib.so> [--allow-extern] [--no-extern]\n\n  extern \"C\" is standaard uitgeschakeld (veilig-by-default); --allow-extern is de opt-in.
  --allow-extern-fn=<naam> staat alleen de genoemde (niet-geblokkeerde) extern-symbolen toe (herhaalbaar).\n  --no-extern is een expliciete alias voor de standaard (extern uit).");
    exit(2)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() >= 2 {
        let rest = &args[2.min(args.len())..];
        match args[1].as_str() {
            "pack" => container::cmd_pack(rest),
            "sign" => container::cmd_sign(rest),
            "verify" => container::cmd_verify(rest),
            "unpack" => container::cmd_unpack(rest),
            "keygen" => container::cmd_keygen(rest),
            "plugin-verify" | "plugin-hash" => plugin::cmd_plugin(&args[1], rest),
            _ => {}
        }
    }
    if args.len() < 3 { usage(); }
    let cmd = args[1].as_str();
    // Opties mogen vóór of na het bestand staan.
    let mut allow_extern = false;
    let mut extern_fn_list: Vec<String> = Vec::new();
    let mut extern_fn_given = false;
    let mut force_no_extern = false;
    let mut audit_json = false;
    let mut shared = false;
    let mut debug = false;
    let mut force = false;
    let mut target: Option<String> = None;
    let mut gpu_backend: Option<String> = None;
    let mut emit_c: Option<String> = None;
    let mut out_lib: Option<String> = None;
    let mut timeout_s: u64 = sandbox::DEFAULT_TIMEOUT_S;
    let mut max_mem_mb: u64 = sandbox::DEFAULT_MAX_MEM_MB;
    let mut allow_unsigned = false;
    let mut pubkey_file: Option<String> = None;
    let mut key_file: Option<String> = None;
    let mut positional: Vec<&str> = Vec::new();
    let mut i = 2;
    while i < args.len() {
        let a = args[i].as_str();
        if a == "--allow-extern" && matches!(cmd, "check" | "ir" | "run" | "build") {
            allow_extern = true;
        } else if (a.starts_with("--allow-extern-fn=") || a == "--allow-extern-fn") && matches!(cmd, "check" | "ir" | "run" | "build") {
            // N4: expliciete allowlist; `--allow-extern-fn=<naam>` (herhaalbaar, of komma-gescheiden).
            let val = if a == "--allow-extern-fn" {
                i += 1;
                match args.get(i) { Some(v) => v.clone(), None => { eprintln!("jnx: --allow-extern-fn verwacht een symboolnaam (--allow-extern-fn=<naam>)"); exit(2); } }
            } else { a["--allow-extern-fn=".len()..].to_string() };
            for n in val.split(',') {
                let ok = !n.is_empty() && n.chars().enumerate().all(|(k, c)| c == '_' || c.is_ascii_alphabetic() || (k > 0 && c.is_ascii_digit()));
                if !ok { eprintln!("jnx: ongeldige symboolnaam '{}' bij --allow-extern-fn (verwacht een C-identifier)", n); exit(2); }
                if crate::audit::is_dangerous_extern(n) { eprintln!("jnx: '{}' is een geblokkeerd extern-symbool en kan niet met --allow-extern-fn worden toegestaan", n); exit(2); }
                if !extern_fn_list.iter().any(|x| x == n) { extern_fn_list.push(n.to_string()); }
            }
            extern_fn_given = true;
        } else if a == "--no-extern" && matches!(cmd, "check" | "ir" | "run" | "build") {
            force_no_extern = true;
        } else if a == "--debug" && (cmd == "run" || cmd == "build") {
            debug = true;
        } else if a == "--audit-json" && cmd == "check" {
            audit_json = true;
        } else if a == "--shared" && cmd == "build" {
            shared = true;
        } else if a == "--force" && (cmd == "run" || cmd == "build") {
            force = true;
        } else if a == "--target" && cmd == "build" {
            i += 1;
            match args.get(i) { Some(v) => target = Some(v.clone()), None => { eprintln!("jnx build: --target verwacht een doel (wasm, riscv64)"); exit(2); } }
        } else if a == "--gpu-backend" && (cmd == "run" || cmd == "build") {
            i += 1;
            match args.get(i) { Some(v) => gpu_backend = Some(v.clone()), None => { eprintln!("jnx: --gpu-backend verwacht cpu, metal, vulkan, rocm of nnapi"); exit(2); } }
        } else if a == "--timeout" && cmd == "run" {
            i += 1;
            match args.get(i).and_then(|v| v.parse::<u64>().ok()) { Some(v) => timeout_s = v, None => { eprintln!("jnx run: --timeout verwacht een geheel aantal seconden (0 = uit)"); exit(2); } }
        } else if a == "--max-mem-mb" && cmd == "run" {
            i += 1;
            match args.get(i).and_then(|v| v.parse::<u64>().ok()) { Some(v) => max_mem_mb = v, None => { eprintln!("jnx run: --max-mem-mb verwacht een geheel aantal MiB (0 = uit)"); exit(2); } }
        } else if a == "--allow-unsigned" && cmd == "run" {
            allow_unsigned = true;
        } else if a == "--pubkey" && cmd == "run" {
            i += 1;
            match args.get(i) { Some(o) if pubkey_file.is_none() => pubkey_file = Some(o.clone()), _ => usage() }
        } else if a == "--key-file" && cmd == "run" {
            i += 1;
            match args.get(i) { Some(o) if key_file.is_none() => key_file = Some(o.clone()), _ => usage() }
        } else if a == "--emit-c" && (cmd == "run" || cmd == "build") {
            i += 1;
            match args.get(i) { Some(o) if emit_c.is_none() => emit_c = Some(o.clone()), _ => usage() }
        } else if a == "-o" && cmd == "build" {
            i += 1;
            match args.get(i) { Some(o) if out_lib.is_none() => out_lib = Some(o.clone()), _ => usage() }
        } else if a.starts_with("--") || a == "-o" {
            usage();
        } else {
            positional.push(a);
        }
        i += 1;
    }
    if positional.len() != 1 { usage(); }
    // --allow-extern-fn=<naam> is ook een opt-in voor extern, maar dan alleen voor de genoemde symbolen.
    let allow_extern = allow_extern || extern_fn_given;
    // --no-extern wint altijd van --allow-extern (expliciet "uit").
    let allow_extern = allow_extern && !force_no_extern;
    let _ = EXTERN_FNS.set(if extern_fn_given && !force_no_extern { Some(extern_fn_list) } else { None });
    let mut path: &str = positional[0];
    let limits = sandbox::Limits { timeout_s, max_mem_mb, debug };
    // Single-file container: alleen jnx run voert die uit, na integriteits- en handtekeningcontrole.
    let mut container_src: Option<std::path::PathBuf> = None;
    let container_guard: Option<TempDir>;
    if cmd == "run" && container::file_is_container(path) {
        let src = match container::source_for_run(path, allow_unsigned, key_file.as_deref(), pubkey_file.as_deref(), MAX_SOURCE_BYTES) {
            container::RunSource::Ok(b, _status) => b,
            container::RunSource::Refused(e) => { eprintln!("jnx run: {}: geweigerd: {}", path, e); exit(1); }
            container::RunSource::Invalid(e) => { eprintln!("jnx run: {}: ONGELDIG: {}", path, e); exit(1); }
        };
        let t = match TempDir::new_exclusive() { Ok(t) => t, Err(e) => { eprintln!("jnx: cannot create temp dir: {}", e); exit(2); } };
        let sp = t.path.join("container_bron.jnx");
        if let Err(e) = std::fs::write(&sp, &src) { eprintln!("jnx: cannot write extracted source: {}", e); drop(t); exit(2); }
        container_src = Some(sp);
        container_guard = Some(t);
        // Standaard geen extern "C" uit containers; alleen expliciete --allow-extern (en niet --no-extern).
    } else {
        container_guard = None;
        if allow_unsigned || pubkey_file.is_some() || key_file.is_some() {
            eprintln!("jnx run: --allow-unsigned, --pubkey en --key-file gelden alleen voor een single-file JNX-container");
            exit(2);
        }
    }
    let container_path_owned: Option<String> = container_src.as_ref().map(|p| p.to_string_lossy().into_owned());
    if let Some(cp) = container_path_owned.as_deref() { path = cp; }
    let _ = &container_guard;
    if audit_json {
        audit_json_report(path, allow_extern);
    }
    let (module, _toks) = load_full(path);
    match cmd {
        "ast" => {
            print!("{}", ast::print_module(&module));
            check_or_exit(path, &module, false);
        }
        "check" => {
            check_or_exit(path, &module, allow_extern);
            println!("{}: ok", path);
        }
        "ir" => {
            check_or_exit(path, &module, allow_extern);
            print!("{}", ir::print_ir(&ir::lower(&module)));
        }
        "run" => {
            check_or_exit(path, &module, allow_extern);
            let c = generate_or_exit(path, &module);
            let tmp = match TempDir::new_exclusive() {
                Ok(t) => t,
                Err(e) => { eprintln!("jnx: cannot create temp dir: {}", e); exit(2); }
            };
            let code = run_in_temp(path, &c, &tmp.path, emit_c.as_deref(), debug, force, gpu_backend.as_deref(), &limits);
            drop(tmp);
            exit(code);
        }
        "build" => {
            if let Some(ref tgt) = target {
                match tgt.as_str() {
                    "wasm" => {
                        let out = match out_lib { Some(o) => o, None => { eprintln!("jnx build --target wasm: ontbrekende uitvoer; gebruik -o <out.wasm>"); exit(2); } };
                        if let Err(e) = validate_output_path(&out, force) { eprintln!("jnx build: {}", e); exit(1); }
                        check_or_exit(path, &module, allow_extern);
                        let irm = ir::lower(&module);
                        let wasm = match codegen_wasm::generate(&irm) {
                            Ok(b) => b,
                            Err(errs) => { for e in errs { eprintln!("{}: error: {}", path, e); } exit(1); }
                        };
                        if let Err(e) = std::fs::write(&out, &wasm) { eprintln!("jnx build: kan {} niet schrijven: {}", out, e); exit(2); }
                        println!("{}: wasm module -> {} ({} bytes)", path, out, wasm.len());
                        exit(0);
                    }
                    "riscv64" => {
                        if out_lib.is_none() && emit_c.is_none() {
                            eprintln!("jnx build --target riscv64: ontbrekende uitvoer; gebruik -o <out> en/of --emit-c <out.c>");
                            exit(2);
                        }
                        if let Some(ref o) = out_lib {
                            if let Err(e) = validate_output_path(o, force) { eprintln!("jnx build: {}", e); exit(1); }
                        }
                        if let Some(ref ec) = emit_c {
                            if let Err(e) = validate_output_path(ec, force) { eprintln!("jnx build --emit-c: {}", e); exit(1); }
                        }
                        check_or_exit(path, &module, allow_extern);
                        let c = generate_or_exit(path, &module);
                        exit(build_riscv64(path, &c, out_lib.as_deref(), emit_c.as_deref(), debug, gpu_backend.as_deref()));
                    }
                    _ => {
                        eprintln!("jnx build: onbekend --target '{}' (ondersteund: wasm, riscv64)", tgt);
                        exit(2);
                    }
                }
            }
            if !shared { eprintln!("jnx build: gebruik 'jnx build --shared <file.jnx> -o <lib.so>', 'jnx build --target wasm <file.jnx> -o <out.wasm>' of 'jnx build --target riscv64 <file.jnx> -o <out>'"); exit(2); }
            let out = match out_lib { Some(o) => o, None => { eprintln!("jnx build --shared: ontbrekende uitvoer; gebruik -o <lib.so>"); exit(2); } };
            check_or_exit(path, &module, allow_extern);
            let c = generate_or_exit(path, &module);
            exit(build_shared(path, &c, &out, debug, force, gpu_backend.as_deref()));
        }
        _ => usage(),
    }
}

fn generate_or_exit(path: &str, module: &ast::Module) -> String {
    let irm = ir::lower(module);
    match codegen_c::generate(&irm) {
        Ok(c) => c,
        Err(errs) => { for e in errs { eprintln!("{}: error: {}", path, e); } exit(1); }
    }
}

/// Zoekt een veilige, absolute RISC-V 64-bit cross-compiler (zonder huidige werkmap / W3).
fn choose_riscv64_cc() -> Option<(std::path::PathBuf, bool)> {
    if let Ok(env_cc) = std::env::var("RISCV64_CC") {
        let p = std::path::PathBuf::from(&env_cc);
        if p.is_absolute()
            && !p.components().any(|c| matches!(c, std::path::Component::ParentDir))
            && p.is_file()
        {
            let is_clang = p.file_name().and_then(|n| n.to_str()).map(|s| s.contains("clang")).unwrap_or(false);
            return Some((p, is_clang));
        }
        return None;
    }
    let candidates = [
        "/usr/bin/riscv64-linux-gnu-gcc",
        "/usr/local/bin/riscv64-linux-gnu-gcc",
        "/usr/bin/riscv64-unknown-linux-gnu-gcc",
        "/usr/local/bin/riscv64-unknown-linux-gnu-gcc",
    ];
    for c in candidates {
        let p = std::path::PathBuf::from(c);
        if p.is_file() { return Some((p, false)); }
    }
    // clang --target=riscv64-linux-gnu werkt alleen als een riscv64 sysroot aanwezig is.
    let clang_p = std::path::PathBuf::from("/usr/bin/clang");
    if clang_p.is_file() && std::path::Path::new("/usr/riscv64-linux-gnu").is_dir() {
        return Some((clang_p, true));
    }
    None
}

/// `jnx build --target riscv64`: genereert strikt portabele C11-code en cross-compileert
/// voor riscv64-linux-gnu als een cross-compiler aanwezig is.
fn build_riscv64(path: &str, c: &str, out: Option<&str>, emit_c: Option<&str>, debug: bool, gpu_backend: Option<&str>) -> i32 {
    if let Some(ec) = emit_c {
        if let Err(e) = std::fs::write(ec, c) {
            eprintln!("jnx build --target riscv64: kan {} niet schrijven: {}", ec, e);
            return 2;
        }
        println!("{}: riscv64 C11 -> {} ({} bytes)", path, ec, c.len());
    }
    let out_path = match out {
        Some(o) => o,
        None => return 0,
    };
    let gpu_src = match gpu_backend {
        Some(b) => match resolve_gpu_backend_source(b) {
            Ok(p) => Some(p),
            Err(e) => { eprintln!("jnx build --target riscv64: {}", e); return 2; }
        },
        None => None,
    };
    let (cc, is_clang) = match choose_riscv64_cc() {
        Some(v) => v,
        None => {
            eprintln!("jnx build --target riscv64: geen RISC-V cross-compiler gevonden (verwacht riscv64-linux-gnu-gcc of clang met /usr/riscv64-linux-gnu sysroot, of zet RISCV64_CC). Gebruik --emit-c <out.c> om strikt portabele C11-broncode uit te schrijven.");
            return 2;
        }
    };
    let tmp = match TempDir::new_exclusive() {
        Ok(t) => t,
        Err(e) => { eprintln!("jnx build --target riscv64: kan temp-map niet maken: {}", e); return 2; }
    };
    let cfile = tmp.path.join("riscv64_out.c");
    if let Err(e) = std::fs::write(&cfile, c) {
        eprintln!("jnx build --target riscv64: kan C niet schrijven: {}", e);
        return 2;
    }
    let mut cmd = Command::new(&cc);
    if is_clang { cmd.arg("--target=riscv64-linux-gnu"); }
    if debug {
        cmd.args(["-std=c11", "-O1", "-g", "-Wall", "-Wextra", "-fstack-protector-strong"]);
    } else {
        cmd.args(["-std=c11", "-O2", "-Wall", "-Wextra", "-fstack-protector-strong"]);
    }
    if let Some(ref gp) = gpu_src { cmd.arg("-DJX_GPU_LINKED").arg(gp); }
    cmd.arg(&cfile).arg("-o").arg(out_path).arg("-lm");
    if gpu_src.is_some() { cmd.arg("-ldl"); }
    match cmd.output() {
        Ok(o) if o.status.success() => {
            println!("{}: riscv64 binary -> {}", path, out_path);
            0
        }
        Ok(o) => {
            eprint!("{}", String::from_utf8_lossy(&o.stdout));
            eprint!("{}", String::from_utf8_lossy(&o.stderr));
            eprintln!("jnx build --target riscv64: cross-compilatie mislukt");
            1
        }
        Err(e) => {
            eprintln!("jnx build --target riscv64: kan '{}' niet starten: {}", cc.display(), e);
            2
        }
    }
}

/// `jnx build --shared`: compileert de gegenereerde C11 als gedeelde bibliotheek met een
/// veilige, geversioneerde C-ABI-wrapper (`jx_abi_validate_buf`, `jx_shared_run`, `jx_abi_last_error`).
/// N9: runtime-fouten (OOB, OOM, regio vol, deling door 0) roepen geen `abort()` aan maar geven
/// een foutcode terug via `setjmp`/`longjmp`.
fn build_shared(path: &str, c: &str, out: &str, debug: bool, force: bool, gpu_backend: Option<&str>) -> i32 {
    if let Err(e) = validate_output_path(out, force) {
        eprintln!("jnx build --shared: {}", e);
        return 1;
    }
    let tmp = match TempDir::new_exclusive() {
        Ok(t) => t,
        Err(e) => { eprintln!("jnx: cannot create temp dir: {}", e); return 2; }
    };
    let cfile = tmp.path.join("out.c");
    let mut src = String::from("#define JX_SHARED_LIB 1\n#define main jx_module_main\n");
    src.push_str(c);
    src.push_str(SHARED_ABI_C);
    if let Err(e) = std::fs::write(&cfile, src) { eprintln!("jnx: cannot write C: {}", e); return 2; }
    let gpu_src = match gpu_backend {
        Some(b) => match resolve_gpu_backend_source(b) {
            Ok(p) => Some(p),
            Err(e) => { eprintln!("jnx build --shared: {}", e); return 2; }
        },
        None => None,
    };
    let (cc, msvc) = match choose_cc() {
        Ok(v) => v,
        Err(e) => { eprintln!("jnx: {}", e); return 2; }
    };
    let mut cmd = Command::new(&cc);
    if msvc {
        cmd.arg("/nologo").arg("/std:c11");
        if debug {
            cmd.arg("/Od").arg("/Zi").arg("/fsanitize=address");
        } else {
            cmd.arg("/O2");
        }
        cmd.arg("/W3").arg("/LD");
        if let Some(ref gp) = gpu_src { cmd.arg("/DJX_GPU_LINKED").arg(gp); }
        cmd.arg(&cfile);
        cmd.arg(format!("/Fe:{}", out));
        cmd.arg(format!("/Fo:{}\\", tmp.path.display()));
    } else {
        if debug {
            // Laag 6: debug-build met ASan + UBSan (+ LSan via ASan op Linux), stack-protector en _FORTIFY_SOURCE.
            cmd.args(["-std=c11", "-O1", "-g", "-Wall", "-Wextra", "-Werror", "-shared", "-fPIC", "-fsanitize=address,undefined", "-fno-sanitize-recover=all", "-fstack-protector-strong", "-D_FORTIFY_SOURCE=2"]);
        } else {
            cmd.args(["-std=c11", "-O3", "-Wall", "-Wextra", "-Werror", "-shared", "-fPIC", "-fstack-protector-strong"]);
        }
        if let Some(ref gp) = gpu_src { cmd.arg("-DJX_GPU_LINKED").arg(gp); }
        cmd.arg(&cfile).arg("-o").arg(out).arg("-lm");
        if gpu_src.is_some() { cmd.arg("-ldl"); }
    }
    let code = match cmd.output() {
        Ok(o) if o.status.success() => { println!("{}: shared library -> {}", path, out); 0 }
        Ok(o) => {
            eprint!("{}", String::from_utf8_lossy(&o.stdout));
            eprint!("{}", String::from_utf8_lossy(&o.stderr));
            eprintln!("jnx: C compilation failed"); 1 }
        Err(e) => { eprintln!("jnx: cannot run C compiler '{}': {} (install a C11 compiler or set CC)", cc.display(), e); 2 }
    };
    drop(tmp);
    code
}

/// Veilige, geversioneerde C-ABI-wrapper die aan elke gedeelde JNX-bibliotheek wordt toegevoegd (N9 + N15).
const SHARED_ABI_C: &str = r#"

/* ---- JNX veilige C-ABI-wrapper (jnx build --shared, v1.1 / 1001) ---- */
#if defined(_WIN32)
#define JX_SHARED_EXPORT __declspec(dllexport)
#else
#define JX_SHARED_EXPORT __attribute__((visibility("default")))
#endif

#define JX_ABI_VERSION_CURRENT 1001u

typedef struct {
    uint32_t abi_version;  /* moet JX_ABI_VERSION_CURRENT (1001) zijn */
    uint32_t struct_size;  /* moet sizeof(jx_buf_t) zijn */
    void *data;
    int64_t len;           /* aantal elementen */
    int64_t bytes;         /* aantal bytes in data */
    int32_t dtype;         /* JX_ABI_DTYPE_* */
    int32_t ndim;          /* aantal dimensies (1..8) */
    int64_t dims[8];       /* dimensies; elke dimensie moet > 0 zijn */
} jx_buf_t;

enum { JX_ABI_OK = 0, JX_ABI_ERR_ABI_MISMATCH = 1, JX_ABI_ERR_DTYPE = 2, JX_ABI_ERR_SHAPE = 3,
       JX_ABI_ERR_NULL = 4, JX_ABI_ERR_BYTES = 7, JX_ABI_ERR_OVERFLOW = 9, JX_ABI_ERR_NO_MAIN = 10,
       JX_ABI_ERR_RUNTIME = 11 };
enum { JX_ABI_DTYPE_F32 = 0, JX_ABI_DTYPE_F64 = 1, JX_ABI_DTYPE_F16 = 2, JX_ABI_DTYPE_BF16 = 3, JX_ABI_DTYPE_FP8 = 4 };

static size_t jx_abi_dtype_size(int32_t dtype) {
    switch (dtype) {
        case JX_ABI_DTYPE_F32: return 4;
        case JX_ABI_DTYPE_F64: return 8;
        case JX_ABI_DTYPE_F16: return 2;
        case JX_ABI_DTYPE_BF16: return 2;
        case JX_ABI_DTYPE_FP8: return 1;
        default: return 0;
    }
}

/* Valideert een buffer van de aanroeper zonder ooit af te breken (N15):
   abi_version, struct_size, NULL-pointer, ndim in 1..8, elke dimensie > 0,
   product(dims) == len zonder overflow, geldige dtype, en bytes >= len * dtype_size zonder overflow. */
JX_SHARED_EXPORT int32_t jx_abi_validate_buf(const jx_buf_t *buf) {
    int32_t d;
    uint64_t product = 1;
    size_t es;
    if (buf == NULL) return JX_ABI_ERR_NULL;
    if (buf->abi_version != JX_ABI_VERSION_CURRENT || buf->struct_size != (uint32_t)sizeof(jx_buf_t)) {
        return JX_ABI_ERR_ABI_MISMATCH;
    }
    if (buf->data == NULL) return JX_ABI_ERR_NULL;
    es = jx_abi_dtype_size(buf->dtype);
    if (es == 0) return JX_ABI_ERR_DTYPE;
    if (buf->ndim < 1 || buf->ndim > 8) return JX_ABI_ERR_SHAPE;
    for (d = 0; d < buf->ndim; d++) {
        uint64_t dim = (uint64_t)buf->dims[d];
        if (buf->dims[d] <= 0) return JX_ABI_ERR_SHAPE;
        if (product > UINT64_MAX / dim) return JX_ABI_ERR_OVERFLOW;
        product *= dim;
    }
    if (buf->len <= 0 || (uint64_t)buf->len != product) return JX_ABI_ERR_SHAPE;
    if (product > (uint64_t)SIZE_MAX / (uint64_t)es) return JX_ABI_ERR_OVERFLOW;
    if (buf->bytes < 0 || (uint64_t)buf->bytes < product * (uint64_t)es) return JX_ABI_ERR_BYTES;
    return JX_ABI_OK;
}

JX_SHARED_EXPORT int32_t jx_abi_version(void) { return (int32_t)JX_ABI_VERSION_CURRENT; }
JX_SHARED_EXPORT const char *jx_abi_last_error(void) { return jx_err_msg; }

/* Voert het JNX-programma uit nadat de uitvoerbuffer is gevalideerd (moet f64 met >= 3 elementen zijn).
   N9: vangt elke runtime-fout (OOB, regio vol, OOM, deling door 0) af met setjmp/longjmp en geeft
   JX_ABI_ERR_RUNTIME terug in plaats van het hostproces met abort() te beëindigen. */
JX_SHARED_EXPORT int32_t jx_shared_run(jx_buf_t *out) {
    int32_t rc = jx_abi_validate_buf(out);
    if (rc != JX_ABI_OK) return rc;
    if (out->dtype != JX_ABI_DTYPE_F64 || out->len < 3) return JX_ABI_ERR_SHAPE;
    jx_err_code = 0;
    jx_err_msg[0] = '\0';
    jx_err_active = 1;
    if (setjmp(jx_err_jmp) != 0) {
        jx_err_active = 0;
        return jx_err_code ? jx_err_code : JX_ABI_ERR_RUNTIME;
    }
    {
        int32_t mrc = jx_module_main();
        jx_err_active = 0;
        return mrc;
    }
}
"#;

/// B6: `jnx check --audit-json`. Print een JSON-rapport vanaf de echte lexer/AST.
/// Bij lex-/parsefouten of geweigerde bestanden (te groot, NUL) wordt ook geldige JSON
/// met `ok: false` en de foutmelding als finding geprint.
fn audit_json_report(path: &str, allow_extern: bool) -> ! {
    let fail = |msg: String| -> ! {
        println!("{{\"ok\": false, \"file\": {}, \"max_nesting\": 0, \"extern_count\": 0, \"extern_symbols\": [], \"unsafe_blocks\": 0, \"regions\": [], \"findings\": [{{\"severity\": \"HOOG\", \"line\": 0, \"message\": {}}}]}}", audit::json_str(path), audit::json_str(&msg));
        exit(1)
    };
    let meta = match std::fs::metadata(path) {
        Ok(m) => m,
        Err(e) => { eprintln!("jnx: cannot read {}: {}", path, e); exit(2); }
    };
    if meta.is_file() && meta.len() > MAX_SOURCE_BYTES { fail(format!("source file exceeds the 16 MB limit ({} bytes)", meta.len())); }
    let bytes = match std::fs::read(path) { Ok(b) => b, Err(e) => { eprintln!("jnx: cannot read {}: {}", path, e); exit(2); } };
    if bytes.len() as u64 > MAX_SOURCE_BYTES { fail(format!("source file exceeds the 16 MB limit ({} bytes)", bytes.len())); }
    if bytes.contains(&0) { fail("NUL byte (\\0) in .jnx source".into()); }
    let src = match String::from_utf8(bytes) { Ok(s) => s, Err(_) => fail("source is not valid UTF-8".into()) };
    let toks = match lexer::Lexer::new(&src).lex() { Ok(t) => t, Err((sp, msg)) => fail(format!("{}:{}: lex error: {}", path, sp.line, msg)) };
    let module = match parser::parse(toks.clone()) { Ok(m) => m, Err(e) => fail(format!("{}:{}: parse error: {}", path, e.span.line, e.msg)) };
    let a = audit::audit(&module, &toks);
    // Beleid: extern wordt beoordeeld zoals opgegeven; gevaarlijke symbolen altijd.
    let errs = check::check_with_extern_fns(&module, allow_extern, extern_fns());
    let mut findings: Vec<(String, usize, String)> = Vec::new();
    for d in &errs {
        let sev = if d.msg.contains("dangerous extern symbol") { "KRITIEK" } else { "HOOG" };
        findings.push((sev.into(), d.span.line, d.msg.clone()));
    }
    const MAX_REGION_BYTES: i128 = 16 * 1024 * 1024 * 1024;
    for r in &a.regions {
        if let Some(b) = r.bytes {
            if b > MAX_REGION_BYTES {
                findings.push(("HOOG".into(), r.line, format!("region '{}' has a budget of {} (> 16 GiB): risk of memory DoS", r.name, r.budget)));
            }
        }
    }
    let ok = findings.is_empty();
    let mut o = String::new();
    o.push_str(&format!("{{\"ok\": {}, \"file\": {}, \"max_nesting\": {}, \"extern_count\": {}, \"extern_blocks\": {}, ", ok, audit::json_str(path), a.max_nesting, a.extern_symbols.len(), a.extern_blocks));
    o.push_str("\"extern_symbols\": [");
    o.push_str(&a.extern_symbols.iter().map(|s| audit::json_str(s)).collect::<Vec<_>>().join(", "));
    o.push_str(&format!("], \"unsafe_blocks\": {}, \"allow_extern\": {}, \"regions\": [", a.unsafe_blocks, allow_extern));
    o.push_str(&a.regions.iter().map(|r| format!("{{\"name\": {}, \"budget\": {}, \"bytes\": {}, \"device\": {}, \"line\": {}}}", audit::json_str(&r.name), audit::json_str(&r.budget), r.bytes.map(|b| b.to_string()).unwrap_or_else(|| "null".into()), audit::json_str(&r.device), r.line)).collect::<Vec<_>>().join(", "));
    o.push_str("], \"findings\": [");
    o.push_str(&findings.iter().map(|(s, l, m)| format!("{{\"severity\": {}, \"line\": {}, \"message\": {}}}", audit::json_str(s), l, audit::json_str(m))).collect::<Vec<_>>().join(", "));
    o.push_str("]}");
    println!("{}", o);
    exit(if ok { 0 } else { 1 })
}


fn run_cache_enabled(debug: bool, gpu_backend: Option<&str>) -> bool {
    if debug || gpu_backend.is_some() { return false; }
    !matches!(std::env::var("JNX_NO_CACHE").as_deref(), Ok(v) if !v.is_empty() && v != "0")
}

fn run_cache_key(cc: &std::path::Path, msvc: bool, c: &str) -> String {
    let mut buf = Vec::with_capacity(64 + c.len());
    buf.extend_from_slice(b"jnx-run-cache-v1\0");
    buf.extend_from_slice(cc.to_string_lossy().as_bytes());
    buf.push(0);
    buf.extend_from_slice(if msvc { b"msvc-O2" } else { b"c11-O3-sp" });
    buf.push(0);
    buf.extend_from_slice(c.as_bytes());
    sha256::hex(&sha256::sha256(&buf))
}

fn run_cache_dir() -> Option<std::path::PathBuf> {
    let dir = std::env::temp_dir().join("jnx-cache");
    if let Ok(meta) = std::fs::symlink_metadata(&dir) {
        if meta.file_type().is_symlink() || !meta.is_dir() { return None; }
        return Some(dir);
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        std::fs::DirBuilder::new().mode(0o700).create(&dir).ok()?;
    }
    #[cfg(not(unix))]
    {
        std::fs::create_dir(&dir).ok()?;
    }
    Some(dir)
}

fn try_store_cached_bin(src: &std::path::Path, dst: &std::path::Path) {
    let Some(parent) = dst.parent() else { return; };
    let tmp = parent.join(format!(".tmp-{}-{}", std::process::id(),
        std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0)));
    if std::fs::copy(src, &tmp).is_ok() {
        let _ = std::fs::rename(&tmp, dst);
        let _ = std::fs::remove_file(&tmp);
    }
}

/// Compileert en draait de gegenereerde C in `dir`. Geeft de exitcode terug in plaats van
/// `exit()` aan te roepen, zodat de TempDir-guard de map op elk pad opruimt.
fn run_in_temp(path: &str, c: &str, dir: &std::path::Path, emit_c: Option<&str>, debug: bool, force: bool, gpu_backend: Option<&str>, limits: &sandbox::Limits) -> i32 {
    let _ = path;
    let cfile = dir.join("out.c");
    let bin = dir.join(if cfg!(windows) { "out.exe" } else { "out" });
    if let Err(e) = std::fs::write(&cfile, c) { eprintln!("jnx: cannot write C: {}", e); return 2; }
    if let Some(out) = emit_c {
        if let Err(e) = validate_output_path(out, force) { eprintln!("jnx run --emit-c: {}", e); return 1; }
        if let Err(e) = std::fs::write(out, c) { eprintln!("jnx: cannot write {}: {}", out, e); return 2; }
    }
    let gpu_src = match gpu_backend {
        Some(b) => match resolve_gpu_backend_source(b) {
            Ok(p) => Some(p),
            Err(e) => { eprintln!("jnx run: {}", e); return 2; }
        },
        None => None,
    };
    let (cc, msvc) = match choose_cc() {
        Ok(v) => v,
        Err(e) => { eprintln!("jnx: {}", e); return 2; }
    };
    let cached_bin = if run_cache_enabled(debug, gpu_backend) {
        run_cache_dir().map(|d| {
            let ext = if cfg!(windows) { ".exe" } else { "" };
            d.join(format!("{}{}", run_cache_key(&cc, msvc, c), ext))
        })
    } else {
        None
    };
    if let Some(ref cb) = cached_bin {
        if std::fs::symlink_metadata(cb).map(|m| m.file_type().is_file()).unwrap_or(false) {
            return match sandbox::run_limited(cb, limits) {
                sandbox::RunOutcome::Exited(s) => s.code().unwrap_or(1),
                sandbox::RunOutcome::Timeout => { eprintln!("jnx run: programma overschreed de tijdslimiet van {} s en is gestopt (hele procesgroep)", limits.timeout_s); 124 }
                sandbox::RunOutcome::Failed(e) => { eprintln!("{}", e); 2 }
            };
        }
    }
    let mut cmd = Command::new(&cc);
    if msvc {
        cmd.arg("/nologo").arg("/std:c11");
        if debug {
            cmd.arg("/Od").arg("/Zi").arg("/fsanitize=address");
        } else {
            cmd.arg("/O2");
        }
        cmd.arg("/W3");
        if let Some(ref gp) = gpu_src { cmd.arg("/DJX_GPU_LINKED").arg(gp); }
        cmd.arg(&cfile);
        cmd.arg(format!("/Fe:{}", bin.display()));
        cmd.arg(format!("/Fo:{}", dir.join("out.obj").display()));
    } else {
        if debug {
            // Laag 6: debug-run met ASan + UBSan (+ LSan via ASan op Linux), stack-protector en _FORTIFY_SOURCE.
            cmd.args(["-std=c11", "-O1", "-g", "-Wall", "-Wextra", "-fsanitize=address,undefined", "-fno-sanitize-recover=all", "-fstack-protector-strong", "-D_FORTIFY_SOURCE=2"]);
        } else {
            cmd.args(["-std=c11", "-O3", "-Wall", "-Wextra", "-fstack-protector-strong"]);
        }
        if matches!(gpu_backend, Some("metal")) {
            // Metal (Apple Silicon): Objective-C-bron + de CPU-fallback-kernels (jx_gpu_cpu.c),
            // gelinkt tegen de Metal-/Foundation-frameworks. JX_GPU_INTERNAL_ONLY verbergt de
            // openbare symbolen van jx_gpu_cpu.c zodat die van jx_gpu_metal.m niet botsen.
            cmd.arg("-DJX_GPU_LINKED").arg("-DJX_GPU_INTERNAL_ONLY");
            if let Some(ref gp) = gpu_src { cmd.arg(gp); }
            match resolve_gpu_backend_source("cpu") {
                Ok(cp) => { cmd.arg(cp); }
                Err(e) => { eprintln!("jnx run: {}", e); return 2; }
            }
            cmd.arg("-framework").arg("Metal").arg("-framework").arg("Foundation");
        } else if let Some(ref gp) = gpu_src {
            cmd.arg("-DJX_GPU_LINKED").arg(gp);
        }
        cmd.arg(&cfile).arg("-o").arg(&bin).arg("-lm");
        if gpu_src.is_some() { cmd.arg("-ldl"); }
    }
    let st = cmd.output();
    match st {
        Ok(ref o) if o.status.success() => {}
        Ok(o) => {
            eprint!("{}", String::from_utf8_lossy(&o.stdout));
            eprint!("{}", String::from_utf8_lossy(&o.stderr));
            eprintln!("jnx: C compilation failed"); return 1; }
        Err(e) => { eprintln!("jnx: cannot run C compiler '{}': {} (install a C11 compiler or set CC)", cc.display(), e); return 2; }
    }
    if let Some(ref cb) = cached_bin {
        try_store_cached_bin(&bin, cb);
    }
    match sandbox::run_limited(&bin, limits) {
        sandbox::RunOutcome::Exited(s) => s.code().unwrap_or(1),
        sandbox::RunOutcome::Timeout => { eprintln!("jnx run: programma overschreed de tijdslimiet van {} s en is gestopt (hele procesgroep)", limits.timeout_s); 124 }
        sandbox::RunOutcome::Failed(e) => { eprintln!("{}", e); 2 }
    }
}

#[cfg(test)]
mod path_and_cc_tests {
    use super::*;

    #[test]
    fn w2_rejects_windows_reserved_and_unc() {
        assert!(validate_output_path("CON", true).is_err());
        assert!(validate_output_path("nul.txt", true).is_err());
        assert!(validate_output_path("sub/COM1.so", true).is_err());
        assert!(validate_output_path(r"\\server\share\out.jnx", true).is_err());
        assert!(validate_output_path("//server/share/out.jnx", true).is_err());
        assert!(validate_output_path("/tmp/jnx_w2_nonexistent_12345.out", false).is_ok());
    }

    #[test]
    fn run_cache_key_changes_with_compiler_or_code() {
        let k1 = run_cache_key(std::path::Path::new("/usr/bin/clang"), false, "int main(){return 0;}");
        let k2 = run_cache_key(std::path::Path::new("/usr/bin/clang"), false, "int main(){return 0;}");
        let k3 = run_cache_key(std::path::Path::new("/usr/bin/gcc"), false, "int main(){return 0;}");
        let k4 = run_cache_key(std::path::Path::new("/usr/bin/clang"), false, "int main(){return 1;}");
        assert_eq!(k1, k2);
        assert_eq!(k1.len(), 64);
        assert_ne!(k1, k3);
        assert_ne!(k1, k4);
    }

    #[test]
    fn w3_rejects_relative_cc_and_dot_in_path() {
        assert!(resolve_cc_from(Some("./cc"), None, &["cc"]).is_err());
        assert!(resolve_cc_from(Some("gcc"), None, &["cc"]).is_err());
        assert!(resolve_cc_from(Some("/usr/bin/../bin/cc"), None, &["cc"]).is_err());
        let dot_path = std::ffi::OsString::from(".:relative/dir");
        assert!(resolve_cc_from(None, Some(&dot_path), &["cc"]).is_err());
    }
}
