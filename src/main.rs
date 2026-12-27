#![allow(dead_code)]
mod ast;
mod check;
mod codegen_c;
mod ir;
mod lexer;
mod parser;

use std::process::{exit, Command};

/// true if `name` can be started (found on PATH or an existing path)
fn compiler_available(name: &str) -> bool {
    if name.contains('/') || name.contains('\\') { return std::path::Path::new(name).exists(); }
    let path = match std::env::var_os("PATH") { Some(p) => p, None => return false };
    let exts: &[&str] = if cfg!(windows) { &["", ".exe", ".cmd", ".bat"] } else { &[""] };
    std::env::split_paths(&path).any(|dir| exts.iter().any(|e| dir.join(format!("{}{}", name, e)).is_file()))
}

fn usage() -> ! {
    eprintln!("usage: jinx check <file.jnx>\n       jinx ast <file.jnx>\n       jinx ir <file.jnx>\n       jinx run <file.jnx> [--emit-c <out.c>]");
    exit(2)
}

fn load(path: &str) -> ast::Module {
    let src = match std::fs::read_to_string(path) {
        Ok(s) => s,
        Err(e) => { eprintln!("jinx: cannot read {}: {}", path, e); exit(2); }
    };
    let toks = match lexer::Lexer::new(&src).lex() {
        Ok(t) => t,
        Err((sp, msg)) => { eprintln!("{}:{}:{}: error: {}", path, sp.line, sp.col, msg); exit(1); }
    };
    match parser::parse(toks) {
        Ok(m) => m,
        Err(e) => { eprintln!("{}:{}:{}: error: {}", path, e.span.line, e.span.col, e.msg); exit(1); }
    }
}

fn check_or_exit(path: &str, m: &ast::Module) {
    let errs = check::check(m);
    for d in &errs { eprintln!("{}:{}:{}: error: {}", path, d.span.line, d.span.col, d.msg); }
    if !errs.is_empty() {
        eprintln!("{}: {} error{}", path, errs.len(), if errs.len() == 1 { "" } else { "s" });
        exit(1);
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 { usage(); }
    let (cmd, path) = (args[1].as_str(), args[2].as_str());
    let module = load(path);
    match cmd {
        "ast" => {
            print!("{}", ast::print_module(&module));
            check_or_exit(path, &module);
        }
        "check" => {
            check_or_exit(path, &module);
            println!("{}: ok", path);
        }
        "ir" => {
            check_or_exit(path, &module);
            print!("{}", ir::print_ir(&ir::lower(&module)));
        }
        "run" => {
            check_or_exit(path, &module);
            let irm = ir::lower(&module);
            let c = match codegen_c::generate(&irm) {
                Ok(c) => c,
                Err(errs) => { for e in errs { eprintln!("{}: error: {}", path, e); } exit(1); }
            };
            let dir = std::env::temp_dir().join(format!("jinx-run-{}-{}", std::process::id(), std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0)));
            if let Err(e) = std::fs::create_dir_all(&dir) { eprintln!("jinx: cannot create temp dir: {}", e); exit(2); }
            let cfile = dir.join("out.c");
            let bin = dir.join(if cfg!(windows) { "out.exe" } else { "out" });
            if let Err(e) = std::fs::write(&cfile, &c) { eprintln!("jinx: cannot write C: {}", e); exit(2); }
            if args.len() == 5 && args[3] == "--emit-c" { let _ = std::fs::write(&args[4], &c); }
            // C compiler selection (portable across Linux, macOS and Windows):
            //   $CC if set; otherwise the first compiler found on PATH:
            //   Windows: cl (MSVC), clang, gcc, cc.  Unix: cc, clang, gcc.
            // MSVC (cl / clang-cl) gets MSVC-style flags; everything else gets C11 GCC/Clang flags.
            let candidates: &[&str] = if cfg!(windows) { &["cl", "clang", "gcc", "cc"] } else { &["cc", "clang", "gcc"] };
            let cc = match std::env::var("CC") {
                Ok(c) if !c.trim().is_empty() => c,
                _ => candidates.iter().find(|c| compiler_available(c)).map(|c| c.to_string()).unwrap_or_else(|| candidates[0].to_string()),
            };
            let base = std::path::Path::new(&cc).file_name().map(|f| f.to_string_lossy().to_ascii_lowercase()).unwrap_or_default();
            let msvc = base == "cl" || base == "cl.exe" || base.starts_with("clang-cl");
            let mut cmd = Command::new(&cc);
            if msvc {
                cmd.arg("/nologo").arg("/std:c11").arg("/O2").arg("/W3").arg(&cfile);
                cmd.arg(format!("/Fe:{}", bin.display()));
                cmd.arg(format!("/Fo:{}", dir.join("out.obj").display()));
            } else {
                cmd.args(["-std=c11", "-O2", "-Wall", "-Wextra"]).arg(&cfile).arg("-o").arg(&bin).arg("-lm");
            }
            // Capture compiler diagnostics: printed only when compilation fails, so jinx run
            // stdout is exactly the program output (MSVC writes warnings to stdout).
            let st = cmd.output();
            match st {
                Ok(ref o) if o.status.success() => {}
                Ok(o) => {
                    eprint!("{}", String::from_utf8_lossy(&o.stdout));
                    eprint!("{}", String::from_utf8_lossy(&o.stderr));
                    eprintln!("jinx: C compilation failed (generated C kept at {})", cfile.display()); exit(1); }
                Err(e) => { eprintln!("jinx: cannot run C compiler '{}': {} (install a C11 compiler or set CC)", cc, e); exit(2); }
            }
            let st = Command::new(&bin).status();
            let _ = std::fs::remove_dir_all(&dir);
            match st {
                Ok(s) => exit(s.code().unwrap_or(1)),
                Err(e) => { eprintln!("jinx: cannot execute program: {}", e); exit(2); }
            }
        }
        _ => usage(),
    }
}
