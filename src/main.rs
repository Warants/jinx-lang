#![allow(dead_code)]
mod ast;
mod check;
mod codegen_c;
mod ir;
mod lexer;
mod parser;

use std::process::{exit, Command};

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
            let bin = dir.join("out");
            if let Err(e) = std::fs::write(&cfile, &c) { eprintln!("jinx: cannot write C: {}", e); exit(2); }
            if args.len() == 5 && args[3] == "--emit-c" { let _ = std::fs::write(&args[4], &c); }
            let cc = std::env::var("CC").unwrap_or_else(|_| "cc".into());
            let st = Command::new(&cc).args(["-std=c11", "-O2", "-Wall", "-Wextra"]).arg(&cfile).arg("-o").arg(&bin).arg("-lm").status();
            match st {
                Ok(s) if s.success() => {}
                Ok(_) => { eprintln!("jinx: C compilation failed (generated C kept at {})", cfile.display()); exit(1); }
                Err(e) => { eprintln!("jinx: cannot run {}: {}", cc, e); exit(2); }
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
