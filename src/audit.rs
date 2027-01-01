
// AST-security-audit voor \`jinx check --audit-json\` (B6): alle gegevens komen uit de echte
// lexer/AST van de compiler, niet uit regex op de brontekst. Strings en commentaar tellen
// daardoor nooit mee in de nesting, en meerregelige \`extern "C" { ... }\`-blokken worden
// volledig gevonden.
use crate::ast::*;
use crate::lexer::{Tok, Token};

/// N4: harde blokkadelijst voor `extern "C"`-symbolen. Deze symbolen worden ALTIJD geweigerd,
/// ook met `--allow-extern` of `--allow-extern-fn=<naam>`. De lijst staat hier zodat zowel de
/// checker (`src/check.rs`) als de AST-audit (`jinx check --audit-json`) dezelfde bron gebruiken.
/// Groepen: processtart, dynamisch laden, geheugenbescherming, signalen, bestandssysteem-mutaties,
/// bestanden openen, netwerk, omgeving en directe syscalls (POSIX en Windows).
pub const DANGEROUS_EXTERN: &[&str] = &[
    // processtart en procesbeheer
    "system", "popen", "execve", "execl", "execlp", "execv", "execvp", "execvpe", "execle", "fexecve",
    "fork", "vfork", "posix_spawn", "posix_spawnp", "kill",
    // dynamisch laden
    "dlopen", "dlsym", "dlmopen",
    // geheugenbescherming
    "mprotect", "mmap", "mmap64",
    // bestandssysteem-mutaties
    "unlink", "unlinkat", "remove", "chmod", "chown", "rmdir", "rename",
    // bestanden openen
    "fopen", "fopen64", "freopen", "freopen64", "fdopen", "open", "open64", "openat", "creat",
    // netwerk
    "socket", "connect", "bind", "listen", "accept", "accept4",
    // omgeving
    "getenv", "secure_getenv", "setenv", "putenv", "unsetenv",
    // directe syscalls
    "syscall",
    // Windows: dynamisch laden, processen, geheugenbescherming, bestanden, omgeving
    "LoadLibraryA", "LoadLibraryW", "LoadLibraryExA", "LoadLibraryExW", "GetProcAddress",
    "CreateProcessA", "CreateProcessW", "WinExec", "ShellExecuteA", "ShellExecuteW",
    "VirtualProtect", "VirtualProtectEx", "VirtualAlloc",
    "CreateFileA", "CreateFileW", "GetEnvironmentVariableA", "GetEnvironmentVariableW",
    "SetEnvironmentVariableA", "SetEnvironmentVariableW",
];

/// Is dit extern-symbool hard geblokkeerd? Windows-namen zijn hoofdlettergevoelig, maar een
/// afwijkende schrijfwijze (bijv. `loadlibraryw`) wordt ook geweigerd.
pub fn is_dangerous_extern(name: &str) -> bool {
    DANGEROUS_EXTERN.iter().any(|d| *d == name || d.eq_ignore_ascii_case(name))
}

pub struct AuditRegion { pub name: String, pub budget: String, pub bytes: Option<i128>, pub device: String, pub line: usize }

pub struct Audit {
    pub extern_blocks: usize,
    pub extern_symbols: Vec<String>,
    pub unsafe_blocks: usize,
    pub regions: Vec<AuditRegion>,
    pub max_nesting: usize,
}

/// Maximale nesting van (), [], {} over de tokenstroom (strings/commentaar zijn al tokens).
pub fn token_nesting(toks: &[Token]) -> usize {
    let mut depth = 0usize;
    let mut max = 0usize;
    for t in toks {
        match t.tok {
            Tok::LParen | Tok::LBracket | Tok::LBrace => { depth += 1; if depth > max { max = depth; } }
            Tok::RParen | Tok::RBracket | Tok::RBrace => { depth = depth.saturating_sub(1); }
            _ => {}
        }
    }
    max
}

fn size_bytes(n: i64, unit: &str) -> Option<i128> {
    let m: i128 = match unit { "B" => 1, "KB" => 1024, "MB" => 1024 * 1024, "GB" => 1024 * 1024 * 1024, "TB" => 1024i128 * 1024 * 1024 * 1024, _ => return None };
    if n < 0 { return None; }
    (n as i128).checked_mul(m)
}

fn budget_text(e: &Expr) -> (String, Option<i128>) {
    match &e.kind {
        ExprKind::Size { n, unit } => (format!("{}.{}", n, unit), size_bytes(*n, unit)),
        ExprKind::Int(n) => (format!("{}", n), Some(*n as i128)),
        ExprKind::Ident(s) => (s.clone(), None),
        _ => ("<expressie>".into(), None),
    }
}

fn walk_expr(e: &Expr, a: &mut Audit) {
    match &e.kind {
        ExprKind::Unary { expr, .. } | ExprKind::Cast { expr, .. } | ExprKind::Try(expr) | ExprKind::Field { recv: expr, .. } => walk_expr(expr, a),
        ExprKind::Binary { lhs, rhs, .. } | ExprKind::Range { start: lhs, end: rhs } => { walk_expr(lhs, a); walk_expr(rhs, a); }
        ExprKind::Call { callee, args, .. } => { walk_expr(callee, a); for x in args { walk_expr(&x.value, a); } }
        ExprKind::Method { recv, args, .. } => { walk_expr(recv, a); for x in args { walk_expr(&x.value, a); } }
        ExprKind::Index { recv, indices } => { walk_expr(recv, a); for x in indices { walk_expr(x, a); } }
        ExprKind::Array(xs) => for x in xs { walk_expr(x, a); },
        ExprKind::StructLit { fields, .. } => for (_, x) in fields { walk_expr(x, a); },
        ExprKind::Unsafe(b) => { a.unsafe_blocks += 1; walk_block(b, a); }
        _ => {}
    }
}

fn walk_block(b: &Block, a: &mut Audit) {
    for s in &b.stmts { walk_stmt(s, a); }
}

fn walk_stmt(s: &Stmt, a: &mut Audit) {
    match s {
        Stmt::Let { init, .. } => walk_expr(init, a),
        Stmt::Assign { target, value, .. } => { walk_expr(target, a); walk_expr(value, a); }
        Stmt::Region { name, size, device, body, span } => {
            let (budget, bytes) = budget_text(size);
            walk_expr(size, a);
            a.regions.push(AuditRegion { name: name.clone(), budget, bytes, device: device.map(|d| d.name().to_string()).unwrap_or_else(|| "@cpu".into()), line: span.line });
            walk_block(body, a);
        }
        Stmt::For { iter, body, .. } => { walk_expr(iter, a); walk_block(body, a); }
        Stmt::If { cond, then, els, .. } => {
            walk_expr(cond, a);
            walk_block(then, a);
            if let Some(e) = els { walk_stmt(e, a); }
        }
        Stmt::Return { value, .. } => { if let Some(v) = value { walk_expr(v, a); } }
        Stmt::Unsafe { body, .. } => { a.unsafe_blocks += 1; walk_block(body, a); }
        Stmt::Block(b) => walk_block(b, a),
        Stmt::Expr(e) => walk_expr(e, a),
        Stmt::Shared { .. } => {}
    }
}

pub fn audit(m: &Module, toks: &[Token]) -> Audit {
    let mut a = Audit { extern_blocks: 0, extern_symbols: Vec::new(), unsafe_blocks: 0, regions: Vec::new(), max_nesting: token_nesting(toks) };
    for it in &m.items {
        match it {
            Item::Extern { fns, .. } => { a.extern_blocks += 1; for f in fns { a.extern_symbols.push(f.name.clone()); } }
            Item::Fn(f) => { if let Some(b) = &f.body { walk_block(b, &mut a); } }
            _ => {}
        }
    }
    a
}

pub fn json_str(s: &str) -> String {
    let mut o = String::from("\"");
    for c in s.chars() {
        match c {
            '"' => o.push_str("\\\""),
            '\\' => o.push_str("\\\\"),
            '\n' => o.push_str("\\n"),
            '\r' => o.push_str("\\r"),
            '\t' => o.push_str("\\t"),
            c if (c as u32) < 0x20 => o.push_str(&format!("\\u{:04x}", c as u32)),
            c => o.push(c),
        }
    }
    o.push('"');
    o
}
