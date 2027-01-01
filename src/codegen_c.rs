// C11 code generator from JIR (v0.1 CPU backend).
// @gpu tensors are emulated in host memory: DeviceTransfer becomes a no-op copy-free
// alias on the CPU backend (the device tag is kept only for checking/printing).
//
// Naming (fixes 10-12): every user identifier is emitted as jxu_<name>, compiler temporaries
// use the reserved prefix __jx_t_, regions use __jx_reg_<name>_<id>, structs jx_s_<name>.
// extern "C" symbols keep their real name. These namespaces are disjoint, so C keywords,
// temporaries and region/parameter name clashes can never break the generated C.
use crate::ast::{BinOp, FnKind};
use crate::check::{Sc, Ty};
use crate::ir::*;
use std::collections::HashMap;

pub struct CGen {
    out: String,
    errors: Vec<String>,
    tmp: usize,
    pre: Vec<String>,
    /// lexical scopes: Jinx name -> emitted C name
    names: Vec<HashMap<String, String>>,
    /// lexical scopes: live bindings (C name, type) used as GC roots for heap tensors
    live: Vec<Vec<(String, Ty)>>,
    /// open regions: Jinx region name -> emitted C name
    regions: Vec<(String, String)>,
    structs: Vec<(String, Vec<(String, Ty)>)>,
    /// result types used in the module: (C name, ok type, err type)
    results: Vec<(String, Ty, Ty)>,
    /// expected type of the expression currently being generated (context for ok()/err())
    expect: Vec<Ty>,
    fn_ret: Option<Ty>,
    sigs: HashMap<String, Vec<Ty>>,
    externs: Vec<String>,
    dims: Vec<String>,
    uid: usize,
}

pub fn generate(m: &IrModule) -> Result<String, Vec<String>> {
    let mut g = CGen { out: String::new(), errors: Vec::new(), tmp: 0, pre: Vec::new(), names: Vec::new(), live: Vec::new(), regions: Vec::new(), structs: m.struct_defs.clone(), results: Vec::new(), expect: Vec::new(), fn_ret: None, sigs: HashMap::new(), externs: m.extern_defs.iter().map(|e| e.name.clone()).collect(), dims: m.dims.iter().map(|(n, _)| n.clone()).collect(), uid: 0 };
    g.module(m);
    if g.errors.is_empty() { Ok(g.out) } else { Err(g.errors) }
}

fn c_scalar(s: &Sc) -> &'static str {
    match s {
        Sc::Int(n) => match n.as_str() { "i8" => "int8_t", "i16" => "int16_t", "i32" => "int32_t", "i64" => "int64_t", "u8" => "uint8_t", "u16" => "uint16_t", "u32" => "uint32_t", "u64" => "uint64_t", _ => "size_t" },
        Sc::Float(n) => if n == "f64" { "double" } else { "float" },
        Sc::Bool => "bool",
        Sc::Str => "jx_str",
        Sc::Ptr => "const uint8_t *",
        Sc::IntLit => "int64_t",
        Sc::FloatLit => "float",
        _ => "int64_t",
    }
}

/// short C identifier fragment for a type (used in generated result struct names)
fn type_tag(t: &Ty) -> String {
    match t {
        Ty::Scalar(s) => match s {
            Sc::Int(n) | Sc::Float(n) | Sc::Other(n) => n.clone(),
            Sc::Bool => "bool".into(),
            Sc::Str => "str".into(),
            Sc::Bytes => "bytes".into(),
            Sc::Ptr => "ptr".into(),
            Sc::IntLit => "i64".into(),
            Sc::FloatLit => "f32".into(),
            Sc::Dim | Sc::Size => "i64".into(),
        },
        Ty::Tensor { .. } | Ty::Array { .. } => "tensor".into(),
        Ty::Struct { name, .. } => format!("s_{}", name),
        Ty::Result { ok, err } => format!("res_{}_{}", type_tag(ok), type_tag(err)),
        Ty::Region(_) => "region".into(),
        Ty::Void => "void".into(),
        Ty::Unknown => "unknown".into(),
    }
}

/// C struct name of a result<T, E>. An unknown side (e.g. the error type of ok(x) before
/// context is known) defaults to str for the error side and usize for the ok side.
fn result_c_name(ok: &Ty, err: &Ty) -> String {
    let e = if matches!(err, Ty::Unknown) { "str".to_string() } else { type_tag(err) };
    let o = if matches!(ok, Ty::Unknown) { "usize".to_string() } else { type_tag(ok) };
    format!("jx_res_{}_{}", o, e)
}

fn c_type(t: &Ty) -> String {
    match t {
        Ty::Scalar(s) => c_scalar(s).to_string(),
        Ty::Tensor { dtype, .. } => format!("jx_tensor /* {} */", dtype),
        Ty::Array { .. } => "jx_tensor".into(),
        Ty::Result { ok, err } => result_c_name(ok, err),
        Ty::Struct { name, .. } => format!("jx_s_{}", name),
        _ => "int64_t".into(),
    }
}

/// C type used in extern "C" prototypes. The C standard defines [u]int64_t as a typedef that may be
/// `long` or `long long` depending on the platform, while libc functions such as llabs are declared
/// with `long long`. `long long` is ABI-identical to int64_t everywhere Jinx targets, and matches
/// the declarations in <stdlib.h>, so prototypes never conflict.
/// extern "C" parameters: Jinx str and *const u8 are passed as const char *, which is what
/// libc string functions (strlen, strcmp, ...) declare, so prototypes never conflict with the
/// standard headers and calls never trigger -Wpointer-sign.
fn c_extern_param(t: &Ty) -> String {
    match t {
        Ty::Scalar(Sc::Str) | Ty::Scalar(Sc::Ptr) => "const char *".into(),
        _ => c_extern_type(t),
    }
}

fn c_extern_type(t: &Ty) -> String {
    match t {
        Ty::Scalar(Sc::Int(n)) if n == "i64" => "long long".into(),
        Ty::Scalar(Sc::Int(n)) if n == "u64" => "unsigned long long".into(),
        _ => c_type(t),
    }
}

fn is_float_ty(t: &Ty) -> bool {
    match t {
        Ty::Scalar(Sc::Float(_) | Sc::FloatLit) => true,
        Ty::Tensor { dtype, .. } => crate::check::is_float_ty(dtype),
        _ => false,
    }
}

fn is_tensor(t: &Ty) -> bool { matches!(t, Ty::Tensor { .. } | Ty::Array { .. }) }

/// runtime dtype code for a Jinx dtype name
fn dtype_code(d: &str) -> i32 {
    match d {
        "f64" => 1,
        "i32" => 2,
        "i64" => 3,
        "bool" => 4,
        "u8" => 5,
        "i8" => 6,
        "i16" => 7,
        "u16" => 8,
        "u32" => 9,
        "u64" => 10,
        "usize" => 11,
        "f16" => 12,
        "bf16" => 13,
        "fp8" => 14,
        "{integer}" => 3,
        _ => 0, // f32, {float}
    }
}

fn elem_dtype(t: &Ty) -> String {
    match t {
        Ty::Tensor { dtype, .. } => dtype.clone(),
        Ty::Array { elem, .. } => match elem { Sc::IntLit => "i64".into(), Sc::FloatLit => "f32".into(), s => s.show() },
        _ => "f32".into(),
    }
}

/// M2: C-stringliteral. Rust `{:?}` escapet quotes, backslashes en stuurtekens, maar geen `?`.
/// GCC/Clang vervangen in `-std=c11` trigraphs (`??=` -> `#`, `??/` -> `\`) in fase 1, vóór
/// escape-verwerking. Daarom wordt elke `?` als `\?` geschreven: `??` wordt `\?\?` en kan nooit
/// meer als trigraph worden gelezen. `\?` is een geldige C-escape die gewoon `?` oplevert.
fn c_string_literal(s: &str) -> String {
    let d = format!("{:?}", s);
    let mut out = String::with_capacity(d.len());
    for ch in d.chars() {
        if ch == '?' { out.push_str("\\?"); } else { out.push(ch); }
    }
    out
}

fn scalar_is_int(t: &Ty) -> bool {
    matches!(t, Ty::Scalar(s) if matches!(s, Sc::Int(_) | Sc::IntLit | Sc::Dim | Sc::Size))
}
/// signed integer scalar (including untyped integer literals, dims and sizes, which are int64_t)
fn scalar_is_signed_int(t: &Ty) -> bool {
    scalar_is_int(t) && !scalar_is_unsigned(t)
}
fn signed_bits(t: &Ty) -> u32 {
    match t { Ty::Scalar(Sc::Int(n)) => match n.as_str() { "i8" => 8, "i16" => 16, "i32" => 32, _ => 64 }, _ => 64 }
}
fn scalar_is_unsigned(t: &Ty) -> bool {
    matches!(t, Ty::Scalar(Sc::Int(n)) if matches!(n.as_str(), "u8" | "u16" | "u32" | "u64" | "usize"))
}

fn op_code(op: BinOp) -> Option<i32> {
    Some(match op { BinOp::Add => 0, BinOp::Sub => 1, BinOp::Mul => 2, BinOp::Div => 3, BinOp::Rem => 4, BinOp::Eq => 5, BinOp::Ne => 6, BinOp::Lt => 7, BinOp::Le => 8, BinOp::Gt => 9, BinOp::Ge => 10, BinOp::MatMul => return None, BinOp::And => return None, BinOp::Or => return None })
}

impl CGen {
    fn module(&mut self, m: &IrModule) {
        self.out.push_str(&format!("/* Generated by jinx (C11 CPU backend) from module {}. */\n", m.name));
        self.out.push_str(RUNTIME);
        for (n, v) in &m.dims { if let Some(v) = v { if !Self::uses_ident(m, n) { continue; } self.out.push_str(&format!("static const int64_t jxu_{} = {};\n", n, v)); } }
        self.out.push('\n');
        self.collect_results(m);
        for f in &m.funcs { self.sigs.insert(f.name.clone(), f.params.iter().map(|(_, t)| t.clone()).collect()); }
        for e in &m.extern_defs { self.sigs.insert(e.name.clone(), e.params.iter().map(|(_, t)| t.clone()).collect()); }
        self.emit_structs();
        self.emit_results();
        // extern "C" prototypes with their real symbol names (no prefix)
        for e in &m.extern_defs {
            let ret = match &e.ret { Some(t) => c_extern_type(t), None => "void".into() };
            let params = if e.params.is_empty() { "void".to_string() } else { e.params.iter().map(|(_, t)| c_extern_param(t)).collect::<Vec<_>>().join(", ") };
            let ret = match &e.ret { Some(Ty::Scalar(Sc::Str)) | Some(Ty::Scalar(Sc::Ptr)) => "const char *".to_string(), _ => ret };
            self.out.push_str(&format!("extern {} {}({});\n", ret, e.name, params));
        }
        for f in &m.funcs {
            if f.kind == FnKind::Kernel { continue; }
            self.out.push_str(&format!("{};\n", self.signature(f)));
        }
        for f in &m.funcs {
            if f.kind == FnKind::Kernel { self.out.push_str(&format!("/* kernel fn {} is not emitted by the v0.1 CPU backend */\n", f.name)); continue; }
            self.names.clear(); self.live.clear(); self.regions.clear();
            self.fn_ret = f.ret.clone();
            self.names.push(HashMap::new()); self.live.push(Vec::new());
            for (n, t) in &f.params { self.bind(n, t); }
            self.out.push_str(&format!("\n{} {{\n", self.signature(f)));
            self.out.push_str("    jx_heap_push();\n");
            // generic dimension parameters used as runtime values (e.g. HeadDim as f16) are
            // recovered from the shape of a tensor parameter whose declared shape names them
            for g in &f.generics {
                if m.dims.iter().any(|(d, v)| d == g && v.is_some()) { continue; }
                let mut found: Option<String> = None;
                for (pn, pt) in &f.params {
                    if let Ty::Tensor { shape, .. } = pt {
                        for (ax, d) in shape.iter().enumerate() {
                            if d.terms.len() == 1 {
                                if let Some((mono, c)) = d.terms.iter().next() {
                                    if mono.len() == 1 && mono[0].0 == *g && mono[0].1 == 1 && *c == 1 {
                                        let pc = self.lookup_name(pn).unwrap_or_else(|| format!("jxu_{}", pn));
                                        found = Some(format!("({}.rank > {} ? {}.shape[{}] : (int64_t){}.len)", pc, ax, pc, ax, pc));
                                    }
                                }
                            }
                        }
                    }
                    if found.is_some() { break; }
                }
                if let Some(e) = found {
                    self.out.push_str(&format!("    const int64_t jxu_{} = {}; (void)jxu_{};\n", g, e, g));
                }
            }
            // parameters may be unused in the Jinx source; keep generated C free of -Wunused-parameter
            for (n, _) in &f.params { let c = self.lookup_name(n).unwrap_or_else(|| format!("jxu_{}", n)); self.out.push_str(&format!("    (void){};\n", c)); }
            let body = self.stmts(&f.body, 1);
            self.out.push_str(&body);
            // fall-through exit: release every heap tensor this function allocated
            self.out.push_str("    jx_heap_sweep(NULL, 0);\n    jx_heap_pop();\n");
            // Een niet-void functie die op elk pad terugkeert (bijv. body = één region-blok dat
            // eindigt met `return`) valt hier nooit door. Toch eindigt de C-functie zonder return,
            // wat compilers als -Wreturn-type kunnen melden. Sluit daarom af met een expliciet
            // onbereikbaar pad: nette runtime-fout plus een nulwaarde als return.
            if let Some(t) = f.ret.clone() {
                if !matches!(t, Ty::Void) {
                    self.out.push_str("    jx_fail(\"control reached end of function without return\"); /* unreachable */\n");
                    self.out.push_str(&format!("    return {};\n", Self::zero_value(&t)));
                }
            }
            self.out.push_str("}\n");
        }
        if m.funcs.iter().any(|f| f.name == "main") { self.out.push_str("\nint main(void) {\n    jx_binary_stdout();\n    jxu_main();\n    return 0;\n}\n"); }
    }

    fn bind(&mut self, n: &str, t: &Ty) -> String {
        self.uid += 1;
        let c = if n.starts_with("__jx_t_") { n.to_string() } else { format!("jxu_{}_{}", n, self.uid) };
        if let Some(m) = self.names.last_mut() { m.insert(n.to_string(), c.clone()); }
        if let Some(l) = self.live.last_mut() { l.push((c.clone(), t.clone())); }
        c
    }
    fn lookup_name(&self, n: &str) -> Option<String> { self.names.iter().rev().find_map(|s| s.get(n).cloned()) }
    fn cname(&mut self, n: &str) -> String {
        if let Some(c) = self.lookup_name(n) { return c; }
        if n.starts_with("__jx_t_") { return n.to_string(); }
        if self.dims.iter().any(|d| d == n) { return format!("jxu_{}", n); }
        // unknown (should not happen after checking): still keep it out of the C namespace
        format!("jxu_{}", n)
    }
    fn region_cname(&self, n: &str) -> String {
        self.regions.iter().rev().find(|(r, _)| r == n).map(|(_, c)| c.clone()).unwrap_or_else(|| format!("__jx_reg_{}", n))
    }

    /// emit struct definitions in dependency order (a struct is defined after struct-typed fields)
    fn emit_structs(&mut self) {
        let defs = self.structs.clone();
        let mut done: Vec<String> = Vec::new();
        let mut progress = true;
        while done.len() < defs.len() && progress {
            progress = false;
            for (name, fields) in &defs {
                if done.contains(name) { continue; }
                let deps_ok = fields.iter().all(|(_, t)| match t { Ty::Struct { name: d, .. } => d == name || done.contains(d) || !defs.iter().any(|(n, _)| n == d), _ => true });
                if !deps_ok { continue; }
                let mut body = String::new();
                for (fname, ft) in fields {
                    if let Ty::Struct { name: d, .. } = ft { if d == name { self.errors.push(format!("struct '{}' contains itself by value", name)); } }
                    body.push_str(&format!(" {} jxu_{};", c_type(ft), fname));
                }
                if fields.is_empty() { body.push_str(" char __jx_t_empty;"); }
                self.out.push_str(&format!("typedef struct {{{} }} jx_s_{};\n", body, name));
                done.push(name.clone());
                progress = true;
            }
        }
        if done.len() < defs.len() { self.errors.push("recursive struct definitions by value are not supported".into()); }
    }

    /// is identifier n referenced anywhere in a function body?
    fn uses_ident(m: &IrModule, n: &str) -> bool {
        fn in_expr(e: &IrExpr, n: &str) -> bool {
            match &e.kind {
                IrExprKind::Var(v) => v == n,
                IrExprKind::Unary(_, x) | IrExprKind::Try(x) | IrExprKind::Cast { value: x, .. } | IrExprKind::DeviceTransfer { value: x, .. } => in_expr(x, n),
                IrExprKind::Binary(_, a, b) | IrExprKind::Range(a, b) => in_expr(a, n) || in_expr(b, n),
                IrExprKind::Call { args, .. } => args.iter().any(|a| in_expr(a, n)),
                IrExprKind::Builtin { args, .. } => args.iter().any(|(_, a)| in_expr(a, n)),
                IrExprKind::Method { recv, args, .. } => in_expr(recv, n) || args.iter().any(|a| in_expr(a, n)),
                IrExprKind::Field { recv, .. } => in_expr(recv, n),
                IrExprKind::Index { recv, indices } => in_expr(recv, n) || indices.iter().any(|a| in_expr(a, n)),
                IrExprKind::Array(xs) => xs.iter().any(|a| in_expr(a, n)),
                IrExprKind::StructLit { fields, .. } => fields.iter().any(|(_, a)| in_expr(a, n)),
                IrExprKind::RegionAlloc { shape, args, .. } => shape.iter().any(|s| s.split(|c: char| !c.is_alphanumeric() && c != '_').any(|t| t == n)) || args.iter().any(|a| in_expr(a, n)),
                IrExprKind::Unsafe(b) => in_stmts(b, n),
                _ => false,
            }
        }
        fn in_stmts(ss: &[IrStmt], n: &str) -> bool {
            ss.iter().any(|s| match s {
                IrStmt::Let { value, .. } => in_expr(value, n),
                IrStmt::Assign { target, value, .. } => in_expr(target, n) || in_expr(value, n),
                IrStmt::RegionEnter { size, .. } => in_expr(size, n),
                IrStmt::FusedKernel { body, .. } | IrStmt::Unsafe(body) | IrStmt::Block(body) => in_stmts(body, n),
                IrStmt::For { iter, body, .. } => in_expr(iter, n) || in_stmts(body, n),
                IrStmt::If { cond, then, els } => in_expr(cond, n) || in_stmts(then, n) || in_stmts(els, n),
                IrStmt::Return(v) => v.as_ref().map(|v| in_expr(v, n)).unwrap_or(false),
                IrStmt::Expr(e) => in_expr(e, n),
                _ => false,
            })
        }
        m.funcs.iter().any(|f| in_stmts(&f.body, n))
    }

    fn note_result(&mut self, t: &Ty) {
        match t {
            Ty::Result { ok, err } => {
                self.note_result(ok);
                self.note_result(err);
                let mut ok = (**ok).clone();
                let mut err = (**err).clone();
                if matches!(err, Ty::Unknown) { err = Ty::Scalar(Sc::Str); }
                if matches!(ok, Ty::Unknown) { ok = Ty::Scalar(Sc::Int("usize".into())); }
                let n = result_c_name(&ok, &err);
                if !self.results.iter().any(|(x, _, _)| *x == n) { self.results.push((n, ok, err)); }
            }
            Ty::Struct { name, .. } => {
                if let Some((_, fs)) = self.structs.iter().find(|(n, _)| n == name).cloned() { for (_, ft) in fs { self.note_result(&ft); } }
            }
            _ => {}
        }
    }
    fn collect_results(&mut self, m: &IrModule) {
        fn in_expr(g: &mut CGen, e: &IrExpr) {
            g.note_result(&e.ty);
            match &e.kind {
                IrExprKind::Unary(_, x) | IrExprKind::Try(x) | IrExprKind::Cast { value: x, .. } | IrExprKind::DeviceTransfer { value: x, .. } => in_expr(g, x),
                IrExprKind::Binary(_, a, b) | IrExprKind::Range(a, b) => { in_expr(g, a); in_expr(g, b); }
                IrExprKind::Call { args, .. } => args.iter().for_each(|a| in_expr(g, a)),
                IrExprKind::Builtin { args, .. } => args.iter().for_each(|(_, a)| in_expr(g, a)),
                IrExprKind::Method { recv, args, .. } => { in_expr(g, recv); args.iter().for_each(|a| in_expr(g, a)); }
                IrExprKind::Field { recv, .. } => in_expr(g, recv),
                IrExprKind::Index { recv, indices } => { in_expr(g, recv); indices.iter().for_each(|a| in_expr(g, a)); }
                IrExprKind::Array(xs) => xs.iter().for_each(|a| in_expr(g, a)),
                IrExprKind::StructLit { fields, .. } => fields.iter().for_each(|(_, a)| in_expr(g, a)),
                IrExprKind::RegionAlloc { args, .. } => args.iter().for_each(|a| in_expr(g, a)),
                IrExprKind::Unsafe(b) => in_stmts(g, b),
                _ => {}
            }
        }
        fn in_stmts(g: &mut CGen, ss: &[IrStmt]) {
            for s in ss {
                match s {
                    IrStmt::Let { ty, value, .. } => { g.note_result(ty); in_expr(g, value); }
                    IrStmt::Assign { target, value, .. } => { in_expr(g, target); in_expr(g, value); }
                    IrStmt::RegionEnter { size, .. } => in_expr(g, size),
                    IrStmt::FusedKernel { body, .. } | IrStmt::Unsafe(body) | IrStmt::Block(body) => in_stmts(g, body),
                    IrStmt::For { iter, body, .. } => { in_expr(g, iter); in_stmts(g, body); }
                    IrStmt::If { cond, then, els } => { in_expr(g, cond); in_stmts(g, then); in_stmts(g, els); }
                    IrStmt::Return(v) => { if let Some(v) = v { in_expr(g, v); } }
                    IrStmt::Expr(e) => in_expr(g, e),
                    _ => {}
                }
            }
        }
        for (_, fs) in m.struct_defs.clone() { for (_, t) in fs { self.note_result(&t); } }
        for e in &m.extern_defs { for (_, t) in &e.params { self.note_result(t); } if let Some(t) = &e.ret { self.note_result(t); } }
        for f in &m.funcs {
            for (_, t) in &f.params { self.note_result(t); }
            if let Some(t) = &f.ret { self.note_result(t); }
            in_stmts(self, &f.body);
        }
    }
    fn emit_results(&mut self) {
        let rs = self.results.clone();
        for (n, ok, err) in rs {
            let okt = if matches!(ok, Ty::Void) { "char".to_string() } else { c_type(&ok) };
            self.out.push_str(&format!("typedef struct {{ bool is_ok; {} ok; {} err; }} {};\n", okt, c_type(&err), n));
        }
    }

    fn zero_value(t: &Ty) -> String {
        match t {
            Ty::Scalar(Sc::Bool) => "false".into(),
            Ty::Scalar(Sc::Str) => "jx_str_lit(\"\")".into(),
            Ty::Scalar(Sc::Float(_)) | Ty::Scalar(Sc::FloatLit) => "0.0".into(),
            Ty::Scalar(Sc::Int(_)) | Ty::Scalar(Sc::IntLit) | Ty::Scalar(Sc::Dim) | Ty::Scalar(Sc::Size) => "0".into(),
            Ty::Tensor { .. } | Ty::Array { .. } | Ty::Struct { .. } | Ty::Result { .. } => {
                let ct = c_type(t);
                let ct = ct.split("/*").next().unwrap_or("").trim().to_string();
                format!("({}){{0}}", ct)
            }
            _ => "0".into(),
        }
    }

    fn signature(&self, f: &IrFunc) -> String {
        let ret = match &f.ret { Some(t) => c_type(t), None => "void".into() };
        let params = if f.params.is_empty() { "void".to_string() } else { f.params.iter().map(|(n, t)| format!("{} {}", c_type(t), self.lookup_name(n).unwrap_or_else(|| format!("jxu_{}", n)))).collect::<Vec<_>>().join(", ") };
        format!("{} jxu_{}({})", ret, f.name, params)
    }

    /// collect C expressions denoting the data pointers of all tensors reachable from base of type ty
    fn roots_of(&self, base: &str, ty: &Ty, out: &mut Vec<String>) {
        match ty {
            Ty::Tensor { .. } | Ty::Array { .. } => out.push(format!("{}.data", base)),
            // GB-62: heap-strings van de web/SQL/JSON-builtins blijven leven zolang een str-binding ze vasthoudt
            Ty::Scalar(Sc::Str) => out.push(format!("(void *)(uintptr_t){}.ptr", base)),
            Ty::Struct { name, .. } => {
                if let Some((_, fields)) = self.structs.iter().find(|(n, _)| n == name) {
                    for (f, ft) in fields { self.roots_of(&format!("{}.jxu_{}", base, f), ft, out); }
                }
            }
            Ty::Result { ok, err } => {
                let n = result_c_name(ok, err);
                if let Some((_, o, e)) = self.results.iter().find(|(x, _, _)| *x == n).cloned() {
                    self.roots_of(&format!("{}.ok", base), &o, out);
                    self.roots_of(&format!("{}.err", base), &e, out);
                } else {
                    self.roots_of(&format!("{}.ok", base), ok, out);
                    self.roots_of(&format!("{}.err", base), err, out);
                }
            }
            _ => {}
        }
    }
    fn live_roots(&self) -> Vec<String> {
        let mut out = Vec::new();
        for sc in &self.live { for (c, t) in sc { self.roots_of(c, t, &mut out); } }
        out
    }
    fn sweep_stmt(roots: &[String]) -> String {
        if roots.is_empty() { "jx_heap_sweep(NULL, 0);".into() }
        else { format!("jx_heap_sweep((void *const[]){{ {} }}, {});", roots.join(", "), roots.len()) }
    }

    fn stmts(&mut self, ss: &[IrStmt], d: usize) -> String {
        let mut o = String::new();
        for s in ss { self.stmt(s, d, &mut o); }
        o
    }

    fn push_scope(&mut self) { self.names.push(HashMap::new()); self.live.push(Vec::new()); }
    fn pop_scope(&mut self) { self.names.pop(); self.live.pop(); }

    /// emit a nested statement list as its own C block, releasing tensors of locals that die at its end
    fn scoped(&mut self, ss: &[IrStmt], d: usize, o: &mut String, pad: &str) {
        o.push_str(&format!("{}{{\n", pad));
        self.push_scope();
        let b = self.stmts(ss, d + 1);
        o.push_str(&b);
        self.pop_scope();
        let roots = self.live_roots();
        o.push_str(&format!("{}    {}\n{}}}\n", pad, Self::sweep_stmt(&roots), pad));
    }

    fn stmt(&mut self, s: &IrStmt, d: usize, o: &mut String) {
        let pad = "    ".repeat(d);
        match s {
            IrStmt::Let { name, ty, value } => {
                self.expect.push(ty.clone());
                let v = self.expr(value);
                self.expect.pop();
                self.flush_pre(d, o);
                let c = self.bind(name, ty);
                o.push_str(&format!("{}{} {} = {};\n", pad, c_type(ty), c, v));
            }
            IrStmt::Assign { target, op, value } => {
                if let IrExprKind::Index { recv, indices } = &target.kind {
                    // fix 1: bounds-checked element assignment
                    let r = self.expr(recv);
                    let i = indices.first().map(|x| self.expr(x)).unwrap_or_else(|| "0".into());
                    if indices.len() > 1 && matches!(target.ty, Ty::Scalar(_)) {
                        let ix: Vec<String> = indices.iter().map(|x| format!("(int64_t)({})", self.expr(x))).collect();
                        let arr = format!("(const int64_t[]){{ {} }}", ix.join(", "));
                        let v = self.expr(value);
                        self.flush_pre(d, o);
                        let fl = is_float_ty(&target.ty) || is_float_ty(&value.ty);
                        let set = if fl { "jx_tensor_setn_f64" } else { "jx_tensor_setn_i64" };
                        let get = if fl { "jx_tensor_getn_f64" } else { "jx_tensor_getn_i64" };
                        match op {
                            None => o.push_str(&format!("{}{}({}, {}, {}, {});\n", pad, set, r, arr, ix.len(), v)),
                            Some(op) => {
                                let cur = format!("{}({}, {}, {})", get, r, arr, ix.len());
                                let rhs = self.scalar_binop(*op, &cur, &v, &target.ty, &value.ty);
                                o.push_str(&format!("{}{}({}, {}, {}, {});\n", pad, set, r, arr, ix.len(), rhs));
                            }
                        }
                        let roots = self.live_roots();
                        o.push_str(&format!("{}{}\n", pad, Self::sweep_stmt(&roots)));
                        return;
                    }
                    if indices.len() != 1 { self.errors.push("multi-dimensional indexing is not supported by the v0.1 C backend".into()); }
                    let v = self.expr(value);
                    self.flush_pre(d, o);
                    let fl = is_float_ty(&target.ty) || is_float_ty(&value.ty);
                    let set = if fl { "jx_tensor_set_f64" } else { "jx_tensor_set_i64" };
                    let get = if fl { "jx_tensor_get_f64" } else { "jx_tensor_get_i64" };
                    match op {
                        None => o.push_str(&format!("{}{}({}, {}, {});\n", pad, set, r, i, v)),
                        Some(op) => {
                            let cur = format!("{}({}, {})", get, r, i);
                            let rhs = self.scalar_binop(*op, &cur, &v, &target.ty, &value.ty);
                            o.push_str(&format!("{}{}({}, {}, {});\n", pad, set, r, i, rhs));
                        }
                    }
                } else {
                    let t = self.expr(target);
                    let v = self.expr(value);
                    self.flush_pre(d, o);
                    match op {
                        Some(op) if !is_tensor(&target.ty) => { let rhs = self.scalar_binop(*op, &t, &v, &target.ty, &value.ty); o.push_str(&format!("{}{} = {};\n", pad, t, rhs)); }
                        Some(op) => o.push_str(&format!("{}{} {}= {};\n", pad, t, op.sym(), v)),
                        None => o.push_str(&format!("{}{} = {};\n", pad, t, v)),
                    }
                }
            }
            IrStmt::RegionEnter { name, size, dev } => {
                let sz = self.expr(size);
                self.flush_pre(d, o);
                self.uid += 1;
                let c = format!("__jx_reg_{}_{}", name, self.uid);
                o.push_str(&format!("{}jx_region {} = jx_region_enter(\"{}\", {}, \"{}\"); /* RegionEnter */\n", pad, c, name, sz, dev.name()));
                self.regions.push((name.clone(), c));
            }
            IrStmt::RegionExit { name, early } => {
                let c = self.region_cname(name);
                o.push_str(&format!("{}jx_region_exit(&{}); /* RegionExit: deterministic free */\n", pad, c));
                // only the normal (lexical) exit closes the region; early exits are conditional
                if !early { if let Some(pos) = self.regions.iter().rposition(|(r, _)| r == name) { self.regions.remove(pos); } }
            }
            IrStmt::FusedKernel { name, body } => {
                o.push_str(&format!("{}/* FusedKernel {} (host fallback in v0.1 C backend) */\n", pad, name));
                let b = self.stmts(body, d);
                o.push_str(&b);
            }
            IrStmt::Block(b) => { self.scoped(b, d, o, &pad); }
            IrStmt::For { var, iter, body } => {
                let (a, b) = match &iter.kind { IrExprKind::Range(a, b) => (self.expr(a), self.expr(b)), _ => { self.errors.push("for-loop over non-range iterator is not supported by the C backend".into()); ("0".into(), "0".into()) } };
                self.flush_pre(d, o);
                self.push_scope();
                let c = self.bind(var, &Ty::Scalar(Sc::Int("i64".into())));
                o.push_str(&format!("{}for (int64_t {} = (int64_t)({}); {} < (int64_t)({}); {}++) {{\n", pad, c, a, c, b, c));
                self.push_scope(); // body locals die at the end of each iteration
                let bb = self.stmts(body, d + 1);
                o.push_str(&bb);
                self.pop_scope();
                let outer = self.live_roots();
                o.push_str(&format!("{}    {}\n{}}}\n", pad, Self::sweep_stmt(&outer), pad));
                self.pop_scope(); // loop variable scope
            }
            IrStmt::If { cond, then, els } => {
                let c = self.expr(cond);
                self.flush_pre(d, o);
                o.push_str(&format!("{}if (!!({})) ", pad, c));
                self.scoped(then, d, o, "");
                if !els.is_empty() {
                    while o.ends_with('\n') { o.pop(); }
                    o.push_str(" else ");
                    self.scoped(els, d, o, "");
                }
                o.push('\n');
            }
            IrStmt::Return(v) => {
                if let Some(r) = self.fn_ret.clone() { self.expect.push(r); }
                let e = v.as_ref().map(|v| {
                    let c = self.expr(v);
                    // a result literal (ok/err) has one unknown side; use the declared return type
                    let ty = match (&self.fn_ret, &v.ty) {
                        (Some(r @ Ty::Result { .. }), Ty::Result { .. }) => r.clone(),
                        _ => v.ty.clone(),
                    };
                    // error propagation with ? returns the callee's result from a function whose
                    // result type may differ in the ok payload: rebuild it with the same error
                    let c = match (&self.fn_ret, &v.ty) {
                        (Some(r @ Ty::Result { err: re, .. }), Ty::Result { ok, err }) if result_c_name(ok, err) != c_type(r) && !matches!(v.kind, IrExprKind::Builtin { .. }) => {
                            let _ = re;
                            format!("({}){{ .is_ok = false, .err = ({}).err }}", c_type(r), c)
                        }
                        _ => c,
                    };
                    (c, ty)
                });
                if self.fn_ret.is_some() { self.expect.pop(); }
                self.flush_pre(d, o);
                match e {
                    Some((e, ty)) => {
                        self.tmp += 1;
                        let t = format!("__jx_t_rv_{}", self.tmp);
                        o.push_str(&format!("{}{} {} = {};\n", pad, c_type(&ty), t, e));
                        let mut roots = Vec::new();
                        self.roots_of(&t, &ty, &mut roots);
                        o.push_str(&format!("{}{}\n", pad, Self::sweep_stmt(&roots)));
                        o.push_str(&format!("{}jx_heap_pop();\n", pad));
                        o.push_str(&format!("{}return {};\n", pad, t));
                    }
                    None => {
                        o.push_str(&format!("{}jx_heap_sweep(NULL, 0);\n{}jx_heap_pop();\n{}return;\n", pad, pad, pad));
                    }
                }
            }
            IrStmt::Unsafe(b) => { self.scoped(b, d, o, &pad); }
            IrStmt::Shared { name, .. } => o.push_str(&format!("{}/* shared {} */\n", pad, name)),
            IrStmt::Expr(e) => {
                if let IrExprKind::Unsafe(b) = &e.kind { self.scoped(b, d, o, &pad); return; }
                let x = self.expr(e);
                self.flush_pre(d, o);
                o.push_str(&format!("{}{};\n", pad, x));
            }
        }
        // after every statement: release heap tensors that are no longer reachable from a live binding
        if !matches!(s, IrStmt::Return(_)) {
            let roots = self.live_roots();
            o.push_str(&format!("{}{}\n", pad, Self::sweep_stmt(&roots)));
        }
    }

    fn flush_pre(&mut self, d: usize, o: &mut String) {
        let pad = "    ".repeat(d);
        for p in std::mem::take(&mut self.pre) { o.push_str(&format!("{}{}\n", pad, p)); }
    }

    /// scalar binary operation with checked integer division/modulo (fix 13)
    fn scalar_binop(&mut self, op: BinOp, x: &str, y: &str, lt: &Ty, rt: &Ty) -> String {
        if matches!(op, BinOp::Div | BinOp::Rem) && scalar_is_int(lt) && scalar_is_int(rt) {
            let uns = scalar_is_unsigned(lt) || scalar_is_unsigned(rt);
            let f = match (uns, op) { (true, BinOp::Div) => "jx_udiv_u64", (true, _) => "jx_umod_u64", (false, BinOp::Div) => "jx_idiv_i64", _ => "jx_imod_i64" };
            return format!("{}({}, {})", f, x, y);
        }
        // N8: signed +, - and * wrap in two's complement via runtime helpers (no signed-overflow UB in C)
        if matches!(op, BinOp::Add | BinOp::Sub | BinOp::Mul) && scalar_is_signed_int(lt) && scalar_is_signed_int(rt) {
            let bits = signed_bits(lt).min(signed_bits(rt));
            let f = match op { BinOp::Add => "jx_add_sw", BinOp::Sub => "jx_sub_sw", _ => "jx_mul_sw" };
            return format!("{}({}, {}, {})", f, x, y, bits);
        }
        format!("({} {} {})", x, op.sym(), y)
    }

    fn shape_expr(&mut self, s: &str) -> String {
        // prefix identifiers in a shape expression (e.g. "N", "B + 1") with jxu_
        let mut out = String::new();
        let mut cur = String::new();
        for ch in s.chars().chain(std::iter::once(' ')) {
            if ch.is_alphanumeric() || ch == '_' { cur.push(ch); continue; }
            if !cur.is_empty() {
                if cur.chars().next().map(|c| c.is_ascii_digit()).unwrap_or(false) { out.push_str(&cur); } else { out.push_str(&format!("jxu_{}", cur)); }
                cur.clear();
            }
            out.push(ch);
        }
        out.pop();
        out
    }

    /// result type for ok()/err(): prefer the expected type from context when the expression's
    /// own type has an unknown side
    fn result_context(&self, own: &Ty) -> Ty {
        let complete = |t: &Ty| matches!(t, Ty::Result { ok, err } if !matches!(**ok, Ty::Unknown) && !matches!(**err, Ty::Unknown));
        if complete(own) { return own.clone(); }
        if let Some(x) = self.expect.iter().rev().find(|t| matches!(t, Ty::Result { .. })) {
            if complete(x) { return x.clone(); }
            if let (Ty::Result { ok: a, err: b }, Ty::Result { ok: c, err: d }) = (own, x) {
                let ok = if matches!(**a, Ty::Unknown) { c.clone() } else { a.clone() };
                let err = if matches!(**b, Ty::Unknown) { d.clone() } else { b.clone() };
                return Ty::Result { ok, err };
            }
        }
        own.clone()
    }

    fn expr(&mut self, e: &IrExpr) -> String {
        match &e.kind {
            IrExprKind::Int(n) => format!("{}", n),
            IrExprKind::Float(f) => { let s = format!("{:?}", f); let s = if s.contains('.') || s.contains('e') { s } else { format!("{}.0", s) }; if f.is_finite() { s } else if f.is_nan() { "((double)NAN)".into() } else if *f > 0.0 { "((double)INFINITY)".into() } else { "(-(double)INFINITY)".into() } }
            IrExprKind::Str(s) => format!("jx_str_lit({})", c_string_literal(s)),
            IrExprKind::Bool(b) => if *b { "true".into() } else { "false".into() },
            IrExprKind::Size(n, u) => {
                let mult: i64 = match u.as_str() { "KB" => 1 << 10, "MB" => 1 << 20, "GB" => 1 << 30, "TB" => 1i64 << 40, _ => 1 };
                match n.checked_mul(mult) {
                    Some(v) => format!("{}", v),
                    None => { self.errors.push(format!("size literal {}.{} overflows the 64-bit byte range", n, u)); "0".into() }
                }
            }
            IrExprKind::Device(d) => d.name().to_string(),
            IrExprKind::Var(n) => {
                if self.lookup_name(n).is_none() && self.regions.iter().any(|(r, _)| r == n) { return self.region_cname(n); }
                self.cname(n)
            }
            IrExprKind::Unary(op, x) => {
                let v = self.expr(x);
                if matches!(op, crate::ast::UnOp::Not) { format!("(!{})", v) }
                else if scalar_is_signed_int(&x.ty) { format!("jx_neg_sw({}, {})", v, signed_bits(&x.ty)) } // N8: -i64::MIN wraps
                else { format!("(-{})", v) }
            }
            IrExprKind::Range(a, b) => format!("{}..{}", self.expr(a), self.expr(b)),
            IrExprKind::Binary(op, a, b) => {
                let x = self.expr(a);
                let y = self.expr(b);
                let lt = is_tensor(&a.ty);
                let rt = is_tensor(&b.ty);
                if *op == BinOp::MatMul { return format!("jx_matmul({}, {})", x, y); }
                if lt || rt {
                    let code = match op_code(*op) { Some(c) => c, None => 0 };
                    return match (lt, rt) {
                        (true, true) => format!("jx_ewise({}, {}, {})", x, y, code),
                        (true, false) => format!("jx_scalar_r({}, (double)({}), (int64_t)({}), {})", x, y, y, code),
                        _ => format!("jx_scalar_l((double)({}), (int64_t)({}), {}, {})", x, x, y, code),
                    };
                }
                if matches!(a.ty, Ty::Scalar(Sc::Str)) && matches!(b.ty, Ty::Scalar(Sc::Str)) {
                    return match *op {
                        BinOp::Add => format!("jx_str_concat({}, {})", x, y),
                        BinOp::Eq => format!("jx_str_eq({}, {})", x, y),
                        BinOp::Ne => format!("(!jx_str_eq({}, {}))", x, y),
                        _ => { self.errors.push(format!("operator '{}' is not supported for strings", op.sym())); "false".to_string() }
                    };
                }
                self.scalar_binop(*op, &x, &y, &a.ty, &b.ty)
            }
            IrExprKind::Call { name, args } => {
                let a: Vec<String> = args.iter().map(|x| self.expr(x)).collect();
                if self.externs.iter().any(|x| x == name) {
                    let ptys = self.sigs.get(name).cloned().unwrap_or_default();
                    let a: Vec<String> = a.into_iter().enumerate().map(|(i, v)| match (ptys.get(i), args.get(i).map(|x| &x.ty)) {
                        (Some(Ty::Scalar(Sc::Str)), _) => format!("(const char *)({}).ptr", v),
                        (Some(Ty::Scalar(Sc::Ptr)), _) => format!("(const char *)({})", v),
                        _ => v,
                    }).collect();
                    format!("{}({})", name, a.join(", "))
                }
                else { format!("jxu_{}({})", name, a.join(", ")) }
            }
            IrExprKind::Builtin { name, args } => {
                let a: Vec<String> = args.iter().map(|(_, x)| self.expr(x)).collect();
                match name.as_str() {
                    "print" => {
                        let mut parts = Vec::new();
                        for (i, (_, x)) in args.iter().enumerate() {
                            if i > 0 { parts.push("jx_print_str(jx_str_lit(\" \"))".to_string()); }
                            let v = &a[i];
                            parts.push(match &x.ty {
                                Ty::Scalar(Sc::Str) => format!("jx_print_str({})", v),
                                Ty::Tensor { .. } | Ty::Array { .. } => format!("jx_print_tensor({})", v),
                                t if is_float_ty(t) => format!("jx_print_f64({})", v),
                                Ty::Scalar(Sc::Bool) => format!("jx_print_bool({})", v),
                                t if scalar_is_unsigned(t) => format!("jx_print_u64((uint64_t)({}))", v),
                                _ => format!("jx_print_i64((int64_t)({}))", v),
                            });
                        }
                        parts.push("jx_print_str(jx_str_lit(\"\\n\"))".to_string());
                        parts.join(", ")
                    }
                    "dot" => {
                        let dt = elem_dtype(&args[0].1.ty);
                        if crate::check::is_float_ty(&dt) || dt == "{float}" { format!("jx_dot_f({}, {})", a[0], a[1]) } else { format!("jx_dot_i({}, {})", a[0], a[1]) }
                    }
                    "ok" | "err" => {
                        let rt = self.result_context(&e.ty);
                        let n = match &rt { Ty::Result { ok, err } => result_c_name(ok, err), _ => "jx_res_usize_str".into() };
                        if name == "ok" { format!("({}){{ .is_ok = true, .ok = {} }}", n, a[0]) }
                        else { format!("({}){{ .is_ok = false, .err = {} }}", n, a[0]) }
                    }
                    "silu" => format!("jx_silu({})", a[0]),
                    "causal_mask" => format!("jx_causal_mask({})", a[0]),
                    "softmax" => {
                        let axis = args.iter().find(|(n, _)| n.as_deref() == Some("axis")).map(|(_, x)| x)
                            .or_else(|| args.get(1).map(|(_, x)| x));
                        let ax = axis.map(|x| self.expr(x)).unwrap_or_else(|| "-1".into());
                        format!("jx_softmax({}, (int64_t)({}))", a[0], ax)
                    }
                    "sqrt" => format!("sqrt({})", a[0]),
                    "html_escape" | "json_escape" | "sql_escape" => format!("jx_{}({})", name, a.first().cloned().unwrap_or_else(|| "jx_str_lit(\"\")".into())),
                    "http_response" => format!("jx_http_response((int64_t)({}), {}, {})", a.first().cloned().unwrap_or_else(|| "0".into()), a.get(1).cloned().unwrap_or_else(|| "jx_str_lit(\"\")".into()), a.get(2).cloned().unwrap_or_else(|| "jx_str_lit(\"\")".into())),
                    "sql_create" => format!("jx_sql_create({})", a.first().cloned().unwrap_or_else(|| "jx_str_lit(\"\")".into())),
                    "sql_add_column" => format!("jx_sql_add_column((int64_t)({}), {})", a.first().cloned().unwrap_or_else(|| "-1".into()), a.get(1).cloned().unwrap_or_else(|| "jx_str_lit(\"\")".into())),
                    "sql_insert_begin" => format!("jx_sql_insert_begin((int64_t)({}))", a.first().cloned().unwrap_or_else(|| "-1".into())),
                    "sql_insert_set" | "sql_count_where" | "sql_select_where" => format!("jx_{}((int64_t)({}), {}, {})", name, a.first().cloned().unwrap_or_else(|| "-1".into()), a.get(1).cloned().unwrap_or_else(|| "jx_str_lit(\"\")".into()), a.get(2).cloned().unwrap_or_else(|| "jx_str_lit(\"\")".into())),
                    "css_escape" | "shell_quote" => format!("jx_{}({})", name, a.first().cloned().unwrap_or_else(|| "jx_str_lit(\"\")".into())),
                    "html_tag" | "config_get" => format!("jx_{}({}, {})", name, a.first().cloned().unwrap_or_else(|| "jx_str_lit(\"\")".into()), a.get(1).cloned().unwrap_or_else(|| "jx_str_lit(\"\")".into())),
                    "css_rule" | "http_request_build" => format!("jx_{}({}, {}, {})", name, a.first().cloned().unwrap_or_else(|| "jx_str_lit(\"\")".into()), a.get(1).cloned().unwrap_or_else(|| "jx_str_lit(\"\")".into()), a.get(2).cloned().unwrap_or_else(|| "jx_str_lit(\"\")".into())),
                    "http_url_safe" | "shell_arg_safe" => format!("jx_{}({})", name, a.first().cloned().unwrap_or_else(|| "jx_str_lit(\"\")".into())),
                    "regex_match" | "schema_check_type" => format!("jx_{}({}, {})", name, a.first().cloned().unwrap_or_else(|| "jx_str_lit(\"\")".into()), a.get(1).cloned().unwrap_or_else(|| "jx_str_lit(\"\")".into())),
                    "sql_sum_where" => format!("jx_sql_sum_where((int64_t)({}), {}, {}, {})", a.first().cloned().unwrap_or_else(|| "-1".into()), a.get(1).cloned().unwrap_or_else(|| "jx_str_lit(\"\")".into()), a.get(2).cloned().unwrap_or_else(|| "jx_str_lit(\"\")".into()), a.get(3).cloned().unwrap_or_else(|| "jx_str_lit(\"\")".into())),
                    other => { self.errors.push(format!("builtin '{}' is not supported by the v0.1 C backend", other)); "0".into() }
                }
            }
            IrExprKind::DeviceTransfer { value, from, to } => {
                let v = self.expr(value);
                if is_tensor(&value.ty) { format!("jx_transfer({}, \"{}\", \"{}\")", v, from.name(), to.name()) } else { v }
            }
            IrExprKind::Method { recv, name, args } => {
                let r = self.expr(recv);
                let a: Vec<String> = args.iter().map(|x| self.expr(x)).collect();
                if name == "transpose" { return format!("jx_transpose({}, {}, {})", r, a.first().cloned().unwrap_or("0".into()), a.get(1).cloned().unwrap_or("0".into())); }
                self.errors.push(format!("method '{}' is not supported by the v0.1 C backend", name));
                r
            }
            IrExprKind::Field { recv, name } => {
                let r = self.expr(recv);
                if matches!(recv.ty, Ty::Struct { .. }) { format!("{}.jxu_{}", r, name) } else { format!("{}.{}", r, name) }
            }
            IrExprKind::Index { recv, indices } => {
                let r = self.expr(recv);
                if indices.len() == 1 {
                    let i = self.expr(&indices[0]);
                    if !is_tensor(&recv.ty) { self.errors.push("indexing a non-tensor value is not supported by the v0.1 C backend".into()); return r; }
                    match &e.ty {
                        Ty::Scalar(Sc::Bool) => format!("jx_tensor_get_bool({}, {})", r, i),
                        t if is_float_ty(t) => if matches!(t, Ty::Scalar(Sc::Float(n)) if n == "f64") { format!("jx_tensor_get_f64({}, {})", r, i) } else { format!("jx_tensor_get_f32({}, {})", r, i) },
                        Ty::Scalar(_) => format!("jx_tensor_get_i64({}, {})", r, i),
                        _ => { self.errors.push("partial indexing (rank > 1) is not supported by the v0.1 C backend".into()); r }
                    }
                } else if !indices.is_empty() && is_tensor(&recv.ty) && matches!(e.ty, Ty::Scalar(_)) {
                    let ix: Vec<String> = indices.iter().map(|x| format!("(int64_t)({})", self.expr(x))).collect();
                    let arr = format!("(const int64_t[]){{ {} }}", ix.join(", "));
                    match &e.ty {
                        Ty::Scalar(Sc::Bool) => format!("jx_tensor_getn_bool({}, {}, {})", r, arr, ix.len()),
                        t if is_float_ty(t) => if matches!(t, Ty::Scalar(Sc::Float(n)) if n == "f64") { format!("jx_tensor_getn_f64({}, {}, {})", r, arr, ix.len()) } else { format!("jx_tensor_getn_f32({}, {}, {})", r, arr, ix.len()) },
                        _ => format!("jx_tensor_getn_i64({}, {}, {})", r, arr, ix.len()),
                    }
                } else { self.errors.push("multi-dimensional indexing is not supported by the v0.1 C backend".into()); r }
            }
            IrExprKind::Cast { value, to } => {
                let v = self.expr(value);
                let ct = match to.as_str() { "f64" => "double", "f32" | "f16" | "bf16" | "fp8" => "float", "usize" => "size_t", "i32" => "int32_t", "i64" => "int64_t", "u32" => "uint32_t", "u8" => "uint8_t", "bool" => "bool", _ => "int64_t" };
                format!("(({})({}))", ct, v)
            }
            IrExprKind::Try(x) => { let v = self.expr(x); format!("jx_try_fail({}.is_ok)", v) }
            IrExprKind::Array(xs) => {
                let vals: Vec<String> = xs.iter().map(|x| self.expr(x)).collect();
                self.tmp += 1;
                let name = format!("__jx_t_lit_{}", self.tmp);
                let dt = elem_dtype(&e.ty);
                let code = dtype_code(&dt);
                let ct = match code { 1 => "double", 2 => "int32_t", 3 => "int64_t", 4 => "uint8_t", 5 => "uint8_t", 6 => "int8_t", 7 => "int16_t", 8 => "uint16_t", 9 => "uint32_t", 10 => "uint64_t", 11 => "size_t", _ => "float" };
                // compact dtypes: the literal array holds plain floats; jx_tensor_from quantizes into f16/bf16/fp8 storage
                let src_code = if code >= 12 { 0 } else { code };
                let lit = if vals.is_empty() { "0".to_string() } else { vals.join(", ") };
                self.pre.push(format!("{} {}[] = {{{}}};", ct, name, lit));
                format!("jx_tensor_from({}, {}, {}, {})", name, vals.len(), src_code, code)
            }
            IrExprKind::StructLit { name, fields } => {
                let fs: Vec<String> = fields.iter().map(|(n, v)| format!(".jxu_{} = {}", n, self.expr(v))).collect();
                format!("(jx_s_{}){{{}}}", name, fs.join(", "))
            }
            IrExprKind::RegionAlloc { region, method, dtype, shape, args } => {
                let rc = self.region_cname(region);
                if method == "format" {
                    let fmt = args.first().map(|a| self.expr(a)).unwrap_or_else(|| { self.errors.push("region format without format string".into()); "jx_str_lit(\"\")".into() });
                    let mut fa = Vec::new();
                    for a in args.iter().skip(1) {
                        let v = self.expr(a);
                        fa.push(match &a.ty {
                            Ty::Scalar(Sc::Str) => format!("(jx_fmt_arg){{ 3, 0, 0, 0.0, {} }}", v),
                            Ty::Scalar(Sc::Bool) => format!("(jx_fmt_arg){{ 4, ({}) ? 1 : 0, 0, 0.0, {{ NULL, 0 }} }}", v),
                            t if is_float_ty(t) => format!("(jx_fmt_arg){{ 2, 0, 0, (double)({}), {{ NULL, 0 }} }}", v),
                            t if scalar_is_unsigned(t) => format!("(jx_fmt_arg){{ 1, 0, (uint64_t)({}), 0.0, {{ NULL, 0 }} }}", v),
                            Ty::Scalar(sc) if matches!(sc, Sc::Int(_) | Sc::IntLit | Sc::Dim | Sc::Size) => format!("(jx_fmt_arg){{ 0, (int64_t)({}), 0, 0.0, {{ NULL, 0 }} }}", v),
                            other => { self.errors.push(format!("format argument of type {} is not supported by the v0.1 C backend", other.show())); "0".into() }
                        });
                    }
                    let arr = if fa.is_empty() { "NULL".to_string() } else { format!("(const jx_fmt_arg[]){{ {} }}", fa.join(", ")) };
                    return format!("jx_region_format(&{}, {}, {}, {})", rc, fmt, arr, fa.len());
                }
                let mode = match method.as_str() { "zeros" => 0, "ones" => 1, "empty" | "alloc" => 2, other => { self.errors.push(format!("region method '{}' is not supported by the v0.1 C backend", other)); 0 } };
                if shape.is_empty() { self.errors.push("region allocation without a shape is not supported by the v0.1 C backend".into()); }
                if shape.len() > 8 { self.errors.push("region allocation with rank > 8 is not supported by the v0.1 C backend".into()); }
                let dims: Vec<String> = shape.iter().map(|d| format!("(int64_t)({})", self.shape_expr(d))).collect();
                let dims = if dims.is_empty() { "1".to_string() } else { dims.join(", ") };
                format!("jx_region_alloc_nd(&{}, (const int64_t[]){{ {} }}, {}, {}, {})", rc, dims, shape.len().max(1), dtype_code(dtype), mode)
            }
            IrExprKind::Unsafe(b) => {
                let mut last = "0".to_string();
                for s in b { if let IrStmt::Expr(x) = s { last = self.expr(x); } }
                last
            }
        }
    }
}

const RUNTIME: &str = include_str!("runtime.c");
