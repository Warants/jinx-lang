// Static analyzer: shapes (polynomial dims + where constraints), devices, scalar types,
// mut, regions (scope depth + origin), result must_use, unsafe boundary, kernel contracts.
use crate::ast::*;
use crate::lexer::Span;
use std::collections::{BTreeMap, HashMap};

#[derive(Clone, Debug)]
pub struct Diag { pub span: Span, pub msg: String }

// ---------------- polynomial dimension expressions ----------------
// A dimension is an integer polynomial over dimension symbols, kept in canonical form,
// so that e.g. Heads * HeadDim and HeadDim * Heads are recognised as equal.
pub type Mono = Vec<(String, u32)>;
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Poly { pub terms: BTreeMap<Mono, i64> }

impl Poly {
    pub fn constant(n: i64) -> Poly { let mut t = BTreeMap::new(); if n != 0 { t.insert(vec![], n); } Poly { terms: t } }
    pub fn sym(s: &str) -> Poly { let mut t = BTreeMap::new(); t.insert(vec![(s.to_string(), 1)], 1); Poly { terms: t } }
    fn clean(mut self) -> Poly { self.terms.retain(|_, c| *c != 0); self }
    pub fn add(&self, o: &Poly) -> Poly { let mut t = self.terms.clone(); for (m, c) in &o.terms { *t.entry(m.clone()).or_insert(0) += c; } Poly { terms: t }.clean() }
    pub fn neg(&self) -> Poly { Poly { terms: self.terms.iter().map(|(m, c)| (m.clone(), -c)).collect() } }
    pub fn sub(&self, o: &Poly) -> Poly { self.add(&o.neg()) }
    pub fn mul(&self, o: &Poly) -> Poly {
        let mut t: BTreeMap<Mono, i64> = BTreeMap::new();
        for (m1, c1) in &self.terms {
            for (m2, c2) in &o.terms {
                let mut m: BTreeMap<String, u32> = BTreeMap::new();
                for (s, p) in m1.iter().chain(m2.iter()) { *m.entry(s.clone()).or_insert(0) += p; }
                *t.entry(m.into_iter().collect()).or_insert(0) += c1 * c2;
            }
        }
        Poly { terms: t }.clean()
    }
    pub fn as_const(&self) -> Option<i64> {
        if self.terms.is_empty() { return Some(0); }
        if self.terms.len() == 1 { if let Some(c) = self.terms.get(&vec![]) { return Some(*c); } }
        None
    }
    pub fn is_one(&self) -> bool { self.as_const() == Some(1) }
    /// substitute symbol s by polynomial p
    pub fn subst(&self, s: &str, p: &Poly) -> Poly {
        let mut out = Poly::constant(0);
        for (m, c) in &self.terms {
            let mut term = Poly::constant(*c);
            for (sym, pow) in m {
                let base = if sym == s { p.clone() } else { Poly::sym(sym) };
                for _ in 0..*pow { term = term.mul(&base); }
            }
            out = out.add(&term);
        }
        out
    }
    pub fn show(&self) -> String {
        if self.terms.is_empty() { return "0".into(); }
        let mut parts: Vec<(bool, String)> = Vec::new();
        let mut items: Vec<(&Mono, &i64)> = self.terms.iter().collect();
        items.sort_by_key(|(m, _)| m.is_empty());
        for (m, c) in items {
            let neg = *c < 0;
            let a = c.abs();
            let body = if m.is_empty() { a.to_string() } else {
                let vars = m.iter().map(|(s, p)| if *p == 1 { s.clone() } else { format!("{}^{}", s, p) }).collect::<Vec<_>>().join("*");
                if a == 1 { vars } else { format!("{}*{}", a, vars) }
            };
            parts.push((neg, body));
        }
        let mut s = String::new();
        for (i, (neg, body)) in parts.iter().enumerate() {
            if i == 0 { if *neg { s.push('-'); } } else { s.push_str(if *neg { " - " } else { " + " }); }
            s.push_str(body);
        }
        s
    }
}
pub fn shape_str(s: &[Poly]) -> String { s.iter().map(|d| d.show()).collect::<Vec<_>>().join(", ") }

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dev { Cpu, Gpu, Auto }
impl Dev {
    fn of(d: Device) -> Dev { match d { Device::Cpu => Dev::Cpu, Device::Gpu => Dev::Gpu, Device::Auto => Dev::Auto } }
    pub fn name(self) -> &'static str { match self { Dev::Cpu => "@cpu", Dev::Gpu => "@gpu", Dev::Auto => "@auto" } }
}

/// scalar category
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Sc {
    IntLit, FloatLit,
    Int(String), Float(String),
    Bool, Str, Bytes, Ptr,
    Dim,          // a dimension symbol used as a value (integer-like)
    Size,
    Other(String) // opaque builtin results (id3, range, ...)
}
pub fn is_int_ty(n: &str) -> bool { ["i8", "i16", "i32", "i64", "u8", "u16", "u32", "u64", "usize"].contains(&n) }
pub fn is_float_ty(n: &str) -> bool { ["f64", "f32", "f16", "bf16", "fp8"].contains(&n) }

impl Sc {
    pub fn show(&self) -> String {
        match self {
            Sc::IntLit => "{integer}".into(), Sc::FloatLit => "{float}".into(),
            Sc::Int(n) | Sc::Float(n) | Sc::Other(n) => n.clone(),
            Sc::Bool => "bool".into(), Sc::Str => "str".into(), Sc::Bytes => "bytes".into(), Sc::Ptr => "ptr".into(),
            Sc::Dim => "dim".into(), Sc::Size => "size".into(),
        }
    }
    fn is_intlike(&self) -> bool { matches!(self, Sc::IntLit | Sc::Int(_) | Sc::Dim) }
    fn is_floatlike(&self) -> bool { matches!(self, Sc::FloatLit | Sc::Float(_)) }
    /// can a value of type self be used where want is expected (without cast)?
    pub fn fits(&self, want: &Sc) -> bool {
        if self == want { return true; }
        match (self, want) {
            (Sc::IntLit, w) if w.is_intlike() => true,
            (Sc::FloatLit, w) if w.is_floatlike() => true,
            (Sc::Dim, Sc::Int(_)) => true,
            (s, Sc::Dim) if s.is_intlike() => true,
            (Sc::Other(_), _) | (_, Sc::Other(_)) => true,
            _ => false,
        }
    }
    /// result type of combining two scalars in arithmetic; None if incompatible
    fn combine(a: &Sc, b: &Sc) -> Option<Sc> {
        if a == b { return Some(a.clone()); }
        if matches!(a, Sc::Other(_)) { return Some(b.clone()); }
        if matches!(b, Sc::Other(_)) { return Some(a.clone()); }
        match (a.is_intlike(), b.is_intlike(), a.is_floatlike(), b.is_floatlike()) {
            (true, true, _, _) => {
                Some(match (a, b) {
                    (Sc::IntLit, x) | (x, Sc::IntLit) => x.clone(),
                    (Sc::Dim, x) | (x, Sc::Dim) => x.clone(),
                    _ => return None,
                })
            }
            (_, _, true, true) => Some(match (a, b) { (Sc::FloatLit, x) | (x, Sc::FloatLit) => x.clone(), _ => return None }),
            _ => None,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum Ty {
    Scalar(Sc),
    Tensor { dtype: String, shape: Vec<Poly>, dev: Dev, layout: Layout },
    Array { elem: Sc, len: usize },
    Struct { name: String, args: Vec<Poly> },
    Result { ok: Box<Ty>, err: Box<Ty> },
    Region(String),
    Void,
    Unknown,
}
impl Ty {
    pub fn show(&self) -> String {
        match self {
            Ty::Scalar(s) => s.show(),
            Ty::Tensor { dtype, shape, dev, layout } => format!("tensor<{}{}>[{}] {}", dtype, if *layout == Layout::RowMajor { String::new() } else { format!(", {}", layout.name()) }, shape_str(shape), dev.name()),
            Ty::Array { elem, len } => format!("[{}; {}]", elem.show(), len),
            Ty::Struct { name, args } => if args.is_empty() { name.clone() } else { format!("{}<{}>", name, shape_str(args)) },
            Ty::Result { ok, err } => format!("result<{}, {}>", ok.show(), err.show()),
            Ty::Region(n) => format!("region {}", n),
            Ty::Void => "void".into(),
            Ty::Unknown => "?".into(),
        }
    }
    pub fn shape(&self) -> Option<Vec<Poly>> {
        match self { Ty::Tensor { shape, .. } => Some(shape.clone()), Ty::Array { len, .. } => Some(vec![Poly::constant(*len as i64)]), _ => None }
    }
    pub fn dev(&self) -> Option<Dev> { match self { Ty::Tensor { dev, .. } => Some(*dev), Ty::Array { .. } => Some(Dev::Cpu), _ => None } }
    pub fn is_result(&self) -> bool { matches!(self, Ty::Result { .. }) }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Origin { pub name: String, pub depth: usize }

#[derive(Clone, Debug)]
pub struct Val { pub ty: Ty, pub origin: Option<Origin> }
impl Val { fn new(ty: Ty) -> Val { Val { ty, origin: None } } fn unknown() -> Val { Val::new(Ty::Unknown) } }

#[derive(Clone, Debug)]
struct Binding { ty: Ty, mutable: bool, origin: Option<Origin>, scope_depth: usize, used: bool, span: Span }

#[derive(Clone, Debug)]
pub struct FnSig { pub kind: FnKind, pub generics: Vec<String>, pub params: Vec<(String, Ty)>, pub ret: Option<Ty>, pub wheres: Vec<(Poly, Poly)>, pub param_mut: Vec<bool> }

#[derive(Clone, Debug)]
struct StructInfo { generics: Vec<String>, fields: Vec<(String, bool, Ty)>, wheres: Vec<(Poly, Poly)> }

#[derive(Clone, Debug)]
struct RegionInfo { name: String, depth: usize, dev: Dev }

/// Interprocedural summary of a function's `mut` parameters (region-escape via write-back).
/// `writes[i]` = parameter indices j such that (part of) parameter j may be stored into `mut`
/// parameter i. `local_region[i]` = true if `mut` parameter i may be overwritten with memory
/// allocated in a region inside the callee, or with the value of a `mut` parameter that the
/// callee itself overwrites with such memory.
#[derive(Clone, Debug, Default, PartialEq)]
struct MutSummary { writes: Vec<Vec<usize>>, local_region: Vec<bool> }

/// abstract sources of a value in the summary analysis
#[derive(Clone, Debug, Default, PartialEq)]
struct SrcSet { params: Vec<usize>, local_region: bool }
impl SrcSet {
    fn union(&mut self, o: &SrcSet) { for p in &o.params { if !self.params.contains(p) { self.params.push(*p); } } self.local_region |= o.local_region; }
}

pub struct Checker {
    pub errors: Vec<Diag>,
    dim_values: HashMap<String, i64>,
    dims: Vec<String>,
    structs: HashMap<String, StructInfo>,
    pub fns: HashMap<String, FnSig>,
    scopes: Vec<HashMap<String, Binding>>,
    depth: usize,
    regions: Vec<RegionInfo>,
    all_regions: Vec<String>,
    constraints: Vec<(Poly, Poly)>,
    ret: Option<Ty>,
    fn_name: String,
    fn_kind: FnKind,
    unsafe_depth: usize,
    /// generic dimension parameters currently in scope (looked up before module-level dim constants)
    generics_active: Vec<String>,
    /// module-level `dim` names (with or without a constant value)
    module_dims: Vec<String>,
    /// > 0 while checking a divergent branch/loop body inside a kernel (if / for)
    divergent: usize,
    /// kernel fn: a `return` was executed on a divergent path (inside if/else/for) before this point
    divergent_return_seen: bool,
    /// bodies of user functions (for the interprocedural mut-parameter escape summary)
    fn_bodies: HashMap<String, FnDecl>,
    /// function name -> summary of what its `mut` parameters may be overwritten with
    summaries: HashMap<String, MutSummary>,
}

fn empty_checker() -> Checker {
    Checker {
        errors: Vec::new(), dim_values: HashMap::new(), dims: Vec::new(), structs: HashMap::new(), fns: HashMap::new(),
        scopes: Vec::new(), depth: 0, regions: Vec::new(), all_regions: Vec::new(), constraints: Vec::new(),
        ret: None, fn_name: String::new(), fn_kind: FnKind::Host, unsafe_depth: 0,
        generics_active: Vec::new(), module_dims: Vec::new(), divergent: 0,
        divergent_return_seen: false, fn_bodies: HashMap::new(), summaries: HashMap::new(),
    }
}

/// H1 / B1: controle van `extern`-blokken. `extern "C"` is VEILIG-BY-DEFAULT:
/// - standaard (`allow_extern == false`) is elke `extern`-declaratie verboden; alleen de
///   expliciete opt-in `--allow-extern` staat `extern "C"` toe (`--no-extern` blijft als
///   expliciete alias voor "uit" bestaan);
/// - de ABI-string moet exact "C" zijn;
/// - een gebruiker mag geen interne runtime-symbolen (`jx_*` of `__jx_*`) herdeclareren;
/// - gevaarlijke libc/POSIX-symbolen (processtart, dynamisch laden, geheugenbescherming,
///   signalen, bestandssysteem-mutaties) worden ALTIJD geweigerd, ook met `--allow-extern`;
/// - B2: voor bekende symbolen wordt de gedeclareerde signatuur gecontroleerd.
// N4: de harde blokkadelijst staat in `crate::audit::DANGEROUS_EXTERN` (gedeeld met de AST-audit).

/// B2: bekende signaturen (parametertypes, returntype; "void" = geen returntype).
const KNOWN_EXTERN_SIGS: &[(&str, &[&str], &str)] = &[
    ("llabs", &["i64"], "i64"),
    ("labs", &["i64"], "i64"),
    ("abs", &["i32"], "i32"),
    ("strlen", &["str"], "usize"),
    ("strcmp", &["str", "str"], "i32"),
    ("strncmp", &["str", "str", "usize"], "i32"),
    ("strnlen", &["*const u8", "usize"], "usize"),
    ("write_stdout_bytes", &["*const u8", "usize"], "i32"),
];

fn type_text(t: &Type) -> String {
    match t {
        Type::Named { name, args, .. } if args.is_empty() => name.clone(),
        Type::Named { name, .. } => format!("{}<...>", name),
        Type::Ptr { mutable, inner, .. } => format!("*{} {}", if *mutable { "mut" } else { "const" }, type_text(inner)),
        Type::Result { ok, err, .. } => format!("result<{}, {}>", type_text(ok), type_text(err)),
        Type::Tensor { dtype, .. } => format!("tensor<{}>", dtype),
    }
}

/// N4: `extern_fns` is de expliciete allowlist uit `--allow-extern-fn=<naam>`.
/// - `None`: geen allowlist opgegeven; met `allow_extern` zijn alle niet-geblokkeerde symbolen toegestaan (bestaand gedrag).
/// - `Some(lijst)`: alleen symbolen uit de lijst worden doorgelaten; geblokkeerde symbolen blijven altijd geweigerd.
fn check_externs(m: &Module, allow_extern: bool, extern_fns: Option<&[String]>, errors: &mut Vec<Diag>) {
    for it in &m.items {
        if let Item::Extern { abi, fns, span } = it {
            if !allow_extern {
                errors.push(Diag { span: *span, msg: "extern \"C\" declarations are disabled by default (safe-by-default); pass --allow-extern to opt in".into() });
            }
            if abi != "C" {
                errors.push(Diag { span: *span, msg: format!("unsupported extern ABI \"{}\" (only \"C\" is supported)", abi) });
            }
            for f in fns {
                if f.name.starts_with("jx_") || f.name.starts_with("__jx_") {
                    errors.push(Diag { span: f.span, msg: format!("extern function '{}' redeclares an internal Jinx runtime symbol (names starting with 'jx_' or '__jx_' are reserved)", f.name) });
                }
                if crate::audit::is_dangerous_extern(&f.name) {
                    errors.push(Diag { span: f.span, msg: format!("dangerous extern symbol '{}' is blocked at the extern \"C\" boundary (process execution, dynamic loading, memory protection, signals or filesystem mutation)", f.name) });
                } else if let Some(list) = extern_fns {
                    if allow_extern && !list.iter().any(|n| n == &f.name) {
                        errors.push(Diag { span: f.span, msg: format!("extern-symbool '{}' staat niet op de allowlist; sta het expliciet toe met --allow-extern-fn={}", f.name, f.name) });
                    }
                }
                if let Some((_, want_params, want_ret)) = KNOWN_EXTERN_SIGS.iter().find(|(n, _, _)| *n == f.name) {
                    let got_params: Vec<String> = f.params.iter().map(|p| type_text(&p.ty)).collect();
                    let got_ret = f.ret.as_ref().map(type_text).unwrap_or_else(|| "void".into());
                    let sig_ok = got_params.len() == want_params.len()
                        && got_params.iter().zip(want_params.iter()).all(|(g, w)| g == w)
                        && got_ret == *want_ret
                        && f.generics.is_empty()
                        && f.params.iter().all(|p| !p.mutable);
                    if !sig_ok {
                        errors.push(Diag { span: f.span, msg: format!(
                            "extern signature mismatch for '{}': declared ({}) -> {}, expected ({}) -> {}",
                            f.name, got_params.join(", "), got_ret, want_params.join(", "), want_ret) });
                    }
                }
            }
        }
    }
}

/// Standaardcontrole: `extern "C"` is uit (veilig-by-default).
pub fn check(m: &Module) -> Vec<Diag> { check_with(m, false) }

/// `allow_extern`: alleen `true` met de opt-in vlag `--allow-extern`.
pub fn check_with(m: &Module, allow_extern: bool) -> Vec<Diag> { check_with_extern_fns(m, allow_extern, None) }

/// Zoals `check_with`, met optionele expliciete allowlist van extern-symbolen (N4).
pub fn check_with_extern_fns(m: &Module, allow_extern: bool, extern_fns: Option<&[String]>) -> Vec<Diag> {
    let mut c = empty_checker();
    check_externs(m, allow_extern, extern_fns, &mut c.errors);
    c.collect(m);
    c.compute_summaries();
    for it in &m.items {
        match it {
            Item::Fn(f) => c.check_fn(f),
            Item::Struct(s) => c.check_struct(s),
            _ => {}
        }
    }
    c.errors.sort_by_key(|d| (d.span.line, d.span.col));
    c.errors.dedup_by(|a, b| a.span == b.span && a.msg == b.msg);
    c.errors
}

/// Build signatures without checking bodies (used by IR lowering).
pub fn signatures(m: &Module) -> HashMap<String, FnSig> {
    let mut c = empty_checker();
    c.collect(m);
    c.fns
}

impl Checker {
    fn err(&mut self, span: Span, msg: impl Into<String>) { self.errors.push(Diag { span, msg: msg.into() }); }

    fn collect(&mut self, m: &Module) {
        for it in &m.items {
            match it {
                Item::Dim { names, .. } => for (n, v) in names { self.dims.push(n.clone()); self.module_dims.push(n.clone()); if let Some(v) = v { self.dim_values.insert(n.clone(), *v); } },
                Item::Struct(s) => { self.structs.insert(s.name.clone(), StructInfo { generics: s.generics.clone(), fields: Vec::new(), wheres: Vec::new() }); }
                _ => {}
            }
        }
        for it in &m.items {
            match it {
                Item::Fn(f) => { let sig = self.sig(f); self.fns.insert(f.name.clone(), sig); self.fn_bodies.insert(f.name.clone(), f.clone()); }
                Item::Extern { fns, .. } => for f in fns { let sig = self.sig(f); self.fns.insert(f.name.clone(), sig); }
                Item::Struct(s) => {
                    let saved = self.dims.clone();
                    let saved_g = self.generics_active.clone();
                    self.enter_generics(&s.generics, s.span, "struct");
                    self.dims.extend(s.generics.iter().cloned());
                    let fields = s.fields.iter().map(|f| (f.name.clone(), f.mutable, self.resolve_ty(&f.ty))).collect();
                    let wheres = s.wheres.iter().map(|w| (self.poly(&w.lhs), self.poly(&w.rhs))).collect();
                    self.dims = saved;
                    self.generics_active = saved_g;
                    if let Some(si) = self.structs.get_mut(&s.name) { si.fields = fields; si.wheres = wheres; }
                }
                _ => {}
            }
        }
    }

    /// a generic parameter may not reuse the name of a module-level `dim`
    fn enter_generics(&mut self, generics: &[String], span: Span, what: &str) {
        for g in generics {
            if self.dim_values.contains_key(g) {
                self.err(span, format!("generic parameter '{}' of this {} shadows the module-level constant 'dim {} = {}'; rename the generic parameter", g, what, g, self.dim_values[g]));
            }
        }
        self.generics_active.extend(generics.iter().cloned());
    }

    fn sig(&mut self, f: &FnDecl) -> FnSig {
        let saved = self.dims.clone();
        let saved_g = self.generics_active.clone();
        self.enter_generics(&f.generics, f.span, "function");
        self.dims.extend(f.generics.iter().cloned());
        let params = f.params.iter().map(|p| (p.name.clone(), self.resolve_ty(&p.ty))).collect();
        let ret = f.ret.as_ref().map(|t| self.resolve_ty(t));
        let wheres = f.wheres.iter().map(|w| (self.poly(&w.lhs), self.poly(&w.rhs))).collect();
        self.dims = saved;
        self.generics_active = saved_g;
        let param_mut = f.params.iter().map(|p| p.mutable).collect();
        FnSig { kind: f.kind, generics: f.generics.clone(), params, ret, wheres, param_mut }
    }

    // ----- dimension polynomials -----
    fn poly(&mut self, d: &DimExpr) -> Poly {
        match d {
            DimExpr::Lit(n, _) => Poly::constant(*n),
            DimExpr::Sym(s, sp) => {
                if self.generics_active.contains(s) { return Poly::sym(s); }
                if let Some(v) = self.dim_values.get(s) { return Poly::constant(*v); }
                if !self.dims.contains(s) { self.err(*sp, format!("unknown dimension '{}'", s)); }
                Poly::sym(s)
            }
            DimExpr::Bin { op, lhs, rhs, .. } => {
                let a = self.poly(lhs); let b = self.poly(rhs);
                match op { DimOp::Add => a.add(&b), DimOp::Sub => a.sub(&b), DimOp::Mul => a.mul(&b) }
            }
        }
    }

    /// normalise under module-level constants and active where constraints
    fn norm(&self, p: &Poly) -> Poly {
        let mut p = p.clone();
        for _ in 0..8 {
            let before = p.clone();
            for (s, v) in &self.dim_values { p = p.subst(s, &Poly::constant(*v)); }
            for (l, r) in &self.constraints {
                for (a, b) in [(l, r), (r, l)] {
                    if a.terms.len() == 1 {
                        if let Some((m, c)) = a.terms.iter().next() {
                            if m.len() == 1 && m[0].1 == 1 && *c == 1 {
                                let s = &m[0].0;
                                if !b.terms.keys().any(|mm| mm.iter().any(|(ss, _)| ss == s)) { p = p.subst(s, b); }
                            }
                        }
                    }
                }
            }
            if p == before { break; }
        }
        p
    }
    fn dims_equal(&self, a: &Poly, b: &Poly) -> bool { self.norm(a) == self.norm(b) }
    fn dims_conflict(&self, a: &Poly, b: &Poly) -> bool { !self.dims_equal(a, b) }

    fn resolve_ty(&mut self, t: &Type) -> Ty {
        match t {
            Type::Tensor { dtype, layout, dims, device, .. } => {
                if !is_int_ty(dtype) && !is_float_ty(dtype) && dtype != "bool" { self.err(t.span(), format!("unknown tensor dtype '{}'", dtype)); }
                let shape = dims.iter().map(|d| self.poly(d)).collect();
                Ty::Tensor { dtype: dtype.clone(), shape, dev: device.map(Dev::of).unwrap_or(Dev::Auto), layout: *layout }
            }
            Type::Result { ok, err, .. } => Ty::Result { ok: Box::new(self.resolve_ty(ok)), err: Box::new(self.resolve_ty(err)) },
            Type::Ptr { inner, .. } => { let _ = self.resolve_ty(inner); Ty::Scalar(Sc::Ptr) }
            Type::Named { name, args, span } => {
                if self.structs.contains_key(name) {
                    let a = args.iter().map(|g| match g { GenericArg::Dim(d) => self.poly(d), GenericArg::Ty(_) => Poly::constant(0) }).collect();
                    Ty::Struct { name: name.clone(), args: a }
                } else if is_int_ty(name) { Ty::Scalar(Sc::Int(name.clone())) }
                else if is_float_ty(name) { Ty::Scalar(Sc::Float(name.clone())) }
                else if name == "bool" { Ty::Scalar(Sc::Bool) }
                else if name == "str" { Ty::Scalar(Sc::Str) }
                else if name == "bytes" { Ty::Scalar(Sc::Bytes) }
                else { self.err(*span, format!("unknown type '{}'", name)); Ty::Unknown }
            }
        }
    }

    fn check_struct(&mut self, s: &StructDecl) {
        let saved = self.dims.clone();
        let saved_g = self.generics_active.clone();
        self.generics_active.extend(s.generics.iter().cloned());
        self.dims.extend(s.generics.iter().cloned());
        for f in &s.fields { let _ = self.resolve_ty(&f.ty); }
        self.dims = saved;
        self.generics_active = saved_g;
    }

    fn check_fn(&mut self, f: &FnDecl) {
        let saved = self.dims.clone();
        let saved_g = self.generics_active.clone();
        self.generics_active.extend(f.generics.iter().cloned());
        self.divergent = 0;
        self.divergent_return_seen = false;
        self.dims.extend(f.generics.iter().cloned());
        let saved_constraints = std::mem::take(&mut self.constraints);
        self.scopes.clear(); self.scopes.push(HashMap::new());
        self.depth = 0; self.regions.clear(); self.all_regions.clear(); self.unsafe_depth = 0;
        self.fn_name = f.name.clone();
        self.fn_kind = f.kind;
        for p in &f.params {
            let ty = self.resolve_ty(&p.ty);
            self.scopes[0].insert(p.name.clone(), Binding { ty, mutable: p.mutable, origin: None, scope_depth: 0, used: true, span: p.span });
        }
        self.ret = f.ret.as_ref().map(|t| self.resolve_ty(t));
        for w in &f.wheres { let l = self.poly(&w.lhs); let r = self.poly(&w.rhs); self.constraints.push((l, r)); }
        if let Some(b) = &f.body {
            self.block_stmts(b);
            if let Some(ret) = &self.ret {
                if !matches!(ret, Ty::Void) && !definitely_returns_block(b) {
                    self.err(f.span, format!("missing return: not every control-flow path of '{}' (declared to return {}) ends in a 'return'", f.name, ret.show()));
                }
            }
        }
        self.check_unused_results(0);
        self.dims = saved;
        self.generics_active = saved_g;
        self.constraints = saved_constraints;
    }

    /// must_use: a `let`-bound result that is never read, unwrapped or returned
    fn check_unused_results(&mut self, scope: usize) {
        let unused: Vec<(String, Span, String)> = self.scopes[scope].iter()
            .filter(|(_, b)| !b.used && b.ty.is_result())
            .map(|(n, b)| (n.clone(), b.span, b.ty.show())).collect();
        let mut unused = unused;
        unused.sort_by(|a, b| a.0.cmp(&b.0));
        for (n, sp, t) in unused {
            self.err(sp, format!("unused {} binding '{}': results must be handled (read it, propagate with '?', or return it)", t, n));
        }
    }

    fn mark_used(&mut self, n: &str) {
        for sc in self.scopes.iter_mut().rev() { if let Some(b) = sc.get_mut(n) { b.used = true; return; } }
    }

    /// reject a result value used in a position that silently discards it
    fn check_result_operand(&mut self, v: &Val, span: Span, position: &str) {
        if v.ty.is_result() {
            self.err(span, format!("{} value used as {}; results must be handled (bind with 'let', propagate with '?', or return it)", v.ty.show(), position));
        }
    }

    fn lookup(&self, n: &str) -> Option<&Binding> { self.scopes.iter().rev().find_map(|s| s.get(n)) }

    fn block_stmts(&mut self, b: &Block) {
        self.depth += 1;
        self.scopes.push(HashMap::new());
        for s in &b.stmts { self.stmt(s); }
        self.check_unused_results(self.scopes.len() - 1);
        self.scopes.pop();
        self.depth -= 1;
    }

    /// region escape check: value origin depth must not exceed target binding depth
    fn check_escape_assign(&mut self, v: &Val, target_depth: usize, span: Span, what: &str) {
        if let Some(o) = &v.origin {
            if target_depth < o.depth {
                self.err(span, format!("region memory from '{}' cannot escape: {} lives in an outer scope (depth {}) than the region (depth {}); the memory is freed at the end of the region block", o.name, what, target_depth, o.depth));
            }
        }
    }

    fn stmt(&mut self, s: &Stmt) {
        match s {
            Stmt::Let { mutable, name, ty, init, .. } => {
                let declared = ty.as_ref().map(|t| self.resolve_ty(t));
                let mut v = self.expr(init);
                if let Some(d) = &declared { v = self.adapt_literal(v, d); }
                let mut bound = v.ty.clone();
                if let Some(d) = &declared {
                    self.check_value_against(d, &v, init.span, &format!("binding '{}'", name), false);
                    bound = d.clone();
                    if let Ty::Tensor { dev, .. } = &mut bound {
                        if *dev == Dev::Auto { if let Ty::Tensor { dev: id, .. } = &v.ty { *dev = *id; } }
                    }
                }
                if let Some(prev) = self.scopes.last().and_then(|s| s.get(name)) {
                    if !prev.used && prev.ty.is_result() {
                        let (sp, t) = (prev.span, prev.ty.show());
                        self.err(sp, format!("unused {} binding '{}': results must be handled (read it, propagate with '?', or return it)", t, name));
                    }
                }
                let span = init.span;
                if let Some(sc) = self.scopes.last_mut() { sc.insert(name.clone(), Binding { ty: bound, mutable: *mutable, origin: v.origin.clone(), scope_depth: self.depth, used: false, span }); }
            }
            Stmt::Shared { name, ty, span } => {
                if self.fn_kind != FnKind::Kernel {
                    self.err(*span, format!("'shared' buffer '{}' is only allowed inside a 'kernel fn'", name));
                }
                let t = self.resolve_ty(ty);
                if !matches!(t, Ty::Tensor { .. }) { self.err(*span, "'shared' declaration requires a tensor type"); }
                if let Some(sc) = self.scopes.last_mut() { sc.insert(name.clone(), Binding { ty: t, mutable: true, origin: None, scope_depth: self.depth, used: true, span: *span }); }
            }
            Stmt::Assign { target, op, value, span } => {
                let tv = self.expr(target);
                let mut vv = self.expr(value);
                vv = self.adapt_literal(vv, &tv.ty);
                if let Some((root, rspan)) = root_ident(target) {
                    match self.lookup(&root).cloned() {
                        Some(b) => {
                            if !b.mutable {
                                self.err(*span, format!("cannot assign to immutable binding '{}' (declare it with 'let mut' or 'mut')", root));
                            } else if let Some((false, fspan, fname)) = self.field_mutability(target) {
                                self.err(fspan, format!("cannot assign to immutable field '{}' of '{}'", fname, root));
                            }
                            self.check_escape_assign(&vv, b.scope_depth, *span, &format!("assignment target '{}'", root));
                            if let Some(o) = &vv.origin {
                                if b.scope_depth >= o.depth {
                                    for sc in self.scopes.iter_mut().rev() { if let Some(bb) = sc.get_mut(&root) { bb.origin = vv.origin.clone(); break; } }
                                }
                            }
                        }
                        None => {
                            if !self.all_regions.contains(&root) { self.err(rspan, format!("unknown variable '{}'", root)); }
                        }
                    }
                }
                if let Some(o) = op {
                    let _ = self.binary(*o, &tv.ty, &vv.ty, value.span);
                } else {
                    self.check_value_against(&tv.ty, &vv, value.span, "assignment target", false);
                }
            }
            Stmt::Region { name, size, device, body, .. } => {
                let _ = self.expr(size);
                self.depth += 1;
                self.regions.push(RegionInfo { name: name.clone(), depth: self.depth, dev: device.map(Dev::of).unwrap_or(Dev::Auto) });
                self.all_regions.push(name.clone());
                self.scopes.push(HashMap::new());
                if let Some(sc) = self.scopes.last_mut() { sc.insert(name.clone(), Binding { ty: Ty::Region(name.clone()), mutable: false, origin: None, scope_depth: self.depth, used: true, span: body.span }); }
                for s in &body.stmts { self.stmt(s); }
                self.check_unused_results(self.scopes.len() - 1);
                self.scopes.pop();
                self.regions.pop();
                self.depth -= 1;
            }
            Stmt::For { var, iter, body, .. } => {
                let _ = self.expr(iter);
                self.depth += 1;
                self.divergent += 1;
                self.scopes.push(HashMap::new());
                if let Some(sc) = self.scopes.last_mut() { sc.insert(var.clone(), Binding { ty: Ty::Scalar(Sc::Int("i64".into())), mutable: false, origin: None, scope_depth: self.depth, used: true, span: body.span }); }
                for s in &body.stmts { self.stmt(s); }
                self.check_unused_results(self.scopes.len() - 1);
                self.scopes.pop();
                self.divergent -= 1;
                self.depth -= 1;
            }
            Stmt::If { cond, then, els, span } => {
                let c = self.expr(cond);
                if let Ty::Scalar(sc) = &c.ty { if !matches!(sc, Sc::Bool | Sc::Other(_)) { self.err(*span, format!("condition of 'if' must be bool, found {}", sc.show())); } }
                self.divergent += 1;
                self.block_stmts(then);
                if let Some(e) = els { self.stmt(e); }
                self.divergent -= 1;
            }
            Stmt::Return { value, span } => {
                if self.fn_kind == FnKind::Kernel && self.divergent > 0 { self.divergent_return_seen = true; }
                if let Some(v) = value {
                    let mut vv = self.expr(v);
                    if let Some(ret) = self.ret.clone() { vv = self.adapt_literal(vv, &ret); }
                    if let Some(o) = &vv.origin {
                        self.err(*span, format!("region memory from '{}' cannot escape: returning it would outlive the region", o.name));
                    }
                    if let Some(ret) = self.ret.clone() {
                        self.check_return(&ret, &vv, v.span);
                    }
                }
            }
            Stmt::Unsafe { body, .. } => { self.unsafe_depth += 1; self.block_stmts(body); self.unsafe_depth -= 1; }
            Stmt::Block(body) => self.block_stmts(body),
            Stmt::Expr(e) => {
                let v = self.expr(e);
                if v.ty.is_result() {
                    self.err(e.span, format!("unused {} value: results must be handled (bind with 'let', propagate with '?', or return it)", v.ty.show()));
                }
            }
        }
    }

    fn field_mutability(&self, target: &Expr) -> Option<(bool, Span, String)> {
        if let ExprKind::Field { recv, name, span } = &target.kind {
            if let Ty::Struct { name: sn, .. } = self.peek_ty(recv) {
                if let Some(si) = self.structs.get(&sn) {
                    if let Some((_, m, _)) = si.fields.iter().find(|(n, _, _)| n == name) { return Some((*m, *span, name.clone())); }
                }
            }
        }
        None
    }
    fn peek_ty(&self, e: &Expr) -> Ty {
        match &e.kind { ExprKind::Ident(n) => self.lookup(n).map(|b| b.ty.clone()).unwrap_or(Ty::Unknown), _ => Ty::Unknown }
    }

    fn adapt_literal(&self, mut v: Val, expected: &Ty) -> Val {
        match (&v.ty, expected) {
            (Ty::Scalar(Sc::IntLit), Ty::Scalar(s)) if s.is_intlike() && !matches!(s, Sc::IntLit) => v.ty = Ty::Scalar(if matches!(s, Sc::Dim) { Sc::Int("usize".into()) } else { s.clone() }),
            (Ty::Scalar(Sc::FloatLit), Ty::Scalar(s)) if s.is_floatlike() && !matches!(s, Sc::FloatLit) => v.ty = Ty::Scalar(s.clone()),
            (Ty::Array { elem, len }, Ty::Tensor { dtype, .. }) if matches!(elem, Sc::IntLit | Sc::FloatLit) => {
                let e = if is_int_ty(dtype) { Sc::Int(dtype.clone()) } else if is_float_ty(dtype) { Sc::Float(dtype.clone()) } else { elem.clone() };
                v.ty = Ty::Array { elem: e, len: *len };
            }
            (Ty::Scalar(Sc::IntLit), Ty::Tensor { dtype, shape, .. }) if shape.is_empty() && is_int_ty(dtype) => { let _ = dtype; }
            _ => {}
        }
        v
    }

    fn shapes_equal(&self, a: &[Poly], b: &[Poly]) -> bool { a.len() == b.len() && a.iter().zip(b).all(|(x, y)| self.dims_equal(x, y)) }

    /// check value v against expected type d
    fn check_value_against(&mut self, d: &Ty, v: &Val, span: Span, what: &str, is_return: bool) {
        let vv = self.adapt_literal(v.clone(), d);
        let v = &vv;
        match (d, &v.ty) {
            (_, Ty::Unknown) | (Ty::Unknown, _) => {}
            (Ty::Tensor { shape: ds, dtype: dd, dev: ddev, layout: dl }, _) if v.ty.shape().is_some() => {
                let vs = v.ty.shape().unwrap_or_default();
                if !self.shapes_equal(ds, &vs) {
                    let kind = if is_return { "return shape mismatch" } else { "shape mismatch" };
                    self.err(span, format!("{} for {}: declared [{}] but value has shape [{}]", kind, what, shape_str(ds), shape_str(&vs)));
                }
                let vd = dtype_of(&v.ty);
                if dd != &vd && vd != "?" && !(vd == "{float}" && is_float_ty(dd)) && !(vd == "{integer}" && is_int_ty(dd)) {
                    self.err(span, format!("dtype mismatch for {}: declared {} but value is {}", what, dd, vd));
                }
                if let Ty::Tensor { layout: vl, .. } = &v.ty {
                    if dl != vl { self.err(span, format!("layout mismatch for {}: declared {} but value is {}", what, dl.name(), vl.name())); }
                }
                if let Some(vdev) = v.ty.dev() {
                    if *ddev != Dev::Auto && vdev != Dev::Auto && *ddev != vdev {
                        self.err(span, format!("device mismatch for {}: declared {} but value is {} (use .to({}) to move it explicitly)", what, ddev.name(), vdev.name(), ddev.name()));
                    }
                }
            }
            (Ty::Tensor { shape, .. }, Ty::Scalar(_)) => {
                self.err(span, format!("type mismatch for {}: declared tensor [{}] but value is scalar {}", what, shape_str(shape), v.ty.show()));
            }
            (Ty::Scalar(ds), Ty::Scalar(vs)) => {
                if !vs.fits(ds) {
                    self.err(span, format!("type mismatch for {}: expected {} but found {}{}", what, ds.show(), vs.show(), cast_hint(ds)));
                }
            }
            (Ty::Scalar(ds), _) if v.ty.shape().is_some() => {
                self.err(span, format!("type mismatch for {}: expected {} but found tensor {}", what, ds.show(), v.ty.show()));
            }
            (Ty::Struct { name: a, .. }, Ty::Struct { name: b, .. }) => {
                if a != b { self.err(span, format!("type mismatch for {}: declared {} but value is {}", what, a, b)); }
            }
            (Ty::Result { ok: dok, err: derr }, Ty::Result { ok: vok, err: verr }) => {
                let bad_ok = matches!((&**dok, &**vok), (Ty::Scalar(a), Ty::Scalar(b)) if !b.fits(a));
                let bad_err = matches!((&**derr, &**verr), (Ty::Scalar(a), Ty::Scalar(b)) if !b.fits(a));
                if bad_ok || bad_err { self.err(span, format!("type mismatch for {}: expected {} but found {}", what, d.show(), v.ty.show())); }
            }
            (Ty::Result { .. }, _) | (_, Ty::Result { .. }) => {
                self.err(span, format!("type mismatch for {}: expected {} but found {}", what, d.show(), v.ty.show()));
            }
            _ => {}
        }
    }

    fn check_return(&mut self, ret: &Ty, v: &Val, span: Span) {
        let what = format!("return value of '{}'", self.fn_name);
        if let (Ty::Tensor { shape, .. }, Some(vs)) = (ret, v.ty.shape()) {
            if !self.shapes_equal(shape, &vs) {
                self.err(span, format!("return shape mismatch in '{}': declared [{}] but returned [{}]", self.fn_name, shape_str(shape), shape_str(&vs)));
                let mut d2 = ret.clone();
                if let Ty::Tensor { shape: s, .. } = &mut d2 { *s = vs; }
                self.check_value_against(&d2, v, span, &what, true);
                return;
            }
        }
        self.check_value_against(ret, v, span, &what, true);
    }

    fn check_devices(&mut self, a: &Ty, b: &Ty, span: Span, op: &str) -> Option<Dev> {
        let dev = |t: &Ty| t.dev().map(|d| if matches!(t, Ty::Array { .. }) { Dev::Cpu } else { d });
        match (dev(a), dev(b)) {
            (Some(x), Some(y)) => {
                if x != Dev::Auto && y != Dev::Auto && x != y {
                    self.err(span, format!("device mismatch: cannot apply '{}' to {} tensor and {} tensor (implicit host<->device copy is forbidden; move one with .to({}))", op, x.name(), y.name(), x.name()));
                    return Some(x);
                }
                Some(if x == Dev::Auto { y } else { x })
            }
            (Some(x), None) => Some(x),
            (None, Some(y)) => Some(y),
            (None, None) => None,
        }
    }

    fn expr(&mut self, e: &Expr) -> Val {
        match &e.kind {
            ExprKind::Int(_) => Val::new(Ty::Scalar(Sc::IntLit)),
            ExprKind::Float(_) => Val::new(Ty::Scalar(Sc::FloatLit)),
            ExprKind::Str(_) => Val::new(Ty::Scalar(Sc::Str)),
            ExprKind::Bool(_) => Val::new(Ty::Scalar(Sc::Bool)),
            ExprKind::Size { n, unit } => {
                // size literals must not silently wrap around (e.g. 17179869185.GB)
                let mult: i64 = match unit.as_str() { "KB" => 1 << 10, "MB" => 1 << 20, "GB" => 1 << 30, "TB" => 1i64 << 40, _ => 1 };
                if n.checked_mul(mult).is_none() {
                    self.err(e.span, format!("size literal {}.{} overflows the 64-bit byte range", n, unit));
                }
                Val::new(Ty::Scalar(Sc::Size))
            }
            ExprKind::DeviceLit(_) => Val::new(Ty::Scalar(Sc::Other("device".into()))),
            ExprKind::Ident(n) => {
                self.mark_used(n);
                if let Some(b) = self.lookup(n) { return Val { ty: b.ty.clone(), origin: b.origin.clone() }; }
                if self.all_regions.contains(n) { return Val::new(Ty::Region(n.clone())); }
                if self.dim_values.contains_key(n) || self.dims.contains(n) { return Val::new(Ty::Scalar(Sc::Dim)); }
                if self.structs.contains_key(n) || self.fns.contains_key(n) { return Val::unknown(); }
                self.err(e.span, format!("unknown variable '{}'", n));
                Val::unknown()
            }
            ExprKind::Unary { op, expr } => {
                let v = self.expr(expr);
                self.check_result_operand(&v, expr.span, "operand of a unary operator");
                if matches!(op, UnOp::Not) {
                    if !matches!(v.ty, Ty::Scalar(Sc::Bool) | Ty::Scalar(Sc::Other(_)) | Ty::Unknown) {
                        self.err(e.span, format!("operand of '!' must be bool, found {}", v.ty.show()));
                    }
                    Val { ty: Ty::Scalar(Sc::Bool), origin: v.origin }
                } else { v }
            }
            ExprKind::Range { start, end } => { let _ = self.expr(start); let _ = self.expr(end); Val::new(Ty::Scalar(Sc::Other("range".into()))) }
            ExprKind::Try(x) => {
                let v = self.expr(x);
                match v.ty { Ty::Result { ok, .. } => Val { ty: *ok, origin: v.origin }, Ty::Unknown => Val::unknown(), other => { self.err(e.span, format!("'?' requires a result value, found {}", other.show())); Val::unknown() } }
            }
            ExprKind::Unsafe(b) => {
                self.unsafe_depth += 1;
                self.depth += 1; self.scopes.push(HashMap::new());
                let mut last = Val::new(Ty::Void);
                let n = b.stmts.len();
                for (i, s) in b.stmts.iter().enumerate() {
                    if i + 1 == n { if let Stmt::Expr(x) = s { last = self.expr(x); continue; } }
                    self.stmt(s);
                }
                self.scopes.pop(); self.depth -= 1;
                self.unsafe_depth -= 1;
                last
            }
            ExprKind::Binary { op, lhs, rhs } => {
                let l = self.expr(lhs);
                let r = self.expr(rhs);
                self.check_result_operand(&l, lhs.span, "operand of a binary operator");
                self.check_result_operand(&r, rhs.span, "operand of a binary operator");
                let origin = deepest_origin(l.origin.clone(), r.origin.clone());
                let ty = self.binary(*op, &l.ty, &r.ty, e.span);
                Val { ty, origin }
            }
            ExprKind::Array(xs) => {
                let mut elem = Sc::Other("?".into());
                let mut origin: Option<Origin> = None;
                for x in xs {
                    let v = self.expr(x);
                    self.check_result_operand(&v, x.span, "array literal element");
                    // an array literal carries the region origin of its elements (deepest wins),
                    // so region memory cannot escape by being wrapped in `[...]`
                    origin = deepest_origin(origin, v.origin);
                    if let Ty::Scalar(s) = v.ty { if matches!(elem, Sc::Other(_)) { elem = s; } }
                }
                let elem = match elem { Sc::Other(_) => Sc::FloatLit, o => o };
                Val { ty: Ty::Array { elem, len: xs.len() }, origin }
            }
            ExprKind::Cast { expr, ty } => {
                let v = self.expr(expr);
                let t = self.resolve_ty(ty);
                // `as` converts between numeric scalars (and dimension values) and between
                // numbers and bool. Tensors, arrays, strings, pointers, structs and results cannot be cast.
                let numeric = |s: &Sc| s.is_intlike() || s.is_floatlike() || matches!(s, Sc::Size);
                let castable = |s: &Sc| numeric(s) || matches!(s, Sc::Bool);
                match (&v.ty, &t) {
                    (_, Ty::Unknown) | (Ty::Unknown, _) => {}
                    (Ty::Scalar(a), Ty::Scalar(b)) if matches!(a, Sc::Other(_)) || matches!(b, Sc::Other(_)) => {}
                    (Ty::Scalar(a), Ty::Scalar(b)) if castable(a) && castable(b) => {}
                    _ => self.err(e.span, format!("invalid cast: cannot cast {} to {} ('as' only converts between numeric types and bool)", v.ty.show(), t.show())),
                }
                let ty = match (&v.ty, &t) {
                    (Ty::Tensor { shape, dev, layout, .. }, Ty::Scalar(s)) if numeric(s) => Ty::Tensor { dtype: s.show(), shape: shape.clone(), dev: *dev, layout: *layout },
                    (Ty::Tensor { .. }, _) => v.ty.clone(),
                    (_, Ty::Scalar(_)) => t,
                    _ => t,
                };
                Val { ty, origin: v.origin }
            }
            ExprKind::Index { recv, indices } => {
                let r = self.expr(recv);
                for i in indices {
                    let iv = self.expr(i);
                    if let Ty::Scalar(s) = &iv.ty { if !s.is_intlike() && !matches!(s, Sc::Other(_)) { self.err(i.span, format!("index must be an integer, found {}", s.show())); } }
                }
                // compile-time bounds check for constant indices into a 1-D tensor/array of known length
                if indices.len() == 1 {
                    let len: Option<i64> = match &r.ty {
                        Ty::Tensor { shape, .. } if shape.len() == 1 => shape[0].as_const(),
                        Ty::Array { len, .. } => Some(*len as i64),
                        _ => None,
                    };
                    let idx: Option<i64> = match &indices[0].kind {
                        ExprKind::Int(n) => Some(*n),
                        ExprKind::Unary { op: UnOp::Neg, expr } => if let ExprKind::Int(n) = &expr.kind { Some(-n) } else { None },
                        ExprKind::Ident(n) => if self.lookup(n).is_none() { self.dim_values.get(n).copied() } else { None },
                        _ => None,
                    };
                    if let (Some(len), Some(i)) = (len, idx) {
                        if i < 0 || i >= len {
                            self.err(indices[0].span, format!("index {} out of bounds for tensor of length {}", i, len));
                        }
                    }
                }
                match &r.ty {
                    Ty::Tensor { dtype, shape, dev, layout } => {
                        if indices.len() > shape.len() {
                            self.err(e.span, format!("too many indices: {} given for tensor of rank {} [{}]", indices.len(), shape.len(), shape_str(shape)));
                        }
                        if indices.len() >= shape.len() { Val::new(Ty::Scalar(scalar_of_dtype(dtype))) }
                        else { Val { ty: Ty::Tensor { dtype: dtype.clone(), shape: shape[indices.len()..].to_vec(), dev: *dev, layout: *layout }, origin: r.origin } }
                    }
                    Ty::Array { elem, .. } => Val::new(Ty::Scalar(elem.clone())),
                    _ => Val::unknown(),
                }
            }
            ExprKind::Field { recv, name, span } => {
                let r = self.expr(recv);
                match &r.ty {
                    Ty::Struct { name: sn, args } => {
                        if let Some(si) = self.structs.get(sn).cloned() {
                            if let Some((_, _, ft)) = si.fields.iter().find(|(n, _, _)| n == name) {
                                return Val { ty: subst_ty(ft, &si.generics, args), origin: r.origin };
                            }
                            self.err(*span, format!("struct '{}' has no field '{}'", sn, name));
                        }
                        Val::unknown()
                    }
                    Ty::Scalar(Sc::Str) if name == "len" => Val::new(Ty::Scalar(Sc::Int("usize".into()))),
                    Ty::Scalar(Sc::Str) if name == "ptr" => Val::new(Ty::Scalar(Sc::Ptr)),
                    Ty::Result { ok, .. } if name == "ok" => Val { ty: (**ok).clone(), origin: r.origin },
                    Ty::Result { err, .. } if name == "err" => Val { ty: (**err).clone(), origin: r.origin },
                    Ty::Result { .. } if name == "is_ok" => Val::new(Ty::Scalar(Sc::Bool)),
                    Ty::Scalar(Sc::Other(o)) if o == "id3" => Val::new(Ty::Scalar(Sc::Int("u32".into()))),
                    _ => Val::unknown(),
                }
            }
            ExprKind::StructLit { name, generics, fields } => {
                let mut origin: Option<Origin> = None;
                let si = self.structs.get(name).cloned();
                let args: Vec<Poly> = generics.iter().map(|g| match g { GenericArg::Dim(d) => self.poly(d), GenericArg::Ty(_) => Poly::constant(0) }).collect();
                if si.is_none() { self.err(e.span, format!("unknown struct '{}'", name)); }
                let saved = self.constraints.clone();
                if let Some(si) = &si {
                    for (l, r) in &si.wheres {
                        let (mut l, mut r) = (l.clone(), r.clone());
                        for (i, g) in si.generics.iter().enumerate() { if let Some(a) = args.get(i) { l = l.subst(g, a); r = r.subst(g, a); } }
                        // same rule as at function call sites: constant sides that differ are an error
                        let (nl, nr) = (self.norm(&l), self.norm(&r));
                        if let (Some(a), Some(b)) = (nl.as_const(), nr.as_const()) {
                            if a != b {
                                self.err(e.span, format!("where constraint violated in struct literal '{}': {} == {} is false ({} != {})", name, l.show(), r.show(), a, b));
                            }
                        }
                        self.constraints.push((l, r));
                    }
                }
                for (fname, fexpr) in fields {
                    let expected = si.as_ref().and_then(|si| si.fields.iter().find(|(n, _, _)| n == fname).map(|(_, _, ft)| subst_ty(ft, &si.generics, &args)));
                    let mut fv = self.expr(fexpr);
                    if let Some(t) = &expected { fv = self.adapt_literal(fv, t); }
                    if let Some(o) = &fv.origin {
                        if origin.as_ref().map(|p| o.depth > p.depth).unwrap_or(true) { origin = Some(o.clone()); }
                    }
                    if si.is_some() {
                        match expected {
                            Some(t) => self.check_value_against(&t, &fv, fexpr.span, &format!("field '{}.{}'", name, fname), false),
                            None => self.err(fexpr.span, format!("struct '{}' has no field '{}'", name, fname)),
                        }
                    }
                }
                self.constraints = saved;
                Val { ty: Ty::Struct { name: name.clone(), args }, origin }
            }
            ExprKind::Method { recv, name, generics, shape, args, span } => {
                let r = self.expr(recv);
                let mut argv = Vec::new();
                for a in args { argv.push(self.expr(&a.value)); }
                if let Ty::Region(rn) = &r.ty {
                    let rn = rn.clone();
                    let info = self.regions.iter().rev().find(|x| x.name == rn).cloned();
                    if info.is_none() {
                        self.err(*span, format!("region '{}' used outside its lexical scope (region memory is freed at the end of its block)", rn));
                    }
                    let depth = info.as_ref().map(|i| i.depth).unwrap_or(0);
                    let dev = info.as_ref().map(|i| i.dev).unwrap_or(Dev::Auto);
                    let dtype = generics.iter().find_map(|g| match g { GenericArg::Dim(DimExpr::Sym(s, _)) => Some(s.clone()), _ => None }).unwrap_or_else(|| "f32".into());
                    let sh: Vec<Poly> = shape.as_ref().map(|s| s.iter().map(|d| self.poly(d)).collect()).unwrap_or_default();
                    let ty = match name.as_str() {
                        "zeros" | "alloc" | "ones" | "empty" => Ty::Tensor { dtype, shape: sh, dev, layout: Layout::RowMajor },
                        "format" => Ty::Scalar(Sc::Str),
                        _ => { self.err(*span, format!("unknown region allocator '{}.{}'", rn, name)); Ty::Unknown }
                    };
                    return Val { ty, origin: Some(Origin { name: rn, depth }) };
                }
                self.check_result_operand(&r, recv.span, "receiver of a method call");
                match name.as_str() {
                    "to" => {
                        let dev = args.first().and_then(|a| if let ExprKind::DeviceLit(d) = &a.value.kind { Some(Dev::of(*d)) } else { None });
                        if args.len() != 1 { self.err(*span, "'.to' expects exactly one device argument, e.g. .to(@gpu)"); }
                        if dev == Some(Dev::Auto) {
                            self.err(*span, "'.to(@auto)' is not allowed: it would erase the known device of the tensor; move explicitly with .to(@cpu) or .to(@gpu)");
                        }
                        if !matches!(&r.ty, Ty::Tensor { .. } | Ty::Array { .. } | Ty::Unknown) && !matches!(&r.ty, Ty::Scalar(sc) if sc.is_intlike() || sc.is_floatlike()) {
                            self.err(*span, format!("'.to' can only be applied to a tensor, an array literal or a numeric scalar, found {}", r.ty.show()));
                            return r;
                        }
                        match (dev, &r.ty) {
                            (Some(d), Ty::Tensor { dtype, shape, layout, .. }) => Val { ty: Ty::Tensor { dtype: dtype.clone(), shape: shape.clone(), dev: if d == Dev::Auto { Dev::Auto } else { d }, layout: *layout }, origin: r.origin },
                            (Some(d), Ty::Array { elem, len }) => {
                                let dtype = match elem { Sc::IntLit => "i64".to_string(), Sc::FloatLit => "f32".to_string(), s => s.show() };
                                Val { ty: Ty::Tensor { dtype, shape: vec![Poly::constant(*len as i64)], dev: d, layout: Layout::RowMajor }, origin: r.origin }
                            }
                            (Some(_), _) => r,
                            (None, _) => { self.err(*span, "'.to' expects a device argument, e.g. .to(@gpu)"); r }
                        }
                    }
                    "transpose" => {
                        let ints: Vec<i64> = args.iter().filter_map(|a| int_lit(&a.value)).collect();
                        match &r.ty {
                            Ty::Tensor { dtype, shape, dev, layout } if ints.len() == 2 => {
                                let mut sh = shape.clone();
                                let n = sh.len() as i64;
                                let norm = |i: i64| if i < 0 { i + n } else { i };
                                let (a, b) = (norm(ints[0]), norm(ints[1]));
                                if a < 0 || b < 0 || a >= n || b >= n { self.err(*span, format!("transpose axis out of range for shape [{}]", shape_str(&sh))); }
                                else { sh.swap(a as usize, b as usize); }
                                Val { ty: Ty::Tensor { dtype: dtype.clone(), shape: sh, dev: *dev, layout: *layout }, origin: r.origin }
                            }
                            _ => { if r.ty.shape().is_some() { self.err(*span, "transpose expects two axes, e.g. .transpose(-2, -1)"); } r }
                        }
                    }
                    _ => {
                        self.err(*span, format!("unknown method '{}' on {}; known methods are .to(@cpu|.to(@gpu) and .transpose(a, b)", name, r.ty.show()));
                        r
                    }
                }
            }
            ExprKind::Call { callee, args, .. } => {
                let mut argv = Vec::new();
                for a in args { argv.push((a.name.clone(), self.expr(&a.value), a.value.span)); }
                let name = match &callee.kind { ExprKind::Ident(n) => n.clone(), _ => { let _ = self.expr(callee); String::new() } };
                // GB-62: web/SQL/JSON-builtins die een str teruggeven kopiëren hun invoer naar een
                // nieuwe heap-string; die is onafhankelijk van de region van de argumenten.
                let copies_to_heap = matches!(name.as_str(), "html_escape" | "json_escape" | "sql_escape" | "http_response" | "sql_select_where" | "css_escape" | "css_rule" | "html_tag" | "http_request_build" | "config_get" | "shell_quote");
                let origin = if copies_to_heap { None } else { argv.iter().find_map(|(_, v, _)| v.origin.clone()) };
                let arg_exprs: Vec<Arg> = args.clone();
                let ty = self.call(&name, &argv, e.span);
                self.check_mut_param_escape(&name, &arg_exprs, &argv, e.span);
                Val { ty, origin }
            }
        }
    }

    fn call(&mut self, name: &str, argv: &[(Option<String>, Val, Span)], span: Span) -> Ty {
        let a = |i: usize| argv.get(i).map(|x| x.1.ty.clone()).unwrap_or(Ty::Unknown);
        match name {
            "silu" | "softmax" | "causal_mask" | "relu" | "gelu" | "exp" | "tanh" => a(0),
            "sqrt" | "rsqrt" => a(0),
            "barrier" => {
                if self.fn_kind != FnKind::Kernel { self.err(span, "'barrier()' is only allowed inside a 'kernel fn'"); }
                else if self.divergent > 0 { self.err(span, "'barrier()' inside divergent control flow ('if'/'for'): every thread of the block must reach the barrier (uniform control flow required)"); }
                else if self.divergent_return_seen { self.err(span, "'barrier()' after a divergent early 'return': threads that returned on a divergent path ('if'/'else'/'for') never reach this barrier, so the block can deadlock; guard the work with 'if' instead of returning before the barrier"); }
                Ty::Void
            }
            "dot" => {
                let (x, y) = (a(0), a(1));
                if let (Some(sx), Some(sy)) = (x.shape(), y.shape()) {
                    if !self.shapes_equal(&sx, &sy) { self.err(span, format!("shape mismatch in dot: [{}] vs [{}]", shape_str(&sx), shape_str(&sy))); }
                }
                self.check_devices(&x, &y, span, "dot");
                Ty::Scalar(scalar_of_dtype(&dtype_of(&x)))
            }
            "print" => Ty::Void,
            "ok" | "err" => {
                let inner = a(0);
                if name == "ok" { Ty::Result { ok: Box::new(inner), err: Box::new(Ty::Unknown) } } else { Ty::Result { ok: Box::new(Ty::Unknown), err: Box::new(inner) } }
            }
            "block_id" | "thread_id" | "grid_id" => {
                if self.fn_kind != FnKind::Kernel { self.err(span, format!("'{}()' is only available inside a 'kernel fn'", name)); }
                Ty::Scalar(Sc::Other("id3".into()))
            }
            "thread_stride" => Ty::Scalar(Sc::Other("range".into())),
            "block_reduce_sum" => a(0),
            // GB-62: web (PHP), data (SQL) en JSON (JavaScript) builtins
            n if web_builtin_sig(n).is_some() => {
                let (params, ret) = web_builtin_sig(n).unwrap_or((&[], WebRet::Str));
                if argv.len() != params.len() {
                    self.err(span, format!("'{}()' verwacht {} argument(en), maar kreeg {}", n, params.len(), argv.len()));
                }
                for (i, want) in params.iter().enumerate() {
                    let got = a(i);
                    if matches!(got, Ty::Unknown) { continue; }
                    let ok = match want {
                        WebArg::Str => matches!(got, Ty::Scalar(Sc::Str)),
                        WebArg::Int => matches!(got, Ty::Scalar(Sc::IntLit) | Ty::Scalar(Sc::Dim)) || matches!(&got, Ty::Scalar(Sc::Int(x)) if is_int_ty(x)),
                    };
                    if !ok {
                        self.err(span, format!("argument {} van '{}()' moet {} zijn, maar is {}", i + 1, n, if *want == WebArg::Str { "str" } else { "een geheel getal" }, got.show()));
                    }
                }
                match ret {
                    WebRet::Str => Ty::Scalar(Sc::Str),
                    WebRet::I64 => Ty::Scalar(Sc::Int("i64".into())),
                    WebRet::Bool => Ty::Scalar(Sc::Bool),
                    WebRet::F64 => Ty::Scalar(Sc::Float("f64".into())),
                }
            }
            _ => {
                if let Some(sig) = self.fns.get(name).cloned() {
                    if sig.kind == FnKind::Extern && self.unsafe_depth == 0 {
                        self.err(span, format!("call to extern function '{}' requires an 'unsafe' block", name));
                    }
                    self.check_user_call(name, &sig, argv, span);
                    return sig.ret.clone().unwrap_or(Ty::Void);
                }
                self.err(span, format!("unknown function '{}'", name));
                Ty::Unknown
            }
        }
    }

    fn check_user_call(&mut self, name: &str, sig: &FnSig, argv: &[(Option<String>, Val, Span)], span: Span) {
        if argv.len() != sig.params.len() {
            self.err(span, format!("function '{}' expects {} argument(s) but {} were given", name, sig.params.len(), argv.len()));
        }
        let mut binds: HashMap<String, Poly> = HashMap::new();
        for (i, (_, pty)) in sig.params.iter().enumerate() {
            if let (Some(ps), Some((_, v, _))) = (pty.shape(), argv.get(i)) {
                if let Some(vs) = v.ty.shape() {
                    if ps.len() == vs.len() {
                        for (p, q) in ps.iter().zip(vs.iter()) {
                            if p.terms.len() == 1 {
                                if let Some((m, c)) = p.terms.iter().next() {
                                    if m.len() == 1 && m[0].1 == 1 && *c == 1 && sig.generics.contains(&m[0].0) {
                                        binds.entry(m[0].0.clone()).or_insert(q.clone());
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        let inst = |p: &Poly| { let mut p = p.clone(); for (g, v) in &binds { p = p.subst(g, v); } p };
        let saved = self.constraints.clone();
        for (l, r) in &sig.wheres {
            let (il, ir) = (inst(l), inst(r));
            let (nl, nr) = (self.norm(&il), self.norm(&ir));
            if let (Some(a), Some(b)) = (nl.as_const(), nr.as_const()) {
                if a != b {
                    self.err(span, format!("where constraint violated in call to '{}': {} == {} is false ({} != {})", name, l.show(), r.show(), a, b));
                }
            }
            self.constraints.push((il, ir));
        }
        for (i, (pname, pty)) in sig.params.iter().enumerate() {
            let Some((_, v, sp)) = argv.get(i) else { continue };
            let sp = *sp;
            if let (Ty::Tensor { dev: pd, .. }, Some(vd)) = (pty, v.ty.dev()) {
                if *pd != Dev::Auto && vd != Dev::Auto && *pd != vd && !matches!(v.ty, Ty::Array { .. }) {
                    self.err(sp, format!("device mismatch: argument '{}' of '{}' expects {} but is {}", pname, name, pd.name(), vd.name()));
                }
            }
            match (pty, &v.ty) {
                (Ty::Tensor { shape: ps, dtype: pd, .. }, _) if v.ty.shape().is_some() => {
                    let ps: Vec<Poly> = ps.iter().map(&inst).collect();
                    let vs = v.ty.shape().unwrap_or_default();
                    if !self.shapes_equal(&ps, &vs) {
                        self.err(sp, format!("shape mismatch: argument '{}' of '{}' expects [{}] but got [{}]", pname, name, shape_str(&ps), shape_str(&vs)));
                    }
                    let vd = dtype_of(&v.ty);
                    if pd != &vd && vd != "?" { self.err(sp, format!("dtype mismatch: argument '{}' of '{}' expects {} but got {}", pname, name, pd, vd)); }
                }
                (Ty::Scalar(ps), Ty::Scalar(vs)) => {
                    if !vs.fits(ps) { self.err(sp, format!("type mismatch: argument '{}' of '{}' expects {} but got {}{}", pname, name, ps.show(), vs.show(), cast_hint(ps))); }
                }
                (Ty::Scalar(ps), other) if other.shape().is_some() => {
                    self.err(sp, format!("type mismatch: argument '{}' of '{}' expects {} but got tensor", pname, name, ps.show()));
                }
                _ => {}
            }
        }
        self.constraints = saved;
    }


    /// region escape through `mut` parameters: if the callee may overwrite its `mut` parameter i
    /// with (part of) parameter j, and argument i is a mutable binding whose scope is shallower
    /// than the region origin of argument j, the region memory would be stored into the outer
    /// binding. Likewise if the callee stores its own region memory into `mut` parameter i.
    fn check_mut_param_escape(&mut self, name: &str, args: &[Arg], argv: &[(Option<String>, Val, Span)], span: Span) {
        let (Some(sig), Some(sum)) = (self.fns.get(name).cloned(), self.summaries.get(name).cloned()) else { return };
        let pnames: Vec<String> = sig.params.iter().map(|(n, _)| n.clone()).collect();
        let order = call_arg_order(args, &pnames);
        for (pi, ai) in order.iter().enumerate() {
            let Some(ai) = ai else { continue };
            if !sig.param_mut.get(pi).copied().unwrap_or(false) { continue; }
            let Some((root, _)) = root_ident(&args[*ai].value) else { continue };
            let Some(b) = self.lookup(&root).cloned() else { continue };
            if !b.mutable { continue; }
            let pname = &pnames[pi];
            if sum.local_region.get(pi).copied().unwrap_or(false) {
                self.err(span, format!("region memory cannot escape: '{}' may store memory from a region inside '{}' into its mut parameter '{}', which writes back into '{}'", name, name, pname, root));
            }
            for pj in sum.writes.get(pi).into_iter().flatten() {
                let Some(Some(aj)) = order.get(*pj) else { continue };
                let Some((_, vj, _)) = argv.get(*aj) else { continue };
                if let Some(o) = &vj.origin {
                    if b.scope_depth < o.depth {
                        self.err(span, format!("region memory from '{}' cannot escape: '{}' may store parameter '{}' into its mut parameter '{}', which writes back into '{}' in an outer scope (depth {}) than the region (depth {})", o.name, name, pnames[*pj], pname, root, b.scope_depth, o.depth));
                    }
                }
            }
        }
    }

    fn binary(&mut self, op: BinOp, l: &Ty, r: &Ty, span: Span) -> Ty {
        use BinOp::*;
        // && and || are scalar logical operators: both operands must be bool, result is bool.
        if op == And || op == Or {
            let boollike = |t: &Ty| matches!(t, Ty::Scalar(Sc::Bool) | Ty::Scalar(Sc::Other(_)) | Ty::Unknown);
            if !boollike(l) { self.err(span, format!("operand of '{}' must be bool, found {}", op.sym(), l.show())); }
            if !boollike(r) { self.err(span, format!("operand of '{}' must be bool, found {}", op.sym(), r.show())); }
            return Ty::Scalar(Sc::Bool);
        }
        let cmp = matches!(op, Eq | Ne | Lt | Gt | Le | Ge);
        if op == MatMul {
            let dev = self.check_devices(l, r, span, "@");
            match (l.shape(), r.shape()) {
                (Some(sl), Some(sr)) => {
                    if sl.len() < 2 || sr.is_empty() {
                        self.err(span, format!("cannot matmul [{}] with [{}]: left operand needs rank >= 2", shape_str(&sl), shape_str(&sr)));
                        return Ty::Unknown;
                    }
                    let kl = sl[sl.len() - 1].clone();
                    let (kr, nr, batch_r): (Poly, Poly, Vec<Poly>) = if sr.len() == 1 { (sr[0].clone(), Poly::constant(0), vec![]) } else { (sr[sr.len() - 2].clone(), sr[sr.len() - 1].clone(), sr[..sr.len() - 2].to_vec()) };
                    if self.dims_conflict(&kl, &kr) {
                        self.err(span, format!("cannot matmul [{}] with [{}]: inner dimension {} != {}", shape_str(&sl), shape_str(&sr), self.norm(&kl).show(), self.norm(&kr).show()));
                    }
                    let dl = dtype_of(l); let dr = dtype_of(r);
                    if dl != dr && dl != "?" && dr != "?" { self.err(span, format!("dtype mismatch: cannot matmul {} tensor with {} tensor", dl, dr)); }
                    let batch_l = sl[..sl.len() - 2].to_vec();
                    let batch = match self.broadcast(&batch_l, &batch_r) {
                        Some(b) => b,
                        None => {
                            self.err(span, format!("cannot matmul [{}] with [{}]: batch dimensions [{}] and [{}] do not match", shape_str(&sl), shape_str(&sr), shape_str(&batch_l), shape_str(&batch_r)));
                            batch_l.clone()
                        }
                    };
                    let mut shape = batch;
                    shape.push(sl[sl.len() - 2].clone());
                    if sr.len() > 1 { shape.push(nr); }
                    return Ty::Tensor { dtype: dl, shape, dev: dev.unwrap_or(Dev::Auto), layout: layout_of(l, r) };
                }
                _ => return Ty::Unknown,
            }
        }
        let _ = self.check_devices(l, r, span, op.sym());
        match (l.shape(), r.shape()) {
            (Some(sl), Some(sr)) => {
                let shape = match self.broadcast(&sl, &sr) {
                    Some(s) => s,
                    None => { self.err(span, format!("shape mismatch: cannot apply '{}' to [{}] and [{}]", op.sym(), shape_str(&sl), shape_str(&sr))); sl.clone() }
                };
                let dl = dtype_of(l); let dr = dtype_of(r);
                let wild = |d: &str| d == "?" || d == "{float}" || d == "{integer}";
                if dl != dr && !wild(&dl) && !wild(&dr) { self.err(span, format!("dtype mismatch: cannot apply '{}' to tensor<{}> and tensor<{}> (cast explicitly with 'as')", op.sym(), dl, dr)); }
                let dt = if wild(&dl) { dr } else { dl };
                if cmp { return Ty::Tensor { dtype: "bool".into(), shape, dev: dev_of(l, r), layout: Layout::RowMajor }; }
                Ty::Tensor { dtype: dt, shape, dev: dev_of(l, r), layout: layout_of(l, r) }
            }
            (Some(sl), None) | (None, Some(sl)) => {
                let (t, s) = if l.shape().is_some() { (l, r) } else { (r, l) };
                let dt = dtype_of(t);
                if let Ty::Scalar(sc) = s {
                    let ds = scalar_of_dtype(&dt);
                    if !sc.fits(&ds) && !matches!(s, Ty::Unknown) {
                        self.err(span, format!("type mismatch: cannot apply '{}' to tensor<{}> and scalar {}{}", op.sym(), dt, sc.show(), cast_hint(&ds)));
                    }
                }
                let dev = t.dev().map(|d| if matches!(t, Ty::Array { .. }) { Dev::Cpu } else { d }).unwrap_or(Dev::Auto);
                if cmp { return Ty::Scalar(Sc::Bool); }
                Ty::Tensor { dtype: dt, shape: sl, dev, layout: layout_of(l, r) }
            }
            (None, None) => {
                if let (Ty::Scalar(x), Ty::Scalar(y)) = (l, r) {
                    if matches!(x, Sc::Other(_)) || matches!(y, Sc::Other(_)) { return if cmp { Ty::Scalar(Sc::Bool) } else { Ty::Scalar(if matches!(x, Sc::Other(_)) { y.clone() } else { x.clone() }) }; }
                    if cmp {
                        let ok = x.fits(y) || y.fits(x) || Sc::combine(x, y).is_some();
                        if !ok { self.err(span, format!("type mismatch: cannot compare {} with {}", x.show(), y.show())); }
                        return Ty::Scalar(Sc::Bool);
                    }
                    match Sc::combine(x, y) {
                        Some(t) => Ty::Scalar(t),
                        None => {
                            if matches!(x, Sc::Str) && matches!(y, Sc::Str) && op == Add { return Ty::Scalar(Sc::Str); }
                            self.err(span, format!("type mismatch: cannot apply '{}' to {} and {}{}", op.sym(), x.show(), y.show(), if x.is_floatlike() || y.is_floatlike() { " (cast explicitly with 'as')" } else { "" }));
                            Ty::Scalar(x.clone())
                        }
                    }
                } else if cmp { Ty::Scalar(Sc::Bool) } else if matches!(l, Ty::Unknown) { r.clone() } else { l.clone() }
            }
        }
    }

    fn broadcast(&self, a: &[Poly], b: &[Poly]) -> Option<Vec<Poly>> {
        let n = a.len().max(b.len());
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            let x = if i < n - a.len() { None } else { Some(&a[i - (n - a.len())]) };
            let y = if i < n - b.len() { None } else { Some(&b[i - (n - b.len())]) };
            match (x, y) {
                (Some(x), Some(y)) => {
                    if self.dims_conflict(x, y) {
                        if x.is_one() { out.push(y.clone()); } else if y.is_one() { out.push(x.clone()); } else { return None; }
                    } else { out.push(x.clone()); }
                }
                (Some(x), None) => out.push(x.clone()),
                (None, Some(y)) => out.push(y.clone()),
                (None, None) => unreachable!(),
            }
        }
        Some(out)
    }
}


// ---------------- interprocedural `mut` parameter summaries ----------------
fn call_arg_order(args: &[Arg], params: &[String]) -> Vec<Option<usize>> {
    // returns, for each parameter index, the argument index that supplies it
    let mut map: Vec<Option<usize>> = vec![None; params.len()];
    let mut next = 0;
    for (ai, a) in args.iter().enumerate() {
        match &a.name {
            Some(n) => { if let Some(pi) = params.iter().position(|p| p == n) { map[pi] = Some(ai); } }
            None => { if next < params.len() { map[next] = Some(ai); } next += 1; }
        }
    }
    map
}

struct Summ<'a> {
    fns: &'a HashMap<String, FnSig>,
    summaries: &'a HashMap<String, MutSummary>,
    structs: &'a HashMap<String, StructInfo>,
    params: Vec<(String, bool)>,
    regions: Vec<String>,
    scopes: Vec<HashMap<String, SrcSet>>,
    out: MutSummary,
}

impl<'a> Summ<'a> {
    fn lookup(&self, n: &str) -> Option<SrcSet> { self.scopes.iter().rev().find_map(|s| s.get(n).cloned()) }
    fn set(&mut self, n: &str, v: SrcSet) { for sc in self.scopes.iter_mut().rev() { if sc.contains_key(n) { sc.insert(n.to_string(), v); return; } } }

    fn block(&mut self, b: &Block) {
        self.scopes.push(HashMap::new());
        for s in &b.stmts { self.stmt(s); }
        self.scopes.pop();
    }

    fn stmt(&mut self, s: &Stmt) {
        match s {
            Stmt::Let { name, init, .. } => {
                let v = self.expr(init);
                if let Some(sc) = self.scopes.last_mut() { sc.insert(name.clone(), v); }
            }
            Stmt::Assign { target, value, .. } => {
                let v = self.expr(value);
                if let Some((root, _)) = root_ident(target) {
                    if let Some(pi) = self.params.iter().position(|(n, m)| *m && *n == root) {
                        for p in &v.params { if !self.out.writes[pi].contains(p) { self.out.writes[pi].push(*p); } }
                        if v.local_region { self.out.local_region[pi] = true; }
                    }
                    // rebinding: the target now holds the sources of the value (conservative for
                    // element/field writes, which only overwrite part of it)
                    let mut cur = self.lookup(&root).unwrap_or_default();
                    cur.union(&v);
                    self.set(&root, cur);
                }
                let _ = self.expr(target);
            }
            Stmt::Region { name, size, body, .. } => {
                let _ = self.expr(size);
                self.regions.push(name.clone());
                self.scopes.push(HashMap::new());
                for s in &body.stmts { self.stmt(s); }
                self.scopes.pop();
                self.regions.pop();
            }
            Stmt::For { var, iter, body, .. } => {
                let _ = self.expr(iter);
                self.scopes.push(HashMap::new());
                if let Some(sc) = self.scopes.last_mut() { sc.insert(var.clone(), SrcSet::default()); }
                for s in &body.stmts { self.stmt(s); }
                self.scopes.pop();
            }
            Stmt::If { cond, then, els, .. } => { let _ = self.expr(cond); self.block(then); if let Some(e) = els { self.stmt(e); } }
            Stmt::Return { value, .. } => { if let Some(v) = value { let _ = self.expr(v); } }
            Stmt::Unsafe { body, .. } | Stmt::Block(body) => self.block(body),
            Stmt::Shared { .. } => {}
            Stmt::Expr(e) => { let _ = self.expr(e); }
        }
    }

    /// sources of an expression; also applies write-back effects of calls on `mut` arguments
    fn expr(&mut self, e: &Expr) -> SrcSet {
        let mut out = SrcSet::default();
        match &e.kind {
            ExprKind::Ident(n) => { if let Some(s) = self.lookup(n) { out.union(&s); } }
            ExprKind::Unary { expr, .. } | ExprKind::Cast { expr, .. } | ExprKind::Try(expr) => out.union(&self.expr(expr)),
            ExprKind::Binary { lhs, rhs, .. } => { out.union(&self.expr(lhs)); out.union(&self.expr(rhs)); }
            ExprKind::Range { start, end } => { let _ = self.expr(start); let _ = self.expr(end); }
            ExprKind::Array(xs) => { for x in xs { out.union(&self.expr(x)); } }
            ExprKind::Index { recv, indices } => { out.union(&self.expr(recv)); for i in indices { let _ = self.expr(i); } }
            ExprKind::Field { recv, .. } => out.union(&self.expr(recv)),
            ExprKind::StructLit { fields, .. } => { for (_, f) in fields { out.union(&self.expr(f)); } }
            ExprKind::Unsafe(b) => { self.block(b); }
            ExprKind::Method { recv, args, .. } => {
                let r = self.expr(recv);
                if let ExprKind::Ident(n) = &recv.kind { if self.regions.contains(n) { out.local_region = true; } }
                let _ = r;
                for a in args { out.union(&self.expr(&a.value)); }
            }
            ExprKind::Call { callee, args, .. } => {
                let vals: Vec<SrcSet> = args.iter().map(|a| self.expr(&a.value)).collect();
                for v in &vals { out.union(v); }
                if let ExprKind::Ident(fname) = &callee.kind {
                    if let (Some(sig), Some(sum)) = (self.fns.get(fname), self.summaries.get(fname)) {
                        let pnames: Vec<String> = sig.params.iter().map(|(n, _)| n.clone()).collect();
                        let order = call_arg_order(args, &pnames);
                        for (pi, ai) in order.iter().enumerate() {
                            let Some(ai) = ai else { continue };
                            if !sig.param_mut.get(pi).copied().unwrap_or(false) { continue; }
                            let Some((root, _)) = root_ident(&args[*ai].value) else { continue };
                            if !matches!(args[*ai].value.kind, ExprKind::Ident(_)) { continue; }
                            let mut incoming = SrcSet::default();
                            for pj in sum.writes.get(pi).into_iter().flatten() {
                                if let Some(Some(aj)) = order.get(*pj) { incoming.union(&vals[*aj]); }
                            }
                            if sum.local_region.get(pi).copied().unwrap_or(false) { incoming.local_region = true; }
                            if let Some(mine) = self.params.iter().position(|(n, m)| *m && *n == root) {
                                for p in &incoming.params { if !self.out.writes[mine].contains(p) { self.out.writes[mine].push(*p); } }
                                if incoming.local_region { self.out.local_region[mine] = true; }
                            }
                            if let Some(mut cur) = self.lookup(&root) { cur.union(&incoming); self.set(&root, cur); }
                        }
                    }
                }
            }
            _ => {}
        }
        out
    }
}

impl Checker {
    fn compute_summaries(&mut self) {
        let names: Vec<String> = self.fn_bodies.keys().cloned().collect();
        for n in &names {
            let k = self.fn_bodies[n].params.len();
            self.summaries.insert(n.clone(), MutSummary { writes: vec![Vec::new(); k], local_region: vec![false; k] });
        }
        for _ in 0..(names.len() + 2) {
            let mut changed = false;
            for n in &names {
                let f = self.fn_bodies[n].clone();
                let mut sm = Summ {
                    fns: &self.fns, summaries: &self.summaries, structs: &self.structs,
                    params: f.params.iter().map(|p| (p.name.clone(), p.mutable)).collect(),
                    regions: Vec::new(), scopes: vec![HashMap::new()],
                    out: MutSummary { writes: vec![Vec::new(); f.params.len()], local_region: vec![false; f.params.len()] },
                };
                let _ = sm.structs;
                for (i, p) in f.params.iter().enumerate() {
                    sm.scopes[0].insert(p.name.clone(), SrcSet { params: vec![i], local_region: false });
                }
                if let Some(b) = &f.body { for s in &b.stmts { sm.stmt(s); } }
                let mut res = sm.out;
                for w in &mut res.writes { w.sort(); }
                let old = self.summaries.get(n).cloned().unwrap_or_default();
                // merge monotonically
                let mut merged = old.clone();
                for (i, w) in res.writes.iter().enumerate() { for p in w { if !merged.writes[i].contains(p) { merged.writes[i].push(*p); } } }
                for (i, l) in res.local_region.iter().enumerate() { if *l { merged.local_region[i] = true; } }
                for w in &mut merged.writes { w.sort(); }
                if merged != old { changed = true; }
                self.summaries.insert(n.clone(), merged);
            }
            if !changed { break; }
        }
    }
}

/// keep the origin of the deeper (more deeply nested) region
fn deepest_origin(a: Option<Origin>, b: Option<Origin>) -> Option<Origin> {
    match (a, b) {
        (Some(x), Some(y)) => Some(if y.depth > x.depth { y } else { x }),
        (Some(x), None) => Some(x),
        (None, b) => b,
    }
}

/// definite-return analysis: does this statement guarantee that the function returns?
fn definitely_returns_stmt(s: &Stmt) -> bool {
    match s {
        Stmt::Return { .. } => true,
        Stmt::Block(b) | Stmt::Unsafe { body: b, .. } | Stmt::Region { body: b, .. } => definitely_returns_block(b),
        Stmt::If { then, els: Some(e), .. } => definitely_returns_block(then) && definitely_returns_stmt(e),
        _ => false,
    }
}
fn definitely_returns_block(b: &Block) -> bool { b.stmts.iter().any(definitely_returns_stmt) }

fn cast_hint(want: &Sc) -> String {
    match want { Sc::Int(n) | Sc::Float(n) => format!(" (cast explicitly with 'as {}')", n), _ => String::new() }
}
fn dev_of(l: &Ty, r: &Ty) -> Dev {
    let d = |t: &Ty| t.dev().map(|d| if matches!(t, Ty::Array { .. }) { Dev::Cpu } else { d });
    match (d(l), d(r)) { (Some(x), Some(y)) => if x == Dev::Auto { y } else { x }, (Some(x), None) => x, (None, Some(y)) => y, (None, None) => Dev::Auto }
}
fn layout_of(l: &Ty, r: &Ty) -> Layout {
    match (l, r) { (Ty::Tensor { layout, .. }, _) => *layout, (_, Ty::Tensor { layout, .. }) => *layout, _ => Layout::RowMajor }
}
pub fn scalar_of_dtype(d: &str) -> Sc {
    if is_int_ty(d) { Sc::Int(d.into()) } else if is_float_ty(d) { Sc::Float(d.into()) } else if d == "bool" { Sc::Bool } else { Sc::Other(d.into()) }
}
pub fn dtype_of(t: &Ty) -> String {
    match t {
        Ty::Tensor { dtype, .. } => dtype.clone(),
        Ty::Array { elem, .. } => match elem { Sc::IntLit => "{integer}".into(), Sc::FloatLit => "{float}".into(), s => s.show() },
        Ty::Scalar(s) => s.show(),
        _ => "?".into(),
    }
}
fn int_lit(e: &Expr) -> Option<i64> {
    match &e.kind {
        ExprKind::Int(n) => Some(*n),
        ExprKind::Unary { op: UnOp::Neg, expr } => int_lit(expr).map(|n| -n),
        _ => None,
    }
}
fn root_ident(e: &Expr) -> Option<(String, Span)> {
    match &e.kind {
        ExprKind::Ident(n) => Some((n.clone(), e.span)),
        ExprKind::Index { recv, .. } => root_ident(recv),
        ExprKind::Field { recv, .. } => root_ident(recv),
        _ => None,
    }
}
fn subst_ty(t: &Ty, generics: &[String], args: &[Poly]) -> Ty {
    let sub = |d: &Poly| -> Poly { let mut d = d.clone(); for (i, g) in generics.iter().enumerate() { if let Some(a) = args.get(i) { d = d.subst(g, a); } } d };
    match t {
        Ty::Tensor { dtype, shape, dev, layout } => Ty::Tensor { dtype: dtype.clone(), shape: shape.iter().map(sub).collect(), dev: *dev, layout: *layout },
        Ty::Struct { name, args: a } => Ty::Struct { name: name.clone(), args: a.iter().map(sub).collect() },
        o => o.clone(),
    }
}

// GB-62: signaturen van de ingebouwde web-, data- en JSON-functies.
#[derive(Clone, Copy, PartialEq)]
pub enum WebArg { Str, Int }
#[derive(Clone, Copy)]
pub enum WebRet { Str, I64, Bool, F64 }

pub fn web_builtin_sig(n: &str) -> Option<(&'static [WebArg], WebRet)> {
    use WebArg::*;
    Some(match n {
        "html_escape" | "json_escape" | "sql_escape" => (&[Str][..], WebRet::Str),
        "http_response" => (&[Int, Str, Str][..], WebRet::Str),
        "sql_create" => (&[Str][..], WebRet::I64),
        "sql_add_column" => (&[Int, Str][..], WebRet::I64),
        "sql_insert_begin" => (&[Int][..], WebRet::I64),
        "sql_insert_set" => (&[Int, Str, Str][..], WebRet::Bool),
        "sql_count_where" => (&[Int, Str, Str][..], WebRet::I64),
        "sql_select_where" => (&[Int, Str, Str][..], WebRet::Str),
        "sql_sum_where" => (&[Int, Str, Str, Str][..], WebRet::F64),
        // GB-64: CSS, HTML-markup, HTTP-client, config, regex, shell en schemavalidatie
        "css_escape" => (&[Str][..], WebRet::Str),
        "css_rule" => (&[Str, Str, Str][..], WebRet::Str),
        "html_tag" => (&[Str, Str][..], WebRet::Str),
        "http_url_safe" => (&[Str][..], WebRet::Bool),
        "http_request_build" => (&[Str, Str, Str][..], WebRet::Str),
        "config_get" => (&[Str, Str][..], WebRet::Str),
        "regex_match" => (&[Str, Str][..], WebRet::Bool),
        "shell_arg_safe" => (&[Str][..], WebRet::Bool),
        "shell_quote" => (&[Str][..], WebRet::Str),
        "schema_check_type" => (&[Str, Str][..], WebRet::Bool),
        _ => return None,
    })
}

pub const WEB_BUILTINS: [&str; 21] = ["html_escape", "json_escape", "sql_escape", "http_response", "sql_create", "sql_add_column", "sql_insert_begin", "sql_insert_set", "sql_count_where", "sql_select_where", "sql_sum_where", "css_escape", "css_rule", "html_tag", "http_url_safe", "http_request_build", "config_get", "regex_match", "shell_arg_safe", "shell_quote", "schema_check_type"];
