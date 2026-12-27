# Jinx (.jnx) Audit — Blok 3 van 3: Unified IR (`src/ir.rs`), C11 Codegen (`src/codegen_c.rs`) & Runtime (`src/runtime.c`)

Je bent een kritische systems- en compiler-engineer. Beoordeel de IR-lowering, C11-codegeneratie en C-runtime hieronder.
Focus op:
1. Geheugenveiligheid, undefined behavior, alignment, integer overflows of memory leaks in `src/runtime.c` en de gegenereerde C11-code.
2. Fouten of beperkingen in `src/ir.rs` (`FusedKernel`, `DeviceTransfer`, `RegionEnter`/`RegionExit`) die Fase 2/3 (echte Metal/CUDA-backends en echte matmul/fusie) blokkeren.
3. Concrete fixes met exacte regel/functienaam.

---
> **Bijgewerkt na de laatste afronding:** de broncode hieronder is de huidige versie. Toegevoegd: echte compacte opslag voor `f16` (IEEE binary16), `bf16` en `fp8` (OCP E4M3) met conversies via `memcpy` en round-to-nearest-even, `write_stdout_bytes` in de runtime, `if (!!(...))` tegen clang `-Wparentheses-equality`, en een clang-pragma tegen `-Wunused-function`. `src/main.rs` kiest zelf een C-compiler (`cc`/`clang`/`gcc`, op Windows ook `cl` met MSVC-vlaggen) en gebruikt `.exe` op Windows.
> **Bijgewerkt na de resterende C11-backend-fixes:** de broncode hieronder is de huidige versie. Toegevoegd: echte `jx_matmul`, `jx_transpose`, `jx_silu`, `jx_softmax`, `jx_causal_mask`, region-`format`, rank >= 1 region-allocaties met shape/rank in `jx_tensor`, meerdimensionale indexering, getypeerde `result<T, E>`-structs, `extern "C"` `str`/`*const u8` als `const char *`, generieke dimensies als runtime-waarde uit de shape, en een ontbrekende `pop_scope` bij `for`-lussen in de C-generator. Zie `SPEC.md` 5.6 en `tests/run/14_*` t/m `18_*`.

## src/ir.rs
```rust
// Jinx Unified IR (JIR): typed lowering of the checked AST.
//  - .to(@dev)            -> explicit DeviceTransfer
//  - region blocks        -> RegionEnter / RegionExit
//  - @fused fn bodies     -> FusedKernel blocks (elementwise chains fused into one kernel)
use crate::ast::*;
use crate::check::{signatures, Dev, FnSig, Poly, Ty};
use std::collections::HashMap;

#[derive(Clone, Debug)]
pub struct IrModule { pub name: String, pub dims: Vec<(String, Option<i64>)>, pub externs: Vec<String>, pub structs: Vec<String>, pub funcs: Vec<IrFunc>,
    /// struct definitions with resolved field types (for C struct emission)
    pub struct_defs: Vec<(String, Vec<(String, Ty)>)>,
    /// extern "C" declarations with resolved signatures (emitted as real C prototypes)
    pub extern_defs: Vec<IrExtern> }

#[derive(Clone, Debug)]
pub struct IrExtern { pub name: String, pub params: Vec<(String, Ty)>, pub ret: Option<Ty> }

#[derive(Clone, Debug)]
pub struct IrFunc { pub name: String, pub kind: FnKind, pub params: Vec<(String, Ty)>, pub ret: Option<Ty>, pub body: Vec<IrStmt>, pub generics: Vec<String> }

#[derive(Clone, Debug)]
pub enum IrStmt {
    Let { name: String, ty: Ty, value: IrExpr },
    Assign { target: IrExpr, op: Option<BinOp>, value: IrExpr },
    RegionEnter { name: String, size: IrExpr, dev: Dev },
    /// early = true: exit emitted before a return / ? (the region stays open on the normal path)
    RegionExit { name: String, early: bool },
    FusedKernel { name: String, body: Vec<IrStmt> },
    For { var: String, iter: IrExpr, body: Vec<IrStmt> },
    If { cond: IrExpr, then: Vec<IrStmt>, els: Vec<IrStmt> },
    Return(Option<IrExpr>),
    Unsafe(Vec<IrStmt>),
    Shared { name: String, ty: Ty },
    Expr(IrExpr),
    /// lexical nested block: keeps its own C scope (shadowing compiles cleanly)
    Block(Vec<IrStmt>),
}

#[derive(Clone, Debug)]
pub struct IrExpr { pub kind: IrExprKind, pub ty: Ty }

#[derive(Clone, Debug)]
pub enum IrExprKind {
    Int(i64), Float(f64), Str(String), Bool(bool), Size(i64, String), Device(Device),
    Var(String),
    Unary(UnOp, Box<IrExpr>),
    Binary(BinOp, Box<IrExpr>, Box<IrExpr>),
    Range(Box<IrExpr>, Box<IrExpr>),
    Call { name: String, args: Vec<IrExpr> },
    Builtin { name: String, args: Vec<(Option<String>, IrExpr)> },
    DeviceTransfer { value: Box<IrExpr>, from: Dev, to: Dev },
    Method { recv: Box<IrExpr>, name: String, args: Vec<IrExpr> },
    Field { recv: Box<IrExpr>, name: String },
    Index { recv: Box<IrExpr>, indices: Vec<IrExpr> },
    Cast { value: Box<IrExpr>, to: String },
    Try(Box<IrExpr>),
    Array(Vec<IrExpr>),
    StructLit { name: String, fields: Vec<(String, IrExpr)> },
    RegionAlloc { region: String, method: String, dtype: String, shape: Vec<String>, args: Vec<IrExpr> },
    Unsafe(Vec<IrStmt>),
}

struct Lower<'a> {
    sigs: HashMap<String, FnSig>,
    locals: Vec<HashMap<String, Ty>>,
    module: &'a Module,
    dim_values: HashMap<String, i64>,
    /// stack of regions that are currently open (lexically entered, not yet exited)
    open_regions: Vec<String>,
    /// statements that must run before the statement whose expression is being lowered
    /// (used to lower `?` into an explicit check that returns from the function)
    pre: Vec<IrStmt>,
    tmp: usize,
    /// does the current function return a `result<...>`? (decides how `?` propagates)
    fn_ret_result: bool,
}

pub fn lower(m: &Module) -> IrModule {
    let sigs = signatures(m);
    let mut dim_values = HashMap::new();
    let mut dims = Vec::new();
    let mut externs = Vec::new();
    let mut structs = Vec::new();
    let mut extern_names = Vec::new();
    for it in &m.items {
        match it {
            Item::Dim { names, .. } => for (n, v) in names { dims.push((n.clone(), *v)); if let Some(v) = v { dim_values.insert(n.clone(), *v); } },
            Item::Extern { fns, .. } => for f in fns { externs.push(f.name.clone()); extern_names.push(f.name.clone()); },
            Item::Struct(s) => structs.push(s.name.clone()),
            _ => {}
        }
    }
    let mut lw = Lower { sigs, locals: Vec::new(), module: m, dim_values, open_regions: Vec::new(), pre: Vec::new(), tmp: 0, fn_ret_result: false };
    let mut funcs = Vec::new();
    for it in &m.items {
        if let Item::Fn(f) = it { funcs.push(lw.func(f)); }
    }
    let mut struct_defs = Vec::new();
    for it in &m.items {
        if let Item::Struct(st) = it {
            let fields = st.fields.iter().map(|f| (f.name.clone(), lw.ty_of(&f.ty))).collect();
            struct_defs.push((st.name.clone(), fields));
        }
    }
    let extern_defs = extern_names.iter().map(|n| {
        let sig = lw.sigs.get(n);
        IrExtern { name: n.clone(), params: sig.map(|s| s.params.clone()).unwrap_or_default(), ret: sig.and_then(|s| s.ret.clone()) }
    }).collect();
    IrModule { name: m.name.clone().unwrap_or_else(|| "main".into()), dims, externs, structs, funcs, struct_defs, extern_defs }
}

impl<'a> Lower<'a> {
    fn lookup(&self, n: &str) -> Ty { self.locals.iter().rev().find_map(|s| s.get(n).cloned()).unwrap_or(Ty::Unknown) }
    fn bind(&mut self, n: &str, t: Ty) { self.locals.last_mut().unwrap().insert(n.to_string(), t); }

    fn func(&mut self, f: &FnDecl) -> IrFunc {
        let sig = self.sigs.get(&f.name).cloned();
        self.locals.clear();
        self.locals.push(HashMap::new());
        self.open_regions.clear();
        self.pre.clear();
        self.fn_ret_result = sig.as_ref().and_then(|s| s.ret.as_ref()).map(|t| matches!(t, Ty::Result { .. })).unwrap_or(false);
        let params: Vec<(String, Ty)> = sig.as_ref().map(|s| s.params.clone()).unwrap_or_default();
        for (n, t) in &params { self.bind(n, t.clone()); }
        // region names are visible as regions
        let mut body = Vec::new();
        if let Some(b) = &f.body { body = self.block(b); }
        let body = if f.kind == FnKind::Fused { vec![IrStmt::FusedKernel { name: f.name.clone(), body }] } else { body };
        IrFunc { name: f.name.clone(), kind: f.kind, params, ret: sig.as_ref().and_then(|s| s.ret.clone()), body, generics: sig.map(|s| s.generics.clone()).unwrap_or_default() }
    }

    // compiler temporaries use the reserved prefix __jx_t_; user identifiers are emitted as jxu_<name>,
    // so a user variable named e.g. jx_ret_1 can never collide with a compiler temporary
    fn fresh(&mut self, prefix: &str) -> String { self.tmp += 1; format!("__jx_t_{}_{}", prefix, self.tmp) }

    fn flush_pre(&mut self, out: &mut Vec<IrStmt>) { out.extend(std::mem::take(&mut self.pre)); }

    /// store a value in a temp (emitted in order into `pre`) so that a later `?` in the same
    /// expression cannot change evaluation order
    fn materialize(&mut self, v: IrExpr) -> IrExpr {
        if matches!(v.kind, IrExprKind::Var(_) | IrExprKind::Int(_) | IrExprKind::Float(_) | IrExprKind::Bool(_) | IrExprKind::Str(_)) { return v; }
        let t = self.fresh("ord");
        let ty = v.ty.clone();
        self.pre.push(IrStmt::Let { name: t.clone(), ty: ty.clone(), value: v });
        IrExpr { kind: IrExprKind::Var(t), ty }
    }

    /// lower a left-to-right sequence of sub-expressions, materialising earlier operands when a
    /// later operand contains `?` (whose check is emitted into `pre`)
    fn seq<'b>(&mut self, es: impl Iterator<Item = &'b Expr>) -> Vec<IrExpr> {
        let es: Vec<&Expr> = es.collect();
        let mut out = Vec::new();
        for (i, e) in es.iter().enumerate() {
            let v = self.expr(e);
            let later_try = es[i + 1..].iter().any(|x| contains_try(x));
            out.push(if later_try { self.materialize(v) } else { v });
        }
        out
    }

    fn block(&mut self, b: &Block) -> Vec<IrStmt> {
        self.locals.push(HashMap::new());
        let mut out = Vec::new();
        for s in &b.stmts { self.stmt(s, &mut out); }
        self.locals.pop();
        out
    }

    fn stmt(&mut self, s: &Stmt, out: &mut Vec<IrStmt>) {
        self.stmt_inner(s, out);
        debug_assert!(self.pre.is_empty(), "unflushed pre statements");
        self.flush_pre(out);
    }

    fn stmt_inner(&mut self, s: &Stmt, out: &mut Vec<IrStmt>) {
        match s {
            Stmt::Let { name, ty, init, .. } => {
                let mut value = self.expr(init);
                self.flush_pre(out);
                let declared = ty.as_ref().map(|t| self.ty_of(t));
                if let Some(d) = &declared {
                    value = self.coerce_literal(value, d);
                    // declared device differs from value device only via explicit .to; keep declared type
                    let mut dt = d.clone();
                    if let (Ty::Tensor { dev, .. }, Ty::Tensor { dev: vd, .. }) = (&mut dt, &value.ty) { if *dev == Dev::Auto { *dev = *vd; } }
                    self.bind(name, dt.clone());
                    out.push(IrStmt::Let { name: name.clone(), ty: dt, value });
                } else {
                    self.bind(name, value.ty.clone());
                    let t = value.ty.clone();
                    out.push(IrStmt::Let { name: name.clone(), ty: t, value });
                }
            }
            Stmt::Assign { target, op, value, .. } => {
                let tv = [target, value];
                let mut sv = self.seq(tv.into_iter());
                let mut v = sv.pop().unwrap();
                let t = sv.pop().unwrap();
                self.flush_pre(out);
                v = self.coerce_literal(v, &t.ty);
                out.push(IrStmt::Assign { target: t, op: *op, value: v });
            }
            Stmt::Region { name, size, device, body, .. } => {
                let size = self.expr(size);
                self.flush_pre(out);
                out.push(IrStmt::RegionEnter { name: name.clone(), size, dev: device.map(|d| match d { Device::Cpu => Dev::Cpu, Device::Gpu => Dev::Gpu, Device::Auto => Dev::Auto }).unwrap_or(Dev::Auto) });
                self.locals.push(HashMap::new());
                self.bind(name, Ty::Region(name.clone()));
                self.open_regions.push(name.clone());
                let mut inner = Vec::new();
                for s in &body.stmts { self.stmt(s, &mut inner); }
                out.push(IrStmt::Block(inner));
                self.open_regions.pop();
                self.locals.pop();
                out.push(IrStmt::RegionExit { name: name.clone(), early: false });
            }
            Stmt::For { var, iter, body, .. } => {
                let iter = self.expr(iter);
                self.flush_pre(out);
                let mut b = Vec::new();
                self.locals.push(HashMap::new());
                self.bind(var, Ty::Scalar(crate::check::Sc::Int("usize".into())));
                for s in &body.stmts { self.stmt(s, &mut b); }
                self.locals.pop();
                out.push(IrStmt::For { var: var.clone(), iter, body: b });
            }
            Stmt::If { cond, then, els, .. } => {
                let cond = self.expr(cond);
                self.flush_pre(out);
                let then = self.block(then);
                let els = match els { Some(e) => { let mut v = Vec::new(); self.stmt(e, &mut v); v } None => Vec::new() };
                out.push(IrStmt::If { cond, then, els });
            }
            Stmt::Return { value, .. } => {
                let v = value.as_ref().map(|v| self.expr(v));
                self.flush_pre(out);
                if self.open_regions.is_empty() {
                    out.push(IrStmt::Return(v));
                } else {
                    // Evaluate the return value BEFORE freeing the regions (it may read region
                    // memory, e.g. a scalar computed from a region tensor), then exit every open
                    // region from innermost to outermost, then return.
                    let v = v.map(|v| {
                        let t = self.fresh("ret");
                        let ty = v.ty.clone();
                        out.push(IrStmt::Let { name: t.clone(), ty: ty.clone(), value: v });
                        IrExpr { kind: IrExprKind::Var(t), ty }
                    });
                    for r in self.open_regions.iter().rev() { out.push(IrStmt::RegionExit { name: r.clone(), early: true }); }
                    out.push(IrStmt::Return(v));
                }
            }
            Stmt::Unsafe { body, .. } => { let b = self.block(body); out.push(IrStmt::Unsafe(b)); }
            Stmt::Shared { name, ty, .. } => { let t = self.ty_of(ty); self.bind(name, t.clone()); out.push(IrStmt::Shared { name: name.clone(), ty: t }); }
            Stmt::Block(b) => { let bb = self.block(b); out.push(IrStmt::Block(bb)); }
            Stmt::Expr(e) => { let x = self.expr(e); self.flush_pre(out); out.push(IrStmt::Expr(x)); }
        }
    }

    fn coerce_literal(&self, mut v: IrExpr, expected: &Ty) -> IrExpr {
        use crate::check::Sc;
        if let (Ty::Array { elem, len }, Ty::Tensor { dtype, .. }) = (&v.ty, expected) {
            if matches!(elem, Sc::FloatLit | Sc::IntLit) {
                v.ty = Ty::Array { elem: crate::check::scalar_of_dtype(dtype), len: *len };
            }
        }
        v
    }

    /// resolve a syntactic type approximately for IR annotations (dims kept symbolic)
    fn ty_of(&self, t: &Type) -> Ty {
        match t {
            Type::Tensor { dtype, layout, dims, device, .. } => Ty::Tensor {
                dtype: dtype.clone(),
                shape: dims.iter().map(|d| self.poly(d)).collect(),
                dev: device.map(|d| match d { Device::Cpu => Dev::Cpu, Device::Gpu => Dev::Gpu, Device::Auto => Dev::Auto }).unwrap_or(Dev::Auto),
                layout: *layout,
            },
            Type::Result { ok, err, .. } => Ty::Result { ok: Box::new(self.ty_of(ok)), err: Box::new(self.ty_of(err)) },
            Type::Ptr { .. } => Ty::Scalar(crate::check::Sc::Ptr),
            Type::Named { name, args, .. } => {
                use crate::check::{is_float_ty, is_int_ty, Sc};
                if is_int_ty(name) { Ty::Scalar(Sc::Int(name.clone())) }
                else if is_float_ty(name) { Ty::Scalar(Sc::Float(name.clone())) }
                else if name == "bool" { Ty::Scalar(Sc::Bool) }
                else if name == "str" { Ty::Scalar(Sc::Str) }
                else {
                    let a = args.iter().map(|g| match g { GenericArg::Dim(d) => self.poly(d), GenericArg::Ty(_) => Poly::constant(0) }).collect();
                    Ty::Struct { name: name.clone(), args: a }
                }
            }
        }
    }
    fn poly(&self, d: &DimExpr) -> Poly {
        match d {
            DimExpr::Lit(n, _) => Poly::constant(*n),
            DimExpr::Sym(s, _) => self.dim_values.get(s).map(|v| Poly::constant(*v)).unwrap_or_else(|| Poly::sym(s)),
            DimExpr::Bin { op, lhs, rhs, .. } => { let a = self.poly(lhs); let b = self.poly(rhs); match op { DimOp::Add => a.add(&b), DimOp::Sub => a.sub(&b), DimOp::Mul => a.mul(&b) } }
        }
    }

    fn expr(&mut self, e: &Expr) -> IrExpr {
        use crate::check::Sc;
        let mk = |kind, ty| IrExpr { kind, ty };
        match &e.kind {
            ExprKind::Int(n) => mk(IrExprKind::Int(*n), Ty::Scalar(Sc::IntLit)),
            ExprKind::Float(f) => mk(IrExprKind::Float(*f), Ty::Scalar(Sc::FloatLit)),
            ExprKind::Str(s) => mk(IrExprKind::Str(s.clone()), Ty::Scalar(Sc::Str)),
            ExprKind::Bool(b) => mk(IrExprKind::Bool(*b), Ty::Scalar(Sc::Bool)),
            ExprKind::Size { n, unit } => mk(IrExprKind::Size(*n, unit.clone()), Ty::Scalar(Sc::Size)),
            ExprKind::DeviceLit(d) => mk(IrExprKind::Device(*d), Ty::Scalar(Sc::Other("device".into()))),
            ExprKind::Ident(n) => {
                let t = self.lookup(n);
                if matches!(t, Ty::Unknown) && (self.dim_values.contains_key(n) || self.is_dim(n)) { return mk(IrExprKind::Var(n.clone()), Ty::Scalar(Sc::Dim)); }
                mk(IrExprKind::Var(n.clone()), t)
            }
            ExprKind::Unary { op, expr } => { let x = self.expr(expr); let t = x.ty.clone(); mk(IrExprKind::Unary(*op, Box::new(x)), t) }
            ExprKind::Range { start, end } => { let mut ab = self.seq([start.as_ref(), end.as_ref()].into_iter()); let b = ab.pop().unwrap(); let a = ab.pop().unwrap();  mk(IrExprKind::Range(Box::new(a), Box::new(b)), Ty::Scalar(Sc::Other("range".into()))) }
            ExprKind::Try(x) => {
                // `e?` propagates an error by returning it from the enclosing function.
                // Lower it to: let t = e; if t.is_ok == false { <exit open regions>; return t } ; t.ok
                let v = self.expr(x);
                let t = match &v.ty { Ty::Result { ok, .. } => (**ok).clone(), _ => Ty::Unknown };
                let name = self.fresh("try");
                let rty = v.ty.clone();
                self.pre.push(IrStmt::Let { name: name.clone(), ty: rty.clone(), value: v });
                let var = IrExpr { kind: IrExprKind::Var(name.clone()), ty: rty.clone() };
                let is_ok = IrExpr { kind: IrExprKind::Field { recv: Box::new(var.clone()), name: "is_ok".into() }, ty: Ty::Scalar(Sc::Bool) };
                let cond = IrExpr { kind: IrExprKind::Binary(BinOp::Eq, Box::new(is_ok), Box::new(IrExpr { kind: IrExprKind::Bool(false), ty: Ty::Scalar(Sc::Bool) })), ty: Ty::Scalar(Sc::Bool) };
                let mut then: Vec<IrStmt> = self.open_regions.iter().rev().map(|r| IrStmt::RegionExit { name: r.clone(), early: true }).collect();
                if self.fn_ret_result {
                    then.push(IrStmt::Return(Some(var)));
                } else {
                    // enclosing function does not return a result: keep the v0.1 abort behaviour
                    then.push(IrStmt::Expr(IrExpr { kind: IrExprKind::Try(Box::new(var)), ty: t.clone() }));
                }
                self.pre.push(IrStmt::If { cond, then, els: Vec::new() });
                mk(IrExprKind::Field { recv: Box::new(IrExpr { kind: IrExprKind::Var(name), ty: rty }), name: "ok".into() }, t)
            }
            ExprKind::Unsafe(b) => {
                let mut stmts = Vec::new();
                self.locals.push(HashMap::new());
                let n = b.stmts.len();
                let mut ty = Ty::Void;
                for (i, s) in b.stmts.iter().enumerate() {
                    if i + 1 == n { if let Stmt::Expr(x) = s { let v = self.expr(x); ty = v.ty.clone(); stmts.push(IrStmt::Expr(v)); continue; } }
                    self.stmt(s, &mut stmts);
                }
                self.locals.pop();
                mk(IrExprKind::Unsafe(stmts), ty)
            }
            ExprKind::Binary { op, lhs, rhs } => {
                let mut lr = self.seq([lhs.as_ref(), rhs.as_ref()].into_iter());
                let r = lr.pop().unwrap();
                let l = lr.pop().unwrap(); 
                let ty = bin_ty(*op, &l.ty, &r.ty);
                mk(IrExprKind::Binary(*op, Box::new(l), Box::new(r)), ty)
            }
            ExprKind::Array(xs) => {
                let vals: Vec<IrExpr> = self.seq(xs.iter());
                let elem = vals.first().map(|v| match &v.ty { Ty::Scalar(s) => s.clone(), _ => Sc::FloatLit }).unwrap_or(Sc::FloatLit);
                mk(IrExprKind::Array(vals.clone()), Ty::Array { elem, len: vals.len() })
            }
            ExprKind::Cast { expr, ty } => {
                let v = self.expr(expr);
                let t = self.ty_of(ty);
                let to = t.show();
                let out_ty = match (&v.ty, &t) {
                    (Ty::Tensor { shape, dev, layout, .. }, Ty::Scalar(s)) => Ty::Tensor { dtype: s.show(), shape: shape.clone(), dev: *dev, layout: *layout },
                    _ => t,
                };
                mk(IrExprKind::Cast { value: Box::new(v), to }, out_ty)
            }
            ExprKind::Index { recv, indices } => {
                let r = self.expr(recv);
                let idx: Vec<IrExpr> = self.seq(indices.iter());
                let ty = match &r.ty {
                    Ty::Tensor { dtype, shape, dev, layout } => if idx.len() >= shape.len() { Ty::Scalar(crate::check::scalar_of_dtype(dtype)) } else { Ty::Tensor { dtype: dtype.clone(), shape: shape[idx.len()..].to_vec(), dev: *dev, layout: *layout } },
                    Ty::Array { elem, .. } => Ty::Scalar(elem.clone()),
                    _ => Ty::Unknown,
                };
                mk(IrExprKind::Index { recv: Box::new(r), indices: idx }, ty)
            }
            ExprKind::Field { recv, name, .. } => {
                let r = self.expr(recv);
                let ty = match &r.ty {
                    Ty::Struct { name: sn, args } => self.field_ty(sn, args, name),
                    Ty::Scalar(Sc::Str) if name == "len" => Ty::Scalar(Sc::Int("usize".into())),
                    Ty::Scalar(Sc::Str) if name == "ptr" => Ty::Scalar(Sc::Ptr),
                    Ty::Result { ok: _, err: _ } if name == "is_ok" => Ty::Scalar(Sc::Bool),
                    Ty::Result { ok, .. } if name == "ok" => (**ok).clone(),
                    Ty::Result { err, .. } if name == "err" => (**err).clone(),
                    _ => Ty::Unknown,
                };
                mk(IrExprKind::Field { recv: Box::new(r), name: name.clone() }, ty)
            }
            ExprKind::StructLit { name, generics, fields } => {
                let args: Vec<Poly> = generics.iter().map(|g| match g { GenericArg::Dim(d) => self.poly(d), GenericArg::Ty(_) => Poly::constant(0) }).collect();
                let fv = self.seq(fields.iter().map(|(_, v)| v));
                let fs: Vec<(String, IrExpr)> = fields.iter().map(|(n, _)| n.clone()).zip(fv).collect();
                mk(IrExprKind::StructLit { name: name.clone(), fields: fs }, Ty::Struct { name: name.clone(), args })
            }
            ExprKind::Method { recv, name, generics, shape, args, .. } => {
                let mut all: Vec<&Expr> = vec![recv.as_ref()];
                all.extend(args.iter().map(|a| &a.value));
                let mut sv = self.seq(all.into_iter());
                let argv: Vec<IrExpr> = sv.split_off(1);
                let r = sv.pop().unwrap();
                if let Ty::Region(_) = &r.ty {
                    let rn = match &r.kind { IrExprKind::Var(n) => n.clone(), _ => String::new() };
                    let dtype = generics.iter().find_map(|g| match g { GenericArg::Dim(DimExpr::Sym(s, _)) => Some(s.clone()), _ => None }).unwrap_or_else(|| "f32".into());
                    let sh: Vec<Poly> = shape.as_ref().map(|s| s.iter().map(|d| self.poly(d)).collect()).unwrap_or_default();
                    let dev = self.region_dev(&rn);
                    let ty = match name.as_str() {
                        "zeros" | "alloc" | "ones" | "empty" => Ty::Tensor { dtype: dtype.clone(), shape: sh.clone(), dev, layout: Layout::RowMajor },
                        "format" => Ty::Scalar(Sc::Str),
                        _ => Ty::Unknown,
                    };
                    return mk(IrExprKind::RegionAlloc { region: rn, method: name.clone(), dtype, shape: sh.iter().map(|p| p.show()).collect(), args: argv }, ty);
                }
                match name.as_str() {
                    "to" => {
                        let to = args.first().and_then(|a| if let ExprKind::DeviceLit(d) = &a.value.kind { Some(match d { Device::Cpu => Dev::Cpu, Device::Gpu => Dev::Gpu, Device::Auto => Dev::Auto }) } else { None }).unwrap_or(Dev::Auto);
                        let from = r.ty.dev().unwrap_or(Dev::Cpu);
                        let ty = match &r.ty {
                            Ty::Tensor { dtype, shape, layout, .. } => Ty::Tensor { dtype: dtype.clone(), shape: shape.clone(), dev: to, layout: *layout },
                            Ty::Array { elem, len } => Ty::Tensor { dtype: match elem { Sc::IntLit => "i64".into(), Sc::FloatLit => "f32".into(), s => s.show() }, shape: vec![Poly::constant(*len as i64)], dev: to, layout: Layout::RowMajor },
                            other => other.clone(),
                        };
                        mk(IrExprKind::DeviceTransfer { value: Box::new(r), from, to }, ty)
                    }
                    "transpose" => {
                        let ints: Vec<i64> = args.iter().filter_map(|a| int_lit(&a.value)).collect();
                        let ty = match &r.ty {
                            Ty::Tensor { dtype, shape, dev, layout } if ints.len() == 2 => {
                                let mut sh = shape.clone();
                                let n = sh.len() as i64;
                                let nm = |i: i64| if i < 0 { i + n } else { i };
                                let (a, b) = (nm(ints[0]), nm(ints[1]));
                                if a >= 0 && b >= 0 && a < n && b < n { sh.swap(a as usize, b as usize); }
                                Ty::Tensor { dtype: dtype.clone(), shape: sh, dev: *dev, layout: *layout }
                            }
                            other => other.clone(),
                        };
                        mk(IrExprKind::Method { recv: Box::new(r), name: name.clone(), args: argv }, ty)
                    }
                    _ => { let t = r.ty.clone(); mk(IrExprKind::Method { recv: Box::new(r), name: name.clone(), args: argv }, t) }
                }
            }
            ExprKind::Call { callee, args, .. } => {
                let name = match &callee.kind { ExprKind::Ident(n) => n.clone(), _ => String::new() };
                let vals = self.seq(args.iter().map(|a| &a.value));
                let argv: Vec<(Option<String>, IrExpr)> = args.iter().map(|a| a.name.clone()).zip(vals).collect();
                let ty = self.call_ty(&name, &argv);
                let is_builtin = ["silu", "softmax", "causal_mask", "relu", "gelu", "exp", "tanh", "sqrt", "rsqrt", "barrier", "dot", "print", "ok", "err", "block_id", "thread_id", "grid_id", "thread_stride", "block_reduce_sum"].contains(&name.as_str());
                if is_builtin || argv.iter().any(|(n, _)| n.is_some()) {
                    mk(IrExprKind::Builtin { name, args: argv }, ty)
                } else {
                    mk(IrExprKind::Call { name, args: argv.into_iter().map(|(_, v)| v).collect() }, ty)
                }
            }
        }
    }

    fn is_dim(&self, n: &str) -> bool {
        self.module.items.iter().any(|it| matches!(it, Item::Dim { names, .. } if names.iter().any(|(d, _)| d == n)))
    }

    fn region_dev(&self, rn: &str) -> Dev {
        fn find(b: &Block, rn: &str) -> Option<Dev> {
            for s in &b.stmts {
                match s {
                    Stmt::Region { name, device, body, .. } => {
                        if name == rn { return Some(device.map(|d| match d { Device::Cpu => Dev::Cpu, Device::Gpu => Dev::Gpu, Device::Auto => Dev::Auto }).unwrap_or(Dev::Auto)); }
                        if let Some(d) = find(body, rn) { return Some(d); }
                    }
                    Stmt::If { then, els, .. } => { if let Some(d) = find(then, rn) { return Some(d); } if let Some(e) = els { let bb = Block { stmts: vec![(**e).clone()], span: then.span }; if let Some(d) = find(&bb, rn) { return Some(d); } } }
                    Stmt::For { body, .. } | Stmt::Unsafe { body, .. } | Stmt::Block(body) => { if let Some(d) = find(body, rn) { return Some(d); } }
                    _ => {}
                }
            }
            None
        }
        for it in &self.module.items {
            if let Item::Fn(f) = it { if let Some(b) = &f.body { if let Some(d) = find(b, rn) { return d; } } }
        }
        Dev::Auto
    }

    fn field_ty(&self, sn: &str, args: &[Poly], field: &str) -> Ty {
        for it in &self.module.items {
            if let Item::Struct(s) = it {
                if s.name == sn {
                    if let Some(f) = s.fields.iter().find(|f| f.name == field) {
                        let t = self.ty_of(&f.ty);
                        return subst(&t, &s.generics, args);
                    }
                }
            }
        }
        Ty::Unknown
    }

    fn call_ty(&self, name: &str, argv: &[(Option<String>, IrExpr)]) -> Ty {
        let a = |i: usize| argv.get(i).map(|x| x.1.ty.clone()).unwrap_or(Ty::Unknown);
        match name {
            "silu" | "softmax" | "causal_mask" | "relu" | "gelu" | "exp" | "tanh" | "sqrt" | "rsqrt" | "block_reduce_sum" => a(0),
            "dot" => Ty::Scalar(crate::check::scalar_of_dtype(&crate::check::dtype_of(&a(0)))),
            "print" | "barrier" => Ty::Void,
            "ok" => Ty::Result { ok: Box::new(a(0)), err: Box::new(Ty::Unknown) },
            "err" => Ty::Result { ok: Box::new(Ty::Unknown), err: Box::new(a(0)) },
            "block_id" | "thread_id" | "grid_id" => Ty::Scalar(crate::check::Sc::Other("id3".into())),
            "thread_stride" => Ty::Scalar(crate::check::Sc::Other("range".into())),
            _ => self.sigs.get(name).and_then(|s| s.ret.clone()).unwrap_or(Ty::Void),
        }
    }
}

fn subst(t: &Ty, generics: &[String], args: &[Poly]) -> Ty {
    let sub = |d: &Poly| -> Poly { let mut d = d.clone(); for (i, g) in generics.iter().enumerate() { if let Some(a) = args.get(i) { d = d.subst(g, a); } } d };
    match t {
        Ty::Tensor { dtype, shape, dev, layout } => Ty::Tensor { dtype: dtype.clone(), shape: shape.iter().map(sub).collect(), dev: *dev, layout: *layout },
        o => o.clone(),
    }
}

/// does expression e contain a `?` (which is lowered into preceding statements)?
fn contains_try(e: &Expr) -> bool {
    let args = |a: &[Arg]| a.iter().any(|x| contains_try(&x.value));
    match &e.kind {
        ExprKind::Try(_) => true,
        ExprKind::Unary { expr, .. } | ExprKind::Cast { expr, .. } => contains_try(expr),
        ExprKind::Binary { lhs, rhs, .. } | ExprKind::Range { start: lhs, end: rhs } => contains_try(lhs) || contains_try(rhs),
        ExprKind::Call { callee, args: a, .. } => contains_try(callee) || args(a),
        ExprKind::Method { recv, args: a, .. } => contains_try(recv) || args(a),
        ExprKind::Field { recv, .. } => contains_try(recv),
        ExprKind::Index { recv, indices } => contains_try(recv) || indices.iter().any(contains_try),
        ExprKind::Array(xs) => xs.iter().any(contains_try),
        ExprKind::StructLit { fields, .. } => fields.iter().any(|(_, v)| contains_try(v)),
        ExprKind::Unsafe(b) => block_has_try(b),
        _ => false,
    }
}
fn block_has_try(b: &Block) -> bool { b.stmts.iter().any(stmt_has_try) }
fn stmt_has_try(s: &Stmt) -> bool {
    match s {
        Stmt::Let { init, .. } => contains_try(init),
        Stmt::Assign { target, value, .. } => contains_try(target) || contains_try(value),
        Stmt::Region { size, body, .. } => contains_try(size) || block_has_try(body),
        Stmt::For { iter, body, .. } => contains_try(iter) || block_has_try(body),
        Stmt::If { cond, then, els, .. } => contains_try(cond) || block_has_try(then) || els.as_ref().map(|e| stmt_has_try(e)).unwrap_or(false),
        Stmt::Return { value, .. } => value.as_ref().map(contains_try).unwrap_or(false),
        Stmt::Unsafe { body, .. } | Stmt::Block(body) => block_has_try(body),
        Stmt::Expr(e) => contains_try(e),
        Stmt::Shared { .. } => false,
    }
}

fn int_lit(e: &Expr) -> Option<i64> {
    match &e.kind {
        ExprKind::Int(n) => Some(*n),
        ExprKind::Unary { op: UnOp::Neg, expr } => int_lit(expr).map(|n| -n),
        _ => None,
    }
}

fn bin_ty(op: BinOp, l: &Ty, r: &Ty) -> Ty {
    use crate::check::{shape_str, Sc};
    let _ = shape_str;
    let tensor_like = |t: &Ty| matches!(t, Ty::Tensor { .. } | Ty::Array { .. });
    if op == BinOp::MatMul {
        if let (Ty::Tensor { dtype, shape: sl, dev, layout }, Some(sr)) = (l, r.shape()) {
            let mut shape = sl[..sl.len() - 2].to_vec();
            shape.push(sl[sl.len() - 2].clone());
            if sr.len() > 1 { shape.push(sr[sr.len() - 1].clone()); }
            return Ty::Tensor { dtype: dtype.clone(), shape, dev: *dev, layout: *layout };
        }
        return Ty::Unknown;
    }
    if matches!(op, BinOp::Eq | BinOp::Ne | BinOp::Lt | BinOp::Gt | BinOp::Le | BinOp::Ge) {
        // elementwise tensor comparison yields a tensor<bool> of the same shape
        if tensor_like(l) && tensor_like(r) {
            let base = if matches!(l, Ty::Tensor { .. }) { l } else { r };
            return match base {
                Ty::Tensor { shape, dev, layout, .. } => Ty::Tensor { dtype: "bool".into(), shape: shape.clone(), dev: *dev, layout: *layout },
                Ty::Array { len, .. } => Ty::Tensor { dtype: "bool".into(), shape: vec![Poly::constant(*len as i64)], dev: Dev::Cpu, layout: Layout::RowMajor },
                _ => Ty::Scalar(Sc::Bool),
            };
        }
        return Ty::Scalar(Sc::Bool);
    }
    if tensor_like(l) { return l.clone(); }
    if tensor_like(r) { return r.clone(); }
    match (l, r) {
        (Ty::Scalar(Sc::IntLit), Ty::Scalar(x)) | (Ty::Scalar(x), Ty::Scalar(Sc::IntLit)) if !matches!(x, Sc::FloatLit) => Ty::Scalar(x.clone()),
        (Ty::Scalar(Sc::FloatLit), Ty::Scalar(x)) | (Ty::Scalar(x), Ty::Scalar(Sc::FloatLit)) => Ty::Scalar(x.clone()),
        _ => l.clone(),
    }
}

// ---------------- JIR pretty printer ----------------
pub fn print_ir(m: &IrModule) -> String {
    let mut o = String::new();
    o.push_str(&format!("; JIR module {}\n", m.name));
    if !m.dims.is_empty() {
        o.push_str(&format!("dims {}\n", m.dims.iter().map(|(n, v)| match v { Some(v) => format!("{} = {}", n, v), None => n.clone() }).collect::<Vec<_>>().join(", ")));
    }
    for e in &m.externs { o.push_str(&format!("extern \"C\" {}\n", e)); }
    for s in &m.structs { o.push_str(&format!("struct {}\n", s)); }
    for f in &m.funcs {
        let kind = match f.kind { FnKind::Host => "fn", FnKind::Fused => "@fused fn", FnKind::Kernel => "kernel fn", FnKind::Extern => "extern fn" };
        o.push_str(&format!("\n{} {}({}){}\n", kind, f.name, f.params.iter().map(|(n, t)| format!("{}: {}", n, t.show())).collect::<Vec<_>>().join(", "), f.ret.as_ref().map(|t| format!(" -> {}", t.show())).unwrap_or_default()));
        stmts(&f.body, 1, &mut o);
    }
    o
}

fn stmts(ss: &[IrStmt], d: usize, o: &mut String) {
    let pad = "  ".repeat(d);
    for s in ss {
        match s {
            IrStmt::Let { name, ty, value } => o.push_str(&format!("{}let {} : {} = {}\n", pad, name, ty.show(), ex(value))),
            IrStmt::Assign { target, op, value } => o.push_str(&format!("{}{} {}{} {}\n", pad, ex(target), op.map(|x| x.sym()).unwrap_or(""), "=", ex(value))),
            IrStmt::RegionEnter { name, size, dev } => o.push_str(&format!("{}RegionEnter {}({}, {})\n", pad, name, ex(size), dev.name())),
            IrStmt::RegionExit { name, .. } => o.push_str(&format!("{}RegionExit {}\n", pad, name)),
            IrStmt::FusedKernel { name, body } => { o.push_str(&format!("{}FusedKernel {} {{\n", pad, name)); stmts(body, d + 1, o); o.push_str(&format!("{}}}\n", pad)); }
            IrStmt::For { var, iter, body } => { o.push_str(&format!("{}for {} in {} {{\n", pad, var, ex(iter))); stmts(body, d + 1, o); o.push_str(&format!("{}}}\n", pad)); }
            IrStmt::If { cond, then, els } => {
                o.push_str(&format!("{}if {} {{\n", pad, ex(cond))); stmts(then, d + 1, o); o.push_str(&format!("{}}}\n", pad));
                if !els.is_empty() { o.push_str(&format!("{}else {{\n", pad)); stmts(els, d + 1, o); o.push_str(&format!("{}}}\n", pad)); }
            }
            IrStmt::Return(v) => o.push_str(&format!("{}return{}\n", pad, v.as_ref().map(|v| format!(" {}", ex(v))).unwrap_or_default())),
            IrStmt::Unsafe(b) => { o.push_str(&format!("{}unsafe {{\n", pad)); stmts(b, d + 1, o); o.push_str(&format!("{}}}\n", pad)); }
            IrStmt::Shared { name, ty } => o.push_str(&format!("{}shared {} : {}\n", pad, name, ty.show())),
            IrStmt::Block(b) => { o.push_str(&format!("{}block {{\n", pad)); stmts(b, d + 1, o); o.push_str(&format!("{}}}\n", pad)); }
            IrStmt::Expr(e) => o.push_str(&format!("{}{}\n", pad, ex(e))),
        }
    }
}

/// expression text without its trailing type annotation
fn ex_raw(e: &IrExpr) -> String {
    let s = ex(e);
    match &e.kind {
        IrExprKind::Var(_) | IrExprKind::Int(_) | IrExprKind::Float(_) => s,
        _ => { let t = e.ty.show(); if t == "void" || t == "?" { s } else { s.strip_suffix(&format!(" : {}", t)).map(|x| x.to_string()).unwrap_or(s) } }
    }
}

fn ex(e: &IrExpr) -> String {
    let t = e.ty.show();
    let s = match &e.kind {
        IrExprKind::Int(n) => n.to_string(),
        IrExprKind::Float(f) => format!("{:?}", f),
        IrExprKind::Str(s) => format!("{:?}", s),
        IrExprKind::Bool(b) => b.to_string(),
        IrExprKind::Size(n, u) => format!("{}.{}", n, u),
        IrExprKind::Device(d) => d.name().to_string(),
        IrExprKind::Var(n) => n.clone(),
        IrExprKind::Unary(_, x) => format!("-{}", ex(x)),
        IrExprKind::Binary(op, a, b) => format!("({} {} {})", ex(a), op.sym(), ex(b)),
        IrExprKind::Range(a, b) => format!("{}..{}", ex(a), ex(b)),
        IrExprKind::Call { name, args } => format!("{}({})", name, args.iter().map(ex).collect::<Vec<_>>().join(", ")),
        IrExprKind::Builtin { name, args } => format!("{}({})", name, args.iter().map(|(n, v)| match n { Some(n) => format!("{}: {}", n, ex(v)), None => ex(v) }).collect::<Vec<_>>().join(", ")),
        IrExprKind::DeviceTransfer { value, from, to } => format!("DeviceTransfer {} {} -> {}", ex(value), from.name(), to.name()),
        IrExprKind::Method { recv, name, args } => format!("{}.{}({})", ex(recv), name, args.iter().map(ex).collect::<Vec<_>>().join(", ")),
        IrExprKind::Field { recv, name } => format!("{}.{}", ex_raw(recv), name),
        IrExprKind::Index { recv, indices } => format!("{}[{}]", ex(recv), indices.iter().map(ex).collect::<Vec<_>>().join(", ")),
        IrExprKind::Cast { value, to } => format!("({} as {})", ex(value), to),
        IrExprKind::Try(x) => format!("{}?", ex(x)),
        IrExprKind::Array(xs) => format!("[{}]", xs.iter().map(ex).collect::<Vec<_>>().join(", ")),
        IrExprKind::StructLit { name, fields } => format!("{} {{ {} }}", name, fields.iter().map(|(n, v)| format!("{}: {}", n, ex(v))).collect::<Vec<_>>().join(", ")),
        IrExprKind::RegionAlloc { region, method, dtype, shape, args } => if method == "format" { format!("{}.format({})", region, args.iter().map(ex).collect::<Vec<_>>().join(", ")) } else { format!("{}.{}<{}>[{}]", region, method, dtype, shape.join(", ")) },
        IrExprKind::Unsafe(b) => { let mut o = String::new(); o.push_str("unsafe { "); for s in b { if let IrStmt::Expr(x) = s { o.push_str(&ex(x)); } } o.push_str(" }"); o }
    };
    if matches!(e.kind, IrExprKind::Var(_) | IrExprKind::Int(_) | IrExprKind::Float(_)) || t == "void" || t == "?" { s } else { format!("{} : {}", s, t) }
}
```

---
## src/codegen_c.rs
```rust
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

fn scalar_is_int(t: &Ty) -> bool {
    matches!(t, Ty::Scalar(s) if matches!(s, Sc::Int(_) | Sc::IntLit | Sc::Dim | Sc::Size))
}
fn scalar_is_unsigned(t: &Ty) -> bool {
    matches!(t, Ty::Scalar(Sc::Int(n)) if matches!(n.as_str(), "u8" | "u16" | "u32" | "u64" | "usize"))
}

fn op_code(op: BinOp) -> Option<i32> {
    Some(match op { BinOp::Add => 0, BinOp::Sub => 1, BinOp::Mul => 2, BinOp::Div => 3, BinOp::Rem => 4, BinOp::Eq => 5, BinOp::Ne => 6, BinOp::Lt => 7, BinOp::Le => 8, BinOp::Gt => 9, BinOp::Ge => 10, BinOp::MatMul => return None })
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
                                        let pc = self.lookup_name(pn).unwrap();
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
            for (n, _) in &f.params { let c = self.lookup_name(n).unwrap(); self.out.push_str(&format!("    (void){};\n", c)); }
            let body = self.stmts(&f.body, 1);
            self.out.push_str(&body);
            // fall-through exit: release every heap tensor this function allocated
            self.out.push_str("    jx_heap_sweep(NULL, 0);\n    jx_heap_pop();\n");
            self.out.push_str("}\n");
        }
        if m.funcs.iter().any(|f| f.name == "main") { self.out.push_str("\nint main(void) {\n    jx_binary_stdout();\n    jxu_main();\n    return 0;\n}\n"); }
    }

    fn bind(&mut self, n: &str, t: &Ty) -> String {
        self.uid += 1;
        let c = if n.starts_with("__jx_t_") { n.to_string() } else { format!("jxu_{}_{}", n, self.uid) };
        self.names.last_mut().unwrap().insert(n.to_string(), c.clone());
        self.live.last_mut().unwrap().push((c.clone(), t.clone()));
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

    fn signature(&self, f: &IrFunc) -> String {
        let ret = match &f.ret { Some(t) => c_type(t), None => "void".into() };
        let params = if f.params.is_empty() { "void".to_string() } else { f.params.iter().map(|(n, t)| format!("{} {}", c_type(t), self.lookup_name(n).unwrap_or_else(|| format!("jxu_{}", n)))).collect::<Vec<_>>().join(", ") };
        format!("{} jxu_{}({})", ret, f.name, params)
    }

    /// collect C expressions denoting the data pointers of all tensors reachable from base of type ty
    fn roots_of(&self, base: &str, ty: &Ty, out: &mut Vec<String>) {
        match ty {
            Ty::Tensor { .. } | Ty::Array { .. } => out.push(format!("{}.data", base)),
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
        format!("({} {} {})", x, op.sym(), y)
    }

    fn shape_expr(&mut self, s: &str) -> String {
        // prefix identifiers in a shape expression (e.g. "N", "B + 1") with jxu_
        let mut out = String::new();
        let mut cur = String::new();
        for ch in s.chars().chain(std::iter::once(' ')) {
            if ch.is_alphanumeric() || ch == '_' { cur.push(ch); continue; }
            if !cur.is_empty() {
                if cur.chars().next().unwrap().is_ascii_digit() { out.push_str(&cur); } else { out.push_str(&format!("jxu_{}", cur)); }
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
            IrExprKind::Str(s) => format!("jx_str_lit({:?})", s),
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
            IrExprKind::Unary(op, x) => { let v = self.expr(x); if matches!(op, crate::ast::UnOp::Not) { format!("(!{})", v) } else { format!("(-{})", v) } }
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
```

---
## src/runtime.c
```c
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <stdbool.h>
#include <string.h>
#include <math.h>
#include <stddef.h>

#if defined(_MSC_VER)
/* The generated C intentionally narrows double -> float (float literals, f32 results) and converts
   between int64_t and size_t; silence MSVC conversion warnings so /W3 (/WX) builds stay clean. */
#pragma warning(disable: 4244 4267 4305)
/* Generated programs print LF line endings on every platform (no CRLF translation of stdout). */
#include <fcntl.h>
#include <io.h>
static inline void jx_binary_stdout(void) { _setmode(_fileno(stdout), _O_BINARY); }
#else
static inline void jx_binary_stdout(void) { }
#endif


/* Jinx v0.1 C11 runtime. Strictly standard C11 (no GCC/Clang extensions) so it builds with
   GCC, Clang and MSVC. All functions are 'static inline': unused ones never warn. */
#if defined(__clang__)
#pragma clang diagnostic ignored "-Wunused-function" /* clang warns about unused static inline functions (GCC does not) */
#endif

typedef struct { const char *ptr; size_t len; } jx_str;

/* element types of tensors (fix 7: typed tensor storage) */
enum { JX_F32 = 0, JX_F64 = 1, JX_I32 = 2, JX_I64 = 3, JX_BOOL = 4, JX_U8 = 5, JX_I8 = 6, JX_I16 = 7, JX_U16 = 8, JX_U32 = 9, JX_U64 = 10, JX_USIZE = 11, JX_F16 = 12, JX_BF16 = 13, JX_FP8 = 14 };
/* ---- compact low-precision storage: f16 (IEEE-754 binary16), bf16 (bfloat16), fp8 (OCP E4M3) ----
   Elements are stored as uint16_t (f16, bf16: 2 bytes) or uint8_t (fp8: 1 byte). All conversions
   are pure integer arithmetic on bit patterns copied with memcpy (no type punning, no UB) and
   round to nearest, ties to even. */
static inline uint32_t jx_f32_bits(float f) { uint32_t u; memcpy(&u, &f, sizeof u); return u; }
static inline float jx_bits_f32(uint32_t u) { float f; memcpy(&f, &u, sizeof f); return f; }

/* round-to-nearest-even right shift of a 24-bit significand by 'shift' (1..31) */
static inline uint32_t jx_rshift_rne(uint32_t m, uint32_t shift) {
    uint32_t q, rem, half;
    if (shift >= 32) return 0;
    q = m >> shift;
    rem = m & ((1u << shift) - 1u);
    half = 1u << (shift - 1u);
    if (rem > half || (rem == half && (q & 1u))) q++;
    return q;
}

static inline uint16_t jx_f32_to_f16(float f) {
    uint32_t x = jx_f32_bits(f);
    uint32_t sign = (x >> 16) & 0x8000u;
    uint32_t exp = (x >> 23) & 0xffu;
    uint32_t man = x & 0x7fffffu;
    int32_t e;
    uint32_t h;
    if (exp == 255u) { /* Inf, or NaN (kept NaN, quiet) */
        if (man) return (uint16_t)(sign | 0x7e00u | (man >> 13));
        return (uint16_t)(sign | 0x7c00u);
    }
    e = (int32_t)exp - 127 + 15;
    if (e >= 31) return (uint16_t)(sign | 0x7c00u); /* overflow -> Inf */
    if (e <= 0) { /* subnormal or zero */
        if (e < -10) return (uint16_t)sign;
        h = jx_rshift_rne(man | 0x800000u, (uint32_t)(14 - e));
        return (uint16_t)(sign | h); /* may round up to the smallest normal (0x0400) */
    }
    h = ((uint32_t)e << 10) | (man >> 13);
    {
        uint32_t rem = man & 0x1fffu;
        if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) h++; /* carry into exponent is correct */
    }
    return (uint16_t)(sign | h);
}
static inline float jx_f16_to_f32(uint16_t h) {
    uint32_t sign = ((uint32_t)h & 0x8000u) << 16;
    uint32_t exp = ((uint32_t)h >> 10) & 0x1fu;
    uint32_t man = (uint32_t)h & 0x3ffu;
    uint32_t out;
    if (exp == 0u) {
        if (man == 0u) out = sign;
        else {
            int32_t e = -1;
            do { man <<= 1; e++; } while ((man & 0x400u) == 0u);
            man &= 0x3ffu;
            out = sign | ((uint32_t)(127 - 15 - e) << 23) | (man << 13);
        }
    } else if (exp == 31u) {
        out = sign | 0x7f800000u | (man << 13);
    } else {
        out = sign | ((exp + 127u - 15u) << 23) | (man << 13);
    }
    return jx_bits_f32(out);
}

static inline uint16_t jx_f32_to_bf16(float f) {
    uint32_t x = jx_f32_bits(f);
    uint32_t lsb, r;
    if (((x >> 23) & 0xffu) == 0xffu && (x & 0x7fffffu)) { /* NaN stays NaN */
        r = x >> 16;
        if ((r & 0x7fu) == 0u) r |= 0x0040u;
        return (uint16_t)r;
    }
    lsb = (x >> 16) & 1u;
    r = x + 0x7fffu + lsb; /* cannot overflow: |x| <= Inf bits */
    return (uint16_t)(r >> 16);
}
static inline float jx_bf16_to_f32(uint16_t b) { return jx_bits_f32((uint32_t)b << 16); }

/* OCP FP8 E4M3 (E4M3FN): bias 7, no infinities, 0x7f/0xff are NaN, max finite 448 (0x7e).
   Overflow saturates to +/-448; NaN stays NaN. */
static inline uint8_t jx_f32_to_fp8(float f) {
    uint32_t x = jx_f32_bits(f);
    uint32_t sign = (x >> 24) & 0x80u;
    uint32_t exp = (x >> 23) & 0xffu;
    uint32_t man = x & 0x7fffffu;
    int32_t e;
    uint32_t q;
    if (exp == 255u) {
        if (man) return (uint8_t)(sign | 0x7fu);
        return (uint8_t)(sign | 0x7eu);
    }
    e = (int32_t)exp - 127 + 7;
    if (e <= 0) { /* subnormal or zero: unit 2^-9, shift = 21 - e of the 24-bit significand */
        if (e < -3) return (uint8_t)sign;
        q = jx_rshift_rne(man | 0x800000u, (uint32_t)(21 - e));
        return (uint8_t)(sign | q); /* may round up to the smallest normal (0x08) */
    }
    q = ((uint32_t)e << 3) | (man >> 20);
    {
        uint32_t rem = man & 0xfffffu;
        if (rem > 0x80000u || (rem == 0x80000u && (q & 1u))) q++;
    }
    if (q > 0x7eu) q = 0x7eu; /* saturate to 448 (also catches e >= 16 and rounding overflow) */
    return (uint8_t)(sign | q);
}
static inline float jx_fp8_to_f32(uint8_t b) {
    uint32_t sign = ((uint32_t)b & 0x80u) << 24;
    uint32_t exp = ((uint32_t)b >> 3) & 0xfu;
    uint32_t man = (uint32_t)b & 0x7u;
    uint32_t out;
    if (exp == 0u) {
        if (man == 0u) out = sign;
        else {
            int32_t e = -1;
            do { man <<= 1; e++; } while ((man & 0x8u) == 0u);
            man &= 0x7u;
            out = sign | ((uint32_t)(127 - 7 - e) << 23) | (man << 20);
        }
    } else if (exp == 15u && man == 7u) {
        out = sign | 0x7fc00000u;
    } else {
        out = sign | ((exp + 127u - 7u) << 23) | (man << 20);
    }
    return jx_bits_f32(out);
}

/* shape: real dimensions (rank 0 = unknown/flat, treated as 1-D of length len) */
#define JX_MAX_RANK 8
typedef struct { void *data; size_t len; const char *dev; int32_t dtype; int32_t rank; int64_t shape[JX_MAX_RANK]; } jx_tensor;
/* generic result<T, E>: one C struct per (T, E) pair is emitted by the code generator, e.g.
   typedef struct { bool is_ok; jx_tensor ok; jx_str err; } jx_res_tensor_str; */
typedef struct { int32_t kind; int64_t i; uint64_t u; double f; jx_str s; } jx_fmt_arg;
typedef struct { char *base; size_t cap; size_t used; const char *dev; } jx_region;

static inline void jx_fail(const char *msg) { fprintf(stderr, "jinx runtime: %s\n", msg); abort(); }

static inline size_t jx_dtype_size(int32_t dt) {
    switch (dt) {
        case JX_F64: case JX_I64: case JX_U64: return 8;
        case JX_F32: case JX_I32: case JX_U32: return 4;
        case JX_I16: case JX_U16: case JX_F16: case JX_BF16: return 2;
        case JX_FP8: return 1;
        case JX_BOOL: case JX_U8: case JX_I8: return 1;
        case JX_USIZE: return sizeof(size_t);
        default: jx_fail("unknown tensor dtype"); return 4;
    }
}
static inline bool jx_dtype_is_float(int32_t dt) { return dt == JX_F32 || dt == JX_F64 || dt == JX_F16 || dt == JX_BF16 || dt == JX_FP8; }
static inline bool jx_dtype_is_unsigned(int32_t dt) { return dt == JX_U8 || dt == JX_U16 || dt == JX_U32 || dt == JX_U64 || dt == JX_USIZE; }

static inline void *jx_xmalloc(size_t bytes) {
    /* PTRDIFF_MAX is the largest object size; on 32-bit, 2.GB (= 2^31) exceeds it although it fits in size_t */
    if (bytes > (size_t)PTRDIFF_MAX) { fprintf(stderr, "jinx runtime: allocation of %zu bytes exceeds the maximum object size on this platform\n", bytes); abort(); }
    void *p = malloc(bytes ? bytes : 1);
    if (!p) { fprintf(stderr, "jinx runtime: out of memory (%zu bytes)\n", bytes); abort(); }
    return p;
}

/* ---- fix 4: heap-tensor tracking ------------------------------------------------------
   Every heap tensor buffer is registered in a global list. Each Jinx function pushes a mark
   on entry. A sweep frees every tracked buffer allocated at or after the current function's
   mark that is not reachable from a live root (live local/parameter tensors, tensors inside
   live structs, and the return value). Buffers allocated by the caller (before the mark) are
   never freed by the callee. Sweeps run after every statement and at every scope end, so
   temporaries inside loops are released every iteration (RSS stays flat). */
static void **jx_heap_list = NULL;
static size_t jx_heap_len = 0, jx_heap_cap = 0;
static size_t jx_heap_marks[4096];
static size_t jx_heap_depth = 0;

static inline void jx_heap_track(void *p) {
    if (jx_heap_len == jx_heap_cap) {
        size_t nc = jx_heap_cap ? jx_heap_cap * 2 : 64;
        void **nl = (void **)realloc(jx_heap_list, nc * sizeof(void *));
        if (!nl) jx_fail("out of memory (heap tracker)");
        jx_heap_list = nl; jx_heap_cap = nc;
    }
    jx_heap_list[jx_heap_len++] = p;
}
static inline void jx_heap_push(void) {
    if (jx_heap_depth >= 4096) jx_fail("call depth too deep");
    jx_heap_marks[jx_heap_depth++] = jx_heap_len;
}
static inline void jx_heap_pop(void) { if (jx_heap_depth) jx_heap_depth--; }
static inline void jx_heap_sweep(void *const *roots, size_t nroots) {
    size_t mark = jx_heap_depth ? jx_heap_marks[jx_heap_depth - 1] : 0;
    size_t w = mark;
    for (size_t i = mark; i < jx_heap_len; i++) {
        bool live = false;
        for (size_t j = 0; j < nroots; j++) { if (roots[j] == jx_heap_list[i]) { live = true; break; } }
        if (live) jx_heap_list[w++] = jx_heap_list[i];
        else free(jx_heap_list[i]);
    }
    jx_heap_len = w;
}
static inline void *jx_heap_alloc(size_t bytes) { void *p = jx_xmalloc(bytes); jx_heap_track(p); return p; }

/* bytes for n elements, aborting on overflow (fix 15: no size_t truncation/overflow) */
static inline size_t jx_bytes(int64_t n, int32_t dt) {
    size_t es = jx_dtype_size(dt);
    if (n < 0) jx_fail("negative tensor length");
    if ((uint64_t)n > (uint64_t)SIZE_MAX / es) jx_fail("tensor size overflow");
    return (size_t)n * es;
}

static inline int32_t jx_rank(jx_tensor t) { return t.rank > 0 ? t.rank : 1; }
static inline int64_t jx_dim(jx_tensor t, int32_t i) { return t.rank > 0 ? t.shape[i] : (int64_t)t.len; }

/* ---- element access (as double / int64 / uint64) ---- */
static inline double jx_get_f(const jx_tensor *t, size_t i) {
    switch (t->dtype) {
        case JX_F16: return (double)jx_f16_to_f32(((const uint16_t *)t->data)[i]);
        case JX_BF16: return (double)jx_bf16_to_f32(((const uint16_t *)t->data)[i]);
        case JX_FP8: return (double)jx_fp8_to_f32(((const uint8_t *)t->data)[i]);
        case JX_F32: return (double)((const float *)t->data)[i];
        case JX_F64: return ((const double *)t->data)[i];
        case JX_I32: return (double)((const int32_t *)t->data)[i];
        case JX_I64: return (double)((const int64_t *)t->data)[i];
        case JX_BOOL: case JX_U8: return (double)((const uint8_t *)t->data)[i];
        case JX_I8: return (double)((const int8_t *)t->data)[i];
        case JX_I16: return (double)((const int16_t *)t->data)[i];
        case JX_U16: return (double)((const uint16_t *)t->data)[i];
        case JX_U32: return (double)((const uint32_t *)t->data)[i];
        case JX_U64: return (double)((const uint64_t *)t->data)[i];
        case JX_USIZE: return (double)((const size_t *)t->data)[i];
        default: jx_fail("unknown tensor dtype"); return 0.0;
    }
}
static inline int64_t jx_get_i(const jx_tensor *t, size_t i) {
    switch (t->dtype) {
        case JX_F16: case JX_BF16: case JX_FP8: return (int64_t)jx_get_f(t, i);
        case JX_F32: return (int64_t)((const float *)t->data)[i];
        case JX_F64: return (int64_t)((const double *)t->data)[i];
        case JX_I32: return (int64_t)((const int32_t *)t->data)[i];
        case JX_I64: return ((const int64_t *)t->data)[i];
        case JX_BOOL: case JX_U8: return (int64_t)((const uint8_t *)t->data)[i];
        case JX_I8: return (int64_t)((const int8_t *)t->data)[i];
        case JX_I16: return (int64_t)((const int16_t *)t->data)[i];
        case JX_U16: return (int64_t)((const uint16_t *)t->data)[i];
        case JX_U32: return (int64_t)((const uint32_t *)t->data)[i];
        case JX_U64: return (int64_t)((const uint64_t *)t->data)[i];
        case JX_USIZE: return (int64_t)((const size_t *)t->data)[i];
        default: jx_fail("unknown tensor dtype"); return 0;
    }
}
static inline uint64_t jx_get_u(const jx_tensor *t, size_t i) {
    if (jx_dtype_is_unsigned(t->dtype)) {
        switch (t->dtype) {
            case JX_U8: return (uint64_t)((const uint8_t *)t->data)[i];
            case JX_U16: return (uint64_t)((const uint16_t *)t->data)[i];
            case JX_U32: return (uint64_t)((const uint32_t *)t->data)[i];
            case JX_U64: return ((const uint64_t *)t->data)[i];
            default: return (uint64_t)((const size_t *)t->data)[i];
        }
    }
    return (uint64_t)jx_get_i(t, i);
}
static inline void jx_put_f(jx_tensor *t, size_t i, double v) {
    switch (t->dtype) {
        case JX_F16: ((uint16_t *)t->data)[i] = jx_f32_to_f16((float)v); break;
        case JX_BF16: ((uint16_t *)t->data)[i] = jx_f32_to_bf16((float)v); break;
        case JX_FP8: ((uint8_t *)t->data)[i] = jx_f32_to_fp8((float)v); break;
        case JX_F32: ((float *)t->data)[i] = (float)v; break;
        case JX_F64: ((double *)t->data)[i] = v; break;
        default: jx_fail("internal: float store into integer tensor");
    }
}
static inline void jx_put_i(jx_tensor *t, size_t i, int64_t v) {
    switch (t->dtype) {
        case JX_I32: ((int32_t *)t->data)[i] = (int32_t)v; break;
        case JX_I64: ((int64_t *)t->data)[i] = v; break;
        case JX_BOOL: ((uint8_t *)t->data)[i] = v ? 1 : 0; break;
        case JX_U8: ((uint8_t *)t->data)[i] = (uint8_t)v; break;
        case JX_I8: ((int8_t *)t->data)[i] = (int8_t)v; break;
        case JX_I16: ((int16_t *)t->data)[i] = (int16_t)v; break;
        case JX_U16: ((uint16_t *)t->data)[i] = (uint16_t)v; break;
        case JX_U32: ((uint32_t *)t->data)[i] = (uint32_t)v; break;
        case JX_U64: ((uint64_t *)t->data)[i] = (uint64_t)v; break;
        case JX_USIZE: ((size_t *)t->data)[i] = (size_t)v; break;
        case JX_F32: ((float *)t->data)[i] = (float)v; break;
        case JX_F64: ((double *)t->data)[i] = (double)v; break;
        case JX_F16: case JX_BF16: case JX_FP8: jx_put_f(t, i, (double)v); break;
        default: jx_fail("unknown tensor dtype");
    }
}
static inline void jx_put_u(jx_tensor *t, size_t i, uint64_t v) {
    if (t->dtype == JX_U64) { ((uint64_t *)t->data)[i] = v; return; }
    if (t->dtype == JX_USIZE) { ((size_t *)t->data)[i] = (size_t)v; return; }
    jx_put_i(t, i, (int64_t)v);
}

/* ---- fix 1: bounds-checked tensor indexing ---- */
static inline void jx_check_index(jx_tensor t, int64_t i) {
    if (i < 0 || (uint64_t)i >= (uint64_t)t.len) {
        fprintf(stderr, "jinx runtime: tensor index %lld out of bounds for length %zu\n", (long long)i, t.len);
        abort();
    }
}
static inline double jx_tensor_get_f64(jx_tensor t, int64_t i) { jx_check_index(t, i); return jx_get_f(&t, (size_t)i); }
static inline float jx_tensor_get_f32(jx_tensor t, int64_t i) { return (float)jx_tensor_get_f64(t, i); }
static inline int64_t jx_tensor_get_i64(jx_tensor t, int64_t i) { jx_check_index(t, i); return jx_get_i(&t, (size_t)i); }
static inline bool jx_tensor_get_bool(jx_tensor t, int64_t i) { return jx_tensor_get_i64(t, i) != 0; }
static inline void jx_tensor_set_f64(jx_tensor t, int64_t i, double v) {
    jx_check_index(t, i);
    if (jx_dtype_is_float(t.dtype)) jx_put_f(&t, (size_t)i, v); else jx_put_i(&t, (size_t)i, (int64_t)v);
}
static inline void jx_tensor_set_i64(jx_tensor t, int64_t i, int64_t v) {
    jx_check_index(t, i);
    if (jx_dtype_is_float(t.dtype)) jx_put_f(&t, (size_t)i, (double)v); else jx_put_i(&t, (size_t)i, v);
}

/* multi-dimensional indexing (row-major): bounds-checked flat offset */
static inline size_t jx_flat_index(jx_tensor t, const int64_t *idx, int32_t n) {
    int32_t r = jx_rank(t);
    if (n != r) { fprintf(stderr, "jinx runtime: %d indices given for tensor of rank %d\n", n, r); abort(); }
    size_t off = 0;
    for (int32_t i = 0; i < n; i++) {
        int64_t d = jx_dim(t, i);
        if (idx[i] < 0 || idx[i] >= d) {
            fprintf(stderr, "jinx runtime: tensor index %lld out of bounds for dimension %d of size %lld\n", (long long)idx[i], i, (long long)d);
            abort();
        }
        off = off * (size_t)d + (size_t)idx[i];
    }
    if (off >= t.len && t.len > 0) jx_fail("tensor index out of bounds");
    return off;
}
static inline double jx_tensor_getn_f64(jx_tensor t, const int64_t *idx, int32_t n) { return jx_get_f(&t, jx_flat_index(t, idx, n)); }
static inline float jx_tensor_getn_f32(jx_tensor t, const int64_t *idx, int32_t n) { return (float)jx_tensor_getn_f64(t, idx, n); }
static inline int64_t jx_tensor_getn_i64(jx_tensor t, const int64_t *idx, int32_t n) { return jx_get_i(&t, jx_flat_index(t, idx, n)); }
static inline bool jx_tensor_getn_bool(jx_tensor t, const int64_t *idx, int32_t n) { return jx_tensor_getn_i64(t, idx, n) != 0; }
static inline void jx_tensor_setn_f64(jx_tensor t, const int64_t *idx, int32_t n, double v) {
    size_t i = jx_flat_index(t, idx, n);
    if (jx_dtype_is_float(t.dtype)) jx_put_f(&t, i, v); else jx_put_i(&t, i, (int64_t)v);
}
static inline void jx_tensor_setn_i64(jx_tensor t, const int64_t *idx, int32_t n, int64_t v) {
    size_t i = jx_flat_index(t, idx, n);
    if (jx_dtype_is_float(t.dtype)) jx_put_f(&t, i, (double)v); else jx_put_i(&t, i, v);
}

/* ---- fix 13: checked integer division / modulo ---- */
static inline int64_t jx_idiv_i64(int64_t a, int64_t b) {
    if (b == 0) jx_fail("integer division by zero");
    if (a == INT64_MIN && b == -1) jx_fail("integer division overflow (INT64_MIN / -1)");
    return a / b;
}
static inline int64_t jx_imod_i64(int64_t a, int64_t b) {
    if (b == 0) jx_fail("integer modulo by zero");
    if (a == INT64_MIN && b == -1) return 0;
    return a % b;
}
static inline uint64_t jx_udiv_u64(uint64_t a, uint64_t b) {
    if (b == 0) jx_fail("integer division by zero");
    return a / b;
}
static inline uint64_t jx_umod_u64(uint64_t a, uint64_t b) {
    if (b == 0) jx_fail("integer modulo by zero");
    return a % b;
}

static inline jx_str jx_str_lit(const char *s) { jx_str r = { s, strlen(s) }; return r; }
static inline void jx_print_str(jx_str s) { fwrite(s.ptr, 1, s.len, stdout); }
static inline void jx_print_i64(int64_t v) { printf("%lld", (long long)v); }
static inline void jx_print_u64(uint64_t v) { printf("%llu", (unsigned long long)v); }
static inline void jx_print_bool(bool v) { fputs(v ? "true" : "false", stdout); }
static inline void jx_print_f64(double v) {
    char buf[64];
    snprintf(buf, sizeof buf, "%.6g", v);
    fputs(buf, stdout);
    if (!strpbrk(buf, ".eEn")) fputs(".0", stdout);
}
static inline void jx_print_f64_prec(double v) {
    char buf[64];
    snprintf(buf, sizeof buf, "%.15g", v);
    fputs(buf, stdout);
    if (!strpbrk(buf, ".eEn")) fputs(".0", stdout);
}
/* fix 7: print according to the tensor's dtype */
static inline void jx_print_tensor(jx_tensor t) {
    fputc('[', stdout);
    for (size_t i = 0; i < t.len; i++) {
        if (i) fputs(", ", stdout);
        switch (t.dtype) {
            case JX_F32: jx_print_f64((double)((const float *)t.data)[i]); break;
            case JX_F16: case JX_BF16: case JX_FP8: jx_print_f64(jx_get_f(&t, i)); break;
            case JX_F64: jx_print_f64_prec(((const double *)t.data)[i]); break;
            case JX_BOOL: fputs(((const uint8_t *)t.data)[i] ? "true" : "false", stdout); break;
            default:
                if (jx_dtype_is_unsigned(t.dtype)) jx_print_u64(jx_get_u(&t, i));
                else jx_print_i64(jx_get_i(&t, i));
        }
    }
    fputc(']', stdout);
}

static inline jx_tensor jx_tensor_new(size_t n, int32_t dt, const char *dev) {
    jx_tensor t = { jx_heap_alloc(jx_bytes((int64_t)n, dt)), n, dev, dt, 1, { (int64_t)n } };
    return t;
}

/* array literal: src points to 'n' elements of type 'src_dt' */
static inline jx_tensor jx_tensor_from(const void *src, size_t n, int32_t src_dt, int32_t dt) {
    jx_tensor s = { (void *)src, n, "@cpu", src_dt, 1, { (int64_t)n } };
    jx_tensor t = jx_tensor_new(n, dt, "@cpu");
    for (size_t i = 0; i < n; i++) {
        if (jx_dtype_is_float(dt)) jx_put_f(&t, i, jx_get_f(&s, i));
        else if (jx_dtype_is_unsigned(src_dt)) jx_put_u(&t, i, jx_get_u(&s, i));
        else jx_put_i(&t, i, jx_get_i(&s, i));
    }
    return t;
}
/* v0.1 C backend: @gpu tensors are emulated in host memory; transfers only retag. */
static inline jx_tensor jx_transfer(jx_tensor t, const char *from, const char *to) { (void)from; t.dev = to; return t; }

/* op codes: 0 +  1 -  2 *  3 /  4 %  5 ==  6 !=  7 <  8 <=  9 >  10 >= */
static inline bool jx_cmp_f(double x, double y, int op) {
    switch (op) { case 5: return x == y; case 6: return x != y; case 7: return x < y; case 8: return x <= y; case 9: return x > y; default: return x >= y; }
}
static inline bool jx_cmp_i(int64_t x, int64_t y, int op) {
    switch (op) { case 5: return x == y; case 6: return x != y; case 7: return x < y; case 8: return x <= y; case 9: return x > y; default: return x >= y; }
}
static inline bool jx_cmp_u(uint64_t x, uint64_t y, int op) {
    switch (op) { case 5: return x == y; case 6: return x != y; case 7: return x < y; case 8: return x <= y; case 9: return x > y; default: return x >= y; }
}

/* compute one element: operands already converted; writes into r[i] */
static inline void jx_elem_op(jx_tensor *r, size_t i, int32_t dt, double xf, double yf, int64_t xi, int64_t yi, uint64_t xu, uint64_t yu, int op) {
    if (op >= 5 && op <= 10) {
        bool b;
        if (jx_dtype_is_float(dt)) b = jx_cmp_f(xf, yf, op);
        else if (jx_dtype_is_unsigned(dt)) b = jx_cmp_u(xu, yu, op);
        else b = jx_cmp_i(xi, yi, op);
        ((uint8_t *)r->data)[i] = b ? 1 : 0;
        return;
    }
    if (jx_dtype_is_float(dt)) {
        double v = op == 0 ? xf + yf : op == 1 ? xf - yf : op == 2 ? xf * yf : op == 3 ? xf / yf : fmod(xf, yf);
        jx_put_f(r, i, v);
        return;
    }
    if (jx_dtype_is_unsigned(dt)) {
        uint64_t v = op == 0 ? xu + yu : op == 1 ? xu - yu : op == 2 ? xu * yu : op == 3 ? jx_udiv_u64(xu, yu) : jx_umod_u64(xu, yu);
        jx_put_u(r, i, v);
        return;
    }
    int64_t v = op == 0 ? xi + yi : op == 1 ? xi - yi : op == 2 ? xi * yi : op == 3 ? jx_idiv_i64(xi, yi) : jx_imod_i64(xi, yi);
    jx_put_i(r, i, v);
}

static inline int32_t jx_result_dtype(int32_t dt, int op) { return (op >= 5 && op <= 10) ? JX_BOOL : dt; }

static inline jx_tensor jx_ewise(jx_tensor a, jx_tensor b, int op) {
    if (a.len != b.len) { fprintf(stderr, "jinx runtime: tensor length mismatch (%zu vs %zu)\n", a.len, b.len); abort(); }
    if (op < 0 || op > 10) jx_fail("unsupported tensor operator");
    jx_tensor r = jx_tensor_new(a.len, jx_result_dtype(a.dtype, op), a.dev);
    r.rank = a.rank > 0 ? a.rank : b.rank;
    for (int32_t d = 0; d < JX_MAX_RANK; d++) r.shape[d] = a.rank > 0 ? a.shape[d] : b.shape[d];
    for (size_t i = 0; i < a.len; i++)
        jx_elem_op(&r, i, a.dtype, jx_get_f(&a, i), jx_get_f(&b, i), jx_get_i(&a, i), jx_get_i(&b, i), jx_get_u(&a, i), jx_get_u(&b, i), op);
    return r;
}
static inline jx_tensor jx_scalar_r(jx_tensor a, double sf, int64_t si, int op) {
    if (op < 0 || op > 10) jx_fail("unsupported tensor operator");
    jx_tensor r = jx_tensor_new(a.len, jx_result_dtype(a.dtype, op), a.dev);
    r.rank = a.rank;
    for (int32_t d = 0; d < JX_MAX_RANK; d++) r.shape[d] = a.shape[d];
    for (size_t i = 0; i < a.len; i++)
        jx_elem_op(&r, i, a.dtype, jx_get_f(&a, i), sf, jx_get_i(&a, i), si, jx_get_u(&a, i), (uint64_t)si, op);
    return r;
}
static inline jx_tensor jx_scalar_l(double sf, int64_t si, jx_tensor a, int op) {
    if (op < 0 || op > 10) jx_fail("unsupported tensor operator");
    jx_tensor r = jx_tensor_new(a.len, jx_result_dtype(a.dtype, op), a.dev);
    r.rank = a.rank;
    for (int32_t d = 0; d < JX_MAX_RANK; d++) r.shape[d] = a.shape[d];
    for (size_t i = 0; i < a.len; i++)
        jx_elem_op(&r, i, a.dtype, sf, jx_get_f(&a, i), si, jx_get_i(&a, i), (uint64_t)si, jx_get_u(&a, i), op);
    return r;
}
static inline double jx_dot_f(jx_tensor a, jx_tensor b) {
    if (a.len != b.len) { fprintf(stderr, "jinx runtime: dot length mismatch (%zu vs %zu)\n", a.len, b.len); abort(); }
    double s = 0.0;
    for (size_t i = 0; i < a.len; i++) s += jx_get_f(&a, i) * jx_get_f(&b, i);
    return a.dtype == JX_F32 ? (double)(float)s : s;
}
static inline int64_t jx_dot_i(jx_tensor a, jx_tensor b) {
    if (a.len != b.len) { fprintf(stderr, "jinx runtime: dot length mismatch (%zu vs %zu)\n", a.len, b.len); abort(); }
    int64_t s = 0;
    for (size_t i = 0; i < a.len; i++) s += jx_get_i(&a, i) * jx_get_i(&b, i);
    return s;
}
/* fix 15: reject negative capacities and capacities that do not fit in size_t (32-bit) */
static inline jx_region jx_region_enter(const char *name, int64_t cap, const char *dev) {
    (void)name;
    if (cap < 0) jx_fail("negative region capacity");
    if ((uint64_t)cap > (uint64_t)SIZE_MAX) jx_fail("region capacity does not fit in size_t on this platform");
    jx_region r = { (char *)jx_xmalloc((size_t)cap), (size_t)cap, 0, dev };
    return r;
}
static inline void jx_region_exit(jx_region *r) { free(r->base); r->base = NULL; r->cap = 0; r->used = 0; }

/* fix 6: mode 0 = zeros, 1 = ones, 2 = empty/alloc (uninitialized).
   Rank >= 1: shape has 'rank' dimensions; the element count is their product, checked for
   overflow. The real shape and rank are stored in the tensor. */
static inline size_t jx_shape_count(const int64_t *shape, int32_t rank) {
    if (rank < 0 || rank > JX_MAX_RANK) jx_fail("tensor rank out of range (max 8)");
    size_t n = 1;
    for (int32_t i = 0; i < rank; i++) {
        if (shape[i] < 0) jx_fail("negative tensor dimension");
        if (shape[i] != 0 && n > SIZE_MAX / (size_t)shape[i]) jx_fail("tensor size overflow");
        n *= (size_t)shape[i];
    }
    return n;
}
static inline void jx_set_shape(jx_tensor *t, const int64_t *shape, int32_t rank) {
    t->rank = rank;
    for (int32_t i = 0; i < JX_MAX_RANK; i++) t->shape[i] = i < rank ? shape[i] : 0;
}

static inline jx_tensor jx_region_alloc_nd(jx_region *r, const int64_t *shape, int32_t rank, int32_t dt, int mode) {
    size_t count = jx_shape_count(shape, rank);
    if (count > (size_t)INT64_MAX) jx_fail("tensor size overflow");
    size_t bytes = jx_bytes((int64_t)count, dt);
    size_t align = 16;
    size_t start = (r->used + (align - 1)) & ~(align - 1);
    if (start < r->used || start > r->cap || bytes > r->cap - start) {
        fprintf(stderr, "jinx runtime: region out of capacity (need %zu bytes, left %zu)\n", bytes, r->cap > start ? r->cap - start : 0);
        abort();
    }
    if (r->base == NULL) jx_fail("allocation in a region that is not open");
    void *p = (void *)(r->base + start);
    r->used = start + bytes;
    if (mode == 0) memset(p, 0, bytes);
    jx_tensor t;
    memset(&t, 0, sizeof t);
    t.data = p; t.len = count; t.dev = r->dev; t.dtype = dt;
    jx_set_shape(&t, shape, rank);
    if (mode == 1) { for (size_t i = 0; i < count; i++) { if (jx_dtype_is_float(dt)) jx_put_f(&t, i, 1.0); else jx_put_i(&t, i, 1); } }
    return t;
}
static inline jx_tensor jx_region_alloc(jx_region *r, int64_t n, int32_t dt, int mode) {
    int64_t shape[1];
    shape[0] = n;
    return jx_region_alloc_nd(r, shape, 1, dt, mode);
}

/* region-backed string formatting: "{}" placeholders filled left to right.
   The result is stored (NUL-terminated) inside the region, so it is freed with the region. */
static inline size_t jx_fmt_arg_len(jx_fmt_arg a) {
    char buf[64];
    switch (a.kind) {
        case 0: return (size_t)snprintf(buf, sizeof buf, "%lld", (long long)a.i);
        case 1: return (size_t)snprintf(buf, sizeof buf, "%llu", (unsigned long long)a.u);
        case 2: {
            size_t n = (size_t)snprintf(buf, sizeof buf, "%.6g", a.f);
            if (!strpbrk(buf, ".eEn")) n += 2;
            return n;
        }
        case 3: return a.s.len;
        case 4: return a.i ? 4 : 5;
        default: return 0;
    }
}
static inline jx_str jx_region_format(jx_region *r, jx_str fmt, const jx_fmt_arg *args, size_t nargs) {
    size_t total = 0, used_args = 0;
    for (size_t i = 0; i < fmt.len; i++) {
        if (i + 1 < fmt.len && fmt.ptr[i] == '{' && fmt.ptr[i + 1] == '}') {
            if (used_args >= nargs) jx_fail("format: more '{}' placeholders than arguments");
            total += jx_fmt_arg_len(args[used_args++]);
            i++;
        } else {
            total++;
        }
    }
    if (r->base == NULL) jx_fail("allocation in a region that is not open");
    if (r->used > r->cap || total + 1 > r->cap - r->used) {
        fprintf(stderr, "jinx runtime: region out of capacity (need %zu bytes for format)\n", total + 1);
        abort();
    }
    char *dst = r->base + r->used;
    r->used += total + 1;
    size_t w = 0, ai = 0;
    for (size_t i = 0; i < fmt.len; i++) {
        if (i + 1 < fmt.len && fmt.ptr[i] == '{' && fmt.ptr[i + 1] == '}') {
            jx_fmt_arg a = args[ai++];
            char buf[64];
            int n = 0;
            switch (a.kind) {
                case 0: n = snprintf(buf, sizeof buf, "%lld", (long long)a.i); break;
                case 1: n = snprintf(buf, sizeof buf, "%llu", (unsigned long long)a.u); break;
                case 2:
                    n = snprintf(buf, sizeof buf, "%.6g", a.f);
                    if (!strpbrk(buf, ".eEn")) { buf[n++] = '.'; buf[n++] = '0'; }
                    break;
                case 3:
                    if (a.s.len) memcpy(dst + w, a.s.ptr, a.s.len);
                    w += a.s.len;
                    i++;
                    continue;
                case 4: n = snprintf(buf, sizeof buf, "%s", a.i ? "true" : "false"); break;
                default: n = 0;
            }
            if (n > 0) memcpy(dst + w, buf, (size_t)n);
            w += (size_t)(n > 0 ? n : 0);
            i++;
        } else {
            dst[w++] = fmt.ptr[i];
        }
    }
    dst[w] = '\0';
    jx_str out = { dst, w };
    return out;
}

/* ---- tensor ops: matmul, transpose, silu, softmax, causal_mask ---- */
static inline void jx_copy_elem(jx_tensor *dst, size_t di, const jx_tensor *src, size_t si) {
    if (jx_dtype_is_float(dst->dtype)) jx_put_f(dst, di, jx_get_f(src, si));
    else if (jx_dtype_is_unsigned(src->dtype)) jx_put_u(dst, di, jx_get_u(src, si));
    else jx_put_i(dst, di, jx_get_i(src, si));
}
static inline jx_tensor jx_new_shaped(const int64_t *shape, int32_t rank, int32_t dt, const char *dev) {
    size_t n = jx_shape_count(shape, rank);
    if (n > (size_t)INT64_MAX) jx_fail("tensor size overflow");
    jx_tensor t = jx_tensor_new(n, dt, dev);
    jx_set_shape(&t, shape, rank);
    return t;
}
static inline jx_tensor jx_like(jx_tensor a) {
    int64_t sh[JX_MAX_RANK];
    int32_t r = jx_rank(a);
    for (int32_t i = 0; i < r; i++) sh[i] = jx_dim(a, i);
    return jx_new_shaped(sh, r, a.dtype, a.dev);
}

/* matmul: [..., M, K] @ [..., K, N] -> [..., M, N]; [..., M, K] @ [K] -> [..., M].
   Batch dimensions are broadcast (numpy rules). */
static inline jx_tensor jx_matmul(jx_tensor a, jx_tensor b) {
    int32_t ra = jx_rank(a), rb = jx_rank(b);
    if (ra < 2) jx_fail("matmul: left operand needs rank >= 2");
    if (rb < 1) jx_fail("matmul: right operand needs rank >= 1");
    if (a.dtype != b.dtype) jx_fail("matmul: dtype mismatch");
    int64_t m = jx_dim(a, ra - 2), k = jx_dim(a, ra - 1);
    int64_t kb = rb == 1 ? jx_dim(b, 0) : jx_dim(b, rb - 2);
    int64_t n = rb == 1 ? 1 : jx_dim(b, rb - 1);
    if (k != kb) { fprintf(stderr, "jinx runtime: matmul inner dimension mismatch (%lld vs %lld)\n", (long long)k, (long long)kb); abort(); }
    int32_t bla = ra - 2, blb = rb == 1 ? 0 : rb - 2;
    int32_t nb = bla > blb ? bla : blb;
    int64_t bs[JX_MAX_RANK], ash[JX_MAX_RANK], bsh[JX_MAX_RANK];
    for (int32_t i = 0; i < nb; i++) {
        int32_t ia = bla - nb + i, ib = blb - nb + i;
        int64_t da = ia >= 0 ? jx_dim(a, ia) : 1;
        int64_t db = ib >= 0 ? jx_dim(b, ib) : 1;
        if (da != db && da != 1 && db != 1) jx_fail("matmul: batch dimensions do not match");
        bs[i] = da == 1 ? db : da;
        ash[i] = da; bsh[i] = db;
    }
    int64_t osh[JX_MAX_RANK];
    for (int32_t i = 0; i < nb; i++) osh[i] = bs[i];
    osh[nb] = m;
    int32_t orank = nb + 1;
    if (rb > 1) { osh[nb + 1] = n; orank = nb + 2; }
    jx_tensor o = jx_new_shaped(osh, orank, a.dtype, a.dev);
    size_t batches = 1;
    for (int32_t i = 0; i < nb; i++) batches *= (size_t)bs[i];
    bool fl = jx_dtype_is_float(a.dtype);
    bool uns = jx_dtype_is_unsigned(a.dtype);
    for (size_t bi = 0; bi < batches; bi++) {
        /* unravel batch index, map to a/b batch offsets with broadcasting */
        size_t rem = bi, offa = 0, offb = 0;
        size_t stride_a = (size_t)(m * k), stride_b = (size_t)(rb == 1 ? k : k * n);
        size_t idx[JX_MAX_RANK];
        for (int32_t i = nb - 1; i >= 0; i--) { idx[i] = bs[i] ? rem % (size_t)bs[i] : 0; if (bs[i]) rem /= (size_t)bs[i]; }
        size_t sa = 1, sb = 1;
        for (int32_t i = nb - 1; i >= 0; i--) {
            size_t ia = ash[i] == 1 ? 0 : idx[i];
            size_t ib = bsh[i] == 1 ? 0 : idx[i];
            offa += ia * sa; offb += ib * sb;
            sa *= (size_t)ash[i]; sb *= (size_t)bsh[i];
        }
        offa *= stride_a; offb *= stride_b;
        for (int64_t i = 0; i < m; i++) {
            for (int64_t j = 0; j < n; j++) {
                size_t oi = (bi * (size_t)m + (size_t)i) * (size_t)n + (size_t)j;
                if (fl) {
                    double acc = 0.0;
                    for (int64_t kk = 0; kk < k; kk++) {
                        double x = jx_get_f(&a, offa + (size_t)(i * k + kk));
                        double y = rb == 1 ? jx_get_f(&b, offb + (size_t)kk) : jx_get_f(&b, offb + (size_t)(kk * n + j));
                        acc += x * y;
                    }
                    jx_put_f(&o, oi, acc);
                } else if (uns) {
                    uint64_t acc = 0;
                    for (int64_t kk = 0; kk < k; kk++) {
                        uint64_t x = jx_get_u(&a, offa + (size_t)(i * k + kk));
                        uint64_t y = rb == 1 ? jx_get_u(&b, offb + (size_t)kk) : jx_get_u(&b, offb + (size_t)(kk * n + j));
                        acc += x * y;
                    }
                    jx_put_u(&o, oi, acc);
                } else {
                    int64_t acc = 0;
                    for (int64_t kk = 0; kk < k; kk++) {
                        int64_t x = jx_get_i(&a, offa + (size_t)(i * k + kk));
                        int64_t y = rb == 1 ? jx_get_i(&b, offb + (size_t)kk) : jx_get_i(&b, offb + (size_t)(kk * n + j));
                        acc += x * y;
                    }
                    jx_put_i(&o, oi, acc);
                }
            }
        }
    }
    return o;
}

/* transpose: swap two axes (negative axes count from the end) */
static inline jx_tensor jx_transpose(jx_tensor a, int64_t x, int64_t y) {
    int32_t r = jx_rank(a);
    int64_t ax = x < 0 ? x + r : x, ay = y < 0 ? y + r : y;
    if (ax < 0 || ay < 0 || ax >= r || ay >= r) jx_fail("transpose axis out of range");
    int64_t sh[JX_MAX_RANK], osh[JX_MAX_RANK];
    for (int32_t i = 0; i < r; i++) sh[i] = jx_dim(a, i);
    for (int32_t i = 0; i < r; i++) osh[i] = sh[i];
    osh[ax] = sh[ay]; osh[ay] = sh[ax];
    jx_tensor o = jx_new_shaped(osh, r, a.dtype, a.dev);
    size_t istr[JX_MAX_RANK], ostr[JX_MAX_RANK];
    size_t st = 1;
    for (int32_t i = r - 1; i >= 0; i--) { istr[i] = st; st *= (size_t)sh[i]; }
    st = 1;
    for (int32_t i = r - 1; i >= 0; i--) { ostr[i] = st; st *= (size_t)osh[i]; }
    for (size_t oi = 0; oi < o.len; oi++) {
        size_t rem = oi, src = 0;
        for (int32_t i = 0; i < r; i++) {
            size_t c = ostr[i] ? rem / ostr[i] : 0;
            if (ostr[i]) rem %= ostr[i];
            /* coordinate c belongs to output axis i, which is input axis perm(i) */
            int32_t in_axis = i;
            if (i == ax) in_axis = (int32_t)ay; else if (i == ay) in_axis = (int32_t)ax;
            src += c * istr[in_axis];
        }
        jx_copy_elem(&o, oi, &a, src);
    }
    return o;
}

static inline jx_tensor jx_silu(jx_tensor a) {
    if (!jx_dtype_is_float(a.dtype)) jx_fail("silu requires a floating-point tensor");
    jx_tensor o = jx_like(a);
    for (size_t i = 0; i < a.len; i++) {
        double x = jx_get_f(&a, i);
        jx_put_f(&o, i, x / (1.0 + exp(-x)));
    }
    return o;
}

/* softmax along one axis (negative allowed), numerically stable (subtract max) */
static inline jx_tensor jx_softmax(jx_tensor a, int64_t axis) {
    if (!jx_dtype_is_float(a.dtype)) jx_fail("softmax requires a floating-point tensor");
    int32_t r = jx_rank(a);
    int64_t ax = axis < 0 ? axis + r : axis;
    if (ax < 0 || ax >= r) jx_fail("softmax axis out of range");
    jx_tensor o = jx_like(a);
    size_t inner = 1;
    for (int32_t i = (int32_t)ax + 1; i < r; i++) inner *= (size_t)jx_dim(a, i);
    size_t len = (size_t)jx_dim(a, (int32_t)ax);
    if (len == 0) return o;
    size_t outer = a.len / (len * inner);
    for (size_t ou = 0; ou < outer; ou++) {
        for (size_t in = 0; in < inner; in++) {
            size_t base = ou * len * inner + in;
            double mx = jx_get_f(&a, base);
            for (size_t j = 1; j < len; j++) { double v = jx_get_f(&a, base + j * inner); if (v > mx) mx = v; }
            double sum = 0.0;
            for (size_t j = 0; j < len; j++) {
                double e = exp(jx_get_f(&a, base + j * inner) - mx);
                jx_put_f(&o, base + j * inner, e);
                sum += e;
            }
            for (size_t j = 0; j < len; j++) jx_put_f(&o, base + j * inner, jx_get_f(&o, base + j * inner) / sum);
        }
    }
    return o;
}

/* causal mask: for [..., S, S], positions with column > row become -INFINITY */
static inline jx_tensor jx_causal_mask(jx_tensor a) {
    if (!jx_dtype_is_float(a.dtype)) jx_fail("causal_mask requires a floating-point tensor");
    int32_t r = jx_rank(a);
    if (r < 2) jx_fail("causal_mask requires rank >= 2");
    int64_t s1 = jx_dim(a, r - 2), s2 = jx_dim(a, r - 1);
    if (s1 != s2) jx_fail("causal_mask requires square last two dimensions");
    jx_tensor o = jx_like(a);
    size_t ss = (size_t)(s1 * s2);
    size_t blocks = ss ? a.len / ss : 0;
    for (size_t b = 0; b < blocks; b++) {
        for (int64_t i = 0; i < s1; i++) {
            for (int64_t j = 0; j < s2; j++) {
                size_t idx = b * ss + (size_t)(i * s2 + j);
                if (j > i) jx_put_f(&o, idx, -(double)INFINITY);
                else jx_copy_elem(&o, idx, &a, idx);
            }
        }
    }
    return o;
}

static inline void jx_try_fail(bool is_ok) { if (!is_ok) { exit(1); } }

/* Provided for Jinx programs that declare extern "C" write_stdout_bytes(ptr, len) -> i32
   (examples/05_streaming_pipeline.jnx). Standard C11 fwrite, so it works on Windows/MSVC as well.
   Returns the number of bytes written, or -1 on error. */
int32_t write_stdout_bytes(const char *ptr, size_t len) {
    size_t n;
    fflush(stdout);
    if (len == 0) return 0;
    if (ptr == NULL) return -1;
    n = fwrite(ptr, 1, len, stdout);
    fflush(stdout);
    return n == len ? (int32_t)n : -1;
}
```
