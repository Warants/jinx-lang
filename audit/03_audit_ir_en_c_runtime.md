# Jinx (.jnx) Audit — Blok 3 van 3: Unified IR (`src/ir.rs`), C11 Codegen (`src/codegen_c.rs`) & Runtime (`src/runtime.c`)

Je bent een kritische systems- en compiler-engineer. Beoordeel de IR-lowering, C11-codegeneratie en C-runtime hieronder.
Focus op:
1. Geheugenveiligheid, undefined behavior, alignment, integer overflows of memory leaks in `src/runtime.c` en de gegenereerde C11-code.
2. Fouten of beperkingen in `src/ir.rs` (`FusedKernel`, `DeviceTransfer`, `RegionEnter`/`RegionExit`) die Fase 2/3 (echte Metal/CUDA-backends en echte matmul/fusie) blokkeren.
3. Concrete fixes met exacte regel/functienaam.

---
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
pub struct IrModule { pub name: String, pub dims: Vec<(String, Option<i64>)>, pub externs: Vec<String>, pub structs: Vec<String>, pub funcs: Vec<IrFunc> }

#[derive(Clone, Debug)]
pub struct IrFunc { pub name: String, pub kind: FnKind, pub params: Vec<(String, Ty)>, pub ret: Option<Ty>, pub body: Vec<IrStmt> }

#[derive(Clone, Debug)]
pub enum IrStmt {
    Let { name: String, ty: Ty, value: IrExpr },
    Assign { target: IrExpr, op: Option<BinOp>, value: IrExpr },
    RegionEnter { name: String, size: IrExpr, dev: Dev },
    RegionExit { name: String },
    FusedKernel { name: String, body: Vec<IrStmt> },
    For { var: String, iter: IrExpr, body: Vec<IrStmt> },
    If { cond: IrExpr, then: Vec<IrStmt>, els: Vec<IrStmt> },
    Return(Option<IrExpr>),
    Unsafe(Vec<IrStmt>),
    Shared { name: String, ty: Ty },
    Expr(IrExpr),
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
    RegionAlloc { region: String, method: String, dtype: String, shape: Vec<String> },
    Unsafe(Vec<IrStmt>),
}

struct Lower<'a> {
    sigs: HashMap<String, FnSig>,
    locals: Vec<HashMap<String, Ty>>,
    module: &'a Module,
    dim_values: HashMap<String, i64>,
}

pub fn lower(m: &Module) -> IrModule {
    let sigs = signatures(m);
    let mut dim_values = HashMap::new();
    let mut dims = Vec::new();
    let mut externs = Vec::new();
    let mut structs = Vec::new();
    for it in &m.items {
        match it {
            Item::Dim { names, .. } => for (n, v) in names { dims.push((n.clone(), *v)); if let Some(v) = v { dim_values.insert(n.clone(), *v); } },
            Item::Extern { fns, .. } => for f in fns { externs.push(f.name.clone()); },
            Item::Struct(s) => structs.push(s.name.clone()),
            _ => {}
        }
    }
    let mut lw = Lower { sigs, locals: Vec::new(), module: m, dim_values };
    let mut funcs = Vec::new();
    for it in &m.items {
        if let Item::Fn(f) = it { funcs.push(lw.func(f)); }
    }
    IrModule { name: m.name.clone().unwrap_or_else(|| "main".into()), dims, externs, structs, funcs }
}

impl<'a> Lower<'a> {
    fn lookup(&self, n: &str) -> Ty { self.locals.iter().rev().find_map(|s| s.get(n).cloned()).unwrap_or(Ty::Unknown) }
    fn bind(&mut self, n: &str, t: Ty) { self.locals.last_mut().unwrap().insert(n.to_string(), t); }

    fn func(&mut self, f: &FnDecl) -> IrFunc {
        let sig = self.sigs.get(&f.name).cloned();
        self.locals.clear();
        self.locals.push(HashMap::new());
        let params: Vec<(String, Ty)> = sig.as_ref().map(|s| s.params.clone()).unwrap_or_default();
        for (n, t) in &params { self.bind(n, t.clone()); }
        // region names are visible as regions
        let mut body = Vec::new();
        if let Some(b) = &f.body { body = self.block(b); }
        let body = if f.kind == FnKind::Fused { vec![IrStmt::FusedKernel { name: f.name.clone(), body }] } else { body };
        IrFunc { name: f.name.clone(), kind: f.kind, params, ret: sig.and_then(|s| s.ret), body }
    }

    fn block(&mut self, b: &Block) -> Vec<IrStmt> {
        self.locals.push(HashMap::new());
        let mut out = Vec::new();
        for s in &b.stmts { self.stmt(s, &mut out); }
        self.locals.pop();
        out
    }

    fn stmt(&mut self, s: &Stmt, out: &mut Vec<IrStmt>) {
        match s {
            Stmt::Let { name, ty, init, .. } => {
                let mut value = self.expr(init);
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
                let t = self.expr(target);
                let mut v = self.expr(value);
                v = self.coerce_literal(v, &t.ty);
                out.push(IrStmt::Assign { target: t, op: *op, value: v });
            }
            Stmt::Region { name, size, device, body, .. } => {
                let size = self.expr(size);
                out.push(IrStmt::RegionEnter { name: name.clone(), size, dev: device.map(|d| match d { Device::Cpu => Dev::Cpu, Device::Gpu => Dev::Gpu, Device::Auto => Dev::Auto }).unwrap_or(Dev::Auto) });
                self.locals.push(HashMap::new());
                self.bind(name, Ty::Region(name.clone()));
                for s in &body.stmts { self.stmt(s, out); }
                self.locals.pop();
                out.push(IrStmt::RegionExit { name: name.clone() });
            }
            Stmt::For { var, iter, body, .. } => {
                let iter = self.expr(iter);
                self.locals.push(HashMap::new());
                self.bind(var, Ty::Scalar(crate::check::Sc::Int("usize".into())));
                let mut b = Vec::new();
                for s in &body.stmts { self.stmt(s, &mut b); }
                self.locals.pop();
                out.push(IrStmt::For { var: var.clone(), iter, body: b });
            }
            Stmt::If { cond, then, els, .. } => {
                let cond = self.expr(cond);
                let then = self.block(then);
                let els = match els { Some(e) => { let mut v = Vec::new(); self.stmt(e, &mut v); v } None => Vec::new() };
                out.push(IrStmt::If { cond, then, els });
            }
            Stmt::Return { value, .. } => out.push(IrStmt::Return(value.as_ref().map(|v| self.expr(v)))),
            Stmt::Unsafe { body, .. } => { let b = self.block(body); out.push(IrStmt::Unsafe(b)); }
            Stmt::Shared { name, ty, .. } => { let t = self.ty_of(ty); self.bind(name, t.clone()); out.push(IrStmt::Shared { name: name.clone(), ty: t }); }
            Stmt::Block(b) => { let bb = self.block(b); out.extend(bb); }
            Stmt::Expr(e) => { let x = self.expr(e); out.push(IrStmt::Expr(x)); }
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
            ExprKind::Range { start, end } => { let a = self.expr(start); let b = self.expr(end); mk(IrExprKind::Range(Box::new(a), Box::new(b)), Ty::Scalar(Sc::Other("range".into()))) }
            ExprKind::Try(x) => { let v = self.expr(x); let t = match &v.ty { Ty::Result { ok, .. } => (**ok).clone(), _ => Ty::Unknown }; mk(IrExprKind::Try(Box::new(v)), t) }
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
                let l = self.expr(lhs);
                let r = self.expr(rhs);
                let ty = bin_ty(*op, &l.ty, &r.ty);
                mk(IrExprKind::Binary(*op, Box::new(l), Box::new(r)), ty)
            }
            ExprKind::Array(xs) => {
                let vals: Vec<IrExpr> = xs.iter().map(|x| self.expr(x)).collect();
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
                let idx: Vec<IrExpr> = indices.iter().map(|i| self.expr(i)).collect();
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
                    _ => Ty::Unknown,
                };
                mk(IrExprKind::Field { recv: Box::new(r), name: name.clone() }, ty)
            }
            ExprKind::StructLit { name, generics, fields } => {
                let args: Vec<Poly> = generics.iter().map(|g| match g { GenericArg::Dim(d) => self.poly(d), GenericArg::Ty(_) => Poly::constant(0) }).collect();
                let fs = fields.iter().map(|(n, v)| (n.clone(), self.expr(v))).collect();
                mk(IrExprKind::StructLit { name: name.clone(), fields: fs }, Ty::Struct { name: name.clone(), args })
            }
            ExprKind::Method { recv, name, generics, shape, args, .. } => {
                let r = self.expr(recv);
                let argv: Vec<IrExpr> = args.iter().map(|a| self.expr(&a.value)).collect();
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
                    return mk(IrExprKind::RegionAlloc { region: rn, method: name.clone(), dtype, shape: sh.iter().map(|p| p.show()).collect() }, ty);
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
                let argv: Vec<(Option<String>, IrExpr)> = args.iter().map(|a| (a.name.clone(), self.expr(&a.value))).collect();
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
    if matches!(op, BinOp::Eq | BinOp::Ne | BinOp::Lt | BinOp::Gt | BinOp::Le | BinOp::Ge) { return Ty::Scalar(Sc::Bool); }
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
            IrStmt::RegionExit { name } => o.push_str(&format!("{}RegionExit {}\n", pad, name)),
            IrStmt::FusedKernel { name, body } => { o.push_str(&format!("{}FusedKernel {} {{\n", pad, name)); stmts(body, d + 1, o); o.push_str(&format!("{}}}\n", pad)); }
            IrStmt::For { var, iter, body } => { o.push_str(&format!("{}for {} in {} {{\n", pad, var, ex(iter))); stmts(body, d + 1, o); o.push_str(&format!("{}}}\n", pad)); }
            IrStmt::If { cond, then, els } => {
                o.push_str(&format!("{}if {} {{\n", pad, ex(cond))); stmts(then, d + 1, o); o.push_str(&format!("{}}}\n", pad));
                if !els.is_empty() { o.push_str(&format!("{}else {{\n", pad)); stmts(els, d + 1, o); o.push_str(&format!("{}}}\n", pad)); }
            }
            IrStmt::Return(v) => o.push_str(&format!("{}return{}\n", pad, v.as_ref().map(|v| format!(" {}", ex(v))).unwrap_or_default())),
            IrStmt::Unsafe(b) => { o.push_str(&format!("{}unsafe {{\n", pad)); stmts(b, d + 1, o); o.push_str(&format!("{}}}\n", pad)); }
            IrStmt::Shared { name, ty } => o.push_str(&format!("{}shared {} : {}\n", pad, name, ty.show())),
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
        IrExprKind::RegionAlloc { region, method, dtype, shape } => format!("{}.{}<{}>[{}]", region, method, dtype, shape.join(", ")),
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
use crate::ast::{BinOp, FnKind};
use crate::check::{Sc, Ty};
use crate::ir::*;

pub struct CGen { out: String, errors: Vec<String>, tmp: usize, pre: Vec<String> }

pub fn generate(m: &IrModule) -> Result<String, Vec<String>> {
    let mut g = CGen { out: String::new(), errors: Vec::new(), tmp: 0, pre: Vec::new() };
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

fn c_type(t: &Ty) -> String {
    match t {
        Ty::Scalar(s) => c_scalar(s).to_string(),
        Ty::Tensor { dtype, .. } => format!("jx_tensor /* {} */", dtype),
        Ty::Array { .. } => "jx_tensor".into(),
        Ty::Result { .. } => "jx_result".into(),
        _ => "int64_t".into(),
    }
}

fn is_float_ty(t: &Ty) -> bool {
    match t {
        Ty::Scalar(Sc::Float(_) | Sc::FloatLit) => true,
        Ty::Tensor { dtype, .. } => crate::check::is_float_ty(dtype),
        _ => false,
    }
}

impl CGen {
    fn module(&mut self, m: &IrModule) {
        self.out.push_str(&format!("/* Generated by jinx (C11 CPU backend) from module {}. */\n", m.name));
        self.out.push_str(RUNTIME);
        for (n, v) in &m.dims { if let Some(v) = v { if !Self::uses_ident(m, n) { continue; } self.out.push_str(&format!("static const int64_t {} = {};\n", n, v)); } }
        self.out.push('\n');
        for f in &m.funcs {
            if f.kind == FnKind::Kernel { continue; }
            self.out.push_str(&format!("{};\n", self.signature(f)));
        }
        for f in &m.funcs {
            if f.kind == FnKind::Kernel { self.out.push_str(&format!("/* kernel fn {} is not emitted by the v0.1 CPU backend */\n", f.name)); continue; }
            self.out.push_str(&format!("\n{} {{\n", self.signature(f)));
            let body = self.stmts(&f.body, 1);
            self.out.push_str(&body);
            self.out.push_str("}\n");
        }
        if m.funcs.iter().any(|f| f.name == "main") { self.out.push_str("\nint main(void) {\n    jx_main();\n    return 0;\n}\n"); }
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
                IrExprKind::RegionAlloc { shape, .. } => shape.iter().any(|s| s.split(|c: char| !c.is_alphanumeric() && c != '_').any(|t| t == n)),
                IrExprKind::Unsafe(b) => in_stmts(b, n),
                _ => false,
            }
        }
        fn in_stmts(ss: &[IrStmt], n: &str) -> bool {
            ss.iter().any(|s| match s {
                IrStmt::Let { value, .. } => in_expr(value, n),
                IrStmt::Assign { target, value, .. } => in_expr(target, n) || in_expr(value, n),
                IrStmt::RegionEnter { size, .. } => in_expr(size, n),
                IrStmt::FusedKernel { body, .. } | IrStmt::Unsafe(body) => in_stmts(body, n),
                IrStmt::For { iter, body, .. } => in_expr(iter, n) || in_stmts(body, n),
                IrStmt::If { cond, then, els } => in_expr(cond, n) || in_stmts(then, n) || in_stmts(els, n),
                IrStmt::Return(v) => v.as_ref().map(|v| in_expr(v, n)).unwrap_or(false),
                IrStmt::Expr(e) => in_expr(e, n),
                _ => false,
            })
        }
        m.funcs.iter().any(|f| in_stmts(&f.body, n))
    }

    fn signature(&self, f: &IrFunc) -> String {
        let ret = match &f.ret { Some(t) => c_type(t), None => "void".into() };
        let params = if f.params.is_empty() { "void".to_string() } else { f.params.iter().map(|(n, t)| format!("{} {}", c_type(t), n)).collect::<Vec<_>>().join(", ") };
        format!("{} jx_{}({})", ret, f.name, params)
    }

    fn stmts(&mut self, ss: &[IrStmt], d: usize) -> String {
        let mut o = String::new();
        for s in ss { self.stmt(s, d, &mut o); }
        o
    }

    fn stmt(&mut self, s: &IrStmt, d: usize, o: &mut String) {
        let pad = "    ".repeat(d);
        match s {
            IrStmt::Let { name, ty, value } => {
                let v = self.expr(value);
                self.flush_pre(d, o);
                o.push_str(&format!("{}{} {} = {};\n", pad, c_type(ty), name, v));
            }
            IrStmt::Assign { target, op, value } => {
                let t = self.expr(target);
                let v = self.expr(value);
                self.flush_pre(d, o);
                match op {
                    Some(op) => o.push_str(&format!("{}{} {}= {};\n", pad, t, op.sym(), v)),
                    None => o.push_str(&format!("{}{} = {};\n", pad, t, v)),
                }
            }
            IrStmt::RegionEnter { name, size, dev } => {
                let sz = self.expr(size);
                self.flush_pre(d, o);
                o.push_str(&format!("{}jx_region {} = jx_region_enter(\"{}\", {}, \"{}\"); /* RegionEnter */\n", pad, name, name, sz, dev.name()));
            }
            IrStmt::RegionExit { name } => o.push_str(&format!("{}jx_region_exit(&{}); /* RegionExit: deterministic free */\n", pad, name)),
            IrStmt::FusedKernel { name, body } => {
                o.push_str(&format!("{}/* FusedKernel {} (host fallback in v0.1 C backend) */\n", pad, name));
                let b = self.stmts(body, d);
                o.push_str(&b);
            }
            IrStmt::For { var, iter, body } => {
                let (a, b) = match &iter.kind { IrExprKind::Range(a, b) => (self.expr(a), self.expr(b)), _ => { self.errors.push("for-loop over non-range iterator is not supported by the C backend".into()); ("0".into(), "0".into()) } };
                self.flush_pre(d, o);
                o.push_str(&format!("{}for (int64_t {} = {}; {} < {}; {}++) {{\n", pad, var, a, var, b, var));
                let bb = self.stmts(body, d + 1);
                o.push_str(&bb);
                o.push_str(&format!("{}}}\n", pad));
            }
            IrStmt::If { cond, then, els } => {
                let c = self.expr(cond);
                self.flush_pre(d, o);
                o.push_str(&format!("{}if ({}) {{\n", pad, c));
                let t = self.stmts(then, d + 1);
                o.push_str(&t);
                o.push_str(&format!("{}}}", pad));
                if !els.is_empty() { o.push_str(" else {\n"); let e = self.stmts(els, d + 1); o.push_str(&e); o.push_str(&format!("{}}}", pad)); }
                o.push('\n');
            }
            IrStmt::Return(v) => {
                let e = v.as_ref().map(|v| self.expr(v));
                self.flush_pre(d, o);
                o.push_str(&format!("{}return{};\n", pad, e.map(|e| format!(" {}", e)).unwrap_or_default()));
            }
            IrStmt::Unsafe(b) => { let bb = self.stmts(b, d); o.push_str(&bb); }
            IrStmt::Shared { name, .. } => o.push_str(&format!("{}/* shared {} */\n", pad, name)),
            IrStmt::Expr(e) => {
                if let IrExprKind::Unsafe(b) = &e.kind { let bb = self.stmts(b, d); o.push_str(&bb); return; }
                let x = self.expr(e);
                self.flush_pre(d, o);
                o.push_str(&format!("{}{};\n", pad, x));
            }
        }
    }

    fn flush_pre(&mut self, d: usize, o: &mut String) {
        let pad = "    ".repeat(d);
        for p in std::mem::take(&mut self.pre) { o.push_str(&format!("{}{}\n", pad, p)); }
    }

    fn expr(&mut self, e: &IrExpr) -> String {
        match &e.kind {
            IrExprKind::Int(n) => format!("{}", n),
            IrExprKind::Float(f) => { let s = format!("{:?}", f); if s.contains('.') || s.contains('e') { format!("{}f", s) } else { format!("{}.0f", s) } }
            IrExprKind::Str(s) => format!("jx_str_lit({:?})", s),
            IrExprKind::Bool(b) => if *b { "true".into() } else { "false".into() },
            IrExprKind::Size(n, u) => { let mult: i64 = match u.as_str() { "KB" => 1 << 10, "MB" => 1 << 20, "GB" => 1 << 30, "TB" => 1i64 << 40, _ => 1 }; format!("{}", n * mult) }
            IrExprKind::Device(d) => d.name().to_string(),
            IrExprKind::Var(n) => n.clone(),
            IrExprKind::Unary(_, x) => format!("(-{})", self.expr(x)),
            IrExprKind::Range(a, b) => format!("{}..{}", self.expr(a), self.expr(b)),
            IrExprKind::Binary(op, a, b) => {
                let x = self.expr(a);
                let y = self.expr(b);
                let tensor = matches!(a.ty, Ty::Tensor { .. } | Ty::Array { .. }) || matches!(b.ty, Ty::Tensor { .. } | Ty::Array { .. });
                if *op == BinOp::MatMul { return format!("jx_matmul({}, {})", x, y); }
                if tensor {
                    let lt = matches!(a.ty, Ty::Tensor { .. } | Ty::Array { .. });
                    let rt = matches!(b.ty, Ty::Tensor { .. } | Ty::Array { .. });
                    return match (lt, rt) {
                        (true, true) => format!("jx_ewise({}, {}, {})", x, y, op_code(*op)),
                        (true, false) => format!("jx_scalar_r({}, {}, {})", x, y, op_code(*op)),
                        _ => format!("jx_scalar_l({}, {}, {})", x, y, op_code(*op)),
                    };
                }
                format!("({} {} {})", x, op.sym(), y)
            }
            IrExprKind::Call { name, args } => {
                let a: Vec<String> = args.iter().map(|x| self.expr(x)).collect();
                format!("jx_{}({})", name, a.join(", "))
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
                                Ty::Scalar(Sc::Bool) => format!("jx_print_str({} ? jx_str_lit(\"true\") : jx_str_lit(\"false\"))", v),
                                _ => format!("jx_print_i64((int64_t)({}))", v),
                            });
                        }
                        parts.push("jx_print_str(jx_str_lit(\"\\n\"))".to_string());
                        parts.join(", ")
                    }
                    "dot" => format!("jx_dot({}, {})", a[0], a[1]),
                    "ok" => format!("jx_ok_usize({})", a[0]),
                    "err" => format!("jx_err_str({})", a[0]),
                    "sqrt" => format!("sqrt({})", a[0]),
                    other => { self.errors.push(format!("builtin '{}' is not supported by the v0.1 C backend", other)); "0".into() }
                }
            }
            IrExprKind::DeviceTransfer { value, from, to } => {
                // v0.1 C backend: @gpu tensors are emulated in host memory, so a transfer is a
                // metadata-only operation (no data movement).
                let v = self.expr(value);
                if matches!(value.ty, Ty::Tensor { .. } | Ty::Array { .. }) { format!("jx_transfer({}, \"{}\", \"{}\")", v, from.name(), to.name()) } else { v }
            }
            IrExprKind::Method { recv, name, args } => {
                let r = self.expr(recv);
                let a: Vec<String> = args.iter().map(|x| self.expr(x)).collect();
                if name == "transpose" { return format!("jx_transpose({}, {}, {})", r, a.first().cloned().unwrap_or("0".into()), a.get(1).cloned().unwrap_or("0".into())); }
                self.errors.push(format!("method '{}' is not supported by the v0.1 C backend", name));
                r
            }
            IrExprKind::Field { recv, name } => { let r = self.expr(recv); format!("{}.{}", r, name) }
            IrExprKind::Index { recv, indices } => {
                let r = self.expr(recv);
                if indices.len() == 1 { let i = self.expr(&indices[0]); format!("{}->data[{}]", r, i) }
                else { self.errors.push("multi-dimensional indexing is not supported by the v0.1 C backend".into()); r }
            }
            IrExprKind::Cast { value, to } => {
                let v = self.expr(value);
                let ct = match to.as_str() { "f64" => "double", "f32" | "f16" | "bf16" | "fp8" => "float", "usize" => "size_t", "i32" => "int32_t", "i64" => "int64_t", "u32" => "uint32_t", "u8" => "uint8_t", _ => "int64_t" };
                format!("(({})({}))", ct, v)
            }
            IrExprKind::Try(x) => { let v = self.expr(x); format!("jx_try({})", v) }
            IrExprKind::Array(xs) => {
                let vals: Vec<String> = xs.iter().map(|x| self.expr(x)).collect();
                self.tmp += 1;
                let name = format!("jx_lit_{}", self.tmp);
                self.pre.push(format!("float {}[] = {{{}}};", name, vals.join(", ")));
                format!("jx_tensor_from({}, {})", name, vals.len())
            }
            IrExprKind::StructLit { name, fields } => {
                let fs: Vec<String> = fields.iter().map(|(n, v)| format!(".{} = {}", n, self.expr(v))).collect();
                format!("({}){{{}}}", name, fs.join(", "))
            }
            IrExprKind::RegionAlloc { region, method, dtype, shape } => {
                let n = if shape.len() == 1 { shape[0].clone() } else { self.errors.push("region allocation of rank != 1 is not supported by the v0.1 C backend".into()); "0".into() };
                let _ = (method, dtype);
                format!("jx_region_zeros(&{}, {})", region, n)
            }
            IrExprKind::Unsafe(b) => {
                let mut last = "0".to_string();
                for s in b { if let IrStmt::Expr(x) = s { last = self.expr(x); } }
                last
            }
        }
    }
}

fn op_code(op: BinOp) -> i32 { match op { BinOp::Add => 0, BinOp::Sub => 1, BinOp::Mul => 2, BinOp::Div => 3, _ => 0 } }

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

typedef struct { const char *ptr; size_t len; } jx_str;
typedef struct { float *data; size_t len; const char *dev; } jx_tensor;
typedef struct { char *base; size_t cap; size_t used; const char *dev; } jx_region;
typedef struct { bool is_ok; size_t ok; jx_str err; } jx_result;

static void *jx_xmalloc(size_t bytes) {
    void *p = malloc(bytes ? bytes : 1);
    if (!p) { fprintf(stderr, "jinx runtime: out of memory (%zu bytes)\n", bytes); abort(); }
    return p;
}
static __attribute__((unused)) jx_str jx_str_lit(const char *s) { jx_str r = { s, strlen(s) }; return r; }
static __attribute__((unused)) void jx_print_str(jx_str s) { fwrite(s.ptr, 1, s.len, stdout); }
static __attribute__((unused)) void jx_print_i64(int64_t v) { printf("%lld", (long long)v); }
static __attribute__((unused)) void jx_print_f64(double v) {
    char buf[64];
    snprintf(buf, sizeof buf, "%.6g", v);
    fputs(buf, stdout);
    if (!strpbrk(buf, ".eEn")) fputs(".0", stdout);
}
static __attribute__((unused)) void jx_print_tensor(jx_tensor t) {
    fputc('[', stdout);
    for (size_t i = 0; i < t.len; i++) { if (i) fputs(", ", stdout); jx_print_f64(t.data[i]); }
    fputc(']', stdout);
}
static __attribute__((unused)) jx_tensor jx_tensor_from(const float *src, size_t n) {
    jx_tensor t = { (float *)jx_xmalloc(n * sizeof(float)), n, "@cpu" };
    memcpy(t.data, src, n * sizeof(float));
    return t;
}
/* v0.1 C backend: @gpu tensors are emulated in host memory; transfers only retag. */
static __attribute__((unused)) jx_tensor jx_transfer(jx_tensor t, const char *from, const char *to) { (void)from; t.dev = to; return t; }
static __attribute__((unused)) jx_tensor jx_ewise(jx_tensor a, jx_tensor b, int op) {
    if (a.len != b.len) { fprintf(stderr, "jinx runtime: tensor length mismatch (%zu vs %zu)\n", a.len, b.len); abort(); }
    jx_tensor r = { (float *)jx_xmalloc(a.len * sizeof(float)), a.len, a.dev };
    for (size_t i = 0; i < a.len; i++) {
        float x = a.data[i], y = b.data[i];
        r.data[i] = op == 0 ? x + y : op == 1 ? x - y : op == 2 ? x * y : x / y;
    }
    return r;
}
static __attribute__((unused)) jx_tensor jx_scalar_r(jx_tensor a, double s, int op) {
    jx_tensor r = { (float *)jx_xmalloc(a.len * sizeof(float)), a.len, a.dev };
    for (size_t i = 0; i < a.len; i++) { float x = a.data[i]; r.data[i] = op == 0 ? x + (float)s : op == 1 ? x - (float)s : op == 2 ? x * (float)s : x / (float)s; }
    return r;
}
static __attribute__((unused)) jx_tensor jx_scalar_l(double s, jx_tensor a, int op) {
    jx_tensor r = { (float *)jx_xmalloc(a.len * sizeof(float)), a.len, a.dev };
    for (size_t i = 0; i < a.len; i++) { float x = a.data[i]; r.data[i] = op == 0 ? (float)s + x : op == 1 ? (float)s - x : op == 2 ? (float)s * x : (float)s / x; }
    return r;
}
static __attribute__((unused)) float jx_dot(jx_tensor a, jx_tensor b) {
    if (a.len != b.len) { fprintf(stderr, "jinx runtime: dot length mismatch (%zu vs %zu)\n", a.len, b.len); abort(); }
    float s = 0.0f;
    for (size_t i = 0; i < a.len; i++) s += a.data[i] * b.data[i];
    return s;
}
static __attribute__((unused)) jx_tensor jx_matmul(jx_tensor a, jx_tensor b) {
    (void)a; (void)b;
    fprintf(stderr, "jinx runtime: matmul is not implemented yet in the v0.1 C11 backend\n");
    abort();
}
static __attribute__((unused)) jx_tensor jx_transpose(jx_tensor a, int64_t x, int64_t y) {
    (void)a; (void)x; (void)y;
    fprintf(stderr, "jinx runtime: transpose is not implemented yet in the v0.1 C11 backend\n");
    abort();
}
static __attribute__((unused)) jx_region jx_region_enter(const char *name, int64_t cap, const char *dev) {
    (void)name;
    if (cap < 0) { fprintf(stderr, "jinx runtime: negative region capacity\n"); abort(); }
    jx_region r = { (char *)jx_xmalloc((size_t)cap), (size_t)cap, 0, dev };
    return r;
}
static __attribute__((unused)) void jx_region_exit(jx_region *r) { free(r->base); r->base = NULL; r->cap = 0; r->used = 0; }
static __attribute__((unused)) jx_tensor jx_region_zeros(jx_region *r, int64_t n) {
    if (n < 0) { fprintf(stderr, "jinx runtime: negative tensor length\n"); abort(); }
    size_t align = 16;
    size_t start = (r->used + (align - 1)) & ~(align - 1);
    size_t bytes = (size_t)n * sizeof(float);
    if (bytes / sizeof(float) != (size_t)n || start > r->cap || bytes > r->cap - start) {
        fprintf(stderr, "jinx runtime: region out of capacity (need %zu bytes, left %zu)\n", bytes, r->cap > start ? r->cap - start : 0);
        abort();
    }
    float *p = (float *)(r->base + start);
    r->used = start + bytes;
    memset(p, 0, bytes);
    jx_tensor t = { p, (size_t)n, r->dev };
    return t;
}
static __attribute__((unused)) jx_result jx_ok_usize(size_t v) { jx_result r = { true, v, { NULL, 0 } }; return r; }
static __attribute__((unused)) jx_result jx_err_str(jx_str e) { jx_result r = { false, 0, e }; return r; }
static __attribute__((unused)) size_t jx_try(jx_result r) { if (!r.is_ok) { exit(1); } return r.ok; }

```
