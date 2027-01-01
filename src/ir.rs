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

/// Foutpad zonder paniek: ontbrekende subexpressie wordt een onbekende waarde (laag 8).
fn unknown_ir() -> IrExpr { IrExpr { kind: IrExprKind::Int(0), ty: Ty::Unknown } }

impl<'a> Lower<'a> {
    fn lookup(&self, n: &str) -> Ty { self.locals.iter().rev().find_map(|s| s.get(n).cloned()).unwrap_or(Ty::Unknown) }
    fn bind(&mut self, n: &str, t: Ty) { if let Some(s) = self.locals.last_mut() { s.insert(n.to_string(), t); } }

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
                let mut v = sv.pop().unwrap_or_else(unknown_ir);
                let t = sv.pop().unwrap_or_else(unknown_ir);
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
                self.bind(var, Ty::Scalar(crate::check::Sc::Int("i64".into())));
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
            ExprKind::Unary { op, expr } => {
                let x = self.expr(expr);
                let t = if matches!(op, UnOp::Not) { Ty::Scalar(Sc::Bool) } else { x.ty.clone() };
                mk(IrExprKind::Unary(*op, Box::new(x)), t)
            }
            ExprKind::Range { start, end } => { let mut ab = self.seq([start.as_ref(), end.as_ref()].into_iter()); let b = ab.pop().unwrap_or_else(unknown_ir); let a = ab.pop().unwrap_or_else(unknown_ir);  mk(IrExprKind::Range(Box::new(a), Box::new(b)), Ty::Scalar(Sc::Other("range".into()))) }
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
                let r = lr.pop().unwrap_or_else(unknown_ir);
                let l = lr.pop().unwrap_or_else(unknown_ir); 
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
                let r = sv.pop().unwrap_or_else(unknown_ir);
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
                let is_builtin = ["silu", "softmax", "causal_mask", "relu", "gelu", "exp", "tanh", "sqrt", "rsqrt", "barrier", "dot", "print", "ok", "err", "block_id", "thread_id", "grid_id", "thread_stride", "block_reduce_sum"].contains(&name.as_str()) || crate::check::WEB_BUILTINS.contains(&name.as_str());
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
            n if crate::check::web_builtin_sig(n).is_some() => match crate::check::web_builtin_sig(n).map(|x| x.1) {
                Some(crate::check::WebRet::I64) => Ty::Scalar(crate::check::Sc::Int("i64".into())),
                Some(crate::check::WebRet::Bool) => Ty::Scalar(crate::check::Sc::Bool),
                Some(crate::check::WebRet::F64) => Ty::Scalar(crate::check::Sc::Float("f64".into())),
                _ => Ty::Scalar(crate::check::Sc::Str),
            },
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
    if matches!(op, BinOp::And | BinOp::Or) {
        return Ty::Scalar(Sc::Bool);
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
