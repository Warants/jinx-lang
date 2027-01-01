// Zero-dependency WebAssembly 1.0 binary backend for Jinx (MVP core).
// Emits valid `\0asm\x01\0\0\0` modules for scalar functions, arithmetic, control flow,
// loops, casts and inter-function calls. Rejects host-only constructs (extern "C", unsafe,
// regions, tensors, strings) with explicit compile errors.
use crate::ast::{BinOp, UnOp};
use crate::check::{Sc, Ty};
use crate::ir::{IrExpr, IrExprKind, IrFunc, IrModule, IrStmt};
use std::collections::HashMap;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum WType {
    I32,
    I64,
    F32,
    F64,
}

impl WType {
    fn byte(self) -> u8 {
        match self {
            WType::I32 => 0x7f,
            WType::I64 => 0x7e,
            WType::F32 => 0x7d,
            WType::F64 => 0x7c,
        }
    }
}

fn ty_to_wtype(ty: &Ty) -> Result<Option<WType>, String> {
    match ty {
        Ty::Void => Ok(None),
        Ty::Scalar(Sc::Bool) => Ok(Some(WType::I32)),
        Ty::Scalar(Sc::Int(s)) => match s.as_str() {
            "i8" | "i16" | "i32" | "u8" | "u16" | "u32" => Ok(Some(WType::I32)),
            "i64" | "u64" | "usize" => Ok(Some(WType::I64)),
            other => Err(format!("WASM backend: unsupported integer type '{}'", other)),
        },
        Ty::Scalar(Sc::IntLit) | Ty::Scalar(Sc::Dim) | Ty::Scalar(Sc::Size) => Ok(Some(WType::I64)),
        Ty::Scalar(Sc::Float(s)) => match s.as_str() {
            "f32" => Ok(Some(WType::F32)),
            "f64" => Ok(Some(WType::F64)),
            other => Err(format!("WASM backend: unsupported float type '{}'", other)),
        },
        Ty::Scalar(Sc::FloatLit) => Ok(Some(WType::F64)),
        other => Err(format!("WASM backend: unsupported type '{}' (only scalar integers, floats and bool are supported)", other.show())),
    }
}

fn push_u32_leb(out: &mut Vec<u8>, mut v: u32) {
    loop {
        let mut b = (v & 0x7f) as u8;
        v >>= 7;
        if v != 0 { b |= 0x80; }
        out.push(b);
        if v == 0 { break; }
    }
}

fn push_i32_leb(out: &mut Vec<u8>, mut v: i32) {
    loop {
        let mut b = (v & 0x7f) as u8;
        v >>= 7;
        let done = (v == 0 && (b & 0x40) == 0) || (v == -1 && (b & 0x40) != 0);
        if !done { b |= 0x80; }
        out.push(b);
        if done { break; }
    }
}

fn push_i64_leb(out: &mut Vec<u8>, mut v: i64) {
    loop {
        let mut b = (v & 0x7f) as u8;
        v >>= 7;
        let done = (v == 0 && (b & 0x40) == 0) || (v == -1 && (b & 0x40) != 0);
        if !done { b |= 0x80; }
        out.push(b);
        if done { break; }
    }
}

fn push_str(out: &mut Vec<u8>, s: &str) {
    push_u32_leb(out, s.len() as u32);
    out.extend_from_slice(s.as_bytes());
}

fn push_section(out: &mut Vec<u8>, id: u8, payload: &[u8]) {
    out.push(id);
    push_u32_leb(out, payload.len() as u32);
    out.extend_from_slice(payload);
}

#[derive(Clone)]
struct FnMeta {
    idx: u32,
    params: Vec<WType>,
    ret: Option<WType>,
}

struct FnEmitter<'a> {
    fns: &'a HashMap<String, FnMeta>,
    locals: HashMap<String, (u32, WType)>,
    extra_locals: Vec<WType>,
    next_local: u32,
    ret_ty: Option<WType>,
    code: Vec<u8>,
    errs: Vec<String>,
}

impl<'a> FnEmitter<'a> {
    fn alloc_local(&mut self, name: Option<&str>, wt: WType) -> u32 {
        let idx = self.next_local;
        self.next_local += 1;
        self.extra_locals.push(wt);
        if let Some(n) = name {
            self.locals.insert(n.to_string(), (idx, wt));
        }
        idx
    }

    fn coerce(&mut self, from: WType, to: WType) {
        if from == to { return; }
        match (from, to) {
            (WType::I64, WType::I32) => self.code.push(0xa7), // i32.wrap_i64
            (WType::I32, WType::I64) => self.code.push(0xac), // i64.extend_i32_s
            (WType::F64, WType::F32) => self.code.push(0xb6), // f32.demote_f64
            (WType::F32, WType::F64) => self.code.push(0xbb), // f64.promote_f32
            (WType::I32, WType::F32) => self.code.push(0xb2), // f32.convert_i32_s
            (WType::I64, WType::F32) => self.code.push(0xb4), // f32.convert_i64_s
            (WType::I32, WType::F64) => self.code.push(0xb7), // f64.convert_i32_s
            (WType::I64, WType::F64) => self.code.push(0xb9), // f64.convert_i64_s
            (WType::F32, WType::I32) => self.code.push(0xa8), // i32.trunc_f32_s
            (WType::F64, WType::I32) => self.code.push(0xaa), // i32.trunc_f64_s
            (WType::F32, WType::I64) => self.code.push(0xae), // i64.trunc_f32_s
            (WType::F64, WType::I64) => self.code.push(0xb0), // i64.trunc_f64_s
            _ => {}
        }
    }

    fn emit_expr(&mut self, e: &IrExpr, hint: Option<WType>) -> Option<WType> {
        match &e.kind {
            IrExprKind::Int(v) => {
                let target = match hint {
                    Some(WType::I32) => WType::I32,
                    Some(WType::F32) => WType::F32,
                    Some(WType::F64) => WType::F64,
                    _ => match ty_to_wtype(&e.ty) {
                        Ok(Some(t)) => t,
                        _ => WType::I64,
                    },
                };
                match target {
                    WType::I32 => { self.code.push(0x41); push_i32_leb(&mut self.code, *v as i32); }
                    WType::I64 => { self.code.push(0x42); push_i64_leb(&mut self.code, *v); }
                    WType::F32 => { self.code.push(0x43); self.code.extend_from_slice(&(*v as f32).to_le_bytes()); }
                    WType::F64 => { self.code.push(0x44); self.code.extend_from_slice(&(*v as f64).to_le_bytes()); }
                }
                Some(target)
            }
            IrExprKind::Float(v) => {
                let target = match hint {
                    Some(WType::F32) => WType::F32,
                    _ => match ty_to_wtype(&e.ty) {
                        Ok(Some(WType::F32)) => WType::F32,
                        _ => WType::F64,
                    },
                };
                match target {
                    WType::F32 => { self.code.push(0x43); self.code.extend_from_slice(&(*v as f32).to_le_bytes()); }
                    _ => { self.code.push(0x44); self.code.extend_from_slice(&v.to_le_bytes()); }
                }
                Some(target)
            }
            IrExprKind::Bool(b) => {
                self.code.push(0x41);
                push_i32_leb(&mut self.code, if *b { 1 } else { 0 });
                Some(WType::I32)
            }
            IrExprKind::Var(n) => {
                if let Some(&(idx, wt)) = self.locals.get(n) {
                    self.code.push(0x20); // local.get
                    push_u32_leb(&mut self.code, idx);
                    Some(wt)
                } else {
                    self.errs.push(format!("WASM backend: unknown variable '{}'", n));
                    None
                }
            }
            IrExprKind::Unary(op, inner) => {
                match op {
                    UnOp::Not => {
                        let t = self.emit_expr(inner, Some(WType::I32))?;
                        self.coerce(t, WType::I32);
                        self.code.push(0x45); // i32.eqz
                        Some(WType::I32)
                    }
                    UnOp::Neg => {
                        let target = hint.or_else(|| ty_to_wtype(&e.ty).ok().flatten()).unwrap_or(WType::I64);
                        match target {
                            WType::I32 => {
                                self.code.push(0x41); push_i32_leb(&mut self.code, 0);
                                let t = self.emit_expr(inner, Some(WType::I32))?;
                                self.coerce(t, WType::I32);
                                self.code.push(0x6b); // i32.sub
                                Some(WType::I32)
                            }
                            WType::I64 => {
                                self.code.push(0x42); push_i64_leb(&mut self.code, 0);
                                let t = self.emit_expr(inner, Some(WType::I64))?;
                                self.coerce(t, WType::I64);
                                self.code.push(0x7d); // i64.sub
                                Some(WType::I64)
                            }
                            WType::F32 => {
                                let t = self.emit_expr(inner, Some(WType::F32))?;
                                self.coerce(t, WType::F32);
                                self.code.push(0x8c); // f32.neg
                                Some(WType::F32)
                            }
                            WType::F64 => {
                                let t = self.emit_expr(inner, Some(WType::F64))?;
                                self.coerce(t, WType::F64);
                                self.code.push(0x9a); // f64.neg
                                Some(WType::F64)
                            }
                        }
                    }
                }
            }
            IrExprKind::Binary(op, l, r) => {
                if *op == BinOp::MatMul {
                    self.errs.push("WASM backend: matrix multiplication '@' on tensors is not supported yet".into());
                    return None;
                }
                let is_cmp = matches!(op, BinOp::Eq | BinOp::Ne | BinOp::Lt | BinOp::Gt | BinOp::Le | BinOp::Ge);
                let op_ty = if is_cmp {
                    ty_to_wtype(&l.ty).ok().flatten()
                        .or_else(|| ty_to_wtype(&r.ty).ok().flatten())
                        .unwrap_or(WType::I64)
                } else {
                    hint.or_else(|| ty_to_wtype(&e.ty).ok().flatten())
                        .or_else(|| ty_to_wtype(&l.ty).ok().flatten())
                        .unwrap_or(WType::I64)
                };
                let lt = self.emit_expr(l, Some(op_ty))?;
                self.coerce(lt, op_ty);
                let rt = self.emit_expr(r, Some(op_ty))?;
                self.coerce(rt, op_ty);
                let opcode: u8 = match (op_ty, op) {
                    (WType::I32, BinOp::Add) => 0x6a,
                    (WType::I32, BinOp::Sub) => 0x6b,
                    (WType::I32, BinOp::Mul) => 0x6c,
                    (WType::I32, BinOp::Div) => 0x6d,
                    (WType::I32, BinOp::Rem) => 0x6f,
                    (WType::I32, BinOp::Eq)  => 0x46,
                    (WType::I32, BinOp::Ne)  => 0x47,
                    (WType::I32, BinOp::Lt)  => 0x48,
                    (WType::I32, BinOp::Gt)  => 0x4a,
                    (WType::I32, BinOp::Le)  => 0x4c,
                    (WType::I32, BinOp::Ge)  => 0x4e,

                    (WType::I64, BinOp::Add) => 0x7c,
                    (WType::I64, BinOp::Sub) => 0x7d,
                    (WType::I64, BinOp::Mul) => 0x7e,
                    (WType::I64, BinOp::Div) => 0x7f,
                    (WType::I64, BinOp::Rem) => 0x81,
                    (WType::I64, BinOp::Eq)  => 0x51,
                    (WType::I64, BinOp::Ne)  => 0x52,
                    (WType::I64, BinOp::Lt)  => 0x53,
                    (WType::I64, BinOp::Gt)  => 0x55,
                    (WType::I64, BinOp::Le)  => 0x57,
                    (WType::I64, BinOp::Ge)  => 0x59,

                    (WType::F32, BinOp::Add) => 0x92,
                    (WType::F32, BinOp::Sub) => 0x93,
                    (WType::F32, BinOp::Mul) => 0x94,
                    (WType::F32, BinOp::Div) => 0x95,
                    (WType::F32, BinOp::Eq)  => 0x5b,
                    (WType::F32, BinOp::Ne)  => 0x5c,
                    (WType::F32, BinOp::Lt)  => 0x5d,
                    (WType::F32, BinOp::Gt)  => 0x5e,
                    (WType::F32, BinOp::Le)  => 0x5f,
                    (WType::F32, BinOp::Ge)  => 0x60,

                    (WType::F64, BinOp::Add) => 0xa0,
                    (WType::F64, BinOp::Sub) => 0xa1,
                    (WType::F64, BinOp::Mul) => 0xa2,
                    (WType::F64, BinOp::Div) => 0xa3,
                    (WType::F64, BinOp::Eq)  => 0x61,
                    (WType::F64, BinOp::Ne)  => 0x62,
                    (WType::F64, BinOp::Lt)  => 0x63,
                    (WType::F64, BinOp::Gt)  => 0x64,
                    (WType::F64, BinOp::Le)  => 0x65,
                    (WType::F64, BinOp::Ge)  => 0x66,

                    _ => {
                        self.errs.push(format!("WASM backend: unsupported operator '{}' for {:?}", op.sym(), op_ty));
                        return None;
                    }
                };
                self.code.push(opcode);
                Some(if is_cmp { WType::I32 } else { op_ty })
            }
            IrExprKind::Call { name, args } => {
                let meta = match self.fns.get(name) {
                    Some(m) => m.clone(),
                    None => {
                        self.errs.push(format!("WASM backend: unknown or unsupported function call '{}'", name));
                        return None;
                    }
                };
                if args.len() != meta.params.len() {
                    self.errs.push(format!("WASM backend: function '{}' expects {} args, got {}", name, meta.params.len(), args.len()));
                    return None;
                }
                for (arg, &pt) in args.iter().zip(meta.params.iter()) {
                    let at = self.emit_expr(arg, Some(pt))?;
                    self.coerce(at, pt);
                }
                self.code.push(0x10); // call
                push_u32_leb(&mut self.code, meta.idx);
                meta.ret
            }
            IrExprKind::Cast { value, to } => {
                let dst = match to.as_str() {
                    "i8" | "i16" | "i32" | "u8" | "u16" | "u32" | "bool" => WType::I32,
                    "i64" | "u64" | "usize" => WType::I64,
                    "f32" => WType::F32,
                    "f64" => WType::F64,
                    other => {
                        self.errs.push(format!("WASM backend: unsupported cast target '{}'", other));
                        return None;
                    }
                };
                let src = self.emit_expr(value, None)?;
                self.coerce(src, dst);
                Some(dst)
            }
            IrExprKind::Unsafe(_) => {
                self.errs.push("WASM backend: unsafe blocks are not permitted on WASM target".into());
                None
            }
            IrExprKind::Builtin { name, .. } => {
                self.errs.push(format!("WASM backend: host/runtime builtin '{}' is not supported on standalone WASM target", name));
                None
            }
            other => {
                self.errs.push(format!("WASM backend: unsupported expression {:?}", other));
                None
            }
        }
    }

    fn emit_stmt(&mut self, s: &IrStmt) {
        match s {
            IrStmt::Let { name, ty, value } => {
                let wt = match ty_to_wtype(ty) {
                    Ok(Some(t)) => t,
                    Ok(None) => { self.errs.push(format!("WASM backend: cannot bind void variable '{}'", name)); return; }
                    Err(e) => { self.errs.push(e); return; }
                };
                let idx = self.alloc_local(Some(name), wt);
                if let Some(vt) = self.emit_expr(value, Some(wt)) {
                    self.coerce(vt, wt);
                    self.code.push(0x21); // local.set
                    push_u32_leb(&mut self.code, idx);
                }
            }
            IrStmt::Assign { target, op, value } => {
                let name = match &target.kind {
                    IrExprKind::Var(n) => n,
                    _ => { self.errs.push("WASM backend: only local variable assignment is supported".into()); return; }
                };
                let (idx, wt) = match self.locals.get(name).copied() {
                    Some(v) => v,
                    None => { self.errs.push(format!("WASM backend: unknown variable '{}' in assignment", name)); return; }
                };
                if let Some(bop) = op {
                    self.code.push(0x20); // local.get
                    push_u32_leb(&mut self.code, idx);
                    if let Some(vt) = self.emit_expr(value, Some(wt)) {
                        self.coerce(vt, wt);
                        let opcode: u8 = match (wt, bop) {
                            (WType::I32, BinOp::Add) => 0x6a,
                            (WType::I32, BinOp::Sub) => 0x6b,
                            (WType::I32, BinOp::Mul) => 0x6c,
                            (WType::I32, BinOp::Div) => 0x6d,
                            (WType::I32, BinOp::Rem) => 0x6f,
                            (WType::I64, BinOp::Add) => 0x7c,
                            (WType::I64, BinOp::Sub) => 0x7d,
                            (WType::I64, BinOp::Mul) => 0x7e,
                            (WType::I64, BinOp::Div) => 0x7f,
                            (WType::I64, BinOp::Rem) => 0x81,
                            (WType::F32, BinOp::Add) => 0x92,
                            (WType::F32, BinOp::Sub) => 0x93,
                            (WType::F32, BinOp::Mul) => 0x94,
                            (WType::F32, BinOp::Div) => 0x95,
                            (WType::F64, BinOp::Add) => 0xa0,
                            (WType::F64, BinOp::Sub) => 0xa1,
                            (WType::F64, BinOp::Mul) => 0xa2,
                            (WType::F64, BinOp::Div) => 0xa3,
                            _ => { self.errs.push(format!("WASM backend: unsupported compound assignment '{}='", bop.sym())); return; }
                        };
                        self.code.push(opcode);
                    }
                } else if let Some(vt) = self.emit_expr(value, Some(wt)) {
                    self.coerce(vt, wt);
                }
                self.code.push(0x21); // local.set
                push_u32_leb(&mut self.code, idx);
            }
            IrStmt::If { cond, then, els } => {
                if let Some(ct) = self.emit_expr(cond, Some(WType::I32)) {
                    self.coerce(ct, WType::I32);
                }
                self.code.push(0x04); // if
                self.code.push(0x40); // void block
                for st in then { self.emit_stmt(st); }
                if !els.is_empty() {
                    self.code.push(0x05); // else
                    for st in els { self.emit_stmt(st); }
                }
                self.code.push(0x0b); // end
            }
            IrStmt::For { var, iter, body } => {
                let (lo, hi) = match &iter.kind {
                    IrExprKind::Range(a, b) => (a, b),
                    _ => { self.errs.push("WASM backend: only integer range 'for x in a..b' loops are supported".into()); return; }
                };
                let v_idx = self.alloc_local(Some(var), WType::I64);
                let hi_idx = self.alloc_local(None, WType::I64);
                if let Some(lt) = self.emit_expr(lo, Some(WType::I64)) {
                    self.coerce(lt, WType::I64);
                    self.code.push(0x21); push_u32_leb(&mut self.code, v_idx);
                }
                if let Some(ht) = self.emit_expr(hi, Some(WType::I64)) {
                    self.coerce(ht, WType::I64);
                    self.code.push(0x21); push_u32_leb(&mut self.code, hi_idx);
                }
                self.code.push(0x02); self.code.push(0x40); // block
                self.code.push(0x03); self.code.push(0x40); // loop
                // if v >= hi: br 1 (break)
                self.code.push(0x20); push_u32_leb(&mut self.code, v_idx);
                self.code.push(0x20); push_u32_leb(&mut self.code, hi_idx);
                self.code.push(0x59); // i64.ge_s
                self.code.push(0x0d); push_u32_leb(&mut self.code, 1); // br_if 1
                for st in body { self.emit_stmt(st); }
                // v += 1
                self.code.push(0x20); push_u32_leb(&mut self.code, v_idx);
                self.code.push(0x42); push_i64_leb(&mut self.code, 1);
                self.code.push(0x7c); // i64.add
                self.code.push(0x21); push_u32_leb(&mut self.code, v_idx);
                self.code.push(0x0c); push_u32_leb(&mut self.code, 0); // br 0
                self.code.push(0x0b); // end loop
                self.code.push(0x0b); // end block
            }
            IrStmt::Return(opt) => {
                if let Some(expr) = opt {
                    if let Some(vt) = self.emit_expr(expr, self.ret_ty) {
                        if let Some(rt) = self.ret_ty { self.coerce(vt, rt); }
                    }
                }
                self.code.push(0x0f); // return
            }
            IrStmt::Block(stmts) => {
                for st in stmts { self.emit_stmt(st); }
            }
            IrStmt::Expr(expr) => {
                if self.emit_expr(expr, None).is_some() {
                    self.code.push(0x1a); // drop
                }
            }
            IrStmt::Unsafe(_) => self.errs.push("WASM backend: unsafe blocks are not permitted on WASM target".into()),
            IrStmt::RegionEnter { .. } | IrStmt::RegionExit { .. } => self.errs.push("WASM backend: memory regions are not supported yet on WASM target".into()),
            IrStmt::FusedKernel { .. } => self.errs.push("WASM backend: @fused kernels are not supported yet on WASM target".into()),
            IrStmt::Shared { .. } => self.errs.push("WASM backend: shared GPU variables are not supported on WASM target".into()),
        }
    }
}

fn compile_func(f: &IrFunc, fns: &HashMap<String, FnMeta>) -> Result<Vec<u8>, Vec<String>> {
    let meta = &fns[&f.name];
    let mut locals = HashMap::new();
    for (i, ((name, _), &wt)) in f.params.iter().zip(meta.params.iter()).enumerate() {
        locals.insert(name.clone(), (i as u32, wt));
    }
    let mut em = FnEmitter {
        fns,
        locals,
        extra_locals: Vec::new(),
        next_local: meta.params.len() as u32,
        ret_ty: meta.ret,
        code: Vec::new(),
        errs: Vec::new(),
    };
    for st in &f.body { em.emit_stmt(st); }
    // Ensure a fallback value on the stack if the function has a return type and may fall through
    if let Some(rt) = meta.ret {
        let ends_with_ret = matches!(f.body.last(), Some(IrStmt::Return(_)));
        if !ends_with_ret {
            match rt {
                WType::I32 => { em.code.push(0x41); push_i32_leb(&mut em.code, 0); }
                WType::I64 => { em.code.push(0x42); push_i64_leb(&mut em.code, 0); }
                WType::F32 => { em.code.push(0x43); em.code.extend_from_slice(&0.0f32.to_le_bytes()); }
                WType::F64 => { em.code.push(0x44); em.code.extend_from_slice(&0.0f64.to_le_bytes()); }
            }
        }
    }
    em.code.push(0x0b); // end function
    if !em.errs.is_empty() { return Err(em.errs); }

    let mut body = Vec::new();
    // Local declarations: group consecutive locals of the same type
    let mut runs: Vec<(u32, WType)> = Vec::new();
    for &wt in &em.extra_locals {
        if let Some(last) = runs.last_mut() {
            if last.1 == wt { last.0 += 1; continue; }
        }
        runs.push((1, wt));
    }
    push_u32_leb(&mut body, runs.len() as u32);
    for (count, wt) in runs {
        push_u32_leb(&mut body, count);
        body.push(wt.byte());
    }
    body.extend_from_slice(&em.code);

    let mut entry = Vec::new();
    push_u32_leb(&mut entry, body.len() as u32);
    entry.extend_from_slice(&body);
    Ok(entry)
}

pub fn generate(m: &IrModule) -> Result<Vec<u8>, Vec<String>> {
    let mut errs = Vec::new();
    if !m.externs.is_empty() {
        errs.push(format!("WASM backend: extern \"C\" declarations ({}) are not supported on WASM target", m.externs.join(", ")));
    }
    if m.funcs.is_empty() {
        errs.push("WASM backend: module contains no functions to compile".into());
    }
    if !errs.is_empty() { return Err(errs); }

    let mut fns = HashMap::new();
    let mut fn_order: Vec<&IrFunc> = Vec::new();
    for (idx, f) in m.funcs.iter().enumerate() {
        let mut params = Vec::new();
        for (_, ty) in &f.params {
            match ty_to_wtype(ty) {
                Ok(Some(wt)) => params.push(wt),
                Ok(None) => errs.push(format!("WASM backend: void parameter in '{}'", f.name)),
                Err(e) => errs.push(e),
            }
        }
        let ret = match &f.ret {
            Some(ty) => match ty_to_wtype(ty) {
                Ok(wt) => wt,
                Err(e) => { errs.push(e); None }
            },
            None => None,
        };
        fns.insert(f.name.clone(), FnMeta { idx: idx as u32, params, ret });
        fn_order.push(f);
    }
    if !errs.is_empty() { return Err(errs); }

    // 1. Type section (one type entry per function for simplicity and determinism)
    let mut type_sec = Vec::new();
    push_u32_leb(&mut type_sec, fn_order.len() as u32);
    for f in &fn_order {
        let meta = &fns[&f.name];
        type_sec.push(0x60); // func
        push_u32_leb(&mut type_sec, meta.params.len() as u32);
        for &p in &meta.params { type_sec.push(p.byte()); }
        match meta.ret {
            Some(r) => { push_u32_leb(&mut type_sec, 1); type_sec.push(r.byte()); }
            None => { push_u32_leb(&mut type_sec, 0); }
        }
    }

    // 2. Function section (type index for each function)
    let mut func_sec = Vec::new();
    push_u32_leb(&mut func_sec, fn_order.len() as u32);
    for idx in 0..fn_order.len() {
        push_u32_leb(&mut func_sec, idx as u32);
    }

    // 3. Export section (export every function by its Jinx name)
    let mut export_sec = Vec::new();
    push_u32_leb(&mut export_sec, fn_order.len() as u32);
    for (idx, f) in fn_order.iter().enumerate() {
        push_str(&mut export_sec, &f.name);
        export_sec.push(0x00); // func export
        push_u32_leb(&mut export_sec, idx as u32);
    }

    // 4. Code section
    let mut code_sec = Vec::new();
    push_u32_leb(&mut code_sec, fn_order.len() as u32);
    for f in &fn_order {
        match compile_func(f, &fns) {
            Ok(body) => code_sec.extend_from_slice(&body),
            Err(mut e) => errs.append(&mut e),
        }
    }
    if !errs.is_empty() { return Err(errs); }

    let mut wasm = Vec::new();
    wasm.extend_from_slice(&[0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00]); // \0asm v1
    push_section(&mut wasm, 1, &type_sec);
    push_section(&mut wasm, 3, &func_sec);
    push_section(&mut wasm, 7, &export_sec);
    push_section(&mut wasm, 10, &code_sec);
    Ok(wasm)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{check, ir, lexer, parser};

    fn compile_jnx(src: &str) -> Result<Vec<u8>, Vec<String>> {
        let toks = lexer::Lexer::new(src).lex().map_err(|(_, m)| vec![m])?;
        let module = parser::parse(toks).map_err(|e| vec![e.msg])?;
        let cerrs = check::check_with_extern_fns(&module, true, None);
        if !cerrs.is_empty() { return Err(cerrs.into_iter().map(|d| d.msg).collect()); }
        let irm = ir::lower(&module);
        generate(&irm)
    }

    #[test]
    fn wasm_magic_and_arithmetic() {
        let src = r#"
fn add(a: i64, b: i64) -> i64 {
    return a + b
}
fn sum_to(n: i64) -> i64 {
    let mut acc: i64 = 0
    for i in 1..n {
        acc += i
    }
    return acc
}
"#;
        let bytes = match compile_jnx(src) { Ok(b) => b, Err(e) => panic!("wasm compile failed: {:?}", e) };
        assert_eq!(&bytes[0..8], &[0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00]);
        assert!(bytes.len() > 24);
    }

    #[test]
    fn wasm_rejects_extern_c() {
        let src = r#"
extern "C" {
    fn llabs(x: i64) -> i64
}
fn main() -> i64 { return 0 }
"#;
        let res = compile_jnx(src);
        assert!(res.is_err(), "extern C must be rejected for WASM target");
    }
}
