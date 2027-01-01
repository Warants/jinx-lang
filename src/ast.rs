use crate::lexer::Span;

#[derive(Clone, Debug)]
pub struct Module { pub name: Option<String>, pub items: Vec<Item> }

#[derive(Clone, Debug)]
pub enum Item {
    Dim { names: Vec<(String, Option<i64>)>, span: Span },
    Struct(StructDecl),
    Fn(FnDecl),
    Extern { abi: String, fns: Vec<FnDecl>, span: Span },
}

#[derive(Clone, Debug)]
pub struct StructDecl { pub name: String, pub generics: Vec<String>, pub fields: Vec<Field>, pub wheres: Vec<WhereEq>, pub span: Span }
#[derive(Clone, Debug)]
pub struct Field { pub mutable: bool, pub name: String, pub ty: Type, pub span: Span }

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FnKind { Host, Fused, Kernel, Extern }

#[derive(Clone, Debug)]
pub struct FnDecl {
    pub kind: FnKind, pub name: String, pub generics: Vec<String>, pub params: Vec<Param>,
    pub ret: Option<Type>, pub wheres: Vec<WhereEq>, pub body: Option<Block>, pub span: Span,
}
/// where A == B dimension constraint
#[derive(Clone, Debug)]
pub struct WhereEq { pub lhs: DimExpr, pub rhs: DimExpr, pub span: Span }

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Layout { RowMajor, ColMajor, Strided }
impl Layout {
    pub fn parse(s: &str) -> Option<Layout> { match s { "row_major" => Some(Layout::RowMajor), "col_major" => Some(Layout::ColMajor), "strided" => Some(Layout::Strided), _ => None } }
    pub fn name(self) -> &'static str { match self { Layout::RowMajor => "row_major", Layout::ColMajor => "col_major", Layout::Strided => "strided" } }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DimOp { Add, Sub, Mul }
impl DimOp { pub fn sym(self) -> &'static str { match self { DimOp::Add => " + ", DimOp::Sub => " - ", DimOp::Mul => " * " } } }
#[derive(Clone, Debug)]
pub struct Param { pub mutable: bool, pub name: String, pub ty: Type, pub span: Span }

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Device { Cpu, Gpu, Auto }
impl Device {
    pub fn parse(s: &str) -> Option<Device> { match s { "cpu" => Some(Device::Cpu), "gpu" => Some(Device::Gpu), "auto" => Some(Device::Auto), _ => None } }
    pub fn name(self) -> &'static str { match self { Device::Cpu => "@cpu", Device::Gpu => "@gpu", Device::Auto => "@auto" } }
}

#[derive(Clone, Debug)]
pub enum Type {
    Named { name: String, args: Vec<GenericArg>, span: Span },
    Ptr { mutable: bool, inner: Box<Type>, span: Span },
    Result { ok: Box<Type>, err: Box<Type>, span: Span },
    Tensor { dtype: String, layout: Layout, dims: Vec<DimExpr>, device: Option<Device>, span: Span },
}
impl Type {
    pub fn span(&self) -> Span { match self { Type::Named { span, .. } | Type::Ptr { span, .. } | Type::Result { span, .. } | Type::Tensor { span, .. } => *span } }
}

#[derive(Clone, Debug)]
pub enum GenericArg { Dim(DimExpr), Ty(Type) }

#[derive(Clone, Debug)]
pub enum DimExpr { Sym(String, Span), Lit(i64, Span), Bin { op: DimOp, lhs: Box<DimExpr>, rhs: Box<DimExpr>, span: Span } }
impl DimExpr { pub fn span(&self) -> Span { match self { DimExpr::Sym(_, s) | DimExpr::Lit(_, s) | DimExpr::Bin { span: s, .. } => *s } } }

#[derive(Clone, Debug)]
pub struct Block { pub stmts: Vec<Stmt>, pub span: Span }

#[derive(Clone, Debug)]
pub enum Stmt {
    Let { mutable: bool, name: String, ty: Option<Type>, init: Expr, span: Span },
    Assign { target: Expr, op: Option<BinOp>, value: Expr, span: Span },
    Region { name: String, size: Expr, device: Option<Device>, body: Block, span: Span },
    For { var: String, iter: Expr, body: Block, span: Span },
    If { cond: Expr, then: Block, els: Option<Box<Stmt>>, span: Span },
    Return { value: Option<Expr>, span: Span },
    Unsafe { body: Block, span: Span },
    /// shared name: tensor<...> : kernel-local shared memory (kernel fn only)
    Shared { name: String, ty: Type, span: Span },
    Block(Block),
    Expr(Expr),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BinOp { Add, Sub, Mul, Div, Rem, MatMul, Eq, Ne, Lt, Gt, Le, Ge, And, Or }
impl BinOp { pub fn sym(self) -> &'static str { match self { BinOp::Add => "+", BinOp::Sub => "-", BinOp::Mul => "*", BinOp::Div => "/", BinOp::Rem => "%", BinOp::MatMul => "@", BinOp::Eq => "==", BinOp::Ne => "!=", BinOp::Lt => "<", BinOp::Gt => ">", BinOp::Le => "<=", BinOp::Ge => ">=", BinOp::And => "&&", BinOp::Or => "||" } } }

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UnOp { Neg, Not }

#[derive(Clone, Debug)]
pub struct Arg { pub name: Option<String>, pub value: Expr }

#[derive(Clone, Debug)]
pub struct Expr { pub kind: ExprKind, pub span: Span }

#[derive(Clone, Debug)]
pub enum ExprKind {
    Int(i64), Float(f64), Str(String), Bool(bool),
    Size { n: i64, unit: String },
    DeviceLit(Device),
    Ident(String),
    Unary { op: UnOp, expr: Box<Expr> },
    Binary { op: BinOp, lhs: Box<Expr>, rhs: Box<Expr> },
    Range { start: Box<Expr>, end: Box<Expr> },
    Call { callee: Box<Expr>, generics: Vec<GenericArg>, shape: Option<Vec<DimExpr>>, args: Vec<Arg> },
    Method { recv: Box<Expr>, name: String, generics: Vec<GenericArg>, shape: Option<Vec<DimExpr>>, args: Vec<Arg>, span: Span },
    Field { recv: Box<Expr>, name: String, span: Span },
    Index { recv: Box<Expr>, indices: Vec<Expr> },
    Cast { expr: Box<Expr>, ty: Type },
    Try(Box<Expr>),
    Array(Vec<Expr>),
    StructLit { name: String, generics: Vec<GenericArg>, fields: Vec<(String, Expr)> },
    Unsafe(Block),
}

// ---------- AST pretty printer (jinx ast) ----------
pub fn print_module(m: &Module) -> String {
    let mut p = Printer { out: String::new() };
    p.line(0, &format!("Module {}", m.name.as_deref().unwrap_or("<anon>")));
    for it in &m.items { p.item(1, it); }
    p.out
}
fn where_str(w: &[WhereEq]) -> String {
    if w.is_empty() { return String::new(); }
    format!(" where {}", w.iter().map(|c| format!("{} == {}", dim(&c.lhs), dim(&c.rhs))).collect::<Vec<_>>().join(", "))
}
struct Printer { out: String }
impl Printer {
    fn line(&mut self, d: usize, s: &str) { self.out.push_str(&"  ".repeat(d)); self.out.push_str(s); self.out.push('\n'); }
    fn item(&mut self, d: usize, it: &Item) {
        match it {
            Item::Dim { names, .. } => self.line(d, &format!("Dim {}", names.iter().map(|(n, v)| match v { Some(v) => format!("{} = {}", n, v), None => n.clone() }).collect::<Vec<_>>().join(", "))),
            Item::Struct(s) => {
                self.line(d, &format!("Struct {}{}{}", s.name, glist(&s.generics), where_str(&s.wheres)));
                for f in &s.fields { self.line(d + 1, &format!("Field {}{}: {}", if f.mutable { "mut " } else { "" }, f.name, ty_str(&f.ty))); }
            }
            Item::Fn(f) => self.func(d, f),
            Item::Extern { abi, fns, .. } => { self.line(d, &format!("Extern \"{}\"", abi)); for f in fns { self.func(d + 1, f); } }
        }
    }
    fn func(&mut self, d: usize, f: &FnDecl) {
        let kind = match f.kind { FnKind::Host => "Fn", FnKind::Fused => "@fused Fn", FnKind::Kernel => "Kernel Fn", FnKind::Extern => "Extern Fn" };
        let params = f.params.iter().map(|p| format!("{}{}: {}", if p.mutable { "mut " } else { "" }, p.name, ty_str(&p.ty))).collect::<Vec<_>>().join(", ");
        let ret = f.ret.as_ref().map(|t| format!(" -> {}", ty_str(t))).unwrap_or_default();
        self.line(d, &format!("{} {}{}({}){}{}", kind, f.name, glist(&f.generics), params, ret, where_str(&f.wheres)));
        if let Some(b) = &f.body { self.block(d + 1, b); }
    }
    fn block(&mut self, d: usize, b: &Block) { for s in &b.stmts { self.stmt(d, s); } }
    fn stmt(&mut self, d: usize, s: &Stmt) {
        match s {
            Stmt::Let { mutable, name, ty, init, .. } => {
                self.line(d, &format!("Let {}{}{}", if *mutable { "mut " } else { "" }, name, ty.as_ref().map(|t| format!(": {}", ty_str(t))).unwrap_or_default()));
                self.expr(d + 1, init);
            }
            Stmt::Assign { target, op, value, .. } => {
                self.line(d, &format!("Assign {}", op.map(|o| format!("{}=", o.sym())).unwrap_or("=".into())));
                self.expr(d + 1, target); self.expr(d + 1, value);
            }
            Stmt::Region { name, size, device, body, .. } => {
                self.line(d, &format!("Region {}{}", name, device.map(|x| format!(" {}", x.name())).unwrap_or_default()));
                self.line(d + 1, "Size"); self.expr(d + 2, size);
                self.block(d + 1, body);
            }
            Stmt::For { var, iter, body, .. } => { self.line(d, &format!("For {}", var)); self.expr(d + 1, iter); self.block(d + 1, body); }
            Stmt::If { cond, then, els, .. } => {
                self.line(d, "If"); self.expr(d + 1, cond); self.line(d + 1, "Then"); self.block(d + 2, then);
                if let Some(e) = els { self.line(d + 1, "Else"); self.stmt(d + 2, e); }
            }
            Stmt::Return { value, .. } => { self.line(d, "Return"); if let Some(v) = value { self.expr(d + 1, v); } }
            Stmt::Unsafe { body, .. } => { self.line(d, "Unsafe"); self.block(d + 1, body); }
            Stmt::Shared { name, ty, .. } => self.line(d, &format!("Shared {}: {}", name, ty_str(ty))),
            Stmt::Block(b) => { self.line(d, "Block"); self.block(d + 1, b); }
            Stmt::Expr(e) => { self.line(d, "ExprStmt"); self.expr(d + 1, e); }
        }
    }
    fn expr(&mut self, d: usize, e: &Expr) {
        let call_tail = |g: &Vec<GenericArg>, s: &Option<Vec<DimExpr>>| format!("{}{}", gargs(g), s.as_ref().map(|s| format!("[{}]", dims(s))).unwrap_or_default());
        match &e.kind {
            ExprKind::Int(n) => self.line(d, &format!("Int {}", n)),
            ExprKind::Float(f) => self.line(d, &format!("Float {}", f)),
            ExprKind::Str(s) => self.line(d, &format!("Str {:?}", s)),
            ExprKind::Bool(b) => self.line(d, &format!("Bool {}", b)),
            ExprKind::Size { n, unit } => self.line(d, &format!("Size {}.{}", n, unit)),
            ExprKind::DeviceLit(dv) => self.line(d, &format!("Device {}", dv.name())),
            ExprKind::Ident(n) => self.line(d, &format!("Ident {}", n)),
            ExprKind::Unary { op, expr } => { self.line(d, &format!("Unary {}", if *op == UnOp::Neg { "-" } else { "!" })); self.expr(d + 1, expr); }
            ExprKind::Binary { op, lhs, rhs } => { self.line(d, &format!("Binary {}", op.sym())); self.expr(d + 1, lhs); self.expr(d + 1, rhs); }
            ExprKind::Range { start, end } => { self.line(d, "Range"); self.expr(d + 1, start); self.expr(d + 1, end); }
            ExprKind::Call { callee, generics, shape, args } => {
                self.line(d, &format!("Call{}", call_tail(generics, shape))); self.expr(d + 1, callee);
                for a in args { self.arg(d + 1, a); }
            }
            ExprKind::Method { recv, name, generics, shape, args, .. } => {
                self.line(d, &format!("Method {}{}", name, call_tail(generics, shape))); self.expr(d + 1, recv);
                for a in args { self.arg(d + 1, a); }
            }
            ExprKind::Field { recv, name, .. } => { self.line(d, &format!("Field .{}", name)); self.expr(d + 1, recv); }
            ExprKind::Index { recv, indices } => { self.line(d, "Index"); self.expr(d + 1, recv); for i in indices { self.expr(d + 1, i); } }
            ExprKind::Cast { expr, ty } => { self.line(d, &format!("Cast {}", ty_str(ty))); self.expr(d + 1, expr); }
            ExprKind::Try(x) => { self.line(d, "Try ?"); self.expr(d + 1, x); }
            ExprKind::Array(xs) => { self.line(d, "Array"); for x in xs { self.expr(d + 1, x); } }
            ExprKind::StructLit { name, generics, fields } => {
                self.line(d, &format!("StructLit {}{}", name, gargs(generics)));
                for (n, v) in fields { self.line(d + 1, &format!("Init {}", n)); self.expr(d + 2, v); }
            }
            ExprKind::Unsafe(b) => { self.line(d, "Unsafe"); self.block(d + 1, b); }
        }
    }
    fn arg(&mut self, d: usize, a: &Arg) {
        match &a.name { Some(n) => { self.line(d, &format!("Arg {}", n)); self.expr(d + 1, &a.value); } None => self.expr(d, &a.value) }
    }
}
fn glist(g: &[String]) -> String { if g.is_empty() { String::new() } else { format!("<{}>", g.join(", ")) } }
fn gargs(g: &[GenericArg]) -> String {
    if g.is_empty() { return String::new(); }
    format!("<{}>", g.iter().map(|a| match a { GenericArg::Dim(d) => dim(d), GenericArg::Ty(t) => ty_str(t) }).collect::<Vec<_>>().join(", "))
}
pub fn dim(d: &DimExpr) -> String { match d { DimExpr::Sym(s, _) => s.clone(), DimExpr::Lit(n, _) => n.to_string(), DimExpr::Bin { op, lhs, rhs, .. } => format!("{}{}{}", dim(lhs), op.sym(), dim(rhs)) } }
fn dims(ds: &[DimExpr]) -> String { ds.iter().map(dim).collect::<Vec<_>>().join(", ") }
pub fn ty_str(t: &Type) -> String {
    match t {
        Type::Named { name, args, .. } => format!("{}{}", name, gargs(args)),
        Type::Ptr { mutable, inner, .. } => format!("*{} {}", if *mutable { "mut" } else { "const" }, ty_str(inner)),
        Type::Result { ok, err, .. } => format!("result<{}, {}>", ty_str(ok), ty_str(err)),
        Type::Tensor { dtype, layout, dims: ds, device, .. } => format!("tensor<{}{}>[{}]{}", dtype, if *layout == Layout::RowMajor { String::new() } else { format!(", {}", layout.name()) }, dims(ds), device.map(|d| format!(" {}", d.name())).unwrap_or_default()),
    }
}
