use crate::ast::*;
use crate::lexer::{Span, Tok, Token};

pub struct ParseError { pub span: Span, pub msg: String }

pub struct Parser { toks: Vec<Token>, pos: usize, no_struct: bool, depth: u32 }

/// M1: maximale nestingdiepte (expressies, blokken, types) tegen stack-overflow-DoS.
const MAX_DEPTH: u32 = 128;

type PResult<T> = Result<T, ParseError>;

pub fn parse(toks: Vec<Token>) -> PResult<Module> { Parser { toks, pos: 0, no_struct: false, depth: 0 }.module() }

impl Parser {
    fn enter(&mut self) -> PResult<()> {
        self.depth += 1;
        if self.depth > MAX_DEPTH { return self.err(format!("nesting too deep (maximum depth is {})", MAX_DEPTH)); }
        Ok(())
    }
    fn leave(&mut self) { self.depth -= 1; }
    /// N1: elke stap van een iteratieve keten (postfix `.veld`/`[i]`/`(...)`/`as`/`?`, binaire
    /// operatoren, dimensie-producten) telt mee voor MAX_DEPTH, zodat lange links-leunende
    /// ketens geen stack-overflow meer kunnen veroorzaken in latere fasen of bij Drop.
    fn chain_step(&mut self, chain_len: &mut u32) -> PResult<()> {
        *chain_len += 1;
        if self.depth + *chain_len > MAX_DEPTH {
            return self.err(format!("keten te lang: nesting too deep (diepte {} + ketenlengte {} overschrijdt de maximale diepte van {})", self.depth, *chain_len, MAX_DEPTH));
        }
        Ok(())
    }
    fn peek(&self) -> &Tok { &self.toks[self.pos].tok }
    fn peek_at(&self, n: usize) -> &Tok { &self.toks[(self.pos + n).min(self.toks.len() - 1)].tok }
    fn span(&self) -> Span { self.toks[self.pos].span }
    fn bump(&mut self) -> Token { let t = self.toks[self.pos].clone(); if self.pos + 1 < self.toks.len() { self.pos += 1; } t }
    fn at(&self, t: &Tok) -> bool { self.peek() == t }
    fn at_kw(&self, k: &str) -> bool { matches!(self.peek(), Tok::Kw(x) if *x == k) }
    fn eat(&mut self, t: &Tok) -> bool { if self.at(t) { self.bump(); true } else { false } }
    fn eat_kw(&mut self, k: &str) -> bool { if self.at_kw(k) { self.bump(); true } else { false } }
    fn err<T>(&self, msg: impl Into<String>) -> PResult<T> { Err(ParseError { span: self.span(), msg: msg.into() }) }
    fn expect(&mut self, t: Tok, what: &str) -> PResult<()> {
        if self.at(&t) { self.bump(); Ok(()) } else { self.err(format!("expected {}, found {}", what, describe(self.peek()))) }
    }
    fn ident(&mut self, what: &str) -> PResult<String> {
        match self.peek().clone() { Tok::Ident(s) => { self.bump(); Ok(s) } _ => self.err(format!("expected {}, found {}", what, describe(self.peek()))) }
    }

    fn module(&mut self) -> PResult<Module> {
        let mut name = None;
        if self.eat_kw("module") { name = Some(self.ident("module name")?); }
        let mut items = Vec::new();
        while !self.at(&Tok::Eof) {
            if self.eat(&Tok::Semi) { continue; }
            items.push(self.item()?);
        }
        Ok(Module { name, items })
    }

    fn item(&mut self) -> PResult<Item> {
        let span = self.span();
        if self.eat_kw("dim") {
            let mut names = Vec::new();
            loop {
                let n = self.ident("dimension name")?;
                let v = if self.eat(&Tok::Assign) {
                    match self.peek().clone() { Tok::Int(v) => { self.bump(); Some(v) } _ => return self.err("expected integer after '=' in dim declaration") }
                } else { None };
                names.push((n, v));
                if !self.eat(&Tok::Comma) { break; }
            }
            self.eat(&Tok::Semi);
            return Ok(Item::Dim { names, span });
        }
        if self.eat_kw("struct") {
            let name = self.ident("struct name")?;
            let generics = self.generic_params()?;
            let wheres = self.where_clause()?;
            self.expect(Tok::LBrace, "'{'")?;
            let mut fields = Vec::new();
            while !self.at(&Tok::RBrace) {
                let fspan = self.span();
                let mutable = self.eat_kw("mut");
                let fname = self.ident("field name")?;
                self.expect(Tok::Colon, "':'")?;
                let ty = self.ty()?;
                fields.push(Field { mutable, name: fname, ty, span: fspan });
                if !self.eat(&Tok::Comma) { break; }
            }
            self.expect(Tok::RBrace, "'}'")?;
            return Ok(Item::Struct(StructDecl { name, generics, fields, wheres, span }));
        }
        if self.eat_kw("extern") {
            let abi = match self.peek().clone() { Tok::Str(s) => { self.bump(); s } _ => return self.err("expected ABI string after 'extern'") };
            self.expect(Tok::LBrace, "'{'")?;
            let mut fns = Vec::new();
            while !self.at(&Tok::RBrace) {
                let f = self.fn_decl(FnKind::Extern)?;
                fns.push(f);
                self.eat(&Tok::Semi);
            }
            self.expect(Tok::RBrace, "'}'")?;
            return Ok(Item::Extern { abi, fns, span });
        }
        let mut kind = FnKind::Host;
        if self.at(&Tok::At) {
            if matches!(self.peek_at(1), Tok::Ident(s) if s == "fused") { self.bump(); self.bump(); kind = FnKind::Fused; }
            else { return self.err("expected '@fused' before function"); }
        } else if self.eat_kw("kernel") { kind = FnKind::Kernel; }
        if self.at_kw("fn") { return Ok(Item::Fn(self.fn_decl(kind)?)); }
        self.err(format!("expected item (dim, struct, fn, @fused fn, kernel fn, extern), found {}", describe(self.peek())))
    }

    fn generic_params(&mut self) -> PResult<Vec<String>> {
        let mut g = Vec::new();
        if self.eat(&Tok::Lt) {
            while !self.at(&Tok::Gt) {
                g.push(self.ident("generic parameter")?);
                if !self.eat(&Tok::Comma) { break; }
            }
            self.expect(Tok::Gt, "'>'")?;
        }
        Ok(g)
    }

    fn fn_decl(&mut self, kind: FnKind) -> PResult<FnDecl> {
        let span = self.span();
        self.expect(Tok::Kw("fn"), "'fn'")?;
        let name = self.ident("function name")?;
        let generics = self.generic_params()?;
        self.expect(Tok::LParen, "'('")?;
        let mut params = Vec::new();
        while !self.at(&Tok::RParen) {
            let pspan = self.span();
            let mutable = self.eat_kw("mut");
            let pname = self.ident("parameter name")?;
            self.expect(Tok::Colon, "':'")?;
            let ty = self.ty()?;
            params.push(Param { mutable, name: pname, ty, span: pspan });
            if !self.eat(&Tok::Comma) { break; }
        }
        self.expect(Tok::RParen, "')'")?;
        let ret = if self.eat(&Tok::Arrow) { Some(self.ty()?) } else { None };
        let wheres = self.where_clause()?;
        let body = if self.at(&Tok::LBrace) { Some(self.block()?) } else { self.eat(&Tok::Semi); None };
        if body.is_none() && kind != FnKind::Extern { return self.err(format!("function '{}' has no body", name)); }
        Ok(FnDecl { kind, name, generics, params, ret, wheres, body, span })
    }

    /// where-clause: dimension equality constraints
    fn where_clause(&mut self) -> PResult<Vec<WhereEq>> {
        let mut ws = Vec::new();
        if self.eat_kw("where") {
            loop {
                let span = self.span();
                let lhs = self.dim_expr()?;
                self.expect(Tok::Eq, "'==' in where constraint")?;
                let rhs = self.dim_expr()?;
                ws.push(WhereEq { lhs, rhs, span });
                if !self.eat(&Tok::Comma) { break; }
            }
        }
        Ok(ws)
    }

    // ----- types -----
    fn ty(&mut self) -> PResult<Type> {
        self.enter()?;
        let r = self.ty_inner();
        self.leave();
        r
    }

    fn ty_inner(&mut self) -> PResult<Type> {
        let span = self.span();
        if self.eat(&Tok::Star) {
            let mutable = if self.eat_kw("mut") { true } else if self.eat_kw("const") { false } else { return self.err("expected 'const' or 'mut' after '*' in pointer type"); };
            let inner = self.ty()?;
            return Ok(Type::Ptr { mutable, inner: Box::new(inner), span });
        }
        let name = self.ident("type")?;
        if name == "tensor" {
            self.expect(Tok::Lt, "'<' after 'tensor'")?;
            let dtype = self.ident("tensor dtype")?;
            let mut layout = Layout::RowMajor;
            if self.eat(&Tok::Comma) {
                let lspan = self.span();
                let l = self.ident("layout (row_major, col_major or strided)")?;
                layout = match Layout::parse(&l) { Some(x) => x, None => return Err(ParseError { span: lspan, msg: format!("unknown tensor layout '{}' (expected row_major, col_major or strided)", l) }) };
            }
            self.expect(Tok::Gt, "'>'")?;
            let mut dims = Vec::new();
            if self.eat(&Tok::LBracket) {
                while !self.at(&Tok::RBracket) {
                    dims.push(self.dim_expr()?);
                    if !self.eat(&Tok::Comma) { break; }
                }
                self.expect(Tok::RBracket, "']'")?;
            }
            let device = self.device_suffix()?;
            return Ok(Type::Tensor { dtype, layout, dims, device, span });
        }
        if name == "result" {
            self.expect(Tok::Lt, "'<' after 'result'")?;
            let ok = self.ty()?;
            self.expect(Tok::Comma, "','")?;
            let err = self.ty()?;
            self.expect(Tok::Gt, "'>'")?;
            return Ok(Type::Result { ok: Box::new(ok), err: Box::new(err), span });
        }
        let mut args = Vec::new();
        if self.at(&Tok::Lt) {
            self.bump();
            while !self.at(&Tok::Gt) {
                args.push(match self.peek() {
                    Tok::Int(_) => GenericArg::Dim(self.dim_expr()?),
                    Tok::Ident(_) if !matches!(self.peek_at(1), Tok::Lt | Tok::LBracket) => GenericArg::Dim(self.dim_expr()?),
                    _ => GenericArg::Ty(self.ty()?),
                });
                if !self.eat(&Tok::Comma) { break; }
            }
            self.expect(Tok::Gt, "'>'")?;
        }
        Ok(Type::Named { name, args, span })
    }

    fn device_suffix(&mut self) -> PResult<Option<Device>> {
        if self.at(&Tok::At) {
            if let Tok::Ident(s) = self.peek_at(1).clone() {
                if let Some(d) = Device::parse(&s) { self.bump(); self.bump(); return Ok(Some(d)); }
                return Err(ParseError { span: self.toks[self.pos + 1].span, msg: format!("unknown device '@{}' (expected @cpu, @gpu or @auto)", s) });
            }
        }
        Ok(None)
    }

    /// dimension expression: sums of products, e.g. Heads * HeadDim + 1 or (B + 1) * S
    fn dim_expr(&mut self) -> PResult<DimExpr> {
        self.enter()?;
        let r = self.dim_expr_inner();
        self.leave();
        r
    }

    fn dim_expr_inner(&mut self) -> PResult<DimExpr> {
        let mut lhs = self.dim_product()?;
        let mut chain_len = 0u32;
        loop {
            let op = if self.at(&Tok::Plus) { DimOp::Add } else if self.at(&Tok::Minus) { DimOp::Sub } else { break };
            self.chain_step(&mut chain_len)?;
            let span = self.span();
            self.bump();
            let rhs = self.dim_product()?;
            lhs = DimExpr::Bin { op, lhs: Box::new(lhs), rhs: Box::new(rhs), span };
        }
        Ok(lhs)
    }
    fn dim_product(&mut self) -> PResult<DimExpr> {
        let mut lhs = self.dim_atom()?;
        let mut chain_len = 0u32;
        while self.at(&Tok::Star) {
            self.chain_step(&mut chain_len)?;
            let span = self.span();
            self.bump();
            let rhs = self.dim_atom()?;
            lhs = DimExpr::Bin { op: DimOp::Mul, lhs: Box::new(lhs), rhs: Box::new(rhs), span };
        }
        Ok(lhs)
    }
    fn dim_atom(&mut self) -> PResult<DimExpr> {
        let span = self.span();
        match self.peek().clone() {
            Tok::Ident(s) => { self.bump(); Ok(DimExpr::Sym(s, span)) }
            Tok::Int(n) => { self.bump(); Ok(DimExpr::Lit(n, span)) }
            Tok::LParen => {
                self.bump();
                let e = self.dim_expr()?;
                self.expect(Tok::RParen, "')' in dimension expression")?;
                Ok(e)
            }
            _ => self.err(format!("expected dimension (name or integer), found {}", describe(self.peek()))),
        }
    }

    // ----- statements -----
    fn block(&mut self) -> PResult<Block> {
        self.enter()?;
        let r = self.block_inner();
        self.leave();
        r
    }

    fn block_inner(&mut self) -> PResult<Block> {
        let span = self.span();
        self.expect(Tok::LBrace, "'{'")?;
        let saved = self.no_struct; self.no_struct = false;
        let mut stmts = Vec::new();
        while !self.at(&Tok::RBrace) {
            if self.at(&Tok::Eof) { self.no_struct = saved; return self.err("unexpected end of file, expected '}'"); }
            if self.eat(&Tok::Semi) { continue; }
            stmts.push(self.stmt()?);
        }
        self.no_struct = saved;
        self.expect(Tok::RBrace, "'}'")?;
        Ok(Block { stmts, span })
    }

    fn stmt(&mut self) -> PResult<Stmt> {
        self.enter()?;
        let r = self.stmt_inner();
        self.leave();
        r
    }

    fn stmt_inner(&mut self) -> PResult<Stmt> {
        let span = self.span();
        if self.eat_kw("shared") {
            let name = self.ident("shared buffer name")?;
            self.expect(Tok::Colon, "':' after shared buffer name")?;
            let ty = self.ty()?;
            self.eat(&Tok::Semi);
            return Ok(Stmt::Shared { name, ty, span });
        }
        if self.eat_kw("let") {
            let mutable = self.eat_kw("mut");
            let name = self.ident("binding name")?;
            let ty = if self.eat(&Tok::Colon) { Some(self.ty()?) } else { None };
            self.expect(Tok::Assign, "'=' in let binding")?;
            let init = self.expr()?;
            self.eat(&Tok::Semi);
            return Ok(Stmt::Let { mutable, name, ty, init, span });
        }
        if self.eat_kw("region") {
            let name = self.ident("region name")?;
            self.expect(Tok::LParen, "'('")?;
            let size = self.expr()?;
            let mut device = None;
            if self.eat(&Tok::Comma) {
                device = self.device_suffix()?;
                if device.is_none() { return self.err("expected device (@cpu, @gpu or @auto) after ',' in region"); }
                self.eat(&Tok::Comma);
            }
            self.expect(Tok::RParen, "')'")?;
            let body = self.block()?;
            return Ok(Stmt::Region { name, size, device, body, span });
        }
        if self.eat_kw("for") {
            let var = self.ident("loop variable")?;
            if !self.eat_kw("in") { return self.err("expected 'in' in for loop"); }
            let saved = self.no_struct; self.no_struct = true;
            let iter = self.expr();
            self.no_struct = saved;
            let iter = iter?;
            let body = self.block()?;
            return Ok(Stmt::For { var, iter, body, span });
        }
        if self.at_kw("if") { return self.if_stmt(); }
        if self.eat_kw("return") {
            let value = if self.at(&Tok::RBrace) || self.at(&Tok::Semi) { None } else { Some(self.expr()?) };
            self.eat(&Tok::Semi);
            return Ok(Stmt::Return { value, span });
        }
        if self.at_kw("unsafe") && self.peek_at(1) == &Tok::LBrace {
            self.bump();
            let body = self.block()?;
            self.eat(&Tok::Semi);
            return Ok(Stmt::Unsafe { body, span });
        }
        if self.at(&Tok::LBrace) { return Ok(Stmt::Block(self.block()?)); }
        let e = self.expr()?;
        let op = match self.peek() {
            Tok::Assign => Some(None),
            Tok::PlusEq => Some(Some(BinOp::Add)),
            Tok::MinusEq => Some(Some(BinOp::Sub)),
            Tok::StarEq => Some(Some(BinOp::Mul)),
            Tok::SlashEq => Some(Some(BinOp::Div)),
            _ => None,
        };
        if let Some(op) = op {
            self.bump();
            let value = self.expr()?;
            self.eat(&Tok::Semi);
            return Ok(Stmt::Assign { target: e, op, value, span });
        }
        self.eat(&Tok::Semi);
        Ok(Stmt::Expr(e))
    }

    fn if_stmt(&mut self) -> PResult<Stmt> {
        self.enter()?;
        let r = self.if_stmt_inner();
        self.leave();
        r
    }

    fn if_stmt_inner(&mut self) -> PResult<Stmt> {
        let span = self.span();
        self.expect(Tok::Kw("if"), "'if'")?;
        let saved = self.no_struct; self.no_struct = true;
        let cond = self.expr();
        self.no_struct = saved;
        let cond = cond?;
        let then = self.block()?;
        let els = if self.eat_kw("else") {
            if self.at_kw("if") { Some(Box::new(self.if_stmt()?)) } else { Some(Box::new(Stmt::Block(self.block()?))) }
        } else { None };
        Ok(Stmt::If { cond, then, els, span })
    }

    // ----- expressions -----
    fn expr(&mut self) -> PResult<Expr> {
        self.enter()?;
        let r = self.range();
        self.leave();
        r
    }

    fn range(&mut self) -> PResult<Expr> {
        let start = self.binary(0)?;
        if self.eat(&Tok::DotDot) {
            let end = self.binary(0)?;
            let span = start.span;
            return Ok(Expr { kind: ExprKind::Range { start: Box::new(start), end: Box::new(end) }, span });
        }
        Ok(start)
    }

    fn binary(&mut self, min_prec: u8) -> PResult<Expr> {
        let mut lhs = self.unary()?;
        let mut chain_len = 0u32;
        loop {
            let (op, prec) = match self.peek() {
                Tok::Or => (BinOp::Or, 1),
                Tok::And => (BinOp::And, 2),
                Tok::Eq => (BinOp::Eq, 3), Tok::Ne => (BinOp::Ne, 3), Tok::Lt => (BinOp::Lt, 3),
                Tok::Gt => (BinOp::Gt, 3), Tok::Le => (BinOp::Le, 3), Tok::Ge => (BinOp::Ge, 3),
                Tok::Plus => (BinOp::Add, 4), Tok::Minus => (BinOp::Sub, 4),
                Tok::Star => (BinOp::Mul, 5), Tok::Slash => (BinOp::Div, 5), Tok::Percent => (BinOp::Rem, 5),
                Tok::At if matches!(self.peek_at(1), Tok::Ident(_) | Tok::Int(_) | Tok::Float(_) | Tok::LParen | Tok::LBracket | Tok::Kw("unsafe")) => (BinOp::MatMul, 6),
                _ => break,
            };
            if prec < min_prec { break; }
            self.chain_step(&mut chain_len)?;
            self.bump();
            let rhs = self.binary(prec + 1)?;
            let span = lhs.span;
            lhs = Expr { kind: ExprKind::Binary { op, lhs: Box::new(lhs), rhs: Box::new(rhs) }, span };
        }
        Ok(lhs)
    }

    fn unary(&mut self) -> PResult<Expr> {
        self.enter()?;
        let r = self.unary_inner();
        self.leave();
        r
    }

    fn unary_inner(&mut self) -> PResult<Expr> {
        let span = self.span();
        if self.eat(&Tok::Minus) {
            let expr = self.unary()?;
            return Ok(Expr { kind: ExprKind::Unary { op: UnOp::Neg, expr: Box::new(expr) }, span });
        }
        if self.eat(&Tok::Not) {
            let expr = self.unary()?;
            return Ok(Expr { kind: ExprKind::Unary { op: UnOp::Not, expr: Box::new(expr) }, span });
        }
        self.postfix()
    }

    /// Lookahead: does '<' at current position start a generic argument list?
    /// True iff brackets balance and the matching '>' is followed by '(', '[' or '{'.
    fn looks_like_generics(&self) -> bool {
        if !self.at(&Tok::Lt) { return false; }
        let mut depth = 0i32;
        let mut i = self.pos;
        while i < self.toks.len() {
            match &self.toks[i].tok {
                Tok::Lt => depth += 1,
                Tok::Gt => { depth -= 1; if depth == 0 { return matches!(self.toks.get(i + 1).map(|t| &t.tok), Some(Tok::LParen | Tok::LBracket | Tok::LBrace)); } }
                Tok::Ident(_) | Tok::Int(_) | Tok::Comma | Tok::Plus | Tok::Minus | Tok::Star | Tok::LParen | Tok::RParen => {}
                _ => return false,
            }
            i += 1;
        }
        false
    }

    fn generic_args(&mut self) -> PResult<Vec<GenericArg>> {
        let mut g = Vec::new();
        if self.looks_like_generics() {
            self.bump();
            while !self.at(&Tok::Gt) {
                match self.peek() {
                    Tok::Int(_) | Tok::Ident(_) => g.push(GenericArg::Dim(self.dim_expr()?)),
                    _ => return self.err("expected generic argument"),
                }
                if !self.eat(&Tok::Comma) { break; }
            }
            self.expect(Tok::Gt, "'>'")?;
        }
        Ok(g)
    }

    /// shape suffix [dims...] used by region allocators: session.zeros<f16>[1, 4096, 32, 128]
    fn shape_suffix(&mut self) -> PResult<Option<Vec<DimExpr>>> {
        if !self.at(&Tok::LBracket) { return Ok(None); }
        self.bump();
        let mut ds = Vec::new();
        while !self.at(&Tok::RBracket) {
            ds.push(self.dim_expr()?);
            if !self.eat(&Tok::Comma) { break; }
        }
        self.expect(Tok::RBracket, "']'")?;
        Ok(Some(ds))
    }

    fn call_args(&mut self) -> PResult<Vec<Arg>> {
        let mut args = Vec::new();
        self.expect(Tok::LParen, "'('")?;
        while !self.at(&Tok::RParen) {
            let name = if matches!(self.peek(), Tok::Ident(_)) && self.peek_at(1) == &Tok::Colon { let n = self.ident("")?; self.bump(); Some(n) } else { None };
            let value = self.expr()?;
            args.push(Arg { name, value });
            if !self.eat(&Tok::Comma) { break; }
        }
        self.expect(Tok::RParen, "')'")?;
        Ok(args)
    }

    fn postfix(&mut self) -> PResult<Expr> {
        let mut e = self.primary()?;
        let mut chain_len = 0u32;
        loop {
            let span = self.span();
            if self.at(&Tok::Dot) || self.at(&Tok::LParen) || self.at(&Tok::LBracket) || self.at_kw("as") || self.at(&Tok::Question) {
                self.chain_step(&mut chain_len)?;
            }
            if self.eat(&Tok::Dot) {
                let name = self.ident("field or method name")?;
                let generics = self.generic_args()?;
                let is_alloc = matches!(name.as_str(), "zeros" | "alloc" | "ones" | "empty");
                let shape = if !generics.is_empty() || (is_alloc && self.at(&Tok::LBracket)) { self.shape_suffix()? } else { None };
                if self.at(&Tok::LParen) || !generics.is_empty() || shape.is_some() {
                    let args = if self.at(&Tok::LParen) { self.call_args()? } else { Vec::new() };
                    e = Expr { kind: ExprKind::Method { recv: Box::new(e.clone()), name, generics, shape, args, span }, span: e.span };
                } else {
                    e = Expr { kind: ExprKind::Field { recv: Box::new(e.clone()), name, span }, span: e.span };
                }
                continue;
            }
            if self.at(&Tok::LParen) {
                let args = self.call_args()?;
                e = Expr { kind: ExprKind::Call { callee: Box::new(e.clone()), generics: Vec::new(), shape: None, args }, span: e.span };
                continue;
            }
            if self.at(&Tok::LBracket) {
                self.bump();
                let mut idx = Vec::new();
                while !self.at(&Tok::RBracket) {
                    idx.push(self.expr()?);
                    if !self.eat(&Tok::Comma) { break; }
                }
                self.expect(Tok::RBracket, "']'")?;
                e = Expr { kind: ExprKind::Index { recv: Box::new(e.clone()), indices: idx }, span: e.span };
                continue;
            }
            if self.eat_kw("as") {
                let ty = self.ty()?;
                e = Expr { kind: ExprKind::Cast { expr: Box::new(e.clone()), ty }, span: e.span };
                continue;
            }
            if self.eat(&Tok::Question) {
                e = Expr { kind: ExprKind::Try(Box::new(e.clone())), span: e.span };
                continue;
            }
            break;
        }
        Ok(e)
    }

    fn primary(&mut self) -> PResult<Expr> {
        let span = self.span();
        let kind = match self.peek().clone() {
            Tok::Int(n) => { self.bump(); ExprKind::Int(n) }
            Tok::Float(f) => { self.bump(); ExprKind::Float(f) }
            Tok::Str(s) => { self.bump(); ExprKind::Str(s) }
            Tok::Size(n, unit) => { self.bump(); ExprKind::Size { n, unit } }
            Tok::Kw("true") => { self.bump(); ExprKind::Bool(true) }
            Tok::Kw("false") => { self.bump(); ExprKind::Bool(false) }
            Tok::Kw("unsafe") => { self.bump(); ExprKind::Unsafe(self.block()?) }
            Tok::At => {
                self.bump();
                match self.peek().clone() {
                    Tok::Ident(s) => match Device::parse(&s) { Some(d) => { self.bump(); ExprKind::DeviceLit(d) } None => return self.err(format!("unknown device '@{}'", s)) },
                    _ => return self.err("expected device name after '@'"),
                }
            }
            Tok::Ident(name) => {
                self.bump();
                let generics = self.generic_args()?;
                let upper = matches!(name.chars().next(), Some(c) if c.is_uppercase());
                if !self.no_struct && upper && self.at(&Tok::LBrace) {
                    self.bump();
                    let mut fields = Vec::new();
                    while !self.at(&Tok::RBrace) {
                        let fname = self.ident("field name")?;
                        self.expect(Tok::Colon, "':'")?;
                        let v = self.expr()?;
                        fields.push((fname, v));
                        if !self.eat(&Tok::Comma) { break; }
                    }
                    self.expect(Tok::RBrace, "'}'")?;
                    ExprKind::StructLit { name, generics, fields }
                } else if !generics.is_empty() {
                    let shape = self.shape_suffix()?;
                    let args = if self.at(&Tok::LParen) { self.call_args()? } else { Vec::new() };
                    return Ok(Expr { kind: ExprKind::Call { callee: Box::new(Expr { kind: ExprKind::Ident(name), span }), generics, shape, args }, span });
                } else {
                    ExprKind::Ident(name)
                }
            }
            Tok::LParen => {
                self.bump();
                let saved = self.no_struct; self.no_struct = false;
                let e = self.expr();
                self.no_struct = saved;
                let e = e?;
                self.expect(Tok::RParen, "')'")?;
                return Ok(e);
            }
            Tok::LBracket => {
                self.bump();
                let saved = self.no_struct; self.no_struct = false;
                let mut xs = Vec::new();
                let mut r: PResult<()> = Ok(());
                while !self.at(&Tok::RBracket) {
                    match self.expr() { Ok(x) => xs.push(x), Err(e) => { r = Err(e); break; } }
                    if !self.eat(&Tok::Comma) { break; }
                }
                self.no_struct = saved;
                r?;
                self.expect(Tok::RBracket, "']'")?;
                ExprKind::Array(xs)
            }
            _ => return self.err(format!("expected expression, found {}", describe(self.peek()))),
        };
        Ok(Expr { kind, span })
    }
}

pub fn describe(t: &Tok) -> String {
    match t {
        Tok::Ident(s) => format!("identifier '{}'", s),
        Tok::Int(n) => format!("integer {}", n),
        Tok::Float(f) => format!("float {}", f),
        Tok::Str(_) => "string literal".into(),
        Tok::Size(n, u) => format!("size literal {}.{}", n, u),
        Tok::Kw(k) => format!("keyword '{}'", k),
        Tok::Eof => "end of file".into(),
        Tok::At => "'@'".into(),
        Tok::LParen => "'('".into(), Tok::RParen => "')'".into(), Tok::LBrace => "'{'".into(), Tok::RBrace => "'}'".into(),
        Tok::LBracket => "'['".into(), Tok::RBracket => "']'".into(), Tok::Comma => "','".into(), Tok::Colon => "':'".into(),
        Tok::Semi => "';'".into(), Tok::Dot => "'.'".into(), Tok::DotDot => "'..'".into(), Tok::Arrow => "'->'".into(),
        Tok::Question => "'?'".into(), Tok::Plus => "'+'".into(), Tok::Minus => "'-'".into(), Tok::Star => "'*'".into(),
        Tok::Slash => "'/'".into(), Tok::Percent => "'%'".into(), Tok::Assign => "'='".into(), Tok::PlusEq => "'+='".into(),
        Tok::MinusEq => "'-='".into(), Tok::StarEq => "'*='".into(), Tok::SlashEq => "'/='".into(), Tok::Eq => "'=='".into(),
        Tok::Ne => "'!='".into(), Tok::Lt => "'<'".into(), Tok::Gt => "'>'".into(), Tok::Le => "'<='".into(), Tok::Ge => "'>='".into(),
        Tok::And => "'&&'".into(), Tok::Or => "'||'".into(), Tok::Not => "'!'".into(),
    }
}
