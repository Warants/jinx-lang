// Jinx lexer: tokens with 1-based line/column spans.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Span { pub line: usize, pub col: usize }

#[derive(Clone, Debug, PartialEq)]
pub enum Tok {
    Ident(String), Int(i64), Float(f64), Str(String),
    // size literal like 64.MB -> (64, "MB")
    Size(i64, String),
    Kw(&'static str),
    At,            // @  (also matmul; parser decides by context)
    LParen, RParen, LBrace, RBrace, LBracket, RBracket,
    Comma, Colon, Semi, Dot, DotDot, Arrow, Question,
    Plus, Minus, Star, Slash, Percent,
    Assign, PlusEq, MinusEq, StarEq, SlashEq,
    Eq, Ne, Lt, Gt, Le, Ge,
    And, Or, Not,
    Eof,
}

#[derive(Clone, Debug)]
pub struct Token { pub tok: Tok, pub span: Span }

pub const KEYWORDS: &[&str] = &[
    "module", "dim", "struct", "fn", "kernel", "extern", "let", "mut", "region", "for", "in",
    "if", "else", "return", "unsafe", "as", "const", "shared", "true", "false", "where",
];

pub struct Lexer { src: Vec<char>, i: usize, line: usize, col: usize }

impl Lexer {
    pub fn new(src: &str) -> Self { Lexer { src: src.chars().collect(), i: 0, line: 1, col: 1 } }
    fn peek(&self) -> Option<char> { self.src.get(self.i).copied() }
    fn peek2(&self) -> Option<char> { self.src.get(self.i + 1).copied() }
    fn bump(&mut self) -> Option<char> {
        let c = self.peek()?;
        self.i += 1;
        if c == '\n' { self.line += 1; self.col = 1; } else { self.col += 1; }
        Some(c)
    }
    fn span(&self) -> Span { Span { line: self.line, col: self.col } }

    pub fn lex(mut self) -> Result<Vec<Token>, (Span, String)> {
        let mut out = Vec::new();
        loop {
            // whitespace + comments
            loop {
                match self.peek() {
                    Some(c) if c.is_whitespace() => { self.bump(); }
                    Some('/') if self.peek2() == Some('/') => { while let Some(c) = self.peek() { if c == '\n' { break; } self.bump(); } }
                    Some('/') if self.peek2() == Some('*') => {
                        let start = self.span();
                        self.bump(); self.bump();
                        loop {
                            match self.peek() {
                                None => return Err((start, "unterminated block comment".into())),
                                Some('*') if self.peek2() == Some('/') => { self.bump(); self.bump(); break; }
                                _ => { self.bump(); }
                            }
                        }
                    }
                    _ => break,
                }
            }
            let span = self.span();
            if self.peek() == Some('\0') { return Err((span, "NUL byte (\\0) is not allowed in .jnx source".into())); }
            let c = match self.peek() { None => { out.push(Token { tok: Tok::Eof, span }); return Ok(out); } Some(c) => c };
            let tok = if c.is_ascii_digit() {
                self.number(span)?
            } else if c.is_alphabetic() || c == '_' {
                let mut s = String::new();
                while let Some(c) = self.peek() { if c.is_alphanumeric() || c == '_' { s.push(c); self.bump(); } else { break; } }
                match KEYWORDS.iter().find(|k| **k == s) { Some(k) => Tok::Kw(k), None => Tok::Ident(s) }
            } else if c == '"' {
                self.bump();
                let mut s = String::new();
                loop {
                    match self.bump() {
                        None | Some('\n') => return Err((span, "unterminated string literal".into())),
                        Some('"') => break,
                        Some('\\') => {
                            let e = self.bump().unwrap_or('\0');
                            // L2: ingebedde NUL in een string-literal wordt geweigerd (voorkomt stille C-string-truncatie).
                            if e == '0' { return Err((span, "NUL escape '\\0' is not allowed in string literals (would silently truncate C strings)".into())); }
                            s.push(match e { 'n' => '\n', 't' => '\t', 'r' => '\r', o => o });
                        }
                        Some(ch) => s.push(ch),
                    }
                }
                Tok::Str(s)
            } else {
                self.bump();
                let two = self.peek();
                let eat2 = |l: &mut Self| { l.bump(); };
                match (c, two) {
                    ('-', Some('>')) => { eat2(&mut self); Tok::Arrow }
                    ('.', Some('.')) => { eat2(&mut self); Tok::DotDot }
                    ('+', Some('=')) => { eat2(&mut self); Tok::PlusEq }
                    ('-', Some('=')) => { eat2(&mut self); Tok::MinusEq }
                    ('*', Some('=')) => { eat2(&mut self); Tok::StarEq }
                    ('/', Some('=')) => { eat2(&mut self); Tok::SlashEq }
                    ('=', Some('=')) => { eat2(&mut self); Tok::Eq }
                    ('!', Some('=')) => { eat2(&mut self); Tok::Ne }
                    ('<', Some('=')) => { eat2(&mut self); Tok::Le }
                    ('>', Some('=')) => { eat2(&mut self); Tok::Ge }
                    ('&', Some('&')) => { eat2(&mut self); Tok::And }
                    ('|', Some('|')) => { eat2(&mut self); Tok::Or }
                    _ => match c {
                        '@' => Tok::At, '(' => Tok::LParen, ')' => Tok::RParen, '{' => Tok::LBrace, '}' => Tok::RBrace,
                        '[' => Tok::LBracket, ']' => Tok::RBracket, ',' => Tok::Comma, ':' => Tok::Colon, ';' => Tok::Semi,
                        '.' => Tok::Dot, '?' => Tok::Question, '+' => Tok::Plus, '-' => Tok::Minus, '*' => Tok::Star,
                        '/' => Tok::Slash, '%' => Tok::Percent, '=' => Tok::Assign, '<' => Tok::Lt, '>' => Tok::Gt,
                        '!' => Tok::Not,
                        _ => return Err((span, format!("unexpected character '{}'", c))),
                    },
                }
            };
            out.push(Token { tok, span });
        }
    }

    fn number(&mut self, span: Span) -> Result<Tok, (Span, String)> {
        let mut s = String::new();
        while let Some(c) = self.peek() { if c.is_ascii_digit() || c == '_' { if c != '_' { s.push(c); } self.bump(); } else { break; } }
        // size literal: 64.MB / 2.GB  (dot directly followed by an uppercase unit)
        if self.peek() == Some('.') && matches!(self.peek2(), Some(u) if u.is_ascii_uppercase()) {
            self.bump();
            let mut unit = String::new();
            while let Some(c) = self.peek() { if c.is_alphabetic() { unit.push(c); self.bump(); } else { break; } }
            if !matches!(unit.as_str(), "B" | "KB" | "MB" | "GB" | "TB") {
                return Err((span, format!("unknown size unit '{}' (expected B, KB, MB, GB or TB)", unit)));
            }
            let n: i64 = s.parse().map_err(|_| (span, "invalid size literal".to_string()))?;
            return Ok(Tok::Size(n, unit));
        }
        if self.peek() == Some('.') && matches!(self.peek2(), Some(d) if d.is_ascii_digit()) {
            s.push('.'); self.bump();
            while let Some(c) = self.peek() { if c.is_ascii_digit() || c == '_' { if c != '_' { s.push(c); } self.bump(); } else { break; } }
            let f: f64 = s.parse().map_err(|_| (span, "invalid float literal".to_string()))?;
            return Ok(Tok::Float(f));
        }
        let n: i64 = s.parse().map_err(|_| (span, "integer literal out of range".to_string()))?;
        Ok(Tok::Int(n))
    }
}
