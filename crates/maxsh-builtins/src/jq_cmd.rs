//! Zero-dependency built-in `jq` 1.7 subset processor for AI agents and POSIX pipelines.
//! Implements full RFC 8259 streaming JSON parsing/formatting (insertion-order objects),
//! generator stream semantics (`|`, `,`, `.[]`, `empty`, `select`, `map`, `reduce`),
//! path updates (`=`, `|=`, `+=`, `del`), string interpolation, regex (`test`/`match`/`sub`/`gsub`),
//! format filters (`@base64`/`@csv`/`@tsv`/`@uri`/`@json`/`@sh`), and standard CLI flags.

use std::cmp::Ordering;
use std::collections::HashMap;
use std::io::Write;

use maxcore_os::resolve_path;
use maxcore_pipe::{DataSlab, IoReader, IoTable};
use maxsh_lang::ShellState;
use regex_automata::meta::Regex;

// ────────────────────────────────────────────────────────────────────────────
// JSON Data Model (insertion-order preserving objects, jq total ordering)
// ────────────────────────────────────────────────────────────────────────────

#[derive(Clone, Debug)]
pub enum JsonVal {
    Null,
    Bool(bool),
    Num(f64),
    Str(String),
    Arr(Vec<JsonVal>),
    Obj(Vec<(String, JsonVal)>),
}

impl JsonVal {
    #[inline]
    fn is_truthy(&self) -> bool {
        !matches!(self, Self::Null | Self::Bool(false))
    }

    fn type_name(&self) -> &'static str {
        match self {
            Self::Null => "null",
            Self::Bool(_) => "boolean",
            Self::Num(_) => "number",
            Self::Str(_) => "string",
            Self::Arr(_) => "array",
            Self::Obj(_) => "object",
        }
    }

    fn obj_get(&self, key: &str) -> Option<&JsonVal> {
        if let Self::Obj(pairs) = self {
            for (k, v) in pairs {
                if k == key {
                    return Some(v);
                }
            }
        }
        None
    }

    fn obj_set(&mut self, key: String, val: JsonVal) {
        if let Self::Obj(pairs) = self {
            for (k, v) in pairs.iter_mut() {
                if *k == key {
                    *v = val;
                    return;
                }
            }
            pairs.push((key, val));
        }
    }

    fn obj_del(&mut self, key: &str) {
        if let Self::Obj(pairs) = self {
            pairs.retain(|(k, _)| k != key);
        }
    }

    fn jq_cmp(&self, other: &Self) -> Ordering {
        let rank = |v: &Self| -> u8 {
            match v {
                Self::Null => 0,
                Self::Bool(false) => 1,
                Self::Bool(true) => 2,
                Self::Num(_) => 3,
                Self::Str(_) => 4,
                Self::Arr(_) => 5,
                Self::Obj(_) => 6,
            }
        };
        let ra = rank(self);
        let rb = rank(other);
        if ra != rb {
            return ra.cmp(&rb);
        }
        match (self, other) {
            (Self::Null, Self::Null) => Ordering::Equal,
            (Self::Bool(a), Self::Bool(b)) => a.cmp(b),
            (Self::Num(a), Self::Num(b)) => a.partial_cmp(b).unwrap_or(Ordering::Equal),
            (Self::Str(a), Self::Str(b)) => a.cmp(b),
            (Self::Arr(a), Self::Arr(b)) => {
                for (x, y) in a.iter().zip(b.iter()) {
                    let c = x.jq_cmp(y);
                    if c != Ordering::Equal {
                        return c;
                    }
                }
                a.len().cmp(&b.len())
            }
            (Self::Obj(a), Self::Obj(b)) => {
                let mut ka: Vec<&str> = a.iter().map(|(k, _)| k.as_str()).collect();
                let mut kb: Vec<&str> = b.iter().map(|(k, _)| k.as_str()).collect();
                ka.sort_unstable();
                kb.sort_unstable();
                let kc = ka.cmp(&kb);
                if kc != Ordering::Equal {
                    return kc;
                }
                for k in ka {
                    let va = self.obj_get(k).unwrap();
                    let vb = other.obj_get(k).unwrap();
                    let vc = va.jq_cmp(vb);
                    if vc != Ordering::Equal {
                        return vc;
                    }
                }
                Ordering::Equal
            }
            _ => Ordering::Equal,
        }
    }

    fn jq_eq(&self, other: &Self) -> bool {
        self.jq_cmp(other) == Ordering::Equal
    }

    fn jq_contains(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Str(a), Self::Str(b)) => a.contains(b.as_str()),
            (Self::Arr(a), Self::Arr(b)) => b.iter().all(|be| a.iter().any(|ae| ae.jq_contains(be))),
            (Self::Obj(a), Self::Obj(b)) => b.iter().all(|(bk, bv)| {
                a.iter()
                    .find(|(ak, _)| ak == bk)
                    .map(|(_, av)| av.jq_contains(bv))
                    .unwrap_or(false)
            }),
            _ => self.jq_eq(other),
        }
    }
}

// ────────────────────────────────────────────────────────────────────────────
// RFC 8259 Streaming JSON Parser
// ────────────────────────────────────────────────────────────────────────────

struct JsonParser<'a> {
    src: &'a [u8],
    pos: usize,
}

impl<'a> JsonParser<'a> {
    fn new(src: &'a [u8]) -> Self {
        Self { src, pos: 0 }
    }

    fn skip_ws(&mut self) {
        while self.pos < self.src.len()
            && matches!(self.src[self.pos], b' ' | b'\t' | b'\r' | b'\n')
        {
            self.pos += 1;
        }
    }

    fn parse_next(&mut self) -> Result<Option<JsonVal>, String> {
        self.skip_ws();
        if self.pos >= self.src.len() {
            return Ok(None);
        }
        self.parse_value().map(Some)
    }

    fn parse_value(&mut self) -> Result<JsonVal, String> {
        self.skip_ws();
        if self.pos >= self.src.len() {
            return Err("unexpected end of JSON input".into());
        }
        match self.src[self.pos] {
            b'n' => {
                if self.src[self.pos..].starts_with(b"null") {
                    self.pos += 4;
                    Ok(JsonVal::Null)
                } else {
                    Err("invalid JSON literal".into())
                }
            }
            b't' => {
                if self.src[self.pos..].starts_with(b"true") {
                    self.pos += 4;
                    Ok(JsonVal::Bool(true))
                } else {
                    Err("invalid JSON literal".into())
                }
            }
            b'f' => {
                if self.src[self.pos..].starts_with(b"false") {
                    self.pos += 5;
                    Ok(JsonVal::Bool(false))
                } else {
                    Err("invalid JSON literal".into())
                }
            }
            b'"' => self.parse_string().map(JsonVal::Str),
            b'[' => self.parse_array(),
            b'{' => self.parse_object(),
            b'-' | b'0'..=b'9' => self.parse_number(),
            c => Err(format!("unexpected character '{}' in JSON", c as char)),
        }
    }

    fn parse_string(&mut self) -> Result<String, String> {
        self.pos += 1; // skip `"`
        let mut out = String::new();
        let mut seg_start = self.pos;
        while self.pos < self.src.len() {
            match self.src[self.pos] {
                b'"' => {
                    if self.pos > seg_start {
                        out.push_str(&String::from_utf8_lossy(&self.src[seg_start..self.pos]));
                    }
                    self.pos += 1;
                    return Ok(out);
                }
                b'\\' => {
                    if self.pos > seg_start {
                        out.push_str(&String::from_utf8_lossy(&self.src[seg_start..self.pos]));
                    }
                    self.pos += 1;
                    if self.pos >= self.src.len() {
                        return Err("unterminated string escape".into());
                    }
                    match self.src[self.pos] {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\x08'),
                        b'f' => out.push('\x0c'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let code = self.read_hex4()?;
                            if (0xD800..=0xDBFF).contains(&code)
                                && self.pos + 2 < self.src.len()
                                && self.src[self.pos + 1] == b'\\'
                                && self.src[self.pos + 2] == b'u'
                            {
                                self.pos += 2;
                                let low = self.read_hex4()?;
                                if (0xDC00..=0xDFFF).contains(&low) {
                                    let cp = 0x10000
                                        + (((code as u32 - 0xD800) << 10)
                                            | (low as u32 - 0xDC00));
                                    out.push(char::from_u32(cp).unwrap_or('\u{FFFD}'));
                                } else {
                                    out.push('\u{FFFD}');
                                }
                            } else {
                                out.push(char::from_u32(code as u32).unwrap_or('\u{FFFD}'));
                            }
                        }
                        c => return Err(format!("invalid JSON escape \\{}", c as char)),
                    }
                    self.pos += 1;
                    seg_start = self.pos;
                }
                _ => self.pos += 1,
            }
        }
        Err("unterminated JSON string".into())
    }

    fn read_hex4(&mut self) -> Result<u16, String> {
        if self.pos + 4 >= self.src.len() {
            return Err("truncated \\uXXXX escape".into());
        }
        let s = std::str::from_utf8(&self.src[self.pos + 1..self.pos + 5])
            .map_err(|_| "invalid hex escape".to_string())?;
        let val = u16::from_str_radix(s, 16).map_err(|_| format!("invalid \\u{s}"))?;
        self.pos += 4;
        Ok(val)
    }

    fn parse_number(&mut self) -> Result<JsonVal, String> {
        let start = self.pos;
        if self.src[self.pos] == b'-' {
            self.pos += 1;
        }
        while self.pos < self.src.len() && self.src[self.pos].is_ascii_digit() {
            self.pos += 1;
        }
        if self.pos < self.src.len() && self.src[self.pos] == b'.' {
            self.pos += 1;
            while self.pos < self.src.len() && self.src[self.pos].is_ascii_digit() {
                self.pos += 1;
            }
        }
        if self.pos < self.src.len() && matches!(self.src[self.pos], b'e' | b'E') {
            self.pos += 1;
            if self.pos < self.src.len() && matches!(self.src[self.pos], b'+' | b'-') {
                self.pos += 1;
            }
            while self.pos < self.src.len() && self.src[self.pos].is_ascii_digit() {
                self.pos += 1;
            }
        }
        let s = std::str::from_utf8(&self.src[start..self.pos]).map_err(|e| e.to_string())?;
        let n = s.parse::<f64>().map_err(|_| format!("invalid JSON number '{s}'"))?;
        Ok(JsonVal::Num(n))
    }

    fn parse_array(&mut self) -> Result<JsonVal, String> {
        self.pos += 1; // skip `[`
        let mut items = Vec::new();
        self.skip_ws();
        if self.pos < self.src.len() && self.src[self.pos] == b']' {
            self.pos += 1;
            return Ok(JsonVal::Arr(items));
        }
        loop {
            items.push(self.parse_value()?);
            self.skip_ws();
            if self.pos >= self.src.len() {
                return Err("unterminated JSON array".into());
            }
            match self.src[self.pos] {
                b',' => self.pos += 1,
                b']' => {
                    self.pos += 1;
                    return Ok(JsonVal::Arr(items));
                }
                c => return Err(format!("expected ',' or ']' in array, got '{}'", c as char)),
            }
        }
    }

    fn parse_object(&mut self) -> Result<JsonVal, String> {
        self.pos += 1; // skip `{`
        let mut pairs: Vec<(String, JsonVal)> = Vec::new();
        self.skip_ws();
        if self.pos < self.src.len() && self.src[self.pos] == b'}' {
            self.pos += 1;
            return Ok(JsonVal::Obj(pairs));
        }
        loop {
            self.skip_ws();
            if self.pos >= self.src.len() || self.src[self.pos] != b'"' {
                return Err("expected string key in JSON object".into());
            }
            let key = self.parse_string()?;
            self.skip_ws();
            if self.pos >= self.src.len() || self.src[self.pos] != b':' {
                return Err("expected ':' after object key".into());
            }
            self.pos += 1;
            let val = self.parse_value()?;
            if let Some((_, existing)) = pairs.iter_mut().find(|(k, _)| *k == key) {
                *existing = val;
            } else {
                pairs.push((key, val));
            }
            self.skip_ws();
            if self.pos >= self.src.len() {
                return Err("unterminated JSON object".into());
            }
            match self.src[self.pos] {
                b',' => self.pos += 1,
                b'}' => {
                    self.pos += 1;
                    return Ok(JsonVal::Obj(pairs));
                }
                c => return Err(format!("expected ',' or '}}' in object, got '{}'", c as char)),
            }
        }
    }
}

fn parse_json_one(s: &str) -> Result<JsonVal, String> {
    let mut p = JsonParser::new(s.as_bytes());
    let val = p
        .parse_next()?
        .ok_or_else(|| "empty JSON input".to_string())?;
    p.skip_ws();
    if p.pos < p.src.len() {
        return Err("trailing characters after JSON value".into());
    }
    Ok(val)
}

// ────────────────────────────────────────────────────────────────────────────
// JSON Formatter (pretty / compact / sort-keys / indent)
// ────────────────────────────────────────────────────────────────────────────

#[derive(Clone, Copy)]
struct FmtOpts {
    compact: bool,
    sort_keys: bool,
    use_tab: bool,
    indent: usize,
}

fn format_json(val: &JsonVal, opts: FmtOpts, depth: usize, out: &mut Vec<u8>) {
    match val {
        JsonVal::Null => out.extend_from_slice(b"null"),
        JsonVal::Bool(true) => out.extend_from_slice(b"true"),
        JsonVal::Bool(false) => out.extend_from_slice(b"false"),
        JsonVal::Num(n) => {
            if n.is_nan() {
                out.extend_from_slice(b"null");
            } else if n.is_infinite() {
                if n.is_sign_positive() {
                    out.extend_from_slice(b"1.7976931348623157e+308");
                } else {
                    out.extend_from_slice(b"-1.7976931348623157e+308");
                }
            } else if *n == 0.0 {
                out.push(b'0');
            } else if n.fract() == 0.0 && n.abs() < 9_007_199_254_740_992.0 {
                let _ = write!(out, "{}", *n as i64);
            } else {
                let _ = write!(out, "{n}");
            }
        }
        JsonVal::Str(s) => write_json_str(s, out),
        JsonVal::Arr(arr) => {
            if arr.is_empty() {
                out.extend_from_slice(b"[]");
                return;
            }
            out.push(b'[');
            for (i, item) in arr.iter().enumerate() {
                if i > 0 {
                    out.push(b',');
                }
                if !opts.compact {
                    out.push(b'\n');
                    write_indent(opts, depth + 1, out);
                }
                format_json(item, opts, depth + 1, out);
            }
            if !opts.compact {
                out.push(b'\n');
                write_indent(opts, depth, out);
            }
            out.push(b']');
        }
        JsonVal::Obj(pairs) => {
            if pairs.is_empty() {
                out.extend_from_slice(b"{}");
                return;
            }
            let mut order: Vec<usize> = (0..pairs.len()).collect();
            if opts.sort_keys {
                order.sort_by(|&a, &b| pairs[a].0.cmp(&pairs[b].0));
            }
            out.push(b'{');
            for (i, &idx) in order.iter().enumerate() {
                let (k, v) = &pairs[idx];
                if i > 0 {
                    out.push(b',');
                }
                if !opts.compact {
                    out.push(b'\n');
                    write_indent(opts, depth + 1, out);
                }
                write_json_str(k, out);
                if opts.compact {
                    out.push(b':');
                } else {
                    out.extend_from_slice(b": ");
                }
                format_json(v, opts, depth + 1, out);
            }
            if !opts.compact {
                out.push(b'\n');
                write_indent(opts, depth, out);
            }
            out.push(b'}');
        }
    }
}

fn write_indent(opts: FmtOpts, depth: usize, out: &mut Vec<u8>) {
    if opts.use_tab {
        for _ in 0..depth {
            out.push(b'\t');
        }
    } else {
        for _ in 0..depth * opts.indent {
            out.push(b' ');
        }
    }
}

fn write_json_str(s: &str, out: &mut Vec<u8>) {
    out.push(b'"');
    for ch in s.chars() {
        match ch {
            '"' => out.extend_from_slice(b"\\\""),
            '\\' => out.extend_from_slice(b"\\\\"),
            '\x08' => out.extend_from_slice(b"\\b"),
            '\x0c' => out.extend_from_slice(b"\\f"),
            '\n' => out.extend_from_slice(b"\\n"),
            '\r' => out.extend_from_slice(b"\\r"),
            '\t' => out.extend_from_slice(b"\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => {
                let mut buf = [0u8; 4];
                out.extend_from_slice(c.encode_utf8(&mut buf).as_bytes());
            }
        }
    }
    out.push(b'"');
}

// ────────────────────────────────────────────────────────────────────────────
// jq Filter AST & Recursive-Descent Parser
// ────────────────────────────────────────────────────────────────────────────

#[derive(Clone, Debug)]
enum StrPart {
    Lit(String),
    Interp(Expr),
}

#[derive(Clone, Debug)]
enum ObjKey {
    Lit(String),
    Expr(Expr),
}

#[derive(Clone, Debug)]
enum Expr {
    Identity,
    Recurse, // `..`
    Lit(JsonVal),
    StrInterp(Vec<StrPart>),
    Var(String),
    Format(String, Option<Box<Expr>>),
    Pipe(Box<Expr>, Box<Expr>),
    Comma(Box<Expr>, Box<Expr>),
    As {
        src: Box<Expr>,
        var: String,
        body: Box<Expr>,
    },
    Def {
        name: String,
        params: Vec<String>,
        def_body: Box<Expr>,
        rest: Box<Expr>,
    },
    Reduce {
        src: Box<Expr>,
        var: String,
        init: Box<Expr>,
        update: Box<Expr>,
    },
    Foreach {
        src: Box<Expr>,
        var: String,
        init: Box<Expr>,
        update: Box<Expr>,
        extract: Option<Box<Expr>>,
    },
    If {
        branches: Vec<(Expr, Expr)>,
        else_branch: Box<Expr>,
    },
    Try {
        body: Box<Expr>,
        catch: Option<Box<Expr>>,
    },
    Field(Box<Expr>, String, bool),
    Index(Box<Expr>, Box<Expr>, bool),
    Slice(Box<Expr>, Option<Box<Expr>>, Option<Box<Expr>>, bool),
    Iter(Box<Expr>, bool),
    ArrayCtor(Option<Box<Expr>>),
    ObjCtor(Vec<(ObjKey, Expr)>),
    Neg(Box<Expr>),
    BinOp(JqBinOp, Box<Expr>, Box<Expr>),
    Alt(Box<Expr>, Box<Expr>),
    Assign(JqAssignOp, Box<Expr>, Box<Expr>),
    Call(String, Vec<Expr>),
}

#[derive(Clone, Copy, Debug)]
enum JqBinOp {
    Or,
    And,
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    Add,
    Sub,
    Mul,
    Div,
    Mod,
}

#[derive(Clone, Copy, Debug)]
enum JqAssignOp {
    Set,      // =
    Update,   // |=
    Add,      // +=
    Sub,      // -=
    Mul,      // *=
    Div,      // /=
    Mod,      // %=
    Alt,      // //=
}

#[derive(Clone, Debug, PartialEq)]
enum Tok {
    Dot,
    DotDot,
    Pipe,
    Comma,
    Semi,
    Colon,
    Question,
    LParen,
    RParen,
    LBracket,
    RBracket,
    LBrace,
    RBrace,
    Plus,
    Minus,
    Star,
    Slash,
    Percent,
    Alt,       // //
    Eq,        // ==
    Ne,        // !=
    Lt,        // <
    Le,        // <=
    Gt,        // >
    Ge,        // >=
    Assign,    // =
    Update,    // |=
    PlusEq,    // +=
    MinusEq,   // -=
    StarEq,    // *=
    SlashEq,   // /=
    PercentEq, // %=
    AltEq,     // //=
    Ident(String),
    Var(String),
    Format(String),
    Num(f64),
    Str(String),
    RawInterpStr(String),
    Eof,
}

fn lex_jq(src: &str) -> Result<Vec<Tok>, String> {
    let b = src.as_bytes();
    let mut i = 0;
    let mut toks = Vec::new();
    while i < b.len() {
        match b[i] {
            b' ' | b'\t' | b'\r' | b'\n' => i += 1,
            b'#' => {
                while i < b.len() && b[i] != b'\n' {
                    i += 1;
                }
            }
            b'.' => {
                if i + 1 < b.len() && b[i + 1] == b'.' {
                    toks.push(Tok::DotDot);
                    i += 2;
                } else if i + 1 < b.len() && b[i + 1].is_ascii_digit() {
                    let s = i;
                    i += 1;
                    while i < b.len() && b[i].is_ascii_digit() {
                        i += 1;
                    }
                    if i < b.len() && matches!(b[i], b'e' | b'E') {
                        i += 1;
                        if i < b.len() && matches!(b[i], b'+' | b'-') {
                            i += 1;
                        }
                        while i < b.len() && b[i].is_ascii_digit() {
                            i += 1;
                        }
                    }
                    let n = src[s..i].parse::<f64>().map_err(|_| "bad float".to_string())?;
                    toks.push(Tok::Num(n));
                } else {
                    toks.push(Tok::Dot);
                    i += 1;
                }
            }
            b'|' => {
                if i + 1 < b.len() && b[i + 1] == b'=' {
                    toks.push(Tok::Update);
                    i += 2;
                } else {
                    toks.push(Tok::Pipe);
                    i += 1;
                }
            }
            b',' => {
                toks.push(Tok::Comma);
                i += 1;
            }
            b';' => {
                toks.push(Tok::Semi);
                i += 1;
            }
            b':' => {
                toks.push(Tok::Colon);
                i += 1;
            }
            b'?' => {
                toks.push(Tok::Question);
                i += 1;
            }
            b'(' => {
                toks.push(Tok::LParen);
                i += 1;
            }
            b')' => {
                toks.push(Tok::RParen);
                i += 1;
            }
            b'[' => {
                toks.push(Tok::LBracket);
                i += 1;
            }
            b']' => {
                toks.push(Tok::RBracket);
                i += 1;
            }
            b'{' => {
                toks.push(Tok::LBrace);
                i += 1;
            }
            b'}' => {
                toks.push(Tok::RBrace);
                i += 1;
            }
            b'+' => {
                if i + 1 < b.len() && b[i + 1] == b'=' {
                    toks.push(Tok::PlusEq);
                    i += 2;
                } else {
                    toks.push(Tok::Plus);
                    i += 1;
                }
            }
            b'-' => {
                if i + 1 < b.len() && b[i + 1] == b'=' {
                    toks.push(Tok::MinusEq);
                    i += 2;
                } else {
                    toks.push(Tok::Minus);
                    i += 1;
                }
            }
            b'*' => {
                if i + 1 < b.len() && b[i + 1] == b'=' {
                    toks.push(Tok::StarEq);
                    i += 2;
                } else {
                    toks.push(Tok::Star);
                    i += 1;
                }
            }
            b'/' => {
                if i + 2 < b.len() && b[i + 1] == b'/' && b[i + 2] == b'=' {
                    toks.push(Tok::AltEq);
                    i += 3;
                } else if i + 1 < b.len() && b[i + 1] == b'/' {
                    toks.push(Tok::Alt);
                    i += 2;
                } else if i + 1 < b.len() && b[i + 1] == b'=' {
                    toks.push(Tok::SlashEq);
                    i += 2;
                } else {
                    toks.push(Tok::Slash);
                    i += 1;
                }
            }
            b'%' => {
                if i + 1 < b.len() && b[i + 1] == b'=' {
                    toks.push(Tok::PercentEq);
                    i += 2;
                } else {
                    toks.push(Tok::Percent);
                    i += 1;
                }
            }
            b'=' => {
                if i + 1 < b.len() && b[i + 1] == b'=' {
                    toks.push(Tok::Eq);
                    i += 2;
                } else {
                    toks.push(Tok::Assign);
                    i += 1;
                }
            }
            b'!' => {
                if i + 1 < b.len() && b[i + 1] == b'=' {
                    toks.push(Tok::Ne);
                    i += 2;
                } else {
                    return Err("unexpected '!' in jq filter".into());
                }
            }
            b'<' => {
                if i + 1 < b.len() && b[i + 1] == b'=' {
                    toks.push(Tok::Le);
                    i += 2;
                } else {
                    toks.push(Tok::Lt);
                    i += 1;
                }
            }
            b'>' => {
                if i + 1 < b.len() && b[i + 1] == b'=' {
                    toks.push(Tok::Ge);
                    i += 2;
                } else {
                    toks.push(Tok::Gt);
                    i += 1;
                }
            }
            b'"' => {
                i += 1;
                let s = i;
                let mut has_interp = false;
                while i < b.len() {
                    if b[i] == b'\\' && i + 1 < b.len() {
                        if b[i + 1] == b'(' {
                            has_interp = true;
                            i += 2;
                            let mut depth = 1usize;
                            while i < b.len() && depth > 0 {
                                match b[i] {
                                    b'(' => depth += 1,
                                    b')' => depth -= 1,
                                    b'"' => {
                                        i += 1;
                                        while i < b.len() && b[i] != b'"' {
                                            if b[i] == b'\\' {
                                                i += 1;
                                            }
                                            i += 1;
                                        }
                                    }
                                    _ => {}
                                }
                                i += 1;
                            }
                            continue;
                        }
                        i += 2;
                        continue;
                    }
                    if b[i] == b'"' {
                        break;
                    }
                    i += 1;
                }
                if i >= b.len() {
                    return Err("unterminated string in jq filter".into());
                }
                let raw = &src[s..i];
                i += 1;
                if has_interp {
                    toks.push(Tok::RawInterpStr(raw.to_string()));
                } else {
                    toks.push(Tok::Str(unescape_jq_str(raw)?));
                }
            }
            b'$' => {
                i += 1;
                let s = i;
                while i < b.len() && (b[i].is_ascii_alphanumeric() || b[i] == b'_') {
                    i += 1;
                }
                toks.push(Tok::Var(src[s..i].to_string()));
            }
            b'@' => {
                i += 1;
                let s = i;
                while i < b.len() && (b[i].is_ascii_alphanumeric() || b[i] == b'_') {
                    i += 1;
                }
                toks.push(Tok::Format(src[s..i].to_string()));
            }
            b'0'..=b'9' => {
                let s = i;
                while i < b.len() && b[i].is_ascii_digit() {
                    i += 1;
                }
                if i < b.len() && b[i] == b'.' && i + 1 < b.len() && b[i + 1].is_ascii_digit() {
                    i += 1;
                    while i < b.len() && b[i].is_ascii_digit() {
                        i += 1;
                    }
                }
                if i < b.len() && matches!(b[i], b'e' | b'E') {
                    i += 1;
                    if i < b.len() && matches!(b[i], b'+' | b'-') {
                        i += 1;
                    }
                    while i < b.len() && b[i].is_ascii_digit() {
                        i += 1;
                    }
                }
                let n = src[s..i]
                    .parse::<f64>()
                    .map_err(|_| format!("invalid number '{}'", &src[s..i]))?;
                toks.push(Tok::Num(n));
            }
            c if c.is_ascii_alphabetic() || c == b'_' => {
                let s = i;
                while i < b.len() && (b[i].is_ascii_alphanumeric() || b[i] == b'_') {
                    i += 1;
                }
                toks.push(Tok::Ident(src[s..i].to_string()));
            }
            c => return Err(format!("unexpected character '{}' in jq filter", c as char)),
        }
    }
    toks.push(Tok::Eof);
    Ok(toks)
}

fn unescape_jq_str(raw: &str) -> Result<String, String> {
    let mut wrapped = String::with_capacity(raw.len() + 2);
    wrapped.push('"');
    wrapped.push_str(raw);
    wrapped.push('"');
    let mut p = JsonParser::new(wrapped.as_bytes());
    p.parse_string()
}

fn parse_interp_str(raw: &str) -> Result<Vec<StrPart>, String> {
    let b = raw.as_bytes();
    let mut parts = Vec::new();
    let mut i = 0;
    let mut lit_start = 0;
    while i < b.len() {
        if b[i] == b'\\' && i + 1 < b.len() {
            if b[i + 1] == b'(' {
                if i > lit_start {
                    parts.push(StrPart::Lit(unescape_jq_str(&raw[lit_start..i])?));
                }
                i += 2;
                let expr_start = i;
                let mut depth = 1usize;
                while i < b.len() && depth > 0 {
                    match b[i] {
                        b'(' => depth += 1,
                        b')' => {
                            depth -= 1;
                            if depth == 0 {
                                break;
                            }
                        }
                        b'"' => {
                            i += 1;
                            while i < b.len() && b[i] != b'"' {
                                if b[i] == b'\\' {
                                    i += 1;
                                }
                                i += 1;
                            }
                        }
                        _ => {}
                    }
                    i += 1;
                }
                let inner = &raw[expr_start..i];
                if i < b.len() && b[i] == b')' {
                    i += 1;
                }
                let expr = parse_jq_filter(inner)?;
                parts.push(StrPart::Interp(expr));
                lit_start = i;
                continue;
            }
            i += 2;
            continue;
        }
        i += 1;
    }
    if lit_start < b.len() {
        parts.push(StrPart::Lit(unescape_jq_str(&raw[lit_start..])?));
    }
    Ok(parts)
}

struct JqParser {
    toks: Vec<Tok>,
    pos: usize,
}

impl JqParser {
    fn peek(&self) -> &Tok {
        self.toks.get(self.pos).unwrap_or(&Tok::Eof)
    }

    fn next(&mut self) -> Tok {
        let t = self.peek().clone();
        if self.pos < self.toks.len() {
            self.pos += 1;
        }
        t
    }

    fn eat(&mut self, expected: &Tok) -> bool {
        if self.peek() == expected {
            self.pos += 1;
            true
        } else {
            false
        }
    }

    fn expect(&mut self, expected: &Tok, msg: &str) -> Result<(), String> {
        if self.eat(expected) {
            Ok(())
        } else {
            Err(format!("{msg}, got {:?}", self.peek()))
        }
    }

    fn parse_pipe(&mut self) -> Result<Expr, String> {
        // Optional `def name[(params)]: body; rest`
        if matches!(self.peek(), Tok::Ident(s) if s == "def") {
            self.next();
            let name = match self.next() {
                Tok::Ident(n) => n,
                other => return Err(format!("expected function name after def, got {other:?}")),
            };
            let mut params = Vec::new();
            if self.eat(&Tok::LParen) {
                if self.peek() != &Tok::RParen {
                    loop {
                        match self.next() {
                            Tok::Ident(p) | Tok::Var(p) => params.push(p),
                            other => return Err(format!("expected param name, got {other:?}")),
                        }
                        if !self.eat(&Tok::Semi) {
                            break;
                        }
                    }
                }
                self.expect(&Tok::RParen, "expected ')' after def params")?;
            }
            self.expect(&Tok::Colon, "expected ':' in def")?;
            let def_body = self.parse_pipe()?;
            self.expect(&Tok::Semi, "expected ';' after def body")?;
            let rest = self.parse_pipe()?;
            return Ok(Expr::Def {
                name,
                params,
                def_body: Box::new(def_body),
                rest: Box::new(rest),
            });
        }

        let mut lhs = self.parse_comma()?;
        // `expr as $var | body`
        if matches!(self.peek(), Tok::Ident(s) if s == "as") {
            self.next();
            let var = match self.next() {
                Tok::Var(v) => v,
                other => return Err(format!("expected $var after 'as', got {other:?}")),
            };
            self.expect(&Tok::Pipe, "expected '|' after 'as $var'")?;
            let body = self.parse_pipe()?;
            return Ok(Expr::As {
                src: Box::new(lhs),
                var,
                body: Box::new(body),
            });
        }
        if self.eat(&Tok::Pipe) {
            let rhs = self.parse_pipe()?;
            lhs = Expr::Pipe(Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }

    fn parse_comma(&mut self) -> Result<Expr, String> {
        let mut lhs = self.parse_assign()?;
        while self.eat(&Tok::Comma) {
            let rhs = self.parse_assign()?;
            lhs = Expr::Comma(Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }

    fn parse_assign(&mut self) -> Result<Expr, String> {
        let lhs = self.parse_alt()?;
        let op = match self.peek() {
            Tok::Assign => Some(JqAssignOp::Set),
            Tok::Update => Some(JqAssignOp::Update),
            Tok::PlusEq => Some(JqAssignOp::Add),
            Tok::MinusEq => Some(JqAssignOp::Sub),
            Tok::StarEq => Some(JqAssignOp::Mul),
            Tok::SlashEq => Some(JqAssignOp::Div),
            Tok::PercentEq => Some(JqAssignOp::Mod),
            Tok::AltEq => Some(JqAssignOp::Alt),
            _ => None,
        };
        if let Some(aop) = op {
            self.next();
            let rhs = self.parse_assign()?;
            return Ok(Expr::Assign(aop, Box::new(lhs), Box::new(rhs)));
        }
        Ok(lhs)
    }

    fn parse_alt(&mut self) -> Result<Expr, String> {
        let mut lhs = self.parse_or()?;
        while self.eat(&Tok::Alt) {
            let rhs = self.parse_or()?;
            lhs = Expr::Alt(Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }

    fn parse_or(&mut self) -> Result<Expr, String> {
        let mut lhs = self.parse_and()?;
        while matches!(self.peek(), Tok::Ident(s) if s == "or") {
            self.next();
            let rhs = self.parse_and()?;
            lhs = Expr::BinOp(JqBinOp::Or, Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }

    fn parse_and(&mut self) -> Result<Expr, String> {
        let mut lhs = self.parse_cmp()?;
        while matches!(self.peek(), Tok::Ident(s) if s == "and") {
            self.next();
            let rhs = self.parse_cmp()?;
            lhs = Expr::BinOp(JqBinOp::And, Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }

    fn parse_cmp(&mut self) -> Result<Expr, String> {
        let mut lhs = self.parse_add()?;
        loop {
            let op = match self.peek() {
                Tok::Eq => Some(JqBinOp::Eq),
                Tok::Ne => Some(JqBinOp::Ne),
                Tok::Lt => Some(JqBinOp::Lt),
                Tok::Le => Some(JqBinOp::Le),
                Tok::Gt => Some(JqBinOp::Gt),
                Tok::Ge => Some(JqBinOp::Ge),
                _ => None,
            };
            if let Some(bop) = op {
                self.next();
                let rhs = self.parse_add()?;
                lhs = Expr::BinOp(bop, Box::new(lhs), Box::new(rhs));
            } else {
                break;
            }
        }
        Ok(lhs)
    }

    fn parse_add(&mut self) -> Result<Expr, String> {
        let mut lhs = self.parse_mul()?;
        loop {
            match self.peek() {
                Tok::Plus => {
                    self.next();
                    let rhs = self.parse_mul()?;
                    lhs = Expr::BinOp(JqBinOp::Add, Box::new(lhs), Box::new(rhs));
                }
                Tok::Minus => {
                    self.next();
                    let rhs = self.parse_mul()?;
                    lhs = Expr::BinOp(JqBinOp::Sub, Box::new(lhs), Box::new(rhs));
                }
                _ => break,
            }
        }
        Ok(lhs)
    }

    fn parse_mul(&mut self) -> Result<Expr, String> {
        let mut lhs = self.parse_unary()?;
        loop {
            match self.peek() {
                Tok::Star => {
                    self.next();
                    let rhs = self.parse_unary()?;
                    lhs = Expr::BinOp(JqBinOp::Mul, Box::new(lhs), Box::new(rhs));
                }
                Tok::Slash => {
                    self.next();
                    let rhs = self.parse_unary()?;
                    lhs = Expr::BinOp(JqBinOp::Div, Box::new(lhs), Box::new(rhs));
                }
                Tok::Percent => {
                    self.next();
                    let rhs = self.parse_unary()?;
                    lhs = Expr::BinOp(JqBinOp::Mod, Box::new(lhs), Box::new(rhs));
                }
                _ => break,
            }
        }
        Ok(lhs)
    }

    fn parse_unary(&mut self) -> Result<Expr, String> {
        if self.eat(&Tok::Minus) {
            return Ok(Expr::Neg(Box::new(self.parse_unary()?)));
        }
        self.parse_postfix()
    }

    fn parse_postfix(&mut self) -> Result<Expr, String> {
        let mut expr = self.parse_primary()?;
        loop {
            match self.peek() {
                Tok::Dot => {
                    self.next();
                    match self.peek().clone() {
                        Tok::Ident(field) | Tok::Str(field) => {
                            self.next();
                            let opt = self.eat(&Tok::Question);
                            expr = Expr::Field(Box::new(expr), field, opt);
                        }
                        other => return Err(format!("expected field name after '.', got {other:?}")),
                    }
                }
                Tok::LBracket => {
                    self.next();
                    if self.eat(&Tok::RBracket) {
                        let opt = self.eat(&Tok::Question);
                        expr = Expr::Iter(Box::new(expr), opt);
                    } else if self.eat(&Tok::Colon) {
                        let end_e = if self.peek() == &Tok::RBracket {
                            None
                        } else {
                            Some(Box::new(self.parse_pipe()?))
                        };
                        self.expect(&Tok::RBracket, "expected ']' after slice")?;
                        let opt = self.eat(&Tok::Question);
                        expr = Expr::Slice(Box::new(expr), None, end_e, opt);
                    } else {
                        let first = self.parse_pipe()?;
                        if self.eat(&Tok::Colon) {
                            let end_e = if self.peek() == &Tok::RBracket {
                                None
                            } else {
                                Some(Box::new(self.parse_pipe()?))
                            };
                            self.expect(&Tok::RBracket, "expected ']' after slice")?;
                            let opt = self.eat(&Tok::Question);
                            expr = Expr::Slice(Box::new(expr), Some(Box::new(first)), end_e, opt);
                        } else {
                            self.expect(&Tok::RBracket, "expected ']' after index")?;
                            let opt = self.eat(&Tok::Question);
                            expr = Expr::Index(Box::new(expr), Box::new(first), opt);
                        }
                    }
                }
                Tok::Question => {
                    self.next();
                    expr = Expr::Try {
                        body: Box::new(expr),
                        catch: None,
                    };
                }
                _ => break,
            }
        }
        Ok(expr)
    }

    fn parse_primary(&mut self) -> Result<Expr, String> {
        match self.peek().clone() {
            Tok::DotDot => {
                self.next();
                Ok(Expr::Recurse)
            }
            Tok::Dot => {
                self.next();
                match self.peek().clone() {
                    Tok::Ident(field) | Tok::Str(field) => {
                        self.next();
                        let opt = self.eat(&Tok::Question);
                        Ok(Expr::Field(Box::new(Expr::Identity), field, opt))
                    }
                    _ => Ok(Expr::Identity),
                }
            }
            Tok::Num(n) => {
                self.next();
                Ok(Expr::Lit(JsonVal::Num(n)))
            }
            Tok::Str(s) => {
                self.next();
                Ok(Expr::Lit(JsonVal::Str(s)))
            }
            Tok::RawInterpStr(raw) => {
                self.next();
                Ok(Expr::StrInterp(parse_interp_str(&raw)?))
            }
            Tok::Var(v) => {
                self.next();
                Ok(Expr::Var(v))
            }
            Tok::Format(fmt) => {
                self.next();
                let str_arg = match self.peek().clone() {
                    Tok::Str(s) => {
                        self.next();
                        Some(Box::new(Expr::Lit(JsonVal::Str(s))))
                    }
                    Tok::RawInterpStr(raw) => {
                        self.next();
                        Some(Box::new(Expr::StrInterp(parse_interp_str(&raw)?)))
                    }
                    _ => None,
                };
                Ok(Expr::Format(fmt, str_arg))
            }
            Tok::LParen => {
                self.next();
                let e = self.parse_pipe()?;
                self.expect(&Tok::RParen, "expected ')'")?;
                Ok(e)
            }
            Tok::LBracket => {
                self.next();
                if self.eat(&Tok::RBracket) {
                    Ok(Expr::ArrayCtor(None))
                } else {
                    let e = self.parse_pipe()?;
                    self.expect(&Tok::RBracket, "expected ']'")?;
                    Ok(Expr::ArrayCtor(Some(Box::new(e))))
                }
            }
            Tok::LBrace => {
                self.next();
                let mut entries = Vec::new();
                if !self.eat(&Tok::RBrace) {
                    loop {
                        let (k, v) = match self.peek().clone() {
                            Tok::LParen => {
                                self.next();
                                let ke = self.parse_pipe()?;
                                self.expect(&Tok::RParen, "expected ')' in computed object key")?;
                                self.expect(&Tok::Colon, "expected ':' after computed key")?;
                                let ve = self.parse_assign()?;
                                (ObjKey::Expr(ke), ve)
                            }
                            Tok::Var(vn) => {
                                self.next();
                                if self.eat(&Tok::Colon) {
                                    let ve = self.parse_assign()?;
                                    (ObjKey::Lit(vn), ve)
                                } else {
                                    (ObjKey::Lit(vn.clone()), Expr::Var(vn))
                                }
                            }
                            Tok::Ident(id) => {
                                self.next();
                                if self.eat(&Tok::Colon) {
                                    let ve = self.parse_assign()?;
                                    (ObjKey::Lit(id), ve)
                                } else {
                                    (
                                        ObjKey::Lit(id.clone()),
                                        Expr::Field(Box::new(Expr::Identity), id, false),
                                    )
                                }
                            }
                            Tok::Str(s) => {
                                self.next();
                                if self.eat(&Tok::Colon) {
                                    let ve = self.parse_assign()?;
                                    (ObjKey::Lit(s), ve)
                                } else {
                                    (
                                        ObjKey::Lit(s.clone()),
                                        Expr::Field(Box::new(Expr::Identity), s, false),
                                    )
                                }
                            }
                            Tok::RawInterpStr(raw) => {
                                self.next();
                                let ke = Expr::StrInterp(parse_interp_str(&raw)?);
                                self.expect(&Tok::Colon, "expected ':' after string key")?;
                                let ve = self.parse_assign()?;
                                (ObjKey::Expr(ke), ve)
                            }
                            other => return Err(format!("invalid object key: {other:?}")),
                        };
                        entries.push((k, v));
                        if !self.eat(&Tok::Comma) {
                            break;
                        }
                        if self.peek() == &Tok::RBrace {
                            break;
                        }
                    }
                    self.expect(&Tok::RBrace, "expected '}'")?;
                }
                Ok(Expr::ObjCtor(entries))
            }
            Tok::Ident(ref id) if id == "null" => {
                self.next();
                Ok(Expr::Lit(JsonVal::Null))
            }
            Tok::Ident(ref id) if id == "true" => {
                self.next();
                Ok(Expr::Lit(JsonVal::Bool(true)))
            }
            Tok::Ident(ref id) if id == "false" => {
                self.next();
                Ok(Expr::Lit(JsonVal::Bool(false)))
            }
            Tok::Ident(ref id) if id == "if" => {
                self.next();
                let mut branches = Vec::new();
                let cond = self.parse_pipe()?;
                self.expect_ident("then")?;
                let then_e = self.parse_pipe()?;
                branches.push((cond, then_e));
                while matches!(self.peek(), Tok::Ident(s) if s == "elif") {
                    self.next();
                    let c = self.parse_pipe()?;
                    self.expect_ident("then")?;
                    let t = self.parse_pipe()?;
                    branches.push((c, t));
                }
                let else_e = if matches!(self.peek(), Tok::Ident(s) if s == "else") {
                    self.next();
                    self.parse_pipe()?
                } else {
                    Expr::Identity
                };
                self.expect_ident("end")?;
                Ok(Expr::If {
                    branches,
                    else_branch: Box::new(else_e),
                })
            }
            Tok::Ident(ref id) if id == "try" => {
                self.next();
                let body = self.parse_postfix()?;
                let catch = if matches!(self.peek(), Tok::Ident(s) if s == "catch") {
                    self.next();
                    Some(Box::new(self.parse_postfix()?))
                } else {
                    None
                };
                Ok(Expr::Try {
                    body: Box::new(body),
                    catch,
                })
            }
            Tok::Ident(ref id) if id == "reduce" => {
                self.next();
                let src = self.parse_assign()?;
                self.expect_ident("as")?;
                let var = match self.next() {
                    Tok::Var(v) => v,
                    other => return Err(format!("expected $var in reduce, got {other:?}")),
                };
                self.expect(&Tok::LParen, "expected '(' in reduce")?;
                let init = self.parse_pipe()?;
                self.expect(&Tok::Semi, "expected ';' in reduce")?;
                let update = self.parse_pipe()?;
                self.expect(&Tok::RParen, "expected ')' in reduce")?;
                Ok(Expr::Reduce {
                    src: Box::new(src),
                    var,
                    init: Box::new(init),
                    update: Box::new(update),
                })
            }
            Tok::Ident(ref id) if id == "foreach" => {
                self.next();
                let src = self.parse_assign()?;
                self.expect_ident("as")?;
                let var = match self.next() {
                    Tok::Var(v) => v,
                    other => return Err(format!("expected $var in foreach, got {other:?}")),
                };
                self.expect(&Tok::LParen, "expected '(' in foreach")?;
                let init = self.parse_pipe()?;
                self.expect(&Tok::Semi, "expected ';' in foreach")?;
                let update = self.parse_pipe()?;
                let extract = if self.eat(&Tok::Semi) {
                    Some(Box::new(self.parse_pipe()?))
                } else {
                    None
                };
                self.expect(&Tok::RParen, "expected ')' in foreach")?;
                Ok(Expr::Foreach {
                    src: Box::new(src),
                    var,
                    init: Box::new(init),
                    update: Box::new(update),
                    extract,
                })
            }
            Tok::Ident(name) => {
                self.next();
                let mut args = Vec::new();
                if self.eat(&Tok::LParen) {
                    if self.peek() != &Tok::RParen {
                        loop {
                            args.push(self.parse_pipe()?);
                            if !self.eat(&Tok::Semi) {
                                break;
                            }
                        }
                    }
                    self.expect(&Tok::RParen, "expected ')' after call args")?;
                }
                Ok(Expr::Call(name, args))
            }
            other => Err(format!("unexpected token {other:?} in jq filter")),
        }
    }

    fn expect_ident(&mut self, kw: &str) -> Result<(), String> {
        match self.next() {
            Tok::Ident(ref s) if s == kw => Ok(()),
            other => Err(format!("expected '{kw}', got {other:?}")),
        }
    }
}

fn parse_jq_filter(src: &str) -> Result<Expr, String> {
    let toks = lex_jq(src)?;
    let mut p = JqParser { toks, pos: 0 };
    let expr = p.parse_pipe()?;
    if p.peek() != &Tok::Eof {
        return Err(format!("unexpected trailing token {:?}", p.peek()));
    }
    Ok(expr)
}

// ────────────────────────────────────────────────────────────────────────────
// jq Stream Evaluator
// ────────────────────────────────────────────────────────────────────────────

#[derive(Clone)]
struct UserDef {
    params: Vec<String>,
    body: Expr,
}

#[derive(Clone)]
struct JqEnv {
    vars: HashMap<String, JsonVal>,
    defs: HashMap<(String, usize), UserDef>,
    filter_args: HashMap<String, Expr>,
}

fn eval_jq(expr: &Expr, input: &JsonVal, env: &JqEnv) -> Result<Vec<JsonVal>, String> {
    match expr {
        Expr::Identity => Ok(vec![input.clone()]),
        Expr::Recurse => {
            let mut out = Vec::new();
            collect_recurse(input, &mut out);
            Ok(out)
        }
        Expr::Lit(v) => Ok(vec![v.clone()]),
        Expr::StrInterp(parts) => {
            let mut acc = vec![String::new()];
            for part in parts {
                match part {
                    StrPart::Lit(s) => {
                        for a in &mut acc {
                            a.push_str(s);
                        }
                    }
                    StrPart::Interp(e) => {
                        let vals = eval_jq(e, input, env)?;
                        let mut next = Vec::with_capacity(acc.len() * vals.len().max(1));
                        for a in &acc {
                            for v in &vals {
                                let mut s = a.clone();
                                s.push_str(&val_to_raw_string(v));
                                next.push(s);
                            }
                        }
                        acc = next;
                    }
                }
            }
            Ok(acc.into_iter().map(JsonVal::Str).collect())
        }
        Expr::Var(name) => {
            if let Some(v) = env.vars.get(name) {
                Ok(vec![v.clone()])
            } else {
                Err(format!("${name} is not defined"))
            }
        }
        Expr::Format(fmt, str_expr) => {
            if let Some(se) = str_expr {
                let mut out = Vec::new();
                match se.as_ref() {
                    Expr::StrInterp(parts) => {
                        let mut acc = vec![String::new()];
                        for part in parts {
                            match part {
                                StrPart::Lit(s) => {
                                    for a in &mut acc {
                                        a.push_str(s);
                                    }
                                }
                                StrPart::Interp(e) => {
                                    let vals = eval_jq(e, input, env)?;
                                    let mut next = Vec::new();
                                    for a in &acc {
                                        for v in &vals {
                                            let mut s = a.clone();
                                            s.push_str(&apply_format(fmt, v)?);
                                            next.push(s);
                                        }
                                    }
                                    acc = next;
                                }
                            }
                        }
                        for s in acc {
                            out.push(JsonVal::Str(s));
                        }
                    }
                    other => {
                        for v in eval_jq(other, input, env)? {
                            out.push(JsonVal::Str(apply_format(fmt, &v)?));
                        }
                    }
                }
                Ok(out)
            } else {
                Ok(vec![JsonVal::Str(apply_format(fmt, input)?)])
            }
        }
        Expr::Pipe(a, b) => {
            let mids = eval_jq(a, input, env)?;
            let mut out = Vec::with_capacity(mids.len());
            for m in mids {
                out.extend(eval_jq(b, &m, env)?);
            }
            Ok(out)
        }
        Expr::Comma(a, b) => {
            let mut out = eval_jq(a, input, env)?;
            out.extend(eval_jq(b, input, env)?);
            Ok(out)
        }
        Expr::As { src, var, body } => {
            let vals = eval_jq(src, input, env)?;
            let mut out = Vec::new();
            for v in vals {
                let mut e2 = env.clone();
                e2.vars.insert(var.clone(), v);
                out.extend(eval_jq(body, input, &e2)?);
            }
            Ok(out)
        }
        Expr::Def {
            name,
            params,
            def_body,
            rest,
        } => {
            let mut e2 = env.clone();
            e2.defs.insert(
                (name.clone(), params.len()),
                UserDef {
                    params: params.clone(),
                    body: (**def_body).clone(),
                },
            );
            eval_jq(rest, input, &e2)
        }
        Expr::Reduce {
            src,
            var,
            init,
            update,
        } => {
            let mut acc = eval_jq(init, input, env)?
                .into_iter()
                .last()
                .unwrap_or(JsonVal::Null);
            let items = eval_jq(src, input, env)?;
            for item in items {
                let mut e2 = env.clone();
                e2.vars.insert(var.clone(), item);
                acc = eval_jq(update, &acc, &e2)?
                    .into_iter()
                    .last()
                    .unwrap_or(JsonVal::Null);
            }
            Ok(vec![acc])
        }
        Expr::Foreach {
            src,
            var,
            init,
            update,
            extract,
        } => {
            let mut acc = eval_jq(init, input, env)?
                .into_iter()
                .last()
                .unwrap_or(JsonVal::Null);
            let items = eval_jq(src, input, env)?;
            let mut out = Vec::new();
            for item in items {
                let mut e2 = env.clone();
                e2.vars.insert(var.clone(), item);
                acc = eval_jq(update, &acc, &e2)?
                    .into_iter()
                    .last()
                    .unwrap_or(JsonVal::Null);
                if let Some(ex) = extract {
                    out.extend(eval_jq(ex, &acc, &e2)?);
                } else {
                    out.push(acc.clone());
                }
            }
            Ok(out)
        }
        Expr::If {
            branches,
            else_branch,
        } => {
            for (cond, body) in branches {
                let cvals = eval_jq(cond, input, env)?;
                if let Some(cv) = cvals.first() {
                    if cv.is_truthy() {
                        return eval_jq(body, input, env);
                    }
                }
            }
            eval_jq(else_branch, input, env)
        }
        Expr::Try { body, catch } => match eval_jq(body, input, env) {
            Ok(v) => Ok(v),
            Err(e) => match catch {
                Some(c) => eval_jq(c, &JsonVal::Str(e), env),
                None => Ok(Vec::new()),
            },
        },
        Expr::Field(base, field, opt) => {
            let bases = eval_jq(base, input, env)?;
            let mut out = Vec::with_capacity(bases.len());
            for b in bases {
                match b {
                    JsonVal::Obj(_) => {
                        out.push(b.obj_get(field).cloned().unwrap_or(JsonVal::Null));
                    }
                    JsonVal::Null => out.push(JsonVal::Null),
                    _ if *opt => {}
                    other => {
                        return Err(format!(
                            "Cannot index {} with string \"{field}\"",
                            other.type_name()
                        ))
                    }
                }
            }
            Ok(out)
        }
        Expr::Index(base, idx_e, opt) => {
            let bases = eval_jq(base, input, env)?;
            let idxs = eval_jq(idx_e, input, env)?;
            let mut out = Vec::new();
            for b in &bases {
                for idx in &idxs {
                    match (b, idx) {
                        (JsonVal::Arr(arr), JsonVal::Num(n)) => {
                            let i = *n as i64;
                            let pos = if i < 0 { arr.len() as i64 + i } else { i };
                            if pos >= 0 && (pos as usize) < arr.len() {
                                out.push(arr[pos as usize].clone());
                            } else {
                                out.push(JsonVal::Null);
                            }
                        }
                        (JsonVal::Obj(_), JsonVal::Str(k)) => {
                            out.push(b.obj_get(k).cloned().unwrap_or(JsonVal::Null));
                        }
                        (JsonVal::Null, _) => out.push(JsonVal::Null),
                        _ if *opt => {}
                        _ => {
                            return Err(format!(
                                "Cannot index {} with {}",
                                b.type_name(),
                                idx.type_name()
                            ))
                        }
                    }
                }
            }
            Ok(out)
        }
        Expr::Slice(base, s_e, e_e, opt) => {
            let bases = eval_jq(base, input, env)?;
            let s_val = match s_e {
                Some(e) => eval_jq(e, input, env)?.into_iter().next(),
                None => None,
            };
            let e_val = match e_e {
                Some(e) => eval_jq(e, input, env)?.into_iter().next(),
                None => None,
            };
            let mut out = Vec::new();
            for b in bases {
                match b {
                    JsonVal::Arr(arr) => {
                        let (lo, hi) = resolve_slice_bounds(arr.len(), s_val.as_ref(), e_val.as_ref());
                        out.push(JsonVal::Arr(arr[lo..hi].to_vec()));
                    }
                    JsonVal::Str(s) => {
                        let chars: Vec<char> = s.chars().collect();
                        let (lo, hi) = resolve_slice_bounds(chars.len(), s_val.as_ref(), e_val.as_ref());
                        out.push(JsonVal::Str(chars[lo..hi].iter().collect()));
                    }
                    JsonVal::Null => out.push(JsonVal::Null),
                    _ if *opt => {}
                    other => return Err(format!("Cannot slice {}", other.type_name())),
                }
            }
            Ok(out)
        }
        Expr::Iter(base, opt) => {
            let bases = eval_jq(base, input, env)?;
            let mut out = Vec::new();
            for b in bases {
                match b {
                    JsonVal::Arr(arr) => out.extend(arr),
                    JsonVal::Obj(pairs) => out.extend(pairs.into_iter().map(|(_, v)| v)),
                    _ if *opt => {}
                    other => return Err(format!("Cannot iterate over {}", other.type_name())),
                }
            }
            Ok(out)
        }
        Expr::ArrayCtor(inner) => match inner {
            None => Ok(vec![JsonVal::Arr(Vec::new())]),
            Some(e) => Ok(vec![JsonVal::Arr(eval_jq(e, input, env)?)]),
        },
        Expr::ObjCtor(entries) => {
            let mut acc: Vec<Vec<(String, JsonVal)>> = vec![Vec::new()];
            for (k_spec, v_expr) in entries {
                let keys: Vec<String> = match k_spec {
                    ObjKey::Lit(s) => vec![s.clone()],
                    ObjKey::Expr(ke) => eval_jq(ke, input, env)?
                        .into_iter()
                        .map(|v| match v {
                            JsonVal::Str(s) => Ok(s),
                            other => Err(format!("Cannot use {} as object key", other.type_name())),
                        })
                        .collect::<Result<Vec<_>, _>>()?,
                };
                let vals = eval_jq(v_expr, input, env)?;
                let mut next = Vec::with_capacity(acc.len() * keys.len().max(1) * vals.len().max(1));
                for cur in &acc {
                    for k in &keys {
                        for v in &vals {
                            let mut obj = cur.clone();
                            if let Some((_, ex)) = obj.iter_mut().find(|(ek, _)| ek == k) {
                                *ex = v.clone();
                            } else {
                                obj.push((k.clone(), v.clone()));
                            }
                            next.push(obj);
                        }
                    }
                }
                acc = next;
            }
            Ok(acc.into_iter().map(JsonVal::Obj).collect())
        }
        Expr::Neg(a) => {
            let mut out = Vec::new();
            for v in eval_jq(a, input, env)? {
                match v {
                    JsonVal::Num(n) => out.push(JsonVal::Num(-n)),
                    other => return Err(format!("{} cannot be negated", other.type_name())),
                }
            }
            Ok(out)
        }
        Expr::Alt(a, b) => {
            let lhs: Vec<JsonVal> = eval_jq(a, input, env)?
                .into_iter()
                .filter(|v| v.is_truthy())
                .collect();
            if !lhs.is_empty() {
                Ok(lhs)
            } else {
                eval_jq(b, input, env)
            }
        }
        Expr::BinOp(op, a, b) => {
            let ls = eval_jq(a, input, env)?;
            let rs = eval_jq(b, input, env)?;
            let mut out = Vec::with_capacity(ls.len() * rs.len().max(1));
            for l in &ls {
                for r in &rs {
                    out.push(eval_binop(*op, l, r)?);
                }
            }
            Ok(out)
        }
        Expr::Assign(op, path_e, rhs_e) => {
            let mut root = input.clone();
            apply_jq_assign(&mut root, path_e, *op, rhs_e, input, env)?;
            Ok(vec![root])
        }
        Expr::Call(name, args) => eval_call(name, args, input, env),
    }
}

fn resolve_slice_bounds(
    len: usize,
    start: Option<&JsonVal>,
    end: Option<&JsonVal>,
) -> (usize, usize) {
    let clamp = |v: Option<&JsonVal>, default: usize| -> usize {
        match v {
            None | Some(JsonVal::Null) => default,
            Some(JsonVal::Num(n)) => {
                let mut i = n.floor() as i64;
                if i < 0 {
                    i += len as i64;
                }
                i.clamp(0, len as i64) as usize
            }
            _ => default,
        }
    };
    let lo = clamp(start, 0);
    let hi = clamp(end, len).max(lo);
    (lo, hi)
}

fn eval_binop(op: JqBinOp, l: &JsonVal, r: &JsonVal) -> Result<JsonVal, String> {
    match op {
        JqBinOp::Or => Ok(JsonVal::Bool(l.is_truthy() || r.is_truthy())),
        JqBinOp::And => Ok(JsonVal::Bool(l.is_truthy() && r.is_truthy())),
        JqBinOp::Eq => Ok(JsonVal::Bool(l.jq_eq(r))),
        JqBinOp::Ne => Ok(JsonVal::Bool(!l.jq_eq(r))),
        JqBinOp::Lt => Ok(JsonVal::Bool(l.jq_cmp(r) == Ordering::Less)),
        JqBinOp::Le => Ok(JsonVal::Bool(l.jq_cmp(r) != Ordering::Greater)),
        JqBinOp::Gt => Ok(JsonVal::Bool(l.jq_cmp(r) == Ordering::Greater)),
        JqBinOp::Ge => Ok(JsonVal::Bool(l.jq_cmp(r) != Ordering::Less)),
        JqBinOp::Add => jq_add(l, r),
        JqBinOp::Sub => jq_sub(l, r),
        JqBinOp::Mul => jq_mul(l, r),
        JqBinOp::Div => jq_div(l, r),
        JqBinOp::Mod => match (l, r) {
            (JsonVal::Num(a), JsonVal::Num(b)) => {
                if *b == 0.0 {
                    Err("number cannot be divided (remainder) by zero".into())
                } else {
                    Ok(JsonVal::Num(((*a as i64) % (*b as i64)) as f64))
                }
            }
            _ => Err(format!("{} and {} cannot be divided (remainder)", l.type_name(), r.type_name())),
        },
    }
}

fn jq_add(l: &JsonVal, r: &JsonVal) -> Result<JsonVal, String> {
    match (l, r) {
        (JsonVal::Null, x) | (x, JsonVal::Null) => Ok(x.clone()),
        (JsonVal::Num(a), JsonVal::Num(b)) => Ok(JsonVal::Num(a + b)),
        (JsonVal::Str(a), JsonVal::Str(b)) => Ok(JsonVal::Str(format!("{a}{b}"))),
        (JsonVal::Arr(a), JsonVal::Arr(b)) => {
            let mut out = a.clone();
            out.extend_from_slice(b);
            Ok(JsonVal::Arr(out))
        }
        (JsonVal::Obj(a), JsonVal::Obj(b)) => {
            let mut out = JsonVal::Obj(a.clone());
            for (k, v) in b {
                out.obj_set(k.clone(), v.clone());
            }
            Ok(out)
        }
        _ => Err(format!("{} and {} cannot be added", l.type_name(), r.type_name())),
    }
}

fn jq_sub(l: &JsonVal, r: &JsonVal) -> Result<JsonVal, String> {
    match (l, r) {
        (JsonVal::Num(a), JsonVal::Num(b)) => Ok(JsonVal::Num(a - b)),
        (JsonVal::Arr(a), JsonVal::Arr(b)) => {
            let out = a
                .iter()
                .filter(|x| !b.iter().any(|y| x.jq_eq(y)))
                .cloned()
                .collect();
            Ok(JsonVal::Arr(out))
        }
        _ => Err(format!("{} and {} cannot be subtracted", l.type_name(), r.type_name())),
    }
}

fn jq_mul(l: &JsonVal, r: &JsonVal) -> Result<JsonVal, String> {
    match (l, r) {
        (JsonVal::Num(a), JsonVal::Num(b)) => Ok(JsonVal::Num(a * b)),
        (JsonVal::Str(s), JsonVal::Num(n)) | (JsonVal::Num(n), JsonVal::Str(s)) => {
            if *n <= 0.0 {
                Ok(JsonVal::Null)
            } else {
                Ok(JsonVal::Str(s.repeat(*n as usize)))
            }
        }
        (JsonVal::Obj(a), JsonVal::Obj(b)) => {
            let mut out = JsonVal::Obj(a.clone());
            for (k, v) in b {
                if let (Some(JsonVal::Obj(_)), JsonVal::Obj(_)) = (out.obj_get(k), v) {
                    let prev = out.obj_get(k).unwrap().clone();
                    let merged = jq_mul(&prev, v)?;
                    out.obj_set(k.clone(), merged);
                } else {
                    out.obj_set(k.clone(), v.clone());
                }
            }
            Ok(out)
        }
        _ => Err(format!("{} and {} cannot be multiplied", l.type_name(), r.type_name())),
    }
}

fn jq_div(l: &JsonVal, r: &JsonVal) -> Result<JsonVal, String> {
    match (l, r) {
        (JsonVal::Num(a), JsonVal::Num(b)) => {
            if *b == 0.0 {
                Err("number cannot be divided by zero".into())
            } else {
                Ok(JsonVal::Num(a / b))
            }
        }
        (JsonVal::Str(a), JsonVal::Str(b)) => {
            let parts = if b.is_empty() {
                a.chars().map(|c| JsonVal::Str(c.to_string())).collect()
            } else {
                a.split(b.as_str())
                    .map(|p| JsonVal::Str(p.to_string()))
                    .collect()
            };
            Ok(JsonVal::Arr(parts))
        }
        _ => Err(format!("{} and {} cannot be divided", l.type_name(), r.type_name())),
    }
}

#[derive(Clone, Debug)]
enum PathSeg {
    Key(String),
    Idx(usize),
}

fn collect_paths_for_expr(
    path_e: &Expr,
    val: &JsonVal,
    env: &JqEnv,
    prefix: &mut Vec<PathSeg>,
    out: &mut Vec<Vec<PathSeg>>,
) -> Result<(), String> {
    match path_e {
        Expr::Identity => {
            out.push(prefix.clone());
            Ok(())
        }
        Expr::Comma(a, b) => {
            collect_paths_for_expr(a, val, env, prefix, out)?;
            collect_paths_for_expr(b, val, env, prefix, out)
        }
        Expr::Field(base, k, _) => {
            let mut bases = Vec::new();
            collect_paths_for_expr(base, val, env, prefix, &mut bases)?;
            for mut bp in bases {
                bp.push(PathSeg::Key(k.clone()));
                out.push(bp);
            }
            Ok(())
        }
        Expr::Index(base, idx_e, _) => {
            let mut bases = Vec::new();
            collect_paths_for_expr(base, val, env, prefix, &mut bases)?;
            let idxs = eval_jq(idx_e, val, env)?;
            for bp in bases {
                let target = get_by_segs(val, &bp);
                for idx in &idxs {
                    let mut np = bp.clone();
                    match idx {
                        JsonVal::Str(k) => {
                            np.push(PathSeg::Key(k.clone()));
                            out.push(np);
                        }
                        JsonVal::Num(n) => {
                            let len = match target {
                                Some(JsonVal::Arr(a)) => a.len(),
                                _ => 0,
                            };
                            let i = *n as i64;
                            let pos = if i < 0 { (len as i64 + i).max(0) as usize } else { i as usize };
                            np.push(PathSeg::Idx(pos));
                            out.push(np);
                        }
                        _ => {}
                    }
                }
            }
            Ok(())
        }
        Expr::Iter(base, _) => {
            let mut bases = Vec::new();
            collect_paths_for_expr(base, val, env, prefix, &mut bases)?;
            for bp in bases {
                match get_by_segs(val, &bp) {
                    Some(JsonVal::Arr(arr)) => {
                        for i in 0..arr.len() {
                            let mut np = bp.clone();
                            np.push(PathSeg::Idx(i));
                            out.push(np);
                        }
                    }
                    Some(JsonVal::Obj(pairs)) => {
                        for (k, _) in pairs {
                            let mut np = bp.clone();
                            np.push(PathSeg::Key(k.clone()));
                            out.push(np);
                        }
                    }
                    _ => {}
                }
            }
            Ok(())
        }
        Expr::Pipe(a, b) => {
            let mut bases = Vec::new();
            collect_paths_for_expr(a, val, env, prefix, &mut bases)?;
            for mut bp in bases {
                if let Some(sub) = get_by_segs(val, &bp) {
                    collect_paths_for_expr(b, sub, env, &mut bp, out)?;
                }
            }
            Ok(())
        }
        Expr::Call(name, args) if name == "select" && args.len() == 1 => {
            if eval_jq(&args[0], val, env)?
                .first()
                .map(|v| v.is_truthy())
                .unwrap_or(false)
            {
                out.push(prefix.clone());
            }
            Ok(())
        }
        _ => Err("unsupported path expression in assignment/del".into()),
    }
}

fn get_by_segs<'a>(mut cur: &'a JsonVal, segs: &[PathSeg]) -> Option<&'a JsonVal> {
    for s in segs {
        cur = match (cur, s) {
            (JsonVal::Obj(_), PathSeg::Key(k)) => cur.obj_get(k)?,
            (JsonVal::Arr(a), PathSeg::Idx(i)) => a.get(*i)?,
            _ => return None,
        };
    }
    Some(cur)
}

fn set_by_segs(cur: &mut JsonVal, segs: &[PathSeg], new_val: JsonVal) {
    if segs.is_empty() {
        *cur = new_val;
        return;
    }
    match &segs[0] {
        PathSeg::Key(k) => {
            if matches!(cur, JsonVal::Null) {
                *cur = JsonVal::Obj(Vec::new());
            }
            if let JsonVal::Obj(pairs) = cur {
                if segs.len() == 1 {
                    if let Some((_, v)) = pairs.iter_mut().find(|(ek, _)| ek == k) {
                        *v = new_val;
                    } else {
                        pairs.push((k.clone(), new_val));
                    }
                } else {
                    if !pairs.iter().any(|(ek, _)| ek == k) {
                        pairs.push((k.clone(), JsonVal::Null));
                    }
                    let (_, sub) = pairs.iter_mut().find(|(ek, _)| ek == k).unwrap();
                    set_by_segs(sub, &segs[1..], new_val);
                }
            }
        }
        PathSeg::Idx(idx) => {
            if matches!(cur, JsonVal::Null) {
                *cur = JsonVal::Arr(Vec::new());
            }
            if let JsonVal::Arr(arr) = cur {
                while arr.len() <= *idx {
                    arr.push(JsonVal::Null);
                }
                if segs.len() == 1 {
                    arr[*idx] = new_val;
                } else {
                    set_by_segs(&mut arr[*idx], &segs[1..], new_val);
                }
            }
        }
    }
}

fn del_by_segs(cur: &mut JsonVal, segs: &[PathSeg]) {
    if segs.is_empty() {
        *cur = JsonVal::Null;
        return;
    }
    if segs.len() == 1 {
        match &segs[0] {
            PathSeg::Key(k) => cur.obj_del(k),
            PathSeg::Idx(idx) => {
                if let JsonVal::Arr(arr) = cur {
                    if *idx < arr.len() {
                        arr.remove(*idx);
                    }
                }
            }
        }
        return;
    }
    match &segs[0] {
        PathSeg::Key(k) => {
            if let JsonVal::Obj(pairs) = cur {
                if let Some((_, sub)) = pairs.iter_mut().find(|(ek, _)| ek == k) {
                    del_by_segs(sub, &segs[1..]);
                }
            }
        }
        PathSeg::Idx(idx) => {
            if let JsonVal::Arr(arr) = cur {
                if let Some(sub) = arr.get_mut(*idx) {
                    del_by_segs(sub, &segs[1..]);
                }
            }
        }
    }
}

fn apply_jq_assign(
    root: &mut JsonVal,
    path_e: &Expr,
    op: JqAssignOp,
    rhs_e: &Expr,
    orig_input: &JsonVal,
    env: &JqEnv,
) -> Result<(), String> {
    let mut paths = Vec::new();
    let mut prefix = Vec::new();
    collect_paths_for_expr(path_e, root, env, &mut prefix, &mut paths)?;
    for p in paths {
        let cur = get_by_segs(root, &p).cloned().unwrap_or(JsonVal::Null);
        let new_v = match op {
            JqAssignOp::Set => eval_jq(rhs_e, orig_input, env)?
                .into_iter()
                .next()
                .unwrap_or(JsonVal::Null),
            JqAssignOp::Update => {
                let res = eval_jq(rhs_e, &cur, env)?;
                if res.is_empty() {
                    del_by_segs(root, &p);
                    continue;
                }
                res.into_iter().next().unwrap()
            }
            JqAssignOp::Alt => {
                if cur.is_truthy() {
                    cur
                } else {
                    eval_jq(rhs_e, orig_input, env)?
                        .into_iter()
                        .next()
                        .unwrap_or(JsonVal::Null)
                }
            }
            JqAssignOp::Add | JqAssignOp::Sub | JqAssignOp::Mul | JqAssignOp::Div | JqAssignOp::Mod => {
                let rv = eval_jq(rhs_e, orig_input, env)?
                    .into_iter()
                    .next()
                    .unwrap_or(JsonVal::Null);
                let bop = match op {
                    JqAssignOp::Add => JqBinOp::Add,
                    JqAssignOp::Sub => JqBinOp::Sub,
                    JqAssignOp::Mul => JqBinOp::Mul,
                    JqAssignOp::Div => JqBinOp::Div,
                    JqAssignOp::Mod => JqBinOp::Mod,
                    _ => unreachable!(),
                };
                eval_binop(bop, &cur, &rv)?
            }
        };
        set_by_segs(root, &p, new_v);
    }
    Ok(())
}

// ────────────────────────────────────────────────────────────────────────────
// Builtin Function Library (65+ jq 1.7 Builtins)
// ────────────────────────────────────────────────────────────────────────────

fn eval_call(name: &str, args: &[Expr], input: &JsonVal, env: &JqEnv) -> Result<Vec<JsonVal>, String> {
    // Check bound filter parameter first (for `def f(x): ...`)
    if args.is_empty() {
        if let Some(bound) = env.filter_args.get(name) {
            return eval_jq(bound, input, env);
        }
    }
    // Check user-defined functions `def name(params): body`
    if let Some(ud) = env.defs.get(&(name.to_string(), args.len())).cloned() {
        let mut e2 = env.clone();
        for (p, a) in ud.params.iter().zip(args.iter()) {
            e2.filter_args.insert(p.clone(), a.clone());
        }
        return eval_jq(&ud.body, input, &e2);
    }

    match (name, args.len()) {
        ("empty", 0) => Ok(Vec::new()),
        ("not", 0) => Ok(vec![JsonVal::Bool(!input.is_truthy())]),
        ("type", 0) => Ok(vec![JsonVal::Str(input.type_name().to_string())]),
        ("nulls", 0) => Ok(if matches!(input, JsonVal::Null) { vec![input.clone()] } else { vec![] }),
        ("booleans", 0) => Ok(if matches!(input, JsonVal::Bool(_)) { vec![input.clone()] } else { vec![] }),
        ("numbers", 0) => Ok(if matches!(input, JsonVal::Num(_)) { vec![input.clone()] } else { vec![] }),
        ("strings", 0) => Ok(if matches!(input, JsonVal::Str(_)) { vec![input.clone()] } else { vec![] }),
        ("arrays", 0) => Ok(if matches!(input, JsonVal::Arr(_)) { vec![input.clone()] } else { vec![] }),
        ("objects", 0) => Ok(if matches!(input, JsonVal::Obj(_)) { vec![input.clone()] } else { vec![] }),
        ("iterables", 0) => Ok(if matches!(input, JsonVal::Arr(_) | JsonVal::Obj(_)) { vec![input.clone()] } else { vec![] }),
        ("scalars", 0) => Ok(if !matches!(input, JsonVal::Arr(_) | JsonVal::Obj(_)) { vec![input.clone()] } else { vec![] }),
        ("values", 0) => Ok(if !matches!(input, JsonVal::Null) { vec![input.clone()] } else { vec![] }),
        ("length", 0) => {
            let n = match input {
                JsonVal::Null => 0.0,
                JsonVal::Str(s) => s.chars().count() as f64,
                JsonVal::Arr(a) => a.len() as f64,
                JsonVal::Obj(o) => o.len() as f64,
                JsonVal::Num(n) => n.abs(),
                JsonVal::Bool(_) => return Err("boolean has no length".into()),
            };
            Ok(vec![JsonVal::Num(n)])
        }
        ("utf8bytelength", 0) => match input {
            JsonVal::Str(s) => Ok(vec![JsonVal::Num(s.len() as f64)]),
            other => Err(format!("{} only strings have UTF-8 byte length", other.type_name())),
        },
        ("keys", 0) | ("keys_unsorted", 0) => match input {
            JsonVal::Obj(pairs) => {
                let mut ks: Vec<String> = pairs.iter().map(|(k, _)| k.clone()).collect();
                if name == "keys" {
                    ks.sort();
                }
                Ok(vec![JsonVal::Arr(ks.into_iter().map(JsonVal::Str).collect())])
            }
            JsonVal::Arr(arr) => Ok(vec![JsonVal::Arr(
                (0..arr.len()).map(|i| JsonVal::Num(i as f64)).collect(),
            )]),
            other => Err(format!("{} has no keys", other.type_name())),
        },
        ("has", 1) => {
            let ks = eval_jq(&args[0], input, env)?;
            let mut out = Vec::new();
            for k in ks {
                let res = match (input, &k) {
                    (JsonVal::Obj(_), JsonVal::Str(s)) => input.obj_get(s).is_some(),
                    (JsonVal::Arr(a), JsonVal::Num(n)) => *n >= 0.0 && (*n as usize) < a.len(),
                    _ => false,
                };
                out.push(JsonVal::Bool(res));
            }
            Ok(out)
        }
        ("in", 1) => {
            let containers = eval_jq(&args[0], input, env)?;
            let mut out = Vec::new();
            for c in containers {
                let res = match (&c, input) {
                    (JsonVal::Obj(_), JsonVal::Str(s)) => c.obj_get(s).is_some(),
                    (JsonVal::Arr(a), JsonVal::Num(n)) => *n >= 0.0 && (*n as usize) < a.len(),
                    _ => false,
                };
                out.push(JsonVal::Bool(res));
            }
            Ok(out)
        }
        ("contains", 1) => {
            let bs = eval_jq(&args[0], input, env)?;
            Ok(bs.iter().map(|b| JsonVal::Bool(input.jq_contains(b))).collect())
        }
        ("inside", 1) => {
            let bs = eval_jq(&args[0], input, env)?;
            Ok(bs.iter().map(|b| JsonVal::Bool(b.jq_contains(input))).collect())
        }
        ("select", 1) => {
            let conds = eval_jq(&args[0], input, env)?;
            let mut out = Vec::new();
            for c in conds {
                if c.is_truthy() {
                    out.push(input.clone());
                }
            }
            Ok(out)
        }
        ("map", 1) => match input {
            JsonVal::Arr(arr) => {
                let mut out = Vec::new();
                for item in arr {
                    out.extend(eval_jq(&args[0], item, env)?);
                }
                Ok(vec![JsonVal::Arr(out)])
            }
            JsonVal::Obj(pairs) => {
                let mut out = Vec::new();
                for (_, v) in pairs {
                    out.extend(eval_jq(&args[0], v, env)?);
                }
                Ok(vec![JsonVal::Arr(out)])
            }
            other => Err(format!("Cannot iterate over {}", other.type_name())),
        },
        ("map_values", 1) => match input {
            JsonVal::Arr(arr) => {
                let mut out = Vec::new();
                for item in arr {
                    if let Some(v) = eval_jq(&args[0], item, env)?.into_iter().next() {
                        out.push(v);
                    }
                }
                Ok(vec![JsonVal::Arr(out)])
            }
            JsonVal::Obj(pairs) => {
                let mut out = Vec::new();
                for (k, v) in pairs {
                    if let Some(nv) = eval_jq(&args[0], v, env)?.into_iter().next() {
                        out.push((k.clone(), nv));
                    }
                }
                Ok(vec![JsonVal::Obj(out)])
            }
            other => Err(format!("Cannot map_values over {}", other.type_name())),
        },
        ("add", 0) => match input {
            JsonVal::Arr(arr) => {
                let mut acc = JsonVal::Null;
                for item in arr {
                    acc = jq_add(&acc, item)?;
                }
                Ok(vec![acc])
            }
            other => Err(format!("Cannot add {}", other.type_name())),
        },
        ("any", 0) => match input {
            JsonVal::Arr(arr) => Ok(vec![JsonVal::Bool(arr.iter().any(|v| v.is_truthy()))]),
            other => Err(format!("Cannot iterate over {}", other.type_name())),
        },
        ("any", 1) => match input {
            JsonVal::Arr(arr) => {
                for item in arr {
                    if eval_jq(&args[0], item, env)?.iter().any(|v| v.is_truthy()) {
                        return Ok(vec![JsonVal::Bool(true)]);
                    }
                }
                Ok(vec![JsonVal::Bool(false)])
            }
            other => Err(format!("Cannot iterate over {}", other.type_name())),
        },
        ("any", 2) => {
            for item in eval_jq(&args[0], input, env)? {
                if eval_jq(&args[1], &item, env)?.iter().any(|v| v.is_truthy()) {
                    return Ok(vec![JsonVal::Bool(true)]);
                }
            }
            Ok(vec![JsonVal::Bool(false)])
        }
        ("all", 0) => match input {
            JsonVal::Arr(arr) => Ok(vec![JsonVal::Bool(arr.iter().all(|v| v.is_truthy()))]),
            other => Err(format!("Cannot iterate over {}", other.type_name())),
        },
        ("all", 1) => match input {
            JsonVal::Arr(arr) => {
                for item in arr {
                    if !eval_jq(&args[0], item, env)?.iter().any(|v| v.is_truthy()) {
                        return Ok(vec![JsonVal::Bool(false)]);
                    }
                }
                Ok(vec![JsonVal::Bool(true)])
            }
            other => Err(format!("Cannot iterate over {}", other.type_name())),
        },
        ("all", 2) => {
            for item in eval_jq(&args[0], input, env)? {
                if !eval_jq(&args[1], &item, env)?.iter().any(|v| v.is_truthy()) {
                    return Ok(vec![JsonVal::Bool(false)]);
                }
            }
            Ok(vec![JsonVal::Bool(true)])
        }
        ("min", 0) => match input {
            JsonVal::Arr(arr) => Ok(vec![arr
                .iter()
                .min_by(|a, b| a.jq_cmp(b))
                .cloned()
                .unwrap_or(JsonVal::Null)]),
            other => Err(format!("Cannot take min of {}", other.type_name())),
        },
        ("max", 0) => match input {
            JsonVal::Arr(arr) => Ok(vec![arr
                .iter()
                .max_by(|a, b| a.jq_cmp(b))
                .cloned()
                .unwrap_or(JsonVal::Null)]),
            other => Err(format!("Cannot take max of {}", other.type_name())),
        },
        ("min_by", 1) | ("max_by", 1) => match input {
            JsonVal::Arr(arr) => {
                if arr.is_empty() {
                    return Ok(vec![JsonVal::Null]);
                }
                let mut best_i = 0usize;
                let mut best_k = eval_jq(&args[0], &arr[0], env)?;
                for (i, item) in arr.iter().enumerate().skip(1) {
                    let k = eval_jq(&args[0], item, env)?;
                    let ord = cmp_val_slice(&k, &best_k);
                    if (name == "min_by" && ord == Ordering::Less)
                        || (name == "max_by" && ord == Ordering::Greater)
                    {
                        best_i = i;
                        best_k = k;
                    }
                }
                Ok(vec![arr[best_i].clone()])
            }
            other => Err(format!("Cannot {} on {}", name, other.type_name())),
        },
        ("sort", 0) => match input {
            JsonVal::Arr(arr) => {
                let mut v = arr.clone();
                v.sort_by(|a, b| a.jq_cmp(b));
                Ok(vec![JsonVal::Arr(v)])
            }
            other => Err(format!("Cannot sort {}", other.type_name())),
        },
        ("sort_by", 1) => match input {
            JsonVal::Arr(arr) => {
                let mut keyed: Vec<(Vec<JsonVal>, JsonVal)> = Vec::with_capacity(arr.len());
                for item in arr {
                    let k = eval_jq(&args[0], item, env)?;
                    keyed.push((k, item.clone()));
                }
                keyed.sort_by(|a, b| cmp_val_slice(&a.0, &b.0));
                Ok(vec![JsonVal::Arr(keyed.into_iter().map(|(_, v)| v).collect())])
            }
            other => Err(format!("Cannot sort_by {}", other.type_name())),
        },
        ("unique", 0) => match input {
            JsonVal::Arr(arr) => {
                let mut v = arr.clone();
                v.sort_by(|a, b| a.jq_cmp(b));
                let mut out: Vec<JsonVal> = Vec::with_capacity(v.len());
                for item in v {
                    if out.last().map(|p| !p.jq_eq(&item)).unwrap_or(true) {
                        out.push(item);
                    }
                }
                Ok(vec![JsonVal::Arr(out)])
            }
            other => Err(format!("Cannot unique {}", other.type_name())),
        },
        ("unique_by", 1) => match input {
            JsonVal::Arr(arr) => {
                let mut keyed: Vec<(Vec<JsonVal>, JsonVal)> = Vec::with_capacity(arr.len());
                for item in arr {
                    keyed.push((eval_jq(&args[0], item, env)?, item.clone()));
                }
                keyed.sort_by(|a, b| cmp_val_slice(&a.0, &b.0));
                let mut out = Vec::new();
                let mut prev_k: Option<Vec<JsonVal>> = None;
                for (k, v) in keyed {
                    if prev_k.as_ref().map(|pk| cmp_val_slice(pk, &k) != Ordering::Equal).unwrap_or(true) {
                        prev_k = Some(k);
                        out.push(v);
                    }
                }
                Ok(vec![JsonVal::Arr(out)])
            }
            other => Err(format!("Cannot unique_by {}", other.type_name())),
        },
        ("group_by", 1) => match input {
            JsonVal::Arr(arr) => {
                let mut keyed: Vec<(Vec<JsonVal>, JsonVal)> = Vec::with_capacity(arr.len());
                for item in arr {
                    keyed.push((eval_jq(&args[0], item, env)?, item.clone()));
                }
                keyed.sort_by(|a, b| cmp_val_slice(&a.0, &b.0));
                let mut groups: Vec<JsonVal> = Vec::new();
                let mut cur_k: Option<Vec<JsonVal>> = None;
                let mut cur_g: Vec<JsonVal> = Vec::new();
                for (k, v) in keyed {
                    if cur_k.as_ref().map(|ck| cmp_val_slice(ck, &k) == Ordering::Equal).unwrap_or(false) {
                        cur_g.push(v);
                    } else {
                        if !cur_g.is_empty() {
                            groups.push(JsonVal::Arr(std::mem::take(&mut cur_g)));
                        }
                        cur_k = Some(k);
                        cur_g.push(v);
                    }
                }
                if !cur_g.is_empty() {
                    groups.push(JsonVal::Arr(cur_g));
                }
                Ok(vec![JsonVal::Arr(groups)])
            }
            other => Err(format!("Cannot group_by {}", other.type_name())),
        },
        ("reverse", 0) => match input {
            JsonVal::Arr(arr) => {
                let mut v = arr.clone();
                v.reverse();
                Ok(vec![JsonVal::Arr(v)])
            }
            other => Err(format!("Cannot reverse {}", other.type_name())),
        },
        ("flatten", 0) | ("flatten", 1) => match input {
            JsonVal::Arr(arr) => {
                let depth = if args.len() == 1 {
                    match eval_jq(&args[0], input, env)?.into_iter().next() {
                        Some(JsonVal::Num(n)) if n >= 0.0 => Some(n as usize),
                        _ => return Err("flatten depth must be non-negative".into()),
                    }
                } else {
                    None
                };
                let mut out = Vec::new();
                flatten_arr(arr, depth, &mut out);
                Ok(vec![JsonVal::Arr(out)])
            }
            other => Err(format!("Cannot flatten {}", other.type_name())),
        },
        ("first", 0) => match input {
            JsonVal::Arr(a) => Ok(vec![a.first().cloned().unwrap_or(JsonVal::Null)]),
            other => Err(format!("Cannot index {}", other.type_name())),
        },
        ("first", 1) => Ok(eval_jq(&args[0], input, env)?.into_iter().take(1).collect()),
        ("last", 0) => match input {
            JsonVal::Arr(a) => Ok(vec![a.last().cloned().unwrap_or(JsonVal::Null)]),
            other => Err(format!("Cannot index {}", other.type_name())),
        },
        ("last", 1) => Ok(eval_jq(&args[0], input, env)?.into_iter().last().into_iter().collect()),
        ("nth", 1) => {
            let ns = eval_jq(&args[0], input, env)?;
            let mut out = Vec::new();
            if let JsonVal::Arr(a) = input {
                for nv in ns {
                    if let JsonVal::Num(n) = nv {
                        out.push(a.get(n as usize).cloned().unwrap_or(JsonVal::Null));
                    }
                }
            }
            Ok(out)
        }
        ("nth", 2) => {
            let n = match eval_jq(&args[0], input, env)?.into_iter().next() {
                Some(JsonVal::Num(n)) => n as usize,
                _ => return Err("nth index must be number".into()),
            };
            Ok(eval_jq(&args[1], input, env)?.into_iter().nth(n).into_iter().collect())
        }
        ("limit", 2) => {
            let n = match eval_jq(&args[0], input, env)?.into_iter().next() {
                Some(JsonVal::Num(n)) if n >= 0.0 => n as usize,
                _ => return Err("limit count must be non-negative number".into()),
            };
            Ok(eval_jq(&args[1], input, env)?.into_iter().take(n).collect())
        }
        ("isempty", 1) => Ok(vec![JsonVal::Bool(eval_jq(&args[0], input, env)?.is_empty())]),
        ("range", 1) | ("range", 2) | ("range", 3) => {
            let (from, upto, by) = if args.len() == 1 {
                let u = eval_jq(&args[0], input, env)?.into_iter().next().and_then(as_num).unwrap_or(0.0);
                (0.0, u, 1.0)
            } else if args.len() == 2 {
                let f = eval_jq(&args[0], input, env)?.into_iter().next().and_then(as_num).unwrap_or(0.0);
                let u = eval_jq(&args[1], input, env)?.into_iter().next().and_then(as_num).unwrap_or(0.0);
                (f, u, 1.0)
            } else {
                let f = eval_jq(&args[0], input, env)?.into_iter().next().and_then(as_num).unwrap_or(0.0);
                let u = eval_jq(&args[1], input, env)?.into_iter().next().and_then(as_num).unwrap_or(0.0);
                let b = eval_jq(&args[2], input, env)?.into_iter().next().and_then(as_num).unwrap_or(1.0);
                (f, u, b)
            };
            let mut out = Vec::new();
            if by > 0.0 {
                let mut cur = from;
                while cur < upto && out.len() < 1_000_000 {
                    out.push(JsonVal::Num(cur));
                    cur += by;
                }
            } else if by < 0.0 {
                let mut cur = from;
                while cur > upto && out.len() < 1_000_000 {
                    out.push(JsonVal::Num(cur));
                    cur += by;
                }
            }
            Ok(out)
        }
        ("to_entries", 0) => match input {
            JsonVal::Obj(pairs) => {
                let arr = pairs
                    .iter()
                    .map(|(k, v)| {
                        JsonVal::Obj(vec![
                            ("key".to_string(), JsonVal::Str(k.clone())),
                            ("value".to_string(), v.clone()),
                        ])
                    })
                    .collect();
                Ok(vec![JsonVal::Arr(arr)])
            }
            JsonVal::Arr(items) => {
                let arr = items
                    .iter()
                    .enumerate()
                    .map(|(i, v)| {
                        JsonVal::Obj(vec![
                            ("key".to_string(), JsonVal::Num(i as f64)),
                            ("value".to_string(), v.clone()),
                        ])
                    })
                    .collect();
                Ok(vec![JsonVal::Arr(arr)])
            }
            other => Err(format!("Cannot convert {} to entries", other.type_name())),
        },
        ("from_entries", 0) => match input {
            JsonVal::Arr(items) => {
                let mut obj = JsonVal::Obj(Vec::new());
                for item in items {
                    let k = item
                        .obj_get("key")
                        .or_else(|| item.obj_get("Key"))
                        .or_else(|| item.obj_get("name"))
                        .or_else(|| item.obj_get("Name"))
                        .map(val_to_raw_string)
                        .ok_or_else(|| "from_entries entry missing key".to_string())?;
                    let v = item
                        .obj_get("value")
                        .or_else(|| item.obj_get("Value"))
                        .cloned()
                        .unwrap_or(JsonVal::Null);
                    obj.obj_set(k, v);
                }
                Ok(vec![obj])
            }
            other => Err(format!("Cannot from_entries on {}", other.type_name())),
        },
        ("with_entries", 1) => {
            let entries = eval_call("to_entries", &[], input, env)?;
            let mut out = Vec::new();
            for e in entries {
                if let JsonVal::Arr(arr) = e {
                    let mut mapped = Vec::new();
                    for item in &arr {
                        mapped.extend(eval_jq(&args[0], item, env)?);
                    }
                    out.extend(eval_call("from_entries", &[], &JsonVal::Arr(mapped), env)?);
                }
            }
            Ok(out)
        }
        ("del", 1) => {
            let mut root = input.clone();
            let mut paths = Vec::new();
            let mut prefix = Vec::new();
            collect_paths_for_expr(&args[0], &root, env, &mut prefix, &mut paths)?;
            // Delete array indices in descending order to avoid shifting earlier indices
            paths.reverse();
            for p in paths {
                del_by_segs(&mut root, &p);
            }
            Ok(vec![root])
        }
        ("paths", 0) => {
            let mut out = Vec::new();
            let mut cur = Vec::new();
            collect_all_paths(input, &mut cur, None, &mut out);
            Ok(out)
        }
        ("paths", 1) => {
            let mut all = Vec::new();
            let mut cur = Vec::new();
            collect_all_paths_with_vals(input, &mut cur, &mut all);
            let mut out = Vec::new();
            for (p, v) in all {
                if eval_jq(&args[0], &v, env)?.iter().any(|c| c.is_truthy()) {
                    out.push(JsonVal::Arr(p));
                }
            }
            Ok(out)
        }
        ("leaf_paths", 0) => {
            let mut all = Vec::new();
            let mut cur = Vec::new();
            collect_all_paths_with_vals(input, &mut cur, &mut all);
            let out = all
                .into_iter()
                .filter(|(_, v)| !matches!(v, JsonVal::Arr(_) | JsonVal::Obj(_)))
                .map(|(p, _)| JsonVal::Arr(p))
                .collect();
            Ok(out)
        }
        ("getpath", 1) => {
            let ps = eval_jq(&args[0], input, env)?;
            let mut out = Vec::new();
            for pv in ps {
                if let JsonVal::Arr(segs) = pv {
                    let mut cur = input;
                    let mut found = true;
                    for s in &segs {
                        match (cur, s) {
                            (JsonVal::Obj(_), JsonVal::Str(k)) => {
                                if let Some(v) = cur.obj_get(k) {
                                    cur = v;
                                } else {
                                    found = false;
                                    break;
                                }
                            }
                            (JsonVal::Arr(a), JsonVal::Num(n)) => {
                                if let Some(v) = a.get(*n as usize) {
                                    cur = v;
                                } else {
                                    found = false;
                                    break;
                                }
                            }
                            _ => {
                                found = false;
                                break;
                            }
                        }
                    }
                    out.push(if found { cur.clone() } else { JsonVal::Null });
                }
            }
            Ok(out)
        }
        ("setpath", 2) => {
            let ps = eval_jq(&args[0], input, env)?;
            let vs = eval_jq(&args[1], input, env)?;
            let mut out = Vec::new();
            for pv in &ps {
                for vv in &vs {
                    let mut root = input.clone();
                    if let JsonVal::Arr(arr) = pv {
                        let segs: Vec<PathSeg> = arr
                            .iter()
                            .filter_map(|x| match x {
                                JsonVal::Str(k) => Some(PathSeg::Key(k.clone())),
                                JsonVal::Num(n) => Some(PathSeg::Idx(*n as usize)),
                                _ => None,
                            })
                            .collect();
                        set_by_segs(&mut root, &segs, vv.clone());
                    }
                    out.push(root);
                }
            }
            Ok(out)
        }
        ("recurse", 0) => {
            let mut out = Vec::new();
            collect_recurse(input, &mut out);
            Ok(out)
        }
        ("recurse", 1) => {
            let mut out = Vec::new();
            let mut stack = vec![input.clone()];
            while let Some(cur) = stack.pop() {
                if out.len() >= 100_000 {
                    break;
                }
                let next = eval_jq(&args[0], &cur, env).unwrap_or_default();
                out.push(cur);
                for n in next.into_iter().rev() {
                    if !matches!(n, JsonVal::Null) {
                        stack.push(n);
                    }
                }
            }
            Ok(out)
        }
        ("tostring", 0) => Ok(vec![JsonVal::Str(val_to_raw_string(input))]),
        ("tonumber", 0) => match input {
            JsonVal::Num(n) => Ok(vec![JsonVal::Num(*n)]),
            JsonVal::Str(s) => s
                .trim()
                .parse::<f64>()
                .map(|n| vec![JsonVal::Num(n)])
                .map_err(|_| format!("string (\"{s}\") cannot be parsed as a number")),
            other => Err(format!("{} cannot be parsed as a number", other.type_name())),
        },
        ("tojson", 0) => {
            let mut buf = Vec::new();
            format_json(
                input,
                FmtOpts {
                    compact: true,
                    sort_keys: false,
                    use_tab: false,
                    indent: 0,
                },
                0,
                &mut buf,
            );
            Ok(vec![JsonVal::Str(String::from_utf8(buf).unwrap_or_default())])
        }
        ("fromjson", 0) => match input {
            JsonVal::Str(s) => Ok(vec![parse_json_one(s)?]),
            other => Err(format!("{} only strings can be parsed with fromjson", other.type_name())),
        },
        ("ascii_downcase", 0) => match input {
            JsonVal::Str(s) => Ok(vec![JsonVal::Str(s.to_ascii_lowercase())]),
            other => Err(format!("Cannot ascii_downcase {}", other.type_name())),
        },
        ("ascii_upcase", 0) => match input {
            JsonVal::Str(s) => Ok(vec![JsonVal::Str(s.to_ascii_uppercase())]),
            other => Err(format!("Cannot ascii_upcase {}", other.type_name())),
        },
        ("trim", 0) => match input {
            JsonVal::Str(s) => Ok(vec![JsonVal::Str(s.trim().to_string())]),
            other => Err(format!("Cannot trim {}", other.type_name())),
        },
        ("ltrim", 0) => match input {
            JsonVal::Str(s) => Ok(vec![JsonVal::Str(s.trim_start().to_string())]),
            other => Err(format!("Cannot ltrim {}", other.type_name())),
        },
        ("rtrim", 0) => match input {
            JsonVal::Str(s) => Ok(vec![JsonVal::Str(s.trim_end().to_string())]),
            other => Err(format!("Cannot rtrim {}", other.type_name())),
        },
        ("split", 1) => match input {
            JsonVal::Str(s) => {
                let seps = eval_jq(&args[0], input, env)?;
                let mut out = Vec::new();
                for sep in seps {
                    let JsonVal::Str(sp) = sep else {
                        return Err("split separator must be string".into());
                    };
                    let parts = if sp.is_empty() {
                        s.chars().map(|c| JsonVal::Str(c.to_string())).collect()
                    } else {
                        s.split(sp.as_str()).map(|p| JsonVal::Str(p.to_string())).collect()
                    };
                    out.push(JsonVal::Arr(parts));
                }
                Ok(out)
            }
            other => Err(format!("Cannot split {}", other.type_name())),
        },
        ("join", 1) => match input {
            JsonVal::Arr(arr) => {
                let seps = eval_jq(&args[0], input, env)?;
                let mut out = Vec::new();
                for sep in seps {
                    let JsonVal::Str(sp) = sep else {
                        return Err("join separator must be string".into());
                    };
                    let mut s = String::new();
                    for (i, item) in arr.iter().enumerate() {
                        if i > 0 {
                            s.push_str(&sp);
                        }
                        match item {
                            JsonVal::Null => {}
                            JsonVal::Str(st) => s.push_str(st),
                            JsonVal::Num(_) | JsonVal::Bool(_) => s.push_str(&val_to_raw_string(item)),
                            other => return Err(format!("Cannot join {}", other.type_name())),
                        }
                    }
                    out.push(JsonVal::Str(s));
                }
                Ok(out)
            }
            other => Err(format!("Cannot join {}", other.type_name())),
        },
        ("startswith", 1) => match input {
            JsonVal::Str(s) => {
                let ps = eval_jq(&args[0], input, env)?;
                Ok(ps
                    .into_iter()
                    .map(|p| match p {
                        JsonVal::Str(ref pref) => JsonVal::Bool(s.starts_with(pref.as_str())),
                        _ => JsonVal::Bool(false),
                    })
                    .collect())
            }
            other => Err(format!("startswith requires string, got {}", other.type_name())),
        },
        ("endswith", 1) => match input {
            JsonVal::Str(s) => {
                let ps = eval_jq(&args[0], input, env)?;
                Ok(ps
                    .into_iter()
                    .map(|p| match p {
                        JsonVal::Str(ref suf) => JsonVal::Bool(s.ends_with(suf.as_str())),
                        _ => JsonVal::Bool(false),
                    })
                    .collect())
            }
            other => Err(format!("endswith requires string, got {}", other.type_name())),
        },
        ("ltrimstr", 1) => match input {
            JsonVal::Str(s) => {
                let ps = eval_jq(&args[0], input, env)?;
                Ok(ps
                    .into_iter()
                    .map(|p| match p {
                        JsonVal::Str(ref pref) => {
                            JsonVal::Str(s.strip_prefix(pref.as_str()).unwrap_or(s).to_string())
                        }
                        _ => JsonVal::Str(s.clone()),
                    })
                    .collect())
            }
            _ => Ok(vec![input.clone()]),
        },
        ("rtrimstr", 1) => match input {
            JsonVal::Str(s) => {
                let ps = eval_jq(&args[0], input, env)?;
                Ok(ps
                    .into_iter()
                    .map(|p| match p {
                        JsonVal::Str(ref suf) => {
                            JsonVal::Str(s.strip_suffix(suf.as_str()).unwrap_or(s).to_string())
                        }
                        _ => JsonVal::Str(s.clone()),
                    })
                    .collect())
            }
            _ => Ok(vec![input.clone()]),
        },
        ("explode", 0) => match input {
            JsonVal::Str(s) => Ok(vec![JsonVal::Arr(
                s.chars().map(|c| JsonVal::Num(c as u32 as f64)).collect(),
            )]),
            other => Err(format!("explode requires string, got {}", other.type_name())),
        },
        ("implode", 0) => match input {
            JsonVal::Arr(arr) => {
                let mut s = String::new();
                for v in arr {
                    if let JsonVal::Num(n) = v {
                        s.push(char::from_u32(*n as u32).unwrap_or('\u{FFFD}'));
                    }
                }
                Ok(vec![JsonVal::Str(s)])
            }
            other => Err(format!("implode requires array, got {}", other.type_name())),
        },
        ("indices", 1) | ("index", 1) | ("rindex", 1) => {
            let needles = eval_jq(&args[0], input, env)?;
            let mut out = Vec::new();
            for ned in needles {
                let idxs = find_indices(input, &ned);
                match name {
                    "indices" => out.push(JsonVal::Arr(
                        idxs.into_iter().map(|i| JsonVal::Num(i as f64)).collect(),
                    )),
                    "index" => out.push(
                        idxs.first()
                            .map(|&i| JsonVal::Num(i as f64))
                            .unwrap_or(JsonVal::Null),
                    ),
                    _ => out.push(
                        idxs.last()
                            .map(|&i| JsonVal::Num(i as f64))
                            .unwrap_or(JsonVal::Null),
                    ),
                }
            }
            Ok(out)
        }
        ("test", 1) | ("test", 2) => {
            let JsonVal::Str(s) = input else {
                return Err(format!("test requires string input, got {}", input.type_name()));
            };
            let pat = eval_jq(&args[0], input, env)?
                .into_iter()
                .next()
                .map(|v| val_to_raw_string(&v))
                .unwrap_or_default();
            let flags = if args.len() == 2 {
                eval_jq(&args[1], input, env)?
                    .into_iter()
                    .next()
                    .map(|v| val_to_raw_string(&v))
                    .unwrap_or_default()
            } else {
                String::new()
            };
            let re = build_jq_regex(&pat, &flags)?;
            Ok(vec![JsonVal::Bool(re.is_match(s.as_bytes()))])
        }
        ("sub", 2) | ("gsub", 2) | ("sub", 3) | ("gsub", 3) => {
            let JsonVal::Str(s) = input else {
                return Err(format!("{name} requires string input"));
            };
            let pat = eval_jq(&args[0], input, env)?
                .into_iter()
                .next()
                .map(|v| val_to_raw_string(&v))
                .unwrap_or_default();
            let rep = eval_jq(&args[1], input, env)?
                .into_iter()
                .next()
                .map(|v| val_to_raw_string(&v))
                .unwrap_or_default();
            let flags = if args.len() == 3 {
                eval_jq(&args[2], input, env)?
                    .into_iter()
                    .next()
                    .map(|v| val_to_raw_string(&v))
                    .unwrap_or_default()
            } else {
                String::new()
            };
            let re = build_jq_regex(&pat, &flags)?;
            let global = name == "gsub";
            let mut out = String::with_capacity(s.len());
            let mut pos = 0usize;
            for m in re.find_iter(s.as_bytes()) {
                out.push_str(&s[pos..m.start()]);
                out.push_str(&rep);
                pos = m.end();
                if !global {
                    break;
                }
            }
            out.push_str(&s[pos..]);
            Ok(vec![JsonVal::Str(out)])
        }
        ("match", 1) | ("match", 2) => {
            let JsonVal::Str(s) = input else {
                return Err("match requires string input".into());
            };
            let pat = eval_jq(&args[0], input, env)?
                .into_iter()
                .next()
                .map(|v| val_to_raw_string(&v))
                .unwrap_or_default();
            let flags = if args.len() == 2 {
                eval_jq(&args[1], input, env)?
                    .into_iter()
                    .next()
                    .map(|v| val_to_raw_string(&v))
                    .unwrap_or_default()
            } else {
                String::new()
            };
            let global = flags.contains('g');
            let re = build_jq_regex(&pat, &flags)?;
            let mut out = Vec::new();
            let mut caps = re.create_captures();
            let mut pos = 0usize;
            while pos <= s.len() {
                let inp = regex_automata::Input::new(s.as_bytes()).span(pos..s.len());
                re.captures(inp, &mut caps);
                let Some(m) = caps.get_match() else {
                    break;
                };
                let char_off = s[..m.start()].chars().count();
                let char_len = s[m.start()..m.end()].chars().count();
                let mut cap_arr = Vec::new();
                for gi in 1..caps.group_len() {
                    if let Some(sp) = caps.get_group(gi) {
                        cap_arr.push(JsonVal::Obj(vec![
                            ("offset".into(), JsonVal::Num(s[..sp.start].chars().count() as f64)),
                            ("length".into(), JsonVal::Num(s[sp.start..sp.end].chars().count() as f64)),
                            ("string".into(), JsonVal::Str(s[sp.start..sp.end].to_string())),
                            ("name".into(), JsonVal::Null),
                        ]));
                    }
                }
                out.push(JsonVal::Obj(vec![
                    ("offset".into(), JsonVal::Num(char_off as f64)),
                    ("length".into(), JsonVal::Num(char_len as f64)),
                    ("string".into(), JsonVal::Str(s[m.start()..m.end()].to_string())),
                    ("captures".into(), JsonVal::Arr(cap_arr)),
                ]));
                if !global {
                    break;
                }
                pos = if m.end() == pos { pos + 1 } else { m.end() };
            }
            Ok(out)
        }
        ("scan", 1) => {
            let JsonVal::Str(s) = input else {
                return Err("scan requires string input".into());
            };
            let pat = eval_jq(&args[0], input, env)?
                .into_iter()
                .next()
                .map(|v| val_to_raw_string(&v))
                .unwrap_or_default();
            let re = build_jq_regex(&pat, "")?;
            let out = re
                .find_iter(s.as_bytes())
                .map(|m| JsonVal::Str(s[m.start()..m.end()].to_string()))
                .collect();
            Ok(out)
        }
        ("floor", 0) => num_fn(input, f64::floor),
        ("ceil", 0) => num_fn(input, f64::ceil),
        ("round", 0) => num_fn(input, f64::round),
        ("fabs", 0) | ("abs", 0) => num_fn(input, f64::abs),
        ("sqrt", 0) => num_fn(input, f64::sqrt),
        ("isnan", 0) => Ok(vec![JsonVal::Bool(matches!(input, JsonVal::Num(n) if n.is_nan()))]),
        ("isinfinite", 0) => Ok(vec![JsonVal::Bool(matches!(input, JsonVal::Num(n) if n.is_infinite()))]),
        ("isfinite", 0) => Ok(vec![JsonVal::Bool(matches!(input, JsonVal::Num(n) if n.is_finite()))]),
        ("error", 0) => Err(val_to_raw_string(input)),
        ("error", 1) => {
            let msg = eval_jq(&args[0], input, env)?
                .into_iter()
                .next()
                .map(|v| val_to_raw_string(&v))
                .unwrap_or_default();
            Err(msg)
        }
        ("transpose", 0) => match input {
            JsonVal::Arr(rows) => {
                let max_c = rows
                    .iter()
                    .filter_map(|r| match r {
                        JsonVal::Arr(a) => Some(a.len()),
                        _ => None,
                    })
                    .max()
                    .unwrap_or(0);
                let mut out = Vec::with_capacity(max_c);
                for c in 0..max_c {
                    let mut col = Vec::with_capacity(rows.len());
                    for r in rows {
                        if let JsonVal::Arr(a) = r {
                            col.push(a.get(c).cloned().unwrap_or(JsonVal::Null));
                        }
                    }
                    out.push(JsonVal::Arr(col));
                }
                Ok(vec![JsonVal::Arr(out)])
            }
            other => Err(format!("Cannot transpose {}", other.type_name())),
        },
        _ => Err(format!("jq: unknown function {name}/{}", args.len())),
    }
}

fn num_fn(input: &JsonVal, f: fn(f64) -> f64) -> Result<Vec<JsonVal>, String> {
    match input {
        JsonVal::Num(n) => Ok(vec![JsonVal::Num(f(*n))]),
        other => Err(format!("numeric function cannot operate on {}", other.type_name())),
    }
}

fn as_num(v: JsonVal) -> Option<f64> {
    match v {
        JsonVal::Num(n) => Some(n),
        _ => None,
    }
}

fn build_jq_regex(pat: &str, flags: &str) -> Result<Regex, String> {
    let mut prefix = String::new();
    if flags.contains('i') {
        prefix.push_str("(?i)");
    }
    if flags.contains('m') {
        prefix.push_str("(?m)");
    }
    if flags.contains('s') {
        prefix.push_str("(?s)");
    }
    let full = if prefix.is_empty() {
        pat.to_string()
    } else {
        format!("{prefix}{pat}")
    };
    Regex::new(&full).map_err(|e| format!("bad regex: {e}"))
}

fn cmp_val_slice(a: &[JsonVal], b: &[JsonVal]) -> Ordering {
    for (x, y) in a.iter().zip(b.iter()) {
        let c = x.jq_cmp(y);
        if c != Ordering::Equal {
            return c;
        }
    }
    a.len().cmp(&b.len())
}

fn flatten_arr(arr: &[JsonVal], depth: Option<usize>, out: &mut Vec<JsonVal>) {
    for item in arr {
        match item {
            JsonVal::Arr(sub) if depth != Some(0) => {
                flatten_arr(sub, depth.map(|d| d - 1), out);
            }
            _ => out.push(item.clone()),
        }
    }
}

fn collect_recurse(val: &JsonVal, out: &mut Vec<JsonVal>) {
    out.push(val.clone());
    match val {
        JsonVal::Arr(arr) => {
            for item in arr {
                collect_recurse(item, out);
            }
        }
        JsonVal::Obj(pairs) => {
            for (_, v) in pairs {
                collect_recurse(v, out);
            }
        }
        _ => {}
    }
}

fn collect_all_paths(
    val: &JsonVal,
    cur: &mut Vec<JsonVal>,
    _pred: Option<()>,
    out: &mut Vec<JsonVal>,
) {
    match val {
        JsonVal::Arr(arr) => {
            for (i, item) in arr.iter().enumerate() {
                cur.push(JsonVal::Num(i as f64));
                out.push(JsonVal::Arr(cur.clone()));
                collect_all_paths(item, cur, None, out);
                cur.pop();
            }
        }
        JsonVal::Obj(pairs) => {
            for (k, v) in pairs {
                cur.push(JsonVal::Str(k.clone()));
                out.push(JsonVal::Arr(cur.clone()));
                collect_all_paths(v, cur, None, out);
                cur.pop();
            }
        }
        _ => {}
    }
}

fn collect_all_paths_with_vals(
    val: &JsonVal,
    cur: &mut Vec<JsonVal>,
    out: &mut Vec<(Vec<JsonVal>, JsonVal)>,
) {
    match val {
        JsonVal::Arr(arr) => {
            for (i, item) in arr.iter().enumerate() {
                cur.push(JsonVal::Num(i as f64));
                out.push((cur.clone(), item.clone()));
                collect_all_paths_with_vals(item, cur, out);
                cur.pop();
            }
        }
        JsonVal::Obj(pairs) => {
            for (k, v) in pairs {
                cur.push(JsonVal::Str(k.clone()));
                out.push((cur.clone(), v.clone()));
                collect_all_paths_with_vals(v, cur, out);
                cur.pop();
            }
        }
        _ => {}
    }
}

fn find_indices(hay: &JsonVal, ned: &JsonVal) -> Vec<usize> {
    let mut out = Vec::new();
    match (hay, ned) {
        (JsonVal::Str(h), JsonVal::Str(n)) if !n.is_empty() => {
            let mut pos = 0;
            while let Some(rel) = h[pos..].find(n.as_str()) {
                let byte_i = pos + rel;
                out.push(h[..byte_i].chars().count());
                pos = byte_i + 1;
                while pos < h.len() && !h.is_char_boundary(pos) {
                    pos += 1;
                }
            }
        }
        (JsonVal::Arr(h), JsonVal::Arr(n)) if !n.is_empty() => {
            if n.len() <= h.len() {
                for i in 0..=h.len() - n.len() {
                    if h[i..i + n.len()].iter().zip(n.iter()).all(|(a, b)| a.jq_eq(b)) {
                        out.push(i);
                    }
                }
            }
        }
        (JsonVal::Arr(h), item) => {
            for (i, x) in h.iter().enumerate() {
                if x.jq_eq(item) {
                    out.push(i);
                }
            }
        }
        _ => {}
    }
    out
}

fn val_to_raw_string(val: &JsonVal) -> String {
    match val {
        JsonVal::Str(s) => s.clone(),
        _ => {
            let mut buf = Vec::new();
            format_json(
                val,
                FmtOpts {
                    compact: true,
                    sort_keys: false,
                    use_tab: false,
                    indent: 0,
                },
                0,
                &mut buf,
            );
            String::from_utf8(buf).unwrap_or_default()
        }
    }
}

fn apply_format(fmt: &str, val: &JsonVal) -> Result<String, String> {
    match fmt {
        "text" => Ok(val_to_raw_string(val)),
        "json" => {
            let mut buf = Vec::new();
            format_json(
                val,
                FmtOpts {
                    compact: true,
                    sort_keys: false,
                    use_tab: false,
                    indent: 0,
                },
                0,
                &mut buf,
            );
            Ok(String::from_utf8(buf).unwrap_or_default())
        }
        "base64" => {
            let s = val_to_raw_string(val);
            Ok(b64_encode_str(s.as_bytes()))
        }
        "base64d" => {
            let JsonVal::Str(s) = val else {
                return Err("@base64d requires string".into());
            };
            b64_decode_str(s.as_bytes())
        }
        "uri" => {
            let s = val_to_raw_string(val);
            let mut out = String::with_capacity(s.len());
            for b in s.bytes() {
                if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~') {
                    out.push(b as char);
                } else {
                    out.push_str(&format!("%{b:02X}"));
                }
            }
            Ok(out)
        }
        "csv" => match val {
            JsonVal::Arr(arr) => {
                let mut parts = Vec::with_capacity(arr.len());
                for item in arr {
                    match item {
                        JsonVal::Null => parts.push(String::new()),
                        JsonVal::Bool(b) => parts.push(b.to_string()),
                        JsonVal::Num(_) => parts.push(val_to_raw_string(item)),
                        JsonVal::Str(s) => parts.push(format!("\"{}\"", s.replace('"', "\"\""))),
                        other => return Err(format!("{} cannot be csv-formatted", other.type_name())),
                    }
                }
                Ok(parts.join(","))
            }
            other => Err(format!("@csv requires array, got {}", other.type_name())),
        },
        "tsv" => match val {
            JsonVal::Arr(arr) => {
                let mut parts = Vec::with_capacity(arr.len());
                for item in arr {
                    match item {
                        JsonVal::Null => parts.push(String::new()),
                        JsonVal::Str(s) => {
                            let esc = s
                                .replace('\\', "\\\\")
                                .replace('\t', "\\t")
                                .replace('\n', "\\n")
                                .replace('\r', "\\r");
                            parts.push(esc);
                        }
                        JsonVal::Num(_) | JsonVal::Bool(_) => parts.push(val_to_raw_string(item)),
                        other => return Err(format!("{} cannot be tsv-formatted", other.type_name())),
                    }
                }
                Ok(parts.join("\t"))
            }
            other => Err(format!("@tsv requires array, got {}", other.type_name())),
        },
        "html" => {
            let s = val_to_raw_string(val);
            Ok(s.replace('&', "&amp;")
                .replace('<', "&lt;")
                .replace('>', "&gt;")
                .replace('\'', "&apos;")
                .replace('"', "&quot;"))
        }
        "sh" => {
            let quote = |s: &str| format!("'{}'", s.replace('\'', "'\\''"));
            match val {
                JsonVal::Arr(arr) => Ok(arr
                    .iter()
                    .map(|v| quote(&val_to_raw_string(v)))
                    .collect::<Vec<_>>()
                    .join(" ")),
                _ => Ok(quote(&val_to_raw_string(val))),
            }
        }
        other => Err(format!("unknown format @{other}")),
    }
}

fn b64_encode_str(data: &[u8]) -> String {
    const T: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = Vec::with_capacity(data.len().div_ceil(3) * 4);
    for c in data.chunks(3) {
        let b0 = c[0] as usize;
        let b1 = *c.get(1).unwrap_or(&0) as usize;
        let b2 = *c.get(2).unwrap_or(&0) as usize;
        out.push(T[b0 >> 2]);
        out.push(T[((b0 & 3) << 4) | (b1 >> 4)]);
        out.push(if c.len() > 1 { T[((b1 & 0xF) << 2) | (b2 >> 6)] } else { b'=' });
        out.push(if c.len() > 2 { T[b2 & 0x3F] } else { b'=' });
    }
    String::from_utf8(out).unwrap_or_default()
}

fn b64_decode_str(data: &[u8]) -> Result<String, String> {
    let mut lut = [255u8; 256];
    for (i, &c) in b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"
        .iter()
        .enumerate()
    {
        lut[c as usize] = i as u8;
    }
    let mut out = Vec::with_capacity((data.len() * 3) / 4);
    let mut vals = [0u8; 4];
    let mut k = 0;
    let mut pads = 0;
    for &b in data {
        if b.is_ascii_whitespace() {
            continue;
        }
        if b == b'=' {
            vals[k] = 0;
            k += 1;
            pads += 1;
        } else {
            let v = lut[b as usize];
            if v == 255 {
                return Err("invalid base64 data".into());
            }
            vals[k] = v;
            k += 1;
        }
        if k == 4 {
            let n = ((vals[0] as u32) << 18)
                | ((vals[1] as u32) << 12)
                | ((vals[2] as u32) << 6)
                | (vals[3] as u32);
            out.push((n >> 16) as u8);
            if pads < 2 {
                out.push((n >> 8) as u8);
            }
            if pads < 1 {
                out.push(n as u8);
            }
            k = 0;
            pads = 0;
        }
    }
    Ok(String::from_utf8_lossy(&out).into_owned())
}

// ────────────────────────────────────────────────────────────────────────────
// CLI Entrypoint: `jq [OPTIONS] <filter> [files...]`
// ────────────────────────────────────────────────────────────────────────────

pub fn cmd_jq(args: &[String], state: &ShellState, io: &mut IoTable) -> i32 {
    let mut raw_output = false;
    let mut raw_output0 = false;
    let mut join_output = false;
    let mut compact = false;
    let mut sort_keys = false;
    let mut slurp = false;
    let mut raw_input = false;
    let mut null_input = false;
    let mut exit_status = false;
    let mut use_tab = false;
    let mut indent = 2usize;
    let mut filter_str: Option<String> = None;
    let mut files: Vec<String> = Vec::new();
    let mut vars: HashMap<String, JsonVal> = HashMap::new();

    // Seed `$ENV` object from exported shell env
    let env_pairs: Vec<(String, JsonVal)> = state
        .exported_env()
        .into_iter()
        .map(|(k, v)| (k, JsonVal::Str(v)))
        .collect();
    vars.insert("ENV".to_string(), JsonVal::Obj(env_pairs));

    let mut i = 0;
    let mut after_dd = false;
    while i < args.len() {
        let a = &args[i];
        if !after_dd && a == "--" {
            after_dd = true;
            i += 1;
            continue;
        }
        if !after_dd && a.starts_with('-') && a.len() > 1 {
            match a.as_str() {
                "-r" | "--raw-output" => raw_output = true,
                "--raw-output0" => {
                    raw_output = true;
                    raw_output0 = true;
                }
                "-j" | "--join-output" => {
                    raw_output = true;
                    join_output = true;
                }
                "-c" | "--compact-output" => compact = true,
                "-S" | "--sort-keys" => sort_keys = true,
                "-s" | "--slurp" => slurp = true,
                "-R" | "--raw-input" => raw_input = true,
                "-n" | "--null-input" => null_input = true,
                "-e" | "--exit-status" => exit_status = true,
                "-M" | "--monochrome-output" | "-C" | "--color-output" => {}
                "--tab" => use_tab = true,
                "--indent" => {
                    if let Some(v) = args.get(i + 1) {
                        indent = v.parse().unwrap_or(2);
                    }
                    i += 1;
                }
                "--arg" => {
                    if let (Some(k), Some(v)) = (args.get(i + 1), args.get(i + 2)) {
                        vars.insert(k.clone(), JsonVal::Str(v.clone()));
                    }
                    i += 2;
                }
                "--argjson" => {
                    if let (Some(k), Some(v)) = (args.get(i + 1), args.get(i + 2)) {
                        match parse_json_one(v) {
                            Ok(jv) => {
                                vars.insert(k.clone(), jv);
                            }
                            Err(e) => {
                                let _ = writeln!(io.stderr, "jq: invalid --argjson {k}: {e}");
                                return 2;
                            }
                        }
                    }
                    i += 2;
                }
                "-f" | "--from-file" => {
                    if let Some(f) = args.get(i + 1) {
                        match std::fs::read_to_string(resolve_path(&state.cwd, f)) {
                            Ok(s) => filter_str = Some(s),
                            Err(e) => {
                                let _ = writeln!(io.stderr, "jq: {f}: {e}");
                                return 2;
                            }
                        }
                    }
                    i += 1;
                }
                "-V" | "--version" => {
                    let _ = writeln!(io.stdout, "jq-1.7-maxsh");
                    return 0;
                }
                short if !short.starts_with("--") => {
                    for ch in short[1..].bytes() {
                        match ch {
                            b'r' => raw_output = true,
                            b'j' => {
                                raw_output = true;
                                join_output = true;
                            }
                            b'c' => compact = true,
                            b'S' => sort_keys = true,
                            b's' => slurp = true,
                            b'R' => raw_input = true,
                            b'n' => null_input = true,
                            b'e' => exit_status = true,
                            b'M' | b'C' => {}
                            _ => {}
                        }
                    }
                }
                _ => {}
            }
            i += 1;
        } else if filter_str.is_none() {
            filter_str = Some(a.clone());
            i += 1;
        } else {
            files.push(a.clone());
            i += 1;
        }
    }

    let filter_src = filter_str.as_deref().unwrap_or(".");
    let expr = match parse_jq_filter(filter_src) {
        Ok(e) => e,
        Err(e) => {
            let _ = writeln!(io.stderr, "jq: error: {e}");
            return 3;
        }
    };

    let env = JqEnv {
        vars,
        defs: HashMap::new(),
        filter_args: HashMap::new(),
    };
    let fmt_opts = FmtOpts {
        compact,
        sort_keys,
        use_tab,
        indent,
    };

    // Gather inputs
    let mut inputs: Vec<JsonVal> = Vec::new();
    if null_input {
        inputs.push(JsonVal::Null);
    } else {
        let mut raw_chunks: Vec<Vec<u8>> = Vec::new();
        if files.is_empty() {
            match io.stdin.read_all_slab() {
                Ok(s) => raw_chunks.push(s.as_slice().to_vec()),
                Err(e) => {
                    let _ = writeln!(io.stderr, "jq: {e}");
                    return 2;
                }
            }
        } else {
            for f in &files {
                let slab = if f == "-" {
                    io.stdin.read_all_slab()
                } else {
                    IoReader::open_path(&resolve_path(&state.cwd, f))
                        .and_then(|mut r| r.read_all_slab())
                };
                match slab {
                    Ok(s) => raw_chunks.push(s.as_slice().to_vec()),
                    Err(e) => {
                        let _ = writeln!(io.stderr, "jq: {f}: {e}");
                        return 2;
                    }
                }
            }
        }

        if raw_input {
            if slurp {
                let mut all = String::new();
                for c in raw_chunks {
                    all.push_str(&String::from_utf8_lossy(&c));
                }
                inputs.push(JsonVal::Str(all));
            } else {
                for c in raw_chunks {
                    let s = String::from_utf8_lossy(&c);
                    for line in s.lines() {
                        inputs.push(JsonVal::Str(line.to_string()));
                    }
                }
            }
        } else {
            for c in raw_chunks {
                let mut p = JsonParser::new(&c);
                loop {
                    match p.parse_next() {
                        Ok(Some(v)) => inputs.push(v),
                        Ok(None) => break,
                        Err(e) => {
                            let _ = writeln!(io.stderr, "jq: parse error: {e}");
                            return 5;
                        }
                    }
                }
            }
            if slurp {
                inputs = vec![JsonVal::Arr(inputs)];
            }
        }
    }

    let mut out = Vec::with_capacity(4096);
    let mut last_val: Option<JsonVal> = None;

    for inp in &inputs {
        let results = match eval_jq(&expr, inp, &env) {
            Ok(v) => v,
            Err(e) => {
                let _ = writeln!(io.stderr, "jq: error: {e}");
                return 5;
            }
        };
        for v in results {
            if raw_output {
                match &v {
                    JsonVal::Str(s) => out.extend_from_slice(s.as_bytes()),
                    _ => format_json(&v, fmt_opts, 0, &mut out),
                }
            } else {
                format_json(&v, fmt_opts, 0, &mut out);
            }
            if raw_output0 {
                out.push(0);
            } else if !join_output {
                out.push(b'\n');
            }
            last_val = Some(v);
        }
    }

    let _ = io.stdout.write_slab(DataSlab::from_vec(out));

    if exit_status {
        match last_val {
            None => 4,
            Some(JsonVal::Null) | Some(JsonVal::Bool(false)) => 1,
            Some(_) => 0,
        }
    } else {
        0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use maxcore_os::PathCache;
    use maxcore_pipe::IoTable;
    use maxsh_lang::ShellOpts;
    use std::path::PathBuf;
    use std::sync::Arc;

    fn run_jq(args: &[&str], stdin: &str) -> (i32, String) {
        let state = ShellState::new(
            PathBuf::from("."),
            Vec::<(String, String)>::new(),
            ShellOpts::bash_default(),
            Arc::new(PathCache::new()),
        );
        let (mut io, out_buf, _err) = IoTable::captured(IoReader::from_bytes(stdin.as_bytes().to_vec()));
        let a: Vec<String> = args.iter().map(|s| s.to_string()).collect();
        let rc = cmd_jq(&a, &state, &mut io);
        let s = String::from_utf8(out_buf.lock().unwrap().clone()).unwrap();
        (rc, s)
    }

    #[test]
    fn jq_core_queries_and_pipelines() {
        let data = r#"{"users":[{"name":"alice","score":95},{"name":"bob","score":40},{"name":"carol","score":88}]}"#;
        let (rc, out) = run_jq(
            &["-r", ".users | map(select(.score >= 80)) | sort_by(.score) | reverse | .[].name"],
            data,
        );
        assert_eq!(rc, 0);
        assert_eq!(out, "alice\ncarol\n");

        let (rc, out) = run_jq(
            &["-c", "{total: (.users | map(.score) | add), top: (.users | max_by(.score) | .name)}"],
            data,
        );
        assert_eq!(rc, 0);
        assert_eq!(out, "{\"total\":223,\"top\":\"alice\"}\n");
    }

    #[test]
    fn jq_updates_interp_reduce_and_formats() {
        let (rc, out) = run_jq(
            &["-c", ".a += 10 | del(.b) | .c = \"hi \\(.a)\""],
            r#"{"a":5,"b":99}"#,
        );
        assert_eq!(rc, 0);
        assert_eq!(out, "{\"a\":15,\"c\":\"hi 15\"}\n");

        let (rc, out) = run_jq(
            &["-n", "reduce range(1; 6) as $x (0; . + $x)"],
            "",
        );
        assert_eq!(rc, 0);
        assert_eq!(out, "15\n");

        let (rc, out) = run_jq(
            &["-r", "@base64"],
            "\"hello\"",
        );
        assert_eq!(rc, 0);
        assert_eq!(out, "aGVsbG8=\n");

        let (rc, out) = run_jq(
            &["-r", "@csv"],
            r#"["a,b", 12, true, null]"#,
        );
        assert_eq!(rc, 0);
        assert_eq!(out, "\"a,b\",12,true,\n");

        let (rc, out) = run_jq(
            &["-c", "to_entries | map(.value |= . * 2) | from_entries"],
            r#"{"x":3,"y":4}"#,
        );
        assert_eq!(rc, 0);
        assert_eq!(out, "{\"x\":6,\"y\":8}\n");
    }

    #[test]
    fn jq_flags_slurp_arg_exit_status() {
        let (rc, out) = run_jq(&["-sc", "add"], "1\n2\n3\n");
        assert_eq!(rc, 0);
        assert_eq!(out, "6\n");

        let (rc, out) = run_jq(&["-rn", "--arg", "who", "agent", "\"hi \\($who)\""], "");
        assert_eq!(rc, 0);
        assert_eq!(out, "hi agent\n");

        let (rc, _) = run_jq(&["-e", ".missing"], "{}");
        assert_eq!(rc, 1);

        let (rc, out) = run_jq(&["-c", "def dbl: . * 2; [1,2,3] | map(dbl)"], "null");
        assert_eq!(rc, 0);
        assert_eq!(out, "[2,4,6]\n");
    }
}
