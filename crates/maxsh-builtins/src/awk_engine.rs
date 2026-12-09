//! High-speed pre-compiled AST AWK interpreter with interned dense variable slots,
//! zero-allocation `memchr` byte field slicing, and fast numeric evaluation path.

use std::cmp::Ordering;
use std::collections::{BTreeMap, HashMap};
use std::io::Write;
use std::sync::Arc;

use maxcore_os::resolve_path;
use maxcore_pipe::{CancelToken, DataSlab, IoReader, IoTable};
use maxsh_lang::ShellState;
use regex_automata::meta::Regex;

#[derive(Clone, Debug)]
enum AwkVal {
    Num(f64),
    Str(String),
    /// Empty uninitialized value (0.0 numerically, "" as string)
    Uninit,
}

impl AwkVal {
    #[inline(always)]
    fn as_f64(&self) -> f64 {
        match self {
            Self::Num(n) => *n,
            Self::Str(s) => fast_parse_f64(s.as_bytes()),
            Self::Uninit => 0.0,
        }
    }

    #[inline]
    fn write_to(&self, out: &mut Vec<u8>) {
        match self {
            Self::Str(s) => out.extend_from_slice(s.as_bytes()),
            Self::Uninit => {}
            Self::Num(n) => write_awk_num(*n, out),
        }
    }

    #[inline]
    fn as_str(&self) -> String {
        match self {
            Self::Str(s) => s.clone(),
            Self::Uninit => String::new(),
            Self::Num(n) => {
                let mut tmp = Vec::with_capacity(24);
                write_awk_num(*n, &mut tmp);
                String::from_utf8(tmp).unwrap_or_default()
            }
        }
    }

    #[inline(always)]
    fn is_truthy(&self) -> bool {
        match self {
            Self::Num(n) => *n != 0.0,
            Self::Str(s) => !s.is_empty() && s != "0",
            Self::Uninit => false,
        }
    }
}

#[inline]
fn write_awk_num(n: f64, out: &mut Vec<u8>) {
    if n.fract() == 0.0 && n.abs() < 9e15 {
        let mut v = n as i64;
        if v == 0 {
            out.push(b'0');
            return;
        }
        if v < 0 {
            out.push(b'-');
            v = v.wrapping_neg();
        }
        let mut u = v as u64;
        let mut tmp = [0u8; 20];
        let mut pos = 20;
        while u > 0 {
            pos -= 1;
            tmp[pos] = b'0' + (u % 10) as u8;
            u /= 10;
        }
        out.extend_from_slice(&tmp[pos..]);
    } else {
        let _ = write!(out, "{n}");
    }
}

#[inline]
fn fast_parse_f64(s: &[u8]) -> f64 {
    let mut i = 0;
    while i < s.len() && (s[i] == b' ' || s[i] == b'\t') {
        i += 1;
    }
    if i >= s.len() {
        return 0.0;
    }
    let start = i;
    let neg = if s[i] == b'-' {
        i += 1;
        true
    } else if s[i] == b'+' {
        i += 1;
        false
    } else {
        false
    };
    let d_start = i;
    let mut acc: u64 = 0;
    while i < s.len() && s[i].is_ascii_digit() {
        if i - d_start < 18 {
            acc = acc * 10 + (s[i] - b'0') as u64;
        }
        i += 1;
    }
    let digits = i - d_start;
    if digits > 0 && digits <= 18 && (i >= s.len() || !matches!(s[i], b'.' | b'e' | b'E')) {
        let v = acc as f64;
        return if neg { -v } else { v };
    }
    let mut end = i;
    if end < s.len() && s[end] == b'.' {
        end += 1;
        while end < s.len() && s[end].is_ascii_digit() {
            end += 1;
        }
    }
    if end < s.len() && (s[end] == b'e' || s[end] == b'E') {
        let save = end;
        end += 1;
        if end < s.len() && (s[end] == b'+' || s[end] == b'-') {
            end += 1;
        }
        let exp_d = end;
        while end < s.len() && s[end].is_ascii_digit() {
            end += 1;
        }
        if end == exp_d {
            end = save;
        }
    }
    std::str::from_utf8(&s[start..end])
        .ok()
        .and_then(|t| t.parse::<f64>().ok())
        .unwrap_or(0.0)
}

#[derive(Clone)]
enum FsMode {
    Whitespace,
    SingleByte(u8),
    Regex(Regex),
    Literal(String),
}

impl FsMode {
    fn from_str(fs: &str) -> Self {
        if fs == " " {
            Self::Whitespace
        } else if fs.len() == 1 {
            Self::SingleByte(fs.as_bytes()[0])
        } else if let Ok(re) = Regex::new(fs) {
            Self::Regex(re)
        } else {
            Self::Literal(fs.to_string())
        }
    }
}

#[derive(Clone, Copy, Debug)]
enum SpecialVar {
    Nr,
    Fnr,
    Nf,
    Fs,
    Ofs,
    Ors,
    Filename,
}

#[derive(Clone, Copy, Debug)]
enum AssignOp {
    Set,
    Add,
    Sub,
    Mul,
    Div,
    Mod,
}

#[derive(Clone, Copy, Debug)]
enum BinOp {
    Add,
    Sub,
    Mul,
    Div,
    Mod,
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
}

#[derive(Clone)]
enum AwkExpr {
    Num(f64),
    Str(String),
    Var(usize),
    Special(SpecialVar),
    FieldConst(usize),
    FieldDyn(Box<AwkExpr>),
    ArrGet {
        arr: usize,
        key: Box<AwkExpr>,
    },
    AssignVar {
        slot: usize,
        op: AssignOp,
        rhs: Box<AwkExpr>,
    },
    AssignSpecial {
        sp: SpecialVar,
        op: AssignOp,
        rhs: Box<AwkExpr>,
    },
    AssignArr {
        arr: usize,
        key: Box<AwkExpr>,
        op: AssignOp,
        rhs: Box<AwkExpr>,
    },
    PostIncVar(usize, f64),
    PostIncArr {
        arr: usize,
        key: Box<AwkExpr>,
        delta: f64,
    },
    Not(Box<AwkExpr>),
    Neg(Box<AwkExpr>),
    BinOp(BinOp, Box<AwkExpr>, Box<AwkExpr>),
    Concat(Box<AwkExpr>, Box<AwkExpr>),
    LogAnd(Box<AwkExpr>, Box<AwkExpr>),
    LogOr(Box<AwkExpr>, Box<AwkExpr>),
    Ternary(Box<AwkExpr>, Box<AwkExpr>, Box<AwkExpr>),
    MatchLit {
        lhs: Box<AwkExpr>,
        re: Regex,
        negate: bool,
    },
    MatchDyn {
        lhs: Box<AwkExpr>,
        pat: Box<AwkExpr>,
        negate: bool,
    },
    Call {
        name: String,
        args: Vec<AwkExpr>,
    },
}

#[derive(Clone)]
enum AwkStmt {
    Expr(AwkExpr),
    PrintLine,
    Print(Vec<AwkExpr>),
    Printf(Vec<AwkExpr>),
    If {
        cond: AwkExpr,
        then_body: Vec<AwkStmt>,
        else_body: Vec<AwkStmt>,
    },
    ForIn {
        var_slot: usize,
        arr_slot: usize,
        body: Vec<AwkStmt>,
    },
    CFor {
        init: Option<Box<AwkStmt>>,
        cond: Option<AwkExpr>,
        step: Option<Box<AwkStmt>>,
        body: Vec<AwkStmt>,
    },
    While {
        cond: AwkExpr,
        body: Vec<AwkStmt>,
    },
    Next,
    Exit(Option<AwkExpr>),
}

enum AwkRuleKind {
    Begin,
    End,
    Always,
    Regex(Regex),
    Expr(AwkExpr),
}

struct AwkRule {
    kind: AwkRuleKind,
    body: Vec<AwkStmt>,
}

struct AwkCompiler {
    var_map: HashMap<String, usize>,
    arr_map: HashMap<String, usize>,
}

impl AwkCompiler {
    fn new() -> Self {
        Self {
            var_map: HashMap::new(),
            arr_map: HashMap::new(),
        }
    }

    fn intern_var(&mut self, name: &str) -> usize {
        if let Some(&id) = self.var_map.get(name) {
            return id;
        }
        let id = self.var_map.len();
        self.var_map.insert(name.to_string(), id);
        id
    }

    fn intern_arr(&mut self, name: &str) -> usize {
        if let Some(&id) = self.arr_map.get(name) {
            return id;
        }
        let id = self.arr_map.len();
        self.arr_map.insert(name.to_string(), id);
        id
    }

    fn compile_block(&mut self, block: &str) -> Vec<AwkStmt> {
        let mut out = Vec::new();
        for stmt in split_awk_stmts(block) {
            let s = stmt.trim();
            if !s.is_empty() {
                out.push(self.compile_stmt(s));
            }
        }
        out
    }

    fn compile_stmt(&mut self, s: &str) -> AwkStmt {
        if s == "next" {
            return AwkStmt::Next;
        }
        if s == "exit" {
            return AwkStmt::Exit(None);
        }
        if let Some(rest) = s.strip_prefix("exit ") {
            return AwkStmt::Exit(Some(self.compile_expr(rest.trim())));
        }
        // `if (cond) body [else body2]`
        if let Some(rest) = s.strip_prefix("if") {
            let r = rest.trim_start();
            if let Some(inner) = r.strip_prefix('(') {
                if let Some(close) = find_matching_paren(inner) {
                    let cond = self.compile_expr(&inner[..close]);
                    let after = inner[close + 1..].trim();
                    let (then_s, else_s) = split_if_else(after);
                    let then_body = self.compile_block(strip_outer_braces(then_s));
                    let else_body = else_s
                        .map(|e| self.compile_block(strip_outer_braces(e)))
                        .unwrap_or_default();
                    return AwkStmt::If {
                        cond,
                        then_body,
                        else_body,
                    };
                }
            }
        }
        // `while (cond) body`
        if let Some(rest) = s.strip_prefix("while") {
            let r = rest.trim_start();
            if let Some(inner) = r.strip_prefix('(') {
                if let Some(close) = find_matching_paren(inner) {
                    let cond = self.compile_expr(&inner[..close]);
                    let body_s = strip_outer_braces(inner[close + 1..].trim());
                    return AwkStmt::While {
                        cond,
                        body: self.compile_block(body_s),
                    };
                }
            }
        }
        // `for (...) body`
        if let Some(rest) = s.strip_prefix("for") {
            let r = rest.trim_start();
            if let Some(inner) = r.strip_prefix('(') {
                if let Some(close) = find_matching_paren(inner) {
                    let header = inner[..close].trim();
                    let body_s = strip_outer_braces(inner[close + 1..].trim());
                    if let Some((var, arr)) = header.split_once(" in ") {
                        let var_slot = self.intern_var(var.trim());
                        let arr_slot = self.intern_arr(arr.trim());
                        let body = self.compile_block(body_s);
                        return AwkStmt::ForIn {
                            var_slot,
                            arr_slot,
                            body,
                        };
                    }
                    let parts: Vec<&str> = header.splitn(3, ';').collect();
                    if parts.len() == 3 {
                        let init = if parts[0].trim().is_empty() {
                            None
                        } else {
                            Some(Box::new(self.compile_stmt(parts[0].trim())))
                        };
                        let cond = if parts[1].trim().is_empty() {
                            None
                        } else {
                            Some(self.compile_expr(parts[1].trim()))
                        };
                        let step = if parts[2].trim().is_empty() {
                            None
                        } else {
                            Some(Box::new(self.compile_stmt(parts[2].trim())))
                        };
                        let body = self.compile_block(body_s);
                        return AwkStmt::CFor {
                            init,
                            cond,
                            step,
                            body,
                        };
                    }
                }
            }
        }
        if s == "print" {
            return AwkStmt::PrintLine;
        }
        if let Some(rest) = s.strip_prefix("print ").or_else(|| s.strip_prefix("print\t")) {
            let args = split_awk_csv(rest.trim())
                .into_iter()
                .map(|a| self.compile_expr(&a))
                .collect();
            return AwkStmt::Print(args);
        }
        if let Some(rest) = s.strip_prefix("printf ").or_else(|| s.strip_prefix("printf\t")) {
            let args = split_awk_csv(rest.trim())
                .into_iter()
                .map(|a| self.compile_expr(&a))
                .collect();
            return AwkStmt::Printf(args);
        }
        AwkStmt::Expr(self.compile_expr(s))
    }

    fn compile_expr(&mut self, raw: &str) -> AwkExpr {
        let s = raw.trim();
        if s.is_empty() {
            return AwkExpr::Num(0.0);
        }
        if s.starts_with('(') && s.ends_with(')') && find_matching_paren(&s[1..]) == Some(s.len() - 2)
        {
            return self.compile_expr(&s[1..s.len() - 1]);
        }

        // Assignment operators
        for (op_str, aop) in [
            ("+=", AssignOp::Add),
            ("-=", AssignOp::Sub),
            ("*=", AssignOp::Mul),
            ("/=", AssignOp::Div),
            ("%=", AssignOp::Mod),
            ("=", AssignOp::Set),
        ] {
            if let Some(pos) = find_top_op(s, op_str) {
                let bytes = s.as_bytes();
                if op_str.len() == 1 {
                    if (pos > 0
                        && matches!(
                            bytes[pos - 1],
                            b'=' | b'!' | b'<' | b'>' | b'+' | b'-' | b'*' | b'/' | b'%' | b'~'
                        ))
                        || (pos + 1 < bytes.len() && bytes[pos + 1] == b'=')
                    {
                        continue;
                    }
                }
                let lhs = s[..pos].trim();
                let rhs = Box::new(self.compile_expr(&s[pos + op_str.len()..]));
                return self.compile_assign(lhs, aop, rhs);
            }
        }

        // Ternary `c ? t : f`
        if let Some(qpos) = find_top_op(s, "?") {
            if let Some(cpos) = find_top_op(&s[qpos + 1..], ":") {
                let c = Box::new(self.compile_expr(&s[..qpos]));
                let t = Box::new(self.compile_expr(&s[qpos + 1..qpos + 1 + cpos]));
                let f = Box::new(self.compile_expr(&s[qpos + 2 + cpos..]));
                return AwkExpr::Ternary(c, t, f);
            }
        }

        // Logical OR / AND
        if let Some(pos) = find_top_op(s, "||") {
            let l = Box::new(self.compile_expr(&s[..pos]));
            let r = Box::new(self.compile_expr(&s[pos + 2..]));
            return AwkExpr::LogOr(l, r);
        }
        if let Some(pos) = find_top_op(s, "&&") {
            let l = Box::new(self.compile_expr(&s[..pos]));
            let r = Box::new(self.compile_expr(&s[pos + 2..]));
            return AwkExpr::LogAnd(l, r);
        }

        // Regex match `~` / `!~`
        if let Some(pos) = find_top_op(s, "!~") {
            let lhs = Box::new(self.compile_expr(&s[..pos]));
            let rhs_s = s[pos + 2..].trim();
            if rhs_s.starts_with('/') && rhs_s.ends_with('/') && rhs_s.len() >= 2 {
                if let Ok(re) = Regex::new(&rhs_s[1..rhs_s.len() - 1]) {
                    return AwkExpr::MatchLit {
                        lhs,
                        re,
                        negate: true,
                    };
                }
            }
            let pat = Box::new(self.compile_expr(rhs_s));
            return AwkExpr::MatchDyn {
                lhs,
                pat,
                negate: true,
            };
        }
        if let Some(pos) = find_top_op(s, "~") {
            let lhs = Box::new(self.compile_expr(&s[..pos]));
            let rhs_s = s[pos + 1..].trim();
            if rhs_s.starts_with('/') && rhs_s.ends_with('/') && rhs_s.len() >= 2 {
                if let Ok(re) = Regex::new(&rhs_s[1..rhs_s.len() - 1]) {
                    return AwkExpr::MatchLit {
                        lhs,
                        re,
                        negate: false,
                    };
                }
            }
            let pat = Box::new(self.compile_expr(rhs_s));
            return AwkExpr::MatchDyn {
                lhs,
                pat,
                negate: false,
            };
        }

        // Comparisons
        for (op_s, bop) in [
            ("==", BinOp::Eq),
            ("!=", BinOp::Ne),
            ("<=", BinOp::Le),
            (">=", BinOp::Ge),
            ("<", BinOp::Lt),
            (">", BinOp::Gt),
        ] {
            if let Some(pos) = find_top_op(s, op_s) {
                let l = Box::new(self.compile_expr(&s[..pos]));
                let r = Box::new(self.compile_expr(&s[pos + op_s.len()..]));
                return AwkExpr::BinOp(bop, l, r);
            }
        }

        // Implicit string concatenation (POSIX precedence: looser than +/-, tighter than comparisons)
        if let Some(pos) = find_top_concat(s) {
            let l = Box::new(self.compile_expr(&s[..pos]));
            let r = Box::new(self.compile_expr(&s[pos..]));
            return AwkExpr::Concat(l, r);
        }

        // Add / Sub
        if let Some((pos, op)) = find_top_addsub(s) {
            let l = Box::new(self.compile_expr(&s[..pos]));
            let r = Box::new(self.compile_expr(&s[pos + 1..]));
            let bop = if op == b'+' { BinOp::Add } else { BinOp::Sub };
            return AwkExpr::BinOp(bop, l, r);
        }

        // Mul / Div / Mod
        if let Some((pos, op)) = find_top_muldiv(s) {
            let l = Box::new(self.compile_expr(&s[..pos]));
            let r = Box::new(self.compile_expr(&s[pos + 1..]));
            let bop = match op {
                b'*' => BinOp::Mul,
                b'/' => BinOp::Div,
                _ => BinOp::Mod,
            };
            return AwkExpr::BinOp(bop, l, r);
        }

        // Postfix `++` / `--`
        if let Some(lhs) = s.strip_suffix("++") {
            return self.compile_inc(lhs.trim(), 1.0);
        }
        if let Some(lhs) = s.strip_suffix("--") {
            return self.compile_inc(lhs.trim(), -1.0);
        }
        if let Some(lhs) = s.strip_prefix("++") {
            return self.compile_inc(lhs.trim(), 1.0);
        }
        if let Some(lhs) = s.strip_prefix("--") {
            return self.compile_inc(lhs.trim(), -1.0);
        }

        // Unary `!` / `-`
        if let Some(rest) = s.strip_prefix('!') {
            return AwkExpr::Not(Box::new(self.compile_expr(rest)));
        }
        if let Some(rest) = s.strip_prefix('-') {
            if !rest.is_empty() && !rest.as_bytes()[0].is_ascii_digit() {
                return AwkExpr::Neg(Box::new(self.compile_expr(rest)));
            }
        }

        // String literal
        if s.starts_with('"') && s.ends_with('"') && s.len() >= 2 {
            return AwkExpr::Str(unescape_awk_str(&s[1..s.len() - 1]));
        }
        // Number literal
        if let Ok(n) = s.parse::<f64>() {
            return AwkExpr::Num(n);
        }
        // Field reference `$0`, `$1`, `$NF`, `$(expr)`
        if let Some(rest) = s.strip_prefix('$') {
            if let Ok(k) = rest.parse::<usize>() {
                return AwkExpr::FieldConst(k);
            }
            return AwkExpr::FieldDyn(Box::new(self.compile_expr(rest)));
        }
        // Builtin function calls
        if let Some(lp) = s.find('(') {
            if s.ends_with(')') {
                let fname = s[..lp].trim().to_string();
                let inner = &s[lp + 1..s.len() - 1];
                let args = split_awk_csv(inner)
                    .into_iter()
                    .map(|a| self.compile_expr(&a))
                    .collect();
                return AwkExpr::Call { name: fname, args };
            }
        }
        // Array lookup `arr[key]`
        if let Some(lb) = s.find('[') {
            if s.ends_with(']') {
                let arr = self.intern_arr(s[..lb].trim());
                let key = Box::new(self.compile_expr(&s[lb + 1..s.len() - 1]));
                return AwkExpr::ArrGet { arr, key };
            }
        }
        // Special / regular variable
        if let Some(sp) = parse_special_var(s) {
            return AwkExpr::Special(sp);
        }
        AwkExpr::Var(self.intern_var(s))
    }

    fn compile_assign(&mut self, lhs: &str, op: AssignOp, rhs: Box<AwkExpr>) -> AwkExpr {
        if let Some(lb) = lhs.find('[') {
            if lhs.ends_with(']') {
                let arr = self.intern_arr(lhs[..lb].trim());
                let key = Box::new(self.compile_expr(&lhs[lb + 1..lhs.len() - 1]));
                return AwkExpr::AssignArr { arr, key, op, rhs };
            }
        }
        if let Some(sp) = parse_special_var(lhs) {
            return AwkExpr::AssignSpecial { sp, op, rhs };
        }
        let slot = self.intern_var(lhs);
        AwkExpr::AssignVar { slot, op, rhs }
    }

    fn compile_inc(&mut self, lhs: &str, delta: f64) -> AwkExpr {
        if let Some(lb) = lhs.find('[') {
            if lhs.ends_with(']') {
                let arr = self.intern_arr(lhs[..lb].trim());
                let key = Box::new(self.compile_expr(&lhs[lb + 1..lhs.len() - 1]));
                return AwkExpr::PostIncArr { arr, key, delta };
            }
        }
        let slot = self.intern_var(lhs);
        AwkExpr::PostIncVar(slot, delta)
    }
}

fn parse_special_var(s: &str) -> Option<SpecialVar> {
    match s {
        "NR" => Some(SpecialVar::Nr),
        "FNR" => Some(SpecialVar::Fnr),
        "NF" => Some(SpecialVar::Nf),
        "FS" => Some(SpecialVar::Fs),
        "OFS" => Some(SpecialVar::Ofs),
        "ORS" => Some(SpecialVar::Ors),
        "FILENAME" => Some(SpecialVar::Filename),
        _ => None,
    }
}

struct AwkRt {
    slots: Vec<AwkVal>,
    arrays: Vec<BTreeMap<String, AwkVal>>,
    fs: String,
    fs_mode: FsMode,
    ofs: String,
    ors: String,
    filename: String,
    nr: usize,
    fnr: usize,
    /// Reusable field `(start, end)` spans for current record — ZERO alloc per row!
    field_spans: Vec<(usize, usize)>,
    fields_valid: bool,
    out: Vec<u8>,
    exit_code: Option<i32>,
    next_record: bool,
}

impl AwkRt {
    fn new(fs: String, var_count: usize, arr_count: usize) -> Self {
        let fs_mode = FsMode::from_str(&fs);
        Self {
            slots: vec![AwkVal::Uninit; var_count],
            arrays: (0..arr_count).map(|_| BTreeMap::new()).collect(),
            fs,
            fs_mode,
            ofs: " ".to_string(),
            ors: "\n".to_string(),
            filename: String::new(),
            nr: 0,
            fnr: 0,
            field_spans: Vec::with_capacity(32),
            fields_valid: false,
            out: Vec::with_capacity(65536),
            exit_code: None,
            next_record: false,
        }
    }

    #[inline]
    fn split_all_fields(&mut self, line: &[u8]) {
        if self.fields_valid {
            return;
        }
        self.field_spans.clear();
        match &self.fs_mode {
            FsMode::Whitespace => {
                let mut i = 0;
                while i < line.len() {
                    while i < line.len() && (line[i] == b' ' || line[i] == b'\t') {
                        i += 1;
                    }
                    if i >= line.len() {
                        break;
                    }
                    let s = i;
                    while i < line.len() && line[i] != b' ' && line[i] != b'\t' {
                        i += 1;
                    }
                    self.field_spans.push((s, i));
                }
            }
            FsMode::SingleByte(d) => {
                if !line.is_empty() {
                    let delim = *d;
                    let mut pos = 0usize;
                    loop {
                        match memchr::memchr(delim, &line[pos..]) {
                            Some(rel) => {
                                self.field_spans.push((pos, pos + rel));
                                pos += rel + 1;
                            }
                            None => {
                                self.field_spans.push((pos, line.len()));
                                break;
                            }
                        }
                    }
                }
            }
            FsMode::Regex(re) => {
                if !line.is_empty() {
                    let mut pos = 0;
                    for m in re.find_iter(line) {
                        self.field_spans.push((pos, m.start()));
                        pos = m.end();
                    }
                    self.field_spans.push((pos, line.len()));
                }
            }
            FsMode::Literal(sep) => {
                if !line.is_empty() {
                    let sb = sep.as_bytes();
                    if sb.is_empty() {
                        self.field_spans.push((0, line.len()));
                    } else {
                        let mut pos = 0;
                        while let Some(rel) = memchr::memmem::find(&line[pos..], sb) {
                            self.field_spans.push((pos, pos + rel));
                            pos += rel + sb.len();
                        }
                        self.field_spans.push((pos, line.len()));
                    }
                }
            }
        }
        self.fields_valid = true;
    }

    /// Ultra-fast zero-alloc single field byte-slice extraction:
    /// For `SingleByte` (`-F,`) and `Whitespace`, hops directly to field `idx` with `memchr`
    /// without even splitting fields after `idx`!
    #[inline]
    fn field_bytes<'a>(&mut self, line: &'a [u8], idx: usize) -> &'a [u8] {
        if idx == 0 {
            return line;
        }
        if self.fields_valid {
            return self
                .field_spans
                .get(idx - 1)
                .map(|&(s, e)| &line[s..e])
                .unwrap_or(b"");
        }
        match self.fs_mode {
            FsMode::SingleByte(delim) => {
                let target = idx - 1;
                let mut pos = 0usize;
                let mut cur = 0usize;
                while cur < target {
                    match memchr::memchr(delim, &line[pos..]) {
                        Some(rel) => {
                            pos += rel + 1;
                            cur += 1;
                        }
                        None => return b"",
                    }
                }
                let end = memchr::memchr(delim, &line[pos..])
                    .map(|r| pos + r)
                    .unwrap_or(line.len());
                &line[pos..end]
            }
            FsMode::Whitespace => {
                let target = idx - 1;
                let mut i = 0usize;
                let mut cur = 0usize;
                while i < line.len() {
                    while i < line.len() && (line[i] == b' ' || line[i] == b'\t') {
                        i += 1;
                    }
                    if i >= line.len() {
                        return b"";
                    }
                    let s = i;
                    while i < line.len() && line[i] != b' ' && line[i] != b'\t' {
                        i += 1;
                    }
                    if cur == target {
                        return &line[s..i];
                    }
                    cur += 1;
                }
                b""
            }
            _ => {
                self.split_all_fields(line);
                self.field_spans
                    .get(idx - 1)
                    .map(|&(s, e)| &line[s..e])
                    .unwrap_or(b"")
            }
        }
    }

    #[inline]
    fn nf(&mut self, line: &[u8]) -> usize {
        self.split_all_fields(line);
        self.field_spans.len()
    }

    #[inline]
    fn eval_f64(&mut self, expr: &AwkExpr, line: &[u8]) -> f64 {
        match expr {
            AwkExpr::Num(n) => *n,
            AwkExpr::Var(slot) => self.slots[*slot].as_f64(),
            AwkExpr::FieldConst(k) => fast_parse_f64(self.field_bytes(line, *k)),
            AwkExpr::FieldDyn(idx_e) => {
                let k = self.eval_f64(idx_e, line).max(0.0) as usize;
                fast_parse_f64(self.field_bytes(line, k))
            }
            AwkExpr::Special(sp) => match sp {
                SpecialVar::Nr => self.nr as f64,
                SpecialVar::Fnr => self.fnr as f64,
                SpecialVar::Nf => self.nf(line) as f64,
                SpecialVar::Fs => fast_parse_f64(self.fs.as_bytes()),
                SpecialVar::Ofs => fast_parse_f64(self.ofs.as_bytes()),
                SpecialVar::Ors => fast_parse_f64(self.ors.as_bytes()),
                SpecialVar::Filename => fast_parse_f64(self.filename.as_bytes()),
            },
            AwkExpr::BinOp(op, a, b) => match op {
                BinOp::Add => self.eval_f64(a, line) + self.eval_f64(b, line),
                BinOp::Sub => self.eval_f64(a, line) - self.eval_f64(b, line),
                BinOp::Mul => self.eval_f64(a, line) * self.eval_f64(b, line),
                BinOp::Div => {
                    let l = self.eval_f64(a, line);
                    let r = self.eval_f64(b, line);
                    if r == 0.0 { 0.0 } else { l / r }
                }
                BinOp::Mod => {
                    let l = self.eval_f64(a, line);
                    let r = self.eval_f64(b, line);
                    if r == 0.0 { 0.0 } else { l % r }
                }
                _ => self.eval_val(expr, line).as_f64(),
            },
            AwkExpr::Neg(a) => -self.eval_f64(a, line),
            AwkExpr::Not(a) => if self.eval_truthy(a, line) { 0.0 } else { 1.0 },
            AwkExpr::PostIncVar(slot, delta) => {
                let cur = self.slots[*slot].as_f64();
                self.slots[*slot] = AwkVal::Num(cur + *delta);
                cur
            }
            _ => self.eval_val(expr, line).as_f64(),
        }
    }

    #[inline]
    fn eval_truthy(&mut self, expr: &AwkExpr, line: &[u8]) -> bool {
        match expr {
            AwkExpr::BinOp(op, a, b)
                if matches!(
                    op,
                    BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge | BinOp::Eq | BinOp::Ne
                ) =>
            {
                let cmp = if is_numeric_expr(a) || is_numeric_expr(b) {
                    let l = self.eval_f64(a, line);
                    let r = self.eval_f64(b, line);
                    l.partial_cmp(&r).unwrap_or(Ordering::Equal)
                } else {
                    let l = self.eval_val(a, line);
                    let r = self.eval_val(b, line);
                    match (&l, &r) {
                        (AwkVal::Str(sa), AwkVal::Str(sb)) => sa.cmp(sb),
                        _ => l.as_f64().partial_cmp(&r.as_f64()).unwrap_or(Ordering::Equal),
                    }
                };
                match op {
                    BinOp::Eq => cmp == Ordering::Equal,
                    BinOp::Ne => cmp != Ordering::Equal,
                    BinOp::Lt => cmp == Ordering::Less,
                    BinOp::Le => cmp != Ordering::Greater,
                    BinOp::Gt => cmp == Ordering::Greater,
                    BinOp::Ge => cmp != Ordering::Less,
                    _ => unreachable!(),
                }
            }
            AwkExpr::LogAnd(a, b) => self.eval_truthy(a, line) && self.eval_truthy(b, line),
            AwkExpr::LogOr(a, b) => self.eval_truthy(a, line) || self.eval_truthy(b, line),
            AwkExpr::Not(a) => !self.eval_truthy(a, line),
            AwkExpr::MatchLit { lhs, re, negate } => {
                let m = match lhs.as_ref() {
                    AwkExpr::FieldConst(k) => re.is_match(self.field_bytes(line, *k)),
                    _ => re.is_match(self.eval_val(lhs, line).as_str().as_bytes()),
                };
                if *negate { !m } else { m }
            }
            _ => self.eval_val(expr, line).is_truthy(),
        }
    }

    fn eval_val(&mut self, expr: &AwkExpr, line: &[u8]) -> AwkVal {
        match expr {
            AwkExpr::Num(n) => AwkVal::Num(*n),
            AwkExpr::Str(s) => AwkVal::Str(s.clone()),
            AwkExpr::Var(slot) => self.slots[*slot].clone(),
            AwkExpr::Special(sp) => match sp {
                SpecialVar::Nr => AwkVal::Num(self.nr as f64),
                SpecialVar::Fnr => AwkVal::Num(self.fnr as f64),
                SpecialVar::Nf => AwkVal::Num(self.nf(line) as f64),
                SpecialVar::Fs => AwkVal::Str(self.fs.clone()),
                SpecialVar::Ofs => AwkVal::Str(self.ofs.clone()),
                SpecialVar::Ors => AwkVal::Str(self.ors.clone()),
                SpecialVar::Filename => AwkVal::Str(self.filename.clone()),
            },
            AwkExpr::FieldConst(k) => {
                AwkVal::Str(String::from_utf8_lossy(self.field_bytes(line, *k)).into_owned())
            }
            AwkExpr::FieldDyn(idx_e) => {
                let k = self.eval_f64(idx_e, line).max(0.0) as usize;
                AwkVal::Str(String::from_utf8_lossy(self.field_bytes(line, k)).into_owned())
            }
            AwkExpr::ArrGet { arr, key } => {
                let k = self.eval_key_str(key, line);
                self.arrays[*arr]
                    .get(&k)
                    .cloned()
                    .unwrap_or(AwkVal::Uninit)
            }
            AwkExpr::AssignVar { slot, op, rhs } => {
                let val = match op {
                    AssignOp::Set => self.eval_val(rhs, line),
                    AssignOp::Add => AwkVal::Num(self.slots[*slot].as_f64() + self.eval_f64(rhs, line)),
                    AssignOp::Sub => AwkVal::Num(self.slots[*slot].as_f64() - self.eval_f64(rhs, line)),
                    AssignOp::Mul => AwkVal::Num(self.slots[*slot].as_f64() * self.eval_f64(rhs, line)),
                    AssignOp::Div => {
                        let r = self.eval_f64(rhs, line);
                        AwkVal::Num(if r == 0.0 { 0.0 } else { self.slots[*slot].as_f64() / r })
                    }
                    AssignOp::Mod => {
                        let r = self.eval_f64(rhs, line);
                        AwkVal::Num(if r == 0.0 { 0.0 } else { self.slots[*slot].as_f64() % r })
                    }
                };
                self.slots[*slot] = val.clone();
                val
            }
            AwkExpr::AssignSpecial { sp, op, rhs } => {
                let val = match op {
                    AssignOp::Set => self.eval_val(rhs, line),
                    _ => {
                        let cur = self.eval_f64(&AwkExpr::Special(*sp), line);
                        let r = self.eval_f64(rhs, line);
                        AwkVal::Num(apply_num_op(*op, cur, r))
                    }
                };
                match sp {
                    SpecialVar::Fs => {
                        self.fs = val.as_str();
                        self.fs_mode = FsMode::from_str(&self.fs);
                    }
                    SpecialVar::Ofs => self.ofs = val.as_str(),
                    SpecialVar::Ors => self.ors = val.as_str(),
                    SpecialVar::Filename => self.filename = val.as_str(),
                    _ => {}
                }
                val
            }
            AwkExpr::AssignArr { arr, key, op, rhs } => {
                let k = self.eval_key_str(key, line);
                let val = match op {
                    AssignOp::Set => self.eval_val(rhs, line),
                    _ => {
                        let cur = self.arrays[*arr].get(&k).map(|v| v.as_f64()).unwrap_or(0.0);
                        let r = self.eval_f64(rhs, line);
                        AwkVal::Num(apply_num_op(*op, cur, r))
                    }
                };
                self.arrays[*arr].insert(k, val.clone());
                val
            }
            AwkExpr::PostIncVar(slot, delta) => {
                let cur = self.slots[*slot].as_f64();
                self.slots[*slot] = AwkVal::Num(cur + *delta);
                AwkVal::Num(cur)
            }
            AwkExpr::PostIncArr { arr, key, delta } => {
                let k = self.eval_key_str(key, line);
                let entry = self.arrays[*arr].entry(k).or_insert(AwkVal::Num(0.0));
                let cur = entry.as_f64();
                *entry = AwkVal::Num(cur + *delta);
                AwkVal::Num(cur)
            }
            AwkExpr::Not(a) => AwkVal::Num(if self.eval_truthy(a, line) { 0.0 } else { 1.0 }),
            AwkExpr::Neg(a) => AwkVal::Num(-self.eval_f64(a, line)),
            AwkExpr::LogAnd(a, b) => {
                AwkVal::Num(if self.eval_truthy(a, line) && self.eval_truthy(b, line) { 1.0 } else { 0.0 })
            }
            AwkExpr::LogOr(a, b) => {
                AwkVal::Num(if self.eval_truthy(a, line) || self.eval_truthy(b, line) { 1.0 } else { 0.0 })
            }
            AwkExpr::Ternary(c, t, f) => {
                if self.eval_truthy(c, line) {
                    self.eval_val(t, line)
                } else {
                    self.eval_val(f, line)
                }
            }
            AwkExpr::MatchLit { lhs, re, negate } => {
                let m = match lhs.as_ref() {
                    AwkExpr::FieldConst(k) => re.is_match(self.field_bytes(line, *k)),
                    _ => re.is_match(self.eval_val(lhs, line).as_str().as_bytes()),
                };
                AwkVal::Num(if m ^ *negate { 1.0 } else { 0.0 })
            }
            AwkExpr::MatchDyn { lhs, pat, negate } => {
                let ls = self.eval_val(lhs, line).as_str();
                let ps = self.eval_val(pat, line).as_str();
                let m = Regex::new(&ps)
                    .map(|re| re.is_match(ls.as_bytes()))
                    .unwrap_or(false);
                AwkVal::Num(if m ^ *negate { 1.0 } else { 0.0 })
            }
            AwkExpr::BinOp(op, _, _) => match op {
                BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div | BinOp::Mod => {
                    AwkVal::Num(self.eval_f64(expr, line))
                }
                _ => AwkVal::Num(if self.eval_truthy(expr, line) { 1.0 } else { 0.0 }),
            },
            AwkExpr::Concat(l, r) => {
                let mut ls = self.eval_val(l, line).as_str();
                let rs = self.eval_val(r, line).as_str();
                ls.push_str(&rs);
                AwkVal::Str(ls)
            }
            AwkExpr::Call { name, args } => self.eval_call(name, args, line),
        }
    }

    #[inline]
    fn eval_key_str(&mut self, key: &AwkExpr, line: &[u8]) -> String {
        match key {
            AwkExpr::FieldConst(k) => {
                String::from_utf8_lossy(self.field_bytes(line, *k)).into_owned()
            }
            AwkExpr::Str(s) => s.clone(),
            _ => self.eval_val(key, line).as_str(),
        }
    }

    fn eval_call(&mut self, fname: &str, args: &[AwkExpr], line: &[u8]) -> AwkVal {
        match fname {
            "length" => {
                let n = if let Some(a) = args.first() {
                    match a {
                        AwkExpr::FieldConst(k) => {
                            let fb = self.field_bytes(line, *k);
                            if fb.is_ascii() {
                                fb.len()
                            } else {
                                String::from_utf8_lossy(fb).chars().count()
                            }
                        }
                        _ => {
                            let s = self.eval_val(a, line).as_str();
                            if s.is_ascii() { s.len() } else { s.chars().count() }
                        }
                    }
                } else if line.is_ascii() {
                    line.len()
                } else {
                    String::from_utf8_lossy(line).chars().count()
                };
                AwkVal::Num(n as f64)
            }
            "tolower" => {
                let v = args.first().map(|a| self.eval_val(a, line).as_str()).unwrap_or_default();
                AwkVal::Str(v.to_lowercase())
            }
            "toupper" => {
                let v = args.first().map(|a| self.eval_val(a, line).as_str()).unwrap_or_default();
                AwkVal::Str(v.to_uppercase())
            }
            "int" => {
                let v = args.first().map(|a| self.eval_f64(a, line)).unwrap_or(0.0);
                AwkVal::Num(v.trunc())
            }
            "sqrt" => {
                let v = args.first().map(|a| self.eval_f64(a, line)).unwrap_or(0.0);
                AwkVal::Num(v.sqrt())
            }
            "substr" => {
                if args.len() >= 2 {
                    let st = self.eval_val(&args[0], line).as_str();
                    let start = (self.eval_f64(&args[1], line).max(1.0) as usize) - 1;
                    if st.is_ascii() {
                        let s_idx = start.min(st.len());
                        let e_idx = if args.len() >= 3 {
                            let l = self.eval_f64(&args[2], line).max(0.0) as usize;
                            (s_idx + l).min(st.len())
                        } else {
                            st.len()
                        };
                        return AwkVal::Str(st[s_idx..e_idx].to_string());
                    }
                    let chars: Vec<char> = st.chars().collect();
                    let s_idx = start.min(chars.len());
                    let e_idx = if args.len() >= 3 {
                        let l = self.eval_f64(&args[2], line).max(0.0) as usize;
                        (s_idx + l).min(chars.len())
                    } else {
                        chars.len()
                    };
                    return AwkVal::Str(chars[s_idx..e_idx].iter().collect());
                }
                AwkVal::Str(String::new())
            }
            "index" => {
                if args.len() >= 2 {
                    let hay = self.eval_val(&args[0], line).as_str();
                    let ned = self.eval_val(&args[1], line).as_str();
                    let pos = hay.find(&ned).map(|i| i + 1).unwrap_or(0);
                    return AwkVal::Num(pos as f64);
                }
                AwkVal::Num(0.0)
            }
            "sprintf" => {
                if let Some(fmt_e) = args.first() {
                    let fmt = self.eval_val(fmt_e, line).as_str();
                    let vals: Vec<AwkVal> = args[1..].iter().map(|e| self.eval_val(e, line)).collect();
                    return AwkVal::Str(format_awk_printf(&fmt, &vals));
                }
                AwkVal::Str(String::new())
            }
            _ => AwkVal::Num(0.0),
        }
    }

    #[inline]
    fn exec_stmts(&mut self, stmts: &[AwkStmt], line: &[u8]) {
        for stmt in stmts {
            if self.exit_code.is_some() || self.next_record {
                return;
            }
            self.exec_stmt(stmt, line);
        }
    }

    #[inline]
    fn exec_stmt(&mut self, stmt: &AwkStmt, line: &[u8]) {
        match stmt {
            AwkStmt::Expr(expr) => {
                // Ultra-fast statement-level side-effect dispatch (avoids cloning AwkVal!)
                match expr {
                    AwkExpr::AssignVar { slot, op, rhs } => {
                        match op {
                            AssignOp::Add => {
                                let v = self.slots[*slot].as_f64() + self.eval_f64(rhs, line);
                                self.slots[*slot] = AwkVal::Num(v);
                            }
                            AssignOp::Sub => {
                                let v = self.slots[*slot].as_f64() - self.eval_f64(rhs, line);
                                self.slots[*slot] = AwkVal::Num(v);
                            }
                            AssignOp::Mul => {
                                let v = self.slots[*slot].as_f64() * self.eval_f64(rhs, line);
                                self.slots[*slot] = AwkVal::Num(v);
                            }
                            AssignOp::Set => {
                                self.slots[*slot] = self.eval_val(rhs, line);
                            }
                            _ => {
                                let _ = self.eval_val(expr, line);
                            }
                        }
                    }
                    AwkExpr::PostIncVar(slot, delta) => {
                        let cur = self.slots[*slot].as_f64();
                        self.slots[*slot] = AwkVal::Num(cur + *delta);
                    }
                    AwkExpr::PostIncArr { arr, key, delta } => {
                        let k = self.eval_key_str(key, line);
                        let entry = self.arrays[*arr].entry(k).or_insert(AwkVal::Num(0.0));
                        let cur = entry.as_f64();
                        *entry = AwkVal::Num(cur + *delta);
                    }
                    _ => {
                        let _ = self.eval_val(expr, line);
                    }
                }
            }
            AwkStmt::PrintLine => {
                self.out.extend_from_slice(line);
                self.out.extend_from_slice(self.ors.as_bytes());
            }
            AwkStmt::Print(args) => {
                let ofs = self.ofs.clone();
                let ors = self.ors.clone();
                for (i, a) in args.iter().enumerate() {
                    if i > 0 {
                        self.out.extend_from_slice(ofs.as_bytes());
                    }
                    match a {
                        AwkExpr::FieldConst(k) => {
                            let fb = self.field_bytes(line, *k);
                            self.out.extend_from_slice(fb);
                        }
                        AwkExpr::Var(slot) => {
                            let v = self.slots[*slot].clone();
                            v.write_to(&mut self.out);
                        }
                        _ => {
                            let v = self.eval_val(a, line);
                            v.write_to(&mut self.out);
                        }
                    }
                }
                self.out.extend_from_slice(ors.as_bytes());
            }
            AwkStmt::Printf(args) => {
                if let Some(fmt_e) = args.first() {
                    let fmt = self.eval_val(fmt_e, line).as_str();
                    let vals: Vec<AwkVal> =
                        args[1..].iter().map(|e| self.eval_val(e, line)).collect();
                    let formatted = format_awk_printf(&fmt, &vals);
                    self.out.extend_from_slice(formatted.as_bytes());
                }
            }
            AwkStmt::If {
                cond,
                then_body,
                else_body,
            } => {
                if self.eval_truthy(cond, line) {
                    self.exec_stmts(then_body, line);
                } else if !else_body.is_empty() {
                    self.exec_stmts(else_body, line);
                }
            }
            AwkStmt::ForIn {
                var_slot,
                arr_slot,
                body,
            } => {
                let keys: Vec<String> = self.arrays[*arr_slot].keys().cloned().collect();
                for k in keys {
                    if self.exit_code.is_some() || self.next_record {
                        break;
                    }
                    self.slots[*var_slot] = AwkVal::Str(k);
                    self.exec_stmts(body, line);
                }
            }
            AwkStmt::CFor {
                init,
                cond,
                step,
                body,
            } => {
                if let Some(i) = init {
                    self.exec_stmt(i, line);
                }
                let mut guard = 0usize;
                while guard < 1_000_000 && self.exit_code.is_none() && !self.next_record {
                    if let Some(c) = cond {
                        if !self.eval_truthy(c, line) {
                            break;
                        }
                    }
                    self.exec_stmts(body, line);
                    if let Some(st) = step {
                        self.exec_stmt(st, line);
                    }
                    guard += 1;
                }
            }
            AwkStmt::While { cond, body } => {
                let mut guard = 0usize;
                while guard < 1_000_000 && self.exit_code.is_none() && !self.next_record {
                    if !self.eval_truthy(cond, line) {
                        break;
                    }
                    self.exec_stmts(body, line);
                    guard += 1;
                }
            }
            AwkStmt::Next => {
                self.next_record = true;
            }
            AwkStmt::Exit(code_e) => {
                let c = code_e
                    .as_ref()
                    .map(|e| self.eval_f64(e, line) as i32)
                    .unwrap_or(0);
                self.exit_code = Some(c);
            }
        }
    }
}

#[inline(always)]
fn is_numeric_expr(e: &AwkExpr) -> bool {
    matches!(
        e,
        AwkExpr::Num(_)
            | AwkExpr::Special(SpecialVar::Nr | SpecialVar::Fnr | SpecialVar::Nf)
            | AwkExpr::BinOp(
                BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div | BinOp::Mod,
                _,
                _
            )
    )
}

#[inline(always)]
fn apply_num_op(op: AssignOp, cur: f64, r: f64) -> f64 {
    match op {
        AssignOp::Set => r,
        AssignOp::Add => cur + r,
        AssignOp::Sub => cur - r,
        AssignOp::Mul => cur * r,
        AssignOp::Div => if r == 0.0 { 0.0 } else { cur / r },
        AssignOp::Mod => if r == 0.0 { 0.0 } else { cur % r },
    }
}

pub fn cmd_awk(
    args: &[String],
    state: &ShellState,
    io: &mut IoTable,
    cancel: &Arc<CancelToken>,
) -> i32 {
    let mut fs = " ".to_string();
    let mut init_vars: Vec<(String, String)> = Vec::new();
    let mut program: Option<String> = None;
    let mut files: Vec<String> = Vec::new();

    let mut i = 0;
    while i < args.len() {
        let a = &args[i];
        if a == "-F" {
            if let Some(v) = args.get(i + 1) {
                fs = v.clone();
            }
            i += 2;
        } else if let Some(v) = a.strip_prefix("-F") {
            fs = v.to_string();
            i += 1;
        } else if a == "-v" {
            if let Some(v) = args.get(i + 1) {
                if let Some((k, val)) = v.split_once('=') {
                    init_vars.push((k.to_string(), val.to_string()));
                }
            }
            i += 2;
        } else if a == "-f" {
            if let Some(f) = args.get(i + 1) {
                if let Ok(s) = std::fs::read_to_string(resolve_path(&state.cwd, f)) {
                    program = Some(s);
                }
            }
            i += 2;
        } else if a == "--" {
            files.extend(args[i + 1..].iter().cloned());
            break;
        } else if program.is_none() && !a.starts_with('-') {
            program = Some(a.clone());
            i += 1;
        } else {
            files.push(a.clone());
            i += 1;
        }
    }

    let Some(prog) = program else {
        let _ = writeln!(io.stderr, "awk: missing program");
        return 1;
    };

    let mut compiler = AwkCompiler::new();
    let init_slots: Vec<(Option<SpecialVar>, Option<usize>, String)> = init_vars
        .into_iter()
        .map(|(k, v)| {
            if let Some(sp) = parse_special_var(&k) {
                (Some(sp), None, v)
            } else {
                let id = compiler.intern_var(&k);
                (None, Some(id), v)
            }
        })
        .collect();

    let rules = match parse_and_compile_awk(&prog, &mut compiler) {
        Ok(r) => r,
        Err(e) => {
            let _ = writeln!(io.stderr, "awk: {e}");
            return 1;
        }
    };

    let mut rt = AwkRt::new(fs, compiler.var_map.len(), compiler.arr_map.len());
    for (sp_opt, slot_opt, v) in init_slots {
        if let Some(sp) = sp_opt {
            match sp {
                SpecialVar::Fs => {
                    rt.fs = v;
                    rt.fs_mode = FsMode::from_str(&rt.fs);
                }
                SpecialVar::Ofs => rt.ofs = v,
                SpecialVar::Ors => rt.ors = v,
                _ => {}
            }
        } else if let Some(slot) = slot_opt {
            rt.slots[slot] = AwkVal::Str(v);
        }
    }

    // Run BEGIN rules
    for r in &rules {
        if matches!(r.kind, AwkRuleKind::Begin) {
            rt.exec_stmts(&r.body, b"");
            if rt.exit_code.is_some() {
                break;
            }
        }
    }

    let rec_rules: Vec<&AwkRule> = rules
        .iter()
        .filter(|r| !matches!(r.kind, AwkRuleKind::Begin | AwkRuleKind::End))
        .collect();

    if !rec_rules.is_empty() && rt.exit_code.is_none() {
        let run_data = |data: &[u8], rt: &mut AwkRt| {
            rt.fnr = 0;
            let mut pos = 0;
            while pos < data.len() && rt.exit_code.is_none() && !cancel.is_cancelled() {
                let end = memchr::memchr(b'\n', &data[pos..])
                    .map(|r| pos + r)
                    .unwrap_or(data.len());
                let mut line = &data[pos..end];
                if line.ends_with(b"\r") {
                    line = &line[..line.len() - 1];
                }
                rt.nr += 1;
                rt.fnr += 1;
                rt.fields_valid = false;
                rt.next_record = false;
                for r in &rec_rules {
                    let matched = match &r.kind {
                        AwkRuleKind::Always => true,
                        AwkRuleKind::Regex(re) => re.is_match(line),
                        AwkRuleKind::Expr(e) => rt.eval_truthy(e, line),
                        _ => false,
                    };
                    if matched {
                        rt.exec_stmts(&r.body, line);
                        if rt.exit_code.is_some() || rt.next_record {
                            break;
                        }
                    }
                }
                pos = if end < data.len() { end + 1 } else { data.len() };
            }
        };

        if files.is_empty() {
            if let Ok(slab) = io.stdin.read_all_slab() {
                run_data(slab.as_slice(), &mut rt);
            }
        } else {
            for f in &files {
                let slab = if f == "-" {
                    io.stdin.read_all_slab().ok()
                } else {
                    match IoReader::open_path(&resolve_path(&state.cwd, f))
                        .and_then(|mut r| r.read_all_slab())
                    {
                        Ok(s) => Some(s),
                        Err(e) => {
                            let _ = writeln!(io.stderr, "awk: {f}: {e}");
                            return 1;
                        }
                    }
                };
                if let Some(s) = slab {
                    rt.filename = f.clone();
                    run_data(s.as_slice(), &mut rt);
                    if rt.exit_code.is_some() {
                        break;
                    }
                }
            }
        }
    }

    // Run END rules
    let saved_exit = rt.exit_code.take();
    for r in &rules {
        if matches!(r.kind, AwkRuleKind::End) {
            rt.exec_stmts(&r.body, b"");
        }
    }

    let code = rt.exit_code.or(saved_exit).unwrap_or(0);
    let _ = io.stdout.write_slab(DataSlab::from_vec(rt.out));
    code
}

fn parse_and_compile_awk(prog: &str, compiler: &mut AwkCompiler) -> Result<Vec<AwkRule>, String> {
    let mut rules = Vec::new();
    let b = prog.as_bytes();
    let mut i = 0;
    while i < b.len() {
        while i < b.len() && (b[i].is_ascii_whitespace() || b[i] == b';') {
            i += 1;
        }
        if i >= b.len() {
            break;
        }
        if b[i] == b'#' {
            while i < b.len() && b[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        let pat_start = i;
        let mut pat_end = i;
        if b[i] != b'{' {
            while i < b.len() && !matches!(b[i], b'{' | b'\n' | b';') {
                if b[i] == b'/' {
                    i += 1;
                    while i < b.len() && b[i] != b'/' {
                        if b[i] == b'\\' {
                            i += 1;
                        }
                        i += 1;
                    }
                    if i < b.len() {
                        i += 1;
                    }
                } else if b[i] == b'"' {
                    i += 1;
                    while i < b.len() && b[i] != b'"' {
                        if b[i] == b'\\' {
                            i += 1;
                        }
                        i += 1;
                    }
                    if i < b.len() {
                        i += 1;
                    }
                } else {
                    i += 1;
                }
            }
            pat_end = i;
        }
        let pat_str = prog[pat_start..pat_end].trim();
        let action_str = if i < b.len() && b[i] == b'{' {
            i += 1;
            let a_start = i;
            let mut depth = 1usize;
            while i < b.len() && depth > 0 {
                match b[i] {
                    b'"' => {
                        i += 1;
                        while i < b.len() && b[i] != b'"' {
                            if b[i] == b'\\' {
                                i += 1;
                            }
                            i += 1;
                        }
                        if i < b.len() {
                            i += 1;
                        }
                    }
                    b'{' => {
                        depth += 1;
                        i += 1;
                    }
                    b'}' => {
                        depth -= 1;
                        if depth == 0 {
                            break;
                        }
                        i += 1;
                    }
                    _ => i += 1,
                }
            }
            let act = &prog[a_start..i];
            if i < b.len() && b[i] == b'}' {
                i += 1;
            }
            act
        } else {
            "print"
        };

        let kind = if pat_str.is_empty() {
            AwkRuleKind::Always
        } else if pat_str == "BEGIN" {
            AwkRuleKind::Begin
        } else if pat_str == "END" {
            AwkRuleKind::End
        } else if pat_str.starts_with('/') && pat_str.ends_with('/') && pat_str.len() >= 2 {
            let re = Regex::new(&pat_str[1..pat_str.len() - 1])
                .map_err(|e| format!("bad regex: {e}"))?;
            AwkRuleKind::Regex(re)
        } else {
            AwkRuleKind::Expr(compiler.compile_expr(pat_str))
        };
        let body = compiler.compile_block(action_str);
        rules.push(AwkRule { kind, body });
    }
    Ok(rules)
}

fn strip_outer_braces(s: &str) -> &str {
    let t = s.trim();
    if t.starts_with('{') && t.ends_with('}') && t.len() >= 2 {
        &t[1..t.len() - 1]
    } else {
        t
    }
}

fn split_if_else(s: &str) -> (&str, Option<&str>) {
    let b = s.as_bytes();
    let mut i = 0;
    let mut brace = 0usize;
    let mut paren = 0usize;
    let mut in_str = false;
    while i < b.len() {
        if in_str {
            if b[i] == b'\\' {
                i += 2;
                continue;
            }
            if b[i] == b'"' {
                in_str = false;
            }
            i += 1;
            continue;
        }
        match b[i] {
            b'"' => in_str = true,
            b'{' => brace += 1,
            b'}' => brace = brace.saturating_sub(1),
            b'(' => paren += 1,
            b')' => paren = paren.saturating_sub(1),
            _ if brace == 0 && paren == 0 && s[i..].starts_with("else") => {
                let prev_ok = i == 0 || !b[i - 1].is_ascii_alphanumeric();
                let next_ok = i + 4 >= b.len() || !b[i + 4].is_ascii_alphanumeric();
                if prev_ok && next_ok {
                    return (s[..i].trim().trim_end_matches(';'), Some(s[i + 4..].trim()));
                }
            }
            _ => {}
        }
        i += 1;
    }
    (s, None)
}

fn split_awk_stmts(block: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut in_str = false;
    let mut paren = 0usize;
    let mut brace = 0usize;
    let mut chars = block.chars().peekable();
    while let Some(c) = chars.next() {
        if in_str {
            cur.push(c);
            if c == '\\' {
                if let Some(n) = chars.next() {
                    cur.push(n);
                }
            } else if c == '"' {
                in_str = false;
            }
            continue;
        }
        match c {
            '"' => {
                in_str = true;
                cur.push(c);
            }
            '(' => {
                paren += 1;
                cur.push(c);
            }
            ')' => {
                paren = paren.saturating_sub(1);
                cur.push(c);
            }
            '{' => {
                brace += 1;
                cur.push(c);
            }
            '}' => {
                brace = brace.saturating_sub(1);
                cur.push(c);
            }
            ';' | '\n' if paren == 0 && brace == 0 => {
                if !cur.trim().is_empty() {
                    out.push(std::mem::take(&mut cur));
                }
            }
            _ => cur.push(c),
        }
    }
    if !cur.trim().is_empty() {
        out.push(cur);
    }
    out
}

fn unescape_awk_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars();
    while let Some(c) = chars.next() {
        if c == '\\' {
            match chars.next() {
                Some('n') => out.push('\n'),
                Some('t') => out.push('\t'),
                Some('r') => out.push('\r'),
                Some('"') => out.push('"'),
                Some('\\') => out.push('\\'),
                Some(o) => {
                    out.push('\\');
                    out.push(o);
                }
                None => out.push('\\'),
            }
        } else {
            out.push(c);
        }
    }
    out
}

fn format_awk_printf(fmt: &str, vals: &[AwkVal]) -> String {
    let mut out = String::new();
    let mut vi = 0usize;
    let b = fmt.as_bytes();
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'%' && i + 1 < b.len() {
            i += 1;
            if b[i] == b'%' {
                out.push('%');
                i += 1;
                continue;
            }
            while i < b.len()
                && (b[i].is_ascii_digit() || matches!(b[i], b'-' | b'+' | b'.' | b' '))
            {
                i += 1;
            }
            if i >= b.len() {
                break;
            }
            let spec = b[i];
            i += 1;
            let v = vals.get(vi).cloned().unwrap_or(AwkVal::Uninit);
            vi += 1;
            match spec {
                b's' => out.push_str(&v.as_str()),
                b'd' | b'i' => out.push_str(&format!("{}", v.as_f64() as i64)),
                b'f' => out.push_str(&format!("{:.6}", v.as_f64())),
                b'x' => out.push_str(&format!("{:x}", v.as_f64() as u64)),
                _ => out.push_str(&v.as_str()),
            }
        } else {
            let ch = fmt[i..].chars().next().unwrap();
            out.push(ch);
            i += ch.len_utf8();
        }
    }
    out
}

fn find_matching_paren(s: &str) -> Option<usize> {
    let mut d = 1usize;
    let mut in_str = false;
    let b = s.as_bytes();
    let mut i = 0;
    while i < b.len() {
        if in_str {
            if b[i] == b'\\' {
                i += 2;
                continue;
            }
            if b[i] == b'"' {
                in_str = false;
            }
            i += 1;
            continue;
        }
        match b[i] {
            b'"' => in_str = true,
            b'(' => d += 1,
            b')' => {
                d -= 1;
                if d == 0 {
                    return Some(i);
                }
            }
            _ => {}
        }
        i += 1;
    }
    None
}

fn split_awk_csv(s: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut d = 0usize;
    let mut in_str = false;
    let mut chars = s.chars();
    while let Some(c) = chars.next() {
        if in_str {
            cur.push(c);
            if c == '\\' {
                if let Some(n) = chars.next() {
                    cur.push(n);
                }
            } else if c == '"' {
                in_str = false;
            }
            continue;
        }
        match c {
            '"' => {
                in_str = true;
                cur.push(c);
            }
            '(' | '[' => {
                d += 1;
                cur.push(c);
            }
            ')' | ']' => {
                d = d.saturating_sub(1);
                cur.push(c);
            }
            ',' if d == 0 => out.push(std::mem::take(&mut cur).trim().to_string()),
            _ => cur.push(c),
        }
    }
    if !cur.trim().is_empty() {
        out.push(cur.trim().to_string());
    }
    out
}

fn find_top_op(s: &str, op: &str) -> Option<usize> {
    let b = s.as_bytes();
    let ob = op.as_bytes();
    let mut d = 0usize;
    let mut in_str = false;
    let mut i = 0;
    while i + ob.len() <= b.len() {
        if in_str {
            if b[i] == b'\\' {
                i += 2;
                continue;
            }
            if b[i] == b'"' {
                in_str = false;
            }
            i += 1;
            continue;
        }
        match b[i] {
            b'"' => in_str = true,
            b'(' | b'[' => d += 1,
            b')' | b']' => d = d.saturating_sub(1),
            _ if d == 0 && &b[i..i + ob.len()] == ob => return Some(i),
            _ => {}
        }
        i += 1;
    }
    None
}

fn find_top_concat(s: &str) -> Option<usize> {
    let b = s.as_bytes();
    let mut d = 0usize;
    let mut i = 0usize;
    let mut prev_ended_operand = false;
    let mut prev_ended_delim = false; // ended with `"`, `)`, or `]`
    while i < b.len() {
        let c = b[i];
        if c == b'"' {
            if d == 0 && prev_ended_operand {
                return Some(i);
            }
            i += 1;
            while i < b.len() {
                if b[i] == b'\\' {
                    i += 2;
                    continue;
                }
                if b[i] == b'"' {
                    i += 1;
                    break;
                }
                i += 1;
            }
            if d == 0 {
                prev_ended_operand = true;
                prev_ended_delim = true;
            }
            continue;
        }
        if c == b'(' || c == b'[' {
            if d == 0 && prev_ended_delim {
                return Some(i);
            }
            d += 1;
            i += 1;
            continue;
        }
        if c == b')' || c == b']' {
            d = d.saturating_sub(1);
            if d == 0 {
                prev_ended_operand = true;
                prev_ended_delim = true;
            }
            i += 1;
            continue;
        }
        if d > 0 {
            i += 1;
            continue;
        }
        if c.is_ascii_whitespace() {
            let ws_start = i;
            while i < b.len() && b[i].is_ascii_whitespace() {
                i += 1;
            }
            if i < b.len() && prev_ended_operand {
                let nxt = b[i];
                let starts_operand = nxt == b'"'
                    || nxt == b'('
                    || nxt == b'$'
                    || nxt == b'_'
                    || nxt == b'.'
                    || nxt == b'!'
                    || nxt.is_ascii_alphanumeric();
                // Do not split if next token is keyword `in`
                let is_in_kw = nxt == b'i'
                    && i + 1 < b.len()
                    && b[i + 1] == b'n'
                    && (i + 2 >= b.len()
                        || !(b[i + 2].is_ascii_alphanumeric() || b[i + 2] == b'_'));
                if starts_operand && !is_in_kw {
                    return Some(ws_start);
                }
            }
            continue;
        }
        if c == b'$' {
            if prev_ended_operand {
                return Some(i);
            }
            i += 1;
            if i < b.len() && (b[i].is_ascii_alphanumeric() || b[i] == b'_') {
                while i < b.len() && (b[i].is_ascii_alphanumeric() || b[i] == b'_') {
                    i += 1;
                }
                prev_ended_operand = true;
                prev_ended_delim = false;
            } else {
                prev_ended_operand = false;
                prev_ended_delim = false;
            }
            continue;
        }
        if c.is_ascii_alphanumeric() || c == b'_' || c == b'.' {
            if prev_ended_delim {
                return Some(i);
            }
            let w_start = i;
            while i < b.len() && (b[i].is_ascii_alphanumeric() || b[i] == b'_' || b[i] == b'.') {
                i += 1;
            }
            let word = &s[w_start..i];
            if word == "in" {
                prev_ended_operand = false;
                prev_ended_delim = false;
            } else {
                prev_ended_operand = true;
                prev_ended_delim = false;
            }
            continue;
        }
        // Any operator (`+`, `-`, `*`, `/`, `%`, `!`, etc.)
        prev_ended_operand = false;
        prev_ended_delim = false;
        i += 1;
    }
    None
}

fn find_top_addsub(s: &str) -> Option<(usize, u8)> {
    let b = s.as_bytes();
    let mut d = 0usize;
    let mut in_str = false;
    let mut last = None;
    let mut i = 0;
    while i < b.len() {
        if in_str {
            if b[i] == b'\\' {
                i += 2;
                continue;
            }
            if b[i] == b'"' {
                in_str = false;
            }
            i += 1;
            continue;
        }
        match b[i] {
            b'"' => in_str = true,
            b'(' | b'[' => d += 1,
            b')' | b']' => d = d.saturating_sub(1),
            b'+' | b'-' if d == 0 && i > 0 => {
                // Skip `++` / `--`
                if (i + 1 < b.len() && b[i + 1] == b[i]) || b[i - 1] == b[i] {
                    i += 1;
                    continue;
                }
                let prev = b[..i]
                    .iter()
                    .rev()
                    .find(|c| !c.is_ascii_whitespace())
                    .copied();
                if !matches!(
                    prev,
                    Some(b'+' | b'-' | b'*' | b'/' | b'%' | b'=' | b'(' | b',' | b'<' | b'>' | b'!' | b'?')
                ) {
                    last = Some((i, b[i]));
                }
            }
            _ => {}
        }
        i += 1;
    }
    last
}

fn find_top_muldiv(s: &str) -> Option<(usize, u8)> {
    let b = s.as_bytes();
    let mut d = 0usize;
    let mut in_str = false;
    let mut last = None;
    let mut i = 0;
    while i < b.len() {
        if in_str {
            if b[i] == b'\\' {
                i += 2;
                continue;
            }
            if b[i] == b'"' {
                in_str = false;
            }
            i += 1;
            continue;
        }
        match b[i] {
            b'"' => in_str = true,
            b'(' | b'[' => d += 1,
            b')' | b']' => d = d.saturating_sub(1),
            b'*' | b'/' | b'%' if d == 0 && i > 0 => {
                if i + 1 < b.len() && b[i + 1] == b'=' {
                    i += 1;
                    continue;
                }
                last = Some((i, b[i]));
            }
            _ => {}
        }
        i += 1;
    }
    last
}
