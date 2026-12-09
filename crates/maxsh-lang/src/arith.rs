//! Full 64-bit POSIX/Bash arithmetic expression evaluator (`$((...))` and `((...))`).
//! Compiles arithmetic expressions into a compact AST cached per-thread (`FxHashMap`,
//! 512-entry cap) so tight loops evaluate `$((x+i))`, `$((i+1))`, `((i++))` with ZERO
//! re-parsing and ZERO heap allocations!

use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::Arc;

use crate::state::{FxBuildHasher, FxHashMap, ShellState};

#[derive(Clone, Debug)]
enum ArithExpr {
    Num(i64),
    Var(String),
    PreInc(String),
    PreDec(String),
    PostInc(String),
    PostDec(String),
    UnaryPos(Box<ArithExpr>),
    UnaryNeg(Box<ArithExpr>),
    LogNot(Box<ArithExpr>),
    BitNot(Box<ArithExpr>),
    BinOp(BinOp, Box<ArithExpr>, Box<ArithExpr>),
    LogAnd(Box<ArithExpr>, Box<ArithExpr>),
    LogOr(Box<ArithExpr>, Box<ArithExpr>),
    Ternary(Box<ArithExpr>, Box<ArithExpr>, Box<ArithExpr>),
    Assign(String, AssignOp, Box<ArithExpr>),
    Comma(Box<ArithExpr>, Box<ArithExpr>),
}

#[derive(Clone, Copy, Debug)]
enum BinOp {
    Add,
    Sub,
    Mul,
    Div,
    Mod,
    Pow,
    Shl,
    Shr,
    Lt,
    Le,
    Gt,
    Ge,
    Eq,
    Ne,
    BitAnd,
    BitXor,
    BitOr,
}

#[derive(Clone, Copy, Debug)]
enum AssignOp {
    Set,
    Add,
    Sub,
    Mul,
    Div,
    Mod,
    Shl,
    Shr,
    BitAnd,
    BitXor,
    BitOr,
}

thread_local! {
    static ARITH_CACHE: RefCell<FxHashMap<String, Arc<ArithExpr>>> =
        RefCell::new(HashMap::with_capacity_and_hasher(64, FxBuildHasher::default()));
}

#[inline]
pub fn eval_arith(expr: &str, state: &mut ShellState) -> Result<i64, String> {
    let trimmed = expr.trim();
    if trimmed.is_empty() {
        return Ok(0);
    }
    // Ultra-fast cache lookup (zero allocation on hit!)
    let cached = ARITH_CACHE.with(|c| c.borrow().get(trimmed).cloned());
    if let Some(ast) = cached {
        return eval_ast(&ast, state);
    }
    let ast = Arc::new(parse_arith_ast(trimmed)?);
    ARITH_CACHE.with(|c| {
        let mut map = c.borrow_mut();
        if map.len() >= 512 {
            map.clear();
        }
        map.insert(trimmed.to_string(), Arc::clone(&ast));
    });
    eval_ast(&ast, state)
}

#[inline]
fn eval_ast(node: &ArithExpr, state: &mut ShellState) -> Result<i64, String> {
    match node {
        ArithExpr::Num(n) => Ok(*n),
        ArithExpr::Var(name) => Ok(state.get_var_int(name)),
        ArithExpr::PreInc(name) => {
            let v = state.get_var_int(name).wrapping_add(1);
            state.set_var_int(name, v)?;
            Ok(v)
        }
        ArithExpr::PreDec(name) => {
            let v = state.get_var_int(name).wrapping_sub(1);
            state.set_var_int(name, v)?;
            Ok(v)
        }
        ArithExpr::PostInc(name) => {
            let cur = state.get_var_int(name);
            state.set_var_int(name, cur.wrapping_add(1))?;
            Ok(cur)
        }
        ArithExpr::PostDec(name) => {
            let cur = state.get_var_int(name);
            state.set_var_int(name, cur.wrapping_sub(1))?;
            Ok(cur)
        }
        ArithExpr::UnaryPos(a) => eval_ast(a, state),
        ArithExpr::UnaryNeg(a) => Ok(eval_ast(a, state)?.wrapping_neg()),
        ArithExpr::LogNot(a) => Ok(i64::from(eval_ast(a, state)? == 0)),
        ArithExpr::BitNot(a) => Ok(!eval_ast(a, state)?),
        ArithExpr::BinOp(op, a, b) => {
            let l = eval_ast(a, state)?;
            let r = eval_ast(b, state)?;
            match op {
                BinOp::Add => Ok(l.wrapping_add(r)),
                BinOp::Sub => Ok(l.wrapping_sub(r)),
                BinOp::Mul => Ok(l.wrapping_mul(r)),
                BinOp::Div => {
                    if r == 0 {
                        return Err("division by 0".into());
                    }
                    Ok(l.wrapping_div(r))
                }
                BinOp::Mod => {
                    if r == 0 {
                        return Err("division by 0".into());
                    }
                    Ok(l.wrapping_rem(r))
                }
                BinOp::Pow => {
                    if r < 0 {
                        return Err("exponent less than 0".into());
                    }
                    Ok(l.wrapping_pow(r as u32))
                }
                BinOp::Shl => Ok(l.wrapping_shl(r as u32)),
                BinOp::Shr => Ok(l.wrapping_shr(r as u32)),
                BinOp::Lt => Ok(i64::from(l < r)),
                BinOp::Le => Ok(i64::from(l <= r)),
                BinOp::Gt => Ok(i64::from(l > r)),
                BinOp::Ge => Ok(i64::from(l >= r)),
                BinOp::Eq => Ok(i64::from(l == r)),
                BinOp::Ne => Ok(i64::from(l != r)),
                BinOp::BitAnd => Ok(l & r),
                BinOp::BitXor => Ok(l ^ r),
                BinOp::BitOr => Ok(l | r),
            }
        }
        ArithExpr::LogAnd(a, b) => {
            let l = eval_ast(a, state)?;
            if l == 0 {
                Ok(0)
            } else {
                Ok(i64::from(eval_ast(b, state)? != 0))
            }
        }
        ArithExpr::LogOr(a, b) => {
            let l = eval_ast(a, state)?;
            if l != 0 {
                Ok(1)
            } else {
                Ok(i64::from(eval_ast(b, state)? != 0))
            }
        }
        ArithExpr::Ternary(c, t, f) => {
            if eval_ast(c, state)? != 0 {
                eval_ast(t, state)
            } else {
                eval_ast(f, state)
            }
        }
        ArithExpr::Assign(name, op, rhs_e) => {
            let rhs = eval_ast(rhs_e, state)?;
            let res = match op {
                AssignOp::Set => rhs,
                other => {
                    let cur = state.get_var_int(name);
                    match other {
                        AssignOp::Set => unreachable!(),
                        AssignOp::Add => cur.wrapping_add(rhs),
                        AssignOp::Sub => cur.wrapping_sub(rhs),
                        AssignOp::Mul => cur.wrapping_mul(rhs),
                        AssignOp::Div => {
                            if rhs == 0 {
                                return Err("division by 0".into());
                            }
                            cur.wrapping_div(rhs)
                        }
                        AssignOp::Mod => {
                            if rhs == 0 {
                                return Err("division by 0".into());
                            }
                            cur.wrapping_rem(rhs)
                        }
                        AssignOp::Shl => cur.wrapping_shl(rhs as u32),
                        AssignOp::Shr => cur.wrapping_shr(rhs as u32),
                        AssignOp::BitAnd => cur & rhs,
                        AssignOp::BitXor => cur ^ rhs,
                        AssignOp::BitOr => cur | rhs,
                    }
                }
            };
            state.set_var_int(name, res)?;
            Ok(res)
        }
        ArithExpr::Comma(a, b) => {
            let _ = eval_ast(a, state)?;
            eval_ast(b, state)
        }
    }
}

fn parse_arith_ast(expr: &str) -> Result<ArithExpr, String> {
    let mut p = ArithParser {
        src: expr.as_bytes(),
        pos: 0,
    };
    p.skip_ws();
    if p.pos >= p.src.len() {
        return Ok(ArithExpr::Num(0));
    }
    let ast = p.parse_comma()?;
    p.skip_ws();
    if p.pos < p.src.len() {
        return Err(format!(
            "arithmetic syntax error near '{}'",
            String::from_utf8_lossy(&p.src[p.pos..])
        ));
    }
    Ok(ast)
}

struct ArithParser<'a> {
    src: &'a [u8],
    pos: usize,
}

impl<'a> ArithParser<'a> {
    #[inline]
    fn skip_ws(&mut self) {
        while self.pos < self.src.len() && self.src[self.pos].is_ascii_whitespace() {
            self.pos += 1;
        }
    }

    #[inline]
    fn peek(&self) -> Option<u8> {
        self.src.get(self.pos).copied()
    }

    #[inline]
    fn starts_with(&self, pat: &[u8]) -> bool {
        self.src[self.pos..].starts_with(pat)
    }

    fn parse_comma(&mut self) -> Result<ArithExpr, String> {
        let mut lhs = self.parse_assign()?;
        loop {
            self.skip_ws();
            if self.peek() == Some(b',') {
                self.pos += 1;
                let rhs = self.parse_assign()?;
                lhs = ArithExpr::Comma(Box::new(lhs), Box::new(rhs));
            } else {
                break;
            }
        }
        Ok(lhs)
    }

    fn parse_assign(&mut self) -> Result<ArithExpr, String> {
        self.skip_ws();
        let save = self.pos;
        if let Some(name) = self.try_ident() {
            self.skip_ws();
            let op = if self.starts_with(b"<<=") {
                Some((AssignOp::Shl, 3))
            } else if self.starts_with(b">>=") {
                Some((AssignOp::Shr, 3))
            } else if self.starts_with(b"+=") {
                Some((AssignOp::Add, 2))
            } else if self.starts_with(b"-=") {
                Some((AssignOp::Sub, 2))
            } else if self.starts_with(b"*=") {
                Some((AssignOp::Mul, 2))
            } else if self.starts_with(b"/=") {
                Some((AssignOp::Div, 2))
            } else if self.starts_with(b"%=") {
                Some((AssignOp::Mod, 2))
            } else if self.starts_with(b"&=") {
                Some((AssignOp::BitAnd, 2))
            } else if self.starts_with(b"^=") {
                Some((AssignOp::BitXor, 2))
            } else if self.starts_with(b"|=") {
                Some((AssignOp::BitOr, 2))
            } else if self.peek() == Some(b'=') && !self.starts_with(b"==") {
                Some((AssignOp::Set, 1))
            } else {
                None
            };
            if let Some((aop, adv)) = op {
                self.pos += adv;
                let rhs = self.parse_assign()?;
                return Ok(ArithExpr::Assign(name.to_string(), aop, Box::new(rhs)));
            }
        }
        self.pos = save;
        self.parse_ternary()
    }

    fn parse_ternary(&mut self) -> Result<ArithExpr, String> {
        let c = self.parse_or()?;
        self.skip_ws();
        if self.peek() == Some(b'?') {
            self.pos += 1;
            let t = self.parse_comma()?;
            self.skip_ws();
            if self.peek() != Some(b':') {
                return Err("expected ':' in ternary expression".into());
            }
            self.pos += 1;
            let f = self.parse_ternary()?;
            Ok(ArithExpr::Ternary(Box::new(c), Box::new(t), Box::new(f)))
        } else {
            Ok(c)
        }
    }

    fn parse_or(&mut self) -> Result<ArithExpr, String> {
        let mut lhs = self.parse_and()?;
        loop {
            self.skip_ws();
            if self.starts_with(b"||") {
                self.pos += 2;
                let rhs = self.parse_and()?;
                lhs = ArithExpr::LogOr(Box::new(lhs), Box::new(rhs));
            } else {
                break;
            }
        }
        Ok(lhs)
    }

    fn parse_and(&mut self) -> Result<ArithExpr, String> {
        let mut lhs = self.parse_bitor()?;
        loop {
            self.skip_ws();
            if self.starts_with(b"&&") {
                self.pos += 2;
                let rhs = self.parse_bitor()?;
                lhs = ArithExpr::LogAnd(Box::new(lhs), Box::new(rhs));
            } else {
                break;
            }
        }
        Ok(lhs)
    }

    fn parse_bitor(&mut self) -> Result<ArithExpr, String> {
        let mut lhs = self.parse_bitxor()?;
        loop {
            self.skip_ws();
            if self.peek() == Some(b'|') && !self.starts_with(b"||") && !self.starts_with(b"|=") {
                self.pos += 1;
                let rhs = self.parse_bitxor()?;
                lhs = ArithExpr::BinOp(BinOp::BitOr, Box::new(lhs), Box::new(rhs));
            } else {
                break;
            }
        }
        Ok(lhs)
    }

    fn parse_bitxor(&mut self) -> Result<ArithExpr, String> {
        let mut lhs = self.parse_bitand()?;
        loop {
            self.skip_ws();
            if self.peek() == Some(b'^') && !self.starts_with(b"^=") {
                self.pos += 1;
                let rhs = self.parse_bitand()?;
                lhs = ArithExpr::BinOp(BinOp::BitXor, Box::new(lhs), Box::new(rhs));
            } else {
                break;
            }
        }
        Ok(lhs)
    }

    fn parse_bitand(&mut self) -> Result<ArithExpr, String> {
        let mut lhs = self.parse_eq()?;
        loop {
            self.skip_ws();
            if self.peek() == Some(b'&') && !self.starts_with(b"&&") && !self.starts_with(b"&=") {
                self.pos += 1;
                let rhs = self.parse_eq()?;
                lhs = ArithExpr::BinOp(BinOp::BitAnd, Box::new(lhs), Box::new(rhs));
            } else {
                break;
            }
        }
        Ok(lhs)
    }

    fn parse_eq(&mut self) -> Result<ArithExpr, String> {
        let mut lhs = self.parse_rel()?;
        loop {
            self.skip_ws();
            if self.starts_with(b"==") {
                self.pos += 2;
                let rhs = self.parse_rel()?;
                lhs = ArithExpr::BinOp(BinOp::Eq, Box::new(lhs), Box::new(rhs));
            } else if self.starts_with(b"!=") {
                self.pos += 2;
                let rhs = self.parse_rel()?;
                lhs = ArithExpr::BinOp(BinOp::Ne, Box::new(lhs), Box::new(rhs));
            } else {
                break;
            }
        }
        Ok(lhs)
    }

    fn parse_rel(&mut self) -> Result<ArithExpr, String> {
        let mut lhs = self.parse_shift()?;
        loop {
            self.skip_ws();
            let op = if self.starts_with(b"<=") {
                self.pos += 2;
                Some(BinOp::Le)
            } else if self.starts_with(b">=") {
                self.pos += 2;
                Some(BinOp::Ge)
            } else if self.peek() == Some(b'<') && !self.starts_with(b"<<") {
                self.pos += 1;
                Some(BinOp::Lt)
            } else if self.peek() == Some(b'>') && !self.starts_with(b">>") {
                self.pos += 1;
                Some(BinOp::Gt)
            } else {
                None
            };
            if let Some(op) = op {
                let rhs = self.parse_shift()?;
                lhs = ArithExpr::BinOp(op, Box::new(lhs), Box::new(rhs));
            } else {
                break;
            }
        }
        Ok(lhs)
    }

    fn parse_shift(&mut self) -> Result<ArithExpr, String> {
        let mut lhs = self.parse_add()?;
        loop {
            self.skip_ws();
            if self.starts_with(b"<<") && !self.starts_with(b"<<=") {
                self.pos += 2;
                let rhs = self.parse_add()?;
                lhs = ArithExpr::BinOp(BinOp::Shl, Box::new(lhs), Box::new(rhs));
            } else if self.starts_with(b">>") && !self.starts_with(b">>=") {
                self.pos += 2;
                let rhs = self.parse_add()?;
                lhs = ArithExpr::BinOp(BinOp::Shr, Box::new(lhs), Box::new(rhs));
            } else {
                break;
            }
        }
        Ok(lhs)
    }

    fn parse_add(&mut self) -> Result<ArithExpr, String> {
        let mut lhs = self.parse_mul()?;
        loop {
            self.skip_ws();
            if self.peek() == Some(b'+') && !self.starts_with(b"+=") && !self.starts_with(b"++") {
                self.pos += 1;
                let rhs = self.parse_mul()?;
                lhs = ArithExpr::BinOp(BinOp::Add, Box::new(lhs), Box::new(rhs));
            } else if self.peek() == Some(b'-')
                && !self.starts_with(b"-=")
                && !self.starts_with(b"--")
            {
                self.pos += 1;
                let rhs = self.parse_mul()?;
                lhs = ArithExpr::BinOp(BinOp::Sub, Box::new(lhs), Box::new(rhs));
            } else {
                break;
            }
        }
        Ok(lhs)
    }

    fn parse_mul(&mut self) -> Result<ArithExpr, String> {
        let mut lhs = self.parse_pow()?;
        loop {
            self.skip_ws();
            if self.peek() == Some(b'*') && !self.starts_with(b"**") && !self.starts_with(b"*=") {
                self.pos += 1;
                let rhs = self.parse_pow()?;
                lhs = ArithExpr::BinOp(BinOp::Mul, Box::new(lhs), Box::new(rhs));
            } else if self.peek() == Some(b'/') && !self.starts_with(b"/=") {
                self.pos += 1;
                let rhs = self.parse_pow()?;
                lhs = ArithExpr::BinOp(BinOp::Div, Box::new(lhs), Box::new(rhs));
            } else if self.peek() == Some(b'%') && !self.starts_with(b"%=") {
                self.pos += 1;
                let rhs = self.parse_pow()?;
                lhs = ArithExpr::BinOp(BinOp::Mod, Box::new(lhs), Box::new(rhs));
            } else {
                break;
            }
        }
        Ok(lhs)
    }

    fn parse_pow(&mut self) -> Result<ArithExpr, String> {
        let base = self.parse_unary()?;
        self.skip_ws();
        if self.starts_with(b"**") {
            self.pos += 2;
            let exp = self.parse_pow()?;
            Ok(ArithExpr::BinOp(BinOp::Pow, Box::new(base), Box::new(exp)))
        } else {
            Ok(base)
        }
    }

    fn parse_unary(&mut self) -> Result<ArithExpr, String> {
        self.skip_ws();
        if self.starts_with(b"++") {
            self.pos += 2;
            self.skip_ws();
            let name = self
                .try_ident()
                .ok_or_else(|| "expected variable after '++'".to_string())?;
            return Ok(ArithExpr::PreInc(name.to_string()));
        }
        if self.starts_with(b"--") {
            self.pos += 2;
            self.skip_ws();
            let name = self
                .try_ident()
                .ok_or_else(|| "expected variable after '--'".to_string())?;
            return Ok(ArithExpr::PreDec(name.to_string()));
        }
        match self.peek() {
            Some(b'+') => {
                self.pos += 1;
                Ok(ArithExpr::UnaryPos(Box::new(self.parse_unary()?)))
            }
            Some(b'-') => {
                self.pos += 1;
                Ok(ArithExpr::UnaryNeg(Box::new(self.parse_unary()?)))
            }
            Some(b'!') => {
                self.pos += 1;
                Ok(ArithExpr::LogNot(Box::new(self.parse_unary()?)))
            }
            Some(b'~') => {
                self.pos += 1;
                Ok(ArithExpr::BitNot(Box::new(self.parse_unary()?)))
            }
            _ => self.parse_primary(),
        }
    }

    fn parse_primary(&mut self) -> Result<ArithExpr, String> {
        self.skip_ws();
        if self.peek() == Some(b'(') {
            self.pos += 1;
            let v = self.parse_comma()?;
            self.skip_ws();
            if self.peek() != Some(b')') {
                return Err("unclosed '(' in arithmetic expression".into());
            }
            self.pos += 1;
            return Ok(v);
        }
        if self.peek() == Some(b'$') {
            self.pos += 1;
        }
        if let Some(b) = self.peek() {
            if b.is_ascii_digit() {
                return Ok(ArithExpr::Num(self.parse_number()?));
            }
            if b.is_ascii_alphabetic() || b == b'_' {
                let name = self.try_ident().unwrap().to_string();
                self.skip_ws();
                if self.starts_with(b"++") {
                    self.pos += 2;
                    return Ok(ArithExpr::PostInc(name));
                }
                if self.starts_with(b"--") {
                    self.pos += 2;
                    return Ok(ArithExpr::PostDec(name));
                }
                return Ok(ArithExpr::Var(name));
            }
        }
        Err(format!(
            "unexpected token in arithmetic near '{}'",
            String::from_utf8_lossy(&self.src[self.pos..])
        ))
    }

    fn try_ident(&mut self) -> Option<&'a str> {
        let start = self.pos;
        let first = *self.src.get(start)?;
        if !(first.is_ascii_alphabetic() || first == b'_') {
            return None;
        }
        self.pos += 1;
        while self.pos < self.src.len()
            && (self.src[self.pos].is_ascii_alphanumeric() || self.src[self.pos] == b'_')
        {
            self.pos += 1;
        }
        std::str::from_utf8(&self.src[start..self.pos]).ok()
    }

    fn parse_number(&mut self) -> Result<i64, String> {
        let start = self.pos;
        while self.pos < self.src.len()
            && (self.src[self.pos].is_ascii_alphanumeric()
                || self.src[self.pos] == b'#'
                || self.src[self.pos] == b'_')
        {
            self.pos += 1;
        }
        let s = std::str::from_utf8(&self.src[start..self.pos]).map_err(|e| e.to_string())?;
        if let Some((base_s, num_s)) = s.split_once('#') {
            let base: u32 = base_s.parse().map_err(|_| format!("invalid base '{s}'"))?;
            if !(2..=64).contains(&base) {
                return Err(format!("invalid arithmetic base {base}"));
            }
            let mut acc = 0i64;
            for ch in num_s.bytes() {
                let d = match ch {
                    b'0'..=b'9' => (ch - b'0') as u32,
                    b'a'..=b'z' => (ch - b'a' + 10) as u32,
                    b'A'..=b'Z' => {
                        if base <= 36 {
                            (ch - b'A' + 10) as u32
                        } else {
                            (ch - b'A' + 36) as u32
                        }
                    }
                    b'@' => 62,
                    b'_' => 63,
                    _ => return Err(format!("invalid digit in '{s}'")),
                };
                if d >= base {
                    return Err(format!("digit out of range in '{s}'"));
                }
                acc = acc.wrapping_mul(base as i64).wrapping_add(d as i64);
            }
            return Ok(acc);
        }
        if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
            return i64::from_str_radix(hex, 16).map_err(|_| format!("invalid hex '{s}'"));
        }
        if s.len() > 1 && s.starts_with('0') {
            return i64::from_str_radix(&s[1..], 8).map_err(|_| format!("invalid octal '{s}'"));
        }
        s.parse::<i64>().map_err(|_| format!("invalid int '{s}'"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::state::ShellOpts;
    use maxcore_os::PathCache;
    use std::path::PathBuf;
    use std::sync::Arc;

    #[test]
    fn arith_precedence_and_mutation() {
        let mut st = ShellState::new(
            PathBuf::from("."),
            Vec::<(String, String)>::new(),
            ShellOpts::bash_default(),
            Arc::new(PathCache::new()),
        );
        assert_eq!(eval_arith("1 + 2 * 3 ** 2", &mut st).unwrap(), 19);
        assert_eq!(eval_arith("x = 10, x += 5, x++", &mut st).unwrap(), 15);
        assert_eq!(eval_arith("x", &mut st).unwrap(), 16);
        assert_eq!(eval_arith("x > 10 ? 42 : 0", &mut st).unwrap(), 42);
        assert_eq!(eval_arith("0xff + 2#101", &mut st).unwrap(), 260);
    }
}
