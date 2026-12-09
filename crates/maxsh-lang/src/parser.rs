//! Complete POSIX.1-2024 + Bash recursive-descent parser producing `Stmt` AST.

use std::sync::Arc;

use crate::ast::*;
use crate::lexer::{tokenize, Tok};

pub fn parse_script(src: &str) -> Result<Stmt, String> {
    let toks = tokenize(src)?;
    let mut p = Parser { toks, pos: 0 };
    let stmt = p.parse_stmt(&[])?;
    p.skip_newlines();
    if !matches!(p.peek(), Tok::Eof) {
        return Err(format!("unexpected token {:?}", p.peek()));
    }
    Ok(stmt)
}

struct Parser {
    toks: Vec<Tok>,
    pos: usize,
}

impl Parser {
    #[inline]
    fn peek(&self) -> &Tok {
        self.toks.get(self.pos).unwrap_or(&Tok::Eof)
    }

    #[inline]
    fn peek_n(&self, n: usize) -> &Tok {
        self.toks.get(self.pos + n).unwrap_or(&Tok::Eof)
    }

    #[inline]
    fn next_tok(&mut self) -> Tok {
        if self.pos < self.toks.len() {
            let t = self.toks[self.pos].clone();
            self.pos += 1;
            t
        } else {
            Tok::Eof
        }
    }

    fn skip_newlines(&mut self) {
        while matches!(self.peek(), Tok::Newline) {
            self.pos += 1;
        }
    }

    fn skip_seps(&mut self) {
        while matches!(self.peek(), Tok::Newline | Tok::Semi) {
            self.pos += 1;
        }
    }

    fn peek_word(&self) -> Option<&str> {
        match self.peek() {
            Tok::Word(s) => Some(s.as_str()),
            _ => None,
        }
    }

    fn at_stop(&self, stops: &[&str]) -> bool {
        match self.peek() {
            Tok::Eof | Tok::RParen | Tok::DSemi | Tok::SemiAnd | Tok::DSemiAnd => true,
            Tok::Word(w) => stops.contains(&w.as_str()),
            _ => false,
        }
    }

    fn parse_stmt(&mut self, stops: &[&str]) -> Result<Stmt, String> {
        let mut items = Vec::new();
        loop {
            self.skip_seps();
            if self.at_stop(stops) {
                break;
            }
            let mut ao = self.parse_and_or()?;
            if matches!(self.peek(), Tok::Amp) {
                self.pos += 1;
                ao.background = true;
            } else if matches!(self.peek(), Tok::Semi | Tok::Newline) {
                self.pos += 1;
            }
            items.push(ao);
        }
        Ok(Stmt { items })
    }

    fn parse_and_or(&mut self) -> Result<AndOr, String> {
        let first = self.parse_pipeline()?;
        let mut rest = Vec::new();
        loop {
            let op = match self.peek() {
                Tok::AndIf => AndOrOp::And,
                Tok::OrIf => AndOrOp::Or,
                _ => break,
            };
            self.pos += 1;
            self.skip_newlines();
            let next_p = self.parse_pipeline()?;
            rest.push((op, next_p));
        }
        Ok(AndOr {
            first,
            rest,
            background: false,
        })
    }

    fn parse_pipeline(&mut self) -> Result<Pipeline, String> {
        let mut negated = false;
        while self.peek_word() == Some("!") {
            negated = !negated;
            self.pos += 1;
        }
        let mut stages = Vec::new();
        loop {
            let cmd = self.parse_cmd()?;
            let pipe_stderr = match self.peek() {
                Tok::Pipe => {
                    self.pos += 1;
                    self.skip_newlines();
                    stages.push(PipeStage {
                        cmd,
                        pipe_stderr: false,
                    });
                    continue;
                }
                Tok::PipeAnd => {
                    self.pos += 1;
                    self.skip_newlines();
                    stages.push(PipeStage {
                        cmd,
                        pipe_stderr: true,
                    });
                    continue;
                }
                _ => false,
            };
            stages.push(PipeStage { cmd, pipe_stderr });
            break;
        }
        Ok(Pipeline { negated, stages })
    }

    fn parse_cmd(&mut self) -> Result<Cmd, String> {
        if let Tok::DLParen(expr) = self.peek().clone() {
            self.pos += 1;
            let redirs = self.parse_trailing_redirs()?;
            return Ok(Cmd::ArithCmd { expr, redirs });
        }
        if matches!(self.peek(), Tok::LParen) {
            self.pos += 1;
            let body = self.parse_stmt(&[])?;
            if !matches!(self.peek(), Tok::RParen) {
                return Err("expected ')' to close subshell".into());
            }
            self.pos += 1;
            let redirs = self.parse_trailing_redirs()?;
            return Ok(Cmd::Subshell {
                body: Box::new(body),
                redirs,
            });
        }
        match self.peek_word() {
            Some("{") => self.parse_brace_group(),
            Some("if") => self.parse_if(),
            Some("for") => self.parse_for(),
            Some("while") => self.parse_while(false),
            Some("until") => self.parse_while(true),
            Some("case") => self.parse_case(),
            Some("[[") => self.parse_double_bracket(),
            Some("function") => self.parse_function_keyword(),
            Some(name)
                if is_valid_func_name(name)
                    && matches!(self.peek_n(1), Tok::LParen)
                    && matches!(self.peek_n(2), Tok::RParen) =>
            {
                let name = name.to_string();
                self.pos += 3;
                self.skip_newlines();
                let cmd = self.parse_cmd()?;
                let body = Arc::new(Stmt {
                    items: vec![AndOr {
                        first: Pipeline {
                            negated: false,
                            stages: vec![PipeStage {
                                cmd,
                                pipe_stderr: false,
                            }],
                        },
                        rest: Vec::new(),
                        background: false,
                    }],
                });
                Ok(Cmd::FuncDef { name, body })
            }
            _ => self.parse_simple(),
        }
    }

    fn parse_brace_group(&mut self) -> Result<Cmd, String> {
        self.pos += 1; // `{`
        let body = self.parse_stmt(&["}"])?;
        if self.peek_word() != Some("}") {
            return Err("expected '}' to close brace group".into());
        }
        self.pos += 1;
        let redirs = self.parse_trailing_redirs()?;
        Ok(Cmd::BraceGroup {
            body: Box::new(body),
            redirs,
        })
    }

    fn parse_if(&mut self) -> Result<Cmd, String> {
        self.pos += 1; // `if`
        let mut branches = Vec::new();
        loop {
            let cond = self.parse_stmt(&["then"])?;
            if self.peek_word() != Some("then") {
                return Err("expected 'then' in if statement".into());
            }
            self.pos += 1;
            let body = self.parse_stmt(&["elif", "else", "fi"])?;
            branches.push((cond, body));
            match self.peek_word() {
                Some("elif") => {
                    self.pos += 1;
                    continue;
                }
                Some("else") => {
                    self.pos += 1;
                    let else_body = self.parse_stmt(&["fi"])?;
                    if self.peek_word() != Some("fi") {
                        return Err("expected 'fi' to close if statement".into());
                    }
                    self.pos += 1;
                    let redirs = self.parse_trailing_redirs()?;
                    return Ok(Cmd::If {
                        branches,
                        else_body: Some(Box::new(else_body)),
                        redirs,
                    });
                }
                Some("fi") => {
                    self.pos += 1;
                    let redirs = self.parse_trailing_redirs()?;
                    return Ok(Cmd::If {
                        branches,
                        else_body: None,
                        redirs,
                    });
                }
                _ => return Err("expected 'fi' in if statement".into()),
            }
        }
    }

    fn parse_for(&mut self) -> Result<Cmd, String> {
        self.pos += 1; // `for`
        if let Tok::DLParen(expr) = self.peek().clone() {
            self.pos += 1;
            self.skip_seps();
            if self.peek_word() != Some("do") {
                return Err("expected 'do' after C-style for ((...))".into());
            }
            self.pos += 1;
            let body = self.parse_stmt(&["done"])?;
            if self.peek_word() != Some("done") {
                return Err("expected 'done' in C-style for loop".into());
            }
            self.pos += 1;
            let redirs = self.parse_trailing_redirs()?;
            let mut parts = expr.splitn(3, ';');
            let init = parts.next().unwrap_or("").trim().to_string();
            let cond = parts.next().unwrap_or("").trim().to_string();
            let step = parts.next().unwrap_or("").trim().to_string();
            return Ok(Cmd::CFor {
                init,
                cond,
                step,
                body: Box::new(body),
                redirs,
            });
        }

        let var = match self.next_tok() {
            Tok::Word(w) => w,
            t => return Err(format!("expected loop variable after 'for', got {t:?}")),
        };
        self.skip_newlines();
        let words = if self.peek_word() == Some("in") {
            self.pos += 1;
            let mut ws = Vec::new();
            while let Tok::Word(w) = self.peek() {
                ws.push(RawWord(w.clone()));
                self.pos += 1;
            }
            Some(ws)
        } else {
            None
        };
        self.skip_seps();
        if self.peek_word() != Some("do") {
            return Err("expected 'do' in for loop".into());
        }
        self.pos += 1;
        let body = self.parse_stmt(&["done"])?;
        if self.peek_word() != Some("done") {
            return Err("expected 'done' in for loop".into());
        }
        self.pos += 1;
        let redirs = self.parse_trailing_redirs()?;
        Ok(Cmd::For {
            var,
            words,
            body: Box::new(body),
            redirs,
        })
    }

    fn parse_while(&mut self, until: bool) -> Result<Cmd, String> {
        self.pos += 1; // `while` / `until`
        let cond = self.parse_stmt(&["do"])?;
        if self.peek_word() != Some("do") {
            return Err("expected 'do' in while/until loop".into());
        }
        self.pos += 1;
        let body = self.parse_stmt(&["done"])?;
        if self.peek_word() != Some("done") {
            return Err("expected 'done' in while/until loop".into());
        }
        self.pos += 1;
        let redirs = self.parse_trailing_redirs()?;
        Ok(Cmd::While {
            cond: Box::new(cond),
            body: Box::new(body),
            until,
            redirs,
        })
    }

    fn parse_case(&mut self) -> Result<Cmd, String> {
        self.pos += 1; // `case`
        let word = match self.next_tok() {
            Tok::Word(w) => RawWord(w),
            t => return Err(format!("expected word after 'case', got {t:?}")),
        };
        self.skip_newlines();
        if self.peek_word() != Some("in") {
            return Err("expected 'in' in case statement".into());
        }
        self.pos += 1;
        let mut arms = Vec::new();
        loop {
            self.skip_newlines();
            if self.peek_word() == Some("esac") {
                self.pos += 1;
                break;
            }
            if matches!(self.peek(), Tok::Eof) {
                return Err("unterminated case statement (missing 'esac')".into());
            }
            if matches!(self.peek(), Tok::LParen) {
                self.pos += 1;
            }
            let mut patterns = Vec::new();
            loop {
                match self.next_tok() {
                    Tok::Word(w) => patterns.push(RawWord(w)),
                    t => return Err(format!("expected case pattern, got {t:?}")),
                }
                if matches!(self.peek(), Tok::Pipe) {
                    self.pos += 1;
                } else {
                    break;
                }
            }
            if !matches!(self.peek(), Tok::RParen) {
                return Err("expected ')' after case pattern".into());
            }
            self.pos += 1;
            let body = self.parse_stmt(&["esac"])?;
            let term = match self.peek() {
                Tok::DSemi => {
                    self.pos += 1;
                    CaseTerm::Break
                }
                Tok::SemiAnd => {
                    self.pos += 1;
                    CaseTerm::Fallthrough
                }
                Tok::DSemiAnd => {
                    self.pos += 1;
                    CaseTerm::Continue
                }
                _ => CaseTerm::Break,
            };
            arms.push(CaseArm {
                patterns,
                body,
                term,
            });
        }
        let redirs = self.parse_trailing_redirs()?;
        Ok(Cmd::Case { word, arms, redirs })
    }

    fn parse_function_keyword(&mut self) -> Result<Cmd, String> {
        self.pos += 1; // `function`
        let name = match self.next_tok() {
            Tok::Word(w) => w,
            t => return Err(format!("expected function name, got {t:?}")),
        };
        if matches!(self.peek(), Tok::LParen) && matches!(self.peek_n(1), Tok::RParen) {
            self.pos += 2;
        }
        self.skip_newlines();
        let cmd = self.parse_cmd()?;
        let body = Arc::new(Stmt {
            items: vec![AndOr {
                first: Pipeline {
                    negated: false,
                    stages: vec![PipeStage {
                        cmd,
                        pipe_stderr: false,
                    }],
                },
                rest: Vec::new(),
                background: false,
            }],
        });
        Ok(Cmd::FuncDef { name, body })
    }

    fn parse_double_bracket(&mut self) -> Result<Cmd, String> {
        self.pos += 1; // `[[`
        let expr = self.parse_cond_or()?;
        if self.peek_word() != Some("]]") {
            return Err("expected ']]' to close conditional expression".into());
        }
        self.pos += 1;
        let redirs = self.parse_trailing_redirs()?;
        Ok(Cmd::DoubleBracket { expr, redirs })
    }

    fn parse_cond_or(&mut self) -> Result<CondExpr, String> {
        let mut lhs = self.parse_cond_and()?;
        while matches!(self.peek(), Tok::OrIf) {
            self.pos += 1;
            self.skip_newlines();
            let rhs = self.parse_cond_and()?;
            lhs = CondExpr::Or(Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }

    fn parse_cond_and(&mut self) -> Result<CondExpr, String> {
        let mut lhs = self.parse_cond_not()?;
        while matches!(self.peek(), Tok::AndIf) {
            self.pos += 1;
            self.skip_newlines();
            let rhs = self.parse_cond_not()?;
            lhs = CondExpr::And(Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }

    fn parse_cond_not(&mut self) -> Result<CondExpr, String> {
        if self.peek_word() == Some("!") {
            self.pos += 1;
            return Ok(CondExpr::Not(Box::new(self.parse_cond_not()?)));
        }
        self.parse_cond_primary()
    }

    fn parse_cond_primary(&mut self) -> Result<CondExpr, String> {
        if matches!(self.peek(), Tok::LParen) {
            self.pos += 1;
            let inner = self.parse_cond_or()?;
            if !matches!(self.peek(), Tok::RParen) {
                return Err("expected ')' inside [[ ... ]]".into());
            }
            self.pos += 1;
            return Ok(inner);
        }
        let first = match self.next_tok() {
            Tok::Word(w) => w,
            t => return Err(format!("expected token inside [[ ... ]], got {t:?}")),
        };
        // Unary file/string tests: `-f x`, `-z x`, `-n x`, `-d x`, etc.
        if first.starts_with('-') && first.len() == 2 && is_cond_unary(&first) {
            let arg = match self.next_tok() {
                Tok::Word(w) => RawWord(w),
                t => return Err(format!("expected operand after '{first}', got {t:?}")),
            };
            return Ok(CondExpr::Unary(first, arg));
        }
        // Binary ops: `==`, `=`, `!=`, `=~`, `<`, `>`, `-eq`, `-ne`, `-lt`, `-le`, `-gt`, `-ge`, `-nt`, `-ot`
        let bin_op = match self.peek() {
            Tok::Less => Some("<".to_string()),
            Tok::Greater => Some(">".to_string()),
            Tok::Word(w) if is_cond_binary(w) => Some(w.clone()),
            _ => None,
        };
        if let Some(op) = bin_op {
            self.pos += 1;
            if op == "=~" {
                // Inside `[[ ... =~ regex ]]`, unquoted regexes contain `(`, `)`, `|`!
                let mut pat = String::new();
                let mut paren_depth = 0usize;
                loop {
                    match self.peek() {
                        Tok::Eof | Tok::Newline | Tok::AndIf | Tok::OrIf => break,
                        Tok::Word(w) if w == "]]" && paren_depth == 0 => break,
                        Tok::RParen if paren_depth == 0 => break,
                        Tok::LParen => {
                            paren_depth += 1;
                            pat.push('(');
                            self.pos += 1;
                        }
                        Tok::RParen => {
                            paren_depth -= 1;
                            pat.push(')');
                            self.pos += 1;
                        }
                        Tok::Pipe => {
                            pat.push('|');
                            self.pos += 1;
                        }
                        Tok::Word(w) => {
                            pat.push_str(w);
                            self.pos += 1;
                        }
                        _ => break,
                    }
                }
                if pat.is_empty() {
                    return Err("expected regex after '=~'".into());
                }
                return Ok(CondExpr::Binary(RawWord(first), op, RawWord(pat)));
            }
            let rhs = match self.next_tok() {
                Tok::Word(w) => RawWord(w),
                t => return Err(format!("expected rhs after '{op}', got {t:?}")),
            };
            return Ok(CondExpr::Binary(RawWord(first), op, rhs));
        }
        Ok(CondExpr::Word(RawWord(first)))
    }

    fn parse_simple(&mut self) -> Result<Cmd, String> {
        let mut assigns = Vec::new();
        let mut words = Vec::new();
        let mut redirs = Vec::new();

        loop {
            if let Some(r) = self.try_parse_redir()? {
                redirs.push(r);
                continue;
            }
            match self.peek() {
                Tok::Word(w) => {
                    let w = w.clone();
                    self.pos += 1;
                    if words.is_empty() {
                        if let Some(a) = try_parse_assign(&w) {
                            assigns.push(a);
                            continue;
                        }
                    }
                    words.push(RawWord(w));
                }
                _ => break,
            }
        }

        if assigns.is_empty() && words.is_empty() && redirs.is_empty() {
            return Err(format!("unexpected token {:?}", self.peek()));
        }
        Ok(Cmd::Simple(SimpleCmd {
            assigns,
            words,
            redirs,
        }))
    }

    fn parse_trailing_redirs(&mut self) -> Result<Vec<Redir>, String> {
        let mut redirs = Vec::new();
        while let Some(r) = self.try_parse_redir()? {
            redirs.push(r);
        }
        Ok(redirs)
    }

    fn try_parse_redir(&mut self) -> Result<Option<Redir>, String> {
        let save = self.pos;
        let fd = if let Tok::IoNumber(n) = self.peek() {
            let n = *n;
            self.pos += 1;
            Some(n)
        } else {
            None
        };

        let kind = match self.peek().clone() {
            Tok::Less => RedirKind::Read,
            Tok::Greater => RedirKind::Write,
            Tok::Clobber => RedirKind::Clobber,
            Tok::DGreater => RedirKind::Append,
            Tok::LessGreat => RedirKind::ReadWrite,
            Tok::LessAnd => RedirKind::DupIn,
            Tok::GreatAnd => RedirKind::DupOut,
            Tok::AndGreat => RedirKind::WriteBoth,
            Tok::AndDGreat => RedirKind::AppendBoth,
            Tok::TLess => RedirKind::HereString,
            Tok::HereDoc {
                body,
                expand,
                strip_tabs,
            } => {
                self.pos += 1;
                return Ok(Some(Redir {
                    fd,
                    kind: RedirKind::HereDoc {
                        body,
                        expand,
                        strip_tabs,
                    },
                    target: RawWord(String::new()),
                }));
            }
            _ => {
                self.pos = save;
                return Ok(None);
            }
        };
        self.pos += 1;
        let target = match self.next_tok() {
            Tok::Word(w) => RawWord(w),
            Tok::IoNumber(n) => RawWord(n.to_string()),
            t => return Err(format!("expected redirection target, got {t:?}")),
        };
        Ok(Some(Redir { fd, kind, target }))
    }
}

fn is_valid_func_name(s: &str) -> bool {
    !s.is_empty()
        && !matches!(
            s,
            "if" | "then" | "elif" | "else" | "fi" | "for" | "while" | "until" | "do" | "done"
                | "case" | "esac" | "in" | "{" | "}" | "!" | "[[" | "]]"
        )
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-' || b == b'.' || b == b':')
}

fn is_valid_var_name(s: &str) -> bool {
    let b = s.as_bytes();
    !b.is_empty()
        && (b[0].is_ascii_alphabetic() || b[0] == b'_')
        && b[1..].iter().all(|c| c.is_ascii_alphanumeric() || *c == b'_')
}

fn try_parse_assign(word: &str) -> Option<Assign> {
    let eq = word.find('=')?;
    if eq == 0 {
        return None;
    }
    let (lhs, rhs) = word.split_at(eq);
    let rhs = &rhs[1..];
    let (name, append) = if let Some(n) = lhs.strip_suffix('+') {
        (n, true)
    } else {
        (lhs, false)
    };
    if !is_valid_var_name(name) {
        return None;
    }
    // Check array literal `arr=(a b c)`
    let value = if rhs.starts_with('(') && rhs.ends_with(')') && rhs.len() >= 2 {
        let inner = &rhs[1..rhs.len() - 1];
        let elems = tokenize(inner)
            .ok()
            .map(|ts| {
                ts.into_iter()
                    .filter_map(|t| match t {
                        Tok::Word(w) => Some(RawWord(w)),
                        _ => None,
                    })
                    .collect()
            })
            .unwrap_or_default();
        AssignValue::Array(elems)
    } else {
        AssignValue::Scalar(RawWord(rhs.to_string()))
    };
    Some(Assign {
        name: name.to_string(),
        append,
        value,
    })
}

fn is_cond_unary(s: &str) -> bool {
    matches!(
        s,
        "-a" | "-b" | "-c" | "-d" | "-e" | "-f" | "-g" | "-h" | "-k" | "-L" | "-n" | "-O"
            | "-p" | "-r" | "-s" | "-S" | "-t" | "-u" | "-v" | "-w" | "-x" | "-z"
    )
}

fn is_cond_binary(s: &str) -> bool {
    matches!(
        s,
        "=" | "==" | "!=" | "=~" | "-eq" | "-ne" | "-lt" | "-le" | "-gt" | "-ge" | "-nt" | "-ot"
            | "-ef"
    )
}
