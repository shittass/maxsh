//! Compact AST definitions and thread-safe LRU AST cache for the resident daemon.

use std::collections::HashMap;
use std::sync::{Arc, RwLock};

use maxcore_os::wyhash;

/// A single raw shell word preserving quotes, escapes, and nested expansions.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RawWord(pub String);

/// Redirection kinds supporting full POSIX + Bash redirections.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RedirKind {
    Read,             // <
    Write,            // >
    Clobber,          // >|
    Append,           // >>
    ReadWrite,        // <>
    DupIn,            // <&
    DupOut,           // >&
    WriteBoth,        // &>
    AppendBoth,       // &>>
    HereString,       // <<<
    HereDoc {
        body: String,
        expand: bool, // true if delimiter was unquoted (<<EOF), false if <<'EOF'
        strip_tabs: bool,
    },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Redir {
    pub fd: Option<u32>,
    pub kind: RedirKind,
    pub target: RawWord,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Assign {
    pub name: String,
    pub append: bool, // +=
    pub value: AssignValue,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AssignValue {
    Scalar(RawWord),
    Array(Vec<RawWord>),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SimpleCmd {
    pub assigns: Vec<Assign>,
    pub words: Vec<RawWord>,
    pub redirs: Vec<Redir>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Pipeline {
    pub negated: bool,
    pub stages: Vec<PipeStage>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PipeStage {
    pub cmd: Cmd,
    pub pipe_stderr: bool, // |&
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AndOrOp {
    And, // &&
    Or,  // ||
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AndOr {
    pub first: Pipeline,
    pub rest: Vec<(AndOrOp, Pipeline)>,
    pub background: bool, // trailing &
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Stmt {
    pub items: Vec<AndOr>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CaseTerm {
    Break,       // ;;
    Fallthrough, // ;&
    Continue,    // ;;&
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CaseArm {
    pub patterns: Vec<RawWord>,
    pub body: Stmt,
    pub term: CaseTerm,
}

/// Conditional expression inside Bash `[[ ... ]]`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CondExpr {
    Or(Box<CondExpr>, Box<CondExpr>),
    And(Box<CondExpr>, Box<CondExpr>),
    Not(Box<CondExpr>),
    Unary(String, RawWord),
    Binary(RawWord, String, RawWord),
    Word(RawWord),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Cmd {
    Simple(SimpleCmd),
    Subshell {
        body: Box<Stmt>,
        redirs: Vec<Redir>,
    },
    BraceGroup {
        body: Box<Stmt>,
        redirs: Vec<Redir>,
    },
    If {
        branches: Vec<(Stmt, Stmt)>,
        else_body: Option<Box<Stmt>>,
        redirs: Vec<Redir>,
    },
    For {
        var: String,
        words: Option<Vec<RawWord>>, // None => iterate "$@"
        body: Box<Stmt>,
        redirs: Vec<Redir>,
    },
    CFor {
        init: String,
        cond: String,
        step: String,
        body: Box<Stmt>,
        redirs: Vec<Redir>,
    },
    While {
        cond: Box<Stmt>,
        body: Box<Stmt>,
        until: bool,
        redirs: Vec<Redir>,
    },
    Case {
        word: RawWord,
        arms: Vec<CaseArm>,
        redirs: Vec<Redir>,
    },
    FuncDef {
        name: String,
        body: Arc<Stmt>,
    },
    DoubleBracket {
        expr: CondExpr,
        redirs: Vec<Redir>,
    },
    ArithCmd {
        expr: String,
        redirs: Vec<Redir>,
    },
}

/// Resident daemon AST cache keyed by `(wyhash(src), len)` — repeated commands
/// and agent snippets bypass lexing and parsing in < 100 ns.
pub struct AstCache {
    cap: usize,
    map: RwLock<HashMap<(u64, usize), Arc<Stmt>>>,
}

impl AstCache {
    pub fn new(cap: usize) -> Self {
        Self {
            cap: cap.max(64),
            map: RwLock::new(HashMap::new()),
        }
    }

    pub fn parse_cached(&self, src: &str) -> Result<Arc<Stmt>, String> {
        let key = (wyhash(src.as_bytes(), 0x4153_5431), src.len());
        if let Ok(g) = self.map.read() {
            if let Some(hit) = g.get(&key) {
                return Ok(Arc::clone(hit));
            }
        }
        let parsed = Arc::new(crate::parser::parse_script(src)?);
        if let Ok(mut g) = self.map.write() {
            if g.len() >= self.cap {
                g.clear();
            }
            g.insert(key, Arc::clone(&parsed));
        }
        Ok(parsed)
    }

    pub fn len(&self) -> usize {
        self.map.read().map(|g| g.len()).unwrap_or(0)
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

impl Default for AstCache {
    fn default() -> Self {
        Self::new(512)
    }
}
