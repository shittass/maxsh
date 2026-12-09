//! `maxsh-lang`: POSIX.1-2024 + Bash shell engine with SIMD lexer, cached AST,
//! 7-step word expansion, forkless Copy-on-Write `ShellState`, zero-copy pipeline
//! execution, and whole-pipeline fusion optimizer.

pub mod arith;
pub mod ast;
pub mod eval;
pub mod expand;
pub mod glob;
pub mod lexer;
pub mod parser;
pub mod state;

pub use ast::{AstCache, Stmt};
pub use eval::{CommandDispatcher, EvalOutcome, FlowControl, ShellEvaluator};
pub use state::{ShellOpts, ShellState, VarVal};
