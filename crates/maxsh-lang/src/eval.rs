//! Forkless POSIX.1-2024 + Bash evaluator, Whole-Pipeline Fusion Optimizer,
//! zero-copy multi-stage pipeline execution, and Job-Object external process bridge.

use std::io::{Read, Write};
use std::process::{Command, Stdio};
use std::sync::Arc;
use std::time::Duration;

use maxcore_os::proc::ChildTreeGuard;
use maxcore_os::{fast_stat, resolve_path};
use maxcore_pipe::{flush_global_stdout, pipe_channel, CancelToken, IoReader, IoTable, IoWriter};
use maxgrep::engine::{self, Build, Engines};

use crate::arith::eval_arith;
use crate::ast::*;
use crate::expand::{expand_heredoc_body, expand_single, expand_words, CmdSubStdinGuard};
use crate::glob::glob_match;
use crate::state::{ShellState, VarVal};

/// Structured flow control returned by AST evaluation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FlowControl {
    Normal(i32),
    Return(i32),
    Break(usize),
    Continue(usize),
    Exit(i32),
}

impl FlowControl {
    #[inline]
    pub fn status(self) -> i32 {
        match self {
            Self::Normal(s) | Self::Return(s) | Self::Exit(s) => s,
            Self::Break(_) | Self::Continue(_) => 0,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct EvalOutcome {
    pub status: i32,
    pub exited: bool,
}

/// Pluggable command dispatcher implemented by `maxsh-builtins` (eliminates circular crate deps).
pub trait CommandDispatcher: Send + Sync {
    /// Returns true if `name` is a shell special/regular builtin or in-process coreutil.
    fn is_builtin(&self, name: &str) -> bool;

    /// Execute an in-process builtin/coreutil command with completely isolated `state`, `io`, `cancel`.
    fn run_builtin(
        &self,
        name: &str,
        args: &[String],
        state: &mut ShellState,
        io: &mut IoTable,
        cancel: &Arc<CancelToken>,
        ast_cache: &AstCache,
    ) -> FlowControl;
}

pub struct ShellEvaluator<'a> {
    disp: &'a dyn CommandDispatcher,
    ast_cache: Arc<AstCache>,
}

impl<'a> ShellEvaluator<'a> {
    pub fn new(disp: &'a dyn CommandDispatcher) -> Self {
        Self {
            disp,
            ast_cache: Arc::new(AstCache::default()),
        }
    }

    pub fn with_cache(disp: &'a dyn CommandDispatcher, ast_cache: Arc<AstCache>) -> Self {
        Self { disp, ast_cache }
    }

    pub fn eval_str(
        &mut self,
        src: &str,
        state: &mut ShellState,
        io: &mut IoTable,
        cancel: &Arc<CancelToken>,
    ) -> EvalOutcome {
        let stmt = match self.ast_cache.parse_cached(src) {
            Ok(s) => s,
            Err(e) => {
                let _ = writeln!(io.stderr, "{}: syntax error: {e}", state.arg0);
                state.last_status = 2;
                return EvalOutcome {
                    status: 2,
                    exited: false,
                };
            }
        };
        let fc = self.eval_stmt(&stmt, state, io, cancel);
        let status = fc.status();
        state.last_status = status;
        let exited = matches!(fc, FlowControl::Exit(_));
        // Run EXIT trap if exiting top-level script
        if exited {
            if let Some(trap_cmd) = state.traps.get("EXIT").cloned() {
                let _ = self.eval_str(&trap_cmd, state, io, cancel);
            }
        }
        EvalOutcome { status, exited }
    }

    pub fn eval_stmt(
        &mut self,
        stmt: &Stmt,
        state: &mut ShellState,
        io: &mut IoTable,
        cancel: &Arc<CancelToken>,
    ) -> FlowControl {
        let mut last = 0i32;
        for item in &stmt.items {
            if cancel.is_cancelled() {
                return FlowControl::Exit(cancel.reason().exit_code());
            }
            let fc = self.eval_and_or(item, state, io, cancel);
            match fc {
                FlowControl::Normal(s) => {
                    last = s;
                    state.last_status = s;
                    if state.opts.errexit && s != 0 && item.rest.is_empty() && !item.first.negated {
                        return FlowControl::Exit(s);
                    }
                }
                other => return other,
            }
        }
        FlowControl::Normal(last)
    }

    fn eval_and_or(
        &mut self,
        ao: &AndOr,
        state: &mut ShellState,
        io: &mut IoTable,
        cancel: &Arc<CancelToken>,
    ) -> FlowControl {
        if ao.background {
            let cmd_str = format_and_or_sh(&ao.first, &ao.rest);
            let self_exe = std::env::current_exe().ok();
            let is_shell_bin = self_exe
                .as_ref()
                .and_then(|p| p.file_stem())
                .and_then(|s| s.to_str())
                .map(|s| {
                    let lo = s.to_ascii_lowercase();
                    matches!(lo.as_str(), "maxsh" | "flash-sh" | "sh" | "bash")
                })
                .unwrap_or(false);

            if is_shell_bin {
                if let Some(exe) = self_exe {
                    let _ = io.stdout.flush();
                    let _ = io.stderr.flush();
                    let inherit_out = matches!(io.stdout, IoWriter::OsStdout);
                    let inherit_err = matches!(io.stderr, IoWriter::OsStderr);
                    let mut cmd = Command::new(&exe);
                    cmd.arg("--standalone")
                        .arg("-c")
                        .arg(&cmd_str)
                        .current_dir(&state.cwd)
                        .stdin(Stdio::null())
                        .stdout(if inherit_out {
                            Stdio::inherit()
                        } else {
                            Stdio::piped()
                        })
                        .stderr(if inherit_err {
                            Stdio::inherit()
                        } else {
                            Stdio::piped()
                        });
                    cmd.env_clear();
                    for (k, v) in state.exported_env() {
                        cmd.env(k, v);
                    }
                    if let Ok(mut guard) = ChildTreeGuard::spawn(&mut cmd) {
                        if !inherit_out {
                            if let Some(mut c_out) = guard.child.stdout.take() {
                                let mut dst = io.stdout.clone();
                                std::thread::spawn(move || {
                                    let mut buf = [0u8; 8192];
                                    while let Ok(n) = c_out.read(&mut buf) {
                                        if n == 0 || dst.write_all(&buf[..n]).is_err() {
                                            break;
                                        }
                                    }
                                });
                            }
                        }
                        if !inherit_err {
                            if let Some(mut c_err) = guard.child.stderr.take() {
                                let mut dst = io.stderr.clone();
                                std::thread::spawn(move || {
                                    let mut buf = [0u8; 8192];
                                    while let Ok(n) = c_err.read(&mut buf) {
                                        if n == 0 || dst.write_all(&buf[..n]).is_err() {
                                            break;
                                        }
                                    }
                                });
                            }
                        }
                        state.last_bg_pid = guard.id();
                        state
                            .bg_children
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .push(guard);
                        return FlowControl::Normal(0);
                    }
                }
            }

            // Fallback (e.g. inside unit test runner): run in subshell with null stdin
            let mut bg_state = state.fork_subshell();
            let first = ao.first.clone();
            let rest = ao.rest.clone();
            let cancel_c = Arc::clone(cancel);
            let mut bg_io = IoTable {
                stdin: IoReader::Empty,
                stdout: io.stdout.clone(),
                stderr: io.stderr.clone(),
                extra_out: io.extra_out.clone(),
                extra_in: io.share_extra_in(),
            };
            let _ = self.eval_and_or_sync(&first, &rest, &mut bg_state, &mut bg_io, &cancel_c);
            state.last_bg_pid = bg_state.virtual_pid.wrapping_add(1);
            return FlowControl::Normal(0);
        }
        self.eval_and_or_sync(&ao.first, &ao.rest, state, io, cancel)
    }

    fn eval_and_or_sync(
        &mut self,
        first: &Pipeline,
        rest: &[(AndOrOp, Pipeline)],
        state: &mut ShellState,
        io: &mut IoTable,
        cancel: &Arc<CancelToken>,
    ) -> FlowControl {
        let fc = self.eval_pipeline(first, state, io, cancel);
        let mut status = match fc {
            FlowControl::Normal(s) => s,
            other => return other,
        };
        state.last_status = status;

        for (op, pipe) in rest {
            if cancel.is_cancelled() {
                return FlowControl::Exit(cancel.reason().exit_code());
            }
            let run_next = match op {
                AndOrOp::And => status == 0,
                AndOrOp::Or => status != 0,
            };
            if run_next {
                let fc = self.eval_pipeline(pipe, state, io, cancel);
                status = match fc {
                    FlowControl::Normal(s) => s,
                    other => return other,
                };
                state.last_status = status;
            }
        }
        FlowControl::Normal(status)
    }

    fn eval_pipeline(
        &mut self,
        pipe: &Pipeline,
        state: &mut ShellState,
        io: &mut IoTable,
        cancel: &Arc<CancelToken>,
    ) -> FlowControl {
        if pipe.stages.is_empty() {
            return FlowControl::Normal(0);
        }
        if pipe.stages.len() == 1 {
            let fc = self.eval_cmd(&pipe.stages[0].cmd, state, io, cancel);
            return match fc {
                FlowControl::Normal(s) => {
                    state.pipestatus.clear();
                    state.pipestatus.push(s);
                    let final_s = if pipe.negated { i32::from(s == 0) } else { s };
                    FlowControl::Normal(final_s)
                }
                other => other,
            };
        }

        // ── Whole-Pipeline Fusion Fast Path (Zero-Copy Query Planner) ────────
        if let Some((s0, s1)) = self.try_fused_pipeline(pipe, state, io, cancel) {
            state.pipestatus.clear();
            state.pipestatus.push(s0);
            state.pipestatus.push(s1);
            let mut final_s = if state.opts.pipefail {
                if s1 != 0 {
                    s1
                } else {
                    s0
                }
            } else {
                s1
            };
            if pipe.negated {
                final_s = i32::from(final_s == 0);
            }
            return FlowControl::Normal(final_s);
        }

        // ── General Multi-Stage Concurrent Zero-Copy Slab Pipeline ───────────
        let n = pipe.stages.len();
        let mut txs = Vec::with_capacity(n - 1);
        let mut rxs = Vec::with_capacity(n - 1);
        for _ in 0..(n - 1) {
            let (tx, rx) = pipe_channel(Arc::clone(cancel));
            txs.push(Some(tx));
            rxs.push(Some(rx));
        }

        let mut statuses = vec![0i32; n];
        // Share stdin for stage 0 so parent/outer loops retain their cursor cleanly
        let first_stdin = io.stdin.share();
        let final_stdout = io.stdout.clone();
        let shared_stderr = io.stderr.clone();
        let run_last_in_current = state.opts.lastpipe;
        let spawn_count = if run_last_in_current { n - 1 } else { n };
        let disp = self.disp;
        let cache = Arc::clone(&self.ast_cache);
        let mut stage_extra_ins: Vec<_> = (0..n).map(|_| io.share_extra_in()).collect();

        std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(spawn_count);
            let mut first_stdin_opt = Some(first_stdin);

            for i in 0..spawn_count {
                let stage = &pipe.stages[i];
                let mut stage_state = state.fork_subshell();
                let stage_in = if i == 0 {
                    first_stdin_opt.take().unwrap()
                } else {
                    IoReader::Pipe(rxs[i - 1].take().unwrap())
                };
                let (stage_out, stage_err) = if i + 1 == n {
                    (final_stdout.clone(), shared_stderr.clone())
                } else {
                    let tx = txs[i].take().unwrap();
                    let err_w = if stage.pipe_stderr {
                        IoWriter::Pipe(tx.clone())
                    } else {
                        shared_stderr.clone()
                    };
                    (IoWriter::Pipe(tx), err_w)
                };
                let mut stage_io = IoTable {
                    stdin: stage_in,
                    stdout: stage_out,
                    stderr: stage_err,
                    extra_out: io.extra_out.clone(),
                    extra_in: std::mem::take(&mut stage_extra_ins[i]),
                };
                let stage_cancel = Arc::clone(cancel);
                let stage_cache = Arc::clone(&cache);
                let cmd_ref = &stage.cmd;

                handles.push(s.spawn(move || {
                    let mut ev = ShellEvaluator::with_cache(disp, stage_cache);
                    let fc = ev.eval_cmd(cmd_ref, &mut stage_state, &mut stage_io, &stage_cancel);
                    // Drop `stage_io` here before returning so PipeTx/PipeRx close promptly!
                    drop(stage_io);
                    fc.status()
                }));
            }

            if run_last_in_current {
                let last_idx = n - 1;
                let mut last_io = IoTable {
                    stdin: IoReader::Pipe(rxs[last_idx - 1].take().unwrap()),
                    stdout: final_stdout,
                    stderr: shared_stderr,
                    extra_out: io.extra_out.clone(),
                    extra_in: std::mem::take(&mut stage_extra_ins[last_idx]),
                };
                let fc = self.eval_cmd(&pipe.stages[last_idx].cmd, state, &mut last_io, cancel);
                drop(last_io);
                statuses[last_idx] = fc.status();
            }

            for (i, h) in handles.into_iter().enumerate() {
                statuses[i] = h.join().unwrap_or(1);
            }
        });

        state.pipestatus = statuses.clone();
        let mut final_s = if state.opts.pipefail {
            statuses
                .iter()
                .rev()
                .copied()
                .find(|&c| c != 0)
                .unwrap_or(0)
        } else {
            *statuses.last().unwrap_or(&0)
        };
        if pipe.negated {
            final_s = i32::from(final_s == 0);
        }
        FlowControl::Normal(final_s)
    }

    /// Whole-Pipeline Algebraic Fusion Optimizer:
    /// 1. `cat file | grep/wc ...` -> elides `cat`, feeds file directly (mmap!)
    /// 2. Bounded pure-producer builtin (`echo`/`printf`/`pwd`/...) piped into
    ///    any pure filter builtin (`grep`/`wc`/`sed`/`awk`/`jq`/...) -> runs
    ///    stage 0 into an in-memory `DataSlab` on the current thread and hands
    ///    it zero-copy to stage 1 (0 OS threads spawned!).
    fn try_fused_pipeline(
        &mut self,
        pipe: &Pipeline,
        state: &mut ShellState,
        io: &mut IoTable,
        cancel: &Arc<CancelToken>,
    ) -> Option<(i32, i32)> {
        if pipe.stages.len() != 2 || pipe.stages[0].pipe_stderr {
            return None;
        }
        let (Cmd::Simple(c0), Cmd::Simple(c1)) = (&pipe.stages[0].cmd, &pipe.stages[1].cmd) else {
            return None;
        };
        if !c0.assigns.is_empty() || !c0.redirs.is_empty() || !c1.assigns.is_empty() {
            return None;
        }
        // Stage 1 may have output redirections (`> file`, `2>&1`), but must not override stdin.
        let c1_redirs_stdin = c1.redirs.iter().any(|r| {
            matches!(
                r.kind,
                RedirKind::Read
                    | RedirKind::ReadWrite
                    | RedirKind::DupIn
                    | RedirKind::HereString
                    | RedirKind::HereDoc { .. }
            )
        });
        if c1_redirs_stdin {
            return None;
        }
        let w0 = expand_words(&c0.words, state, self.disp, cancel).ok()?;
        let w1 = expand_words(&c1.words, state, self.disp, cancel).ok()?;
        if w0.is_empty() || w1.is_empty() {
            return None;
        }
        if state.funcs.contains_key(&w0[0]) || state.funcs.contains_key(&w1[0]) {
            return None;
        }

        // Fusion Rule 1: `cat <single_file> | grep/rg/wc <args...>`
        if w0[0] == "cat"
            && w0.len() == 2
            && !w0[1].starts_with('-')
            && matches!(w1[0].as_str(), "grep" | "egrep" | "fgrep" | "rg" | "wc")
        {
            let target = w1[0].as_str();
            let eligible = if target == "wc" {
                w1[1..].iter().all(|a| a.starts_with('-'))
            } else {
                true
            };
            if eligible {
                let path = resolve_path(&state.cwd, &w0[1]);
                if let Ok(reader) = IoReader::open_path(&path) {
                    let mut base_io = IoTable {
                        stdin: reader,
                        stdout: io.stdout.clone(),
                        stderr: io.stderr.clone(),
                        extra_out: io.extra_out.clone(),
                        extra_in: io.share_extra_in(),
                    };
                    let mut fused_io = if c1.redirs.is_empty() {
                        base_io
                    } else {
                        match self.apply_redirs(&c1.redirs, state, &mut base_io, cancel) {
                            Some(r) => r,
                            None => return Some((0, 1)),
                        }
                    };
                    let s1 = self
                        .disp
                        .run_builtin(
                            target,
                            &w1[1..],
                            state,
                            &mut fused_io,
                            cancel,
                            &self.ast_cache,
                        )
                        .status();
                    return Some((0, s1));
                }
            }
        }

        // Fusion Rule 2: Bounded pure-producer builtin -> pure filter builtin (0 OS threads!)
        let is_pure_producer = matches!(
            w0[0].as_str(),
            "echo" | "pwd" | "basename" | "dirname" | "true" | "false" | "uname" | "whoami"
        ) || (w0[0] == "printf"
            && w0.get(1).map(|s| s.as_str()) != Some("-v"));
        let is_pure_filter = matches!(
            w1[0].as_str(),
            "grep"
                | "egrep"
                | "fgrep"
                | "rg"
                | "maxgrep"
                | "wc"
                | "sed"
                | "awk"
                | "cut"
                | "tr"
                | "sort"
                | "uniq"
                | "head"
                | "tail"
                | "jq"
                | "rev"
                | "nl"
                | "base64"
                | "cat"
                | "tee"
        );
        if is_pure_producer && is_pure_filter {
            let buf = Arc::new(std::sync::Mutex::new(Vec::with_capacity(256)));
            let mut stage0_io = IoTable {
                stdin: IoReader::Empty,
                stdout: IoWriter::Buffer(Arc::clone(&buf)),
                stderr: io.stderr.clone(),
                extra_out: io.extra_out.clone(),
                extra_in: Default::default(),
            };
            let s0 = self
                .disp
                .run_builtin(
                    &w0[0],
                    &w0[1..],
                    state,
                    &mut stage0_io,
                    cancel,
                    &self.ast_cache,
                )
                .status();
            drop(stage0_io);
            let produced = match Arc::try_unwrap(buf) {
                Ok(m) => m.into_inner().unwrap_or_else(|e| e.into_inner()),
                Err(a) => a.lock().unwrap_or_else(|e| e.into_inner()).clone(),
            };
            let mut base_io = IoTable {
                stdin: IoReader::from_bytes(produced),
                stdout: io.stdout.clone(),
                stderr: io.stderr.clone(),
                extra_out: io.extra_out.clone(),
                extra_in: io.share_extra_in(),
            };
            let mut fused_io = if c1.redirs.is_empty() {
                base_io
            } else {
                match self.apply_redirs(&c1.redirs, state, &mut base_io, cancel) {
                    Some(r) => r,
                    None => return Some((s0, 1)),
                }
            };
            let s1 = self
                .disp
                .run_builtin(
                    &w1[0],
                    &w1[1..],
                    state,
                    &mut fused_io,
                    cancel,
                    &self.ast_cache,
                )
                .status();
            return Some((s0, s1));
        }

        None
    }

    fn eval_cmd(
        &mut self,
        cmd: &Cmd,
        state: &mut ShellState,
        io: &mut IoTable,
        cancel: &Arc<CancelToken>,
    ) -> FlowControl {
        match cmd {
            Cmd::Simple(sc) => self.eval_simple(sc, state, io, cancel),
            Cmd::Subshell { body, redirs } => {
                let mut sub = state.fork_subshell();
                let Some(mut sub_io) = self.apply_redirs(redirs, &mut sub, io, cancel) else {
                    return FlowControl::Normal(1);
                };
                let fc = self.eval_stmt(body, &mut sub, &mut sub_io, cancel);
                FlowControl::Normal(fc.status())
            }
            Cmd::BraceGroup { body, redirs } => {
                if redirs.is_empty() {
                    self.eval_stmt(body, state, io, cancel)
                } else {
                    let Some(mut r_io) = self.apply_redirs(redirs, state, io, cancel) else {
                        return FlowControl::Normal(1);
                    };
                    self.eval_stmt(body, state, &mut r_io, cancel)
                }
            }
            Cmd::If {
                branches,
                else_body,
                redirs,
            } => {
                let mut opt_io = if redirs.is_empty() {
                    None
                } else {
                    match self.apply_redirs(redirs, state, io, cancel) {
                        Some(r) => Some(r),
                        None => return FlowControl::Normal(1),
                    }
                };
                let cur_io = opt_io.as_mut().unwrap_or(io);
                let saved_e = state.opts.errexit;
                for (cond, body) in branches {
                    state.opts.errexit = false;
                    let c_fc = self.eval_stmt(cond, state, cur_io, cancel);
                    state.opts.errexit = saved_e;
                    if !matches!(c_fc, FlowControl::Normal(_)) {
                        return c_fc;
                    }
                    if c_fc.status() == 0 {
                        return self.eval_stmt(body, state, cur_io, cancel);
                    }
                }
                if let Some(eb) = else_body {
                    self.eval_stmt(eb, state, cur_io, cancel)
                } else {
                    FlowControl::Normal(0)
                }
            }
            Cmd::For {
                var,
                words,
                body,
                redirs,
            } => {
                let mut opt_io = if redirs.is_empty() {
                    None
                } else {
                    match self.apply_redirs(redirs, state, io, cancel) {
                        Some(r) => Some(r),
                        None => return FlowControl::Normal(1),
                    }
                };
                let cur_io = opt_io.as_mut().unwrap_or(io);
                let items = match words {
                    Some(ws) => match expand_words(ws, state, self.disp, cancel) {
                        Ok(v) => v,
                        Err(e) => {
                            let _ = writeln!(cur_io.stderr, "{}: {e}", state.arg0);
                            return FlowControl::Normal(1);
                        }
                    },
                    None => state.positional.clone(),
                };
                let mut last = 0i32;
                state.loop_depth += 1;
                for it in items {
                    if cancel.is_cancelled() {
                        state.loop_depth -= 1;
                        return FlowControl::Exit(cancel.reason().exit_code());
                    }
                    if let Err(e) = state.set_var(var, VarVal::Str(it)) {
                        let _ = writeln!(cur_io.stderr, "{}: {e}", state.arg0);
                        state.loop_depth -= 1;
                        return FlowControl::Normal(1);
                    }
                    match self.eval_stmt(body, state, cur_io, cancel) {
                        FlowControl::Normal(s) => last = s,
                        FlowControl::Break(1) => break,
                        FlowControl::Break(n) => {
                            state.loop_depth -= 1;
                            return FlowControl::Break(n - 1);
                        }
                        FlowControl::Continue(1) => continue,
                        FlowControl::Continue(n) => {
                            state.loop_depth -= 1;
                            return FlowControl::Continue(n - 1);
                        }
                        other => {
                            state.loop_depth -= 1;
                            return other;
                        }
                    }
                }
                state.loop_depth -= 1;
                FlowControl::Normal(last)
            }
            Cmd::CFor {
                init,
                cond,
                step,
                body,
                redirs,
            } => {
                let mut opt_io = if redirs.is_empty() {
                    None
                } else {
                    match self.apply_redirs(redirs, state, io, cancel) {
                        Some(r) => Some(r),
                        None => return FlowControl::Normal(1),
                    }
                };
                let cur_io = opt_io.as_mut().unwrap_or(io);
                if !init.is_empty() {
                    let e = match expand_single(init, state, self.disp, cancel) {
                        Ok(s) => s,
                        Err(e) => {
                            let _ = writeln!(cur_io.stderr, "{}: {e}", state.arg0);
                            return FlowControl::Normal(1);
                        }
                    };
                    if let Err(err) = eval_arith(&e, state) {
                        let _ = writeln!(cur_io.stderr, "{}: {err}", state.arg0);
                        return FlowControl::Normal(1);
                    }
                }
                let mut last = 0i32;
                state.loop_depth += 1;
                loop {
                    if cancel.is_cancelled() {
                        state.loop_depth -= 1;
                        return FlowControl::Exit(cancel.reason().exit_code());
                    }
                    if !cond.is_empty() {
                        let e = match expand_single(cond, state, self.disp, cancel) {
                            Ok(s) => s,
                            Err(err) => {
                                let _ = writeln!(cur_io.stderr, "{}: {err}", state.arg0);
                                state.loop_depth -= 1;
                                return FlowControl::Normal(1);
                            }
                        };
                        match eval_arith(&e, state) {
                            Ok(0) => break,
                            Ok(_) => {}
                            Err(err) => {
                                let _ = writeln!(cur_io.stderr, "{}: {err}", state.arg0);
                                state.loop_depth -= 1;
                                return FlowControl::Normal(1);
                            }
                        }
                    }
                    match self.eval_stmt(body, state, cur_io, cancel) {
                        FlowControl::Normal(s) => last = s,
                        FlowControl::Break(1) => break,
                        FlowControl::Break(n) => {
                            state.loop_depth -= 1;
                            return FlowControl::Break(n - 1);
                        }
                        FlowControl::Continue(1) => {}
                        FlowControl::Continue(n) => {
                            state.loop_depth -= 1;
                            return FlowControl::Continue(n - 1);
                        }
                        other => {
                            state.loop_depth -= 1;
                            return other;
                        }
                    }
                    if !step.is_empty() {
                        if let Ok(e) = expand_single(step, state, self.disp, cancel) {
                            let _ = eval_arith(&e, state);
                        }
                    }
                }
                state.loop_depth -= 1;
                FlowControl::Normal(last)
            }
            Cmd::While {
                cond,
                body,
                until,
                redirs,
            } => {
                let mut opt_io = if redirs.is_empty() {
                    None
                } else {
                    match self.apply_redirs(redirs, state, io, cancel) {
                        Some(r) => Some(r),
                        None => return FlowControl::Normal(1),
                    }
                };
                let cur_io = opt_io.as_mut().unwrap_or(io);
                let mut last = 0i32;
                state.loop_depth += 1;
                let saved_e = state.opts.errexit;
                loop {
                    if cancel.is_cancelled() {
                        state.loop_depth -= 1;
                        return FlowControl::Exit(cancel.reason().exit_code());
                    }
                    state.opts.errexit = false;
                    let c_fc = self.eval_stmt(cond, state, cur_io, cancel);
                    state.opts.errexit = saved_e;
                    if !matches!(c_fc, FlowControl::Normal(_)) {
                        state.loop_depth -= 1;
                        return c_fc;
                    }
                    let cond_ok = if *until {
                        c_fc.status() != 0
                    } else {
                        c_fc.status() == 0
                    };
                    if !cond_ok {
                        break;
                    }
                    match self.eval_stmt(body, state, cur_io, cancel) {
                        FlowControl::Normal(s) => last = s,
                        FlowControl::Break(1) => break,
                        FlowControl::Break(n) => {
                            state.loop_depth -= 1;
                            return FlowControl::Break(n - 1);
                        }
                        FlowControl::Continue(1) => continue,
                        FlowControl::Continue(n) => {
                            state.loop_depth -= 1;
                            return FlowControl::Continue(n - 1);
                        }
                        other => {
                            state.loop_depth -= 1;
                            return other;
                        }
                    }
                }
                state.loop_depth -= 1;
                FlowControl::Normal(last)
            }
            Cmd::Case { word, arms, redirs } => {
                let mut opt_io = if redirs.is_empty() {
                    None
                } else {
                    match self.apply_redirs(redirs, state, io, cancel) {
                        Some(r) => Some(r),
                        None => return FlowControl::Normal(1),
                    }
                };
                let cur_io = opt_io.as_mut().unwrap_or(io);
                let subject = match expand_single(&word.0, state, self.disp, cancel) {
                    Ok(s) => s,
                    Err(e) => {
                        let _ = writeln!(cur_io.stderr, "{}: {e}", state.arg0);
                        return FlowControl::Normal(1);
                    }
                };
                let mut fallthrough = false;
                let mut last = 0i32;
                for arm in arms {
                    let mut matched = fallthrough;
                    if !matched {
                        for p in &arm.patterns {
                            if let Ok(pat) = expand_single(&p.0, state, self.disp, cancel) {
                                if glob_match(pat.as_bytes(), subject.as_bytes(), false) {
                                    matched = true;
                                    break;
                                }
                            }
                        }
                    }
                    if matched {
                        let fc = self.eval_stmt(&arm.body, state, cur_io, cancel);
                        match fc {
                            FlowControl::Normal(s) => last = s,
                            other => return other,
                        }
                        match arm.term {
                            CaseTerm::Break => break,
                            CaseTerm::Fallthrough => fallthrough = true,
                            CaseTerm::Continue => fallthrough = false,
                        }
                    }
                }
                FlowControl::Normal(last)
            }
            Cmd::FuncDef { name, body } => {
                Arc::make_mut(&mut state.funcs).insert(name.clone(), Arc::clone(body));
                FlowControl::Normal(0)
            }
            Cmd::DoubleBracket { expr, redirs } => {
                let mut opt_io = if redirs.is_empty() {
                    None
                } else {
                    match self.apply_redirs(redirs, state, io, cancel) {
                        Some(r) => Some(r),
                        None => return FlowControl::Normal(1),
                    }
                };
                let cur_io = opt_io.as_mut().unwrap_or(io);
                match self.eval_cond_expr(expr, state, cur_io, cancel) {
                    Ok(true) => FlowControl::Normal(0),
                    Ok(false) => FlowControl::Normal(1),
                    Err(e) => {
                        let _ = writeln!(cur_io.stderr, "{}: {e}", state.arg0);
                        FlowControl::Normal(2)
                    }
                }
            }
            Cmd::ArithCmd { expr, redirs } => {
                let mut opt_io = if redirs.is_empty() {
                    None
                } else {
                    match self.apply_redirs(redirs, state, io, cancel) {
                        Some(r) => Some(r),
                        None => return FlowControl::Normal(1),
                    }
                };
                let cur_io = opt_io.as_mut().unwrap_or(io);
                let res = if !expr
                    .bytes()
                    .any(|b| matches!(b, b'$' | b'`' | b'\\' | b'\'' | b'"' | b'~'))
                {
                    eval_arith(expr, state)
                } else {
                    match expand_single(expr, state, self.disp, cancel) {
                        Ok(s) => eval_arith(&s, state),
                        Err(e) => Err(e),
                    }
                };
                match res {
                    Ok(v) => FlowControl::Normal(i32::from(v == 0)),
                    Err(e) => {
                        let _ = writeln!(cur_io.stderr, "{}: {e}", state.arg0);
                        FlowControl::Normal(1)
                    }
                }
            }
        }
    }

    fn eval_simple(
        &mut self,
        sc: &SimpleCmd,
        state: &mut ShellState,
        io: &mut IoTable,
        cancel: &Arc<CancelToken>,
    ) -> FlowControl {
        // Ultra-fast path: pure variable assignment (`x=$((x+i))`, `s="${s}a"`, `i=0`, etc.)
        if sc.words.is_empty() {
            let need_guard = !matches!(io.stdin, IoReader::Empty)
                && sc.assigns.iter().any(assign_may_cmdsub);
            let _stdin_guard = if need_guard {
                Some(CmdSubStdinGuard::push(&mut io.stdin))
            } else {
                None
            };
            for a in &sc.assigns {
                if let Err(e) = self.apply_assign(a, state, cancel) {
                    let _ = writeln!(io.stderr, "{}: {e}", state.arg0);
                    return FlowControl::Normal(1);
                }
            }
            drop(_stdin_guard);
            if !sc.redirs.is_empty() {
                if self.apply_redirs(&sc.redirs, state, io, cancel).is_none() {
                    return FlowControl::Normal(1);
                }
            }
            return FlowControl::Normal(0);
        }

        // Ultra-fast inline `[` test path (e.g., `while [ $i -lt 10000 ]`): zero Vec/String allocs!
        if sc.assigns.is_empty()
            && sc.redirs.is_empty()
            && !state.opts.xtrace
            && sc.words.len() == 5
            && sc.words[0].0 == "["
            && sc.words[4].0 == "]"
            && !state.funcs.contains_key("[")
        {
            if let Some(res) = self.try_fast_bracket_test(
                &sc.words[1].0,
                &sc.words[2].0,
                &sc.words[3].0,
                state,
            ) {
                return FlowControl::Normal(if res { 0 } else { 1 });
            }
        }

        let words = {
            let need_guard = !matches!(io.stdin, IoReader::Empty) && words_may_cmdsub(&sc.words);
            let _stdin_guard = if need_guard {
                Some(CmdSubStdinGuard::push(&mut io.stdin))
            } else {
                None
            };
            match expand_words(&sc.words, state, self.disp, cancel) {
                Ok(w) => w,
                Err(e) => {
                    let _ = writeln!(io.stderr, "{}: {e}", state.arg0);
                    return FlowControl::Normal(1);
                }
            }
        };

        if words.is_empty() {
            let need_guard = !matches!(io.stdin, IoReader::Empty)
                && sc.assigns.iter().any(assign_may_cmdsub);
            let _stdin_guard = if need_guard {
                Some(CmdSubStdinGuard::push(&mut io.stdin))
            } else {
                None
            };
            for a in &sc.assigns {
                if let Err(e) = self.apply_assign(a, state, cancel) {
                    let _ = writeln!(io.stderr, "{}: {e}", state.arg0);
                    return FlowControl::Normal(1);
                }
            }
            drop(_stdin_guard);
            if !sc.redirs.is_empty() {
                if self.apply_redirs(&sc.redirs, state, io, cancel).is_none() {
                    return FlowControl::Normal(1);
                }
            }
            return FlowControl::Normal(0);
        }

        // POSIX `exec` with redirections only (`exec 3< file`, `exec 3<&0`, `exec 3<&-`)
        // mutates the current shell's FD table persistently.
        if words.len() == 1 && words[0] == "exec" && !sc.redirs.is_empty() {
            return match self.apply_redirs(&sc.redirs, state, io, cancel) {
                Some(new_io) => {
                    *io = new_io;
                    FlowControl::Normal(0)
                }
                None => FlowControl::Normal(1),
            };
        }

        // Apply redirections
        let mut opt_io = if sc.redirs.is_empty() {
            None
        } else {
            match self.apply_redirs(&sc.redirs, state, io, cancel) {
                Some(r) => Some(r),
                None => return FlowControl::Normal(1),
            }
        };
        let cur_io = opt_io.as_mut().unwrap_or(io);

        if state.opts.xtrace {
            let _ = writeln!(cur_io.stderr, "+ {}", words.join(" "));
        }

        let cmd_name = &words[0];
        let args = &words[1..];

        // Temporary env overrides for `VAR=val cmd ...`
        let mut saved_vars: Vec<(String, Option<crate::state::VarEntry>)> = Vec::new();
        if !sc.assigns.is_empty() {
            for a in &sc.assigns {
                saved_vars.push((a.name.clone(), state.get_entry(&a.name).cloned()));
                if let Err(e) = self.apply_assign_exported(a, state, cancel) {
                    let _ = writeln!(cur_io.stderr, "{}: {e}", state.arg0);
                    return FlowControl::Normal(1);
                }
            }
        }

        let fc = self.dispatch_command(cmd_name, args, state, cur_io, cancel);

        // Restore temporary per-command env overrides
        if !saved_vars.is_empty() {
            let globals = Arc::make_mut(&mut state.globals);
            for (k, prev) in saved_vars {
                match prev {
                    Some(e) => {
                        globals.insert(k, e);
                    }
                    None => {
                        globals.remove(&k);
                    }
                }
            }
            state.bump_env_gen();
        }

        fc
    }

    #[inline]
    fn try_fast_bracket_test(
        &self,
        lhs_raw: &str,
        op_raw: &str,
        rhs_raw: &str,
        state: &ShellState,
    ) -> Option<bool> {
        let eval_int_operand = |raw: &str| -> Option<i64> {
            let b = raw.as_bytes();
            if b.is_empty() {
                return None;
            }
            if b[0] == b'$' {
                let name = &raw[1..];
                if !name.is_empty()
                    && (name.as_bytes()[0].is_ascii_alphabetic() || name.as_bytes()[0] == b'_')
                    && name.as_bytes()[1..]
                        .iter()
                        .all(|&c| c.is_ascii_alphanumeric() || c == b'_')
                {
                    if state.opts.nounset && state.get_entry(name).is_none() {
                        return None;
                    }
                    return Some(state.get_var_int(name));
                }
                return None;
            }
            // Literal integer
            let start = usize::from(b[0] == b'-' || b[0] == b'+');
            if start < b.len() && b[start..].iter().all(|c| c.is_ascii_digit()) {
                return raw.parse::<i64>().ok();
            }
            None
        };
        match op_raw {
            "-lt" => Some(eval_int_operand(lhs_raw)? < eval_int_operand(rhs_raw)?),
            "-le" => Some(eval_int_operand(lhs_raw)? <= eval_int_operand(rhs_raw)?),
            "-gt" => Some(eval_int_operand(lhs_raw)? > eval_int_operand(rhs_raw)?),
            "-ge" => Some(eval_int_operand(lhs_raw)? >= eval_int_operand(rhs_raw)?),
            "-eq" => Some(eval_int_operand(lhs_raw)? == eval_int_operand(rhs_raw)?),
            "-ne" => Some(eval_int_operand(lhs_raw)? != eval_int_operand(rhs_raw)?),
            _ => None,
        }
    }

    fn apply_assign(
        &mut self,
        a: &Assign,
        state: &mut ShellState,
        cancel: &Arc<CancelToken>,
    ) -> Result<(), String> {
        match &a.value {
            AssignValue::Scalar(rw) => {
                let raw = rw.0.as_str();
                // Fast Path 1: Pure arithmetic RHS `x=$((expr))` -> store `VarVal::Int` directly (0 allocs!)
                if !a.append && raw.starts_with("$((") && raw.ends_with("))") && raw.len() > 5 {
                    let inner = &raw[3..raw.len() - 2];
                    if !inner
                        .bytes()
                        .any(|b| matches!(b, b'$' | b'`' | b'\\' | b'\'' | b'"' | b'~'))
                        && !inner.contains("))")
                    {
                        let n = eval_arith(inner, state)?;
                        return state.set_var_int(&a.name, n);
                    }
                }
                // Fast Path 2: In-place self-append `s="${s}suffix"` (turns O(N^2) concat into O(N)!)
                // Honor `set -u` (`nounset`): fall back to normal expansion if variable is unset!
                if !a.append
                    && (!state.opts.nounset || state.get_entry(&a.name).is_some())
                    && raw.starts_with("\"${")
                    && raw.ends_with('"')
                {
                    let inner = &raw[3..raw.len() - 1];
                    if let Some(rest) = inner.strip_prefix(a.name.as_str()) {
                        if let Some(suffix) = rest.strip_prefix('}') {
                            if !suffix
                                .bytes()
                                .any(|b| matches!(b, b'$' | b'`' | b'\\' | b'"'))
                            {
                                return state.append_var_str(&a.name, suffix);
                            }
                        }
                    }
                }
                let val = expand_single(raw, state, self.disp, cancel)?;
                if a.append {
                    state.append_var_str(&a.name, &val)
                } else {
                    state.set_var(&a.name, VarVal::Str(val))
                }
            }
            AssignValue::Array(elems) => {
                let expanded = expand_words(elems, state, self.disp, cancel)?;
                if a.append {
                    let mut prev = match state.get_entry(&a.name).map(|e| &e.val) {
                        Some(VarVal::Array(v)) => v.clone(),
                        _ => Vec::new(),
                    };
                    prev.extend(expanded);
                    state.set_var(&a.name, VarVal::Array(prev))
                } else {
                    state.set_var(&a.name, VarVal::Array(expanded))
                }
            }
        }
    }

    fn apply_assign_exported(
        &mut self,
        a: &Assign,
        state: &mut ShellState,
        cancel: &Arc<CancelToken>,
    ) -> Result<(), String> {
        self.apply_assign(a, state, cancel)?;
        state.export_var(&a.name, None)
    }

    fn dispatch_command(
        &mut self,
        name: &str,
        args: &[String],
        state: &mut ShellState,
        io: &mut IoTable,
        cancel: &Arc<CancelToken>,
    ) -> FlowControl {
        // 1. User-defined shell function (unless bypassed via `command`)
        if let Some(body) = state.funcs.get(name).cloned() {
            return self.call_function(&body, args, state, io, cancel);
        }

        // 2. Shell special/regular builtins & physical-limit in-process coreutils
        if self.disp.is_builtin(name) {
            return self
                .disp
                .run_builtin(name, args, state, io, cancel, &self.ast_cache);
        }

        // 3. External command resolution via warm PATH cache + Shebang zero-spawn intercept!
        self.run_external(name, args, state, io, cancel)
    }

    fn call_function(
        &mut self,
        body: &Arc<Stmt>,
        args: &[String],
        state: &mut ShellState,
        io: &mut IoTable,
        cancel: &Arc<CancelToken>,
    ) -> FlowControl {
        if state.func_depth > 256 {
            let _ = writeln!(io.stderr, "{}: maximum function recursion depth exceeded", state.arg0);
            return FlowControl::Normal(1);
        }
        let prev_pos = std::mem::replace(&mut state.positional, args.to_vec());
        state.push_local_frame();
        state.func_depth += 1;

        let fc = self.eval_stmt(body, state, io, cancel);

        state.func_depth -= 1;
        state.pop_local_frame();
        state.positional = prev_pos;

        match fc {
            FlowControl::Return(s) => FlowControl::Normal(s),
            other => other,
        }
    }

    fn run_external(
        &mut self,
        name: &str,
        args: &[String],
        state: &mut ShellState,
        io: &mut IoTable,
        cancel: &Arc<CancelToken>,
    ) -> FlowControl {
        let is_direct = name.contains('/') || name.contains('\\');
        let resolved = if is_direct {
            let p = resolve_path(&state.cwd, name);
            state.path_cache.resolve_direct(&p)
        } else {
            let path_cache = Arc::clone(&state.path_cache);
            let (path_env, path_hash) = state.path_env_and_hash();
            path_cache.resolve_fast(name, &path_env, path_hash)
        };

        let Some(exe) = resolved else {
            let _ = writeln!(io.stderr, "{}: {name}: command not found", state.arg0);
            return FlowControl::Normal(127);
        };

        // Zero-spawn Shebang execution for `#!/bin/sh`, `#!/usr/bin/env bash`, etc.!
        if exe.is_posix_shebang {
            if let Ok(script) = std::fs::read_to_string(exe.path.as_ref()) {
                let mut sub = state.fork_subshell();
                sub.arg0 = maxcore_os::to_posix_display(exe.path.as_ref());
                sub.positional = args.to_vec();
                let outcome = self.eval_str(&script, &mut sub, io, cancel);
                return FlowControl::Normal(outcome.status);
            }
        }

        if matches!(io.stdout, IoWriter::OsStdout) {
            flush_global_stdout();
        }

        // ── Fast Path A (Unix): Direct `libc::posix_spawn` (`vfork`) + cached `envp` + zero-thread drain ──
        #[cfg(unix)]
        {
            use maxcore_os::unix_spawn::{drain_and_wait_unix, spawn_unix_fast, UnixStdio};
            use std::os::unix::io::AsRawFd;

            let env_blk = state.cached_env_block();
            let prefill_slice = match &io.stdin {
                IoReader::Memory { data, pos } => {
                    let rem = &data.as_slice()[*pos..];
                    if rem.len() <= 49152 {
                        Some(rem)
                    } else {
                        None
                    }
                }
                _ => None,
            };
            let stdin_spec = match &io.stdin {
                IoReader::OsStdin => UnixStdio::Inherit,
                IoReader::Empty => UnixStdio::Null,
                IoReader::File(f) => UnixStdio::Fd(f.lock().unwrap_or_else(|e| e.into_inner()).as_raw_fd()),
                _ => UnixStdio::Pipe,
            };
            let stdout_spec = match &io.stdout {
                IoWriter::OsStdout => UnixStdio::Inherit,
                IoWriter::OsStderr => UnixStdio::Fd(2),
                IoWriter::Null => UnixStdio::Null,
                IoWriter::File(f) => UnixStdio::Fd(f.lock().unwrap_or_else(|e| e.into_inner()).as_raw_fd()),
                _ => UnixStdio::Pipe,
            };
            let stderr_spec = if io.stdout.same_sink(&io.stderr) {
                if matches!(io.stderr, IoWriter::OsStderr) {
                    UnixStdio::Inherit
                } else {
                    UnixStdio::DupStdout
                }
            } else {
                match &io.stderr {
                    IoWriter::OsStderr => UnixStdio::Inherit,
                    IoWriter::OsStdout => UnixStdio::Fd(1),
                    IoWriter::Null => UnixStdio::Null,
                    IoWriter::File(f) => {
                        UnixStdio::Fd(f.lock().unwrap_or_else(|e| e.into_inner()).as_raw_fd())
                    }
                    _ => UnixStdio::Pipe,
                }
            };

            let armed = cancel.is_armed();
            match spawn_unix_fast(
                &exe.c_path,
                args,
                &state.cwd,
                &env_blk,
                stdin_spec,
                stdout_spec,
                stderr_spec,
                armed,
                prefill_slice,
            ) {
                Ok(mut child) => {
                    // Mark prefilled in-memory stdin as consumed if write-end was already closed.
                    if prefill_slice.is_some() && child.in_fd.is_none() {
                        if let IoReader::Memory { data, pos } = &mut io.stdin {
                            *pos = data.len();
                        }
                    }

                    if let Some(in_fd) = child.in_fd.take() {
                        // Streaming / large stdin: only 1 feeder thread while main thread drains & waits!
                        let mut reader = std::mem::replace(&mut io.stdin, IoReader::Empty);
                        let code = std::thread::scope(|s| {
                            let h = s.spawn(move || {
                                let mut w = std::fs::File::from(in_fd);
                                while let Ok(Some(slab)) = reader.next_slab() {
                                    if w.write_all(slab.as_slice()).is_err() {
                                        break;
                                    }
                                }
                                drop(w);
                            });
                            let c = drain_and_wait_unix(
                                &mut child,
                                &mut io.stdout,
                                &mut io.stderr,
                                armed,
                                || cancel.is_cancelled(),
                                cancel.reason().exit_code(),
                            );
                            let _ = h.join();
                            c
                        });
                        return FlowControl::Normal(code);
                    } else {
                        let code = drain_and_wait_unix(
                            &mut child,
                            &mut io.stdout,
                            &mut io.stderr,
                            armed,
                            || cancel.is_cancelled(),
                            cancel.reason().exit_code(),
                        );
                        return FlowControl::Normal(code);
                    }
                }
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                    // Self-heal stale cache entry if cached binary was removed from disk!
                    if is_direct {
                        state.path_cache.invalidate_direct(exe.path.as_ref());
                    } else {
                        state.path_cache.invalidate_cmd(name);
                    }
                    let _ = writeln!(io.stderr, "{}: {name}: command not found", state.arg0);
                    return FlowControl::Normal(127);
                }
                Err(e) if e.kind() == std::io::ErrorKind::Unsupported => {
                    // Fall through to general `std::process::Command` fallback below.
                }
                Err(e) => {
                    let _ = writeln!(io.stderr, "{}: {name}: {e}", state.arg0);
                    return FlowControl::Normal(126);
                }
            }
        }

        // ── Fast Path B (Windows): Direct `CreateProcessW` + cached UTF-16 env + zero-thread overlapped pipes ──
        #[cfg(windows)]
        if !exe.is_batch {
            use maxcore_os::win_spawn::{run_win_fast, WinStdio};
            use std::os::windows::io::AsRawHandle;

            let can_fast_stdin = match &io.stdin {
                IoReader::OsStdin | IoReader::Empty | IoReader::File(_) => true,
                IoReader::Memory { data, pos } => data.len().saturating_sub(*pos) <= 49152,
                _ => false,
            };
            if can_fast_stdin {
                let env_blk = state.cached_env_block();
                let prefill_slice = match &io.stdin {
                    IoReader::Memory { data, pos } => Some(&data.as_slice()[*pos..]),
                    _ => None,
                };
                let stdin_spec = match &io.stdin {
                    IoReader::OsStdin => WinStdio::Inherit,
                    IoReader::Empty => WinStdio::Null,
                    IoReader::File(f) => WinStdio::Handle(
                        f.lock().unwrap_or_else(|e| e.into_inner()).as_raw_handle() as usize,
                    ),
                    _ => WinStdio::Pipe,
                };
                let stdout_spec = match &io.stdout {
                    IoWriter::OsStdout => WinStdio::Inherit,
                    IoWriter::OsStderr => WinStdio::StdErr,
                    IoWriter::Null => WinStdio::Null,
                    IoWriter::File(f) => WinStdio::Handle(
                        f.lock().unwrap_or_else(|e| e.into_inner()).as_raw_handle() as usize,
                    ),
                    _ => WinStdio::Pipe,
                };
                let stderr_spec = if io.stdout.same_sink(&io.stderr) {
                    WinStdio::DupStdout
                } else {
                    match &io.stderr {
                        IoWriter::OsStderr => WinStdio::Inherit,
                        IoWriter::OsStdout => WinStdio::StdOut,
                        IoWriter::Null => WinStdio::Null,
                        IoWriter::File(f) => WinStdio::Handle(
                            f.lock().unwrap_or_else(|e| e.into_inner()).as_raw_handle() as usize,
                        ),
                        _ => WinStdio::Pipe,
                    }
                };

                match run_win_fast(
                    &exe.wide_path,
                    args,
                    &state.cwd,
                    &env_blk,
                    stdin_spec,
                    stdout_spec,
                    stderr_spec,
                    prefill_slice,
                    &mut io.stdout,
                    &mut io.stderr,
                    cancel.is_armed(),
                    || cancel.is_cancelled(),
                    cancel.reason().exit_code(),
                ) {
                    Ok(code) => {
                        if prefill_slice.is_some() {
                            if let IoReader::Memory { data, pos } = &mut io.stdin {
                                *pos = data.len();
                            }
                        }
                        return FlowControl::Normal(code);
                    }
                    Err(e) if e.raw_os_error() == Some(2) || e.raw_os_error() == Some(3) => {
                        if is_direct {
                            state.path_cache.invalidate_direct(exe.path.as_ref());
                        } else {
                            state.path_cache.invalidate_cmd(name);
                        }
                        let _ = writeln!(io.stderr, "{}: {name}: command not found", state.arg0);
                        return FlowControl::Normal(127);
                    }
                    Err(e)
                        if e.kind() == std::io::ErrorKind::Unsupported
                            || e.kind() == std::io::ErrorKind::WouldBlock
                            || e.raw_os_error() == Some(193) =>
                    {
                        // Fall through to `std::process::Command` fallback (e.g. non-PE / batch / pseudo-handle).
                    }
                    Err(e) => {
                        let _ = writeln!(io.stderr, "{}: {name}: {e}", state.arg0);
                        return FlowControl::Normal(126);
                    }
                }
            }
        }

        // ── General Fallback (`std::process::Command` for `.bat`/`.cmd`, huge streaming stdin on Windows, etc.) ──
        let mut cmd = Command::new(exe.path.as_ref());
        cmd.args(args);
        cmd.current_dir(&state.cwd);
        cmd.env_clear();
        for (k, v) in state.exported_env() {
            cmd.env(k, v);
        }

        let need_pipe_in = !matches!(io.stdin, IoReader::OsStdin | IoReader::Empty);
        let need_pipe_out = !matches!(io.stdout, IoWriter::OsStdout | IoWriter::Null);
        let need_pipe_err = !matches!(io.stderr, IoWriter::OsStderr | IoWriter::Null);

        cmd.stdin(if matches!(io.stdin, IoReader::OsStdin) {
            Stdio::inherit()
        } else if matches!(io.stdin, IoReader::Empty) {
            Stdio::null()
        } else {
            Stdio::piped()
        });
        cmd.stdout(match io.stdout {
            IoWriter::OsStdout => Stdio::inherit(),
            IoWriter::Null => Stdio::null(),
            _ => Stdio::piped(),
        });
        cmd.stderr(match io.stderr {
            IoWriter::OsStderr => Stdio::inherit(),
            IoWriter::Null => Stdio::null(),
            _ => Stdio::piped(),
        });

        let mut guard = match ChildTreeGuard::spawn(&mut cmd) {
            Ok(g) => g,
            Err(e) => {
                let _ = writeln!(io.stderr, "{}: {name}: {e}", state.arg0);
                return FlowControl::Normal(126);
            }
        };

        if !need_pipe_in && !need_pipe_out && !need_pipe_err && !cancel.is_armed() {
            let code = match guard.child.wait() {
                Ok(st) => st.code().unwrap_or(1),
                Err(_) => 1,
            };
            return FlowControl::Normal(code);
        }

        // Stream stdin/stdout/stderr concurrently while supporting instant timeout/kill!
        let child_in = if need_pipe_in {
            guard.child.stdin.take()
        } else {
            None
        };
        let child_out = if need_pipe_out {
            guard.child.stdout.take()
        } else {
            None
        };
        let child_err = if need_pipe_err {
            guard.child.stderr.take()
        } else {
            None
        };

        let mut out_w = io.stdout.clone();
        let mut err_w = io.stderr.clone();

        let status_code = std::thread::scope(|s| {
            // Feed stdin
            let in_handle = child_in.map(|mut w| {
                let mut reader = std::mem::replace(&mut io.stdin, IoReader::Empty);
                s.spawn(move || {
                    while let Ok(Some(slab)) = reader.next_slab() {
                        if w.write_all(slab.as_slice()).is_err() {
                            break;
                        }
                    }
                    drop(w);
                })
            });

            // Drain stdout
            let out_handle = child_out.map(|mut r| {
                s.spawn(move || {
                    let mut buf = [0u8; 32 * 1024];
                    loop {
                        match r.read(&mut buf) {
                            Ok(0) | Err(_) => break,
                            Ok(n) => {
                                if out_w.write_all(&buf[..n]).is_err() {
                                    break;
                                }
                            }
                        }
                    }
                })
            });

            // Drain stderr
            let err_handle = child_err.map(|mut r| {
                s.spawn(move || {
                    let mut buf = [0u8; 16 * 1024];
                    loop {
                        match r.read(&mut buf) {
                            Ok(0) | Err(_) => break,
                            Ok(n) => {
                                let _ = err_w.write_all(&buf[..n]);
                            }
                        }
                    }
                })
            });

            let code = if !cancel.is_armed() {
                // Zero-polling direct kernel wait!
                match guard.child.wait() {
                    Ok(st) => st.code().unwrap_or(1),
                    Err(_) => 1,
                }
            } else {
                loop {
                    if cancel.is_cancelled() {
                        guard.kill_tree();
                        let _ = guard.child.wait();
                        break cancel.reason().exit_code();
                    }
                    match guard.child.try_wait() {
                        Ok(Some(st)) => break st.code().unwrap_or(1),
                        Ok(None) => std::thread::sleep(Duration::from_millis(1)),
                        Err(_) => break 1,
                    }
                }
            };

            if let Some(h) = out_handle {
                let _ = h.join();
            }
            if let Some(h) = err_handle {
                let _ = h.join();
            }
            if let Some(h) = in_handle {
                let _ = h.join();
            }
            code
        });

        FlowControl::Normal(status_code)
    }

    fn apply_redirs(
        &mut self,
        redirs: &[Redir],
        state: &mut ShellState,
        base: &mut IoTable,
        cancel: &Arc<CancelToken>,
    ) -> Option<IoTable> {
        let mut out = IoTable {
            stdin: IoReader::Empty,
            stdout: base.stdout.clone(),
            stderr: base.stderr.clone(),
            extra_out: base.extra_out.clone(),
            extra_in: base.share_extra_in(),
        };
        let mut took_stdin = false;

        for r in redirs {
            match &r.kind {
                RedirKind::HereDoc { body, expand, .. } => {
                    let fd = r.fd.unwrap_or(0);
                    let text = if *expand {
                        match expand_heredoc_body(body, state, self.disp, cancel) {
                            Ok(t) => t,
                            Err(e) => {
                                let _ = writeln!(base.stderr, "{}: {e}", state.arg0);
                                return None;
                            }
                        }
                    } else {
                        body.clone()
                    };
                    let reader = IoReader::from_bytes(text.into_bytes());
                    if fd == 0 {
                        out.stdin = reader;
                        took_stdin = true;
                    } else {
                        out.set_fd_in(fd, reader);
                    }
                }
                RedirKind::HereString => {
                    let fd = r.fd.unwrap_or(0);
                    let mut text = match expand_single(&r.target.0, state, self.disp, cancel) {
                        Ok(t) => t,
                        Err(e) => {
                            let _ = writeln!(base.stderr, "{}: {e}", state.arg0);
                            return None;
                        }
                    };
                    text.push('\n');
                    let reader = IoReader::from_bytes(text.into_bytes());
                    if fd == 0 {
                        out.stdin = reader;
                        took_stdin = true;
                    } else {
                        out.set_fd_in(fd, reader);
                    }
                }
                RedirKind::Read | RedirKind::ReadWrite => {
                    let fd = r.fd.unwrap_or(0);
                    let target = match expand_single(&r.target.0, state, self.disp, cancel) {
                        Ok(t) => t,
                        Err(e) => {
                            let _ = writeln!(base.stderr, "{}: {e}", state.arg0);
                            return None;
                        }
                    };
                    let p = resolve_path(&state.cwd, &target);
                    match IoReader::open_path(&p) {
                        Ok(reader) => {
                            if fd == 0 {
                                out.stdin = reader;
                                took_stdin = true;
                            } else {
                                out.set_fd_in(fd, reader);
                            }
                        }
                        Err(e) => {
                            let _ = writeln!(base.stderr, "{}: {target}: {e}", state.arg0);
                            return None;
                        }
                    }
                }
                RedirKind::Write | RedirKind::Clobber | RedirKind::Append => {
                    let fd = r.fd.unwrap_or(1);
                    let target = match expand_single(&r.target.0, state, self.disp, cancel) {
                        Ok(t) => t,
                        Err(e) => {
                            let _ = writeln!(base.stderr, "{}: {e}", state.arg0);
                            return None;
                        }
                    };
                    let p = resolve_path(&state.cwd, &target);
                    if state.opts.noclobber
                        && matches!(r.kind, RedirKind::Write)
                        && p.exists()
                        && maxcore_os::is_virtual_dev(target.as_bytes()).is_none()
                    {
                        let _ = writeln!(
                            base.stderr,
                            "{}: {target}: cannot overwrite existing file",
                            state.arg0
                        );
                        return None;
                    }
                    let append = matches!(r.kind, RedirKind::Append);
                    match IoWriter::open_path(&p, append) {
                        Ok(w) => set_out_fd(&mut out, fd, w),
                        Err(e) => {
                            let _ = writeln!(base.stderr, "{}: {target}: {e}", state.arg0);
                            return None;
                        }
                    }
                }
                RedirKind::WriteBoth | RedirKind::AppendBoth => {
                    let target = match expand_single(&r.target.0, state, self.disp, cancel) {
                        Ok(t) => t,
                        Err(e) => {
                            let _ = writeln!(base.stderr, "{}: {e}", state.arg0);
                            return None;
                        }
                    };
                    let p = resolve_path(&state.cwd, &target);
                    let append = matches!(r.kind, RedirKind::AppendBoth);
                    match IoWriter::open_path(&p, append) {
                        Ok(w) => {
                            out.stdout = w.clone();
                            out.stderr = w;
                        }
                        Err(e) => {
                            let _ = writeln!(base.stderr, "{}: {target}: {e}", state.arg0);
                            return None;
                        }
                    }
                }
                RedirKind::DupOut => {
                    let dst_fd = r.fd.unwrap_or(1);
                    let target = expand_single(&r.target.0, state, self.disp, cancel).ok()?;
                    if target == "-" {
                        set_out_fd(&mut out, dst_fd, IoWriter::Null);
                    } else if let Ok(src_fd) = target.parse::<u32>() {
                        let w = get_out_fd(&out, src_fd);
                        set_out_fd(&mut out, dst_fd, w);
                    } else {
                        // Bash shorthand `>&file` == `&>file` when fd omitted
                        let p = resolve_path(&state.cwd, &target);
                        match IoWriter::open_path(&p, false) {
                            Ok(w) => {
                                out.stdout = w.clone();
                                out.stderr = w;
                            }
                            Err(e) => {
                                let _ = writeln!(base.stderr, "{}: {target}: {e}", state.arg0);
                                return None;
                            }
                        }
                    }
                }
                RedirKind::DupIn => {
                    let dst_fd = r.fd.unwrap_or(0);
                    let target = expand_single(&r.target.0, state, self.disp, cancel).ok()?;
                    if target == "-" {
                        if dst_fd == 0 {
                            out.stdin = IoReader::Empty;
                            took_stdin = true;
                        } else {
                            out.close_fd_in(dst_fd);
                        }
                    } else if let Ok(src_fd) = target.parse::<u32>() {
                        let shared = if src_fd == 0 {
                            if took_stdin {
                                out.stdin.share()
                            } else {
                                base.stdin.share()
                            }
                        } else if out.extra_in.contains_key(&src_fd) {
                            out.share_fd_in(src_fd)
                        } else {
                            base.share_fd_in(src_fd)
                        };
                        if dst_fd == 0 {
                            out.stdin = shared;
                            took_stdin = true;
                        } else {
                            out.set_fd_in(dst_fd, shared);
                        }
                    }
                }
            }
        }

        if !took_stdin {
            out.stdin = base.stdin.share();
        }
        Some(out)
    }

    fn eval_cond_expr(
        &mut self,
        expr: &CondExpr,
        state: &mut ShellState,
        io: &mut IoTable,
        cancel: &Arc<CancelToken>,
    ) -> Result<bool, String> {
        match expr {
            CondExpr::Or(a, b) => {
                Ok(self.eval_cond_expr(a, state, io, cancel)?
                    || self.eval_cond_expr(b, state, io, cancel)?)
            }
            CondExpr::And(a, b) => {
                Ok(self.eval_cond_expr(a, state, io, cancel)?
                    && self.eval_cond_expr(b, state, io, cancel)?)
            }
            CondExpr::Not(a) => Ok(!self.eval_cond_expr(a, state, io, cancel)?),
            CondExpr::Word(w) => Ok(!expand_single(&w.0, state, self.disp, cancel)?.is_empty()),
            CondExpr::Unary(op, arg) => {
                let v = expand_single(&arg.0, state, self.disp, cancel)?;
                Ok(eval_unary_test(op, &v, state))
            }
            CondExpr::Binary(lhs, op, rhs) => {
                let l = expand_single(&lhs.0, state, self.disp, cancel)?;
                let r = expand_single(&rhs.0, state, self.disp, cancel)?;
                match op.as_str() {
                    "=" | "==" => {
                        if crate::glob::has_glob_meta(r.as_bytes()) {
                            Ok(glob_match(r.as_bytes(), l.as_bytes(), false))
                        } else {
                            Ok(l == r)
                        }
                    }
                    "!=" => {
                        if crate::glob::has_glob_meta(r.as_bytes()) {
                            Ok(!glob_match(r.as_bytes(), l.as_bytes(), false))
                        } else {
                            Ok(l != r)
                        }
                    }
                    "<" => Ok(l < r),
                    ">" => Ok(l > r),
                    "=~" => {
                        // Reuse maxgrep's regex engine directly for Bash `[[ str =~ regex ]]`!
                        let pat = vec![r.into_bytes()];
                        let prog = engine::build(
                            &pat,
                            &Build {
                                fixed: false,
                                ci: false,
                                word: false,
                                line_regexp: false,
                                multiline: false,
                                dotall: false,
                                sep: b'\n',
                                regex_size_limit: None,
                                dfa_size_limit: None,
                                pcre2: false,
                                pcre2_unicode: false,
                            },
                        )?;
                        let lb = l.as_bytes();
                        let cap_opt = match &prog.engines {
                            Engines::Fixed(lit) => lit
                                .find_from(lb, 0)
                                .map(|(s, e)| (s, e, vec![(s, e)])),
                            Engines::Re { re, .. } => re.captures_from(lb, 0),
                            Engines::Pcre2(p) => p.captures_from(lb, 0),
                        };
                        if let Some((s, e, caps)) = cap_opt {
                            let mut rem = vec![l[s..e].to_string()];
                            for &(cs, ce) in caps.iter().skip(1) {
                                if cs != usize::MAX && ce <= l.len() {
                                    rem.push(l[cs..ce].to_string());
                                } else {
                                    rem.push(String::new());
                                }
                            }
                            state.bash_rematch = rem;
                            Ok(true)
                        } else {
                            state.bash_rematch.clear();
                            Ok(false)
                        }
                    }
                    "-eq" => Ok(l.trim().parse::<i64>().unwrap_or(0) == r.trim().parse::<i64>().unwrap_or(0)),
                    "-ne" => Ok(l.trim().parse::<i64>().unwrap_or(0) != r.trim().parse::<i64>().unwrap_or(0)),
                    "-lt" => Ok(l.trim().parse::<i64>().unwrap_or(0) < r.trim().parse::<i64>().unwrap_or(0)),
                    "-le" => Ok(l.trim().parse::<i64>().unwrap_or(0) <= r.trim().parse::<i64>().unwrap_or(0)),
                    "-gt" => Ok(l.trim().parse::<i64>().unwrap_or(0) > r.trim().parse::<i64>().unwrap_or(0)),
                    "-ge" => Ok(l.trim().parse::<i64>().unwrap_or(0) >= r.trim().parse::<i64>().unwrap_or(0)),
                    "-nt" => {
                        let ml = fast_stat(&resolve_path(&state.cwd, &l), true).ok();
                        let mr = fast_stat(&resolve_path(&state.cwd, &r), true).ok();
                        Ok(match (ml, mr) {
                            (Some(a), Some(b)) => (a.mtime_sec, a.mtime_nsec) > (b.mtime_sec, b.mtime_nsec),
                            (Some(_), None) => true,
                            _ => false,
                        })
                    }
                    "-ot" => {
                        let ml = fast_stat(&resolve_path(&state.cwd, &l), true).ok();
                        let mr = fast_stat(&resolve_path(&state.cwd, &r), true).ok();
                        Ok(match (ml, mr) {
                            (Some(a), Some(b)) => (a.mtime_sec, a.mtime_nsec) < (b.mtime_sec, b.mtime_nsec),
                            (None, Some(_)) => true,
                            _ => false,
                        })
                    }
                    _ => Err(format!("unknown conditional binary operator '{op}'")),
                }
            }
        }
    }
}

/// Shared POSIX file/string unary predicate evaluator (used by both `[[ ... ]]` and `test`/`[`).
pub fn eval_unary_test(op: &str, v: &str, state: &ShellState) -> bool {
    match op {
        "-z" => v.is_empty(),
        "-n" => !v.is_empty(),
        "-v" => state.get_var(v).is_some(),
        "-t" => state.is_tty,
        "-L" | "-h" => fast_stat(&resolve_path(&state.cwd, v), false)
            .map(|m| m.is_symlink)
            .unwrap_or(false),
        "-e" | "-a" => fast_stat(&resolve_path(&state.cwd, v), true).is_ok(),
        "-f" => fast_stat(&resolve_path(&state.cwd, v), true)
            .map(|m| m.is_file)
            .unwrap_or(false),
        "-d" => fast_stat(&resolve_path(&state.cwd, v), true)
            .map(|m| m.is_dir)
            .unwrap_or(false),
        "-s" => fast_stat(&resolve_path(&state.cwd, v), true)
            .map(|m| m.size > 0)
            .unwrap_or(false),
        "-r" => fast_stat(&resolve_path(&state.cwd, v), true).is_ok(),
        "-w" => fast_stat(&resolve_path(&state.cwd, v), true)
            .map(|m| !m.readonly)
            .unwrap_or(false),
        "-x" => fast_stat(&resolve_path(&state.cwd, v), true)
            .map(|m| m.is_dir || (m.mode & 0o111) != 0 || cfg!(windows))
            .unwrap_or(false),
        _ => false,
    }
}

fn get_out_fd(io: &IoTable, fd: u32) -> IoWriter {
    match fd {
        1 => io.stdout.clone(),
        2 => io.stderr.clone(),
        n => io.extra_out.get(&n).cloned().unwrap_or(IoWriter::Null),
    }
}

fn set_out_fd(io: &mut IoTable, fd: u32, w: IoWriter) {
    match fd {
        1 => io.stdout = w,
        2 => io.stderr = w,
        n => {
            io.extra_out.insert(n, w);
        }
    }
}

#[inline]
fn has_cmd_subst_syntax(s: &str) -> bool {
    let b = s.as_bytes();
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'`' {
            return true;
        }
        if b[i] == b'$' && i + 1 < b.len() && b[i + 1] == b'(' {
            if i + 2 >= b.len() || b[i + 2] != b'(' {
                return true;
            }
        }
        i += 1;
    }
    false
}

#[inline]
fn assign_may_cmdsub(a: &Assign) -> bool {
    match &a.value {
        AssignValue::Scalar(w) => has_cmd_subst_syntax(&w.0),
        AssignValue::Array(ws) => ws.iter().any(|w| has_cmd_subst_syntax(&w.0)),
    }
}

#[inline]
fn words_may_cmdsub(ws: &[RawWord]) -> bool {
    ws.iter().any(|w| has_cmd_subst_syntax(&w.0))
}

fn format_and_or_sh(first: &Pipeline, rest: &[(AndOrOp, Pipeline)]) -> String {
    let mut out = String::new();
    fmt_pipeline(first, &mut out);
    for (op, p) in rest {
        out.push_str(match op {
            AndOrOp::And => " && ",
            AndOrOp::Or => " || ",
        });
        fmt_pipeline(p, &mut out);
    }
    out
}

fn fmt_stmt(stmt: &Stmt, out: &mut String) {
    for (i, ao) in stmt.items.iter().enumerate() {
        if i > 0 {
            out.push_str("; ");
        }
        fmt_pipeline(&ao.first, out);
        for (op, p) in &ao.rest {
            out.push_str(match op {
                AndOrOp::And => " && ",
                AndOrOp::Or => " || ",
            });
            fmt_pipeline(p, out);
        }
        if ao.background {
            out.push_str(" &");
        }
    }
}

fn fmt_pipeline(p: &Pipeline, out: &mut String) {
    if p.negated {
        out.push_str("! ");
    }
    for (i, st) in p.stages.iter().enumerate() {
        if i > 0 {
            out.push_str(if p.stages[i - 1].pipe_stderr {
                " |& "
            } else {
                " | "
            });
        }
        fmt_cmd(&st.cmd, out);
    }
}

fn fmt_redirs(redirs: &[Redir], out: &mut String) {
    for r in redirs {
        out.push(' ');
        if let Some(fd) = r.fd {
            out.push_str(&fd.to_string());
        }
        match &r.kind {
            RedirKind::Read => {
                out.push('<');
                out.push_str(&r.target.0);
            }
            RedirKind::Write => {
                out.push('>');
                out.push_str(&r.target.0);
            }
            RedirKind::Clobber => {
                out.push_str(">|");
                out.push_str(&r.target.0);
            }
            RedirKind::Append => {
                out.push_str(">>");
                out.push_str(&r.target.0);
            }
            RedirKind::ReadWrite => {
                out.push_str("<>");
                out.push_str(&r.target.0);
            }
            RedirKind::DupIn => {
                out.push_str("<&");
                out.push_str(&r.target.0);
            }
            RedirKind::DupOut => {
                out.push_str(">&");
                out.push_str(&r.target.0);
            }
            RedirKind::WriteBoth => {
                out.push_str("&>");
                out.push_str(&r.target.0);
            }
            RedirKind::AppendBoth => {
                out.push_str("&>>");
                out.push_str(&r.target.0);
            }
            RedirKind::HereString => {
                out.push_str("<<<");
                out.push_str(&r.target.0);
            }
            RedirKind::HereDoc { body, expand, .. } => {
                if *expand {
                    out.push_str("<<__MAXSH_BG_EOF__\n");
                } else {
                    out.push_str("<<'__MAXSH_BG_EOF__'\n");
                }
                out.push_str(body);
                if !body.ends_with('\n') {
                    out.push('\n');
                }
                out.push_str("__MAXSH_BG_EOF__\n");
            }
        }
    }
}

fn fmt_cmd(cmd: &Cmd, out: &mut String) {
    match cmd {
        Cmd::Simple(sc) => {
            let mut first = true;
            for a in &sc.assigns {
                if !first {
                    out.push(' ');
                }
                first = false;
                out.push_str(&a.name);
                out.push_str(if a.append { "+=" } else { "=" });
                match &a.value {
                    AssignValue::Scalar(w) => out.push_str(&w.0),
                    AssignValue::Array(ws) => {
                        out.push('(');
                        for (idx, w) in ws.iter().enumerate() {
                            if idx > 0 {
                                out.push(' ');
                            }
                            out.push_str(&w.0);
                        }
                        out.push(')');
                    }
                }
            }
            for w in &sc.words {
                if !first {
                    out.push(' ');
                }
                first = false;
                out.push_str(&w.0);
            }
            fmt_redirs(&sc.redirs, out);
        }
        Cmd::Subshell { body, redirs } => {
            out.push_str("( ");
            fmt_stmt(body, out);
            out.push_str(" )");
            fmt_redirs(redirs, out);
        }
        Cmd::BraceGroup { body, redirs } => {
            out.push_str("{ ");
            fmt_stmt(body, out);
            out.push_str("; }");
            fmt_redirs(redirs, out);
        }
        Cmd::While {
            cond,
            body,
            until,
            redirs,
        } => {
            out.push_str(if *until { "until " } else { "while " });
            fmt_stmt(cond, out);
            out.push_str("; do ");
            fmt_stmt(body, out);
            out.push_str("; done");
            fmt_redirs(redirs, out);
        }
        Cmd::If {
            branches,
            else_body,
            redirs,
        } => {
            for (idx, (c, b)) in branches.iter().enumerate() {
                out.push_str(if idx == 0 { "if " } else { "; elif " });
                fmt_stmt(c, out);
                out.push_str("; then ");
                fmt_stmt(b, out);
            }
            if let Some(eb) = else_body {
                out.push_str("; else ");
                fmt_stmt(eb, out);
            }
            out.push_str("; fi");
            fmt_redirs(redirs, out);
        }
        Cmd::For {
            var,
            words,
            body,
            redirs,
        } => {
            out.push_str("for ");
            out.push_str(var);
            if let Some(ws) = words {
                out.push_str(" in");
                for w in ws {
                    out.push(' ');
                    out.push_str(&w.0);
                }
            }
            out.push_str("; do ");
            fmt_stmt(body, out);
            out.push_str("; done");
            fmt_redirs(redirs, out);
        }
        Cmd::CFor {
            init,
            cond,
            step,
            body,
            redirs,
        } => {
            out.push_str("for ((");
            out.push_str(init);
            out.push(';');
            out.push_str(cond);
            out.push(';');
            out.push_str(step);
            out.push_str(")); do ");
            fmt_stmt(body, out);
            out.push_str("; done");
            fmt_redirs(redirs, out);
        }
        Cmd::ArithCmd { expr, redirs } => {
            out.push_str("((");
            out.push_str(expr);
            out.push_str("))");
            fmt_redirs(redirs, out);
        }
        _ => out.push_str("true"),
    }
}
