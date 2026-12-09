//! `maxsh`: Single-EXE, zero-startup-latency resident POSIX/Bash shell & physical-limit
//! coreutils for Windows (built upon `maxgrep`), designed from first principles to be
//! agent-friendly.

use std::io::{self, BufRead, BufReader, IsTerminal, Read, Write};
use std::path::PathBuf;
use std::sync::Arc;

use maxcore_os::{resolve_path, to_posix_display, PathCache};
use maxcore_pipe::{
    flush_global_stdout, set_stdout_line_buffered, CancelReason, CancelToken, IoReader, IoTable,
};
use maxsh_builtins::{BuiltinRegistry, APPLET_NAMES};
use maxsh_daemon::{
    daemon_status, daemon_stop, ensure_daemon_running, exec_one_json, run_agent_rpc_stdio,
    run_daemon_forever, try_exec_via_daemon,
};
use maxsh_lang::{AstCache, CommandDispatcher, ShellEvaluator, ShellOpts, ShellState};

const HELP_TEXT: &str = "\
maxsh 0.1.0 — Agent-friendly, physical-limit POSIX/Bash shell & coreutils for Windows (powered by maxgrep)

Usage:
  maxsh [OPTIONS] -c <command> [args...]    Execute command string
  maxsh [OPTIONS] <script.sh> [args...]     Execute shell script
  maxsh                                     Interactive shell (or read script from piped stdin)
  <applet> [args...]                        Multi-call applet dispatch (sh, bash, grep, rg, find, wc, ...)

Agent-Friendly Modes:
  --agent-rpc                 Persistent zero-latency NDJSON RPC over stdio (<50us/cmd, stateful sessions)
  --json                      Emit structured JSON {exit_code,stdout,stderr,truncated,duration_us,cwd}
  --session <id>              Reuse persistent shell session (cwd/env/functions) in resident daemon
  --timeout <ms>              Hard command timeout in ms (kills entire Win32 Job Object process tree)
  --max-output <bytes>        Smart head(60%)+tail(40%) output truncation budget

Resident Daemon & Single-EXE Tools:
  --daemon                    Run resident background daemon (auto-started on demand)
  --daemon-start              Start resident daemon if not already running
  --daemon-status             Show resident daemon status, cache hits, and working set KiB
  --daemon-stop               Gracefully stop resident daemon
  --standalone                Bypass daemon and execute directly in-process
  --install-links <dir>       Create zero-byte hardlinks (sh, bash, grep, rg, find, ...) to this single EXE
  --applets                   List all built-in POSIX/coreutils applets
  --version                   Print version
  --help                      Show this help
";

fn detect_applet(arg0: &str) -> String {
    let base = arg0.rsplit(['/', '\\']).next().unwrap_or(arg0);
    let stem = base
        .strip_suffix(".exe")
        .or_else(|| base.strip_suffix(".EXE"))
        .unwrap_or(base);
    stem.to_ascii_lowercase()
}

fn main() {
    #[cfg(unix)]
    unsafe {
        libc::signal(libc::SIGPIPE, libc::SIG_DFL);
    }

    let raw_args: Vec<String> = std::env::args().collect();
    let arg0 = raw_args.first().map(|s| s.as_str()).unwrap_or("maxsh");
    let applet = detect_applet(arg0);
    let args = &raw_args[1..];

    let is_flash_sh = applet == "flash-sh";
    let is_shell_applet = matches!(
        applet.as_str(),
        "maxsh" | "flash-sh" | "sh" | "bash" | "dash" | "ash"
    );
    let posix_mode = applet == "sh" || applet == "dash" || applet == "ash";

    // Fast path for non-shell multi-call applets (`grep`, `rg`, `find`, `wc`, `ls`, ...)
    if !is_shell_applet && BuiltinRegistry.is_builtin(&applet) {
        let code = run_applet_fast(&applet, args);
        flush_global_stdout();
        std::process::exit(code);
    }

    // Parse leading maxsh-specific control flags (stop at `-c`, `--`, or first non-option script)
    // When invoked as `flash-sh` (DSH fl-bash host), ALWAYS run standalone in-process so we never
    // forward commands across a Windows ACL sandbox boundary to an unsandboxed daemon.
    let mut standalone = is_flash_sh || std::env::var_os("MAXSH_STANDALONE").is_some();
    let mut json_output = false;
    let mut timeout_ms = 0u64;
    let mut timeout_display = String::new();
    let mut max_output_bytes = 0u64;
    let mut session_id = String::new();
    let mut force_posix = posix_mode;
    let mut pass_args: Vec<String> = Vec::with_capacity(args.len());

    let mut i = 0usize;
    while i < args.len() {
        let a = &args[i];
        match a.as_str() {
            "--standby" => std::process::exit(run_standby(&applet, force_posix)),
            "--daemon" => std::process::exit(run_daemon_forever()),
            "--daemon-start" => match ensure_daemon_running() {
                Ok(()) => {
                    println!("maxsh daemon started");
                    std::process::exit(0);
                }
                Err(e) => {
                    eprintln!("maxsh: failed to start daemon: {e}");
                    std::process::exit(1);
                }
            },
            "--daemon-status" => match daemon_status() {
                Ok(s) => {
                    print!("{s}");
                    std::process::exit(0);
                }
                Err(_) => {
                    println!("maxsh daemon offline");
                    std::process::exit(1);
                }
            },
            "--daemon-stop" => match daemon_stop() {
                Ok(s) => {
                    print!("{s}");
                    std::process::exit(0);
                }
                Err(_) => {
                    println!("maxsh daemon not running");
                    std::process::exit(0);
                }
            },
            "--agent-rpc" => std::process::exit(run_agent_rpc_stdio()),
            "--install-links" => {
                let Some(dir) = args.get(i + 1) else {
                    eprintln!("maxsh: --install-links requires a target directory");
                    std::process::exit(2);
                };
                std::process::exit(install_links(dir));
            }
            "--applets" => {
                println!("{}", APPLET_NAMES.join(" "));
                std::process::exit(0);
            }
            "--help" if pass_args.is_empty() => {
                print!("{HELP_TEXT}");
                std::process::exit(0);
            }
            "--version" if pass_args.is_empty() => {
                if is_flash_sh {
                    println!(
                        "flash-sh 1.0.3 (maxsh {}; POSIX.1-2024 + Bash + maxgrep SIMD engine)",
                        env!("CARGO_PKG_VERSION")
                    );
                } else {
                    println!(
                        "maxsh {} (POSIX.1-2024 + Bash + maxgrep SIMD engine)",
                        env!("CARGO_PKG_VERSION")
                    );
                }
                std::process::exit(0);
            }
            "--standalone" => {
                standalone = true;
                i += 1;
            }
            "--json" => {
                json_output = true;
                i += 1;
            }
            "--posix" => {
                force_posix = true;
                i += 1;
            }
            "--timeout" => {
                if let Some(v) = args.get(i + 1) {
                    let (ms, disp) = parse_cli_timeout(v, is_flash_sh);
                    timeout_ms = ms;
                    timeout_display = disp;
                }
                i += 2;
            }
            "--max-output" => {
                if let Some(v) = args.get(i + 1) {
                    max_output_bytes = v.parse().unwrap_or(0);
                }
                i += 2;
            }
            "--session" => {
                if let Some(v) = args.get(i + 1) {
                    session_id = v.clone();
                }
                i += 2;
            }
            "-c" => {
                pass_args.extend(args[i..].iter().cloned());
                break;
            }
            _ => {
                pass_args.extend(args[i..].iter().cloned());
                break;
            }
        }
    }

    // No command/script arguments -> interactive REPL or piped stdin script
    if pass_args.is_empty() {
        if io::stdin().is_terminal() {
            std::process::exit(run_interactive(force_posix));
        }
        let mut script = String::new();
        let _ = io::stdin().read_to_string(&mut script);
        let code = run_standalone_shell(
            &applet,
            &["-c".to_string(), script],
            force_posix,
            json_output,
            timeout_ms,
            &timeout_display,
            is_flash_sh,
            max_output_bytes,
            IoReader::Empty,
        );
        flush_global_stdout();
        std::process::exit(code);
    }

    // Fast path: route non-interactive `-c` / script execution through resident daemon!
    if !standalone {
        let piped_stdin = maxsh_daemon::client::read_piped_stdin_if_present();
        let auto_start = std::env::var_os("MAXSH_NO_AUTOSTART").is_none();
        if let Ok(outcome) = try_exec_via_daemon(
            &applet,
            &pass_args,
            force_posix,
            json_output,
            timeout_ms,
            max_output_bytes,
            &session_id,
            auto_start,
            piped_stdin.as_deref(),
        ) {
            std::process::exit(outcome.exit_code);
        }
        // Seamless fallback to in-process execution if daemon IPC is blocked by sandbox
        let stdin_r = match piped_stdin {
            Some(b) => IoReader::from_bytes(b),
            None => IoReader::Empty,
        };
        let code = run_standalone_shell(
            &applet,
            &pass_args,
            force_posix,
            json_output,
            timeout_ms,
            &timeout_display,
            is_flash_sh,
            max_output_bytes,
            stdin_r,
        );
        flush_global_stdout();
        std::process::exit(code);
    }

    let stdin_r = if maxsh_daemon::client::stdin_is_pipe_or_file() {
        IoReader::OsStdin
    } else {
        IoReader::Empty
    };
    let code = run_standalone_shell(
        &applet,
        &pass_args,
        force_posix,
        json_output,
        timeout_ms,
        &timeout_display,
        is_flash_sh,
        max_output_bytes,
        stdin_r,
    );
    flush_global_stdout();
    std::process::exit(code);
}

fn run_applet_fast(applet: &str, args: &[String]) -> i32 {
    // Route through resident daemon if already running (zero startup overhead), else direct in-process!
    if std::env::var_os("MAXSH_STANDALONE").is_none() {
        let piped = maxsh_daemon::client::read_piped_stdin_if_present();
        if let Ok(outcome) = try_exec_via_daemon(
            applet,
            args,
            false,
            false,
            0,
            0,
            "",
            false,
            piped.as_deref(),
        ) {
            return outcome.exit_code;
        }
        let stdin_r = match piped {
            Some(b) => IoReader::from_bytes(b),
            None => IoReader::Empty,
        };
        return run_applet_standalone(applet, args, stdin_r);
    }
    let stdin_r = if maxsh_daemon::client::stdin_is_pipe_or_file() {
        IoReader::OsStdin
    } else {
        IoReader::Empty
    };
    run_applet_standalone(applet, args, stdin_r)
}

fn run_applet_standalone(applet: &str, args: &[String], stdin_r: IoReader) -> i32 {
    let path_cache = Arc::new(PathCache::new());
    let mut state = ShellState::from_os_env(ShellOpts::bash_default(), path_cache);
    state.arg0 = applet.to_string();
    state.is_tty = io::stdout().is_terminal();
    set_stdout_line_buffered(state.is_tty);
    let mut io_table = IoTable {
        stdin: stdin_r,
        stdout: maxcore_pipe::IoWriter::OsStdout,
        stderr: maxcore_pipe::IoWriter::OsStderr,
        extra_out: Default::default(),
        extra_in: Default::default(),
    };
    let cancel = Arc::new(CancelToken::new());
    let cache = AstCache::default();
    BuiltinRegistry
        .run_builtin(applet, args, &mut state, &mut io_table, &cancel, &cache)
        .status()
}

fn parse_cli_timeout(v: &str, seconds_default: bool) -> (u64, String) {
    let trimmed = v.trim();
    if trimmed.is_empty() {
        return (0, String::new());
    }
    if seconds_default || trimmed.contains('.') || trimmed.ends_with('s') || trimmed.ends_with('S')
    {
        let num = trimmed.trim_end_matches(['s', 'S']);
        if let Ok(secs) = num.parse::<f64>() {
            if secs.is_finite() && secs > 0.0 {
                let ms = (secs * 1000.0).round().max(1.0) as u64;
                return (ms, format_timeout_secs(ms));
            }
        }
        return (0, String::new());
    }
    let ms = trimmed.parse::<u64>().unwrap_or(0);
    (ms, format_timeout_secs(ms))
}

fn format_timeout_secs(timeout_ms: u64) -> String {
    if timeout_ms % 1000 == 0 {
        format!("{}", timeout_ms / 1000)
    } else {
        let s = format!("{:.3}", (timeout_ms as f64) / 1000.0);
        s.trim_end_matches('0').trim_end_matches('.').to_string()
    }
}

/// `fl-bash` / `dsh-flash-presets` pre-warmed standby mode (`--standby`):
/// 1. Pre-warm `PathCache`, `AstCache`, and a parked `Condvar` timeout watchdog BEFORE `"FSHR"`.
/// 2. Emit 4-byte ready magic `"FSHR"` immediately on stdout and flush.
/// 3. Read one binary `FSH1` frame from stdin until EOF (0 bytes = clean idle eviction -> exit 0).
/// 4. Construct `ShellState` directly from the FSH1 `(cwd, env)` table (zero OS `SetEnvironmentVariableW`
///    churn, zero thread spawn on hot dispatch) and execute immediately.
fn run_standby(applet: &str, force_posix: bool) -> i32 {
    use std::sync::{Condvar, Mutex};

    enum WatchCmd {
        Idle,
        Arm { timeout_ms: u64, label: String },
        Done,
    }

    let path_cache = Arc::new(PathCache::new());
    let ast_cache = Arc::new(AstCache::new(64));
    let cancel = Arc::new(CancelToken::new());
    let timeout_marked = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let watch_pair = Arc::new((Mutex::new(WatchCmd::Idle), Condvar::new()));

    // Spawn and park watchdog during free pre-warm time (0 thread spawns on command dispatch!)
    {
        let pair = Arc::clone(&watch_pair);
        let sc = Arc::clone(&cancel);
        let tm = Arc::clone(&timeout_marked);
        std::thread::spawn(move || {
            let (mu, cv) = &*pair;
            let mut g = mu.lock().unwrap_or_else(|e| e.into_inner());
            let (timeout_ms, label) = loop {
                match &*g {
                    WatchCmd::Idle => {
                        g = cv.wait(g).unwrap_or_else(|e| e.into_inner());
                    }
                    WatchCmd::Done => return,
                    WatchCmd::Arm { timeout_ms, label } => break (*timeout_ms, label.clone()),
                }
            };
            let dur = std::time::Duration::from_millis(timeout_ms);
            let deadline = std::time::Instant::now() + dur;
            loop {
                if matches!(*g, WatchCmd::Done) {
                    return;
                }
                let now = std::time::Instant::now();
                if now >= deadline {
                    break;
                }
                let (ng, res) = cv
                    .wait_timeout(g, deadline.saturating_duration_since(now))
                    .unwrap_or_else(|e| e.into_inner());
                g = ng;
                if matches!(*g, WatchCmd::Done) {
                    return;
                }
                if res.timed_out() {
                    break;
                }
            }
            sc.cancel(CancelReason::Timeout);
            maxcore_os::terminate_root_job();
            if !tm.swap(true, std::sync::atomic::Ordering::AcqRel) {
                flush_global_stdout();
                let _ = writeln!(
                    io::stderr(),
                    "flash-sh: timed out after {label}s, process tree killed"
                );
                let _ = io::stderr().flush();
            }
            // Wait up to 250 ms for graceful unwind, otherwise hard-exit 124.
            let grace = std::time::Duration::from_millis(250);
            let (ng, _) = cv
                .wait_timeout(g, grace)
                .unwrap_or_else(|e| e.into_inner());
            if matches!(*ng, WatchCmd::Done) {
                return;
            }
            maxcore_os::terminate_root_job();
            flush_global_stdout();
            let _ = io::stderr().flush();
            std::process::exit(124);
        });
    }

    {
        let mut out = io::stdout().lock();
        if out.write_all(b"FSHR").is_err() || out.flush().is_err() {
            return 1;
        }
    }
    let mut frame = Vec::with_capacity(8192);
    if io::stdin().lock().read_to_end(&mut frame).is_err() {
        return 1;
    }
    if frame.is_empty() {
        let (mu, cv) = &*watch_pair;
        *mu.lock().unwrap_or_else(|e| e.into_inner()) = WatchCmd::Done;
        cv.notify_one();
        return 0;
    }
    if frame.len() < 24 || &frame[..4] != b"FSH1" {
        let _ = writeln!(io::stderr(), "flash-sh: invalid FSH1 standby frame");
        return 2;
    }

    let mut off = 4usize;
    let read_u32 = |buf: &[u8], pos: &mut usize| -> Option<usize> {
        if *pos + 4 > buf.len() {
            return None;
        }
        let n = u32::from_le_bytes(buf[*pos..*pos + 4].try_into().ok()?) as usize;
        *pos += 4;
        Some(n)
    };
    let read_str = |buf: &[u8], pos: &mut usize| -> Option<String> {
        let len = read_u32(buf, pos)?;
        if *pos + len > buf.len() {
            return None;
        }
        let s = String::from_utf8_lossy(&buf[*pos..*pos + len]).into_owned();
        *pos += len;
        Some(s)
    };

    let timeout_ms = u64::from_le_bytes(frame[off..off + 8].try_into().unwrap());
    off += 8;
    let Some(cwd_str) = read_str(&frame, &mut off) else {
        let _ = writeln!(io::stderr(), "flash-sh: truncated FSH1 cwd");
        return 2;
    };
    let Some(command) = read_str(&frame, &mut off) else {
        let _ = writeln!(io::stderr(), "flash-sh: truncated FSH1 command");
        return 2;
    };
    let Some(env_count) = read_u32(&frame, &mut off) else {
        let _ = writeln!(io::stderr(), "flash-sh: truncated FSH1 env count");
        return 2;
    };
    let mut env_pairs = Vec::with_capacity(env_count.min(4096));
    for _ in 0..env_count {
        let Some(k) = read_str(&frame, &mut off) else {
            let _ = writeln!(io::stderr(), "flash-sh: truncated FSH1 env key");
            return 2;
        };
        let Some(v) = read_str(&frame, &mut off) else {
            let _ = writeln!(io::stderr(), "flash-sh: truncated FSH1 env val");
            return 2;
        };
        env_pairs.push((k, v));
    }

    // Arm parked watchdog in ~2 us without spawning a new thread.
    let timeout_label = if timeout_ms > 0 {
        let lbl = format_timeout_secs(timeout_ms);
        cancel.mark_armed();
        let (mu, cv) = &*watch_pair;
        *mu.lock().unwrap_or_else(|e| e.into_inner()) = WatchCmd::Arm {
            timeout_ms,
            label: lbl.clone(),
        };
        cv.notify_one();
        lbl
    } else {
        String::new()
    };

    let cwd = if cwd_str.is_empty() {
        std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."))
    } else {
        PathBuf::from(&cwd_str)
    };
    let opts = if force_posix {
        ShellOpts::posix_default()
    } else {
        ShellOpts::bash_default()
    };
    let mut state = ShellState::new(cwd, env_pairs, opts, path_cache);
    state.arg0 = applet.to_string();
    state.is_tty = false;
    set_stdout_line_buffered(false);

    let disp = BuiltinRegistry;
    let mut ev = ShellEvaluator::with_cache(&disp, ast_cache);
    let mut io_tbl = IoTable {
        stdin: IoReader::Empty,
        stdout: maxcore_pipe::IoWriter::OsStdout,
        stderr: maxcore_pipe::IoWriter::OsStderr,
        extra_out: Default::default(),
        extra_in: Default::default(),
    };
    let code = ev.eval_str(&command, &mut state, &mut io_tbl, &cancel).status;

    {
        let (mu, cv) = &*watch_pair;
        *mu.lock().unwrap_or_else(|e| e.into_inner()) = WatchCmd::Done;
        cv.notify_one();
    }

    if cancel.reason() == CancelReason::Timeout {
        maxcore_os::terminate_root_job();
        if !timeout_marked.swap(true, std::sync::atomic::Ordering::AcqRel) {
            flush_global_stdout();
            let _ = writeln!(
                io::stderr(),
                "flash-sh: timed out after {timeout_label}s, process tree killed"
            );
            let _ = io::stderr().flush();
        }
        return 124;
    }
    flush_global_stdout();
    code
}

#[allow(clippy::too_many_arguments)]
fn run_standalone_shell(
    applet: &str,
    args: &[String],
    posix_mode: bool,
    json_output: bool,
    timeout_ms: u64,
    timeout_display: &str,
    emit_timeout_mark: bool,
    max_output_bytes: u64,
    stdin_r: IoReader,
) -> i32 {
    let path_cache = Arc::new(PathCache::new());
    let ast_cache = Arc::new(AstCache::new(256));
    let opts = if posix_mode {
        ShellOpts::posix_default()
    } else {
        ShellOpts::bash_default()
    };
    let mut state = ShellState::from_os_env(opts, path_cache);
    state.arg0 = applet.to_string();
    state.is_tty = io::stdout().is_terminal();
    set_stdout_line_buffered(state.is_tty);

    let (script, pos_args) = extract_cli_script(args, &state.cwd);
    state.positional = pos_args;

    if json_output {
        let res = exec_one_json(
            String::new(),
            &script,
            &mut state,
            stdin_r,
            (timeout_ms > 0).then_some(timeout_ms),
            (max_output_bytes > 0).then_some(max_output_bytes as usize),
            &ast_cache,
        );
        let _ = io::stdout().write_all(res.to_json_line().as_bytes());
        return res.exit_code;
    }

    let cancel = Arc::new(CancelToken::new());
    let done_pair = Arc::new((std::sync::Mutex::new(false), std::sync::Condvar::new()));
    let timeout_marked = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let timeout_label = if timeout_display.is_empty() {
        format_timeout_secs(timeout_ms)
    } else {
        timeout_display.to_string()
    };
    if timeout_ms > 0 {
        cancel.mark_armed();
        let sc = Arc::clone(&cancel);
        let dp = Arc::clone(&done_pair);
        let tm = Arc::clone(&timeout_marked);
        let label = timeout_label.clone();
        std::thread::spawn(move || {
            let (mu, cv) = &*dp;
            let dur = std::time::Duration::from_millis(timeout_ms);
            let deadline = std::time::Instant::now() + dur;
            let mut g = mu.lock().unwrap_or_else(|e| e.into_inner());
            while !*g {
                let now = std::time::Instant::now();
                if now >= deadline {
                    break;
                }
                let (ng, res) = cv
                    .wait_timeout(g, deadline.saturating_duration_since(now))
                    .unwrap_or_else(|e| e.into_inner());
                g = ng;
                if *g {
                    return;
                }
                if res.timed_out() {
                    break;
                }
            }
            if *g {
                return;
            }
            sc.cancel(CancelReason::Timeout);
            maxcore_os::terminate_root_job();
            if emit_timeout_mark && !tm.swap(true, std::sync::atomic::Ordering::AcqRel) {
                flush_global_stdout();
                let _ = writeln!(
                    io::stderr(),
                    "flash-sh: timed out after {label}s, process tree killed"
                );
                let _ = io::stderr().flush();
            }
            let (ng, _) = cv
                .wait_timeout(g, std::time::Duration::from_millis(250))
                .unwrap_or_else(|e| e.into_inner());
            if *ng {
                return;
            }
            maxcore_os::terminate_root_job();
            flush_global_stdout();
            let _ = io::stderr().flush();
            std::process::exit(124);
        });
    }

    let disp = BuiltinRegistry;
    let mut ev = ShellEvaluator::with_cache(&disp, ast_cache);

    let code = if max_output_bytes > 0 {
        let (mut io_tbl, out_cap, err_cap) = IoTable::bounded_captured(
            stdin_r,
            max_output_bytes as usize,
            (max_output_bytes as usize).min(64 * 1024),
        );
        let out = ev.eval_str(&script, &mut state, &mut io_tbl, &cancel);
        let _ = io::stdout().write_all(&out_cap.lock().unwrap().finish());
        let _ = io::stderr().write_all(&err_cap.lock().unwrap().finish());
        out.status
    } else {
        let mut io_tbl = IoTable {
            stdin: stdin_r,
            stdout: maxcore_pipe::IoWriter::OsStdout,
            stderr: maxcore_pipe::IoWriter::OsStderr,
            extra_out: Default::default(),
            extra_in: Default::default(),
        };
        ev.eval_str(&script, &mut state, &mut io_tbl, &cancel).status
    };

    {
        let (mu, cv) = &*done_pair;
        *mu.lock().unwrap_or_else(|e| e.into_inner()) = true;
        cv.notify_one();
    }
    if cancel.reason() == CancelReason::Timeout {
        maxcore_os::terminate_root_job();
        if emit_timeout_mark && !timeout_marked.swap(true, std::sync::atomic::Ordering::AcqRel) {
            flush_global_stdout();
            let _ = writeln!(
                io::stderr(),
                "flash-sh: timed out after {timeout_label}s, process tree killed"
            );
            let _ = io::stderr().flush();
        }
        124
    } else {
        code
    }
}

fn extract_cli_script(args: &[String], cwd: &std::path::Path) -> (String, Vec<String>) {
    let mut i = 0;
    while i < args.len() {
        let a = &args[i];
        if a == "-c" {
            let script = args.get(i + 1).cloned().unwrap_or_default();
            let pos = if args.len() > i + 3 {
                args[i + 3..].to_vec()
            } else {
                Vec::new()
            };
            return (script, pos);
        }
        if matches!(a.as_str(), "-e" | "-u" | "-x" | "-l" | "--login" | "--noprofile" | "--norc") {
            i += 1;
            continue;
        }
        if a == "-o" {
            i += 2;
            continue;
        }
        if !a.starts_with('-') {
            let p = resolve_path(cwd, a);
            match std::fs::read_to_string(&p) {
                Ok(c) => return (c, args[i + 1..].to_vec()),
                Err(e) => {
                    eprintln!("maxsh: {a}: {e}");
                    std::process::exit(127);
                }
            }
        }
        i += 1;
    }
    (String::new(), Vec::new())
}

fn run_interactive(posix_mode: bool) -> i32 {
    let path_cache = Arc::new(PathCache::new());
    let ast_cache = Arc::new(AstCache::new(512));
    let opts = if posix_mode {
        ShellOpts::posix_default()
    } else {
        ShellOpts::bash_default()
    };
    let mut state = ShellState::from_os_env(opts, path_cache);
    state.is_tty = true;
    let disp = BuiltinRegistry;
    let mut ev = ShellEvaluator::with_cache(&disp, ast_cache);
    let stdin = io::stdin();
    let mut reader = BufReader::new(stdin.lock());
    let mut line = String::new();

    loop {
        let cwd_disp = to_posix_display(&state.cwd);
        let _ = write!(io::stdout(), "maxsh:{cwd_disp}$ ");
        let _ = io::stdout().flush();
        line.clear();
        match reader.read_line(&mut line) {
            Ok(0) => break,
            Ok(_) => {
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    continue;
                }
                let cancel = Arc::new(CancelToken::new());
                let mut io_tbl = IoTable::inherit_os();
                let outcome = ev.eval_str(trimmed, &mut state, &mut io_tbl, &cancel);
                flush_global_stdout();
                if outcome.exited {
                    return outcome.status;
                }
            }
            Err(_) => break,
        }
    }
    state.last_status
}

/// Create zero-byte NTFS/POSIX hardlinks for all supported applets pointing to the single `maxsh` binary.
fn install_links(target_dir: &str) -> i32 {
    let exe = match std::env::current_exe() {
        Ok(p) => p,
        Err(e) => {
            eprintln!("maxsh: cannot locate current exe: {e}");
            return 1;
        }
    };
    let dir = PathBuf::from(target_dir);
    if let Err(e) = std::fs::create_dir_all(&dir) {
        eprintln!("maxsh: cannot create {target_dir}: {e}");
        return 1;
    }
    let ext = if cfg!(windows) { ".exe" } else { "" };
    let mut created = 0usize;
    for &name in APPLET_NAMES {
        let link_path = dir.join(format!("{name}{ext}"));
        if link_path == exe {
            continue;
        }
        let _ = std::fs::remove_file(&link_path);
        if std::fs::hard_link(&exe, &link_path).is_ok() {
            created += 1;
        }
    }
    println!(
        "Installed {created} zero-byte hardlinks in {} -> {}",
        to_posix_display(&dir),
        to_posix_display(&exe)
    );
    0
}
