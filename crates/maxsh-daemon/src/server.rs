//! Resident daemon server: keeps `AstCache`, `PathCache`, `EnvCache`, `SessionStore`,
//! and `maxgrep::walk` `ElasticPool` hot in RAM for microsecond command execution,
//! with automatic idle working-set trimming.

use std::collections::HashMap;
use std::io::Write;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::{Duration, Instant};

use maxcore_os::{resolve_path, trim_working_set, working_set_bytes, PathCache};
use maxcore_pipe::{CancelReason, CancelToken, IoReader, IoTable};
use maxsh_builtins::BuiltinRegistry;
use maxsh_lang::{AstCache, CommandDispatcher, ShellEvaluator, ShellOpts, ShellState};

use crate::agent_rpc::exec_one_json;
use crate::proto::{decode_env, read_frame, write_frame, ExecRequest, MsgKind};
use crate::transport::{daemon_endpoint_name, IpcListener, IpcStream};

struct DaemonState {
    ast_cache: Arc<AstCache>,
    path_cache: Arc<PathCache>,
    env_cache: RwLock<HashMap<u64, Arc<Vec<(String, String)>>>>,
    sessions: Mutex<HashMap<String, ShellState>>,
    started: Instant,
    commands_run: AtomicU64,
    env_cache_hits: AtomicU64,
    last_activity_ms: AtomicU64,
    shutdown: AtomicBool,
}

impl DaemonState {
    fn new() -> Self {
        Self {
            ast_cache: Arc::new(AstCache::new(1024)),
            path_cache: Arc::new(PathCache::new()),
            env_cache: RwLock::new(HashMap::new()),
            sessions: Mutex::new(HashMap::new()),
            started: Instant::now(),
            commands_run: AtomicU64::new(0),
            env_cache_hits: AtomicU64::new(0),
            last_activity_ms: AtomicU64::new(0),
            shutdown: AtomicBool::new(false),
        }
    }

    fn touch(&self) {
        self.last_activity_ms.store(
            self.started.elapsed().as_millis() as u64,
            Ordering::Relaxed,
        );
    }
}

/// Run the resident daemon forever until a `ShutdownReq` arrives.
pub fn run_daemon_forever() -> i32 {
    let endpoint = daemon_endpoint_name();
    let listener = match IpcListener::bind(&endpoint) {
        Ok(l) => l,
        Err(e) => {
            eprintln!("maxsh daemon: failed to bind {endpoint}: {e}");
            return 1;
        }
    };

    let state = Arc::new(DaemonState::new());

    // Idle memory trimmer: trims resident working set after 30s of inactivity (< 6 MiB RSS!)
    {
        let st = Arc::clone(&state);
        std::thread::spawn(move || {
            let mut trimmed = false;
            loop {
                std::thread::sleep(Duration::from_secs(5));
                if st.shutdown.load(Ordering::Relaxed) {
                    break;
                }
                let now_ms = st.started.elapsed().as_millis() as u64;
                let last_ms = st.last_activity_ms.load(Ordering::Relaxed);
                if now_ms.saturating_sub(last_ms) >= 30_000 {
                    if !trimmed {
                        trim_working_set();
                        trimmed = true;
                    }
                } else {
                    trimmed = false;
                }
            }
        });
    }

    while !state.shutdown.load(Ordering::Relaxed) {
        let stream = match listener.accept() {
            Ok(s) => s,
            Err(_) => {
                if state.shutdown.load(Ordering::Relaxed) {
                    break;
                }
                std::thread::sleep(Duration::from_millis(5));
                continue;
            }
        };
        let st = Arc::clone(&state);
        std::thread::spawn(move || {
            handle_client(stream, &st);
        });
    }
    0
}

fn handle_client(mut stream: IpcStream, st: &Arc<DaemonState>) {
    st.touch();
    let Ok((kind, payload)) = read_frame(&mut stream) else {
        return;
    };
    match kind {
        MsgKind::StatusReq => {
            let status = format!(
                "maxsh daemon online\nendpoint: {}\npid: {}\nuptime_secs: {}\ncommands_run: {}\nenv_cache_hits: {}\nast_cache_entries: {}\nworking_set_kib: {}\n",
                daemon_endpoint_name(),
                std::process::id(),
                st.started.elapsed().as_secs(),
                st.commands_run.load(Ordering::Relaxed),
                st.env_cache_hits.load(Ordering::Relaxed),
                st.ast_cache.len(),
                working_set_bytes() / 1024,
            );
            let _ = write_frame(&mut stream, MsgKind::StatusResp, status.as_bytes());
            let _ = stream.flush();
        }
        MsgKind::ShutdownReq => {
            st.shutdown.store(true, Ordering::SeqCst);
            let _ = write_frame(&mut stream, MsgKind::StatusResp, b"shutting down\n");
            let _ = stream.flush();
            // Exit promptly so listener unblock doesn't hang
            std::thread::spawn(|| {
                std::thread::sleep(Duration::from_millis(20));
                std::process::exit(0);
            });
        }
        MsgKind::ExecReq => {
            let Ok(req) = ExecRequest::decode(&payload) else {
                let _ = write_frame(&mut stream, MsgKind::ExitResp, &2i32.to_le_bytes());
                return;
            };
            handle_exec(stream, req, st);
        }
        _ => {}
    }
}

fn handle_exec(mut stream: IpcStream, req: ExecRequest, st: &Arc<DaemonState>) {
    st.commands_run.fetch_add(1, Ordering::Relaxed);

    // 1. Read optional piped stdin from shim FIRST (deadlock-free with EnvNeedFull handshake!)
    let mut stdin_bytes = Vec::new();
    if req.has_stdin {
        loop {
            match read_frame(&mut stream) {
                Ok((MsgKind::StdinChunk, data)) => stdin_bytes.extend_from_slice(&data),
                Ok((MsgKind::StdinEof, _)) | Err(_) => break,
                _ => break,
            }
        }
    }
    let stdin_reader = if stdin_bytes.is_empty() {
        IoReader::Empty
    } else {
        IoReader::from_bytes(stdin_bytes)
    };

    // 2. Resolve environment block via 8-byte hash cache (0-RTT on cache hit!)
    let env_pairs = {
        let hit = st
            .env_cache
            .read()
            .ok()
            .and_then(|g| g.get(&req.env_hash).cloned());
        if let Some(cached) = hit {
            st.env_cache_hits.fetch_add(1, Ordering::Relaxed);
            cached
        } else {
            if write_frame(&mut stream, MsgKind::EnvNeedFull, &[]).is_err() {
                return;
            }
            let _ = stream.flush();
            let Ok((MsgKind::EnvFull, env_buf)) = read_frame(&mut stream) else {
                return;
            };
            let Ok(pairs) = decode_env(&env_buf) else {
                return;
            };
            let arc = Arc::new(pairs);
            if let Ok(mut g) = st.env_cache.write() {
                if g.len() >= 32 {
                    g.clear();
                }
                g.insert(req.env_hash, Arc::clone(&arc));
            }
            arc
        }
    };

    // 3. Build or fetch ShellState (persistent session if session_id is non-empty!)
    let cwd = PathBuf::from(&req.cwd);
    let opts = if req.posix_mode {
        ShellOpts::posix_default()
    } else {
        ShellOpts::bash_default()
    };

    let mut shell_state = if !req.session_id.is_empty() {
        let mut map = st.sessions.lock().unwrap_or_else(|e| e.into_inner());
        let s = map.entry(req.session_id.clone()).or_insert_with(|| {
            ShellState::new(
                cwd.clone(),
                env_pairs.iter().cloned(),
                opts,
                Arc::clone(&st.path_cache),
            )
        });
        s.clone()
    } else {
        ShellState::new(
            cwd,
            env_pairs.iter().cloned(),
            opts,
            Arc::clone(&st.path_cache),
        )
    };
    shell_state.arg0 = req.applet.clone();

    // 4. Execute either direct applet (`grep`, `wc`, `find`, ...) or shell script (`sh -c ...`)
    let is_shell_applet = matches!(req.applet.as_str(), "sh" | "bash" | "maxsh" | "dash" | "ash");
    let timeout_opt = (req.timeout_ms > 0).then_some(req.timeout_ms);
    let max_out_opt = (req.max_output_bytes > 0).then_some(req.max_output_bytes as usize);

    if req.json_output {
        let cmd_str = extract_shell_cmd(&req.applet, &req.args, is_shell_applet, &shell_state.cwd);
        let res = exec_one_json(
            String::new(),
            &cmd_str,
            &mut shell_state,
            stdin_reader,
            timeout_opt,
            max_out_opt,
            &st.ast_cache,
        );
        save_session(&req.session_id, shell_state, st);
        let json = res.to_json_line();
        let _ = write_frame(&mut stream, MsgKind::StdoutChunk, json.as_bytes());
        let _ = write_frame(&mut stream, MsgKind::ExitResp, &res.exit_code.to_le_bytes());
        let _ = stream.flush();
        return;
    }

    let cancel = Arc::new(CancelToken::new());
    let done = Arc::new(AtomicBool::new(false));
    let watchdog = timeout_opt.map(|ms| {
        cancel.mark_armed();
        let sc = Arc::clone(&cancel);
        let dc = Arc::clone(&done);
        std::thread::spawn(move || {
            let dur = Duration::from_millis(ms);
            let t0 = Instant::now();
            while !dc.load(Ordering::Acquire) {
                if t0.elapsed() >= dur {
                    sc.cancel(CancelReason::Timeout);
                    return;
                }
                std::thread::sleep(Duration::from_millis(2));
            }
        })
    });

    let disp = BuiltinRegistry;
    let (mut io, out_cap, err_cap) = if let Some(limit) = max_out_opt {
        let (io, oc, ec) = IoTable::bounded_captured(stdin_reader, limit, limit.min(64 * 1024));
        (io, Some(oc), Some(ec))
    } else {
        (
            IoTable {
                stdin: stdin_reader,
                stdout: maxcore_pipe::IoWriter::Buffer(Arc::new(Mutex::new(Vec::new()))),
                stderr: maxcore_pipe::IoWriter::Buffer(Arc::new(Mutex::new(Vec::new()))),
                extra_out: Default::default(),
                extra_in: Default::default(),
            },
            None,
            None,
        )
    };

    let mut exit_code = if !is_shell_applet && disp.is_builtin(&req.applet) {
        disp.run_builtin(
            &req.applet,
            &req.args,
            &mut shell_state,
            &mut io,
            &cancel,
            &st.ast_cache,
        )
        .status()
    } else {
        let (script, pos_args) = extract_script_and_pos(&req.args, &shell_state.cwd);
        if !pos_args.is_empty() {
            shell_state.positional = pos_args;
        }
        let mut ev = ShellEvaluator::with_cache(&disp, Arc::clone(&st.ast_cache));
        ev.eval_str(&script, &mut shell_state, &mut io, &cancel).status
    };

    done.store(true, Ordering::Release);
    if let Some(h) = watchdog {
        let _ = h.join();
    }
    if cancel.reason() == CancelReason::Timeout {
        exit_code = 124;
    }

    save_session(&req.session_id, shell_state, st);

    // Emit stdout & stderr frames back to thin shim
    let (out_bytes, err_bytes) = if let (Some(oc), Some(ec)) = (out_cap, err_cap) {
        (
            oc.lock().unwrap_or_else(|e| e.into_inner()).finish(),
            ec.lock().unwrap_or_else(|e| e.into_inner()).finish(),
        )
    } else {
        let ob = match &io.stdout {
            maxcore_pipe::IoWriter::Buffer(b) => b.lock().unwrap_or_else(|e| e.into_inner()).clone(),
            _ => Vec::new(),
        };
        let eb = match &io.stderr {
            maxcore_pipe::IoWriter::Buffer(b) => b.lock().unwrap_or_else(|e| e.into_inner()).clone(),
            _ => Vec::new(),
        };
        (ob, eb)
    };

    for chunk in out_bytes.chunks(256 * 1024) {
        if write_frame(&mut stream, MsgKind::StdoutChunk, chunk).is_err() {
            return;
        }
    }
    for chunk in err_bytes.chunks(256 * 1024) {
        if write_frame(&mut stream, MsgKind::StderrChunk, chunk).is_err() {
            return;
        }
    }
    let _ = write_frame(&mut stream, MsgKind::ExitResp, &exit_code.to_le_bytes());
    let _ = stream.flush();
    st.touch();
}

fn save_session(session_id: &str, state: ShellState, st: &DaemonState) {
    if !session_id.is_empty() {
        let mut map = st.sessions.lock().unwrap_or_else(|e| e.into_inner());
        map.insert(session_id.to_string(), state);
    }
}

fn extract_shell_cmd(applet: &str, args: &[String], is_shell: bool, cwd: &std::path::Path) -> String {
    if !is_shell {
        let mut full = vec![applet.to_string()];
        full.extend(args.iter().cloned());
        return full
            .iter()
            .map(|a| format!("'{}'", a.replace('\'', "'\\''")))
            .collect::<Vec<_>>()
            .join(" ");
    }
    extract_script_and_pos(args, cwd).0
}

fn extract_script_and_pos(args: &[String], cwd: &std::path::Path) -> (String, Vec<String>) {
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
        if a == "-e" || a == "-u" || a == "-x" || a == "-l" || a == "--login" || a == "--noprofile" || a == "--norc" {
            i += 1;
            continue;
        }
        if a == "-o" {
            i += 2;
            continue;
        }
        if !a.starts_with('-') {
            let p = resolve_path(cwd, a);
            if let Ok(content) = std::fs::read_to_string(&p) {
                return (content, args[i + 1..].to_vec());
            }
            return (format!("echo 'maxsh: {a}: No such file or directory' >&2; exit 127"), Vec::new());
        }
        i += 1;
    }
    (String::new(), Vec::new())
}
