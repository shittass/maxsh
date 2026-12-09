//! Ultra-thin client shim communicating with the resident daemon over Named Pipe / Unix Socket.
//! Auto-spawns the detached singleton daemon once on first call, caches env by 64-bit wyhash,
//! and falls back gracefully if IPC is unavailable.

use std::io::{self, Read, Write};
#[cfg(unix)]
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use maxcore_os::wyhash;

use crate::proto::{encode_env, read_frame, write_frame, ExecRequest, MsgKind};
use crate::transport::{daemon_endpoint_name, IpcStream};

pub struct DaemonExecOutcome {
    pub exit_code: i32,
}

/// Compute a fast 64-bit hash over the current process's environment block.
pub fn current_env_and_hash() -> (Vec<(String, String)>, u64) {
    let mut pairs: Vec<(String, String)> = std::env::vars().collect();
    pairs.sort_by(|a, b| a.0.cmp(&b.0));
    let mut acc = 0x454e_5631u64;
    for (k, v) in &pairs {
        acc = wyhash(k.as_bytes(), acc);
        acc = wyhash(v.as_bytes(), acc ^ 0xff);
    }
    (pairs, acc)
}

/// Ensure the resident daemon is alive (spawns detached singleton once if missing).
/// On Windows, calls `CreateProcessW` directly with `bInheritHandles = FALSE` so the
/// detached daemon NEVER inherits stdout/stderr pipes from an AI agent runner or WSL2!
pub fn ensure_daemon_running() -> io::Result<()> {
    let ep = daemon_endpoint_name();
    if IpcStream::connect(&ep).is_ok() {
        return Ok(());
    }
    let exe = std::env::current_exe()?;

    #[cfg(windows)]
    {
        spawn_detached_windows_no_inherit(&exe)?;
    }
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        let mut cmd = Command::new(&exe);
        cmd.arg("--daemon")
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null());
        unsafe {
            cmd.pre_exec(|| {
                libc::setsid();
                Ok(())
            });
        }
        let _ = cmd.spawn()?;
    }

    let deadline = Instant::now() + Duration::from_millis(1200);
    while Instant::now() < deadline {
        if IpcStream::connect(&ep).is_ok() {
            return Ok(());
        }
        std::thread::sleep(Duration::from_millis(3));
    }
    Err(io::Error::new(
        io::ErrorKind::TimedOut,
        "timed out waiting for maxsh daemon startup",
    ))
}

#[cfg(windows)]
fn spawn_detached_windows_no_inherit(exe: &std::path::Path) -> io::Result<()> {
    use windows_sys::Win32::Foundation::CloseHandle;
    use windows_sys::Win32::System::Threading::{
        CreateProcessW, CREATE_BREAKAWAY_FROM_JOB, CREATE_NO_WINDOW,
        PROCESS_INFORMATION, STARTUPINFOW,
    };

    let exe_str = exe.to_string_lossy();
    let cmdline = format!("\"{exe_str}\" --daemon");
    let mut w_app = Vec::new();
    let mut w_cmd = Vec::new();
    maxcore_os::path::utf8_to_wide_into(&exe_str, &mut w_app, false);
    maxcore_os::path::utf8_to_wide_into(&cmdline, &mut w_cmd, false);

    let mut si: STARTUPINFOW = unsafe { std::mem::zeroed() };
    si.cb = std::mem::size_of::<STARTUPINFOW>() as u32;
    let mut pi: PROCESS_INFORMATION = unsafe { std::mem::zeroed() };

    // CREATE_NO_WINDOW (without DETACHED_PROCESS) creates ONE invisible headless console
    // once for the daemon so child console apps reuse it without spawning 100 conhost.exe!
    let flags = CREATE_NO_WINDOW | CREATE_BREAKAWAY_FROM_JOB;
    let ok = unsafe {
        CreateProcessW(
            w_app.as_ptr(),
            w_cmd.as_mut_ptr(),
            std::ptr::null(),
            std::ptr::null(),
            0, // bInheritHandles = FALSE! Never hold caller's stdout/stderr pipes!
            flags,
            std::ptr::null(),
            std::ptr::null(),
            &si,
            &mut pi,
        )
    };
    if ok == 0 {
        // Retry without CREATE_BREAKAWAY_FROM_JOB (some restricted Job Objects disallow breakaway)
        let ok2 = unsafe {
            CreateProcessW(
                w_app.as_ptr(),
                w_cmd.as_mut_ptr(),
                std::ptr::null(),
                std::ptr::null(),
                0,
                CREATE_NO_WINDOW,
                std::ptr::null(),
                std::ptr::null(),
                &si,
                &mut pi,
            )
        };
        if ok2 == 0 {
            return Err(io::Error::last_os_error());
        }
    }
    unsafe {
        if !pi.hThread.is_null() {
            CloseHandle(pi.hThread);
        }
        if !pi.hProcess.is_null() {
            CloseHandle(pi.hProcess);
        }
    }
    Ok(())
}

/// Execute a command through the warm resident daemon, streaming stdout/stderr directly to OS handles.
#[allow(clippy::too_many_arguments)]
pub fn try_exec_via_daemon(
    applet: &str,
    args: &[String],
    posix_mode: bool,
    json_output: bool,
    timeout_ms: u64,
    max_output_bytes: u64,
    session_id: &str,
    auto_start: bool,
    stdin_bytes: Option<&[u8]>,
) -> io::Result<DaemonExecOutcome> {
    let ep = daemon_endpoint_name();
    let mut stream = match IpcStream::connect(&ep) {
        Ok(s) => s,
        Err(_) if auto_start => {
            ensure_daemon_running()?;
            IpcStream::connect(&ep)?
        }
        Err(e) => return Err(e),
    };

    let cwd = std::env::current_dir()
        .map(|p| p.to_string_lossy().into_owned())
        .unwrap_or_else(|_| ".".to_string());
    let (env_pairs, env_hash) = current_env_and_hash();

    let req = ExecRequest {
        applet: applet.to_string(),
        cwd,
        env_hash,
        posix_mode,
        json_output,
        has_stdin: stdin_bytes.is_some(),
        timeout_ms,
        max_output_bytes,
        session_id: session_id.to_string(),
        args: args.to_vec(),
    };
    write_frame(&mut stream, MsgKind::ExecReq, &req.encode())?;
    stream.flush()?;

    // Handle optional EnvNeedFull negotiation + stdin transmission + streaming response
    let mut sent_stdin = stdin_bytes.is_none();
    let stdout = io::stdout();
    let stderr = io::stderr();
    let mut out_lock = stdout.lock();
    let mut err_lock = stderr.lock();

    // If daemon already had env cached and we have stdin, we must wait or check if EnvNeedFull arrives first;
    // Actually server ALWAYS checks env_cache BEFORE reading stdin! So if we have stdin, wait to see if
    // server sends EnvNeedFull or immediately send stdin? Wait: if server hits cache, server immediately blocks
    // waiting for StdinChunk! To avoid deadlock when `has_stdin == true`, send EnvFull eagerly only if needed?
    // Even simpler & deadlock-free: when `has_stdin == true`, send StdinChunk/StdinEof ONLY AFTER an explicit
    // handshake OR better: keep a clean protocol order! Let's check server order:
    // Server: 1) reads ExecReq; 2) if cache miss -> sends EnvNeedFull, reads EnvFull; 3) if has_stdin -> reads StdinChunk..StdinEof.
    // Wait: if cache HIT and has_stdin == true, server immediately calls `read_frame` for StdinChunk while client
    // would be calling `read_frame` waiting for EnvNeedFull -> DEADLOCK!
    // FIX: When `has_stdin == true`, client sends `StdinChunk..StdinEof` only if server sends `EnvNeedFull` OR we
    // always include small stdin inline / send EnvFull after checking! Better yet: let's send Stdin AFTER server
    // replies or embed stdin in a separate field, OR if `has_stdin`, ALWAYS send `StdinChunk..StdinEof` right
    // after `ExecReq` and have the server read stdin BEFORE checking env_cache? Wait: even cleaner!
    // Look: if client writes `ExecReq` then if `has_stdin` writes `StdinChunk..StdinEof` IMMEDIATELY (before
    // reading any response), and server reads `StdinChunk..StdinEof` BEFORE `EnvNeedFull`, there is ZERO
    // possibility of deadlock AND still 0-RTT on cache hit!!
    // Let's do that cleanly right here and match `server.rs`!
    if let Some(sb) = stdin_bytes {
        for chunk in sb.chunks(256 * 1024) {
            write_frame(&mut stream, MsgKind::StdinChunk, chunk)?;
        }
        write_frame(&mut stream, MsgKind::StdinEof, &[])?;
        stream.flush()?;
        sent_stdin = true;
    }
    let _ = sent_stdin;

    loop {
        let (kind, payload) = read_frame(&mut stream)?;
        match kind {
            MsgKind::EnvNeedFull => {
                let encoded = encode_env(&env_pairs);
                write_frame(&mut stream, MsgKind::EnvFull, &encoded)?;
                stream.flush()?;
            }
            MsgKind::StdoutChunk => {
                let _ = out_lock.write_all(&payload);
            }
            MsgKind::StderrChunk => {
                let _ = err_lock.write_all(&payload);
            }
            MsgKind::ExitResp => {
                let _ = out_lock.flush();
                let _ = err_lock.flush();
                let code = if payload.len() >= 4 {
                    i32::from_le_bytes(payload[..4].try_into().unwrap())
                } else {
                    1
                };
                return Ok(DaemonExecOutcome { exit_code: code });
            }
            _ => {}
        }
    }
}

/// Query running daemon status (uptime, commands served, cache hits, working set KiB).
pub fn daemon_status() -> io::Result<String> {
    let mut stream = IpcStream::connect(&daemon_endpoint_name())?;
    write_frame(&mut stream, MsgKind::StatusReq, &[])?;
    stream.flush()?;
    let (_, payload) = read_frame(&mut stream)?;
    Ok(String::from_utf8_lossy(&payload).into_owned())
}

/// Ask running daemon to shut down gracefully.
pub fn daemon_stop() -> io::Result<String> {
    let mut stream = IpcStream::connect(&daemon_endpoint_name())?;
    write_frame(&mut stream, MsgKind::ShutdownReq, &[])?;
    stream.flush()?;
    let (_, payload) = read_frame(&mut stream)?;
    Ok(String::from_utf8_lossy(&payload).into_owned())
}

/// Read piped stdin ONLY if data is actually present (regular file `< file`, or a pipe
/// with bytes queued). Never hangs when a terminal, IDE, WSL2 interop, or AI agent
/// harness attaches an open idle pipe to `STD_INPUT_HANDLE`!
pub fn read_piped_stdin_if_present() -> Option<Vec<u8>> {
    #[cfg(windows)]
    unsafe {
        use windows_sys::Win32::Storage::FileSystem::{
            GetFileType, FILE_TYPE_DISK, FILE_TYPE_PIPE,
        };
        use windows_sys::Win32::System::Console::{GetStdHandle, STD_INPUT_HANDLE};
        use windows_sys::Win32::System::Pipes::PeekNamedPipe;

        let h = GetStdHandle(STD_INPUT_HANDLE);
        if h.is_null() {
            return None;
        }
        let kind = GetFileType(h);
        if kind == FILE_TYPE_DISK {
            let mut buf = Vec::new();
            let _ = io::stdin().read_to_end(&mut buf);
            return Some(buf);
        }
        if kind == FILE_TYPE_PIPE {
            let mut avail = 0u32;
            let ok = PeekNamedPipe(
                h,
                std::ptr::null_mut(),
                0,
                std::ptr::null_mut(),
                &mut avail,
                std::ptr::null_mut(),
            );
            if ok != 0 && avail > 0 {
                let mut buf = Vec::with_capacity(avail as usize);
                let _ = io::stdin().read_to_end(&mut buf);
                return Some(buf);
            }
        }
        None
    }
    #[cfg(unix)]
    unsafe {
        use std::os::fd::AsRawFd;
        let fd = io::stdin().as_raw_fd();
        let mut st: libc::stat = std::mem::zeroed();
        if libc::fstat(fd, &mut st) != 0 {
            return None;
        }
        let kind = st.st_mode & libc::S_IFMT;
        if kind == libc::S_IFREG {
            let mut buf = Vec::new();
            let _ = io::stdin().read_to_end(&mut buf);
            return Some(buf);
        }
        if kind == libc::S_IFIFO {
            let mut pfd = libc::pollfd {
                fd,
                events: libc::POLLIN,
                revents: 0,
            };
            let rc = libc::poll(&mut pfd, 1, 0);
            if rc > 0 && (pfd.revents & libc::POLLIN) != 0 {
                let mut buf = Vec::new();
                let _ = io::stdin().read_to_end(&mut buf);
                return Some(buf);
            }
        }
        None
    }
}

pub fn stdin_is_pipe_or_file() -> bool {
    #[cfg(unix)]
    unsafe {
        use std::os::fd::AsRawFd;
        let mut st: libc::stat = std::mem::zeroed();
        if libc::fstat(io::stdin().as_raw_fd(), &mut st) != 0 {
            return false;
        }
        let kind = st.st_mode & libc::S_IFMT;
        kind == libc::S_IFIFO || kind == libc::S_IFREG
    }
    #[cfg(windows)]
    unsafe {
        use windows_sys::Win32::Storage::FileSystem::{
            GetFileType, FILE_TYPE_DISK, FILE_TYPE_PIPE,
        };
        use windows_sys::Win32::System::Console::{GetStdHandle, STD_INPUT_HANDLE};
        let kind = GetFileType(GetStdHandle(STD_INPUT_HANDLE));
        kind == FILE_TYPE_PIPE || kind == FILE_TYPE_DISK
    }
}
