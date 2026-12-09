//! Direct Win32 `CreateProcessW` + `STARTUPINFOEXW` (`PROC_THREAD_ATTRIBUTE_HANDLE_LIST`)
//! + thread-local reusable overlapped named pipes (`WaitForMultipleObjects`).
//!
//! Eliminates on Windows:
//! - 2x `CreateThread` + stack alloc + DLL thread-attach per external command in `--agent-rpc` / `--daemon`
//! - `CreateJobObjectW` / `SetInformationJobObject` / `AssignProcessToJobObject` / `CloseHandle` when no timeout is armed
//! - Per-spawn `BTreeMap` env sorting and UTF-16 `lpEnvironment` rebuild (uses `CachedEnvBlock`)
//! - Per-spawn `CreateFileW("NUL")` (reuses cached inheritable `NUL` handle)
//! - Per-spawn `CreateNamedPipeW` (reuses thread-local server pipe via `DisconnectNamedPipe`)
//! - Extra pipes/threads for direct file redirections (`IoWriter::File` / `IoReader::File`) and `2>&1`.

use std::cell::RefCell;
use std::io::{self, Write};
use std::os::windows::ffi::OsStrExt;
use std::path::Path;
use std::ptr::{null, null_mut};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;

use windows_sys::Win32::Foundation::{
    CloseHandle, DuplicateHandle, GetHandleInformation, GetLastError, DUPLICATE_SAME_ACCESS,
    ERROR_BROKEN_PIPE, ERROR_IO_PENDING, ERROR_PIPE_CONNECTED, GENERIC_READ, GENERIC_WRITE, HANDLE,
    HANDLE_FLAG_INHERIT, INVALID_HANDLE_VALUE, WAIT_OBJECT_0, WAIT_TIMEOUT,
};
use windows_sys::Win32::Security::SECURITY_ATTRIBUTES;
use windows_sys::Win32::Storage::FileSystem::{
    CreateFileW, ReadFile, WriteFile, FILE_ATTRIBUTE_NORMAL, FILE_FLAG_FIRST_PIPE_INSTANCE,
    FILE_FLAG_OVERLAPPED, FILE_SHARE_READ, FILE_SHARE_WRITE, OPEN_EXISTING, PIPE_ACCESS_INBOUND,
};
use windows_sys::Win32::System::Console::{
    GetStdHandle, STD_ERROR_HANDLE, STD_INPUT_HANDLE, STD_OUTPUT_HANDLE,
};
use windows_sys::Win32::System::IO::{CancelIoEx, GetOverlappedResult, OVERLAPPED};
use windows_sys::Win32::System::JobObjects::{
    AssignProcessToJobObject, CreateJobObjectW, JobObjectExtendedLimitInformation,
    SetInformationJobObject, TerminateJobObject, JOBOBJECT_EXTENDED_LIMIT_INFORMATION,
    JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
};
use windows_sys::Win32::System::Pipes::{
    ConnectNamedPipe, CreateNamedPipeW, CreatePipe, DisconnectNamedPipe, PIPE_READMODE_BYTE,
    PIPE_TYPE_BYTE, PIPE_WAIT,
};
use windows_sys::Win32::System::Threading::{
    CreateEventW, CreateProcessW, DeleteProcThreadAttributeList, GetCurrentProcess,
    GetExitCodeProcess, InitializeProcThreadAttributeList, ResetEvent, TerminateProcess,
    UpdateProcThreadAttribute, WaitForMultipleObjects, WaitForSingleObject,
    CREATE_UNICODE_ENVIRONMENT, EXTENDED_STARTUPINFO_PRESENT, INFINITE,
    LPPROC_THREAD_ATTRIBUTE_LIST, PROCESS_INFORMATION, PROC_THREAD_ATTRIBUTE_HANDLE_LIST,
    STARTF_USESTDHANDLES, STARTUPINFOEXW,
};

use crate::proc::{initial_os_cwd, CachedEnvBlock};

/// Target disposition for one child standard stream on Windows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WinStdio {
    Inherit,
    StdOut,
    StdErr,
    Null,
    /// Direct OS `HANDLE` (e.g. `IoWriter::File` / `IoReader::File`) — duplicated inheritable for spawn.
    Handle(usize),
    /// Capture via thread-local reusable overlapped pipe (stdout/stderr) or prefilled anon pipe (stdin).
    Pipe,
    /// Redirect stderr to the exact same handle as stdout (`2>&1`).
    DupStdout,
}

/// Process-wide cached inheritable `NUL` device handle (0 `CreateFileW("NUL")` per spawn!).
#[inline]
fn cached_nul_handle() -> io::Result<HANDLE> {
    static NUL_H: OnceLock<usize> = OnceLock::new();
    let raw = *NUL_H.get_or_init(|| unsafe {
        let name: [u16; 4] = [b'N' as u16, b'U' as u16, b'L' as u16, 0];
        let sa = SECURITY_ATTRIBUTES {
            nLength: std::mem::size_of::<SECURITY_ATTRIBUTES>() as u32,
            lpSecurityDescriptor: null_mut(),
            bInheritHandle: 1,
        };
        let h = CreateFileW(
            name.as_ptr(),
            GENERIC_READ | GENERIC_WRITE,
            FILE_SHARE_READ | FILE_SHARE_WRITE,
            &sa,
            OPEN_EXISTING,
            FILE_ATTRIBUTE_NORMAL,
            null_mut(),
        );
        if h == INVALID_HANDLE_VALUE || h.is_null() {
            0
        } else {
            h as usize
        }
    });
    if raw == 0 {
        Err(io::Error::new(io::ErrorKind::Other, "failed to open NUL"))
    } else {
        Ok(raw as HANDLE)
    }
}

/// Thread-local reusable overlapped inbound named pipe + manual-reset event.
struct OverlappedPipeSlot {
    server: HANDLE,
    event: HANDLE,
    name: Vec<u16>,
}

impl OverlappedPipeSlot {
    fn new() -> io::Result<Self> {
        static SEQ: AtomicU64 = AtomicU64::new(1);
        let id = SEQ.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let name_str = format!(r"\\.\pipe\maxsh-io-{pid}-{id}");
        let mut name: Vec<u16> = name_str.encode_utf16().collect();
        name.push(0);

        let server = unsafe {
            CreateNamedPipeW(
                name.as_ptr(),
                PIPE_ACCESS_INBOUND | FILE_FLAG_OVERLAPPED | FILE_FLAG_FIRST_PIPE_INSTANCE,
                PIPE_TYPE_BYTE | PIPE_READMODE_BYTE | PIPE_WAIT,
                1,
                0,
                65536,
                0,
                null(),
            )
        };
        if server == INVALID_HANDLE_VALUE || server.is_null() {
            return Err(io::Error::last_os_error());
        }
        let event = unsafe { CreateEventW(null(), 1, 0, null()) };
        if event.is_null() {
            let e = io::Error::last_os_error();
            unsafe { CloseHandle(server) };
            return Err(e);
        }
        Ok(Self {
            server,
            event,
            name,
        })
    }

    /// Connect a fresh inheritable synchronous client write handle to this persistent server pipe.
    fn connect_client(&self) -> io::Result<HANDLE> {
        unsafe {
            ResetEvent(self.event);
            let mut ov: OVERLAPPED = std::mem::zeroed();
            ov.hEvent = self.event;

            let ok = ConnectNamedPipe(self.server, &mut ov);
            let mut pending = false;
            if ok == 0 {
                let err = GetLastError();
                if err == ERROR_IO_PENDING {
                    pending = true;
                } else if err != ERROR_PIPE_CONNECTED {
                    return Err(io::Error::from_raw_os_error(err as i32));
                }
            }

            let sa = SECURITY_ATTRIBUTES {
                nLength: std::mem::size_of::<SECURITY_ATTRIBUTES>() as u32,
                lpSecurityDescriptor: null_mut(),
                bInheritHandle: 1,
            };
            let client = CreateFileW(
                self.name.as_ptr(),
                GENERIC_WRITE,
                0,
                &sa,
                OPEN_EXISTING,
                FILE_ATTRIBUTE_NORMAL,
                null_mut(),
            );
            if client == INVALID_HANDLE_VALUE || client.is_null() {
                let e = io::Error::last_os_error();
                if pending {
                    CancelIoEx(self.server, &ov);
                    let mut dummy = 0u32;
                    GetOverlappedResult(self.server, &ov, &mut dummy, 1);
                }
                return Err(e);
            }

            if pending {
                let mut dummy = 0u32;
                if GetOverlappedResult(self.server, &ov, &mut dummy, 1) == 0 {
                    let e = io::Error::last_os_error();
                    CloseHandle(client);
                    DisconnectNamedPipe(self.server);
                    return Err(e);
                }
            }
            Ok(client)
        }
    }

    #[inline]
    fn disconnect(&self) {
        unsafe {
            CancelIoEx(self.server, null());
            DisconnectNamedPipe(self.server);
        }
    }
}

impl Drop for OverlappedPipeSlot {
    fn drop(&mut self) {
        unsafe {
            if !self.server.is_null() && self.server != INVALID_HANDLE_VALUE {
                CancelIoEx(self.server, null());
                DisconnectNamedPipe(self.server);
                CloseHandle(self.server);
            }
            if !self.event.is_null() {
                CloseHandle(self.event);
            }
        }
    }
}

struct ThreadPipePair {
    out: Option<OverlappedPipeSlot>,
    err: Option<OverlappedPipeSlot>,
}

thread_local! {
    static WIN_PIPES: RefCell<ThreadPipePair> = const { RefCell::new(ThreadPipePair { out: None, err: None }) };
}

struct HandleCloser(Vec<HANDLE>);
impl HandleCloser {
    fn new() -> Self {
        Self(Vec::with_capacity(4))
    }
    fn push(&mut self, h: HANDLE) {
        self.0.push(h);
    }
    fn close_all(&mut self) {
        for h in self.0.drain(..) {
            if !h.is_null() && h != INVALID_HANDLE_VALUE {
                unsafe { CloseHandle(h) };
            }
        }
    }
}
impl Drop for HandleCloser {
    fn drop(&mut self) {
        self.close_all();
    }
}

/// RAII guard ensuring `DisconnectNamedPipe` runs on every exit path if a slot was connected.
struct PipeDisconnectGuard {
    out_server: HANDLE,
    err_server: HANDLE,
}
impl Drop for PipeDisconnectGuard {
    fn drop(&mut self) {
        unsafe {
            if !self.out_server.is_null() {
                CancelIoEx(self.out_server, null());
                DisconnectNamedPipe(self.out_server);
            }
            if !self.err_server.is_null() {
                CancelIoEx(self.err_server, null());
                DisconnectNamedPipe(self.err_server);
            }
        }
    }
}

/// RAII wrapper for spawned Windows process + optional Job Object (created ONLY when `armed`).
struct WinProcGuard {
    h_process: HANDLE,
    job: HANDLE,
}

impl WinProcGuard {
    fn new(h_process: HANDLE, armed: bool) -> Self {
        crate::proc::assign_root_job(h_process);
        let mut job = null_mut();
        if armed {
            unsafe {
                let j = CreateJobObjectW(null(), null());
                if !j.is_null() {
                    let mut info: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = std::mem::zeroed();
                    info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
                    SetInformationJobObject(
                        j,
                        JobObjectExtendedLimitInformation,
                        &info as *const _ as *const _,
                        std::mem::size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
                    );
                    if AssignProcessToJobObject(j, h_process) != 0 {
                        job = j;
                    } else {
                        CloseHandle(j);
                    }
                }
            }
        }
        Self { h_process, job }
    }

    fn kill_tree(&mut self) {
        unsafe {
            if !self.job.is_null() {
                TerminateJobObject(self.job, 137);
            }
            TerminateProcess(self.h_process, 137);
        }
    }

    fn wait_exit(&self) -> i32 {
        unsafe {
            WaitForSingleObject(self.h_process, INFINITE);
            let mut code = 1u32;
            if GetExitCodeProcess(self.h_process, &mut code) != 0 {
                code as i32
            } else {
                1
            }
        }
    }

    fn try_wait_exit(&self, timeout_ms: u32) -> Option<i32> {
        unsafe {
            if WaitForSingleObject(self.h_process, timeout_ms) == WAIT_OBJECT_0 {
                let mut code = 1u32;
                if GetExitCodeProcess(self.h_process, &mut code) != 0 {
                    Some(code as i32)
                } else {
                    Some(1)
                }
            } else {
                None
            }
        }
    }
}

impl Drop for WinProcGuard {
    fn drop(&mut self) {
        unsafe {
            if !self.job.is_null() {
                CloseHandle(self.job);
            }
            if !self.h_process.is_null() {
                CloseHandle(self.h_process);
            }
        }
    }
}

/// Resolve an inherited standard handle (`STD_*_HANDLE`) into an inheritable `HANDLE`.
fn resolve_inherited_std(std_id: u32, closer: &mut HandleCloser) -> io::Result<HANDLE> {
    unsafe {
        let h = GetStdHandle(std_id);
        if h.is_null() || h == INVALID_HANDLE_VALUE {
            return cached_nul_handle();
        }
        let mut flags = 0u32;
        if GetHandleInformation(h, &mut flags) == 0 {
            // Non-duplicable pseudo-handle -> signal fallback to std::process::Command
            return Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "non-queryable std handle",
            ));
        }
        if (flags & HANDLE_FLAG_INHERIT) != 0 {
            return Ok(h);
        }
        let cur = GetCurrentProcess();
        let mut dup = null_mut();
        if DuplicateHandle(cur, h, cur, &mut dup, 0, 1, DUPLICATE_SAME_ACCESS) == 0 {
            return Err(io::Error::last_os_error());
        }
        closer.push(dup);
        Ok(dup)
    }
}

fn dup_inheritable(raw: HANDLE, closer: &mut HandleCloser) -> io::Result<HANDLE> {
    unsafe {
        let cur = GetCurrentProcess();
        let mut dup = null_mut();
        if DuplicateHandle(cur, raw, cur, &mut dup, 0, 1, DUPLICATE_SAME_ACCESS) == 0 {
            return Err(io::Error::last_os_error());
        }
        closer.push(dup);
        Ok(dup)
    }
}

/// Create a prefilled anonymous stdin pipe (`bytes.len() <= 49152`) so zero feeder thread is needed!
fn make_prefilled_stdin_pipe(bytes: &[u8], closer: &mut HandleCloser) -> io::Result<HANDLE> {
    unsafe {
        let sa = SECURITY_ATTRIBUTES {
            nLength: std::mem::size_of::<SECURITY_ATTRIBUTES>() as u32,
            lpSecurityDescriptor: null_mut(),
            bInheritHandle: 1,
        };
        let mut r = null_mut();
        let mut w = null_mut();
        if CreatePipe(&mut r, &mut w, &sa, 65536) == 0 {
            return Err(io::Error::last_os_error());
        }
        // Write all bytes synchronously into the 64 KiB pipe buffer, then close write end immediately!
        let mut off = 0usize;
        while off < bytes.len() {
            let mut n = 0u32;
            let ok = WriteFile(
                w,
                bytes[off..].as_ptr(),
                (bytes.len() - off) as u32,
                &mut n,
                null_mut(),
            );
            if ok == 0 || n == 0 {
                CloseHandle(w);
                CloseHandle(r);
                return Err(io::Error::last_os_error());
            }
            off += n as usize;
        }
        CloseHandle(w);
        closer.push(r);
        Ok(r)
    }
}

/// Build Win32 `lpCommandLine` matching Rust std's exact `CommandLineToArgvW` quoting rules,
/// reusing pre-encoded `wide_app` (NUL-terminated) with zero redundant path UTF-16 transcoding.
fn build_wide_cmdline(wide_app: &[u16], args: &[String]) -> Vec<u16> {
    let exe_wide = wide_app.strip_suffix(&[0]).unwrap_or(wide_app);
    let mut cmd = Vec::with_capacity(exe_wide.len() + 4 + args.len() * 16);
    let quote0 = exe_wide.is_empty()
        || exe_wide
            .iter()
            .any(|&c| c == b' ' as u16 || c == b'\t' as u16);
    if quote0 {
        cmd.push(b'"' as u16);
        cmd.extend_from_slice(exe_wide);
        cmd.push(b'"' as u16);
    } else {
        cmd.extend_from_slice(exe_wide);
    }

    for arg in args {
        cmd.push(b' ' as u16);
        let needs_quote = arg.is_empty()
            || arg
                .bytes()
                .any(|b| b == b' ' || b == b'\t' || b == b'"');
        if !needs_quote {
            cmd.extend(arg.encode_utf16());
        } else {
            cmd.push(b'"' as u16);
            let mut backslashes = 0usize;
            for ch in arg.encode_utf16() {
                if ch == b'\\' as u16 {
                    backslashes += 1;
                } else if ch == b'"' as u16 {
                    for _ in 0..(backslashes * 2 + 1) {
                        cmd.push(b'\\' as u16);
                    }
                    backslashes = 0;
                    cmd.push(b'"' as u16);
                } else {
                    for _ in 0..backslashes {
                        cmd.push(b'\\' as u16);
                    }
                    backslashes = 0;
                    cmd.push(ch);
                }
            }
            for _ in 0..(backslashes * 2) {
                cmd.push(b'\\' as u16);
            }
            cmd.push(b'"' as u16);
        }
    }
    cmd.push(0);
    cmd
}

/// Spawn a native Windows executable via direct `CreateProcessW` + `STARTUPINFOEXW` and drain
/// stdout/stderr with ZERO extra OS threads using reusable overlapped pipes + `WaitForMultipleObjects`.
///
/// Only handles `stdin != Pipe` (or `prefill_stdin` `<= 49152` bytes). Returns `Err` if anything
/// needs the general `std::process::Command` fallback (e.g. `.bat`/`.cmd` or non-queryable pseudo-handle).
#[allow(clippy::too_many_arguments)]
pub fn run_win_fast<W1, W2, C>(
    wide_app: &[u16],
    args: &[String],
    cwd: &Path,
    env: &CachedEnvBlock,
    stdin: WinStdio,
    stdout: WinStdio,
    stderr: WinStdio,
    prefill_stdin: Option<&[u8]>,
    out_w: &mut W1,
    err_w: &mut W2,
    armed: bool,
    is_cancelled: C,
    cancel_exit_code: i32,
) -> io::Result<i32>
where
    W1: Write,
    W2: Write,
    C: Fn() -> bool,
{
    WIN_PIPES.with(|cell| {
        let mut pair = cell
            .try_borrow_mut()
            .map_err(|_| io::Error::new(io::ErrorKind::WouldBlock, "reentrant win_spawn"))?;

        let mut closer = HandleCloser::new();
        let mut disc_guard = PipeDisconnectGuard {
            out_server: null_mut(),
            err_server: null_mut(),
        };

        // 1. Wire stdin handle
        let h_in = match stdin {
            WinStdio::Inherit => resolve_inherited_std(STD_INPUT_HANDLE, &mut closer)?,
            WinStdio::StdOut => resolve_inherited_std(STD_OUTPUT_HANDLE, &mut closer)?,
            WinStdio::StdErr => resolve_inherited_std(STD_ERROR_HANDLE, &mut closer)?,
            WinStdio::Null => cached_nul_handle()?,
            WinStdio::Handle(raw) => dup_inheritable(raw as HANDLE, &mut closer)?,
            WinStdio::Pipe => {
                let bytes = prefill_stdin.ok_or_else(|| {
                    io::Error::new(io::ErrorKind::Unsupported, "streaming stdin needs thread")
                })?;
                if bytes.len() > 49152 {
                    return Err(io::Error::new(
                        io::ErrorKind::Unsupported,
                        "large stdin needs thread",
                    ));
                }
                make_prefilled_stdin_pipe(bytes, &mut closer)?
            }
            WinStdio::DupStdout => cached_nul_handle()?,
        };

        // 2. Wire stdout handle (connecting persistent overlapped server pipe if Pipe)
        let mut out_active: Option<(HANDLE, HANDLE)> = None; // (server, event)
        let h_out = match stdout {
            WinStdio::Inherit | WinStdio::StdOut => {
                resolve_inherited_std(STD_OUTPUT_HANDLE, &mut closer)?
            }
            WinStdio::StdErr => resolve_inherited_std(STD_ERROR_HANDLE, &mut closer)?,
            WinStdio::Null => cached_nul_handle()?,
            WinStdio::Handle(raw) => dup_inheritable(raw as HANDLE, &mut closer)?,
            WinStdio::Pipe => {
                if pair.out.is_none() {
                    pair.out = Some(OverlappedPipeSlot::new()?);
                }
                let slot = pair.out.as_ref().unwrap();
                let client = slot.connect_client()?;
                disc_guard.out_server = slot.server;
                closer.push(client);
                out_active = Some((slot.server, slot.event));
                client
            }
            WinStdio::DupStdout => cached_nul_handle()?,
        };

        // 3. Wire stderr handle (reusing h_out directly on `2>&1`!)
        let mut err_active: Option<(HANDLE, HANDLE)> = None;
        let h_err = match stderr {
            WinStdio::Inherit | WinStdio::StdErr => {
                resolve_inherited_std(STD_ERROR_HANDLE, &mut closer)?
            }
            WinStdio::StdOut => resolve_inherited_std(STD_OUTPUT_HANDLE, &mut closer)?,
            WinStdio::Null => cached_nul_handle()?,
            WinStdio::Handle(raw) => dup_inheritable(raw as HANDLE, &mut closer)?,
            WinStdio::DupStdout => h_out,
            WinStdio::Pipe => {
                if pair.err.is_none() {
                    pair.err = Some(OverlappedPipeSlot::new()?);
                }
                let slot = pair.err.as_ref().unwrap();
                let client = slot.connect_client()?;
                disc_guard.err_server = slot.server;
                closer.push(client);
                err_active = Some((slot.server, slot.event));
                client
            }
        };

        // 4. Build deduplicated `PROC_THREAD_ATTRIBUTE_HANDLE_LIST` (Windows rejects duplicates!)
        let mut handle_list = [null_mut::<core::ffi::c_void>(); 3];
        let mut h_count = 0usize;
        for h in [h_in, h_out, h_err] {
            if !h.is_null() && h != INVALID_HANDLE_VALUE && !handle_list[..h_count].contains(&h) {
                handle_list[h_count] = h;
                h_count += 1;
            }
        }

        let mut attr_stack = [0u64; 16];
        let mut attr_heap: Vec<u8> = Vec::new();
        let mut attr_size = 0usize;
        unsafe {
            InitializeProcThreadAttributeList(null_mut(), 1, 0, &mut attr_size);
        }
        let attr_ptr: LPPROC_THREAD_ATTRIBUTE_LIST = if attr_size <= attr_stack.len() * 8 {
            attr_stack.as_mut_ptr() as LPPROC_THREAD_ATTRIBUTE_LIST
        } else {
            attr_heap.resize(attr_size, 0);
            attr_heap.as_mut_ptr() as LPPROC_THREAD_ATTRIBUTE_LIST
        };

        if unsafe { InitializeProcThreadAttributeList(attr_ptr, 1, 0, &mut attr_size) } == 0 {
            return Err(io::Error::last_os_error());
        }
        struct AttrListGuard(LPPROC_THREAD_ATTRIBUTE_LIST);
        impl Drop for AttrListGuard {
            fn drop(&mut self) {
                unsafe { DeleteProcThreadAttributeList(self.0) };
            }
        }
        let _attr_guard = AttrListGuard(attr_ptr);

        if unsafe {
            UpdateProcThreadAttribute(
                attr_ptr,
                0,
                PROC_THREAD_ATTRIBUTE_HANDLE_LIST as usize,
                handle_list.as_ptr() as *const core::ffi::c_void,
                h_count * std::mem::size_of::<HANDLE>(),
                null_mut(),
                null(),
            )
        } == 0
        {
            return Err(io::Error::last_os_error());
        }

        // 5. Prepare cmdline and optional cwd (skip UTF-16 cwd when matching initial OS cwd!)
        let mut cmdline = build_wide_cmdline(wide_app, args);
        let cwd_wide: Option<Vec<u16>> = if cwd == initial_os_cwd() {
            None
        } else {
            let mut w: Vec<u16> = cwd.as_os_str().encode_wide().collect();
            w.push(0);
            Some(w)
        };
        let cwd_ptr = cwd_wide
            .as_ref()
            .map(|w| w.as_ptr())
            .unwrap_or(null());

        let mut si: STARTUPINFOEXW = unsafe { std::mem::zeroed() };
        si.StartupInfo.cb = std::mem::size_of::<STARTUPINFOEXW>() as u32;
        si.StartupInfo.dwFlags = STARTF_USESTDHANDLES;
        si.StartupInfo.hStdInput = h_in;
        si.StartupInfo.hStdOutput = h_out;
        si.StartupInfo.hStdError = h_err;
        si.lpAttributeList = attr_ptr;

        let mut pi: PROCESS_INFORMATION = unsafe { std::mem::zeroed() };
        let flags = EXTENDED_STARTUPINFO_PRESENT | CREATE_UNICODE_ENVIRONMENT;

        let ok = unsafe {
            CreateProcessW(
                wide_app.as_ptr(),
                cmdline.as_mut_ptr(),
                null(),
                null(),
                1, // bInheritHandles = TRUE (restricted to handle_list!)
                flags,
                env.as_wide_ptr(),
                cwd_ptr,
                &si.StartupInfo,
                &mut pi,
            )
        };

        // Parent closes duplicated/client-side pipe handles IMMEDIATELY so EOF triggers on child exit!
        closer.close_all();

        if ok == 0 {
            return Err(io::Error::last_os_error());
        }
        unsafe { CloseHandle(pi.hThread) };

        let mut proc_guard = WinProcGuard::new(pi.hProcess, armed);

        // 6. Fast path A: no pipes to drain!
        if out_active.is_none() && err_active.is_none() {
            let code = wait_win_proc(&mut proc_guard, armed, &is_cancelled, cancel_exit_code);
            return Ok(code);
        }

        // 7. Zero-thread Overlapped Pipe Drain (`WaitForMultipleObjects` / direct `GetOverlappedResult`)!
        let mut out_buf = [0u8; 32 * 1024];
        let mut err_buf = [0u8; 16 * 1024];
        let mut out_ov: OVERLAPPED = unsafe { std::mem::zeroed() };
        let mut err_ov: OVERLAPPED = unsafe { std::mem::zeroed() };
        let mut out_pending = false;
        let mut err_pending = false;

        // Kick off initial overlapped reads (draining any immediately available bytes).
        if let Some((srv, ev)) = out_active {
            match start_overlapped_read(srv, ev, &mut out_buf, &mut out_ov, out_w, true) {
                PipeStep::Pending => out_pending = true,
                PipeStep::Done => out_active = None,
            }
        }
        if let Some((srv, ev)) = err_active {
            match start_overlapped_read(srv, ev, &mut err_buf, &mut err_ov, err_w, false) {
                PipeStep::Pending => err_pending = true,
                PipeStep::Done => err_active = None,
            }
        }

        // Fast path B: single pipe & `!armed` -> direct blocking `GetOverlappedResult(..., TRUE)`!
        if !armed && (out_active.is_some() ^ err_active.is_some()) {
            if let Some((srv, ev)) = out_active {
                while out_pending {
                    let mut n = 0u32;
                    let ok = unsafe { GetOverlappedResult(srv, &out_ov, &mut n, 1) };
                    out_pending = false;
                    if ok == 0 || n == 0 {
                        break;
                    }
                    if out_w.write_all(&out_buf[..n as usize]).is_err() {
                        break;
                    }
                    match start_overlapped_read(srv, ev, &mut out_buf, &mut out_ov, out_w, true) {
                        PipeStep::Pending => out_pending = true,
                        PipeStep::Done => break,
                    }
                }
            } else if let Some((srv, ev)) = err_active {
                while err_pending {
                    let mut n = 0u32;
                    let ok = unsafe { GetOverlappedResult(srv, &err_ov, &mut n, 1) };
                    err_pending = false;
                    if ok == 0 || n == 0 {
                        break;
                    }
                    let _ = err_w.write_all(&err_buf[..n as usize]);
                    match start_overlapped_read(srv, ev, &mut err_buf, &mut err_ov, err_w, false) {
                        PipeStep::Pending => err_pending = true,
                        PipeStep::Done => break,
                    }
                }
            }
        } else {
            // Fast path C: dual-pipe or cancel-armed -> kernel `WaitForMultipleObjects`!
            while out_active.is_some() || err_active.is_some() {
                if armed && is_cancelled() {
                    if let Some((srv, _)) = out_active {
                        unsafe { CancelIoEx(srv, null()) };
                        if out_pending {
                            let mut dummy = 0u32;
                            unsafe { GetOverlappedResult(srv, &out_ov, &mut dummy, 1) };
                        }
                    }
                    if let Some((srv, _)) = err_active {
                        unsafe { CancelIoEx(srv, null()) };
                        if err_pending {
                            let mut dummy = 0u32;
                            unsafe { GetOverlappedResult(srv, &err_ov, &mut dummy, 1) };
                        }
                    }
                    proc_guard.kill_tree();
                    let _ = proc_guard.wait_exit();
                    return Ok(cancel_exit_code);
                }

                let mut wait_handles = [null_mut::<core::ffi::c_void>(); 2];
                let mut wait_is_out = [false; 2];
                let mut count = 0u32;
                if let Some((_, ev)) = out_active {
                    wait_handles[count as usize] = ev;
                    wait_is_out[count as usize] = true;
                    count += 1;
                }
                if let Some((_, ev)) = err_active {
                    wait_handles[count as usize] = ev;
                    wait_is_out[count as usize] = false;
                    count += 1;
                }
                if count == 0 {
                    break;
                }

                let timeout = if armed { 2 } else { INFINITE };
                let wr = unsafe {
                    WaitForMultipleObjects(count, wait_handles.as_ptr(), 0, timeout)
                };
                if wr == WAIT_TIMEOUT {
                    continue;
                }
                if wr < WAIT_OBJECT_0 || wr >= WAIT_OBJECT_0 + count {
                    break;
                }
                let idx = (wr - WAIT_OBJECT_0) as usize;
                if wait_is_out[idx] {
                    let (srv, ev) = out_active.unwrap();
                    let mut n = 0u32;
                    let ok = unsafe { GetOverlappedResult(srv, &out_ov, &mut n, 0) };
                    out_pending = false;
                    if ok == 0 || n == 0 {
                        out_active = None;
                    } else if out_w.write_all(&out_buf[..n as usize]).is_err() {
                        unsafe { DisconnectNamedPipe(srv) };
                        out_active = None;
                    } else {
                        match start_overlapped_read(srv, ev, &mut out_buf, &mut out_ov, out_w, true) {
                            PipeStep::Pending => out_pending = true,
                            PipeStep::Done => out_active = None,
                        }
                    }
                } else {
                    let (srv, ev) = err_active.unwrap();
                    let mut n = 0u32;
                    let ok = unsafe { GetOverlappedResult(srv, &err_ov, &mut n, 0) };
                    err_pending = false;
                    if ok == 0 || n == 0 {
                        err_active = None;
                    } else {
                        let _ = err_w.write_all(&err_buf[..n as usize]);
                        match start_overlapped_read(srv, ev, &mut err_buf, &mut err_ov, err_w, false)
                        {
                            PipeStep::Pending => err_pending = true,
                            PipeStep::Done => err_active = None,
                        }
                    }
                }
            }
        }

        // Ensure any remaining in-flight overlapped I/O is cancelled & completed BEFORE stack buffers drop!
        if out_pending {
            if let Some((srv, _)) = out_active {
                unsafe {
                    CancelIoEx(srv, null());
                    let mut dummy = 0u32;
                    GetOverlappedResult(srv, &out_ov, &mut dummy, 1);
                }
            }
        }
        if err_pending {
            if let Some((srv, _)) = err_active {
                unsafe {
                    CancelIoEx(srv, null());
                    let mut dummy = 0u32;
                    GetOverlappedResult(srv, &err_ov, &mut dummy, 1);
                }
            }
        }

        // Disconnect persistent pipes now (ready for immediate reuse on next spawn!).
        if !disc_guard.out_server.is_null() {
            if let Some(ref slot) = pair.out {
                slot.disconnect();
            }
            disc_guard.out_server = null_mut();
        }
        if !disc_guard.err_server.is_null() {
            if let Some(ref slot) = pair.err {
                slot.disconnect();
            }
            disc_guard.err_server = null_mut();
        }

        let code = wait_win_proc(&mut proc_guard, armed, &is_cancelled, cancel_exit_code);
        Ok(code)
    })
}

enum PipeStep {
    Pending,
    Done,
}

/// Issue overlapped `ReadFile` in a loop until either `ERROR_IO_PENDING` or EOF/error.
#[inline]
fn start_overlapped_read<W: Write>(
    server: HANDLE,
    event: HANDLE,
    buf: &mut [u8],
    ov: &mut OVERLAPPED,
    dst: &mut W,
    stop_on_write_err: bool,
) -> PipeStep {
    loop {
        unsafe {
            ResetEvent(event);
            *ov = std::mem::zeroed();
            ov.hEvent = event;
            let ok = ReadFile(
                server,
                buf.as_mut_ptr(),
                buf.len() as u32,
                null_mut(),
                ov,
            );
            if ok != 0 {
                // Completed synchronously! Retrieve byte count via GetOverlappedResult.
                let mut n = 0u32;
                if GetOverlappedResult(server, ov, &mut n, 1) == 0 || n == 0 {
                    return PipeStep::Done;
                }
                if dst.write_all(&buf[..n as usize]).is_err() && stop_on_write_err {
                    DisconnectNamedPipe(server);
                    return PipeStep::Done;
                }
                continue;
            }
            let err = GetLastError();
            if err == ERROR_IO_PENDING {
                return PipeStep::Pending;
            }
            if err == ERROR_BROKEN_PIPE {
                return PipeStep::Done;
            }
            return PipeStep::Done;
        }
    }
}

#[inline]
fn wait_win_proc<C: Fn() -> bool>(
    proc_guard: &mut WinProcGuard,
    armed: bool,
    is_cancelled: &C,
    cancel_exit_code: i32,
) -> i32 {
    if !armed {
        return proc_guard.wait_exit();
    }
    loop {
        if is_cancelled() {
            proc_guard.kill_tree();
            let _ = proc_guard.wait_exit();
            return cancel_exit_code;
        }
        if let Some(code) = proc_guard.try_wait_exit(2) {
            return code;
        }
    }
}
