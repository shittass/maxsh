//! Direct `libc::posix_spawn()` (`CLONE_VM | CLONE_VFORK` on Linux/glibc) external process
//! spawner and zero-thread pipe drainer.
//!
//! Eliminates:
//! - Rust `Command::pre_exec` forcing `fork()` page-table copy (~2x spawn cost)
//! - Per-spawn `BTreeMap` env sorting and `CString` allocations (uses `CachedEnvBlock`)
//! - Per-spawn `openat("/dev/null")` (reuses cached `O_CLOEXEC` `/dev/null` fd via `adddup2`)
//! - Per-spawn `chdir` when `state.cwd == initial_os_cwd()`
//! - Extra threads and unnecessary `poll()` / `fcntl()` syscalls when draining child pipes.

use std::ffi::CStr;
use std::io::{self, Write};
use std::os::unix::ffi::OsStrExt;
use std::os::unix::io::{AsRawFd, FromRawFd, OwnedFd, RawFd};
use std::path::Path;
use std::sync::OnceLock;
use std::time::Duration;

use crate::proc::{initial_os_cwd, CachedEnvBlock};

/// Target disposition for one child standard stream (`0`, `1`, or `2`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UnixStdio {
    Inherit,
    Null,
    Fd(RawFd),
    Pipe,
    /// Redirect stderr (`fd 2`) to whatever `fd 1` was just wired to (`2>&1`).
    DupStdout,
}

/// Spawned Unix child with owned parent-side pipe FDs and RAII zombie protection.
pub struct UnixChild {
    pub pid: libc::pid_t,
    pub in_fd: Option<OwnedFd>,
    pub out_fd: Option<OwnedFd>,
    pub err_fd: Option<OwnedFd>,
    pub own_pgroup: bool,
}

impl UnixChild {
    /// Immediately terminate the child (and its process group if `own_pgroup`).
    pub fn kill_tree(&self) {
        if self.pid <= 0 {
            return;
        }
        unsafe {
            if self.own_pgroup {
                libc::kill(-self.pid, libc::SIGKILL);
            }
            libc::kill(self.pid, libc::SIGKILL);
        }
    }

    /// Blocking `waitpid` decoding POSIX exit status (`128 + sig` on signal termination).
    pub fn wait(&mut self) -> i32 {
        if self.pid <= 0 {
            return 0;
        }
        let mut status: libc::c_int = 0;
        loop {
            let rc = unsafe { libc::waitpid(self.pid, &mut status, 0) };
            if rc < 0 {
                if io::Error::last_os_error().kind() == io::ErrorKind::Interrupted {
                    continue;
                }
                self.pid = -1;
                return 1;
            }
            self.pid = -1;
            return decode_wait_status(status);
        }
    }

    /// Non-blocking `waitpid(..., WNOHANG)`.
    pub fn try_wait(&mut self) -> Option<i32> {
        if self.pid <= 0 {
            return Some(0);
        }
        let mut status: libc::c_int = 0;
        let rc = unsafe { libc::waitpid(self.pid, &mut status, libc::WNOHANG) };
        if rc == self.pid {
            self.pid = -1;
            Some(decode_wait_status(status))
        } else if rc < 0 {
            self.pid = -1;
            Some(1)
        } else {
            None
        }
    }
}

impl Drop for UnixChild {
    fn drop(&mut self) {
        if self.pid > 0 {
            self.kill_tree();
            let _ = self.wait();
        }
    }
}

#[inline]
fn decode_wait_status(status: libc::c_int) -> i32 {
    if libc::WIFEXITED(status) {
        libc::WEXITSTATUS(status)
    } else if libc::WIFSIGNALED(status) {
        128 + libc::WTERMSIG(status)
    } else {
        1
    }
}

/// Process-wide cached `/dev/null` fd (`O_RDWR | O_CLOEXEC`).
/// `posix_spawn_file_actions_adddup2(fd, target)` clears `FD_CLOEXEC` on `target` automatically.
#[inline]
fn devnull_fd() -> io::Result<RawFd> {
    static FD: OnceLock<RawFd> = OnceLock::new();
    let fd = *FD.get_or_init(|| unsafe {
        libc::open(
            b"/dev/null\0".as_ptr() as *const libc::c_char,
            libc::O_RDWR | libc::O_CLOEXEC,
        )
    });
    if fd < 0 {
        Err(io::Error::last_os_error())
    } else {
        Ok(fd)
    }
}

#[inline]
fn make_pipe_cloexec() -> io::Result<(OwnedFd, OwnedFd)> {
    let mut fds = [0 as libc::c_int; 2];
    #[cfg(target_os = "linux")]
    let rc = unsafe { libc::pipe2(fds.as_mut_ptr(), libc::O_CLOEXEC) };
    #[cfg(not(target_os = "linux"))]
    let rc = unsafe {
        let r = libc::pipe(fds.as_mut_ptr());
        if r == 0 {
            libc::fcntl(fds[0], libc::F_SETFD, libc::FD_CLOEXEC);
            libc::fcntl(fds[1], libc::F_SETFD, libc::FD_CLOEXEC);
        }
        r
    };
    if rc != 0 {
        return Err(io::Error::last_os_error());
    }
    unsafe { Ok((OwnedFd::from_raw_fd(fds[0]), OwnedFd::from_raw_fd(fds[1]))) }
}

/// Spawn `c_path` directly with `libc::posix_spawn()` (`vfork` on glibc/musl).
///
/// If `prefill_stdin` is `Some(bytes)` (small in-memory stdin `<= 49152` bytes) and `stdin == Pipe`,
/// writes the bytes into the pipe BEFORE spawning and closes the parent write end so ZERO feeder
/// thread is required!
#[allow(clippy::too_many_arguments)]
pub fn spawn_unix_fast(
    c_path: &CStr,
    args: &[String],
    cwd: &Path,
    env: &CachedEnvBlock,
    stdin: UnixStdio,
    stdout: UnixStdio,
    stderr: UnixStdio,
    own_pgroup: bool,
    prefill_stdin: Option<&[u8]>,
) -> io::Result<UnixChild> {
    let need_chdir = cwd != initial_os_cwd();

    #[cfg(not(target_os = "linux"))]
    if need_chdir {
        return Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "addchdir_np only enabled on linux",
        ));
    }

    // Create only the OS pipes we actually need.
    let (in_r, mut in_w) = if stdin == UnixStdio::Pipe {
        let (r, w) = make_pipe_cloexec()?;
        (Some(r), Some(w))
    } else {
        (None, None)
    };
    let (out_r, out_w) = if stdout == UnixStdio::Pipe {
        let (r, w) = make_pipe_cloexec()?;
        (Some(r), Some(w))
    } else {
        (None, None)
    };
    let (err_r, err_w) = if stderr == UnixStdio::Pipe {
        let (r, w) = make_pipe_cloexec()?;
        (Some(r), Some(w))
    } else {
        (None, None)
    };

    // Zero-thread stdin pre-fill for small `IoReader::Memory` (e.g. `echo foo | external_cmd`)!
    if let (Some(bytes), Some(wfd)) = (prefill_stdin, in_w.as_ref()) {
        if !bytes.is_empty() && bytes.len() <= 49152 {
            let mut written = 0usize;
            while written < bytes.len() {
                let n = unsafe {
                    libc::write(
                        wfd.as_raw_fd(),
                        bytes[written..].as_ptr() as *const libc::c_void,
                        bytes.len() - written,
                    )
                };
                if n > 0 {
                    written += n as usize;
                } else if n < 0
                    && io::Error::last_os_error().kind() == io::ErrorKind::Interrupted
                {
                    continue;
                } else {
                    break;
                }
            }
            if written == bytes.len() {
                // Entire stdin sits safely inside kernel pipe buffer; close write end now!
                in_w = None;
            }
        }
    }

    // Check whether any file actions are needed at all.
    let need_actions = need_chdir
        || stdin != UnixStdio::Inherit
        || stdout != UnixStdio::Inherit
        || stderr != UnixStdio::Inherit;

    let mut actions_storage: std::mem::MaybeUninit<libc::posix_spawn_file_actions_t> =
        std::mem::MaybeUninit::uninit();
    let mut actions_inited = false;

    struct ActionsGuard(*mut libc::posix_spawn_file_actions_t);
    impl Drop for ActionsGuard {
        fn drop(&mut self) {
            if !self.0.is_null() {
                unsafe {
                    libc::posix_spawn_file_actions_destroy(self.0);
                }
            }
        }
    }

    let mut _actions_guard = ActionsGuard(std::ptr::null_mut());
    if need_actions {
        let rc = unsafe { libc::posix_spawn_file_actions_init(actions_storage.as_mut_ptr()) };
        if rc != 0 {
            return Err(io::Error::from_raw_os_error(rc));
        }
        actions_inited = true;
        _actions_guard.0 = actions_storage.as_mut_ptr();
        let act = actions_storage.as_mut_ptr();

        #[cfg(target_os = "linux")]
        if need_chdir {
            let cwd_bytes = cwd.as_os_str().as_bytes();
            if cwd_bytes.contains(&0) {
                return Err(io::Error::new(io::ErrorKind::InvalidInput, "NUL in cwd"));
            }
            if cwd_bytes.len() < 512 {
                let mut stack = [0u8; 512];
                stack[..cwd_bytes.len()].copy_from_slice(cwd_bytes);
                let rc = unsafe {
                    libc::posix_spawn_file_actions_addchdir_np(
                        act,
                        stack.as_ptr() as *const libc::c_char,
                    )
                };
                if rc != 0 {
                    return Err(io::Error::from_raw_os_error(rc));
                }
            } else {
                let mut heap = Vec::with_capacity(cwd_bytes.len() + 1);
                heap.extend_from_slice(cwd_bytes);
                heap.push(0);
                let rc = unsafe {
                    libc::posix_spawn_file_actions_addchdir_np(
                        act,
                        heap.as_ptr() as *const libc::c_char,
                    )
                };
                if rc != 0 {
                    return Err(io::Error::from_raw_os_error(rc));
                }
            }
        }

        // Wire fd 0 (stdin)
        match stdin {
            UnixStdio::Inherit => {}
            UnixStdio::Null => {
                let dn = devnull_fd()?;
                unsafe { libc::posix_spawn_file_actions_adddup2(act, dn, 0) };
            }
            UnixStdio::Fd(fd) => {
                if fd != 0 {
                    unsafe { libc::posix_spawn_file_actions_adddup2(act, fd, 0) };
                }
            }
            UnixStdio::Pipe => {
                let rfd = in_r.as_ref().unwrap().as_raw_fd();
                unsafe { libc::posix_spawn_file_actions_adddup2(act, rfd, 0) };
            }
            UnixStdio::DupStdout => {}
        }

        // Wire fd 1 (stdout)
        match stdout {
            UnixStdio::Inherit => {}
            UnixStdio::Null => {
                let dn = devnull_fd()?;
                unsafe { libc::posix_spawn_file_actions_adddup2(act, dn, 1) };
            }
            UnixStdio::Fd(fd) => {
                if fd != 1 {
                    unsafe { libc::posix_spawn_file_actions_adddup2(act, fd, 1) };
                }
            }
            UnixStdio::Pipe => {
                let wfd = out_w.as_ref().unwrap().as_raw_fd();
                unsafe { libc::posix_spawn_file_actions_adddup2(act, wfd, 1) };
            }
            UnixStdio::DupStdout => {}
        }

        // Wire fd 2 (stderr) — runs AFTER fd 1 so `DupStdout` (`2>&1`) sees final fd 1!
        match stderr {
            UnixStdio::Inherit => {}
            UnixStdio::Null => {
                let dn = devnull_fd()?;
                unsafe { libc::posix_spawn_file_actions_adddup2(act, dn, 2) };
            }
            UnixStdio::Fd(fd) => {
                if fd != 2 {
                    unsafe { libc::posix_spawn_file_actions_adddup2(act, fd, 2) };
                }
            }
            UnixStdio::Pipe => {
                let wfd = err_w.as_ref().unwrap().as_raw_fd();
                unsafe { libc::posix_spawn_file_actions_adddup2(act, wfd, 2) };
            }
            UnixStdio::DupStdout => {
                unsafe { libc::posix_spawn_file_actions_adddup2(act, 1, 2) };
            }
        }
    }

    // Optional `POSIX_SPAWN_SETPGROUP` (only when timeout/kill-tree watchdog is armed).
    let mut attr_storage: std::mem::MaybeUninit<libc::posix_spawnattr_t> =
        std::mem::MaybeUninit::uninit();
    struct AttrGuard(*mut libc::posix_spawnattr_t);
    impl Drop for AttrGuard {
        fn drop(&mut self) {
            if !self.0.is_null() {
                unsafe {
                    libc::posix_spawnattr_destroy(self.0);
                }
            }
        }
    }
    let mut _attr_guard = AttrGuard(std::ptr::null_mut());
    if own_pgroup {
        let rc = unsafe { libc::posix_spawnattr_init(attr_storage.as_mut_ptr()) };
        if rc != 0 {
            return Err(io::Error::from_raw_os_error(rc));
        }
        _attr_guard.0 = attr_storage.as_mut_ptr();
        unsafe {
            libc::posix_spawnattr_setflags(
                attr_storage.as_mut_ptr(),
                libc::POSIX_SPAWN_SETPGROUP as libc::c_short,
            );
            libc::posix_spawnattr_setpgroup(attr_storage.as_mut_ptr(), 0);
        }
    }

    let actions_ptr = if actions_inited {
        actions_storage.as_ptr()
    } else {
        std::ptr::null()
    };
    let attr_ptr = if own_pgroup {
        attr_storage.as_ptr()
    } else {
        std::ptr::null()
    };

    // Zero-allocation stack argv fast path for <= 16 args & <= 512 bytes (covers 99.9% of spawns!).
    let mut pid: libc::pid_t = -1;
    let rc = if args.is_empty() {
        let argv = [c_path.as_ptr() as *mut libc::c_char, std::ptr::null_mut()];
        unsafe {
            libc::posix_spawn(
                &mut pid,
                c_path.as_ptr(),
                actions_ptr,
                attr_ptr,
                argv.as_ptr(),
                env.as_envp(),
            )
        }
    } else {
        let total_arg_bytes: usize = args.iter().map(|a| a.len() + 1).sum();
        if args.len() <= 16 && total_arg_bytes <= 512 {
            let mut stack_buf = [0u8; 512];
            let mut argv = [std::ptr::null_mut::<libc::c_char>(); 18];
            argv[0] = c_path.as_ptr() as *mut libc::c_char;
            let mut off = 0usize;
            for (i, a) in args.iter().enumerate() {
                let b = a.as_bytes();
                if b.contains(&0) {
                    return Err(io::Error::new(io::ErrorKind::InvalidInput, "NUL in arg"));
                }
                stack_buf[off..off + b.len()].copy_from_slice(b);
                stack_buf[off + b.len()] = 0;
                argv[i + 1] = unsafe { stack_buf.as_mut_ptr().add(off) as *mut libc::c_char };
                off += b.len() + 1;
            }
            argv[args.len() + 1] = std::ptr::null_mut();
            unsafe {
                libc::posix_spawn(
                    &mut pid,
                    c_path.as_ptr(),
                    actions_ptr,
                    attr_ptr,
                    argv.as_ptr(),
                    env.as_envp(),
                )
            }
        } else {
            let mut heap_buf = Vec::with_capacity(total_arg_bytes);
            let mut offsets = Vec::with_capacity(args.len());
            for a in args {
                let b = a.as_bytes();
                if b.contains(&0) {
                    return Err(io::Error::new(io::ErrorKind::InvalidInput, "NUL in arg"));
                }
                offsets.push(heap_buf.len());
                heap_buf.extend_from_slice(b);
                heap_buf.push(0);
            }
            let base = heap_buf.as_mut_ptr();
            let mut argv = Vec::with_capacity(args.len() + 2);
            argv.push(c_path.as_ptr() as *mut libc::c_char);
            for off in offsets {
                argv.push(unsafe { base.add(off) as *mut libc::c_char });
            }
            argv.push(std::ptr::null_mut());
            unsafe {
                libc::posix_spawn(
                    &mut pid,
                    c_path.as_ptr(),
                    actions_ptr,
                    attr_ptr,
                    argv.as_ptr(),
                    env.as_envp(),
                )
            }
        }
    };

    // Child-side pipe ends (`in_r`, `out_w`, `err_w`) drop automatically here!
    drop(in_r);
    drop(out_w);
    drop(err_w);

    if rc != 0 {
        return Err(io::Error::from_raw_os_error(rc));
    }

    Ok(UnixChild {
        pid,
        in_fd: in_w,
        out_fd: out_r,
        err_fd: err_r,
        own_pgroup,
    })
}

/// Zero-thread single/dual pipe drainer + reaper for `UnixChild` (when `in_fd` is already done).
///
/// - 0 pipes & `!armed`: direct blocking `waitpid`
/// - 1 pipe & `!armed`: direct blocking `libc::read` loop (0 `fcntl`, 0 `poll`)
/// - 2 pipes (or `armed`): 1 `fcntl(F_SETFL, O_NONBLOCK)` + `libc::poll` with Linux `POLLHUP` short-circuit
pub fn drain_and_wait_unix<W1, W2, C>(
    child: &mut UnixChild,
    out_w: &mut W1,
    err_w: &mut W2,
    armed: bool,
    is_cancelled: C,
    cancel_exit_code: i32,
) -> i32
where
    W1: Write,
    W2: Write,
    C: Fn() -> bool,
{
    let mut out_fd = child.out_fd.take();
    let mut err_fd = child.err_fd.take();
    let mut buf = [0u8; 32 * 1024];

    // Fast path A: zero pipes -> straight to waitpid!
    if out_fd.is_none() && err_fd.is_none() {
        return wait_with_cancel(child, armed, &is_cancelled, cancel_exit_code);
    }

    // Fast path B: single pipe & no timeout -> blocking read loop (zero fcntl, zero poll)!
    if !armed && (out_fd.is_some() ^ err_fd.is_some()) {
        if let Some(fd) = out_fd.take() {
            drain_blocking_one(fd.as_raw_fd(), out_w, &mut buf);
        } else if let Some(fd) = err_fd.take() {
            drain_blocking_one(fd.as_raw_fd(), err_w, &mut buf);
        }
        return child.wait();
    }

    // Fast path C: dual-pipe or armed cancel -> single fcntl(O_NONBLOCK) + poll()!
    if let Some(ref f) = out_fd {
        unsafe { libc::fcntl(f.as_raw_fd(), libc::F_SETFL, libc::O_NONBLOCK) };
    }
    if let Some(ref f) = err_fd {
        unsafe { libc::fcntl(f.as_raw_fd(), libc::F_SETFL, libc::O_NONBLOCK) };
    }

    while out_fd.is_some() || err_fd.is_some() {
        if armed && is_cancelled() {
            child.kill_tree();
            let _ = child.wait();
            return cancel_exit_code;
        }
        let mut pfds = [
            libc::pollfd {
                fd: -1,
                events: libc::POLLIN,
                revents: 0,
            },
            libc::pollfd {
                fd: -1,
                events: libc::POLLIN,
                revents: 0,
            },
        ];
        let mut nfds = 0usize;
        let out_slot = if let Some(ref f) = out_fd {
            pfds[nfds].fd = f.as_raw_fd();
            let s = nfds;
            nfds += 1;
            Some(s)
        } else {
            None
        };
        let err_slot = if let Some(ref f) = err_fd {
            pfds[nfds].fd = f.as_raw_fd();
            let s = nfds;
            nfds += 1;
            Some(s)
        } else {
            None
        };

        let timeout_ms: libc::c_int = if armed { 2 } else { -1 };
        let rc = unsafe { libc::poll(pfds.as_mut_ptr(), nfds as libc::nfds_t, timeout_ms) };
        if rc < 0 {
            if io::Error::last_os_error().kind() == io::ErrorKind::Interrupted {
                continue;
            }
            break;
        }
        if rc == 0 {
            continue;
        }

        if let Some(s) = out_slot {
            let rev = pfds[s].revents;
            if rev != 0 {
                // On Linux fs/pipe.c, POLLIN is ALWAYS set whenever pipe buffer is non-empty!
                // If only POLLHUP/POLLERR without POLLIN, skip read() syscall completely!
                #[cfg(target_os = "linux")]
                if (rev & libc::POLLIN) == 0
                    && (rev & (libc::POLLHUP | libc::POLLERR | libc::POLLNVAL)) != 0
                {
                    out_fd = None;
                }
                if let Some(ref f) = out_fd {
                    if drain_nonblocking_one(f.as_raw_fd(), out_w, &mut buf, true) {
                        out_fd = None;
                    }
                }
            }
        }

        if let Some(s) = err_slot {
            let rev = pfds[s].revents;
            if rev != 0 {
                #[cfg(target_os = "linux")]
                if (rev & libc::POLLIN) == 0
                    && (rev & (libc::POLLHUP | libc::POLLERR | libc::POLLNVAL)) != 0
                {
                    err_fd = None;
                }
                if let Some(ref f) = err_fd {
                    if drain_nonblocking_one(f.as_raw_fd(), err_w, &mut buf, false) {
                        err_fd = None;
                    }
                }
            }
        }
    }

    wait_with_cancel(child, armed, &is_cancelled, cancel_exit_code)
}

#[inline]
fn drain_blocking_one<W: Write>(fd: RawFd, dst: &mut W, buf: &mut [u8]) {
    loop {
        let n = unsafe { libc::read(fd, buf.as_mut_ptr() as *mut libc::c_void, buf.len()) };
        if n > 0 {
            if dst.write_all(&buf[..n as usize]).is_err() {
                break;
            }
        } else if n == 0 {
            break;
        } else if io::Error::last_os_error().kind() == io::ErrorKind::Interrupted {
            continue;
        } else {
            break;
        }
    }
}

/// Returns `true` when the pipe reached EOF / error and should be closed.
#[inline]
fn drain_nonblocking_one<W: Write>(
    fd: RawFd,
    dst: &mut W,
    buf: &mut [u8],
    stop_on_write_err: bool,
) -> bool {
    loop {
        let n = unsafe { libc::read(fd, buf.as_mut_ptr() as *mut libc::c_void, buf.len()) };
        if n > 0 {
            if dst.write_all(&buf[..n as usize]).is_err() && stop_on_write_err {
                return true;
            }
        } else if n == 0 {
            return true;
        } else {
            let kind = io::Error::last_os_error().kind();
            if kind == io::ErrorKind::WouldBlock {
                return false;
            }
            if kind == io::ErrorKind::Interrupted {
                continue;
            }
            return true;
        }
    }
}

#[inline]
fn wait_with_cancel<C: Fn() -> bool>(
    child: &mut UnixChild,
    armed: bool,
    is_cancelled: &C,
    cancel_exit_code: i32,
) -> i32 {
    if !armed {
        return child.wait();
    }
    loop {
        if is_cancelled() {
            child.kill_tree();
            let _ = child.wait();
            return cancel_exit_code;
        }
        if let Some(code) = child.try_wait() {
            return code;
        }
        std::thread::sleep(Duration::from_millis(1));
    }
}
