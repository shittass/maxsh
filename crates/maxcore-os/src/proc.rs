//! Process-tree isolation (Windows Job Objects / Unix PGID), warm PATH executable cache,
//! shebang inspector, process listing, and daemon working-set memory trimming.

use std::collections::HashMap;
use std::fs::File;
use std::io::{self, Read};
use std::path::{Path, PathBuf};
use std::process::{Child, Command};
use std::sync::{Arc, OnceLock, RwLock};
use std::time::UNIX_EPOCH;

/// Parsed `#!` shebang header of a script file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Shebang {
    pub interpreter: String,
    pub arg: Option<String>,
}

/// Inspect the first 256 bytes of `path` to check for a `#!` shebang.
pub fn inspect_shebang(path: &Path) -> Option<Shebang> {
    let mut f = File::open(path).ok()?;
    let mut buf = [0u8; 256];
    let n = f.read(&mut buf).ok()?;
    if n < 3 || &buf[..2] != b"#!" {
        return None;
    }
    let line_end = buf[..n].iter().position(|&b| b == b'\n').unwrap_or(n);
    let line = std::str::from_utf8(&buf[2..line_end]).ok()?.trim();
    if line.is_empty() {
        return None;
    }
    let mut parts = line.split_whitespace();
    let interp = parts.next()?.to_string();
    let rest: Vec<&str> = parts.collect();
    let arg = if rest.is_empty() {
        None
    } else {
        Some(rest.join(" "))
    };
    Some(Shebang {
        interpreter: interp,
        arg,
    })
}

/// Check whether a shebang targets POSIX `sh` / `bash` / `maxsh` so we can execute
/// it directly inside the resident shell VM with zero `CreateProcess`.
pub fn is_posix_shell_shebang(sb: &Shebang) -> bool {
    let base = sb
        .interpreter
        .rsplit(['/', '\\'])
        .next()
        .unwrap_or(&sb.interpreter)
        .to_ascii_lowercase();
    if matches!(base.as_str(), "sh" | "bash" | "dash" | "ash" | "maxsh") {
        return true;
    }
    if base == "env" {
        if let Some(arg) = &sb.arg {
            let first = arg.split_whitespace().next().unwrap_or("").to_ascii_lowercase();
            return matches!(first.as_str(), "sh" | "bash" | "dash" | "ash" | "maxsh");
        }
    }
    false
}

/// Process-wide initial OS working directory (`maxsh` uses virtual per-session `cwd`
/// and never calls `set_current_dir`, so matching `initial_os_cwd()` skips `chdir` on spawn!).
pub fn initial_os_cwd() -> &'static Path {
    static CWD: OnceLock<PathBuf> = OnceLock::new();
    CWD.get_or_init(|| std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")))
}

/// Pre-resolved executable metadata cached in `PathCache` so hot external command loops
/// pay ZERO `stat`, ZERO `open/read` shebang probes, and ZERO path transcoding!
#[derive(Clone, Debug)]
pub struct ResolvedExe {
    pub path: Arc<PathBuf>,
    #[cfg(unix)]
    pub c_path: Arc<std::ffi::CString>,
    #[cfg(windows)]
    pub wide_path: Arc<Vec<u16>>,
    pub is_posix_shebang: bool,
    pub is_native_bin: bool,
    #[cfg(windows)]
    pub is_batch: bool,
    pub sig: (i64, u32, u64),
}

impl ResolvedExe {
    fn from_path(path: PathBuf) -> Option<Self> {
        let meta = std::fs::metadata(&path).ok()?;
        if !meta.is_file() {
            return None;
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            if (meta.permissions().mode() & 0o111) == 0 {
                return None;
            }
        }
        let sig = meta_sig(&meta);

        #[cfg(windows)]
        let (is_native_ext, is_batch) = {
            let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("");
            let native = ext.eq_ignore_ascii_case("exe")
                || ext.eq_ignore_ascii_case("com")
                || ext.eq_ignore_ascii_case("dll");
            let batch = ext.eq_ignore_ascii_case("bat") || ext.eq_ignore_ascii_case("cmd");
            (native, batch)
        };

        #[cfg(windows)]
        let is_posix_shebang = if is_native_ext || is_batch {
            false
        } else {
            inspect_shebang(&path)
                .map(|sb| is_posix_shell_shebang(&sb))
                .unwrap_or(false)
        };

        #[cfg(not(windows))]
        let is_posix_shebang = inspect_shebang(&path)
            .map(|sb| is_posix_shell_shebang(&sb))
            .unwrap_or(false);

        #[cfg(windows)]
        let is_native_bin = is_native_ext && !is_posix_shebang;

        #[cfg(not(windows))]
        let is_native_bin = !is_posix_shebang && is_system_bin_path(&path);

        #[cfg(unix)]
        let c_path = {
            use std::os::unix::ffi::OsStrExt;
            let c = std::ffi::CString::new(path.as_os_str().as_bytes()).ok()?;
            Arc::new(c)
        };

        #[cfg(windows)]
        let wide_path = {
            use std::os::windows::ffi::OsStrExt;
            let mut w: Vec<u16> = path.as_os_str().encode_wide().collect();
            w.push(0);
            Arc::new(w)
        };

        Some(Self {
            path: Arc::new(path),
            #[cfg(unix)]
            c_path,
            #[cfg(windows)]
            wide_path,
            is_posix_shebang,
            is_native_bin,
            #[cfg(windows)]
            is_batch,
            sig,
        })
    }
}

#[inline]
fn meta_sig(m: &std::fs::Metadata) -> (i64, u32, u64) {
    let (sec, nsec) = m
        .modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| (d.as_secs() as i64, d.subsec_nanos()))
        .unwrap_or((0, 0));
    (sec, nsec, m.len())
}

#[cfg(not(windows))]
#[inline]
fn is_system_bin_path(p: &Path) -> bool {
    let s = p.to_str().unwrap_or("");
    s.starts_with("/bin/")
        || s.starts_with("/usr/bin/")
        || s.starts_with("/sbin/")
        || s.starts_with("/usr/sbin/")
}

/// Pre-compiled OS environment block cached by `ShellState::env_gen`.
/// Eliminates ~80 `String` clones + `BTreeMap` sort + UTF-16/`CString` encoding on every spawn!
#[cfg(unix)]
pub struct CachedEnvBlock {
    _buf: Vec<u8>,
    ptrs: Vec<*mut libc::c_char>,
}

#[cfg(unix)]
unsafe impl Send for CachedEnvBlock {}
#[cfg(unix)]
unsafe impl Sync for CachedEnvBlock {}

#[cfg(unix)]
impl CachedEnvBlock {
    pub fn build<'a>(iter: impl Iterator<Item = (&'a str, std::borrow::Cow<'a, str>)>) -> Self {
        let mut buf = Vec::with_capacity(4096);
        let mut offsets = Vec::with_capacity(96);
        for (k, v) in iter {
            let kb = k.as_bytes();
            let vb = v.as_bytes();
            if kb.contains(&0) || vb.contains(&0) || kb.contains(&b'=') {
                continue;
            }
            offsets.push(buf.len());
            buf.extend_from_slice(kb);
            buf.push(b'=');
            buf.extend_from_slice(vb);
            buf.push(0);
        }
        let base = buf.as_mut_ptr();
        let mut ptrs = Vec::with_capacity(offsets.len() + 1);
        for off in offsets {
            // SAFETY: `buf` is never mutated or reallocated after this point and lives inside `Self`.
            ptrs.push(unsafe { base.add(off) as *mut libc::c_char });
        }
        ptrs.push(std::ptr::null_mut());
        Self { _buf: buf, ptrs }
    }

    #[inline]
    pub fn as_envp(&self) -> *const *mut libc::c_char {
        self.ptrs.as_ptr()
    }
}

#[cfg(windows)]
pub struct CachedEnvBlock {
    wide: Vec<u16>,
}

#[cfg(windows)]
impl CachedEnvBlock {
    pub fn build<'a>(iter: impl Iterator<Item = (&'a str, std::borrow::Cow<'a, str>)>) -> Self {
        let mut pairs: Vec<(&'a str, std::borrow::Cow<'a, str>)> = iter
            .filter(|(k, v)| !k.contains('\0') && !v.contains('\0') && !k.contains('='))
            .collect();
        // Windows `CreateProcessW` expects case-insensitive sorted environment keys.
        pairs.sort_unstable_by(|a, b| {
            let mut ai = a.0.bytes().map(|c| c.to_ascii_uppercase());
            let mut bi = b.0.bytes().map(|c| c.to_ascii_uppercase());
            loop {
                match (ai.next(), bi.next()) {
                    (Some(x), Some(y)) if x != y => return x.cmp(&y),
                    (Some(_), None) => return std::cmp::Ordering::Greater,
                    (None, Some(_)) => return std::cmp::Ordering::Less,
                    (None, None) => return std::cmp::Ordering::Equal,
                    _ => {}
                }
            }
        });
        let mut wide = Vec::with_capacity(4096);
        for (k, v) in pairs {
            wide.extend(k.encode_utf16());
            wide.push(b'=' as u16);
            wide.extend(v.encode_utf16());
            wide.push(0);
        }
        if wide.is_empty() {
            wide.push(0);
        }
        wide.push(0);
        Self { wide }
    }

    #[inline]
    pub fn as_wide_ptr(&self) -> *const core::ffi::c_void {
        self.wide.as_ptr() as *const core::ffi::c_void
    }
}

/// Warm PATH + direct-path executable cache with pre-encoded OS paths & shebang classification.
pub struct PathCache {
    inner: RwLock<PathCacheInner>,
}

struct PathCacheInner {
    path_hash: u64,
    entries: HashMap<String, Option<ResolvedExe>>,
    direct: HashMap<PathBuf, ResolvedExe>,
}

impl PathCache {
    pub fn new() -> Self {
        Self {
            inner: RwLock::new(PathCacheInner {
                path_hash: 0,
                entries: HashMap::new(),
                direct: HashMap::new(),
            }),
        }
    }

    pub fn clear(&self) {
        if let Ok(mut g) = self.inner.write() {
            g.entries.clear();
            g.direct.clear();
            g.path_hash = 0;
        }
    }

    pub fn invalidate_cmd(&self, cmd: &str) {
        if let Ok(mut g) = self.inner.write() {
            if cfg!(windows) {
                g.entries.remove(&cmd.to_ascii_lowercase());
            } else {
                g.entries.remove(cmd);
            }
        }
    }

    pub fn invalidate_direct(&self, path: &Path) {
        if let Ok(mut g) = self.inner.write() {
            g.direct.remove(path);
        }
    }

    /// Backwards-compatible `PathBuf` resolution.
    pub fn resolve(&self, cmd: &str, path_env: &str) -> Option<PathBuf> {
        let h = crate::hash::wyhash(path_env.as_bytes(), 0x5041_5448);
        self.resolve_fast(cmd, path_env, h)
            .map(|r| (*r.path).clone())
    }

    /// Zero-allocation hit-path resolution with pre-computed `path_hash` + cached shebang/OS path.
    pub fn resolve_fast(&self, cmd: &str, path_env: &str, path_hash: u64) -> Option<ResolvedExe> {
        // Fast read lock without String allocation on cache hit!
        if let Ok(g) = self.inner.read() {
            if g.path_hash == path_hash {
                #[cfg(not(windows))]
                if let Some(cached) = g.entries.get(cmd) {
                    return cached.clone();
                }
                #[cfg(windows)]
                {
                    if !cmd.bytes().any(|b| b.is_ascii_uppercase()) {
                        if let Some(cached) = g.entries.get(cmd) {
                            return cached.clone();
                        }
                    } else if cmd.len() <= 128 {
                        let mut stack = [0u8; 128];
                        for (i, b) in cmd.bytes().enumerate() {
                            stack[i] = b.to_ascii_lowercase();
                        }
                        if let Ok(low) = std::str::from_utf8(&stack[..cmd.len()]) {
                            if let Some(cached) = g.entries.get(low) {
                                return cached.clone();
                            }
                        }
                    } else {
                        let low = cmd.to_ascii_lowercase();
                        if let Some(cached) = g.entries.get(&low) {
                            return cached.clone();
                        }
                    }
                }
            }
        }

        let found = find_executable_in_path(cmd, path_env).and_then(ResolvedExe::from_path);
        let key = if cfg!(windows) {
            cmd.to_ascii_lowercase()
        } else {
            cmd.to_string()
        };
        if let Ok(mut g) = self.inner.write() {
            if g.path_hash != path_hash {
                g.entries.clear();
                g.path_hash = path_hash;
            }
            if g.entries.len() < 4096 {
                g.entries.insert(key, found.clone());
            }
        }
        found
    }

    /// Resolve a direct path containing `/` or `\` (e.g. `/bin/true`, `./script.sh`),
    /// caching native system binaries with 0 syscalls and non-system scripts by `(mtime, size)`.
    pub fn resolve_direct(&self, path: &Path) -> Option<ResolvedExe> {
        if let Ok(g) = self.inner.read() {
            if let Some(cached) = g.direct.get(path) {
                if cached.is_native_bin {
                    return Some(cached.clone());
                }
                if let Ok(m) = std::fs::metadata(path) {
                    if m.is_file() && meta_sig(&m) == cached.sig {
                        return Some(cached.clone());
                    }
                } else {
                    // File disappeared; fall through to refresh/evict
                    drop(g);
                    self.invalidate_direct(path);
                    return None;
                }
            }
        }
        let resolved = ResolvedExe::from_path(path.to_path_buf())?;
        if let Ok(mut g) = self.inner.write() {
            if g.direct.len() < 2048 {
                g.direct.insert(path.to_path_buf(), resolved.clone());
            }
        }
        Some(resolved)
    }
}

impl Default for PathCache {
    fn default() -> Self {
        Self::new()
    }
}

/// Search `path_env` for an executable named `cmd` (handling `PATHEXT` on Windows).
pub fn find_executable_in_path(cmd: &str, path_env: &str) -> Option<PathBuf> {
    if cmd.is_empty() {
        return None;
    }
    if cmd.contains('/') || cmd.contains('\\') {
        let p = PathBuf::from(cmd);
        return is_executable_file(&p).then_some(p);
    }

    let sep = if cfg!(windows) { ';' } else { ':' };
    #[cfg(windows)]
    let exts: Vec<&str> = vec![".exe", ".com", ".cmd", ".bat", ""];
    #[cfg(not(windows))]
    let exts: Vec<&str> = vec![""];

    let has_ext = cfg!(windows) && cmd.rsplit(['/', '\\']).next().unwrap_or(cmd).contains('.');

    for dir in path_env.split(sep) {
        if dir.is_empty() {
            continue;
        }
        let base = Path::new(dir);
        if has_ext {
            let cand = base.join(cmd);
            if is_executable_file(&cand) {
                return Some(cand);
            }
        } else {
            for ext in &exts {
                let cand = if ext.is_empty() {
                    base.join(cmd)
                } else {
                    base.join(format!("{cmd}{ext}"))
                };
                if is_executable_file(&cand) {
                    return Some(cand);
                }
            }
        }
    }
    None
}

fn is_executable_file(p: &Path) -> bool {
    let Ok(m) = std::fs::metadata(p) else {
        return false;
    };
    if !m.is_file() {
        return false;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        (m.permissions().mode() & 0o111) != 0
    }
    #[cfg(windows)]
    {
        true
    }
}

/// RAII handle wrapping an external child process inside a Windows Job Object
/// (`JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`) or Unix process group so timeouts and
/// cancellation ALWAYS kill the entire process tree without leaving orphans.
pub struct ChildTreeGuard {
    pub child: Child,
    #[cfg(windows)]
    job: windows_sys::Win32::Foundation::HANDLE,
}

#[cfg(windows)]
unsafe impl Send for ChildTreeGuard {}

impl ChildTreeGuard {
    /// Spawn `cmd` and bind it into an isolated kill-on-close process tree.
    pub fn spawn(cmd: &mut Command) -> io::Result<Self> {
        #[cfg(unix)]
        {
            use std::os::unix::process::CommandExt;
            unsafe {
                cmd.pre_exec(|| {
                    libc::setpgid(0, 0);
                    Ok(())
                });
            }
            let child = cmd.spawn()?;
            register_unix_bg_pid(child.id() as i32);
            Ok(Self { child })
        }
        #[cfg(windows)]
        {
            use std::os::windows::io::AsRawHandle;
            use windows_sys::Win32::Foundation::{CloseHandle, HANDLE};
            use windows_sys::Win32::System::JobObjects::{
                AssignProcessToJobObject, CreateJobObjectW, JobObjectExtendedLimitInformation,
                SetInformationJobObject, JOBOBJECT_EXTENDED_LIMIT_INFORMATION,
                JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
            };

            let child = cmd.spawn()?;
            assign_root_job(child.as_raw_handle() as *mut std::ffi::c_void);
            let job = unsafe { CreateJobObjectW(std::ptr::null(), std::ptr::null()) };
            if !job.is_null() {
                let mut info: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = unsafe { std::mem::zeroed() };
                info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
                unsafe {
                    SetInformationJobObject(
                        job,
                        JobObjectExtendedLimitInformation,
                        &info as *const _ as *const _,
                        std::mem::size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
                    );
                    if AssignProcessToJobObject(job, child.as_raw_handle() as HANDLE) == 0 {
                        CloseHandle(job);
                        return Ok(Self {
                            child,
                            job: std::ptr::null_mut(),
                        });
                    }
                }
            }
            Ok(Self { child, job })
        }
    }

    /// Immediately terminate the child and all of its descendants.
    pub fn kill_tree(&mut self) {
        #[cfg(windows)]
        {
            use windows_sys::Win32::System::JobObjects::TerminateJobObject;
            if !self.job.is_null() {
                unsafe {
                    TerminateJobObject(self.job, 137);
                }
            }
            let _ = self.child.kill();
        }
        #[cfg(unix)]
        {
            let pid = self.child.id() as libc::pid_t;
            unsafe {
                libc::kill(-pid, libc::SIGKILL);
            }
            let _ = self.child.kill();
            unregister_unix_bg_pid(pid as i32);
        }
    }

    pub fn id(&self) -> u32 {
        self.child.id()
    }

    pub fn try_wait(&mut self) -> io::Result<Option<std::process::ExitStatus>> {
        let res = self.child.try_wait()?;
        #[cfg(unix)]
        if res.is_some() {
            unregister_unix_bg_pid(self.child.id() as i32);
        }
        Ok(res)
    }
}

#[cfg(unix)]
static ROOT_BG_PIDS: OnceLock<std::sync::Mutex<Vec<i32>>> = OnceLock::new();

#[cfg(unix)]
fn register_unix_bg_pid(pid: i32) {
    let mut g = ROOT_BG_PIDS
        .get_or_init(|| std::sync::Mutex::new(Vec::new()))
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    g.push(pid);
}

#[cfg(unix)]
fn unregister_unix_bg_pid(pid: i32) {
    if let Some(m) = ROOT_BG_PIDS.get() {
        let mut g = m.lock().unwrap_or_else(|e| e.into_inner());
        g.retain(|&p| p != pid);
    }
}

/// Process-wide lazy Windows Job Object (`JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`)
/// created only before the first child process is spawned. Assigning every child
/// process guarantees that both `--timeout` (`terminate_root_job`) and parent
/// `taskkill /F` (without `/T`) cleanly terminate the entire descendant tree.
#[cfg(windows)]
static ROOT_JOB: OnceLock<usize> = OnceLock::new();

#[cfg(windows)]
pub fn assign_root_job(h_process: *mut std::ffi::c_void) {
    use windows_sys::Win32::Foundation::{CloseHandle, HANDLE};
    use windows_sys::Win32::System::JobObjects::{
        AssignProcessToJobObject, CreateJobObjectW, JobObjectExtendedLimitInformation,
        SetInformationJobObject, JOBOBJECT_EXTENDED_LIMIT_INFORMATION,
        JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
    };
    let job_addr = *ROOT_JOB.get_or_init(|| unsafe {
        let j = CreateJobObjectW(std::ptr::null(), std::ptr::null());
        if j.is_null() {
            return 0;
        }
        let mut info: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = std::mem::zeroed();
        info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        if SetInformationJobObject(
            j,
            JobObjectExtendedLimitInformation,
            &info as *const _ as *const _,
            std::mem::size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
        ) == 0
        {
            CloseHandle(j);
            return 0;
        }
        j as usize
    });
    if job_addr != 0 {
        unsafe {
            let _ = AssignProcessToJobObject(job_addr as HANDLE, h_process as HANDLE);
        }
    }
}

/// Redirect process OS stdin (`fd 0` / `STD_INPUT_HANDLE`) to `/dev/null` or `NUL`
/// so commands invoked after reading a `--standby` FSH1 frame always observe EOF on stdin.
pub fn redirect_stdin_to_null() {
    #[cfg(unix)]
    unsafe {
        let fd = libc::open(b"/dev/null\0".as_ptr() as *const libc::c_char, libc::O_RDONLY);
        if fd >= 0 {
            let _ = libc::dup2(fd, 0);
            if fd != 0 {
                let _ = libc::close(fd);
            }
        }
    }
    #[cfg(windows)]
    unsafe {
        use windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE;
        use windows_sys::Win32::Storage::FileSystem::{
            CreateFileW, FILE_ATTRIBUTE_NORMAL, FILE_GENERIC_READ, FILE_SHARE_READ,
            FILE_SHARE_WRITE, OPEN_EXISTING,
        };
        use windows_sys::Win32::System::Console::{SetStdHandle, STD_INPUT_HANDLE};
        let nul: [u16; 4] = [b'N' as u16, b'U' as u16, b'L' as u16, 0];
        let h = CreateFileW(
            nul.as_ptr(),
            FILE_GENERIC_READ,
            FILE_SHARE_READ | FILE_SHARE_WRITE,
            std::ptr::null(),
            OPEN_EXISTING,
            FILE_ATTRIBUTE_NORMAL,
            std::ptr::null_mut(),
        );
        if h != INVALID_HANDLE_VALUE && !h.is_null() {
            let _ = SetStdHandle(STD_INPUT_HANDLE, h);
        }
    }
}

/// Immediately terminate all child/descendant processes registered in the root Job Object.
pub fn terminate_root_job() {
    #[cfg(windows)]
    {
        use windows_sys::Win32::Foundation::HANDLE;
        use windows_sys::Win32::System::JobObjects::TerminateJobObject;
        if let Some(&job_addr) = ROOT_JOB.get() {
            if job_addr != 0 {
                unsafe {
                    let _ = TerminateJobObject(job_addr as HANDLE, 124);
                }
            }
        }
    }
    #[cfg(unix)]
    {
        if let Some(m) = ROOT_BG_PIDS.get() {
            let pids = {
                let mut g = m.lock().unwrap_or_else(|e| e.into_inner());
                std::mem::take(&mut *g)
            };
            for pid in pids {
                unsafe {
                    libc::kill(-pid, libc::SIGKILL);
                    libc::kill(pid, libc::SIGKILL);
                }
            }
        }
    }
}

impl Drop for ChildTreeGuard {
    fn drop(&mut self) {
        #[cfg(windows)]
        {
            use windows_sys::Win32::Foundation::CloseHandle;
            if !self.job.is_null() {
                unsafe {
                    CloseHandle(self.job);
                }
                self.job = std::ptr::null_mut();
            }
        }
    }
}

/// Kill an arbitrary PID (and process group if `sig` targets group).
pub fn kill_process_tree(pid: u32, sig: i32) -> io::Result<()> {
    #[cfg(unix)]
    {
        let r = unsafe { libc::kill(pid as libc::pid_t, sig) };
        if r == 0 {
            Ok(())
        } else {
            Err(io::Error::last_os_error())
        }
    }
    #[cfg(windows)]
    {
        use windows_sys::Win32::Foundation::CloseHandle;
        use windows_sys::Win32::System::Threading::{
            OpenProcess, TerminateProcess, PROCESS_TERMINATE,
        };
        let _ = sig;
        let h = unsafe { OpenProcess(PROCESS_TERMINATE, 0, pid) };
        if h.is_null() {
            return Err(io::Error::last_os_error());
        }
        let ok = unsafe { TerminateProcess(h, 137) };
        let err = if ok == 0 {
            Some(io::Error::last_os_error())
        } else {
            None
        };
        unsafe { CloseHandle(h) };
        match err {
            Some(e) => Err(e),
            None => Ok(()),
        }
    }
}

/// Trim idle resident daemon working set back to the OS.
pub fn trim_working_set() {
    #[cfg(windows)]
    unsafe {
        use windows_sys::Win32::System::Memory::SetProcessWorkingSetSizeEx;
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        SetProcessWorkingSetSizeEx(GetCurrentProcess(), usize::MAX, usize::MAX, 0);
    }
}

/// Current process resident working set size in bytes (for `--daemon-status`).
pub fn working_set_bytes() -> u64 {
    #[cfg(windows)]
    unsafe {
        use windows_sys::Win32::System::ProcessStatus::{
            GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS,
        };
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        let mut pmc: PROCESS_MEMORY_COUNTERS = std::mem::zeroed();
        pmc.cb = std::mem::size_of::<PROCESS_MEMORY_COUNTERS>() as u32;
        if GetProcessMemoryInfo(GetCurrentProcess(), &mut pmc, pmc.cb) != 0 {
            return pmc.WorkingSetSize as u64;
        }
        0
    }
    #[cfg(target_os = "linux")]
    {
        if let Ok(s) = std::fs::read_to_string("/proc/self/statm") {
            if let Some(rss_pages) = s.split_whitespace().nth(1).and_then(|v| v.parse::<u64>().ok())
            {
                return rss_pages * 4096;
            }
        }
        0
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        0
    }
}

/// One process entry for `ps`.
#[derive(Clone, Debug)]
pub struct ProcEntry {
    pub pid: u32,
    pub ppid: u32,
    pub name: String,
}

/// Fast OS process list snapshot (`CreateToolhelp32Snapshot` on Windows, `/proc` on Linux).
pub fn list_processes() -> io::Result<Vec<ProcEntry>> {
    let mut out = Vec::new();
    #[cfg(windows)]
    unsafe {
        use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
        use windows_sys::Win32::System::Diagnostics::ToolHelp::{
            CreateToolhelp32Snapshot, Process32FirstW, Process32NextW, PROCESSENTRY32W,
            TH32CS_SNAPPROCESS,
        };
        let snap = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0);
        if snap == INVALID_HANDLE_VALUE {
            return Err(io::Error::last_os_error());
        }
        let mut pe: PROCESSENTRY32W = std::mem::zeroed();
        pe.dwSize = std::mem::size_of::<PROCESSENTRY32W>() as u32;
        let mut name_buf = Vec::new();
        if Process32FirstW(snap, &mut pe) != 0 {
            loop {
                let n = pe
                    .szExeFile
                    .iter()
                    .position(|&c| c == 0)
                    .unwrap_or(pe.szExeFile.len());
                crate::path::wide_to_utf8_into(&pe.szExeFile[..n], &mut name_buf);
                out.push(ProcEntry {
                    pid: pe.th32ProcessID,
                    ppid: pe.th32ParentProcessID,
                    name: String::from_utf8_lossy(&name_buf).into_owned(),
                });
                if Process32NextW(snap, &mut pe) == 0 {
                    break;
                }
            }
        }
        CloseHandle(snap);
    }
    #[cfg(target_os = "linux")]
    {
        if let Ok(rd) = std::fs::read_dir("/proc") {
            for ent in rd.flatten() {
                let fname = ent.file_name();
                let s = fname.to_string_lossy();
                let Ok(pid) = s.parse::<u32>() else {
                    continue;
                };
                if let Ok(stat) = std::fs::read_to_string(ent.path().join("stat")) {
                    if let (Some(l), Some(r)) = (stat.find('('), stat.rfind(')')) {
                        let name = stat[l + 1..r].to_string();
                        let rest = stat[r + 2..].split_whitespace().collect::<Vec<_>>();
                        let ppid = rest.get(1).and_then(|v| v.parse::<u32>().ok()).unwrap_or(0);
                        out.push(ProcEntry { pid, ppid, name });
                    }
                }
            }
        }
    }
    Ok(out)
}
