//! Native OS IPC transport:
//! - Windows: Per-user, per-elevation Named Pipe (`\\.\pipe\maxsh-<USER>-<ELEV>-<VER>`)
//!   with 64 KiB kernel buffers for sub-200us round-trip latency and strict user isolation.
//! - Unix: Local Unix domain socket (`/tmp/maxsh-<UID>-<VER>.sock`) for full testing on WSL/Linux.

use std::io::{self, Read, Write};

/// Compute a deterministic, version-and-privilege-isolated IPC endpoint name.
pub fn daemon_endpoint_name() -> String {
    let ver = env!("CARGO_PKG_VERSION").replace('.', "_");
    #[cfg(windows)]
    {
        let user = std::env::var("USERNAME")
            .unwrap_or_else(|_| "user".to_string())
            .chars()
            .filter(|c| c.is_ascii_alphanumeric() || *c == '_')
            .collect::<String>();
        let elev = if is_elevated_windows() { "A" } else { "U" };
        format!(r"\\.\pipe\maxsh-{user}-{elev}-{ver}")
    }
    #[cfg(unix)]
    {
        let uid = unsafe { libc::geteuid() };
        format!("/tmp/maxsh-{uid}-{ver}.sock")
    }
}

#[cfg(windows)]
fn is_elevated_windows() -> bool {
    use windows_sys::Win32::Foundation::{CloseHandle, HANDLE};
    use windows_sys::Win32::Security::{
        GetTokenInformation, TokenElevation, TOKEN_ELEVATION, TOKEN_QUERY,
    };
    use windows_sys::Win32::System::Threading::{GetCurrentProcess, OpenProcessToken};

    unsafe {
        let mut token: HANDLE = std::ptr::null_mut();
        if OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &mut token) == 0 {
            return false;
        }
        let mut elev = TOKEN_ELEVATION { TokenIsElevated: 0 };
        let mut ret_len = 0u32;
        let ok = GetTokenInformation(
            token,
            TokenElevation,
            &mut elev as *mut _ as *mut _,
            std::mem::size_of::<TOKEN_ELEVATION>() as u32,
            &mut ret_len,
        );
        CloseHandle(token);
        ok != 0 && elev.TokenIsElevated != 0
    }
}

// ────────────────────────────────────────────────────────────────────────────
// Cross-platform stream abstraction (Named Pipe handle on Windows, UnixStream on Unix)
// ────────────────────────────────────────────────────────────────────────────

#[cfg(unix)]
pub struct IpcStream(std::os::unix::net::UnixStream);

#[cfg(unix)]
impl IpcStream {
    pub fn connect(endpoint: &str) -> io::Result<Self> {
        Ok(Self(std::os::unix::net::UnixStream::connect(endpoint)?))
    }
}

#[cfg(unix)]
impl Read for IpcStream {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        self.0.read(buf)
    }
}

#[cfg(unix)]
impl Write for IpcStream {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.0.write(buf)
    }
    fn flush(&mut self) -> io::Result<()> {
        self.0.flush()
    }
}

#[cfg(unix)]
pub struct IpcListener {
    listener: std::os::unix::net::UnixListener,
    path: String,
}

#[cfg(unix)]
impl IpcListener {
    pub fn bind(endpoint: &str) -> io::Result<Self> {
        let _ = std::fs::remove_file(endpoint);
        let listener = std::os::unix::net::UnixListener::bind(endpoint)?;
        Ok(Self {
            listener,
            path: endpoint.to_string(),
        })
    }

    pub fn accept(&self) -> io::Result<IpcStream> {
        let (stream, _) = self.listener.accept()?;
        Ok(IpcStream(stream))
    }
}

#[cfg(unix)]
impl Drop for IpcListener {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

#[cfg(windows)]
pub struct IpcStream {
    handle: windows_sys::Win32::Foundation::HANDLE,
    is_server: bool,
}

#[cfg(windows)]
unsafe impl Send for IpcStream {}

#[cfg(windows)]
impl IpcStream {
    pub fn connect(endpoint: &str) -> io::Result<Self> {
        use windows_sys::Win32::Foundation::{
            ERROR_PIPE_BUSY, GENERIC_READ, GENERIC_WRITE, INVALID_HANDLE_VALUE,
        };
        use windows_sys::Win32::Storage::FileSystem::{CreateFileW, OPEN_EXISTING};
        use windows_sys::Win32::System::Pipes::WaitNamedPipeW;

        let mut wide = Vec::new();
        maxcore_os::path::utf8_to_wide_into(endpoint, &mut wide, false);

        for _ in 0..8 {
            let h = unsafe {
                CreateFileW(
                    wide.as_ptr(),
                    GENERIC_READ | GENERIC_WRITE,
                    0,
                    std::ptr::null(),
                    OPEN_EXISTING,
                    0,
                    std::ptr::null_mut(),
                )
            };
            if h != INVALID_HANDLE_VALUE && !h.is_null() {
                return Ok(Self {
                    handle: h,
                    is_server: false,
                });
            }
            let err = io::Error::last_os_error();
            if err.raw_os_error() == Some(ERROR_PIPE_BUSY as i32) {
                unsafe {
                    WaitNamedPipeW(wide.as_ptr(), 50);
                }
                continue;
            }
            return Err(err);
        }
        Err(io::Error::new(io::ErrorKind::TimedOut, "named pipe busy"))
    }
}

#[cfg(windows)]
impl Read for IpcStream {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        use windows_sys::Win32::Foundation::ERROR_BROKEN_PIPE;
        use windows_sys::Win32::Storage::FileSystem::ReadFile;

        let mut read_bytes = 0u32;
        let ok = unsafe {
            ReadFile(
                self.handle,
                buf.as_mut_ptr(),
                buf.len().min(u32::MAX as usize) as u32,
                &mut read_bytes,
                std::ptr::null_mut(),
            )
        };
        if ok == 0 {
            let err = io::Error::last_os_error();
            if err.raw_os_error() == Some(ERROR_BROKEN_PIPE as i32) {
                return Ok(0);
            }
            return Err(err);
        }
        Ok(read_bytes as usize)
    }
}

#[cfg(windows)]
impl Write for IpcStream {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        use windows_sys::Win32::Storage::FileSystem::WriteFile;

        let mut written = 0u32;
        let ok = unsafe {
            WriteFile(
                self.handle,
                buf.as_ptr(),
                buf.len().min(u32::MAX as usize) as u32,
                &mut written,
                std::ptr::null_mut(),
            )
        };
        if ok == 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(written as usize)
    }

    fn flush(&mut self) -> io::Result<()> {
        use windows_sys::Win32::Storage::FileSystem::FlushFileBuffers;
        unsafe {
            FlushFileBuffers(self.handle);
        }
        Ok(())
    }
}

#[cfg(windows)]
impl Drop for IpcStream {
    fn drop(&mut self) {
        use windows_sys::Win32::Foundation::CloseHandle;
        use windows_sys::Win32::Storage::FileSystem::FlushFileBuffers;
        use windows_sys::Win32::System::Pipes::DisconnectNamedPipe;
        unsafe {
            if self.is_server {
                FlushFileBuffers(self.handle);
                DisconnectNamedPipe(self.handle);
            }
            CloseHandle(self.handle);
        }
    }
}

#[cfg(windows)]
pub struct IpcListener {
    wide_name: Vec<u16>,
}

#[cfg(windows)]
impl IpcListener {
    pub fn bind(endpoint: &str) -> io::Result<Self> {
        let mut wide_name = Vec::new();
        maxcore_os::path::utf8_to_wide_into(endpoint, &mut wide_name, false);
        Ok(Self { wide_name })
    }

    pub fn accept(&self) -> io::Result<IpcStream> {
        use windows_sys::Win32::Foundation::{ERROR_PIPE_CONNECTED, INVALID_HANDLE_VALUE};
        use windows_sys::Win32::Storage::FileSystem::PIPE_ACCESS_DUPLEX;
        use windows_sys::Win32::System::Pipes::{
            ConnectNamedPipe, CreateNamedPipeW, PIPE_READMODE_BYTE, PIPE_REJECT_REMOTE_CLIENTS,
            PIPE_TYPE_BYTE, PIPE_UNLIMITED_INSTANCES, PIPE_WAIT,
        };

        let h = unsafe {
            CreateNamedPipeW(
                self.wide_name.as_ptr(),
                PIPE_ACCESS_DUPLEX,
                PIPE_TYPE_BYTE | PIPE_READMODE_BYTE | PIPE_WAIT | PIPE_REJECT_REMOTE_CLIENTS,
                PIPE_UNLIMITED_INSTANCES,
                65536,
                65536,
                0,
                std::ptr::null(),
            )
        };
        if h == INVALID_HANDLE_VALUE || h.is_null() {
            return Err(io::Error::last_os_error());
        }
        let connected = unsafe { ConnectNamedPipe(h, std::ptr::null_mut()) };
        if connected == 0 {
            let err = io::Error::last_os_error();
            if err.raw_os_error() != Some(ERROR_PIPE_CONNECTED as i32) {
                unsafe { windows_sys::Win32::Foundation::CloseHandle(h) };
                return Err(err);
            }
        }
        Ok(IpcStream {
            handle: h,
            is_server: true,
        })
    }
}
