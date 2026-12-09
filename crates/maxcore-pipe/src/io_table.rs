//! Virtual per-session/per-command FD table (`0..64`) so no builtin or subshell
//! ever touches process-global OS `stdin`/`stdout`/`stderr`.

use std::collections::BTreeMap;
use std::fs::{File, OpenOptions};
use std::io::{self, BufWriter, Read, Stdout, Write};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

static GLOBAL_STDOUT: OnceLock<Mutex<BufWriter<Stdout>>> = OnceLock::new();
static STDOUT_LINE_BUFFERED: AtomicBool = AtomicBool::new(false);

#[inline]
fn global_stdout() -> &'static Mutex<BufWriter<Stdout>> {
    GLOBAL_STDOUT.get_or_init(|| Mutex::new(BufWriter::with_capacity(64 * 1024, io::stdout())))
}

/// Enable line-buffered flushing on `IoWriter::OsStdout` (set when stdout is a live TTY).
#[inline]
pub fn set_stdout_line_buffered(enabled: bool) {
    STDOUT_LINE_BUFFERED.store(enabled, Ordering::Relaxed);
}

/// Flush the global 64 KiB buffered OS stdout (call before exiting or spawning inherited children).
#[inline]
pub fn flush_global_stdout() {
    if let Some(m) = GLOBAL_STDOUT.get() {
        let _ = m.lock().unwrap_or_else(|e| e.into_inner()).flush();
    }
}

use std::time::Duration;

use maxcore_os::{is_virtual_dev, FileMap, VirtualDev};

use crate::capture::BoundedCapture;
use crate::channel::{PipeRx, PipeTx, WaitStatus};
use crate::slab::DataSlab;

/// Abstract readable endpoint for a virtual file descriptor.
pub enum IoReader {
    Empty,
    Memory { data: DataSlab, pos: usize },
    Prefixed {
        head: DataSlab,
        pos: usize,
        rest: Box<IoReader>,
    },
    Pipe(PipeRx),
    File(Arc<Mutex<File>>),
    Shared(Arc<Mutex<IoReader>>),
    Zero,
    Urandom,
    OsStdin,
}

impl IoReader {
    pub fn from_bytes(bytes: Vec<u8>) -> Self {
        Self::Memory {
            data: DataSlab::from_vec(bytes),
            pos: 0,
        }
    }

    pub fn from_slab(slab: DataSlab) -> Self {
        Self::Memory { data: slab, pos: 0 }
    }

    /// Convert this reader into a shared POSIX open-file description (shared cursor)
    /// and return a cloned handle pointing to the same underlying stream.
    pub fn share(&mut self) -> Self {
        match self {
            Self::Empty => Self::Empty,
            Self::Zero => Self::Zero,
            Self::Urandom => Self::Urandom,
            Self::Shared(a) => Self::Shared(Arc::clone(a)),
            _ => {
                let inner = std::mem::replace(self, Self::Empty);
                let arc = Arc::new(Mutex::new(inner));
                *self = Self::Shared(Arc::clone(&arc));
                Self::Shared(arc)
            }
        }
    }

    /// Push unconsumed tail bytes back to the front of this reader so subsequent
    /// commands sharing this FD observe the exact next byte.
    pub fn unread_slab(&mut self, slab: DataSlab) {
        if slab.is_empty() {
            return;
        }
        match self {
            Self::Memory { pos, .. } if slab.len() <= *pos => {
                *pos -= slab.len();
            }
            Self::Prefixed { pos, .. } if slab.len() <= *pos => {
                *pos -= slab.len();
            }
            Self::Pipe(rx) => rx.unread_slab(slab),
            Self::Shared(a) => a
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .unread_slab(slab),
            _ => {
                let prev = std::mem::replace(self, Self::Empty);
                *self = Self::Prefixed {
                    head: slab,
                    pos: 0,
                    rest: Box::new(prev),
                };
            }
        }
    }

    /// True when the underlying source is seekable (regular file / memory / mmap),
    /// matching POSIX `lseek` semantics (e.g., `head` rewinds unconsumed bytes on files
    /// but cannot seek backwards on non-seekable pipes).
    pub fn is_seekable(&self) -> bool {
        match self {
            Self::Memory { .. } | Self::File(_) => true,
            Self::Prefixed { rest, .. } => rest.is_seekable(),
            Self::Shared(a) => a
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .is_seekable(),
            _ => false,
        }
    }

    /// Fast SIMD-accelerated line/delimiter read with exact cursor semantics (zero over-read).
    /// Appends bytes before `delim` into `out` (consuming `delim` if seen).
    /// Returns `(saw_delim, hit_eof)`.
    pub fn read_until_delim(
        &mut self,
        delim: u8,
        max_bytes: Option<usize>,
        out: &mut Vec<u8>,
    ) -> (bool, bool) {
        match self {
            Self::Empty => (false, true),
            Self::Memory { data, pos } => {
                let s = data.as_slice();
                if *pos >= s.len() {
                    return (false, true);
                }
                let avail = &s[*pos..];
                let cap = match max_bytes {
                    Some(lim) => avail.len().min(lim),
                    None => avail.len(),
                };
                let search = &avail[..cap];
                if let Some(rel) = memchr::memchr(delim, search) {
                    out.extend_from_slice(&search[..rel]);
                    *pos += rel + 1;
                    (true, false)
                } else {
                    out.extend_from_slice(search);
                    *pos += cap;
                    let hit_eof = *pos >= s.len() && max_bytes.map_or(true, |lim| cap < lim);
                    (false, hit_eof)
                }
            }
            Self::Prefixed { head, pos, rest } => {
                let mut read_count = 0usize;
                let s = head.as_slice();
                if *pos < s.len() {
                    let avail = &s[*pos..];
                    let cap = match max_bytes {
                        Some(lim) => avail.len().min(lim),
                        None => avail.len(),
                    };
                    let search = &avail[..cap];
                    if let Some(rel) = memchr::memchr(delim, search) {
                        out.extend_from_slice(&search[..rel]);
                        *pos += rel + 1;
                        return (true, false);
                    }
                    out.extend_from_slice(search);
                    *pos += cap;
                    read_count += cap;
                    if let Some(lim) = max_bytes {
                        if read_count >= lim {
                            return (false, false);
                        }
                    }
                }
                let rem_max = max_bytes.map(|lim| lim.saturating_sub(read_count));
                rest.read_until_delim(delim, rem_max, out)
            }
            Self::Pipe(rx) => rx.read_until_delim(delim, max_bytes, out),
            Self::Shared(a) => a
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .read_until_delim(delim, max_bytes, out),
            _ => {
                let mut read_count = 0usize;
                let mut byte = [0u8; 1];
                loop {
                    if let Some(lim) = max_bytes {
                        if read_count >= lim {
                            return (false, false);
                        }
                    }
                    match self.read(&mut byte) {
                        Ok(0) | Err(_) => return (false, true),
                        Ok(_) => {
                            if byte[0] == delim {
                                return (true, false);
                            }
                            out.push(byte[0]);
                            read_count += 1;
                        }
                    }
                }
            }
        }
    }

    /// Wait up to `timeout` for at least 1 byte to be readable without consuming it.
    pub fn wait_readable(&mut self, timeout: Duration) -> WaitStatus {
        match self {
            Self::Empty => WaitStatus::Eof,
            Self::Memory { data, pos } => {
                if *pos < data.len() {
                    WaitStatus::Ready
                } else {
                    WaitStatus::Eof
                }
            }
            Self::Prefixed { head, pos, rest } => {
                if *pos < head.len() {
                    WaitStatus::Ready
                } else {
                    rest.wait_readable(timeout)
                }
            }
            Self::Pipe(rx) => rx.wait_readable(timeout),
            Self::Shared(a) => a
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .wait_readable(timeout),
            Self::Zero | Self::Urandom | Self::File(_) | Self::OsStdin => WaitStatus::Ready,
        }
    }

    pub fn open_path(path: &Path) -> io::Result<Self> {
        let raw = path.to_string_lossy();
        if let Some(dev) = is_virtual_dev(raw.as_bytes()) {
            return match dev {
                VirtualDev::Null => Ok(Self::Empty),
                VirtualDev::Zero => Ok(Self::Zero),
                VirtualDev::Urandom => Ok(Self::Urandom),
                VirtualDev::Stdin => Ok(Self::OsStdin),
                _ => Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "cannot open output device for reading",
                )),
            };
        }
        let file = File::open(path)?;
        if let Ok(Some(map)) = FileMap::from_file(&file, true) {
            return Ok(Self::Memory {
                data: DataSlab::from_map(Arc::new(map)),
                pos: 0,
            });
        }
        Ok(Self::File(Arc::new(Mutex::new(file))))
    }

    /// Receive next zero-copy `DataSlab` (ideal for `cat`, `wc`, `tr`, `grep`, `tee`).
    pub fn next_slab(&mut self) -> io::Result<Option<DataSlab>> {
        match self {
            Self::Empty => Ok(None),
            Self::Memory { data, pos } => {
                if *pos >= data.len() {
                    Ok(None)
                } else {
                    let out = data.subslice(*pos, data.len());
                    *pos = data.len();
                    Ok(Some(out))
                }
            }
            Self::Prefixed { head, pos, rest } => {
                if *pos < head.len() {
                    let out = head.subslice(*pos, head.len());
                    *pos = head.len();
                    Ok(Some(out))
                } else {
                    rest.next_slab()
                }
            }
            Self::Shared(a) => a.lock().unwrap_or_else(|e| e.into_inner()).next_slab(),
            Self::Pipe(rx) => Ok(rx.recv_slab()),
            Self::Zero => {
                static ZERO_PAGE: [u8; 65536] = [0u8; 65536];
                Ok(Some(DataSlab::Static(&ZERO_PAGE)))
            }
            Self::Urandom => {
                let mut buf = vec![0u8; 65536];
                fill_random(&mut buf);
                Ok(Some(DataSlab::from_vec(buf)))
            }
            Self::File(f) => {
                let mut buf = vec![0u8; 256 * 1024];
                let mut g = f.lock().unwrap_or_else(|e| e.into_inner());
                let n = g.read(&mut buf)?;
                if n == 0 {
                    Ok(None)
                } else {
                    buf.truncate(n);
                    Ok(Some(DataSlab::from_vec(buf)))
                }
            }
            Self::OsStdin => {
                let mut buf = vec![0u8; 64 * 1024];
                let n = io::stdin().read(&mut buf)?;
                if n == 0 {
                    Ok(None)
                } else {
                    buf.truncate(n);
                    Ok(Some(DataSlab::from_vec(buf)))
                }
            }
        }
    }

    /// Close reader early to notify upstream pipe producers (`| head`).
    pub fn close_early(&mut self) {
        match self {
            Self::Pipe(rx) => rx.close_early(),
            Self::Prefixed { rest, .. } => rest.close_early(),
            Self::Shared(a) => a.lock().unwrap_or_else(|e| e.into_inner()).close_early(),
            _ => {}
        }
    }

    /// Read all remaining bytes into a `DataSlab` (zero-copy when already `Memory`/`Mapped`!).
    pub fn read_all_slab(&mut self) -> io::Result<DataSlab> {
        match self {
            Self::Empty => Ok(DataSlab::Static(b"")),
            Self::Memory { data, pos } => {
                let out = data.subslice(*pos, data.len());
                *pos = data.len();
                Ok(out)
            }
            Self::Shared(a) => a.lock().unwrap_or_else(|e| e.into_inner()).read_all_slab(),
            _ => {
                let mut all = Vec::new();
                while let Some(slab) = self.next_slab()? {
                    all.extend_from_slice(slab.as_slice());
                }
                Ok(DataSlab::from_vec(all))
            }
        }
    }
}

impl Read for IoReader {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        match self {
            Self::Empty => Ok(0),
            Self::Memory { data, pos } => {
                let s = data.as_slice();
                if *pos >= s.len() {
                    return Ok(0);
                }
                let n = (s.len() - *pos).min(buf.len());
                buf[..n].copy_from_slice(&s[*pos..*pos + n]);
                *pos += n;
                Ok(n)
            }
            Self::Prefixed { head, pos, rest } => {
                let s = head.as_slice();
                if *pos < s.len() {
                    let n = (s.len() - *pos).min(buf.len());
                    buf[..n].copy_from_slice(&s[*pos..*pos + n]);
                    *pos += n;
                    Ok(n)
                } else {
                    rest.read(buf)
                }
            }
            Self::Shared(a) => a.lock().unwrap_or_else(|e| e.into_inner()).read(buf),
            Self::Pipe(rx) => rx.read(buf),
            Self::File(f) => f.lock().unwrap_or_else(|e| e.into_inner()).read(buf),
            Self::Zero => {
                buf.fill(0);
                Ok(buf.len())
            }
            Self::Urandom => {
                fill_random(buf);
                Ok(buf.len())
            }
            Self::OsStdin => io::stdin().read(buf),
        }
    }
}

/// Abstract writable endpoint for a virtual file descriptor.
#[derive(Clone)]
pub enum IoWriter {
    Null,
    Buffer(Arc<Mutex<Vec<u8>>>),
    Bounded(Arc<Mutex<BoundedCapture>>),
    Pipe(PipeTx),
    File(Arc<Mutex<File>>),
    OsStdout,
    OsStderr,
}

impl IoWriter {
    pub fn open_path(path: &Path, append: bool) -> io::Result<Self> {
        let raw = path.to_string_lossy();
        if let Some(dev) = is_virtual_dev(raw.as_bytes()) {
            return match dev {
                VirtualDev::Null => Ok(Self::Null),
                VirtualDev::Stdout => Ok(Self::OsStdout),
                VirtualDev::Stderr => Ok(Self::OsStderr),
                _ => Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "cannot open input device for writing",
                )),
            };
        }
        let mut opts = OpenOptions::new();
        opts.create(true).write(true);
        if append {
            opts.append(true);
        } else {
            opts.truncate(true);
        }
        let f = opts.open(path)?;
        Ok(Self::File(Arc::new(Mutex::new(f))))
    }

    /// Write a `DataSlab` zero-copy when targeting `Pipe` or `Null`.
    pub fn write_slab(&mut self, slab: DataSlab) -> io::Result<()> {
        if slab.is_empty() {
            return Ok(());
        }
        match self {
            Self::Null => Ok(()),
            Self::Pipe(tx) => tx.send_slab(slab),
            other => other.write_all(slab.as_slice()),
        }
    }

    pub fn write_str(&mut self, s: &str) -> io::Result<()> {
        self.write_all(s.as_bytes())
    }

    /// True if two writers refer to the exact same underlying sink (e.g. `2>&1`).
    #[inline]
    pub fn same_sink(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Buffer(a), Self::Buffer(b)) => Arc::ptr_eq(a, b),
            (Self::Bounded(a), Self::Bounded(b)) => Arc::ptr_eq(a, b),
            (Self::File(a), Self::File(b)) => Arc::ptr_eq(a, b),
            (Self::Null, Self::Null) => true,
            (Self::OsStdout, Self::OsStdout) => true,
            (Self::OsStderr, Self::OsStderr) => true,
            _ => false,
        }
    }
}

impl Write for IoWriter {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        if buf.is_empty() {
            return Ok(0);
        }
        match self {
            Self::Null => Ok(buf.len()),
            Self::Buffer(b) => {
                b.lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .extend_from_slice(buf);
                Ok(buf.len())
            }
            Self::Bounded(cap) => {
                cap.lock().unwrap_or_else(|e| e.into_inner()).push(buf);
                Ok(buf.len())
            }
            Self::Pipe(tx) => {
                tx.send_bytes(buf)?;
                Ok(buf.len())
            }
            Self::File(f) => f.lock().unwrap_or_else(|e| e.into_inner()).write(buf),
            Self::OsStdout => {
                let mut g = global_stdout().lock().unwrap_or_else(|e| e.into_inner());
                let n = g.write(buf)?;
                if STDOUT_LINE_BUFFERED.load(Ordering::Relaxed) && buf[..n].contains(&b'\n') {
                    let _ = g.flush();
                }
                Ok(n)
            }
            Self::OsStderr => io::stderr().write(buf),
        }
    }

    fn flush(&mut self) -> io::Result<()> {
        match self {
            Self::File(f) => f.lock().unwrap_or_else(|e| e.into_inner()).flush(),
            Self::OsStdout => global_stdout()
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .flush(),
            Self::OsStderr => io::stderr().flush(),
            _ => Ok(()),
        }
    }
}

/// Complete virtual FD set for one command execution (`stdin`, `stdout`, `stderr`, plus extra FDs `3..64`).
pub struct IoTable {
    pub stdin: IoReader,
    pub stdout: IoWriter,
    pub stderr: IoWriter,
    pub extra_out: BTreeMap<u32, IoWriter>,
    pub extra_in: BTreeMap<u32, IoReader>,
}

impl IoTable {
    pub fn new(stdin: IoReader, stdout: IoWriter, stderr: IoWriter) -> Self {
        Self {
            stdin,
            stdout,
            stderr,
            extra_out: BTreeMap::new(),
            extra_in: BTreeMap::new(),
        }
    }

    pub fn share_extra_in(&mut self) -> BTreeMap<u32, IoReader> {
        let mut out = BTreeMap::new();
        for (&fd, r) in self.extra_in.iter_mut() {
            out.insert(fd, r.share());
        }
        out
    }

    pub fn share_fd_in(&mut self, fd: u32) -> IoReader {
        if fd == 0 {
            self.stdin.share()
        } else if let Some(r) = self.extra_in.get_mut(&fd) {
            r.share()
        } else {
            IoReader::Empty
        }
    }

    pub fn set_fd_in(&mut self, fd: u32, r: IoReader) {
        if fd == 0 {
            self.stdin = r;
        } else {
            self.extra_in.insert(fd, r);
        }
    }

    pub fn close_fd_in(&mut self, fd: u32) {
        if fd == 0 {
            self.stdin = IoReader::Empty;
        } else {
            self.extra_in.remove(&fd);
        }
    }

    pub fn fd_in_mut(&mut self, fd: u32) -> Option<&mut IoReader> {
        if fd == 0 {
            Some(&mut self.stdin)
        } else {
            self.extra_in.get_mut(&fd)
        }
    }

    pub fn inherit_os() -> Self {
        Self {
            stdin: IoReader::OsStdin,
            stdout: IoWriter::OsStdout,
            stderr: IoWriter::OsStderr,
            extra_out: BTreeMap::new(),
            extra_in: BTreeMap::new(),
        }
    }

    pub fn captured(stdin: IoReader) -> (Self, Arc<Mutex<Vec<u8>>>, Arc<Mutex<Vec<u8>>>) {
        let out = Arc::new(Mutex::new(Vec::new()));
        let err = Arc::new(Mutex::new(Vec::new()));
        let io = Self {
            stdin,
            stdout: IoWriter::Buffer(Arc::clone(&out)),
            stderr: IoWriter::Buffer(Arc::clone(&err)),
            extra_out: BTreeMap::new(),
            extra_in: BTreeMap::new(),
        };
        (io, out, err)
    }

    pub fn bounded_captured(
        stdin: IoReader,
        max_out_bytes: usize,
        max_err_bytes: usize,
    ) -> (
        Self,
        Arc<Mutex<BoundedCapture>>,
        Arc<Mutex<BoundedCapture>>,
    ) {
        let out = Arc::new(Mutex::new(BoundedCapture::new(max_out_bytes)));
        let err = Arc::new(Mutex::new(BoundedCapture::new(max_err_bytes)));
        let io = Self {
            stdin,
            stdout: IoWriter::Bounded(Arc::clone(&out)),
            stderr: IoWriter::Bounded(Arc::clone(&err)),
            extra_out: BTreeMap::new(),
            extra_in: BTreeMap::new(),
        };
        (io, out, err)
    }
}

/// Fast non-crypto pseudo-random byte filler for `/dev/urandom` fallback (seeded from OS clock/PID).
fn fill_random(buf: &mut [u8]) {
    use std::sync::atomic::{AtomicU64, Ordering};
    static SEED: AtomicU64 = AtomicU64::new(0x9e37_79b9_7f4a_7c15);
    let mut s = SEED.fetch_add(0xbf58_476d_1ce4_e5b9, Ordering::Relaxed)
        ^ (std::process::id() as u64);
    for chunk in buf.chunks_mut(8) {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        let v = s.wrapping_mul(0x2545_f491_4f6c_dd1d).to_le_bytes();
        chunk.copy_from_slice(&v[..chunk.len()]);
    }
}
