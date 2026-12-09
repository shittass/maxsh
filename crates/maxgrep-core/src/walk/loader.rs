//! File loading, memory-mapped I/O with adaptive read-ahead, and heap-hold ceilings.

use std::io::{self, Read};

use crate::budget;
use crate::decompress::{self, transformed};
#[cfg(any(unix, windows))]
use crate::decompress::{bom_encoding, strip_bom};

#[cfg(windows)]
use super::path::is_dir;
use super::path::{metadata, open_file};
use super::pool::max_threads;

/// Threshold above which a file is mapped instead of read into heap memory.
pub fn mmap_floor(base: u64, mmap: bool) -> u64 {
    if mmap {
        base
    } else {
        u64::MAX
    }
}

/// `--encoding`: how raw file bytes become searchable text.
#[derive(Clone, Copy)]
pub enum Encoding {
    /// Raw bytes without decoding.
    Bytes,
    /// Inspect BOM if present, otherwise raw bytes.
    Auto,
    /// Decode explicitly using the named `encoding_rs` decoder.
    Named(&'static encoding_rs::Encoding),
}

// ────────────────────────────────────────────────────────────────────────────
// Unix memory mapping + cold-file windowed read-ahead
// ────────────────────────────────────────────────────────────────────────────

#[cfg(unix)]
pub(super) struct Map {
    pub(super) ptr: *mut libc::c_void,
    pub(super) len: usize,
}

// SAFETY: `Map` owns an immutable (`PROT_READ`, `MAP_PRIVATE`) kernel mapping
// that is unmapped exclusively on `Drop`; no mutable aliasing is possible.
#[cfg(unix)]
unsafe impl Send for Map {}
#[cfg(unix)]
unsafe impl Sync for Map {}

#[cfg(unix)]
const READAHEAD_MIN: usize = 8 << 20;
#[cfg(unix)]
const READAHEAD_WINDOW: usize = 2 << 20;
#[cfg(unix)]
const READAHEAD_PROBE: usize = 1 << 20;

#[cfg(unix)]
fn request_readahead(fd: i32, ptr: *mut libc::c_void, len: usize) {
    if len < READAHEAD_MIN {
        return;
    }
    let probe = READAHEAD_PROBE.min(len);
    let mut residency = vec![0u8; probe.div_ceil(4096)];
    let warm = unsafe { libc::mincore(ptr, probe, residency.as_mut_ptr()) } == 0
        && residency.iter().all(|page| page & 1 == 1);
    if warm {
        return;
    }
    let mut off = 0usize;
    while off < len {
        let n = READAHEAD_WINDOW.min(len - off);
        unsafe {
            libc::posix_fadvise(
                fd,
                off as libc::off_t,
                n as libc::off_t,
                libc::POSIX_FADV_WILLNEED,
            );
        }
        off += n;
    }
}

#[cfg(unix)]
impl Map {
    pub(super) unsafe fn new(fd: i32, len: usize) -> Option<Map> {
        if len == 0 {
            return None;
        }
        let p = libc::mmap(
            std::ptr::null_mut(),
            len,
            libc::PROT_READ,
            libc::MAP_PRIVATE,
            fd,
            0,
        );
        if p == libc::MAP_FAILED {
            return None;
        }
        libc::madvise(p, len, libc::MADV_SEQUENTIAL);
        if budget::allow_readahead() {
            request_readahead(fd, p, len);
        }
        Some(Map { ptr: p, len })
    }

    #[inline]
    pub(super) fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr as *const u8, self.len) }
    }
}

#[cfg(unix)]
impl Drop for Map {
    fn drop(&mut self) {
        unsafe {
            libc::munmap(self.ptr, self.len);
        }
    }
}

// ────────────────────────────────────────────────────────────────────────────
// Compression detection and heap-hold ceilings
// ────────────────────────────────────────────────────────────────────────────

pub(super) fn compression_of(path: &[u8]) -> Option<decompress::Compression> {
    let name = match path.iter().rposition(|&b| b == b'/' || b == b'\\') {
        Some(i) => &path[i + 1..],
        None => path,
    };
    let dot = name.iter().rposition(|&b| b == b'.')?;
    match &name[dot..] {
        b".gz" | b".tgz" => Some(decompress::Compression::Gzip),
        b".bz2" => Some(decompress::Compression::Unsupported("bzip2")),
        b".xz" => Some(decompress::Compression::Unsupported("xz")),
        b".lz4" => Some(decompress::Compression::Unsupported("lz4")),
        b".zst" => Some(decompress::Compression::Unsupported("zstd")),
        b".br" => Some(decompress::Compression::Unsupported("brotli")),
        b".Z" => Some(decompress::Compression::Unsupported("compress")),
        _ => None,
    }
}

pub(super) fn hold_ceiling() -> u64 {
    let b = budget::heap() as u64;
    let c = budget::limit();
    match (b, c) {
        (0, 0) => 0,
        (0, c) => c,
        (b, 0) => b,
        (b, c) => b.min(c),
    }
}

pub(super) fn over_hold(size: u64) -> bool {
    let ceiling = hold_ceiling();
    ceiling != 0 && size > ceiling / 2
}

fn hold_window() -> u64 {
    (hold_ceiling() / 2 / max_threads().max(1) as u64).max(1 << 20)
}

/// Whether a file's heap-hold budget is checked against the whole run (lone
/// operand) or one worker's share (concurrent tree walk).
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum BudgetScope {
    WholeRun,
    PerWorker,
}

fn refused(r: decompress::Refused) -> LoadErr {
    match r {
        decompress::Refused::Io(e) => LoadErr::Io(e),
        other => LoadErr::Io(io::Error::new(
            io::ErrorKind::InvalidInput,
            other.to_string(),
        )),
    }
}

// ────────────────────────────────────────────────────────────────────────────
// Reusable file loader
// ────────────────────────────────────────────────────────────────────────────

#[derive(Clone, Copy)]
enum Known {
    File,
    Sized(u64),
}

pub enum LoadErr {
    Dir,
    Io(io::Error),
}

pub struct Loader {
    buf: Vec<u8>,
    text: Vec<u8>,
    pub(super) encoding: Encoding,
    zip: bool,
    #[cfg(unix)]
    map: Option<Map>,
    #[cfg(windows)]
    map: Option<maxcore_os::FileMap>,
    #[cfg_attr(not(any(unix, windows)), allow(dead_code))]
    mmap_min: u64,
    known: Option<Known>,
    notes: decompress::Notes,
}

/// Default scratch buffer retention ceiling per worker under relaxed memory
/// pressure. Live retention adapts downward via `budget::retain_cap()` when
/// system memory tightens.
#[cfg(test)]
pub(super) const RETAIN_CAP: usize = 64 * 1024;

#[inline]
pub(super) fn retain_cap() -> usize {
    budget::retain_cap()
}

impl Loader {
    pub fn new(mmap_min: u64, encoding: Encoding, zip: bool) -> Self {
        Loader {
            buf: Vec::new(),
            text: Vec::new(),
            encoding,
            zip,
            #[cfg(any(unix, windows))]
            map: None,
            mmap_min,
            known: None,
            notes: decompress::Notes::default(),
        }
    }

    /// Drop any active file mapping so large mmaps are not retained idle in a
    /// worker slot between batches or while waiting on other work.
    #[inline]
    pub(super) fn release_map(&mut self) {
        #[cfg(any(unix, windows))]
        {
            self.map = None;
        }
    }

    /// Release oversized scratch buffers left behind by an unusually large file
    /// once its borrowed slice is no longer live.
    fn trim_scratch(&mut self) {
        let cap = retain_cap();
        if self.buf.capacity() > cap {
            self.buf = Vec::new();
        }
        if self.text.capacity() > cap {
            self.text = Vec::new();
        }
    }

    pub(super) fn set_known(&mut self, len: Option<u64>) {
        self.known = Some(match len {
            Some(n) => Known::Sized(n),
            None => Known::File,
        });
    }

    pub fn is_gzip(&self, path: &[u8]) -> bool {
        self.zip && matches!(compression_of(path), Some(decompress::Compression::Gzip))
    }

    pub(super) fn decoding(&self) -> bool {
        matches!(self.encoding, Encoding::Named(_))
    }

    pub(super) fn take_notes(&mut self) -> decompress::Notes {
        std::mem::take(&mut self.notes)
    }

    #[inline]
    fn holds_files(&self) -> bool {
        #[cfg(any(unix, windows))]
        {
            self.mmap_min == u64::MAX
        }
        #[cfg(not(any(unix, windows)))]
        {
            true
        }
    }

    fn measured_size(&self, path: &[u8]) -> Option<u64> {
        match self.known {
            Some(Known::Sized(n)) => Some(n),
            _ => metadata(path).ok().map(|m| m.len()),
        }
    }

    /// Whether `path` must be streamed in windows under `scope` instead of loaded
    /// whole into heap memory or mapped into a tight memory budget.
    pub(super) fn needs_windowed(&self, path: &[u8], scope: BudgetScope) -> bool {
        let holds = self.holds_files();
        let pressure = budget::pressure();
        // Fast path on Unix with mmap enabled under Relaxed pressure: skip an
        // extra stat() on every tiny file during recursive walks.
        if !holds
            && matches!(scope, BudgetScope::PerWorker)
            && pressure == budget::Pressure::Relaxed
        {
            return false;
        }
        let Some(size) = self.measured_size(path) else {
            return false;
        };
        if !holds {
            return size >= self.mmap_min && !budget::allow_mmap(size);
        }
        match scope {
            BudgetScope::WholeRun => over_hold(size),
            BudgetScope::PerWorker => over_hold(size) || size > hold_window(),
        }
    }

    #[cfg(any(unix, windows))]
    fn transforms(&self, raw: &[u8], zip: bool) -> bool {
        if zip {
            return true;
        }
        match self.encoding {
            Encoding::Bytes => false,
            Encoding::Auto => bom_encoding(raw).is_some(),
            Encoding::Named(_) => true,
        }
    }

    /// Load one file into either a zero-copy mmap or a reused heap buffer.
    /// Returned slice remains valid until the next `load` call.
    pub fn load(&mut self, path: &[u8]) -> Result<&[u8], LoadErr> {
        match self.load_checked(path, false)? {
            Some(slice) => Ok(slice),
            None => unreachable!("load_checked(false) never skips binary"),
        }
    }

    /// Load one file; when `skip_binary` is true and a large file (`>= 64 KiB`)
    /// begins with a NUL byte (without gzip or UTF-16 BOM), returns `Ok(None)`
    /// via a 4 KiB stack probe before ever mapping or allocating the whole file.
    pub(super) fn load_checked(
        &mut self,
        path: &[u8],
        skip_binary: bool,
    ) -> Result<Option<&[u8]>, LoadErr> {
        #[cfg(any(unix, windows))]
        {
            self.map = None;
        }
        self.trim_scratch();
        self.notes = decompress::Notes::default();
        let known = self.known.take();
        let mut f = match open_file(path) {
            Ok(f) => f,
            Err(e) => {
                // On Windows, opening a directory without FILE_FLAG_BACKUP_SEMANTICS
                // returns PermissionDenied; check `is_dir` only on the cold error path.
                #[cfg(windows)]
                if known.is_none() && e.kind() == io::ErrorKind::PermissionDenied && is_dir(path) {
                    return Err(LoadErr::Dir);
                }
                return Err(LoadErr::Io(e));
            }
        };
        let size = match known {
            Some(Known::Sized(n)) => n,
            _ => {
                let md = f.metadata().map_err(LoadErr::Io)?;
                if md.is_dir() {
                    return Err(LoadErr::Dir);
                }
                if !md.is_file() {
                    return Err(LoadErr::Io(io::Error::new(
                        io::ErrorKind::InvalidInput,
                        "not a regular file",
                    )));
                }
                md.len()
            }
        };
        let zip = if self.zip { compression_of(path) } else { None };
        // Early stack-only binary precheck for large walked files (`>= 64 KiB`):
        // skips binary archives/objects/media before mmap, readahead, or multi-MiB
        // heap allocation. Only applies when no explicit decoder or gzip wrapper
        // transforms raw bytes first, and never skips UTF-16 BOM text.
        #[cfg(unix)]
        if skip_binary
            && size >= (64 << 10)
            && zip.is_none()
            && !matches!(self.encoding, Encoding::Named(_))
        {
            use std::os::unix::io::AsRawFd;
            let mut probe = [0u8; 4096];
            let rc = unsafe {
                libc::pread(
                    f.as_raw_fd(),
                    probe.as_mut_ptr() as *mut libc::c_void,
                    probe.len(),
                    0,
                )
            };
            if rc > 0 {
                let head = &probe[..rc as usize];
                if memchr::memchr(0, head).is_some()
                    && (!matches!(self.encoding, Encoding::Auto) || bom_encoding(head).is_none())
                {
                    return Ok(None);
                }
            }
        }
        #[cfg(not(unix))]
        let _ = skip_binary;
        #[cfg(unix)]
        {
            if size >= self.mmap_min && (budget::allow_mmap(size) || over_hold(size)) {
                use std::os::unix::io::AsRawFd;
                if let Some(m) = unsafe { Map::new(f.as_raw_fd(), size as usize) } {
                    self.map = Some(m);
                    let src = self.map.as_ref().unwrap().as_slice();
                    if !self.transforms(src, zip.is_some()) {
                        return Ok(Some(strip_bom(src)));
                    }
                    return transformed(
                        &mut self.text,
                        self.encoding,
                        zip,
                        src,
                        budget::heap(),
                        &mut self.notes,
                    )
                    .map(Some)
                    .map_err(refused);
                }
            }
        }
        #[cfg(windows)]
        {
            if size >= self.mmap_min && size > 0 && (budget::allow_mmap(size) || over_hold(size)) {
                use std::os::windows::io::AsRawHandle;
                if let Ok(len) = usize::try_from(size) {
                    // Pass `sequential = false` so `PrefetchVirtualMemory` does not stall
                    // single-threaded for 64 MiB before parallel chunk workers start scanning.
                    if let Ok(m) = unsafe {
                        maxcore_os::FileMap::from_raw_handle(f.as_raw_handle(), len, false)
                    } {
                        self.map = Some(m);
                        let src = self.map.as_ref().unwrap().as_slice();
                        if !self.transforms(src, zip.is_some()) {
                            return Ok(Some(strip_bom(src)));
                        }
                        return transformed(
                            &mut self.text,
                            self.encoding,
                            zip,
                            src,
                            budget::heap(),
                            &mut self.notes,
                        )
                        .map(Some)
                        .map_err(refused);
                    }
                }
            }
        }
        if over_hold(size) {
            return Err(refused(decompress::Refused::NoRoom {
                size,
                limit: hold_ceiling(),
            }));
        }
        self.buf.clear();
        if size == 0 {
            // Pseudo-files under `/proc` and `/sys` report len 0 yet yield text.
            f.read_to_end(&mut self.buf).map_err(LoadErr::Io)?;
        } else if size > (1 << 20) {
            if self.buf.capacity() < size as usize {
                self.buf.reserve(size as usize);
            }
            f.take(size)
                .read_to_end(&mut self.buf)
                .map_err(LoadErr::Io)?;
        } else {
            let want = size as usize;
            #[cfg(unix)]
            if want <= self.buf.capacity() {
                // Buffer pages are already faulted and warm in this worker's L2;
                // read straight into them without zero-filling first.
                use std::os::unix::io::AsRawFd;
                let fd = f.as_raw_fd();
                let mut filled = 0usize;
                while filled < want {
                    let rc = unsafe {
                        libc::read(
                            fd,
                            self.buf.as_mut_ptr().add(filled) as *mut libc::c_void,
                            want - filled,
                        )
                    };
                    if rc == 0 {
                        break;
                    }
                    if rc < 0 {
                        let e = io::Error::last_os_error();
                        if e.kind() == io::ErrorKind::Interrupted {
                            continue;
                        }
                        return Err(LoadErr::Io(e));
                    }
                    filled += rc as usize;
                }
                unsafe {
                    self.buf.set_len(filled);
                }
            } else {
                self.buf.resize(want, 0);
                let mut filled = 0;
                while filled < want {
                    match f.read(&mut self.buf[filled..]) {
                        Ok(0) => break,
                        Ok(n) => filled += n,
                        Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                        Err(e) => return Err(LoadErr::Io(e)),
                    }
                }
                self.buf.truncate(filled);
            }
            #[cfg(not(unix))]
            {
                self.buf.resize(want, 0);
                let mut filled = 0;
                while filled < want {
                    match f.read(&mut self.buf[filled..]) {
                        Ok(0) => break,
                        Ok(n) => filled += n,
                        Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                        Err(e) => return Err(LoadErr::Io(e)),
                    }
                }
                self.buf.truncate(filled);
            }
        }
        transformed(
            &mut self.text,
            self.encoding,
            zip,
            &self.buf,
            budget::heap(),
            &mut self.notes,
        )
        .map(Some)
        .map_err(refused)
    }
}
