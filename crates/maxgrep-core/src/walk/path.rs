//! OS path helpers, packed directory-listing arenas, and symlink cycle detection.

use std::borrow::Cow;
use std::fs;
use std::io;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU8, AtomicUsize, Ordering};
use std::sync::Arc;

use crate::budget;

use super::ignore::Chain;
use super::WalkOpts;

// ────────────────────────────────────────────────────────────────────────────
// OS path wrappers
// ────────────────────────────────────────────────────────────────────────────

#[cfg(unix)]
pub fn open_file(b: &[u8]) -> io::Result<fs::File> {
    use std::os::unix::ffi::OsStrExt;
    fs::File::open(std::path::Path::new(std::ffi::OsStr::from_bytes(b)))
}

#[cfg(not(unix))]
pub fn open_file(b: &[u8]) -> io::Result<fs::File> {
    fs::File::open(String::from_utf8_lossy(b).as_ref())
}

#[cfg(unix)]
pub(super) fn read_dir(b: &[u8]) -> io::Result<fs::ReadDir> {
    use std::os::unix::ffi::OsStrExt;
    fs::read_dir(std::path::Path::new(std::ffi::OsStr::from_bytes(b)))
}

#[cfg(not(unix))]
pub(super) fn read_dir(b: &[u8]) -> io::Result<fs::ReadDir> {
    fs::read_dir(String::from_utf8_lossy(b).as_ref())
}

/// `fs::metadata` on a path held as bytes, following symlinks.
#[cfg(unix)]
pub(super) fn metadata(b: &[u8]) -> io::Result<fs::Metadata> {
    use std::os::unix::ffi::OsStrExt;
    fs::metadata(std::path::Path::new(std::ffi::OsStr::from_bytes(b)))
}

#[cfg(not(unix))]
pub(super) fn metadata(b: &[u8]) -> io::Result<fs::Metadata> {
    fs::metadata(String::from_utf8_lossy(b).as_ref())
}

pub(super) fn is_dir(b: &[u8]) -> bool {
    metadata(b).map(|m| m.is_dir()).unwrap_or(false)
}

#[cfg(unix)]
pub(super) fn os_bytes(s: std::ffi::OsString) -> Vec<u8> {
    use std::os::unix::ffi::OsStringExt;
    s.into_vec()
}

#[cfg(not(unix))]
pub(super) fn os_bytes(s: std::ffi::OsString) -> Vec<u8> {
    s.to_string_lossy().into_owned().into_bytes()
}

pub(super) fn path_bytes(p: PathBuf) -> Vec<u8> {
    os_bytes(p.into_os_string())
}

pub(super) fn lossy(b: &[u8]) -> String {
    String::from_utf8_lossy(b).into_owned()
}

// ────────────────────────────────────────────────────────────────────────────
// Separators and display formatting
// ────────────────────────────────────────────────────────────────────────────

static PATH_SEP: AtomicU8 = AtomicU8::new(b'/');
static OUT_SEP: AtomicU8 = AtomicU8::new(0);

/// Fix the separator every later walk joins with.
pub fn set_path_sep(sep: u8) {
    PATH_SEP.store(sep, Ordering::Relaxed);
}

/// `--path-separator`: the byte printed between path components.
pub fn set_out_sep(sep: u8) {
    OUT_SEP.store(sep, Ordering::Relaxed);
}

#[inline]
pub(super) fn path_sep() -> u8 {
    PATH_SEP.load(Ordering::Relaxed)
}

/// Printed separator when `--path-separator` overrides `PATH_SEP`.
pub fn out_sep() -> Option<u8> {
    let to = OUT_SEP.load(Ordering::Relaxed);
    if to == 0 || to == PATH_SEP.load(Ordering::Relaxed) {
        None
    } else {
        Some(to)
    }
}

fn printed_sep(b: u8) -> bool {
    b == path_sep() || (cfg!(windows) && b == b'/')
}

/// Append a path with the configured output path separator.
pub fn push_path(out: &mut Vec<u8>, path: &[u8]) {
    match out_sep() {
        None => out.extend_from_slice(path),
        Some(to) => out.extend(path.iter().map(|&b| if printed_sep(b) { to } else { b })),
    }
}

pub(super) fn join_child(dir: &[u8], name: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(dir.len() + name.len() + 1);
    join_child_into(&mut out, dir, name);
    out
}

pub(super) fn join_child_into(out: &mut Vec<u8>, dir: &[u8], name: &[u8]) {
    out.extend_from_slice(dir);
    if !dir.ends_with(b"/") && !dir.ends_with(b"\\") {
        out.push(path_sep());
    }
    out.extend_from_slice(name);
}

/// Drop leading `./` or `.\` when `--strip-root` applies.
pub(super) fn shown<'a>(path: &'a [u8], o: &WalkOpts) -> &'a [u8] {
    if !o.strip_root {
        return path;
    }
    match path
        .strip_prefix(b"./")
        .or_else(|| path.strip_prefix(b".\\"))
    {
        Some(rest) if !rest.is_empty() => rest,
        _ => path,
    }
}

/// Normalize a walk path for the `ignore` crate's override/type matchers.
pub(super) fn match_path(p: &[u8]) -> PathBuf {
    let mut b = p;
    while let Some(rest) = b.strip_prefix(b"./") {
        b = rest;
    }
    let norm: Vec<u8> = b
        .iter()
        .map(|&c| if c == b'\\' { b'/' } else { c })
        .collect();
    PathBuf::from(String::from_utf8_lossy(&norm).into_owned())
}

#[cfg(windows)]
pub(super) fn slash_path(p: &[u8]) -> Cow<'_, [u8]> {
    if !p.contains(&b'\\') {
        return Cow::Borrowed(p);
    }
    Cow::Owned(
        p.iter()
            .map(|&c| if c == b'\\' { b'/' } else { c })
            .collect(),
    )
}

#[cfg(not(windows))]
pub(super) fn slash_path(p: &[u8]) -> Cow<'_, [u8]> {
    Cow::Borrowed(p)
}

pub(super) fn is_absolute_path(p: &[u8]) -> bool {
    matches!(p.first(), Some(&b'/') | Some(&b'\\')) || (p.len() > 1 && p[1] == b':')
}

/// Resolve `p` against the working directory, folding `.` and `..`, using `/` separators.
pub(super) fn absolute(p: &[u8]) -> Vec<u8> {
    let mut out: Vec<u8> = Vec::new();
    if is_absolute_path(p) {
        if p.len() > 1 && p[1] == b':' {
            out.extend_from_slice(&p[..2]);
        } else {
            out.push(b'/');
        }
    } else if let Ok(cwd) = std::env::current_dir() {
        out = slash_path(&path_bytes(cwd)).into_owned();
    }
    for seg in p.split(|&b| b == b'/' || b == b'\\') {
        match seg {
            b"" | b"." => {}
            b".." => {
                while out.len() > 1 && out.last() == Some(&b'/') {
                    out.pop();
                }
                match out.iter().rposition(|&b| b == b'/' || b == b':') {
                    Some(i) => {
                        out.truncate(i + 1);
                        while out.len() > 1 && out.last() == Some(&b'/') {
                            out.pop();
                        }
                    }
                    None => out.clear(),
                }
            }
            s => {
                if !out.is_empty() && out.last() != Some(&b'/') {
                    out.push(b'/');
                }
                out.extend_from_slice(s);
            }
        }
    }
    if out.is_empty() {
        out.push(b'/');
    }
    out
}

// ────────────────────────────────────────────────────────────────────────────
// Entry classification
// ────────────────────────────────────────────────────────────────────────────

/// Windows directory entries cache file sizes without an extra `stat`.
const DIRENT_SIZE: bool = cfg!(windows);

/// Classify a `DirEntry` into `(is_dir, optional_file_size)`.
pub(super) fn entry_kind(
    e: &fs::DirEntry,
    ft: fs::FileType,
    path: &[u8],
    o: &WalkOpts,
) -> (bool, Option<u64>) {
    if ft.is_symlink() && o.follow {
        return match metadata(path) {
            Ok(md) => (md.is_dir(), Some(md.len())),
            Err(_) => (false, None),
        };
    }
    let size = if DIRENT_SIZE || o.max_filesize.is_some() {
        e.metadata().ok().map(|m| m.len())
    } else {
        None
    };
    (ft.is_dir(), size)
}

// ────────────────────────────────────────────────────────────────────────────
// Packed path arena & listing memory accounting
// ────────────────────────────────────────────────────────────────────────────

#[derive(Clone, Copy)]
pub(super) struct Span {
    pub(super) off: usize,
    pub(super) len: usize,
}

static LIVE_LISTINGS: AtomicUsize = AtomicUsize::new(0);

pub(super) fn live_listings() -> usize {
    LIVE_LISTINGS.load(Ordering::Relaxed)
}

/// Remaining byte headroom for materialised directory listings.
pub(super) fn listing_cap() -> usize {
    budget::walk_bytes().saturating_sub(live_listings())
}

/// One contiguous buffer holding all paths from a single directory listing.
#[derive(Default)]
pub(super) struct Arena {
    pub(super) buf: Vec<u8>,
    held: bool,
}

impl Arena {
    pub(super) fn push(&mut self, bytes: &[u8]) -> Span {
        let off = self.buf.len();
        self.buf.extend_from_slice(bytes);
        Span {
            off,
            len: bytes.len(),
        }
    }

    pub(super) fn push_path(&mut self, dir: &[u8], name: &[u8]) -> Span {
        let off = self.buf.len();
        join_child_into(&mut self.buf, dir, name);
        Span {
            off,
            len: self.buf.len() - off,
        }
    }

    #[inline]
    pub(super) fn get(&self, s: Span) -> &[u8] {
        &self.buf[s.off..s.off + s.len]
    }

    pub(super) fn hold(&mut self) {
        if !self.held {
            self.held = true;
            LIVE_LISTINGS.fetch_add(self.buf.capacity(), Ordering::Relaxed);
        }
    }
}

impl Drop for Arena {
    fn drop(&mut self) {
        if self.held {
            LIVE_LISTINGS.fetch_sub(self.buf.capacity(), Ordering::Relaxed);
        }
    }
}

/// Reference-counted slice into a listing arena.
#[derive(Clone)]
pub(super) struct Path {
    pub(super) arena: Arc<Arena>,
    pub(super) span: Span,
}

impl Path {
    pub(super) fn own(bytes: &[u8]) -> Path {
        let mut arena = Arena::default();
        let span = arena.push(bytes);
        Path {
            arena: Arc::new(arena),
            span,
        }
    }

    #[inline]
    pub(super) fn bytes(&self) -> &[u8] {
        self.arena.get(self.span)
    }
}

/// One directory pending traversal.
pub(super) struct DirTask {
    pub(super) path: Path,
    pub(super) chain: Arc<Chain>,
    pub(super) depth: usize,
    pub(super) ancestors: Option<Arc<Ancestors>>,
}

// ────────────────────────────────────────────────────────────────────────────
// Symlink cycle detection (`-L`)
// ────────────────────────────────────────────────────────────────────────────

#[derive(Clone, PartialEq, Eq)]
pub(super) enum DirKey {
    #[cfg(unix)]
    Pair(u64, u64),
    #[cfg(not(unix))]
    Canonical(Vec<u8>),
}

#[cfg(unix)]
pub(super) fn directory_key(path: &[u8]) -> Option<DirKey> {
    use std::os::unix::fs::MetadataExt;
    let md = metadata(path).ok()?;
    (md.dev() != 0 || md.ino() != 0).then_some(DirKey::Pair(md.dev(), md.ino()))
}

#[cfg(not(unix))]
pub(super) fn directory_key(path: &[u8]) -> Option<DirKey> {
    let canon = fs::canonicalize(lossy(path)).ok()?;
    Some(DirKey::Canonical(path_bytes(canon)))
}

pub(super) struct Ancestors {
    pub(super) key: DirKey,
    pub(super) path: Path,
    pub(super) parent: Option<Arc<Ancestors>>,
}

impl Ancestors {
    pub(super) fn find(&self, key: &DirKey) -> Option<&Path> {
        let mut cur = Some(self);
        while let Some(node) = cur {
            if node.key == *key {
                return Some(&node.path);
            }
            cur = node.parent.as_deref();
        }
        None
    }
}

pub(super) enum Descent {
    Into(Option<Arc<Ancestors>>),
    Loop { path: Vec<u8>, ancestor: Vec<u8> },
}

pub(super) fn descend(here: &Path, ancestors: Option<&Arc<Ancestors>>, o: &WalkOpts) -> Descent {
    if !o.follow {
        return Descent::Into(None);
    }
    let Some(key) = directory_key(here.bytes()) else {
        return Descent::Into(ancestors.cloned());
    };
    if let Some(seen) = ancestors.and_then(|a| a.find(&key)) {
        return Descent::Loop {
            path: here.bytes().to_vec(),
            ancestor: seen.bytes().to_vec(),
        };
    }
    Descent::Into(Some(Arc::new(Ancestors {
        key,
        path: here.clone(),
        parent: ancestors.cloned(),
    })))
}
