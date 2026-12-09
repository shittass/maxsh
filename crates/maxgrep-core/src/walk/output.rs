//! Unified stdout/stderr writers, per-worker coalescing sinks, and diagnostic formatting.

use std::io::{self, Write};
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex, RwLock};

use crate::scan::{push_heading, Flush, Opts};

use super::path::lossy;

/// Pluggable thread-safe output sink for embedding `maxgrep` inside a resident shell daemon
/// or in-process zero-copy pipeline without touching process-global `fd 1` / `fd 2`.
pub trait OutputSink: Send + Sync {
    fn write_stdout(&self, bytes: &[u8]) -> io::Result<()>;
    fn write_stderr(&self, bytes: &[u8]);
}

static OUTPUT_SINK: RwLock<Option<Arc<dyn OutputSink>>> = RwLock::new(None);

/// Install a scoped output sink (returns previous sink for restoration).
pub fn swap_output_sink(sink: Option<Arc<dyn OutputSink>>) -> Option<Arc<dyn OutputSink>> {
    let mut g = OUTPUT_SINK.write().unwrap_or_else(|e| e.into_inner());
    std::mem::replace(&mut *g, sink)
}

/// Reset per-invocation output counters (called before each in-process daemon run).
pub fn reset_output_state() {
    EAGER_BLOCKS_DONE.store(0, Ordering::Relaxed);
}

/// Coalescing flush threshold for per-worker sinks and direct-fd write bypass.
pub(super) const SINK_FLUSH: usize = 64 * 1024;

/// Initial eager flushes shared across the run so early-exit consumers
/// (`| head`) observe broken pipes quickly without 24 workers each performing
/// 64 uncoalesced stdout writes.
const EAGER_BLOCKS_TOTAL: u32 = 32;

static EAGER_BLOCKS_DONE: AtomicU32 = AtomicU32::new(0);

#[inline]
fn take_eager_flush() -> bool {
    let cur = EAGER_BLOCKS_DONE.load(Ordering::Relaxed);
    if cur >= EAGER_BLOCKS_TOTAL {
        return false;
    }
    EAGER_BLOCKS_DONE.fetch_add(1, Ordering::Relaxed) < EAGER_BLOCKS_TOTAL
}

/// Output size at which a single-file streaming scan flushes a block.
pub(super) const STREAM_FLUSH: usize = 1 << 20;

// ────────────────────────────────────────────────────────────────────────────
// Atomic stdout emission
// ────────────────────────────────────────────────────────────────────────────

#[cfg(unix)]
fn write_fd(bytes: &[u8]) -> io::Result<()> {
    let mut rest = bytes;
    while !rest.is_empty() {
        let n = unsafe { libc::write(1, rest.as_ptr() as *const libc::c_void, rest.len()) };
        if n < 0 {
            let e = io::Error::last_os_error();
            if e.kind() == io::ErrorKind::Interrupted {
                continue;
            }
            return Err(e);
        }
        rest = &rest[n as usize..];
    }
    Ok(())
}

#[cfg(not(unix))]
fn write_fd(bytes: &[u8]) -> io::Result<()> {
    let stdout = io::stdout();
    let mut lock = stdout.lock();
    lock.write_all(bytes)
}

/// Write several slices atomically under one stdout lock so concurrent workers
/// never interleave inside a single record. Large slices bypass Rust's
/// line-buffered handle directly to fd 1 after flushing any buffered prefix.
pub(super) fn write_pieces(pieces: &[&[u8]]) -> io::Result<()> {
    if let Ok(guard) = OUTPUT_SINK.read() {
        if let Some(sink) = guard.as_ref() {
            for &piece in pieces {
                if !piece.is_empty() {
                    sink.write_stdout(piece)?;
                }
            }
            return Ok(());
        }
    }
    let stdout = io::stdout();
    let mut lock = stdout.lock();
    for &piece in pieces {
        if piece.is_empty() {
            continue;
        }
        if piece.len() >= SINK_FLUSH {
            lock.flush()?;
            write_fd(piece)?;
        } else {
            lock.write_all(piece)?;
        }
    }
    Ok(())
}

/// Write one output block atomically.
pub(crate) fn write_out(bytes: &[u8]) -> io::Result<()> {
    if bytes.is_empty() {
        return Ok(());
    }
    write_pieces(&[bytes])
}

// ────────────────────────────────────────────────────────────────────────────
// Shared ordered output queue (context `--` separators & `--heading` spacing)
// ────────────────────────────────────────────────────────────────────────────

/// Whether `--heading` separates file groups with a blank line in this mode.
pub(super) fn heading_groups(o: &Opts) -> bool {
    o.heading && !(o.count || o.files_with || o.files_without || o.json)
}

struct OutState {
    buf: Vec<u8>,
    blocks: u32,
    printed: bool,
    failed: bool,
}

impl OutState {
    fn flush(&mut self) {
        if self.buf.is_empty() {
            return;
        }
        if write_out(&self.buf).is_err() {
            self.failed = true;
        }
        self.buf.clear();
        self.blocks += 1;
    }

    fn emit(&mut self, bytes: &[u8], ctx: bool, heading: bool) {
        if self.failed || bytes.is_empty() {
            return;
        }
        if ctx && self.printed {
            self.buf.extend_from_slice(b"--\n");
        }
        if heading && self.printed {
            self.buf.push(b'\n');
        }
        self.printed = true;
        if bytes.len() >= SINK_FLUSH {
            let r = write_pieces(&[&self.buf, bytes]);
            self.buf.clear();
            self.blocks += 1;
            if r.is_err() {
                self.failed = true;
            }
            return;
        }
        self.buf.extend_from_slice(bytes);
        if self.buf.len() >= SINK_FLUSH || take_eager_flush() {
            self.flush();
        }
    }
}

/// Thread-safe shared output queue used when inter-file separators (`--` or
/// `--heading` blank lines) must be inserted in actual output order.
pub(super) struct SharedOut {
    st: Mutex<OutState>,
    heading: bool,
}

impl SharedOut {
    pub(super) fn new(heading: bool) -> Self {
        SharedOut {
            st: Mutex::new(OutState {
                // Lazy allocation: 0 bytes when a run never uses SharedOut.
                buf: Vec::new(),
                blocks: 0,
                printed: false,
                failed: false,
            }),
            heading,
        }
    }

    /// Emit one whole file's output, normalizing any leading `--heading` newline
    /// into output order. Returns `true` if stdout has failed (broken pipe).
    pub(super) fn push_file(&self, mut bytes: &[u8], ctx: bool) -> bool {
        if self.heading {
            if let Some(rest) = bytes.strip_prefix(b"\n") {
                bytes = rest;
            }
        }
        let mut g = self.st.lock().unwrap_or_else(|e| e.into_inner());
        g.emit(bytes, ctx, self.heading);
        g.failed
    }

    /// Emit a block (e.g. streamed piece of a single file), inserting `--` only
    /// when requested. Returns `true` if stdout has failed.
    pub(super) fn push(&self, bytes: &[u8], ctx: bool) -> bool {
        let mut g = self.st.lock().unwrap_or_else(|e| e.into_inner());
        g.emit(bytes, ctx, false);
        g.failed
    }

    /// Emit multiple slices as one atomic record without copying large bodies
    /// into a temporary buffer. Returns `true` if stdout has failed.
    pub(super) fn push_pieces(&self, pieces: &[&[u8]], ctx: bool) -> bool {
        let total: usize = pieces.iter().map(|p| p.len()).sum();
        if total == 0 {
            return false;
        }
        let mut g = self.st.lock().unwrap_or_else(|e| e.into_inner());
        if g.failed {
            return true;
        }
        if ctx && g.printed {
            g.buf.extend_from_slice(b"--\n");
        }
        g.printed = true;
        if g.buf.len() + total < SINK_FLUSH {
            for &p in pieces {
                g.buf.extend_from_slice(p);
            }
            if g.buf.len() >= SINK_FLUSH || take_eager_flush() {
                g.flush();
            }
            return g.failed;
        }
        let mut all: [&[u8]; 5] = [&[]; 5];
        let mut n = 0usize;
        if !g.buf.is_empty() {
            all[n] = &g.buf;
            n += 1;
        }
        for &p in pieces {
            if !p.is_empty() && n < all.len() {
                all[n] = p;
                n += 1;
            }
        }
        let r = write_pieces(&all[..n]);
        g.buf.clear();
        g.blocks += 1;
        if r.is_err() {
            g.failed = true;
        }
        g.failed
    }

    pub(super) fn failed(&self) -> bool {
        self.st.lock().unwrap_or_else(|e| e.into_inner()).failed
    }

    pub(super) fn printed(&self) -> bool {
        self.st.lock().unwrap_or_else(|e| e.into_inner()).printed
    }

    pub(super) fn flush(&self) {
        self.st.lock().unwrap_or_else(|e| e.into_inner()).flush();
    }
}

// ────────────────────────────────────────────────────────────────────────────
// Per-worker coalescing sink
// ────────────────────────────────────────────────────────────────────────────

/// Per-worker output buffer that coalesces small blocks up to `SINK_FLUSH`
/// while ensuring only complete records reach stdout.
pub(super) struct WorkerSink {
    buf: Vec<u8>,
    pub(super) failed: bool,
    blocks: u32,
    sep: u8,
}

impl WorkerSink {
    pub(super) fn new(sep: u8) -> Self {
        WorkerSink {
            // Lazy allocation: workers that match nothing allocate 0 bytes.
            buf: Vec::new(),
            failed: false,
            blocks: 0,
            sep,
        }
    }

    pub(super) fn push(&mut self, bytes: &[u8], shared: Option<&SharedOut>, ctx: bool) {
        if self.failed || bytes.is_empty() {
            return;
        }
        if let Some(out) = shared {
            if out.push_file(bytes, ctx) {
                self.failed = true;
            }
            return;
        }
        if bytes.len() >= SINK_FLUSH && bytes.last() == Some(&self.sep) {
            let r = write_pieces(&[&self.buf, bytes]);
            self.buf.clear();
            self.blocks += 1;
            if r.is_err() {
                self.failed = true;
            }
            return;
        }
        self.buf.extend_from_slice(bytes);
        let complete = self.buf.last() == Some(&self.sep);
        if complete && (self.buf.len() >= SINK_FLUSH || take_eager_flush()) {
            self.flush();
        }
    }

    pub(super) fn flush(&mut self) {
        if self.buf.is_empty() {
            return;
        }
        if write_out(&self.buf).is_err() {
            self.failed = true;
        }
        self.buf.clear();
        self.blocks += 1;
    }

    pub(super) fn push_record(&mut self, body: &[u8], sep: u8) {
        if self.failed {
            return;
        }
        if body.len() < SINK_FLUSH {
            self.buf.extend_from_slice(body);
            self.buf.push(sep);
            if self.buf.len() >= SINK_FLUSH || take_eager_flush() {
                self.flush();
            }
            return;
        }
        let r = write_pieces(&[&self.buf, body, &[sep]]);
        self.buf.clear();
        self.blocks += 1;
        if r.is_err() {
            self.failed = true;
        }
    }

    pub(super) fn push_record_after(&mut self, head: &[u8], body: &[u8], sep: Option<u8>) {
        if self.failed {
            return;
        }
        let tail = usize::from(sep.is_some());
        if self.buf.len() + head.len() + body.len() + tail < SINK_FLUSH {
            self.buf.extend_from_slice(head);
            self.buf.extend_from_slice(body);
            if let Some(sep) = sep {
                self.buf.push(sep);
            }
            let complete = self.buf.last() == Some(&self.sep);
            if complete && (self.buf.len() >= SINK_FLUSH || take_eager_flush()) {
                self.flush();
            }
            return;
        }
        let one = [sep.unwrap_or(0)];
        let sep_slice: &[u8] = if sep.is_some() { &one } else { &[] };
        let r = write_pieces(&[&self.buf, head, body, sep_slice]);
        self.buf.clear();
        self.blocks += 1;
        if r.is_err() {
            self.failed = true;
        }
    }

    #[inline]
    pub(super) fn wrote(&self) -> bool {
        self.blocks > 0
    }
}

/// `Flush` adapter forwarding into a `WorkerSink`.
pub(super) struct SinkWriter<'a> {
    pub(super) sink: &'a mut WorkerSink,
}

impl Flush for SinkWriter<'_> {
    fn block(&mut self, bytes: &[u8]) {
        self.sink.push(bytes, None, false);
    }

    fn record(&mut self, body: &[u8], sep: u8) {
        self.sink.push_record(body, sep);
    }

    fn record_after(&mut self, head: &[u8], body: &[u8], sep: Option<u8>) {
        self.sink.push_record_after(head, body, sep);
    }
}

/// `Flush` adapter that counts emitted bytes and emits a deferred `--heading`
/// line at most once before the file's first emitted match.
pub(super) struct HeadingFlusher<'a> {
    inner: &'a mut dyn Flush,
    name: &'a [u8],
    opts: &'a Opts,
    need_heading: bool,
    pub(super) bytes: usize,
}

impl<'a> HeadingFlusher<'a> {
    pub(super) fn new(
        inner: &'a mut dyn Flush,
        name: &'a [u8],
        opts: &'a Opts,
        need_heading: bool,
    ) -> Self {
        HeadingFlusher {
            inner,
            name,
            opts,
            need_heading,
            bytes: 0,
        }
    }

    pub(super) fn ensure_heading(&mut self) {
        if self.need_heading {
            self.need_heading = false;
            let mut hdr = Vec::with_capacity(self.name.len() + 16);
            push_heading(&mut hdr, self.name, self.opts);
            self.bytes += hdr.len();
            self.inner.block(&hdr);
        }
    }

    pub(super) fn heading_pending(&self) -> bool {
        self.need_heading
    }
}

impl Flush for HeadingFlusher<'_> {
    fn block(&mut self, bytes: &[u8]) {
        if bytes.is_empty() {
            return;
        }
        self.ensure_heading();
        self.bytes += bytes.len();
        self.inner.block(bytes);
    }

    fn record(&mut self, body: &[u8], sep: u8) {
        self.ensure_heading();
        self.bytes += body.len() + 1;
        self.inner.record(body, sep);
    }

    fn record_after(&mut self, head: &[u8], body: &[u8], sep: Option<u8>) {
        self.ensure_heading();
        self.bytes += head.len() + body.len() + usize::from(sep.is_some());
        self.inner.record_after(head, body, sep);
    }
}

// ────────────────────────────────────────────────────────────────────────────
// Program identity and unified diagnostic formatting
// ────────────────────────────────────────────────────────────────────────────

static PROG: RwLock<&'static str> = RwLock::new("maxgrep");

pub fn prog() -> &'static str {
    *PROG.read().unwrap_or_else(|e| e.into_inner())
}

pub fn set_prog(name: &'static str) {
    *PROG.write().unwrap_or_else(|e| e.into_inner()) = name;
}

pub fn under_prog(msg: &str) -> String {
    match (msg.strip_prefix("maxgrep: "), prog()) {
        (Some(rest), name) if name != "maxgrep" => format!("{name}: {rest}"),
        _ => msg.to_string(),
    }
}

pub(super) fn stdin_name() -> &'static [u8] {
    if prog() == "rg" {
        b"<stdin>"
    } else {
        b"(standard input)"
    }
}

/// Emit raw bytes directly to the active stdout sink (or OS stdout).
pub fn emit_stdout(bytes: &[u8]) {
    if bytes.is_empty() {
        return;
    }
    if let Ok(guard) = OUTPUT_SINK.read() {
        if let Some(sink) = guard.as_ref() {
            let _ = sink.write_stdout(bytes);
            return;
        }
    }
    let _ = io::stdout().write_all(bytes);
}

/// Emit raw bytes directly to the active stderr sink (or OS stderr).
pub fn emit_stderr(bytes: &[u8]) {
    if bytes.is_empty() {
        return;
    }
    if let Ok(guard) = OUTPUT_SINK.read() {
        if let Some(sink) = guard.as_ref() {
            sink.write_stderr(bytes);
            return;
        }
    }
    let _ = io::stderr().write_all(bytes);
}

pub(super) fn write_err(e: &[u8]) {
    let msg = under_prog(&String::from_utf8_lossy(e));
    emit_stderr(msg.as_bytes());
}

pub(super) fn unreachable(e: &io::Error) -> bool {
    matches!(
        e.kind(),
        io::ErrorKind::NotFound | io::ErrorKind::NotADirectory
    )
}

pub(super) fn reach_err(path: &[u8], e: &io::Error) -> Vec<u8> {
    if prog() == "rg" {
        format!(
            "{}: {}: IO error for operation on {}: {}\n",
            prog(),
            lossy(path),
            lossy(path),
            e
        )
        .into_bytes()
    } else {
        plain_err(path, e)
    }
}

pub(super) fn plain_err(path: &[u8], e: &io::Error) -> Vec<u8> {
    format!("{}: {}: {}\n", prog(), lossy(path), e).into_bytes()
}

pub(super) fn err_dir(path: &[u8]) -> Vec<u8> {
    format!("{}: {}: Is a directory\n", prog(), lossy(path)).into_bytes()
}

pub(super) fn err_io(path: &[u8], e: &io::Error) -> Vec<u8> {
    if unreachable(e) {
        reach_err(path, e)
    } else {
        plain_err(path, e)
    }
}

pub(super) fn err_loop(path: &[u8], ancestor: &[u8]) -> Vec<u8> {
    format!(
        "{}: File system loop found: {} points to an ancestor {}\n",
        prog(),
        lossy(path),
        lossy(ancestor)
    )
    .into_bytes()
}

pub(super) fn err_gzip_garbage(path: &[u8]) -> Vec<u8> {
    format!(
        "{}: {}: gzip: decompression OK, trailing garbage ignored\n",
        prog(),
        lossy(path)
    )
    .into_bytes()
}

pub(super) fn err_msg(path: &[u8], detail: impl std::fmt::Display) -> Vec<u8> {
    format!("{}: {}: {}\n", prog(), lossy(path), detail).into_bytes()
}

pub(super) fn err_stdin(e: &io::Error) -> Vec<u8> {
    format!("{}: (standard input): {}\n", prog(), e).into_bytes()
}
