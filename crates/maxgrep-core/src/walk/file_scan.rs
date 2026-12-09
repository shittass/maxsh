//! Unified single-file execution engine: planning, block streaming, parallel
//! chunking, parallel verdicts, and whole-buffer scanning.
//!
//! Replaces the previously duplicated `Worker::scan_*` methods and separate
//! chunking/verdict/literal-summary pools with one orthogonal pipeline.

use std::io::{self, Read, Seek, SeekFrom};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::Mutex;

use memchr::{memchr, memrchr};

use crate::budget;
use crate::decompress::{self, bom_encoding};
use crate::engine::{count_newlines, count_seps, Dense, Engines, LitSet};
use crate::scan::{
    dense_stream, every_stream, lit_stream, push_json_begin, push_json_end, push_name, push_u64,
    stats_add, stream_is_dense, Defer, DenseStream, Flush, LitStream, Opts, PieceMeta, Searcher,
    STATS,
};

use super::loader::{retain_cap, BudgetScope, Encoding, LoadErr, Loader};
use super::output::{
    err_dir, err_gzip_garbage, err_io, err_msg, heading_groups, HeadingFlusher, STREAM_FLUSH,
};
use super::path::{metadata, open_file, push_path};
use super::pool::{self, explicit_threads, max_threads};

// ────────────────────────────────────────────────────────────────────────────
// Tuning constants (single canonical home)
// ────────────────────────────────────────────────────────────────────────────

/// Smallest file worth splitting across worker tasks.
pub(super) const CHUNK_MIN: usize = 4 << 20;

/// Small initial head chunk flushed before parallelising the remainder (`| head`).
const FIRST_CHUNK: usize = 256 << 10;

/// Max distance beyond `FIRST_CHUNK` searched for a separator before giving up
/// on splitting a single giant record.
const HEAD_PROBE: usize = 4 << 20;

/// Sanity ceiling on chunks per file.
const CHUNK_MAX: usize = 1024;

/// Minimum chunk size under tight memory budgets.
const PIECE_MIN: usize = 256 << 10;

/// Plain-file `-c` parallel literal summary chunk geometry.
const PAR_LIT_MIN: u64 = 8 << 20;
const PAR_LIT_CHUNK: u64 = 4 << 20;
const PAR_LIT_MAX_CHUNK: u64 = 16 << 20;

/// Smaller piece ceiling when output is dense (`head_out > head_end / 4`),
/// cutting peak in-flight output memory to ~6-10 MiB while staying L2/L3 hot.
const DENSE_PIECE_MAX: usize = 512 << 10;

// ────────────────────────────────────────────────────────────────────────────
// Search capabilities & orthogonal file-execution policies
// ────────────────────────────────────────────────────────────────────────────

/// Precomputed scheduling properties of a `Searcher`, evaluated once per run.
#[derive(Clone, Copy)]
pub(super) struct SearchCapabilities {
    /// Input may be cut at record boundaries without altering semantics.
    pub(super) streamable: bool,
    /// Single buffer may be split into parallel newline-delimited chunks.
    pub(super) chunkable: bool,
    /// Single large buffer with context (`-A`/`-B`/`-C`) may use parallel
    /// match-chunk discovery + disjoint range scanning.
    pub(super) context_chunkable: bool,
    /// Output is a single summary per file (`-c`, `-l`, `-L`, `-q`).
    pub(super) summaries_only: bool,
    /// Output is a file-level match verdict name (`-l` or `-L`, not `-c`).
    pub(super) verdict_only: bool,
    /// Whole file must be emitted atomically through `SharedOut` (context `--`
    /// or `--heading` blank line separation across files).
    pub(super) grouped_output: bool,
    /// Insert `--\n` between adjacent file outputs.
    pub(super) ctx_sep: bool,
    /// Insert blank line between adjacent file headings.
    pub(super) heading_groups: bool,
    /// Conservative static output-to-input expansion ratio.
    pub(super) output_factor: usize,
}

impl SearchCapabilities {
    pub(super) fn of(s: &Searcher) -> Self {
        let o = &s.o;
        let streamable = s.p.verify_per_line
            && !o.stats
            && !o.json
            && o.before == 0
            && o.after == 0
            && o.max_count.is_none();
        let chunkable = s.p.verify_per_line
            && o.before == 0
            && o.after == 0
            && o.max_count.is_none()
            && !o.quiet
            && o.rec_sep == b'\n'
            && (!(o.stats || o.json) || (!o.files_with && !o.files_without));
        let context_chunkable = s.uses_context()
            && !o.invert
            && !o.stats
            && !o.json
            && !o.multiline
            && o.max_count.is_none()
            && o.rec_sep == b'\n'
            && s.p.verify_per_line;
        let summaries_only = o.count || o.files_with || o.files_without || o.quiet;
        let verdict_only = !o.count && !o.stats && !o.json && (o.files_with || o.files_without);
        let hgroups = heading_groups(o);
        let grouped_output = s.uses_context() || hgroups;
        let output_factor = if o.json {
            6
        } else if o.color || o.heading || o.replace.is_some() || o.only_matching || o.vimgrep {
            3
        } else {
            2
        };
        SearchCapabilities {
            streamable,
            chunkable,
            context_chunkable,
            summaries_only,
            verdict_only,
            grouped_output,
            ctx_sep: s.group_sep(),
            heading_groups: hgroups,
            output_factor,
        }
    }
}

/// Binary-file handling policy: walked files are skipped, explicit operands &
/// stdin emit ripgrep's binary match notice.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum BinaryPolicy {
    Notice,
    Skip,
}

/// Intra-file chunk-splitting policy for one file.
#[derive(Clone, Copy)]
pub(super) enum SplitPolicy {
    Never,
    Always,
    IfLargerThan(u64),
}

impl SplitPolicy {
    #[inline]
    fn allows(self, len: usize) -> bool {
        match self {
            SplitPolicy::Never => false,
            SplitPolicy::Always => true,
            SplitPolicy::IfLargerThan(thresh) => thresh != 0 && (len as u64) > thresh,
        }
    }
}

/// Where a file's formatted output goes.
pub(super) enum FileTarget<'a> {
    /// Collect the whole file's output into `FileOut::bytes`.
    Buffer,
    /// Stream blocks into `flush` whenever the output buffer reaches `flush_at`.
    Stream {
        flush: &'a mut dyn Flush,
        flush_at: usize,
    },
}

/// Outcome of scanning or listing one file.
pub(super) struct FileOut {
    pub(super) bytes: Option<Vec<u8>>,
    pub(super) selected: bool,
    pub(super) stop: bool,
    pub(super) err: Option<Vec<u8>>,
}

impl FileOut {
    #[inline]
    pub(super) fn take_bytes(&mut self) -> Option<Vec<u8>> {
        self.bytes.take()
    }

    fn err(msg: Vec<u8>) -> Self {
        FileOut {
            bytes: None,
            selected: false,
            stop: false,
            err: Some(msg),
        }
    }

    fn empty(selected: bool, stop: bool) -> Self {
        FileOut {
            bytes: None,
            selected,
            stop,
            err: None,
        }
    }
}

// ────────────────────────────────────────────────────────────────────────────
// Reusable single-file scanner
// ────────────────────────────────────────────────────────────────────────────

pub(super) struct FileScanner {
    pub(super) loader: Loader,
    pub(super) out: Vec<u8>,
    pub(super) binary: BinaryPolicy,
    pub(super) last_input_bytes: u64,
}

impl FileScanner {
    pub(super) fn new(mmap_min: u64, encoding: Encoding, zip: bool, binary: BinaryPolicy) -> Self {
        FileScanner {
            loader: Loader::new(mmap_min, encoding, zip),
            // Lazy allocation: workers scanning non-matching files hold 0 bytes.
            out: Vec::new(),
            binary,
            last_input_bytes: 0,
        }
    }

    /// Return a used output buffer to this scanner for reuse if it stays within
    /// the live pressure-adaptive retention cap, otherwise drop it immediately.
    #[inline]
    pub(super) fn recycle_out(&mut self, mut buf: Vec<u8>) {
        if buf.capacity() <= retain_cap() {
            buf.clear();
            self.out = buf;
        }
    }

    /// `--files` listing action: format path without opening the file.
    pub(super) fn list(&mut self, path: &[u8], o: &Opts) -> FileOut {
        if o.quiet {
            return FileOut::empty(true, true);
        }
        let mut out = std::mem::take(&mut self.out);
        out.clear();
        push_name(&mut out, path, o);
        FileOut {
            bytes: Some(out),
            selected: true,
            stop: false,
            err: None,
        }
    }

    /// Single unified entry point for scanning one file under any mode, source,
    /// splitting policy, and output target.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn scan_file(
        &mut self,
        s: &Searcher,
        caps: &SearchCapabilities,
        path: &[u8],
        show_name: bool,
        split: SplitPolicy,
        budget_scope: BudgetScope,
        mut target: FileTarget<'_>,
    ) -> FileOut {
        self.last_input_bytes = 0;

        // Stage 1: Block-streamed path for gzip or files exceeding heap-hold budget.
        if caps.streamable && !self.loader.decoding() {
            let source = if self.loader.is_gzip(path) {
                Some(decompress::Blocks::gzip(path, stream_block_size()))
            } else if self.loader.needs_windowed(path, budget_scope) {
                Some(decompress::Blocks::plain(path, stream_block_size()))
            } else {
                None
            };
            if let Some(Ok(blocks)) = source {
                let fo = match &mut target {
                    FileTarget::Stream { flush, flush_at } => {
                        self.scan_blocks(s, caps, path, show_name, *flush_at, *flush, blocks)
                    }
                    FileTarget::Buffer => {
                        let mut collected = std::mem::take(&mut self.out);
                        collected.clear();
                        let mut collect = |b: &[u8]| collected.extend_from_slice(b);
                        let res = self.scan_blocks(
                            s,
                            caps,
                            path,
                            show_name,
                            0,
                            &mut collect,
                            blocks,
                        );
                        match res {
                            Some(mut fo) => {
                                if !collected.is_empty() && fo.bytes.is_none() {
                                    fo.bytes = Some(collected);
                                } else {
                                    self.out = collected;
                                }
                                Some(fo)
                            }
                            None => {
                                self.out = collected;
                                None
                            }
                        }
                    }
                };
                if let Some(fo) = fo {
                    return fo;
                }
            }
        }

        // Stage 2: Whole-file load (zero-copy mmap on Unix, or reused heap buffer).
        let skip_binary_early = self.binary == BinaryPolicy::Skip && s.o.skip_binary;
        let buf = match self.loader.load_checked(path, skip_binary_early) {
            Ok(Some(b)) => b,
            Ok(None) => {
                stats_add(&crate::scan::STATS.files_searched, 1);
                return FileOut::empty(false, false);
            }
            Err(LoadErr::Dir) => return FileOut::err(err_dir(path)),
            Err(LoadErr::Io(e)) => return FileOut::err(err_io(path, &e)),
        };

        let binary_at = if s.o.skip_binary {
            s.binary_at(buf)
        } else {
            None
        };
        if self.binary == BinaryPolicy::Skip && binary_at.is_some() {
            stats_add(&crate::scan::STATS.files_searched, 1);
            return FileOut::empty(false, false);
        }

        self.last_input_bytes = buf.len() as u64;
        self.out.clear();

        // Stage 3: Intra-file parallel chunking or parallel verdict.
        let use_chunks = caps.chunkable
            && split.allows(buf.len())
            && binary_at.is_none()
            && buf.len() >= CHUNK_MIN;

        if use_chunks {
            if caps.verdict_only {
                let any = parallel_verdict(s, buf, path, show_name);
                if any == s.o.files_with {
                    let mut name_line = Vec::with_capacity(path.len() + 16);
                    push_name(&mut name_line, path, &s.o);
                    match target {
                        FileTarget::Stream { flush, .. } => flush.block(&name_line),
                        FileTarget::Buffer => self.out.extend_from_slice(&name_line),
                    }
                }
                let bytes = if self.out.is_empty() {
                    None
                } else {
                    Some(std::mem::take(&mut self.out))
                };
                self.loader.release_map();
                return self.attach_notes(
                    s,
                    path,
                    FileOut {
                        bytes,
                        selected: any,
                        stop: false,
                        err: None,
                    },
                );
            }

            let selected = match target {
                FileTarget::Stream { flush, .. } => {
                    scan_chunked(s, caps, buf, path, show_name, flush).0
                }
                FileTarget::Buffer => {
                    let mut collected = std::mem::take(&mut self.out);
                    collected.clear();
                    let mut collect = |b: &[u8]| collected.extend_from_slice(b);
                    let sel = scan_chunked(s, caps, buf, path, show_name, &mut collect).0;
                    self.out = collected;
                    sel
                }
            };
            let bytes = if self.out.is_empty() {
                None
            } else {
                Some(std::mem::take(&mut self.out))
            };
            self.loader.release_map();
            return self.attach_notes(
                s,
                path,
                FileOut {
                    bytes,
                    selected,
                    stop: false,
                    err: None,
                },
            );
        }

        // Stage 3b: Parallel sparse-context chunking for large single files.
        if !use_chunks
            && caps.context_chunkable
            && split.allows(buf.len())
            && binary_at.is_none()
            && buf.len() >= CHUNK_MIN
        {
            let ctx_res = match &mut target {
                FileTarget::Stream { flush, .. } => {
                    scan_chunked_context(s, buf, path, show_name, *flush)
                }
                FileTarget::Buffer => {
                    let mut collected = std::mem::take(&mut self.out);
                    collected.clear();
                    let mut collect = |b: &[u8]| collected.extend_from_slice(b);
                    let sel = scan_chunked_context(s, buf, path, show_name, &mut collect);
                    self.out = collected;
                    sel
                }
            };
            if let Some(selected) = ctx_res {
                let bytes = if self.out.is_empty() {
                    None
                } else {
                    Some(std::mem::take(&mut self.out))
                };
                self.loader.release_map();
                return self.attach_notes(
                    s,
                    path,
                    FileOut {
                        bytes,
                        selected,
                        stop: false,
                        err: None,
                    },
                );
            }
        }

        // Stage 4: Direct single-buffer scan through the fast matching kernel.
        let mut noop = |_: &[u8]| {};
        let (flush_at, flush): (usize, &mut dyn Flush) = match target {
            FileTarget::Stream { flush, flush_at } => (flush_at, flush),
            FileTarget::Buffer => (0, &mut noop),
        };
        let oc = s.scan_with_flush(
            buf,
            path,
            show_name,
            &mut self.out,
            flush_at,
            flush,
            binary_at,
        );
        let bytes = if self.out.is_empty() {
            None
        } else {
            Some(std::mem::take(&mut self.out))
        };
        // Release any mmap immediately once scanning finishes so idle workers
        // do not keep large VMAs pinned in memory.
        self.loader.release_map();
        self.attach_notes(
            s,
            path,
            FileOut {
                bytes,
                selected: oc.selected,
                stop: oc.stop_all,
                err: None,
            },
        )
    }

    fn attach_notes(&mut self, s: &Searcher, path: &[u8], mut fo: FileOut) -> FileOut {
        let notes = self.loader.take_notes();
        if notes.garbage {
            fo.err = Some(err_gzip_garbage(path));
        } else if let Some(e) = notes.broken {
            if s.o.count {
                fo.bytes = None;
            }
            if s.o.quiet {
                fo.selected = false;
            }
            fo.err = Some(err_msg(path, e));
        }
        fo
    }

    /// Block-streamed scan over gzip or over-budget plain files.
    ///
    /// Returns `None` when the leading block carries a BOM (`Encoding::Auto`)
    /// or triggers `BinaryPolicy::Notice`, handing back to the whole-file loader.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn scan_blocks(
        &mut self,
        s: &Searcher,
        caps: &SearchCapabilities,
        path: &[u8],
        show_name: bool,
        flush_at: usize,
        flush: &mut dyn Flush,
        mut blocks: decompress::Blocks,
    ) -> Option<FileOut> {
        let sep = s.o.rec_sep;
        let summary = caps.summaries_only;
        let need_heading = !summary && s.o.heading && show_name && !s.o.json;
        let mut hflush = HeadingFlusher::new(flush, path, &s.o, need_heading);

        let mut buf: Vec<u8> = Vec::with_capacity(blocks.block() * 2);
        let mut out: Vec<u8> = Vec::new();
        let mut records = 0u64;
        let mut selected = false;
        let mut total = 0u64;
        let mut settled_total = 0u64;
        let mut first = true;
        let mut ran_parallel = false;
        let mut early = false;
        let mut stream_err: Option<Vec<u8>> = None;
        let mut drop_block = |_: &[u8]| {};

        enum VerdictStream<'e> {
            Dense(DenseStream),
            Lit(&'e LitSet, LitStream),
            Every(bool),
        }

        let mut dense_choice: Option<(&LitSet, &Dense)> = if summary {
            match &s.p.engines {
                Engines::Fixed(ls) => s.p.dense.get_ref().map(|d| (ls, d.as_ref())),
                _ => None,
            }
        } else {
            None
        };

        let mut stream: Option<VerdictStream> = if summary && !s.o.only_matching {
            if s.p.every_line {
                Some(VerdictStream::Every(false))
            } else {
                match &s.p.engines {
                    Engines::Fixed(ls) => {
                        if dense_choice.is_some() {
                            None
                        } else {
                            Some(VerdictStream::Lit(ls, LitStream::default()))
                        }
                    }
                    Engines::Re { .. } => s
                        .p
                        .dense
                        .get_ref()
                        .map(|d| VerdictStream::Dense(DenseStream::new(d))),
                    _ => None,
                }
            }
        } else {
            None
        };

        loop {
            let more = match blocks.read_block(&mut buf) {
                Ok(more) => more,
                Err(e) => {
                    stream_err = Some(match e {
                        decompress::Refused::Io(io_e) => err_msg(path, io_e),
                        other => err_msg(path, other),
                    });
                    break;
                }
            };
            if first {
                first = false;
                if s.o.skip_binary && s.binary_at(&buf).is_some() {
                    if blocks.is_plain() && self.binary == BinaryPolicy::Skip {
                        stats_add(&crate::scan::STATS.files_searched, 1);
                        return Some(FileOut::empty(false, false));
                    }
                    return None;
                }
                if bom_encoding(&buf).is_some() && matches!(self.loader.encoding, Encoding::Auto) {
                    return None;
                }
                if summary
                    && s.o.count
                    && !s.o.quiet
                    && !s.o.files_with
                    && !s.o.files_without
                    && !s.o.stats
                    && !s.o.json
                    && !s.o.only_matching
                    && s.o.replace.is_none()
                    && s.o.max_count.is_none()
                    && sep == b'\n'
                    && blocks.is_plain()
                    && !s.o.multiline
                    && !s.p.every_line
                {
                    if let Engines::Fixed(ls) = &s.p.engines {
                        if ls.parallel_stream() {
                            if let Some((m, settled, file_bytes)) =
                                parallel_lit_summary(path, ls, sep, s.o.invert)
                            {
                                total = m;
                                settled_total = settled;
                                ran_parallel = true;
                                selected = if s.o.invert { settled > m } else { m > 0 };
                                self.last_input_bytes = file_bytes;
                                break;
                            }
                        }
                    }
                }
            }

            if let Some((ls, d)) = dense_choice.take() {
                let lit = ls.prefers_literal_stream()
                    || stream_is_dense(&buf, ls, sep)
                    || (blocks.is_plain() && mid_stream_dense(path, ls, sep).unwrap_or(false));
                stream = Some(if lit {
                    VerdictStream::Lit(ls, LitStream::default())
                } else {
                    VerdictStream::Dense(DenseStream::new(d))
                });
            }

            if let Some(stm) = stream.as_mut() {
                let need_settled = s.o.invert;
                let (m, settled) = match stm {
                    VerdictStream::Dense(dstm) => {
                        let d = s
                            .p
                            .dense
                            .get_ref()
                            .expect("dense stream selected on table");
                        dense_stream(d, sep, &buf, dstm, !more, need_settled)
                    }
                    VerdictStream::Lit(ls, lstm) => {
                        lit_stream(ls, sep, &buf, lstm, !more, need_settled)
                    }
                    VerdictStream::Every(open) => every_stream(sep, &buf, open, !more),
                };
                total += m;
                settled_total += settled;
                self.last_input_bytes += buf.len() as u64;
                buf.clear();
                selected = if s.o.invert {
                    settled_total > total
                } else {
                    total > 0
                };
                if selected && (s.o.quiet || s.o.files_with || (s.o.invert && s.o.files_without)) {
                    early = true;
                    break;
                }
                if !more {
                    break;
                }
                continue;
            }

            let boundary = match memrchr(sep, &buf) {
                Some(i) => i + 1,
                None if more => {
                    let cap = budget::heap().max(16 << 20);
                    if buf.len() > cap {
                        let r = decompress::Refused::Budget {
                            cap,
                            decompressed: true,
                        };
                        return Some(FileOut::err(err_msg(path, r)));
                    }
                    continue;
                }
                None => buf.len(),
            };

            if boundary > 0 {
                let oc = if summary {
                    s.scan_piece(
                        &buf[..boundary],
                        path,
                        show_name,
                        &mut out,
                        0,
                        &mut drop_block,
                        records,
                        None,
                        None,
                        false,
                    )
                } else {
                    s.scan_piece(
                        &buf[..boundary],
                        path,
                        show_name,
                        &mut out,
                        flush_at,
                        &mut hflush,
                        records,
                        None,
                        None,
                        need_heading,
                    )
                };
                selected |= oc.selected;
                total += oc.count;
                records += count_seps(sep, &buf[..boundary]);
                self.last_input_bytes += boundary as u64;
                if summary {
                    out.clear();
                } else if !out.is_empty() {
                    hflush.block(&out);
                    out.clear();
                }
                if oc.stop_all
                    || (selected
                        && !s.o.count
                        && (s.o.files_with || s.o.files_without)
                        && !s.o.stats
                        && !s.o.json)
                {
                    break;
                }
            }
            if !more {
                break;
            }
            buf.copy_within(boundary.., 0);
            buf.truncate(buf.len() - boundary);
        }

        if !out.is_empty() {
            hflush.block(&out);
        }

        // Check one more block on early-settled gzip streams to catch damaged trailers.
        if early && !blocks.is_plain() && stream_err.is_none() {
            let mut scratch = Vec::new();
            if let Err(e) = blocks.read_block(&mut scratch) {
                stream_err = Some(match e {
                    decompress::Refused::Io(io_e) => err_msg(path, io_e),
                    other => err_msg(path, other),
                });
            }
        }

        let err = match stream_err {
            Some(e) => Some(e),
            None if !early && blocks.trailing_garbage() => Some(err_gzip_garbage(path)),
            None => None,
        };

        let named = err.is_none() || (s.o.files_with && selected);
        if summary && named {
            let shown = if (stream.is_some() || ran_parallel) && s.o.invert {
                settled_total.saturating_sub(total)
            } else {
                total
            };
            let mut line = Vec::new();
            if s.o.count && err.is_none() && (shown > 0 || !s.o.omit_zero_count) {
                format_count_line(&mut line, path, show_name, shown, &s.o);
            } else if (s.o.files_with && selected) || (s.o.files_without && !selected) {
                push_name(&mut line, path, &s.o);
            }
            if !line.is_empty() {
                flush.block(&line);
            }
        }

        Some(FileOut {
            bytes: None,
            selected: if s.o.quiet && err.is_some() {
                false
            } else {
                selected
            },
            stop: false,
            err,
        })
    }
}

// ────────────────────────────────────────────────────────────────────────────
// Shared formatting & sizing helpers
// ────────────────────────────────────────────────────────────────────────────

pub(super) fn format_count_line(
    out: &mut Vec<u8>,
    name: &[u8],
    show_name: bool,
    total: u64,
    o: &Opts,
) {
    if show_name {
        push_path(out, name);
        out.push(o.name_sep);
    }
    push_u64(out, total);
    out.push(o.rec_sep);
}

fn stream_block_size() -> usize {
    match budget::pressure() {
        budget::Pressure::Critical => 128 << 10,
        budget::Pressure::High => 256 << 10,
        _ => match budget::heap() {
            0 => STREAM_FLUSH,
            cap => (cap / 8).clamp(64 << 10, 4 << 20),
        },
    }
}

/// Concurrency cap for chunking one buffer: honors explicit `-j`, otherwise
/// adapts to memory-bandwidth limits, live memory pressure, and host CPU load.
fn chunk_workers(s: &Searcher, buf: &[u8]) -> usize {
    if let Some(n) = explicit_threads() {
        return n;
    }
    budget::chunk_threads(max_threads(), s.bandwidth_bound(buf))
}

fn piece_bytes(s: &Searcher, buf: &[u8], factor: usize) -> usize {
    let factor = factor.max(1) as u64;
    let heap = budget::heap() as u64;
    if heap == 0 || s.bandwidth_bound(buf) {
        return CHUNK_MIN;
    }
    let pieces = (buf.len() / CHUNK_MIN).clamp(1, CHUNK_MAX);
    let width = pieces.min(chunk_workers(s, buf)).max(1) as u64;
    ((heap / (width * factor)).max(PIECE_MIN as u64) as usize).min(CHUNK_MIN)
}

fn chunk_count(s: &Searcher, buf: &[u8], factor: usize) -> usize {
    (buf.len() / piece_bytes(s, buf, factor)).clamp(1, CHUNK_MAX)
}

fn measured_factor(out: usize, inp: usize, fallback: usize) -> usize {
    if inp == 0 {
        return fallback.max(1);
    }
    out.div_ceil(inp).max(1)
}

fn head_bound(buf: &[u8]) -> usize {
    if buf.is_empty() {
        return 0;
    }
    let at = FIRST_CHUNK.min(buf.len());
    let end = at.saturating_add(HEAD_PROBE).min(buf.len());
    match memchr(b'\n', &buf[at..end]) {
        Some(j) => at + j + 1,
        None => buf.len(),
    }
}

fn even_bounds(buf: &[u8], want: usize) -> Vec<usize> {
    if want <= 1 {
        return vec![0, buf.len()];
    }
    let mut bounds = Vec::with_capacity(want + 1);
    bounds.push(0);
    let span = buf.len();
    for k in 1..want {
        let at = span / want * k;
        let start = match memchr(b'\n', &buf[at..]) {
            Some(j) => at + j + 1,
            None => buf.len(),
        };
        if start > *bounds.last().unwrap() && start < buf.len() {
            bounds.push(start);
        }
    }
    bounds.push(buf.len());
    bounds
}

fn verdict_probe(buf: &[u8]) -> usize {
    const PROBE: usize = 64 << 10;
    let at = PROBE.min(buf.len());
    match memchr(b'\n', &buf[at..]) {
        Some(j) if at + j + 1 < buf.len() => at + j + 1,
        _ => 0,
    }
}

// ────────────────────────────────────────────────────────────────────────────
// Parallel verdict (`-l`, `-L`) on the unified pool
// ────────────────────────────────────────────────────────────────────────────

pub(super) fn parallel_verdict(s: &Searcher, buf: &[u8], name: &[u8], show_name: bool) -> bool {
    let probe = verdict_probe(buf);
    if probe > 0 {
        let mut out = Vec::new();
        let oc = s.scan_from(
            &buf[..probe],
            name,
            show_name,
            &mut out,
            0,
            &mut |_: &[u8]| {},
            0,
            None,
        );
        if oc.selected {
            return true;
        }
    }
    let rem = &buf[probe..];
    if rem.is_empty() {
        return false;
    }
    let want = chunk_count(s, rem, 1);
    let bounds = even_bounds(rem, want);
    let n = bounds.len() - 1;
    let workers = chunk_workers(s, rem).min(n);
    pool::parallel_any(n, workers, |j| {
        let mut out = Vec::new();
        s.scan_from(
            &rem[bounds[j]..bounds[j + 1]],
            name,
            show_name,
            &mut out,
            0,
            &mut |_: &[u8]| {},
            0,
            None,
        )
        .selected
    })
}

// ────────────────────────────────────────────────────────────────────────────
// Parallel ordered chunk scan on the unified pool
// ────────────────────────────────────────────────────────────────────────────

struct ChunkOut {
    out: Vec<u8>,
    spans: Vec<(u32, u32, u32)>,
    selected: bool,
    json_bytes: u64,
    json_lines: u64,
    json_matches: u64,
}

#[derive(Default)]
struct JsonTotals {
    begun: bool,
    bytes: u64,
    lines: u64,
    matches: u64,
}

impl JsonTotals {
    #[inline]
    fn ensure_begin(&mut self, name: &[u8], emit: &mut dyn Flush) {
        if !self.begun {
            self.begun = true;
            let mut begin = Vec::with_capacity(name.len() + 64);
            push_json_begin(&mut begin, name);
            let n = begin.len() as u64;
            stats_add(&STATS.bytes_printed, n);
            self.bytes += n;
            emit.block(&begin);
        }
    }
}

/// Emit one chunk's formatted bytes interleaved with zero-copy deferred spans.
fn emit_chunk(out: &[u8], spans: &[(u32, u32, u32)], chunk: &[u8], emit: &mut dyn Flush, sep: u8) {
    let mut at = 0usize;
    for &(pos, off, len) in spans {
        let (pos, off, len) = (pos as usize, off as usize, len as usize);
        match out.get(pos) {
            Some(&b) if b == sep => {
                emit.record_after(&out[at..pos], &chunk[off..off + len], Some(sep));
                at = pos + 1;
            }
            _ => {
                emit.record_after(&out[at..pos], &chunk[off..off + len], None);
                at = pos;
            }
        }
    }
    if at < out.len() {
        emit.block(&out[at..]);
    }
}

#[allow(clippy::too_many_arguments)]
fn scan_remainder_serial(
    s: &Searcher,
    head: &[u8],
    rem: &[u8],
    name: &[u8],
    show_name: bool,
    line_base: u64,
    byte_base: usize,
    counting: bool,
    need_heading: bool,
    json: bool,
    jtot: &mut JsonTotals,
    hflush: &mut HeadingFlusher<'_>,
) -> (bool, u64) {
    let base = line_base
        + if s.o.line_number || json {
            count_newlines(head)
        } else {
            0
        };
    let mut out = Vec::new();
    let oc = s.scan_piece_meta(
        rem,
        name,
        show_name,
        &mut out,
        if counting || json { 0 } else { STREAM_FLUSH },
        hflush,
        None,
        None,
        PieceMeta {
            line_base: base,
            byte_base,
            heading_handled: need_heading,
            is_chunk: true,
            json_chunk: json,
        },
    );
    if !counting && !out.is_empty() {
        if json {
            jtot.ensure_begin(name, hflush);
        }
        hflush.block(&out);
    }
    jtot.bytes += oc.json_bytes;
    jtot.lines += oc.json_lines;
    jtot.matches += oc.json_matches;
    (oc.selected, oc.count)
}

/// Scan `buf` as ordered line-aligned chunks on the unified pool, returning
/// `(selected, total_matches, json_totals)`.
fn scan_chunks_inner(
    s: &Searcher,
    caps: &SearchCapabilities,
    buf: &[u8],
    name: &[u8],
    show_name: bool,
    line_base: u64,
    emit: &mut dyn Flush,
) -> (bool, u64, JsonTotals) {
    let json = s.o.json;
    let counting = s.o.count && !json;
    let need_heading = !counting && s.o.heading && show_name && !json;
    let mut hflush = HeadingFlusher::new(emit, name, &s.o, need_heading);
    let mut jtot = JsonTotals::default();

    // Phase 1: Scan and immediately emit the small head chunk on this thread.
    let head_end = head_bound(buf);
    let head_slice = &buf[..head_end];
    let hoc = if counting {
        let mut scratch = Vec::new();
        s.scan_piece_meta(
            head_slice,
            name,
            show_name,
            &mut scratch,
            0,
            &mut |_: &[u8]| {},
            None,
            None,
            PieceMeta {
                line_base,
                byte_base: 0,
                heading_handled: false,
                is_chunk: true,
                json_chunk: false,
            },
        )
    } else if json {
        let mut head_buf = Vec::new();
        let oc = s.scan_piece_meta(
            head_slice,
            name,
            show_name,
            &mut head_buf,
            0,
            &mut |_: &[u8]| {},
            None,
            None,
            PieceMeta {
                line_base,
                byte_base: 0,
                heading_handled: false,
                is_chunk: true,
                json_chunk: true,
            },
        );
        if !head_buf.is_empty() {
            jtot.ensure_begin(name, &mut hflush);
            hflush.block(&head_buf);
        }
        jtot.bytes += oc.json_bytes;
        jtot.lines += oc.json_lines;
        jtot.matches += oc.json_matches;
        oc
    } else {
        let mut head_buf = Vec::new();
        let oc = s.scan_piece_meta(
            head_slice,
            name,
            show_name,
            &mut head_buf,
            STREAM_FLUSH,
            &mut hflush,
            None,
            None,
            PieceMeta {
                line_base,
                byte_base: 0,
                heading_handled: need_heading,
                is_chunk: true,
                json_chunk: false,
            },
        );
        if !head_buf.is_empty() {
            hflush.block(&head_buf);
        }
        oc
    };
    let head_out = hflush.bytes;
    let mut selected = hoc.selected;
    let total = hoc.count;

    let rem = &buf[head_end..];
    if rem.is_empty() {
        return (selected, total, jtot);
    }

    // Phase 2: Size remainder chunks from measured head output expansion.
    let zero_copy_bulk = !counting
        && !json
        && !s.o.stats
        && !show_name
        && !s.o.line_number
        && !s.o.color
        && !s.o.only_matching
        && s.o.replace.is_none()
        && s.o.invert;
    let factor = if zero_copy_bulk {
        1
    } else {
        measured_factor(head_out, head_end, caps.output_factor)
    };
    let dense_output = !counting && !zero_copy_bulk && head_out > head_end / 4;
    let piece = if dense_output {
        piece_bytes(s, rem, factor).min(DENSE_PIECE_MAX)
    } else {
        piece_bytes(s, rem, factor)
    };
    let want = (rem.len() / piece).clamp(1, CHUNK_MAX);
    let workers = chunk_workers(s, buf);
    let initial_window = budget::window(piece.saturating_mul(factor), want.min(workers));

    if want <= 1 || initial_window <= 1 || workers <= 1 {
        let (sel, cnt) = scan_remainder_serial(
            s,
            head_slice,
            rem,
            name,
            show_name,
            line_base,
            head_end,
            counting,
            need_heading,
            json,
            &mut jtot,
            &mut hflush,
        );
        return (selected || sel, total + cnt, jtot);
    }

    // Phase 2b: Zero-barrier lock-free parallel `-c` (order does not matter!).
    if counting && !json {
        let bounds = even_bounds(rem, want);
        let n = bounds.len() - 1;
        if n <= 1 {
            let (sel, cnt) = scan_remainder_serial(
                s,
                head_slice,
                rem,
                name,
                show_name,
                line_base,
                head_end,
                true,
                need_heading,
                false,
                &mut jtot,
                &mut hflush,
            );
            return (selected || sel, total + cnt, jtot);
        }
        let next = AtomicUsize::new(0);
        let par_total = AtomicU64::new(0);
        let par_sel = AtomicBool::new(false);
        pool::run_bounded(workers.min(n), || {
            let mut local_total = 0u64;
            let mut local_sel = false;
            let mut scratch = Vec::new();
            let mut drop_cb = |_: &[u8]| {};
            loop {
                let j = next.fetch_add(1, Ordering::Relaxed);
                if j >= n {
                    break;
                }
                let chunk = &rem[bounds[j]..bounds[j + 1]];
                let oc = s.scan_piece_meta(
                    chunk,
                    name,
                    show_name,
                    &mut scratch,
                    0,
                    &mut drop_cb,
                    None,
                    None,
                    PieceMeta {
                        line_base: 0,
                        byte_base: head_end + bounds[j],
                        heading_handled: false,
                        is_chunk: true,
                        json_chunk: false,
                    },
                );
                local_total += oc.count;
                local_sel |= oc.selected;
            }
            if local_total > 0 {
                par_total.fetch_add(local_total, Ordering::Relaxed);
            }
            if local_sel {
                par_sel.store(true, Ordering::Relaxed);
            }
        });
        return (
            selected || par_sel.load(Ordering::Relaxed),
            total + par_total.load(Ordering::Relaxed),
            jtot,
        );
    }

    let bounds = even_bounds(rem, want);
    let n = bounds.len() - 1;
    if n <= 1 {
        let (sel, cnt) = scan_remainder_serial(
            s,
            head_slice,
            rem,
            name,
            show_name,
            line_base,
            head_end,
            counting,
            need_heading,
            json,
            &mut jtot,
            &mut hflush,
        );
        return (selected || sel, total + cnt, jtot);
    }

    // Phase 2c: Zero-Phase-3 single-DRAM-pass fused `-n` for sparse/moderate
    // line-numbered scans! Each worker scans + counts newlines in L2-hot 256 KiB
    // tiles in ONE pass, avoiding the full-file Phase-3 newline pre-pass.
    if s.can_fused_line_hits() && head_out <= head_end / 32 {
        let head_nl = count_newlines(head_slice);
        let active_workers = workers.min(n);
        let in_flight = (active_workers * 2).min(32).min(n).max(1);
        let mut prefix = Vec::new();
        if show_name {
            push_path(&mut prefix, name);
            prefix.push(if s.o.name_sep == 0 { 0 } else { b':' });
        }
        let mut acc_nl = line_base + head_nl;
        let mut emit_buf = Vec::new();
        pool::run_ordered_pipelined(
            n,
            active_workers,
            in_flight,
            || (),
            |_, j| {
                let chunk = &rem[bounds[j]..bounds[j + 1]];
                s.scan_chunk_line_hits(chunk, j + 1 < n)
            },
            |j, (hits, chunk_nl)| {
                if !hits.is_empty() {
                    selected = true;
                    let chunk = &rem[bounds[j]..bounds[j + 1]];
                    emit_buf.clear();
                    for (rel_nl, ls, le) in hits {
                        if !prefix.is_empty() {
                            emit_buf.extend_from_slice(&prefix);
                        }
                        push_u64(&mut emit_buf, acc_nl + rel_nl + 1);
                        emit_buf.push(b':');
                        emit_buf.extend_from_slice(&chunk[ls as usize..le as usize]);
                        emit_buf.push(b'\n');
                        if emit_buf.len() >= STREAM_FLUSH {
                            hflush.block(&emit_buf);
                            emit_buf.clear();
                        }
                    }
                    if !emit_buf.is_empty() {
                        hflush.block(&emit_buf);
                    }
                }
                acc_nl += chunk_nl;
                true
            },
        );
        let _ = hflush.heading_pending();
        return (selected, total, jtot);
    }

    // Phase 3: Compute line-number bases across chunks `0..n-1` in parallel
    // (the final chunk's own newline count is never needed as a later base).
    let bases: Vec<u64> = if s.o.line_number || json {
        let head_nl = count_newlines(head_slice);
        let need = n - 1;
        let atomic_counts: Vec<AtomicU64> = (0..need).map(|_| AtomicU64::new(0)).collect();
        let next = AtomicUsize::new(0);
        pool::run_bounded(workers.min(need).max(1), || loop {
            let j = next.fetch_add(1, Ordering::Relaxed);
            if j >= need {
                break;
            }
            atomic_counts[j].store(
                count_newlines(&rem[bounds[j]..bounds[j + 1]]),
                Ordering::Relaxed,
            );
        });
        let mut out = Vec::with_capacity(n);
        let mut acc = head_nl;
        out.push(acc);
        for c in atomic_counts {
            acc += c.into_inner();
            out.push(acc);
        }
        out
    } else {
        vec![0u64; n]
    };

    // Phase 4: Single-launch pipelined ordered parallel scan on the unified pool.
    // Eliminates inter-window barriers and overlaps ordered I/O emission with scanning.
    let actual_piece = (rem.len() / n).max(1);
    let active_workers = workers.min(n);
    let max_window = if dense_output {
        active_workers.min(8)
    } else if head_out == 0 {
        (active_workers * 2).min(32).min(n)
    } else {
        active_workers
    };
    let in_flight = budget::window(actual_piece.saturating_mul(factor), max_window).max(1);
    let buf_pool: Mutex<Vec<Vec<u8>>> = Mutex::new(Vec::new());

    pool::run_ordered_pipelined(
        n,
        active_workers,
        in_flight,
        || (),
        |_, j| {
            let chunk = &rem[bounds[j]..bounds[j + 1]];
            let mut out = buf_pool
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .pop()
                .unwrap_or_else(|| {
                    if head_out == 0 || zero_copy_bulk {
                        Vec::new()
                    } else {
                        let est = (chunk.len() as u128 * head_out as u128)
                            / head_end.max(1) as u128;
                        Vec::with_capacity(est.min(chunk.len() as u128) as usize)
                    }
                });
            out.clear();
            let mut defer = Defer::default();
            let oc = s.scan_piece_meta(
                chunk,
                name,
                show_name,
                &mut out,
                0,
                &mut |_: &[u8]| {},
                if json || s.o.stats { None } else { Some(&mut defer) },
                None,
                PieceMeta {
                    line_base: line_base + bases[j],
                    byte_base: head_end + bounds[j],
                    heading_handled: need_heading,
                    is_chunk: true,
                    json_chunk: json,
                },
            );
            ChunkOut {
                out,
                spans: defer.spans,
                selected: oc.selected,
                json_bytes: oc.json_bytes,
                json_lines: oc.json_lines,
                json_matches: oc.json_matches,
            }
        },
        |j, mut part| {
            if !part.out.is_empty() || !part.spans.is_empty() {
                if json {
                    jtot.ensure_begin(name, &mut hflush);
                }
                emit_chunk(
                    &part.out,
                    &part.spans,
                    &rem[bounds[j]..bounds[j + 1]],
                    &mut hflush,
                    s.o.rec_sep,
                );
            }
            jtot.bytes += part.json_bytes;
            jtot.lines += part.json_lines;
            jtot.matches += part.json_matches;
            if part.out.capacity() > 0
                && part.out.capacity() <= actual_piece * 2
                && budget::pressure() < budget::Pressure::High
            {
                part.out.clear();
                let mut pool = buf_pool.lock().unwrap_or_else(|e| e.into_inner());
                if pool.len() < max_window.min(8) {
                    pool.push(part.out);
                }
            }
            selected |= part.selected;
            if (j & 7) == 7 {
                budget::refresh_if_due();
            }
            true
        },
    );

    let _ = hflush.heading_pending();
    (selected, total, jtot)
}

#[cfg(test)]
pub(super) fn scan_chunks(
    s: &Searcher,
    caps: &SearchCapabilities,
    buf: &[u8],
    name: &[u8],
    show_name: bool,
    line_base: u64,
    emit: &mut dyn Flush,
) -> (bool, u64) {
    let (sel, tot, _) = scan_chunks_inner(s, caps, buf, name, show_name, line_base, emit);
    (sel, tot)
}

/// Scan a whole buffer in parallel chunks, emit its single `--json` `end` or
/// `-c` summary line if asked, and update per-file `--stats` counters once.
pub(super) fn scan_chunked(
    s: &Searcher,
    caps: &SearchCapabilities,
    buf: &[u8],
    name: &[u8],
    show_name: bool,
    emit: &mut dyn Flush,
) -> (bool, u64) {
    let started = s.o.json.then(std::time::Instant::now);
    let (selected, total, jtot) = scan_chunks_inner(s, caps, buf, name, show_name, 0, emit);
    stats_add(&STATS.files_searched, 1);
    stats_add(&STATS.bytes_searched, buf.len() as u64);
    if selected {
        stats_add(&STATS.files_with_matches, 1);
    }
    if s.o.json {
        if jtot.begun {
            let nanos = started.map_or(0, |t| t.elapsed().as_nanos() as u64);
            let mut end = Vec::with_capacity(256);
            push_json_end(
                &mut end,
                name,
                nanos,
                selected,
                buf.len(),
                jtot.bytes,
                jtot.lines,
                jtot.matches,
            );
            emit.block(&end);
        }
    } else if s.o.count && (total > 0 || !s.o.omit_zero_count) {
        let mut line = Vec::new();
        format_count_line(&mut line, name, show_name, total, &s.o);
        emit.block(&line);
    }
    (selected, total)
}

// ────────────────────────────────────────────────────────────────────────────
// Parallel clean-cut context scan (`-C` / `-A` / `-B` on large single files)
// ────────────────────────────────────────────────────────────────────────────

fn back_lines(buf: &[u8], pos: usize, n: usize) -> usize {
    let mut cur = pos;
    let mut backed = 0usize;
    while backed < n && cur > 0 {
        cur = match memrchr(b'\n', &buf[..cur - 1]) {
            Some(j) => j + 1,
            None => 0,
        };
        backed += 1;
    }
    cur
}

fn advance_n_lines(buf: &[u8], pos: usize, n: usize) -> Option<usize> {
    let mut cur = pos;
    for _ in 0..n {
        let nl = memchr(b'\n', &buf[cur..])?;
        cur += nl + 1;
    }
    (cur < buf.len()).then_some(cur)
}

/// Find a clean context cut point near `nominal` (`nominal < buf.len()`), where
/// `before + after + 1` consecutive non-matching lines guarantee that:
/// - No match before the cut can pull after-context past the cut.
/// - No match after the cut can pull before-context before the cut.
/// - At least one unprinted non-matching line sits strictly between the last
///   possible output of the left chunk and the first possible output of the
///   right chunk, making `--\n` between non-empty adjacent chunks exact.
/// Returns `(cut, gap_end)` where `gap_end >= cut` is the end of the clean gap.
fn find_clean_cut(s: &Searcher, buf: &[u8], nominal: usize) -> Option<(usize, usize)> {
    let before = s.o.before;
    let after = s.o.after;
    let need = before.checked_add(after)?.checked_add(1)?;
    if need > 1024 || nominal >= buf.len() {
        return None;
    }
    let start = nominal + memchr(b'\n', &buf[nominal..])? + 1;
    if start >= buf.len() {
        return None;
    }
    // Fast path: check the very first `need`-line window in one SIMD pass.
    if let Some(win_end) = advance_n_lines(buf, start, need) {
        if !s.buffer_has_match(&buf[start..win_end]) {
            return Some((back_lines(buf, win_end, before), win_end));
        }
    }
    // Fallback: slide line-by-line up to 256 KiB looking for `need` consecutive
    // non-matching lines (passing each line with its `\n` so empty lines work).
    let probe_end = (start + (256 << 10)).min(buf.len());
    let mut cur = start;
    let mut clean = 0usize;
    while cur < probe_end {
        let nl = memchr(b'\n', &buf[cur..probe_end])?;
        let next = cur + nl + 1;
        if s.buffer_has_match(&buf[cur..next]) {
            clean = 0;
        } else {
            clean += 1;
            if clean == need && next < buf.len() {
                return Some((back_lines(buf, next, before), next));
            }
        }
        cur = next;
    }
    None
}

/// Parallel clean-cut context scan for large single files.
///
/// Places chunk boundaries inside gaps of `before + after + 1` consecutive
/// non-matching lines so every chunk is strictly self-contained and disjoint,
/// then scans all chunks in parallel in one pass (skipping non-matching chunks
/// via `buffer_has_match`). Returns `None` if no clean cuts exist (e.g. every
/// line matches) so the caller falls back cleanly to serial streaming.
pub(super) fn scan_chunked_context(
    s: &Searcher,
    buf: &[u8],
    name: &[u8],
    show_name: bool,
    emit: &mut dyn Flush,
) -> Option<bool> {
    if s.p.every_line {
        return None;
    }
    let piece = (2 << 20).min(CHUNK_MIN);
    let mut cuts = Vec::with_capacity((buf.len() / piece).min(CHUNK_MAX) + 2);
    cuts.push(0usize);
    let mut nominal = piece;
    while nominal < buf.len() && cuts.len() < CHUNK_MAX {
        if let Some((cut, gap_end)) = find_clean_cut(s, buf, nominal) {
            if cut > *cuts.last().unwrap() && cut < buf.len() {
                cuts.push(cut);
                nominal = gap_end.max(cut).saturating_add(piece);
                continue;
            }
        }
        nominal = nominal.saturating_add(piece);
    }
    cuts.push(buf.len());

    let n = cuts.len() - 1;
    let workers = chunk_workers(s, buf).min(n);
    if n <= 1 || workers <= 1 {
        return None;
    }

    // Compute line bases across chunks `0..n-1` in parallel when `-n` is set.
    let chunk_bases: Vec<u64> = if s.o.line_number {
        let need = n - 1;
        let counts: Vec<AtomicU64> = (0..need).map(|_| AtomicU64::new(0)).collect();
        let idx = AtomicUsize::new(0);
        pool::run_bounded(workers.min(need).max(1), || loop {
            let j = idx.fetch_add(1, Ordering::Relaxed);
            if j >= need {
                break;
            }
            counts[j].store(
                count_newlines(&buf[cuts[j]..cuts[j + 1]]),
                Ordering::Relaxed,
            );
        });
        let mut out = Vec::with_capacity(n);
        let mut acc = 0u64;
        out.push(0);
        for c in counts {
            acc += c.into_inner();
            out.push(acc);
        }
        out
    } else {
        Vec::new()
    };

    // Scan clean-cut chunks in parallel and emit non-empty chunk outputs in
    // order separated by `--\n`.
    let need_heading = s.o.heading && show_name;
    let mut hflush = HeadingFlusher::new(emit, name, &s.o, need_heading);
    let mut any_emitted = false;
    let max_window = budget::window(piece * 2, workers.min(8));
    pool::run_ordered_windowed(
        n,
        workers,
        max_window,
        || (),
        |_, j| {
            let chunk = &buf[cuts[j]..cuts[j + 1]];
            if !s.buffer_has_match(chunk) {
                return Vec::new();
            }
            let mut out = Vec::new();
            let _ = s.scan_piece_meta(
                chunk,
                name,
                show_name,
                &mut out,
                0,
                &mut |_: &[u8]| {},
                None,
                None,
                PieceMeta {
                    line_base: if s.o.line_number { chunk_bases[j] } else { 0 },
                    byte_base: cuts[j],
                    heading_handled: need_heading,
                    is_chunk: true,
                    json_chunk: false,
                },
            );
            out
        },
        |_k, outs| {
            for out in outs {
                if !out.is_empty() {
                    if any_emitted {
                        hflush.block(b"--\n");
                    }
                    hflush.block(&out);
                    any_emitted = true;
                }
            }
            budget::refresh_if_due();
            Some(budget::window(piece * 2, max_window))
        },
    );
    let _ = hflush.heading_pending();
    Some(any_emitted)
}

// ────────────────────────────────────────────────────────────────────────────
// Plain-file stream helpers (`--no-mmap` / non-Unix)
// ────────────────────────────────────────────────────────────────────────────

fn mid_stream_dense(path: &[u8], ls: &LitSet, sep: u8) -> Option<bool> {
    const SAMPLE: usize = 1 << 20;
    let mut f = open_file(path).ok()?;
    let size = f.metadata().ok()?.len();
    if size < SAMPLE as u64 {
        return None;
    }
    f.seek(SeekFrom::Start(size / 2)).ok()?;
    let mut buf = vec![0u8; SAMPLE];
    let mut filled = 0usize;
    while filled < SAMPLE {
        match f.read(&mut buf[filled..]) {
            Ok(0) => break,
            Ok(n) => filled += n,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(_) => return None,
        }
    }
    Some(stream_is_dense(&buf[..filled], ls, sep))
}

fn next_record_start(f: &mut std::fs::File, from: u64, size: u64) -> io::Result<Option<u64>> {
    let mut probe = [0u8; 64 << 10];
    let mut pos = from;
    while pos < size {
        let want = (size - pos).min(probe.len() as u64) as usize;
        f.seek(SeekFrom::Start(pos))?;
        let n = f.read(&mut probe[..want])?;
        if n == 0 {
            break;
        }
        if let Some(i) = memchr(b'\n', &probe[..n]) {
            return Ok(Some(pos + i as u64 + 1));
        }
        pos += n as u64;
    }
    Ok(None)
}

/// Parallel record-aligned `-c` literal summary for large non-mmap plain files,
/// scheduled cleanly onto the unified pool (no ad-hoc `std::thread::scope`).
fn parallel_lit_summary(
    path: &[u8],
    ls: &LitSet,
    sep: u8,
    invert: bool,
) -> Option<(u64, u64, u64)> {
    let mut f = open_file(path).ok()?;
    let size = metadata(path).ok()?.len();
    if size < PAR_LIT_MIN {
        return None;
    }
    let mut head = [0u8; 64 << 10];
    let n = f.read(&mut head).ok()?;
    if memchr(0, &head[..n]).is_some() || bom_encoding(&head[..n]).is_some() {
        return None;
    }
    let mut bounds = vec![0u64];
    let mut nominal = PAR_LIT_CHUNK;
    while nominal < size {
        let Some(p) = next_record_start(&mut f, nominal, size).ok()? else {
            break;
        };
        let last = *bounds.last().unwrap();
        if p >= size {
            break;
        }
        if p > last {
            if p - last > PAR_LIT_MAX_CHUNK {
                return None;
            }
            bounds.push(p);
        }
        nominal = p.saturating_add(PAR_LIT_CHUNK);
    }
    let last = *bounds.last().unwrap();
    if last != size {
        if size - last > PAR_LIT_MAX_CHUNK {
            return None;
        }
        bounds.push(size);
    }
    let chunks = bounds.len() - 1;
    if chunks == 0 {
        return Some((0, 0, size));
    }

    let budget_workers = match budget::heap() {
        0 => 8,
        h => (h / (PAR_LIT_CHUNK as usize * 2)).clamp(1, 8),
    };
    let cap = explicit_threads().unwrap_or_else(|| budget::chunk_threads(max_threads(), true));
    let workers = cap.min(budget_workers).min(chunks).max(1);
    let next = AtomicUsize::new(0);
    let failed = AtomicBool::new(false);
    let totals: Mutex<(u64, u64)> = Mutex::new((0, 0));

    pool::run_bounded(workers, || {
        let Ok(mut f) = open_file(path) else {
            failed.store(true, Ordering::Relaxed);
            return;
        };
        let mut buf = Vec::new();
        let (mut local_hits, mut local_settled) = (0u64, 0u64);
        while !failed.load(Ordering::Relaxed) {
            let i = next.fetch_add(1, Ordering::Relaxed);
            if i >= chunks {
                break;
            }
            let len = (bounds[i + 1] - bounds[i]) as usize;
            buf.resize(len, 0);
            if f.seek(SeekFrom::Start(bounds[i])).is_err() || f.read_exact(&mut buf).is_err() {
                failed.store(true, Ordering::Relaxed);
                return;
            }
            let mut st = LitStream::default();
            let (m, s) = lit_stream(ls, sep, &buf, &mut st, true, invert);
            local_hits += m;
            local_settled += s;
        }
        let mut g = totals.lock().unwrap_or_else(|e| e.into_inner());
        g.0 += local_hits;
        g.1 += local_settled;
    });

    if failed.load(Ordering::Relaxed) {
        return None;
    }
    let (hits, settled) = totals.into_inner().unwrap_or_else(|e| e.into_inner());
    Some((hits, settled, size))
}
