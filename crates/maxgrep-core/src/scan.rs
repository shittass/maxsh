//! The per-file scanner: one pass over a whole buffer, with the line structure
//! derived only where a match actually is.
//!
//! Three strategies, chosen per invocation and per buffer:
//!
//! 1. **Candidate jump** (no context, no `-v`): the prefilter's SIMD skip walks
//!    from one literal occurrence to the next; everything between hits is never
//!    looked at, and the line containing a hit is verified once. This is the
//!    shape a code search takes, and it is the hot path.
//! 2. **Dense pass**: when the pattern matches most lines, one engine call per
//!    match costs more than the match, so the flat table from `engine::Dense`
//!    walks the run of complete lines byte by byte.
//! 3. **Sequential records**: context (`-A`/`-B`/`-C`), `-v`, and `-o` need
//!    every record in order.

use memchr::{memchr, memrchr};
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;

use crate::engine::{
    count_newlines, count_seps, step_index, ClassFactor, Dense, Engines, LitSet, Program,
    ReCacheGuard, RevSuffix, Skip,
};
use crate::walk::Encoding;

/// Run-wide counters for `--stats`, which ripgrep reports after the results.
///
/// They are global because the three paths that reach stdout — the scanner's
/// direct flush, the walk's shared queue, and a worker's own buffer — each write
/// a block, and one counter counts every block once wherever it came from. Each
/// increment is behind `on`, which is the flag itself: a run without `--stats`
/// pays one relaxed load per block, and nothing per record.
pub struct Stats {
    pub on: AtomicBool,
    /// Bytes written to stdout, counted where a block is written, which is the
    /// only place that sees the group separators too.
    pub bytes_printed: AtomicU64,
    /// Bytes of the files searched, counted per file rather than per chunk.
    pub bytes_searched: AtomicU64,
    /// Match occurrences, which is more than one on a line that matches twice.
    pub matches: AtomicU64,
    /// Lines with at least one match.
    pub matched_lines: AtomicU64,
    pub files_searched: AtomicU64,
    pub files_with_matches: AtomicU64,
    /// Nanoseconds spent inside the scans, summed over files.
    pub search_nanos: AtomicU64,
}

pub static STATS: Stats = Stats {
    on: AtomicBool::new(false),
    bytes_printed: AtomicU64::new(0),
    bytes_searched: AtomicU64::new(0),
    matches: AtomicU64::new(0),
    matched_lines: AtomicU64::new(0),
    files_searched: AtomicU64::new(0),
    files_with_matches: AtomicU64::new(0),
    search_nanos: AtomicU64::new(0),
};

/// One `--json` object under `-U`: the first record's line number, the byte
/// range it covers, each match's own span within that range, and whether any of
/// those matches covers more than one record — which is what decides how far the
/// object may grow (see `scan_multiline`).
type JsonGroup = (u64, usize, usize, Vec<(usize, usize)>, bool);

/// Whether a `--heading` line has been written, which decides whether the next
/// one is preceded by the blank line that separates file groups in standalone
/// scans. Multi-file drivers that route through `SharedOut` normalize the blank
/// line in output order instead.
static HEADING_PRINTED: AtomicBool = AtomicBool::new(false);

/// Reset per-run scan counters and heading state for daemon reentrancy.
pub fn reset_scan_state() {
    HEADING_PRINTED.store(false, Ordering::Relaxed);
    STATS.on.store(false, Ordering::Relaxed);
    STATS.bytes_printed.store(0, Ordering::Relaxed);
    STATS.bytes_searched.store(0, Ordering::Relaxed);
    STATS.matches.store(0, Ordering::Relaxed);
    STATS.matched_lines.store(0, Ordering::Relaxed);
    STATS.files_searched.store(0, Ordering::Relaxed);
    STATS.files_with_matches.store(0, Ordering::Relaxed);
    STATS.search_nanos.store(0, Ordering::Relaxed);
}

/// Format one file's `--heading` line into `out` (with colour and terminator),
/// used by chunked/block-streamed file drivers so headings are emitted once in
/// order rather than raced across chunks.
pub(crate) fn push_heading(out: &mut Vec<u8>, name: &[u8], o: &Opts) {
    let lead = if HEADING_PRINTED.swap(true, Ordering::Relaxed) {
        out.push(b'\n');
        1usize
    } else {
        0usize
    };
    if o.color {
        out.extend_from_slice(PATH_STYLE);
    }
    let before = out.len();
    crate::walk::push_path(out, name);
    let path_len = out.len() - before;
    if o.color {
        out.extend_from_slice(RESET);
    }
    out.push(if o.name_sep == 0 { 0 } else { o.rec_sep });
    if o.stats {
        stats_add(&STATS.bytes_printed, (lead + path_len + 1) as u64);
    }
}

/// Add to one counter, when `--stats` asked for the counters at all.
#[inline]
pub fn stats_add(counter: &AtomicU64, n: u64) {
    if STATS.on.load(Ordering::Relaxed) {
        counter.fetch_add(n, Ordering::Relaxed);
    }
}

/// Append one string the way ripgrep's JSON writes it: as text when the bytes
/// are UTF-8, and base64 when they are not, which is how a non-UTF-8 path or
/// line survives the round trip.
fn json_string(out: &mut Vec<u8>, bytes: &[u8]) {
    match std::str::from_utf8(bytes) {
        Ok(s) => {
            out.extend_from_slice(b"{\"text\":\"");
            json_escape(out, s.as_bytes());
            out.extend_from_slice(b"\"}");
        }
        Err(_) => {
            out.extend_from_slice(b"{\"bytes\":\"");
            base64(out, bytes);
            out.extend_from_slice(b"\"}");
        }
    }
}

/// A file's path as a JSON string.
///
/// `--path-separator` does not reach this field: ripgrep prints the path it
/// opened in `--json` and applies the requested byte to the text output only —
/// measured on 14.1.1 and 15.1.0, where `--path-separator=@ --json` reports
/// `s\g.txt` and `s/g.txt` respectively while the same run's match line says
/// `s@g.txt`.
fn json_path(out: &mut Vec<u8>, name: &[u8]) {
    json_string(out, name);
}

/// The byte that ends a line holding nothing but a path.
///
/// `-l`, `-L` and `--files` print paths and nothing else, and ripgrep's `--null`
/// terminates each of them with a NUL instead of a line end — the same flag
/// that puts a NUL between a path and the count `-c` prints beside it, which is
/// what `name_sep` already decides.
pub fn path_line_end(o: &Opts) -> u8 {
    if o.name_sep == 0 {
        0
    } else {
        o.rec_sep
    }
}

/// Append one file's path as every mode that prints a name alone writes it: the
/// path style when colour is on, the path, the reset, and the terminator `--null`
/// chooses.
///
/// This is what a `-l`/`-L`/`--files` name is, and the walk writes those too — for
/// the verdict of a file it scanned in chunks (`walk.rs`, `scan_chunked_file` and
/// the escalated branch of `scan_into`) and for a listing. A caller there that
/// pushes the path itself prints it plain under `--color`, so it should call this
/// instead.
pub fn push_name(out: &mut Vec<u8>, name: &[u8], o: &Opts) {
    if o.color {
        out.extend_from_slice(PATH_STYLE);
    }
    crate::walk::push_path(out, name);
    if o.color {
        out.extend_from_slice(RESET);
    }
    out.push(path_line_end(o));
}

/// Escape `bytes` into `out` as the body of a JSON string.
///
/// Runs of bytes that need no escape are copied whole, which is what a record
/// almost entirely is, and only the byte that needs one is expanded. A caller
/// that escapes a record too large to copy does it in pieces, which is safe
/// because the escaping is per byte and the bytes that change are ASCII: a piece
/// boundary inside a multi-byte character produces the same text a whole-record
/// escape would.
fn json_escape(out: &mut Vec<u8>, bytes: &[u8]) {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut start = 0usize;
    while let Some(rel) = crate::simd::first_json_escape(&bytes[start..]) {
        let i = start + rel;
        if start < i {
            out.extend_from_slice(&bytes[start..i]);
        }
        let c = bytes[i];
        let code = ESCAPE_CODE[c as usize];
        if code < NEEDS_U {
            out.extend_from_slice(ESCAPE_SEQ[code as usize]);
        } else {
            out.extend_from_slice(b"\\u00");
            out.push(HEX[(c >> 4) as usize]);
            out.push(HEX[(c & 15) as usize]);
        }
        start = i + 1;
    }
    if start < bytes.len() {
        out.extend_from_slice(&bytes[start..]);
    }
}

/// A byte below 0x20 with no short escape is written as `\u00xx`, which is what
/// this `ESCAPE_CODE` value asks for.
const NEEDS_U: u8 = 8;

/// The escape each `ESCAPE_CODE` value stands for. Index 0 is the value a byte
/// that needs none takes, so it is never read.
const ESCAPE_SEQ: [&[u8]; 8] = [
    b"", b"\\\"", b"\\\\", b"\\n", b"\\r", b"\\t", b"\\b", b"\\f",
];

/// What each byte becomes inside a JSON string: 0 for a byte that is copied as
/// it is, an `ESCAPE_SEQ` index, or `NEEDS_U`.
static ESCAPE_CODE: [u8; 256] = escape_codes();

const fn escape_codes() -> [u8; 256] {
    let mut t = [0u8; 256];
    t[b'"' as usize] = 1;
    t[b'\\' as usize] = 2;
    t[b'\n' as usize] = 3;
    t[b'\r' as usize] = 4;
    t[b'\t' as usize] = 5;
    t[0x08] = 6;
    t[0x0c] = 7;
    let mut c = 0usize;
    while c < 0x20 {
        if t[c] == 0 {
            t[c] = NEEDS_U;
        }
        c += 1;
    }
    t
}

/// The writer a streaming call gave for a large record's pieces, or `None` when
/// the caller collects the whole block itself and hands it over (a scan whose
/// `flush_at` is 0).
type Stream<'a> = Option<&'a mut dyn Flush>;

/// Write one record's bytes as a JSON string, escaping them a piece at a time.
///
/// The escaped record is the field that grows with the line, and a line can be
/// the whole file: escaping it whole made one copy of the line, a second of it
/// escaped, and a third of the object holding both. Each piece is escaped into
/// the output buffer and handed to `stream` before the next, so a record of any
/// size costs one buffer. `sep` appends the record separator the line ended
/// with, which the object reports as part of the line.
///
/// `stream` is `None` for a caller that collects the buffer and writes the block
/// itself (`flush_at == 0`): its pieces are then left in the buffer, which is
/// what it asked for.
///
/// `written` accumulates what the record has produced: the pieces that leave the
/// buffer are no longer in it to be measured, and `--stats` and the `end` object
/// report this number exactly.
fn json_line(
    out: &mut Vec<u8>,
    stream: Stream,
    rec_sep: u8,
    written: &mut u64,
    content: &[u8],
    sep: bool,
) {
    if let Ok(text) = std::str::from_utf8(content) {
        let at = out.len();
        out.extend_from_slice(b"{\"text\":\"");
        *written += (out.len() - at) as u64;
        let mut rest = text.as_bytes();
        let mut stream = stream;
        while !rest.is_empty() {
            let take = rest.len().min(BULK_RECORD);
            let (piece, tail) = rest.split_at(take);
            let at = out.len();
            json_escape(out, piece);
            *written += (out.len() - at) as u64;
            if !tail.is_empty() && !out.is_empty() {
                if let Some(f) = stream.as_mut() {
                    f.block(out);
                    out.clear();
                }
            }
            rest = tail;
        }
        if sep {
            let at = out.len();
            json_escape(out, &[rec_sep]);
            *written += (out.len() - at) as u64;
        }
        let at = out.len();
        out.extend_from_slice(b"\"}");
        *written += (out.len() - at) as u64;
        return;
    }
    // Not UTF-8: the record is base64, which is not a per-byte transform of what
    // is being written and cannot be split anywhere.
    let mut bytes = content.to_vec();
    if sep {
        bytes.push(rec_sep);
    }
    let at = out.len();
    out.extend_from_slice(b"{\"bytes\":\"");
    base64(out, &bytes);
    out.extend_from_slice(b"\"}");
    *written += (out.len() - at) as u64;
}

/// Standard base64 with padding, the encoding ripgrep's JSON uses for bytes
/// that are not UTF-8.
fn base64(out: &mut Vec<u8>, bytes: &[u8]) {
    const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    for chunk in bytes.chunks(3) {
        let b = [
            chunk[0],
            *chunk.get(1).unwrap_or(&0),
            *chunk.get(2).unwrap_or(&0),
        ];
        let n = (u32::from(b[0]) << 16) | (u32::from(b[1]) << 8) | u32::from(b[2]);
        out.push(ALPHABET[(n >> 18) as usize & 63]);
        out.push(ALPHABET[(n >> 12) as usize & 63]);
        out.push(if chunk.len() > 1 {
            ALPHABET[(n >> 6) as usize & 63]
        } else {
            b'='
        });
        out.push(if chunk.len() > 2 {
            ALPHABET[n as usize & 63]
        } else {
            b'='
        });
    }
}

/// One match's span inside a line, as a `submatches` element.
/// One `submatches` entry: the match's text and its span in the record.
///
/// With `--replace` the entry also carries `replacement`, the text the match
/// would be rewritten to. The expansion is given the whole match as its only
/// capture, which is what makes `$0` the match and leaves a `$1` empty — the
/// same answer ripgrep's JSON gives for a numbered reference, where its text
/// mode has the group. A `$name` reference is likewise empty here.
fn json_submatch(out: &mut Vec<u8>, line: &[u8], start: usize, end: usize, rep: Option<&[u8]>) {
    out.extend_from_slice(b"{\"match\":");
    json_string(out, &line[start..end]);
    if let Some(rep) = rep {
        let mut text = Vec::with_capacity(rep.len() + (end - start));
        expand(rep, &[(start, end)], &HashMap::new(), line, &mut text);
        out.extend_from_slice(b",\"replacement\":");
        json_string(out, &text);
    }
    out.extend_from_slice(b",\"start\":");
    push_u64(out, start as u64);
    out.extend_from_slice(b",\"end\":");
    push_u64(out, end as u64);
    out.push(b'}');
}

/// A nanosecond count as ripgrep's JSON writes it, in the two orders its two
/// objects use: `secs, nanos, human` for a file's own elapsed time, and the
/// alphabetical `human, nanos, secs` for the run's total.
fn json_elapsed(out: &mut Vec<u8>, nanos: u64, total: bool) {
    let secs = nanos / 1_000_000_000;
    let rest = nanos % 1_000_000_000;
    let human = format!("{:.6}s", nanos as f64 / 1e9);
    match total {
        true => out.extend_from_slice(
            format!(
                "{{\"human\":\"{}\",\"nanos\":{},\"secs\":{}}}",
                human, rest, secs
            )
            .as_bytes(),
        ),
        false => out.extend_from_slice(
            format!(
                "{{\"secs\":{},\"nanos\":{},\"human\":\"{}\"}}",
                secs, rest, human
            )
            .as_bytes(),
        ),
    }
}

/// Before-context records kept for one scan: a ring over
/// `(line number, bounds)` pairs, so a match that flushes them allocates
/// nothing. Neither ripgrep nor GNU grep caps `-B`, so the capacity follows
/// the `-B` value as parsed, set once per file.
struct BeforeRing {
    slots: Vec<(u64, usize, usize)>,
    head: usize,
    len: usize,
    cap: usize,
}

impl BeforeRing {
    fn new() -> Self {
        BeforeRing {
            slots: Vec::new(),
            head: 0,
            len: 0,
            cap: 0,
        }
    }

    /// Set the `-B` this search asks for, at the start of the file. The
    /// records already held, oldest first, survive a resize.
    fn resize(&mut self, cap: usize) {
        if cap == self.cap {
            return;
        }
        let held: Vec<(u64, usize, usize)> = (0..self.len)
            .map(|i| self.slots[(self.head + i) % self.cap.max(1)])
            .collect();
        self.slots = held;
        self.head = 0;
        self.cap = cap;
    }

    /// Push one record, dropping the oldest when the ring is full.
    #[inline]
    fn push(&mut self, item: (u64, usize, usize)) {
        if self.cap == 0 {
            return;
        }
        if self.slots.len() < self.cap {
            self.slots.push(item);
            self.len += 1;
            return;
        }
        if self.len == self.cap {
            // Full: drop the oldest, then write into the freed slot.
            self.head = (self.head + 1) % self.cap;
            self.len -= 1;
        }
        let tail = (self.head + self.len) % self.cap;
        self.slots[tail] = item;
        self.len += 1;
    }

    /// Empty the ring, oldest first. The caller iterates by index while the
    /// ring is already empty, so nothing is borrowed across the loop.
    #[inline]
    fn pop_front(&mut self) -> Option<(u64, usize, usize)> {
        if self.len == 0 {
            return None;
        }
        let item = self.slots[self.head];
        self.head = (self.head + 1) % self.cap;
        self.len -= 1;
        Some(item)
    }
}

static DEC_DIGITS: &[u8; 200] = b"\
0001020304050607080910111213141516171819\
2021222324252627282930313233343536373839\
4041424344454647484950515253545556575859\
6061626364656667686970717273747576777879\
8081828384858687888990919293949596979899";

/// Append the decimal form of `v` using a 2-digit lookup table (halving
/// divisions compared to digit-by-digit formatting).
#[inline]
pub fn push_u64(out: &mut Vec<u8>, mut n: u64) {
    if n < 10 {
        out.push(b'0' + n as u8);
        return;
    }
    let mut buf = [0u8; 20];
    let mut i = buf.len();
    while n >= 100 {
        let rem = ((n % 100) as usize) * 2;
        n /= 100;
        i -= 2;
        buf[i] = DEC_DIGITS[rem];
        buf[i + 1] = DEC_DIGITS[rem + 1];
    }
    if n >= 10 {
        let rem = (n as usize) * 2;
        i -= 2;
        buf[i] = DEC_DIGITS[rem];
        buf[i + 1] = DEC_DIGITS[rem + 1];
    } else {
        i -= 1;
        buf[i] = b'0' + n as u8;
    }
    out.extend_from_slice(&buf[i..]);
}

/// Incremental ASCII decimal line-number formatter: advances by `+1` in ~2
/// cycles with zero integer divisions on 90% of lines (carry-propagated only
/// on multiples of 10), falling back to 2-digit table formatting on large jumps.
struct LineCounter {
    buf: [u8; 20],
    start: usize,
    val: u64,
}

impl LineCounter {
    #[inline]
    fn new(v: u64) -> Self {
        let mut lc = LineCounter {
            buf: [b'0'; 20],
            start: 19,
            val: v,
        };
        lc.reformat();
        lc
    }

    #[inline]
    fn reformat(&mut self) {
        let mut n = self.val;
        if n < 10 {
            self.start = 19;
            self.buf[19] = b'0' + n as u8;
            return;
        }
        let mut i = 20usize;
        while n >= 100 {
            let rem = ((n % 100) as usize) * 2;
            n /= 100;
            i -= 2;
            self.buf[i] = DEC_DIGITS[rem];
            self.buf[i + 1] = DEC_DIGITS[rem + 1];
        }
        if n >= 10 {
            let rem = (n as usize) * 2;
            i -= 2;
            self.buf[i] = DEC_DIGITS[rem];
            self.buf[i + 1] = DEC_DIGITS[rem + 1];
        } else {
            i -= 1;
            self.buf[i] = b'0' + n as u8;
        }
        self.start = i;
    }

    #[inline(always)]
    fn inc_one(&mut self) {
        self.val += 1;
        let last = self.buf[19] + 1;
        if last <= b'9' {
            self.buf[19] = last;
            return;
        }
        self.inc_carry();
    }

    #[cold]
    fn inc_carry(&mut self) {
        self.buf[19] = b'0';
        let mut i = 19usize;
        while i > self.start {
            i -= 1;
            if self.buf[i] < b'9' {
                self.buf[i] += 1;
                return;
            }
            self.buf[i] = b'0';
        }
        self.start -= 1;
        self.buf[self.start] = b'1';
    }

    #[inline(always)]
    fn set(&mut self, v: u64) {
        let delta = v.wrapping_sub(self.val);
        if delta == 0 {
            return;
        }
        if delta == 1 {
            self.inc_one();
            return;
        }
        if delta <= 9 && self.buf[19] + (delta as u8) <= b'9' {
            self.val = v;
            self.buf[19] += delta as u8;
            return;
        }
        self.val = v;
        self.reformat();
    }

    #[inline(always)]
    fn as_bytes(&self) -> &[u8] {
        &self.buf[self.start..]
    }
}

/// L2-cache-friendly tile size (256 KiB) for fused SIMD search + newline counting.
const L2_TILE: usize = 256 << 10;

/// Everything the command line decided about output and selection.
pub struct Opts {
    pub invert: bool,
    pub quiet: bool,
    pub count: bool,
    pub files_with: bool,
    pub files_without: bool,
    pub line_number: bool,
    /// `-N` was passed. `--json` reports line numbers without `-n`, so the
    /// printed number is not what says whether one was asked for: this is.
    pub no_line_number: bool,
    pub only_matching: bool,
    pub before: usize,
    pub after: usize,
    pub max_count: Option<u64>,
    pub skip_binary: bool,
    /// `-z`: report no error messages.
    pub no_messages: bool,
    /// `--column`: put the byte column of the first match on a line between the
    /// line number and the line.
    pub column: bool,
    /// `--vimgrep`: one record per match, each carrying that match's own column.
    /// Implies the column, the line number, and the file name.
    pub vimgrep: bool,
    /// `--heading`: the file name on a line of its own before its records,
    /// instead of before each record.
    pub heading: bool,
    /// `--color`: wrap the name, the line number, the column and each match in
    /// the escape sequences ripgrep's default scheme uses.
    pub color: bool,
    /// `--stats`: count matches, lines, files and bytes, and report them after
    /// the results.
    pub stats: bool,
    /// `--json`: one JSON object per line — `begin`, a `match` or `context` per
    /// record, `end` per file — with a `summary` for the run, which is what a
    /// consumer reads the results from.
    pub json: bool,
    /// `-U`: a match may span records, so the pattern is applied to the whole
    /// buffer and each match's own records are printed.
    pub multiline: bool,
    /// `--encoding`: how a file's bytes become the text this scanner sees.
    pub encoding: Encoding,
    /// `-z`: a compressed file is read through its decompressor, by extension.
    pub zip: bool,
    /// `--replace=STR`: print each selected record with every match replaced,
    /// with `$1` and `${name}` referring to capture groups.
    pub replace: Option<Vec<u8>>,
    /// Byte after a file name: `:` normally, NUL under `-Z`.
    pub name_sep: u8,
    /// Print no count line for a file nothing matched in.
    ///
    /// ripgrep's `-c` reports only the files that matched; this binary's own
    /// line reports every file it read, as GNU grep does.
    pub omit_zero_count: bool,
    /// Input record separator: `\n`, or NUL under `-z`.
    pub rec_sep: u8,
}

impl Default for Opts {
    fn default() -> Self {
        Opts {
            invert: false,
            quiet: false,
            count: false,
            files_with: false,
            files_without: false,
            line_number: false,
            no_line_number: false,
            only_matching: false,
            before: 0,
            after: 0,
            max_count: None,
            skip_binary: true,
            no_messages: false,
            column: false,
            vimgrep: false,
            heading: false,
            color: false,
            stats: false,
            json: false,
            multiline: false,
            // ripgrep's default: a byte-order mark decides what the bytes are,
            // and a file without one is searched as it stands.
            encoding: Encoding::Auto,
            zip: false,
            replace: None,
            name_sep: b':',
            omit_zero_count: false,
            rec_sep: b'\n',
        }
    }
}

/// Where a scan hands the output it has produced.
///
/// A block is a whole number of records. One record can be larger than any
/// output threshold — a file that is a single line is the shape that makes it so
/// — and that record is handed over on its own, together with the separator that
/// ends it: the two are one line, and a writer that took them apart let a second
/// worker's block land between the record and its own newline.
pub trait Flush {
    /// Whole records, or the name and line number a record is about to add to.
    fn block(&mut self, bytes: &[u8]);

    /// One record's bytes and the separator that ends it, as one unit.
    ///
    /// The default is two blocks, which is what a caller that collects the
    /// output itself wants — nothing can interleave with it. A writer streaming
    /// from several threads is the one that has to make it one write.
    fn record(&mut self, body: &[u8], sep: u8) {
        self.block(body);
        self.block(&[sep]);
    }

    /// Write what the scan formatted in front of a record, the record's own
    /// bytes, and the separator that ends it, as one unit.
    ///
    /// One chunk's output is replayed from two places: the bytes the scan
    /// formatted — names, line numbers, the records it copied outright — and the
    /// slices it left in the scanned buffer. The prefix in front of such a slice
    /// is every record the chunk copied since the last one it deferred, so it can
    /// be large; handing it over as one block and the slice as another gives a
    /// second worker two writes to land between, and what it leaves is a record's
    /// name on the stream with the line it names still to come.
    ///
    /// The default is those separate blocks, which is what a caller that
    /// collects the output itself wants. A writer streaming from several threads
    /// overrides this.
    fn record_after(&mut self, head: &[u8], body: &[u8], sep: Option<u8>) {
        self.block(head);
        self.block(body);
        if let Some(sep) = sep {
            self.block(&[sep]);
        }
    }
}

impl<F: FnMut(&[u8])> Flush for F {
    fn block(&mut self, bytes: &[u8]) {
        self(bytes)
    }
}

pub struct Outcome {
    /// At least one line was selected, so the run exits 0.
    pub selected: bool,
    /// `-q` found a match: the whole run can stop.
    pub stop_all: bool,
    /// Records selected, which a chunked scan of one file sums.
    pub count: u64,
    pub(crate) json_bytes: u64,
    pub(crate) json_lines: u64,
    pub(crate) json_matches: u64,
}

/// Metadata passed by chunked drivers into `Searcher::scan_piece_meta`.
#[derive(Clone, Copy, Default)]
pub(crate) struct PieceMeta {
    pub(crate) line_base: u64,
    pub(crate) byte_base: usize,
    pub(crate) heading_handled: bool,
    /// When true, per-file `--stats` counters (`files_searched`, `bytes_searched`,
    /// `files_with_matches`) are owned by the caller once per file.
    pub(crate) is_chunk: bool,
    /// When true, suppress per-chunk `--json` `begin`/`end` objects so the caller
    /// wraps the file's chunks in one single `begin`..`end` envelope.
    pub(crate) json_chunk: bool,
}

/// Format one file's `--json` `begin` object into `out`.
pub(crate) fn push_json_begin(out: &mut Vec<u8>, name: &[u8]) {
    out.extend_from_slice(b"{\"type\":\"begin\",\"data\":{\"path\":");
    json_path(out, name);
    out.extend_from_slice(b"}}\n");
}

/// Format one file's `--json` `end` object into `out`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn push_json_end(
    out: &mut Vec<u8>,
    name: &[u8],
    nanos: u64,
    selected: bool,
    bytes_searched: usize,
    bytes_printed: u64,
    matched_lines: u64,
    matches: u64,
) {
    out.extend_from_slice(b"{\"type\":\"end\",\"data\":{\"path\":");
    json_path(out, name);
    out.extend_from_slice(b",\"binary_offset\":null,\"stats\":{\"elapsed\":");
    json_elapsed(out, nanos, false);
    out.extend_from_slice(
        format!(
            ",\"searches\":1,\"searches_with_match\":{},\"bytes_searched\":{},\"bytes_printed\":{},\"matched_lines\":{},\"matches\":{}",
            u8::from(selected),
            bytes_searched,
            bytes_printed,
            matched_lines,
            matches
        )
        .as_bytes(),
    );
    out.extend_from_slice(b"}}}\n");
}

pub struct Searcher {
    pub p: Arc<Program>,
    pub o: Opts,
}

/// Leading bytes inspected for the binary heuristic (GNU grep's rule).
const BINARY_PROBE: usize = 32 * 1024;

/// Records at or above this size are written through rather than copied into the
/// output buffer.
///
/// A record's bytes are already in the buffer the scan is reading, so copying
/// them costs both the memory and a pass over them, and a record is the one
/// thing that can be larger than any output threshold: a file of a single line
/// of hundreds of megabytes is the shape that makes it so. Sized to the output
/// buffers it replaces, which are 64 KiB.
const BULK_RECORD: usize = 64 * 1024;

/// Smallest piece a caller that replays references may take instead of bytes.
///
/// A reference costs the same whatever it points at, so a buffer of many small
/// pieces costs more as references than as bytes: a pattern matching every byte
/// of a four-megabyte chunk would be millions of them. Above this size the
/// comparison inverts — the bytes are already in the buffer being scanned, and
/// copying them is what one chunk of a large file spends its time and its
/// memory on.
const DEFER_MIN: usize = 4 << 10;

/// Pieces of a record a caller writes from the scanned buffer itself.
///
/// Each entry is `(at, off, len)`: `off..off + len` of the scanned buffer
/// belongs at byte `at` of the output the caller collects in parallel, so the
/// two replay in order with neither copied. `at` is where the piece falls among
/// the bytes the writer does copy — a record's own name, line number and column,
/// and the colour sequences around a match.
///
/// Offsets are relative to one chunk of one file, and `chunk_bounds` keeps a
/// chunk to a few megabytes, so `u32` holds them.
#[derive(Default)]
pub struct Defer {
    pub spans: Vec<(u32, u32, u32)>,
}

/// Escape sequences of ripgrep's default colour scheme, each preceded by a reset
/// so that a style a consumer left set cannot bleed into a field.
const RESET: &[u8] = b"\x1b[0m";
const PATH_STYLE: &[u8] = b"\x1b[0m\x1b[35m";
const LINE_STYLE: &[u8] = b"\x1b[0m\x1b[32m";
/// The column has no colour of its own in that scheme, but it is still reset so
/// that the bytes around it do not depend on what preceded them.
const COLUMN_STYLE: &[u8] = b"\x1b[0m";
const MATCH_STYLE: &[u8] = b"\x1b[0m\x1b[1m\x1b[31m";

/// Skip invocations sampled before a walk judges whether the skip is paying.
/// Sixty-four covers a line or so per call on code; a smaller number would
/// let one uncharacteristic line turn the skip off.
const SKIP_JUDGE_CALLS: usize = 64;

/// Average distance one skip call itself jumps, below which calling the
/// scanner costs more than the table steps it saves.
///
/// Only real jumps are sampled. A call is not made at all when the byte under
/// the cursor already moves the state (`Skip::contains`), and the walk's own
/// per-byte progress is not counted: what the skip is asked to do is cross a
/// run of bytes that cannot move the state, and the length of that run is the
/// measure of what it returned.
const SKIP_MIN_AVG_SPAN: usize = 8;

/// Bytes the walk covers before the skip is retried after a verdict turned it
/// off. One sample must not decide the rest of a file, so the verdict is
/// retried; it is the buffer's, not one stretch's, because a stretch ends at
/// every match and a file whose lines all match never reaches the sample count
/// inside one.
const SKIP_REJUDGE_BYTES: usize = 1 << 15;

impl Searcher {
    /// Single-DRAM-pass L2-tiled scanner for parallel `-n` on sparse files:
    /// finds matching `(rel_0based_lineno, ls, le)` spans and counts total
    /// chunk newlines while each 256 KiB tile is hot in L2 cache, eliminating
    /// the separate Phase-3 whole-file newline-counting pass.
    pub fn can_fused_line_hits(&self) -> bool {
        let o = &self.o;
        o.line_number
            && o.rec_sep == b'\n'
            && !o.invert
            && !o.count
            && !o.only_matching
            && !o.files_with
            && !o.files_without
            && !o.quiet
            && !o.stats
            && !o.json
            && !o.color
            && !o.heading
            && !o.column
            && !o.vimgrep
            && o.before == 0
            && o.after == 0
            && o.max_count.is_none()
            && o.replace.is_none()
            && self.p.verify_per_line
            && !self.p.matches_sep
            && !self.p.every_line
            && (matches!(self.p.engines, Engines::Fixed(_))
                || self.factor_prefilter().is_some_and(|cf| cf.exact_line)
                || self.prefilter().is_some())
    }

    /// Execute the fused L2-tiled pass over one chunk (`chunk.len() < u32::MAX`).
    /// Returns `(hits, chunk_newlines)` where each hit is `(0-based rel_lineno, ls, le)`.
    pub fn scan_chunk_line_hits(
        &self,
        chunk: &[u8],
        need_total_nl: bool,
    ) -> (Vec<(u64, u32, u32)>, u64) {
        let sep = b'\n';
        let end = chunk.len();
        let mut hits: Vec<(u64, u32, u32)> = Vec::new();
        let mut nl = 0u64;
        let mut re_cache: Option<ReCacheGuard> = None;

        enum Driver<'a> {
            Fixed(&'a LitSet),
            Factor(&'a ClassFactor),
            RegexPre(&'a LitSet, Option<&'a Arc<RevSuffix>>),
        }
        let driver = match &self.p.engines {
            Engines::Fixed(ls) => Driver::Fixed(ls),
            Engines::Re { pre, .. } => {
                if let Some(cf) = self.factor_prefilter() {
                    if cf.exact_line {
                        Driver::Factor(cf)
                    } else if let Some(ls) = pre.as_ref() {
                        Driver::RegexPre(ls, self.p.rev.as_ref())
                    } else {
                        return (hits, if need_total_nl { count_newlines(chunk) } else { 0 });
                    }
                } else if let Some(ls) = pre.as_ref() {
                    Driver::RegexPre(ls, self.p.rev.as_ref())
                } else {
                    return (hits, if need_total_nl { count_newlines(chunk) } else { 0 });
                }
            }
            Engines::Pcre2(_) => {
                return (hits, if need_total_nl { count_newlines(chunk) } else { 0 });
            }
        };

        let mut tile_pos = 0usize;
        while tile_pos < end {
            let nominal = (tile_pos + L2_TILE).min(end);
            let tile_end = if nominal >= end {
                end
            } else {
                match memchr(sep, &chunk[nominal..]) {
                    Some(j) => nominal + j + 1,
                    None => end,
                }
            };
            let tile = &chunk[tile_pos..tile_end];
            let mut f = 0usize;
            let mut tile_counted = 0usize;
            let mut prev_tile_le: Option<usize> = None;
            while f < tile.len() {
                let found_span = match driver {
                    Driver::Fixed(ls) => ls.find_from(tile, f),
                    Driver::Factor(cf) => cf.find_from(tile, f).map(|s| (s, s + cf.len())),
                    Driver::RegexPre(ls, _) => ls.find_from(tile, f),
                };
                let Some((s, se)) = found_span else {
                    break;
                };
                let lstart = if s == 0 {
                    0
                } else {
                    memrchr(sep, &tile[..s]).map_or(0, |i| i + 1)
                };
                let lend = memchr(sep, &tile[se..]).map_or(tile.len(), |i| se + i);
                let ok = match driver {
                    Driver::Fixed(_) | Driver::Factor(_) => true,
                    Driver::RegexPre(_, rev) => match rev {
                        Some(r) if se - s == r.lit_len => {
                            r.accepts(tile, lstart, s)
                                || self.verify_with_cache(&tile[lstart..lend], true, &mut re_cache)
                        }
                        _ => self.verify_with_cache(&tile[lstart..lend], true, &mut re_cache),
                    },
                };
                if ok {
                    if lstart > 0 && prev_tile_le == Some(lstart - 1) {
                        nl += 1;
                    } else {
                        nl += count_newlines(&tile[tile_counted..lstart]);
                    }
                    tile_counted = lstart;
                    prev_tile_le = Some(lend);
                    hits.push((nl, (tile_pos + lstart) as u32, (tile_pos + lend) as u32));
                }
                f = lend + 1;
            }
            if need_total_nl || tile_end < end {
                nl += count_newlines(&tile[tile_counted..]);
            }
            tile_pos = tile_end;
        }
        (hits, nl)
    }

    /// Offset of the first NUL byte in the leading window, when the file is
    /// binary by the rule `-a` turns off.
    ///
    /// The offset is what ripgrep reports beside the matches it suppressed, and
    /// it is also what its `--stats` credits as bytes searched for such a file.
    /// One window is read and not the whole buffer: the question is asked before
    /// the search, so a window that costs nothing may not be answered by reading
    /// the file. A NUL past the window reads as text here and as binary to a
    /// searcher that notices NULs as it goes.
    pub fn binary_at(&self, buf: &[u8]) -> Option<usize> {
        memchr(0, &buf[..buf.len().min(BINARY_PROBE)])
    }

    /// Whether `buf` is binary by that rule.
    pub fn is_binary(&self, buf: &[u8]) -> bool {
        self.binary_at(buf).is_some()
    }

    /// `flush_at` is the output size at which the scan hands its buffer to
    /// `flush` and starts over, which it does where a record ends so no record
    /// is ever split. Without it a single very large file grows one buffer to
    /// the size of its entire selected output, paying every reallocation copy
    /// along the way; with it the blocks stream.
    // The argument list is the one `scan_from` takes; this entry point exists so
    // the callers that scan a whole buffer do not pass the chunk offset.
    #[allow(clippy::too_many_arguments)]
    pub fn scan_with_flush(
        &self,
        buf: &[u8],
        name: &[u8],
        show_name: bool,
        out: &mut Vec<u8>,
        flush_at: usize,
        flush: &mut dyn Flush,
        binary_at: Option<usize>,
    ) -> Outcome {
        self.scan_from(buf, name, show_name, out, flush_at, flush, 0, binary_at)
    }

    /// Scan `buf` as the part of a file that starts after `line_base` records.
    ///
    /// One large file is scanned as several chunks at once, and only the chunk
    /// boundaries say where each one begins in the file's own numbering.
    ///
    /// The output arguments are separate rather than one value because `Fs`
    /// holds them as separate fields and splitting the buffer's ownership from
    /// the function that hands it off would mean threading a struct through
    /// every writer for no gain; the walk's own drivers carry the same
    /// allowance for the same reason.
    #[allow(clippy::too_many_arguments)]
    pub fn scan_from(
        &self,
        buf: &[u8],
        name: &[u8],
        show_name: bool,
        out: &mut Vec<u8>,
        flush_at: usize,
        flush: &mut dyn Flush,
        line_base: u64,
        binary_at: Option<usize>,
    ) -> Outcome {
        self.scan_deferred(
            buf, name, show_name, out, flush_at, flush, line_base, None, binary_at,
        )
    }

    /// `scan_from` for a caller that will write the records itself.
    ///
    /// `defer` names where record bytes go instead of `out`: a caller that
    /// writes its output in a fixed order and cannot hand a block over as it
    /// fills — the chunks of one file, which must be written in the order they
    /// occur — collects each chunk's formatted bytes anyway, and a record's own
    /// bytes are the bulk of them. Given `defer` those bytes stay in the buffer
    /// and only their place among the formatted ones is recorded, so the chunk
    /// costs the size of its separators and line numbers rather than the size of
    /// what it matched.
    #[allow(clippy::too_many_arguments)]
    pub fn scan_deferred(
        &self,
        buf: &[u8],
        name: &[u8],
        show_name: bool,
        out: &mut Vec<u8>,
        flush_at: usize,
        flush: &mut dyn Flush,
        line_base: u64,
        defer: Option<&mut Defer>,
        binary_at: Option<usize>,
    ) -> Outcome {
        self.scan_piece(
            buf, name, show_name, out, flush_at, flush, line_base, defer, binary_at, false,
        )
    }

    /// Scan one slice of a file. When `heading_handled` is true, the caller owns
    /// emitting the file's `--heading` line once in output order, so this piece
    /// suppresses per-piece headings.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn scan_piece(
        &self,
        buf: &[u8],
        name: &[u8],
        show_name: bool,
        out: &mut Vec<u8>,
        flush_at: usize,
        flush: &mut dyn Flush,
        line_base: u64,
        defer: Option<&mut Defer>,
        binary_at: Option<usize>,
        heading_handled: bool,
    ) -> Outcome {
        self.scan_piece_meta(
            buf,
            name,
            show_name,
            out,
            flush_at,
            flush,
            defer,
            binary_at,
            PieceMeta {
                line_base,
                byte_base: 0,
                heading_handled,
                is_chunk: false,
                json_chunk: false,
            },
        )
    }

    /// Scan one piece of a file with explicit chunk metadata (`byte_base`,
    /// `is_chunk`, `json_chunk`, `heading_handled`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn scan_piece_meta(
        &self,
        buf: &[u8],
        name: &[u8],
        show_name: bool,
        out: &mut Vec<u8>,
        flush_at: usize,
        flush: &mut dyn Flush,
        defer: Option<&mut Defer>,
        binary_at: Option<usize>,
        meta: PieceMeta,
    ) -> Outcome {
        let started = STATS
            .on
            .load(Ordering::Relaxed)
            .then(std::time::Instant::now);
        let mut fs = Fs::new(self, buf, name, show_name, out, flush_at, flush, defer);
        fs.line_base = meta.line_base;
        fs.byte_base = meta.byte_base;
        fs.binary_at = binary_at;
        fs.headed = meta.heading_handled;
        fs.json_chunk = meta.json_chunk;
        if meta.json_chunk {
            fs.json_started = true;
        }
        fs.run();
        if let Some(t) = started {
            stats_add(&STATS.search_nanos, t.elapsed().as_nanos() as u64);
        }
        if !meta.is_chunk {
            stats_add(&STATS.files_searched, 1);
            let searched = binary_at.unwrap_or(match fs.searched_to {
                0 => buf.len(),
                to => to.min(buf.len()),
            });
            stats_add(&STATS.bytes_searched, searched as u64);
            if fs.selected {
                stats_add(&STATS.files_with_matches, 1);
            }
        }
        Outcome {
            selected: fs.selected,
            stop_all: fs.stop && self.o.quiet,
            count: fs.count_shown,
            json_bytes: fs.json_bytes,
            json_lines: fs.json_lines,
            json_matches: fs.json_matches,
        }
    }

    /// Fast early-exit check: whether `buf` contains at least one non-inverted
    /// matching record (used by parallel context discovery to skip non-matching
    /// chunks without formatting or allocating).
    pub(crate) fn buffer_has_match(&self, buf: &[u8]) -> bool {
        if buf.is_empty() {
            return false;
        }
        if self.p.every_line {
            return true;
        }
        let sep = self.o.rec_sep;
        if let Some(cf) = self.factor_prefilter() {
            if cf.exact_line {
                return cf.find_from(buf, 0).is_some();
            }
            let flen = cf.len();
            let mut from = 0usize;
            let mut re_cache = None;
            while let Some(s) = cf.find_from(buf, from) {
                let ls = if s == 0 {
                    0
                } else {
                    memrchr(sep, &buf[..s]).map_or(0, |i| i + 1)
                };
                let le = memchr(sep, &buf[s + flen..]).map_or(buf.len(), |i| s + flen + i);
                if self.verify_after_factor(&buf[ls..le], &mut re_cache) {
                    return true;
                }
                from = le + 1;
                if from >= buf.len() {
                    break;
                }
            }
            return false;
        }
        if let Some(pre) = self.prefilter() {
            let literal_engine = matches!(self.p.engines, Engines::Fixed(_));
            let rev = self.p.rev.as_ref();
            let mut from = 0usize;
            let mut re_cache = None;
            while let Some((s, se)) = pre.find_from(buf, from) {
                if literal_engine {
                    return true;
                }
                let ls = if s == 0 {
                    0
                } else {
                    memrchr(sep, &buf[..s]).map_or(0, |i| i + 1)
                };
                let le = memchr(sep, &buf[se..]).map_or(buf.len(), |i| se + i);
                let ok = match rev {
                    Some(r) if se - s == r.lit_len => {
                        r.accepts(buf, ls, s) || self.verify_with_cache(&buf[ls..le], true, &mut re_cache)
                    }
                    _ => self.verify_with_cache(&buf[ls..le], true, &mut re_cache),
                };
                if ok {
                    return true;
                }
                from = le + 1;
                if from >= buf.len() {
                    break;
                }
            }
            return false;
        }
        let mut re_cache = None;
        let mut ls = 0usize;
        while ls < buf.len() {
            let le = memchr(sep, &buf[ls..]).map_or(buf.len(), |i| ls + i);
            if self.verify_with_cache(&buf[ls..le], true, &mut re_cache) {
                return true;
            }
            ls = le + 1;
        }
        false
    }

    /// Whether context lines are part of the output, which also means groups
    /// from different files must be separated by `--`.
    pub fn uses_context(&self) -> bool {
        let o = &self.o;
        (o.before > 0 || o.after > 0) && !o.count && !o.files_with && !o.files_without && !o.quiet
    }

    /// Whether a file group is separated from the one before it by `--`.
    /// `--heading` replaces that separator with the blank line before a
    /// heading, so the two are never both emitted.
    pub fn group_sep(&self) -> bool {
        self.uses_context() && !self.o.heading
    }

    /// The SIMD skip source for this invocation: the literal patterns
    /// themselves, or the literals a regex must contain. `None` means every
    /// record has to be examined.
    #[inline]
    pub fn prefilter(&self) -> Option<&LitSet> {
        match &self.p.engines {
            Engines::Fixed(ls) => Some(ls),
            Engines::Re { pre, .. } => pre.as_ref(),
            // Nothing can be extracted from a pattern with a backreference or a
            // look-around, so every record reaches PCRE2.
            Engines::Pcre2(_) => None,
        }
    }

    /// Whether this search's cost is the bytes its scan crosses rather than
    /// what it computes or prints.
    ///
    /// This is `Fs::run`'s dispatch condition, evaluated before the scan so the
    /// chunked single-file path can size its thread pool from it. The jump pays
    /// a search and a separator scan per hit and never walks the bytes between
    /// them, which makes it a memory-bound scan: this machine's aggregate
    /// bandwidth is only 1.6–2x a single core's, so a pool as wide as the
    /// machine buys it nothing and costs scheduling. It is also the only
    /// non-dense strategy this can be asserted for — a dense literal takes the
    /// record walk, and a prefilterless pattern takes the byte-driven table
    /// walk, which is compute and does keep scaling.
    ///
    /// The modes that report a match's own span are excluded whatever they
    /// scan with: the chunked path concatenates the chunks in order, so their
    /// cost is preparing output that waits its turn, and more threads prepare
    /// more of it at once. `-o` over a literal every record carries measured
    /// 17% slower under a narrower pool.
    ///
    /// `Fs::run` reaches the jump when `!invert`, with no context, and with a
    /// prefilter that is not judged dense. A wrong answer here costs speed,
    /// never correctness.
    /// Whether `class_factor` should serve as the SIMD jump prefilter in
    /// `scan_jump`, either because no literal prefilter exists or because an
    /// exact fixed-span factor replaces a weak <=2-byte literal prefilter.
    #[inline]
    pub fn factor_prefilter(&self) -> Option<&ClassFactor> {
        let cf = self.p.class_factor.as_ref()?;
        if !self.p.verify_per_line {
            return None;
        }
        match self.prefilter() {
            None => Some(cf),
            Some(pre) if cf.exact_span && pre.max_len() <= 2 => Some(cf),
            _ => None,
        }
    }

    pub fn bandwidth_bound(&self, buf: &[u8]) -> bool {
        let o = &self.s_opts_ref();
        if o.invert || !self.p.verify_per_line || o.before > 0 || o.after > 0 {
            return false;
        }
        if o.only_matching || o.column || o.vimgrep || o.replace.is_some() {
            return false;
        }
        if self.factor_prefilter().is_some() {
            return false;
        }
        match self.prefilter() {
            Some(pre) if !pre.is_automaton() => !literal_is_dense(buf, pre, o.rec_sep),
            _ => false,
        }
    }

    #[inline(always)]
    fn s_opts_ref(&self) -> &Opts {
        &self.o
    }

    /// Whether one record is selected when the caller already proved `class_factor`
    /// matched on this line (skips redundant first-set / class-factor re-testing).
    #[inline]
    fn verify_after_factor(&self, line: &[u8], re_cache: &mut Option<ReCacheGuard>) -> bool {
        if self.p.every_line {
            return true;
        }
        match &self.p.engines {
            Engines::Fixed(_) => true,
            Engines::Re { re, .. } => match self.p.dense.get_ref() {
                Some(d) => dense_matches(d, line, self.o.rec_sep),
                None => {
                    let guard = re_cache.get_or_insert_with(|| re.checkout_cache());
                    re.is_match_with(guard.cache_mut(), line)
                }
            },
            Engines::Pcre2(re) => re.is_match(line),
        }
    }

    #[inline]
    fn verify_with_cache(
        &self,
        line: &[u8],
        use_table: bool,
        re_cache: &mut Option<ReCacheGuard>,
    ) -> bool {
        if self.p.every_line {
            return true;
        }
        if let Some(cf) = &self.p.class_factor {
            if cf.exact_line {
                return cf.contains(line);
            }
        }
        if let Some(fs) = &self.p.first_set {
            if fs.exact || self.prefilter().is_none() {
                let factor = self
                    .p
                    .class_factor
                    .as_ref()
                    .filter(|f| covers(&f.sets[0], &fs.ranges));
                if let Some(f) = factor {
                    if !f.contains(line) {
                        return false;
                    }
                } else if !fs.contains(line) {
                    return false;
                }
                if fs.exact {
                    return true;
                }
            }
        }
        match &self.p.engines {
            Engines::Fixed(_) => true,
            Engines::Re { re, .. } => match self.p.dense.get_ref() {
                Some(d) if use_table => dense_matches(d, line, self.o.rec_sep),
                _ => {
                    let guard = re_cache.get_or_insert_with(|| re.checkout_cache());
                    re.is_match_with(guard.cache_mut(), line)
                }
            },
            Engines::Pcre2(re) => re.is_match(line),
        }
    }

    /// First match at or after `from` within `hay`, using a buffer-hoisted regex cache.
    #[inline]
    fn find_match_in_cached(
        &self,
        hay: &[u8],
        from: usize,
        re_cache: &mut Option<ReCacheGuard>,
    ) -> Option<(usize, usize)> {
        if self.p.verify_per_line && !self.o.multiline {
            if let Some(cf) = &self.p.class_factor {
                if cf.exact_span && matches!(self.p.engines, Engines::Re { .. }) {
                    return cf.find_span(hay, from);
                }
            }
        }
        match &self.p.engines {
            Engines::Fixed(ls) => ls.find_from(hay, from),
            Engines::Re { re, .. } => {
                let guard = re_cache.get_or_insert_with(|| re.checkout_cache());
                re.find_from_with(guard.cache_mut(), hay, from)
            }
            Engines::Pcre2(re) => re.find_from(hay, from),
        }
    }

    #[inline]
    fn next_match_cached(
        &self,
        hay: &[u8],
        w: &mut MatchWalk,
        re_cache: &mut Option<ReCacheGuard>,
    ) -> Option<(usize, usize)> {
        loop {
            if w.pos > hay.len() {
                return None;
            }
            let (s, e) = self.find_match_in_cached(hay, w.pos, re_cache)?;
            if w.tail && s == hay.len() {
                return None;
            }
            if s == e {
                w.pos = e + 1;
                if w.last == Some(e) {
                    continue;
                }
            } else {
                w.pos = e;
            }
            w.last = Some(e);
            return Some((s, e));
        }
    }

    /// First match at or after `from` within `hay`, for `-o` and for the
    /// absolute-anchor fallback.
    #[inline]
    fn find_match_in(&self, hay: &[u8], from: usize) -> Option<(usize, usize)> {
        if self.p.verify_per_line && !self.o.multiline {
            if let Some(cf) = &self.p.class_factor {
                if cf.exact_span && matches!(self.p.engines, Engines::Re { .. }) {
                    return cf.find_span(hay, from);
                }
            }
        }
        match &self.p.engines {
            Engines::Fixed(ls) => ls.find_from(hay, from),
            Engines::Re { re, .. } => re.find_from(hay, from),
            Engines::Pcre2(re) => re.find_from(hay, from),
        }
    }

    /// The next match in a walk over `hay`, advancing `w`.
    ///
    /// An empty match advances one byte, and is dropped when it sits exactly
    /// where the previous match ended. Both halves are the rule ripgrep's
    /// engines apply inside their match iterators, and together they are why
    /// `-o 'a*'` prints one record for `aaa` — the empty match after the `aaa`
    /// is not a second match — while `-o 'x*'` prints one per position.
    ///
    /// With `w.tail` set the walk also stops where `hay` ends, so an empty match
    /// at that offset is not reported; see `MatchWalk::tail`.
    #[inline]
    fn next_match(&self, hay: &[u8], w: &mut MatchWalk) -> Option<(usize, usize)> {
        loop {
            if w.pos > hay.len() {
                return None;
            }
            let (s, e) = self.find_match_in(hay, w.pos)?;
            if w.tail && s == hay.len() {
                return None;
            }
            if s == e {
                w.pos = e + 1;
                if w.last == Some(e) {
                    continue;
                }
            } else {
                w.pos = e;
            }
            w.last = Some(e);
            return Some((s, e));
        }
    }

    /// One record with every match replaced, for `--replace`.
    ///
    /// A replacement reference is `$1`…`$N`, `$name` or `${name}` from the
    /// match's capture groups, and `$$` is a literal `$`. `$0` is the whole
    /// match, and a reference that names no group expands to nothing, which is
    /// what ripgrep does with both.
    ///
    /// `tail` is the last argument of `MatchWalk::tail`: a record with no
    /// reported match left is written back unchanged rather than replaced.
    pub fn replace_in(&self, line: &[u8], tail: bool) -> Vec<u8> {
        self.replace_in_ranges(line, tail).0
    }

    /// The same rewrite, with the byte range each replacement occupies in the text
    /// it produced, in the order the matches were found.
    ///
    /// The ranges are what a rewritten record needs twice over: the style around
    /// each replacement under `--color`, and the column `--vimgrep` reports, which
    /// ripgrep takes from the text it printed rather than from the buffer — `aa
    /// aa` rewritten to `X X` puts its second match at byte 2 of the output,
    /// which is column 3, where the buffer puts it at byte 3.
    pub fn replace_in_ranges(&self, line: &[u8], tail: bool) -> (Vec<u8>, Vec<(usize, usize)>) {
        let rep = match &self.o.replace {
            Some(r) => r,
            None => return (line.to_vec(), Vec::new()),
        };
        let mut out = Vec::with_capacity(line.len());
        let mut ranges: Vec<(usize, usize)> = Vec::new();
        let mut written = 0usize;
        let mut w = MatchWalk {
            tail,
            ..MatchWalk::default()
        };
        while w.pos <= line.len() {
            let m = match &self.p.engines {
                // A literal match has no groups, but it does have group 0, which
                // `$0` expands to.
                Engines::Fixed(ls) => ls.find_from(line, w.pos).map(|(s, e)| (s, e, vec![(s, e)])),
                Engines::Re { re, .. } => re.captures_from(line, w.pos),
                Engines::Pcre2(re) => re.captures_from(line, w.pos),
            };
            let (s, e, caps) = match m {
                Some(v) => v,
                None => break,
            };
            // The same rule `next_match` applies through `MatchWalk::tail`: a
            // match at the end of a record that ends the file is not a match, so
            // a record whose only match was there is written back unchanged.
            if w.tail && s == line.len() {
                break;
            }
            if s == e {
                w.pos = e + 1;
                // An empty match that follows the previous one directly is not a
                // second match, so it is not replaced either.
                if w.last == Some(e) {
                    continue;
                }
            } else {
                w.pos = e;
            }
            w.last = Some(e);
            out.extend_from_slice(&line[written..s]);
            let at = out.len();
            expand(rep, &caps, &self.p.names, line, &mut out);
            ranges.push((at, out.len()));
            written = e;
        }
        out.extend_from_slice(&line[written.min(line.len())..]);
        (out, ranges)
    }
}

/// Where a match walk stands: the offset to search from, the end of the match
/// it reported last — what decides whether an empty match is adjacent to one
/// already reported — and whether the haystack is one ripgrep reports a match
/// at its end in.
#[derive(Default)]
struct MatchWalk {
    pos: usize,
    last: Option<usize>,
    /// The record being walked is the file's last and the file does not end
    /// with a separator. ripgrep reports no match at that offset, so a record
    /// whose only match was there has no matches left, which is why `-o '$'`
    /// over `cd` (no trailing newline) prints `cd`: with nothing to print, the
    /// record printer prints the record. `-c -o` counts that record as the one
    /// match it stands for, and `--stats` counts no match at all.
    tail: bool,
}

/// Append `rep` with its group references expanded.
///
/// `caps` holds the match's group spans, group 0 first, with `usize::MAX` for a
/// group that did not participate; `names` maps a group name to its index.
///
/// A `$` that begins no reference is literal: `$$` is one `$`, and so is a `$`
/// at the end, before a byte that cannot start a name, or before a `{` that is
/// never closed. That is the grammar ripgrep's replacement parser accepts.
fn expand(
    rep: &[u8],
    caps: &[(usize, usize)],
    names: &HashMap<String, usize>,
    line: &[u8],
    out: &mut Vec<u8>,
) {
    let mut i = 0usize;
    while i < rep.len() {
        if rep[i] != b'$' {
            out.push(rep[i]);
            i += 1;
            continue;
        }
        if i + 1 >= rep.len() {
            out.push(b'$');
            break;
        }
        let c = rep[i + 1];
        if c == b'$' {
            out.push(b'$');
            i += 2;
        } else if c == b'{' {
            match rep[i + 2..].iter().position(|&c| c == b'}') {
                Some(j) => {
                    push_group(&rep[i + 2..i + 2 + j], caps, names, line, out);
                    i += j + 3;
                }
                // An unclosed brace names nothing, so the `$` is literal and the
                // rest of the text is copied as it stands.
                None => {
                    out.push(b'$');
                    i += 1;
                }
            }
        } else if c.is_ascii_alphanumeric() || c == b'_' {
            let mut k = i + 1;
            while k < rep.len() && (rep[k].is_ascii_alphanumeric() || rep[k] == b'_') {
                k += 1;
            }
            push_group(&rep[i + 1..k], caps, names, line, out);
            i = k;
        } else {
            out.push(b'$');
            i += 1;
        }
    }
}

/// Append the text of the group a reference names: all digits is a group
/// number, anything else a group name, and a reference that is neither — or
/// names a group that did not take part — appends nothing.
fn push_group(
    name: &[u8],
    caps: &[(usize, usize)],
    names: &HashMap<String, usize>,
    line: &[u8],
    out: &mut Vec<u8>,
) {
    let text = std::str::from_utf8(name).unwrap_or("");
    let n = match text.parse::<usize>() {
        Ok(n) => Some(n),
        Err(_) => names.get(text).copied(),
    };
    if let Some(&(gs, ge)) = n.and_then(|n| caps.get(n)) {
        if gs != usize::MAX {
            out.extend_from_slice(&line[gs..ge]);
        }
    }
}

/// Run the flat table over one line, which answers "does this line match"
/// without the lazy DFA's per-call setup.
///
/// The separator that ends the line is fed last, because that is the byte that
/// satisfies `$`; a pattern able to match a separator never reaches this table,
/// so no match can be invented by it.
///
/// The skip is judged as in the whole-buffer walks, but per call: a line is the
/// whole universe here, so the sample runs over the line and there is nothing
/// to rejudge within it. A line whose skips cover little falls back to the bare
/// walk, which is what a dense line costs anyway. The step is several bytes wide
/// where the class step table holds, as in the whole-buffer walks.
#[inline]
fn dense_matches(d: &Dense, line: &[u8], sep: u8) -> bool {
    let trans = &d.trans;
    let match_min = d.match_min;
    let step = &d.step[..];
    let step_len = d.step_len as usize;
    let shift = d.cls_shift as usize;
    let cls = &d.cls;
    let mut state = d.start_ln;
    let mut i = 0usize;
    let mut calls = 0usize;
    let mut span = 0usize;
    let mut skip_on = true;
    while i < line.len() {
        let row = state as usize;
        // Nothing reachable from a dead state can match, so the rest of the
        // line cannot hold one: this is the line walk's early exit, and it is
        // what keeps a table affordable on a pattern that fails early.
        if d.skip[row] == Skip::Dead {
            return false;
        }
        if skip_on {
            let sk = &d.skip[row];
            if sk.moves() && !sk.contains(line[i]) {
                match sk.find(&line[i..]) {
                    Some(j) => {
                        span += j;
                        i += j;
                        calls += 1;
                        if calls == SKIP_JUDGE_CALLS {
                            if span < calls * SKIP_MIN_AVG_SPAN {
                                skip_on = false;
                            }
                            calls = 0;
                            span = 0;
                        }
                    }
                    // No byte of the rest of the line moves the state. The
                    // separator that ends the line can still be the byte
                    // that reveals the match (`.*$` is exactly this
                    // shape), so the line is decided by the separator
                    // step below, not by "nothing moved".
                    None => break,
                }
            }
        }
        if step_len != 0 && i + step_len <= line.len() {
            let idx = match step_len {
                2 => step_index::<2>(row, cls, shift, line, i),
                8 => step_index::<8>(row, cls, shift, line, i),
                _ => step_index::<4>(row, cls, shift, line, i),
            };
            let e = unsafe { *step.get_unchecked(idx) };
            let taken = (e & 0xff) as usize;
            if taken != 0 {
                return true;
            }
            i += step_len;
            state = (e >> 8) as u16;
        } else {
            state = unsafe { *trans.get_unchecked(row << 8 | line[i] as usize) };
            i += 1;
            if state >= match_min {
                return true;
            }
        }
    }
    let state = unsafe { *trans.get_unchecked((state as usize) << 8 | sep as usize) };
    state >= match_min
}

struct Fs<'a> {
    s: &'a Searcher,
    buf: &'a [u8],
    name: &'a [u8],
    out: &'a mut Vec<u8>,
    show_name: bool,

    selected: bool,
    matched_any: bool,
    match_count: u64,
    /// What `-c` prints for this file, which is `match_count` in every strategy
    /// but `-U`: there a match is not the unit, because ripgrep counts the
    /// records a match begins in — and the matches themselves when `-o` asks
    /// for them. `match_count` stays the number of matches, which is what
    /// `--max-count` limits.
    count_shown: u64,
    /// The record the last `count_shown` increment was credited to, for the
    /// `-U` rule that a run of matches beginning in one record counts once.
    count_shown_at: Option<usize>,
    reported: bool,
    stop: bool,

    after_remaining: usize,
    before_ring: BeforeRing,
    last_printed: Option<u64>,
    /// Bounds of the record the current strategy is judging, so context can
    /// buffer it without copying.
    cur_ls: usize,
    cur_le: usize,
    /// Output size at which to hand the buffer to `flush` and start over; 0
    /// disables it.
    flush_at: usize,
    /// Where a full buffer goes. The scan hands off blocks rather than growing
    /// one buffer to the size of its whole output, so what a run holds is a
    /// function of this threshold and not of how much the search matched.
    flush: &'a mut dyn Flush,
    /// Where pieces of a record go when the caller will write them from the
    /// buffer being scanned. `None` means every record's bytes are copied into
    /// `out`, which is what a caller that wants one contiguous block needs.
    defer: Option<&'a mut Defer>,
    /// Records before `buf` starts. One file scanned as several chunks needs
    /// each chunk's line numbers to count from where the file began, and the
    /// chunk that follows one already scanned is the only place that number is
    /// known.
    line_base: u64,
    /// Byte offset of `buf[0]` inside the whole file (for chunked `--json` `absolute_offset`).
    byte_base: usize,
    /// When true, the caller emits the file's `--json` `begin`/`end` objects once.
    json_chunk: bool,
    /// Offset of the first NUL byte, when the caller handed over a binary file
    /// that is nonetheless searched. A file named on the command line is
    /// searched whatever it holds — that is ripgrep's rule and this binary's —
    /// but its records are the binary bytes the flag exists to keep off the
    /// terminal, so they are not printed.
    binary_at: Option<usize>,
    /// How far the search reached, in bytes from the start of the buffer, or 0
    /// when it ran to the end. Only `-m` shortens it.
    searched_to: usize,
    /// Whether the one line standing in for those records has been written.
    binary_said: bool,
    /// Whether this file's `--heading` line has been written.
    headed: bool,
    /// Whether this file's `--json` `begin` object has been written, which is
    /// what decides whether the file appears in the stream at all.
    json_started: bool,
    /// JSON bytes written for this file, which is what its `end` object reports
    /// as printed.
    json_bytes: u64,
    /// Matches and matched lines in this file, for its `end` object.
    json_matches: u64,
    json_lines: u64,
    /// The last record already counted in `json_lines` under `-U`, where the
    /// unit is a record rather than a match: two matches in one record are one
    /// matched line, and a match covering three records is three.
    lines_covered: u64,
    /// How many records a match has begun in under `-U`, which is what `-m`
    /// caps there. It is not `-c`'s count, because `-c -o` counts matches.
    cap_shown: u64,
    /// Whether this buffer's flat table was abandoned mid-scan: the skip
    /// judge's own samples said its jumps pay nothing on this corpus, so the
    /// rest of the buffer verifies each record with the engine directly
    /// rather than through the table. See `dense_count` and `dense_scan`.
    no_table: bool,
    /// Which of this record's matches the record being written reports, for
    /// `--vimgrep`'s one-record-per-match form: only that match is wrapped in the
    /// match style under `--color`, and only its replacement is under `--replace`.
    /// `None` is every mode that writes the whole record once.
    emphasis: Option<usize>,
    /// Style bytes written into the output buffer since this buffer's scan began.
    /// `--stats` reports the printer's text and not the escape sequences around
    /// it, so what a record contributed is the buffer's growth less this one's.
    styled: usize,
    /// When this file's scan began, for its `end` object.
    json_started_at: Option<std::time::Instant>,
    /// Pre-encoded JSON path (`{"text":"..."}`), computed once per file.
    json_path_cached: Vec<u8>,
    /// Thread-local regex cache checked out lazily once per buffer scan.
    re_cache: Option<ReCacheGuard>,
}

/// Whether the prefilter's literal matches most of the probe lines.
///
/// A hit-per-hit jump pays a search, a backward and a forward separator scan
/// for every hit; walking the records pays one separator scan per line. When
/// nearly every line carries a hit, the walk is the cheaper of the two. Only a
/// heuristic — a wrong answer costs speed, not correctness.
///
/// A free function and not a method because `Fs::run` is not the only caller:
/// the chunked single-file path sizes its thread pool from the same answer, and
/// the two must not be able to disagree about which walk a buffer takes.
/// Whether every byte of `inner` lies in `outer`.
///
/// Two byte sets are compared here because one necessary condition replaces
/// another: a record holding the class factor necessarily holds a byte of the
/// first set, so the one-byte test is redundant when the factor's first
/// position covers it.
fn covers(outer: &[(u8, u8)], inner: &[(u8, u8)]) -> bool {
    inner
        .iter()
        .all(|&(lo, hi)| (lo..=hi).all(|b| outer.iter().any(|&(ol, oh)| ol <= b && b <= oh)))
}

pub(crate) fn literal_is_dense(buf: &[u8], pre: &LitSet, sep: u8) -> bool {
    if buf.len() < 4096 {
        return false;
    }
    let (lines, hits) = density_counts(buf, pre, sep, 4096);
    lines >= 8 && hits * 2 >= lines
}

fn factor_is_dense(buf: &[u8], cf: &ClassFactor, sep: u8) -> bool {
    if buf.len() < 8192 {
        return false;
    }
    let slice = &buf[..4096];
    let Some(first) = cf.find_from(slice, 0) else {
        return false;
    };
    let lines = count_seps(sep, slice) as u32;
    if lines < 8 {
        return false;
    }
    let flen = cf.len();
    let mut hits = 0u32;
    let mut pos = first;
    loop {
        let Some(j) = memchr(sep, &slice[pos + flen..]) else {
            break;
        };
        hits += 1;
        let next = pos + flen + j + 1;
        if next >= slice.len() {
            break;
        }
        match cf.find_from(slice, next) {
            Some(ns) => pos = ns,
            None => break,
        }
    }
    hits * 2 >= lines
}

/// Whether a stream should walk hit to hit rather than byte by byte.
pub(crate) fn stream_is_dense(buf: &[u8], pre: &LitSet, sep: u8) -> bool {
    let (lines, hits) = density_counts(buf, pre, sep, 1 << 20);
    lines >= 8 && hits * 8 >= lines
}

fn density_counts(buf: &[u8], pre: &LitSet, sep: u8, probe: usize) -> (u32, u32) {
    let slice = &buf[..buf.len().min(probe)];
    if sep == b'\n' {
        let Some((_, mut se)) = pre.find_from(slice, 0) else {
            return (0, 0);
        };
        let lines = count_seps(sep, slice) as u32;
        if lines < 8 {
            return (lines, 0);
        }
        let mut hits = 0u32;
        loop {
            let Some(j) = memchr(sep, &slice[se..]) else {
                break;
            };
            hits += 1;
            let next = se + j + 1;
            if next >= slice.len() {
                break;
            }
            match pre.find_from(slice, next) {
                Some((_, ne)) => se = ne,
                None => break,
            }
        }
        return (lines, hits);
    }
    let mut lines = 0u32;
    let mut hits = 0u32;
    let mut start = 0usize;
    while let Some(i) = memchr(sep, &slice[start..]) {
        let le = start + i;
        lines += 1;
        if pre.find_from(&slice[start..le], 0).is_some() {
            hits += 1;
        }
        start = le + 1;
    }
    (lines, hits)
}

/// Mutable state carried across stretches of `dense_count` and `dense_scan`.
struct DenseWalkState {
    i: usize,
    state: u16,
    calls: usize,
    span: usize,
    skip_on: bool,
    rejudge: usize,
    stepped: usize,
    skipped: usize,
    offs: usize,
    abandon: bool,
    final_done: bool,
}

/// Monomorphized inner DFA stretch walker (`STEP` in `{0, 2, 4, 8}`, `HAS_DEAD`
/// in `{false, true}`): hoists `step_len`, `rejudge`, `has_dead`, and `!skip_on`
/// completely out of the per-step inner loop and handles `Skip::Dead` inline
/// without breaking out to the outer loop.
///
/// Returns `true` when a match state (`>= match_min`) is reached, `false` when
/// `ws.i >= buf.len()` or `ws.abandon` triggers.
#[inline(always)]
fn dense_walk_stretch<const STEP: usize, const HAS_DEAD: bool>(
    d: &Dense,
    buf: &[u8],
    sep: u8,
    ws: &mut DenseWalkState,
) -> bool {
    let end = buf.len();
    let trans = &d.trans;
    let step = &d.step;
    let cls = &d.cls;
    let shift = d.cls_shift as usize;
    let match_min = d.match_min;
    let big_table = d.trans.len() > 64 * 256;

    while ws.i < end {
        if ws.abandon {
            return false;
        }
        let chunk_end = end.min(ws.rejudge);

        if !ws.skip_on {
            // Tight zero-skip inner loop (no `skip_on` or `rejudge` checks per step!).
            if STEP != 0 {
                while ws.i + STEP <= chunk_end {
                    let row = ws.state as usize;
                    if HAS_DEAD && d.skip[row] == Skip::Dead {
                        match memchr(sep, &buf[ws.i..]) {
                            Some(j) => {
                                ws.i += j + 1;
                                ws.state = d.start_ln;
                                continue;
                            }
                            None => {
                                ws.i = end;
                                ws.final_done = true;
                                return false;
                            }
                        }
                    }
                    let idx = step_index::<STEP>(row, cls, shift, buf, ws.i);
                    let e = unsafe { *step.get_unchecked(idx) };
                    let taken = (e & 0xff) as usize;
                    if taken != 0 {
                        ws.i += taken;
                        return true;
                    }
                    ws.i += STEP;
                    ws.stepped += STEP;
                    ws.state = (e >> 8) as u16;
                }
            }
            // 1-byte transitions (either `STEP == 0` or tail `< STEP` before `chunk_end`).
            while ws.i < chunk_end {
                let row = ws.state as usize;
                if HAS_DEAD && d.skip[row] == Skip::Dead {
                    match memchr(sep, &buf[ws.i..]) {
                        Some(j) => {
                            ws.i += j + 1;
                            ws.state = d.start_ln;
                            continue;
                        }
                        None => {
                            ws.i = end;
                            ws.final_done = true;
                            return false;
                        }
                    }
                }
                if STEP == 0 && !HAS_DEAD && ws.i + 4 <= chunk_end {
                    let b0 = unsafe { *buf.get_unchecked(ws.i) as usize };
                    let s1 = unsafe { *trans.get_unchecked((row << 8) | b0) };
                    if s1 >= match_min {
                        ws.i += 1;
                        ws.state = s1;
                        return true;
                    }
                    let b1 = unsafe { *buf.get_unchecked(ws.i + 1) as usize };
                    let s2 = unsafe { *trans.get_unchecked(((s1 as usize) << 8) | b1) };
                    if s2 >= match_min {
                        ws.i += 2;
                        ws.state = s2;
                        return true;
                    }
                    let b2 = unsafe { *buf.get_unchecked(ws.i + 2) as usize };
                    let s3 = unsafe { *trans.get_unchecked(((s2 as usize) << 8) | b2) };
                    if s3 >= match_min {
                        ws.i += 3;
                        ws.state = s3;
                        return true;
                    }
                    let b3 = unsafe { *buf.get_unchecked(ws.i + 3) as usize };
                    let s4 = unsafe { *trans.get_unchecked(((s3 as usize) << 8) | b3) };
                    if s4 >= match_min {
                        ws.i += 4;
                        ws.state = s4;
                        return true;
                    }
                    ws.i += 4;
                    ws.stepped += 4;
                    ws.state = s4;
                } else {
                    let b = unsafe { *buf.get_unchecked(ws.i) as usize };
                    let ns = unsafe { *trans.get_unchecked((row << 8) | b) };
                    ws.i += 1;
                    ws.stepped += 1;
                    ws.state = ns;
                    if ns >= match_min {
                        return true;
                    }
                }
            }
            if ws.i >= ws.rejudge {
                ws.rejudge = ws.i + SKIP_REJUDGE_BYTES;
                ws.skip_on = true;
                ws.calls = 0;
                ws.span = 0;
            }
            continue;
        }

        // Skip-enabled inner loop up to `chunk_end`.
        while ws.i < chunk_end {
            let row = ws.state as usize;
            if HAS_DEAD && d.skip[row] == Skip::Dead {
                match memchr(sep, &buf[ws.i..]) {
                    Some(j) => {
                        ws.i += j + 1;
                        ws.state = d.start_ln;
                        continue;
                    }
                    None => {
                        ws.i = end;
                        ws.final_done = true;
                        return false;
                    }
                }
            }
            let sk = unsafe { d.skip.get_unchecked(row) };
            let cur_b = unsafe { *buf.get_unchecked(ws.i) };
            if sk.moves() && !sk.contains(cur_b) {
                match sk.find(&buf[ws.i..]) {
                    Some(j) => {
                        ws.span += j;
                        ws.skipped += j;
                        ws.i += j;
                        ws.calls += 1;
                        if ws.calls == SKIP_JUDGE_CALLS {
                            if ws.span < ws.calls * SKIP_MIN_AVG_SPAN {
                                ws.skip_on = false;
                                ws.offs += 1;
                                if ws.offs == 2 && big_table && ws.stepped > 4 * ws.skipped {
                                    ws.abandon = true;
                                }
                                ws.calls = 0;
                                ws.span = 0;
                                break;
                            } else {
                                ws.offs = 0;
                                ws.calls = 0;
                                ws.span = 0;
                            }
                        }
                        if ws.i >= chunk_end {
                            break;
                        }
                    }
                    None => {
                        ws.i = end;
                        return false;
                    }
                }
            }
            if STEP != 0 && ws.i + STEP <= end {
                let idx = step_index::<STEP>(row, cls, shift, buf, ws.i);
                let e = unsafe { *step.get_unchecked(idx) };
                let taken = (e & 0xff) as usize;
                if taken != 0 {
                    ws.i += taken;
                    return true;
                }
                ws.i += STEP;
                ws.stepped += STEP;
                ws.state = (e >> 8) as u16;
            } else {
                let b = unsafe { *buf.get_unchecked(ws.i) as usize };
                let ns = unsafe { *trans.get_unchecked((row << 8) | b) };
                ws.i += 1;
                ws.stepped += 1;
                ws.state = ns;
                if ns >= match_min {
                    return true;
                }
            }
        }
        if ws.i >= ws.rejudge {
            ws.rejudge = ws.i + SKIP_REJUDGE_BYTES;
            ws.skip_on = true;
            ws.calls = 0;
            ws.span = 0;
        }
    }
    false
}

#[inline(always)]
fn dense_walk_dispatch(d: &Dense, buf: &[u8], sep: u8, ws: &mut DenseWalkState) -> bool {
    match (d.step_len, d.has_dead) {
        (8, false) => dense_walk_stretch::<8, false>(d, buf, sep, ws),
        (8, true) => dense_walk_stretch::<8, true>(d, buf, sep, ws),
        (4, false) => dense_walk_stretch::<4, false>(d, buf, sep, ws),
        (4, true) => dense_walk_stretch::<4, true>(d, buf, sep, ws),
        (2, false) => dense_walk_stretch::<2, false>(d, buf, sep, ws),
        (2, true) => dense_walk_stretch::<2, true>(d, buf, sep, ws),
        (_, false) => dense_walk_stretch::<0, false>(d, buf, sep, ws),
        (_, true) => dense_walk_stretch::<0, true>(d, buf, sep, ws),
    }
}

impl<'a> Fs<'a> {
    #[allow(clippy::too_many_arguments)]
    fn new(
        s: &'a Searcher,
        buf: &'a [u8],
        name: &'a [u8],
        show_name: bool,
        out: &'a mut Vec<u8>,
        flush_at: usize,
        flush: &'a mut dyn Flush,
        defer: Option<&'a mut Defer>,
    ) -> Self {
        Fs {
            s,
            buf,
            name,
            out,
            show_name,
            selected: false,
            matched_any: false,
            match_count: 0,
            count_shown: 0,
            count_shown_at: None,
            reported: false,
            stop: false,
            after_remaining: 0,
            before_ring: {
                let mut ring = BeforeRing::new();
                ring.resize(s.o.before);
                ring
            },
            last_printed: None,
            cur_ls: 0,
            cur_le: 0,
            flush_at,
            flush,
            defer,
            line_base: 0,
            byte_base: 0,
            json_chunk: false,
            binary_at: None,
            searched_to: 0,
            binary_said: false,
            no_table: false,
            headed: false,
            json_started: false,
            json_bytes: 0,
            json_matches: 0,
            json_lines: 0,
            lines_covered: 0,
            cap_shown: 0,
            emphasis: None,
            styled: 0,
            json_started_at: None,
            json_path_cached: Vec::new(),
            re_cache: None,
        }
    }

    /// Report the route this buffer's scan took, under the `trace` feature.
    ///
    /// One line per buffer: the route's name, the buffer's length, its separator
    /// count and its path, tab-separated on stderr. `docs/arithmetic.md` checks
    /// the route the model predicts against the route the program took, on the
    /// same buffer. Without the feature the body is empty, so the shipped binary
    /// carries no reporting and no branch.
    #[inline]
    fn trace(&self, route: &'static str) {
        #[cfg(feature = "trace")]
        {
            use std::io::Write;
            let _ = writeln!(
                std::io::stderr().lock(),
                "maxgrep-trace\t{route}\t{}\t{}\t{}",
                self.buf.len(),
                count_seps(self.s.o.rec_sep, self.buf),
                String::from_utf8_lossy(self.name)
            );
        }
        #[cfg(not(feature = "trace"))]
        let _ = route;
    }

    fn run(&mut self) {
        if self.buf.is_empty() {
            self.trace("empty");
            self.finish_file();
            return;
        }
        let o = &self.s.o;
        // `-m 0` selects nothing in GNU grep: no line is ever emitted, the
        // count is 0, and the exit status follows "no line matched". `-L`
        // still reports every file, because its verdict is "nothing matched",
        // which is settled before the first record is examined.
        if o.max_count == Some(0) {
            self.trace("max0");
            if o.files_without {
                self.emit_name();
                // GNU grep's exit status for `-L` follows whether a line
                // matched, not whether a file name was printed.
                self.selected = true;
            }
            return;
        }
        // Every match begins with a byte from the pattern's first set, so a
        // buffer holding none of those bytes cannot match. Answering that here
        // leaves the run in exactly the state a walk that found nothing would
        // have left it in — same count, same name, same exit status — so every
        // mode reports the same thing, and the flat DFA is never determinized
        // for corpus the pattern cannot occur in. That build is proportional to
        // the pattern and paid before a byte is read: 36 ms for a 1600-bound
        // repetition on this host, against which the one vector pass this test
        // costs is nothing.
        //
        // The test is asked only while the build is still ahead of the pattern,
        // because avoiding that build is the whole of what it is for: once the
        // table is there, a buffer the pattern cannot occur in ends at the
        // walk's own skip for the same one pass, and testing first would scan
        // every buffer of a tree a second time for nothing.
        //
        // An inverted search is the one mode this does not answer: every record
        // of a buffer with no match is selected, which is the opposite of the
        // no-records state left here, so `-v` keeps the walk.
        if !o.invert
            && self.s.p.dense.pending_build()
            && self.s.factor_prefilter().is_none()
            && self.s.p.buffer_cannot_match(self.buf)
        {
            self.trace("cannot_match");
            self.finish_file();
            return;
        }
        // `-U`: a match may span records, so the pattern is applied to the whole
        // buffer and every record of a match is printed.
        if o.multiline {
            self.trace("multiline");
            self.scan_multiline();
            self.finish_file();
            return;
        }
        // Absolute-anchor patterns are not per-line: match over the buffer.
        // The whole-region pass reports each match's own records and nothing
        // else, so the modes whose output depends on the records it never
        // crosses — an inverted search, and the neighbour records of a
        // context window — take the record walk, which asks the same
        // buffer-wide matches per record instead.
        if !self.s.p.verify_per_line {
            let o = &self.s.o;
            if !o.invert && o.before == 0 && o.after == 0 {
                self.trace("whole");
                self.scan_whole_region();
            } else {
                self.trace("records");
                self.scan_records();
            }
            self.finish_file();
            return;
        }
        // `-v -c` (pure inverted record count): `inverted = total_records - matching_records`.
        // Uses L2-tiled AVX2 `count_seps` plus the fastest non-inverted counting pass instead
        // of walking every record through `scan_records` + `account()`.
        if o.invert
            && o.count
            && !o.files_with
            && !o.files_without
            && !o.quiet
            && !o.only_matching
            && !o.stats
            && !o.json
            && o.before == 0
            && o.after == 0
            && o.max_count.is_none()
            && self.count_inverted_fast()
        {
            self.finish_file();
            return;
        }
        // `-v` inverted record emission via SIMD match-to-match jumping:
        // emits contiguous non-matching gaps zero-copy (or via tight `LineCounter`
        // formatting when `-n`/`-H`), skipping per-line matching and `account()`.
        if o.invert
            && !o.count
            && !o.files_with
            && !o.files_without
            && !o.quiet
            && !o.only_matching
            && !o.stats
            && !o.json
            && !o.color
            && !o.heading
            && !o.column
            && !o.vimgrep
            && o.before == 0
            && o.after == 0
            && o.max_count.is_none()
            && o.replace.is_none()
            && self.binary_at.is_none()
            && self.scan_jump_invert()
        {
            self.finish_file();
            return;
        }
        if !o.invert && o.before == 0 && o.after == 0 {
            let pre: Option<&LitSet> = self.s.prefilter();
            let count_only = o.count && !o.files_with && !o.files_without && !o.quiet;
            // A pattern satisfied at every position selects every line, so a
            // count is just the number of records and nothing is examined.
            // `--stats` still has to count each line's matches, which needs the
            // records themselves, and so does `-o`: `-c -o` counts matches, and
            // a pattern that matches at every position has one more of those in
            // a record than the record has bytes.
            if self.s.p.every_line
                && count_only
                && !o.only_matching
                && o.rec_sep == b'\n'
                && !o.stats
            {
                self.trace("count_all");
                self.count_all_records();
                self.finish_file();
                return;
            }
            if let Some(cf) = self.s.factor_prefilter() {
                if cf.exact_line || !factor_is_dense(self.buf, cf, o.rec_sep) {
                    self.trace("factor_jump");
                    self.scan_jump_factor(cf);
                    self.finish_file();
                    return;
                }
            }
            // A literal almost no line carries is what makes jumping cheap: the
            // walk crosses from one of its hits to the next. A literal most
            // lines carry leaves nothing to jump between, so that case keeps
            // the byte-driven walk even though a prefilter exists.
            let literal_dense = if o.only_matching {
                false
            } else {
                match pre {
                    Some(p) => self.literal_is_dense(p),
                    None => false,
                }
            };
            // `-c -o` counts matches, not records, which a byte-driven pass
            // cannot do: it settles that a record matched, not how many times.
            // The record walk is what counts them, so neither dense pass is
            // taken for it — without this, `-c -o ''` over a three-record buffer
            // answered three where ripgrep's five matches are the answer.
            let count_matches = o.count && o.only_matching;
            if !count_matches && !(pre.is_some() && !literal_dense) {
                if let Some(d) = self.s.p.dense.get_ref() {
                    // With no literal to jump to, the byte-driven walk is the
                    // whole scan rather than a fallback: it crosses the bytes
                    // that cannot move the automaton with a vector compare and
                    // only expands a line where one can. The one case it loses
                    // is a state whose moving set is nearly the whole alphabet,
                    // where there is nothing to cross and the record walk's
                    // separator scan is cheaper — so that case keeps the probe.
                    let accel = d.skip[d.start_ln as usize].moves();
                    if pre.is_none() || accel || self.dense_probe(d) {
                        // `dense_count` never has a record's bytes at hand, so
                        // `--stats` takes the walk that does.
                        if count_only && !o.stats {
                            self.trace("dense_count");
                            self.dense_count(d);
                        } else {
                            self.trace("dense_scan");
                            self.dense_scan(d);
                        }
                        self.finish_file();
                        return;
                    }
                }
            }
            if literal_dense && pre.is_some() {
                if self.try_scan_fixed_plain() {
                    self.finish_file();
                    return;
                }
                self.trace("records");
                self.scan_records();
                self.finish_file();
                return;
            }
            self.trace("jump");
            self.scan_jump();
        } else if self.jump_context_applies() {
            if let Some(cf) = self.s.factor_prefilter() {
                if cf.exact_line || !factor_is_dense(self.buf, cf, o.rec_sep) {
                    self.trace("factor_jump_ctx");
                    self.scan_jump_factor_context(cf);
                    self.finish_file();
                    return;
                }
            }
            if let Some(pre) = self.s.prefilter() {
                if !self.literal_is_dense(pre) {
                    self.trace("jump_ctx");
                    self.scan_jump_context(pre);
                    self.finish_file();
                    return;
                }
            }
            if self.dense_context_applies() {
                if let Some(d) = self.s.p.dense.get_ref() {
                    let accel = d.skip[d.start_ln as usize].moves();
                    let pre = self.s.prefilter();
                    if pre.is_none() || accel || self.dense_probe(d) {
                        self.trace("dense_scan");
                        self.dense_scan(d);
                        self.finish_file();
                        return;
                    }
                }
            }
            self.trace("records");
            self.scan_records();
        } else if self.dense_context_applies() {
            // A context search is the same walk plus the neighbours of each
            // record it reports, so it takes the byte-driven walk too. The
            // cases that keep the record walk are the ones whose output is not
            // a property of the records the walk crosses: an inverted search,
            // a count (`-c` wins over context, as in GNU grep), a cap on the
            // number of matches, and `-o` with context, where a matching
            // context line prints its spans rather than the whole record.
            //
            // The table can still fail to build here — a pattern over the
            // state cap determinizes to `None` — and the record walk answers
            // the same records, so it is the fallback rather than a panic.
            match self.s.p.dense.get_ref() {
                Some(d) => {
                    let accel = d.skip[d.start_ln as usize].moves();
                    let pre = self.s.prefilter();
                    if pre.is_none() || accel || self.dense_probe(d) {
                        self.trace("dense_scan");
                        self.dense_scan(d);
                        self.finish_file();
                        return;
                    }
                    self.trace("records");
                    self.scan_records();
                }
                None => {
                    self.trace("records");
                    self.scan_records();
                }
            }
        } else {
            self.trace("records");
            self.scan_records();
        }
        self.finish_file();
    }

    /// Whether a sparse context search (`-A`/`-B`/`-C`) can jump directly
    /// between SIMD prefilter or `ClassFactor` hits instead of scanning every
    /// non-matching line.
    fn jump_context_applies(&self) -> bool {
        let o = &self.s.o;
        let has_ctx = o.before > 0 || o.after > 0;
        !o.invert
            && has_ctx
            && !o.count
            && !o.files_with
            && !o.files_without
            && !o.quiet
            && o.max_count.is_none()
            && !(o.only_matching && !o.json)
            && self.binary_at.is_none()
    }

    /// Whether a context search can run on the byte-driven walk.
    fn dense_context_applies(&self) -> bool {
        let o = &self.s.o;
        let has_ctx = o.before > 0 || o.after > 0;
        !o.invert
            && !o.count
            && o.max_count.is_none()
            && !(o.only_matching && has_ctx)
            && has_ctx
            && self.s.p.dense.has_table()
    }

    /// Emit the records before a match the byte-driven walk reported.
    ///
    /// `ls` bounds the match's own record and `lineno` numbers it; records are
    /// consecutive, so the numbers before it follow from its own. They are found
    /// by scanning back over separators, and one already printed is not printed
    /// again.
    ///
    /// This runs *before* the match itself is emitted, because those records
    /// precede it in the output too. It also has to: the last number printed is
    /// what tells a record from one already written, and a match emitted first
    /// puts that number at the match's own line — at or past every record this
    /// is asked to print, so all of them would be dropped.
    fn emit_before(&mut self, ls: usize, lineno: u64) {
        let o = &self.s.o;
        if o.before == 0 {
            return;
        }
        let buf = self.buf;
        let sep = o.rec_sep;
        // `--json` reports whole records, so the per-match form does not apply.
        let only = o.only_matching && !o.json;
        let mut starts: Vec<usize> = Vec::with_capacity(o.before + 1);
        let mut cur = ls;
        while starts.len() < o.before && cur > 0 {
            cur = match memrchr(sep, &buf[..cur - 1]) {
                Some(j) => j + 1,
                None => 0,
            };
            starts.push(cur);
        }
        starts.reverse();
        starts.push(ls);
        let n = starts.len();
        for i in 0..n - 1 {
            let ln = lineno - (n - 1 - i) as u64;
            if self.last_printed.is_some_and(|last| ln <= last) {
                continue;
            }
            let content = &buf[starts[i]..starts[i + 1] - 1];
            if only {
                self.cur_ls = starts[i];
                self.cur_le = starts[i + 1] - 1;
                self.emit_only_matching(ln, b'-', content);
            } else {
                self.emit(ln, b'-', content);
            }
        }
    }

    /// Emit the records after a match the byte-driven walk reported, and return
    /// where the walk resumes.
    ///
    /// `le` bounds the match's own record and `lineno` numbers it. Each later
    /// record is verified with the same table the walk uses, so a record of the
    /// window that is itself a match is reported as one and restarts the window:
    /// that is what turns two overlapping groups into one. The walk resumes past
    /// the window it emitted, so nothing is reported twice, and a match found
    /// inside the window is counted here instead.
    fn emit_after(&mut self, d: &Dense, le: usize, lineno: u64) -> usize {
        let buf = self.buf;
        let o = &self.s.o;
        let sep = o.rec_sep;
        let only = o.only_matching && !o.json;
        // `-A`: the records after it, forward, while the window lasts.
        let mut cur = le + 1;
        let mut remaining = o.after;
        let mut ln = lineno + 1;
        while remaining > 0 && cur < buf.len() {
            let e = match memchr(sep, &buf[cur..]) {
                Some(j) => cur + j,
                None => buf.len(),
            };
            let content = &buf[cur..e];
            if dense_matches(d, content, sep) {
                self.matched_any = true;
                self.match_count += 1;
                self.count_shown = self.match_count;
                if !o.files_without {
                    self.selected = true;
                }
                if o.stats || o.json {
                    self.count_line(content);
                }
                if only {
                    self.cur_ls = cur;
                    self.cur_le = e;
                    self.emit_only_matching(ln, b':', content);
                } else {
                    self.emit(ln, b':', content);
                }
                remaining = o.after;
            } else {
                if only {
                    self.cur_ls = cur;
                    self.cur_le = e;
                    self.emit_only_matching(ln, b'-', content);
                } else {
                    self.emit(ln, b'-', content);
                }
                remaining -= 1;
            }
            ln += 1;
            cur = if e < buf.len() { e + 1 } else { e };
        }
        cur
    }

    /// Every record is selected: count them without examining a byte of
    /// content.
    fn count_all_records(&mut self) {
        let buf = self.buf;
        let sep = self.s.o.rec_sep;
        let mut n = count_seps(sep, buf);
        // A final record without a trailing separator still counts, and an
        // empty buffer has no records at all.
        if !buf.is_empty() && buf[buf.len() - 1] != sep {
            n += 1;
        }
        let count = n;
        self.match_count = count;
        self.count_shown = count;
        if count > 0 {
            self.matched_any = true;
            self.selected = true;
        }
    }

    /// Fast path for `-v -c` (pure inverted line count): compute
    /// `total_records - matching_records` using L2-hot 256 KiB tiling for fixed
    /// literals (1 DRAM pass instead of 2) and exact-line factors / dense DFAs.
    fn count_inverted_fast(&mut self) -> bool {
        let buf = self.buf;
        let sep = self.s.o.rec_sep;
        if self.s.p.every_line {
            self.trace("invert_count");
            self.match_count = 0;
            self.count_shown = 0;
            self.matched_any = false;
            self.selected = false;
            return true;
        }
        // Fixed literals: L2-tiled (256 KiB) search + `count_seps` on the same
        // hot tile — cuts DRAM reads in half and skips per-record `scan_records`.
        if let Engines::Fixed(ls) = &self.s.p.engines {
            if !self.s.p.matches_sep && sep == b'\n' {
                let mut total = 0u64;
                let mut matched = 0u64;
                let mut pos = 0usize;
                let end = buf.len();
                while pos < end {
                    let nominal = (pos + L2_TILE).min(end);
                    let tile_end = if nominal >= end {
                        end
                    } else {
                        match memchr(sep, &buf[nominal..]) {
                            Some(j) => nominal + j + 1,
                            None => end,
                        }
                    };
                    let tile = &buf[pos..tile_end];
                    let mut f = 0usize;
                    while let Some((_, se)) = ls.find_from(tile, f) {
                        matched += 1;
                        let le = memchr(sep, &tile[se..]).map_or(tile.len(), |i| se + i);
                        f = le + 1;
                        if f >= tile.len() {
                            break;
                        }
                    }
                    total += count_seps(sep, tile);
                    pos = tile_end;
                }
                if !buf.is_empty() && buf[end - 1] != sep {
                    total += 1;
                }
                let inv = total.saturating_sub(matched);
                self.trace("invert_count");
                self.match_count = inv;
                self.count_shown = inv;
                if inv > 0 {
                    self.matched_any = true;
                    self.selected = true;
                }
                return true;
            }
        }
        let matched = if let Some(cf) = self.s.factor_prefilter() {
            if !cf.exact_line {
                return false;
            }
            let flen = cf.len();
            let mut m = 0u64;
            let mut from = 0usize;
            while let Some(s) = cf.find_from(buf, from) {
                m += 1;
                let le = memchr(sep, &buf[s + flen..]).map_or(buf.len(), |i| s + flen + i);
                from = le + 1;
                if from >= buf.len() {
                    break;
                }
            }
            m
        } else if self.s.prefilter().is_none() {
            let Some(d) = self.s.p.dense.get_ref() else {
                return false;
            };
            self.dense_count(d);
            let m = self.match_count;
            self.match_count = 0;
            self.count_shown = 0;
            self.matched_any = false;
            self.selected = false;
            m
        } else {
            return false;
        };
        let total = count_seps(sep, buf) + u64::from(!buf.is_empty() && buf[buf.len() - 1] != sep);
        let inv = total.saturating_sub(matched);
        self.trace("invert_count");
        self.match_count = inv;
        self.count_shown = inv;
        if inv > 0 {
            self.matched_any = true;
            self.selected = true;
        }
        true
    }

    /// Emit a contiguous slice `buf[start..stop]` of non-matching records with
    /// zero per-line formatting (zero-copy via `flush.block` or `defer`).
    #[inline]
    fn emit_bulk_span(&mut self, start: usize, stop: usize, sep: u8) {
        if start >= stop {
            return;
        }
        self.selected = true;
        self.matched_any = true;
        let gap = &self.buf[start..stop];
        let ends_with_sep = gap[gap.len() - 1] == sep;
        if self.flush_at != 0 && gap.len() >= BULK_RECORD {
            self.flush_now();
            if ends_with_sep {
                self.flush.block(gap);
            } else {
                self.flush.record(gap, sep);
            }
            return;
        }
        if ends_with_sep {
            if self.defer(gap) {
                return;
            }
            self.out.extend_from_slice(gap);
        } else {
            if self.defer(gap) {
                self.out.push(sep);
                return;
            }
            self.out.extend_from_slice(gap);
            self.out.push(sep);
        }
        self.flush_block();
    }

    /// Emit all records in `buf[start..stop]` with prebuilt `prefix` and/or
    /// incremental ASCII `LineCounter` without invoking any pattern matcher.
    #[inline]
    fn emit_gap_prefixed(
        &mut self,
        start: usize,
        stop: usize,
        sep: u8,
        prefix: &[u8],
        lc: &mut Option<LineCounter>,
    ) {
        if start >= stop {
            return;
        }
        self.selected = true;
        self.matched_any = true;
        let buf = self.buf;
        let flush_at = self.flush_at;
        let mut p = start;
        while p < stop {
            let (le, next_p) = match memchr(sep, &buf[p..stop]) {
                Some(j) => (p + j, p + j + 1),
                None => (stop, stop),
            };
            if !prefix.is_empty() {
                self.out.extend_from_slice(prefix);
            }
            if let Some(counter) = lc.as_mut() {
                self.out.extend_from_slice(counter.as_bytes());
                self.out.push(b':');
                counter.inc_one();
            }
            self.out.extend_from_slice(&buf[p..le]);
            self.out.push(sep);
            if flush_at != 0 && self.out.len() >= flush_at {
                self.flush_now();
            }
            p = next_p;
        }
    }

    /// SIMD match-to-match jump kernel for `-v` (inverted match emission).
    ///
    /// Instead of splitting and testing every non-matching line individually,
    /// jumps directly between SIMD matches and emits each contiguous non-matching
    /// gap in bulk (zero-copy when plain, or tight `LineCounter` loop for `-n`/`-H`).
    fn scan_jump_invert(&mut self) -> bool {
        let buf = self.buf;
        let o = &self.s.o;
        let sep = o.rec_sep;
        if self.s.p.every_line || self.s.p.matches_sep {
            return false;
        }
        enum InvDriver<'a> {
            Fixed(&'a LitSet),
            Factor(&'a ClassFactor),
            RegexPre(&'a LitSet),
        }
        let driver = match &self.s.p.engines {
            Engines::Fixed(ls) => InvDriver::Fixed(ls),
            Engines::Re { pre, .. } => {
                if let Some(cf) = self.s.factor_prefilter() {
                    if cf.exact_line {
                        InvDriver::Factor(cf)
                    } else if let Some(ls) = pre.as_ref() {
                        InvDriver::RegexPre(ls)
                    } else {
                        return false;
                    }
                } else if let Some(ls) = pre.as_ref() {
                    InvDriver::RegexPre(ls)
                } else {
                    return false;
                }
            }
            Engines::Pcre2(_) => return false,
        };

        self.trace("invert_jump");
        let end = buf.len();
        let plain = !self.show_name && !o.line_number;
        let mut prefix = Vec::new();
        if self.show_name {
            crate::walk::push_path(&mut prefix, self.name);
            prefix.push(if o.name_sep == 0 { 0 } else { b':' });
        }
        let mut lc = o.line_number.then(|| LineCounter::new(self.line_base + 1));

        let mut emit_pos = 0usize;
        let mut search_from = 0usize;
        while search_from < end {
            let found_span = match driver {
                InvDriver::Fixed(ls) => ls.find_from(buf, search_from),
                InvDriver::Factor(cf) => cf.find_from(buf, search_from).map(|s| (s, s + cf.len())),
                InvDriver::RegexPre(ls) => ls.find_from(buf, search_from),
            };
            let Some((s, se)) = found_span else {
                break;
            };
            let ls = if s == 0 {
                0
            } else {
                memrchr(sep, &buf[..s]).map_or(0, |i| i + 1)
            };
            let le = memchr(sep, &buf[se..]).map_or(end, |i| se + i);
            let is_match = match driver {
                InvDriver::Fixed(_) | InvDriver::Factor(_) => true,
                InvDriver::RegexPre(_) => {
                    self.s
                        .verify_with_cache(&buf[ls..le], true, &mut self.re_cache)
                }
            };
            if is_match {
                if ls > emit_pos {
                    if plain {
                        self.emit_bulk_span(emit_pos, ls, sep);
                    } else {
                        self.emit_gap_prefixed(emit_pos, ls, sep, &prefix, &mut lc);
                    }
                }
                if let Some(counter) = lc.as_mut() {
                    counter.inc_one();
                }
                emit_pos = (le + 1).min(end);
            }
            search_from = le + 1;
        }
        if emit_pos < end {
            if plain {
                self.emit_bulk_span(emit_pos, end, sep);
            } else {
                self.emit_gap_prefixed(emit_pos, end, sep, &prefix, &mut lc);
            }
        }
        true
    }

    /// Ultra-tight plain line emitter for `Engines::Fixed` when no fancy formatting
    /// flags (`-o`, `-c`, `--color`, `--json`, `--stats`, `-m`, context, etc.) apply.
    ///
    /// - Without `-n`/`-H`: coalesces contiguous matching lines into a single
    ///   bulk slice copy (or zero-copy `flush.block`/`defer`), skipping `account()`
    ///   and `emit_at()` completely.
    /// - With `-n`/`-H`: uses 256 KiB L2-hot tiling for `count_seps` + `LineCounter`
    ///   (zero divisions, 1× DRAM read).
    fn try_scan_fixed_plain(&mut self) -> bool {
        let o = &self.s.o;
        if o.invert
            || o.count
            || o.only_matching
            || o.files_with
            || o.files_without
            || o.quiet
            || o.stats
            || o.json
            || o.color
            || o.heading
            || o.column
            || o.vimgrep
            || o.before > 0
            || o.after > 0
            || o.max_count.is_some()
            || o.replace.is_some()
            || self.binary_at.is_some()
            || self.s.p.matches_sep
        {
            return false;
        }
        let Engines::Fixed(ls) = &self.s.p.engines else {
            return false;
        };
        let buf = self.buf;
        let end = buf.len();
        let sep = o.rec_sep;

        if !self.show_name && !o.line_number {
            self.trace("jump_plain");
            let mut from = 0usize;
            let mut run_start: Option<usize> = None;
            let mut run_end = 0usize;
            while let Some((s, se)) = ls.find_from(buf, from) {
                let line_start = if s == from {
                    from
                } else {
                    memrchr(sep, &buf[from..s]).map_or(from, |i| from + i + 1)
                };
                let line_end = memchr(sep, &buf[se..]).map_or(end, |i| se + i);
                if line_end < end {
                    let span_end = line_end + 1;
                    if run_start.is_some() && line_start == run_end {
                        run_end = span_end;
                    } else {
                        if let Some(rs) = run_start {
                            self.emit_bulk_span(rs, run_end, sep);
                        }
                        run_start = Some(line_start);
                        run_end = span_end;
                    }
                    from = span_end;
                    if from >= end {
                        break;
                    }
                } else {
                    // Unterminated final record
                    if let Some(rs) = run_start.take() {
                        self.emit_bulk_span(rs, run_end, sep);
                    }
                    self.emit_bulk_span(line_start, end, sep);
                    break;
                }
            }
            if let Some(rs) = run_start {
                self.emit_bulk_span(rs, run_end, sep);
            }
            return true;
        }

        // Fast `-n` / `-H` path with L2-hot 256 KiB tiling and `LineCounter`.
        self.trace("jump_plain_meta");
        let mut prefix = Vec::new();
        if self.show_name {
            crate::walk::push_path(&mut prefix, self.name);
            prefix.push(if o.name_sep == 0 { 0 } else { b':' });
        }
        let need_ln = o.line_number;
        let mut lc = need_ln.then(|| LineCounter::new(self.line_base + 1));
        let mut nl = 0u64;
        let mut counted_to = 0usize;
        let mut prev_le: Option<usize> = None;
        let flush_at = self.flush_at;

        if need_ln && sep == b'\n' && end > L2_TILE {
            // L2-tiled search + newline counting so `count_seps` always hits L2!
            let mut tile_pos = 0usize;
            while tile_pos < end {
                let nominal = (tile_pos + L2_TILE).min(end);
                let tile_end = if nominal >= end {
                    end
                } else {
                    match memchr(sep, &buf[nominal..]) {
                        Some(j) => nominal + j + 1,
                        None => end,
                    }
                };
                let tile = &buf[tile_pos..tile_end];
                let mut f = 0usize;
                let mut tile_counted = 0usize;
                let mut prev_tile_le: Option<usize> = None;
                while let Some((s, se)) = ls.find_from(tile, f) {
                    let lstart = if s == 0 {
                        0
                    } else {
                        memrchr(sep, &tile[..s]).map_or(0, |i| i + 1)
                    };
                    let lend = memchr(sep, &tile[se..]).map_or(tile.len(), |i| se + i);
                    if lstart > 0 && prev_tile_le == Some(lstart - 1) {
                        nl += 1;
                    } else {
                        nl += count_seps(sep, &tile[tile_counted..lstart]);
                    }
                    tile_counted = lstart;
                    prev_tile_le = Some(lend);
                    self.selected = true;
                    self.matched_any = true;
                    if !prefix.is_empty() {
                        self.out.extend_from_slice(&prefix);
                    }
                    if let Some(counter) = lc.as_mut() {
                        counter.set(self.line_base + nl + 1);
                        self.out.extend_from_slice(counter.as_bytes());
                        self.out.push(b':');
                    }
                    self.out.extend_from_slice(&tile[lstart..lend]);
                    self.out.push(sep);
                    if flush_at != 0 && self.out.len() >= flush_at {
                        self.flush_now();
                    }
                    f = lend + 1;
                    if f >= tile.len() {
                        break;
                    }
                }
                if tile_end < end {
                    // Finish counting this L2-hot tile's remaining newlines!
                    nl += count_seps(sep, &tile[tile_counted..]);
                }
                tile_pos = tile_end;
            }
            return true;
        }

        let mut from = 0usize;
        while let Some((s, se)) = ls.find_from(buf, from) {
            let lstart = if s == 0 {
                0
            } else {
                memrchr(sep, &buf[..s]).map_or(0, |i| i + 1)
            };
            let lend = memchr(sep, &buf[se..]).map_or(end, |i| se + i);
            if need_ln {
                if lstart > 0 && prev_le == Some(lstart - 1) {
                    nl += 1;
                } else {
                    nl += count_seps(sep, &buf[counted_to..lstart]);
                }
                counted_to = lstart;
            }
            prev_le = Some(lend);
            self.selected = true;
            self.matched_any = true;
            if !prefix.is_empty() {
                self.out.extend_from_slice(&prefix);
            }
            if let Some(counter) = lc.as_mut() {
                counter.set(self.line_base + nl + 1);
                self.out.extend_from_slice(counter.as_bytes());
                self.out.push(b':');
            }
            self.out.extend_from_slice(&buf[lstart..lend]);
            self.out.push(sep);
            if flush_at != 0 && self.out.len() >= flush_at {
                self.flush_now();
            }
            from = lend + 1;
            if from >= end {
                break;
            }
        }
        true
    }

    /// Whether the prefilter's literal matches most of the probe lines.
    ///
    /// A hit-per-hit jump pays a search, a backward and a forward separator
    /// scan for every hit; walking the records pays one separator scan per
    /// line. When nearly every line carries a hit, the walk is the cheaper of
    /// the two. Only a heuristic — a wrong answer costs speed, not correctness.
    fn literal_is_dense(&self, pre: &LitSet) -> bool {
        literal_is_dense(self.buf, pre, self.s.o.rec_sep)
    }

    // ── output ──────────────────────────────────────────────────────────────

    /// Write one `--json` record: `begin` once per file, then a `match` or a
    /// `context` object, whose `lines` text carries the record terminator when
    /// the record had one and whose offsets are absolute in the file.
    fn emit_json(&mut self, lineno: u64, fs: u8, content: &[u8]) {
        let o = &self.s.o;
        let mut written = 0u64;
        let start = self
            .json_started_at
            .get_or_insert_with(std::time::Instant::now);
        let _ = start;
        if !self.json_started {
            self.json_started = true;
            self.json_begin(&mut written);
        }
        // The line's offset is where its bytes begin in the buffer, which is
        // the same relation every strategy's slice has to the buffer.
        let off = content.as_ptr() as usize - self.buf.as_ptr() as usize;
        let sep =
            off + content.len() < self.buf.len() && self.buf[off + content.len()] == o.rec_sep;
        self.json_put(&mut written, b"{\"type\":\"");
        self.json_put(&mut written, if fs == b':' { b"match" } else { b"context" });
        self.json_put(&mut written, b"\",\"data\":{\"path\":");
        self.json_name(&mut written);
        self.json_put(&mut written, b",\"lines\":");
        let stream: Stream = if self.flush_at == 0 {
            None
        } else {
            Some(&mut *self.flush)
        };
        json_line(self.out, stream, o.rec_sep, &mut written, content, sep);
        if o.no_line_number {
            self.json_put(&mut written, b",\"line_number\":null");
        } else {
            self.json_put(&mut written, b",\"line_number\":");
            let at = self.out.len();
            push_u64(self.out, lineno);
            written += (self.out.len() - at) as u64;
        }
        self.json_put(&mut written, b",\"absolute_offset\":");
        {
            let at = self.out.len();
            push_u64(self.out, (self.byte_base + off) as u64);
            written += (self.out.len() - at) as u64;
        }
        self.json_put(&mut written, b",\"submatches\":[");
        if fs == b':' {
            let mut w = MatchWalk {
                tail: !sep,
                ..MatchWalk::default()
            };
            let mut first = true;
            while let Some((s, e)) = self.s.next_match_cached(content, &mut w, &mut self.re_cache) {
                if !first {
                    self.json_put(&mut written, b",");
                }
                first = false;
                let at = self.out.len();
                json_submatch(self.out, content, s, e, o.replace.as_deref());
                written += (self.out.len() - at) as u64;
                self.flush_block();
            }
        }
        self.json_put(&mut written, b"]}}\n");
        stats_add(&STATS.bytes_printed, written);
        self.json_bytes += written;
    }

    /// One `--json` record for a run of multiline matches whose records are
    /// contiguous: `lines` is every record they cover, and each match's own span
    /// is one of the `submatches`. ripgrep writes one object for such a run and
    /// a separate object once an unmatched record separates two matches.
    /// Write one `--json` match object, a piece at a time.
    ///
    /// The object is not built and then written: its pieces go into the output
    /// buffer and the buffer is handed on whenever it reaches the caller's
    /// threshold, so what a run holds does not depend on how many matches the
    /// record has. Building it whole made the object's size — 12 MB for 262,144
    /// matches in one record, 120 MB for 2.6 million — the run's memory, under
    /// any `--buffer-hint`. The match list itself is still collected, because the
    /// object's text is written before its submatches and its text is not known
    /// until the object closes; ripgrep holds its match list too.
    ///
    /// `flush_at == 0` is a caller that collects the whole block itself and
    /// writes it in one go, which is the one case that cannot stream.
    fn emit_json_group(&mut self, first: u64, start: usize, end: usize, spans: &[(usize, usize)]) {
        let o = &self.s.o;
        let mut written = 0u64;
        self.json_started_at
            .get_or_insert_with(std::time::Instant::now);
        if !self.json_started {
            self.json_started = true;
            self.json_begin(&mut written);
        }
        let sep = end < self.buf.len() && self.buf[end] == o.rec_sep;
        self.json_put(&mut written, b"{\"type\":\"match\",\"data\":{\"path\":");
        self.json_name(&mut written);
        self.json_put(&mut written, b",\"lines\":");
        let stream: Stream = if self.flush_at == 0 {
            None
        } else {
            Some(&mut *self.flush)
        };
        json_line(
            self.out,
            stream,
            o.rec_sep,
            &mut written,
            &self.buf[start..end],
            sep,
        );
        if o.no_line_number {
            self.json_put(&mut written, b",\"line_number\":null");
        } else {
            self.json_put(&mut written, b",\"line_number\":");
            let at = self.out.len();
            push_u64(self.out, first);
            written += (self.out.len() - at) as u64;
        }
        self.json_put(&mut written, b",\"absolute_offset\":");
        {
            let at = self.out.len();
            push_u64(self.out, start as u64);
            written += (self.out.len() - at) as u64;
        }
        self.json_put(&mut written, b",\"submatches\":[");
        for (i, (a, b)) in spans.iter().enumerate() {
            if i > 0 {
                self.json_put(&mut written, b",");
            }
            let at = self.out.len();
            json_submatch(
                self.out,
                &self.buf[start..end],
                *a,
                *b,
                o.replace.as_deref(),
            );
            written += (self.out.len() - at) as u64;
            // The submatches are the one part of this object with no bound of
            // its own, and a record can hold millions of them, so they are
            // handed over as they fill rather than after the object. An object
            // reaching the writer in pieces is what its text already does
            // through `json_line`, and what `--json` without `-U` already does
            // for one record's matches.
            self.flush_block();
        }
        self.json_put(&mut written, b"]}}\n");
        stats_add(&STATS.bytes_printed, written);
        self.json_bytes += written;
    }

    /// Append to the output buffer, counting what the record has written.
    ///
    /// The count is what `--stats` and the `end` object report as
    /// `bytes_printed`, and a streamed record's pieces leave the buffer as they
    /// are written, so the buffer's own length no longer says what the record
    /// contributed.
    fn json_put(&mut self, written: &mut u64, bytes: &[u8]) {
        self.out.extend_from_slice(bytes);
        *written += bytes.len() as u64;
    }

    /// The `begin` object, written once per file and counted with the first
    /// record that follows it.
    fn json_begin(&mut self, written: &mut u64) {
        let before = self.out.len();
        self.out
            .extend_from_slice(b"{\"type\":\"begin\",\"data\":{\"path\":");
        json_path(self.out, self.name);
        self.out.extend_from_slice(b"}}\n");
        *written += (self.out.len() - before) as u64;
    }

    /// The file's name as a JSON string, cached once per file.
    fn json_name(&mut self, written: &mut u64) {
        if self.json_path_cached.is_empty() {
            json_path(&mut self.json_path_cached, self.name);
        }
        self.out.extend_from_slice(&self.json_path_cached);
        *written += self.json_path_cached.len() as u64;
    }

    /// Write this file's `--json` `end` object, which is only written when the
    /// file produced a record: a file with no match has no `begin` either.
    fn emit_json_end(&mut self) {
        if !self.json_started || self.json_chunk {
            return;
        }
        let nanos = self
            .json_started_at
            .map_or(0, |t| t.elapsed().as_nanos() as u64);
        let mut end = Vec::with_capacity(256);
        end.extend_from_slice(b"{\"type\":\"end\",\"data\":{\"path\":");
        json_path(&mut end, self.name);
        match self.binary_at {
            Some(off) => end.extend_from_slice(format!(",\"binary_offset\":{}", off).as_bytes()),
            None => end.extend_from_slice(b",\"binary_offset\":null"),
        }
        end.extend_from_slice(b",\"stats\":{\"elapsed\":");
        json_elapsed(&mut end, nanos, false);
        end.extend_from_slice(
            format!(
                ",\"searches\":1,\"searches_with_match\":{},\"bytes_searched\":{},\"bytes_printed\":{},\"matched_lines\":{},\"matches\":{}",
                u8::from(self.selected),
                self.binary_at.unwrap_or(match self.searched_to {
                    0 => self.buf.len(),
                    to => to.min(self.buf.len()),
                }),
                self.json_bytes,
                self.json_lines,
                self.json_matches
            )
            .as_bytes(),
        );
        end.extend_from_slice(b"}}}\n");
        self.out.extend_from_slice(&end);
    }

    /// Whether `content` is the last record of the scanned buffer and the buffer
    /// does not end with a separator — the only record `MatchWalk::tail` is set
    /// for. The slice's own offset is what says so, the same relation the JSON
    /// writer's separator test uses.
    fn unterminated(&self, content: &[u8]) -> bool {
        let off = content.as_ptr() as usize - self.buf.as_ptr() as usize;
        off + content.len() >= self.buf.len()
    }

    /// Write one selected (`fs == ':'`) or context (`fs == '-'`) record.
    ///
    /// Under `--vimgrep` a selected line is one record per match, each with that
    /// match's column; every other mode is one record per line.
    fn emit(&mut self, lineno: u64, fs: u8, content: &[u8]) {
        let o = &self.s.o;
        // `--json` reports one object per record whatever the text modes would
        // print, so the per-match forms below do not apply to it.
        if o.json || !(o.vimgrep && fs == b':' && !o.only_matching) {
            self.emit_at(lineno, fs, content, Some(0));
            return;
        }
        let tail = self.unterminated(content);
        let mut w = MatchWalk {
            tail,
            ..MatchWalk::default()
        };
        // `--replace` prints the rewritten record, so the column a per-match record
        // carries is where that match's replacement begins in the printed text, not
        // where the match began in what the buffer holds: `aa aa` rewritten to
        // `X X` puts its second match at byte 2, which ripgrep reports as column 3.
        let cols = if o.replace.is_some() {
            Some(self.s.replace_in_ranges(content, tail).1)
        } else {
            None
        };
        let mut found = false;
        let mut index = 0usize;
        while let Some((s, _)) = self.s.next_match(content, &mut w) {
            found = true;
            let col = match cols.as_ref().and_then(|r| r.get(index)) {
                Some(&(at, _)) => at + 1,
                None => s + 1,
            };
            // Only this match is the record's, so only it is styled.
            self.emphasis = Some(index);
            index += 1;
            self.emit_at(lineno, fs, content, Some(col));
        }
        self.emphasis = None;
        if !found {
            self.emit_at(lineno, fs, content, None);
        }
    }

    /// Write one record. `col` is the already-known column of the match this
    /// record reports, or `Some(0)` to take the first match on the line. It is
    /// `None` for a record whose matches were all ones ripgrep does not report,
    /// which carries no column at all: `--column '$'` over `cd` (no trailing
    /// newline) prints `1:cd`, not a column for the match that was dropped.
    fn emit_at(&mut self, lineno: u64, fs: u8, content: &[u8], col: Option<usize>) {
        let o = &self.s.o;
        if o.json {
            self.emit_json(lineno, fs, content);
            self.last_printed = Some(lineno);
            // The JSON writer returns before the record path's tail, so the
            // hand-off has to happen here as well as there.
            self.flush_block();
            return;
        }
        // A binary file that is searched has no records to print: they are the
        // bytes this flag exists to keep off the terminal. What stands in for
        // them is written once, and the file is dropped there.
        //
        // With a before-context window the case splits on the record that
        // reaches the printer first: a context record before the match means
        // ripgrep prints nothing at all there and reports no match, while the
        // file's first record reaching it selected is the match with nothing
        // before it, where ripgrep prints the notice as it does with no window.
        if let Some(off) = self.binary_at {
            if o.before == 0 || fs == b':' {
                self.emit_binary_notice(off);
            } else {
                let said = self.binary_said;
                self.binary_said = true;
                // A notice already written is the match reported; only a
                // context record before the match is what ripgrep reports as
                // no match at all, so only that clears the file's verdict.
                if !said {
                    self.selected = false;
                }
                self.stop = true;
            }
            return;
        }
        // `--stats` reports the bytes of what the record printer wrote: a file
        // name printed by `-l` and a count are not records and contribute
        // nothing, while a record's own name, line number and column do.
        let mut counted = if o.stats { self.out.len() } else { 0 };
        // The style bytes this record adds are not part of that count: ripgrep
        // reports the printer's text, and an escape sequence is not text.
        let styled = self.styled;
        // Bytes this record wrote past the buffer. A record large enough to be
        // written through empties the buffer first, which takes this record's
        // own name, line number and column out with it, so what it had buffered
        // is counted here instead of from the buffer's length at the end.
        let mut through = 0u64;
        // Whether the record went to the writer together with the separator
        // that ends it. A record large enough to be written through is one line,
        // and the line is not complete until that byte is out with it.
        let mut sep_written = false;
        if o.heading && self.show_name && !self.headed {
            self.headed = true;
            if HEADING_PRINTED.swap(true, Ordering::Relaxed) {
                self.out.push(b'\n');
            }
            self.write_name(true, fs);
        }
        if (o.before > 0 || o.after > 0) && !o.files_without {
            if let Some(last) = self.last_printed {
                if lineno != last && lineno != last + 1 {
                    // The separator is a line of its own, so it ends the way every
                    // other line does: `--null-data` terminates it with the record
                    // separator, not with a `\n` the run never uses.
                    self.out.extend_from_slice(b"--");
                    self.out.push(o.rec_sep);
                }
            }
        }
        if self.show_name && !o.heading {
            self.write_name(false, fs);
        }
        if o.line_number {
            self.style(LINE_STYLE);
            push_u64(self.out, lineno);
            self.style(RESET);
            self.out.push(fs);
        }
        // `--column`: the byte column of the first match on the line, and nothing
        // at all for a record that has none.
        if o.column {
            if let Some(col) = col {
                // The column is the first reported match's own start, so a record
                // whose matches were all ones ripgrep does not report carries no
                // column at all — the same as a record that is not a match at all,
                // which is what a context record and a `-v` record are. ripgrep
                // prints no column for either, and never a zero.
                let col = if col != 0 {
                    Some(col)
                } else {
                    match self.s.find_match_in(content, 0) {
                        Some((s, _)) if !(self.unterminated(content) && s == content.len()) => {
                            Some(s + 1)
                        }
                        _ => None,
                    }
                };
                if let Some(col) = col {
                    self.style(COLUMN_STYLE);
                    push_u64(self.out, col as u64);
                    self.style(RESET);
                    self.out.push(fs);
                }
            }
        }
        // `--replace` rewrites every record that carries a match, context records
        // included: `-C1 -v --replace X cd` over `ab\ncd\nef\n` prints `X` for
        // the record `cd` holds, which is shown as context because `-v` selected
        // the two records around it. A record with no match of its own is
        // written back unchanged.
        if o.replace.is_some() {
            let pre = self.out.len();
            let bulk = self.replaced(content, &mut sep_written);
            if bulk != 0 {
                through += (pre - counted) as u64 + bulk as u64;
                counted = 0;
            }
        } else {
            let pre = self.out.len();
            let bulk = self.highlighted(content, fs, &mut sep_written);
            if bulk != 0 {
                through += (pre - counted) as u64 + bulk as u64;
                counted = 0;
            }
        }
        if !sep_written {
            self.out.push(o.rec_sep);
        }
        // `--stats` counts the bytes of the records, which is what ripgrep
        // reports: a file name printed by `-l` or a count is not a record, so
        // neither contributes, and the escape sequences around a match are not
        // text, so neither do they. `counted` is where the buffer's tail began,
        // which a written-through record resets: the hand-off emptied it.
        if o.stats {
            stats_add(
                &STATS.bytes_printed,
                (self.out.len() - counted) as u64 + through - (self.styled - styled) as u64,
            );
        }
        self.last_printed = Some(lineno);
        self.flush_block();
    }

    /// Write the one line that stands in for a binary file's records, and drop
    /// the file there.
    ///
    /// A file named on the command line is searched whatever it holds, and what
    /// it holds is not something to print: ripgrep names instead the byte that
    /// made the file binary. It stops searching the file at that point, which is
    /// why `-c` over the same file reports a count this line never shows — a
    /// count is not a record, so it takes the search to the end and nothing is
    /// written here.
    fn emit_binary_notice(&mut self, off: usize) {
        if self.binary_said {
            return;
        }
        self.binary_said = true;
        let o = &self.s.o;
        let counted = if o.stats { self.out.len() } else { 0 };
        if self.show_name {
            if o.heading && !self.headed && HEADING_PRINTED.swap(true, Ordering::Relaxed) {
                // ripgrep separates file groups with a blank line, and this file
                // owes one. It owes no heading: a heading is the record stream's
                // and this line is outside it, so the name keeps the separator a
                // record would use.
                self.out.push(b'\n');
            }
            self.headed = true;
            // The notice is `path: message` whatever `--null` or `--null-data`
            // asked for: those flags end a name that stands alone or beside a
            // count, and ripgrep's notice keeps the colon a record would take.
            self.style(PATH_STYLE);
            crate::walk::push_path(self.out, self.name);
            self.style(RESET);
            self.out.push(b':');
            // A record would put its line number after that separator; this line
            // has none, and ripgrep fills the place it would have taken.
            self.out.push(b' ');
        }
        self.out
            .extend_from_slice(b"binary file matches (found \"\\0\" byte around offset ");
        push_u64(self.out, off as u64);
        self.out.push(b')');
        self.out.push(o.rec_sep);
        if o.stats {
            stats_add(&STATS.bytes_printed, (self.out.len() - counted) as u64);
        }
        self.flush_block();
        self.stop = true;
    }

    /// Hand the buffer to `flush` once it has reached `flush_at`, and start over.
    ///
    /// Called where a record ends, so a record is never split across two blocks.
    /// Every path that writes records goes through it — including `--json`,
    /// whose writer returns before the record path's tail: without the call
    /// there, one run's JSON accumulated in a single buffer, measured at 468 MiB
    /// for an 84 MB file whose every line matched.
    #[inline]
    fn flush_block(&mut self) {
        if self.flush_at != 0 && self.out.len() >= self.flush_at {
            self.flush.block(self.out);
            self.out.clear();
        }
    }

    /// Hand everything buffered to `flush` now, whatever the threshold says.
    ///
    /// Called before a record that is written through: what came before it —
    /// this record's own name, line number and column — has to reach the writer
    /// first, and the threshold is not what decides that.
    fn flush_now(&mut self) {
        if !self.out.is_empty() {
            self.flush.block(self.out);
            self.out.clear();
        }
    }

    /// How many matches this record holds.
    ///
    /// A literal answers this in one pass over the record. Walking it match by
    /// match instead entered the matcher once per occurrence, which on a record
    /// holding five of them cost four times the scan itself.
    fn matches_in(&mut self, content: &[u8]) -> u64 {
        match &self.s.p.engines {
            Engines::Fixed(ls) => ls.count(content),
            Engines::Re { .. } => match (self.s.p.count_suffix.as_ref(), self.s.prefilter()) {
                // The literal the prefilter walks is the one the pattern ends
                // with, so its occurrences are the only places a match can end
                // and no engine call is needed to find them.
                (Some(counter), Some(lit)) => counter.count(content, lit),
                _ => self.walk_matches(content),
            },
            Engines::Pcre2(_) => self.walk_matches(content),
        }
    }

    /// One record's matches, asked of the engine one at a time.
    fn walk_matches(&mut self, content: &[u8]) -> u64 {
        let mut n = 0u64;
        let mut w = MatchWalk {
            tail: self.unterminated(content),
            ..MatchWalk::default()
        };
        while self
            .s
            .next_match_cached(content, &mut w, &mut self.re_cache)
            .is_some()
        {
            n += 1;
        }
        n
    }

    /// Add one selected line to the `--stats` counters: one matched line and one
    /// match per occurrence in it.
    ///
    /// `-c -o` counts the units `-o` prints, so a record whose matches were all
    /// filtered out is the one record printed in their place; every other mode
    /// counts the matches themselves, which for that record is none.
    fn count_line(&mut self, content: &[u8]) {
        let o = &self.s.o;
        // How far the search reached, for the `bytes_searched` counters: `-m` is
        // where a per-record search stops, and ripgrep counts the bytes up to
        // there — `-m2` over `a\nb\nc\n` is four bytes searched rather than six.
        // A record past the cap is not counted, and neither is `-q`, which stops
        // printing rather than searching: ripgrep reports the file its searcher
        // scanned there. This is the one place every strategy counts a record.
        if o.max_count.is_some_and(|m| self.count_shown <= m) {
            self.searched_to =
                content.as_ptr() as usize - self.buf.as_ptr() as usize + content.len() + 1;
        }
        let n = self.matches_in(content);
        let n = if o.count && o.only_matching && !o.json {
            n.max(1)
        } else {
            n
        };
        stats_add(&STATS.matches, n);
        stats_add(&STATS.matched_lines, 1);
        if o.json {
            self.json_matches += n;
            self.json_lines += 1;
        }
    }

    /// Write the file name: on a line of its own under `--heading`, otherwise
    /// followed by the field separator this record uses.
    fn write_name(&mut self, heading: bool, fs: u8) {
        let o = &self.s.o;
        self.style(PATH_STYLE);
        crate::walk::push_path(self.out, self.name);
        self.style(RESET);
        self.out.push(match heading {
            // `--null` terminates every path it prints and a heading is a path, so
            // the byte after a heading is the NUL and not the record separator.
            true if o.name_sep == 0 => 0,
            true => o.rec_sep,
            false if o.name_sep == 0 => 0,
            false => fs,
        });
    }

    /// Append one style's escape sequence, or nothing when colour is off, so
    /// that one expression covers both.
    ///
    /// The bytes are counted apart from the record's text: `--stats` reports what
    /// the printer wrote, and ripgrep's number for that is the text and not the
    /// escape sequences around it.
    fn style(&mut self, seq: &[u8]) {
        if self.s.o.color {
            self.styled += seq.len();
            self.out.extend_from_slice(seq);
        }
    }

    /// Append a record's text with every match wrapped in the match style — only
    /// a selected record is highlighted, and a context record carries no match —
    /// and report how many of its bytes were handed to the writer without being
    /// buffered here.
    ///
    /// `--vimgrep` prints one record per match, and only the match a record is
    /// about is wrapped: the rest of the record is the same text in every one of
    /// them, and ripgrep leaves it plain.
    ///
    /// `sep_written` is set when the record went out together with the separator
    /// that ends it, which the caller then does not add again.
    fn highlighted(&mut self, content: &[u8], fs: u8, sep_written: &mut bool) -> usize {
        if !self.s.o.color || fs != b':' || self.s.o.invert {
            // A record this large is written through rather than copied into the
            // buffer: its bytes are already in the buffer the scan is reading,
            // and a record is the one thing that can be larger than any output
            // threshold — a file of a single line is the shape that makes it so.
            //
            // Only a caller that allowed streaming can take them, though:
            // `flush_at == 0` means the caller collects the buffer and hands the
            // block over itself, and its flush is where a written-through record
            // would go to be dropped.
            //
            // The separator goes with it. Written after it, the two are two
            // writes, and the second worker to reach the output could put its
            // own block between a record and the newline that ends it. It is part
            // of what this record printed, so it is part of the count the caller
            // adds up as well.
            if content.len() >= BULK_RECORD && self.flush_at != 0 {
                self.flush_now();
                self.flush.record(content, self.s.o.rec_sep);
                *sep_written = true;
                return content.len() + 1;
            }
            if self.defer(content) {
                return content.len();
            }
            self.out.extend_from_slice(content);
            return 0;
        }
        let mut written = 0usize;
        let mut index = 0usize;
        let mut w = MatchWalk::default();
        while let Some((s, e)) = self.s.next_match_cached(content, &mut w, &mut self.re_cache) {
            // An empty match has no text to wrap, and a record that reports one
            // match leaves the others bare.
            let emphatic = e > s && self.emphasis.is_none_or(|k| k == index);
            index += 1;
            if emphatic {
                self.bytes(&content[written..s]);
                self.style(MATCH_STYLE);
                self.bytes(&content[s..e]);
                self.style(RESET);
                written = e;
            } else {
                self.bytes(&content[written..e.max(s)]);
                written = e.max(s);
            }
        }
        self.bytes(&content[written.min(content.len())..]);
        0
    }

    /// Append one record's text rewritten by `--replace`, and report how many of
    /// its bytes were handed to the writer without being buffered here.
    ///
    /// With `--color` each replacement takes the match style, wherever the record
    /// is printed: a context record that holds a match has its replacements
    /// wrapped the same way a selected one does, which is what ripgrep prints.
    /// Under `--vimgrep` only the replacement this record reports is wrapped.
    fn replaced(&mut self, content: &[u8], sep_written: &mut bool) -> usize {
        let o = &self.s.o;
        let (text, ranges) = self
            .s
            .replace_in_ranges(content, self.unterminated(content));
        if !o.color || ranges.is_empty() {
            // A rewritten record this large is written through as well. Its own
            // bytes have to be built either way — the text differs from what the
            // buffer holds — but copying them into the output buffer after that
            // would hold the record twice, which on a record that is the whole
            // file is what turns 400 MiB of heap into 800.
            if text.len() >= BULK_RECORD && self.flush_at != 0 {
                self.flush_now();
                self.flush.record(&text, o.rec_sep);
                *sep_written = true;
                return text.len() + 1;
            }
            self.out.extend_from_slice(&text);
            return 0;
        }
        let mut at = 0usize;
        for (index, &(start, end)) in ranges.iter().enumerate() {
            self.out.extend_from_slice(&text[at..start]);
            if self.emphasis.is_none_or(|k| k == index) {
                self.style(MATCH_STYLE);
                self.out.extend_from_slice(&text[start..end]);
                self.style(RESET);
            } else {
                self.out.extend_from_slice(&text[start..end]);
            }
            at = end;
        }
        self.out.extend_from_slice(&text[at..]);
        0
    }

    /// Hand `bytes` to the caller as a reference into the scanned buffer, when
    /// it takes references and this piece is worth one.
    ///
    /// Returns whether it did. A piece the caller cannot be given a reference to
    /// — one that does not lie in the buffer, which no formatting path produces
    /// but a caller is the wrong place to find that out — is copied instead.
    fn defer(&mut self, bytes: &[u8]) -> bool {
        if bytes.len() < DEFER_MIN {
            return false;
        }
        let Some(d) = self.defer.as_mut() else {
            return false;
        };
        let base = self.buf.as_ptr() as usize;
        let at = bytes.as_ptr() as usize;
        if at < base || at + bytes.len() > base + self.buf.len() {
            return false;
        }
        // The formatting bytes of one chunk: its name, line numbers and
        // separators, a few per record, and a chunk holds a few megabytes of
        // records.
        debug_assert!(self.out.len() < u32::MAX as usize);
        debug_assert!(bytes.len() < u32::MAX as usize);
        d.spans.push((
            self.out.len() as u32,
            (at - base) as u32,
            bytes.len() as u32,
        ));
        true
    }

    /// Append record bytes, by reference when the caller takes one.
    fn bytes(&mut self, bytes: &[u8]) {
        if !self.defer(bytes) {
            self.out.extend_from_slice(bytes);
        }
    }

    /// Print one file's path, which `-l`, `-L` and `-L`'s verdicts write instead of
    /// records. It takes the path style when colour is on, as the name in front of
    /// a record does.
    fn emit_name(&mut self) {
        push_name(self.out, self.name, &self.s.o);
    }

    fn emit_only_matching(&mut self, lineno: u64, fs: u8, line: &[u8]) {
        let mut w = MatchWalk {
            tail: self.unterminated(line),
            ..MatchWalk::default()
        };
        let mut found = false;
        while let Some((s, e)) = self.s.next_match_cached(line, &mut w, &mut self.re_cache) {
            found = true;
            // The column `--vimgrep` reports is this match's own start.
            self.emit_at(lineno, b':', &line[s..e], Some(s + 1));
        }
        // Nothing left to print, so ripgrep prints the record: a selected record
        // whose only match was one it does not report is written out whole, with
        // no column and with `--replace` leaving it alone. A context record is
        // not this case — it is written by the record path, which prints it in
        // full — so only a selected one falls back here.
        if !found && fs == b':' {
            self.emit_at(lineno, b':', line, None);
        }
    }

    /// How many units `-m` has counted: matching records, which is `match_count`
    /// in every mode but `-c -o`, where `match_count` counts matches and
    /// `cap_shown` counts the records the cap is about.
    fn cap_seen(&self) -> u64 {
        let o = &self.s.o;
        if o.count && o.only_matching && !o.json {
            self.cap_shown
        } else {
            self.match_count
        }
    }

    /// Bookkeeping shared by every strategy once a record's verdict is known.
    /// Returns true when the caller must stop feeding records.
    #[inline(always)]
    fn account(&mut self, lineno: u64, line: &[u8], found: bool) -> bool {
        let o = &self.s.o;
        let is_match = found != o.invert;
        // `-m` caps the reported matches: once the cap is reached no further
        // record is reported, but the after-context of the capped match is
        // still owed. The counted modes count the same capped set — `-c -m`
        // reports the cap, not the file's whole tally — so the cap is tested
        // before anything is counted.
        let capped_now = is_match && o.max_count.is_some_and(|m| self.cap_seen() >= m);
        // What the record past the cap is, once the cap is reached. The cap does
        // not stop the search: the after-context window of the record that reached
        // it is still searched, and a record inside that window that is itself
        // selected is reported as the match it is — `-m2 -A1` over eight matching
        // records reports three matches, and `--stats` counts three — while the
        // context its window still owes ends the run. GNU grep reports the same
        // records as context, so the dialect decides, as it does for `-o -v`.
        let capped_match = capped_now && self.after_remaining > 0 && crate::walk::prog() == "rg";
        let past_cap = capped_now && !capped_match;
        let is_match = is_match && !capped_now;
        if past_cap && self.after_remaining > 0 {
            // The record past the cap prints only as the owed context, and only in
            // the modes that print records at all: a count and a name are decided
            // without one.
            if !o.count && !o.files_with && !o.files_without {
                self.emit(lineno, b'-', line);
            }
            self.after_remaining -= 1;
            if self.after_remaining == 0 {
                self.stop = true;
            }
            return self.stop;
        }
        if past_cap {
            self.stop = true;
            return self.stop;
        }
        if is_match || capped_match {
            self.matched_any = true;
            // `-c -o` reports the number of matches rather than the number of
            // matching records: a record holding three occurrences counts three.
            // Every other mode counts records, which is one whatever the record
            // holds. A selected record whose matches were all ones ripgrep does
            // not report still stands for the one record `-o` prints in its
            // place, so it counts one.
            self.match_count += if o.count && o.only_matching && !o.json {
                self.matches_in(line).max(1)
            } else {
                1
            };
            self.count_shown = self.match_count;
            // The unit `-m` counts is the record, which `-c -o` reports as
            // matches instead.
            self.cap_shown += 1;
            if !o.files_without {
                self.selected = true;
            }
            // `-m` still owes the after-context of the match that reached the cap,
            // and that window belongs to the search rather than to the printer: it
            // is queued here, before the modes that print nothing return, because
            // the counted modes see it too — `-c -m2 -A1` counts the window's
            // matching record. Only the record that reaches the cap queues it: a
            // record inside the window is on its way out of it.
            if !capped_match && o.after > 0 && o.max_count.is_some_and(|m| self.cap_seen() >= m) {
                self.after_remaining = o.after;
            }
            // Counted where the verdict is decided, not where the record is
            // printed: `-c`, `-l` and `-q` decide without printing.
            if o.stats || o.json {
                if o.invert {
                    // A `-v` record carries no pattern occurrence of its own, so
                    // it counts as a match only in the modes that report records
                    // rather than matches, which is what ripgrep's summary does.
                    let as_match = o.count || o.files_with || o.files_without || o.quiet;
                    if as_match {
                        stats_add(&STATS.matches, 1);
                    }
                    stats_add(&STATS.matched_lines, 1);
                    // The per-file summary `--json` writes last is the same
                    // count, so it is taken the same way.
                    if o.json {
                        if as_match {
                            self.json_matches += 1;
                        }
                        self.json_lines += 1;
                    }
                } else {
                    self.count_line(line);
                }
            }
        }
        if capped_match {
            // The window the cap queued is what is owed, and a record inside it does
            // not restart it: ripgrep reads exactly that many records after the one
            // that reached the cap, reports the selected ones among them, and stops.
            //
            // The search reached the end of this record, which is what `--stats`
            // reports as bytes searched: `count_line` measures that against the cap,
            // and this record's own count is past it.
            if o.stats || o.json {
                self.searched_to =
                    line.as_ptr() as usize - self.buf.as_ptr() as usize + line.len() + 1;
            }
            self.after_remaining -= 1;
            self.stop = self.after_remaining == 0;
        }
        if o.quiet {
            // `--stats` reports the whole file's counts, so nothing stops the
            // walk early when they were asked for.
            if is_match && !o.stats {
                self.stop = true;
            }
            return self.stop;
        }
        // `-m` caps the matches the modes report, the counted ones included:
        // a count past the cap is not merely unprinted, it is not reported,
        // which is ripgrep's and GNU grep's number for `-c -m`. The records the
        // cap's after-context window is made of are the exception: they are
        // searched for, reported as what they are, and the counted modes count the
        // selected ones among them until the window drains.
        if let Some(m) = o.max_count {
            if self.cap_seen() > m && !capped_match {
                return true;
            }
        }
        if o.count {
            // A count prints nothing, but the window the cap queued still has to be
            // read, and it ends the run when it drains.
            return self.stop;
        }
        if o.files_with {
            if is_match && !self.reported {
                self.reported = true;
                // `--json` reports the record stream, not a list of names.
                if !o.json {
                    self.emit_name();
                }
                // The file's verdict is settled: no later line can change it.
                // Only the counts still depend on the rest of the file.
                self.stop = !o.stats && !o.json;
            }
            return self.stop;
        }
        if o.files_without {
            return false;
        }
        if is_match || capped_match {
            if o.before > 0 {
                while let Some((ln, a, b)) = self.before_ring.pop_front() {
                    let c = &self.buf[a..b];
                    self.emit(ln, b'-', c);
                }
            }
            if o.only_matching && !o.json {
                if o.invert {
                    // An inverted record holds no match of its own: `-o -v`
                    // prints the whole record in ripgrep and nothing at all
                    // in GNU grep, so the dialect decides.
                    if crate::walk::prog() == "rg" {
                        self.emit(lineno, b':', line);
                    }
                } else {
                    self.emit_only_matching(lineno, b':', line);
                }
            } else {
                self.emit(lineno, b':', line);
            }
            if capped_match {
                // Its window was accounted above, so the walk ends where it does.
                return self.stop;
            }
            self.after_remaining = o.after;
            if let Some(m) = o.max_count {
                if self.cap_seen() >= m {
                    // The cap is reached: the after-context this match queued
                    // is still owed, so the walk stops only once it has
                    // drained. With none owed it ends here.
                    self.stop = o.after == 0;
                    return self.stop;
                }
            }
            return self.stop;
        }
        if self.after_remaining > 0 {
            self.emit(lineno, b'-', line);
            self.after_remaining -= 1;
        } else if o.before > 0 {
            // Index pair into the buffer, so the ring costs no allocation.
            self.before_ring.push((lineno, self.cur_ls, self.cur_le));
        }
        false
    }

    // ── strategy 1: candidate jump ──────────────────────────────────────────

    fn scan_jump_factor(&mut self, cf: &ClassFactor) {
        let buf = self.buf;
        let o = &self.s.o;
        let sep = o.rec_sep;
        let flen = cf.len();

        // Fast path 1: pure `-c` with an exact-line factor needs no backward
        // separator search and no per-record accounting cascade.
        if cf.exact_line
            && o.count
            && !o.only_matching
            && !o.files_with
            && !o.files_without
            && !o.quiet
            && !o.stats
            && !o.json
            && o.max_count.is_none()
        {
            let mut count = 0u64;
            let mut from = 0usize;
            while let Some(s) = cf.find_from(buf, from) {
                count += 1;
                let le = memchr(sep, &buf[s + flen..]).map_or(buf.len(), |i| s + flen + i);
                from = le + 1;
                if from >= buf.len() {
                    break;
                }
            }
            self.match_count = count;
            self.count_shown = count;
            if count > 0 {
                self.matched_any = true;
                self.selected = true;
            }
            return;
        }

        // Fast path 2: plain `-o` with an exact fixed-span factor emits every
        // match directly from the buffer without deriving line boundaries.
        if cf.exact_span
            && o.only_matching
            && !o.count
            && !o.files_with
            && !o.files_without
            && !o.quiet
            && !o.stats
            && !o.json
            && !o.line_number
            && !o.column
            && !o.vimgrep
            && !o.color
            && !self.show_name
            && o.replace.is_none()
            && o.max_count.is_none()
            && self.binary_at.is_none()
        {
            let mut from = 0usize;
            let mut count = 0u64;
            while let Some(s) = cf.find_from(buf, from) {
                let e = s + flen;
                count += 1;
                self.out.extend_from_slice(&buf[s..e]);
                self.out.push(sep);
                self.flush_block();
                from = e;
            }
            if count > 0 {
                self.matched_any = true;
                self.selected = true;
                self.match_count = count;
                self.count_shown = count;
            }
            return;
        }

        let need_ln = o.line_number || o.json;
        let mut from = 0usize;
        let mut counted_to = 0usize;
        let mut nl = 0u64;
        let mut prev_le: Option<usize> = None;
        while let Some(s) = cf.find_from(buf, from) {
            let ls = if s == 0 {
                0
            } else {
                memrchr(sep, &buf[..s]).map_or(0, |i| i + 1)
            };
            let le = memchr(sep, &buf[s + flen..]).map_or(buf.len(), |i| s + flen + i);
            if need_ln {
                if ls > 0 && prev_le == Some(ls - 1) {
                    nl += 1;
                } else {
                    nl += count_seps(sep, &buf[counted_to..ls]);
                }
                counted_to = ls;
            }
            prev_le = Some(le);
            let lineno = self.line_base + nl + 1;
            let line = &buf[ls..le];
            let found = cf.exact_line || self.s.verify_after_factor(line, &mut self.re_cache);
            self.cur_ls = ls;
            self.cur_le = le;
            if self.account(lineno, line, found) {
                return;
            }
            from = le + 1;
            if from >= buf.len() {
                break;
            }
        }
    }

    fn scan_jump(&mut self) {
        if self.try_scan_fixed_plain() {
            return;
        }
        let buf = self.buf;
        let o = &self.s.o;
        let sep = o.rec_sep;
        // `--json` prints the line number whatever the text modes would print,
        // so it needs the count as much as `-n` does.
        let need_ln = o.line_number || o.json;
        let pre: Option<&LitSet> = self.s.prefilter();
        let literal_engine = matches!(self.s.p.engines, Engines::Fixed(_));

        // Pure `-c` fast path for literal engines: skip backward `memrchr` and
        // `account()` branch overhead completely.
        if literal_engine
            && !self.s.p.matches_sep
            && o.count
            && !o.only_matching
            && !o.files_with
            && !o.files_without
            && !o.quiet
            && !o.stats
            && !o.json
            && o.max_count.is_none()
        {
            if let Some(ls) = pre {
                let mut count = 0u64;
                let mut from = 0usize;
                while let Some((_, se)) = ls.find_from(buf, from) {
                    count += 1;
                    let le = memchr(sep, &buf[se..]).map_or(buf.len(), |i| se + i);
                    from = le + 1;
                    if from >= buf.len() {
                        break;
                    }
                }
                self.match_count = count;
                self.count_shown = count;
                if count > 0 {
                    self.matched_any = true;
                    self.selected = true;
                }
                return;
            }
        }
        // The backward automaton a pattern ending in a literal ships with, when
        // the prefilter's literal is that literal. See `RevSuffix`.
        let rev: Option<&Arc<RevSuffix>> = self.s.p.rev.as_ref();
        let mut from = 0usize;
        let mut counted_to = 0usize;
        let mut nl = 0u64;
        // End of the record the last match was in, which is what says whether
        // this one's number follows from it directly.
        let mut prev_le: Option<usize> = None;
        loop {
            let (s, se) = match pre {
                Some(ls) => match ls.find_from(buf, from) {
                    Some((s, e)) => (s, e),
                    None => break,
                },
                None => {
                    if from >= buf.len() {
                        break;
                    }
                    (from, from)
                }
            };
            let ls = if s == 0 {
                0
            } else {
                memrchr(sep, &buf[..s]).map_or(0, |i| i + 1)
            };
            let le = if !self.s.p.matches_sep {
                memchr(sep, &buf[se..]).map_or(buf.len(), |i| se + i)
            } else {
                memchr(sep, &buf[s..]).map_or(buf.len(), |i| s + i)
            };
            if need_ln {
                // A record that begins where the previous match's separator ends
                // is exactly one number on, which is every record of a file whose
                // every record matches: counting the separators in the gap
                // answers the same for a scan of the gap.
                if ls > 0 && prev_le == Some(ls - 1) {
                    nl += 1;
                } else {
                    nl += count_seps(sep, &buf[counted_to..ls]);
                }
                counted_to = ls;
            }
            prev_le = Some(le);
            let lineno = self.line_base + nl + 1;
            let line = &buf[ls..le];
            // The literal the prefilter found is the one the pattern ends with,
            // so the prefix's backward automaton settles the record: it answers
            // "the record matches" after a byte or two where the record walk
            // costs the record. A record it cannot settle falls through to the
            // walk, which is what still answers a record carrying the literal
            // more than once.
            let found = literal_engine
                || match rev {
                    Some(r) if se - s == r.lit_len => {
                        r.accepts(buf, ls, s)
                            || self.s.verify_with_cache(line, true, &mut self.re_cache)
                    }
                    _ => self.s.verify_with_cache(line, true, &mut self.re_cache),
                };
            self.cur_ls = ls;
            self.cur_le = le;
            if self.account(lineno, line, found) {
                return;
            }
            if from >= buf.len() {
                break;
            }
            from = le + 1;
            if from > buf.len() {
                break;
            }
        }
    }

    /// Emit before-context, the matched record `buf[ls..le]`, and any
    /// overlapping after-context window starting after `le`.
    ///
    /// When `match_ln` is `None` (no `-n`, `--json`, or `--vimgrep`), line
    /// numbers are synthesized strictly from byte-offset adjacency against
    /// `prev_emitted_end`, avoiding `count_seps` over non-matching gaps.
    fn emit_context_burst<F>(
        &mut self,
        ls: usize,
        le: usize,
        match_ln: Option<u64>,
        prev_emitted_end: Option<usize>,
        mut line_matches: F,
    ) -> (usize, u64)
    where
        F: FnMut(&[u8], &mut Option<ReCacheGuard>) -> bool,
    {
        let buf = self.buf;
        let o = &self.s.o;
        let sep = o.rec_sep;

        let stop_at = prev_emitted_end.unwrap_or(0);
        let mut stack_starts = [0usize; 16];
        let mut heap_starts: Vec<usize> = Vec::new();
        let mut n_before = 0usize;
        if o.before > 0 && ls > stop_at {
            let mut cur = ls;
            if o.before <= stack_starts.len() {
                while n_before < o.before && cur > stop_at {
                    cur = match memrchr(sep, &buf[..cur - 1]) {
                        Some(j) => j + 1,
                        None => 0,
                    };
                    if cur < stop_at {
                        break;
                    }
                    stack_starts[n_before] = cur;
                    n_before += 1;
                }
                stack_starts[..n_before].reverse();
            } else {
                heap_starts.reserve(o.before);
                while heap_starts.len() < o.before && cur > stop_at {
                    cur = match memrchr(sep, &buf[..cur - 1]) {
                        Some(j) => j + 1,
                        None => 0,
                    };
                    if cur < stop_at {
                        break;
                    }
                    heap_starts.push(cur);
                }
                heap_starts.reverse();
                n_before = heap_starts.len();
            }
        }

        let first_start = if n_before == 0 {
            ls
        } else if !heap_starts.is_empty() {
            heap_starts[0]
        } else {
            stack_starts[0]
        };

        let mut ln = match match_ln {
            Some(mln) => mln - n_before as u64,
            None => match prev_emitted_end {
                None => 1,
                Some(pe) => {
                    let last = self.last_printed.unwrap_or(0);
                    if first_start > pe {
                        last + 2
                    } else {
                        last + 1
                    }
                }
            },
        };

        for i in 0..n_before {
            let a = if !heap_starts.is_empty() {
                heap_starts[i]
            } else {
                stack_starts[i]
            };
            let b = if i + 1 < n_before {
                let nxt = if !heap_starts.is_empty() {
                    heap_starts[i + 1]
                } else {
                    stack_starts[i + 1]
                };
                nxt - 1
            } else {
                ls - 1
            };
            self.emit(ln, b'-', &buf[a..b]);
            ln += 1;
        }

        let line = &buf[ls..le];
        self.matched_any = true;
        self.match_count += 1;
        self.count_shown = self.match_count;
        if !o.files_without {
            self.selected = true;
        }
        if o.stats || o.json {
            self.count_line(line);
        }
        self.emit(ln, b':', line);
        let mut last_ln = ln;
        let mut cur = if le < buf.len() { le + 1 } else { buf.len() };

        let mut remaining = o.after;
        ln += 1;
        while remaining > 0 && cur < buf.len() {
            let e = match memchr(sep, &buf[cur..]) {
                Some(j) => cur + j,
                None => buf.len(),
            };
            let content = &buf[cur..e];
            if line_matches(content, &mut self.re_cache) {
                self.matched_any = true;
                self.match_count += 1;
                self.count_shown = self.match_count;
                if !o.files_without {
                    self.selected = true;
                }
                if o.stats || o.json {
                    self.count_line(content);
                }
                self.emit(ln, b':', content);
                remaining = o.after;
            } else {
                self.emit(ln, b'-', content);
                remaining -= 1;
            }
            last_ln = ln;
            ln += 1;
            cur = if e < buf.len() { e + 1 } else { buf.len() };
        }
        (cur, last_ln)
    }

    /// SIMD prefilter jump search with `-A`/`-B`/`-C` context windows.
    fn scan_jump_context(&mut self, pre: &LitSet) {
        let buf = self.buf;
        let s_ref = self.s;
        let o = &s_ref.o;
        let sep = o.rec_sep;
        let need_ln = o.line_number || o.json || o.vimgrep;
        let literal_engine = matches!(s_ref.p.engines, Engines::Fixed(_));
        let rev: Option<&Arc<RevSuffix>> = s_ref.p.rev.as_ref();

        let mut from = 0usize;
        let mut counted_to = 0usize;
        let mut nl = 0u64;
        let mut prev_le: Option<usize> = None;
        let mut prev_emitted_end: Option<usize> = None;

        while let Some((s, se)) = pre.find_from(buf, from) {
            let ls = if s == 0 {
                0
            } else {
                memrchr(sep, &buf[..s]).map_or(0, |i| i + 1)
            };
            let le = if !self.s.p.matches_sep {
                memchr(sep, &buf[se..]).map_or(buf.len(), |i| se + i)
            } else {
                memchr(sep, &buf[s..]).map_or(buf.len(), |i| s + i)
            };
            if need_ln {
                if ls > 0 && prev_le == Some(ls - 1) {
                    nl += 1;
                } else {
                    nl += count_seps(sep, &buf[counted_to..ls]);
                }
                counted_to = ls;
                prev_le = Some(le);
            }
            let line = &buf[ls..le];
            let found = literal_engine
                || match rev {
                    Some(r) if se - s == r.lit_len => {
                        r.accepts(buf, ls, s)
                            || s_ref.verify_with_cache(line, true, &mut self.re_cache)
                    }
                    _ => s_ref.verify_with_cache(line, true, &mut self.re_cache),
                };
            if !found {
                from = le + 1;
                if from >= buf.len() {
                    break;
                }
                continue;
            }
            let match_ln = need_ln.then_some(self.line_base + nl + 1);
            let (next_from, last_ln) =
                self.emit_context_burst(ls, le, match_ln, prev_emitted_end, |content, cache| {
                    if literal_engine {
                        pre.find_from(content, 0).is_some()
                    } else {
                        pre.find_from(content, 0).is_some()
                            && s_ref.verify_with_cache(content, true, cache)
                    }
                });
            prev_emitted_end = Some(next_from);
            if need_ln {
                counted_to = next_from;
                nl = last_ln - self.line_base;
                prev_le = None;
            }
            from = next_from;
            if from >= buf.len() {
                break;
            }
        }
    }

    /// SIMD `ClassFactor` jump search with `-A`/`-B`/`-C` context windows.
    fn scan_jump_factor_context(&mut self, cf: &ClassFactor) {
        let buf = self.buf;
        let s_ref = self.s;
        let o = &s_ref.o;
        let sep = o.rec_sep;
        let flen = cf.len();
        let need_ln = o.line_number || o.json || o.vimgrep;

        let mut from = 0usize;
        let mut counted_to = 0usize;
        let mut nl = 0u64;
        let mut prev_le: Option<usize> = None;
        let mut prev_emitted_end: Option<usize> = None;

        while let Some(s) = cf.find_from(buf, from) {
            let ls = if s == 0 {
                0
            } else {
                memrchr(sep, &buf[..s]).map_or(0, |i| i + 1)
            };
            let le = memchr(sep, &buf[s + flen..]).map_or(buf.len(), |i| s + flen + i);
            if need_ln {
                if ls > 0 && prev_le == Some(ls - 1) {
                    nl += 1;
                } else {
                    nl += count_seps(sep, &buf[counted_to..ls]);
                }
                counted_to = ls;
                prev_le = Some(le);
            }
            let line = &buf[ls..le];
            let found = cf.exact_line || s_ref.verify_after_factor(line, &mut self.re_cache);
            if !found {
                from = le + 1;
                if from >= buf.len() {
                    break;
                }
                continue;
            }
            let match_ln = need_ln.then_some(self.line_base + nl + 1);
            let (next_from, last_ln) =
                self.emit_context_burst(ls, le, match_ln, prev_emitted_end, |content, cache| {
                    if cf.exact_line {
                        cf.find_from(content, 0).is_some()
                    } else {
                        cf.find_from(content, 0).is_some()
                            && s_ref.verify_after_factor(content, cache)
                    }
                });
            prev_emitted_end = Some(next_from);
            if need_ln {
                counted_to = next_from;
                nl = last_ln - self.line_base;
                prev_le = None;
            }
            from = next_from;
            if from >= buf.len() {
                break;
            }
        }
    }

    // ── strategy 2: dense byte-driven pass ──────────────────────────────────

    /// Cheap density test over a prefix of the buffer: only a heuristic — a
    /// wrong answer costs speed, never correctness.
    fn dense_probe(&self, d: &Dense) -> bool {
        const PROBE: usize = 1024;
        const LINES: u64 = 8;
        let buf = self.buf;
        let sep = self.s.o.rec_sep;
        let limit = buf.len().min(PROBE);
        let trans = &d.trans;
        let match_min = d.match_min;
        let mut state = d.start0;
        let mut i = 0usize;
        let mut hits = 0u64;
        while i < limit {
            let b = buf[i];
            state = unsafe { *trans.get_unchecked((state as usize) << 8 | b as usize) };
            i += 1;
            if state >= match_min {
                hits += 1;
                if hits >= LINES {
                    return true;
                }
                let le = if buf[i - 1] == sep {
                    i - 1
                } else {
                    match memchr(sep, &buf[i..limit]) {
                        Some(j) => i + j,
                        None => limit,
                    }
                };
                i = le + 1;
                if i >= limit {
                    break;
                }
                state = d.start_ln;
                continue;
            }
            if b == sep {
                state = d.start_ln;
            }
        }
        false
    }

    /// Counting pass with no line-boundary search at all.
    ///
    /// Every state has a transition row, so the walk never has to stop at a
    /// match: a match only sets a flag that carries the walk to the end of its
    /// record. That makes this one byte-driven pass over the whole buffer,
    /// which is what a `-c` over a dense pattern wants.
    ///
    /// The step is several bytes wide where the automaton is small enough for
    /// a class step table (`engine::build_steps`); otherwise one byte. The
    /// skip, when one is paying, crosses runs that cannot move the state before
    /// each step.
    ///
    /// The skip's verdict is the buffer's, sampled as `SKIP_JUDGE_CALLS` calls
    /// go by and retried after `SKIP_REJUDGE_BYTES`, so a file that changes
    /// character halfway does not stay on the wrong mode. It cannot be judged
    /// per stretch: a stretch ends at every match, and on a file whose lines all
    /// match that is every line, so the sample would never be reached.
    fn dense_count(&mut self, d: &Dense) {
        let buf = self.buf;
        let o = &self.s.o;
        let sep = o.rec_sep;
        let max = o.max_count;
        let trans = &d.trans;
        let match_min = d.match_min;
        let end = buf.len();
        let virtual_sep = end > 0 && buf[end - 1] != sep;
        let mut ws = DenseWalkState {
            i: 0,
            state: d.start0,
            calls: 0,
            span: 0,
            skip_on: true,
            rejudge: SKIP_REJUDGE_BYTES,
            stepped: 0,
            skipped: 0,
            offs: 0,
            abandon: false,
            final_done: false,
        };
        let mut matched = false;
        let mut count = 0u64;
        while ws.i < end {
            if matched {
                count += 1;
                if let Some(m) = max {
                    if count >= m {
                        matched = false;
                        ws.final_done = true;
                        break;
                    }
                }
                matched = false;
                let from = ws.i - 1;
                match memchr(sep, &buf[from..]) {
                    Some(j) => {
                        ws.i = from + j + 1;
                        ws.state = d.start_ln;
                    }
                    None => {
                        ws.i = end;
                        ws.final_done = true;
                    }
                }
                continue;
            }
            if ws.abandon {
                self.match_count = count;
                self.count_shown = count;
                if count > 0 {
                    self.matched_any = true;
                    self.selected = true;
                }
                self.no_table = true;
                let nl = count_seps(sep, &buf[..ws.i]);
                self.scan_records_from(ws.i, self.line_base + nl + 1);
                return;
            }
            if dense_walk_dispatch(d, buf, sep, &mut ws) {
                matched = true;
            }
            if ws.i >= end {
                break;
            }
        }
        if virtual_sep && !ws.final_done && !matched && ws.i == end {
            let after = unsafe { *trans.get_unchecked((ws.state as usize) << 8 | sep as usize) };
            if after >= match_min {
                count += 1;
            }
        }
        if matched {
            count += 1;
        }
        self.match_count = count;
        self.count_shown = count;
        if count > 0 {
            self.matched_any = true;
            self.selected = true;
        }
    }

    /// One byte-driven pass over the whole buffer. The DFA is reset at every
    /// separator, so a match can only use bytes of one line and an accept state
    /// means exactly "this line matches".
    fn dense_scan(&mut self, d: &Dense) {
        let buf = self.buf;
        let o = &self.s.o;
        let sep = o.rec_sep;
        let need_ln = o.line_number || o.before > 0 || o.after > 0 || o.json;
        let only = o.only_matching && !o.json;
        let trans = &d.trans;
        let match_min = d.match_min;
        let end = buf.len();
        let virtual_sep = end > 0 && buf[end - 1] != sep;
        let mut ws = DenseWalkState {
            i: 0,
            state: d.start0,
            calls: 0,
            span: 0,
            skip_on: true,
            rejudge: SKIP_REJUDGE_BYTES,
            stepped: 0,
            skipped: 0,
            offs: 0,
            abandon: false,
            final_done: false,
        };
        let mut counted_to = 0usize;
        let mut line_no = 0u64;
        let mut prev_le: Option<usize> = None;
        while ws.i < end {
            if ws.abandon {
                self.no_table = true;
                let nl = count_seps(sep, &buf[..ws.i]);
                self.scan_records_from(ws.i, self.line_base + nl + 1);
                return;
            }
            let hit = dense_walk_dispatch(d, buf, sep, &mut ws);
            if !hit {
                if ws.abandon {
                    continue;
                }
                break;
            }
            let r = ws.i - 1;
            let le = match memchr(sep, &buf[r..]) {
                Some(j) => r + j,
                None => end,
            };
            let ls = if r == 0 {
                0
            } else {
                match memrchr(sep, &buf[..r]) {
                    Some(j) => j + 1,
                    None => 0,
                }
            };
            if need_ln {
                if ls > 0 && prev_le == Some(ls - 1) {
                    line_no += 1;
                } else {
                    line_no += count_seps(sep, &buf[counted_to..ls]);
                }
                counted_to = ls;
            }
            prev_le = Some(le);
            let lineno = if need_ln {
                self.line_base + line_no + 1
            } else {
                0
            };
            let line = &buf[ls..le];
            self.matched_any = true;
            self.match_count += 1;
            self.count_shown = self.match_count;
            if !o.files_without {
                self.selected = true;
            }
            if o.stats || o.json {
                self.count_line(line);
            }
            if o.quiet {
                self.stop = true;
                return;
            }
            if o.files_with {
                if !self.reported {
                    self.reported = true;
                    self.emit_name();
                }
                self.stop = true;
                return;
            }
            if o.before > 0 || o.after > 0 {
                self.emit_before(ls, lineno);
            }
            if !o.count && !o.files_without {
                if only {
                    self.cur_ls = ls;
                    self.cur_le = le;
                    self.emit_only_matching(lineno, b':', line);
                } else {
                    self.emit(lineno, b':', line);
                }
            }
            if o.before > 0 || o.after > 0 {
                ws.i = self.emit_after(d, le, lineno);
                if ws.i >= end {
                    break;
                }
                ws.state = d.start_ln;
                continue;
            }
            if let Some(m) = o.max_count {
                if self.match_count >= m {
                    self.stop = true;
                    return;
                }
            }
            ws.i = le + 1;
            if ws.i >= end {
                break;
            }
            ws.state = d.start_ln;
        }
        if virtual_sep && ws.i == end {
            let after = unsafe { *trans.get_unchecked((ws.state as usize) << 8 | sep as usize) };
            if after >= match_min {
                let ls = match memrchr(sep, buf) {
                    Some(j) => j + 1,
                    None => 0,
                };
                if need_ln {
                    line_no += count_seps(sep, &buf[counted_to..ls]);
                }
                let lineno = if need_ln {
                    self.line_base + line_no + 1
                } else {
                    0
                };
                let line = &buf[ls..end];
                if need_ln && self.last_printed.is_some_and(|last| lineno <= last) {
                    return;
                }
                self.matched_any = true;
                self.match_count += 1;
                self.count_shown = self.match_count;
                if !o.files_without {
                    self.selected = true;
                }
                if o.stats || o.json {
                    self.count_line(line);
                }
                if o.quiet {
                    self.stop = true;
                    return;
                }
                if o.files_with {
                    if !self.reported {
                        self.reported = true;
                        self.emit_name();
                    }
                    self.stop = true;
                    return;
                }
                if o.before > 0 {
                    self.emit_before(ls, lineno);
                }
                if !o.count && !o.files_without {
                    if only {
                        self.cur_ls = ls;
                        self.cur_le = end;
                        self.emit_only_matching(lineno, b':', line);
                    } else {
                        self.emit(lineno, b':', line);
                    }
                }
                if let Some(m) = o.max_count {
                    if self.match_count >= m {
                        self.stop = true;
                    }
                }
            }
        }
    }

    // ── strategy 3: sequential records ──────────────────────────────────────

    /// Every match over the whole buffer, in order, for the record walk of an
    /// absolute-anchor pattern. `next_match` holds the empty-match rules.
    fn match_spans(&self, buf: &[u8]) -> Vec<(usize, usize)> {
        let mut out = Vec::new();
        let mut w = MatchWalk::default();
        while let Some((s, e)) = self.s.next_match(buf, &mut w) {
            out.push((s, e));
        }
        out
    }

    fn scan_records(&mut self) {
        let base = self.line_base + 1;
        self.scan_records_from(0, base);
    }

    /// The record walk starting at `start` — a record boundary — with `lineno`
    /// the number of the record that begins there.
    ///
    /// `dense_count` and `dense_scan` hand the rest of their buffer here once
    /// the skip judge's own samples say the table's jumps pay nothing on this
    /// corpus; the records before `start` have already been accounted.
    fn scan_records_from(&mut self, start: usize, mut lineno: u64) {
        let buf = self.buf;
        let sep = self.s.o.rec_sep;
        let pre: Option<&LitSet> = self.s.prefilter();
        // A candidate found by a literal engine *is* the literal, so a record
        // holding one matches and there is nothing left to check — while
        // `verify` answers it by scanning the record again for a byte the
        // search just found. A regex prefilter is only a necessary condition,
        // so its records still go to `verify`.
        let literal_engine = matches!(self.s.p.engines, Engines::Fixed(_));
        // An absolute-anchor pattern matches over the whole buffer, not per
        // record, so a record holds a match when one of the buffer's matches
        // intersects it. The spans are walked in order, once per record, rather
        // than re-searched per record: `\Aa` matches at most once.
        let abs = !self.s.p.verify_per_line;
        let mut spans = if abs {
            self.match_spans(buf).into_iter()
        } else {
            Vec::new().into_iter()
        };
        let mut span_next = spans.next();
        let mut ls = start;
        let mut pending = pre.and_then(|p| p.find_from(buf, start));
        loop {
            let (le, last) = match memchr(sep, &buf[ls..]) {
                Some(i) => (ls + i, false),
                None => (buf.len(), true),
            };
            // Drop hits that fell behind the current record.
            loop {
                match pending {
                    Some((s, _)) if s < ls => {
                        pending = pre.and_then(|p| p.find_from(buf, ls));
                    }
                    _ => break,
                }
            }
            let is_cand = match pre {
                None => true,
                Some(_) => matches!(pending, Some((s, _)) if s < le),
            };
            let found = if abs {
                // Skip the matches that ended before this record begins.
                while matches!(span_next, Some((_, e)) if e <= ls) {
                    span_next = spans.next();
                }
                matches!(span_next, Some((s, _)) if s < le)
            } else {
                is_cand
                    && (literal_engine
                        || self
                            .s
                            .verify_with_cache(&buf[ls..le], !self.no_table, &mut self.re_cache))
            };
            self.cur_ls = ls;
            self.cur_le = le;
            let line = &buf[ls..le];
            if self.account(lineno, line, found) {
                return;
            }
            if last {
                break;
            }
            // No further candidate can exist and nothing is buffered: stop.
            // Only a prefilter can prove that; without one every record is a
            // candidate, so the walk has to reach the end of the buffer.
            if pre.is_some() && !self.s.o.invert && pending.is_none() && self.after_remaining == 0 {
                break;
            }
            ls = le + 1;
            lineno += 1;
            if ls >= buf.len() {
                break;
            }
        }
    }

    // ── absolute-anchor fallback ────────────────────────────────────────────

    /// `-U`: match the pattern against the whole buffer, then print each match's
    /// own records, numbered by their own line numbers. A match spanning three
    /// records is three records, which is what ripgrep prints, and a count is
    /// the number of records a match begins in — the matches themselves only
    /// under `-o` — rather than the number of records the matches cover.
    fn scan_multiline(&mut self) {
        let buf = self.buf;
        let o = &self.s.o;
        // `-v` selects what no match covers, which is the complement of the
        // records a match touches rather than a verdict per record.
        if o.invert {
            self.multiline_invert();
            return;
        }
        let sep = o.rec_sep;
        let only = o.only_matching;
        let mut counted_to = 0usize;
        let mut nl = 0u64;
        let mut pos = 0usize;
        // The record the match begins in, and the record end for the match's own
        // end. Both are kept between matches because both only move forward:
        // `ls` is the byte after the last separator before the match, and `le`
        // is the first separator at or after it. Searching for them from scratch
        // per match is quadratic on a record with many matches in it — a 256 KiB
        // record of `a` with 262,144 matches took 3.58 s against ripgrep's 0.03
        // — and the searches below are each byte of the buffer at most once:
        // `scanned` is the position `ls` was last settled at, and `next_sep` is
        // the separator `le` was last found at.
        let mut ls = 0usize;
        let mut scanned = 0usize;
        let mut next_sep: Option<usize> = None;
        // Where the after-context window stops, and the record it was found for.
        let mut after_limit: Option<usize> = None;
        let mut after_at: Option<usize> = None;
        // A run of `--json` matches whose records are contiguous, as
        // `(first line, start, end, spans)`.
        let mut group: Option<JsonGroup> = None;
        // End of the match found last, which is what decides whether an empty match
        // is a second match or the continuation of one already found: see
        // `MatchWalk::last` and `next_match`.
        let mut last_end: Option<usize> = None;
        while let Some((s, e)) = self.s.find_match_in(buf, pos) {
            if s >= buf.len() {
                // A match at the end of a buffer that does not end with a
                // separator is not one ripgrep reports, but the record that ends
                // there is a record a match covers: `-U -n '$'` over `ab\ncd`
                // prints both records and `-U --stats` counts two matched lines
                // and one match. A buffer that does end with a separator has no
                // such record — the record the end falls in is the empty one
                // after it, and ripgrep reports neither.
                if s == buf.len() && buf.last().is_some_and(|&b| b != sep) {
                    self.multiline_tail_record(&mut group);
                }
                break;
            }
            // The rule `next_match` applies to every other walk: an empty match
            // where the last match ended is not a second match, it is the same
            // position reached again. Without it a nullable pattern counts every
            // match twice — `-U -c -o 'b*'` over `ba\tabx` answered 6 where
            // ripgrep answers 4 — because a match that consumed a `b` and the empty
            // match right behind it are one occurrence.
            if s == e && last_end == Some(e) {
                pos = e + 1;
                continue;
            }
            last_end = Some(e);
            // `buf[ls..scanned]` holds no separator, so only the bytes between
            // the last match and this one can move the record start.
            if let Some(i) = memrchr(sep, &buf[scanned..s]) {
                ls = scanned + i + 1;
            }
            scanned = s;
            // The record the match ends in, up to but not including the
            // separator that ends it: the match may stop mid-record. A match
            // that ends before the last one's record end is in that same record,
            // so the byte is found once for all of them. `None` until the first
            // match has asked, because zero is a record end a match at offset
            // zero would otherwise be given.
            let le = match next_sep {
                Some(n) if e <= n => n,
                _ => {
                    let n = memchr(sep, &buf[e..]).map_or(buf.len(), |i| e + i);
                    next_sep = Some(n);
                    n
                }
            };
            // The record the match begins in. The count is kept in every mode,
            // not only for the modes that print it: the line number is also what
            // says whether a record has already been printed, so a run that
            // skipped it dropped every record after the first — `-U -o a` over
            // `aa\naa\n` printed one `a` of four, and `-U --stats` answered 204
            // bytes printed where ripgrep answers 207. It is incremental, so the
            // buffer is walked once however many matches it holds.
            nl += count_seps(sep, &buf[counted_to..ls]);
            counted_to = ls;
            let first = self.line_base + nl + 1;
            // Whether the match itself covers a record separator, which is the
            // only thing that can put a second record between `ls` and `le`:
            // `ls` is just past the last separator before the match and `le` is
            // the first one at or after it, so a match that covers none ends in
            // the record it began in and its last record *is* its first. Counting
            // the separators in `[ls..le]` instead would scan the whole record
            // per match — 262,144 matches in one 256 KiB record took 3.58 s
            // against ripgrep's 0.03, and 13.6 µs per match is that scan.
            let spans = e > s && memchr(sep, &buf[s..e]).is_some();
            let last = if spans {
                first + count_seps(sep, &buf[ls..le]) as u64
            } else {
                first
            };
            // The record the match's *last byte* falls in, which is what a
            // matched-line count counts. It differs from `last` exactly when the
            // match ends on a separator: that byte is the terminator of the
            // record it ends, where `last` — the record the match's end is in,
            // which is where the output continues from — is the one after it.
            let bytes_last = if spans {
                first + count_seps(sep, &buf[ls..e - 1])
            } else {
                first
            };
            // `-m` under `-U` with a pattern that can match the separator: the cap
            // counts matches, and the record holding the last allowed one is
            // reported whole, so the walk stops before the next record's first
            // match instead of inside this record. `count_shown_at` is the record
            // the last count was credited to, so a match that begins in it is still
            // inside the allowed record.
            if self.s.p.matches_sep
                && o.max_count.is_some_and(|m| self.cap_shown >= m)
                && self.count_shown_at != Some(ls)
            {
                self.stop = true;
                break;
            }
            self.matched_any = true;
            self.match_count += 1;
            // `-c` counts what ripgrep counts under `-U`, which depends on what the
            // pattern can match: a pattern that cannot match the record separator
            // matches inside one record, and ripgrep reports the records a match
            // begins in — `aa\n` for `a` is one — while a pattern that can match a
            // separator makes each match its own line of the answer, so `a b\n` for
            // `\s` is two and `a b\nc d\n` is four. `-c -o` counts matches in
            // either case. Matches are found in order, so a match beginning in the
            // record the last count was credited to is that same record again —
            // and the record a match begins in is where its first byte lies.
            // `cap_shown` is the record count, because `-m` caps matching lines —
            // except where the count itself is taken in matches: a pattern that can
            // match a separator makes each match its own line of the answer, so the
            // cap and the count are the same unit there (`-U -m2 -c '\s'` over
            // `a b\nc d\n` reports 2, which is the cap).
            if self.count_shown_at != Some(ls) {
                self.count_shown_at = Some(ls);
                self.cap_shown += 1;
                self.count_shown += 1;
            }
            if o.only_matching || self.s.p.matches_sep {
                self.count_shown = self.match_count;
            }
            if self.s.p.matches_sep {
                self.cap_shown = self.match_count;
            }
            if !o.files_without {
                self.selected = true;
            }
            if o.stats || o.json {
                stats_add(&STATS.matches, 1);
            }
            // Matched lines are records, and the records a match covers are the
            // ones from its first to its last byte: two matches in one record are
            // one line, and a match covering three records is three. Matches
            // arrive in order, so what a later match adds is the records past the
            // ones already counted — summing `last - first + 1` per match counted
            // a record once per match in it, which is 200 lines for a 200-match
            // record where ripgrep says 2. The count is kept in every mode
            // because `-m` caps it, which is a cap on matching lines.
            let from = first.max(self.lines_covered + 1);
            if bytes_last >= from {
                let added = bytes_last - from + 1;
                self.lines_covered = bytes_last;
                if o.stats || o.json {
                    stats_add(&STATS.matched_lines, added);
                    if o.json {
                        self.json_lines += added;
                    }
                }
            }
            if o.json {
                self.json_matches += 1;
            }
            if o.quiet {
                self.stop = true;
                return;
            }
            if o.files_with {
                if !self.reported {
                    self.reported = true;
                    if !o.json {
                        self.emit_name();
                    }
                }
                self.stop = !o.stats && !o.json;
                return;
            }
            if o.json {
                // One object per *line* the run reports, not per match: a match
                // that begins in the record the object already starts in is
                // another `submatch` of it, which is what ripgrep writes and
                // what keeps the object from carrying the record once per match
                // in it.
                //
                // A match that covers more than one record is the case that
                // decides where an object ends, and ripgrep merges differently
                // there: the object grows across a record boundary while the
                // next match begins no later than the record after the object's
                // last one, so two matches spanning records merge when their
                // records are contiguous (or overlap) and split when a record
                // with no match lies between them. Where no match spans records
                // the boundary is the record itself, so two matches on adjacent
                // records are two objects — unless the pattern asserts a line
                // boundary (`^` or `$` under `-U`), which ripgrep merges as if
                // every match spanned it: `-U --json '^a'` over `aa\naa\n` is one
                // object there and was two here, measured over four record shapes
                // and fifteen patterns, where `\ba` — the same match positions
                // and no assertion — splits in both.
                let spans = spans || self.s.p.line_anchor;
                let joins = match group.as_ref() {
                    Some(g) if spans || g.4 => ls <= g.2 + 1,
                    Some(g) => ls == g.1,
                    None => false,
                };
                match group.as_mut() {
                    Some(g) if joins => {
                        g.2 = le;
                        g.3.push((s - g.1, e - g.1));
                        g.4 = g.4 || spans;
                    }
                    _ => {
                        if let Some(g) = group.take() {
                            self.emit_json_group(g.0, g.1, g.2, &g.3);
                        }
                        group = Some((first, ls, le, vec![(s - ls, e - ls)], spans));
                    }
                }
            } else if !o.count
                && !o.files_without
                && (only || self.last_printed.is_none_or(|l| l < last))
            {
                if o.before > 0 {
                    self.multiline_before(ls, first, o.before);
                }
                // `-o` prints the match itself, which may begin and end inside a
                // record; the records it spans are what its own lines are. The
                // match is the unit printed, so the record a previous match
                // printed does not suppress it: `-o a` over `aa\naa\n` is four
                // lines, and a match that ends in the record the next one begins
                // in is two of them.
                //
                // An empty region is a record, not nothing: the match an empty
                // record carries is the match of that record (an empty pattern,
                // or `^$` under `-U`), so the run emits it and stops instead of
                // looping past it. `-n -U '^$'` on an empty line is what says so.
                // A match that ends *on* a separator ends in the record that
                // separator terminates, and `le` is the record after it — the one
                // the output continues from, which is what `last` is for. The
                // records the match covers stop one byte short of `le` there, so
                // `-U -n 'a\n'` over `a\nb\n` prints `a` and not the `b` behind
                // it. A match that ends anywhere else ends in the record `le`
                // closes.
                let cover = if spans && buf[e - 1] == sep {
                    e - 1
                } else {
                    le
                };
                let region = if only { &buf[s..e] } else { &buf[ls..cover] };
                let mut ln = first;
                let mut cur = 0usize;
                loop {
                    let end = match memchr(sep, &region[cur..]) {
                        Some(i) => cur + i,
                        None => region.len(),
                    };
                    // A part that is empty is not a line. ripgrep prints `a` and
                    // `b` for a match covering `aa\n\nbb` — the empty record
                    // between them is not a line of the match — and nothing at
                    // all for a match that is one separator (`-U -o '\n'` over
                    // `aa\n\n`). An empty *match* is still one line, which is the
                    // case where the region holds no separator at all.
                    let empty_part = only && spans && end == cur;
                    if !empty_part && (only || self.last_printed.is_none_or(|l| ln > l)) {
                        self.emit(ln, b':', &region[cur..end]);
                    }
                    ln += 1;
                    if end >= region.len() {
                        break;
                    }
                    cur = end + 1;
                }
                if o.after > 0 {
                    // A record a later match covers is that match's own line,
                    // not this match's context, so the window stops where the
                    // next selected record begins — the first later match that
                    // starts in a *different* record. One match ahead is not
                    // enough to find it: the next match is usually in this same
                    // record, and the record start it reports lies behind the
                    // window, which stopped the window at once and printed no
                    // after-context at all (`-U -n -A1 a` over `aa\nbb\ncc\n`).
                    //
                    // Every match in a record has the same answer, so it is
                    // found once per record and reused; the lookahead walks each
                    // match at most once over the whole file.
                    if after_at != Some(ls) {
                        after_limit = None;
                        let mut p = if e > s { e } else { s + 1 };
                        while p <= buf.len() {
                            let Some((ns, ne)) = self.s.find_match_in(buf, p) else {
                                break;
                            };
                            let nls = memrchr(sep, &buf[..ns]).map_or(0, |i| i + 1);
                            if nls > ls {
                                after_limit = Some(nls);
                                break;
                            }
                            p = if ne > ns { ne } else { ns + 1 };
                        }
                        after_at = Some(ls);
                    }
                    self.multiline_after(le, last, o.after, after_limit);
                }
            }
            // `-m` caps matching lines: `-U -m2 -n '\b'` over `_\nB` reports both
            // records, where a cap on matches stopped inside the first one. The
            // unit is the record a match begins in — `count_shown` — and not the
            // records it covers, so a match spanning two records is one of them
            // for the cap: `-U -m2 -n 'a\nb'` over two such pairs reports all
            // four records where a cap on covered records stopped after two.
            //
            // A pattern that can match the separator makes each match its own line
            // of the answer, so there the cap counts matches — and the record
            // holding the last allowed one is reported whole, which is why this
            // stops at the next *record*'s first match rather than here:
            // `-U -m1 -c '\s'` over `a b\nc d\n` reports both matches of the first
            // record, and `-m3` reports all four.
            if let Some(m) = o.max_count {
                if !self.s.p.matches_sep && self.cap_shown >= m {
                    self.stop = true;
                    break;
                }
            }
            pos = if e > s { e } else { s + 1 };
            if pos > buf.len() {
                break;
            }
        }
        if let Some(g) = group.take() {
            self.emit_json_group(g.0, g.1, g.2, &g.3);
        }
    }

    /// Report the last record of a buffer that ends without a separator, as the
    /// record the match at its end covers.
    ///
    /// The match itself is not reported — `MatchWalk::tail` states the same rule
    /// for the record walk — so this record contributes a matched line and no
    /// match: `--stats` counts it in `matched_lines` and not in `matches`, and
    /// `-c`, which counts matches, credits it only where it is all there was.
    fn multiline_tail_record(&mut self, group: &mut Option<JsonGroup>) {
        let o = &self.s.o;
        let buf = self.buf;
        let sep = o.rec_sep;
        // The last record starts after the last separator and ends at the end of
        // the buffer, and the buffer does not end with one, so that record is not
        // empty.
        let ls = memrchr(sep, buf).map_or(0, |i| i + 1);
        debug_assert!(ls < buf.len());
        // `-m` caps what is reported and this record comes after every match
        // there was: `-U -m1 -n '$'` over `ab\ncd` prints the first record only.
        if o.max_count.is_some_and(|m| self.cap_shown >= m) {
            return;
        }
        self.matched_any = true;
        if !o.files_without {
            self.selected = true;
        }
        // `-c` counts matches, and this record's match is not one of them —
        // unless it is everything the file matched with, which ripgrep counts as
        // the one record `-o` prints in its place.
        self.count_shown = self.count_shown.max(1);
        let first = self.line_base + count_seps(sep, &buf[..ls]) + 1;
        // A record an earlier match already covered is not a line this record
        // adds: an empty pattern matches at every position of the record,
        // including this end, and counting the record again answered two matched
        // lines where ripgrep answers one. `matches` is untouched either way,
        // because this record's match is not one ripgrep reports.
        if (o.stats || o.json) && first > self.lines_covered {
            stats_add(&STATS.matched_lines, 1);
            self.lines_covered = first;
            if o.json {
                self.json_lines += 1;
            }
        }
        if o.quiet {
            self.stop = true;
            return;
        }
        if o.files_with {
            if !self.reported {
                self.reported = true;
                if !o.json {
                    self.emit_name();
                }
            }
            self.stop = !o.stats && !o.json;
            return;
        }
        let first = self.line_base + count_seps(sep, &buf[..ls]) + 1;
        if o.json {
            match group.as_mut() {
                // The run reaches this record, so its `lines` is the text from
                // where the run starts to the end of the buffer. There is no run
                // when nothing was reported before it, which is the record of a
                // file whose only match is this one.
                Some(g) => g.2 = buf.len(),
                None => *group = Some((first, ls, buf.len(), Vec::new(), false)),
            }
            return;
        }
        if o.count || o.files_without {
            return;
        }
        // `-o` prints the match and there is none, so the record is printed in
        // its place — but only where there was no match to print at all, which
        // is the fallback `-o` applies to a record with nothing left to print.
        // `--vimgrep` takes its column from the match for the same reason this
        // record has none, and prints it on the same terms.
        if self.last_printed.is_none_or(|l| l < first) {
            if o.only_matching || o.vimgrep {
                if self.match_count == 0 {
                    self.emit_at(first, b':', &buf[ls..], None);
                }
            } else {
                self.emit(first, b':', &buf[ls..]);
            }
        }
    }

    /// `-v` under `-U`: the records no match touches.
    fn multiline_invert(&mut self) {
        let buf = self.buf;
        let sep = self.s.o.rec_sep;
        let mut counted_to = 0usize;
        let mut nl = 0u64;
        let mut cur = 0usize;
        let mut pos = 0usize;
        loop {
            let (to, next) = match self.s.find_match_in(buf, pos) {
                Some((s, e)) => {
                    let ls = memrchr(sep, &buf[..s]).map_or(0, |i| i + 1);
                    let le = memchr(sep, &buf[e..]).map_or(buf.len(), |i| e + i);
                    (ls, Some((s, e, le)))
                }
                None => (buf.len(), None),
            };
            if self.gap_records(cur, to, &mut counted_to, &mut nl) {
                return;
            }
            match next {
                Some((s, e, le)) => {
                    cur = if le < buf.len() { le + 1 } else { buf.len() };
                    pos = if e > s { e } else { s + 1 };
                    if pos > buf.len() {
                        return;
                    }
                }
                None => return,
            }
        }
    }

    /// Emit the records of `[from, to)` as selected, which under `-v` is what
    /// being covered by no match means. Returns true when the walk must stop.
    fn gap_records(
        &mut self,
        from: usize,
        to: usize,
        counted_to: &mut usize,
        nl: &mut u64,
    ) -> bool {
        let buf = self.buf;
        let sep = self.s.o.rec_sep;
        let mut cur = from;
        while cur < to {
            let end = memchr(sep, &buf[cur..to]).map_or(to, |i| cur + i);
            *nl += count_seps(sep, &buf[*counted_to..cur]);
            *counted_to = cur;
            let lineno = self.line_base + *nl + 1;
            if self.account(lineno, &buf[cur..end], false) {
                return true;
            }
            cur = if end < buf.len() { end + 1 } else { end };
        }
        false
    }

    /// The records before a multiline match, oldest first.
    fn multiline_before(&mut self, ls: usize, first: u64, n: usize) {
        let buf = self.buf;
        let sep = self.s.o.rec_sep;
        let mut starts: Vec<usize> = Vec::with_capacity(n);
        let mut ends: Vec<usize> = Vec::with_capacity(n);
        let mut line_end = ls;
        let mut b = ls;
        for _ in 0..n {
            if b == 0 {
                break;
            }
            let start = memrchr(sep, &buf[..b - 1]).map_or(0, |i| i + 1);
            starts.push(start);
            ends.push(line_end - 1);
            line_end = start;
            b = start;
        }
        for i in (0..starts.len()).rev() {
            let ln = first - (i as u64 + 1);
            if self.last_printed.is_some_and(|l| l >= ln) {
                continue;
            }
            self.emit(ln, b'-', &buf[starts[i]..ends[i]]);
        }
    }

    /// The records after a multiline match, in order, stopping at `limit`: the
    /// offset where a later match begins, whose records are its own.
    fn multiline_after(&mut self, le: usize, last: u64, n: usize, limit: Option<usize>) {
        let buf = self.buf;
        let sep = self.s.o.rec_sep;
        let mut cur = le + 1;
        let mut ln = last + 1;
        let mut remaining = n;
        while remaining > 0 && cur < buf.len() {
            if limit.is_some_and(|l| cur >= l) {
                break;
            }
            let end = memchr(sep, &buf[cur..]).map_or(buf.len(), |i| cur + i);
            self.emit(ln, b'-', &buf[cur..end]);
            ln += 1;
            remaining -= 1;
            cur = if end < buf.len() { end + 1 } else { buf.len() };
        }
    }

    fn scan_whole_region(&mut self) {
        let buf = self.buf;
        let sep = self.s.o.rec_sep;
        let mut pos = 0usize;
        let mut counted_to = 0usize;
        let mut nl = 0u64;
        while let Some((s, e)) = self.s.find_match_in(buf, pos) {
            // grep is line-oriented: a match spanning a separator is not a line
            // match at all.
            if e > s && memchr(sep, &buf[s..e]).is_some() {
                pos = s + 1;
                continue;
            }
            if s >= buf.len() {
                break;
            }
            let ls = memrchr(sep, &buf[..s]).map_or(0, |i| i + 1);
            let le = memchr(sep, &buf[e..]).map_or(buf.len(), |i| e + i);
            if self.s.o.line_number || self.s.o.json {
                nl += count_seps(sep, &buf[counted_to..ls]);
                counted_to = ls;
            }
            self.cur_ls = ls;
            self.cur_le = le;
            let line = &buf[ls..le];
            if self.account(self.line_base + nl + 1, line, true) {
                return;
            }
            pos = le + 1;
            if pos > buf.len() {
                break;
            }
        }
    }

    // ── per-file epilogue ───────────────────────────────────────────────────

    fn finish_file(&mut self) {
        let o = &self.s.o;
        // `--json` reports the stream and nothing else: `-c` and `-L` still
        // decide the exit status but do not print their own forms.
        if o.json {
            self.emit_json_end();
            if o.count && self.match_count > 0 {
                self.selected = true;
            }
            if o.files_without && self.matched_any {
                self.selected = true;
            }
            return;
        }
        if o.quiet {
            return;
        }
        if o.count {
            // ripgrep prints a count line only for a file something matched in,
            // unless `--include-zero` asks for the rest; GNU grep prints every
            // one, which is what this binary's own line does.
            let shown = self.count_shown;
            if shown > 0 || !o.omit_zero_count {
                if self.show_name {
                    // The count line's name takes the path style, as a `-l`
                    // name and a record's own name do.
                    self.style(PATH_STYLE);
                    crate::walk::push_path(self.out, self.name);
                    self.style(RESET);
                    self.out.push(o.name_sep);
                }
                push_u64(self.out, shown);
                self.out.push(o.rec_sep);
            }
            if shown > 0 {
                self.selected = true;
            }
        }
        if o.files_without {
            // GNU grep's exit status for `-L` follows whether a line matched,
            // not whether a file name was printed.
            if self.matched_any {
                self.selected = true;
            } else {
                self.emit_name();
            }
        }
    }
}

// ── resumable verdict walks for block-fed streams ───────────────────────────
//
// A summary mode (`-c`, `-l`, `-L`, `-q`) asks only whether each record
// matches, so a record that a block boundary cuts must be settled once, at the
// separator that ends it, and not once per block. The walks below carry across
// blocks what a settled verdict does not consume: the automaton state inside
// the open record, or for a literal the overlap tail a straddling occurrence
// needs. They replace scanning each block as its own buffer, which counted one
// giant record per block and missed any match that straddled a boundary.

/// The open-record state of a dense walk across blocks.
pub struct DenseStream {
    /// The DFA state at the end of the previous block's open record.
    state: u16,
    /// Whether the open record has matched so far.
    matched: bool,
    /// Whether a record was left open at the end of the previous block.
    open: bool,
}

impl DenseStream {
    pub fn new(d: &Dense) -> Self {
        DenseStream {
            state: d.start0,
            matched: false,
            open: false,
        }
    }
}

/// Walk one block with the flat table, settling every record the block's
/// separators end and carrying the rest into `st` for the next call.
///
/// Returns how many settled records matched and how many records the block
/// settled. An inverted search owes a verdict to every record, and a skip
/// that crosses a separator its state does not move on settles it without
/// the walk noticing — so the caller takes the inverted count as
/// settled-minus-matched, which is why the settled total comes back too.
/// `final_` says this is the stream's last block: the open record then gets
/// the virtual separator step, exactly as a whole buffer's final record does
/// in `dense_count`.
pub fn dense_stream(
    d: &Dense,
    sep: u8,
    buf: &[u8],
    st: &mut DenseStream,
    final_: bool,
    need_settled: bool,
) -> (u64, u64) {
    let trans = &d.trans;
    let match_min = d.match_min;
    let step = &d.step[..];
    let step_len = d.step_len as usize;
    let shift = d.cls_shift as usize;
    let cls = &d.cls;
    let end = buf.len();
    let mut count = 0u64;
    // The skip verdict belongs to the block, as it belongs to the buffer: see
    // `dense_count`.
    let mut calls = 0usize;
    let mut span = 0usize;
    let mut skip_on = true;
    let mut rejudge = SKIP_REJUDGE_BYTES;
    let mut i = 0usize;
    while i < end {
        if st.matched {
            // The record's verdict is known: the walk's part in it ends at its
            // separator, and the automaton restarts for the next record. The
            // separator search starts at the byte that revealed the accept,
            // which may itself be the separator.
            let from = i.saturating_sub(1);
            match memchr(sep, &buf[from..]) {
                Some(j) => {
                    i = from + j + 1;
                    st.state = d.start_ln;
                    st.matched = false;
                    st.open = false;
                    count += 1;
                }
                None => i = end,
            }
            continue;
        }
        while i < end {
            let row = st.state as usize;
            if d.skip[row] == Skip::Dead {
                match memchr(sep, &buf[i..]) {
                    Some(j) => {
                        i += j + 1;
                        st.state = d.start_ln;
                        st.open = false;
                    }
                    None => i = end,
                }
                break;
            }
            if skip_on {
                let sk = &d.skip[row];
                if sk.moves() && !sk.contains(buf[i]) {
                    match sk.find(&buf[i..]) {
                        Some(j) => {
                            span += j;
                            i += j;
                            st.open = true;
                            calls += 1;
                            if calls == SKIP_JUDGE_CALLS {
                                if span < calls * SKIP_MIN_AVG_SPAN {
                                    skip_on = false;
                                }
                                calls = 0;
                                span = 0;
                            }
                        }
                        None => i = end,
                    }
                }
            }
            if i >= end {
                break;
            }
            if step_len != 0 && i + step_len <= end {
                let idx = match step_len {
                    2 => step_index::<2>(row, cls, shift, buf, i),
                    8 => step_index::<8>(row, cls, shift, buf, i),
                    _ => step_index::<4>(row, cls, shift, buf, i),
                };
                let e = unsafe { *step.get_unchecked(idx) };
                let taken = (e & 0xff) as usize;
                if taken != 0 {
                    i += taken;
                    st.matched = true;
                    break;
                }
                i += step_len;
                st.state = (e >> 8) as u16;
            } else {
                st.state = unsafe { *trans.get_unchecked(row << 8 | buf[i] as usize) };
                i += 1;
                if st.state >= match_min {
                    st.matched = true;
                    break;
                }
            }
            st.open = true;
            if i >= rejudge {
                rejudge = i + SKIP_REJUDGE_BYTES;
                skip_on = true;
                calls = 0;
                span = 0;
            }
        }
        if i >= end {
            break;
        }
    }
    // Whether a record remains open is a fact about the block's last byte, not
    // about the walk's last step: a skip that runs to the block's end crosses
    // its final byte without setting `open`, and the walk sets `open` on a
    // trailing separator that has already settled the record. An empty block
    // carries the previous block's answer, which is the exact-multiple case
    // where the last record ended at the block boundary.
    if !buf.is_empty() {
        st.open = buf[buf.len() - 1] != sep;
        if !st.open {
            // An accept revealed by the block's last separator has not reached
            // the next loop iteration, where it would normally be settled.
            count += u64::from(st.matched);
            st.matched = false;
            st.state = d.start_ln;
        }
    }
    if final_ {
        let open_final = st.open;
        if st.matched {
            count += 1;
        } else if open_final {
            // The virtual separator step, as in `dense_count`: the final record
            // of a stream with no trailing separator gets the byte that
            // satisfies `$`.
            let after = unsafe { *trans.get_unchecked((st.state as usize) << 8 | sep as usize) };
            if after >= match_min {
                count += 1;
            }
        }
        // The open record, if one stands at the end of the stream, is settled
        // by this call — the empty read that carries `final_` has no bytes of
        // its own, so the count cannot come from `buf`'s last byte.
        let settled = if need_settled {
            count_seps(sep, buf) + u64::from(st.matched || open_final)
        } else {
            0
        };
        st.matched = false;
        st.open = false;
        return (count, settled);
    }
    let settled = if need_settled {
        count_seps(sep, buf)
    } else {
        0
    };
    (count, settled)
}

/// The open-record state of a literal walk across blocks.
#[derive(Default)]
pub struct LitStream {
    matched: bool,
    open: bool,
    /// A truncated tail's first byte supplies context, not a candidate start.
    tail_truncated: bool,
    /// The unresolved record's suffix, at most `LitSet::max_len + 1` bytes. The
    /// extra byte retains the left context of a straddling word match.
    tail: Vec<u8>,
}

/// Settle one block's records for a literal search, carrying the open record's
/// verdict and overlap tail into `st` for the next call. Returns how many
/// settled records matched and how many records the block settled.
///
/// A word or whole-record match at the block's end waits for the next byte or
/// the final call before its verdict is retained. A delimiter ends one record
/// even when it is the block's last byte.
pub fn lit_stream(
    ls: &LitSet,
    sep: u8,
    buf: &[u8],
    st: &mut LitStream,
    final_: bool,
    need_settled: bool,
) -> (u64, u64) {
    let keep_len = ls.max_len().saturating_add(1);
    let needs_right_context = ls.word() || ls.line();
    let end = buf.len();
    let mut count = 0u64;
    let mut settled = 0u64;
    let mut pos = 0usize;
    if st.open {
        // The block begins inside a record the previous block left open.
        let separator = memchr(sep, buf);
        let seg_end = separator.unwrap_or(end);
        if !st.matched {
            st.tail.extend_from_slice(&buf[..seg_end]);
            st.matched = ls
                .find_from(&st.tail, usize::from(st.tail_truncated))
                .is_some_and(|(_, e)| {
                    !needs_right_context || separator.is_some() || final_ || e < st.tail.len()
                });
        }
        if separator.is_some() || final_ {
            count += u64::from(st.matched);
            settled += 1;
            st.matched = false;
            st.open = false;
            st.tail.clear();
            st.tail_truncated = false;
            pos = separator.map_or(end, |i| i + 1);
        } else {
            let keep = st.tail.len().min(keep_len);
            let cut = st.tail.len() - keep;
            st.tail.drain(..cut);
            st.tail_truncated |= cut != 0;
            return (0, 0);
        }
    }
    while pos < end {
        match memchr(sep, &buf[pos..]) {
            Some(j) => {
                if ls.find_from(&buf[pos..pos + j], 0).is_some() {
                    count += 1;
                }
                settled += 1;
                pos += j + 1;
            }
            None => {
                let rec = &buf[pos..];
                let found = ls
                    .find_from(rec, 0)
                    .is_some_and(|(_, e)| !needs_right_context || final_ || e < rec.len());
                if final_ {
                    count += u64::from(found);
                    settled += 1;
                } else {
                    st.open = true;
                    st.matched = found;
                    let keep = rec.len().min(keep_len);
                    st.tail.clear();
                    st.tail_truncated = rec.len() > keep;
                    if !found {
                        st.tail.extend_from_slice(&rec[rec.len() - keep..]);
                    }
                }
                pos = end;
            }
        }
    }
    (count, if need_settled { settled } else { 0 })
}

/// A pattern satisfied at every position matches every record, so the walk is
/// the record count: each separator settles one, and the open record settles at
/// the end of the stream. Both returns are that count.
pub fn every_stream(sep: u8, buf: &[u8], open: &mut bool, final_: bool) -> (u64, u64) {
    if !buf.is_empty() {
        *open = buf[buf.len() - 1] != sep;
    }
    let mut count = count_seps(sep, buf);
    if final_ && *open {
        count += 1;
        *open = false;
    }
    (count, count)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::{build_dense, Build, Engines};

    /// A generator small enough to read: xorshift64*, so a failing case can be
    /// reproduced from its seed alone.
    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            self.0 = x;
            x.wrapping_mul(0x2545_F491_4F6C_DD1D)
        }

        fn below(&mut self, n: u64) -> u64 {
            self.next() % n
        }

        fn pick(&mut self, bytes: &[u8]) -> u8 {
            bytes[self.below(bytes.len() as u64) as usize]
        }
    }

    /// The flag set these properties compile with: the automaton engines, one
    /// record per line, no folding and no boundaries.
    fn build() -> Build {
        Build {
            ci: false,
            word: false,
            line_regexp: false,
            fixed: false,
            sep: b'\n',
            multiline: false,
            dotall: false,
            pcre2: false,
            pcre2_unicode: false,
            regex_size_limit: None,
            dfa_size_limit: None,
        }
    }

    /// The hand-built flat table and the regex engine answer the same question
    /// about the same record.
    ///
    /// They are two independent implementations of one language: a transition
    /// table walked with a skip loop, and `regex-automata`'s meta engine. An
    /// input they disagree on is a defect in one of them, and every record this
    /// property feeds the table exercises the indexing that the table's own
    /// reads do — which is the part no comparison with another tool can reach,
    /// because the other tools have no table.
    #[test]
    fn the_flat_table_agrees_with_the_engine() {
        const PATTERN: &[u8] = b"ab01.[]{}*+?|^$\\-";
        // No separator: a record is what the table is walked over, and a record
        // never holds one.
        const RECORD: &[u8] = b"aabb0101..";
        let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
        let mut compared = 0usize;
        for _ in 0..2_000 {
            let pat: String = (0..1 + rng.below(6))
                .map(|_| rng.pick(PATTERN) as char)
                .collect();
            let Ok(program) = crate::engine::build(&[pat.as_bytes().to_vec()], &build()) else {
                continue;
            };
            let Engines::Re { re, .. } = &program.engines else {
                continue;
            };
            let Some(table) = program.dense.get_ref() else {
                continue;
            };
            compared += 1;
            for _ in 0..20 {
                let record: Vec<u8> = (0..rng.below(12)).map(|_| rng.pick(RECORD)).collect();
                assert_eq!(
                    dense_matches(table, &record, b'\n'),
                    re.is_match(&record),
                    "pattern {pat:?} against record {record:?}"
                );
            }
        }
        assert!(
            compared > 100,
            "the property reached too few tables: {compared}"
        );
    }

    /// Random bytes as patterns are answered rather than panicked on, and the
    /// table a pattern that does compile builds is walkable.
    ///
    /// This is the pattern parser under a fuzzer's input: arbitrary bytes, not
    /// patterns a person would write — an unterminated class, a lone `*`, a
    /// repeat with no bound, a truncated escape, invalid UTF-8. What the parser
    /// must do with them is refuse them or compile them, and what the engine must
    /// do with whatever it compiled is answer. Both outcomes are required here,
    /// so a parser that started accepting everything or refusing everything fails
    /// the test rather than passing it by doing nothing.
    #[test]
    fn random_bytes_as_patterns_are_answered_not_panicked_on() {
        let mut rng = Rng(0x5EED_1234_ABCD_0001);
        let (mut built, mut refused) = (0usize, 0usize);
        for _ in 0..4_000 {
            let pat: Vec<u8> = (0..rng.below(24)).map(|_| rng.next() as u8).collect();
            let record: Vec<u8> = (0..rng.below(64)).map(|_| rng.next() as u8).collect();
            let sep = *b"\n\0;".get(rng.below(3) as usize).expect("three");
            match crate::engine::build(std::slice::from_ref(&pat), &build()) {
                Err(_) => refused += 1,
                Ok(program) => {
                    built += 1;
                    let Engines::Re { re, .. } = &program.engines else {
                        continue;
                    };
                    let found = re.is_match(&record);
                    if let Some(table) = program.dense.get_ref() {
                        assert_eq!(
                            dense_matches(table, &record, sep),
                            found,
                            "pattern {pat:?} against record {record:?}"
                        );
                    }
                    // And the whole scan over the record, which is what a run
                    // does with it.
                    let searcher = Searcher {
                        p: Arc::new(program),
                        o: Opts::default(),
                    };
                    let mut out = Vec::new();
                    let mut flush = |_: &[u8]| {};
                    let _ =
                        searcher.scan_from(&record, b"", false, &mut out, 0, &mut flush, 0, None);
                }
            }
        }
        assert!(
            built > 100 && refused > 100,
            "both answers must occur: {built} compiled, {refused} refused"
        );
    }

    /// A pattern that compiles, mutated: bytes inserted, dropped and repeated
    /// where the parser's own syntax lives.
    ///
    /// Random bytes are mostly refused before a table is ever built, so this
    /// mutates patterns the parser accepts and keeps the ones it still accepts.
    /// What it reaches that the property above does not is the table's *index*
    /// under patterns whose structure changed after they were chosen — the case
    /// where a state count, a skip class or a step entry is off by one.
    #[test]
    fn mutated_patterns_reach_the_flat_table() {
        const SEED: &[u8] = b"ab.[]{}*+?|^$\\-01";
        let mut rng = Rng(0x1234_5678_9ABC_DEF0);
        let mut compared = 0usize;
        for _ in 0..2_000 {
            let mut pat: Vec<u8> = (0..1 + rng.below(6)).map(|_| rng.pick(SEED)).collect();
            for _ in 0..1 + rng.below(3) {
                let at = rng.below(pat.len() as u64 + 1) as usize;
                match rng.below(3) {
                    0 => pat.insert(at, rng.pick(SEED)),
                    1 if !pat.is_empty() => {
                        pat.remove(at.min(pat.len() - 1));
                    }
                    _ => pat.insert(at, rng.next() as u8),
                }
            }
            let Ok(program) = crate::engine::build(&[pat.clone()], &build()) else {
                continue;
            };
            let Engines::Re { re, .. } = &program.engines else {
                continue;
            };
            let Some(table) = program.dense.get_ref() else {
                continue;
            };
            compared += 1;
            for _ in 0..10 {
                let record: Vec<u8> = (0..rng.below(24)).map(|_| rng.pick(SEED)).collect();
                assert_eq!(
                    dense_matches(table, &record, b'\n'),
                    re.is_match(&record),
                    "pattern {pat:?} against record {record:?}"
                );
            }
        }
        assert!(
            compared > 50,
            "the mutations reached too few tables: {compared}"
        );
    }

    /// The counter for `<class>+ <literal>` counts what the engine finds.
    ///
    /// The counter is a shortcut — it walks the literal's occurrences instead of
    /// asking the engine once per match — and the shortcut has to agree with the
    /// rule it shortcuts: leftmost first, then the greedy run. It is compared
    /// here against the engine walked with the scan's own match rule.
    #[test]
    fn the_class_repetition_counter_agrees_with_the_engine() {
        let mut rng = Rng(0x2545_F491_4F6C_DD1D);
        let mut compared = 0usize;
        for _ in 0..400 {
            let class: String = ['a', 'b', 'c']
                .into_iter()
                .filter(|_| rng.below(2) == 0)
                .collect();
            if class.is_empty() {
                continue;
            }
            let lit = (b'a' + rng.below(3) as u8) as char;
            let rep = if rng.below(2) == 0 { '+' } else { '*' };
            let pat = format!("[{class}]{rep}{lit}");
            let Ok(program) = crate::engine::build(&[pat.as_bytes().to_vec()], &build()) else {
                continue;
            };
            let Some(counter) = program.count_suffix.as_ref() else {
                continue;
            };
            let Engines::Re { re, pre } = &program.engines else {
                continue;
            };
            let Some(lit_set) = pre.as_ref() else {
                continue;
            };
            compared += 1;
            for _ in 0..20 {
                let hay: Vec<u8> = (0..rng.below(14)).map(|_| rng.pick(b"aabbccdd")).collect();
                let mut walked = 0u64;
                let (mut pos, mut last) = (0usize, None);
                while pos <= hay.len() {
                    let Some((s, e)) = re.find_from(&hay, pos) else {
                        break;
                    };
                    if s == e {
                        pos = e + 1;
                        if last == Some(e) {
                            continue;
                        }
                    } else {
                        pos = e;
                    }
                    last = Some(e);
                    walked += 1;
                }
                assert_eq!(
                    counter.count(&hay, lit_set),
                    walked,
                    "pattern {pat:?} over {hay:?}"
                );
            }
        }
        assert!(
            compared > 100,
            "the property reached too few counters: {compared}"
        );
    }

    /// The flat table's own entry point takes a size limit, and a limit below
    /// what the table needs leaves the record to the engine rather than building
    /// a table anyway.
    #[test]
    fn a_table_past_the_size_limit_is_not_built() {
        assert!(build_dense("[a-z]+", false, b'\n', 4 << 20).is_some());
        assert!(build_dense("[a-z]+", false, b'\n', 0).is_none());
    }

    /// Upgraded `ClassFactor` (`exact_line`, `exact_span`, `find_from`, `find_span`)
    /// agrees with `regex-automata` on real-world and randomized patterns.
    #[test]
    fn class_factor_agrees_with_regex_engine() {
        let patterns = [
            "[0-9]{6,}",
            "[0-9a-fA-F]{16,}",
            "[A-Za-z_][A-Za-z0-9_]{12,}",
            "[0-9]{4}-[0-9]{2}-[0-9]{2}",
            "[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}",
            "[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}",
            r"\b[A-Z][A-Z0-9_]{6,}\b",
            "[a-z]+[0-9]{3,}",
            "[a-z]{2}[0-9]{2}",
        ];
        let lines: &[&[u8]] = &[
            b"",
            b"short",
            b"12345 123456 99999999",
            b"deadbeef01234567CAFEBABE",
            b"abc_def_ghi_1234567890",
            b"2026-10-25T14:35:00Z ERROR req=01234567-89ab-4def-8012-3456789abcde",
            b"not-a-date 2026-1-2 2026-10-25",
            b"MAX_BUFFER_SIZE and lowercase_ident_longer_than_12 and CONST_1",
            b"ab12 cd34 ef567 xy8901",
            b"padding____________________________________________________________2026-10-25T09:15",
            b"padding____________________________________________________________01234567-89ab-4def-8012-3456789abcde_tail",
        ];
        for pat in patterns {
            let prog = crate::engine::build(&[pat.as_bytes().to_vec()], &build()).unwrap();
            let Engines::Re { re, .. } = &prog.engines else {
                panic!("expected regex engine for {pat}");
            };
            let cf = prog
                .class_factor
                .as_ref()
                .unwrap_or_else(|| panic!("expected ClassFactor for {pat}"));
            for &line in lines {
                let re_hit = re.is_match(line);
                if cf.exact_line {
                    assert_eq!(cf.contains(line), re_hit, "exact_line mismatch pat={pat} line={:?}", String::from_utf8_lossy(line));
                } else if re_hit {
                    assert!(cf.contains(line), "necessary factor missed match pat={pat} line={:?}", String::from_utf8_lossy(line));
                }
                if cf.exact_span {
                    for from in 0..=line.len() {
                        assert_eq!(
                            cf.find_span(line, from),
                            re.find_from(line, from),
                            "exact_span mismatch pat={pat} from={from} line={:?}",
                            String::from_utf8_lossy(line)
                        );
                    }
                }
            }
        }
    }

    /// A record cut by a block boundary is settled once, at the separator that
    /// ends it, and a trailing separator settles no extra empty record.
    #[test]
    fn a_stream_settles_a_trailing_separator_once() {
        let d = build_dense("zz", false, b'\n', 4 << 20).unwrap();
        let mut st = DenseStream::new(&d);
        let (m1, s1) = dense_stream(&d, b'\n', b"alpha\nbe", &mut st, false, true);
        let (m2, s2) = dense_stream(&d, b'\n', b"ta\ngamma\n", &mut st, true, true);
        assert_eq!((m1 + m2, s1 + s2), (0, 3));
    }

    /// The final record has no separator of its own; it is still one record,
    /// and a match that ends at the stream's last byte is still a match.
    #[test]
    fn a_stream_settles_a_final_record_without_separator() {
        let d = build_dense("beta", false, b'\n', 4 << 20).unwrap();
        let mut st = DenseStream::new(&d);
        let (m1, s1) = dense_stream(&d, b'\n', b"alpha\nbe", &mut st, false, true);
        let (m2, s2) = dense_stream(&d, b'\n', b"ta", &mut st, true, true);
        assert_eq!((m1 + m2, s1 + s2), (1, 2));
    }

    /// The exact-multiple case: the last read is empty, so the record left open
    /// by the previous block has no bytes in the final call to be read from.
    #[test]
    fn a_stream_carries_an_open_record_into_an_empty_final_block() {
        let d = build_dense("beta", false, b'\n', 4 << 20).unwrap();
        let mut st = DenseStream::new(&d);
        let (m1, s1) = dense_stream(&d, b'\n', b"alpha\nbeta", &mut st, false, true);
        let (m2, s2) = dense_stream(&d, b'\n', b"", &mut st, true, true);
        assert_eq!((m1 + m2, s1 + s2), (1, 2));
    }

    fn record_verdicts(input: &[u8], sep: u8, matches: impl Fn(&[u8]) -> bool) -> (u64, u64) {
        let (mut matched, mut settled, mut from) = (0, 0, 0);
        for (i, &byte) in input.iter().enumerate() {
            if byte == sep {
                matched += u64::from(matches(&input[from..i]));
                settled += 1;
                from = i + 1;
            }
        }
        if from < input.len() {
            matched += u64::from(matches(&input[from..]));
            settled += 1;
        }
        (matched, settled)
    }

    fn literal_record_matches(
        record: &[u8],
        needles: &[Vec<u8>],
        ci: bool,
        word: bool,
        line: bool,
    ) -> bool {
        let word_byte = |b: u8| b.is_ascii_alphanumeric() || b == b'_';
        needles.iter().any(|needle| {
            record.windows(needle.len()).enumerate().any(|(s, text)| {
                let e = s + needle.len();
                let equal = if ci {
                    text.eq_ignore_ascii_case(needle)
                } else {
                    text == needle
                };
                equal
                    && (!line || (s == 0 && e == record.len()))
                    && (!word
                        || (s == 0 || !word_byte(record[s - 1]))
                            && (e == record.len() || !word_byte(record[e])))
            })
        })
    }

    fn stream_partitions(input: &[u8], mut check: impl FnMut(&[&[u8]])) {
        for a in 0..=input.len() {
            for b in a..=input.len() {
                let blocks = [&input[..a], &input[a..b], &input[b..]];
                check(&blocks);
                check(&[blocks[0], b"", blocks[1], b"", blocks[2], b""]);
            }
        }
        let bytes: Vec<&[u8]> = input.chunks(1).chain(std::iter::once(&b""[..])).collect();
        check(&bytes);
        if input.len() <= 8 && !input.is_empty() {
            for cuts in 0..1 << (input.len() - 1) {
                let mut blocks = Vec::new();
                let mut from = 0;
                for i in 1..input.len() {
                    if cuts & (1 << (i - 1)) != 0 {
                        blocks.push(&input[from..i]);
                        from = i;
                    }
                }
                blocks.push(&input[from..]);
                check(&blocks);
            }
        }
    }

    #[test]
    fn literal_streams_keep_verdicts_across_every_record_cut() {
        let sets: &[&[&[u8]]] = &[
            &[b"foo"],
            &[b"foo", b"bar"],
            &[b"a", b"foobar", b"bc"],
            &[b"a cd z", b"cd"],
            &[b"ab", b"bc", b"cde", b"fgh", b"ijk"],
        ];
        let inputs: &[&[u8]] = &[
            b"",
            b"\n",
            b"\n\n",
            b"foo",
            b"foo\n",
            b"foox\n",
            b"xfoo\n",
            b" foo!\n",
            b"xxxxfoo ",
            b"xxxxfoo xx\nfoo\n",
            b"foobarx\nfoobar\n",
            b"\nFoO\nbar\n\n",
            b"abcdefghi\nfgh\nijk",
            b"alpha\nbeta\n",
            b"a\nfoobar\n",
            b"a cd zx\n",
        ];
        for &needles in sets {
            let needles: Vec<Vec<u8>> = needles.iter().map(|n| n.to_vec()).collect();
            for ci in [false, true] {
                for (word, line) in [(false, false), (true, false), (false, true)] {
                    let ls = LitSet::new(&needles, ci, word, line).unwrap();
                    for sep in [b'\n', 0] {
                        for &template in inputs {
                            let input: Vec<u8> = template
                                .iter()
                                .map(|&b| if b == b'\n' { sep } else { b })
                                .collect();
                            let expected = record_verdicts(&input, sep, |record| {
                                literal_record_matches(record, &needles, ci, word, line)
                            });
                            stream_partitions(&input, |blocks| {
                                for need_settled in [false, true] {
                                    let mut st = LitStream::default();
                                    let mut actual = (0, 0);
                                    for (i, block) in blocks.iter().enumerate() {
                                        let got = lit_stream(
                                            &ls,
                                            sep,
                                            block,
                                            &mut st,
                                            i + 1 == blocks.len(),
                                            need_settled,
                                        );
                                        actual.0 += got.0;
                                        actual.1 += got.1;
                                        assert!(st.tail.len() <= ls.max_len() + 1);
                                    }
                                    assert_eq!(
                                        actual,
                                        (expected.0, if need_settled { expected.1 } else { 0 }),
                                        "needles {needles:?}, ci {ci}, word {word}, line {line}, sep {sep}, blocks {blocks:?}"
                                    );
                                }
                            });
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn dense_streams_keep_verdicts_across_every_record_cut() {
        let patterns = [
            "beta",
            "^beta$",
            "a+",
            "a*",
            "[^x\\n]+",
            "foo\\b",
            "\\bfoo\\b",
            "^x.*z$",
            "[a-z]$",
            "a.{2}b",
        ];
        let inputs: &[&[u8]] = &[
            b"",
            b"\n",
            b"\n\n",
            b"beta\n",
            b"alpha\nbeta\n",
            b"beta",
            b"aa\nx\n",
            b"foo\nfoox\nxfoo\nfoo",
            b"xxx\nxz\nxaaz\n",
            b"a12b\na1b\n",
            b"a\n\nx\ny\n",
            b"zzzzzzzzzzzzzzzzzzzz\naaaaaaaa\nbeta\n",
        ];
        for pattern in patterns {
            let d = build_dense(pattern, false, b'\n', 4 << 20).unwrap();
            let reference = regex_automata::meta::Regex::builder()
                .syntax(
                    regex_automata::util::syntax::Config::new()
                        .utf8(false)
                        .unicode(false),
                )
                .build(pattern)
                .unwrap();
            for &input in inputs {
                let expected = record_verdicts(input, b'\n', |record| reference.is_match(record));
                stream_partitions(input, |blocks| {
                    for need_settled in [false, true] {
                        let mut st = DenseStream::new(&d);
                        let mut actual = (0, 0);
                        for (i, block) in blocks.iter().enumerate() {
                            let got = dense_stream(
                                &d,
                                b'\n',
                                block,
                                &mut st,
                                i + 1 == blocks.len(),
                                need_settled,
                            );
                            actual.0 += got.0;
                            actual.1 += got.1;
                        }
                        assert_eq!(
                            actual,
                            (expected.0, if need_settled { expected.1 } else { 0 }),
                            "pattern {pattern:?}, blocks {blocks:?}"
                        );
                    }
                });
            }
        }
    }

    #[test]
    fn jump_context_matches_scan_records_across_all_edge_cases() {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"FATAL first line\n");
        buf.extend_from_slice(b"plain a\n");
        buf.extend_from_slice(b"FATAL second\n");
        buf.extend_from_slice(b"\n");
        buf.extend_from_slice(b"FATAL after one empty\n");
        buf.extend_from_slice(b"\n");
        buf.extend_from_slice(b"\n");
        buf.extend_from_slice(b"FATAL after two empties\n");
        for i in 0..20 {
            buf.extend_from_slice(format!("filler line {i} Error_not_matching_prefix\n").as_bytes());
        }
        buf.extend_from_slice(b"alpha 0123456789abcdef0123 hex hit\n");
        buf.extend_from_slice(b"plain b\n");
        buf.extend_from_slice(b"beta MyCustomError suffix hit\n");
        buf.extend_from_slice(b"plain c\n");
        buf.extend_from_slice(b"plain d\n");
        buf.extend_from_slice(b"plain e\n");
        buf.extend_from_slice(b"plain f\n");
        buf.extend_from_slice(b"FATAL final unterminated 0123456789abcdef0123 MyCustomError");

        let patterns = ["FATAL", "[A-Za-z]+Error", "[0-9a-fA-F]{16,}"];
        let modes: &[(usize, usize, bool, bool)] = &[
            (2, 2, false, false),
            (2, 2, true, false),
            (0, 2, false, false),
            (2, 0, false, false),
            (1, 0, false, false),
            (0, 1, true, false),
            (2, 2, false, true),
        ];

        for pat in patterns {
            for &(before, after, line_number, json) in modes {
                let p = crate::engine::build(
                    &[pat.as_bytes().to_vec()],
                    &crate::engine::Build {
                        fixed: false,
                        ci: false,
                        word: false,
                        line_regexp: false,
                        pcre2: false,
                        pcre2_unicode: true,
                        multiline: false,
                        dotall: false,
                        sep: b'\n',
                        regex_size_limit: None,
                        dfa_size_limit: None,
                    },
                )
                .expect("compile");
                let s = Searcher {
                    p: Arc::new(p),
                    o: Opts {
                        before,
                        after,
                        line_number,
                        json,
                        ..Opts::default()
                    },
                };
                let mut ref_out = Vec::new();
                {
                    let mut noop = |_: &[u8]| {};
                    let mut fs =
                        Fs::new(&s, &buf, b"ctx.log", true, &mut ref_out, 0, &mut noop, None);
                    fs.scan_records();
                    fs.finish_file();
                }
                let mut got_out = Vec::new();
                {
                    let mut noop = |_: &[u8]| {};
                    s.scan_with_flush(&buf, b"ctx.log", true, &mut got_out, 0, &mut noop, None);
                }
                let strip = |v: &[u8]| -> String {
                    let s = String::from_utf8_lossy(v).into_owned();
                    if !json {
                        return s;
                    }
                    let mut out = String::new();
                    let mut rest = s.as_str();
                    while let Some(i) = rest.find("\"elapsed\":{") {
                        out.push_str(&rest[..i]);
                        out.push_str("\"elapsed\":{}");
                        let after = &rest[i + "\"elapsed\":{".len()..];
                        rest = after.find('}').map_or("", |c| &after[c + 1..]);
                    }
                    out.push_str(rest);
                    out
                };
                assert_eq!(
                    strip(&got_out),
                    strip(&ref_out),
                    "jump context mismatch for pat={pat} B={before} A={after} n={line_number} json={json}"
                );
            }
        }
    }
}
