//! Unified execution drivers: elastic work-stealing recursive walk, sorted walk,
//! and ordered explicit-operand search.

use std::fs;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::SystemTime;

use crate::budget;
use crate::scan::{push_name, Flush, Searcher};

use super::file_scan::{
    BinaryPolicy, FileOut, FileScanner, FileTarget, SearchCapabilities, SplitPolicy, CHUNK_MIN,
};
use super::ignore::{
    entry_kept, push_rules, read_dir_split, report_unreadable_ignore_files, seed_chain, Chain,
    Listed, Source, ENTRY_BYTES,
};
use super::loader::BudgetScope;
use super::output::{
    err_loop, err_msg, reach_err, stdin_name, write_err, SharedOut, SinkWriter, WorkerSink,
    SINK_FLUSH, STREAM_FLUSH,
};
use super::path::{
    descend, entry_kind, is_dir, join_child_into, listing_cap, lossy, match_path, metadata,
    os_bytes, read_dir, shown, Ancestors, Arena, Descent, DirTask, Path, Span,
};
use super::pool::{self, explicit_threads, max_threads, GroupHandle};
use super::{Mode, RunResult, Sort, WalkOpts};

// ────────────────────────────────────────────────────────────────────────────
// Walk granularity constants
// ────────────────────────────────────────────────────────────────────────────

const SERIAL_DIRS: usize = 4;
const SERIAL_TASKS: usize = 8;
const INLINE_FILES: usize = 32;
const FILE_BATCH: usize = 64;
const FILES_PER_THREAD: usize = 24;
const DIR_WORKERS: usize = 8;
const STREAM_ENTRIES_MIN: usize = 1024;
const STREAM_ENTRIES_MAX: usize = 16384;

fn stream_entries(cap: usize) -> usize {
    (cap / (ENTRY_BYTES * 8)).clamp(STREAM_ENTRIES_MIN, STREAM_ENTRIES_MAX)
}

// ────────────────────────────────────────────────────────────────────────────
// Shared reporting & streaming helpers
// ────────────────────────────────────────────────────────────────────────────

fn report_outcome(s: &Searcher, res: &mut RunResult, fo: FileOut) {
    if let Some(e) = fo.err {
        if !s.o.no_messages {
            write_err(&e);
        }
        res.error = true;
    }
    if fo.selected {
        res.selected = true;
    }
}

struct OperandOutWriter<'a> {
    out: &'a SharedOut,
    ctx_first: &'a mut bool,
}

impl Flush for OperandOutWriter<'_> {
    fn block(&mut self, bytes: &[u8]) {
        if !bytes.is_empty() {
            self.out.push(bytes, *self.ctx_first);
            *self.ctx_first = false;
        }
    }

    fn record(&mut self, body: &[u8], sep: u8) {
        let one = [sep];
        self.out.push_pieces(&[body, &one], *self.ctx_first);
        *self.ctx_first = false;
    }

    fn record_after(&mut self, head: &[u8], body: &[u8], sep: Option<u8>) {
        if head.is_empty() && sep.is_none() {
            if !body.is_empty() {
                self.out.push(body, *self.ctx_first);
                *self.ctx_first = false;
            }
            return;
        }
        let one = [sep.unwrap_or(0)];
        let sep_slice: &[u8] = if sep.is_some() { &one } else { &[] };
        self.out
            .push_pieces(&[head, body, sep_slice], *self.ctx_first);
        *self.ctx_first = false;
    }
}

// ────────────────────────────────────────────────────────────────────────────
// Explicit file operands (`run_files` / `scan_operands`)
// ────────────────────────────────────────────────────────────────────────────

/// Search explicit file operands in argument order.
pub fn run_files(s: &Searcher, files: &[Vec<u8>], show_name: bool, mmap_min: u64) -> RunResult {
    let caps = SearchCapabilities::of(s);
    let out = SharedOut::new(caps.heading_groups);
    scan_operands(s, &caps, files, show_name, mmap_min, &out, caps.ctx_sep)
}

fn operand_window(caps: &SearchCapabilities, files: &[Vec<u8>]) -> usize {
    let factor = caps.output_factor as u64;
    let largest = files
        .iter()
        .filter_map(|f| fs::metadata(match_path(f)).ok())
        .map(|m| m.len())
        .max()
        .unwrap_or(0);
    let map_window = if largest == 0 {
        max_threads()
    } else {
        (budget::map() / largest as usize).max(1)
    };
    budget::window(
        (largest.saturating_mul(factor)).min(usize::MAX as u64) as usize,
        max_threads(),
    )
    .min(map_window)
    .max(1)
}

fn scan_operand_streaming(
    scanner: &mut FileScanner,
    s: &Searcher,
    caps: &SearchCapabilities,
    path: &[u8],
    show_name: bool,
    split: SplitPolicy,
    budget_scope: BudgetScope,
    out: &SharedOut,
    ctx: bool,
    res: &mut RunResult,
) -> bool {
    let mut ctx_first = ctx;
    let mut writer = OperandOutWriter {
        out,
        ctx_first: &mut ctx_first,
    };
    let mut fo = scanner.scan_file(
        s,
        caps,
        path,
        show_name,
        split,
        budget_scope,
        FileTarget::Stream {
            flush: &mut writer,
            flush_at: STREAM_FLUSH,
        },
    );
    let stop = fo.stop;
    if let Some(b) = fo.take_bytes() {
        out.push(&b, ctx_first);
        scanner.recycle_out(b);
    }
    report_outcome(s, res, fo);
    !(stop || out.failed())
}

fn scan_small_operands_parallel(
    s: &Searcher,
    caps: &SearchCapabilities,
    files: &[Vec<u8>],
    show_name: bool,
    mmap_min: u64,
    out: &SharedOut,
    ctx: bool,
    res: &mut RunResult,
) -> bool {
    if files.is_empty() {
        return true;
    }
    let window = operand_window(caps, files);
    if files.len() == 1 || window <= 1 {
        let mut scanner = FileScanner::new(mmap_min, s.o.encoding, s.o.zip, BinaryPolicy::Notice);
        for f in files {
            if !scan_operand_streaming(
                &mut scanner,
                s,
                caps,
                f,
                show_name,
                SplitPolicy::Never,
                BudgetScope::PerWorker,
                out,
                ctx,
                res,
            ) {
                return false;
            }
        }
        return true;
    }
    let mut keep_going = true;
    pool::run_ordered_windowed(
        files.len(),
        max_threads(),
        window,
        || FileScanner::new(mmap_min, s.o.encoding, s.o.zip, BinaryPolicy::Notice),
        |scanner, idx| {
            scanner.scan_file(
                s,
                caps,
                &files[idx],
                show_name,
                SplitPolicy::Never,
                BudgetScope::PerWorker,
                FileTarget::Buffer,
            )
        },
        |_k, outs| {
            for mut fo in outs {
                if let Some(b) = fo.take_bytes() {
                    out.push_file(&b, ctx);
                }
                let stop = fo.stop;
                report_outcome(s, res, fo);
                if stop || out.failed() {
                    keep_going = false;
                    return None;
                }
            }
            Some(window)
        },
    );
    keep_going
}

fn scan_operands(
    s: &Searcher,
    caps: &SearchCapabilities,
    files: &[Vec<u8>],
    show_name: bool,
    mmap_min: u64,
    out: &SharedOut,
    ctx: bool,
) -> RunResult {
    let mut res = RunResult::default();
    if files.is_empty() {
        return res;
    }

    if s.o.quiet || files.len() == 1 {
        let mut scanner = FileScanner::new(mmap_min, s.o.encoding, s.o.zip, BinaryPolicy::Notice);
        let split = if files.len() == 1 && (caps.chunkable || caps.context_chunkable) {
            SplitPolicy::Always
        } else {
            SplitPolicy::Never
        };
        let scope = if files.len() == 1 {
            BudgetScope::WholeRun
        } else {
            BudgetScope::PerWorker
        };
        for f in files {
            if !scan_operand_streaming(
                &mut scanner,
                s,
                caps,
                f,
                show_name,
                split,
                scope,
                out,
                ctx,
                &mut res,
            ) {
                break;
            }
        }
        out.flush();
        return res;
    }

    // For multiple operands in chunkable, non-grouped modes: stream large files
    // (`>= CHUNK_MIN`) one at a time using intra-file parallel chunking instead
    // of holding multiple full-file mmaps and output buffers in memory at once.
    // Contiguous runs of smaller files are parallelized across files in order.
    if caps.chunkable && !caps.grouped_output {
        let mut scanner = FileScanner::new(mmap_min, s.o.encoding, s.o.zip, BinaryPolicy::Notice);
        let mut i = 0usize;
        while i < files.len() {
            let is_large = metadata(&files[i])
                .map(|m| m.is_file() && m.len() >= CHUNK_MIN as u64)
                .unwrap_or(false);
            if is_large {
                if !scan_operand_streaming(
                    &mut scanner,
                    s,
                    caps,
                    &files[i],
                    show_name,
                    SplitPolicy::Always,
                    BudgetScope::WholeRun,
                    out,
                    ctx,
                    &mut res,
                ) {
                    break;
                }
                i += 1;
            } else {
                let start = i;
                i += 1;
                while i < files.len() {
                    let large = metadata(&files[i])
                        .map(|m| m.is_file() && m.len() >= CHUNK_MIN as u64)
                        .unwrap_or(false);
                    if large {
                        break;
                    }
                    i += 1;
                }
                if !scan_small_operands_parallel(
                    s,
                    caps,
                    &files[start..i],
                    show_name,
                    mmap_min,
                    out,
                    ctx,
                    &mut res,
                ) {
                    break;
                }
            }
        }
        out.flush();
        return res;
    }

    scan_small_operands_parallel(s, caps, files, show_name, mmap_min, out, ctx, &mut res);
    out.flush();
    res
}

// ────────────────────────────────────────────────────────────────────────────
// Sorted & listed tree traversal (`--sort=...`, `--files`)
// ────────────────────────────────────────────────────────────────────────────

enum SortTask {
    Dir(DirTask),
    File(Path),
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum EntryOrder {
    Path,
    Fs,
}

pub(super) fn walk_order(
    starts: &[Vec<u8>],
    o: &WalkOpts,
    no_messages: bool,
    res: &mut RunResult,
    order: EntryOrder,
    on_file: &mut dyn FnMut(Path) -> bool,
) {
    for st in starts {
        if st.as_slice() == b"-" {
            if !on_file(Path::own(stdin_name())) {
                return;
            }
            continue;
        }
        match metadata(st) {
            Ok(md) if md.is_dir() => {}
            Ok(_) => {
                if !on_file(Path::own(st)) {
                    return;
                }
                continue;
            }
            Err(e) => {
                if !no_messages {
                    write_err(&reach_err(st, &e));
                }
                res.error = true;
                continue;
            }
        }
        let mut stack: Vec<SortTask> = vec![SortTask::Dir(DirTask {
            path: Path::own(st),
            chain: Arc::new(seed_chain(st, o)),
            depth: 0,
            ancestors: None,
        })];
        while let Some(next) = stack.pop() {
            let task = match next {
                SortTask::File(p) => {
                    if !on_file(p) {
                        return;
                    }
                    continue;
                }
                SortTask::Dir(t) => t,
            };
            let ancestors = match descend(&task.path, task.ancestors.as_ref(), o) {
                Descent::Into(ancestors) => ancestors,
                Descent::Loop { path, ancestor } => {
                    if !no_messages {
                        write_err(&err_loop(&path, &ancestor));
                    }
                    res.error = true;
                    continue;
                }
            };
            match read_dir_split(task.path.bytes(), &task.chain, task.depth, o, usize::MAX) {
                Ok(Listed::Split(listing)) => {
                    let mut entries: Vec<(Span, bool)> =
                        Vec::with_capacity(listing.files.len() + listing.dirs.len());
                    entries.extend(listing.files.iter().map(|(sp, _)| (*sp, false)));
                    entries.extend(listing.dirs.iter().map(|sp| (*sp, true)));
                    match order {
                        EntryOrder::Path => entries
                            .sort_by(|a, b| listing.arena.get(a.0).cmp(listing.arena.get(b.0))),
                        EntryOrder::Fs => entries.sort_by_key(|(span, _)| span.off),
                    }
                    for (span, is_dir) in entries.into_iter().rev() {
                        let path = Path {
                            arena: Arc::clone(&listing.arena),
                            span,
                        };
                        stack.push(if is_dir {
                            SortTask::Dir(DirTask {
                                path,
                                chain: Arc::clone(&listing.chain),
                                depth: task.depth + 1,
                                ancestors: ancestors.clone(),
                            })
                        } else {
                            SortTask::File(path)
                        });
                    }
                }
                Ok(Listed::Wide) => unreachable!("ordered pass sets no listing cap"),
                Err(e) => {
                    if !no_messages {
                        write_err(&err_msg(task.path.bytes(), e));
                    }
                    res.error = true;
                }
            }
        }
    }
}

pub(super) fn collect_files(
    starts: &[Vec<u8>],
    o: &WalkOpts,
    res: &mut RunResult,
    no_messages: bool,
) -> Vec<Path> {
    let mut files = Vec::new();
    walk_order(starts, o, no_messages, res, EntryOrder::Fs, &mut |p| {
        files.push(p);
        true
    });
    files
}

fn sort_files(files: &mut Vec<Path>, sort: Sort) {
    fn by(files: &mut Vec<Path>, stamp: impl Fn(&[u8]) -> Option<SystemTime>) {
        let mut keyed: Vec<(SystemTime, Path)> = std::mem::take(files)
            .into_iter()
            .map(|p| (stamp(p.bytes()).unwrap_or(SystemTime::UNIX_EPOCH), p))
            .collect();
        keyed.sort_by_key(|p| p.0);
        *files = keyed.into_iter().map(|(_, p)| p).collect();
    }

    match sort {
        Sort::None => {}
        Sort::Path => files.sort_by(|a, b| a.bytes().cmp(b.bytes())),
        Sort::Modified => by(files, |p| fs::metadata(lossy(p)).ok()?.modified().ok()),
        Sort::Accessed => by(files, |p| fs::metadata(lossy(p)).ok()?.accessed().ok()),
        Sort::Created => by(files, |p| fs::metadata(lossy(p)).ok()?.created().ok()),
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_ordered_file(
    s: &Searcher,
    caps: &SearchCapabilities,
    o: &WalkOpts,
    show_name: bool,
    scanner: &mut FileScanner,
    sink: &mut WorkerSink,
    out: &SharedOut,
    res: &mut RunResult,
    path: &[u8],
) -> bool {
    let display = shown(path, o);
    if o.mode == Mode::List {
        let mut fo = scanner.list(display, &s.o);
        if let Some(b) = fo.take_bytes() {
            out.push(&b, caps.ctx_sep);
            scanner.recycle_out(b);
        }
        let stop = fo.stop || out.failed();
        report_outcome(s, res, fo);
        return !stop;
    }

    let mut fo = if caps.grouped_output {
        let split = if caps.context_chunkable {
            SplitPolicy::Always
        } else {
            SplitPolicy::Never
        };
        scanner.scan_file(
            s,
            caps,
            display,
            show_name,
            split,
            BudgetScope::WholeRun,
            FileTarget::Buffer,
        )
    } else {
        let split = if caps.chunkable && !caps.verdict_only {
            SplitPolicy::Always
        } else {
            SplitPolicy::Never
        };
        let mut sw = SinkWriter { sink };
        scanner.scan_file(
            s,
            caps,
            display,
            show_name,
            split,
            BudgetScope::WholeRun,
            FileTarget::Stream {
                flush: &mut sw,
                flush_at: SINK_FLUSH,
            },
        )
    };

    if let Some(b) = fo.take_bytes() {
        if caps.grouped_output {
            out.push_file(&b, caps.ctx_sep);
        } else {
            sink.push(&b, None, false);
        }
        scanner.recycle_out(b);
    }
    let stop = fo.stop || out.failed() || sink.failed;
    report_outcome(s, res, fo);
    !stop
}

fn run_path_order(
    s: &Searcher,
    caps: &SearchCapabilities,
    starts: Vec<Vec<u8>>,
    show_name: bool,
    mmap_min: u64,
    o: &WalkOpts,
) -> RunResult {
    let mut walk_res = RunResult::default();
    let mut emit_res = RunResult::default();
    let mut scanner = FileScanner::new(mmap_min, s.o.encoding, s.o.zip, BinaryPolicy::Skip);
    let mut sink = WorkerSink::new(s.o.rec_sep);
    let out = SharedOut::new(caps.heading_groups);

    walk_order(
        &starts,
        o,
        s.o.no_messages,
        &mut walk_res,
        EntryOrder::Path,
        &mut |p| {
            emit_ordered_file(
                s,
                caps,
                o,
                show_name,
                &mut scanner,
                &mut sink,
                &out,
                &mut emit_res,
                p.bytes(),
            )
        },
    );
    sink.flush();
    out.flush();
    RunResult {
        selected: walk_res.selected || emit_res.selected,
        error: walk_res.error || emit_res.error,
    }
}

fn run_list(
    s: &Searcher,
    caps: &SearchCapabilities,
    starts: Vec<Vec<u8>>,
    mmap_min: u64,
    o: &WalkOpts,
) -> RunResult {
    if o.sort == Sort::Path {
        return run_path_order(s, caps, starts, false, mmap_min, o);
    }
    let mut res = RunResult::default();
    let mut files = collect_files(&starts, o, &mut res, s.o.no_messages);
    sort_files(&mut files, o.sort);
    res.selected = !files.is_empty();
    if s.o.quiet || files.is_empty() {
        return res;
    }
    let out = SharedOut::new(caps.heading_groups);
    let mut line = Vec::new();
    for p in &files {
        line.clear();
        push_name(&mut line, shown(p.bytes(), o), &s.o);
        out.push(&line, caps.ctx_sep);
    }
    out.flush();
    res
}

fn run_sorted(
    s: &Searcher,
    caps: &SearchCapabilities,
    starts: Vec<Vec<u8>>,
    show_name: bool,
    mmap_min: u64,
    o: &WalkOpts,
) -> RunResult {
    if o.sort == Sort::Path {
        return run_path_order(s, caps, starts, show_name, mmap_min, o);
    }
    let mut res = RunResult::default();
    let mut files = collect_files(&starts, o, &mut res, s.o.no_messages);
    sort_files(&mut files, o.sort);
    let mut scanner = FileScanner::new(mmap_min, s.o.encoding, s.o.zip, BinaryPolicy::Skip);
    let mut sink = WorkerSink::new(s.o.rec_sep);
    let out = SharedOut::new(caps.heading_groups);
    for p in &files {
        if !emit_ordered_file(
            s,
            caps,
            o,
            show_name,
            &mut scanner,
            &mut sink,
            &out,
            &mut res,
            p.bytes(),
        ) {
            break;
        }
    }
    sink.flush();
    out.flush();
    res
}

// ────────────────────────────────────────────────────────────────────────────
// Unified elastic recursive walk
// ────────────────────────────────────────────────────────────────────────────

struct DirStream {
    dir: Path,
    chain: Arc<Chain>,
    depth: usize,
    ancestors: Option<Arc<Ancestors>>,
    entries: fs::ReadDir,
}

struct FileBatch {
    arena: Arc<Arena>,
    paths: Vec<(Span, Option<u64>)>,
}

enum WalkTask {
    Dir(DirTask),
    Files(FileBatch),
    Rest(Box<DirStream>),
}

struct WorkerLocal {
    scanner: FileScanner,
    sink: WorkerSink,
}

impl WorkerLocal {
    fn new(s: &Searcher, mmap_min: u64) -> Self {
        WorkerLocal {
            scanner: FileScanner::new(mmap_min, s.o.encoding, s.o.zip, BinaryPolicy::Skip),
            sink: WorkerSink::new(s.o.rec_sep),
        }
    }
}

struct QueueInner {
    tasks: Vec<WalkTask>,
    rests: Vec<Box<DirStream>>,
    /// Queued + in-flight tasks. Zero means the walk is complete.
    pending: usize,
    /// Pool helper threads currently active in `walk_helper`.
    active_helpers: usize,
    /// True while the calling thread is parked on `caller_cv`.
    caller_waiting: bool,
}

/// Shared state for one recursive walk, scoped strictly to one `run_recursive` call.
struct WalkState {
    q: Mutex<QueueInner>,
    caller_cv: Condvar,
    selected: AtomicBool,
    error: AtomicBool,
    stop: AtomicBool,
    files_done: AtomicUsize,
    files_known: AtomicUsize,
    bytes_done: AtomicU64,
    out: SharedOut,
    caps: SearchCapabilities,
    no_messages: bool,
    /// Max total workers (calling thread + helpers) for this walk.
    worker_cap: usize,
}

impl WalkState {
    fn new(s: &Searcher, caps: SearchCapabilities, worker_cap: usize) -> Self {
        WalkState {
            q: Mutex::new(QueueInner {
                tasks: Vec::new(),
                rests: Vec::new(),
                pending: 0,
                active_helpers: 0,
                caller_waiting: false,
            }),
            caller_cv: Condvar::new(),
            selected: AtomicBool::new(false),
            error: AtomicBool::new(false),
            stop: AtomicBool::new(false),
            files_done: AtomicUsize::new(0),
            files_known: AtomicUsize::new(0),
            bytes_done: AtomicU64::new(0),
            out: SharedOut::new(caps.heading_groups),
            caps,
            no_messages: s.o.no_messages,
            worker_cap: worker_cap.max(1),
        }
    }

    #[inline]
    fn shared_out(&self) -> Option<&SharedOut> {
        self.caps.grouped_output.then_some(&self.out)
    }

    fn announce(&self, fo: &FileOut) {
        if fo.selected {
            self.selected.store(true, Ordering::Relaxed);
        }
        if fo.stop {
            self.stop.store(true, Ordering::Relaxed);
        }
        if let Some(e) = fo.err.as_ref() {
            if !self.no_messages {
                write_err(e);
            }
            self.error.store(true, Ordering::Relaxed);
        }
    }

    fn report_err(&self, msg: &[u8]) {
        if !self.no_messages {
            write_err(msg);
        }
        self.error.store(true, Ordering::Relaxed);
    }

    fn seed_parallel(&self, tasks: Vec<WalkTask>, rests: Vec<Box<DirStream>>) -> usize {
        let mut g = self.q.lock().unwrap_or_else(|e| e.into_inner());
        let total = tasks.len() + rests.len();
        g.tasks = tasks;
        g.rests = rests;
        g.pending = total;
        self.desired_additional_helpers(&g)
    }

    fn desired_additional_helpers(&self, g: &QueueInner) -> usize {
        let effective_cap = if explicit_threads().is_some() {
            self.worker_cap
        } else {
            self.worker_cap.min(budget::walk_threads(max_threads()))
        };
        let max_helpers = effective_cap.saturating_sub(1);
        if g.active_helpers >= max_helpers {
            return 0;
        }
        let queued = g.tasks.len() + g.rests.len();
        if queued == 0 {
            return 0;
        }
        let known = self.files_known.load(Ordering::Relaxed);
        let want_total = (known / FILES_PER_THREAD)
            .max(queued.min(DIR_WORKERS))
            .min(effective_cap);
        let want_helpers = want_total.saturating_sub(1).min(max_helpers);
        want_helpers.saturating_sub(g.active_helpers).min(queued)
    }

    /// Push newly discovered child tasks and optional wide-directory rest;
    /// returns how many additional pool helpers to wake.
    fn push_work(&self, children: Vec<WalkTask>, rest: Option<Box<DirStream>>) -> usize {
        let added = children.len() + usize::from(rest.is_some());
        if added == 0 {
            return 0;
        }
        let mut g = self.q.lock().unwrap_or_else(|e| e.into_inner());
        g.pending += added;
        g.tasks.extend(children);
        if let Some(r) = rest {
            g.rests.push(r);
        }
        let wake_caller = g.caller_waiting;
        let wake_helpers = self.desired_additional_helpers(&g);
        drop(g);
        if wake_caller {
            self.caller_cv.notify_one();
        }
        wake_helpers
    }

    /// Non-blocking pop for pool helpers. When the queue is momentarily dry,
    /// helpers exit cleanly back to `ElasticPool` so they can immediately assist
    /// any large straggler file being chunked!
    fn helper_enter_and_pop(&self) -> Option<WalkTask> {
        let mut g = self.q.lock().unwrap_or_else(|e| e.into_inner());
        if self.stop.load(Ordering::Relaxed) {
            return None;
        }
        let task = g
            .tasks
            .pop()
            .or_else(|| g.rests.pop().map(WalkTask::Rest))?;
        g.active_helpers += 1;
        Some(task)
    }

    /// Subsequent pop for an already-active helper; decrements `active_helpers`
    /// and returns `None` when the queue is dry so the thread returns to the pool.
    fn helper_pop_next(&self) -> Option<WalkTask> {
        let mut g = self.q.lock().unwrap_or_else(|e| e.into_inner());
        if !self.stop.load(Ordering::Relaxed) {
            if let Some(t) = g
                .tasks
                .pop()
                .or_else(|| g.rests.pop().map(WalkTask::Rest))
            {
                return Some(t);
            }
        }
        g.active_helpers -= 1;
        None
    }

    /// Pop for the calling thread: waits only when other workers still have
    /// `pending > 0` tasks in flight.
    fn caller_pop(&self) -> Option<WalkTask> {
        let mut g = self.q.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if self.stop.load(Ordering::Relaxed) {
                return None;
            }
            if let Some(t) = g
                .tasks
                .pop()
                .or_else(|| g.rests.pop().map(WalkTask::Rest))
            {
                return Some(t);
            }
            if g.pending == 0 {
                return None;
            }
            g.caller_waiting = true;
            g = self.caller_cv.wait(g).unwrap_or_else(|e| e.into_inner());
            g.caller_waiting = false;
        }
    }

    fn finish_one(&self) {
        let mut g = self.q.lock().unwrap_or_else(|e| e.into_inner());
        g.pending -= 1;
        let wake_caller = g.caller_waiting && (g.pending == 0 || !g.tasks.is_empty() || !g.rests.is_empty());
        drop(g);
        if wake_caller {
            self.caller_cv.notify_one();
        }
    }

    fn dominates_bytes(&self) -> u64 {
        let done = self.files_done.load(Ordering::Relaxed) as u64;
        if done == 0 {
            return 0;
        }
        let mean = self.bytes_done.load(Ordering::Relaxed) / done;
        if mean == 0 {
            return 0;
        }
        let rem = (self.files_known.load(Ordering::Relaxed) as u64)
            .saturating_sub(done)
            .max(1);
        (rem * mean) / self.worker_cap as u64
    }

    fn split_policy(&self, parallel: bool) -> SplitPolicy {
        if !parallel || !self.caps.chunkable || self.caps.grouped_output {
            return SplitPolicy::Never;
        }
        let known = self.files_known.load(Ordering::Relaxed);
        let done = self.files_done.load(Ordering::Relaxed);
        if known.saturating_sub(done) <= 4 * self.worker_cap {
            SplitPolicy::Always
        } else {
            SplitPolicy::IfLargerThan(self.dominates_bytes())
        }
    }
}

fn build_child_tasks(
    arena: &Arc<Arena>,
    chain: &Arc<Chain>,
    depth: usize,
    dirs: &[Span],
    files: &[(Span, Option<u64>)],
    ancestors: &Option<Arc<Ancestors>>,
) -> Vec<WalkTask> {
    let batches = files.len().div_ceil(FILE_BATCH);
    let mut tasks = Vec::with_capacity(dirs.len() + batches);
    for &span in dirs.iter().rev() {
        tasks.push(WalkTask::Dir(DirTask {
            path: Path {
                arena: Arc::clone(arena),
                span,
            },
            chain: Arc::clone(chain),
            depth,
            ancestors: ancestors.clone(),
        }));
    }
    let mut i = files.len();
    while i > 0 {
        let take = i.min(FILE_BATCH);
        tasks.push(WalkTask::Files(FileBatch {
            arena: Arc::clone(arena),
            paths: files[i - take..i].to_vec(),
        }));
        i -= take;
    }
    tasks
}

fn scan_file_batch(
    s: &Searcher,
    o: &WalkOpts,
    sh: &WalkState,
    show_name: bool,
    parallel: bool,
    local: &mut WorkerLocal,
    arena: &Arena,
    files: &[(Span, Option<u64>)],
) {
    // Fast batched path for `--files` (Mode::List): formats the whole batch in
    // one buffer and pushes once to the sink instead of per-file dispatch.
    if o.mode == Mode::List {
        if files.is_empty() {
            return;
        }
        sh.selected.store(true, Ordering::Relaxed);
        if s.o.quiet {
            sh.stop.store(true, Ordering::Relaxed);
            return;
        }
        local.scanner.out.clear();
        for &(span, _) in files {
            push_name(&mut local.scanner.out, shown(arena.get(span), o), &s.o);
        }
        local.sink.push(&local.scanner.out, sh.shared_out(), sh.caps.ctx_sep);
        local.scanner.out.clear();
        sh.files_done.fetch_add(files.len(), Ordering::Relaxed);
        if local.sink.failed {
            sh.stop.store(true, Ordering::Relaxed);
        }
        return;
    }

    let ctx_sep = sh.caps.ctx_sep;
    let shared_out = sh.shared_out();
    let mut batch_files = 0usize;
    let mut batch_bytes = 0u64;

    for &(span, len) in files {
        if sh.stop.load(Ordering::Relaxed) {
            break;
        }
        let path = shown(arena.get(span), o);
        local.scanner.loader.set_known(len);

        let mut fo = if sh.caps.grouped_output {
            local.scanner.scan_file(
                s,
                &sh.caps,
                path,
                show_name,
                SplitPolicy::Never,
                BudgetScope::PerWorker,
                FileTarget::Buffer,
            )
        } else {
            let split = sh.split_policy(parallel);
            let mut sw = SinkWriter {
                sink: &mut local.sink,
            };
            local.scanner.scan_file(
                s,
                &sh.caps,
                path,
                show_name,
                split,
                BudgetScope::PerWorker,
                FileTarget::Stream {
                    flush: &mut sw,
                    flush_at: SINK_FLUSH,
                },
            )
        };

        sh.announce(&fo);
        batch_files += 1;
        batch_bytes += local.scanner.last_input_bytes;

        if let Some(b) = fo.take_bytes() {
            local.sink.push(&b, shared_out, ctx_sep);
            local.scanner.recycle_out(b);
        }
        if local.sink.failed {
            sh.stop.store(true, Ordering::Relaxed);
            break;
        }
    }
    if batch_files > 0 {
        sh.files_done.fetch_add(batch_files, Ordering::Relaxed);
    }
    if batch_bytes > 0 {
        sh.bytes_done.fetch_add(batch_bytes, Ordering::Relaxed);
    }
}

fn step_wide_dir(
    sh: &WalkState,
    o: &WalkOpts,
    mut stream: Box<DirStream>,
) -> (Vec<WalkTask>, Option<Box<DirStream>>) {
    let mut arena = Arena::default();
    let mut dirs: Vec<Span> = Vec::new();
    let mut files: Vec<(Span, Option<u64>)> = Vec::new();
    let mut child: Vec<u8> = Vec::new();
    let mut more = false;
    let turn = stream_entries(listing_cap());
    let mut judged = 0usize;
    {
        let dir = stream.dir.bytes();
        for e in stream.entries.by_ref().flatten() {
            judged += 1;
            let ft = match e.file_type() {
                Ok(t) => t,
                Err(_) => continue,
            };
            if ft.is_symlink() && !o.follow {
                continue;
            }
            let name = os_bytes(e.file_name());
            child.clear();
            join_child_into(&mut child, dir, &name);
            let (is_dir, size) = entry_kind(&e, ft, &child, o);
            if entry_kept(&child, &name, is_dir, size.unwrap_or(0), &stream.chain, o) {
                let span = arena.push(&child);
                if is_dir {
                    dirs.push(span);
                } else {
                    files.push((span, size));
                }
            }
            if judged >= turn {
                more = true;
                break;
            }
        }
    }
    sh.files_known.fetch_add(files.len(), Ordering::Relaxed);
    arena.hold();
    let arena = Arc::new(arena);
    let tasks = build_child_tasks(
        &arena,
        &stream.chain,
        stream.depth + 1,
        &dirs,
        &files,
        &stream.ancestors,
    );
    let rest = if more { Some(stream) } else { None };
    (tasks, rest)
}

fn open_wide_dir(sh: &WalkState, o: &WalkOpts, task: DirTask) -> Option<Box<DirStream>> {
    let mut chain = Arc::clone(&task.chain);
    {
        let dir = task.path.bytes();
        let rules = Arc::make_mut(&mut chain);
        push_rules(rules, o, Source::GitIgnore, dir, dir.len(), Vec::new());
        push_rules(rules, o, Source::DotIgnore, dir, dir.len(), Vec::new());
    }
    match read_dir(task.path.bytes()) {
        Ok(entries) => Some(Box::new(DirStream {
            dir: task.path,
            chain,
            depth: task.depth,
            ancestors: task.ancestors,
            entries,
        })),
        Err(e) => {
            sh.report_err(&err_msg(task.path.bytes(), e));
            None
        }
    }
}

fn expand_dir(
    sh: &WalkState,
    o: &WalkOpts,
    task: DirTask,
) -> (
    Vec<WalkTask>,
    Option<(Arc<Arena>, Vec<(Span, Option<u64>)>)>,
    Option<Box<DirStream>>,
) {
    let ancestors = match descend(&task.path, task.ancestors.as_ref(), o) {
        Descent::Into(ancestors) => ancestors,
        Descent::Loop { path, ancestor } => {
            sh.report_err(&err_loop(&path, &ancestor));
            return (Vec::new(), None, None);
        }
    };
    match read_dir_split(task.path.bytes(), &task.chain, task.depth, o, listing_cap()) {
        Ok(Listed::Split(listing)) => {
            sh.files_known
                .fetch_add(listing.files.len(), Ordering::Relaxed);
            let (inline, rest_files) = if listing.files.len() <= INLINE_FILES {
                (Some((Arc::clone(&listing.arena), listing.files)), Vec::new())
            } else {
                (None, listing.files)
            };
            let tasks = build_child_tasks(
                &listing.arena,
                &listing.chain,
                task.depth + 1,
                &listing.dirs,
                &rest_files,
                &ancestors,
            );
            (tasks, inline, None)
        }
        Ok(Listed::Wide) => {
            let wide_task = DirTask {
                path: task.path,
                chain: task.chain,
                depth: task.depth,
                ancestors,
            };
            if let Some(stream) = open_wide_dir(sh, o, wide_task) {
                let (tasks, rest) = step_wide_dir(sh, o, stream);
                (tasks, None, rest)
            } else {
                (Vec::new(), None, None)
            }
        }
        Err(e) => {
            sh.report_err(&err_msg(task.path.bytes(), e));
            (Vec::new(), None, None)
        }
    }
}

fn execute_parallel_task(
    s: &Searcher,
    o: &WalkOpts,
    sh: &WalkState,
    show_name: bool,
    local: &mut WorkerLocal,
    handle: &GroupHandle<'_>,
    task: WalkTask,
) {
    budget::refresh_if_due();
    match task {
        WalkTask::Dir(d) => {
            let (children, inline, rest) = expand_dir(sh, o, d);
            let wake = sh.push_work(children, rest);
            if wake > 0 {
                handle.wake(wake);
            }
            if let Some((arena, files)) = inline {
                scan_file_batch(s, o, sh, show_name, true, local, &arena, &files);
            }
        }
        WalkTask::Files(batch) => {
            scan_file_batch(
                s,
                o,
                sh,
                show_name,
                true,
                local,
                &batch.arena,
                &batch.paths,
            );
        }
        WalkTask::Rest(stream) => {
            let (children, rest) = step_wide_dir(sh, o, stream);
            let wake = sh.push_work(children, rest);
            if wake > 0 {
                handle.wake(wake);
            }
        }
    }
    sh.finish_one();
}

pub fn run_recursive(
    s: &Searcher,
    starts: Vec<Vec<u8>>,
    show_name: bool,
    mmap_min: u64,
    o: WalkOpts,
) -> RunResult {
    report_unreadable_ignore_files(&o.ignore_files, s.o.no_messages);
    let caps = SearchCapabilities::of(s);

    if o.sort != Sort::None {
        return if o.mode == Mode::List {
            run_list(s, &caps, starts, mmap_min, &o)
        } else {
            run_sorted(s, &caps, starts, show_name, mmap_min, &o)
        };
    }

    let mut seeds: Vec<DirTask> = Vec::new();
    let mut files_first: Vec<Vec<u8>> = Vec::new();
    for st in &starts {
        if st.as_slice() == b"-" {
            files_first.push(stdin_name().to_vec());
            continue;
        }
        if is_dir(st) {
            seeds.push(DirTask {
                path: Path::own(st),
                chain: Arc::new(seed_chain(st, &o)),
                depth: 0,
                ancestors: None,
            });
        } else {
            files_first.push(st.clone());
        }
    }

    // Pure directory listing (`--files`) saturates VFS dcache around 8 threads;
    // normal recursive walks adapt concurrency to live memory pressure and host
    // CPU load. Explicit `-j` always wins.
    let worker_cap = if o.mode == Mode::List {
        explicit_threads().unwrap_or_else(|| budget::walk_threads(max_threads()).min(8))
    } else {
        explicit_threads().unwrap_or_else(|| budget::walk_threads(max_threads()))
    };
    let sh = WalkState::new(s, caps, worker_cap);

    if !files_first.is_empty() {
        if o.mode == Mode::List {
            let mut scanner = FileScanner::new(mmap_min, s.o.encoding, s.o.zip, BinaryPolicy::Skip);
            for f in &files_first {
                let reached = if f.as_slice() == stdin_name() {
                    Ok(())
                } else {
                    metadata(f).map(|_| ())
                };
                if let Err(e) = reached {
                    sh.report_err(&reach_err(f, &e));
                    continue;
                }
                let mut fo = scanner.list(shown(f, &o), &s.o);
                sh.announce(&fo);
                if let Some(b) = fo.take_bytes() {
                    sh.out.push(&b, caps.ctx_sep);
                    scanner.recycle_out(b);
                }
            }
        } else {
            let res = scan_operands(
                s,
                &caps,
                &files_first,
                show_name,
                mmap_min,
                &sh.out,
                caps.ctx_sep,
            );
            if res.selected {
                sh.selected.store(true, Ordering::Relaxed);
            }
            if res.error {
                sh.error.store(true, Ordering::Relaxed);
            }
        }
    }

    if seeds.is_empty() || sh.stop.load(Ordering::Relaxed) {
        sh.out.flush();
        return RunResult {
            selected: sh.selected.load(Ordering::Relaxed),
            error: sh.error.load(Ordering::Relaxed),
        };
    }

    // Ordered serial prologue on the calling thread:
    // - serves `| head` and `-q` in traversal order before starting helpers;
    // - completes small trees or `-j 1` runs with zero helper threads spawned.
    let mut local_tasks: Vec<WalkTask> = seeds.into_iter().rev().map(WalkTask::Dir).collect();
    let mut local_rests: Vec<Box<DirStream>> = Vec::new();
    let mut caller_local = WorkerLocal::new(s, mmap_min);
    let mut steps = 0usize;

    loop {
        if sh.stop.load(Ordering::Relaxed) {
            break;
        }
        if worker_cap > 1
            && steps >= SERIAL_DIRS
            && (caller_local.sink.wrote() || sh.out.printed() || steps >= SERIAL_TASKS)
        {
            break;
        }
        let next = local_tasks
            .pop()
            .or_else(|| local_rests.pop().map(WalkTask::Rest));
        let Some(task) = next else { break };
        match task {
            WalkTask::Dir(d) => {
                let (children, inline, rest) = expand_dir(&sh, &o, d);
                if let Some(stream) = rest {
                    local_rests.push(stream);
                }
                local_tasks.extend(children);
                if let Some((arena, files)) = inline {
                    scan_file_batch(
                        s,
                        &o,
                        &sh,
                        show_name,
                        false,
                        &mut caller_local,
                        &arena,
                        &files,
                    );
                }
            }
            WalkTask::Files(batch) => {
                scan_file_batch(
                    s,
                    &o,
                    &sh,
                    show_name,
                    false,
                    &mut caller_local,
                    &batch.arena,
                    &batch.paths,
                );
            }
            WalkTask::Rest(stream) => {
                let (children, rest) = step_wide_dir(&sh, &o, stream);
                if let Some(more) = rest {
                    local_rests.push(more);
                }
                local_tasks.extend(children);
            }
        }
        steps += 1;
    }

    if (!local_tasks.is_empty() || !local_rests.is_empty())
        && !sh.stop.load(Ordering::Relaxed)
        && worker_cap > 1
    {
        let initial_helpers = sh.seed_parallel(local_tasks, local_rests);
        pool::run_dynamic(
            initial_helpers,
            |handle| {
                while let Some(task) = sh.caller_pop() {
                    execute_parallel_task(s, &o, &sh, show_name, &mut caller_local, &handle, task);
                }
                caller_local.sink.flush();
            },
            |handle| {
                let Some(first) = sh.helper_enter_and_pop() else {
                    return;
                };
                let mut local = WorkerLocal::new(s, mmap_min);
                execute_parallel_task(s, &o, &sh, show_name, &mut local, &handle, first);
                while let Some(task) = sh.helper_pop_next() {
                    execute_parallel_task(s, &o, &sh, show_name, &mut local, &handle, task);
                }
                local.sink.flush();
            },
        );
    } else {
        caller_local.sink.flush();
    }

    sh.out.flush();
    RunResult {
        selected: sh.selected.load(Ordering::Relaxed),
        error: sh.error.load(Ordering::Relaxed),
    }
}
