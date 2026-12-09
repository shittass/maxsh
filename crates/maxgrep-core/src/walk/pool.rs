//! Single unified elastic work-stealing thread pool and bounded parallel primitives.
//!
//! Design goals:
//! 1. **Zero unused thread startup**: helper OS threads are spawned lazily up to
//!    the concurrency a call actually needs (never past `max_threads() - 1`,
//!    since the calling thread itself always participates as worker 0).
//! 2. **Zero nested oversubscription**: recursive walks, multi-operand scans,
//!    large-file chunking, parallel verdicts, and parallel literal summaries all
//!    share this single pool. Idle walk workers immediately return to the pool
//!    and help drain large straggler chunks.
//! 3. **Minimal memory footprint**: 1 MiB helper stacks and zero Rayon global
//!    pool overhead; serial/early-exit runs spawn 0 threads.

use std::collections::VecDeque;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

/// Explicit `-j/--threads` cap, or 0 to auto-detect available parallelism.
static MAX_THREADS: AtomicUsize = AtomicUsize::new(0);

/// Cached hardware parallelism (`available_parallelism()` reads cgroup files on
/// Linux, so querying it repeatedly inside hot loops would serialize workers).
static HW_THREADS: OnceLock<usize> = OnceLock::new();

/// Single process-wide elastic pool.
static POOL: OnceLock<ElasticPool> = OnceLock::new();

/// Fix the maximum parallelism for this run (before the first parallel entry).
pub fn set_max_threads(n: usize) {
    MAX_THREADS.store(n.max(1), Ordering::Relaxed);
}

/// Reset explicit `-j/--threads` cap back to auto-detect (called at the start
/// of every embedded/direct invocation so a prior `-j 1` never leaks).
pub fn reset_max_threads() {
    MAX_THREADS.store(0, Ordering::Relaxed);
}

/// Compatibility alias for `set_max_threads`.
pub fn request_pool_size(n: usize) {
    set_max_threads(n);
}

/// Explicitly requested thread count, if `-j/--threads` was set.
#[inline]
pub(super) fn explicit_threads() -> Option<usize> {
    match MAX_THREADS.load(Ordering::Relaxed) {
        0 => None,
        n => Some(n),
    }
}

/// Effective maximum thread count for this run.
#[inline]
pub fn max_threads() -> usize {
    if let Some(n) = explicit_threads() {
        return n;
    }
    *HW_THREADS.get_or_init(|| {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
    })
}

// ────────────────────────────────────────────────────────────────────────────
// Elastic daemon helper pool (pure std, zero oversubscription)
// ────────────────────────────────────────────────────────────────────────────

struct GroupState {
    running: usize,
    closed: bool,
}

/// Scoped cooperative work group shared between the calling thread and pool helpers.
struct Group {
    /// Erased pointer to `&'a (dyn Fn() + Sync)`.
    ///
    /// SAFETY: Helpers only dereference `func` while `closed == false` and after
    /// incrementing `running` under `mu`. `GroupGuard::drop` sets `closed = true`
    /// and waits until `running == 0` before the caller's stack frame exits.
    func: *const (dyn Fn() + Sync),
    mu: Mutex<GroupState>,
    done: Condvar,
}

unsafe impl Send for Group {}
unsafe impl Sync for Group {}

struct GroupGuard<'a>(&'a Group);

impl Drop for GroupGuard<'_> {
    fn drop(&mut self) {
        let mut g = self.0.mu.lock().unwrap_or_else(|e| e.into_inner());
        g.closed = true;
        while g.running > 0 {
            g = self.0.done.wait(g).unwrap_or_else(|e| e.into_inner());
        }
    }
}

struct PoolQueue {
    tickets: VecDeque<Arc<Group>>,
    waiting: usize,
    spawned: usize,
}

struct ElasticPool {
    mu: Mutex<PoolQueue>,
    cv: Condvar,
}

impl ElasticPool {
    fn new() -> Self {
        ElasticPool {
            mu: Mutex::new(PoolQueue {
                tickets: VecDeque::new(),
                waiting: 0,
                spawned: 0,
            }),
            cv: Condvar::new(),
        }
    }

    fn helper_loop(&'static self) {
        loop {
            let group = {
                let mut q = self.mu.lock().unwrap_or_else(|e| e.into_inner());
                loop {
                    if let Some(t) = q.tickets.pop_front() {
                        break t;
                    }
                    q.waiting += 1;
                    q = self.cv.wait(q).unwrap_or_else(|e| e.into_inner());
                    q.waiting -= 1;
                }
            };
            run_ticket(&group);
        }
    }

    /// Submit `helpers` cooperative tickets for `group`, spawning new helper OS
    /// threads lazily only up to `max_threads() - 1`.
    fn submit(&'static self, group: &Arc<Group>, helpers: usize) {
        if helpers == 0 {
            return;
        }
        let max_helpers = max_threads().saturating_sub(1);
        let want = helpers.min(max_helpers);
        if want == 0 {
            return;
        }

        let (to_spawn, to_wake) = {
            let mut q = self.mu.lock().unwrap_or_else(|e| e.into_inner());
            for _ in 0..want {
                q.tickets.push_back(Arc::clone(group));
            }
            let wake = want.min(q.waiting);
            let deficit = want.saturating_sub(q.waiting);
            let room = max_helpers.saturating_sub(q.spawned);
            let spawn = deficit.min(room);
            q.spawned += spawn;
            (spawn, wake)
        };

        for _ in 0..to_wake {
            self.cv.notify_one();
        }
        for _ in 0..to_spawn {
            let _ = std::thread::Builder::new()
                .stack_size(1 << 20)
                .spawn(move || self.helper_loop());
        }
    }

    /// Wake up to `n` additional helpers for an already-open group (used by
    /// dynamic tree walks when newly discovered directories expand work).
    fn wake_more(&'static self, group: &Arc<Group>, n: usize) {
        self.submit(group, n);
    }
}

fn pool() -> &'static ElasticPool {
    POOL.get_or_init(ElasticPool::new)
}

fn run_ticket(group: &Group) {
    {
        let mut g = group.mu.lock().unwrap_or_else(|e| e.into_inner());
        if g.closed {
            return;
        }
        g.running += 1;
    }
    // SAFETY: `g.closed` was false and `g.running` is > 0, so the owning
    // `GroupGuard` cannot return until we decrement `g.running` below.
    let f: &(dyn Fn() + Sync) = unsafe { &*group.func };
    let _ = catch_unwind(AssertUnwindSafe(f));
    let mut g = group.mu.lock().unwrap_or_else(|e| e.into_inner());
    g.running -= 1;
    if g.closed && g.running == 0 {
        group.done.notify_one();
    }
}

/// Handle passed to a dynamic cooperative group so participants can lazily wake
/// additional helpers as new work is discovered.
pub(super) struct GroupHandle<'a> {
    group: &'a Arc<Group>,
}

impl GroupHandle<'_> {
    #[inline]
    pub(super) fn wake(&self, helpers: usize) {
        pool().wake_more(self.group, helpers);
    }
}

/// Run `f` across up to `workers` threads (calling thread + up to `workers - 1`
/// pool helpers). The calling thread starts immediately without waiting for
/// helper threads to boot, and never deadlocks even if all pool helpers are
/// busy in an outer task.
pub fn run_bounded<F>(workers: usize, f: F)
where
    F: Fn() + Sync,
{
    let w = workers.min(max_threads()).max(1);
    if w <= 1 {
        f();
        return;
    }
    let dyn_ref: &(dyn Fn() + Sync) = &f;
    // SAFETY: Lifetime erased only for storage in `Group`; `GroupGuard` ensures
    // all helpers exit before `f` goes out of scope.
    let func: *const (dyn Fn() + Sync) =
        unsafe { std::mem::transmute::<&(dyn Fn() + Sync), *const (dyn Fn() + Sync + 'static)>(dyn_ref) };
    let group = Arc::new(Group {
        func,
        mu: Mutex::new(GroupState {
            running: 0,
            closed: false,
        }),
        done: Condvar::new(),
    });
    let _guard = GroupGuard(&group);
    pool().submit(&group, w - 1);
    f();
}

/// Run a dynamic cooperative group where the calling thread executes `caller`
/// (allowing it to reuse pre-warmed state) while pool helpers execute `helper`.
/// Both receive a `GroupHandle` to wake more helpers as work grows.
pub(super) fn run_dynamic<C, H>(initial_helpers: usize, caller: C, helper: H)
where
    C: FnOnce(GroupHandle<'_>),
    H: Fn(GroupHandle<'_>) + Sync,
{
    let max_helpers = max_threads().saturating_sub(1);
    if max_helpers == 0 {
        // Zero-overhead serial path when `-j 1`.
        let noop = || {};
        let dyn_ref: &(dyn Fn() + Sync) = &noop;
        let func: *const (dyn Fn() + Sync) =
            unsafe { std::mem::transmute::<&(dyn Fn() + Sync), *const (dyn Fn() + Sync + 'static)>(dyn_ref) };
        let group = Arc::new(Group {
            func,
            mu: Mutex::new(GroupState {
                running: 0,
                closed: false,
            }),
            done: Condvar::new(),
        });
        caller(GroupHandle { group: &group });
        return;
    }

    // Store group pointer inside a OnceLock so helpers can reconstruct a GroupHandle.
    let slot: OnceLock<Arc<Group>> = OnceLock::new();
    let helper_fn = || {
        if let Some(g) = slot.get() {
            helper(GroupHandle { group: g });
        }
    };
    let dyn_ref: &(dyn Fn() + Sync) = &helper_fn;
    let func: *const (dyn Fn() + Sync) =
        unsafe { std::mem::transmute::<&(dyn Fn() + Sync), *const (dyn Fn() + Sync + 'static)>(dyn_ref) };
    let group = Arc::new(Group {
        func,
        mu: Mutex::new(GroupState {
            running: 0,
            closed: false,
        }),
        done: Condvar::new(),
    });
    let _ = slot.set(Arc::clone(&group));
    let _guard = GroupGuard(&group);
    if initial_helpers > 0 {
        pool().submit(&group, initial_helpers.min(max_helpers));
    }
    caller(GroupHandle { group: &group });
}

/// Parallel `any` over `0..n` with bounded concurrency `workers` and immediate
/// atomic cancellation once any item returns `true`.
pub fn parallel_any<F>(n: usize, workers: usize, pred: F) -> bool
where
    F: Fn(usize) -> bool + Sync,
{
    if n == 0 {
        return false;
    }
    let w = workers.min(n).min(max_threads()).max(1);
    if w <= 1 {
        return (0..n).any(pred);
    }
    let next = AtomicUsize::new(0);
    let found = AtomicBool::new(false);
    run_bounded(w, || {
        while !found.load(Ordering::Relaxed) {
            let i = next.fetch_add(1, Ordering::Relaxed);
            if i >= n {
                break;
            }
            if pred(i) {
                found.store(true, Ordering::Relaxed);
                break;
            }
        }
    });
    found.load(Ordering::Relaxed)
}

/// Bounded-memory ordered parallel execution over `0..n`.
///
/// Items are evaluated in windows of at most `window` items using at most
/// `workers` concurrent threads from the unified elastic pool. After each
/// window `k..end` finishes, `on_window` receives `(k, ordered_items)` in strict
/// index order and returns `Some(next_window)` to continue or `None` to stop.
pub fn run_ordered_windowed<S, T, Init, Work, OnWindow>(
    n: usize,
    workers: usize,
    initial_window: usize,
    init: Init,
    work: Work,
    mut on_window: OnWindow,
) where
    T: Send,
    Init: Fn() -> S + Sync,
    Work: Fn(&mut S, usize) -> T + Sync,
    OnWindow: FnMut(usize, Vec<T>) -> Option<usize>,
{
    if n == 0 {
        return;
    }
    let mut window = initial_window.max(1);
    let mut k = 0usize;
    let mut serial_state: Option<S> = None;

    while k < n {
        let end = (k + window).min(n);
        let len = end - k;
        let w = workers.min(len).min(max_threads()).max(1);

        let items: Vec<T> = if w <= 1 {
            let st = serial_state.get_or_insert_with(&init);
            (k..end).map(|j| work(st, j)).collect()
        } else {
            let next = AtomicUsize::new(k);
            let slots: Vec<Mutex<Option<T>>> = (0..len).map(|_| Mutex::new(None)).collect();
            run_bounded(w, || {
                let mut st = init();
                loop {
                    let j = next.fetch_add(1, Ordering::Relaxed);
                    if j >= end {
                        break;
                    }
                    let val = work(&mut st, j);
                    *slots[j - k].lock().unwrap_or_else(|e| e.into_inner()) = Some(val);
                }
            });
            slots
                .into_iter()
                .filter_map(|m| m.into_inner().unwrap_or_else(|e| e.into_inner()))
                .collect()
        };

        match on_window(k, items) {
            Some(next_win) => window = next_win.max(1),
            None => return,
        }
        k = end;
    }
}

/// Single-launch bounded sliding-window ordered parallel execution over `0..n`.
///
/// Unlike `run_ordered_windowed`, this enters the elastic pool **once** for the
/// entire range (eliminating inter-window barrier joins, straggler bubbles, and
/// repeated thread wakeups). Up to `max_in_flight` completed-or-claimed items
/// sit in the ring at once; the calling thread overlaps ordered `on_item` I/O
/// emission with helper threads scanning subsequent chunks, and also helps scan
/// whenever `next_emit` is not yet ready (preventing deadlock even if 0 helpers
/// are free).
pub fn run_ordered_pipelined<S, T, Init, Work, OnItem>(
    n: usize,
    workers: usize,
    max_in_flight: usize,
    init: Init,
    work: Work,
    mut on_item: OnItem,
) where
    T: Send,
    Init: Fn() -> S + Sync,
    Work: Fn(&mut S, usize) -> T + Sync,
    OnItem: FnMut(usize, T) -> bool,
{
    if n == 0 {
        return;
    }
    let w = workers.min(n).min(max_threads()).max(1);
    let cap = max_in_flight.max(1).min(n);
    if w <= 1 || cap == 1 {
        let mut st = init();
        for j in 0..n {
            if !on_item(j, work(&mut st, j)) {
                return;
            }
        }
        return;
    }

    struct Ring<T> {
        slots: Vec<Option<T>>,
        next_claim: usize,
        next_emit: usize,
        waiters_free: usize,
        caller_waiting: bool,
        stop: bool,
    }

    struct Pipe<T> {
        mu: Mutex<Ring<T>>,
        slot_ready: Condvar,
        slot_free: Condvar,
    }

    struct AbortOnPanic<'a, T>(&'a Pipe<T>, bool);
    impl<T> Drop for AbortOnPanic<'_, T> {
        fn drop(&mut self) {
            if self.1 {
                let mut g = self.0.mu.lock().unwrap_or_else(|e| e.into_inner());
                g.stop = true;
                self.0.slot_ready.notify_all();
                self.0.slot_free.notify_all();
            }
        }
    }

    let pipe = Pipe {
        mu: Mutex::new(Ring {
            slots: (0..cap).map(|_| None).collect(),
            next_claim: 0,
            next_emit: 0,
            waiters_free: 0,
            caller_waiting: false,
            stop: false,
        }),
        slot_ready: Condvar::new(),
        slot_free: Condvar::new(),
    };

    let helper_fn = || {
        let mut guard = AbortOnPanic(&pipe, true);
        let mut local = init();
        loop {
            let j = {
                let mut g = pipe.mu.lock().unwrap_or_else(|e| e.into_inner());
                loop {
                    if g.stop || g.next_claim >= n {
                        guard.1 = false;
                        return;
                    }
                    if g.next_claim < g.next_emit + cap {
                        let idx = g.next_claim;
                        g.next_claim += 1;
                        break idx;
                    }
                    g.waiters_free += 1;
                    g = pipe.slot_free.wait(g).unwrap_or_else(|e| e.into_inner());
                    g.waiters_free -= 1;
                }
            };
            let val = work(&mut local, j);
            let mut g = pipe.mu.lock().unwrap_or_else(|e| e.into_inner());
            g.slots[j % cap] = Some(val);
            if g.caller_waiting && j == g.next_emit {
                pipe.slot_ready.notify_one();
            }
        }
    };

    // Launch `w - 1` helpers on the unified pool while the calling thread drives
    // ordered emission and cooperatively scans whenever the head slot is pending.
    let dyn_ref: &(dyn Fn() + Sync) = &helper_fn;
    let func: *const (dyn Fn() + Sync) = unsafe {
        std::mem::transmute::<&(dyn Fn() + Sync), *const (dyn Fn() + Sync + 'static)>(dyn_ref)
    };
    let group = Arc::new(Group {
        func,
        mu: Mutex::new(GroupState {
            running: 0,
            closed: false,
        }),
        done: Condvar::new(),
    });
    let _group_guard = GroupGuard(&group);
    pool().submit(&group, w - 1);

    let mut caller_local: Option<S> = None;
    loop {
        enum Action<T> {
            Emit(usize, T),
            Scan(usize),
            Done,
        }
        let action = {
            let mut g = pipe.mu.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                if g.stop || g.next_emit >= n {
                    break Action::Done;
                }
                let head = g.next_emit % cap;
                if let Some(val) = g.slots[head].take() {
                    let idx = g.next_emit;
                    g.next_emit += 1;
                    if g.waiters_free > 0 {
                        pipe.slot_free.notify_one();
                    }
                    break Action::Emit(idx, val);
                }
                if g.next_claim < n && g.next_claim < g.next_emit + cap {
                    let idx = g.next_claim;
                    g.next_claim += 1;
                    break Action::Scan(idx);
                }
                g.caller_waiting = true;
                g = pipe.slot_ready.wait(g).unwrap_or_else(|e| e.into_inner());
                g.caller_waiting = false;
            }
        };
        match action {
            Action::Emit(idx, val) => {
                if !on_item(idx, val) {
                    let mut g = pipe.mu.lock().unwrap_or_else(|e| e.into_inner());
                    g.stop = true;
                    pipe.slot_free.notify_all();
                    break;
                }
            }
            Action::Scan(j) => {
                let st = caller_local.get_or_insert_with(&init);
                let val = work(st, j);
                let mut g = pipe.mu.lock().unwrap_or_else(|e| e.into_inner());
                g.slots[j % cap] = Some(val);
            }
            Action::Done => break,
        }
    }
    // Wake any helpers parked on `slot_free` before `GroupGuard::drop` joins them.
    {
        let mut g = pipe.mu.lock().unwrap_or_else(|e| e.into_inner());
        g.stop = true;
        pipe.slot_free.notify_all();
    }
}
