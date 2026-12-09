//! How much memory a run may spend, and where that number came from.
//!
//! A run's memory is two tiers, and a limit does something different to each.
//! A live file mapping is clean and the kernel can drop it, so a limit it
//! exceeds costs throughput — the pages are read again. Anonymous memory is the
//! heap, and a limit it exceeds kills the process. So the budget is resolved as
//! two numbers, and the heap is the one the run's own allocations are sized
//! against.
//!
//! The ceiling is discovered rather than configured, from the tightest source
//! that exists, and only a fraction of it is offered: a run that offers itself
//! all of the free memory leaves nothing for the page cache it is reading
//! through, and a run inside a shared cgroup is not the only tenant. An explicit
//! `--buffer-hint` overrides the discovery, which is what a deployment that knows
//! better than the machine does uses.
//!
//! What the budget is *for* is buying acceleration, not capping it. Measured on
//! this host, the analyzer a dense pattern builds costs about 260 KiB and a
//! whole run's heap is 5.1 MiB whatever the input is, so the analyzer is always
//! affordable at its best setting. What scales with the budget is how much
//! output a run keeps in flight — the window of chunks being emitted in order,
//! and the operands being searched at once. Those saturate: on a 24-core machine
//! the window is at most one chunk per core, so a few hundred MiB is the point
//! past which a larger budget buys nothing.

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicU8, Ordering};
use std::sync::OnceLock;
use std::time::Instant;

/// Smallest heap a run is given. Below this the flat table, the step table and
/// one output block do not fit comfortably, and the run has nothing to allocate
/// from anyway.
const MIN_HEAP: u64 = 16 << 20;

/// Largest heap a run is given, however much the machine has.
///
/// Past this the budget buys nothing measurable: the analyzer is a few hundred
/// KiB at any setting, and the in-flight output is one chunk per core, which on
/// this host is 24 x 4 MiB. The ceiling exists so a machine with a terabyte of
/// RAM does not offer a run half of it.
const MAX_HEAP: u64 = 512 << 20;

/// Share of the ceiling offered when the ceiling is the run's own container or
/// address-space limit: the run is the only tenant, so most of it is available.
const SHARE_OWN_NUM: u64 = 3;
const SHARE_OWN_DEN: u64 = 4;

/// Share offered when the ceiling is the machine's free memory, which other
/// processes are also using.
const SHARE_FREE_NUM: u64 = 1;
const SHARE_FREE_DEN: u64 = 2;

/// Minimum interval between mid-run OS memory/PSI re-samples on long searches.
/// Fast runs (< 250 ms) pay zero refresh syscalls.
const REFRESH_INTERVAL_MS: u64 = 250;

/// Coarse system memory pressure level derived from budget headroom,
/// `MemAvailable / MemTotal`, and Linux PSI (`/proc/pressure/memory`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
#[repr(u8)]
pub enum Pressure {
    /// Abundant memory headroom; full parallelism, mmap, and readahead enabled.
    Relaxed = 0,
    /// Moderate headroom; trim aggressive readahead and cap mapping share.
    Moderate = 1,
    /// Tight memory or active kernel reclaim; shrink buffers, workers, and mmap ceiling.
    High = 2,
    /// Severe memory pressure or tight container ceiling; stream large files in
    /// small bounded windows and minimize worker scratch + concurrency.
    Critical = 3,
}

impl Pressure {
    #[inline]
    fn from_u8(v: u8) -> Self {
        match v {
            0 => Pressure::Relaxed,
            1 => Pressure::Moderate,
            2 => Pressure::High,
            _ => Pressure::Critical,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Pressure::Relaxed => "relaxed",
            Pressure::Moderate => "moderate",
            Pressure::High => "high",
            Pressure::Critical => "critical",
        }
    }
}

/// Where the ceiling came from. Reported, because a budget that surprises
/// someone has to be explainable.
///
/// Every variant is named on every platform, because the name is what the report
/// prints, but only the ones a platform can resolve are ever built there.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Source {
    /// `--buffer-hint` on the command line, which is also what the spelling it
    /// had before 0.1.3, `--mem-budget`, sets.
    Flag,
    /// The cgroup's own `memory.max` / `memory.high`, less what it is already
    /// using.
    Cgroup2,
    /// The cgroup v1 limit, less what it is already using.
    Cgroup1,
    /// `RLIMIT_AS`, the process's address-space limit.
    AddressSpace,
    /// `MemAvailable`, what the machine could hand out without swapping.
    Available,
    /// `MemTotal`, when nothing narrower exists.
    Total,
}

impl Source {
    /// The name `--stats` prints for this source.
    pub fn name(self) -> &'static str {
        match self {
            Source::Flag => "--buffer-hint",
            Source::Cgroup2 => "cgroup v2 memory.max",
            Source::Cgroup1 => "cgroup v1 limit_in_bytes",
            Source::AddressSpace => "RLIMIT_AS",
            // The same quantity on each platform, under its own name.
            Source::Available => {
                if cfg!(windows) {
                    "available physical memory"
                } else {
                    "MemAvailable"
                }
            }
            Source::Total => "MemTotal",
        }
    }
}

/// What a run resolved: the ceiling found, what it offers, and from where.
pub struct Budget {
    /// The ceiling the source reported, before the share was taken.
    pub limit: u64,
    /// Bytes of anonymous memory the run may hold.
    pub heap: u64,
    /// Bytes of live file mapping the run may hold. Mappings are evictable, so
    /// this bounds how much of the machine's page cache a run pins, not whether
    /// it survives.
    pub map: u64,
    pub source: Source,
    /// Resolved memory pressure tier governing adaptive concurrency, scratch
    /// retention, readahead, and mmap-vs-streaming decisions.
    pub pressure: Pressure,
    /// Instantaneous background runnable thread count observed at resolution
    /// (excluding the calling thread; 0 when unavailable or idle).
    pub bg_runnable: u32,
}

impl Budget {
    /// The share of `limit` this source is allowed to offer.
    fn share(source: Source) -> (u64, u64) {
        match source {
            // The explicit flag and the container's own limits are the run's to
            // spend; free memory on a machine is not.
            Source::Flag | Source::Cgroup2 | Source::Cgroup1 | Source::AddressSpace => {
                (SHARE_OWN_NUM, SHARE_OWN_DEN)
            }
            Source::Available | Source::Total => (SHARE_FREE_NUM, SHARE_FREE_DEN),
        }
    }
}

/// Classify system memory pressure from resolved heap budget, available RAM
/// percentage (`0..=100`), and Linux PSI 10-second stall averages (× 100).
pub(crate) fn classify_pressure(
    heap: u64,
    avail_pct: u32,
    psi_some_x100: u32,
    psi_full_x100: u32,
) -> Pressure {
    if heap <= (24 << 20) || avail_pct < 8 || psi_full_x100 >= 500 || psi_some_x100 >= 2500 {
        Pressure::Critical
    } else if heap <= (64 << 20) || avail_pct < 15 || psi_some_x100 >= 500 {
        Pressure::High
    } else if heap <= (128 << 20) || avail_pct < 30 || psi_some_x100 >= 100 {
        Pressure::Moderate
    } else {
        Pressure::Relaxed
    }
}

/// Resolve the budget: the explicit value when given, otherwise the tightest
/// ceiling this machine exposes.
///
/// The sources are tried narrowest first. A cgroup limit is what a container
/// actually dies against, so it outranks the machine's free memory; an
/// address-space limit outranks it too, being the kernel's own bound on this
/// process. `MemAvailable` is the last narrow source, and `MemTotal` the
/// fallback that always exists.
pub fn resolve(explicit: Option<u64>) -> Budget {
    let host_mem = host_memory_snapshot();
    let found = explicit
        .map(|v| (v, Source::Flag))
        .or_else(cgroup_v2)
        .or_else(cgroup_v1)
        .or_else(address_space)
        .or_else(|| host_mem.avail.map(|v| (v, Source::Available)))
        .unwrap_or((host_mem.total.unwrap_or(1 << 30), Source::Total));
    let (limit, source) = found;
    let (num, den) = Budget::share(source);
    let offered = limit / den * num;
    // A cgroup whose `current` has already passed its ceiling — routine with
    // `memory.high`, which throttles rather than kills — resolves to zero, and
    // zero means "no limit" to every consumer. The floor below keeps the
    // tightest source from yielding the loosest run instead: a squeezed
    // container gets the minimum budget, never an unbounded one.
    let mut heap = if offered == 0 {
        MIN_HEAP
    } else {
        offered.clamp(MIN_HEAP.min(limit), MAX_HEAP)
    };

    let (avail_pct, psi_some, psi_full) = if source == Source::Flag {
        // Explicit `--buffer-hint` governs pressure strictly from its own size.
        (100, 0, 0)
    } else {
        let (s, f) = memory_psi_x100();
        (host_mem.avail_pct, s, f)
    };
    let pressure = classify_pressure(heap, avail_pct, psi_some, psi_full);

    // Map allowance: up to a quarter of the ceiling (never exceeding `limit`),
    // further tightened under active memory pressure so large cold scans do not
    // evict background services or trip cgroup `memory.high`.
    let mut map = (limit / 4).max(MIN_HEAP.min(limit));
    if source != Source::Flag {
        match pressure {
            Pressure::Critical => {
                heap = heap.min(24 << 20);
                map = map.min(16 << 20);
            }
            Pressure::High => {
                heap = heap.min(64 << 20);
                map = map.min(48 << 20);
            }
            Pressure::Moderate => {
                map = map.min((limit / 6).max(MIN_HEAP.min(limit)));
            }
            Pressure::Relaxed => {}
        }
    }

    Budget {
        limit,
        heap,
        map,
        source,
        pressure,
        bg_runnable: cpu_bg_runnable(),
    }
}

struct HostMem {
    avail: Option<u64>,
    total: Option<u64>,
    avail_pct: u32,
}

/// Read a whole small file as text, or `None` when it is missing or unreadable.
/// Only the `/proc` and `/sys` sources need it, and they are Linux's.
#[cfg(target_os = "linux")]
fn read(path: &str) -> Option<String> {
    std::fs::read_to_string(path).ok()
}

/// The first unsigned integer in `text`, ignoring a trailing unit.
#[cfg(target_os = "linux")]
fn first_u64(text: &str) -> Option<u64> {
    let digits: String = text
        .trim()
        .chars()
        .take_while(|c| c.is_ascii_digit())
        .collect();
    digits.parse().ok()
}

/// The cgroup v2 memory ceiling less what the cgroup is already using.
///
/// `memory.max` is the hard limit and `memory.high` the throttling threshold;
/// whichever binds first is the ceiling. Either may be the literal `max`, which
/// means no limit from this source.
#[cfg(target_os = "linux")]
fn cgroup_v2() -> Option<(u64, Source)> {
    let mut dir = String::from("/sys/fs/cgroup");
    if let Some(line) = read("/proc/self/cgroup")?
        .lines()
        .find(|l| l.starts_with("0::"))
    {
        let rel = line.trim_start_matches("0::").trim();
        if !rel.is_empty() && rel != "/" {
            dir.push_str(rel);
        }
    }
    let max = read(&format!("{dir}/memory.max"))?;
    let hard = match max.trim() {
        "max" => None,
        other => first_u64(other),
    };
    let high = read(&format!("{dir}/memory.high")).and_then(|h| match h.trim() {
        "max" => None,
        other => first_u64(other),
    });
    let limit = match (hard, high) {
        (Some(a), Some(b)) => a.min(b),
        (Some(a), None) => a,
        (None, Some(b)) => b,
        (None, None) => return None,
    };
    let used = read(&format!("{dir}/memory.current")).and_then(|c| first_u64(&c));
    Some((
        used.map_or(limit, |u| limit.saturating_sub(u)),
        Source::Cgroup2,
    ))
}

/// The cgroup v1 memory limit less its usage, when the hierarchy is v1.
///
/// An unlimited v1 cgroup reports a number near `u64::MAX`; anything that large
/// is no ceiling at all.
#[cfg(target_os = "linux")]
fn cgroup_v1() -> Option<(u64, Source)> {
    let limit = first_u64(&read("/sys/fs/cgroup/memory/memory.limit_in_bytes")?)?;
    if limit > (1u64 << 40) {
        return None;
    }
    let used = read("/sys/fs/cgroup/memory/memory.usage_in_bytes").and_then(|u| first_u64(&u));
    Some((
        used.map_or(limit, |u| limit.saturating_sub(u)),
        Source::Cgroup1,
    ))
}

/// `RLIMIT_AS` from `/proc/self/limits`, the kernel's own bound on this
/// process's address space. `unlimited`, or a value so large it cannot bind,
/// is no ceiling.
#[cfg(target_os = "linux")]
fn address_space() -> Option<(u64, Source)> {
    let text = read("/proc/self/limits")?;
    let line = text.lines().find(|l| l.starts_with("Max address space"))?;
    let soft = line.split_whitespace().nth(3)?;
    let v = first_u64(soft)?;
    if v == 0 || v > (1u64 << 46) {
        return None;
    }
    Some((v, Source::AddressSpace))
}

/// Parse a non-negative decimal number like `12.34` into hundredths (`1234`).
#[cfg(target_os = "linux")]
fn parse_fixed_x100(token: &str) -> Option<u32> {
    let mut parts = token.split('.');
    let whole: u32 = parts.next()?.parse().ok()?;
    let frac = match parts.next() {
        None => 0u32,
        Some(f) => {
            let b = f.as_bytes();
            let d0 = b.first().copied().filter(u8::is_ascii_digit).map_or(0, |c| (c - b'0') as u32);
            let d1 = b.get(1).copied().filter(u8::is_ascii_digit).map_or(0, |c| (c - b'0') as u32);
            d0 * 10 + d1
        }
    };
    whole.checked_mul(100)?.checked_add(frac)
}

/// Read Linux `/proc/meminfo` once for both `MemTotal` and `MemAvailable`.
#[cfg(target_os = "linux")]
fn host_memory_snapshot() -> HostMem {
    let mut total: Option<u64> = None;
    let mut avail: Option<u64> = None;
    if let Some(text) = read("/proc/meminfo") {
        for line in text.lines() {
            if total.is_none() && line.starts_with("MemTotal:") {
                total = line
                    .split(':')
                    .nth(1)
                    .and_then(first_u64)
                    .map(|kb| kb << 10);
            } else if avail.is_none() && line.starts_with("MemAvailable:") {
                avail = line
                    .split(':')
                    .nth(1)
                    .and_then(first_u64)
                    .map(|kb| kb << 10);
            }
            if total.is_some() && avail.is_some() {
                break;
            }
        }
    }
    let avail_pct = match (avail, total) {
        (Some(a), Some(t)) if t > 0 => ((a.saturating_mul(100)) / t).min(100) as u32,
        _ => 100,
    };
    HostMem {
        avail,
        total,
        avail_pct,
    }
}

/// Read Linux PSI memory pressure (`some avg10` and `full avg10`, scaled × 100).
#[cfg(target_os = "linux")]
fn memory_psi_x100() -> (u32, u32) {
    let Some(text) = read("/proc/pressure/memory") else {
        return (0, 0);
    };
    let mut some = 0u32;
    let mut full = 0u32;
    for line in text.lines() {
        let target = if line.starts_with("some ") {
            &mut some
        } else if line.starts_with("full ") {
            &mut full
        } else {
            continue;
        };
        for tok in line.split_whitespace() {
            if let Some(val) = tok.strip_prefix("avg10=") {
                if let Some(v) = parse_fixed_x100(val) {
                    *target = v;
                }
                break;
            }
        }
    }
    (some, full)
}

/// Parse the instantaneous runnable task count from `/proc/loadavg` field 4
/// (`running/total`, e.g. `17/420` -> 16 background runnable tasks excluding
/// this process). Unlike the 1-minute average in field 1, this has zero 60s lag
/// after prior bursts finish.
#[cfg(target_os = "linux")]
fn parse_bg_runnable(loadavg: &str) -> u32 {
    let Some(ratio) = loadavg.split_whitespace().nth(3) else {
        return 0;
    };
    let Some(running_str) = ratio.split('/').next() else {
        return 0;
    };
    running_str
        .parse::<u32>()
        .unwrap_or(0)
        .saturating_sub(1)
}

/// Read instantaneous background runnable tasks from Linux `/proc/loadavg`.
#[cfg(target_os = "linux")]
fn cpu_bg_runnable() -> u32 {
    read("/proc/loadavg")
        .map(|t| parse_bg_runnable(&t))
        .unwrap_or(0)
}

/// The cgroup sources are Linux's, so every other platform answers `None` from
/// here and the discovery moves on to the platform's own memory call.
#[cfg(not(target_os = "linux"))]
fn cgroup_v2() -> Option<(u64, Source)> {
    None
}

#[cfg(not(target_os = "linux"))]
fn cgroup_v1() -> Option<(u64, Source)> {
    None
}

#[cfg(not(target_os = "linux"))]
fn address_space() -> Option<(u64, Source)> {
    None
}

#[cfg(not(target_os = "linux"))]
fn memory_psi_x100() -> (u32, u32) {
    (0, 0)
}

#[cfg(not(target_os = "linux"))]
fn cpu_bg_runnable() -> u32 {
    0
}

/// The machine's memory snapshot on Windows (`GlobalMemoryStatusEx`).
#[cfg(windows)]
fn host_memory_snapshot() -> HostMem {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    let mut st: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    st.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
    // SAFETY: the struct is zeroed and `dwLength` is set to its own size, which
    // is what the call requires of its argument.
    if unsafe { GlobalMemoryStatusEx(&mut st) } == 0 {
        return HostMem {
            avail: None,
            total: None,
            avail_pct: 100,
        };
    }
    let avail_pct = if st.ullTotalPhys > 0 {
        ((st.ullAvailPhys.saturating_mul(100)) / st.ullTotalPhys).min(100) as u32
    } else {
        100u32.saturating_sub(st.dwMemoryLoad)
    };
    HostMem {
        avail: Some(st.ullAvailPhys),
        total: Some(st.ullTotalPhys),
        avail_pct,
    }
}

/// Where the platform keeps no such file, the discovery falls back cleanly.
#[cfg(not(any(windows, target_os = "linux")))]
fn host_memory_snapshot() -> HostMem {
    HostMem {
        avail: None,
        total: None,
        avail_pct: 100,
    }
}

static HEAP: AtomicU64 = AtomicU64::new(0);
static MAP: AtomicU64 = AtomicU64::new(0);
static ANALYZER: AtomicU64 = AtomicU64::new(0);
/// The ceiling the budget was resolved against — a cgroup's `memory.max`, an
/// address-space limit, free memory or total memory — or 0 when none was found.
///
/// This is not the budget. The buffer hint is a policy this run may be given on
/// the command line and is capped at [`MAX_HEAP`]; the ceiling is what the
/// machine actually allows, which is what a question like "may this file be held
/// in the heap at all" has to be asked against, because going past *it* is the
/// kernel's OOM killer and not a slow run.
static LIMIT: AtomicU64 = AtomicU64::new(0);
static PRESSURE: AtomicU8 = AtomicU8::new(0);
static BG_RUNNABLE: AtomicU32 = AtomicU32::new(0);
static EXPLICIT: AtomicBool = AtomicBool::new(false);
static LAST_REFRESH_MS: AtomicU64 = AtomicU64::new(0);
static EPOCH: OnceLock<Instant> = OnceLock::new();

/// Fix the budget for this run, before any scan or walk reads it.
pub fn set(b: &Budget) {
    HEAP.store(b.heap, Ordering::Relaxed);
    MAP.store(b.map, Ordering::Relaxed);
    ANALYZER.store(analyzer_bytes(b.heap), Ordering::Relaxed);
    LIMIT.store(b.limit, Ordering::Relaxed);
    PRESSURE.store(b.pressure as u8, Ordering::Relaxed);
    BG_RUNNABLE.store(b.bg_runnable, Ordering::Relaxed);
    EXPLICIT.store(b.source == Source::Flag, Ordering::Relaxed);
    let now = EPOCH.get_or_init(Instant::now).elapsed().as_millis() as u64;
    LAST_REFRESH_MS.store(now, Ordering::Relaxed);
}

/// Fast resident-mode budget setup: when `explicit` is `None` and the cached
/// system budget was already sampled within `REFRESH_INTERVAL_MS` (250 ms)
/// without an explicit `--buffer-hint` override, pays 0 syscalls (saving 8+
/// `/proc` & `/sys` reads on every embedded `grep` invocation).
pub fn resolve_and_set_cached(explicit: Option<u64>) {
    if explicit.is_none()
        && !EXPLICIT.load(Ordering::Relaxed)
        && HEAP.load(Ordering::Relaxed) != 0
    {
        if let Some(epoch) = EPOCH.get() {
            let now = epoch.elapsed().as_millis() as u64;
            let last = LAST_REFRESH_MS.load(Ordering::Relaxed);
            if now.saturating_sub(last) < REFRESH_INTERVAL_MS {
                return;
            }
        }
    }
    let mem = resolve(explicit);
    set(&mem);
}

/// Periodically re-sample live OS memory, cgroup headroom, PSI, and CPU load
/// during long-running searches (at most once every 250 ms).
///
/// Fast searches (< 250 ms) pay a single atomic load and zero syscalls. Explicit
/// `--buffer-hint` runs keep their user-specified budget fixed.
pub fn refresh_if_due() {
    if EXPLICIT.load(Ordering::Relaxed) || HEAP.load(Ordering::Relaxed) == 0 {
        return;
    }
    let Some(epoch) = EPOCH.get() else {
        return;
    };
    let now = epoch.elapsed().as_millis() as u64;
    let last = LAST_REFRESH_MS.load(Ordering::Relaxed);
    if now.saturating_sub(last) < REFRESH_INTERVAL_MS {
        return;
    }
    if LAST_REFRESH_MS
        .compare_exchange(last, now, Ordering::Relaxed, Ordering::Relaxed)
        .is_err()
    {
        return;
    }
    let fresh = resolve(None);
    HEAP.store(fresh.heap, Ordering::Relaxed);
    MAP.store(fresh.map, Ordering::Relaxed);
    LIMIT.store(fresh.limit, Ordering::Relaxed);
    PRESSURE.store(fresh.pressure as u8, Ordering::Relaxed);
    BG_RUNNABLE.store(fresh.bg_runnable, Ordering::Relaxed);
}

/// Current system memory pressure tier.
#[inline]
pub fn pressure() -> Pressure {
    Pressure::from_u8(PRESSURE.load(Ordering::Relaxed))
}

/// Instantaneous background runnable tasks observed at startup/last refresh.
#[inline]
pub fn bg_runnable() -> u32 {
    BG_RUNNABLE.load(Ordering::Relaxed)
}

/// Largest per-worker scratch buffer retained across files, adapted to live
/// memory pressure. 64 KiB covers >90% of real source files while cutting
/// multi-worker retained scratch by 4x vs a fixed 256 KiB cap.
#[inline]
pub fn retain_cap() -> usize {
    match pressure() {
        Pressure::Relaxed | Pressure::Moderate => 64 << 10,
        Pressure::High => 32 << 10,
        Pressure::Critical => 16 << 10,
    }
}

/// Whether `file_size` may be memory-mapped under the current budget and
/// memory pressure. When `false`, the caller switches cleanly to bounded
/// block streaming instead of mapping a huge file into a tight budget.
#[inline]
pub fn allow_mmap(file_size: u64) -> bool {
    let m = map() as u64;
    if m == 0 {
        return true;
    }
    match pressure() {
        Pressure::Relaxed => file_size <= m,
        Pressure::Moderate => file_size <= (m / 2).max(MIN_HEAP / 2),
        Pressure::High => file_size <= m.min(heap() as u64),
        Pressure::Critical => file_size <= (m / 2).min(8 << 20),
    }
}

/// Whether cold-file `POSIX_FADV_WILLNEED` readahead is allowed. Disabled
/// under memory pressure so scans do not evict background services' page cache.
#[inline]
pub fn allow_readahead() -> bool {
    pressure() == Pressure::Relaxed
}

/// Adaptive worker cap for recursive directory walks when `-j` was not
/// explicitly specified.
///
/// Directory walks are VFS/syscall-bound past ~12–16 workers on high-core CPUs
/// (extra threads increase kernel `file_lock`/dcache contention and per-thread
/// glibc arenas with zero wall-time gain), and scale down gracefully under
/// memory pressure or heavy background CPU load.
pub fn walk_threads(hw: usize) -> usize {
    let hw = hw.max(1);
    let mem_cap = match pressure() {
        Pressure::Relaxed => hw.min(16),
        Pressure::Moderate => (hw / 2).clamp(4, 12).min(hw),
        Pressure::High => (hw / 3).clamp(2, 6).min(hw),
        Pressure::Critical => (hw / 4).clamp(1, 4).min(hw),
    };
    damp_for_cpu_load(mem_cap, hw, true)
}

/// Adaptive worker cap for intra-file parallel chunking when `-j` was not
/// explicitly specified.
pub fn chunk_threads(hw: usize, bandwidth_bound: bool) -> usize {
    let hw = hw.max(1);
    let mem_cap = match pressure() {
        Pressure::Relaxed => {
            if bandwidth_bound {
                (hw / 3).clamp(4, 8).min(hw)
            } else {
                hw
            }
        }
        Pressure::Moderate => {
            if bandwidth_bound {
                (hw / 4).clamp(3, 6).min(hw)
            } else {
                (hw * 3 / 4).clamp(4, 16).min(hw)
            }
        }
        Pressure::High => {
            if bandwidth_bound {
                3.min(hw)
            } else {
                (hw / 2).clamp(2, 8).min(hw)
            }
        }
        Pressure::Critical => 2.min(hw),
    };
    damp_for_cpu_load(mem_cap, hw, !bandwidth_bound)
}

/// Gently scale concurrency when instantaneous runnable tasks indicate heavy
/// background CPU contention, avoiding context-switch and L3 cache thrashing
/// while guaranteeing at least 2 threads (when `mem_cap >= 2`).
fn damp_for_cpu_load(mem_cap: usize, hw: usize, aggressive: bool) -> usize {
    let bg = bg_runnable() as usize;
    if bg <= hw / 3 || mem_cap <= 2 {
        return mem_cap;
    }
    if bg >= hw {
        let damped = if aggressive {
            mem_cap / 2
        } else {
            (mem_cap * 2) / 3
        };
        damped.max(2).min(mem_cap)
    } else {
        let spare = hw.saturating_sub(bg / 2);
        spare.clamp(2, mem_cap)
    }
}

/// The heap the run may hold, or 0 when no budget was resolved.
pub fn heap() -> usize {
    HEAP.load(Ordering::Relaxed) as usize
}

/// The ceiling this machine exposed, or 0 when none was found.
pub fn limit() -> u64 {
    LIMIT.load(Ordering::Relaxed)
}

/// The mapping the run may hold, or 0 when no budget was resolved.
pub fn map() -> usize {
    MAP.load(Ordering::Relaxed) as usize
}

/// Bytes of anonymous memory the pattern analysis may hold, which is what sizes
/// the tables it builds.
fn analyzer_bytes(heap: u64) -> u64 {
    (heap / 64).clamp(ANALYZER_MIN, ANALYZER_MAX)
}

/// Smallest slice for the analyzer. At this slice the state cap is today's, so a
/// run with almost no budget searches exactly as it did before any of this
/// existed, and the step table is one length shorter.
const ANALYZER_MIN: u64 = 128 << 10;

/// Largest slice for the analyzer. Past this the tables a search actually builds
/// are already as large as they get (measured: a 4096-state flat table is
/// 2 MiB and the step table 128 KiB), so a bigger budget buys nothing here.
const ANALYZER_MAX: u64 = 4 << 20;

/// Bytes one state of the flat transition table costs: a 256-entry row of `u16`.
const TRANS_ROW: u64 = 512;

/// Smallest slice for one directory listing. Below this the queue is too shallow
/// to show the pool the work a wide directory holds, and the bounded pass would
/// pay its per-directory cost for listings it could have held.
const WALK_MIN: usize = 1 << 20;

/// Largest slice for one directory listing. Entries cost about 118 bytes each at
/// the sizes measured, so this is some 570,000 of them — past any directory a
/// checkout has, and the point where holding more buys nothing.
const WALK_MAX: usize = 64 << 20;

/// Most states the flat table may cover, and the total the automaton may reach.
///
/// This is the one number in the analyzer that decides which *algorithm* a
/// pattern gets: below it the pattern is searched by a byte-driven walk over a
/// hand-built table, above it by a per-record automaton. Measured on a 402-state
/// automaton over 84 MB, the table was 1.45x faster on a count, 1.36x on an
/// emitting search, and 3.9x on a pattern that does not match at all — because
/// the table's skip crosses a run the record walk has to visit record by record.
/// So the budget raises it, and the floor is the value it had before: a run with
/// a tiny budget searches big automata exactly as it used to.
///
/// That the raise pays is a property of the *file*, not of the state count, and
/// the count is a proxy that answers both ways. The 402-state automaton above
/// sits on a corpus of 400-byte records, where the skip crosses 400 bytes at a
/// time; the same size of automaton over 30-byte records, where the skip has
/// nothing to cross, is 24% to 37% *slower* with a table than without one, and
/// costs 1.3x to 1.5x the analysis to build. Lowering the cap to exclude the
/// second case was measured and rejected: it costs the first case 1.46x to
/// 1.64x, which is the larger loss. Deciding this needs a measurement of what
/// the skip actually jumps — the walks already take one at run time, per
/// `SKIP_JUDGE_CALLS` in the scanner — not a count of states.
pub fn table_states() -> (usize, usize) {
    let slice = ANALYZER.load(Ordering::Relaxed);
    if slice == 0 {
        return (256, 1024);
    }
    let states = ((slice / TRANS_ROW) as usize).clamp(256, 4096);
    (states, states * 4)
}

/// Max words in a step table, sized from the analyzer's slice: 16 KiB at the
/// floor, 128 KiB at the ceiling, which is the value measured to be worth the L1
/// it costs.
pub fn step_words() -> usize {
    let slice = ANALYZER.load(Ordering::Relaxed);
    if slice == 0 {
        return 32768;
    }
    ((slice / 8) as usize).clamp(4096, 32768)
}

/// How many blocks of `block` bytes the heap budget can hold in flight, at
/// least one and at most `threads`.
///
/// This is where the budget is spent to buy acceleration: the window of blocks
/// emitted in order is what lets a scan run ahead of the writer, and its size is
/// what the budget decides. A budget too small for many blocks leaves the window
/// at one — the scan then runs at the writer's pace, which is slower and still
/// correct — and a budget with room for more than the machine has threads to
/// fill is capped there, because beyond that the extra bytes buy nothing.
pub fn window(block: usize, threads: usize) -> usize {
    if block == 0 {
        return threads.max(1);
    }
    let budget = heap();
    if budget == 0 {
        return threads.max(1);
    }
    (budget / block).clamp(1, threads.max(1))
}

/// Bytes one directory listing may hold before the walk stops materialising it.
///
/// A listing is read whole before any of its entries is judged, because a
/// directory's own ignore files decide how its entries are judged, so what a
/// recursive search holds is a function of the widest directory it meets rather
/// than of the tree. This is the ceiling on that: past it the listing is handed
/// over in batches as it is read, which bounds a directory at this many bytes
/// whatever it holds.
///
/// One listing is what a caller subtracts from it, because a listing stays alive
/// while any of its entries is still queued: the walk asks for what is left of
/// this share before listing the next directory, so a tree of wide directories
/// cannot hold one listing each. The batches above are what a directory past what
/// is left is listed in.
///
/// A share of the heap rather than all of it, because the scan is holding its
/// tables and its output out of the same budget. The floor is what keeps the
/// queue deep enough for the pool to see the work — an eighth of the smallest
/// budget still holds tens of thousands of entries — and the ceiling is the
/// point past which holding more buys nothing: entries cost about 118 bytes
/// each at the sizes measured, so 64 MiB is some 570,000 of them, and no
/// directory in a checkout is close.
pub fn walk_bytes() -> usize {
    let budget = heap();
    if budget == 0 {
        return WALK_MAX;
    }
    (budget / 8).clamp(WALK_MIN, WALK_MAX)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pressure_tiers_respond_to_heap_avail_and_psi() {
        assert_eq!(classify_pressure(256 << 20, 80, 0, 0), Pressure::Relaxed);
        assert_eq!(classify_pressure(100 << 20, 80, 0, 0), Pressure::Moderate);
        assert_eq!(classify_pressure(256 << 20, 25, 0, 0), Pressure::Moderate);
        assert_eq!(classify_pressure(256 << 20, 80, 150, 0), Pressure::Moderate);
        assert_eq!(classify_pressure(48 << 20, 80, 0, 0), Pressure::High);
        assert_eq!(classify_pressure(256 << 20, 12, 0, 0), Pressure::High);
        assert_eq!(classify_pressure(256 << 20, 80, 600, 0), Pressure::High);
        assert_eq!(classify_pressure(16 << 20, 80, 0, 0), Pressure::Critical);
        assert_eq!(classify_pressure(256 << 20, 5, 0, 0), Pressure::Critical);
        assert_eq!(classify_pressure(256 << 20, 80, 2600, 0), Pressure::Critical);
        assert_eq!(classify_pressure(256 << 20, 80, 0, 500), Pressure::Critical);
    }

    #[test]
    fn explicit_hint_resolves_tight_map_and_pressure() {
        let tight = resolve(Some(16 << 20));
        assert_eq!(tight.pressure, Pressure::Critical);
        assert_eq!(tight.heap, 16 << 20);
        assert!(tight.map <= 16 << 20);

        let med = resolve(Some(64 << 20));
        assert_eq!(med.pressure, Pressure::High);
        assert!(med.heap <= 64 << 20);

        let ample = resolve(Some(512 << 20));
        assert_eq!(ample.pressure, Pressure::Relaxed);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn parse_fixed_x100_and_runnable_count() {
        assert_eq!(parse_fixed_x100("0.00"), Some(0));
        assert_eq!(parse_fixed_x100("0.09"), Some(9));
        assert_eq!(parse_fixed_x100("12.34"), Some(1234));
        assert_eq!(parse_fixed_x100("5.2"), Some(520));
        assert_eq!(parse_fixed_x100("7"), Some(700));
        assert_eq!(parse_bg_runnable("0.09 0.52 0.89 1/386 117649"), 0);
        assert_eq!(parse_bg_runnable("14.2 8.1 3.4 17/420 117649"), 16);
    }
}
