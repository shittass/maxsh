//! Forkless Copy-on-Write `ShellState`: subshells `( ... )`, `$(...)`, and
//! pipeline stages clone `ShellState` in < 1 us with zero OS `fork()`.
//! Uses fast non-cryptographic `FxHashMap` and pooled inline local frames for
//! zero-allocation tight shell loops and function calls.

use std::collections::{BTreeMap, HashMap};
use std::hash::{BuildHasherDefault, Hasher};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use maxcore_os::{CachedEnvBlock, PathCache};

use crate::ast::Stmt;

/// Minimal zero-dependency FxHasher (10x faster than SipHash-1-3 for short shell identifiers).
#[derive(Default)]
pub struct FxHasher {
    hash: u64,
}

impl Hasher for FxHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.hash
    }

    #[inline]
    fn write(&mut self, mut bytes: &[u8]) {
        const K: u64 = 0x517c_c1b7_2722_0a95;
        let mut h = self.hash;
        while bytes.len() >= 8 {
            let word = u64::from_ne_bytes(bytes[..8].try_into().unwrap());
            h = (h.rotate_left(5) ^ word).wrapping_mul(K);
            bytes = &bytes[8..];
        }
        if bytes.len() >= 4 {
            let word = u32::from_ne_bytes(bytes[..4].try_into().unwrap()) as u64;
            h = (h.rotate_left(5) ^ word).wrapping_mul(K);
            bytes = &bytes[4..];
        }
        if bytes.len() >= 2 {
            let word = u16::from_ne_bytes(bytes[..2].try_into().unwrap()) as u64;
            h = (h.rotate_left(5) ^ word).wrapping_mul(K);
            bytes = &bytes[2..];
        }
        if !bytes.is_empty() {
            h = (h.rotate_left(5) ^ (bytes[0] as u64)).wrapping_mul(K);
        }
        self.hash = h;
    }
}

pub type FxBuildHasher = BuildHasherDefault<FxHasher>;
pub type FxHashMap<K, V> = HashMap<K, V, FxBuildHasher>;

/// Variable value with integer fast-path to avoid string parsing/formatting in tight loops.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum VarVal {
    Str(String),
    Int(i64),
    Array(Vec<String>),
    Assoc(BTreeMap<String, String>),
}

impl VarVal {
    #[inline]
    pub fn as_str_cow(&self) -> std::borrow::Cow<'_, str> {
        match self {
            Self::Str(s) => std::borrow::Cow::Borrowed(s.as_str()),
            Self::Int(n) => std::borrow::Cow::Owned(n.to_string()),
            Self::Array(v) => std::borrow::Cow::Borrowed(v.first().map(|s| s.as_str()).unwrap_or("")),
            Self::Assoc(m) => std::borrow::Cow::Borrowed(m.get("0").map(|s| s.as_str()).unwrap_or("")),
        }
    }

    #[inline]
    pub fn as_int(&self) -> i64 {
        match self {
            Self::Int(n) => *n,
            Self::Str(s) => fast_parse_i64(s.as_bytes()),
            Self::Array(v) => v
                .first()
                .map(|s| fast_parse_i64(s.as_bytes()))
                .unwrap_or(0),
            Self::Assoc(m) => m
                .get("0")
                .map(|s| fast_parse_i64(s.as_bytes()))
                .unwrap_or(0),
        }
    }
}

#[inline]
pub fn fast_parse_i64(bytes: &[u8]) -> i64 {
    let mut i = 0;
    while i < bytes.len() && bytes[i].is_ascii_whitespace() {
        i += 1;
    }
    if i >= bytes.len() {
        return 0;
    }
    let neg = if bytes[i] == b'-' {
        i += 1;
        true
    } else if bytes[i] == b'+' {
        i += 1;
        false
    } else {
        false
    };
    let start = i;
    let mut acc: i64 = 0;
    while i < bytes.len() {
        let d = bytes[i].wrapping_sub(b'0');
        if d > 9 {
            break;
        }
        acc = acc.wrapping_mul(10).wrapping_add(d as i64);
        i += 1;
    }
    if i == start {
        return 0;
    }
    // Verify only trailing whitespace remains
    while i < bytes.len() {
        if !bytes[i].is_ascii_whitespace() {
            return 0;
        }
        i += 1;
    }
    if neg {
        acc.wrapping_neg()
    } else {
        acc
    }
}

#[derive(Clone, Debug)]
pub struct VarEntry {
    pub val: VarVal,
    pub exported: bool,
    pub readonly: bool,
    pub integer: bool,
}

/// Compact function-local variable frame (linear scan beats HashMap for <= 16 locals
/// and avoids per-call HashMap heap allocation via frame pooling!).
#[derive(Clone, Debug, Default)]
pub struct LocalFrame {
    pub entries: Vec<(String, VarEntry)>,
}

impl LocalFrame {
    #[inline]
    pub fn get(&self, name: &str) -> Option<&VarEntry> {
        for (k, v) in self.entries.iter().rev() {
            if k == name {
                return Some(v);
            }
        }
        None
    }

    #[inline]
    pub fn get_mut(&mut self, name: &str) -> Option<&mut VarEntry> {
        for (k, v) in self.entries.iter_mut().rev() {
            if k == name {
                return Some(v);
            }
        }
        None
    }

    #[inline]
    pub fn insert(&mut self, name: &str, val: VarEntry) {
        for (k, v) in self.entries.iter_mut().rev() {
            if k == name {
                *v = val;
                return;
            }
        }
        self.entries.push((name.to_string(), val));
    }

    #[inline]
    pub fn remove(&mut self, name: &str) -> Option<VarEntry> {
        if let Some(pos) = self.entries.iter().rposition(|(k, _)| k == name) {
            Some(self.entries.swap_remove(pos).1)
        } else {
            None
        }
    }

    #[inline]
    pub fn clear(&mut self) {
        self.entries.clear();
    }
}

/// Bit-compact shell option flags (`set -eufo pipefail`, `shopt`, POSIX mode).
#[derive(Clone, Copy, Debug, Default)]
pub struct ShellOpts {
    pub errexit: bool,    // set -e
    pub nounset: bool,    // set -u
    pub noglob: bool,     // set -f
    pub xtrace: bool,     // set -x
    pub noclobber: bool,  // set -C
    pub pipefail: bool,   // set -o pipefail
    pub posix: bool,      // set -o posix (default when invoked as `sh`)
    pub globstar: bool,   // shopt -s globstar (enabled by default in agent-friendly bash mode)
    pub nullglob: bool,   // shopt -s nullglob
    pub dotglob: bool,    // shopt -s dotglob
    pub nocaseglob: bool, // shopt -s nocaseglob
    pub allexport: bool,  // set -a
    pub lastpipe: bool,   // shopt -s lastpipe
}

impl ShellOpts {
    pub fn bash_default() -> Self {
        Self {
            globstar: true,
            ..Default::default()
        }
    }

    pub fn posix_default() -> Self {
        Self {
            posix: true,
            ..Default::default()
        }
    }
}

/// Forkless CoW Shell State (cloning for subshells bumps Arc refcounts only!).
#[derive(Clone)]
pub struct ShellState {
    pub globals: Arc<FxHashMap<String, VarEntry>>,
    pub locals: Vec<LocalFrame>,
    pub local_pool: Vec<LocalFrame>,
    pub funcs: Arc<FxHashMap<String, Arc<Stmt>>>,
    pub aliases: Arc<FxHashMap<String, String>>,
    pub traps: Arc<FxHashMap<String, String>>,
    pub cwd: PathBuf,
    pub oldpwd: Option<PathBuf>,
    pub opts: ShellOpts,
    pub arg0: String,
    pub positional: Vec<String>,
    pub last_status: i32,
    pub pipestatus: Vec<i32>,
    pub last_bg_pid: u32,
    pub bash_rematch: Vec<String>,
    pub virtual_pid: u32,
    pub start_time: Instant,
    pub rng_state: u64,
    pub loop_depth: usize,
    pub func_depth: usize,
    pub path_cache: Arc<PathCache>,
    pub is_tty: bool,
    pub bg_children: Arc<std::sync::Mutex<Vec<maxcore_os::proc::ChildTreeGuard>>>,
    pub env_gen: u64,
    pub path_gen: u64,
    cached_env: Option<(u64, Arc<CachedEnvBlock>)>,
    cached_path_hash: (u64, u64),
}

impl ShellState {
    /// Build a new `ShellState` seeded from an environment map and working directory.
    pub fn new(
        cwd: PathBuf,
        env: impl IntoIterator<Item = (String, String)>,
        opts: ShellOpts,
        path_cache: Arc<PathCache>,
    ) -> Self {
        let mut globals: FxHashMap<String, VarEntry> =
            HashMap::with_capacity_and_hasher(96, FxBuildHasher::default());
        for (k, v) in env {
            // Normalize Windows mixed-case `Path` -> `PATH` so `$PATH` hits in O(1)
            let key = if cfg!(windows) && k.eq_ignore_ascii_case("PATH") {
                "PATH".to_string()
            } else {
                k
            };
            globals.insert(
                key,
                VarEntry {
                    val: VarVal::Str(v),
                    exported: true,
                    readonly: false,
                    integer: false,
                },
            );
        }
        // Guarantee standard POSIX defaults if missing
        globals.entry("IFS".to_string()).or_insert_with(|| VarEntry {
            val: VarVal::Str(" \t\n".to_string()),
            exported: false,
            readonly: false,
            integer: false,
        });
        let pwd_str = maxcore_os::to_posix_display(&cwd);
        globals.insert(
            "PWD".to_string(),
            VarEntry {
                val: VarVal::Str(pwd_str),
                exported: true,
                readonly: false,
                integer: false,
            },
        );
        if !globals.contains_key("HOME") {
            let up = globals
                .get("USERPROFILE")
                .or_else(|| {
                    globals
                        .iter()
                        .find(|(k, _)| k.eq_ignore_ascii_case("USERPROFILE"))
                        .map(|(_, v)| v)
                })
                .map(|e| e.val.as_str_cow().into_owned());
            if let Some(up) = up {
                globals.insert(
                    "HOME".to_string(),
                    VarEntry {
                        val: VarVal::Str(up),
                        exported: true,
                        readonly: false,
                        integer: false,
                    },
                );
            }
        }
        let pid = std::process::id();
        Self {
            globals: Arc::new(globals),
            locals: Vec::new(),
            local_pool: Vec::new(),
            funcs: Arc::new(HashMap::with_hasher(FxBuildHasher::default())),
            aliases: Arc::new(HashMap::with_hasher(FxBuildHasher::default())),
            traps: Arc::new(HashMap::with_hasher(FxBuildHasher::default())),
            cwd,
            oldpwd: None,
            opts,
            arg0: "maxsh".to_string(),
            positional: Vec::new(),
            last_status: 0,
            pipestatus: vec![0],
            last_bg_pid: 0,
            bash_rematch: Vec::new(),
            virtual_pid: pid,
            start_time: Instant::now(),
            rng_state: (pid as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0x1234_5678_9abc_def0,
            loop_depth: 0,
            func_depth: 0,
            path_cache,
            is_tty: false,
            bg_children: Arc::new(std::sync::Mutex::new(Vec::new())),
            env_gen: 1,
            path_gen: 1,
            cached_env: None,
            cached_path_hash: (0, 0),
        }
    }

    pub fn from_os_env(opts: ShellOpts, path_cache: Arc<PathCache>) -> Self {
        let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
        Self::new(cwd, std::env::vars(), opts, path_cache)
    }

    /// Forkless O(1) subshell clone (Arc refcount bump; mutations copy-on-write).
    #[inline]
    pub fn fork_subshell(&self) -> Self {
        let mut s = self.clone();
        s.bg_children = Arc::new(std::sync::Mutex::new(Vec::new()));
        s
    }

    #[inline]
    pub fn push_local_frame(&mut self) {
        let frame = self.local_pool.pop().unwrap_or_default();
        self.locals.push(frame);
    }

    #[inline]
    pub fn pop_local_frame(&mut self) {
        if let Some(mut frame) = self.locals.pop() {
            frame.clear();
            if self.local_pool.len() < 16 {
                self.local_pool.push(frame);
            }
        }
    }

    /// Lookup variable (checks local function frames top-down, then global map, then dynamic vars).
    #[inline]
    pub fn get_var(&self, name: &str) -> Option<std::borrow::Cow<'_, str>> {
        // Fast check: only inspect dynamic special vars when first byte matches
        if let Some(&b0) = name.as_bytes().first() {
            if matches!(b0, b'S' | b'P' | b'O' | b'B') {
                match name {
                    "SECONDS" => {
                        return Some(std::borrow::Cow::Owned(
                            self.start_time.elapsed().as_secs().to_string(),
                        ));
                    }
                    "PWD" => {
                        return Some(std::borrow::Cow::Owned(maxcore_os::to_posix_display(
                            &self.cwd,
                        )));
                    }
                    "OLDPWD" => {
                        if let Some(p) = &self.oldpwd {
                            return Some(std::borrow::Cow::Owned(maxcore_os::to_posix_display(p)));
                        }
                    }
                    "BASHPID" => return Some(std::borrow::Cow::Owned(self.virtual_pid.to_string())),
                    "PIPESTATUS" => {
                        let first = self.pipestatus.first().copied().unwrap_or(0);
                        return Some(std::borrow::Cow::Owned(first.to_string()));
                    }
                    _ => {}
                }
            }
        }
        if !self.locals.is_empty() {
            for frame in self.locals.iter().rev() {
                if let Some(e) = frame.get(name) {
                    return Some(e.val.as_str_cow());
                }
            }
        }
        if let Some(e) = self.globals.get(name) {
            return Some(e.val.as_str_cow());
        }
        // Windows O(1) fallback for mixed-case `$Path`/`$path` -> normalized `"PATH"`
        if cfg!(windows) && name.eq_ignore_ascii_case("PATH") {
            if let Some(e) = self.globals.get("PATH") {
                return Some(e.val.as_str_cow());
            }
        }
        // Windows case-insensitive fallback ONLY for all-uppercase env vars (e.g. TEMP, COMSPEC)
        // so unset lowercase shell loop vars never scan 70 OS env entries!
        if cfg!(windows)
            && name.len() >= 2
            && name.bytes().all(|b| !b.is_ascii_lowercase())
        {
            for (k, e) in self.globals.iter() {
                if k.eq_ignore_ascii_case(name) {
                    return Some(e.val.as_str_cow());
                }
            }
        }
        None
    }

    #[inline]
    pub fn get_entry(&self, name: &str) -> Option<&VarEntry> {
        if !self.locals.is_empty() {
            for frame in self.locals.iter().rev() {
                if let Some(e) = frame.get(name) {
                    return Some(e);
                }
            }
        }
        self.globals.get(name)
    }

    #[inline]
    pub fn get_var_int(&self, name: &str) -> i64 {
        if !self.locals.is_empty() {
            for frame in self.locals.iter().rev() {
                if let Some(e) = frame.get(name) {
                    return e.val.as_int();
                }
            }
        }
        if let Some(e) = self.globals.get(name) {
            return e.val.as_int();
        }
        0
    }

    /// Next `$RANDOM` (0..=32767) matching POSIX/Bash range.
    pub fn next_random(&mut self) -> u16 {
        let mut x = self.rng_state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.rng_state = x;
        (x & 0x7FFF) as u16
    }

    /// Set variable value (honors readonly, local scope, integer attribute, allexport).
    #[inline]
    pub fn set_var(&mut self, name: &str, val: VarVal) -> Result<(), String> {
        // Check if declared in a local frame first
        if !self.locals.is_empty() {
            for frame in self.locals.iter_mut().rev() {
                if let Some(e) = frame.get_mut(name) {
                    if e.readonly {
                        return Err(format!("{name}: readonly variable"));
                    }
                    e.val = if e.integer {
                        VarVal::Int(val.as_int())
                    } else {
                        val
                    };
                    return Ok(());
                }
            }
        }
        let globals = Arc::make_mut(&mut self.globals);
        let allexport = self.opts.allexport;
        let bumped_env = if let Some(e) = globals.get_mut(name) {
            if e.readonly {
                return Err(format!("{name}: readonly variable"));
            }
            e.val = if e.integer {
                VarVal::Int(val.as_int())
            } else {
                val
            };
            if allexport {
                e.exported = true;
            }
            e.exported
        } else {
            globals.insert(
                name.to_string(),
                VarEntry {
                    val,
                    exported: allexport,
                    readonly: false,
                    integer: false,
                },
            );
            allexport
        };
        if bumped_env {
            self.env_gen = self.env_gen.wrapping_add(1);
        }
        if name == "PATH" || (cfg!(windows) && name.eq_ignore_ascii_case("PATH")) {
            self.path_gen = self.path_gen.wrapping_add(1);
        }
        Ok(())
    }

    /// In-place O(1)-amortized string append (`s="${s}a"` / `s+=a`) avoiding O(N^2) copies!
    #[inline]
    pub fn append_var_str(&mut self, name: &str, suffix: &str) -> Result<(), String> {
        if !self.locals.is_empty() {
            for frame in self.locals.iter_mut().rev() {
                if let Some(e) = frame.get_mut(name) {
                    if e.readonly {
                        return Err(format!("{name}: readonly variable"));
                    }
                    match &mut e.val {
                        VarVal::Str(s) => s.push_str(suffix),
                        other => {
                            let mut s = other.as_str_cow().into_owned();
                            s.push_str(suffix);
                            *other = if e.integer {
                                VarVal::Int(fast_parse_i64(s.as_bytes()))
                            } else {
                                VarVal::Str(s)
                            };
                        }
                    }
                    return Ok(());
                }
            }
        }
        let globals = Arc::make_mut(&mut self.globals);
        let allexport = self.opts.allexport;
        let bumped_env = if let Some(e) = globals.get_mut(name) {
            if e.readonly {
                return Err(format!("{name}: readonly variable"));
            }
            match &mut e.val {
                VarVal::Str(s) => s.push_str(suffix),
                other => {
                    let mut s = other.as_str_cow().into_owned();
                    s.push_str(suffix);
                    *other = if e.integer {
                        VarVal::Int(fast_parse_i64(s.as_bytes()))
                    } else {
                        VarVal::Str(s)
                    };
                }
            }
            if allexport {
                e.exported = true;
            }
            e.exported
        } else {
            globals.insert(
                name.to_string(),
                VarEntry {
                    val: VarVal::Str(suffix.to_string()),
                    exported: allexport,
                    readonly: false,
                    integer: false,
                },
            );
            allexport
        };
        if bumped_env {
            self.env_gen = self.env_gen.wrapping_add(1);
        }
        if name == "PATH" || (cfg!(windows) && name.eq_ignore_ascii_case("PATH")) {
            self.path_gen = self.path_gen.wrapping_add(1);
        }
        Ok(())
    }

    /// Fast integer assignment (zero String allocation in tight arithmetic loops!).
    #[inline]
    pub fn set_var_int(&mut self, name: &str, n: i64) -> Result<(), String> {
        self.set_var(name, VarVal::Int(n))
    }

    #[inline]
    pub fn set_local(&mut self, name: &str, val: VarVal) -> Result<(), String> {
        if let Some(frame) = self.locals.last_mut() {
            frame.insert(
                name,
                VarEntry {
                    val,
                    exported: false,
                    readonly: false,
                    integer: false,
                },
            );
            Ok(())
        } else {
            self.set_var(name, val)
        }
    }

    pub fn export_var(&mut self, name: &str, val: Option<VarVal>) -> Result<(), String> {
        if let Some(v) = val {
            self.set_var(name, v)?;
        }
        let globals = Arc::make_mut(&mut self.globals);
        if let Some(e) = globals.get_mut(name) {
            e.exported = true;
        } else {
            globals.insert(
                name.to_string(),
                VarEntry {
                    val: VarVal::Str(String::new()),
                    exported: true,
                    readonly: false,
                    integer: false,
                },
            );
        }
        self.env_gen = self.env_gen.wrapping_add(1);
        if name == "PATH" || (cfg!(windows) && name.eq_ignore_ascii_case("PATH")) {
            self.path_gen = self.path_gen.wrapping_add(1);
        }
        Ok(())
    }

    pub fn unexport_var(&mut self, name: &str) {
        if let Some(e) = Arc::make_mut(&mut self.globals).get_mut(name) {
            if e.exported {
                e.exported = false;
                self.env_gen = self.env_gen.wrapping_add(1);
            }
        }
    }

    pub fn clear_globals(&mut self) {
        Arc::make_mut(&mut self.globals).clear();
        self.env_gen = self.env_gen.wrapping_add(1);
        self.path_gen = self.path_gen.wrapping_add(1);
        self.cached_env = None;
    }

    #[inline]
    pub fn bump_env_gen(&mut self) {
        self.env_gen = self.env_gen.wrapping_add(1);
        self.path_gen = self.path_gen.wrapping_add(1);
    }

    pub fn mark_readonly(&mut self, name: &str, val: Option<VarVal>) -> Result<(), String> {
        if let Some(v) = val {
            self.set_var(name, v)?;
        }
        let globals = Arc::make_mut(&mut self.globals);
        if let Some(e) = globals.get_mut(name) {
            e.readonly = true;
        } else {
            globals.insert(
                name.to_string(),
                VarEntry {
                    val: VarVal::Str(String::new()),
                    exported: false,
                    readonly: true,
                    integer: false,
                },
            );
        }
        Ok(())
    }

    pub fn unset_var(&mut self, name: &str) -> Result<(), String> {
        if let Some(e) = self.get_entry(name) {
            if e.readonly {
                return Err(format!("{name}: cannot unset: readonly variable"));
            }
        }
        for frame in self.locals.iter_mut().rev() {
            if frame.remove(name).is_some() {
                return Ok(());
            }
        }
        if let Some(old) = Arc::make_mut(&mut self.globals).remove(name) {
            if old.exported {
                self.env_gen = self.env_gen.wrapping_add(1);
            }
            if name == "PATH" || (cfg!(windows) && name.eq_ignore_ascii_case("PATH")) {
                self.path_gen = self.path_gen.wrapping_add(1);
            }
        }
        Ok(())
    }

    /// Return the pre-compiled OS environment block (zero allocs when `env_gen` is unchanged!).
    #[inline]
    pub fn cached_env_block(&mut self) -> Arc<CachedEnvBlock> {
        if let Some((gen, ref blk)) = self.cached_env {
            if gen == self.env_gen {
                return Arc::clone(blk);
            }
        }
        let blk = Arc::new(CachedEnvBlock::build(
            self.globals
                .iter()
                .filter(|(_, e)| e.exported)
                .map(|(k, e)| (k.as_str(), e.val.as_str_cow())),
        ));
        self.cached_env = Some((self.env_gen, Arc::clone(&blk)));
        blk
    }

    /// Return `(path_env, wyhash(path_env))` without rehashing 4 KB `PATH` on every spawn!
    #[inline]
    pub fn path_env_and_hash(&mut self) -> (std::borrow::Cow<'_, str>, u64) {
        if self.locals.is_empty() && self.cached_path_hash.0 == self.path_gen {
            let h = self.cached_path_hash.1;
            let p = self.path_env_cow();
            return (p, h);
        }
        let h = {
            let p = self.path_env_cow();
            maxcore_os::wyhash(p.as_bytes(), 0x5041_5448)
        };
        if self.locals.is_empty() {
            self.cached_path_hash = (self.path_gen, h);
        }
        (self.path_env_cow(), h)
    }

    pub fn exported_env(&self) -> Vec<(String, String)> {
        let mut out = Vec::with_capacity(self.globals.len());
        for (k, e) in self.globals.iter() {
            if e.exported {
                out.push((k.clone(), e.val.as_str_cow().into_owned()));
            }
        }
        out
    }

    #[inline]
    pub fn path_env(&self) -> String {
        self.get_var("PATH")
            .map(|c| c.into_owned())
            .unwrap_or_default()
    }

    #[inline]
    pub fn path_env_cow(&self) -> std::borrow::Cow<'_, str> {
        self.get_var("PATH")
            .unwrap_or(std::borrow::Cow::Borrowed(""))
    }

    #[inline]
    pub fn ifs_cow(&self) -> std::borrow::Cow<'_, str> {
        self.get_var("IFS")
            .unwrap_or(std::borrow::Cow::Borrowed(" \t\n"))
    }

    #[inline]
    pub fn ifs(&self) -> String {
        self.ifs_cow().into_owned()
    }
}
