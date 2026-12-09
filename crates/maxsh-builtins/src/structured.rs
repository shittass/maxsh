//! Cache-optimal & algorithmic text processors:
//! `sort`, `sed`, `awk`, `cmp`, `diff`, `comm`, `join`, `shuf`, `split`.

use std::cmp::Ordering;
use std::collections::HashMap;
use std::io::Write;
use std::sync::Arc;

use maxcore_os::{resolve_path, wyhash};
use maxcore_pipe::{CancelToken, DataSlab, IoReader, IoTable, IoWriter};
use maxgrep::walk::{max_threads, run_bounded};
use maxsh_lang::ShellState;
use regex_automata::meta::Regex;

// ────────────────────────────────────────────────────────────────────────────
// sort: Schwartzian pre-parsed total-order u64 keys in 16-byte descriptors +
//       parallel chunk sort with fast pairwise 2-way merge + zero-copy DataSlab out
// ────────────────────────────────────────────────────────────────────────────

trait SortLine: Copy + Send + Sync {
    fn make(start: usize, len: usize, key: u64) -> Self;
    fn start(self) -> usize;
    fn len(self) -> usize;
    fn key(self) -> u64;
    fn zero() -> Self;
}

/// 16-byte cache-line-aligned descriptor for files up to 4 GiB (4 descriptors per 64B cache line!).
#[derive(Clone, Copy)]
struct LineDesc32 {
    start: u32,
    len: u32,
    key: u64,
}

impl SortLine for LineDesc32 {
    #[inline(always)]
    fn make(start: usize, len: usize, key: u64) -> Self {
        Self {
            start: start as u32,
            len: len as u32,
            key,
        }
    }
    #[inline(always)]
    fn start(self) -> usize {
        self.start as usize
    }
    #[inline(always)]
    fn len(self) -> usize {
        self.len as usize
    }
    #[inline(always)]
    fn key(self) -> u64 {
        self.key
    }
    #[inline(always)]
    fn zero() -> Self {
        Self {
            start: 0,
            len: 0,
            key: 0,
        }
    }
}

/// Full 64-bit descriptor fallback for inputs exceeding 4 GiB (zero silent truncation!).
#[derive(Clone, Copy)]
struct LineDesc64 {
    start: usize,
    len: usize,
    key: u64,
}

impl SortLine for LineDesc64 {
    #[inline(always)]
    fn make(start: usize, len: usize, key: u64) -> Self {
        Self { start, len, key }
    }
    #[inline(always)]
    fn start(self) -> usize {
        self.start
    }
    #[inline(always)]
    fn len(self) -> usize {
        self.len
    }
    #[inline(always)]
    fn key(self) -> u64 {
        self.key
    }
    #[inline(always)]
    fn zero() -> Self {
        Self {
            start: 0,
            len: 0,
            key: 0,
        }
    }
}

#[inline(always)]
fn f64_to_sortable_u64(v: f64) -> u64 {
    let v = if v == 0.0 { 0.0 } else { v };
    let bits = v.to_bits();
    let mask = ((bits as i64) >> 63) as u64 | (1u64 << 63);
    bits ^ mask
}

#[derive(Clone, Copy)]
struct KeySpec {
    start_field: usize, // 1-based
    end_field: Option<usize>,
    numeric: bool,
    reverse: bool,
    fold_case: bool,
}

pub fn cmd_sort(
    args: &[String],
    state: &ShellState,
    io: &mut IoTable,
    _cancel: &Arc<CancelToken>,
) -> i32 {
    let mut reverse = false;
    let mut numeric = false;
    let mut human = false;
    let mut version = false;
    let mut fold_case = false;
    let mut unique = false;
    let mut check_only = false;
    let mut sep: Option<u8> = None;
    let mut key: Option<KeySpec> = None;
    let mut out_file: Option<String> = None;
    let mut files = Vec::new();

    let mut i = 0;
    while i < args.len() {
        let a = &args[i];
        if a == "-t" {
            if let Some(v) = args.get(i + 1) {
                sep = v.as_bytes().first().copied();
            }
            i += 2;
        } else if let Some(v) = a.strip_prefix("-t") {
            sep = v.as_bytes().first().copied();
            i += 1;
        } else if a == "-k" {
            if let Some(v) = args.get(i + 1) {
                key = parse_sort_key(v);
            }
            i += 2;
        } else if let Some(v) = a.strip_prefix("-k") {
            key = parse_sort_key(v);
            i += 1;
        } else if a == "-o" {
            if let Some(v) = args.get(i + 1) {
                out_file = Some(v.clone());
            }
            i += 2;
        } else if a == "--" {
            files.extend(args[i + 1..].iter().map(|s| s.as_str()));
            break;
        } else if a.starts_with('-') && a.len() > 1 {
            for b in a[1..].bytes() {
                match b {
                    b'r' => reverse = true,
                    b'n' | b'g' => numeric = true,
                    b'h' => human = true,
                    b'V' => version = true,
                    b'f' => fold_case = true,
                    b'u' => unique = true,
                    b'c' => check_only = true,
                    _ => {}
                }
            }
            i += 1;
        } else {
            files.push(a.as_str());
            i += 1;
        }
    }

    // Load all input bytes (zero-copy single slab when possible!)
    let mut owned = Vec::new();
    let single_slab: Option<DataSlab>;
    if files.is_empty() || (files.len() == 1 && files[0] == "-") {
        single_slab = io.stdin.read_all_slab().ok();
    } else if files.len() == 1 {
        let p = resolve_path(&state.cwd, files[0]);
        match IoReader::open_path(&p).and_then(|mut r| r.read_all_slab()) {
            Ok(s) => single_slab = Some(s),
            Err(e) => {
                let _ = writeln!(io.stderr, "sort: {}: {e}", files[0]);
                return 1;
            }
        }
    } else {
        single_slab = None;
        for f in &files {
            let slab = if *f == "-" {
                io.stdin.read_all_slab().ok()
            } else {
                match IoReader::open_path(&resolve_path(&state.cwd, f))
                    .and_then(|mut r| r.read_all_slab())
                {
                    Ok(s) => Some(s),
                    Err(e) => {
                        let _ = writeln!(io.stderr, "sort: {f}: {e}");
                        return 1;
                    }
                }
            };
            if let Some(s) = slab {
                let bytes = s.as_slice();
                owned.extend_from_slice(bytes);
                if !bytes.is_empty() && !bytes.ends_with(b"\n") {
                    owned.push(b'\n');
                }
            }
        }
    }

    let data: &[u8] = match &single_slab {
        Some(s) => s.as_slice(),
        None => &owned,
    };

    if data.is_empty() {
        return 0;
    }

    let eff_num = numeric || key.map(|k| k.numeric).unwrap_or(false);
    let eff_ci = fold_case || key.map(|k| k.fold_case).unwrap_or(false);
    let eff_rev = reverse ^ key.map(|k| k.reverse).unwrap_or(false);
    let fast_lex = !eff_num && !human && !version && key.is_none();
    let schwartz_num = (eff_num || human) && !version;

    let mut dst_writer = match out_file {
        Some(ref f) => match IoWriter::open_path(&resolve_path(&state.cwd, f), false) {
            Ok(w) => w,
            Err(e) => {
                let _ = writeln!(io.stderr, "sort: {f}: {e}");
                return 2;
            }
        },
        None => io.stdout.clone(),
    };

    if data.len() <= u32::MAX as usize {
        sort_with_desc::<LineDesc32>(
            data,
            sep,
            key,
            human,
            version,
            eff_ci,
            eff_rev,
            fast_lex,
            schwartz_num,
            unique,
            check_only,
            &mut dst_writer,
        )
    } else {
        sort_with_desc::<LineDesc64>(
            data,
            sep,
            key,
            human,
            version,
            eff_ci,
            eff_rev,
            fast_lex,
            schwartz_num,
            unique,
            check_only,
            &mut dst_writer,
        )
    }
}

#[allow(clippy::too_many_arguments)]
fn sort_with_desc<D: SortLine>(
    data: &[u8],
    sep: Option<u8>,
    key: Option<KeySpec>,
    human: bool,
    version: bool,
    eff_ci: bool,
    eff_rev: bool,
    fast_lex: bool,
    schwartz_num: bool,
    unique: bool,
    check_only: bool,
    dst_writer: &mut IoWriter,
) -> i32 {
    // Build compact line descriptors with Schwartzian pre-parsed u64 keys in a single pass!
    let mut lines: Vec<D> = Vec::with_capacity((data.len() / 16).max(64));
    let mut pos = 0usize;
    while pos < data.len() {
        let end = memchr::memchr(b'\n', &data[pos..])
            .map(|r| pos + r)
            .unwrap_or(data.len());
        let slice = &data[pos..end];
        let mut k = if fast_lex {
            pack_prefix8(slice, eff_ci)
        } else if schwartz_num {
            let ks = extract_sort_key(slice, sep, key);
            let v = if human {
                fast_parse_human_num(ks)
            } else {
                fast_parse_leading_f64(ks)
            };
            f64_to_sortable_u64(v)
        } else if !version {
            pack_prefix8(extract_sort_key(slice, sep, key), eff_ci)
        } else {
            0
        };
        if eff_rev && (fast_lex || schwartz_num || !version) {
            k = !k;
        }
        lines.push(D::make(pos, end - pos, k));
        pos = if end < data.len() { end + 1 } else { data.len() };
    }

    let cmp_desc = |a: &D, b: &D| -> Ordering {
        if fast_lex {
            match a.key().cmp(&b.key()) {
                Ordering::Equal => {
                    let sa = &data[a.start()..a.start() + a.len()];
                    let sb = &data[b.start()..b.start() + b.len()];
                    let ord = if eff_ci {
                        cmp_ascii_ci(sa, sb)
                    } else {
                        sa.cmp(sb)
                    };
                    if eff_rev { ord.reverse() } else { ord }
                }
                o => o,
            }
        } else if schwartz_num {
            match a.key().cmp(&b.key()) {
                Ordering::Equal => {
                    let sa = &data[a.start()..a.start() + a.len()];
                    let sb = &data[b.start()..b.start() + b.len()];
                    let ord = sa.cmp(sb);
                    if eff_rev { ord.reverse() } else { ord }
                }
                o => o,
            }
        } else if version {
            let sa = extract_sort_key(&data[a.start()..a.start() + a.len()], sep, key);
            let sb = extract_sort_key(&data[b.start()..b.start() + b.len()], sep, key);
            let ord = match cmp_version(sa, sb) {
                Ordering::Equal => data[a.start()..a.start() + a.len()]
                    .cmp(&data[b.start()..b.start() + b.len()]),
                o => o,
            };
            if eff_rev { ord.reverse() } else { ord }
        } else {
            match a.key().cmp(&b.key()) {
                Ordering::Equal => {
                    let la = &data[a.start()..a.start() + a.len()];
                    let lb = &data[b.start()..b.start() + b.len()];
                    let sa = extract_sort_key(la, sep, key);
                    let sb = extract_sort_key(lb, sep, key);
                    let primary = if eff_ci {
                        cmp_ascii_ci(sa, sb)
                    } else {
                        sa.cmp(sb)
                    };
                    let ord = if primary == Ordering::Equal {
                        la.cmp(lb)
                    } else {
                        primary
                    };
                    if eff_rev { ord.reverse() } else { ord }
                }
                o => o,
            }
        }
    };

    if check_only {
        for w in lines.windows(2) {
            if cmp_desc(&w[0], &w[1]) == Ordering::Greater {
                return 1;
            }
        }
        return 0;
    }

    // Parallel sort + fast pairwise 2-way merge (only when >= 65k lines; 4 chunks = 2 merge levels!)
    let workers = if lines.len() >= 65_536 {
        max_threads().min(4).min(lines.len() / 16_384).max(1)
    } else {
        1
    };
    if workers > 1 {
        let chunk_sz = lines.len().div_ceil(workers);
        let chunks: Vec<&mut [D]> = lines.chunks_mut(chunk_sz).collect();
        let next_idx = std::sync::atomic::AtomicUsize::new(0);
        let chunk_ptrs: Vec<(usize, usize)> = chunks
            .into_iter()
            .map(|c| (c.as_mut_ptr() as usize, c.len()))
            .collect();
        run_bounded(workers, || {
            loop {
                let idx = next_idx.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if idx >= chunk_ptrs.len() {
                    break;
                }
                let (addr, len) = chunk_ptrs[idx];
                let slice = unsafe { std::slice::from_raw_parts_mut(addr as *mut D, len) };
                slice.sort_unstable_by(&cmp_desc);
            }
        });

        // Pairwise 2-way merge (L1-friendly, branch-predictable)
        let mut ranges: Vec<(usize, usize)> = Vec::with_capacity(workers);
        let mut off = 0;
        while off < lines.len() {
            let end = (off + chunk_sz).min(lines.len());
            ranges.push((off, end));
            off = end;
        }
        let mut scratch = vec![D::zero(); lines.len()];
        let mut src_is_lines = true;
        while ranges.len() > 1 {
            let (src, dst) = if src_is_lines {
                (&lines[..], &mut scratch[..])
            } else {
                (&scratch[..], &mut lines[..])
            };
            let mut next_ranges = Vec::with_capacity(ranges.len().div_ceil(2));
            let mut ri = 0;
            while ri < ranges.len() {
                if ri + 1 < ranges.len() {
                    let (s1, e1) = ranges[ri];
                    let (s2, e2) = ranges[ri + 1];
                    let (mut a, mut b, mut w) = (s1, s2, s1);
                    while a < e1 && b < e2 {
                        if cmp_desc(&src[a], &src[b]) != Ordering::Greater {
                            dst[w] = src[a];
                            a += 1;
                        } else {
                            dst[w] = src[b];
                            b += 1;
                        }
                        w += 1;
                    }
                    if a < e1 {
                        dst[w..w + (e1 - a)].copy_from_slice(&src[a..e1]);
                    } else if b < e2 {
                        dst[w..w + (e2 - b)].copy_from_slice(&src[b..e2]);
                    }
                    next_ranges.push((s1, e2));
                    ri += 2;
                } else {
                    let (s1, e1) = ranges[ri];
                    dst[s1..e1].copy_from_slice(&src[s1..e1]);
                    next_ranges.push((s1, e1));
                    ri += 1;
                }
            }
            ranges = next_ranges;
            src_is_lines = !src_is_lines;
        }
        if !src_is_lines {
            lines = scratch;
        }
    } else {
        lines.sort_unstable_by(&cmp_desc);
    }

    // Emit into single pre-sized buffer -> zero-copy DataSlab!
    let mut out = Vec::with_capacity(data.len() + 16);
    let mut prev: Option<&[u8]> = None;
    for l in &lines {
        let s = &data[l.start()..l.start() + l.len()];
        if unique {
            if let Some(p) = prev {
                let eq = if eff_ci {
                    p.eq_ignore_ascii_case(s)
                } else {
                    p == s
                };
                if eq {
                    continue;
                }
            }
            prev = Some(s);
        }
        out.extend_from_slice(s);
        out.push(b'\n');
    }
    let _ = dst_writer.write_slab(DataSlab::from_vec(out));
    0
}

#[inline(always)]
fn pack_prefix8(s: &[u8], ci: bool) -> u64 {
    let mut arr = [0u8; 8];
    let n = s.len().min(8);
    if ci {
        for i in 0..n {
            arr[i] = s[i].to_ascii_lowercase();
        }
    } else {
        arr[..n].copy_from_slice(&s[..n]);
    }
    u64::from_be_bytes(arr)
}

#[inline]
fn cmp_ascii_ci(a: &[u8], b: &[u8]) -> Ordering {
    for (&x, &y) in a.iter().zip(b.iter()) {
        match x.to_ascii_lowercase().cmp(&y.to_ascii_lowercase()) {
            Ordering::Equal => continue,
            o => return o,
        }
    }
    a.len().cmp(&b.len())
}

fn parse_sort_key(spec: &str) -> Option<KeySpec> {
    let (a, b_opt) = spec
        .split_once(',')
        .map(|(x, y)| (x, Some(y)))
        .unwrap_or((spec, None));
    let mut numeric = false;
    let mut reverse = false;
    let mut fold_case = false;
    let parse_num = |s: &str, num: &mut bool, rev: &mut bool, ci: &mut bool| -> Option<usize> {
        let field_part = s.split('.').next().unwrap_or(s);
        let mut digits = String::new();
        for ch in field_part.chars() {
            if ch.is_ascii_digit() {
                digits.push(ch);
            } else {
                match ch {
                    'n' | 'g' => *num = true,
                    'r' => *rev = true,
                    'f' => *ci = true,
                    _ => {}
                }
            }
        }
        digits.parse::<usize>().ok()
    };
    let start_field = parse_num(a, &mut numeric, &mut reverse, &mut fold_case)?.max(1);
    let end_field = b_opt.and_then(|b| parse_num(b, &mut numeric, &mut reverse, &mut fold_case));
    Some(KeySpec {
        start_field,
        end_field,
        numeric,
        reverse,
        fold_case,
    })
}

fn extract_sort_key<'a>(line: &'a [u8], sep: Option<u8>, key: Option<KeySpec>) -> &'a [u8] {
    let Some(k) = key else {
        return line;
    };
    let start_idx = k.start_field.saturating_sub(1);
    let end_idx = k.end_field.map(|e| e.saturating_sub(1));
    if let Some(d) = sep {
        let mut cur = 0usize;
        let mut f = 0usize;
        let mut start_off = line.len();
        let mut end_off = line.len();
        loop {
            let next = memchr::memchr(d, &line[cur..])
                .map(|r| cur + r)
                .unwrap_or(line.len());
            if f == start_idx {
                start_off = cur;
            }
            if end_idx == Some(f) {
                end_off = next;
                break;
            }
            if next >= line.len() {
                break;
            }
            cur = next + 1;
            f += 1;
        }
        if start_off <= end_off && start_off <= line.len() {
            &line[start_off..end_off]
        } else {
            b""
        }
    } else {
        // Whitespace-separated fields
        let mut f = 0usize;
        let mut i = 0usize;
        let mut start_off = line.len();
        let mut end_off = line.len();
        while i < line.len() {
            while i < line.len() && line[i].is_ascii_whitespace() {
                i += 1;
            }
            if i >= line.len() {
                break;
            }
            let s = i;
            while i < line.len() && !line[i].is_ascii_whitespace() {
                i += 1;
            }
            if f == start_idx {
                start_off = s;
            }
            if end_idx == Some(f) {
                end_off = i;
                break;
            }
            f += 1;
        }
        if start_off <= end_off && start_off <= line.len() {
            &line[start_off..end_off]
        } else {
            b""
        }
    }
}

/// Zero-alloc fast leading number parser (pure-integer fast path takes ~5ns vs ~150ns for `str::parse::<f64>`!).
#[inline]
fn fast_parse_leading_f64(s: &[u8]) -> f64 {
    let mut i = 0;
    while i < s.len() && (s[i] == b' ' || s[i] == b'\t') {
        i += 1;
    }
    if i >= s.len() {
        return 0.0;
    }
    let start = i;
    let neg = if s[i] == b'-' {
        i += 1;
        true
    } else if s[i] == b'+' {
        i += 1;
        false
    } else {
        false
    };
    let d_start = i;
    let mut acc: u64 = 0;
    while i < s.len() && s[i].is_ascii_digit() {
        if i - d_start < 18 {
            acc = acc * 10 + (s[i] - b'0') as u64;
        }
        i += 1;
    }
    let digits = i - d_start;
    if digits > 0 && digits <= 18 && (i >= s.len() || !matches!(s[i], b'.' | b'e' | b'E')) {
        let v = acc as f64;
        return if neg { -v } else { v };
    }
    // General float fallback (fractional / exponent / huge digits)
    let mut end = i;
    if end < s.len() && s[end] == b'.' {
        end += 1;
        while end < s.len() && s[end].is_ascii_digit() {
            end += 1;
        }
    }
    if end < s.len() && (s[end] == b'e' || s[end] == b'E') {
        let save = end;
        end += 1;
        if end < s.len() && (s[end] == b'+' || s[end] == b'-') {
            end += 1;
        }
        let exp_d = end;
        while end < s.len() && s[end].is_ascii_digit() {
            end += 1;
        }
        if end == exp_d {
            end = save;
        }
    }
    std::str::from_utf8(&s[start..end])
        .ok()
        .and_then(|t| t.parse::<f64>().ok())
        .unwrap_or(0.0)
}

#[inline]
fn fast_parse_human_num(s: &[u8]) -> f64 {
    let mut end = s.len();
    while end > 0 && s[end - 1].is_ascii_whitespace() {
        end -= 1;
    }
    let t = &s[..end];
    let v = fast_parse_leading_f64(t);
    let mult = match t.last().map(|b| b.to_ascii_uppercase()) {
        Some(b'K') => 1024.0,
        Some(b'M') => 1024.0 * 1024.0,
        Some(b'G') => 1024.0 * 1024.0 * 1024.0,
        Some(b'T') => 1024.0 * 1024.0 * 1024.0 * 1024.0,
        _ => 1.0,
    };
    v * mult
}

fn cmp_version(a: &[u8], b: &[u8]) -> Ordering {
    let (mut i, mut j) = (0, 0);
    while i < a.len() && j < b.len() {
        if a[i].is_ascii_digit() && b[j].is_ascii_digit() {
            let si = i;
            while i < a.len() && a[i].is_ascii_digit() {
                i += 1;
            }
            let sj = j;
            while j < b.len() && b[j].is_ascii_digit() {
                j += 1;
            }
            let na = std::str::from_utf8(&a[si..i]).unwrap_or("0").parse::<u128>().unwrap_or(0);
            let nb = std::str::from_utf8(&b[sj..j]).unwrap_or("0").parse::<u128>().unwrap_or(0);
            match na.cmp(&nb) {
                Ordering::Equal => continue,
                o => return o,
            }
        } else {
            match a[i].cmp(&b[j]) {
                Ordering::Equal => {
                    i += 1;
                    j += 1;
                }
                o => return o,
            }
        }
    }
    a.len().cmp(&b.len())
}

// ────────────────────────────────────────────────────────────────────────────
// sed: Full POSIX/agent sed (`-n`, `-e`, `-E`, `-i`, addresses, `s///`, `p`, `d`, `q`, `y///`, `=`)
// ────────────────────────────────────────────────────────────────────────────

#[derive(Clone)]
enum SedAddr {
    Line(usize),
    Last,
    Regex(Regex),
}

struct SedCmd {
    addr1: Option<SedAddr>,
    addr2: Option<SedAddr>,
    negate: bool,
    in_range: bool,
    op: SedOp,
}

enum SedOp {
    Print,
    Delete,
    Quit,
    LineNumber,
    Subst {
        re: Regex,
        rep: String,
        lit_pat: Option<Vec<u8>>,
        lit_rep: Option<Vec<u8>>,
        global: bool,
        print: bool,
        nth: usize,
    },
    Translit([u8; 256]),
    Append(String),
    Insert(String),
    Change(String),
}

fn try_literal_sed_pat(pat: &str, ci: bool) -> Option<Vec<u8>> {
    if ci || pat.is_empty() {
        return None;
    }
    if pat
        .bytes()
        .any(|b| matches!(b, b'^' | b'$' | b'.' | b'*' | b'+' | b'?' | b'(' | b')' | b'[' | b']' | b'{' | b'}' | b'|' | b'\\'))
    {
        return None;
    }
    Some(pat.as_bytes().to_vec())
}

fn try_literal_sed_rep(rep: &str) -> Option<Vec<u8>> {
    let b = rep.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'&' {
            return None;
        }
        if b[i] == b'\\' && i + 1 < b.len() {
            match b[i + 1] {
                b'0'..=b'9' => return None,
                b'n' => out.push(b'\n'),
                b't' => out.push(b'\t'),
                b'r' => out.push(b'\r'),
                c => out.push(c),
            }
            i += 2;
        } else {
            out.push(b[i]);
            i += 1;
        }
    }
    Some(out)
}

pub fn cmd_sed(
    args: &[String],
    state: &ShellState,
    io: &mut IoTable,
    cancel: &Arc<CancelToken>,
) -> i32 {
    let mut quiet = false;
    let mut in_place: Option<String> = None;
    let mut scripts: Vec<String> = Vec::new();
    let mut files: Vec<String> = Vec::new();

    let mut i = 0;
    while i < args.len() {
        let a = &args[i];
        if a == "-n" || a == "--quiet" || a == "--silent" {
            quiet = true;
            i += 1;
        } else if a == "-E" || a == "-r" || a == "--regexp-extended" {
            i += 1;
        } else if a == "-e" {
            if let Some(s) = args.get(i + 1) {
                scripts.push(s.clone());
            }
            i += 2;
        } else if let Some(s) = a.strip_prefix("-e") {
            scripts.push(s.to_string());
            i += 1;
        } else if a == "-i" {
            in_place = Some(String::new());
            i += 1;
        } else if let Some(suf) = a.strip_prefix("-i") {
            in_place = Some(suf.to_string());
            i += 1;
        } else if a == "--" {
            files.extend(args[i + 1..].iter().cloned());
            break;
        } else if a.starts_with('-') && a.len() > 1 {
            for b in a[1..].bytes() {
                match b {
                    b'n' => quiet = true,
                    b'i' => in_place = Some(String::new()),
                    _ => {}
                }
            }
            i += 1;
        } else if scripts.is_empty() {
            scripts.push(a.clone());
            i += 1;
        } else {
            files.push(a.clone());
            i += 1;
        }
    }

    if scripts.is_empty() {
        let _ = writeln!(io.stderr, "sed: missing script");
        return 1;
    }

    let mut cmds = match parse_sed_scripts(&scripts) {
        Ok(c) => c,
        Err(e) => {
            let _ = writeln!(io.stderr, "sed: {e}");
            return 1;
        }
    };

    let run_on_bytes = |data: &[u8], cmds: &mut [SedCmd], out: &mut Vec<u8>| {
        // ── Whole-Buffer SIMD `memmem` Fast Path for unconditional `s/literal/literal/g` ──
        if !quiet && cmds.len() == 1 && cmds[0].addr1.is_none() && cmds[0].addr2.is_none() && !cmds[0].negate {
            if let SedOp::Subst {
                lit_pat: Some(ref pat),
                lit_rep: Some(ref rep),
                global: true,
                print: false,
                ..
            } = cmds[0].op
            {
                if !pat.contains(&b'\n') {
                    let finder = memchr::memmem::Finder::new(pat);
                    let mut last = 0usize;
                    for pos in finder.find_iter(data) {
                        out.extend_from_slice(&data[last..pos]);
                        out.extend_from_slice(rep);
                        last = pos + pat.len();
                    }
                    out.extend_from_slice(&data[last..]);
                    return;
                }
            }
        }

        // Pre-split lines with zero-copy slices so `$` (last line) is exact
        let mut line_slices: Vec<&[u8]> = Vec::with_capacity((data.len() / 64).max(16));
        let mut pos = 0;
        while pos < data.len() {
            let end = memchr::memchr(b'\n', &data[pos..])
                .map(|r| pos + r)
                .unwrap_or(data.len());
            line_slices.push(&data[pos..end]);
            pos = if end < data.len() { end + 1 } else { data.len() };
        }
        let total_lines = line_slices.len();

        // Pre-allocate one reusable Captures per regex Subst command (avoids 300k allocs!)
        let mut caps_pool: Vec<Option<regex_automata::util::captures::Captures>> = cmds
            .iter()
            .map(|c| match &c.op {
                SedOp::Subst { re, .. } => Some(re.create_captures()),
                _ => None,
            })
            .collect();

        for cmd in cmds.iter_mut() {
            cmd.in_range = false;
        }

        let mut work_a: Vec<u8> = Vec::with_capacity(256);
        let mut work_b: Vec<u8> = Vec::with_capacity(256);
        let mut appends: Vec<usize> = Vec::new();

        for (idx, &raw_line) in line_slices.iter().enumerate() {
            if cancel.is_cancelled() {
                break;
            }
            let lineno = idx + 1;
            let is_last = lineno == total_lines;
            let mut modified = false;
            let mut deleted = false;
            let mut quit = false;
            appends.clear();

            for (ci, cmd) in cmds.iter_mut().enumerate() {
                let cur: &[u8] = if modified { &work_a } else { raw_line };
                let mut matched = sed_addr_matches_bytes(cmd, lineno, is_last, cur);
                if cmd.negate {
                    matched = !matched;
                }
                if !matched {
                    continue;
                }
                match &cmd.op {
                    SedOp::Print => {
                        out.extend_from_slice(cur);
                        out.push(b'\n');
                    }
                    SedOp::Delete => {
                        deleted = true;
                        break;
                    }
                    SedOp::Quit => {
                        quit = true;
                        break;
                    }
                    SedOp::LineNumber => {
                        let _ = writeln!(out, "{lineno}");
                    }
                    SedOp::Subst {
                        re,
                        rep,
                        lit_pat,
                        lit_rep,
                        global,
                        print,
                        nth,
                    } => {
                        let did_sub = if let (Some(lp), Some(lr)) = (lit_pat, lit_rep) {
                            sed_subst_lit_bytes(cur, lp, lr, *global, *nth, &mut work_b)
                        } else {
                            let caps = caps_pool[ci].as_mut().unwrap();
                            sed_subst_bytes(re, caps, cur, rep, *global, *nth, &mut work_b)
                        };
                        if did_sub {
                            std::mem::swap(&mut work_a, &mut work_b);
                            modified = true;
                            if *print {
                                out.extend_from_slice(&work_a);
                                out.push(b'\n');
                            }
                        }
                    }
                    SedOp::Translit(lut) => {
                        work_b.clear();
                        work_b.reserve(cur.len());
                        for &b in cur {
                            work_b.push(lut[b as usize]);
                        }
                        std::mem::swap(&mut work_a, &mut work_b);
                        modified = true;
                    }
                    SedOp::Append(_) => appends.push(ci),
                    SedOp::Insert(txt) => {
                        out.extend_from_slice(txt.as_bytes());
                        out.push(b'\n');
                    }
                    SedOp::Change(txt) => {
                        out.extend_from_slice(txt.as_bytes());
                        out.push(b'\n');
                        deleted = true;
                        break;
                    }
                }
            }

            if !deleted && !quiet {
                let cur: &[u8] = if modified { &work_a } else { raw_line };
                out.extend_from_slice(cur);
                out.push(b'\n');
            }
            for &ci in &appends {
                if let SedOp::Append(ref txt) = cmds[ci].op {
                    out.extend_from_slice(txt.as_bytes());
                    out.push(b'\n');
                }
            }
            if quit {
                break;
            }
        }
    };

    if files.is_empty() {
        let Ok(slab) = io.stdin.read_all_slab() else {
            return 1;
        };
        let mut out = Vec::with_capacity(slab.len() + 64);
        run_on_bytes(slab.as_slice(), &mut cmds, &mut out);
        let _ = io.stdout.write_slab(DataSlab::from_vec(out));
        return 0;
    }

    let mut status = 0;
    for f in &files {
        let path = resolve_path(&state.cwd, f);
        let slab = if f == "-" {
            match io.stdin.read_all_slab() {
                Ok(s) => s,
                Err(_) => return 1,
            }
        } else {
            match IoReader::open_path(&path).and_then(|mut r| r.read_all_slab()) {
                Ok(s) => s,
                Err(e) => {
                    let _ = writeln!(io.stderr, "sed: {f}: {e}");
                    status = 1;
                    continue;
                }
            }
        };
        let mut out = Vec::with_capacity(slab.len() + 64);
        run_on_bytes(slab.as_slice(), &mut cmds, &mut out);
        if let Some(ref suf) = in_place {
            if !suf.is_empty() {
                let bak = format!("{}{suf}", path.to_string_lossy());
                let _ = std::fs::write(&bak, slab.as_slice());
            }
            if let Err(e) = std::fs::write(&path, &out) {
                let _ = writeln!(io.stderr, "sed: {f}: {e}");
                status = 1;
            }
        } else {
            let _ = io.stdout.write_slab(DataSlab::from_vec(out));
        }
    }
    status
}

fn sed_addr_matches_bytes(cmd: &mut SedCmd, lineno: usize, is_last: bool, line: &[u8]) -> bool {
    let check_one = |a: &SedAddr| -> bool {
        match a {
            SedAddr::Line(n) => lineno == *n,
            SedAddr::Last => is_last,
            SedAddr::Regex(re) => re.is_match(line),
        }
    };
    match (&cmd.addr1, &cmd.addr2) {
        (None, None) => true,
        (Some(a1), None) => check_one(a1),
        (Some(a1), Some(a2)) => {
            if !cmd.in_range {
                if check_one(a1) {
                    if !matches!(a2, SedAddr::Line(n) if *n <= lineno) {
                        cmd.in_range = true;
                    }
                    true
                } else {
                    false
                }
            } else {
                let ended = match a2 {
                    SedAddr::Line(n) => lineno >= *n,
                    _ => check_one(a2),
                };
                if ended {
                    cmd.in_range = false;
                }
                true
            }
        }
        (None, Some(_)) => true,
    }
}

fn sed_subst_lit_bytes(
    line: &[u8],
    pat: &[u8],
    rep: &[u8],
    global: bool,
    nth: usize,
    out: &mut Vec<u8>,
) -> bool {
    let Some(first) = memchr::memmem::find(line, pat) else {
        return false;
    };
    out.clear();
    out.reserve(line.len() + rep.len());
    if global {
        let mut last = 0usize;
        let mut pos = first;
        loop {
            out.extend_from_slice(&line[last..pos]);
            out.extend_from_slice(rep);
            last = pos + pat.len();
            match memchr::memmem::find(&line[last..], pat) {
                Some(rel) => pos = last + rel,
                None => break,
            }
        }
        out.extend_from_slice(&line[last..]);
        return true;
    }
    let mut count = 1usize;
    let mut pos = first;
    while count < nth {
        let next_start = pos + pat.len();
        if next_start > line.len() {
            return false;
        }
        match memchr::memmem::find(&line[next_start..], pat) {
            Some(rel) => {
                pos = next_start + rel;
                count += 1;
            }
            None => return false,
        }
    }
    out.extend_from_slice(&line[..pos]);
    out.extend_from_slice(rep);
    out.extend_from_slice(&line[pos + pat.len()..]);
    true
}

fn sed_subst_bytes(
    re: &Regex,
    caps: &mut regex_automata::util::captures::Captures,
    bytes: &[u8],
    rep: &str,
    global: bool,
    nth: usize,
    out: &mut Vec<u8>,
) -> bool {
    out.clear();
    let mut pos = 0usize;
    let mut count = 0usize;
    let mut replaced = false;

    while pos <= bytes.len() {
        let input = regex_automata::Input::new(bytes).span(pos..bytes.len());
        re.captures(input, caps);
        let Some(m) = caps.get_match() else {
            break;
        };
        count += 1;
        out.extend_from_slice(&bytes[pos..m.start()]);
        if global || count == nth {
            expand_sed_rep_bytes(rep, bytes, caps, out);
            replaced = true;
            if !global {
                out.extend_from_slice(&bytes[m.end()..]);
                return true;
            }
        } else {
            out.extend_from_slice(&bytes[m.start()..m.end()]);
        }
        if m.end() == pos {
            if pos < bytes.len() {
                out.push(bytes[pos]);
                pos += 1;
            } else {
                break;
            }
        } else {
            pos = m.end();
        }
    }
    if replaced {
        out.extend_from_slice(&bytes[pos..]);
        true
    } else {
        false
    }
}

fn expand_sed_rep_bytes(
    rep: &str,
    line: &[u8],
    caps: &regex_automata::util::captures::Captures,
    out: &mut Vec<u8>,
) {
    let b = rep.as_bytes();
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'\\' && i + 1 < b.len() {
            i += 1;
            match b[i] {
                b'n' => out.push(b'\n'),
                b't' => out.push(b'\t'),
                b'r' => out.push(b'\r'),
                b'0'..=b'9' => {
                    let g = (b[i] - b'0') as usize;
                    if let Some(sp) = caps.get_group(g) {
                        out.extend_from_slice(&line[sp.start..sp.end]);
                    }
                }
                c => out.push(c),
            }
            i += 1;
        } else if b[i] == b'&' {
            if let Some(m) = caps.get_match() {
                out.extend_from_slice(&line[m.start()..m.end()]);
            }
            i += 1;
        } else {
            out.push(b[i]);
            i += 1;
        }
    }
}

fn parse_sed_scripts(scripts: &[String]) -> Result<Vec<SedCmd>, String> {
    let mut cmds = Vec::new();
    for script in scripts {
        let mut pos = 0usize;
        let b = script.as_bytes();
        while pos < b.len() {
            while pos < b.len() && matches!(b[pos], b' ' | b'\t' | b'\r' | b'\n' | b';') {
                pos += 1;
            }
            if pos >= b.len() {
                break;
            }
            if b[pos] == b'#' {
                while pos < b.len() && b[pos] != b'\n' {
                    pos += 1;
                }
                continue;
            }
            let addr1 = parse_sed_addr(script, &mut pos)?;
            let mut addr2 = None;
            while pos < b.len() && (b[pos] == b' ' || b[pos] == b'\t') {
                pos += 1;
            }
            if pos < b.len() && b[pos] == b',' {
                pos += 1;
                addr2 = parse_sed_addr(script, &mut pos)?;
            }
            while pos < b.len() && (b[pos] == b' ' || b[pos] == b'\t') {
                pos += 1;
            }
            let negate = if pos < b.len() && b[pos] == b'!' {
                pos += 1;
                true
            } else {
                false
            };
            while pos < b.len() && (b[pos] == b' ' || b[pos] == b'\t') {
                pos += 1;
            }
            if pos >= b.len() {
                break;
            }
            let op_ch = b[pos];
            pos += 1;
            let op = match op_ch {
                b'p' => SedOp::Print,
                b'd' => SedOp::Delete,
                b'q' | b'Q' => SedOp::Quit,
                b'=' => SedOp::LineNumber,
                b's' => {
                    if pos >= b.len() {
                        return Err("unterminated 's' command".into());
                    }
                    let delim = b[pos];
                    pos += 1;
                    let pat = read_sed_delim(script, &mut pos, delim)?;
                    let rep = read_sed_delim(script, &mut pos, delim)?;
                    let mut global = false;
                    let mut print = false;
                    let mut ci = false;
                    let mut nth = 1usize;
                    while pos < b.len() && !matches!(b[pos], b';' | b'\n' | b' ' | b'\t') {
                        match b[pos] {
                            b'g' => global = true,
                            b'p' => print = true,
                            b'i' | b'I' => ci = true,
                            b'1'..=b'9' => nth = (b[pos] - b'0') as usize,
                            _ => {}
                        }
                        pos += 1;
                    }
                    let lit_pat = try_literal_sed_pat(&pat, ci);
                    let lit_rep = try_literal_sed_rep(&rep);
                    let full_pat = if ci { format!("(?i){pat}") } else { pat };
                    let re = Regex::new(&full_pat).map_err(|e| format!("bad regex: {e}"))?;
                    SedOp::Subst {
                        re,
                        rep,
                        lit_pat,
                        lit_rep,
                        global,
                        print,
                        nth,
                    }
                }
                b'y' => {
                    if pos >= b.len() {
                        return Err("unterminated 'y' command".into());
                    }
                    let delim = b[pos];
                    pos += 1;
                    let src = read_sed_delim(script, &mut pos, delim)?;
                    let dst = read_sed_delim(script, &mut pos, delim)?;
                    if src.len() != dst.len() {
                        return Err("'y' strings must have equal length".into());
                    }
                    let mut lut = [0u8; 256];
                    for k in 0..256 {
                        lut[k] = k as u8;
                    }
                    for (&s, &d) in src.as_bytes().iter().zip(dst.as_bytes().iter()) {
                        lut[s as usize] = d;
                    }
                    SedOp::Translit(lut)
                }
                b'a' | b'i' | b'c' => {
                    if pos < b.len() && b[pos] == b'\\' {
                        pos += 1;
                    }
                    if pos < b.len() && b[pos] == b'\n' {
                        pos += 1;
                    } else if pos < b.len() && b[pos] == b' ' {
                        pos += 1;
                    }
                    let start = pos;
                    while pos < b.len() && b[pos] != b'\n' {
                        pos += 1;
                    }
                    let txt = script[start..pos].to_string();
                    match op_ch {
                        b'a' => SedOp::Append(txt),
                        b'i' => SedOp::Insert(txt),
                        _ => SedOp::Change(txt),
                    }
                }
                other => return Err(format!("unsupported sed command '{}'", other as char)),
            };
            cmds.push(SedCmd {
                addr1,
                addr2,
                negate,
                in_range: false,
                op,
            });
        }
    }
    Ok(cmds)
}

fn parse_sed_addr(script: &str, pos: &mut usize) -> Result<Option<SedAddr>, String> {
    let b = script.as_bytes();
    while *pos < b.len() && (b[*pos] == b' ' || b[*pos] == b'\t') {
        *pos += 1;
    }
    if *pos >= b.len() {
        return Ok(None);
    }
    if b[*pos] == b'$' {
        *pos += 1;
        return Ok(Some(SedAddr::Last));
    }
    if b[*pos].is_ascii_digit() {
        let s = *pos;
        while *pos < b.len() && b[*pos].is_ascii_digit() {
            *pos += 1;
        }
        let n = script[s..*pos].parse::<usize>().map_err(|e| e.to_string())?;
        return Ok(Some(SedAddr::Line(n)));
    }
    if b[*pos] == b'/' {
        *pos += 1;
        let pat = read_sed_delim(script, pos, b'/')?;
        let re = Regex::new(&pat).map_err(|e| format!("bad address regex: {e}"))?;
        return Ok(Some(SedAddr::Regex(re)));
    }
    Ok(None)
}

fn read_sed_delim(script: &str, pos: &mut usize, delim: u8) -> Result<String, String> {
    let b = script.as_bytes();
    let mut out = String::new();
    while *pos < b.len() {
        if b[*pos] == b'\\' && *pos + 1 < b.len() {
            if b[*pos + 1] == delim {
                out.push(delim as char);
                *pos += 2;
                continue;
            }
            out.push('\\');
            out.push(b[*pos + 1] as char);
            *pos += 2;
            continue;
        }
        if b[*pos] == delim {
            *pos += 1;
            return Ok(out);
        }
        let ch = script[*pos..].chars().next().unwrap();
        out.push(ch);
        *pos += ch.len_utf8();
    }
    Err("unterminated sed delimiter".into())
}


// ────────────────────────────────────────────────────────────────────────────
// awk: delegated to pre-compiled AST engine in `awk_engine.rs`
// ────────────────────────────────────────────────────────────────────────────
pub use crate::awk_engine::cmd_awk;

// ────────────────────────────────────────────────────────────────────────────
// cmp: RAM-bandwidth zero-copy mmap byte compare
// ────────────────────────────────────────────────────────────────────────────

pub fn cmd_cmp(args: &[String], state: &ShellState, io: &mut IoTable) -> i32 {
    let mut silent = false;
    let mut files = Vec::new();
    for a in args {
        if a == "-s" || a == "--quiet" || a == "--silent" {
            silent = true;
        } else if !a.starts_with('-') {
            files.push(a.as_str());
        }
    }
    if files.len() < 2 {
        let _ = writeln!(io.stderr, "cmp: missing operand");
        return 2;
    }
    let s1 = match IoReader::open_path(&resolve_path(&state.cwd, files[0]))
        .and_then(|mut r| r.read_all_slab())
    {
        Ok(s) => s,
        Err(e) => {
            if !silent {
                let _ = writeln!(io.stderr, "cmp: {}: {e}", files[0]);
            }
            return 2;
        }
    };
    let s2 = match IoReader::open_path(&resolve_path(&state.cwd, files[1]))
        .and_then(|mut r| r.read_all_slab())
    {
        Ok(s) => s,
        Err(e) => {
            if !silent {
                let _ = writeln!(io.stderr, "cmp: {}: {e}", files[1]);
            }
            return 2;
        }
    };
    let a = s1.as_slice();
    let b = s2.as_slice();
    if a == b {
        return 0;
    }
    if !silent {
        let min_len = a.len().min(b.len());
        let mut diff_pos = min_len;
        // 64-byte chunk scan (auto-vectorizes to AVX2)
        let mut i = 0;
        while i + 64 <= min_len {
            if a[i..i + 64] != b[i..i + 64] {
                for j in i..i + 64 {
                    if a[j] != b[j] {
                        diff_pos = j;
                        break;
                    }
                }
                break;
            }
            i += 64;
        }
        if diff_pos == min_len {
            for j in i..min_len {
                if a[j] != b[j] {
                    diff_pos = j;
                    break;
                }
            }
        }
        if diff_pos < min_len {
            let line = maxgrep::simd::count_byte(b'\n', &a[..diff_pos]) + 1;
            let _ = writeln!(
                io.stdout,
                "{} {} differ: byte {}, line {}",
                files[0],
                files[1],
                diff_pos + 1,
                line
            );
        } else {
            let shorter = if a.len() < b.len() { files[0] } else { files[1] };
            let _ = writeln!(io.stderr, "cmp: EOF on {shorter}");
        }
    }
    1
}

// ────────────────────────────────────────────────────────────────────────────
// diff: wyhash-hashed Myers/LCS unified diff (-u) — #1 format AI agents use
// ────────────────────────────────────────────────────────────────────────────

pub fn cmd_diff(args: &[String], state: &ShellState, io: &mut IoTable) -> i32 {
    let mut brief = false;
    let mut context = 3usize;
    let mut files = Vec::new();
    for a in args {
        if a == "-q" || a == "--brief" {
            brief = true;
        } else if a == "-u" || a == "--unified" {
            context = 3;
        } else if let Some(u) = a.strip_prefix("-U") {
            context = u.parse().unwrap_or(3);
        } else if !a.starts_with('-') {
            files.push(a.as_str());
        }
    }
    if files.len() < 2 {
        let _ = writeln!(io.stderr, "diff: missing operand");
        return 2;
    }
    let s1 = match IoReader::open_path(&resolve_path(&state.cwd, files[0]))
        .and_then(|mut r| r.read_all_slab())
    {
        Ok(s) => s,
        Err(e) => {
            let _ = writeln!(io.stderr, "diff: {}: {e}", files[0]);
            return 2;
        }
    };
    let s2 = match IoReader::open_path(&resolve_path(&state.cwd, files[1]))
        .and_then(|mut r| r.read_all_slab())
    {
        Ok(s) => s,
        Err(e) => {
            let _ = writeln!(io.stderr, "diff: {}: {e}", files[1]);
            return 2;
        }
    };
    if s1.as_slice() == s2.as_slice() {
        return 0;
    }
    if brief {
        let _ = writeln!(io.stdout, "Files {} and {} differ", files[0], files[1]);
        return 1;
    }

    fn split_lines(b: &[u8]) -> Vec<&[u8]> {
        if b.is_empty() {
            return Vec::new();
        }
        let mut out = Vec::new();
        let mut pos = 0;
        while pos < b.len() {
            let end = memchr::memchr(b'\n', &b[pos..])
                .map(|r| pos + r)
                .unwrap_or(b.len());
            out.push(&b[pos..end]);
            pos = if end < b.len() { end + 1 } else { b.len() };
        }
        out
    }

    let a = split_lines(s1.as_slice());
    let b = split_lines(s2.as_slice());
    let ha: Vec<u64> = a.iter().map(|l| wyhash(l, 0xD1FF)).collect();
    let hb: Vec<u64> = b.iter().map(|l| wyhash(l, 0xD1FF)).collect();

    // Trim common prefix & suffix (O(N), handles huge files with small edits instantaneously!)
    let mut pref = 0;
    while pref < a.len() && pref < b.len() && ha[pref] == hb[pref] && a[pref] == b[pref] {
        pref += 1;
    }
    let mut suff = 0;
    while pref + suff < a.len()
        && pref + suff < b.len()
        && ha[a.len() - 1 - suff] == hb[b.len() - 1 - suff]
        && a[a.len() - 1 - suff] == b[b.len() - 1 - suff]
    {
        suff += 1;
    }

    let ma = &ha[pref..a.len() - suff];
    let mb = &hb[pref..b.len() - suff];
    let ops = myers_diff_hashes(ma, mb);

    // Build full edit list `(kind, a_idx, b_idx)`
    // kind: 0 = equal, 1 = delete, 2 = insert
    let mut full: Vec<(u8, usize, usize)> = Vec::with_capacity(a.len() + b.len());
    for i in 0..pref {
        full.push((0, i, i));
    }
    for (k, ai, bi) in ops {
        full.push((k, pref + ai, pref + bi));
    }
    for i in 0..suff {
        full.push((0, a.len() - suff + i, b.len() - suff + i));
    }

    // Group into unified diff hunks
    let mut out = Vec::new();
    let _ = writeln!(out, "--- {}", files[0]);
    let _ = writeln!(out, "+++ {}", files[1]);

    let mut idx = 0;
    while idx < full.len() {
        if full[idx].0 == 0 {
            idx += 1;
            continue;
        }
        let h_start = idx.saturating_sub(context);
        let mut h_end = idx;
        while h_end < full.len() {
            if full[h_end].0 != 0 {
                h_end += 1;
                continue;
            }
            // Look ahead up to 2*context+1 for another change
            let look = (h_end + context * 2 + 1).min(full.len());
            if full[h_end..look].iter().any(|e| e.0 != 0) {
                h_end += 1;
            } else {
                h_end = (h_end + context).min(full.len());
                break;
            }
        }
        let hunk = &full[h_start..h_end];
        let a_cnt = hunk.iter().filter(|e| e.0 != 2).count();
        let b_cnt = hunk.iter().filter(|e| e.0 != 1).count();
        let a_start = hunk.iter().find(|e| e.0 != 2).map(|e| e.1 + 1).unwrap_or(1);
        let b_start = hunk.iter().find(|e| e.0 != 1).map(|e| e.2 + 1).unwrap_or(1);
        let _ = writeln!(out, "@@ -{a_start},{a_cnt} +{b_start},{b_cnt} @@");
        for &(k, ai, bi) in hunk {
            match k {
                0 => {
                    out.push(b' ');
                    out.extend_from_slice(a[ai]);
                    out.push(b'\n');
                }
                1 => {
                    out.push(b'-');
                    out.extend_from_slice(a[ai]);
                    out.push(b'\n');
                }
                _ => {
                    out.push(b'+');
                    out.extend_from_slice(b[bi]);
                    out.push(b'\n');
                }
            }
        }
        idx = h_end;
    }

    let _ = io.stdout.write_all(&out);
    1
}

/// Myers O(ND) shortest edit script over 64-bit hashed lines.
fn myers_diff_hashes(a: &[u64], b: &[u64]) -> Vec<(u8, usize, usize)> {
    let n = a.len();
    let m = b.len();
    let max = n + m;
    if max == 0 {
        return Vec::new();
    }
    // Cap Myers search to avoid quadratic blowup on huge completely-different files
    if max > 16000 {
        let mut out = Vec::with_capacity(max);
        for i in 0..n {
            out.push((1, i, 0));
        }
        for j in 0..m {
            out.push((2, n, j));
        }
        return out;
    }
    let offset = max as isize;
    let mut v = vec![0usize; 2 * max + 1];
    let mut trace: Vec<Vec<usize>> = Vec::new();

    'outer: for d in 0..=max {
        trace.push(v.clone());
        let d_i = d as isize;
        let mut k = -d_i;
        while k <= d_i {
            let ki = (k + offset) as usize;
            let mut x = if k == -d_i || (k != d_i && v[ki - 1] < v[ki + 1]) {
                v[ki + 1]
            } else {
                v[ki - 1] + 1
            };
            let mut y = (x as isize - k) as usize;
            while x < n && y < m && a[x] == b[y] {
                x += 1;
                y += 1;
            }
            v[ki] = x;
            if x >= n && y >= m {
                break 'outer;
            }
            k += 2;
        }
    }

    // Backtrack
    let mut ops = Vec::new();
    let mut x = n;
    let mut y = m;
    for d in (0..trace.len()).rev() {
        let vd = &trace[d];
        let d_i = d as isize;
        let k = x as isize - y as isize;
        let ki = (k + offset) as usize;
        let prev_k = if d == 0 {
            0
        } else if k == -d_i || (k != d_i && vd[ki - 1] < vd[ki + 1]) {
            k + 1
        } else {
            k - 1
        };
        let prev_x = if d == 0 { 0 } else { vd[(prev_k + offset) as usize] };
        let prev_y = (prev_x as isize - prev_k) as usize;
        while x > prev_x && y > prev_y {
            x -= 1;
            y -= 1;
            ops.push((0, x, y));
        }
        if d > 0 {
            if x == prev_x {
                y -= 1;
                ops.push((2, x, y));
            } else {
                x -= 1;
                ops.push((1, x, y));
            }
        }
    }
    ops.reverse();
    ops
}

// ────────────────────────────────────────────────────────────────────────────
// comm, join, shuf, split
// ────────────────────────────────────────────────────────────────────────────

pub fn cmd_comm(args: &[String], state: &ShellState, io: &mut IoTable) -> i32 {
    let mut hide1 = false;
    let mut hide2 = false;
    let mut hide3 = false;
    let mut files = Vec::new();
    for a in args {
        if a.starts_with('-') && a.len() > 1 {
            for b in a[1..].bytes() {
                match b {
                    b'1' => hide1 = true,
                    b'2' => hide2 = true,
                    b'3' => hide3 = true,
                    _ => {}
                }
            }
        } else {
            files.push(a.as_str());
        }
    }
    if files.len() < 2 {
        return 1;
    }
    let Ok(s1) = IoReader::open_path(&resolve_path(&state.cwd, files[0]))
        .and_then(|mut r| r.read_all_slab())
    else {
        return 1;
    };
    let Ok(s2) = IoReader::open_path(&resolve_path(&state.cwd, files[1]))
        .and_then(|mut r| r.read_all_slab())
    else {
        return 1;
    };
    let a: Vec<&[u8]> = s1.as_slice().split(|&b| b == b'\n').filter(|l| !l.is_empty()).collect();
    let b: Vec<&[u8]> = s2.as_slice().split(|&b| b == b'\n').filter(|l| !l.is_empty()).collect();
    let (mut i, mut j) = (0, 0);
    let mut out = Vec::new();
    while i < a.len() && j < b.len() {
        match a[i].cmp(b[j]) {
            Ordering::Less => {
                if !hide1 {
                    out.extend_from_slice(a[i]);
                    out.push(b'\n');
                }
                i += 1;
            }
            Ordering::Greater => {
                if !hide2 {
                    if !hide1 {
                        out.push(b'\t');
                    }
                    out.extend_from_slice(b[j]);
                    out.push(b'\n');
                }
                j += 1;
            }
            Ordering::Equal => {
                if !hide3 {
                    if !hide1 {
                        out.push(b'\t');
                    }
                    if !hide2 {
                        out.push(b'\t');
                    }
                    out.extend_from_slice(a[i]);
                    out.push(b'\n');
                }
                i += 1;
                j += 1;
            }
        }
    }
    while i < a.len() {
        if !hide1 {
            out.extend_from_slice(a[i]);
            out.push(b'\n');
        }
        i += 1;
    }
    while j < b.len() {
        if !hide2 {
            if !hide1 {
                out.push(b'\t');
            }
            out.extend_from_slice(b[j]);
            out.push(b'\n');
        }
        j += 1;
    }
    let _ = io.stdout.write_all(&out);
    0
}

pub fn cmd_join(args: &[String], state: &ShellState, io: &mut IoTable) -> i32 {
    let files: Vec<&str> = args
        .iter()
        .filter(|a| !a.starts_with('-'))
        .map(|s| s.as_str())
        .collect();
    if files.len() < 2 {
        return 1;
    }
    let Ok(s1) = IoReader::open_path(&resolve_path(&state.cwd, files[0]))
        .and_then(|mut r| r.read_all_slab())
    else {
        return 1;
    };
    let Ok(s2) = IoReader::open_path(&resolve_path(&state.cwd, files[1]))
        .and_then(|mut r| r.read_all_slab())
    else {
        return 1;
    };
    let mut map2: HashMap<&str, Vec<&str>> = HashMap::new();
    let t2 = String::from_utf8_lossy(s2.as_slice());
    for line in t2.lines() {
        let mut it = line.split_whitespace();
        if let Some(k) = it.next() {
            let rest = line[k.len()..].trim_start();
            map2.entry(k).or_default().push(rest);
        }
    }
    let t1 = String::from_utf8_lossy(s1.as_slice());
    let mut out = String::new();
    for line in t1.lines() {
        let mut it = line.split_whitespace();
        if let Some(k) = it.next() {
            let rest1 = line[k.len()..].trim_start();
            if let Some(matches) = map2.get(k) {
                for r2 in matches {
                    out.push_str(k);
                    if !rest1.is_empty() {
                        out.push(' ');
                        out.push_str(rest1);
                    }
                    if !r2.is_empty() {
                        out.push(' ');
                        out.push_str(r2);
                    }
                    out.push('\n');
                }
            }
        }
    }
    let _ = io.stdout.write_all(out.as_bytes());
    0
}

pub fn cmd_shuf(args: &[String], state: &ShellState, io: &mut IoTable) -> i32 {
    let mut head_count: Option<usize> = None;
    let mut file: Option<&str> = None;
    let mut i = 0;
    while i < args.len() {
        if args[i] == "-n" {
            if let Some(v) = args.get(i + 1) {
                head_count = v.parse().ok();
            }
            i += 2;
        } else if !args[i].starts_with('-') {
            file = Some(args[i].as_str());
            i += 1;
        } else {
            i += 1;
        }
    }
    let slab = match file {
        Some(f) if f != "-" => match IoReader::open_path(&resolve_path(&state.cwd, f))
            .and_then(|mut r| r.read_all_slab())
        {
            Ok(s) => s,
            Err(_) => return 1,
        },
        _ => match io.stdin.read_all_slab() {
            Ok(s) => s,
            Err(_) => return 1,
        },
    };
    let mut lines: Vec<&[u8]> = slab
        .as_slice()
        .split(|&b| b == b'\n')
        .filter(|l| !l.is_empty())
        .collect();
    let mut rng = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0x1234_5678_9abc_def0)
        ^ (std::process::id() as u64);
    for idx in (1..lines.len()).rev() {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        let j = (rng as usize) % (idx + 1);
        lines.swap(idx, j);
    }
    let take = head_count.unwrap_or(lines.len()).min(lines.len());
    let mut out = Vec::new();
    for l in &lines[..take] {
        out.extend_from_slice(l);
        out.push(b'\n');
    }
    let _ = io.stdout.write_all(&out);
    0
}

pub fn cmd_split(args: &[String], state: &ShellState, io: &mut IoTable) -> i32 {
    let mut lines_per = 1000usize;
    let mut bytes_per: Option<usize> = None;
    let mut pos_args = Vec::new();
    let mut i = 0;
    while i < args.len() {
        if args[i] == "-l" {
            if let Some(v) = args.get(i + 1) {
                lines_per = v.parse().unwrap_or(1000).max(1);
            }
            i += 2;
        } else if args[i] == "-b" {
            if let Some(v) = args.get(i + 1) {
                bytes_per = v.parse().ok();
            }
            i += 2;
        } else if !args[i].starts_with('-') {
            pos_args.push(args[i].as_str());
            i += 1;
        } else {
            i += 1;
        }
    }
    let file = pos_args.first().copied();
    let prefix = pos_args.get(1).copied().unwrap_or("x");
    let slab = match file {
        Some(f) if f != "-" => match IoReader::open_path(&resolve_path(&state.cwd, f))
            .and_then(|mut r| r.read_all_slab())
        {
            Ok(s) => s,
            Err(_) => return 1,
        },
        _ => match io.stdin.read_all_slab() {
            Ok(s) => s,
            Err(_) => return 1,
        },
    };
    let data = slab.as_slice();
    let suffix = |idx: usize| -> String {
        let a = b'a' + ((idx / 26) % 26) as u8;
        let b = b'a' + (idx % 26) as u8;
        format!("{}{}", a as char, b as char)
    };
    if let Some(bp) = bytes_per {
        for (idx, chunk) in data.chunks(bp.max(1)).enumerate() {
            let p = resolve_path(&state.cwd, &format!("{prefix}{}", suffix(idx)));
            let _ = std::fs::write(&p, chunk);
        }
        return 0;
    }
    let mut idx = 0usize;
    let mut pos = 0usize;
    while pos < data.len() {
        let start = pos;
        let mut count = 0;
        while pos < data.len() && count < lines_per {
            if let Some(rel) = memchr::memchr(b'\n', &data[pos..]) {
                pos += rel + 1;
                count += 1;
            } else {
                pos = data.len();
                break;
            }
        }
        let p = resolve_path(&state.cwd, &format!("{prefix}{}", suffix(idx)));
        let _ = std::fs::write(&p, &data[start..pos]);
        idx += 1;
    }
    0
}

#[cfg(test)]
mod sort_desc_tests {
    use super::*;

    #[test]
    fn sort_desc32_and_desc64_agree() {
        let data = b"100\n-5\n2\n42\n0\n-100\n2.5\n";
        let (mut io32, buf32, _) = IoTable::captured(IoReader::Empty);
        let (mut io64, buf64, _) = IoTable::captured(IoReader::Empty);
        let rc32 = sort_with_desc::<LineDesc32>(
            data, None, None, false, false, false, false, false, true, false, false, &mut io32.stdout,
        );
        let rc64 = sort_with_desc::<LineDesc64>(
            data, None, None, false, false, false, false, false, true, false, false, &mut io64.stdout,
        );
        assert_eq!(rc32, 0);
        assert_eq!(rc64, 0);
        assert_eq!(*buf32.lock().unwrap(), *buf64.lock().unwrap());
        assert_eq!(&*buf64.lock().unwrap(), b"-100\n-5\n0\n2\n2.5\n42\n100\n");
    }
}
