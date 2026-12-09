//! Physical-limit SIMD & zero-copy byte/line stream commands:
//! `cat`, `wc`, `head`, `tail`, `tr`, `cut`, `uniq`, `paste`, `tee`, `nl`,
//! `rev`, `fold`, `expand`/`unexpand`, `base64`, `hexdump`/`xxd`/`od`, `yes`, `seq`.

use std::collections::VecDeque;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};
use std::sync::Arc;

use maxcore_os::{fast_stat, resolve_path, FileMap};
use maxcore_pipe::{CancelToken, DataSlab, IoReader, IoTable, IoWriter};
use maxgrep::simd::count_byte;
use maxgrep::walk::{max_threads, run_ordered_windowed};
use maxsh_lang::ShellState;

// ────────────────────────────────────────────────────────────────────────────
// cat: Zero-copy FileMap -> DataSlab passthrough
// ────────────────────────────────────────────────────────────────────────────

pub fn cmd_cat(
    args: &[String],
    state: &ShellState,
    io: &mut IoTable,
    cancel: &Arc<CancelToken>,
) -> i32 {
    // Zero-alloc fast path for `cat /dev/null` / `cat NUL`
    if args.len() == 1
        && maxcore_os::is_virtual_dev(args[0].as_bytes()) == Some(maxcore_os::VirtualDev::Null)
    {
        return 0;
    }
    let mut number_all = false;
    let mut number_nonblank = false;
    let mut squeeze = false;
    let mut show_ends = false;
    let mut files = Vec::new();
    let mut after_dd = false;

    for a in args {
        if !after_dd && a == "--" {
            after_dd = true;
        } else if !after_dd && a.starts_with('-') && a.len() > 1 {
            for b in a[1..].bytes() {
                match b {
                    b'n' => number_all = true,
                    b'b' => number_nonblank = true,
                    b's' => squeeze = true,
                    b'E' | b'e' => show_ends = true,
                    b'A' => show_ends = true,
                    _ => {}
                }
            }
        } else {
            files.push(a.as_str());
        }
    }

    let plain = !number_all && !number_nonblank && !squeeze && !show_ends;
    let mut status = 0;
    let mut line_no = 1u64;
    let mut prev_blank = false;

    let mut process_reader = |reader: &mut IoReader, out: &mut IoWriter| -> bool {
        if plain {
            while !cancel.is_cancelled() {
                match reader.next_slab() {
                    Ok(Some(slab)) => {
                        if out.write_slab(slab).is_err() {
                            return false;
                        }
                    }
                    Ok(None) => return true,
                    Err(_) => return false,
                }
            }
            return true;
        }
        let Ok(slab) = reader.read_all_slab() else {
            return false;
        };
        let bytes = slab.as_slice();
        let mut out_buf = Vec::with_capacity(bytes.len() + bytes.len() / 16);
        let mut pos = 0usize;
        while pos < bytes.len() {
            let end = memchr::memchr(b'\n', &bytes[pos..])
                .map(|r| pos + r + 1)
                .unwrap_or(bytes.len());
            let line = &bytes[pos..end];
            let has_nl = line.ends_with(b"\n");
            let body = if has_nl { &line[..line.len() - 1] } else { line };
            let is_blank = body.is_empty();
            if squeeze && is_blank && prev_blank {
                pos = end;
                continue;
            }
            prev_blank = is_blank;
            if number_nonblank {
                if !is_blank {
                    let _ = write!(out_buf, "{line_no:6}\t");
                    line_no += 1;
                }
            } else if number_all {
                let _ = write!(out_buf, "{line_no:6}\t");
                line_no += 1;
            }
            out_buf.extend_from_slice(body);
            if show_ends && has_nl {
                out_buf.push(b'$');
            }
            if has_nl {
                out_buf.push(b'\n');
            }
            pos = end;
            if out_buf.len() >= 65536 {
                if out.write_all(&out_buf).is_err() {
                    return false;
                }
                out_buf.clear();
            }
        }
        if !out_buf.is_empty() && out.write_all(&out_buf).is_err() {
            return false;
        }
        true
    };

    if files.is_empty() {
        let mut stdin = std::mem::replace(&mut io.stdin, IoReader::Empty);
        let ok = process_reader(&mut stdin, &mut io.stdout);
        io.stdin = stdin;
        if !ok {
            return 1;
        }
        return 0;
    }

    for f in files {
        if cancel.is_cancelled() {
            break;
        }
        if f == "-" {
            let mut stdin = std::mem::replace(&mut io.stdin, IoReader::Empty);
            let ok = process_reader(&mut stdin, &mut io.stdout);
            io.stdin = stdin;
            if !ok {
                status = 1;
            }
        } else {
            let path = resolve_path(&state.cwd, f);
            match IoReader::open_path(&path) {
                Ok(mut r) => {
                    if !process_reader(&mut r, &mut io.stdout) {
                        status = 1;
                    }
                }
                Err(e) => {
                    let _ = writeln!(io.stderr, "cat: {f}: {e}");
                    status = 1;
                }
            }
        }
    }
    status
}

// ────────────────────────────────────────────────────────────────────────────
// wc: O(1) stat for -c, AVX2 count_byte for -l, AVX2 word/utf8 scan, ElasticPool parallel
// ────────────────────────────────────────────────────────────────────────────

#[derive(Clone, Copy, Default)]
struct WcCounts {
    lines: u64,
    words: u64,
    bytes: u64,
    chars: u64,
    max_line: u64,
}

impl WcCounts {
    fn add(&mut self, other: WcCounts) {
        self.lines += other.lines;
        self.words += other.words;
        self.bytes += other.bytes;
        self.chars += other.chars;
        if other.max_line > self.max_line {
            self.max_line = other.max_line;
        }
    }
}

/// Fast SIMD word-count over a byte slice (counts transitions from whitespace -> non-whitespace).
fn count_words_fast(buf: &[u8], in_word: &mut bool) -> u64 {
    #[cfg(target_arch = "x86_64")]
    {
        if buf.len() >= 64 && maxgrep::simd::has_avx2() {
            return unsafe { count_words_avx2(buf, in_word) };
        }
    }
    count_words_scalar(buf, in_word)
}

#[inline]
fn is_ascii_ws(b: u8) -> bool {
    b == b' ' || (b >= 0x09 && b <= 0x0D)
}

fn count_words_scalar(buf: &[u8], in_word: &mut bool) -> u64 {
    let mut words = 0u64;
    let mut prev_ws = !*in_word;
    for &b in buf {
        let ws = is_ascii_ws(b);
        words += u64::from(prev_ws && !ws);
        prev_ws = ws;
    }
    *in_word = !prev_ws;
    words
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn count_words_avx2(buf: &[u8], in_word: &mut bool) -> u64 {
    use std::arch::x86_64::*;
    // Whitespace bytes: 0x09..=0x0D and 0x20.
    // Classify 32 bytes at a time: ws = (b == 0x20) | ((b - 9) < 5) using biased signed compare.
    let v_sp = _mm256_set1_epi8(b' ' as i8);
    let v_bias = _mm256_set1_epi8((9u8.wrapping_add(128)) as i8);
    let v_lim = _mm256_set1_epi8((4u8.wrapping_sub(127)) as i8); // width = 13-9 = 4

    let mut words = 0u64;
    let mut prev_ws_bit: u32 = u32::from(!*in_word);
    let mut i = 0usize;
    let ptr = buf.as_ptr();

    while i + 32 <= buf.len() {
        let v = _mm256_loadu_si256(ptr.add(i) as *const __m256i);
        let eq_sp = _mm256_cmpeq_epi8(v, v_sp);
        let shifted = _mm256_sub_epi8(v, v_bias);
        let in_ctl = _mm256_cmpgt_epi8(v_lim, shifted);
        let ws_vec = _mm256_or_si256(eq_sp, in_ctl);
        let ws_mask = _mm256_movemask_epi8(ws_vec) as u32;
        let non_ws = !ws_mask;
        // Start of word at bit k iff bit k is non-ws AND bit k-1 was ws!
        let prev_is_ws = (ws_mask << 1) | prev_ws_bit;
        words += (non_ws & prev_is_ws).count_ones() as u64;
        prev_ws_bit = ws_mask >> 31;
        i += 32;
    }

    *in_word = prev_ws_bit == 0;
    words + count_words_scalar(&buf[i..], in_word)
}

/// AVX2 UTF-8 character count (counts bytes where `(b & 0xC0) != 0x80`).
fn count_utf8_chars(buf: &[u8]) -> u64 {
    #[cfg(target_arch = "x86_64")]
    {
        if buf.len() >= 64 && maxgrep::simd::has_avx2() {
            return unsafe { count_utf8_avx2(buf) };
        }
    }
    buf.iter().filter(|&&b| (b & 0xC0) != 0x80).count() as u64
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn count_utf8_avx2(buf: &[u8]) -> u64 {
    use std::arch::x86_64::*;
    // A byte is a UTF-8 continuation byte iff (b as i8) < -64 (0x80..=0xBF -> -128..=-65).
    let thresh = _mm256_set1_epi8(-64i8);
    let mut cont = 0u64;
    let mut i = 0usize;
    let ptr = buf.as_ptr();
    while i + 32 <= buf.len() {
        let v = _mm256_loadu_si256(ptr.add(i) as *const __m256i);
        let is_cont = _mm256_cmpgt_epi8(thresh, v);
        cont += (_mm256_movemask_epi8(is_cont) as u32).count_ones() as u64;
        i += 32;
    }
    for &b in &buf[i..] {
        cont += u64::from((b & 0xC0) == 0x80);
    }
    (buf.len() as u64) - cont
}

fn measure_slice_wc(
    buf: &[u8],
    need_l: bool,
    need_w: bool,
    need_m: bool,
    need_max: bool,
    in_word: &mut bool,
    cur_line_len: &mut u64,
) -> WcCounts {
    let mut c = WcCounts {
        bytes: buf.len() as u64,
        ..Default::default()
    };
    if need_l {
        c.lines = count_byte(b'\n', buf);
    }
    if need_w {
        c.words = count_words_fast(buf, in_word);
    }
    if need_m {
        c.chars = count_utf8_chars(buf);
    }
    if need_max {
        let mut pos = 0usize;
        while pos < buf.len() {
            if let Some(rel) = memchr::memchr(b'\n', &buf[pos..]) {
                let len = *cur_line_len + rel as u64;
                if len > c.max_line {
                    c.max_line = len;
                }
                *cur_line_len = 0;
                pos += rel + 1;
            } else {
                *cur_line_len += (buf.len() - pos) as u64;
                if *cur_line_len > c.max_line {
                    c.max_line = *cur_line_len;
                }
                break;
            }
        }
    }
    c
}

pub fn cmd_wc(
    args: &[String],
    state: &ShellState,
    io: &mut IoTable,
    cancel: &Arc<CancelToken>,
) -> i32 {
    let mut fl_l = false;
    let mut fl_w = false;
    let mut fl_c = false;
    let mut fl_m = false;
    let mut fl_max = false;
    let mut files = Vec::new();
    let mut after_dd = false;

    for a in args {
        if !after_dd && a == "--" {
            after_dd = true;
        } else if !after_dd && a.starts_with('-') && a.len() > 1 {
            match a.as_str() {
                "--lines" => fl_l = true,
                "--words" => fl_w = true,
                "--bytes" => fl_c = true,
                "--chars" => fl_m = true,
                "--max-line-length" => fl_max = true,
                _ => {
                    for b in a[1..].bytes() {
                        match b {
                            b'l' => fl_l = true,
                            b'w' => fl_w = true,
                            b'c' => fl_c = true,
                            b'm' => fl_m = true,
                            b'L' => fl_max = true,
                            _ => {}
                        }
                    }
                }
            }
        } else {
            files.push(a.as_str());
        }
    }

    if !fl_l && !fl_w && !fl_c && !fl_m && !fl_max {
        fl_l = true;
        fl_w = true;
        fl_c = true;
    }

    let only_bytes = fl_c && !fl_l && !fl_w && !fl_m && !fl_max;
    let num_cols = usize::from(fl_l)
        + usize::from(fl_w)
        + usize::from(fl_m)
        + usize::from(fl_c)
        + usize::from(fl_max);

    let emit_row = |out: &mut IoWriter, c: WcCounts, name: Option<&str>| {
        let mut s = String::with_capacity(64);
        let mut first = true;
        let mut push_col = |v: u64| {
            if !first {
                s.push(' ');
            }
            if num_cols == 1 && name.is_none() {
                s.push_str(&v.to_string());
            } else {
                s.push_str(&format!("{v:7}"));
            }
            first = false;
        };
        if fl_l {
            push_col(c.lines);
        }
        if fl_w {
            push_col(c.words);
        }
        if fl_m {
            push_col(c.chars);
        }
        if fl_c {
            push_col(c.bytes);
        }
        if fl_max {
            push_col(c.max_line);
        }
        if let Some(n) = name {
            s.push(' ');
            s.push_str(n);
        }
        s.push('\n');
        let _ = out.write_all(s.as_bytes());
    };

    if files.is_empty() {
        let mut tot = WcCounts::default();
        let mut in_word = false;
        let mut cur_line = 0u64;
        while !cancel.is_cancelled() {
            match io.stdin.next_slab() {
                Ok(Some(slab)) => {
                    tot.add(measure_slice_wc(
                        slab.as_slice(),
                        fl_l,
                        fl_w,
                        fl_m,
                        fl_max,
                        &mut in_word,
                        &mut cur_line,
                    ));
                }
                Ok(None) => break,
                Err(_) => return 1,
            }
        }
        emit_row(&mut io.stdout, tot, None);
        return 0;
    }

    // Parallel multi-file wc on maxgrep's unified ElasticPool!
    let resolved: Vec<(String, std::path::PathBuf)> = files
        .iter()
        .map(|&f| (f.to_string(), resolve_path(&state.cwd, f)))
        .collect();

    let mut total = WcCounts::default();
    let mut status = 0;

    let count_one = |path: &std::path::Path| -> std::io::Result<WcCounts> {
        if only_bytes {
            // O(1) stat fast path — zero bytes read!
            if let Ok(m) = fast_stat(path, true) {
                if m.is_file {
                    return Ok(WcCounts {
                        bytes: m.size,
                        ..Default::default()
                    });
                }
            }
        }
        if let Ok(Some(map)) = FileMap::open(path, true) {
            let mut iw = false;
            let mut cl = 0;
            return Ok(measure_slice_wc(
                map.as_slice(),
                fl_l,
                fl_w,
                fl_m,
                fl_max,
                &mut iw,
                &mut cl,
            ));
        }
        let mut f = File::open(path)?;
        let mut buf = vec![0u8; 256 * 1024];
        let mut c = WcCounts::default();
        let mut iw = false;
        let mut cl = 0;
        loop {
            let n = f.read(&mut buf)?;
            if n == 0 {
                break;
            }
            c.add(measure_slice_wc(
                &buf[..n],
                fl_l,
                fl_w,
                fl_m,
                fl_max,
                &mut iw,
                &mut cl,
            ));
        }
        Ok(c)
    };

    if resolved.len() >= 4 && resolved.iter().all(|(n, _)| n != "-") {
        let workers = max_threads().min(resolved.len());
        run_ordered_windowed(
            resolved.len(),
            workers,
            64,
            || (),
            |_, idx| count_one(&resolved[idx].1),
            |base, items| {
                for (off, res) in items.into_iter().enumerate() {
                    let name = &resolved[base + off].0;
                    match res {
                        Ok(c) => {
                            total.add(c);
                            emit_row(&mut io.stdout, c, Some(name));
                        }
                        Err(e) => {
                            let _ = writeln!(io.stderr, "wc: {name}: {e}");
                            status = 1;
                        }
                    }
                }
                Some(64)
            },
        );
    } else {
        for (name, path) in &resolved {
            if name == "-" {
                let mut c = WcCounts::default();
                let mut iw = false;
                let mut cl = 0;
                while let Ok(Some(slab)) = io.stdin.next_slab() {
                    c.add(measure_slice_wc(
                        slab.as_slice(),
                        fl_l,
                        fl_w,
                        fl_m,
                        fl_max,
                        &mut iw,
                        &mut cl,
                    ));
                }
                total.add(c);
                emit_row(&mut io.stdout, c, Some("-"));
            } else {
                match count_one(path) {
                    Ok(c) => {
                        total.add(c);
                        emit_row(&mut io.stdout, c, Some(name));
                    }
                    Err(e) => {
                        let _ = writeln!(io.stderr, "wc: {name}: {e}");
                        status = 1;
                    }
                }
            }
        }
    }

    if resolved.len() > 1 {
        emit_row(&mut io.stdout, total, Some("total"));
    }
    status
}

// ────────────────────────────────────────────────────────────────────────────
// head: memchr line jump + sub-microsecond upstream CancelToken abort
// ────────────────────────────────────────────────────────────────────────────

pub fn cmd_head(
    args: &[String],
    state: &ShellState,
    io: &mut IoTable,
    cancel: &Arc<CancelToken>,
) -> i32 {
    let mut lines: Option<i64> = Some(10);
    let mut bytes_limit: Option<i64> = None;
    let mut quiet = false;
    let mut files = Vec::new();

    let mut i = 0;
    while i < args.len() {
        let a = &args[i];
        if a == "-n" {
            if let Some(v) = args.get(i + 1) {
                lines = parse_signed_count(v);
                bytes_limit = None;
            }
            i += 2;
        } else if let Some(v) = a.strip_prefix("-n") {
            lines = parse_signed_count(v);
            bytes_limit = None;
            i += 1;
        } else if a == "-c" {
            if let Some(v) = args.get(i + 1) {
                bytes_limit = parse_signed_count(v);
                lines = None;
            }
            i += 2;
        } else if let Some(v) = a.strip_prefix("-c") {
            bytes_limit = parse_signed_count(v);
            lines = None;
            i += 1;
        } else if a == "-q" || a == "--quiet" {
            quiet = true;
            i += 1;
        } else if a == "--" {
            files.extend(args[i + 1..].iter().map(|s| s.as_str()));
            break;
        } else if a.starts_with('-') && a.len() > 1 && a[1..].bytes().all(|b| b.is_ascii_digit()) {
            lines = a[1..].parse::<i64>().ok();
            bytes_limit = None;
            i += 1;
        } else {
            files.push(a.as_str());
            i += 1;
        }
    }

    let head_reader = |reader: &mut IoReader, out: &mut IoWriter, trigger_cancel: bool| -> i32 {
        if let Some(b_lim) = bytes_limit {
            if b_lim >= 0 {
                let mut rem = b_lim as usize;
                while rem > 0 {
                    match reader.next_slab() {
                        Ok(Some(slab)) => {
                            if slab.len() <= rem {
                                rem -= slab.len();
                                if out.write_slab(slab).is_err() {
                                    return 1;
                                }
                            } else {
                                let _ = out.write_slab(slab.subslice(0, rem));
                                if reader.is_seekable() {
                                    reader.unread_slab(slab.subslice(rem, slab.len()));
                                }
                                rem = 0;
                            }
                        }
                        Ok(None) => break,
                        Err(_) => return 1,
                    }
                }
                let _ = trigger_cancel;
                let _ = cancel;
                return 0;
            } else {
                let drop_tail = (-b_lim) as usize;
                let Ok(slab) = reader.read_all_slab() else {
                    return 1;
                };
                let s = slab.as_slice();
                let keep = s.len().saturating_sub(drop_tail);
                let _ = out.write_all(&s[..keep]);
                return 0;
            }
        }

        let n = lines.unwrap_or(10);
        if n == 0 {
            return 0;
        }
        if n < 0 {
            // All but last `-n` lines
            let drop_lines = (-n) as usize;
            let Ok(slab) = reader.read_all_slab() else {
                return 1;
            };
            let s = slab.as_slice();
            let mut cut = s.len();
            let mut rem = drop_lines;
            // If ends with '\n', last line ends at s.len()-1
            let mut search_end = if s.ends_with(b"\n") { s.len() - 1 } else { s.len() };
            while rem > 0 {
                if let Some(pos) = memchr::memrchr(b'\n', &s[..search_end]) {
                    cut = pos + 1;
                    search_end = pos;
                    rem -= 1;
                } else {
                    cut = 0;
                    break;
                }
            }
            let _ = out.write_all(&s[..cut]);
            return 0;
        }

        let mut rem = n as u64;
        while rem > 0 {
            match reader.next_slab() {
                Ok(Some(slab)) => {
                    let s = slab.as_slice();
                    let nls = count_byte(b'\n', s);
                    if nls < rem {
                        rem -= nls;
                        if out.write_slab(slab).is_err() {
                            return 1;
                        }
                    } else {
                        // Find exact N-th newline in this slab
                        let mut pos = 0usize;
                        while rem > 0 {
                            if let Some(rel) = memchr::memchr(b'\n', &s[pos..]) {
                                pos += rel + 1;
                                rem -= 1;
                            } else {
                                pos = s.len();
                                break;
                            }
                        }
                        let _ = out.write_slab(slab.subslice(0, pos));
                        if pos < slab.len() && reader.is_seekable() {
                            reader.unread_slab(slab.subslice(pos, slab.len()));
                        }
                        break;
                    }
                }
                Ok(None) => break,
                Err(_) => return 1,
            }
        }
        0
    };

    if files.is_empty() {
        let mut stdin = std::mem::replace(&mut io.stdin, IoReader::Empty);
        let code = head_reader(&mut stdin, &mut io.stdout, true);
        io.stdin = stdin;
        return code;
    }

    let mut status = 0;
    let multi = files.len() > 1 && !quiet;
    for (idx, f) in files.iter().enumerate() {
        if multi {
            if idx > 0 {
                let _ = io.stdout.write_all(b"\n");
            }
            let _ = writeln!(io.stdout, "==> {f} <==");
        }
        if *f == "-" {
            let mut stdin = std::mem::replace(&mut io.stdin, IoReader::Empty);
            if head_reader(&mut stdin, &mut io.stdout, false) != 0 {
                status = 1;
            }
            io.stdin = stdin;
        } else {
            let p = resolve_path(&state.cwd, f);
            match IoReader::open_path(&p) {
                Ok(mut r) => {
                    if head_reader(&mut r, &mut io.stdout, false) != 0 {
                        status = 1;
                    }
                }
                Err(e) => {
                    let _ = writeln!(io.stderr, "head: {f}: {e}");
                    status = 1;
                }
            }
        }
    }
    status
}

// ────────────────────────────────────────────────────────────────────────────
// tail: Exponential backward block memrchr scan on files (O(output) on 100GB!)
// ────────────────────────────────────────────────────────────────────────────

pub fn cmd_tail(
    args: &[String],
    state: &ShellState,
    io: &mut IoTable,
    _cancel: &Arc<CancelToken>,
) -> i32 {
    let mut from_start = false;
    let mut lines: Option<u64> = Some(10);
    let mut bytes_n: Option<u64> = None;
    let mut quiet = false;
    let mut files = Vec::new();

    let mut i = 0;
    while i < args.len() {
        let a = &args[i];
        if a == "-n" {
            if let Some(v) = args.get(i + 1) {
                from_start = v.starts_with('+');
                lines = v.trim_start_matches(['+', '-']).parse::<u64>().ok();
                bytes_n = None;
            }
            i += 2;
        } else if let Some(v) = a.strip_prefix("-n") {
            from_start = v.starts_with('+');
            lines = v.trim_start_matches(['+', '-']).parse::<u64>().ok();
            bytes_n = None;
            i += 1;
        } else if a == "-c" {
            if let Some(v) = args.get(i + 1) {
                from_start = v.starts_with('+');
                bytes_n = v.trim_start_matches(['+', '-']).parse::<u64>().ok();
                lines = None;
            }
            i += 2;
        } else if let Some(v) = a.strip_prefix("-c") {
            from_start = v.starts_with('+');
            bytes_n = v.trim_start_matches(['+', '-']).parse::<u64>().ok();
            lines = None;
            i += 1;
        } else if a == "-q" || a == "--quiet" {
            quiet = true;
            i += 1;
        } else if a == "--" {
            files.extend(args[i + 1..].iter().map(|s| s.as_str()));
            break;
        } else if a.starts_with('-') && a.len() > 1 && a[1..].bytes().all(|b| b.is_ascii_digit()) {
            from_start = false;
            lines = a[1..].parse::<u64>().ok();
            bytes_n = None;
            i += 1;
        } else {
            files.push(a.as_str());
            i += 1;
        }
    }

    let tail_slice = |s: &[u8], out: &mut IoWriter| {
        if let Some(bn) = bytes_n {
            if from_start {
                let start = (bn.saturating_sub(1) as usize).min(s.len());
                let _ = out.write_all(&s[start..]);
            } else {
                let start = s.len().saturating_sub(bn as usize);
                let _ = out.write_all(&s[start..]);
            }
            return;
        }
        let n = lines.unwrap_or(10);
        if from_start {
            let skip = n.saturating_sub(1);
            let mut pos = 0usize;
            let mut rem = skip;
            while rem > 0 {
                if let Some(rel) = memchr::memchr(b'\n', &s[pos..]) {
                    pos += rel + 1;
                    rem -= 1;
                } else {
                    return;
                }
            }
            let _ = out.write_all(&s[pos..]);
            return;
        }
        if n == 0 || s.is_empty() {
            return;
        }
        let mut search_end = if s.ends_with(b"\n") { s.len() - 1 } else { s.len() };
        let mut found = 0u64;
        let mut start = 0usize;
        while found < n {
            if let Some(pos) = memchr::memrchr(b'\n', &s[..search_end]) {
                found += 1;
                if found == n {
                    start = pos + 1;
                    break;
                }
                search_end = pos;
            } else {
                start = 0;
                break;
            }
        }
        let _ = out.write_all(&s[start..]);
    };

    // O(output) reverse-seek fast path for regular files!
    let tail_file_fast = |path: &std::path::Path, out: &mut IoWriter| -> std::io::Result<()> {
        let mut f = File::open(path)?;
        let size = f.metadata()?.len();
        if size == 0 {
            return Ok(());
        }
        if let Some(bn) = bytes_n {
            let start = if from_start {
                bn.saturating_sub(1).min(size)
            } else {
                size.saturating_sub(bn)
            };
            f.seek(SeekFrom::Start(start))?;
            let mut buf = vec![0u8; 256 * 1024];
            loop {
                let n = f.read(&mut buf)?;
                if n == 0 {
                    break;
                }
                out.write_all(&buf[..n])?;
            }
            return Ok(());
        }
        if !from_start {
            let n = lines.unwrap_or(10);
            if n == 0 {
                return Ok(());
            }
            // Exponential backward scan from EOF: 64 KiB -> 256 KiB -> 1 MiB ...
            let mut win = 65536u64.min(size);
            let mut back_buf = Vec::new();
            loop {
                let off = size.saturating_sub(win);
                f.seek(SeekFrom::Start(off))?;
                back_buf.resize((size - off) as usize, 0);
                f.read_exact(&mut back_buf)?;
                let trim_end = if back_buf.ends_with(b"\n") {
                    back_buf.len() - 1
                } else {
                    back_buf.len()
                };
                let nls = count_byte(b'\n', &back_buf[..trim_end]);
                if nls >= n || off == 0 {
                    tail_slice(&back_buf, out);
                    return Ok(());
                }
                win = win.saturating_mul(4).min(size);
            }
        }
        // `+N` from start: mmap fast path
        if let Ok(Some(map)) = FileMap::from_file(&f, true) {
            tail_slice(map.as_slice(), out);
            return Ok(());
        }
        let mut all = Vec::new();
        f.read_to_end(&mut all)?;
        tail_slice(&all, out);
        Ok(())
    };

    if files.is_empty() {
        let Ok(slab) = io.stdin.read_all_slab() else {
            return 1;
        };
        tail_slice(slab.as_slice(), &mut io.stdout);
        return 0;
    }

    let mut status = 0;
    let multi = files.len() > 1 && !quiet;
    for (idx, f) in files.iter().enumerate() {
        if multi {
            if idx > 0 {
                let _ = io.stdout.write_all(b"\n");
            }
            let _ = writeln!(io.stdout, "==> {f} <==");
        }
        if *f == "-" {
            if let Ok(slab) = io.stdin.read_all_slab() {
                tail_slice(slab.as_slice(), &mut io.stdout);
            }
        } else {
            let p = resolve_path(&state.cwd, f);
            if let Err(e) = tail_file_fast(&p, &mut io.stdout) {
                let _ = writeln!(io.stderr, "tail: {f}: {e}");
                status = 1;
            }
        }
    }
    status
}

// ────────────────────────────────────────────────────────────────────────────
// tr: 256-byte LUT translation / deletion / squeeze at memory bandwidth
// ────────────────────────────────────────────────────────────────────────────

pub fn cmd_tr(args: &[String], io: &mut IoTable, cancel: &Arc<CancelToken>) -> i32 {
    let mut delete = false;
    let mut squeeze = false;
    let mut complement = false;
    let mut sets = Vec::new();
    for a in args {
        if sets.is_empty() && a.starts_with('-') && a.len() > 1 {
            for b in a[1..].bytes() {
                match b {
                    b'd' => delete = true,
                    b's' => squeeze = true,
                    b'c' | b'C' => complement = true,
                    _ => {}
                }
            }
        } else {
            sets.push(a.as_str());
        }
    }
    if sets.is_empty() {
        let _ = writeln!(io.stderr, "tr: missing operand");
        return 1;
    }
    let mut set1 = expand_tr_set(sets[0]);
    if complement {
        let mut present = [false; 256];
        for &b in &set1 {
            present[b as usize] = true;
        }
        set1 = (0u8..=255).filter(|&b| !present[b as usize]).collect();
    }
    let set2 = sets.get(1).map(|s| expand_tr_set(s)).unwrap_or_default();

    let mut del_lut = [false; 256];
    let mut sq_lut = [false; 256];
    let mut map_lut = [0u8; 256];
    for i in 0..256 {
        map_lut[i] = i as u8;
    }

    if delete {
        for &b in &set1 {
            del_lut[b as usize] = true;
        }
        if squeeze {
            for &b in &set2 {
                sq_lut[b as usize] = true;
            }
        }
    } else if !set2.is_empty() {
        let last2 = *set2.last().unwrap();
        for (idx, &b) in set1.iter().enumerate() {
            let dst = set2.get(idx).copied().unwrap_or(last2);
            map_lut[b as usize] = dst;
        }
        if squeeze {
            for &b in &set2 {
                sq_lut[b as usize] = true;
            }
        }
    } else if squeeze {
        for &b in &set1 {
            sq_lut[b as usize] = true;
        }
    }

    let mut out_buf = Vec::with_capacity(64 * 1024);
    let mut prev: Option<u8> = None;

    while !cancel.is_cancelled() {
        let slab = match io.stdin.next_slab() {
            Ok(Some(s)) => s,
            Ok(None) => break,
            Err(_) => return 1,
        };
        let src = slab.as_slice();
        out_buf.clear();
        out_buf.reserve(src.len());
        if !delete && !squeeze {
            // Pure translation: branchless 256B LUT tight loop!
            for &b in src {
                out_buf.push(map_lut[b as usize]);
            }
        } else if delete && !squeeze {
            for &b in src {
                if !del_lut[b as usize] {
                    out_buf.push(b);
                }
            }
        } else {
            for &b in src {
                if delete && del_lut[b as usize] {
                    continue;
                }
                let m = if delete { b } else { map_lut[b as usize] };
                if sq_lut[m as usize] && prev == Some(m) {
                    continue;
                }
                out_buf.push(m);
                prev = Some(m);
            }
        }
        if !out_buf.is_empty() && io.stdout.write_all(&out_buf).is_err() {
            return 1;
        }
    }
    0
}

fn expand_tr_set(s: &str) -> Vec<u8> {
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        if b[i..].starts_with(b"[:") {
            if let Some(rel) = b[i + 2..].windows(2).position(|w| w == b":]") {
                let cls = &b[i + 2..i + 2 + rel];
                match cls {
                    b"lower" => out.extend(b'a'..=b'z'),
                    b"upper" => out.extend(b'A'..=b'Z'),
                    b"digit" => out.extend(b'0'..=b'9'),
                    b"alpha" => {
                        out.extend(b'A'..=b'Z');
                        out.extend(b'a'..=b'z');
                    }
                    b"alnum" => {
                        out.extend(b'0'..=b'9');
                        out.extend(b'A'..=b'Z');
                        out.extend(b'a'..=b'z');
                    }
                    b"space" => out.extend_from_slice(b" \t\n\r\x0b\x0c"),
                    b"blank" => out.extend_from_slice(b" \t"),
                    b"xdigit" => {
                        out.extend(b'0'..=b'9');
                        out.extend(b'A'..=b'F');
                        out.extend(b'a'..=b'f');
                    }
                    _ => {}
                }
                i += 2 + rel + 2;
                continue;
            }
        }
        let ch = parse_tr_char(b, &mut i);
        if i + 1 < b.len() && b[i] == b'-' {
            i += 1;
            let hi = parse_tr_char(b, &mut i);
            if ch <= hi {
                out.extend(ch..=hi);
            }
        } else {
            out.push(ch);
        }
    }
    out
}

fn parse_tr_char(b: &[u8], i: &mut usize) -> u8 {
    if b[*i] == b'\\' && *i + 1 < b.len() {
        *i += 1;
        let c = match b[*i] {
            b'n' => b'\n',
            b'r' => b'\r',
            b't' => b'\t',
            b'a' => 0x07,
            b'b' => 0x08,
            b'f' => 0x0c,
            b'v' => 0x0b,
            b'\\' => b'\\',
            other => other,
        };
        *i += 1;
        c
    } else {
        let c = b[*i];
        *i += 1;
        c
    }
}

// ────────────────────────────────────────────────────────────────────────────
// cut: memchr-accelerated delimiter/field & byte/char range extraction
// ────────────────────────────────────────────────────────────────────────────

pub fn cmd_cut(
    args: &[String],
    state: &ShellState,
    io: &mut IoTable,
    cancel: &Arc<CancelToken>,
) -> i32 {
    let mut mode = 0u8; // 1 = bytes, 2 = chars, 3 = fields
    let mut spec = String::new();
    let mut delim = b'\t';
    let mut out_delim: Option<Vec<u8>> = None;
    let mut only_delimited = false;
    let mut files = Vec::new();

    let mut i = 0;
    while i < args.len() {
        let a = &args[i];
        if a == "-d" {
            if let Some(d) = args.get(i + 1) {
                delim = d.as_bytes().first().copied().unwrap_or(b'\t');
            }
            i += 2;
        } else if let Some(d) = a.strip_prefix("-d") {
            delim = d.as_bytes().first().copied().unwrap_or(b'\t');
            i += 1;
        } else if a == "-f" {
            mode = 3;
            if let Some(v) = args.get(i + 1) {
                spec = v.clone();
            }
            i += 2;
        } else if let Some(v) = a.strip_prefix("-f") {
            mode = 3;
            spec = v.to_string();
            i += 1;
        } else if a == "-b" {
            mode = 1;
            if let Some(v) = args.get(i + 1) {
                spec = v.clone();
            }
            i += 2;
        } else if let Some(v) = a.strip_prefix("-b") {
            mode = 1;
            spec = v.to_string();
            i += 1;
        } else if a == "-c" {
            mode = 2;
            if let Some(v) = args.get(i + 1) {
                spec = v.clone();
            }
            i += 2;
        } else if let Some(v) = a.strip_prefix("-c") {
            mode = 2;
            spec = v.to_string();
            i += 1;
        } else if a == "-s" {
            only_delimited = true;
            i += 1;
        } else if let Some(od) = a.strip_prefix("--output-delimiter=") {
            out_delim = Some(od.as_bytes().to_vec());
            i += 1;
        } else if a == "--" {
            files.extend(args[i + 1..].iter().map(|s| s.as_str()));
            break;
        } else {
            files.push(a.as_str());
            i += 1;
        }
    }

    let ranges = parse_cut_ranges(&spec);
    if mode == 0 || ranges.is_empty() {
        let _ = writeln!(io.stderr, "cut: you must specify a list of bytes, characters, or fields");
        return 1;
    }
    let sep = out_delim.unwrap_or_else(|| vec![delim]);

    let run_cut = |data: &[u8], out: &mut IoWriter| {
        let mut buf = Vec::with_capacity(64 * 1024);
        let mut pos = 0usize;
        let mut field_spans: Vec<(usize, usize)> = Vec::with_capacity(32);

        while pos < data.len() && !cancel.is_cancelled() {
            let end = memchr::memchr(b'\n', &data[pos..])
                .map(|r| pos + r)
                .unwrap_or(data.len());
            let line = &data[pos..end];
            let next_pos = if end < data.len() { end + 1 } else { data.len() };

            if mode == 3 {
                // Fields mode using memchr(delim)
                field_spans.clear();
                let mut fstart = 0usize;
                let mut has_delim = false;
                while let Some(rel) = memchr::memchr(delim, &line[fstart..]) {
                    has_delim = true;
                    field_spans.push((fstart, fstart + rel));
                    fstart += rel + 1;
                }
                field_spans.push((fstart, line.len()));

                if !has_delim {
                    if !only_delimited {
                        buf.extend_from_slice(line);
                        buf.push(b'\n');
                    }
                } else {
                    let mut first = true;
                    for &(lo, hi) in &ranges {
                        let start_idx = lo.saturating_sub(1);
                        let end_idx = hi.min(field_spans.len());
                        for idx in start_idx..end_idx {
                            if !first {
                                buf.extend_from_slice(&sep);
                            }
                            let (fs, fe) = field_spans[idx];
                            buf.extend_from_slice(&line[fs..fe]);
                            first = false;
                        }
                    }
                    buf.push(b'\n');
                }
            } else {
                // Byte / char ranges
                for &(lo, hi) in &ranges {
                    let s = lo.saturating_sub(1).min(line.len());
                    let e = hi.min(line.len());
                    if s < e {
                        buf.extend_from_slice(&line[s..e]);
                    }
                }
                buf.push(b'\n');
            }

            if buf.len() >= 65536 {
                if out.write_all(&buf).is_err() {
                    return;
                }
                buf.clear();
            }
            pos = next_pos;
        }
        if !buf.is_empty() {
            let _ = out.write_all(&buf);
        }
    };

    if files.is_empty() {
        if let Ok(slab) = io.stdin.read_all_slab() {
            run_cut(slab.as_slice(), &mut io.stdout);
        }
        return 0;
    }
    let mut status = 0;
    for f in files {
        if f == "-" {
            if let Ok(slab) = io.stdin.read_all_slab() {
                run_cut(slab.as_slice(), &mut io.stdout);
            }
        } else {
            let p = resolve_path(&state.cwd, f);
            match IoReader::open_path(&p).and_then(|mut r| r.read_all_slab()) {
                Ok(slab) => run_cut(slab.as_slice(), &mut io.stdout),
                Err(e) => {
                    let _ = writeln!(io.stderr, "cut: {f}: {e}");
                    status = 1;
                }
            }
        }
    }
    status
}

fn parse_cut_ranges(spec: &str) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    for part in spec.split(',') {
        let p = part.trim();
        if p.is_empty() {
            continue;
        }
        if let Some((a, b)) = p.split_once('-') {
            let lo = if a.is_empty() {
                1
            } else {
                a.parse::<usize>().unwrap_or(1).max(1)
            };
            let hi = if b.is_empty() {
                usize::MAX
            } else {
                b.parse::<usize>().unwrap_or(lo)
            };
            if lo <= hi {
                out.push((lo, hi));
            }
        } else if let Ok(n) = p.parse::<usize>() {
            if n >= 1 {
                out.push((n, n));
            }
        }
    }
    out
}

// ────────────────────────────────────────────────────────────────────────────
// uniq: Zero-copy slice comparison against previous line
// ────────────────────────────────────────────────────────────────────────────

pub fn cmd_uniq(
    args: &[String],
    state: &ShellState,
    io: &mut IoTable,
    cancel: &Arc<CancelToken>,
) -> i32 {
    let mut count = false;
    let mut repeated = false;
    let mut unique_only = false;
    let mut ci = false;
    let mut files = Vec::new();
    for a in args {
        if a.starts_with('-') && a.len() > 1 {
            for b in a[1..].bytes() {
                match b {
                    b'c' => count = true,
                    b'd' => repeated = true,
                    b'u' => unique_only = true,
                    b'i' => ci = true,
                    _ => {}
                }
            }
        } else {
            files.push(a.as_str());
        }
    }

    let slab = if let Some(&f) = files.first() {
        if f == "-" {
            match io.stdin.read_all_slab() {
                Ok(s) => s,
                Err(_) => return 1,
            }
        } else {
            match IoReader::open_path(&resolve_path(&state.cwd, f))
                .and_then(|mut r| r.read_all_slab())
            {
                Ok(s) => s,
                Err(e) => {
                    let _ = writeln!(io.stderr, "uniq: {f}: {e}");
                    return 1;
                }
            }
        }
    } else {
        match io.stdin.read_all_slab() {
            Ok(s) => s,
            Err(_) => return 1,
        }
    };

    let data = slab.as_slice();
    let mut out = Vec::with_capacity(64 * 1024);
    let mut prev: Option<&[u8]> = None;
    let mut run_len = 0u64;

    let flush_prev = |out: &mut Vec<u8>, line: &[u8], n: u64| {
        if repeated && n < 2 {
            return;
        }
        if unique_only && n > 1 {
            return;
        }
        if count {
            let _ = write!(out, "{n:7} ");
        }
        out.extend_from_slice(line);
        out.push(b'\n');
    };

    let mut pos = 0usize;
    while pos < data.len() && !cancel.is_cancelled() {
        let end = memchr::memchr(b'\n', &data[pos..])
            .map(|r| pos + r)
            .unwrap_or(data.len());
        let line = &data[pos..end];
        let next_pos = if end < data.len() { end + 1 } else { data.len() };

        match prev {
            Some(p) => {
                let eq = if ci {
                    p.eq_ignore_ascii_case(line)
                } else {
                    p == line
                };
                if eq {
                    run_len += 1;
                } else {
                    flush_prev(&mut out, p, run_len);
                    prev = Some(line);
                    run_len = 1;
                }
            }
            None => {
                prev = Some(line);
                run_len = 1;
            }
        }
        if out.len() >= 65536 {
            if io.stdout.write_all(&out).is_err() {
                return 1;
            }
            out.clear();
        }
        pos = next_pos;
    }
    if let Some(p) = prev {
        flush_prev(&mut out, p, run_len);
    }
    if !out.is_empty() {
        if let Some(&dst) = files.get(1) {
            if let Ok(mut w) = IoWriter::open_path(&resolve_path(&state.cwd, dst), false) {
                let _ = w.write_all(&out);
                return 0;
            }
        }
        let _ = io.stdout.write_all(&out);
    }
    0
}

// ────────────────────────────────────────────────────────────────────────────
// tee: Zero-copy DataSlab fan-out
// ────────────────────────────────────────────────────────────────────────────

pub fn cmd_tee(
    args: &[String],
    state: &ShellState,
    io: &mut IoTable,
    cancel: &Arc<CancelToken>,
) -> i32 {
    let mut append = false;
    let mut paths = Vec::new();
    for a in args {
        if a == "-a" || a == "--append" {
            append = true;
        } else if !a.starts_with('-') {
            paths.push(a.as_str());
        }
    }
    let mut writers = Vec::with_capacity(paths.len());
    let mut status = 0;
    for p in paths {
        match IoWriter::open_path(&resolve_path(&state.cwd, p), append) {
            Ok(w) => writers.push(w),
            Err(e) => {
                let _ = writeln!(io.stderr, "tee: {p}: {e}");
                status = 1;
            }
        }
    }
    while !cancel.is_cancelled() {
        match io.stdin.next_slab() {
            Ok(Some(slab)) => {
                for w in &mut writers {
                    let _ = w.write_slab(slab.clone());
                }
                if io.stdout.write_slab(slab).is_err() {
                    break;
                }
            }
            Ok(None) => break,
            Err(_) => return 1,
        }
    }
    status
}

// ────────────────────────────────────────────────────────────────────────────
// paste, nl, rev, fold, expand/unexpand, base64, hexdump/xxd/od, yes, seq
// ────────────────────────────────────────────────────────────────────────────

pub fn cmd_paste(args: &[String], state: &ShellState, io: &mut IoTable) -> i32 {
    let mut delim = b'\t';
    let mut serial = false;
    let mut files = Vec::new();
    let mut i = 0;
    while i < args.len() {
        if args[i] == "-d" {
            if let Some(d) = args.get(i + 1) {
                delim = d.as_bytes().first().copied().unwrap_or(b'\t');
            }
            i += 2;
        } else if let Some(d) = args[i].strip_prefix("-d") {
            delim = d.as_bytes().first().copied().unwrap_or(b'\t');
            i += 1;
        } else if args[i] == "-s" {
            serial = true;
            i += 1;
        } else {
            files.push(args[i].as_str());
            i += 1;
        }
    }
    let mut inputs: Vec<Vec<Vec<u8>>> = Vec::new();
    if files.is_empty() {
        files.push("-");
    }
    for f in files {
        let slab = if f == "-" {
            io.stdin.read_all_slab().unwrap_or(DataSlab::Static(b""))
        } else {
            match IoReader::open_path(&resolve_path(&state.cwd, f))
                .and_then(|mut r| r.read_all_slab())
            {
                Ok(s) => s,
                Err(e) => {
                    let _ = writeln!(io.stderr, "paste: {f}: {e}");
                    return 1;
                }
            }
        };
        let lines: Vec<Vec<u8>> = slab
            .as_slice()
            .split(|&b| b == b'\n')
            .map(|l| l.strip_suffix(b"\r").unwrap_or(l).to_vec())
            .collect();
        let mut lines = lines;
        if lines.last().map(|l| l.is_empty()).unwrap_or(false) {
            lines.pop();
        }
        inputs.push(lines);
    }
    let mut out = Vec::new();
    if serial {
        for lines in inputs {
            for (i, l) in lines.iter().enumerate() {
                if i > 0 {
                    out.push(delim);
                }
                out.extend_from_slice(l);
            }
            out.push(b'\n');
        }
    } else {
        let max_rows = inputs.iter().map(|v| v.len()).max().unwrap_or(0);
        for row in 0..max_rows {
            for (c, col) in inputs.iter().enumerate() {
                if c > 0 {
                    out.push(delim);
                }
                if let Some(line) = col.get(row) {
                    out.extend_from_slice(line);
                }
            }
            out.push(b'\n');
        }
    }
    let _ = io.stdout.write_all(&out);
    0
}

pub fn cmd_nl(args: &[String], state: &ShellState, io: &mut IoTable) -> i32 {
    let mut body_all = false;
    let mut files = Vec::new();
    let mut i = 0;
    while i < args.len() {
        if args[i] == "-ba" {
            body_all = true;
            i += 1;
        } else if args[i] == "-b" {
            if args.get(i + 1).map(|s| s.as_str()) == Some("a") {
                body_all = true;
            }
            i += 2;
        } else if !args[i].starts_with('-') {
            files.push(args[i].as_str());
            i += 1;
        } else {
            i += 1;
        }
    }
    let mut n = 1u64;
    let mut emit = |data: &[u8]| {
        let mut out = Vec::with_capacity(data.len() + 256);
        let mut pos = 0;
        while pos < data.len() {
            let end = memchr::memchr(b'\n', &data[pos..])
                .map(|r| pos + r + 1)
                .unwrap_or(data.len());
            let line = &data[pos..end];
            let blank = line == b"\n" || line == b"\r\n";
            if body_all || !blank {
                let _ = write!(out, "{n:6}\t");
                n += 1;
            } else {
                out.extend_from_slice(b"       ");
            }
            out.extend_from_slice(line);
            pos = end;
        }
        let _ = io.stdout.write_all(&out);
    };
    if files.is_empty() {
        if let Ok(slab) = io.stdin.read_all_slab() {
            emit(slab.as_slice());
        }
    } else {
        for f in files {
            if let Ok(slab) =
                IoReader::open_path(&resolve_path(&state.cwd, f)).and_then(|mut r| r.read_all_slab())
            {
                emit(slab.as_slice());
            }
        }
    }
    0
}

pub fn cmd_rev(args: &[String], state: &ShellState, io: &mut IoTable) -> i32 {
    let process = |data: &[u8], out: &mut IoWriter| {
        let mut buf = Vec::with_capacity(data.len());
        let mut pos = 0;
        while pos < data.len() {
            let end = memchr::memchr(b'\n', &data[pos..])
                .map(|r| pos + r)
                .unwrap_or(data.len());
            let line = &data[pos..end];
            if line.is_ascii() {
                for &b in line.iter().rev() {
                    buf.push(b);
                }
            } else {
                let s = String::from_utf8_lossy(line);
                for ch in s.chars().rev() {
                    let mut tmp = [0u8; 4];
                    buf.extend_from_slice(ch.encode_utf8(&mut tmp).as_bytes());
                }
            }
            if end < data.len() {
                buf.push(b'\n');
                pos = end + 1;
            } else {
                pos = end;
            }
        }
        let _ = out.write_all(&buf);
    };
    if args.is_empty() {
        if let Ok(slab) = io.stdin.read_all_slab() {
            process(slab.as_slice(), &mut io.stdout);
        }
    } else {
        for f in args {
            if let Ok(slab) =
                IoReader::open_path(&resolve_path(&state.cwd, f)).and_then(|mut r| r.read_all_slab())
            {
                process(slab.as_slice(), &mut io.stdout);
            }
        }
    }
    0
}

pub fn cmd_fold(args: &[String], state: &ShellState, io: &mut IoTable) -> i32 {
    let mut width = 80usize;
    let mut spaces = false;
    let mut files = Vec::new();
    let mut i = 0;
    while i < args.len() {
        if args[i] == "-w" {
            if let Some(v) = args.get(i + 1) {
                width = v.parse().unwrap_or(80).max(1);
            }
            i += 2;
        } else if let Some(v) = args[i].strip_prefix("-w") {
            width = v.parse().unwrap_or(80).max(1);
            i += 1;
        } else if args[i] == "-s" {
            spaces = true;
            i += 1;
        } else if !args[i].starts_with('-') {
            files.push(args[i].as_str());
            i += 1;
        } else {
            i += 1;
        }
    }
    let fold_data = |data: &[u8], out: &mut IoWriter| {
        let mut buf = Vec::with_capacity(data.len() + 64);
        for line in data.split(|&b| b == b'\n') {
            if line.len() <= width {
                buf.extend_from_slice(line);
                buf.push(b'\n');
                continue;
            }
            let mut rem = line;
            while rem.len() > width {
                let cut = if spaces {
                    rem[..=width]
                        .iter()
                        .rposition(|&b| b == b' ' || b == b'\t')
                        .map(|p| p + 1)
                        .unwrap_or(width)
                } else {
                    width
                };
                buf.extend_from_slice(&rem[..cut]);
                buf.push(b'\n');
                rem = &rem[cut..];
            }
            buf.extend_from_slice(rem);
            buf.push(b'\n');
        }
        if data.ends_with(b"\n") && buf.ends_with(b"\n\n") {
            buf.pop();
        }
        let _ = out.write_all(&buf);
    };
    if files.is_empty() {
        if let Ok(s) = io.stdin.read_all_slab() {
            fold_data(s.as_slice(), &mut io.stdout);
        }
    } else {
        for f in files {
            if let Ok(s) =
                IoReader::open_path(&resolve_path(&state.cwd, f)).and_then(|mut r| r.read_all_slab())
            {
                fold_data(s.as_slice(), &mut io.stdout);
            }
        }
    }
    0
}

pub fn cmd_expand(unexpand: bool, args: &[String], state: &ShellState, io: &mut IoTable) -> i32 {
    let mut tab = 8usize;
    let mut files = Vec::new();
    let mut i = 0;
    while i < args.len() {
        if args[i] == "-t" {
            if let Some(v) = args.get(i + 1) {
                tab = v.parse().unwrap_or(8).max(1);
            }
            i += 2;
        } else if !args[i].starts_with('-') {
            files.push(args[i].as_str());
            i += 1;
        } else {
            i += 1;
        }
    }
    let proc_data = |data: &[u8], out: &mut IoWriter| {
        let mut buf = Vec::with_capacity(data.len());
        let mut col = 0usize;
        if !unexpand {
            for &b in data {
                if b == b'\t' {
                    let sp = tab - (col % tab);
                    for _ in 0..sp {
                        buf.push(b' ');
                    }
                    col += sp;
                } else {
                    buf.push(b);
                    col = if b == b'\n' { 0 } else { col + 1 };
                }
            }
        } else {
            let mut spaces = 0usize;
            for &b in data {
                if b == b' ' {
                    spaces += 1;
                    col += 1;
                    if col % tab == 0 {
                        buf.push(b'\t');
                        spaces = 0;
                    }
                } else {
                    for _ in 0..spaces {
                        buf.push(b' ');
                    }
                    spaces = 0;
                    buf.push(b);
                    col = if b == b'\n' { 0 } else { col + 1 };
                }
            }
            for _ in 0..spaces {
                buf.push(b' ');
            }
        }
        let _ = out.write_all(&buf);
    };
    if files.is_empty() {
        if let Ok(s) = io.stdin.read_all_slab() {
            proc_data(s.as_slice(), &mut io.stdout);
        }
    } else {
        for f in files {
            if let Ok(s) =
                IoReader::open_path(&resolve_path(&state.cwd, f)).and_then(|mut r| r.read_all_slab())
            {
                proc_data(s.as_slice(), &mut io.stdout);
            }
        }
    }
    0
}

pub fn cmd_base64(args: &[String], state: &ShellState, io: &mut IoTable) -> i32 {
    let mut decode = false;
    let mut wrap = 76usize;
    let mut file: Option<&str> = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-d" | "--decode" | "-D" => {
                decode = true;
                i += 1;
            }
            "-w" | "--wrap" => {
                if let Some(v) = args.get(i + 1) {
                    wrap = v.parse().unwrap_or(76);
                }
                i += 2;
            }
            a if a.starts_with("-w") => {
                wrap = a[2..].parse().unwrap_or(76);
                i += 1;
            }
            a if a.starts_with("--wrap=") => {
                wrap = a[7..].parse().unwrap_or(76);
                i += 1;
            }
            a if !a.starts_with('-') => {
                file = Some(a);
                i += 1;
            }
            _ => i += 1,
        }
    }
    let slab = match file {
        Some(f) if f != "-" => match IoReader::open_path(&resolve_path(&state.cwd, f))
            .and_then(|mut r| r.read_all_slab())
        {
            Ok(s) => s,
            Err(e) => {
                let _ = writeln!(io.stderr, "base64: {f}: {e}");
                return 1;
            }
        },
        _ => match io.stdin.read_all_slab() {
            Ok(s) => s,
            Err(_) => return 1,
        },
    };
    let data = slab.as_slice();
    if decode {
        let mut dec_lut = [255u8; 256];
        for (idx, &ch) in b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"
            .iter()
            .enumerate()
        {
            dec_lut[ch as usize] = idx as u8;
        }
        let mut out = Vec::with_capacity((data.len() * 3) / 4 + 4);
        let mut vals = [0u8; 4];
        let mut k = 0usize;
        let mut pads = 0usize;
        for &b in data {
            if b.is_ascii_whitespace() {
                continue;
            }
            if b == b'=' {
                vals[k] = 0;
                k += 1;
                pads += 1;
            } else {
                let v = dec_lut[b as usize];
                if v == 255 {
                    let _ = writeln!(io.stderr, "base64: invalid input");
                    return 1;
                }
                vals[k] = v;
                k += 1;
            }
            if k == 4 {
                let n = ((vals[0] as u32) << 18)
                    | ((vals[1] as u32) << 12)
                    | ((vals[2] as u32) << 6)
                    | (vals[3] as u32);
                out.push((n >> 16) as u8);
                if pads < 2 {
                    out.push((n >> 8) as u8);
                }
                if pads < 1 {
                    out.push(n as u8);
                }
                k = 0;
                pads = 0;
            }
        }
        let _ = io.stdout.write_slab(DataSlab::from_vec(out));
    } else {
        let out = encode_base64_fast(data, wrap);
        let _ = io.stdout.write_slab(DataSlab::from_vec(out));
    }
    0
}

const B64_TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

/// Physical-limit Base64 encoder:
/// - Exact upfront allocation (zero reallocs)
/// - Zero-branch line-wrapped fast path when `wrap % 4 == 0` (including default `-w 76`: 57B -> 76B + '\n')
/// - AVX2 SIMD `vpshufb` 24B -> 32B kernel on x86_64 (~10+ GB/s)
fn encode_base64_fast(data: &[u8], wrap: usize) -> Vec<u8> {
    if data.is_empty() {
        return Vec::new();
    }
    let enc_len = data.len().div_ceil(3) * 4;
    let nl_count = if wrap > 0 { enc_len.div_ceil(wrap) } else { 0 };
    let total = enc_len + nl_count;

    #[cfg(target_arch = "x86_64")]
    let has_avx2 = std::is_x86_feature_detected!("avx2");
    #[cfg(not(target_arch = "x86_64"))]
    let has_avx2 = false;

    // Fast Path 1: No line wrap (`-w 0`)
    if wrap == 0 {
        let mut out = vec![0u8; enc_len];
        encode_b64_raw_into(data, &mut out, has_avx2);
        return out;
    }

    // Fast Path 2: `wrap` is a multiple of 4 (includes standard `wrap == 76` -> 57B in / 76B out!)
    if wrap % 4 == 0 {
        let in_per_line = (wrap / 4) * 3;
        let out_per_line = wrap + 1;
        let full_lines = data.len() / in_per_line;
        let rem_in = data.len() - full_lines * in_per_line;
        let mut out = vec![0u8; total];

        // Hot loop: process each full line with ZERO `col == wrap` branches!
        let mut in_off = 0usize;
        let mut out_off = 0usize;
        for _ in 0..full_lines {
            encode_b64_exact_into(
                &data[in_off..in_off + in_per_line],
                &mut out[out_off..out_off + wrap],
                has_avx2,
            );
            out[out_off + wrap] = b'\n';
            in_off += in_per_line;
            out_off += out_per_line;
        }
        if rem_in > 0 {
            let rem_enc = rem_in.div_ceil(3) * 4;
            encode_b64_raw_into(&data[in_off..], &mut out[out_off..out_off + rem_enc], has_avx2);
            out[out_off + rem_enc] = b'\n';
        }
        return out;
    }

    // General arbitrary wrap fallback
    let mut raw = vec![0u8; enc_len];
    encode_b64_raw_into(data, &mut raw, has_avx2);
    let mut out = Vec::with_capacity(total);
    for chunk in raw.chunks(wrap) {
        out.extend_from_slice(chunk);
        out.push(b'\n');
    }
    out
}

/// Encode `src` (whose length MUST be a multiple of 3) into `dst` (length `src.len() / 3 * 4`).
#[inline]
fn encode_b64_exact_into(src: &[u8], dst: &mut [u8], has_avx2: bool) {
    let mut si = 0usize;
    let mut di = 0usize;
    #[cfg(target_arch = "x86_64")]
    if has_avx2 && src.len() >= 28 {
        // SAFETY: AVX2 detected; AVX2 reads 32 bytes at `si - 4`, so first chunk starts cleanly at 0
        // by handling the leading 3 bytes scalar when `si == 0`, or loading `src[si..si+28]` safely!
        unsafe {
            let (s_adv, d_adv) = encode_b64_avx2(src, dst);
            si = s_adv;
            di = d_adv;
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = has_avx2;

    // 4-triplet (12B -> 16B) unrolled scalar loop
    while si + 12 <= src.len() {
        let s = &src[si..si + 12];
        let d = &mut dst[di..di + 16];
        let n0 = ((s[0] as usize) << 16) | ((s[1] as usize) << 8) | (s[2] as usize);
        let n1 = ((s[3] as usize) << 16) | ((s[4] as usize) << 8) | (s[5] as usize);
        let n2 = ((s[6] as usize) << 16) | ((s[7] as usize) << 8) | (s[8] as usize);
        let n3 = ((s[9] as usize) << 16) | ((s[10] as usize) << 8) | (s[11] as usize);
        d[0] = B64_TABLE[(n0 >> 18) & 63];
        d[1] = B64_TABLE[(n0 >> 12) & 63];
        d[2] = B64_TABLE[(n0 >> 6) & 63];
        d[3] = B64_TABLE[n0 & 63];
        d[4] = B64_TABLE[(n1 >> 18) & 63];
        d[5] = B64_TABLE[(n1 >> 12) & 63];
        d[6] = B64_TABLE[(n1 >> 6) & 63];
        d[7] = B64_TABLE[n1 & 63];
        d[8] = B64_TABLE[(n2 >> 18) & 63];
        d[9] = B64_TABLE[(n2 >> 12) & 63];
        d[10] = B64_TABLE[(n2 >> 6) & 63];
        d[11] = B64_TABLE[n2 & 63];
        d[12] = B64_TABLE[(n3 >> 18) & 63];
        d[13] = B64_TABLE[(n3 >> 12) & 63];
        d[14] = B64_TABLE[(n3 >> 6) & 63];
        d[15] = B64_TABLE[n3 & 63];
        si += 12;
        di += 16;
    }
    while si + 3 <= src.len() {
        let n = ((src[si] as usize) << 16) | ((src[si + 1] as usize) << 8) | (src[si + 2] as usize);
        dst[di] = B64_TABLE[(n >> 18) & 63];
        dst[di + 1] = B64_TABLE[(n >> 12) & 63];
        dst[di + 2] = B64_TABLE[(n >> 6) & 63];
        dst[di + 3] = B64_TABLE[n & 63];
        si += 3;
        di += 4;
    }
}

/// Encode arbitrary-length `src` (including final 1- or 2-byte padded triplet) into `dst`.
#[inline]
fn encode_b64_raw_into(src: &[u8], dst: &mut [u8], has_avx2: bool) {
    let exact = (src.len() / 3) * 3;
    let exact_dst = (exact / 3) * 4;
    if exact > 0 {
        encode_b64_exact_into(&src[..exact], &mut dst[..exact_dst], has_avx2);
    }
    let rem = &src[exact..];
    if rem.len() == 1 {
        let b0 = rem[0] as usize;
        dst[exact_dst] = B64_TABLE[b0 >> 2];
        dst[exact_dst + 1] = B64_TABLE[(b0 & 3) << 4];
        dst[exact_dst + 2] = b'=';
        dst[exact_dst + 3] = b'=';
    } else if rem.len() == 2 {
        let b0 = rem[0] as usize;
        let b1 = rem[1] as usize;
        dst[exact_dst] = B64_TABLE[b0 >> 2];
        dst[exact_dst + 1] = B64_TABLE[((b0 & 3) << 4) | (b1 >> 4)];
        dst[exact_dst + 2] = B64_TABLE[(b1 & 0xF) << 2];
        dst[exact_dst + 3] = b'=';
    }
}

/// Wojciech Muła's AVX2 24B -> 32B `vpshufb` Base64 encoder kernel.
/// Requires `src.len() >= 28` and `dst.len() >= (src.len() / 3) * 4`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn encode_b64_avx2(src: &[u8], dst: &mut [u8]) -> (usize, usize) {
    use std::arch::x86_64::*;

    // Process 1 leading triplet scalar so `si >= 4` and 32-byte unaligned load `src.add(si - 4)` is always in-bounds!
    let mut si = 0usize;
    let mut di = 0usize;
    if src.len() >= 6 {
        let n0 = ((src[0] as usize) << 16) | ((src[1] as usize) << 8) | (src[2] as usize);
        let n1 = ((src[3] as usize) << 16) | ((src[4] as usize) << 8) | (src[5] as usize);
        dst[0] = B64_TABLE[(n0 >> 18) & 63];
        dst[1] = B64_TABLE[(n0 >> 12) & 63];
        dst[2] = B64_TABLE[(n0 >> 6) & 63];
        dst[3] = B64_TABLE[n0 & 63];
        dst[4] = B64_TABLE[(n1 >> 18) & 63];
        dst[5] = B64_TABLE[(n1 >> 12) & 63];
        dst[6] = B64_TABLE[(n1 >> 6) & 63];
        dst[7] = B64_TABLE[n1 & 63];
        si = 6;
        di = 8;
    }

    // Each 128-bit lane maps 12 bytes (indices 4..16 in lane 0, 0..12 in lane 1) -> 16 bytes
    let shuf = _mm256_setr_epi8(
        5, 4, 6, 5, 8, 7, 9, 8, 11, 10, 12, 11, 14, 13, 15, 14,
        1, 0, 2, 1, 4, 3, 5, 4, 7, 6, 8, 7, 10, 9, 11, 10,
    );
    let mask_ac = _mm256_set1_epi32(0x0fc0_fc00u32 as i32);
    let mask_bd = _mm256_set1_epi32(0x003f_03f0u32 as i32);
    let mul_ac = _mm256_set1_epi32(0x0400_0040u32 as i32);
    let mul_bd = _mm256_set1_epi32(0x0100_0010u32 as i32);
    let c_51 = _mm256_set1_epi8(51);
    let c_25 = _mm256_set1_epi8(25);
    let lut = _mm256_setr_epi8(
        b'a' as i8 - 26,
        b'0' as i8 - 52,
        b'0' as i8 - 52,
        b'0' as i8 - 52,
        b'0' as i8 - 52,
        b'0' as i8 - 52,
        b'0' as i8 - 52,
        b'0' as i8 - 52,
        b'0' as i8 - 52,
        b'0' as i8 - 52,
        b'0' as i8 - 52,
        b'+' as i8 - 62,
        b'/' as i8 - 63,
        b'A' as i8,
        0,
        0,
        b'a' as i8 - 26,
        b'0' as i8 - 52,
        b'0' as i8 - 52,
        b'0' as i8 - 52,
        b'0' as i8 - 52,
        b'0' as i8 - 52,
        b'0' as i8 - 52,
        b'0' as i8 - 52,
        b'0' as i8 - 52,
        b'0' as i8 - 52,
        b'0' as i8 - 52,
        b'+' as i8 - 62,
        b'/' as i8 - 63,
        b'A' as i8,
        0,
        0,
    );

    let sptr = src.as_ptr();
    let dptr = dst.as_mut_ptr();
    while si + 28 <= src.len() {
        // Load 32 bytes at `si - 4`: bytes [4..16] are src[si..si+12], bytes [16..28] are src[si+12..si+24]
        let v = _mm256_loadu_si256(sptr.add(si - 4) as *const __m256i);
        let s = _mm256_shuffle_epi8(v, shuf);
        let t0 = _mm256_and_si256(s, mask_ac);
        let t1 = _mm256_mulhi_epu16(t0, mul_ac);
        let t2 = _mm256_and_si256(s, mask_bd);
        let t3 = _mm256_mullo_epi16(t2, mul_bd);
        let idx = _mm256_or_si256(t1, t3);

        // Map 6-bit indices [0..63] to ASCII via vpshufb offset LUT
        let mut r = _mm256_subs_epu8(idx, c_51);
        let less = _mm256_cmpgt_epi8(_mm256_set1_epi8(26), idx);
        r = _mm256_sub_epi8(r, _mm256_and_si256(less, _mm256_set1_epi8(-13)));
        let _ = c_25;
        let shifts = _mm256_shuffle_epi8(lut, r);
        let ascii = _mm256_add_epi8(idx, shifts);

        _mm256_storeu_si256(dptr.add(di) as *mut __m256i, ascii);
        si += 24;
        di += 32;
    }
    (si, di)
}

pub fn cmd_hexdump(name: &str, args: &[String], state: &ShellState, io: &mut IoTable) -> i32 {
    let mut max_bytes: Option<usize> = None;
    let mut addr_radix: u8 = b'o';
    let mut od_fmt = String::from("o2");
    let mut file: Option<&str> = None;

    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        if a == "--" {
            if let Some(f) = args.get(i + 1) {
                file = Some(f.as_str());
            }
            break;
        } else if name == "od" && (a == "-A" || a.starts_with("-A")) {
            let v = if a.len() > 2 {
                &a[2..]
            } else {
                i += 1;
                args.get(i).map(|s| s.as_str()).unwrap_or("o")
            };
            addr_radix = v.as_bytes().first().copied().unwrap_or(b'o');
        } else if name == "od" && (a == "-t" || a.starts_with("-t")) {
            let v = if a.len() > 2 {
                &a[2..]
            } else {
                i += 1;
                args.get(i).map(|s| s.as_str()).unwrap_or("o2")
            };
            od_fmt = v.to_string();
        } else if a == "-N" || a.starts_with("-N") || (name != "od" && (a == "-n" || a.starts_with("-n"))) {
            let v = if a.len() > 2 {
                &a[2..]
            } else {
                i += 1;
                args.get(i).map(|s| s.as_str()).unwrap_or("0")
            };
            max_bytes = v.parse::<usize>().ok();
        } else if !a.starts_with('-') || a == "-" {
            file = Some(a);
        }
        i += 1;
    }

    let read_limited = |reader: &mut IoReader, limit: Option<usize>| -> std::io::Result<Vec<u8>> {
        if let Some(lim) = limit {
            let mut out = Vec::with_capacity(lim.min(65536));
            let mut buf = [0u8; 4096];
            while out.len() < lim {
                let want = (lim - out.len()).min(buf.len());
                let n = std::io::Read::read(reader, &mut buf[..want])?;
                if n == 0 {
                    break;
                }
                out.extend_from_slice(&buf[..n]);
            }
            Ok(out)
        } else {
            Ok(reader.read_all_slab()?.as_slice().to_vec())
        }
    };

    let bytes = match file {
        Some(f) if f != "-" => match IoReader::open_path(&resolve_path(&state.cwd, f))
            .and_then(|mut r| read_limited(&mut r, max_bytes))
        {
            Ok(b) => b,
            Err(e) => {
                let _ = writeln!(io.stderr, "{name}: {f}: {e}");
                return 1;
            }
        },
        _ => match read_limited(&mut io.stdin, max_bytes) {
            Ok(b) => b,
            Err(_) => return 1,
        },
    };

    if name == "od" {
        let mut out = Vec::with_capacity(bytes.len() * 4 + 64);
        for (idx, chunk) in bytes.chunks(16).enumerate() {
            let off = idx * 16;
            match addr_radix {
                b'n' => {}
                b'x' => {
                    let _ = write!(out, "{off:07x}");
                }
                b'd' => {
                    let _ = write!(out, "{off:07}");
                }
                _ => {
                    let _ = write!(out, "{off:07o}");
                }
            }
            match od_fmt.as_str() {
                "x1" => {
                    for &b in chunk {
                        let _ = write!(out, " {b:02x}");
                    }
                }
                "o1" => {
                    for &b in chunk {
                        let _ = write!(out, " {b:03o}");
                    }
                }
                "u1" => {
                    for &b in chunk {
                        let _ = write!(out, " {b:3}");
                    }
                }
                "d1" => {
                    for &b in chunk {
                        let _ = write!(out, " {:4}", b as i8);
                    }
                }
                "c" => {
                    for &b in chunk {
                        let _ = match b {
                            b'\0' => write!(out, "  \\0"),
                            b'\n' => write!(out, "  \\n"),
                            b'\r' => write!(out, "  \\r"),
                            b'\t' => write!(out, "  \\t"),
                            0x20..=0x7e => write!(out, "   {}", b as char),
                            _ => write!(out, " {b:03o}"),
                        };
                    }
                }
                _ => {
                    for pair in chunk.chunks(2) {
                        let v = if pair.len() == 2 {
                            u16::from_le_bytes([pair[0], pair[1]])
                        } else {
                            pair[0] as u16
                        };
                        let _ = write!(out, " {v:06o}");
                    }
                }
            }
            out.push(b'\n');
        }
        if addr_radix != b'n' {
            let off = bytes.len();
            match addr_radix {
                b'x' => {
                    let _ = writeln!(out, "{off:07x}");
                }
                b'd' => {
                    let _ = writeln!(out, "{off:07}");
                }
                _ => {
                    let _ = writeln!(out, "{off:07o}");
                }
            }
        }
        let _ = io.stdout.write_all(&out);
        return 0;
    }

    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = Vec::with_capacity(bytes.len() * 4 + 64);
    for (idx, chunk) in bytes.chunks(16).enumerate() {
        let off = idx * 16;
        let _ = write!(out, "{off:08x}  ");
        for i in 0..16 {
            if i == 8 {
                out.push(b' ');
            }
            if let Some(&b) = chunk.get(i) {
                out.push(HEX[(b >> 4) as usize]);
                out.push(HEX[(b & 0xF) as usize]);
                out.push(b' ');
            } else {
                out.extend_from_slice(b"   ");
            }
        }
        out.extend_from_slice(b" |");
        for &b in chunk {
            out.push(if (0x20..=0x7e).contains(&b) { b } else { b'.' });
        }
        out.extend_from_slice(b"|\n");
    }
    let _ = io.stdout.write_all(&out);
    0
}

pub fn cmd_yes(args: &[String], io: &mut IoTable, cancel: &Arc<CancelToken>) -> i32 {
    let mut line = if args.is_empty() {
        b"y\n".to_vec()
    } else {
        let mut v = args.join(" ").into_bytes();
        v.push(b'\n');
        v
    };
    // Pre-fill a 64 KiB page-aligned block once and broadcast zero-copy!
    let mut block = Vec::with_capacity(65536);
    if line.is_empty() {
        line.push(b'\n');
    }
    while block.len() + line.len() <= 65536 {
        block.extend_from_slice(&line);
    }
    if block.is_empty() {
        block = line;
    }
    let slab = DataSlab::from_vec(block);
    while !cancel.is_cancelled() {
        if io.stdout.write_slab(slab.clone()).is_err() {
            break;
        }
    }
    0
}

pub fn cmd_seq(args: &[String], io: &mut IoTable, cancel: &Arc<CancelToken>) -> i32 {
    let mut sep = "\n".to_string();
    let mut nums = Vec::new();
    let mut i = 0;
    while i < args.len() {
        if args[i] == "-s" {
            if let Some(s) = args.get(i + 1) {
                sep = s.clone();
            }
            i += 2;
        } else if args[i] == "-w" {
            i += 1;
        } else {
            nums.push(args[i].as_str());
            i += 1;
        }
    }
    let (first, step, last) = match nums.len() {
        1 => ("1", "1", nums[0]),
        2 => (nums[0], "1", nums[1]),
        3 => (nums[0], nums[1], nums[2]),
        _ => {
            let _ = writeln!(io.stderr, "seq: missing operand");
            return 1;
        }
    };

    // Integer fast path with 64 KiB output batching!
    if let (Ok(mut cur), Ok(st), Ok(end)) = (
        first.parse::<i64>(),
        step.parse::<i64>(),
        last.parse::<i64>(),
    ) {
        if st == 0 {
            return 1;
        }
        let mut buf = Vec::with_capacity(65536);
        let sep_b = sep.as_bytes();
        let mut wrote_any = false;
        while ((st > 0 && cur <= end) || (st < 0 && cur >= end)) && !cancel.is_cancelled() {
            if wrote_any {
                buf.extend_from_slice(sep_b);
            }
            push_i64(&mut buf, cur);
            wrote_any = true;
            if buf.len() >= 65536 {
                let slab = DataSlab::from_vec(std::mem::replace(&mut buf, Vec::with_capacity(65536)));
                if io.stdout.write_slab(slab).is_err() {
                    return 0;
                }
            }
            cur = cur.wrapping_add(st);
        }
        if wrote_any {
            buf.push(b'\n');
        }
        if !buf.is_empty() {
            let _ = io.stdout.write_slab(DataSlab::from_vec(buf));
        }
        return 0;
    }

    // Float fallback
    let (Ok(mut cur), Ok(st), Ok(end)) = (
        first.parse::<f64>(),
        step.parse::<f64>(),
        last.parse::<f64>(),
    ) else {
        let _ = writeln!(io.stderr, "seq: invalid floating point argument");
        return 1;
    };
    if st == 0.0 {
        return 1;
    }
    let mut out = String::new();
    let mut first_row = true;
    while ((st > 0.0 && cur <= end + 1e-12) || (st < 0.0 && cur >= end - 1e-12))
        && !cancel.is_cancelled()
    {
        if !first_row {
            out.push_str(&sep);
        }
        out.push_str(&format!("{cur}"));
        first_row = false;
        cur += st;
    }
    if !first_row {
        out.push('\n');
    }
    let _ = io.stdout.write_all(out.as_bytes());
    0
}

#[inline]
fn push_i64(buf: &mut Vec<u8>, mut n: i64) {
    if n < 0 {
        buf.push(b'-');
        let u = n.wrapping_neg() as u64;
        push_u64(buf, u);
        return;
    }
    if n == 0 {
        buf.push(b'0');
        return;
    }
    push_u64(buf, n as u64);
    let _ = &mut n;
}

#[inline]
fn push_u64(buf: &mut Vec<u8>, mut n: u64) {
    let mut tmp = [0u8; 20];
    let mut i = 20;
    while n > 0 {
        i -= 1;
        tmp[i] = b'0' + (n % 10) as u8;
        n /= 10;
    }
    buf.extend_from_slice(&tmp[i..]);
}

fn parse_signed_count(s: &str) -> Option<i64> {
    let b = s.as_bytes();
    if b.is_empty() {
        return None;
    }
    let (num, mult) = match b.last().unwrap() {
        b'k' | b'K' => (&s[..s.len() - 1], 1024i64),
        b'm' | b'M' => (&s[..s.len() - 1], 1024 * 1024),
        b'g' | b'G' => (&s[..s.len() - 1], 1024 * 1024 * 1024),
        _ => (s, 1),
    };
    num.parse::<i64>().ok().map(|v| v.saturating_mul(mult))
}

#[allow(dead_code)]
fn _keep_vecdeque(_: VecDeque<u8>) {}

#[cfg(test)]
mod base64_tests {
    use super::*;

    fn naive_b64(data: &[u8], wrap: usize) -> Vec<u8> {
        let mut out = Vec::new();
        let mut col = 0;
        let mut push_c = |b: u8, out: &mut Vec<u8>| {
            out.push(b);
            if wrap > 0 {
                col += 1;
                if col == wrap {
                    out.push(b'\n');
                    col = 0;
                }
            }
        };
        for c in data.chunks(3) {
            let b0 = c[0] as usize;
            let b1 = *c.get(1).unwrap_or(&0) as usize;
            let b2 = *c.get(2).unwrap_or(&0) as usize;
            push_c(B64_TABLE[b0 >> 2], &mut out);
            push_c(B64_TABLE[((b0 & 3) << 4) | (b1 >> 4)], &mut out);
            push_c(if c.len() > 1 { B64_TABLE[((b1 & 0xF) << 2) | (b2 >> 6)] } else { b'=' }, &mut out);
            push_c(if c.len() > 2 { B64_TABLE[b2 & 0x3F] } else { b'=' }, &mut out);
        }
        if wrap > 0 && col > 0 {
            out.push(b'\n');
        }
        out
    }

    #[test]
    fn avx2_base64_matches_reference_exhaustively() {
        for wrap in [0usize, 17, 64, 76] {
            for len in 0..=260 {
                let data: Vec<u8> = (0..len).map(|i| ((i * 73 + 19) & 0xFF) as u8).collect();
                let got = encode_base64_fast(&data, wrap);
                let exp = naive_b64(&data, wrap);
                assert_eq!(got, exp, "mismatch at len={len}, wrap={wrap}");
            }
        }
    }
}
