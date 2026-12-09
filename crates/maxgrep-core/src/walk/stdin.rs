//! Standard input execution driver: regular-file mmap fast path, windowed
//! verdict path, windowed streaming path, and whole-stream fallback.

use std::io::{self, Read};

use memchr::memrchr;

use crate::decompress::{bom_encoding, strip_bom};
use crate::engine::count_newlines;
use crate::scan::{push_name, Searcher};

use super::file_scan::{format_count_line, scan_chunked, SearchCapabilities};
#[cfg(unix)]
use super::loader::Map;
use super::loader::Encoding;
use super::output::{err_stdin, stdin_name, write_err, write_out, WorkerSink, STREAM_FLUSH};
use super::RunResult;

const STDIN_WINDOW: usize = 4 << 20;
const STDIN_INIT_CAP: usize = 64 << 10;

enum StdinStart {
    Done(RunResult),
    Whole(Vec<u8>),
}

/// Fast path for a regular file redirected to fd 0 (`maxgrep pat < big.log`).
#[cfg(unix)]
fn stdin_mapped(
    s: &Searcher,
    caps: &SearchCapabilities,
    show_name: bool,
    mmap_min: u64,
) -> Option<RunResult> {
    let mut st: libc::stat = unsafe { std::mem::zeroed() };
    if unsafe { libc::fstat(0, &mut st) } != 0
        || st.st_mode & libc::S_IFMT != libc::S_IFREG
        || st.st_size <= 0
    {
        return None;
    }
    let size = st.st_size as u64;
    if size < mmap_min {
        return None;
    }
    let map = unsafe { Map::new(0, size as usize) }?;
    let src = map.as_slice();
    if bom_encoding(src).is_some() {
        return None;
    }
    let mut direct = |b: &[u8]| {
        let _ = write_out(b);
    };
    if s.o.skip_binary {
        if let Some(off) = s.binary_at(src) {
            let mut out = Vec::new();
            let oc = s.scan_with_flush(
                src,
                stdin_name(),
                show_name,
                &mut out,
                0,
                &mut |_: &[u8]| {},
                Some(off),
            );
            if !out.is_empty() {
                let _ = write_out(&out);
            }
            return Some(RunResult {
                selected: oc.selected,
                error: false,
            });
        }
    }
    let selected = if caps.chunkable {
        scan_chunked(s, caps, src, stdin_name(), show_name, &mut direct).0
    } else {
        let mut out = Vec::new();
        let oc = s.scan_with_flush(
            src,
            stdin_name(),
            show_name,
            &mut out,
            STREAM_FLUSH,
            &mut direct,
            None,
        );
        if !out.is_empty() {
            let _ = write_out(&out);
        }
        oc.selected
    };
    Some(RunResult {
        selected,
        error: false,
    })
}

/// Search an in-memory byte slice (e.g., from an in-process zero-copy pipeline)
/// using parallel chunking whenever eligible, routing output through `write_out`.
pub fn run_slice(s: &Searcher, raw: &[u8], show_name: bool) -> RunResult {
    let caps = SearchCapabilities::of(s);
    let mut decoded = Vec::new();
    let src: &[u8] = if let Some(enc) = match s.o.encoding {
        Encoding::Bytes => None,
        Encoding::Auto => bom_encoding(raw),
        Encoding::Named(enc) => Some(enc),
    } {
        decoded = enc
            .decode_with_bom_removal(raw)
            .0
            .into_owned()
            .into_bytes();
        strip_bom(&decoded)
    } else {
        strip_bom(raw)
    };
    let mut direct = |b: &[u8]| {
        let _ = write_out(b);
    };
    if s.o.skip_binary {
        if let Some(off) = s.binary_at(src) {
            let mut out = Vec::new();
            let oc = s.scan_with_flush(
                src,
                stdin_name(),
                show_name,
                &mut out,
                0,
                &mut |_: &[u8]| {},
                Some(off),
            );
            if !out.is_empty() {
                let _ = write_out(&out);
            }
            return RunResult {
                selected: oc.selected,
                error: false,
            };
        }
    }
    let selected = if caps.chunkable && src.len() >= (4 << 20) {
        scan_chunked(s, &caps, src, stdin_name(), show_name, &mut direct).0
    } else {
        let mut out = Vec::new();
        let oc = s.scan_with_flush(
            src,
            stdin_name(),
            show_name,
            &mut out,
            STREAM_FLUSH,
            &mut direct,
            None,
        );
        if !out.is_empty() {
            let _ = write_out(&out);
        }
        oc.selected
    };
    RunResult {
        selected,
        error: false,
    }
}

pub fn run_stdin(s: &Searcher, show_name: bool, mmap_min: u64) -> RunResult {
    let o = &s.o;
    let caps = SearchCapabilities::of(s);
    #[cfg(not(unix))]
    let _ = mmap_min;

    let enc_ok = matches!(o.encoding, Encoding::Bytes | Encoding::Auto);
    let verdict = caps.streamable
        && o.rec_sep == b'\n'
        && (o.files_with || o.files_without || o.quiet)
        && !o.heading
        && enc_ok;
    let windowed =
        !verdict && caps.chunkable && !o.files_with && !o.files_without && !o.heading && enc_ok;

    #[cfg(unix)]
    {
        let mappable = !o.files_with && !o.files_without && !o.quiet && enc_ok && !o.zip;
        if mappable {
            if let Some(r) = stdin_mapped(s, &caps, show_name, mmap_min) {
                return r;
            }
        }
    }

    let mut buf = Vec::new();
    if verdict {
        match run_stdin_verdict(s) {
            StdinStart::Done(r) => return r,
            StdinStart::Whole(head) => buf = head,
        }
    } else if windowed {
        match run_stdin_windowed(s, show_name) {
            StdinStart::Done(r) => return r,
            StdinStart::Whole(head) => buf = head,
        }
    }

    if let Err(e) = io::stdin().read_to_end(&mut buf) {
        if !s.o.no_messages {
            write_err(&err_stdin(&e));
        }
        return RunResult {
            selected: false,
            error: true,
        };
    }

    if let Some(enc) = match s.o.encoding {
        Encoding::Bytes => None,
        Encoding::Auto => bom_encoding(&buf),
        Encoding::Named(enc) => Some(enc),
    } {
        buf = enc
            .decode_with_bom_removal(&buf)
            .0
            .into_owned()
            .into_bytes();
    }
    let buf = strip_bom(&buf);
    let binary_at = if s.o.skip_binary {
        s.binary_at(buf)
    } else {
        None
    };
    let mut out = Vec::new();
    let oc = s.scan_with_flush(
        buf,
        stdin_name(),
        show_name,
        &mut out,
        0,
        &mut |_: &[u8]| {},
        binary_at,
    );
    if !out.is_empty() {
        let _ = write_out(&out);
    }
    RunResult {
        selected: oc.selected,
        error: false,
    }
}

fn read_window(r: &mut impl Read, buf: &mut Vec<u8>, limit: usize) -> io::Result<bool> {
    let start = buf.len();
    let mut stride: usize = STDIN_INIT_CAP;
    loop {
        let got = buf.len() - start;
        if got >= limit {
            return Ok(false);
        }
        let want = (limit - got).min(stride);
        buf.resize(start + got + want, 0);
        match r.read(&mut buf[start + got..]) {
            Ok(0) => {
                buf.truncate(start + got);
                return Ok(true);
            }
            Ok(n) => {
                buf.truncate(start + got + n);
                if n == want && stride < (1 << 20) {
                    stride = (stride * 4).min(1 << 20);
                }
            }
            Err(e) if e.kind() == io::ErrorKind::Interrupted => {
                buf.truncate(start + got);
                continue;
            }
            Err(e) => {
                buf.truncate(start + got);
                return Err(e);
            }
        }
    }
}

fn run_stdin_windowed(s: &Searcher, show_name: bool) -> StdinStart {
    let o = &s.o;
    let name = stdin_name();
    let mut buf: Vec<u8> = Vec::with_capacity(STDIN_INIT_CAP);
    let mut sink = WorkerSink::new(o.rec_sep);
    let mut base = 0u64;
    let mut selected = false;
    let mut total = 0u64;
    let mut first = true;
    let stdin = io::stdin();
    let mut stdin = stdin.lock();

    loop {
        let at_end = match read_window(&mut stdin, &mut buf, STDIN_WINDOW) {
            Ok(v) => v,
            Err(e) => {
                if !o.no_messages {
                    write_err(&err_stdin(&e));
                }
                return StdinStart::Done(RunResult {
                    selected: false,
                    error: true,
                });
            }
        };
        if first {
            if bom_encoding(&buf).is_some() || (o.skip_binary && s.is_binary(&buf)) {
                return StdinStart::Whole(buf);
            }
            first = false;
        }
        if buf.is_empty() {
            break;
        }
        let cut = if at_end {
            buf.len()
        } else {
            memrchr(b'\n', &buf).map_or(0, |i| i + 1)
        };
        if cut > 0 {
            let mut out = Vec::new();
            let oc = s.scan_from(
                &buf[..cut],
                name,
                show_name,
                &mut out,
                0,
                &mut |_: &[u8]| {},
                base,
                None,
            );
            selected |= oc.selected;
            total += oc.count;
            if !o.count && !out.is_empty() {
                sink.push(&out, None, false);
            }
            if o.line_number || o.json {
                base += count_newlines(&buf[..cut]);
            }
            buf.drain(..cut);
        }
        if sink.failed || at_end {
            break;
        }
    }
    if o.count {
        if total > 0 || !o.omit_zero_count {
            let mut line = Vec::new();
            format_count_line(&mut line, name, show_name, total, o);
            sink.push(&line, None, false);
        }
        if total > 0 {
            selected = true;
        }
    }
    sink.flush();
    StdinStart::Done(RunResult {
        selected,
        error: false,
    })
}

fn run_stdin_verdict(s: &Searcher) -> StdinStart {
    let o = &s.o;
    let name = stdin_name();
    let mut buf: Vec<u8> = Vec::with_capacity(STDIN_INIT_CAP);
    let stdin = io::stdin();
    let mut stdin = stdin.lock();
    let mut matched_any = false;
    let mut first = true;

    loop {
        let want = if first { 64 << 10 } else { STDIN_WINDOW };
        let at_end = match read_window(&mut stdin, &mut buf, want) {
            Ok(v) => v,
            Err(e) => {
                if !o.no_messages {
                    write_err(&err_stdin(&e));
                }
                return StdinStart::Done(RunResult {
                    selected: false,
                    error: true,
                });
            }
        };
        if first {
            if bom_encoding(&buf).is_some() || (o.skip_binary && s.is_binary(&buf)) {
                return StdinStart::Whole(buf);
            }
            first = false;
        }
        if buf.is_empty() {
            break;
        }
        let cut = if at_end {
            buf.len()
        } else {
            memrchr(b'\n', &buf).map_or(0, |i| i + 1)
        };
        if cut > 0 {
            let mut out = Vec::new();
            let oc = s.scan_from(
                &buf[..cut],
                name,
                false,
                &mut out,
                0,
                &mut |_: &[u8]| {},
                0,
                None,
            );
            matched_any |= oc.selected;
            if matched_any {
                return StdinStart::Done(finish_stdin_verdict(s, name, true));
            }
            buf.drain(..cut);
        }
        if at_end {
            break;
        }
    }
    StdinStart::Done(finish_stdin_verdict(s, name, false))
}

fn finish_stdin_verdict(s: &Searcher, name: &[u8], matched_any: bool) -> RunResult {
    let o = &s.o;
    if (o.files_with && matched_any) || (o.files_without && !matched_any) {
        let mut line = Vec::new();
        push_name(&mut line, name, o);
        let _ = write_out(&line);
    }
    RunResult {
        selected: matched_any,
        error: false,
    }
}
