//! Exact 7-step POSIX + Bash word expansion:
//! 1. Brace expansion (`{a,b,c}`, `{1..10..2}`, `{a..z}`)
//! 2. Tilde expansion (`~`, `~+`, `~-`)
//! 3. Parameter expansion (`$x`, `${x:-d}`, `${#x}`, `${x##p}`, `${x//p/r}`, `${x:off:len}`, arrays)
//! 4. Command substitution (`$(...)` and `` `...` ``) via forkless in-memory capture
//! 5. Arithmetic expansion (`$((...))`)
//! 6. `IFS` field splitting (preserving quoted emptiness & `"$@"`)
//! 7. Pathname glob expansion (`*`, `?`, `[...]`, `**`) + quote removal

use std::sync::Arc;

use maxcore_pipe::{CancelToken, IoReader, IoTable};

use crate::arith::eval_arith;
use crate::ast::RawWord;
use crate::eval::{CommandDispatcher, ShellEvaluator};
use crate::glob::{
    expand_pathname_glob, has_glob_meta, replace_glob, strip_prefix_glob, strip_suffix_glob,
};
use crate::state::{ShellState, VarVal};

#[inline]
fn is_plain_word(s: &str) -> bool {
    !s.bytes().any(|b| {
        matches!(
            b,
            b'$' | b'`' | b'\\' | b'\'' | b'"' | b'{' | b'~' | b'*' | b'?' | b'['
        )
    })
}

#[inline]
fn is_plain_single(s: &str) -> bool {
    !s.bytes()
        .any(|b| matches!(b, b'$' | b'`' | b'\\' | b'\'' | b'"' | b'~'))
}

#[inline]
fn is_simple_ident(b: &[u8]) -> bool {
    !b.is_empty()
        && (b[0].is_ascii_alphabetic() || b[0] == b'_')
        && b[1..]
            .iter()
            .all(|&c| c.is_ascii_alphanumeric() || c == b'_')
}

/// Expand a list of raw words into final argv strings (full 7-step pipeline).
pub fn expand_words(
    words: &[RawWord],
    state: &mut ShellState,
    disp: &dyn CommandDispatcher,
    cancel: &Arc<CancelToken>,
) -> Result<Vec<String>, String> {
    let mut out = Vec::with_capacity(words.len());
    for rw in words {
        let raw = rw.0.as_str();
        if is_plain_word(raw) {
            out.push(raw.to_string());
            continue;
        }
        if !state.opts.posix && raw.as_bytes().contains(&b'{') {
            let braced = expand_braces(raw);
            for w in braced {
                expand_one_to_fields(&w, state, disp, cancel, &mut out)?;
            }
        } else {
            expand_one_to_fields(raw, state, disp, cancel, &mut out)?;
        }
    }
    Ok(out)
}

/// Expand a single word without field splitting or globbing (for assignments,
/// redirection targets, `case` subject, `[[ ... ]]` operands).
pub fn expand_single(
    raw: &str,
    state: &mut ShellState,
    disp: &dyn CommandDispatcher,
    cancel: &Arc<CancelToken>,
) -> Result<String, String> {
    if is_plain_single(raw) {
        return Ok(raw.to_string());
    }
    let b = raw.as_bytes();
    if b.len() >= 2 && b[0] == b'$' {
        if b.len() == 2 && b[1].is_ascii_digit() {
            let d = (b[1] - b'0') as usize;
            return Ok(if d == 0 {
                state.arg0.clone()
            } else {
                state.positional.get(d - 1).cloned().unwrap_or_default()
            });
        }
        if is_simple_ident(&b[1..]) {
            return lookup_var_checked(&raw[1..], state);
        }
    }
    let tilde_done = expand_tilde(raw, state);
    let parts = expand_segments(&tilde_done, state, disp, cancel, false)?;
    if parts.len() == 1 {
        return Ok(parts.into_iter().next().unwrap().text);
    }
    let total: usize = parts.iter().map(|p| p.text.len()).sum();
    let mut out = String::with_capacity(total);
    for p in parts {
        out.push_str(&p.text);
    }
    Ok(out)
}

/// Expand an unquoted heredoc body (only `$var`, `${...}`, `$(...)`, `$((...))`, `` `...` ``, `\$`, `\\`).
pub fn expand_heredoc_body(
    body: &str,
    state: &mut ShellState,
    disp: &dyn CommandDispatcher,
    cancel: &Arc<CancelToken>,
) -> Result<String, String> {
    let parts = expand_segments(body, state, disp, cancel, true)?;
    let mut out = String::new();
    for p in parts {
        out.push_str(&p.text);
    }
    Ok(out)
}

#[derive(Clone, Debug)]
struct Segment {
    text: String,
    quoted: bool,
    /// Marks explicit multi-item array/positional expansion (`"$@"` / `"${arr[@]}"`).
    split_boundary: bool,
}

fn expand_one_to_fields(
    raw: &str,
    state: &mut ShellState,
    disp: &dyn CommandDispatcher,
    cancel: &Arc<CancelToken>,
    out: &mut Vec<String>,
) -> Result<(), String> {
    let tilde_cow = if raw.starts_with('~') {
        std::borrow::Cow::Owned(expand_tilde(raw, state))
    } else {
        std::borrow::Cow::Borrowed(raw)
    };
    let segs = expand_segments(&tilde_cow, state, disp, cancel, false)?;
    if segs.is_empty() {
        return Ok(());
    }

    // Fast Path A: All segments are quoted and no `"$@"` split boundary (e.g. `"line $i"`, `"%s %d\n"`)
    if segs.iter().all(|s| s.quoted && !s.split_boundary) {
        if segs.len() == 1 {
            out.push(segs.into_iter().next().unwrap().text);
        } else {
            let total: usize = segs.iter().map(|s| s.text.len()).sum();
            let mut combined = String::with_capacity(total);
            for s in segs {
                combined.push_str(&s.text);
            }
            out.push(combined);
        }
        return Ok(());
    }

    // Fast Path B: Single unquoted segment under default IFS `" \t\n"` (covers `$i`, `$(seq 1 20000)`, `d/*.txt`, etc.)
    if segs.len() == 1 && !segs[0].quoted && !segs[0].split_boundary {
        let ifs = state.ifs_cow();
        if ifs.as_ref() == " \t\n" {
            let text = segs.into_iter().next().unwrap().text;
            let bytes = text.as_bytes();
            let has_ws = bytes
                .iter()
                .any(|&b| b == b' ' || b == b'\t' || b == b'\n');
            if !has_ws {
                if text.is_empty() {
                    return Ok(());
                }
                if !state.opts.noglob && has_glob_meta(bytes) {
                    let matches = expand_pathname_glob(
                        &state.cwd,
                        &text,
                        state.opts.globstar,
                        state.opts.dotglob,
                        state.opts.nocaseglob,
                    );
                    if !matches.is_empty() {
                        out.extend(matches);
                        return Ok(());
                    }
                    if state.opts.nullglob {
                        return Ok(());
                    }
                }
                out.push(text);
                return Ok(());
            }
            // Fast whitespace-only IFS split (`$(seq 1 20000)` -> ~20x faster!)
            let mut i = 0usize;
            while i < bytes.len() {
                while i < bytes.len() && matches!(bytes[i], b' ' | b'\t' | b'\n') {
                    i += 1;
                }
                if i >= bytes.len() {
                    break;
                }
                let start = i;
                while i < bytes.len() && !matches!(bytes[i], b' ' | b'\t' | b'\n') {
                    i += 1;
                }
                let tok = &text[start..i];
                if !state.opts.noglob && has_glob_meta(tok.as_bytes()) {
                    let matches = expand_pathname_glob(
                        &state.cwd,
                        tok,
                        state.opts.globstar,
                        state.opts.dotglob,
                        state.opts.nocaseglob,
                    );
                    if !matches.is_empty() {
                        out.extend(matches);
                        continue;
                    }
                    if state.opts.nullglob {
                        continue;
                    }
                }
                out.push(tok.to_string());
            }
            return Ok(());
        }
    }

    let had_quotes = segs.iter().any(|s| s.quoted);

    // Step 6: General IFS field splitting (keeping quoted spans intact and tracking glob-escaped text)
    let ifs = state.ifs_cow().into_owned();
    let ifs_bytes = ifs.as_bytes();
    let ifs_ws: Vec<u8> = ifs_bytes
        .iter()
        .copied()
        .filter(|&b| b == b' ' || b == b'\t' || b == b'\n')
        .collect();

    // Build `(plain_text, glob_pattern_with_escapes)` fields
    let mut fields: Vec<(String, String, bool)> = Vec::new();
    let mut cur_plain = String::new();
    let mut cur_glob = String::new();
    let mut cur_has_content = false;
    let mut cur_has_unquoted_glob = false;

    for seg in segs {
        if seg.split_boundary {
            if cur_has_content {
                fields.push((
                    std::mem::take(&mut cur_plain),
                    std::mem::take(&mut cur_glob),
                    cur_has_unquoted_glob,
                ));
                cur_has_content = false;
                cur_has_unquoted_glob = false;
            }
            continue;
        }
        if seg.quoted {
            cur_has_content = true;
            cur_plain.push_str(&seg.text);
            push_glob_escaped(&mut cur_glob, &seg.text);
        } else if ifs.is_empty() {
            if !seg.text.is_empty() {
                cur_has_content = true;
                if has_glob_meta(seg.text.as_bytes()) {
                    cur_has_unquoted_glob = true;
                }
                cur_plain.push_str(&seg.text);
                cur_glob.push_str(&seg.text);
            }
        } else {
            // Split unquoted segment by IFS
            let bytes = seg.text.as_bytes();
            let mut i = 0usize;
            while i < bytes.len() {
                if ifs_bytes.contains(&bytes[i]) {
                    let is_ws = ifs_ws.contains(&bytes[i]);
                    if cur_has_content {
                        fields.push((
                            std::mem::take(&mut cur_plain),
                            std::mem::take(&mut cur_glob),
                            cur_has_unquoted_glob,
                        ));
                        cur_has_content = false;
                        cur_has_unquoted_glob = false;
                    } else if !is_ws {
                        // Non-whitespace IFS delimiter produces empty field
                        fields.push((String::new(), String::new(), false));
                    }
                    i += 1;
                    // Skip adjacent IFS whitespace
                    while i < bytes.len() && ifs_ws.contains(&bytes[i]) {
                        i += 1;
                    }
                } else {
                    let start = i;
                    while i < bytes.len() && !ifs_bytes.contains(&bytes[i]) {
                        i += 1;
                    }
                    let slice = &seg.text[start..i];
                    cur_has_content = true;
                    if has_glob_meta(slice.as_bytes()) {
                        cur_has_unquoted_glob = true;
                    }
                    cur_plain.push_str(slice);
                    cur_glob.push_str(slice);
                }
            }
        }
    }

    if cur_has_content {
        fields.push((cur_plain, cur_glob, cur_has_unquoted_glob));
    } else if fields.is_empty() && had_quotes {
        // Explicit `""` or `''` keeps one empty argument
        fields.push((String::new(), String::new(), false));
    }

    // Step 7: Pathname globbing
    for (plain, glob_pat, try_glob) in fields {
        if try_glob && !state.opts.noglob && has_glob_meta(glob_pat.as_bytes()) {
            let matches = expand_pathname_glob(
                &state.cwd,
                &glob_pat,
                state.opts.globstar,
                state.opts.dotglob,
                state.opts.nocaseglob,
            );
            if !matches.is_empty() {
                out.extend(matches);
                continue;
            }
            if state.opts.nullglob {
                continue;
            }
        }
        out.push(plain);
    }

    Ok(())
}

fn push_glob_escaped(out: &mut String, s: &str) {
    for ch in s.chars() {
        if matches!(ch, '*' | '?' | '[' | '\\') {
            out.push('\\');
        }
        out.push(ch);
    }
}

fn expand_tilde(raw: &str, state: &ShellState) -> String {
    if !raw.starts_with('~') {
        return raw.to_string();
    }
    let end = raw.find('/').unwrap_or(raw.len());
    let prefix = &raw[..end];
    let rest = &raw[end..];
    match prefix {
        "~" => {
            if let Some(home) = state.get_var("HOME") {
                return format!("{home}{rest}");
            }
        }
        "~+" => {
            return format!("{}{rest}", maxcore_os::to_posix_display(&state.cwd));
        }
        "~-" => {
            if let Some(old) = &state.oldpwd {
                return format!("{}{rest}", maxcore_os::to_posix_display(old));
            }
        }
        _ => {}
    }
    raw.to_string()
}

/// Bash brace expansion (`{a,b,c}`, `{1..5}`, `{a..e..2}`).
pub fn expand_braces(word: &str) -> Vec<String> {
    let bytes = word.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        match bytes[i] {
            b'\\' => i += 2,
            b'\'' => {
                i += 1;
                while i < bytes.len() && bytes[i] != b'\'' {
                    i += 1;
                }
                i += 1;
            }
            b'"' => {
                i += 1;
                while i < bytes.len() && bytes[i] != b'"' {
                    if bytes[i] == b'\\' {
                        i += 2;
                    } else {
                        i += 1;
                    }
                }
                i += 1;
            }
            b'$' if i + 1 < bytes.len() && bytes[i + 1] == b'{' => {
                // `${...}` is parameter expansion, skip matching `}`
                i += 2;
                let mut d = 1usize;
                while i < bytes.len() && d > 0 {
                    if bytes[i] == b'{' {
                        d += 1;
                    } else if bytes[i] == b'}' {
                        d -= 1;
                    }
                    i += 1;
                }
            }
            b'{' => {
                // Find matching `}`
                let start = i;
                let mut d = 1usize;
                let mut j = i + 1;
                let mut commas = Vec::new();
                while j < bytes.len() && d > 0 {
                    match bytes[j] {
                        b'\\' => j += 2,
                        b'{' => {
                            d += 1;
                            j += 1;
                        }
                        b'}' => {
                            d -= 1;
                            if d == 0 {
                                break;
                            }
                            j += 1;
                        }
                        b',' if d == 1 => {
                            commas.push(j);
                            j += 1;
                        }
                        _ => j += 1,
                    }
                }
                if d == 0 {
                    let prefix = &word[..start];
                    let inner = &word[start + 1..j];
                    let suffix = &word[j + 1..];

                    // Comma list `{a,b,c}`
                    if !commas.is_empty() {
                        let mut parts = Vec::new();
                        let mut prev = start + 1;
                        for c in commas {
                            parts.push(&word[prev..c]);
                            prev = c + 1;
                        }
                        parts.push(&word[prev..j]);
                        let mut out = Vec::new();
                        for p in parts {
                            let combined = format!("{prefix}{p}{suffix}");
                            out.extend(expand_braces(&combined));
                        }
                        return out;
                    }

                    // Sequence `{start..end[..step]}`
                    if let Some(seq) = try_brace_seq(inner) {
                        let mut out = Vec::new();
                        for item in seq {
                            let combined = format!("{prefix}{item}{suffix}");
                            out.extend(expand_braces(&combined));
                        }
                        return out;
                    }
                }
                i += 1;
            }
            _ => i += 1,
        }
    }
    vec![word.to_string()]
}

fn try_brace_seq(inner: &str) -> Option<Vec<String>> {
    let parts: Vec<&str> = inner.split("..").collect();
    if parts.len() != 2 && parts.len() != 3 {
        return None;
    }
    let step_arg: Option<i64> = if parts.len() == 3 {
        Some(parts[2].parse().ok()?)
    } else {
        None
    };

    // Numeric sequence `{1..10}` or `{01..10..2}`
    if let (Ok(a), Ok(b)) = (parts[0].parse::<i64>(), parts[1].parse::<i64>()) {
        let mut step = step_arg.unwrap_or(if a <= b { 1 } else { -1 });
        if step == 0 {
            return None;
        }
        if (a < b && step < 0) || (a > b && step > 0) {
            step = -step;
        }
        // Detect zero-padding width
        let pad_a = parts[0].starts_with('0') && parts[0].len() > 1;
        let pad_b = parts[1].starts_with('0') && parts[1].len() > 1;
        let width = if pad_a || pad_b {
            parts[0].len().max(parts[1].len())
        } else {
            0
        };
        let mut res = Vec::new();
        let mut cur = a;
        let mut guard = 0usize;
        while ((step > 0 && cur <= b) || (step < 0 && cur >= b)) && guard < 100_000 {
            if width > 0 {
                res.push(format!("{cur:0width$}"));
            } else {
                res.push(cur.to_string());
            }
            cur += step;
            guard += 1;
        }
        return Some(res);
    }

    // Single ASCII char sequence `{a..z}`
    if parts[0].len() == 1 && parts[1].len() == 1 {
        let a = parts[0].as_bytes()[0];
        let b = parts[1].as_bytes()[0];
        if a.is_ascii_alphabetic() && b.is_ascii_alphabetic() {
            let step = step_arg.unwrap_or(1).unsigned_abs().max(1) as u8;
            let mut res = Vec::new();
            let mut cur = a as i16;
            let end = b as i16;
            let dir = if a <= b { step as i16 } else { -(step as i16) };
            while (dir > 0 && cur <= end) || (dir < 0 && cur >= end) {
                res.push((cur as u8 as char).to_string());
                cur += dir;
            }
            return Some(res);
        }
    }
    None
}

/// Core segment expander honoring single quotes, double quotes, `$'...'`, `\`,
/// `$var`, `${...}`, `$(...)`, `$((...))`, and backticks.
fn expand_segments(
    input: &str,
    state: &mut ShellState,
    disp: &dyn CommandDispatcher,
    cancel: &Arc<CancelToken>,
    heredoc_mode: bool,
) -> Result<Vec<Segment>, String> {
    let bytes = input.as_bytes();
    let mut pos = 0usize;
    let mut out: Vec<Segment> = Vec::new();
    let mut cur = String::new();

    let flush = |cur: &mut String, quoted: bool, out: &mut Vec<Segment>| {
        if !cur.is_empty() {
            out.push(Segment {
                text: std::mem::take(cur),
                quoted,
                split_boundary: false,
            });
        }
    };

    while pos < bytes.len() {
        let b = bytes[pos];
        match b {
            b'\\' => {
                pos += 1;
                if pos < bytes.len() {
                    let ch = input[pos..].chars().next().unwrap();
                    if heredoc_mode {
                        if matches!(ch, '$' | '`' | '\\') {
                            cur.push(ch);
                        } else {
                            cur.push('\\');
                            cur.push(ch);
                        }
                        pos += ch.len_utf8();
                    } else {
                        flush(&mut cur, false, &mut out);
                        out.push(Segment {
                            text: ch.to_string(),
                            quoted: true,
                            split_boundary: false,
                        });
                        pos += ch.len_utf8();
                    }
                } else {
                    cur.push('\\');
                }
            }
            b'\'' if !heredoc_mode => {
                flush(&mut cur, false, &mut out);
                pos += 1;
                let s = pos;
                while pos < bytes.len() && bytes[pos] != b'\'' {
                    pos += 1;
                }
                out.push(Segment {
                    text: input[s..pos].to_string(),
                    quoted: true,
                    split_boundary: false,
                });
                if pos < bytes.len() {
                    pos += 1;
                }
            }
            b'"' if !heredoc_mode => {
                flush(&mut cur, false, &mut out);
                pos += 1;
                expand_double_quoted(input, &mut pos, state, disp, cancel, &mut out)?;
            }
            b'`' => {
                flush(&mut cur, false, &mut out);
                pos += 1;
                let mut cmd = String::new();
                while pos < bytes.len() {
                    if bytes[pos] == b'\\' && pos + 1 < bytes.len() {
                        let next = bytes[pos + 1];
                        if matches!(next, b'$' | b'`' | b'\\') {
                            cmd.push(next as char);
                            pos += 2;
                            continue;
                        }
                    }
                    if bytes[pos] == b'`' {
                        pos += 1;
                        break;
                    }
                    let ch = input[pos..].chars().next().unwrap();
                    cmd.push(ch);
                    pos += ch.len_utf8();
                }
                let res = eval_cmd_subst(&cmd, state, disp, cancel)?;
                out.push(Segment {
                    text: res,
                    quoted: false,
                    split_boundary: false,
                });
            }
            b'$' => {
                if !heredoc_mode && pos + 1 < bytes.len() && bytes[pos + 1] == b'\'' {
                    // ANSI-C `$'...'`
                    flush(&mut cur, false, &mut out);
                    pos += 2;
                    let decoded = decode_ansi_c_quote(input, &mut pos);
                    out.push(Segment {
                        text: decoded,
                        quoted: true,
                        split_boundary: false,
                    });
                } else {
                    flush(&mut cur, false, &mut out);
                    expand_dollar(input, &mut pos, state, disp, cancel, false, &mut out)?;
                }
            }
            _ => {
                let start = pos;
                pos += 1;
                while pos < bytes.len()
                    && !matches!(bytes[pos], b'\\' | b'\'' | b'"' | b'`' | b'$')
                {
                    pos += 1;
                }
                cur.push_str(&input[start..pos]);
            }
        }
    }
    flush(&mut cur, false, &mut out);
    Ok(out)
}

fn expand_double_quoted(
    input: &str,
    pos: &mut usize,
    state: &mut ShellState,
    disp: &dyn CommandDispatcher,
    cancel: &Arc<CancelToken>,
    out: &mut Vec<Segment>,
) -> Result<(), String> {
    let bytes = input.as_bytes();
    let mut cur = String::new();
    let mut emitted_any = false;

    while *pos < bytes.len() {
        let b = bytes[*pos];
        match b {
            b'"' => {
                *pos += 1;
                break;
            }
            b'\\' if *pos + 1 < bytes.len() => {
                let next = bytes[*pos + 1];
                if matches!(next, b'$' | b'`' | b'"' | b'\\' | b'\n') {
                    if next != b'\n' {
                        cur.push(next as char);
                    }
                    *pos += 2;
                } else {
                    cur.push('\\');
                    *pos += 1;
                }
            }
            b'`' => {
                if !cur.is_empty() {
                    out.push(Segment {
                        text: std::mem::take(&mut cur),
                        quoted: true,
                        split_boundary: false,
                    });
                }
                *pos += 1;
                let mut cmd = String::new();
                while *pos < bytes.len() {
                    if bytes[*pos] == b'\\' && *pos + 1 < bytes.len() {
                        let n = bytes[*pos + 1];
                        if matches!(n, b'$' | b'`' | b'\\' | b'"') {
                            cmd.push(n as char);
                            *pos += 2;
                            continue;
                        }
                    }
                    if bytes[*pos] == b'`' {
                        *pos += 1;
                        break;
                    }
                    let ch = input[*pos..].chars().next().unwrap();
                    cmd.push(ch);
                    *pos += ch.len_utf8();
                }
                let res = eval_cmd_subst(&cmd, state, disp, cancel)?;
                out.push(Segment {
                    text: res,
                    quoted: true,
                    split_boundary: false,
                });
                emitted_any = true;
            }
            b'$' => {
                if !cur.is_empty() {
                    out.push(Segment {
                        text: std::mem::take(&mut cur),
                        quoted: true,
                        split_boundary: false,
                    });
                }
                expand_dollar(input, pos, state, disp, cancel, true, out)?;
                emitted_any = true;
            }
            _ => {
                let start = *pos;
                *pos += 1;
                while *pos < bytes.len() && !matches!(bytes[*pos], b'"' | b'\\' | b'`' | b'$') {
                    *pos += 1;
                }
                cur.push_str(&input[start..*pos]);
            }
        }
    }

    if !cur.is_empty() || !emitted_any {
        out.push(Segment {
            text: cur,
            quoted: true,
            split_boundary: false,
        });
    }
    Ok(())
}

fn expand_dollar(
    input: &str,
    pos: &mut usize,
    state: &mut ShellState,
    disp: &dyn CommandDispatcher,
    cancel: &Arc<CancelToken>,
    in_dquote: bool,
    out: &mut Vec<Segment>,
) -> Result<(), String> {
    let bytes = input.as_bytes();
    *pos += 1; // skip `$`
    if *pos >= bytes.len() {
        out.push(Segment {
            text: "$".to_string(),
            quoted: in_dquote,
            split_boundary: false,
        });
        return Ok(());
    }

    match bytes[*pos] {
        b'(' => {
            *pos += 1;
            if *pos < bytes.len() && bytes[*pos] == b'(' {
                // Arithmetic expansion `$((...))`
                *pos += 1;
                let s = *pos;
                let mut inner = 0usize;
                while *pos < bytes.len() {
                    if bytes[*pos] == b'(' {
                        inner += 1;
                        *pos += 1;
                    } else if bytes[*pos] == b')' {
                        if inner == 0 && *pos + 1 < bytes.len() && bytes[*pos + 1] == b')' {
                            let raw_expr = &input[s..*pos];
                            *pos += 2;
                            let val = if is_plain_single(raw_expr) {
                                eval_arith(raw_expr, state)?
                            } else {
                                let expanded = expand_single(raw_expr, state, disp, cancel)?;
                                eval_arith(&expanded, state)?
                            };
                            out.push(Segment {
                                text: val.to_string(),
                                quoted: in_dquote,
                                split_boundary: false,
                            });
                            return Ok(());
                        }
                        inner = inner.saturating_sub(1);
                        *pos += 1;
                    } else {
                        *pos += 1;
                    }
                }
                return Err("unterminated $((...))".into());
            } else {
                // Command substitution `$(...)`
                let s = *pos;
                let mut depth = 1usize;
                while *pos < bytes.len() && depth > 0 {
                    match bytes[*pos] {
                        b'\\' if *pos + 1 < bytes.len() => *pos += 2,
                        b'\'' => {
                            *pos += 1;
                            while *pos < bytes.len() && bytes[*pos] != b'\'' {
                                *pos += 1;
                            }
                            if *pos < bytes.len() {
                                *pos += 1;
                            }
                        }
                        b'"' => {
                            *pos += 1;
                            while *pos < bytes.len() && bytes[*pos] != b'"' {
                                if bytes[*pos] == b'\\' {
                                    *pos += 2;
                                } else {
                                    *pos += 1;
                                }
                            }
                            if *pos < bytes.len() {
                                *pos += 1;
                            }
                        }
                        b'(' => {
                            depth += 1;
                            *pos += 1;
                        }
                        b')' => {
                            depth -= 1;
                            if depth == 0 {
                                break;
                            }
                            *pos += 1;
                        }
                        _ => *pos += 1,
                    }
                }
                let cmd = &input[s..*pos];
                if *pos < bytes.len() && bytes[*pos] == b')' {
                    *pos += 1;
                }
                let res = eval_cmd_subst(cmd, state, disp, cancel)?;
                out.push(Segment {
                    text: res,
                    quoted: in_dquote,
                    split_boundary: false,
                });
            }
        }
        b'{' => {
            *pos += 1;
            let s = *pos;
            let mut depth = 1usize;
            while *pos < bytes.len() && depth > 0 {
                match bytes[*pos] {
                    b'\\' if *pos + 1 < bytes.len() => *pos += 2,
                    b'\'' => {
                        *pos += 1;
                        while *pos < bytes.len() && bytes[*pos] != b'\'' {
                            *pos += 1;
                        }
                        if *pos < bytes.len() {
                            *pos += 1;
                        }
                    }
                    b'{' => {
                        depth += 1;
                        *pos += 1;
                    }
                    b'}' => {
                        depth -= 1;
                        if depth == 0 {
                            break;
                        }
                        *pos += 1;
                    }
                    _ => *pos += 1,
                }
            }
            let expr = &input[s..*pos];
            if *pos < bytes.len() && bytes[*pos] == b'}' {
                *pos += 1;
            }
            expand_braced_param(expr, state, disp, cancel, in_dquote, out)?;
        }
        b'?' => {
            *pos += 1;
            out.push(Segment {
                text: state.last_status.to_string(),
                quoted: in_dquote,
                split_boundary: false,
            });
        }
        b'#' => {
            *pos += 1;
            out.push(Segment {
                text: state.positional.len().to_string(),
                quoted: in_dquote,
                split_boundary: false,
            });
        }
        b'$' => {
            *pos += 1;
            out.push(Segment {
                text: state.virtual_pid.to_string(),
                quoted: in_dquote,
                split_boundary: false,
            });
        }
        b'!' => {
            *pos += 1;
            out.push(Segment {
                text: state.last_bg_pid.to_string(),
                quoted: in_dquote,
                split_boundary: false,
            });
        }
        b'-' => {
            *pos += 1;
            let mut flags = String::new();
            if state.opts.errexit {
                flags.push('e');
            }
            if state.opts.noglob {
                flags.push('f');
            }
            if state.opts.nounset {
                flags.push('u');
            }
            if state.opts.xtrace {
                flags.push('x');
            }
            out.push(Segment {
                text: flags,
                quoted: in_dquote,
                split_boundary: false,
            });
        }
        b'@' => {
            *pos += 1;
            if in_dquote {
                for (idx, p) in state.positional.iter().enumerate() {
                    if idx > 0 {
                        out.push(Segment {
                            text: String::new(),
                            quoted: true,
                            split_boundary: true,
                        });
                    }
                    out.push(Segment {
                        text: p.clone(),
                        quoted: true,
                        split_boundary: false,
                    });
                }
            } else {
                out.push(Segment {
                    text: state.positional.join(" "),
                    quoted: false,
                    split_boundary: false,
                });
            }
        }
        b'*' => {
            *pos += 1;
            let sep = state.ifs().chars().next().map(|c| c.to_string()).unwrap_or_default();
            out.push(Segment {
                text: state.positional.join(&sep),
                quoted: in_dquote,
                split_boundary: false,
            });
        }
        b'0'..=b'9' => {
            let d = (bytes[*pos] - b'0') as usize;
            *pos += 1;
            let val = if d == 0 {
                state.arg0.clone()
            } else {
                state.positional.get(d - 1).cloned().unwrap_or_default()
            };
            out.push(Segment {
                text: val,
                quoted: in_dquote,
                split_boundary: false,
            });
        }
        c if c.is_ascii_alphabetic() || c == b'_' => {
            let s = *pos;
            *pos += 1;
            while *pos < bytes.len()
                && (bytes[*pos].is_ascii_alphanumeric() || bytes[*pos] == b'_')
            {
                *pos += 1;
            }
            let name = &input[s..*pos];
            let val = lookup_var_checked(name, state)?;
            out.push(Segment {
                text: val,
                quoted: in_dquote,
                split_boundary: false,
            });
        }
        _ => {
            out.push(Segment {
                text: "$".to_string(),
                quoted: in_dquote,
                split_boundary: false,
            });
        }
    }
    Ok(())
}

fn lookup_var_checked(name: &str, state: &mut ShellState) -> Result<String, String> {
    if name == "RANDOM" {
        return Ok(state.next_random().to_string());
    }
    if let Some(v) = state.get_var(name) {
        return Ok(v.into_owned());
    }
    if state.opts.nounset {
        return Err(format!("{name}: unbound variable"));
    }
    Ok(String::new())
}

fn expand_braced_param(
    expr: &str,
    state: &mut ShellState,
    disp: &dyn CommandDispatcher,
    cancel: &Arc<CancelToken>,
    in_dquote: bool,
    out: &mut Vec<Segment>,
) -> Result<(), String> {
    // `${#var}` or `${#arr[@]}`
    if let Some(rest) = expr.strip_prefix('#') {
        if rest == "@" || rest == "*" {
            out.push(Segment {
                text: state.positional.len().to_string(),
                quoted: in_dquote,
                split_boundary: false,
            });
            return Ok(());
        }
        if let Some((aname, idx_part)) = split_array_ref(rest) {
            if idx_part == "@" || idx_part == "*" {
                let len = match state.get_entry(aname).map(|e| &e.val) {
                    Some(VarVal::Array(v)) => v.len(),
                    Some(VarVal::Assoc(m)) => m.len(),
                    Some(_) => 1,
                    None => 0,
                };
                out.push(Segment {
                    text: len.to_string(),
                    quoted: in_dquote,
                    split_boundary: false,
                });
                return Ok(());
            }
            let elem = get_array_elem(aname, idx_part, state);
            out.push(Segment {
                text: elem.chars().count().to_string(),
                quoted: in_dquote,
                split_boundary: false,
            });
            return Ok(());
        }
        let len = if let Some(v) = state.get_var(rest) {
            if v.is_ascii() {
                v.len()
            } else {
                v.chars().count()
            }
        } else {
            let val = get_special_or_var(rest, state).unwrap_or_default();
            if val.is_ascii() {
                val.len()
            } else {
                val.chars().count()
            }
        };
        out.push(Segment {
            text: len.to_string(),
            quoted: in_dquote,
            split_boundary: false,
        });
        return Ok(());
    }

    // Indirect `${!var}`
    if let Some(rest) = expr.strip_prefix('!') {
        let target = state.get_var(rest).map(|c| c.into_owned()).unwrap_or_default();
        let val = if target.is_empty() {
            String::new()
        } else {
            state.get_var(&target).map(|c| c.into_owned()).unwrap_or_default()
        };
        out.push(Segment {
            text: val,
            quoted: in_dquote,
            split_boundary: false,
        });
        return Ok(());
    }

    // Array reference `${arr[@]}` / `${arr[*]}` / `${arr[i]}` (when no trailing operator)
    if let Some((aname, idx_part)) = split_array_ref(expr) {
        if idx_part == "@" || idx_part == "*" {
            let elems: Vec<String> = if aname == "PIPESTATUS" {
                state.pipestatus.iter().map(|c| c.to_string()).collect()
            } else if aname == "BASH_REMATCH" {
                state.bash_rematch.clone()
            } else {
                match state.get_entry(aname).map(|e| &e.val) {
                    Some(VarVal::Array(v)) => v.clone(),
                    Some(VarVal::Assoc(m)) => m.values().cloned().collect(),
                    Some(other) => vec![other.as_str_cow().into_owned()],
                    None => Vec::new(),
                }
            };
            if idx_part == "@" && in_dquote {
                for (i, e) in elems.into_iter().enumerate() {
                    if i > 0 {
                        out.push(Segment {
                            text: String::new(),
                            quoted: true,
                            split_boundary: true,
                        });
                    }
                    out.push(Segment {
                        text: e,
                        quoted: true,
                        split_boundary: false,
                    });
                }
            } else {
                out.push(Segment {
                    text: elems.join(" "),
                    quoted: in_dquote,
                    split_boundary: false,
                });
            }
            return Ok(());
        }
        let val = get_array_elem(aname, idx_part, state);
        out.push(Segment {
            text: val,
            quoted: in_dquote,
            split_boundary: false,
        });
        return Ok(());
    }

    // Find name end before operator
    let bytes = expr.as_bytes();
    let mut name_end = 0usize;
    if !bytes.is_empty() && bytes[0].is_ascii_digit() {
        while name_end < bytes.len() && bytes[name_end].is_ascii_digit() {
            name_end += 1;
        }
    } else if !bytes.is_empty() && matches!(bytes[0], b'?' | b'$' | b'!' | b'@' | b'*' | b'-') {
        name_end = 1;
    } else {
        while name_end < bytes.len()
            && (bytes[name_end].is_ascii_alphanumeric() || bytes[name_end] == b'_')
        {
            name_end += 1;
        }
    }

    let name = &expr[..name_end];
    let op_rest = &expr[name_end..];

    if op_rest.is_empty() {
        let val = match get_special_or_var(name, state) {
            Some(v) => v,
            None if state.opts.nounset => return Err(format!("{name}: unbound variable")),
            None => String::new(),
        };
        out.push(Segment {
            text: val,
            quoted: in_dquote,
            split_boundary: false,
        });
        return Ok(());
    }

    // Zero-clone fast path for `${var:offset[:length]}` (avoids cloning huge strings just to slice 3 bytes!)
    if let Some(slice_expr) = op_rest.strip_prefix(':') {
        if !matches!(
            slice_expr.as_bytes().first(),
            Some(b'-' | b'=' | b'+' | b'?')
        ) {
            let (off_s, len_s) = slice_expr
                .split_once(':')
                .map(|(a, b)| (a, Some(b)))
                .unwrap_or((slice_expr, None));
            let mut off = if is_plain_single(off_s) {
                eval_arith(off_s, state)?
            } else {
                eval_arith(&expand_single(off_s, state, disp, cancel)?, state)?
            };
            let len_val_opt = match len_s {
                Some(ls) => Some(if is_plain_single(ls) {
                    eval_arith(ls, state)?
                } else {
                    eval_arith(&expand_single(ls, state, disp, cancel)?, state)?
                }),
                None => None,
            };
            let cow = state
                .get_var(name)
                .unwrap_or(std::borrow::Cow::Borrowed(""));
            let val: &str = cow.as_ref();
            let result = if val.is_ascii() {
                let vlen = val.len() as i64;
                if off < 0 {
                    off = (vlen + off).max(0);
                }
                let start = (off as usize).min(val.len());
                let end = match len_val_opt {
                    Some(l) if l < 0 => (vlen + l).max(off) as usize,
                    Some(l) => (start + l as usize).min(val.len()),
                    None => val.len(),
                };
                val[start..end.min(val.len())].to_string()
            } else {
                let chars: Vec<char> = val.chars().collect();
                let len = chars.len() as i64;
                if off < 0 {
                    off = (len + off).max(0);
                }
                let start = (off as usize).min(chars.len());
                let end = match len_val_opt {
                    Some(l) if l < 0 => (len + l).max(off) as usize,
                    Some(l) => (start + l as usize).min(chars.len()),
                    None => chars.len(),
                };
                chars[start..end.min(chars.len())].iter().collect()
            };
            out.push(Segment {
                text: result,
                quoted: in_dquote,
                split_boundary: false,
            });
            return Ok(());
        }
    }

    let cur_opt = get_special_or_var(name, state);
    let result = if let Some(word) = op_rest.strip_prefix(":-") {
        match cur_opt {
            Some(v) if !v.is_empty() => v,
            _ => expand_single(word, state, disp, cancel)?,
        }
    } else if let Some(word) = op_rest.strip_prefix('-') {
        match cur_opt {
            Some(v) => v,
            None => expand_single(word, state, disp, cancel)?,
        }
    } else if let Some(word) = op_rest.strip_prefix(":=") {
        match cur_opt {
            Some(v) if !v.is_empty() => v,
            _ => {
                let v = expand_single(word, state, disp, cancel)?;
                state.set_var(name, VarVal::Str(v.clone()))?;
                v
            }
        }
    } else if let Some(word) = op_rest.strip_prefix('=') {
        match cur_opt {
            Some(v) => v,
            None => {
                let v = expand_single(word, state, disp, cancel)?;
                state.set_var(name, VarVal::Str(v.clone()))?;
                v
            }
        }
    } else if let Some(word) = op_rest.strip_prefix(":+") {
        match cur_opt {
            Some(v) if !v.is_empty() => expand_single(word, state, disp, cancel)?,
            _ => String::new(),
        }
    } else if let Some(word) = op_rest.strip_prefix('+') {
        match cur_opt {
            Some(_) => expand_single(word, state, disp, cancel)?,
            None => String::new(),
        }
    } else if let Some(word) = op_rest.strip_prefix(":?") {
        match cur_opt {
            Some(v) if !v.is_empty() => v,
            _ => {
                let msg = if word.is_empty() {
                    "parameter null or not set".to_string()
                } else {
                    expand_single(word, state, disp, cancel)?
                };
                return Err(format!("{name}: {msg}"));
            }
        }
    } else if let Some(word) = op_rest.strip_prefix('?') {
        match cur_opt {
            Some(v) => v,
            None => {
                let msg = if word.is_empty() {
                    "parameter not set".to_string()
                } else {
                    expand_single(word, state, disp, cancel)?
                };
                return Err(format!("{name}: {msg}"));
            }
        }
    } else if let Some(pat) = op_rest.strip_prefix("##") {
        let p = expand_single(pat, state, disp, cancel)?;
        strip_prefix_glob(&cur_opt.unwrap_or_default(), &p, true)
    } else if let Some(pat) = op_rest.strip_prefix('#') {
        let p = expand_single(pat, state, disp, cancel)?;
        strip_prefix_glob(&cur_opt.unwrap_or_default(), &p, false)
    } else if let Some(pat) = op_rest.strip_prefix("%%") {
        let p = expand_single(pat, state, disp, cancel)?;
        strip_suffix_glob(&cur_opt.unwrap_or_default(), &p, true)
    } else if let Some(pat) = op_rest.strip_prefix('%') {
        let p = expand_single(pat, state, disp, cancel)?;
        strip_suffix_glob(&cur_opt.unwrap_or_default(), &p, false)
    } else if let Some(rest) = op_rest.strip_prefix("//") {
        let (p_raw, r_raw) = rest.split_once('/').unwrap_or((rest, ""));
        let p = expand_single(p_raw, state, disp, cancel)?;
        let r = expand_single(r_raw, state, disp, cancel)?;
        replace_glob(&cur_opt.unwrap_or_default(), &p, &r, true)
    } else if let Some(rest) = op_rest.strip_prefix('/') {
        let (p_raw, r_raw) = rest.split_once('/').unwrap_or((rest, ""));
        let p = expand_single(p_raw, state, disp, cancel)?;
        let r = expand_single(r_raw, state, disp, cancel)?;
        replace_glob(&cur_opt.unwrap_or_default(), &p, &r, false)
    } else if let Some(slice_expr) = op_rest.strip_prefix(':') {
        // Substring `${var:offset[:length]}` — O(1) ASCII fast path!
        let val = cur_opt.unwrap_or_default();
        let (off_s, len_s) = slice_expr
            .split_once(':')
            .map(|(a, b)| (a, Some(b)))
            .unwrap_or((slice_expr, None));
        let mut off = if is_plain_single(off_s) {
            eval_arith(off_s, state)?
        } else {
            eval_arith(&expand_single(off_s, state, disp, cancel)?, state)?
        };
        let len_val_opt = match len_s {
            Some(ls) => Some(if is_plain_single(ls) {
                eval_arith(ls, state)?
            } else {
                eval_arith(&expand_single(ls, state, disp, cancel)?, state)?
            }),
            None => None,
        };
        if val.is_ascii() {
            let vlen = val.len() as i64;
            if off < 0 {
                off = (vlen + off).max(0);
            }
            let start = (off as usize).min(val.len());
            let end = match len_val_opt {
                Some(l) if l < 0 => (vlen + l).max(off) as usize,
                Some(l) => (start + l as usize).min(val.len()),
                None => val.len(),
            };
            val[start..end.min(val.len())].to_string()
        } else {
            let chars: Vec<char> = val.chars().collect();
            let len = chars.len() as i64;
            if off < 0 {
                off = (len + off).max(0);
            }
            let start = (off as usize).min(chars.len());
            let end = match len_val_opt {
                Some(l) if l < 0 => (len + l).max(off) as usize,
                Some(l) => (start + l as usize).min(chars.len()),
                None => chars.len(),
            };
            chars[start..end.min(chars.len())].iter().collect()
        }
    } else if op_rest == "^^" {
        cur_opt.unwrap_or_default().to_uppercase()
    } else if op_rest == ",," {
        cur_opt.unwrap_or_default().to_lowercase()
    } else if op_rest == "^" {
        let s = cur_opt.unwrap_or_default();
        let mut c = s.chars();
        match c.next() {
            Some(first) => format!("{}{}", first.to_uppercase(), c.as_str()),
            None => String::new(),
        }
    } else if op_rest == "," {
        let s = cur_opt.unwrap_or_default();
        let mut c = s.chars();
        match c.next() {
            Some(first) => format!("{}{}", first.to_lowercase(), c.as_str()),
            None => String::new(),
        }
    } else {
        return Err(format!("bad substitution: ${{{expr}}}"));
    };

    out.push(Segment {
        text: result,
        quoted: in_dquote,
        split_boundary: false,
    });
    Ok(())
}

fn split_array_ref(s: &str) -> Option<(&str, &str)> {
    let lb = s.find('[')?;
    if !s.ends_with(']') {
        return None;
    }
    Some((&s[..lb], &s[lb + 1..s.len() - 1]))
}

fn get_array_elem(aname: &str, idx_part: &str, state: &mut ShellState) -> String {
    if aname == "PIPESTATUS" {
        let i = eval_arith(idx_part, state).unwrap_or(0) as usize;
        return state
            .pipestatus
            .get(i)
            .map(|c| c.to_string())
            .unwrap_or_default();
    }
    if aname == "BASH_REMATCH" {
        let i = eval_arith(idx_part, state).unwrap_or(0) as usize;
        return state.bash_rematch.get(i).cloned().unwrap_or_default();
    }
    match state.get_entry(aname).map(|e| e.val.clone()) {
        Some(VarVal::Array(v)) => {
            let mut idx = eval_arith(idx_part, state).unwrap_or(0);
            if idx < 0 {
                idx += v.len() as i64;
            }
            if idx >= 0 {
                v.get(idx as usize).cloned().unwrap_or_default()
            } else {
                String::new()
            }
        }
        Some(VarVal::Assoc(m)) => m.get(idx_part).cloned().unwrap_or_default(),
        Some(other) => {
            if idx_part == "0" {
                other.as_str_cow().into_owned()
            } else {
                String::new()
            }
        }
        None => String::new(),
    }
}

fn get_special_or_var(name: &str, state: &mut ShellState) -> Option<String> {
    match name {
        "?" => Some(state.last_status.to_string()),
        "$" => Some(state.virtual_pid.to_string()),
        "!" => Some(state.last_bg_pid.to_string()),
        "#" => Some(state.positional.len().to_string()),
        "0" => Some(state.arg0.clone()),
        "RANDOM" => Some(state.next_random().to_string()),
        _ if !name.is_empty() && name.bytes().all(|b| b.is_ascii_digit()) => {
            let n = name.parse::<usize>().ok()?;
            if n == 0 {
                Some(state.arg0.clone())
            } else {
                state.positional.get(n - 1).cloned()
            }
        }
        _ => state.get_var(name).map(|c| c.into_owned()),
    }
}

thread_local! {
    static CMD_SUB_STDIN: std::cell::RefCell<Vec<IoReader>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Scoped guard that exposes the current command's shared `stdin` to any nested
/// `$(...)` / backtick command substitutions evaluated while expanding words or assignments.
pub struct CmdSubStdinGuard {
    pushed: bool,
}

impl CmdSubStdinGuard {
    pub fn push(reader: &mut IoReader) -> Self {
        if matches!(reader, IoReader::Empty) {
            return Self { pushed: false };
        }
        let shared = reader.share();
        CMD_SUB_STDIN.with(|s| s.borrow_mut().push(shared));
        Self { pushed: true }
    }
}

impl Drop for CmdSubStdinGuard {
    fn drop(&mut self) {
        if self.pushed {
            CMD_SUB_STDIN.with(|s| {
                let _ = s.borrow_mut().pop();
            });
        }
    }
}

fn eval_cmd_subst(
    cmd: &str,
    state: &mut ShellState,
    disp: &dyn CommandDispatcher,
    cancel: &Arc<CancelToken>,
) -> Result<String, String> {
    let mut sub = state.fork_subshell();
    let sub_stdin = CMD_SUB_STDIN.with(|s| {
        s.borrow_mut()
            .last_mut()
            .map(|r| r.share())
            .unwrap_or(IoReader::Empty)
    });
    let (mut io, out_buf, _err_buf) = IoTable::captured(sub_stdin);
    let mut ev = ShellEvaluator::new(disp);
    let outcome = ev.eval_str(cmd, &mut sub, &mut io, cancel);
    state.last_status = outcome.status;
    let bytes = out_buf.lock().unwrap_or_else(|e| e.into_inner()).clone();
    // POSIX: strip ALL trailing newlines from command substitution output
    let mut end = bytes.len();
    while end > 0 && (bytes[end - 1] == b'\n' || bytes[end - 1] == b'\r') {
        end -= 1;
    }
    Ok(String::from_utf8_lossy(&bytes[..end]).into_owned())
}

fn decode_ansi_c_quote(input: &str, pos: &mut usize) -> String {
    let bytes = input.as_bytes();
    let mut out = String::new();
    while *pos < bytes.len() {
        if bytes[*pos] == b'\'' {
            *pos += 1;
            break;
        }
        if bytes[*pos] == b'\\' && *pos + 1 < bytes.len() {
            *pos += 1;
            match bytes[*pos] {
                b'a' => out.push('\x07'),
                b'b' => out.push('\x08'),
                b'e' | b'E' => out.push('\x1b'),
                b'f' => out.push('\x0c'),
                b'n' => out.push('\n'),
                b'r' => out.push('\r'),
                b't' => out.push('\t'),
                b'v' => out.push('\x0b'),
                b'\\' => out.push('\\'),
                b'\'' => out.push('\''),
                b'"' => out.push('"'),
                b'x' => {
                    let s = *pos + 1;
                    let e = (s + 2).min(bytes.len());
                    if let Ok(v) = u8::from_str_radix(&input[s..e], 16) {
                        out.push(v as char);
                        *pos = e;
                        continue;
                    }
                }
                c => out.push(c as char),
            }
            *pos += 1;
        } else {
            let ch = input[*pos..].chars().next().unwrap();
            out.push(ch);
            *pos += ch.len_utf8();
        }
    }
    out
}
