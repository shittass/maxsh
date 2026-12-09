//! Fast POSIX/Bash glob pattern matcher & `NtQueryDirectoryFileEx`-backed pathname expander.
//! Also implements parameter-expansion pattern stripping (`#`, `##`, `%`, `%%`) and
//! replacement (`/`, `//`) with zero regex overhead.

use std::path::Path;

use maxcore_os::{read_dir_fast, FastDirEntry};

/// Returns true if `s` contains unescaped glob metacharacters (`*`, `?`, or `[...]`).
/// A bare `[` with no matching `]` (such as the POSIX `[` command!) is NOT a glob pattern.
#[inline]
pub fn has_glob_meta(s: &[u8]) -> bool {
    let mut i = 0;
    while i < s.len() {
        match s[i] {
            b'\\' => i += 2,
            b'*' | b'?' => return true,
            b'[' => {
                // Only a bracket glob if there is a closing `]` with at least 1 char inside
                let mut j = i + 1;
                if j < s.len() && (s[j] == b'!' || s[j] == b'^') {
                    j += 1;
                }
                if j < s.len() && s[j] == b']' {
                    j += 1;
                }
                if j < s.len() && s[j..].contains(&b']') {
                    return true;
                }
                i += 1;
            }
            _ => i += 1,
        }
    }
    false
}

/// Linear-time backtracking-free glob match (`*`, `?`, `[...]`, `[!...]`, `\x`).
pub fn glob_match(pat: &[u8], text: &[u8], case_insensitive: bool) -> bool {
    let (mut pi, mut ti) = (0usize, 0usize);
    let mut star_pi: Option<usize> = None;
    let mut star_ti = 0usize;

    while ti < text.len() {
        if pi < pat.len() {
            match pat[pi] {
                b'*' => {
                    star_pi = Some(pi);
                    star_ti = ti;
                    pi += 1;
                    continue;
                }
                b'?' => {
                    pi += 1;
                    ti += 1;
                    continue;
                }
                b'[' => {
                    if let Some((matched, next_pi)) = match_bracket(pat, pi, text[ti], case_insensitive)
                    {
                        if matched {
                            pi = next_pi;
                            ti += 1;
                            continue;
                        }
                    } else if byte_eq(b'[', text[ti], case_insensitive) {
                        pi += 1;
                        ti += 1;
                        continue;
                    }
                }
                b'\\' if pi + 1 < pat.len() => {
                    if byte_eq(pat[pi + 1], text[ti], case_insensitive) {
                        pi += 2;
                        ti += 1;
                        continue;
                    }
                }
                c => {
                    if byte_eq(c, text[ti], case_insensitive) {
                        pi += 1;
                        ti += 1;
                        continue;
                    }
                }
            }
        }
        if let Some(sp) = star_pi {
            star_ti += 1;
            ti = star_ti;
            pi = sp + 1;
        } else {
            return false;
        }
    }

    while pi < pat.len() && pat[pi] == b'*' {
        pi += 1;
    }
    pi == pat.len()
}

#[inline(always)]
fn byte_eq(a: u8, b: u8, ci: bool) -> bool {
    if ci {
        a.eq_ignore_ascii_case(&b)
    } else {
        a == b
    }
}

fn match_bracket(pat: &[u8], start: usize, ch: u8, ci: bool) -> Option<(bool, usize)> {
    let mut i = start + 1;
    if i >= pat.len() {
        return None;
    }
    let negate = pat[i] == b'!' || pat[i] == b'^';
    if negate {
        i += 1;
    }
    let mut matched = false;
    let first_idx = i;
    while i < pat.len() {
        if pat[i] == b']' && i > first_idx {
            return Some((if negate { !matched } else { matched }, i + 1));
        }
        // POSIX character class `[:alpha:]` etc.
        if pat[i..].starts_with(b"[:") {
            if let Some(end_rel) = pat[i + 2..].windows(2).position(|w| w == b":]") {
                let class = &pat[i + 2..i + 2 + end_rel];
                if match_posix_class(class, ch) {
                    matched = true;
                }
                i += 2 + end_rel + 2;
                continue;
            }
        }
        let lo = if pat[i] == b'\\' && i + 1 < pat.len() {
            i += 1;
            pat[i]
        } else {
            pat[i]
        };
        if i + 2 < pat.len() && pat[i + 1] == b'-' && pat[i + 2] != b']' {
            let hi = pat[i + 2];
            let c = if ci { ch.to_ascii_lowercase() } else { ch };
            let l = if ci { lo.to_ascii_lowercase() } else { lo };
            let h = if ci { hi.to_ascii_lowercase() } else { hi };
            if c >= l && c <= h {
                matched = true;
            }
            i += 3;
        } else {
            if byte_eq(lo, ch, ci) {
                matched = true;
            }
            i += 1;
        }
    }
    None
}

fn match_posix_class(class: &[u8], ch: u8) -> bool {
    match class {
        b"alnum" => ch.is_ascii_alphanumeric(),
        b"alpha" => ch.is_ascii_alphabetic(),
        b"blank" => ch == b' ' || ch == b'\t',
        b"cntrl" => ch.is_ascii_control(),
        b"digit" => ch.is_ascii_digit(),
        b"graph" => ch.is_ascii_graphic(),
        b"lower" => ch.is_ascii_lowercase(),
        b"print" => ch.is_ascii_graphic() || ch == b' ',
        b"punct" => ch.is_ascii_punctuation(),
        b"space" => ch.is_ascii_whitespace(),
        b"upper" => ch.is_ascii_uppercase(),
        b"xdigit" => ch.is_ascii_hexdigit(),
        _ => false,
    }
}

/// Strip shortest (`longest == false`, `#`) or longest (`longest == true`, `##`) matching prefix.
pub fn strip_prefix_glob(text: &str, pat: &str, longest: bool) -> String {
    let tb = text.as_bytes();
    let pb = pat.as_bytes();
    if longest {
        for i in (0..=tb.len()).rev() {
            if text.is_char_boundary(i) && glob_match(pb, &tb[..i], false) {
                return text[i..].to_string();
            }
        }
    } else {
        for i in 0..=tb.len() {
            if text.is_char_boundary(i) && glob_match(pb, &tb[..i], false) {
                return text[i..].to_string();
            }
        }
    }
    text.to_string()
}

/// Strip shortest (`longest == false`, `%`) or longest (`longest == true`, `%%`) matching suffix.
pub fn strip_suffix_glob(text: &str, pat: &str, longest: bool) -> String {
    let tb = text.as_bytes();
    let pb = pat.as_bytes();
    if longest {
        for i in 0..=tb.len() {
            if text.is_char_boundary(i) && glob_match(pb, &tb[i..], false) {
                return text[..i].to_string();
            }
        }
    } else {
        for i in (0..=tb.len()).rev() {
            if text.is_char_boundary(i) && glob_match(pb, &tb[i..], false) {
                return text[..i].to_string();
            }
        }
    }
    text.to_string()
}

/// Bash `${var/pat/rep}` (`all == false`) and `${var//pat/rep}` (`all == true`).
pub fn replace_glob(text: &str, pat: &str, rep: &str, all: bool) -> String {
    if pat.is_empty() {
        return text.to_string();
    }
    // Anchored prefix (`/#pat`) or suffix (`/%pat`)
    if let Some(p) = pat.strip_prefix('#') {
        let tb = text.as_bytes();
        for i in (0..=tb.len()).rev() {
            if text.is_char_boundary(i) && glob_match(p.as_bytes(), &tb[..i], false) {
                return format!("{rep}{}", &text[i..]);
            }
        }
        return text.to_string();
    }
    if let Some(p) = pat.strip_prefix('%') {
        let tb = text.as_bytes();
        for i in 0..=tb.len() {
            if text.is_char_boundary(i) && glob_match(p.as_bytes(), &tb[i..], false) {
                return format!("{}{rep}", &text[..i]);
            }
        }
        return text.to_string();
    }
    // Literal fast path (no glob metacharacters)
    if !has_glob_meta(pat.as_bytes()) {
        return if all {
            text.replace(pat, rep)
        } else {
            text.replacen(pat, rep, 1)
        };
    }

    let tb = text.as_bytes();
    let pb = pat.as_bytes();
    let mut out = String::with_capacity(text.len());
    let mut i = 0;
    while i < tb.len() {
        let mut found_end = None;
        for end in (i + 1..=tb.len()).rev() {
            if text.is_char_boundary(end) && glob_match(pb, &tb[i..end], false) {
                found_end = Some(end);
                break;
            }
        }
        if let Some(end) = found_end {
            out.push_str(rep);
            i = end;
            if !all {
                out.push_str(&text[i..]);
                return out;
            }
        } else {
            let ch = text[i..].chars().next().unwrap();
            out.push(ch);
            i += ch.len_utf8();
        }
    }
    out
}

/// Expand a pathname glob pattern relative to `cwd` using batch `read_dir_fast`.
pub fn expand_pathname_glob(
    cwd: &Path,
    pattern: &str,
    globstar: bool,
    dotglob: bool,
    nocaseglob: bool,
) -> Vec<String> {
    let norm = pattern.replace('\\', "/");
    let trailing_slash = norm.ends_with('/');
    let trimmed = norm.trim_end_matches('/');
    if trimmed.is_empty() {
        return Vec::new();
    }

    let (base_dir, display_prefix, segs): (std::path::PathBuf, String, Vec<String>) =
        if let Some(rest) = trimmed.strip_prefix('/') {
            #[cfg(windows)]
            {
                if let Some(win_abs) = maxcore_os::path::translate_posix_drive(trimmed) {
                    let p = win_abs.replace('\\', "/");
                    let (drv, r) = p.split_at(3); // "C:/"
                    (
                        std::path::PathBuf::from(drv),
                        drv.to_string(),
                        r.split('/')
                            .filter(|s| !s.is_empty())
                            .map(|s| s.to_string())
                            .collect(),
                    )
                } else {
                    (
                        cwd.to_path_buf(),
                        String::new(),
                        rest.split('/')
                            .filter(|s| !s.is_empty())
                            .map(|s| s.to_string())
                            .collect(),
                    )
                }
            }
            #[cfg(not(windows))]
            {
                (
                    std::path::PathBuf::from("/"),
                    "/".to_string(),
                    rest.split('/')
                        .filter(|s| !s.is_empty())
                        .map(|s| s.to_string())
                        .collect(),
                )
            }
        } else if trimmed.len() >= 3 && trimmed.as_bytes()[1] == b':' && trimmed.as_bytes()[2] == b'/' {
            let (drv, r) = trimmed.split_at(3);
            (
                std::path::PathBuf::from(drv),
                drv.to_string(),
                r.split('/')
                    .filter(|s| !s.is_empty())
                    .map(|s| s.to_string())
                    .collect(),
            )
        } else {
            (
                cwd.to_path_buf(),
                String::new(),
                trimmed
                    .split('/')
                    .filter(|s| !s.is_empty())
                    .map(|s| s.to_string())
                    .collect(),
            )
        };

    let seg_refs: Vec<&str> = segs.iter().map(|s| s.as_str()).collect();
    let mut results = Vec::new();
    walk_glob_segs(
        &base_dir,
        &display_prefix,
        &seg_refs,
        0,
        trailing_slash,
        globstar,
        dotglob,
        nocaseglob,
        &mut results,
    );
    results.sort();
    results.dedup();
    results
}

#[allow(clippy::too_many_arguments)]
fn walk_glob_segs(
    dir: &Path,
    prefix: &str,
    segs: &[&str],
    idx: usize,
    trailing_slash: bool,
    globstar: bool,
    dotglob: bool,
    nocaseglob: bool,
    out: &mut Vec<String>,
) {
    if idx >= segs.len() {
        let mut s = prefix.to_string();
        if trailing_slash && !s.ends_with('/') {
            s.push('/');
        }
        if !s.is_empty() {
            out.push(s);
        }
        return;
    }

    let seg = segs[idx];
    let is_last = idx + 1 == segs.len();

    // `**` recursive globstar
    if globstar && seg == "**" {
        // Match 0 levels
        walk_glob_segs(
            dir,
            prefix,
            segs,
            idx + 1,
            trailing_slash,
            globstar,
            dotglob,
            nocaseglob,
            out,
        );
        // Recurse into child directories
        let mut entries: Vec<FastDirEntry> = Vec::new();
        if read_dir_fast(dir, &mut entries).is_ok() {
            for ent in entries {
                if !ent.is_dir {
                    continue;
                }
                if ent.name.starts_with(b".") && !dotglob {
                    continue;
                }
                let name = String::from_utf8_lossy(&ent.name);
                let next_dir = dir.join(name.as_ref());
                let next_pref = join_display(prefix, &name);
                walk_glob_segs(
                    &next_dir,
                    &next_pref,
                    segs,
                    idx,
                    trailing_slash,
                    globstar,
                    dotglob,
                    nocaseglob,
                    out,
                );
            }
        }
        return;
    }

    // Literal segment (no glob metacharacters) -> direct lookup without reading dir!
    if !has_glob_meta(seg.as_bytes()) {
        let next_dir = dir.join(seg);
        if seg == "." || seg == ".." || next_dir.exists() {
            if is_last && trailing_slash && !next_dir.is_dir() {
                return;
            }
            let next_pref = join_display(prefix, seg);
            walk_glob_segs(
                &next_dir,
                &next_pref,
                segs,
                idx + 1,
                trailing_slash,
                globstar,
                dotglob,
                nocaseglob,
                out,
            );
        }
        return;
    }

    let mut entries: Vec<FastDirEntry> = Vec::new();
    if read_dir_fast(dir, &mut entries).is_err() {
        return;
    }
    let pat_starts_dot = seg.starts_with('.');
    let ci = nocaseglob || cfg!(windows);
    for ent in entries {
        if ent.name.starts_with(b".") && !dotglob && !pat_starts_dot {
            continue;
        }
        if !glob_match(seg.as_bytes(), &ent.name, ci) {
            continue;
        }
        if (!is_last || trailing_slash) && !ent.is_dir {
            continue;
        }
        let name = String::from_utf8_lossy(&ent.name);
        let next_dir = dir.join(name.as_ref());
        let next_pref = join_display(prefix, &name);
        walk_glob_segs(
            &next_dir,
            &next_pref,
            segs,
            idx + 1,
            trailing_slash,
            globstar,
            dotglob,
            nocaseglob,
            out,
        );
    }
}

#[inline]
fn join_display(prefix: &str, seg: &str) -> String {
    if prefix.is_empty() {
        seg.to_string()
    } else if prefix.ends_with('/') {
        format!("{prefix}{seg}")
    } else {
        format!("{prefix}/{seg}")
    }
}
