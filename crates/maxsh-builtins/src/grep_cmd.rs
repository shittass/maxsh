//! Direct in-process bridge to `maxgrep-core` (`grep`, `egrep`, `fgrep`, `rg`, `maxgrep`).
//!
//! Routes all worker-thread output into `IoTable`, resolves relative operands against
//! the session's virtual `cwd`, and feeds zero-copy `DataSlab` stdin straight into
//! `maxgrep`'s SIMD / Teddy / ClassFactor / Dense-DFA parallel chunked scanner.

use std::io::{self, Write};
use std::sync::{Arc, Mutex};

use maxcore_os::resolve_path;
use maxcore_pipe::{IoReader, IoTable, IoWriter};
use maxgrep::walk::OutputSink;
use maxsh_lang::ShellState;

struct IoTableSink {
    out: Mutex<IoWriter>,
    err: Mutex<IoWriter>,
}

impl OutputSink for IoTableSink {
    fn write_stdout(&self, bytes: &[u8]) -> io::Result<()> {
        self.out
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .write_all(bytes)
    }

    fn write_stderr(&self, bytes: &[u8]) {
        let _ = self
            .err
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .write_all(bytes);
    }
}

pub fn cmd_grep(name: &str, args: &[String], state: &mut ShellState, io: &mut IoTable) -> i32 {
    let rg_default = matches!(name, "rg");
    let prog_name: &'static str = match name {
        "rg" => "rg",
        "egrep" => "egrep",
        "fgrep" => "fgrep",
        "maxgrep" => "maxgrep",
        _ => "grep",
    };

    let mut raw_args: Vec<Vec<u8>> = Vec::with_capacity(args.len() + 2);
    if name == "fgrep" {
        raw_args.push(b"-F".to_vec());
    }

    // POSIX/GNU grep defaults to BRE when invoked as `grep` without `-E`/`-F`/`-P`.
    // `egrep`, `rg`, `maxgrep`, and `grep -E` use ERE natively in `maxgrep-core`.
    let mut mode_ere = matches!(name, "egrep" | "rg" | "maxgrep");
    let mut mode_fixed = name == "fgrep";
    let mut mode_pcre = false;

    // Track arg role: 0 = regular/flag, 1 = path operand, 2 = pattern value, 3 = `-ePAT`, 4 = `--regexp=PAT`
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum ArgRole {
        Other,
        Path,
        Pattern,
        ShortEInline,
        LongRegexpInline,
    }

    let mut after_ddash = false;
    let mut expect_val_role: Option<ArgRole> = None;
    let mut have_pattern = false;
    let mut positional_idx = 0usize;

    let mut parsed_args: Vec<(Vec<u8>, ArgRole)> = Vec::with_capacity(args.len());
    for a in args {
        if let Some(role) = expect_val_role.take() {
            parsed_args.push((a.as_bytes().to_vec(), role));
            continue;
        }
        if !after_ddash && a == "--" {
            after_ddash = true;
            parsed_args.push((b"--".to_vec(), ArgRole::Other));
            continue;
        }
        if !after_ddash && a.starts_with('-') && a.len() > 1 {
            if a == "-E" || a == "--extended-regexp" {
                mode_ere = true;
                continue;
            }
            if a == "-G" || a == "--basic-regexp" {
                mode_ere = false;
                mode_fixed = false;
                mode_pcre = false;
                continue;
            }
            if a == "-F" || a == "--fixed-strings" {
                mode_fixed = true;
                parsed_args.push((a.as_bytes().to_vec(), ArgRole::Other));
                continue;
            }
            if a == "-P" || a == "--perl-regexp" {
                mode_pcre = true;
                parsed_args.push((a.as_bytes().to_vec(), ArgRole::Other));
                continue;
            }
            if a == "-e" || a == "--regexp" {
                have_pattern = true;
                expect_val_role = Some(ArgRole::Pattern);
                parsed_args.push((a.as_bytes().to_vec(), ArgRole::Other));
                continue;
            }
            if a.starts_with("-e") {
                have_pattern = true;
                parsed_args.push((a.as_bytes().to_vec(), ArgRole::ShortEInline));
                continue;
            }
            if a.starts_with("--regexp=") {
                have_pattern = true;
                parsed_args.push((a.as_bytes().to_vec(), ArgRole::LongRegexpInline));
                continue;
            }
            if a.starts_with("--file=") {
                have_pattern = true;
                parsed_args.push((a.as_bytes().to_vec(), ArgRole::Other));
                continue;
            }
            if a == "-f" || a == "--file" {
                have_pattern = true;
                expect_val_role = Some(ArgRole::Other);
                parsed_args.push((a.as_bytes().to_vec(), ArgRole::Other));
                continue;
            }
            if matches!(
                a.as_str(),
                "-A" | "-B" | "-C" | "-m" | "-g" | "-t" | "-T" | "-j" | "-r"
                    if rg_default && a == "-r"
            ) || matches!(
                a.as_str(),
                "-A" | "-B" | "-C" | "-m" | "-g" | "-t" | "-T" | "-j" | "--glob"
                    | "--iglob" | "--type" | "--type-not" | "--max-count" | "--max-depth"
                    | "--max-filesize" | "--replace" | "--sort" | "--color" | "--encoding"
            ) {
                expect_val_role = Some(ArgRole::Other);
            }
            // Handle short flag clusters like `-En`, `-Ei`, `-rnE`, `-Fn`, `-Gn`, `-Pn`
            if !a.starts_with("--") && !rg_default {
                if a.contains('F') {
                    mode_fixed = true;
                }
                if a.contains('P') {
                    mode_pcre = true;
                }
                if a.contains('E') {
                    mode_ere = true;
                }
                if a.contains('G') {
                    mode_ere = false;
                    mode_fixed = false;
                    mode_pcre = false;
                }
                if a.contains('E') || a.contains('G') {
                    let cleaned: String = a.chars().filter(|&c| c != 'E' && c != 'G').collect();
                    if cleaned.len() > 1 {
                        parsed_args.push((cleaned.into_bytes(), ArgRole::Other));
                    }
                    continue;
                }
            }
            parsed_args.push((a.as_bytes().to_vec(), ArgRole::Other));
            continue;
        }
        let role = if have_pattern {
            ArgRole::Path
        } else if positional_idx == 0 {
            positional_idx += 1;
            ArgRole::Pattern
        } else {
            positional_idx += 1;
            ArgRole::Path
        };
        parsed_args.push((a.as_bytes().to_vec(), role));
    }

    let apply_bre = !mode_ere && !mode_fixed && !mode_pcre;

    // Rewrite file/dir operands relative to `state.cwd` if `state.cwd != process_cwd`,
    // and convert POSIX/GNU BRE patterns to ERE when in default `grep` BRE mode.
    let proc_cwd = maxcore_os::initial_os_cwd();
    let need_rebase = proc_cwd != state.cwd.as_path();
    let has_path_operands = parsed_args.iter().any(|(_, r)| *r == ArgRole::Path);

    for (arg, role) in parsed_args {
        match role {
            ArgRole::Path if arg != b"-" => {
                let s = String::from_utf8_lossy(&arg);
                let p = resolve_path(&state.cwd, &s);
                if need_rebase || s.starts_with("/c/") || s.starts_with("/mnt/") {
                    raw_args.push(p.to_string_lossy().into_owned().into_bytes());
                    continue;
                }
                raw_args.push(arg);
            }
            ArgRole::Pattern if apply_bre => {
                let s = String::from_utf8_lossy(&arg);
                raw_args.push(bre_to_ere(&s).into_bytes());
            }
            ArgRole::ShortEInline if apply_bre => {
                let s = String::from_utf8_lossy(&arg);
                let mut v = b"-e".to_vec();
                v.extend_from_slice(bre_to_ere(&s[2..]).as_bytes());
                raw_args.push(v);
            }
            ArgRole::LongRegexpInline if apply_bre => {
                let s = String::from_utf8_lossy(&arg);
                let mut v = b"--regexp=".to_vec();
                v.extend_from_slice(bre_to_ere(&s[9..]).as_bytes());
                raw_args.push(v);
            }
            _ => raw_args.push(arg),
        }
    }

    // If recursive search (`rg` default or `grep -r`) has NO path operands and `state.cwd != proc_cwd`,
    // append `state.cwd` explicitly unless piped stdin is present.
    let stdin_has_data = !matches!(io.stdin, IoReader::Empty | IoReader::OsStdin);
    let mut stdin_slab = None;
    if stdin_has_data && (!has_path_operands || raw_args.iter().any(|a| a == b"-")) {
        if let Ok(slab) = io.stdin.read_all_slab() {
            stdin_slab = Some(slab);
        }
    } else if !has_path_operands && need_rebase && rg_default && !stdin_has_data {
        raw_args.push(state.cwd.to_string_lossy().into_owned().into_bytes());
    } else if !has_path_operands
        && need_rebase
        && !rg_default
        && raw_args.iter().any(|a| a == b"-r" || a == b"-R" || a == b"--recursive")
    {
        raw_args.push(state.cwd.to_string_lossy().into_owned().into_bytes());
    }

    let sink = Arc::new(IoTableSink {
        out: Mutex::new(io.stdout.clone()),
        err: Mutex::new(io.stderr.clone()),
    });

    let stdin_slice = stdin_slab.as_ref().map(|s| s.as_slice());
    maxgrep::cli::run_embedded(
        prog_name,
        &raw_args,
        rg_default,
        stdin_slice,
        state.is_tty,
        sink,
    )
}

/// Convert a POSIX + GNU Basic Regular Expression (BRE) into an equivalent ERE
/// compatible with `maxgrep-core` (`regex-automata`).
///
/// Outside bracket expressions `[...]`:
/// - Unescaped `+`, `?`, `|`, `(`, `)`, `{`, `}` are literal in BRE -> escaped for ERE.
/// - Escaped `\+`, `\?`, `\|`, `\(`, `\)`, `\{`, `\}` are GNU/POSIX BRE metacharacters -> unescaped for ERE.
/// - Leading `*` (or `*` right after `^`, `\(`, `\|`) is literal `\*`.
/// - `^` is anchor only at start of subexpression; `$` is anchor only at end of subexpression.
fn bre_to_ere(pat: &str) -> String {
    let bytes = pat.as_bytes();
    let mut out = String::with_capacity(pat.len() + 8);
    let mut i = 0usize;
    let mut at_subexpr_start = true;
    let mut after_caret = false;

    while i < bytes.len() {
        let b = bytes[i];
        // Bracket expression `[...]` passes through verbatim (including `[]...]`, `[^]...]`, `[:class:]`)
        if b == b'[' {
            out.push('[');
            i += 1;
            if i < bytes.len() && bytes[i] == b'^' {
                out.push('^');
                i += 1;
            }
            if i < bytes.len() && bytes[i] == b']' {
                out.push(']');
                i += 1;
            }
            while i < bytes.len() {
                if bytes[i] == b'[' && i + 1 < bytes.len() && matches!(bytes[i + 1], b':' | b'.' | b'=') {
                    let kind = bytes[i + 1];
                    out.push('[');
                    out.push(kind as char);
                    i += 2;
                    while i < bytes.len() {
                        if bytes[i] == kind && i + 1 < bytes.len() && bytes[i + 1] == b']' {
                            out.push(kind as char);
                            out.push(']');
                            i += 2;
                            break;
                        }
                        let ch = pat[i..].chars().next().unwrap();
                        out.push(ch);
                        i += ch.len_utf8();
                    }
                    continue;
                }
                let ch = pat[i..].chars().next().unwrap();
                out.push(ch);
                i += ch.len_utf8();
                if ch == ']' {
                    break;
                }
            }
            at_subexpr_start = false;
            after_caret = false;
            continue;
        }

        if b == b'\\' && i + 1 < bytes.len() {
            let nxt = bytes[i + 1];
            match nxt {
                b'+' | b'?' | b'|' | b'(' | b')' | b'{' | b'}' => {
                    out.push(nxt as char);
                    i += 2;
                    at_subexpr_start = matches!(nxt, b'(' | b'|');
                    after_caret = false;
                    continue;
                }
                _ => {
                    out.push('\\');
                    let ch = pat[i + 1..].chars().next().unwrap();
                    out.push(ch);
                    i += 1 + ch.len_utf8();
                    at_subexpr_start = false;
                    after_caret = false;
                    continue;
                }
            }
        }

        match b {
            b'+' | b'?' | b'|' | b'(' | b')' | b'{' | b'}' => {
                out.push('\\');
                out.push(b as char);
                i += 1;
                at_subexpr_start = false;
                after_caret = false;
            }
            b'^' => {
                if at_subexpr_start {
                    out.push('^');
                    after_caret = true;
                } else {
                    out.push_str("\\^");
                    after_caret = false;
                }
                at_subexpr_start = false;
                i += 1;
            }
            b'$' => {
                let at_end = i + 1 == bytes.len()
                    || (i + 2 < bytes.len()
                        && bytes[i + 1] == b'\\'
                        && matches!(bytes[i + 2], b')' | b'|'));
                if at_end {
                    out.push('$');
                } else {
                    out.push_str("\\$");
                }
                at_subexpr_start = false;
                after_caret = false;
                i += 1;
            }
            b'*' => {
                if at_subexpr_start || after_caret {
                    out.push_str("\\*");
                } else {
                    out.push('*');
                }
                at_subexpr_start = false;
                after_caret = false;
                i += 1;
            }
            _ => {
                let ch = pat[i..].chars().next().unwrap();
                out.push(ch);
                i += ch.len_utf8();
                at_subexpr_start = false;
                after_caret = false;
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::bre_to_ere;

    #[test]
    fn bre_to_ere_common_patterns() {
        assert_eq!(bre_to_ere("^+"), r"^\+");
        assert_eq!(bre_to_ere("a+b"), r"a\+b");
        assert_eq!(bre_to_ere("[0-9]+"), r"[0-9]\+");
        assert_eq!(bre_to_ere(r"[0-9]\+"), "[0-9]+");
        assert_eq!(bre_to_ere(r"foo\|bar"), "foo|bar");
        assert_eq!(bre_to_ere("foo|bar"), r"foo\|bar");
        assert_eq!(bre_to_ere(r"\(foo\)\{2,3\}"), "(foo){2,3}");
        assert_eq!(bre_to_ere("foo(bar)"), r"foo\(bar\)");
        assert_eq!(bre_to_ere("[a+b|c]"), "[a+b|c]");
        assert_eq!(bre_to_ere("^*foo"), r"^\*foo");
        assert_eq!(bre_to_ere("$100"), r"\$100");
        assert_eq!(bre_to_ere("end$"), "end$");
    }
}
