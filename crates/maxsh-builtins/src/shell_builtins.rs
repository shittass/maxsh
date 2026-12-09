//! POSIX.1-2024 + Bash special and regular shell builtins.

use std::io::Write;
use std::sync::Arc;
use std::time::{Duration, Instant};

use maxcore_os::{fast_stat, resolve_path, to_posix_display};
use maxcore_pipe::{CancelToken, IoTable, WaitStatus};
use maxsh_lang::eval::eval_unary_test;
use maxsh_lang::{AstCache, CommandDispatcher, FlowControl, ShellEvaluator, ShellState, VarVal};

pub fn cmd_echo(args: &[String], io: &mut IoTable) -> i32 {
    let mut newline = true;
    let mut interp = false;
    let mut idx = 0usize;
    while idx < args.len() {
        let a = &args[idx];
        if a.starts_with('-') && a.len() > 1 && a[1..].bytes().all(|b| matches!(b, b'n' | b'e' | b'E'))
        {
            for b in a[1..].bytes() {
                match b {
                    b'n' => newline = false,
                    b'e' => interp = true,
                    b'E' => interp = false,
                    _ => {}
                }
            }
            idx += 1;
        } else {
            break;
        }
    }
    // Stack buffer fast path avoids heap alloc on 99% of `echo` lines!
    if !interp {
        let total: usize = args[idx..].iter().map(|a| a.len()).sum::<usize>()
            + args[idx..].len().saturating_sub(1)
            + usize::from(newline);
        if total <= 256 {
            let mut stack = [0u8; 256];
            let mut pos = 0;
            for (i, a) in args[idx..].iter().enumerate() {
                if i > 0 {
                    stack[pos] = b' ';
                    pos += 1;
                }
                let ab = a.as_bytes();
                stack[pos..pos + ab.len()].copy_from_slice(ab);
                pos += ab.len();
            }
            if newline {
                stack[pos] = b'\n';
                pos += 1;
            }
            return if io.stdout.write_all(&stack[..pos]).is_err() {
                1
            } else {
                0
            };
        }
    }
    let mut out = Vec::with_capacity(64);
    for (i, a) in args[idx..].iter().enumerate() {
        if i > 0 {
            out.push(b' ');
        }
        if interp {
            if write_escaped_echo(a, &mut out) {
                newline = false;
                break;
            }
        } else {
            out.extend_from_slice(a.as_bytes());
        }
    }
    if newline {
        out.push(b'\n');
    }
    if io.stdout.write_all(&out).is_err() {
        return 1;
    }
    0
}

fn write_escaped_echo(s: &str, out: &mut Vec<u8>) -> bool {
    let b = s.as_bytes();
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'\\' && i + 1 < b.len() {
            i += 1;
            match b[i] {
                b'a' => out.push(0x07),
                b'b' => out.push(0x08),
                b'c' => return true,
                b'e' | b'E' => out.push(0x1b),
                b'f' => out.push(0x0c),
                b'n' => out.push(b'\n'),
                b'r' => out.push(b'\r'),
                b't' => out.push(b'\t'),
                b'v' => out.push(0x0b),
                b'\\' => out.push(b'\\'),
                b'x' => {
                    let s2 = i + 1;
                    let e2 = (s2 + 2).min(b.len());
                    if let Ok(v) = u8::from_str_radix(&s[s2..e2], 16) {
                        out.push(v);
                        i = e2;
                        continue;
                    }
                    out.extend_from_slice(b"\\x");
                }
                b'0' => {
                    let s2 = i + 1;
                    let mut e2 = s2;
                    while e2 < b.len() && e2 - s2 < 3 && (b'0'..=b'7').contains(&b[e2]) {
                        e2 += 1;
                    }
                    let v = u8::from_str_radix(&s[s2..e2], 8).unwrap_or(0);
                    out.push(v);
                    i = e2;
                    continue;
                }
                c => {
                    out.push(b'\\');
                    out.push(c);
                }
            }
            i += 1;
        } else {
            out.push(b[i]);
            i += 1;
        }
    }
    false
}

pub fn cmd_printf(args: &[String], state: &mut ShellState, io: &mut IoTable) -> i32 {
    let mut idx = 0usize;
    let mut target_var: Option<&str> = None;
    if args.len() >= 2 && args[0] == "-v" {
        target_var = Some(&args[1]);
        idx = 2;
    }
    if idx < args.len() && args[idx] == "--" {
        idx += 1;
    }
    if idx >= args.len() {
        return 0;
    }
    let fmt = &args[idx];
    let vals = &args[idx + 1..];
    let mut out = Vec::with_capacity(fmt.len() + 32);
    let mut vi = 0usize;

    loop {
        let start_vi = vi;
        format_printf_pass(fmt, vals, &mut vi, &mut out);
        if vi >= vals.len() || vi == start_vi {
            break;
        }
    }

    if let Some(var) = target_var {
        let s = String::from_utf8_lossy(&out).into_owned();
        if let Err(e) = state.set_var(var, VarVal::Str(s)) {
            let _ = writeln!(io.stderr, "printf: {e}");
            return 1;
        }
        return 0;
    }
    if io.stdout.write_all(&out).is_err() {
        return 1;
    }
    0
}

fn format_printf_pass(fmt: &str, vals: &[String], vi: &mut usize, out: &mut Vec<u8>) {
    let b = fmt.as_bytes();
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'\\' && i + 1 < b.len() {
            i += 1;
            match b[i] {
                b'n' => out.push(b'\n'),
                b'r' => out.push(b'\r'),
                b't' => out.push(b'\t'),
                b'\\' => out.push(b'\\'),
                b'"' => out.push(b'"'),
                b'\'' => out.push(b'\''),
                b'a' => out.push(0x07),
                b'b' => out.push(0x08),
                b'e' => out.push(0x1b),
                b'f' => out.push(0x0c),
                b'v' => out.push(0x0b),
                b'x' => {
                    let s2 = i + 1;
                    let e2 = (s2 + 2).min(b.len());
                    if let Ok(v) = u8::from_str_radix(&fmt[s2..e2], 16) {
                        out.push(v);
                        i = e2;
                        continue;
                    }
                }
                c => {
                    out.push(b'\\');
                    out.push(c);
                }
            }
            i += 1;
        } else if b[i] == b'%' {
            i += 1;
            if i < b.len() && b[i] == b'%' {
                out.push(b'%');
                i += 1;
                continue;
            }
            // Parse flags (`-`, `+`, ` `, `0`, `#`), width, `.prec`
            let mut left = false;
            let mut zero = false;
            let mut plus = false;
            while i < b.len() && matches!(b[i], b'-' | b'+' | b' ' | b'0' | b'#') {
                match b[i] {
                    b'-' => left = true,
                    b'0' => zero = true,
                    b'+' => plus = true,
                    _ => {}
                }
                i += 1;
            }
            let mut width = 0usize;
            if i < b.len() && b[i] == b'*' {
                i += 1;
                width = vals
                    .get(*vi)
                    .and_then(|s| s.parse::<usize>().ok())
                    .unwrap_or(0);
                *vi += 1;
            } else {
                while i < b.len() && b[i].is_ascii_digit() {
                    width = width * 10 + (b[i] - b'0') as usize;
                    i += 1;
                }
            }
            let mut prec: Option<usize> = None;
            if i < b.len() && b[i] == b'.' {
                i += 1;
                let mut p = 0usize;
                if i < b.len() && b[i] == b'*' {
                    i += 1;
                    p = vals
                        .get(*vi)
                        .and_then(|s| s.parse::<usize>().ok())
                        .unwrap_or(0);
                    *vi += 1;
                } else {
                    while i < b.len() && b[i].is_ascii_digit() {
                        p = p * 10 + (b[i] - b'0') as usize;
                        i += 1;
                    }
                }
                prec = Some(p);
            }
            if i >= b.len() {
                break;
            }
            let spec = b[i];
            i += 1;
            let arg = vals.get(*vi).map(|s| s.as_str()).unwrap_or("");
            *vi += 1;

            // Zero-alloc fast paths for plain `%s` and `%d`/`%i`!
            if width == 0 && prec.is_none() && !plus && !left && !zero {
                if spec == b's' {
                    out.extend_from_slice(arg.as_bytes());
                    continue;
                }
                if spec == b'd' || spec == b'i' {
                    let n = parse_printf_int(arg);
                    let mut tmp = [0u8; 24];
                    let mut pos = 24;
                    let neg = n < 0;
                    let mut u = if neg { n.wrapping_neg() as u64 } else { n as u64 };
                    if u == 0 {
                        pos -= 1;
                        tmp[pos] = b'0';
                    } else {
                        while u > 0 {
                            pos -= 1;
                            tmp[pos] = b'0' + (u % 10) as u8;
                            u /= 10;
                        }
                    }
                    if neg {
                        pos -= 1;
                        tmp[pos] = b'-';
                    }
                    out.extend_from_slice(&tmp[pos..]);
                    continue;
                }
            }

            let formatted = match spec {
                b's' => {
                    if let Some(p) = prec {
                        arg.chars().take(p).collect::<String>()
                    } else {
                        arg.to_string()
                    }
                }
                b'b' => {
                    let mut tmp = Vec::new();
                    write_escaped_echo(arg, &mut tmp);
                    String::from_utf8_lossy(&tmp).into_owned()
                }
                b'c' => arg.chars().next().map(|c| c.to_string()).unwrap_or_default(),
                b'd' | b'i' => {
                    let n = parse_printf_int(arg);
                    if plus && n >= 0 {
                        format!("+{n}")
                    } else {
                        format!("{n}")
                    }
                }
                b'u' => format!("{}", parse_printf_int(arg) as u64),
                b'x' => format!("{:x}", parse_printf_int(arg) as u64),
                b'X' => format!("{:X}", parse_printf_int(arg) as u64),
                b'o' => format!("{:o}", parse_printf_int(arg) as u64),
                b'f' | b'F' => {
                    let f: f64 = arg.trim().parse().unwrap_or(0.0);
                    let p = prec.unwrap_or(6);
                    format!("{f:.p$}")
                }
                b'e' => {
                    let f: f64 = arg.trim().parse().unwrap_or(0.0);
                    format!("{f:e}")
                }
                b'g' => {
                    let f: f64 = arg.trim().parse().unwrap_or(0.0);
                    format!("{f}")
                }
                _ => format!("%{}", spec as char),
            };

            if formatted.len() < width {
                let pad = width - formatted.len();
                let pad_ch = if zero && !left && matches!(spec, b'd' | b'i' | b'u' | b'x' | b'X' | b'o' | b'f')
                {
                    b'0'
                } else {
                    b' '
                };
                if left {
                    out.extend_from_slice(formatted.as_bytes());
                    for _ in 0..pad {
                        out.push(b' ');
                    }
                } else {
                    if pad_ch == b'0' && (formatted.starts_with('-') || formatted.starts_with('+')) {
                        out.push(formatted.as_bytes()[0]);
                        for _ in 0..pad {
                            out.push(b'0');
                        }
                        out.extend_from_slice(&formatted.as_bytes()[1..]);
                    } else {
                        for _ in 0..pad {
                            out.push(pad_ch);
                        }
                        out.extend_from_slice(formatted.as_bytes());
                    }
                }
            } else {
                out.extend_from_slice(formatted.as_bytes());
            }
        } else {
            out.push(b[i]);
            i += 1;
        }
    }
}

fn parse_printf_int(s: &str) -> i64 {
    let t = s.trim();
    if let Some(rest) = t.strip_prefix('\'').or_else(|| t.strip_prefix('"')) {
        return rest.chars().next().map(|c| c as i64).unwrap_or(0);
    }
    if let Some(hex) = t.strip_prefix("0x").or_else(|| t.strip_prefix("0X")) {
        return i64::from_str_radix(hex, 16).unwrap_or(0);
    }
    if t.len() > 1 && t.starts_with('0') {
        return i64::from_str_radix(&t[1..], 8).unwrap_or(0);
    }
    t.parse::<i64>().unwrap_or(0)
}

pub fn cmd_cd(args: &[String], state: &mut ShellState, io: &mut IoTable) -> i32 {
    let mut idx = 0usize;
    while idx < args.len() && (args[idx] == "-L" || args[idx] == "-P" || args[idx] == "--") {
        let is_dd = args[idx] == "--";
        idx += 1;
        if is_dd {
            break;
        }
    }
    let (target_path, print_new) = if idx >= args.len() {
        let Some(home) = state.get_var("HOME").map(|c| c.into_owned()) else {
            let _ = writeln!(io.stderr, "cd: HOME not set");
            return 1;
        };
        (resolve_path(&state.cwd, &home), false)
    } else if args[idx] == "-" {
        let Some(old) = state.oldpwd.clone() else {
            let _ = writeln!(io.stderr, "cd: OLDPWD not set");
            return 1;
        };
        (old, true)
    } else {
        (resolve_path(&state.cwd, &args[idx]), false)
    };

    if !target_path.is_dir() {
        let _ = writeln!(
            io.stderr,
            "cd: {}: No such file or directory",
            to_posix_display(&target_path)
        );
        return 1;
    }
    let canonical = std::fs::canonicalize(&target_path).unwrap_or(target_path);
    let old = std::mem::replace(&mut state.cwd, canonical);
    state.oldpwd = Some(old);
    let new_disp = to_posix_display(&state.cwd);
    let _ = state.set_var("PWD", VarVal::Str(new_disp.clone()));
    if print_new {
        let _ = writeln!(io.stdout, "{new_disp}");
    }
    0
}

pub fn cmd_pwd(args: &[String], state: &ShellState, io: &mut IoTable) -> i32 {
    let physical = args.iter().any(|a| a == "-P");
    let p = if physical {
        std::fs::canonicalize(&state.cwd).unwrap_or_else(|_| state.cwd.clone())
    } else {
        state.cwd.clone()
    };
    let _ = writeln!(io.stdout, "{}", to_posix_display(&p));
    0
}

pub fn cmd_export(args: &[String], state: &mut ShellState, io: &mut IoTable) -> i32 {
    if args.is_empty() || (args.len() == 1 && args[0] == "-p") {
        let mut pairs = state.exported_env();
        pairs.sort_by(|a, b| a.0.cmp(&b.0));
        for (k, v) in pairs {
            let _ = writeln!(io.stdout, "export {k}=\"{}\"", v.replace('"', "\\\""));
        }
        return 0;
    }
    let mut unexport = false;
    for a in args {
        if a == "-n" {
            unexport = true;
            continue;
        }
        if a == "-p" || a == "--" {
            continue;
        }
        if let Some((k, v)) = a.split_once('=') {
            if let Err(e) = state.export_var(k, Some(VarVal::Str(v.to_string()))) {
                let _ = writeln!(io.stderr, "export: {e}");
                return 1;
            }
        } else if unexport {
            state.unexport_var(a);
        } else if let Err(e) = state.export_var(a, None) {
            let _ = writeln!(io.stderr, "export: {e}");
            return 1;
        }
    }
    0
}

pub fn cmd_unset(args: &[String], state: &mut ShellState, io: &mut IoTable) -> i32 {
    let mut unset_func = false;
    for a in args {
        if a == "-f" {
            unset_func = true;
            continue;
        }
        if a == "-v" || a == "--" {
            continue;
        }
        if unset_func {
            Arc::make_mut(&mut state.funcs).remove(a);
        } else if let Err(e) = state.unset_var(a) {
            let _ = writeln!(io.stderr, "unset: {e}");
            return 1;
        }
    }
    0
}

pub fn cmd_readonly(args: &[String], state: &mut ShellState, io: &mut IoTable) -> i32 {
    for a in args {
        if a == "-p" || a == "--" {
            continue;
        }
        let res = if let Some((k, v)) = a.split_once('=') {
            state.mark_readonly(k, Some(VarVal::Str(v.to_string())))
        } else {
            state.mark_readonly(a, None)
        };
        if let Err(e) = res {
            let _ = writeln!(io.stderr, "readonly: {e}");
            return 1;
        }
    }
    0
}

pub fn cmd_local(args: &[String], state: &mut ShellState, io: &mut IoTable) -> i32 {
    for a in args {
        if a.starts_with('-') {
            continue;
        }
        let res = if let Some((k, v)) = a.split_once('=') {
            state.set_local(k, VarVal::Str(v.to_string()))
        } else {
            state.set_local(a, VarVal::Str(String::new()))
        };
        if let Err(e) = res {
            let _ = writeln!(io.stderr, "local: {e}");
            return 1;
        }
    }
    0
}

pub fn cmd_declare(args: &[String], state: &mut ShellState, io: &mut IoTable) -> i32 {
    let mut is_int = false;
    let mut is_arr = false;
    let mut is_assoc = false;
    let mut is_ro = false;
    let mut is_exp = false;
    let mut is_global = false;
    let mut names = Vec::new();
    for a in args {
        if a.starts_with('-') && a.len() > 1 && !a.contains('=') {
            for ch in a[1..].chars() {
                match ch {
                    'i' => is_int = true,
                    'a' => is_arr = true,
                    'A' => is_assoc = true,
                    'r' => is_ro = true,
                    'x' => is_exp = true,
                    'g' => is_global = true,
                    _ => {}
                }
            }
        } else {
            names.push(a.as_str());
        }
    }
    for item in names {
        let (k, val_opt) = match item.split_once('=') {
            Some((k, v)) => (k, Some(v)),
            None => (item, None),
        };
        let val = if is_assoc {
            VarVal::Assoc(std::collections::BTreeMap::new())
        } else if is_arr {
            VarVal::Array(Vec::new())
        } else if is_int {
            let n = val_opt.and_then(|s| s.trim().parse::<i64>().ok()).unwrap_or(0);
            VarVal::Int(n)
        } else {
            VarVal::Str(val_opt.unwrap_or("").to_string())
        };
        let res = if !is_global && !state.locals.is_empty() {
            state.set_local(k, val)
        } else {
            state.set_var(k, val)
        };
        if let Err(e) = res {
            let _ = writeln!(io.stderr, "declare: {e}");
            return 1;
        }
        if is_exp {
            let _ = state.export_var(k, None);
        }
        if is_ro {
            let _ = state.mark_readonly(k, None);
        }
    }
    0
}

pub fn cmd_set(args: &[String], state: &mut ShellState, io: &mut IoTable) -> i32 {
    if args.is_empty() {
        let mut keys: Vec<_> = state.globals.keys().cloned().collect();
        keys.sort();
        for k in keys {
            if let Some(e) = state.globals.get(&k) {
                let _ = writeln!(io.stdout, "{k}={}", e.val.as_str_cow());
            }
        }
        return 0;
    }
    let mut i = 0;
    while i < args.len() {
        let a = &args[i];
        if a == "--" {
            state.positional = args[i + 1..].to_vec();
            return 0;
        }
        if (a.starts_with('-') || a.starts_with('+')) && a.len() > 1 {
            let enable = a.starts_with('-');
            let chars: Vec<char> = a[1..].chars().collect();
            let mut j = 0;
            while j < chars.len() {
                match chars[j] {
                    'e' => state.opts.errexit = enable,
                    'u' => state.opts.nounset = enable,
                    'f' => state.opts.noglob = enable,
                    'x' => state.opts.xtrace = enable,
                    'a' => state.opts.allexport = enable,
                    'C' => state.opts.noclobber = enable,
                    'o' => {
                        i += 1;
                        if let Some(opt) = args.get(i) {
                            match opt.as_str() {
                                "pipefail" => state.opts.pipefail = enable,
                                "errexit" => state.opts.errexit = enable,
                                "nounset" => state.opts.nounset = enable,
                                "noglob" => state.opts.noglob = enable,
                                "xtrace" => state.opts.xtrace = enable,
                                "noclobber" => state.opts.noclobber = enable,
                                "posix" => state.opts.posix = enable,
                                "allexport" => state.opts.allexport = enable,
                                other => {
                                    let _ = writeln!(io.stderr, "set: {other}: invalid option name");
                                    return 1;
                                }
                            }
                        }
                    }
                    _ => {}
                }
                j += 1;
            }
            i += 1;
        } else {
            state.positional = args[i..].to_vec();
            return 0;
        }
    }
    0
}

pub fn cmd_shopt(args: &[String], state: &mut ShellState, io: &mut IoTable) -> i32 {
    let mut set_mode: Option<bool> = None;
    let mut opts = Vec::new();
    for a in args {
        if a == "-s" {
            set_mode = Some(true);
        } else if a == "-u" {
            set_mode = Some(false);
        } else if !a.starts_with('-') {
            opts.push(a.as_str());
        }
    }
    if let Some(val) = set_mode {
        for o in opts {
            match o {
                "globstar" => state.opts.globstar = val,
                "nullglob" => state.opts.nullglob = val,
                "dotglob" => state.opts.dotglob = val,
                "nocaseglob" => state.opts.nocaseglob = val,
                "lastpipe" => state.opts.lastpipe = val,
                _ => {}
            }
        }
        return 0;
    }
    let _ = writeln!(
        io.stdout,
        "globstar\t{}\nnullglob\t{}\ndotglob\t{}\nnocaseglob\t{}\nlastpipe\t{}",
        if state.opts.globstar { "on" } else { "off" },
        if state.opts.nullglob { "on" } else { "off" },
        if state.opts.dotglob { "on" } else { "off" },
        if state.opts.nocaseglob { "on" } else { "off" },
        if state.opts.lastpipe { "on" } else { "off" },
    );
    0
}

pub fn cmd_shift(args: &[String], state: &mut ShellState, io: &mut IoTable) -> i32 {
    let n: usize = args
        .first()
        .and_then(|s| s.parse().ok())
        .unwrap_or(1);
    if n > state.positional.len() {
        let _ = writeln!(io.stderr, "shift: shift count out of range");
        return 1;
    }
    state.positional.drain(..n);
    0
}

pub fn cmd_exit(args: &[String], state: &ShellState) -> FlowControl {
    let code = args
        .first()
        .and_then(|s| s.parse::<i32>().ok())
        .unwrap_or(state.last_status);
    FlowControl::Exit(code & 0xFF)
}

pub fn cmd_return(args: &[String], state: &ShellState) -> FlowControl {
    let code = args
        .first()
        .and_then(|s| s.parse::<i32>().ok())
        .unwrap_or(state.last_status);
    FlowControl::Return(code & 0xFF)
}

pub fn cmd_break(args: &[String]) -> FlowControl {
    let n = args
        .first()
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(1)
        .max(1);
    FlowControl::Break(n)
}

pub fn cmd_continue(args: &[String]) -> FlowControl {
    let n = args
        .first()
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(1)
        .max(1);
    FlowControl::Continue(n)
}

pub fn cmd_eval(
    args: &[String],
    state: &mut ShellState,
    io: &mut IoTable,
    cancel: &Arc<CancelToken>,
    disp: &dyn CommandDispatcher,
    ast_cache: &AstCache,
) -> FlowControl {
    if args.is_empty() {
        return FlowControl::Normal(0);
    }
    let joined = args.join(" ");
    let mut ev = ShellEvaluator::with_cache(disp, Arc::new(AstCache::new(ast_cache.len().max(64))));
    let out = ev.eval_str(&joined, state, io, cancel);
    if out.exited {
        FlowControl::Exit(out.status)
    } else {
        FlowControl::Normal(out.status)
    }
}

pub fn cmd_exec(
    args: &[String],
    state: &mut ShellState,
    io: &mut IoTable,
    cancel: &Arc<CancelToken>,
    disp: &dyn CommandDispatcher,
    ast_cache: &AstCache,
) -> FlowControl {
    if args.is_empty() {
        return FlowControl::Normal(0);
    }
    let fc = if disp.is_builtin(&args[0]) {
        disp.run_builtin(&args[0], &args[1..], state, io, cancel, ast_cache)
    } else {
        let mut ev = ShellEvaluator::new(disp);
        let quoted: Vec<String> = args
            .iter()
            .map(|a| format!("'{}'", a.replace('\'', "'\\''")))
            .collect();
        let out = ev.eval_str(&quoted.join(" "), state, io, cancel);
        FlowControl::Normal(out.status)
    };
    FlowControl::Exit(fc.status())
}

pub fn cmd_source(
    args: &[String],
    state: &mut ShellState,
    io: &mut IoTable,
    cancel: &Arc<CancelToken>,
    disp: &dyn CommandDispatcher,
    _ast_cache: &AstCache,
) -> FlowControl {
    let Some(file) = args.first() else {
        let _ = writeln!(io.stderr, "source: filename argument required");
        return FlowControl::Normal(2);
    };
    let path = resolve_path(&state.cwd, file);
    let content = match std::fs::read_to_string(&path) {
        Ok(c) => c,
        Err(e) => {
            let _ = writeln!(io.stderr, "source: {file}: {e}");
            return FlowControl::Normal(1);
        }
    };
    let saved_pos = if args.len() > 1 {
        Some(std::mem::replace(&mut state.positional, args[1..].to_vec()))
    } else {
        None
    };
    let mut ev = ShellEvaluator::new(disp);
    let outcome = ev.eval_str(&content, state, io, cancel);
    if let Some(prev) = saved_pos {
        state.positional = prev;
    }
    if outcome.exited {
        FlowControl::Exit(outcome.status)
    } else {
        FlowControl::Normal(outcome.status)
    }
}

pub fn cmd_test(name: &str, args: &[String], state: &ShellState, io: &mut IoTable) -> i32 {
    let slice = if name == "[" {
        if args.last().map(|s| s.as_str()) != Some("]") {
            let _ = writeln!(io.stderr, "[: missing `]'");
            return 2;
        }
        &args[..args.len() - 1]
    } else {
        args
    };
    let mut pos = 0usize;
    match parse_test_or(slice, &mut pos, state) {
        Ok(b) => i32::from(!b),
        Err(e) => {
            let _ = writeln!(io.stderr, "{name}: {e}");
            2
        }
    }
}

fn parse_test_or(args: &[String], pos: &mut usize, state: &ShellState) -> Result<bool, String> {
    let mut lhs = parse_test_and(args, pos, state)?;
    while *pos < args.len() && args[*pos] == "-o" {
        *pos += 1;
        let rhs = parse_test_and(args, pos, state)?;
        lhs = lhs || rhs;
    }
    Ok(lhs)
}

fn parse_test_and(args: &[String], pos: &mut usize, state: &ShellState) -> Result<bool, String> {
    let mut lhs = parse_test_not(args, pos, state)?;
    while *pos < args.len() && args[*pos] == "-a" {
        *pos += 1;
        let rhs = parse_test_not(args, pos, state)?;
        lhs = lhs && rhs;
    }
    Ok(lhs)
}

fn parse_test_not(args: &[String], pos: &mut usize, state: &ShellState) -> Result<bool, String> {
    if *pos < args.len() && args[*pos] == "!" {
        *pos += 1;
        return Ok(!parse_test_not(args, pos, state)?);
    }
    parse_test_primary(args, pos, state)
}

fn parse_test_primary(args: &[String], pos: &mut usize, state: &ShellState) -> Result<bool, String> {
    if *pos >= args.len() {
        return Ok(false);
    }
    if args[*pos] == "(" {
        *pos += 1;
        let v = parse_test_or(args, pos, state)?;
        if *pos < args.len() && args[*pos] == ")" {
            *pos += 1;
            return Ok(v);
        }
        return Err("missing ')'".into());
    }
    // Check 3-token binary test first
    if *pos + 2 < args.len() {
        let op = args[*pos + 1].as_str();
        if matches!(
            op,
            "=" | "==" | "!=" | "<" | ">" | "-eq" | "-ne" | "-lt" | "-le" | "-gt" | "-ge"
                | "-nt" | "-ot" | "-ef"
        ) {
            let l = &args[*pos];
            let r = &args[*pos + 2];
            *pos += 3;
            return Ok(match op {
                "=" | "==" => l == r,
                "!=" => l != r,
                "<" => l < r,
                ">" => l > r,
                "-eq" => l.trim().parse::<i64>().unwrap_or(0) == r.trim().parse::<i64>().unwrap_or(0),
                "-ne" => l.trim().parse::<i64>().unwrap_or(0) != r.trim().parse::<i64>().unwrap_or(0),
                "-lt" => l.trim().parse::<i64>().unwrap_or(0) < r.trim().parse::<i64>().unwrap_or(0),
                "-le" => l.trim().parse::<i64>().unwrap_or(0) <= r.trim().parse::<i64>().unwrap_or(0),
                "-gt" => l.trim().parse::<i64>().unwrap_or(0) > r.trim().parse::<i64>().unwrap_or(0),
                "-ge" => l.trim().parse::<i64>().unwrap_or(0) >= r.trim().parse::<i64>().unwrap_or(0),
                "-nt" => {
                    let ml = fast_stat(&resolve_path(&state.cwd, l), true).ok();
                    let mr = fast_stat(&resolve_path(&state.cwd, r), true).ok();
                    match (ml, mr) {
                        (Some(a), Some(b)) => (a.mtime_sec, a.mtime_nsec) > (b.mtime_sec, b.mtime_nsec),
                        (Some(_), None) => true,
                        _ => false,
                    }
                }
                "-ot" => {
                    let ml = fast_stat(&resolve_path(&state.cwd, l), true).ok();
                    let mr = fast_stat(&resolve_path(&state.cwd, r), true).ok();
                    match (ml, mr) {
                        (Some(a), Some(b)) => (a.mtime_sec, a.mtime_nsec) < (b.mtime_sec, b.mtime_nsec),
                        (None, Some(_)) => true,
                        _ => false,
                    }
                }
                _ => false,
            });
        }
    }
    // Check 2-token unary test
    if *pos + 1 < args.len() && args[*pos].starts_with('-') && args[*pos].len() == 2 {
        let op = args[*pos].as_str();
        let val = &args[*pos + 1];
        *pos += 2;
        return Ok(eval_unary_test(op, val, state));
    }
    let w = &args[*pos];
    *pos += 1;
    Ok(!w.is_empty())
}

pub fn cmd_read(
    args: &[String],
    state: &mut ShellState,
    io: &mut IoTable,
    cancel: &Arc<CancelToken>,
) -> i32 {
    let mut raw_mode = false;
    let mut delim = b'\n';
    let mut array_var: Option<String> = None;
    let mut max_n: Option<usize> = None;
    let mut exact_n: Option<usize> = None;
    let mut timeout: Option<Duration> = None;
    let mut fd: u32 = 0;
    let mut prompt: Option<String> = None;
    let mut vars: Vec<String> = Vec::new();

    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        if a == "--" {
            vars.extend(args[i + 1..].iter().cloned());
            break;
        }
        if a.starts_with('-') && a.len() > 1 {
            let bytes = a.as_bytes();
            let mut j = 1;
            let mut consumed_next = false;
            while j < bytes.len() {
                let take_val = |j: usize, i: usize| -> (String, bool) {
                    if j + 1 < bytes.len() {
                        (a[j + 1..].to_string(), false)
                    } else {
                        (args.get(i + 1).cloned().unwrap_or_default(), true)
                    }
                };
                match bytes[j] {
                    b'r' => raw_mode = true,
                    b's' | b'e' => {}
                    b'd' => {
                        let (v, used_next) = take_val(j, i);
                        delim = v.as_bytes().first().copied().unwrap_or(0);
                        consumed_next = used_next;
                        break;
                    }
                    b'a' => {
                        let (v, used_next) = take_val(j, i);
                        if !v.is_empty() {
                            array_var = Some(v);
                        }
                        consumed_next = used_next;
                        break;
                    }
                    b'n' => {
                        let (v, used_next) = take_val(j, i);
                        if let Ok(n) = v.parse::<usize>() {
                            max_n = Some(n);
                            exact_n = None;
                        }
                        consumed_next = used_next;
                        break;
                    }
                    b'N' => {
                        let (v, used_next) = take_val(j, i);
                        if let Ok(n) = v.parse::<usize>() {
                            exact_n = Some(n);
                            max_n = None;
                        }
                        consumed_next = used_next;
                        break;
                    }
                    b't' => {
                        let (v, used_next) = take_val(j, i);
                        if let Ok(secs) = v.parse::<f64>() {
                            if secs.is_finite() && secs >= 0.0 {
                                timeout = Some(Duration::from_secs_f64(secs));
                            }
                        }
                        consumed_next = used_next;
                        break;
                    }
                    b'u' => {
                        let (v, used_next) = take_val(j, i);
                        if let Ok(f) = v.parse::<u32>() {
                            fd = f;
                        }
                        consumed_next = used_next;
                        break;
                    }
                    b'p' => {
                        let (v, used_next) = take_val(j, i);
                        prompt = Some(v);
                        consumed_next = used_next;
                        break;
                    }
                    _ => {}
                }
                j += 1;
            }
            i += if consumed_next { 2 } else { 1 };
        } else {
            vars.push(args[i].clone());
            i += 1;
        }
    }

    if state.is_tty {
        if let Some(ref p) = prompt {
            let _ = write!(io.stderr, "{p}");
            let _ = io.stderr.flush();
        }
    }

    let assign_empty = |state: &mut ShellState, array_var: &Option<String>, vars: &[String]| {
        if let Some(arr) = array_var {
            let _ = state.set_var(arr, VarVal::Array(Vec::new()));
        } else if vars.is_empty() {
            let _ = state.set_var("REPLY", VarVal::Str(String::new()));
        } else {
            for v in vars {
                let _ = state.set_var(v, VarVal::Str(String::new()));
            }
        }
    };

    let Some(reader) = io.fd_in_mut(fd) else {
        assign_empty(state, &array_var, &vars);
        return 1;
    };

    // Bash `read -t 0`: check if input is immediately available without reading any bytes.
    if let Some(dur) = timeout {
        if dur.is_zero() {
            return match reader.wait_readable(Duration::ZERO) {
                WaitStatus::Ready | WaitStatus::Eof => 0,
                WaitStatus::Timeout => 1,
            };
        }
    }

    let mut line = Vec::new();
    let mut saw_delim = false;
    let mut hit_eof = false;
    let mut hit_n = false;
    let mut timed_out = false;

    if exact_n == Some(0) || max_n == Some(0) {
        hit_n = true;
    } else if timeout.is_none() && exact_n.is_none() {
        // Fast SIMD `memchr` line/delimiter path (0 per-byte lock overhead on 200k-line pipes!)
        let (sd, he) = reader.read_until_delim(delim, max_n, &mut line);
        saw_delim = sd;
        hit_eof = he;
        if let Some(lim) = max_n {
            if !sd && !he && line.len() >= lim {
                hit_n = true;
            }
        }
    } else {
        let deadline = timeout.map(|d| Instant::now() + d);
        let mut byte = [0u8; 1];
        loop {
            if cancel.is_cancelled() {
                assign_empty(state, &array_var, &vars);
                return cancel.reason().exit_code();
            }
            if let Some(dl) = deadline {
                loop {
                    if cancel.is_cancelled() {
                        assign_empty(state, &array_var, &vars);
                        return cancel.reason().exit_code();
                    }
                    let rem = dl.saturating_duration_since(Instant::now());
                    match reader.wait_readable(rem.min(Duration::from_millis(20))) {
                        WaitStatus::Ready => break,
                        WaitStatus::Eof => {
                            hit_eof = true;
                            break;
                        }
                        WaitStatus::Timeout => {
                            if Instant::now() >= dl {
                                timed_out = true;
                                break;
                            }
                        }
                    }
                }
                if timed_out || hit_eof {
                    break;
                }
            }
            match std::io::Read::read(reader, &mut byte) {
                Ok(0) | Err(_) => {
                    hit_eof = true;
                    break;
                }
                Ok(_) => {
                    if let Some(lim) = exact_n {
                        line.push(byte[0]);
                        if line.len() >= lim {
                            hit_n = true;
                            break;
                        }
                    } else {
                        if byte[0] == delim {
                            saw_delim = true;
                            break;
                        }
                        line.push(byte[0]);
                        if let Some(lim) = max_n {
                            if line.len() >= lim {
                                hit_n = true;
                                break;
                            }
                        }
                    }
                }
            }
        }
    }

    if timed_out {
        assign_empty(state, &array_var, &vars);
        return 142;
    }

    if exact_n.is_none() && delim == b'\n' && line.last() == Some(&b'\r') {
        line.pop();
    }

    let mut text = String::from_utf8_lossy(&line).into_owned();
    if !raw_mode && exact_n.is_none() {
        let mut unescaped = String::with_capacity(text.len());
        let mut chars = text.chars();
        while let Some(c) = chars.next() {
            if c == '\\' {
                if let Some(next_c) = chars.next() {
                    unescaped.push(next_c);
                }
            } else {
                unescaped.push(c);
            }
        }
        text = unescaped;
    }

    let rc = if hit_eof && !saw_delim && !hit_n { 1 } else { 0 };

    // `-N COUNT`: assign raw characters with NO IFS trimming or splitting
    if exact_n.is_some() {
        if let Some(arr) = array_var {
            let v = if text.is_empty() {
                Vec::new()
            } else {
                vec![text]
            };
            let _ = state.set_var(&arr, VarVal::Array(v));
        } else if vars.is_empty() {
            let _ = state.set_var("REPLY", VarVal::Str(text));
        } else {
            let _ = state.set_var(&vars[0], VarVal::Str(text));
            for v in &vars[1..] {
                let _ = state.set_var(v, VarVal::Str(String::new()));
            }
        }
        return rc;
    }

    if let Some(arr) = array_var {
        let ifs = state.ifs();
        let parts: Vec<String> = text
            .split(|c: char| ifs.contains(c))
            .filter(|s| !s.is_empty())
            .map(|s| s.to_string())
            .collect();
        let _ = state.set_var(&arr, VarVal::Array(parts));
        return rc;
    }

    if vars.is_empty() {
        let _ = state.set_var("REPLY", VarVal::Str(text));
        return rc;
    }
    let ifs = state.ifs();
    if vars.len() == 1 {
        let trimmed = text.trim_matches(|c: char| ifs.contains(c)).to_string();
        let _ = state.set_var(&vars[0], VarVal::Str(trimmed));
        return rc;
    }
    let mut rem = text.trim_start_matches(|c: char| ifs.contains(c));
    for (idx, var) in vars.iter().enumerate() {
        if idx + 1 == vars.len() {
            let _ = state.set_var(
                var,
                VarVal::Str(rem.trim_end_matches(|c: char| ifs.contains(c)).to_string()),
            );
        } else if let Some(pos) = rem.find(|c: char| ifs.contains(c)) {
            let _ = state.set_var(var, VarVal::Str(rem[..pos].to_string()));
            rem = rem[pos..].trim_start_matches(|c: char| ifs.contains(c));
        } else {
            let _ = state.set_var(var, VarVal::Str(rem.to_string()));
            rem = "";
        }
    }
    rc
}

pub fn cmd_mapfile(args: &[String], state: &mut ShellState, io: &mut IoTable) -> i32 {
    let mut strip_nl = false;
    let mut max_lines: Option<usize> = None;
    let mut delim = b'\n';
    let mut fd: u32 = 0;
    let mut var = "MAPFILE".to_string();

    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        if a == "--" {
            if let Some(v) = args.get(i + 1) {
                var = v.clone();
            }
            break;
        } else if a == "-t" {
            strip_nl = true;
            i += 1;
        } else if a == "-n" || a.starts_with("-n") {
            let v = if a.len() > 2 {
                &a[2..]
            } else {
                i += 1;
                args.get(i).map(|s| s.as_str()).unwrap_or("0")
            };
            if let Ok(n) = v.parse::<usize>() {
                max_lines = if n == 0 { None } else { Some(n) };
            }
            i += 1;
        } else if a == "-d" || a.starts_with("-d") {
            let v = if a.len() > 2 {
                &a[2..]
            } else {
                i += 1;
                args.get(i).map(|s| s.as_str()).unwrap_or("\n")
            };
            delim = v.as_bytes().first().copied().unwrap_or(0);
            i += 1;
        } else if a == "-u" || a.starts_with("-u") {
            let v = if a.len() > 2 {
                &a[2..]
            } else {
                i += 1;
                args.get(i).map(|s| s.as_str()).unwrap_or("0")
            };
            if let Ok(f) = v.parse::<u32>() {
                fd = f;
            }
            i += 1;
        } else if !a.starts_with('-') {
            var = args[i].clone();
            i += 1;
        } else {
            i += 1;
        }
    }

    let Some(reader) = io.fd_in_mut(fd) else {
        let _ = state.set_var(&var, VarVal::Array(Vec::new()));
        return 1;
    };

    let mut lines = Vec::new();
    let mut buf = Vec::new();
    loop {
        if let Some(lim) = max_lines {
            if lines.len() >= lim {
                break;
            }
        }
        buf.clear();
        let (saw_delim, hit_eof) = reader.read_until_delim(delim, None, &mut buf);
        if !saw_delim && hit_eof && buf.is_empty() {
            break;
        }
        if !strip_nl && saw_delim {
            buf.push(delim);
        } else if strip_nl && delim == b'\n' && buf.last() == Some(&b'\r') {
            buf.pop();
        }
        lines.push(String::from_utf8_lossy(&buf).into_owned());
        if hit_eof {
            break;
        }
    }
    let _ = state.set_var(&var, VarVal::Array(lines));
    0
}

pub fn cmd_trap(args: &[String], state: &mut ShellState, io: &mut IoTable) -> i32 {
    if args.is_empty() || (args.len() == 1 && args[0] == "-p") {
        for (sig, cmd) in state.traps.iter() {
            let _ = writeln!(io.stdout, "trap -- '{cmd}' {sig}");
        }
        return 0;
    }
    if args.len() >= 2 {
        let action = &args[0];
        let traps = Arc::make_mut(&mut state.traps);
        for sig in &args[1..] {
            let s = sig.trim_start_matches("SIG").to_ascii_uppercase();
            if action == "-" || action.is_empty() {
                traps.remove(&s);
            } else {
                traps.insert(s, action.clone());
            }
        }
    }
    0
}

pub fn cmd_type(
    args: &[String],
    state: &ShellState,
    io: &mut IoTable,
    disp: &dyn CommandDispatcher,
) -> i32 {
    let mut status = 0;
    for a in args {
        if a.starts_with('-') {
            continue;
        }
        if state.funcs.contains_key(a) {
            let _ = writeln!(io.stdout, "{a} is a function");
        } else if disp.is_builtin(a) {
            let _ = writeln!(io.stdout, "{a} is a maxsh builtin");
        } else if let Some(p) = state.path_cache.resolve(a, &state.path_env()) {
            let _ = writeln!(io.stdout, "{a} is {}", to_posix_display(&p));
        } else {
            let _ = writeln!(io.stderr, "type: {a}: not found");
            status = 1;
        }
    }
    status
}

pub fn cmd_which(
    args: &[String],
    state: &ShellState,
    io: &mut IoTable,
    disp: &dyn CommandDispatcher,
) -> i32 {
    let mut status = 0;
    for a in args {
        if a.starts_with('-') {
            continue;
        }
        if let Some(p) = state.path_cache.resolve(a, &state.path_env()) {
            let _ = writeln!(io.stdout, "{}", to_posix_display(&p));
        } else if disp.is_builtin(a) {
            let _ = writeln!(io.stdout, "{a}: maxsh built-in command");
        } else {
            status = 1;
        }
    }
    status
}

pub fn cmd_command(
    _name: &str,
    args: &[String],
    state: &mut ShellState,
    io: &mut IoTable,
    cancel: &Arc<CancelToken>,
    disp: &dyn CommandDispatcher,
    ast_cache: &AstCache,
) -> FlowControl {
    let mut idx = 0;
    let mut query_v = false;
    while idx < args.len() {
        match args[idx].as_str() {
            "-v" | "-V" => {
                query_v = true;
                idx += 1;
            }
            "-p" => idx += 1,
            "--" => {
                idx += 1;
                break;
            }
            _ => break,
        }
    }
    if idx >= args.len() {
        return FlowControl::Normal(0);
    }
    if query_v {
        let mut st = 0;
        for a in &args[idx..] {
            if disp.is_builtin(a) {
                let _ = writeln!(io.stdout, "{a}");
            } else if let Some(p) = state.path_cache.resolve(a, &state.path_env()) {
                let _ = writeln!(io.stdout, "{}", to_posix_display(&p));
            } else {
                st = 1;
            }
        }
        return FlowControl::Normal(st);
    }
    let target = &args[idx];
    if disp.is_builtin(target) {
        return disp.run_builtin(target, &args[idx + 1..], state, io, cancel, ast_cache);
    }
    let mut ev = ShellEvaluator::new(disp);
    let quoted: Vec<String> = args[idx..]
        .iter()
        .map(|a| format!("'{}'", a.replace('\'', "'\\''")))
        .collect();
    let out = ev.eval_str(&quoted.join(" "), state, io, cancel);
    FlowControl::Normal(out.status)
}

pub fn cmd_misc(
    name: &str,
    args: &[String],
    state: &mut ShellState,
    io: &mut IoTable,
    cancel: &Arc<CancelToken>,
) -> i32 {
    match name {
        "alias" => {
            if args.is_empty() {
                for (k, v) in state.aliases.iter() {
                    let _ = writeln!(io.stdout, "alias {k}='{v}'");
                }
            } else {
                let map = Arc::make_mut(&mut state.aliases);
                for a in args {
                    if let Some((k, v)) = a.split_once('=') {
                        map.insert(k.to_string(), v.to_string());
                    }
                }
            }
            0
        }
        "unalias" => {
            let map = Arc::make_mut(&mut state.aliases);
            for a in args {
                if a == "-a" {
                    map.clear();
                } else {
                    map.remove(a);
                }
            }
            0
        }
        "hash" => {
            if args.iter().any(|a| a == "-r") {
                state.path_cache.clear();
            }
            0
        }
        "umask" => {
            if args.is_empty() {
                let _ = writeln!(io.stdout, "0022");
            }
            0
        }
        "times" => {
            let _ = writeln!(io.stdout, "0m0.000s 0m0.000s\n0m0.000s 0m0.000s");
            0
        }
        "wait" => {
            let mut last_code = 0i32;
            let children = {
                let mut g = state.bg_children.lock().unwrap_or_else(|e| e.into_inner());
                std::mem::take(&mut *g)
            };
            let mut iter = children.into_iter();
            while let Some(mut ch) = iter.next() {
                loop {
                    if cancel.is_cancelled() {
                        ch.kill_tree();
                        for mut rem in iter {
                            rem.kill_tree();
                        }
                        return cancel.reason().exit_code();
                    }
                    match ch.try_wait() {
                        Ok(Some(st)) => {
                            last_code = st.code().unwrap_or(1);
                            break;
                        }
                        Ok(None) => std::thread::sleep(Duration::from_millis(5)),
                        Err(_) => break,
                    }
                }
            }
            last_code
        }
        _ => 0,
    }
}

pub fn cmd_getopts(args: &[String], state: &mut ShellState, _io: &mut IoTable) -> i32 {
    if args.len() < 2 {
        return 1;
    }
    let optspec = &args[0];
    let varname = &args[1];
    let optind = state.get_var_int("OPTIND").max(1) as usize;
    let (cur, next_opt) = {
        let params = if args.len() > 2 {
            &args[2..]
        } else {
            &state.positional[..]
        };
        match params.get(optind - 1) {
            Some(c) => (c.clone(), params.get(optind).cloned()),
            None => {
                let _ = state.set_var(varname, VarVal::Str("?".into()));
                return 1;
            }
        }
    };
    if !cur.starts_with('-') || cur == "-" || cur == "--" {
        let _ = state.set_var(varname, VarVal::Str("?".into()));
        return 1;
    }
    let ch = cur.chars().nth(1).unwrap_or('?');
    let spec_bytes = optspec.as_bytes();
    if let Some(pos) = spec_bytes.iter().position(|&b| b == ch as u8) {
        let needs_arg = spec_bytes.get(pos + 1) == Some(&b':');
        let _ = state.set_var(varname, VarVal::Str(ch.to_string()));
        if needs_arg {
            if cur.len() > 2 {
                let _ = state.set_var("OPTARG", VarVal::Str(cur[2..].to_string()));
                let _ = state.set_var_int("OPTIND", (optind + 1) as i64);
            } else if let Some(val) = next_opt {
                let _ = state.set_var("OPTARG", VarVal::Str(val));
                let _ = state.set_var_int("OPTIND", (optind + 2) as i64);
            } else {
                let _ = state.set_var(varname, VarVal::Str(":".into()));
                let _ = state.set_var("OPTARG", VarVal::Str(ch.to_string()));
                let _ = state.set_var_int("OPTIND", (optind + 1) as i64);
            }
        } else {
            let _ = state.set_var_int("OPTIND", (optind + 1) as i64);
        }
        0
    } else {
        let _ = state.set_var(varname, VarVal::Str("?".into()));
        let _ = state.set_var("OPTARG", VarVal::Str(ch.to_string()));
        let _ = state.set_var_int("OPTIND", (optind + 1) as i64);
        0
    }
}

pub fn cmd_time(
    args: &[String],
    state: &mut ShellState,
    io: &mut IoTable,
    cancel: &Arc<CancelToken>,
    disp: &dyn CommandDispatcher,
    _ast_cache: &AstCache,
) -> FlowControl {
    let mut posix_fmt = false;
    let mut idx = 0usize;
    while idx < args.len() {
        if args[idx] == "-p" {
            posix_fmt = true;
            idx += 1;
        } else if args[idx] == "--" {
            idx += 1;
            break;
        } else {
            break;
        }
    }
    let cmd_args = &args[idx..];
    let t0 = Instant::now();
    let status = if cmd_args.is_empty() {
        0
    } else {
        let quoted: Vec<String> = cmd_args
            .iter()
            .map(|a| format!("'{}'", a.replace('\'', "'\\''")))
            .collect();
        let mut ev = ShellEvaluator::new(disp);
        ev.eval_str(&quoted.join(" "), state, io, cancel).status
    };
    let el = t0.elapsed();
    let secs = el.as_secs_f64();
    if posix_fmt {
        let _ = writeln!(io.stderr, "real {:.2}\nuser 0.00\nsys 0.00", secs);
    } else {
        let mins = (secs / 60.0).floor() as u64;
        let rem = secs - (mins as f64) * 60.0;
        let _ = writeln!(
            io.stderr,
            "\nreal\t{}m{:.3}s\nuser\t0m0.000s\nsys\t0m0.000s",
            mins, rem
        );
    }
    FlowControl::Normal(status)
}

/// In-process `sh` / `bash` self-invocation so `sh -c ...`, `bash -c ... arg0 arg1`,
/// `sh script.sh arg1`, and `echo pipe | sh -c 'read v; ...'` always run via `maxsh`
/// itself without needing an external `sh.exe`/`bash.exe` (critical inside Windows Sandbox).
pub fn cmd_subshell_interp(
    name: &str,
    args: &[String],
    state: &mut ShellState,
    io: &mut IoTable,
    cancel: &Arc<CancelToken>,
    disp: &dyn CommandDispatcher,
    _ast_cache: &AstCache,
) -> FlowControl {
    let mut sub = state.fork_subshell();
    sub.opts.posix = name == "sh";
    sub.arg0 = name.to_string();
    sub.positional.clear();

    let mut i = 0usize;
    let mut cmd_str: Option<String> = None;
    let mut read_stdin = false;
    while i < args.len() {
        let a = args[i].as_str();
        if a == "--" {
            i += 1;
            break;
        } else if a == "-c" {
            if let Some(c) = args.get(i + 1) {
                cmd_str = Some(c.clone());
                i += 2;
                if let Some(a0) = args.get(i) {
                    sub.arg0 = a0.clone();
                    sub.positional = args[i + 1..].to_vec();
                }
            } else {
                let _ = writeln!(io.stderr, "{name}: -c: option requires an argument");
                return FlowControl::Normal(2);
            }
            break;
        } else if a == "-s" {
            read_stdin = true;
            i += 1;
        } else if a == "-o" {
            if let Some(opt) = args.get(i + 1) {
                match opt.as_str() {
                    "pipefail" => sub.opts.pipefail = true,
                    "errexit" => sub.opts.errexit = true,
                    "nounset" => sub.opts.nounset = true,
                    "noglob" => sub.opts.noglob = true,
                    "xtrace" => sub.opts.xtrace = true,
                    "posix" => sub.opts.posix = true,
                    _ => {}
                }
            }
            i += 2;
        } else if a.starts_with('-') && a.len() > 1 {
            for b in a[1..].bytes() {
                match b {
                    b'e' => sub.opts.errexit = true,
                    b'u' => sub.opts.nounset = true,
                    b'f' => sub.opts.noglob = true,
                    b'x' => sub.opts.xtrace = true,
                    b's' => read_stdin = true,
                    _ => {}
                }
            }
            i += 1;
        } else {
            break;
        }
    }

    let script = if let Some(c) = cmd_str {
        c
    } else if !read_stdin && i < args.len() {
        let script_path = resolve_path(&sub.cwd, &args[i]);
        sub.arg0 = args[i].clone();
        sub.positional = args[i + 1..].to_vec();
        match std::fs::read_to_string(&script_path) {
            Ok(s) => s,
            Err(e) => {
                let _ = writeln!(io.stderr, "{name}: {}: {e}", args[i]);
                return FlowControl::Normal(127);
            }
        }
    } else {
        if i < args.len() {
            sub.positional = args[i..].to_vec();
        }
        match io.stdin.read_all_slab() {
            Ok(slab) => String::from_utf8_lossy(slab.as_slice()).into_owned(),
            Err(_) => return FlowControl::Normal(0),
        }
    };

    let mut ev = ShellEvaluator::new(disp);
    let out = ev.eval_str(&script, &mut sub, io, cancel);
    FlowControl::Normal(out.status)
}
