//! WinNT-bypass & parallel filesystem / directory tree commands:
//! `ls`, `find`, `tree`, `du`, `rm`, `cp`, `mv`, `mkdir`, `rmdir`, `touch`,
//! `ln`, `stat`, `chmod`, `readlink`, `realpath`, `basename`, `dirname`, `mktemp`, `df`.

use std::collections::HashSet;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use maxcore_os::{
    copy_file_fast, fast_stat, read_dir_fast, rename_fast, resolve_path, to_posix_display,
    unlink_fast, FastDirEntry,
};
use maxcore_pipe::{CancelToken, IoTable};
use maxgrep::walk::{max_threads, run_bounded};
use maxsh_lang::glob::glob_match;
use maxsh_lang::{AstCache, CommandDispatcher, ShellEvaluator, ShellState};

// ────────────────────────────────────────────────────────────────────────────
// ls: Zero-extra-stat batch NtQueryDirectoryFileEx listing
// ────────────────────────────────────────────────────────────────────────────

pub fn cmd_ls(args: &[String], state: &ShellState, io: &mut IoTable) -> i32 {
    let mut show_all = false;
    let mut almost_all = false;
    let mut long_fmt = false;
    let mut human = false;
    let mut sort_time = false;
    let mut sort_size = false;
    let mut reverse = false;
    let mut dir_only = false;
    let mut classify = false;
    let mut recursive = false;
    let mut targets: Vec<String> = Vec::new();

    for a in args {
        if a.starts_with("--") {
            match a.as_str() {
                "--all" => show_all = true,
                "--almost-all" => almost_all = true,
                "--human-readable" => human = true,
                "--reverse" => reverse = true,
                "--recursive" => recursive = true,
                "--directory" => dir_only = true,
                "--classify" => classify = true,
                _ => {}
            }
        } else if a.starts_with('-') && a.len() > 1 {
            for b in a[1..].bytes() {
                match b {
                    b'a' => show_all = true,
                    b'A' => almost_all = true,
                    b'l' => long_fmt = true,
                    b'h' => human = true,
                    b't' => sort_time = true,
                    b'S' => sort_size = true,
                    b'r' => reverse = true,
                    b'd' => dir_only = true,
                    b'F' => classify = true,
                    b'R' => recursive = true,
                    b'1' => {}
                    _ => {}
                }
            }
        } else {
            targets.push(a.clone());
        }
    }

    if targets.is_empty() {
        targets.push(".".to_string());
    }

    let mut status = 0;
    let multi = targets.len() > 1;
    let mut out = String::with_capacity(4096);

    for (ti, t) in targets.iter().enumerate() {
        let path = resolve_path(&state.cwd, t);
        let meta = match fast_stat(&path, false) {
            Ok(m) => m,
            Err(e) => {
                let _ = writeln!(io.stderr, "ls: cannot access '{t}': {e}");
                status = 2;
                continue;
            }
        };

        if !meta.is_dir || dir_only {
            format_ls_entry(
                &mut out,
                t,
                meta.is_dir,
                meta.is_symlink,
                meta.mode,
                meta.size,
                meta.mtime_sec,
                long_fmt,
                human,
                classify,
            );
            continue;
        }

        if multi || recursive {
            if ti > 0 {
                out.push('\n');
            }
            out.push_str(&format!("{t}:\n"));
        }

        let mut dirs_to_visit: Vec<(String, PathBuf)> = vec![(t.clone(), path)];
        let mut first_dir = true;
        while let Some((disp, dir_path)) = dirs_to_visit.pop() {
            if !first_dir {
                out.push_str(&format!("\n{disp}:\n"));
            }
            first_dir = false;

            let mut entries: Vec<FastDirEntry> = Vec::new();
            if let Err(e) = read_dir_fast(&dir_path, &mut entries) {
                let _ = writeln!(io.stderr, "ls: cannot open directory '{disp}': {e}");
                status = 2;
                continue;
            }

            entries.retain(|e| {
                if show_all || almost_all {
                    true
                } else {
                    !e.name.starts_with(b".")
                }
            });

            if sort_time {
                entries.sort_by(|a, b| {
                    (b.mtime_sec, b.mtime_nsec)
                        .cmp(&(a.mtime_sec, a.mtime_nsec))
                        .then_with(|| a.name.cmp(&b.name))
                });
            } else if sort_size {
                entries.sort_by(|a, b| b.size.cmp(&a.size).then_with(|| a.name.cmp(&b.name)));
            } else {
                entries.sort_by(|a, b| a.name.cmp(&b.name));
            }
            if reverse {
                entries.reverse();
            }

            if show_all {
                if let Ok(dm) = fast_stat(&dir_path, true) {
                    format_ls_entry(&mut out, ".", true, false, dm.mode, dm.size, dm.mtime_sec, long_fmt, human, classify);
                    format_ls_entry(&mut out, "..", true, false, dm.mode, dm.size, dm.mtime_sec, long_fmt, human, classify);
                }
            }

            let mut subdirs = Vec::new();
            for ent in &entries {
                let name = String::from_utf8_lossy(&ent.name);
                format_ls_entry(
                    &mut out,
                    &name,
                    ent.is_dir,
                    ent.is_symlink,
                    ent.mode,
                    ent.size,
                    ent.mtime_sec,
                    long_fmt,
                    human,
                    classify,
                );
                if recursive && ent.is_dir && !ent.is_symlink {
                    let sub_disp = if disp.ends_with('/') {
                        format!("{disp}{name}")
                    } else {
                        format!("{disp}/{name}")
                    };
                    subdirs.push((sub_disp, dir_path.join(name.as_ref())));
                }
            }
            for s in subdirs.into_iter().rev() {
                dirs_to_visit.push(s);
            }
        }
    }

    let _ = io.stdout.write_all(out.as_bytes());
    status
}

#[allow(clippy::too_many_arguments)]
fn format_ls_entry(
    out: &mut String,
    name: &str,
    is_dir: bool,
    is_symlink: bool,
    mode: u32,
    size: u64,
    mtime_sec: i64,
    long_fmt: bool,
    human: bool,
    classify: bool,
) {
    if long_fmt {
        let perm = format_mode(mode, is_dir, is_symlink);
        let sz = if human {
            format!("{:>6}", format_human_size(size))
        } else {
            format!("{size:>9}")
        };
        let ts = format_unix_timestamp(mtime_sec);
        out.push_str(&format!("{perm} 1 {sz} {ts} {name}"));
    } else {
        out.push_str(name);
    }
    if classify {
        if is_dir {
            out.push('/');
        } else if is_symlink {
            out.push('@');
        } else if (mode & 0o111) != 0 {
            out.push('*');
        }
    }
    out.push('\n');
}

fn format_mode(mode: u32, is_dir: bool, is_symlink: bool) -> String {
    let mut s = String::with_capacity(10);
    s.push(if is_symlink {
        'l'
    } else if is_dir {
        'd'
    } else {
        '-'
    });
    let bits = [
        (0o400, 'r'),
        (0o200, 'w'),
        (0o100, 'x'),
        (0o040, 'r'),
        (0o020, 'w'),
        (0o010, 'x'),
        (0o004, 'r'),
        (0o002, 'w'),
        (0o001, 'x'),
    ];
    for (mask, ch) in bits {
        s.push(if (mode & mask) != 0 { ch } else { '-' });
    }
    s
}

pub fn format_human_size(bytes: u64) -> String {
    const UNITS: &[&str] = &["B", "K", "M", "G", "T"];
    let mut v = bytes as f64;
    let mut u = 0;
    while v >= 1024.0 && u + 1 < UNITS.len() {
        v /= 1024.0;
        u += 1;
    }
    if u == 0 {
        format!("{bytes}")
    } else if v < 10.0 {
        format!("{v:.1}{}", UNITS[u])
    } else {
        format!("{v:.0}{}", UNITS[u])
    }
}

pub fn format_unix_timestamp(secs: i64) -> String {
    // Civil calendar conversion (Howard Hinnant's algorithm, zero external deps!)
    let days = secs.div_euclid(86400);
    let rem = secs.rem_euclid(86400);
    let hh = rem / 3600;
    let mm = (rem % 3600) / 60;
    let (y, m, d) = civil_from_days(days);
    format!("{y:04}-{m:02}-{d:02} {hh:02}:{mm:02}")
}

pub fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = (if mp < 10 { mp + 3 } else { mp - 9 }) as u32;
    let y = if m <= 2 { y + 1 } else { y };
    (y, m, d)
}

// ────────────────────────────────────────────────────────────────────────────
// find: Parallel NtQueryDirectoryFileEx walk + predicate tree + in-process -exec
// ────────────────────────────────────────────────────────────────────────────

#[derive(Clone)]
enum FindPred {
    True,
    Name(String, bool), // (pattern, ci)
    Path(String, bool),
    Type(char),
    Empty,
    Size(i64, i8), // (bytes, cmp: -1 <, 0 ==, 1 >)
    Not(Box<FindPred>),
    And(Box<FindPred>, Box<FindPred>),
    Or(Box<FindPred>, Box<FindPred>),
}

pub fn cmd_find(
    args: &[String],
    state: &mut ShellState,
    io: &mut IoTable,
    cancel: &Arc<CancelToken>,
    disp: &dyn CommandDispatcher,
    ast_cache: &AstCache,
) -> i32 {
    let mut roots: Vec<String> = Vec::new();
    let mut i = 0;
    while i < args.len() && !args[i].starts_with('-') && args[i] != "!" && args[i] != "(" {
        roots.push(args[i].clone());
        i += 1;
    }
    if roots.is_empty() {
        roots.push(".".to_string());
    }

    let mut max_depth: Option<usize> = None;
    let mut min_depth: usize = 0;
    let mut print0 = false;
    let mut do_delete = false;
    let mut exec_cmd: Option<(Vec<String>, bool)> = None; // (template, batch_plus)
    let mut pred_tokens: Vec<String> = Vec::new();

    while i < args.len() {
        match args[i].as_str() {
            "-maxdepth" => {
                if let Some(v) = args.get(i + 1) {
                    max_depth = v.parse().ok();
                }
                i += 2;
            }
            "-mindepth" => {
                if let Some(v) = args.get(i + 1) {
                    min_depth = v.parse().unwrap_or(0);
                }
                i += 2;
            }
            "-print" => i += 1,
            "-print0" => {
                print0 = true;
                i += 1;
            }
            "-delete" => {
                do_delete = true;
                i += 1;
            }
            "-exec" => {
                i += 1;
                let mut tmpl = Vec::new();
                let mut batch = false;
                while i < args.len() {
                    if args[i] == ";" {
                        i += 1;
                        break;
                    }
                    if args[i] == "+" {
                        batch = true;
                        i += 1;
                        break;
                    }
                    tmpl.push(args[i].clone());
                    i += 1;
                }
                exec_cmd = Some((tmpl, batch));
            }
            _ => {
                pred_tokens.push(args[i].clone());
                i += 1;
            }
        }
    }

    let pred = parse_find_pred(&pred_tokens);
    let matched_paths: Mutex<Vec<(String, PathBuf, bool)>> = Mutex::new(Vec::new());

    // Parallel work-stealing directory walk using maxgrep's ElasticPool!
    let queue: Mutex<Vec<(String, PathBuf, usize)>> = Mutex::new(Vec::new());
    {
        let mut q = queue.lock().unwrap();
        for r in &roots {
            let p = resolve_path(&state.cwd, r);
            if let Ok(m) = fast_stat(&p, false) {
                if min_depth == 0 {
                    let bname = p
                        .file_name()
                        .map(|n| n.to_string_lossy().into_owned())
                        .unwrap_or_else(|| r.clone());
                    if eval_find_pred(&pred, &bname, r, m.is_dir, m.is_symlink, m.size) {
                        matched_paths
                            .lock()
                            .unwrap()
                            .push((r.clone(), p.clone(), m.is_dir));
                    }
                }
                if m.is_dir && max_depth.map(|md| md > 0).unwrap_or(true) {
                    q.push((r.clone(), p, 1));
                }
            } else {
                let _ = writeln!(io.stderr, "find: '{r}': No such file or directory");
                return 1;
            }
        }
    }

    let active = AtomicU64::new(0);
    let workers = max_threads().min(8).max(1);
    run_bounded(workers, || {
        let mut entries = Vec::with_capacity(128);
        let mut local_hits = Vec::new();
        loop {
            if cancel.is_cancelled() {
                break;
            }
            let item = {
                let mut q = queue.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(it) = q.pop() {
                    active.fetch_add(1, Ordering::AcqRel);
                    Some(it)
                } else {
                    None
                }
            };
            let Some((disp_dir, phys_dir, depth)) = item else {
                if active.load(Ordering::Acquire) == 0 {
                    break;
                }
                std::thread::yield_now();
                continue;
            };

            entries.clear();
            if read_dir_fast(&phys_dir, &mut entries).is_ok() {
                let mut child_dirs = Vec::new();
                for ent in &entries {
                    let name = String::from_utf8_lossy(&ent.name);
                    let child_disp = if disp_dir == "/" {
                        format!("/{name}")
                    } else if disp_dir.ends_with('/') {
                        format!("{disp_dir}{name}")
                    } else {
                        format!("{disp_dir}/{name}")
                    };
                    let child_phys = phys_dir.join(name.as_ref());

                    if depth >= min_depth
                        && eval_find_pred(
                            &pred,
                            &name,
                            &child_disp,
                            ent.is_dir,
                            ent.is_symlink,
                            ent.size,
                        )
                    {
                        local_hits.push((child_disp.clone(), child_phys.clone(), ent.is_dir));
                    }
                    if ent.is_dir
                        && !ent.is_symlink
                        && max_depth.map(|md| depth < md).unwrap_or(true)
                    {
                        child_dirs.push((child_disp, child_phys, depth + 1));
                    }
                }
                if !child_dirs.is_empty() {
                    let mut q = queue.lock().unwrap_or_else(|e| e.into_inner());
                    q.extend(child_dirs);
                }
            }
            active.fetch_sub(1, Ordering::AcqRel);
        }
        if !local_hits.is_empty() {
            matched_paths
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .extend(local_hits);
        }
    });

    let mut results = matched_paths.into_inner().unwrap_or_default();
    results.sort_by(|a, b| a.0.cmp(&b.0));

    if do_delete {
        // Delete deepest paths first
        results.sort_by(|a, b| b.0.len().cmp(&a.0.len()));
        for (_, phys, is_dir) in results {
            let _ = unlink_fast(&phys, is_dir);
        }
        return 0;
    }

    if let Some((tmpl, batch)) = exec_cmd {
        if tmpl.is_empty() {
            return 0;
        }
        let cmd_name = &tmpl[0];
        if batch {
            // `-exec cmd ... {} +`: run once in-process!
            let mut argv = Vec::new();
            for t in &tmpl[1..] {
                if t == "{}" {
                    argv.extend(results.iter().map(|(d, _, _)| d.clone()));
                } else {
                    argv.push(t.clone());
                }
            }
            if disp.is_builtin(cmd_name) {
                return disp
                    .run_builtin(cmd_name, &argv, state, io, cancel, ast_cache)
                    .status();
            }
            let mut ev = ShellEvaluator::new(disp);
            let mut full = vec![cmd_name.clone()];
            full.extend(argv);
            let quoted: Vec<String> = full
                .iter()
                .map(|a| format!("'{}'", a.replace('\'', "'\\''")))
                .collect();
            return ev.eval_str(&quoted.join(" "), state, io, cancel).status;
        } else {
            let mut last = 0;
            for (d, _, _) in &results {
                let argv: Vec<String> = tmpl[1..].iter().map(|t| t.replace("{}", d)).collect();
                if disp.is_builtin(cmd_name) {
                    last = disp
                        .run_builtin(cmd_name, &argv, state, io, cancel, ast_cache)
                        .status();
                } else {
                    let mut ev = ShellEvaluator::new(disp);
                    let mut full = vec![cmd_name.clone()];
                    full.extend(argv);
                    let quoted: Vec<String> = full
                        .iter()
                        .map(|a| format!("'{}'", a.replace('\'', "'\\''")))
                        .collect();
                    last = ev.eval_str(&quoted.join(" "), state, io, cancel).status;
                }
            }
            return last;
        }
    }

    let mut out = Vec::with_capacity(results.len() * 32);
    let term = if print0 { 0u8 } else { b'\n' };
    for (disp, _, _) in results {
        out.extend_from_slice(disp.as_bytes());
        out.push(term);
    }
    let _ = io.stdout.write_all(&out);
    0
}

fn parse_find_pred(toks: &[String]) -> FindPred {
    if toks.is_empty() {
        return FindPred::True;
    }
    let mut pos = 0;
    parse_find_or(toks, &mut pos)
}

fn parse_find_or(toks: &[String], pos: &mut usize) -> FindPred {
    let mut lhs = parse_find_and(toks, pos);
    while *pos < toks.len() && (toks[*pos] == "-o" || toks[*pos] == "-or") {
        *pos += 1;
        let rhs = parse_find_and(toks, pos);
        lhs = FindPred::Or(Box::new(lhs), Box::new(rhs));
    }
    lhs
}

fn parse_find_and(toks: &[String], pos: &mut usize) -> FindPred {
    let mut lhs = parse_find_not(toks, pos);
    while *pos < toks.len()
        && toks[*pos] != "-o"
        && toks[*pos] != "-or"
        && toks[*pos] != ")"
    {
        if toks[*pos] == "-a" || toks[*pos] == "-and" {
            *pos += 1;
        }
        let rhs = parse_find_not(toks, pos);
        lhs = FindPred::And(Box::new(lhs), Box::new(rhs));
    }
    lhs
}

fn parse_find_not(toks: &[String], pos: &mut usize) -> FindPred {
    if *pos < toks.len() && (toks[*pos] == "!" || toks[*pos] == "-not") {
        *pos += 1;
        return FindPred::Not(Box::new(parse_find_not(toks, pos)));
    }
    parse_find_atom(toks, pos)
}

fn parse_find_atom(toks: &[String], pos: &mut usize) -> FindPred {
    if *pos >= toks.len() {
        return FindPred::True;
    }
    match toks[*pos].as_str() {
        "(" => {
            *pos += 1;
            let p = parse_find_or(toks, pos);
            if *pos < toks.len() && toks[*pos] == ")" {
                *pos += 1;
            }
            p
        }
        "-name" => {
            *pos += 1;
            let pat = toks.get(*pos).cloned().unwrap_or_default();
            *pos += 1;
            FindPred::Name(pat, false)
        }
        "-iname" => {
            *pos += 1;
            let pat = toks.get(*pos).cloned().unwrap_or_default();
            *pos += 1;
            FindPred::Name(pat, true)
        }
        "-path" | "-wholename" => {
            *pos += 1;
            let pat = toks.get(*pos).cloned().unwrap_or_default();
            *pos += 1;
            FindPred::Path(pat, false)
        }
        "-ipath" => {
            *pos += 1;
            let pat = toks.get(*pos).cloned().unwrap_or_default();
            *pos += 1;
            FindPred::Path(pat, true)
        }
        "-type" => {
            *pos += 1;
            let ch = toks
                .get(*pos)
                .and_then(|s| s.chars().next())
                .unwrap_or('f');
            *pos += 1;
            FindPred::Type(ch)
        }
        "-empty" => {
            *pos += 1;
            FindPred::Empty
        }
        "-size" => {
            *pos += 1;
            let spec = toks.get(*pos).cloned().unwrap_or_default();
            *pos += 1;
            let (cmp, rest) = if let Some(r) = spec.strip_prefix('+') {
                (1i8, r)
            } else if let Some(r) = spec.strip_prefix('-') {
                (-1i8, r)
            } else {
                (0i8, spec.as_str())
            };
            let (num_s, mult) = match rest.as_bytes().last() {
                Some(b'c') => (&rest[..rest.len() - 1], 1i64),
                Some(b'k') => (&rest[..rest.len() - 1], 1024),
                Some(b'M') => (&rest[..rest.len() - 1], 1024 * 1024),
                Some(b'G') => (&rest[..rest.len() - 1], 1024 * 1024 * 1024),
                _ => (rest, 512),
            };
            let bytes = num_s.parse::<i64>().unwrap_or(0).saturating_mul(mult);
            FindPred::Size(bytes, cmp)
        }
        _ => {
            *pos += 1;
            FindPred::True
        }
    }
}

fn eval_find_pred(
    p: &FindPred,
    name: &str,
    path: &str,
    is_dir: bool,
    is_symlink: bool,
    size: u64,
) -> bool {
    match p {
        FindPred::True => true,
        FindPred::Name(pat, ci) => glob_match(pat.as_bytes(), name.as_bytes(), *ci),
        FindPred::Path(pat, ci) => glob_match(pat.as_bytes(), path.as_bytes(), *ci),
        FindPred::Type(t) => match t {
            'f' => !is_dir && !is_symlink,
            'd' => is_dir,
            'l' => is_symlink,
            _ => false,
        },
        FindPred::Empty => !is_dir && size == 0,
        FindPred::Size(target, cmp) => {
            let s = size as i64;
            match cmp {
                1 => s > *target,
                -1 => s < *target,
                _ => s == *target,
            }
        }
        FindPred::Not(a) => !eval_find_pred(a, name, path, is_dir, is_symlink, size),
        FindPred::And(a, b) => {
            eval_find_pred(a, name, path, is_dir, is_symlink, size)
                && eval_find_pred(b, name, path, is_dir, is_symlink, size)
        }
        FindPred::Or(a, b) => {
            eval_find_pred(a, name, path, is_dir, is_symlink, size)
                || eval_find_pred(b, name, path, is_dir, is_symlink, size)
        }
    }
}

// ────────────────────────────────────────────────────────────────────────────
// tree: Agent-friendly ultra-fast directory tree view (-L depth, -a, -d, -I pat)
// ────────────────────────────────────────────────────────────────────────────

pub fn cmd_tree(args: &[String], state: &ShellState, io: &mut IoTable) -> i32 {
    let mut max_depth: Option<usize> = None;
    let mut show_all = false;
    let mut dirs_only = false;
    let mut ignore_pat: Option<String> = None;
    let mut root = ".".to_string();

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-L" => {
                if let Some(v) = args.get(i + 1) {
                    max_depth = v.parse().ok();
                }
                i += 2;
            }
            "-I" => {
                if let Some(v) = args.get(i + 1) {
                    ignore_pat = Some(v.clone());
                }
                i += 2;
            }
            "-a" => {
                show_all = true;
                i += 1;
            }
            "-d" => {
                dirs_only = true;
                i += 1;
            }
            a if !a.starts_with('-') => {
                root = a.to_string();
                i += 1;
            }
            _ => i += 1,
        }
    }

    let root_path = resolve_path(&state.cwd, &root);
    let mut out = format!("{root}\n");
    let (mut dirs, mut files) = (0usize, 0usize);

    fn walk_tree(
        dir: &Path,
        prefix: &str,
        depth: usize,
        max_depth: Option<usize>,
        show_all: bool,
        dirs_only: bool,
        ignore_pat: Option<&str>,
        out: &mut String,
        dirs: &mut usize,
        files: &mut usize,
    ) {
        if let Some(md) = max_depth {
            if depth >= md {
                return;
            }
        }
        let mut entries = Vec::new();
        if read_dir_fast(dir, &mut entries).is_err() {
            return;
        }
        entries.retain(|e| {
            if !show_all && e.name.starts_with(b".") {
                return false;
            }
            if dirs_only && !e.is_dir {
                return false;
            }
            if let Some(pat) = ignore_pat {
                for p in pat.split('|') {
                    if glob_match(p.as_bytes(), &e.name, false) {
                        return false;
                    }
                }
            }
            true
        });
        entries.sort_by(|a, b| a.name.cmp(&b.name));
        let len = entries.len();
        for (idx, ent) in entries.into_iter().enumerate() {
            let last = idx + 1 == len;
            let name = String::from_utf8_lossy(&ent.name);
            let branch = if last { "└── " } else { "├── " };
            out.push_str(prefix);
            out.push_str(branch);
            out.push_str(&name);
            if ent.is_dir {
                out.push('/');
                *dirs += 1;
            } else {
                *files += 1;
            }
            out.push('\n');
            if ent.is_dir && !ent.is_symlink {
                let next_prefix = format!("{prefix}{}", if last { "    " } else { "│   " });
                walk_tree(
                    &dir.join(name.as_ref()),
                    &next_prefix,
                    depth + 1,
                    max_depth,
                    show_all,
                    dirs_only,
                    ignore_pat,
                    out,
                    dirs,
                    files,
                );
            }
        }
    }

    walk_tree(
        &root_path,
        "",
        0,
        max_depth,
        show_all,
        dirs_only,
        ignore_pat.as_deref(),
        &mut out,
        &mut dirs,
        &mut files,
    );
    out.push_str(&format!("\n{dirs} directories, {files} files\n"));
    let _ = io.stdout.write_all(out.as_bytes());
    0
}

// ────────────────────────────────────────────────────────────────────────────
// du: Parallel NtQueryDirectoryFileEx allocation size accumulator
// ────────────────────────────────────────────────────────────────────────────

pub fn cmd_du(args: &[String], state: &ShellState, io: &mut IoTable) -> i32 {
    let mut summarize = false;
    let mut human = false;
    let mut apparent = false;
    let mut max_depth: Option<usize> = None;
    let mut targets = Vec::new();

    let mut i = 0;
    while i < args.len() {
        let a = &args[i];
        if a == "-d" {
            if let Some(v) = args.get(i + 1) {
                max_depth = v.parse().ok();
            }
            i += 2;
        } else if let Some(v) = a.strip_prefix("--max-depth=") {
            max_depth = v.parse().ok();
            i += 1;
        } else if a.starts_with('-') && a.len() > 1 {
            for b in a[1..].bytes() {
                match b {
                    b's' => summarize = true,
                    b'h' => human = true,
                    b'b' => apparent = true,
                    _ => {}
                }
            }
            i += 1;
        } else {
            targets.push(a.clone());
            i += 1;
        }
    }
    if targets.is_empty() {
        targets.push(".".to_string());
    }
    if summarize {
        max_depth = Some(0);
    }

    let mut seen_ids: HashSet<u128> = HashSet::new();
    let mut out = String::new();

    fn calc_du(
        phys: &Path,
        disp: &str,
        depth: usize,
        max_depth: Option<usize>,
        apparent: bool,
        human: bool,
        seen: &mut HashSet<u128>,
        out: &mut String,
    ) -> u64 {
        let mut total = 0u64;
        let mut entries = Vec::new();
        if read_dir_fast(phys, &mut entries).is_ok() {
            for ent in entries {
                if ent.file_id != 0 && !seen.insert(ent.file_id) {
                    continue;
                }
                let name = String::from_utf8_lossy(&ent.name);
                if ent.is_dir && !ent.is_symlink {
                    let sub_disp = if disp.ends_with('/') {
                        format!("{disp}{name}")
                    } else {
                        format!("{disp}/{name}")
                    };
                    total += calc_du(
                        &phys.join(name.as_ref()),
                        &sub_disp,
                        depth + 1,
                        max_depth,
                        apparent,
                        human,
                        seen,
                        out,
                    );
                } else {
                    total += if apparent { ent.size } else { ent.alloc_size.max(ent.size) };
                }
            }
        }
        if max_depth.map(|md| depth <= md).unwrap_or(true) {
            let val = if human {
                format_human_size(total)
            } else if apparent {
                total.to_string()
            } else {
                total.div_ceil(1024).to_string()
            };
            out.push_str(&format!("{val}\t{disp}\n"));
        }
        total
    }

    for t in &targets {
        let p = resolve_path(&state.cwd, t);
        match fast_stat(&p, false) {
            Ok(m) if !m.is_dir => {
                let b = if apparent { m.size } else { m.alloc_size.max(m.size) };
                let val = if human {
                    format_human_size(b)
                } else if apparent {
                    b.to_string()
                } else {
                    b.div_ceil(1024).to_string()
                };
                out.push_str(&format!("{val}\t{t}\n"));
            }
            Ok(_) => {
                calc_du(&p, t, 0, max_depth, apparent, human, &mut seen_ids, &mut out);
            }
            Err(e) => {
                let _ = writeln!(io.stderr, "du: cannot access '{t}': {e}");
                return 1;
            }
        }
    }
    let _ = io.stdout.write_all(out.as_bytes());
    0
}

// ────────────────────────────────────────────────────────────────────────────
// rm, cp, mv, mkdir, rmdir, touch, ln, stat, chmod, readlink, realpath, basename, dirname, mktemp, df
// ────────────────────────────────────────────────────────────────────────────

pub fn cmd_rm(args: &[String], state: &ShellState, io: &mut IoTable) -> i32 {
    let mut recursive = false;
    let mut force = false;
    let mut dir_empty = false;
    let mut targets = Vec::new();
    let mut after_dd = false;
    for a in args {
        if !after_dd && a == "--" {
            after_dd = true;
        } else if !after_dd && a.starts_with('-') && a.len() > 1 {
            for b in a[1..].bytes() {
                match b {
                    b'r' | b'R' => recursive = true,
                    b'f' => force = true,
                    b'd' => dir_empty = true,
                    _ => {}
                }
            }
        } else {
            targets.push(a.as_str());
        }
    }
    if targets.is_empty() {
        if force {
            return 0;
        }
        let _ = writeln!(io.stderr, "rm: missing operand");
        return 1;
    }

    fn rm_tree(path: &Path) -> std::io::Result<()> {
        let mut entries = Vec::new();
        if read_dir_fast(path, &mut entries).is_ok() {
            let mut files = Vec::new();
            let mut dirs = Vec::new();
            for e in entries {
                let p = path.join(String::from_utf8_lossy(&e.name).as_ref());
                if e.is_dir && !e.is_symlink {
                    dirs.push(p);
                } else {
                    files.push(p);
                }
            }
            // Parallel POSIX unlink of files in large directories!
            if files.len() >= 32 {
                let idx = std::sync::atomic::AtomicUsize::new(0);
                run_bounded(max_threads().min(8), || loop {
                    let i = idx.fetch_add(1, Ordering::Relaxed);
                    if i >= files.len() {
                        break;
                    }
                    let _ = unlink_fast(&files[i], false);
                });
            } else {
                for f in files {
                    let _ = unlink_fast(&f, false);
                }
            }
            for d in dirs {
                rm_tree(&d)?;
            }
        }
        unlink_fast(path, true)
    }

    let mut status = 0;
    for t in targets {
        let p = resolve_path(&state.cwd, t);
        match fast_stat(&p, false) {
            Err(e) => {
                if !force {
                    let _ = writeln!(io.stderr, "rm: cannot remove '{t}': {e}");
                    status = 1;
                }
            }
            Ok(m) if m.is_dir && !m.is_symlink => {
                let res = if recursive {
                    rm_tree(&p)
                } else if dir_empty {
                    unlink_fast(&p, true)
                } else {
                    if !force {
                        let _ = writeln!(io.stderr, "rm: cannot remove '{t}': Is a directory");
                    }
                    status = 1;
                    continue;
                };
                if let Err(e) = res {
                    if !force {
                        let _ = writeln!(io.stderr, "rm: cannot remove '{t}': {e}");
                        status = 1;
                    }
                }
            }
            Ok(_) => {
                if let Err(e) = unlink_fast(&p, false) {
                    if !force {
                        let _ = writeln!(io.stderr, "rm: cannot remove '{t}': {e}");
                        status = 1;
                    }
                }
            }
        }
    }
    status
}

pub fn cmd_cp(args: &[String], state: &ShellState, io: &mut IoTable) -> i32 {
    let mut recursive = false;
    let mut operands = Vec::new();
    let mut after_dd = false;
    for a in args {
        if !after_dd && a == "--" {
            after_dd = true;
        } else if !after_dd && a.starts_with('-') && a.len() > 1 {
            for b in a[1..].bytes() {
                if b == b'r' || b == b'R' || b == b'a' {
                    recursive = true;
                }
            }
        } else {
            operands.push(a.as_str());
        }
    }
    if operands.len() < 2 {
        let _ = writeln!(io.stderr, "cp: missing file operand");
        return 1;
    }
    let dst_raw = *operands.last().unwrap();
    let dst_path = resolve_path(&state.cwd, dst_raw);
    let dst_is_dir = dst_path.is_dir();

    fn copy_rec(src: &Path, dst: &Path) -> std::io::Result<()> {
        let m = fast_stat(src, true)?;
        if m.is_dir {
            fs::create_dir_all(dst)?;
            let mut entries = Vec::new();
            read_dir_fast(src, &mut entries)?;
            for e in entries {
                let n = String::from_utf8_lossy(&e.name);
                copy_rec(&src.join(n.as_ref()), &dst.join(n.as_ref()))?;
            }
            Ok(())
        } else {
            copy_file_fast(src, dst)?;
            Ok(())
        }
    }

    let mut status = 0;
    for &src_raw in &operands[..operands.len() - 1] {
        let src = resolve_path(&state.cwd, src_raw);
        let target = if dst_is_dir {
            match src.file_name() {
                Some(n) => dst_path.join(n),
                None => dst_path.clone(),
            }
        } else {
            dst_path.clone()
        };
        let res = if src.is_dir() {
            if !recursive {
                let _ = writeln!(io.stderr, "cp: -r not specified; omitting directory '{src_raw}'");
                status = 1;
                continue;
            }
            copy_rec(&src, &target)
        } else {
            copy_file_fast(&src, &target).map(|_| ())
        };
        if let Err(e) = res {
            let _ = writeln!(io.stderr, "cp: cannot copy '{src_raw}': {e}");
            status = 1;
        }
    }
    status
}

pub fn cmd_mv(args: &[String], state: &ShellState, io: &mut IoTable) -> i32 {
    let operands: Vec<&str> = args
        .iter()
        .filter(|a| !a.starts_with('-'))
        .map(|s| s.as_str())
        .collect();
    if operands.len() < 2 {
        let _ = writeln!(io.stderr, "mv: missing file operand");
        return 1;
    }
    let dst_path = resolve_path(&state.cwd, operands.last().unwrap());
    let dst_is_dir = dst_path.is_dir();
    let mut status = 0;
    for &src_raw in &operands[..operands.len() - 1] {
        let src = resolve_path(&state.cwd, src_raw);
        let target = if dst_is_dir {
            match src.file_name() {
                Some(n) => dst_path.join(n),
                None => dst_path.clone(),
            }
        } else {
            dst_path.clone()
        };
        if let Err(e) = rename_fast(&src, &target) {
            // Cross-device fallback: fast copy + unlink
            if src.is_file() && copy_file_fast(&src, &target).is_ok() {
                let _ = unlink_fast(&src, false);
            } else {
                let _ = writeln!(io.stderr, "mv: cannot move '{src_raw}': {e}");
                status = 1;
            }
        }
    }
    status
}

pub fn cmd_mkdir(args: &[String], state: &ShellState, io: &mut IoTable) -> i32 {
    let mut parents = false;
    let mut dirs = Vec::new();
    let mut i = 0;
    while i < args.len() {
        let a = &args[i];
        if a == "-p" || a == "--parents" {
            parents = true;
            i += 1;
        } else if a == "-m" {
            i += 2;
        } else if !a.starts_with('-') {
            dirs.push(a.as_str());
            i += 1;
        } else {
            i += 1;
        }
    }
    let mut status = 0;
    for d in dirs {
        let p = resolve_path(&state.cwd, d);
        // Speculative leaf creation first (1 syscall in common case)
        let res = if parents {
            if p.is_dir() {
                Ok(())
            } else {
                fs::create_dir(&p).or_else(|_| fs::create_dir_all(&p))
            }
        } else {
            fs::create_dir(&p)
        };
        if let Err(e) = res {
            let _ = writeln!(io.stderr, "mkdir: cannot create directory '{d}': {e}");
            status = 1;
        }
    }
    status
}

pub fn cmd_rmdir(args: &[String], state: &ShellState, io: &mut IoTable) -> i32 {
    let mut parents = false;
    let mut dirs = Vec::new();
    for a in args {
        if a == "-p" {
            parents = true;
        } else if !a.starts_with('-') {
            dirs.push(a.as_str());
        }
    }
    let mut status = 0;
    for d in dirs {
        let mut p = resolve_path(&state.cwd, d);
        if let Err(e) = fs::remove_dir(&p) {
            let _ = writeln!(io.stderr, "rmdir: failed to remove '{d}': {e}");
            status = 1;
            continue;
        }
        if parents {
            while let Some(parent) = p.parent() {
                if fs::remove_dir(parent).is_err() {
                    break;
                }
                p = parent.to_path_buf();
            }
        }
    }
    status
}

pub fn cmd_touch(args: &[String], state: &ShellState, io: &mut IoTable) -> i32 {
    let mut no_create = false;
    let mut files = Vec::new();
    for a in args {
        if a == "-c" || a == "--no-create" {
            no_create = true;
        } else if !a.starts_with('-') {
            files.push(a.as_str());
        }
    }
    let mut status = 0;
    for f in files {
        let p = resolve_path(&state.cwd, f);
        if p.exists() {
            if let Ok(file) = fs::OpenOptions::new().write(true).open(&p) {
                let _ = file.set_modified(std::time::SystemTime::now());
            }
        } else if !no_create {
            if let Err(e) = fs::File::create(&p) {
                let _ = writeln!(io.stderr, "touch: cannot touch '{f}': {e}");
                status = 1;
            }
        }
    }
    status
}

pub fn cmd_ln(args: &[String], state: &ShellState, io: &mut IoTable) -> i32 {
    let mut symbolic = false;
    let mut force = false;
    let mut ops = Vec::new();
    for a in args {
        if a.starts_with('-') && a.len() > 1 {
            for b in a[1..].bytes() {
                match b {
                    b's' => symbolic = true,
                    b'f' => force = true,
                    _ => {}
                }
            }
        } else {
            ops.push(a.as_str());
        }
    }
    if ops.len() < 2 {
        let _ = writeln!(io.stderr, "ln: missing file operand");
        return 1;
    }
    let src = resolve_path(&state.cwd, ops[0]);
    let dst = resolve_path(&state.cwd, ops[1]);
    if force && dst.exists() {
        let _ = unlink_fast(&dst, dst.is_dir());
    }
    let res = if symbolic {
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(&src, &dst)
        }
        #[cfg(windows)]
        {
            if src.is_dir() {
                std::os::windows::fs::symlink_dir(&src, &dst)
            } else {
                std::os::windows::fs::symlink_file(&src, &dst)
            }
        }
    } else {
        fs::hard_link(&src, &dst)
    };
    if let Err(e) = res {
        let _ = writeln!(io.stderr, "ln: {e}");
        return 1;
    }
    0
}

pub fn cmd_stat(args: &[String], state: &ShellState, io: &mut IoTable) -> i32 {
    let mut fmt: Option<String> = None;
    let mut follow = false;
    let mut files = Vec::new();
    let mut i = 0;
    while i < args.len() {
        if args[i] == "-c" || args[i] == "--format" {
            if let Some(f) = args.get(i + 1) {
                fmt = Some(f.clone());
            }
            i += 2;
        } else if args[i] == "-L" {
            follow = true;
            i += 1;
        } else if !args[i].starts_with('-') {
            files.push(args[i].as_str());
            i += 1;
        } else {
            i += 1;
        }
    }
    let mut status = 0;
    for f in files {
        let p = resolve_path(&state.cwd, f);
        match fast_stat(&p, follow) {
            Ok(m) => {
                if let Some(ref fs_fmt) = fmt {
                    let s = fs_fmt
                        .replace("%s", &m.size.to_string())
                        .replace("%n", f)
                        .replace("%Y", &m.mtime_sec.to_string())
                        .replace("%X", &m.atime_sec.to_string())
                        .replace("%Z", &m.ctime_sec.to_string())
                        .replace("%a", &format!("{:o}", m.mode & 0o7777))
                        .replace("%A", &format_mode(m.mode, m.is_dir, m.is_symlink))
                        .replace(
                            "%F",
                            if m.is_dir {
                                "directory"
                            } else if m.is_symlink {
                                "symbolic link"
                            } else {
                                "regular file"
                            },
                        );
                    let _ = writeln!(io.stdout, "{s}");
                } else {
                    let ftype = if m.is_dir {
                        "directory"
                    } else if m.is_symlink {
                        "symbolic link"
                    } else {
                        "regular file"
                    };
                    let _ = writeln!(
                        io.stdout,
                        "  File: {f}\n  Size: {}\tBlocks: {}\t{ftype}\nAccess: ({:04o}/{})\nModify: {}",
                        m.size,
                        m.alloc_size / 512,
                        m.mode & 0o7777,
                        format_mode(m.mode, m.is_dir, m.is_symlink),
                        format_unix_timestamp(m.mtime_sec),
                    );
                }
            }
            Err(e) => {
                let _ = writeln!(io.stderr, "stat: cannot stat '{f}': {e}");
                status = 1;
            }
        }
    }
    status
}

pub fn cmd_chmod(args: &[String], state: &ShellState, io: &mut IoTable) -> i32 {
    let ops: Vec<&str> = args
        .iter()
        .filter(|a| !a.starts_with('-'))
        .map(|s| s.as_str())
        .collect();
    if ops.len() < 2 {
        return 1;
    }
    let mode_s = ops[0];
    let mut status = 0;
    for &f in &ops[1..] {
        let p = resolve_path(&state.cwd, f);
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            if let Ok(m) = fs::metadata(&p) {
                let mut cur = m.permissions().mode();
                if let Ok(oct) = u32::from_str_radix(mode_s, 8) {
                    cur = oct;
                } else if mode_s.contains("+x") {
                    cur |= 0o111;
                } else if mode_s.contains("-w") {
                    cur &= !0o222;
                } else if mode_s.contains("+w") {
                    cur |= 0o200;
                }
                if let Err(e) = fs::set_permissions(&p, fs::Permissions::from_mode(cur)) {
                    let _ = writeln!(io.stderr, "chmod: {f}: {e}");
                    status = 1;
                }
            } else {
                status = 1;
            }
        }
        #[cfg(windows)]
        {
            if let Ok(m) = fs::metadata(&p) {
                let mut perms = m.permissions();
                if mode_s.contains("-w") || mode_s == "444" || mode_s == "0444" {
                    perms.set_readonly(true);
                } else if mode_s.contains("+w") || mode_s.starts_with('6') || mode_s.starts_with('7')
                {
                    perms.set_readonly(false);
                }
                if let Err(e) = fs::set_permissions(&p, perms) {
                    let _ = writeln!(io.stderr, "chmod: {f}: {e}");
                    status = 1;
                }
            } else {
                status = 1;
            }
        }
    }
    status
}

pub fn cmd_readlink(args: &[String], state: &ShellState, io: &mut IoTable) -> i32 {
    let canonical = args.iter().any(|a| a == "-f" || a == "-e" || a == "-m");
    let Some(target) = args.iter().find(|a| !a.starts_with('-')) else {
        return 1;
    };
    let p = resolve_path(&state.cwd, target);
    let res = if canonical {
        fs::canonicalize(&p)
    } else {
        fs::read_link(&p)
    };
    match res {
        Ok(out) => {
            let _ = writeln!(io.stdout, "{}", to_posix_display(&out));
            0
        }
        Err(_) => 1,
    }
}

pub fn cmd_realpath(args: &[String], state: &ShellState, io: &mut IoTable) -> i32 {
    let mut status = 0;
    for a in args {
        if a.starts_with('-') {
            continue;
        }
        let p = resolve_path(&state.cwd, a);
        let out = fs::canonicalize(&p).unwrap_or(p);
        let _ = writeln!(io.stdout, "{}", to_posix_display(&out));
        status = 0;
    }
    status
}

pub fn cmd_basename(args: &[String], io: &mut IoTable) -> i32 {
    let ops: Vec<&str> = args
        .iter()
        .filter(|a| !a.starts_with('-'))
        .map(|s| s.as_str())
        .collect();
    let Some(&raw) = ops.first() else {
        return 1;
    };
    let trimmed = raw.trim_end_matches(['/', '\\']);
    let mut base = if trimmed.is_empty() {
        "/"
    } else {
        trimmed.rsplit(['/', '\\']).next().unwrap_or(trimmed)
    };
    if let Some(&suf) = ops.get(1) {
        if base.len() > suf.len() {
            if let Some(stripped) = base.strip_suffix(suf) {
                base = stripped;
            }
        }
    }
    let _ = writeln!(io.stdout, "{base}");
    0
}

pub fn cmd_dirname(args: &[String], io: &mut IoTable) -> i32 {
    let ops: Vec<&str> = args
        .iter()
        .filter(|a| !a.starts_with('-'))
        .map(|s| s.as_str())
        .collect();
    if ops.is_empty() {
        return 1;
    }
    for raw in ops {
        let trimmed = raw.trim_end_matches(['/', '\\']);
        let out = match trimmed.rfind(['/', '\\']) {
            Some(0) => "/",
            Some(pos) => &trimmed[..pos],
            None => ".",
        };
        let _ = writeln!(io.stdout, "{out}");
    }
    0
}

pub fn cmd_mktemp(args: &[String], state: &ShellState, io: &mut IoTable) -> i32 {
    let mut is_dir = false;
    let mut base_dir = state
        .get_var("TMPDIR")
        .or_else(|| state.get_var("TEMP"))
        .or_else(|| state.get_var("TMP"))
        .filter(|s| !s.is_empty())
        .map(|s| resolve_path(&state.cwd, &s))
        .unwrap_or_else(std::env::temp_dir);
    let mut template = "tmp.XXXXXXXXXX".to_string();
    let mut i = 0;
    while i < args.len() {
        if args[i] == "-d" {
            is_dir = true;
            i += 1;
        } else if args[i] == "-p" {
            if let Some(d) = args.get(i + 1) {
                base_dir = resolve_path(&state.cwd, d);
            }
            i += 2;
        } else if !args[i].starts_with('-') {
            template = args[i].clone();
            i += 1;
        } else {
            i += 1;
        }
    }
    let mut seed = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(1)
        ^ (std::process::id() as u64);
    const ALPH: &[u8] = b"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789";

    for _ in 0..64 {
        let mut name = String::with_capacity(template.len());
        for ch in template.chars() {
            if ch == 'X' {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                name.push(ALPH[(seed as usize) % ALPH.len()] as char);
            } else {
                name.push(ch);
            }
        }
        let path = if name.contains('/') || name.contains('\\') {
            resolve_path(&state.cwd, &name)
        } else {
            base_dir.join(&name)
        };
        if !path.exists() {
            let ok = if is_dir {
                fs::create_dir(&path).is_ok()
            } else {
                fs::OpenOptions::new()
                    .create_new(true)
                    .write(true)
                    .open(&path)
                    .is_ok()
            };
            if ok {
                let _ = writeln!(io.stdout, "{}", to_posix_display(&path));
                return 0;
            }
        }
    }
    let _ = writeln!(io.stderr, "mktemp: failed to create unique temporary path");
    1
}

pub fn cmd_df(args: &[String], state: &ShellState, io: &mut IoTable) -> i32 {
    let human = args.iter().any(|a| a == "-h");
    let target = args
        .iter()
        .find(|a| !a.starts_with('-'))
        .map(|s| resolve_path(&state.cwd, s))
        .unwrap_or_else(|| state.cwd.clone());
    let _ = writeln!(io.stdout, "Filesystem\tSize\tUsed\tAvail\tUse%\tMounted on");
    #[cfg(windows)]
    {
        use windows_sys::Win32::Storage::FileSystem::GetDiskFreeSpaceExW;
        let mut wide = Vec::new();
        maxcore_os::path::utf8_to_wide_into(&target.to_string_lossy(), &mut wide, false);
        let (mut avail, mut total, mut free) = (0u64, 0u64, 0u64);
        if unsafe { GetDiskFreeSpaceExW(wide.as_ptr(), &mut avail, &mut total, &mut free) } != 0 {
            let used = total.saturating_sub(free);
            let pct = if total > 0 { (used * 100) / total } else { 0 };
            let fmt = |v: u64| {
                if human {
                    format_human_size(v)
                } else {
                    (v / 1024).to_string()
                }
            };
            let _ = writeln!(
                io.stdout,
                "{}\t{}\t{}\t{}\t{pct}%\t{}",
                to_posix_display(&target),
                fmt(total),
                fmt(used),
                fmt(avail),
                to_posix_display(&target)
            );
            return 0;
        }
    }
    #[cfg(unix)]
    {
        use std::ffi::CString;
        if let Ok(cs) = CString::new(target.to_string_lossy().as_bytes()) {
            let mut st: libc::statvfs = unsafe { std::mem::zeroed() };
            if unsafe { libc::statvfs(cs.as_ptr(), &mut st) } == 0 {
                let bsz = st.f_frsize as u64;
                let total = (st.f_blocks as u64).saturating_mul(bsz);
                let avail = (st.f_bavail as u64).saturating_mul(bsz);
                let free = (st.f_bfree as u64).saturating_mul(bsz);
                let used = total.saturating_sub(free);
                let pct = if total > 0 { (used * 100) / total } else { 0 };
                let fmt = |v: u64| {
                    if human {
                        format_human_size(v)
                    } else {
                        (v / 1024).to_string()
                    }
                };
                let _ = writeln!(
                    io.stdout,
                    "fs\t{}\t{}\t{}\t{pct}%\t{}",
                    fmt(total),
                    fmt(used),
                    fmt(avail),
                    to_posix_display(&target)
                );
                return 0;
            }
        }
    }
    0
}
