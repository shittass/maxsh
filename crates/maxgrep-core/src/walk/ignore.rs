//! Gitignore / `.ignore` / `.rgignore` / override / file-type filtering and directory listing.

use std::fs;
use std::io;
use std::sync::Arc;

use memchr::memchr;

use super::output::{plain_err, write_err};
use super::path::{
    absolute, entry_kind, is_absolute_path, join_child, lossy, match_path, metadata, path_bytes,
    read_dir, slash_path, Arena, DirTask, Span,
};
use super::WalkOpts;

/// Estimated bookkeeping overhead per queued directory entry beyond path bytes.
pub(super) const ENTRY_BYTES: usize = std::mem::size_of::<Span>() + std::mem::size_of::<DirTask>();

// ────────────────────────────────────────────────────────────────────────────
// Compiled ignore rules & 64-bit byte-presence prefilter
// ────────────────────────────────────────────────────────────────────────────

#[derive(Clone)]
struct ScopedRule {
    negated: bool,
    dir_only: bool,
    anchored: bool,
    pat: Vec<u8>,
    fast: Fast,
    need: u64,
}

fn required_bits(pat: &[u8]) -> u64 {
    let mut m = 0u64;
    let mut i = 0usize;
    while i < pat.len() {
        match pat[i] {
            b'*' | b'?' => {}
            b'[' => {
                i += 1;
                if matches!(pat.get(i), Some(&b'!') | Some(&b'^')) {
                    i += 1;
                }
                if pat.get(i) == Some(&b']') {
                    i += 1;
                }
                while i < pat.len() && pat[i] != b']' {
                    i += 1;
                }
            }
            b => m |= 1u64 << (b & 63),
        }
        i += 1;
    }
    if any_doublestar_component(pat) {
        m &= !(1u64 << (b'/' & 63));
    }
    m
}

fn any_doublestar_component(pat: &[u8]) -> bool {
    let mut from = 0usize;
    while let Some(j) = memchr(b'*', &pat[from..]) {
        let at = from + j;
        if pat.get(at + 1) == Some(&b'*')
            && (at == 0 || pat[at - 1] == b'/')
            && matches!(pat.get(at + 2), None | Some(&b'/'))
        {
            return true;
        }
        from = at + 1;
    }
    false
}

#[inline]
fn byte_bits(s: &[u8]) -> u64 {
    let mut m = 0u64;
    for &b in s {
        m |= 1u64 << (b & 63);
    }
    m
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Fast {
    Literal,
    Suffix,
    Prefix,
    Glob,
    GlobDeep,
}

fn classify(pat: &[u8]) -> Fast {
    let meta = |b: &u8| matches!(b, b'*' | b'?' | b'[');
    let stars = pat.iter().filter(|b| **b == b'*').count();
    if pat.iter().all(|b| !meta(b)) {
        return Fast::Literal;
    }
    if pat.windows(2).any(|w| w[0] == b'*' && w[1] == b'*') {
        return Fast::GlobDeep;
    }
    if stars == 1 && pat.first() == Some(&b'*') && !pat[1..].iter().any(meta) {
        return Fast::Suffix;
    }
    if stars == 1 && pat.last() == Some(&b'*') && !pat[..pat.len() - 1].iter().any(meta) {
        return Fast::Prefix;
    }
    Fast::Glob
}

fn last_component(rel: &[u8]) -> &[u8] {
    match rel.iter().rposition(|&b| b == b'/') {
        Some(i) => &rel[i + 1..],
        None => rel,
    }
}

struct Scoped {
    base_len: usize,
    prefix: Vec<u8>,
    rules: Vec<ScopedRule>,
}

/// Ignore rule sources in ascending precedence order (matches `ignore` crate).
#[derive(Clone, Copy)]
pub(super) enum Source {
    IgnoreFile = 0,
    Global,
    GitExclude,
    GitIgnore,
    DotIgnore,
}

const SOURCE_COUNT: usize = 5;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Verdict {
    None,
    Ignore,
    Whitelist,
}

#[derive(Clone, Default)]
pub(super) struct Chain {
    by_source: [Vec<Arc<Scoped>>; SOURCE_COUNT],
    may_whitelist: bool,
    has_git: bool,
}

// ────────────────────────────────────────────────────────────────────────────
// Repository discovery & ignore file parsing
// ────────────────────────────────────────────────────────────────────────────

pub(super) fn repo_root_of(start: &[u8]) -> Vec<u8> {
    if is_absolute_path(start) {
        repo_root(start)
    } else {
        repo_root(&absolute(start))
    }
}

fn repo_root(start: &[u8]) -> Vec<u8> {
    let mut cur: Vec<u8> = start.to_vec();
    let mut at_fs_root = false;
    loop {
        let probe = if cur == b"." {
            b".git".to_vec()
        } else {
            join_child(&cur, b".git")
        };
        if metadata(&probe).is_ok() {
            return cur;
        }
        if at_fs_root {
            return start.to_vec();
        }
        match cur.iter().rposition(|&b| b == b'/' || b == b'\\') {
            Some(0) => {
                cur = b"/".to_vec();
                at_fs_root = true;
            }
            Some(i) => cur.truncate(i),
            None => {
                if cur == b"." {
                    return start.to_vec();
                }
                cur = b".".to_vec();
            }
        }
    }
}

fn in_repo(start: &[u8]) -> bool {
    let root = repo_root_of(start);
    metadata(&join_child(&root, b".git")).is_ok()
}

fn trim_ignore_line(line: &[u8]) -> Vec<u8> {
    let mut out = line.to_vec();
    while out.last() == Some(&b' ') {
        let mut backslashes = 0usize;
        while out.len() > 1 + backslashes && out[out.len() - 2 - backslashes] == b'\\' {
            backslashes += 1;
        }
        if backslashes % 2 == 1 {
            break;
        }
        out.pop();
    }
    if out.last() == Some(&b' ') {
        let mut backslashes = 0usize;
        while out.len() > 1 + backslashes && out[out.len() - 2 - backslashes] == b'\\' {
            backslashes += 1;
        }
        if backslashes % 2 == 1 {
            out.remove(out.len() - 2);
        }
    }
    out
}

fn parse_rule(raw: &[u8]) -> Option<ScopedRule> {
    if raw.is_empty() || raw[0] == b'#' {
        return None;
    }
    let mut p = raw;
    let mut negated = false;
    if p[0] == b'!' {
        negated = true;
        p = &p[1..];
    } else if p[0] == b'\\' && p.len() > 1 && matches!(p[1], b'#' | b'!') {
        p = &p[1..];
    }
    let mut anchored = false;
    if p.first() == Some(&b'/') {
        anchored = true;
        p = &p[1..];
    }
    let mut dir_only = false;
    if p.last() == Some(&b'/') {
        dir_only = true;
        p = &p[..p.len() - 1];
    }
    let mut unescaped = Vec::new();
    let mut i = 0usize;
    while i < p.len() {
        if p[i] == b'\\' && i + 1 < p.len() && !matches!(p[i + 1], b'*' | b'?' | b'[') {
            unescaped.push(p[i + 1]);
            i += 2;
        } else {
            unescaped.push(p[i]);
            i += 1;
        }
    }
    let p: &[u8] = if unescaped.is_empty() && !p.is_empty() {
        p
    } else {
        &unescaped
    };
    if p.is_empty() {
        return None;
    }
    if p.contains(&b'/') {
        anchored = true;
    }
    Some(ScopedRule {
        negated,
        dir_only,
        anchored,
        fast: classify(p),
        need: required_bits(p),
        pat: p.to_vec(),
    })
}

fn read_rules(path: &[u8]) -> Vec<ScopedRule> {
    let mut out = Vec::new();
    let Ok(text) = fs::read(lossy(path)) else {
        return out;
    };
    for raw in text.split(|&b| b == b'\n') {
        let line = raw.strip_suffix(b"\r").unwrap_or(raw);
        if let Some(rule) = parse_rule(&trim_ignore_line(line)) {
            out.push(rule);
        }
    }
    out
}

fn ignoring(o: &WalkOpts) -> bool {
    o.use_ignore || !o.ignore_files.is_empty()
}

fn source_on(o: &WalkOpts, s: Source, has_git: bool) -> bool {
    let git = !o.git_required || has_git;
    match s {
        Source::Global => o.use_ignore && o.use_ignore_global && git,
        Source::GitExclude => o.use_ignore && o.use_ignore_exclude && o.use_ignore_vcs && git,
        Source::GitIgnore => o.use_ignore && o.use_ignore_vcs && git,
        Source::DotIgnore => o.use_ignore && o.use_ignore_dot,
        Source::IgnoreFile => true,
    }
}

fn push_file(chain: &mut Chain, s: Source, base_len: usize, prefix: Vec<u8>, path: &[u8]) {
    let rules = read_rules(path);
    if !rules.is_empty() {
        if rules.iter().any(|r| r.negated) {
            chain.may_whitelist = true;
        }
        chain.by_source[s as usize].push(Arc::new(Scoped {
            base_len,
            prefix,
            rules,
        }));
    }
}

pub(super) fn push_rules(
    chain: &mut Chain,
    o: &WalkOpts,
    s: Source,
    dir: &[u8],
    base_len: usize,
    prefix: Vec<u8>,
) {
    if !source_on(o, s, chain.has_git) {
        return;
    }
    match s {
        Source::GitIgnore => {
            let p = join_child(dir, b".gitignore");
            push_file(chain, s, base_len, prefix, &p);
        }
        Source::DotIgnore => {
            let p = join_child(dir, b".ignore");
            let q = join_child(dir, b".rgignore");
            push_file(chain, s, base_len, prefix.clone(), &p);
            push_file(chain, s, base_len, prefix, &q);
        }
        _ => {}
    }
}

fn global_ignore_files() -> Vec<Vec<u8>> {
    match ignore::gitignore::gitconfig_excludes_path() {
        Some(p) => vec![path_bytes(p)],
        None => Vec::new(),
    }
}

fn explicit_frame(start: &[u8]) -> Option<(usize, Vec<u8>)> {
    let cwd = absolute(b".");
    let abs = absolute(start);
    if abs.len() < cwd.len() || !abs.starts_with(&cwd) {
        return None;
    }
    if abs.len() > cwd.len() && abs[cwd.len()] != b'/' {
        return None;
    }
    let mut prefix = &abs[cwd.len()..];
    while prefix.first() == Some(&b'/') || prefix.first() == Some(&b'\\') {
        prefix = &prefix[1..];
    }
    Some((start.len(), prefix.to_vec()))
}

pub(super) fn seed_chain(start: &[u8], o: &WalkOpts) -> Chain {
    let mut chain = Chain {
        has_git: in_repo(start),
        ..Chain::default()
    };
    if let Some((base_len, prefix)) = explicit_frame(start) {
        for p in &o.ignore_files {
            push_file(&mut chain, Source::IgnoreFile, base_len, prefix.clone(), p);
        }
    }
    if !o.use_ignore {
        return chain;
    }
    let absolute_operand = is_absolute_path(start);
    let root = repo_root_of(start);
    let prefix_at_root: Vec<u8> = if absolute_operand {
        Vec::new()
    } else {
        let abs = absolute(start);
        let mut rest = &abs[root.len().min(abs.len())..];
        while rest.first() == Some(&b'/') || rest.first() == Some(&b'\\') {
            rest = &rest[1..];
        }
        rest.to_vec()
    };
    let root_base = if absolute_operand {
        root.len()
    } else {
        start.len()
    };
    if source_on(o, Source::GitExclude, chain.has_git) {
        let p = join_child(&join_child(&join_child(&root, b".git"), b"info"), b"exclude");
        push_file(
            &mut chain,
            Source::GitExclude,
            root_base,
            prefix_at_root.clone(),
            &p,
        );
    }
    if source_on(o, Source::Global, chain.has_git) {
        for p in global_ignore_files() {
            push_file(
                &mut chain,
                Source::Global,
                root_base,
                prefix_at_root.clone(),
                &p,
            );
        }
    }
    if !o.use_ignore_parent {
        return chain;
    }
    if absolute_operand {
        let mut cur = root.clone();
        push_rules(&mut chain, o, Source::GitIgnore, &cur, cur.len(), Vec::new());
        push_rules(&mut chain, o, Source::DotIgnore, &cur, cur.len(), Vec::new());
        let rest = &start[root.len().min(start.len())..];
        for seg in rest.split(|&b| b == b'/' || b == b'\\') {
            if seg.is_empty() {
                continue;
            }
            cur = join_child(&cur, seg);
            let base = cur.len();
            push_rules(&mut chain, o, Source::GitIgnore, &cur, base, Vec::new());
            push_rules(&mut chain, o, Source::DotIgnore, &cur, base, Vec::new());
        }
        return chain;
    }

    let abs = absolute(start);
    let mut dirs: Vec<Vec<u8>> = Vec::new();
    let mut cur = abs.clone();
    loop {
        if cur.len() <= root.len() {
            break;
        }
        dirs.push(cur.clone());
        match cur.iter().rposition(|&b| b == b'/' || b == b'\\') {
            Some(i) if i > 0 => cur.truncate(i),
            _ => break,
        }
    }
    dirs.push(root);
    dirs.reverse();
    for d in &dirs {
        let mut rest = &abs[d.len().min(abs.len())..];
        while rest.first() == Some(&b'/') || rest.first() == Some(&b'\\') {
            rest = &rest[1..];
        }
        push_rules(&mut chain, o, Source::GitIgnore, d, start.len(), rest.to_vec());
        push_rules(&mut chain, o, Source::DotIgnore, d, start.len(), rest.to_vec());
    }
    chain
}

/// Report every `--ignore-file` that cannot be read, once per run.
pub fn report_unreadable_ignore_files(files: &[Vec<u8>], no_messages: bool) {
    if no_messages {
        return;
    }
    for p in files {
        if let Err(e) = fs::read(lossy(p)) {
            write_err(&plain_err(p, &e));
        }
    }
}

// ────────────────────────────────────────────────────────────────────────────
// Glob & chain evaluation
// ────────────────────────────────────────────────────────────────────────────

fn is_ignored(chain: &Chain, path: &[u8], dir: bool) -> Verdict {
    let path = slash_path(path);
    let path: &[u8] = &path;
    for list in chain.by_source.iter().rev() {
        if list.is_empty() {
            continue;
        }
        let mut decision: Option<bool> = None;
        for sc in list {
            if sc.rules.is_empty() || path.len() <= sc.base_len {
                continue;
            }
            let mut tail = &path[sc.base_len..];
            if tail.first() == Some(&b'/') || tail.first() == Some(&b'\\') {
                tail = &tail[1..];
            }
            let joined;
            let rel: &[u8] = if sc.prefix.is_empty() {
                tail
            } else {
                joined = [&sc.prefix[..], b"/", tail].concat();
                &joined
            };
            let have = byte_bits(rel);
            for r in &sc.rules {
                if r.dir_only && !dir {
                    continue;
                }
                if have & r.need != r.need {
                    continue;
                }
                let hit = if r.anchored {
                    match r.fast {
                        Fast::Literal => rel == &r.pat[..],
                        _ => glob_match(&r.pat, rel),
                    }
                } else {
                    let name = last_component(rel);
                    match r.fast {
                        Fast::Literal => name == &r.pat[..],
                        Fast::Suffix => {
                            let t = &r.pat[1..];
                            name.len() >= t.len() && name.ends_with(t)
                        }
                        Fast::Prefix => {
                            let h = &r.pat[..r.pat.len() - 1];
                            name.starts_with(h)
                        }
                        Fast::Glob | Fast::GlobDeep => glob_match(&r.pat, name),
                    }
                };
                if hit {
                    decision = Some(!r.negated);
                }
            }
        }
        if let Some(d) = decision {
            return if d {
                Verdict::Ignore
            } else {
                Verdict::Whitelist
            };
        }
    }
    Verdict::None
}

pub(super) fn glob_match(pat: &[u8], path: &[u8]) -> bool {
    match pat.first() {
        None => path.is_empty(),
        Some(b'*') if pat.get(1) == Some(&b'*') => {
            let whole = pat.get(2) == Some(&b'/') || pat.len() == 2;
            if !whole {
                return glob_match(&pat[1..], path);
            }
            let rest = &pat[2..];
            if rest.first() == Some(&b'/') {
                let tail = &rest[1..];
                let mut at = 0usize;
                loop {
                    if glob_match(tail, &path[at..]) {
                        return true;
                    }
                    match memchr(b'/', &path[at..]) {
                        Some(i) => at += i + 1,
                        None => return false,
                    }
                }
            }
            (0..=path.len()).any(|i| glob_match(rest, &path[i..]))
        }
        Some(b'*') => {
            let rest = &pat[1..];
            for i in 0..=path.len() {
                if i > 0 && path[i - 1] == b'/' {
                    break;
                }
                if glob_match(rest, &path[i..]) {
                    return true;
                }
            }
            false
        }
        Some(b'[') => {
            let mut i = 1usize;
            let negated = matches!(pat.get(i), Some(&b'!') | Some(&b'^'));
            if negated {
                i += 1;
            }
            let mut member = false;
            let mut first = true;
            let mut closed = false;
            while i < pat.len() {
                if pat[i] == b']' && !first {
                    closed = true;
                    i += 1;
                    break;
                }
                first = false;
                if pat.get(i + 1) == Some(&b'-') && pat.get(i + 2).is_some() && pat[i + 2] != b']' {
                    if !path.is_empty() && path[0] >= pat[i] && path[0] <= pat[i + 2] {
                        member = true;
                    }
                    i += 3;
                } else {
                    if !path.is_empty() && path[0] == pat[i] {
                        member = true;
                    }
                    i += 1;
                }
            }
            if !closed || path.is_empty() || path[0] == b'/' {
                return false;
            }
            if member != negated {
                glob_match(&pat[i..], &path[1..])
            } else {
                false
            }
        }
        Some(b'?') => !path.is_empty() && path[0] != b'/' && glob_match(&pat[1..], &path[1..]),
        Some(&c) => !path.is_empty() && path[0] == c && glob_match(&pat[1..], &path[1..]),
    }
}

/// Evaluate all entry-level filters (overrides, hidden, `.git`, exclude/include,
/// max-filesize, file types, and ignore chain).
pub(super) fn entry_kept(
    path: &[u8],
    name: &[u8],
    d: bool,
    size: u64,
    chain: &Arc<Chain>,
    o: &WalkOpts,
) -> bool {
    let mut forced = false;
    if let Some(ov) = &o.overrides {
        let m = ov.matched(match_path(path), d);
        if m.is_ignore() {
            return false;
        }
        forced = m.is_whitelist();
    }
    let hidden = !o.hidden && name.first() == Some(&b'.');
    let defer_hidden = hidden && chain.may_whitelist;
    if !forced {
        if hidden && !defer_hidden {
            return false;
        }
        if o.use_ignore && d && name == b".git" {
            return false;
        }
        if d {
            if o.exclude_dir.iter().any(|g| glob_match(g, name)) {
                return false;
            }
        } else {
            if o.max_filesize.is_some_and(|m| size > m) {
                return false;
            }
            if o.exclude.iter().any(|g| glob_match(g, name))
                || (!o.include.is_empty() && !o.include.iter().any(|g| glob_match(g, name)))
            {
                return false;
            }
        }
        if let Some(t) = &o.types {
            if !d && t.matched(match_path(path), false).is_ignore() {
                return false;
            }
        }
        let mut verdict = Verdict::None;
        if ignoring(o) {
            verdict = is_ignored(chain, path, d);
            if verdict == Verdict::Ignore {
                return false;
            }
        }
        if defer_hidden && verdict != Verdict::Whitelist {
            return false;
        }
    }
    true
}

// ────────────────────────────────────────────────────────────────────────────
// Directory listing
// ────────────────────────────────────────────────────────────────────────────

pub(super) struct Listing {
    pub(super) arena: Arc<Arena>,
    pub(super) files: Vec<(Span, Option<u64>)>,
    pub(super) dirs: Vec<Span>,
    pub(super) chain: Arc<Chain>,
}

impl Listing {
    fn unlisted(chain: &Arc<Chain>) -> Listing {
        Listing {
            arena: Arc::new(Arena::default()),
            files: Vec::new(),
            dirs: Vec::new(),
            chain: Arc::clone(chain),
        }
    }
}

pub(super) enum Listed {
    Split(Listing),
    Wide,
}

impl Listed {
    fn unlisted(chain: &Arc<Chain>) -> Listed {
        Listed::Split(Listing::unlisted(chain))
    }
}

fn listing_bytes(bytes: usize, n: usize) -> usize {
    bytes + n * ENTRY_BYTES
}

/// Read one directory into packed `Listing` if within `cap` bytes, or return
/// `Listed::Wide` so the caller can stream it in bounded batches.
pub(super) fn read_dir_split(
    dir: &[u8],
    chain: &Arc<Chain>,
    depth: usize,
    o: &WalkOpts,
    cap: usize,
) -> io::Result<Listed> {
    if o.max_depth.is_some_and(|m| depth >= m) {
        return Ok(Listed::unlisted(chain));
    }
    let name_off = dir.len() + usize::from(!dir.ends_with(b"/") && !dir.ends_with(b"\\"));
    let mut paths = Arena::default();
    let mut listed: Vec<(Span, bool, Option<u64>)> = Vec::new();
    let entries = read_dir(dir)?;
    for e in entries.flatten() {
        let ft = match e.file_type() {
            Ok(t) => t,
            Err(_) => continue,
        };
        if ft.is_symlink() && !o.follow {
            continue;
        }
        #[cfg(unix)]
        let span = {
            use std::os::unix::ffi::OsStrExt;
            let fname = e.file_name();
            paths.push_path(dir, fname.as_bytes())
        };
        #[cfg(not(unix))]
        let span = {
            let fname = e.file_name();
            paths.push_path(dir, fname.as_encoded_bytes())
        };
        let (is_dir, size) = entry_kind(&e, ft, paths.get(span), o);
        listed.push((span, is_dir, size));
        if listing_bytes(paths.buf.len(), listed.len()) > cap {
            return Ok(Listed::Wide);
        }
    }
    let declares = listed.iter().any(|(s, d, _)| {
        let n = &paths.get(*s)[name_off..];
        !*d && (n == b".gitignore" || n == b".ignore" || n == b".rgignore")
    });
    let mut child_chain = Arc::clone(chain);
    if declares {
        let rules = Arc::make_mut(&mut child_chain);
        push_rules(rules, o, Source::GitIgnore, dir, dir.len(), Vec::new());
        push_rules(rules, o, Source::DotIgnore, dir, dir.len(), Vec::new());
    }
    let total = listed.len();
    let mut files = Vec::new();
    let mut dirs = Vec::new();
    for (span, d, size) in listed {
        let kept = {
            let path = paths.get(span);
            entry_kept(
                path,
                &path[name_off..],
                d,
                size.unwrap_or(0),
                &child_chain,
                o,
            )
        };
        if kept {
            if d {
                dirs.push(span);
            } else {
                files.push((span, size));
            }
        }
    }
    if files.is_empty() && dirs.is_empty() {
        return Ok(Listed::unlisted(&child_chain));
    }
    // Compact away ignored/filtered path bytes when more than half were dropped
    // so large ignored directories do not stay resident in queued arenas.
    let kept_count = files.len() + dirs.len();
    if kept_count * 2 < total && paths.buf.len() > 4096 {
        let mut compact = Arena::default();
        let mut new_files = Vec::with_capacity(files.len());
        for (span, size) in files {
            new_files.push((compact.push(paths.get(span)), size));
        }
        let mut new_dirs = Vec::with_capacity(dirs.len());
        for span in dirs {
            new_dirs.push(compact.push(paths.get(span)));
        }
        paths = compact;
        files = new_files;
        dirs = new_dirs;
    }
    paths.hold();
    Ok(Listed::Split(Listing {
        arena: Arc::new(paths),
        files,
        dirs,
        chain: child_chain,
    }))
}
