//! Unit tests for traversal, ignore rules, file loading, block streaming,
//! unified scheduling, and regression tests for previously fixed bugs.

use std::fs;
use std::sync::Arc;

use crate::decompress;
use crate::engine::{self, Build};
use crate::scan::{Opts, Searcher};

use super::driver::{collect_files, walk_order, EntryOrder};
use super::file_scan::{
    scan_chunked, scan_chunked_context, scan_chunks, BinaryPolicy, FileScanner, FileTarget,
    SearchCapabilities, SplitPolicy,
};
use super::ignore::{glob_match, repo_root_of};
use super::loader::{BudgetScope, RETAIN_CAP};
use super::path::{
    absolute, descend, directory_key, os_bytes, path_bytes, slash_path, Ancestors, Descent, Path,
};
use super::pool;
use super::{mmap_floor, Encoding, Loader, Mode, RunResult, Sort, WalkOpts};

struct Scratch(std::path::PathBuf);

impl std::ops::Deref for Scratch {
    type Target = std::path::Path;

    fn deref(&self) -> &std::path::Path {
        &self.0
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn scratch(name: &str) -> Scratch {
    let mut p = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    p.push("target");
    p.push(format!("test-scratch-{}-{}", name, std::process::id()));
    let _ = fs::remove_dir_all(&p);
    fs::create_dir_all(&p).expect("a scratch directory");
    Scratch(p)
}

fn walk_opts(follow: bool) -> WalkOpts {
    WalkOpts {
        mode: Mode::List,
        use_ignore: false,
        hidden: true,
        include: Vec::new(),
        exclude: Vec::new(),
        exclude_dir: Vec::new(),
        follow,
        overrides: None,
        types: None,
        use_ignore_vcs: false,
        use_ignore_dot: false,
        use_ignore_global: false,
        use_ignore_exclude: false,
        use_ignore_parent: false,
        git_required: false,
        ignore_files: Vec::new(),
        max_depth: None,
        max_filesize: None,
        sort: Sort::None,
        strip_root: false,
    }
}

fn listed(start: &[u8], o: &WalkOpts, res: &mut RunResult) -> Vec<Vec<u8>> {
    collect_files(std::slice::from_ref(&start.to_vec()), o, res, true)
        .iter()
        .map(|p| p.bytes().to_vec())
        .collect()
}

#[cfg(unix)]
fn link_dir(target: &std::path::Path, at: &std::path::Path) -> bool {
    std::os::unix::fs::symlink(target, at).is_ok()
}

#[cfg(not(unix))]
fn link_dir(target: &std::path::Path, at: &std::path::Path) -> bool {
    std::process::Command::new("cmd")
        .arg("/c")
        .arg("mklink")
        .arg("/J")
        .arg(at)
        .arg(target)
        .output()
        .is_ok_and(|o| o.status.success())
}

fn default_build() -> Build {
    Build {
        ci: false,
        word: false,
        line_regexp: false,
        fixed: false,
        sep: b'\n',
        multiline: false,
        dotall: false,
        pcre2: false,
        pcre2_unicode: false,
        regex_size_limit: None,
        dfa_size_limit: None,
    }
}

#[test]
fn a_nested_start_finds_the_repository_above_it() {
    let root = scratch("repo-nested");
    let sub = root.join("a").join("b");
    fs::create_dir_all(&sub).expect("the tree");
    fs::create_dir(root.join(".git")).expect("a repository");
    let start = os_bytes(sub.into_os_string());
    assert_eq!(
        repo_root_of(&start),
        os_bytes(root.to_path_buf().into_os_string())
    );
}

#[test]
fn a_relative_start_reaches_above_the_working_directory() {
    let root = scratch("repo-relative");
    fs::create_dir(root.join("sub")).expect("the tree");
    fs::create_dir(root.join(".git")).expect("a repository");
    let saved = std::env::current_dir().expect("a working directory");
    std::env::set_current_dir(root.as_ref() as &std::path::Path)
        .expect("to enter the repository");
    let found = repo_root_of(b".");
    std::env::set_current_dir(saved).expect("to leave it again");
    let expected = slash_path(&os_bytes(root.to_path_buf().into_os_string())).into_owned();
    assert_eq!(
        found, expected,
        "the repository above the working directory"
    );
}

#[test]
fn a_directory_that_reaches_its_own_ancestor_is_a_loop() {
    let root = scratch("ancestor-loop");
    let start = os_bytes(root.to_path_buf().into_os_string());
    let o = walk_opts(true);
    let here = Path::own(&start);
    let key = directory_key(&start).expect("the directory is nameable");
    let node = Arc::new(Ancestors {
        key: key.clone(),
        path: Path::own(&start),
        parent: None,
    });
    match descend(&here, Some(&node), &o) {
        Descent::Loop { path, ancestor } => {
            assert_eq!(path, start);
            assert_eq!(ancestor, start);
        }
        Descent::Into(_) => panic!("a directory reachable from itself is a loop"),
    }
    let child_dir = root.join("child");
    fs::create_dir(&child_dir).expect("a child directory");
    let child = os_bytes(child_dir.into_os_string());
    match descend(&Path::own(&child), Some(&node), &o) {
        Descent::Into(Some(next)) => {
            let id = directory_key(&child).expect("the child is nameable");
            assert!(next.find(&id).is_some(), "the child is on its own chain");
            assert!(next.find(&key).is_some(), "and so is its parent");
        }
        Descent::Into(None) => panic!("following links gives every directory a chain"),
        Descent::Loop { .. } => panic!("a child directory is not its parent"),
    }
}

#[test]
fn following_a_link_enters_the_directory_it_names() {
    let root = scratch("follow-link");
    fs::create_dir_all(root.join("target")).expect("the tree");
    fs::create_dir_all(root.join("base")).expect("the tree");
    fs::write(root.join("target").join("t.txt"), b"needle\n").expect("a file");
    let link = root.join("base").join("link");
    if !link_dir(&root.join("target"), &link) {
        eprintln!("skipped: this account may not create a directory link");
        return;
    }
    let start = os_bytes(root.join("base").into_os_string());
    let holds = |paths: &[Vec<u8>]| paths.iter().any(|p| p.ends_with(b"t.txt"));
    let mut res = RunResult::default();
    assert!(
        !holds(&listed(&start, &walk_opts(false), &mut res)),
        "without the flag a link is skipped"
    );
    assert!(
        holds(&listed(&start, &walk_opts(true), &mut res)),
        "with it, what the link names is listed"
    );
}

#[cfg(unix)]
#[test]
fn a_file_with_no_reported_length_is_read() {
    let mut loader = Loader::new(1 << 20, Encoding::Auto, false);
    let Ok(text) = loader.load(b"/proc/self/status") else {
        panic!("/proc is mounted and readable");
    };
    assert!(
        text.windows(5).any(|w| w == b"Name:"),
        "the file's contents are searched, not its reported length"
    );
}

#[test]
fn an_empty_file_loads_as_empty() {
    let root = scratch("empty-file");
    fs::write(root.join("empty.txt"), b"").expect("an empty file");
    let path = os_bytes(root.join("empty.txt").into_os_string());
    let mut loader = Loader::new(1 << 20, Encoding::Auto, false);
    assert!(matches!(loader.load(&path), Ok(b) if b.is_empty()));
}

#[test]
fn no_mmap_raises_the_mapping_floor() {
    assert_eq!(mmap_floor(4 << 10, true), 4 << 10);
    assert_eq!(mmap_floor(4 << 10, false), u64::MAX);
    assert_eq!(mmap_floor(1 << 20, false), u64::MAX);
}

#[test]
fn a_link_to_an_ancestor_ends_the_walk() {
    let root = scratch("follow-loop");
    fs::create_dir_all(root.join("sub")).expect("the tree");
    fs::write(root.join("sub").join("f.txt"), b"needle\n").expect("a file");
    if !link_dir(root.as_ref(), &root.join("sub").join("up")) {
        eprintln!("skipped: this account may not create a directory link");
        return;
    }
    let start = os_bytes(root.to_path_buf().into_os_string());
    let mut res = RunResult::default();
    let paths = listed(&start, &walk_opts(true), &mut res);
    assert!(res.error, "a loop is reported, which sets the error status");
    assert!(
        paths.len() <= 4,
        "the walk ended rather than following the link: {}",
        paths.len()
    );
}

#[test]
fn a_gzip_stream_is_searched_one_block_at_a_time() {
    const BLOCK: usize = 64 << 10;
    const RECORDS: usize = 24_000;
    const BIG: usize = 300 << 10;

    fn scan_all(o: Opts, path: &std::path::Path, block: usize) -> (Vec<u8>, bool) {
        let p = engine::build(&[b"needle".to_vec()], &default_build()).expect("pattern compiles");
        let s = Searcher { p: Arc::new(p), o };
        let caps = SearchCapabilities::of(&s);
        let mut scanner = FileScanner::new(0, Encoding::Auto, true, BinaryPolicy::Notice);
        let mut seen = Vec::new();
        let mut flush = |b: &[u8]| seen.extend_from_slice(b);
        let blocks = decompress::Blocks::gzip(path.as_os_str().as_encoded_bytes(), block)
            .expect("the fixture opens");
        let fo = scanner
            .scan_blocks(
                &s,
                &caps,
                path.as_os_str().as_encoded_bytes(),
                false,
                0,
                &mut flush,
                blocks,
            )
            .expect("a gzip file is taken by this path");
        (seen, fo.selected)
    }

    let dir = scratch("gzip-blocks");
    let path = dir.join("past.gz");
    let pad = "x".repeat(96);
    let mut text = String::new();
    let mut want: Vec<u8> = Vec::new();
    let mut matching = 0usize;
    for i in 0..RECORDS {
        let line = if i % 3 == 0 {
            matching += 1;
            format!("row {i:07} needle {pad}\n")
        } else {
            format!("row {i:07} nothing {pad}\n")
        };
        if i % 3 == 0 {
            want.extend_from_slice(line.as_bytes());
        }
        text.push_str(&line);
        if i == RECORDS / 2 {
            let big = format!("big needle {}\n", "y".repeat(BIG));
            want.extend_from_slice(big.as_bytes());
            text.push_str(&big);
            matching += 1;
        }
    }
    assert!(text.len() > 40 * BLOCK);
    let mut gz = flate2::write::GzEncoder::new(
        std::fs::File::create(&path).expect("fixture created"),
        flate2::Compression::fast(),
    );
    std::io::Write::write_all(&mut gz, text.as_bytes()).expect("fixture written");
    gz.finish().expect("stream ends");

    let (seen, selected) = scan_all(Opts::default(), &path, BLOCK);
    assert_eq!(seen, want, "records match text in order");
    assert!(selected, "records matched");

    let (counted, _) = scan_all(
        Opts {
            count: true,
            ..Opts::default()
        },
        &path,
        BLOCK,
    );
    assert_eq!(counted, format!("{matching}\n").as_bytes());

    let (named, _) = scan_all(
        Opts {
            files_with: true,
            ..Opts::default()
        },
        &path,
        BLOCK,
    );
    let mut want_name = path.as_os_str().as_encoded_bytes().to_vec();
    want_name.push(b'\n');
    assert_eq!(named, want_name);
}

fn scan_whole_or_windowed(o: Opts, path: &std::path::Path, block: Option<usize>) -> Vec<u8> {
    let p = engine::build(&[b"needle".to_vec()], &default_build()).expect("pattern compiles");
    let s = Searcher { p: Arc::new(p), o };
    let caps = SearchCapabilities::of(&s);
    let mut scanner = FileScanner::new(0, Encoding::Auto, false, BinaryPolicy::Skip);
    let bytes = path.as_os_str().as_encoded_bytes();
    let mut seen: Vec<u8> = Vec::new();
    match block {
        None => {
            let mut fo = scanner.scan_file(
                &s,
                &caps,
                bytes,
                false,
                SplitPolicy::Never,
                BudgetScope::WholeRun,
                FileTarget::Buffer,
            );
            if let Some(b) = fo.take_bytes() {
                seen.extend_from_slice(&b);
            }
        }
        Some(block) => {
            let blocks = decompress::Blocks::plain(bytes, block).expect("fixture opens");
            let mut flush = |b: &[u8]| seen.extend_from_slice(b);
            let fo = scanner
                .scan_blocks(&s, &caps, bytes, false, 0, &mut flush, blocks)
                .expect("plain file taken by block path");
            if let Some(b) = fo.bytes {
                seen.extend_from_slice(&b);
            }
        }
    }
    seen
}

#[test]
fn a_file_read_in_windows_is_scanned_like_the_whole_one() {
    const BLOCK: usize = 8 << 10;
    const BIG: usize = 24 << 10;
    const ROWS: usize = 2_000;

    let dir = scratch("plain-windows");
    let path = dir.join("past.txt");
    let pad = "z".repeat(120);
    let mut text = String::new();
    for i in 0..ROWS {
        if i == ROWS / 2 {
            text.push_str(&format!("big needle {}\n", "y".repeat(BIG)));
        }
        let word = if i % 7 == 0 { "needle" } else { "nothing" };
        text.push_str(&format!("row {i:07} {word} {pad}\n"));
    }
    fs::write(&path, text.as_bytes()).expect("fixture written");
    assert!(text.len() > 8 * BLOCK);

    for make in [
        (|| Opts::default()) as fn() -> Opts,
        || Opts {
            line_number: true,
            ..Opts::default()
        },
        || Opts {
            count: true,
            ..Opts::default()
        },
        || Opts {
            files_with: true,
            ..Opts::default()
        },
    ] {
        let whole = scan_whole_or_windowed(make(), &path, None);
        let windowed = scan_whole_or_windowed(make(), &path, Some(BLOCK));
        assert_eq!(windowed, whole);
        assert!(!whole.is_empty());
    }
}

#[test]
fn a_record_longer_than_a_block_is_counted_once_in_summary_modes() {
    const BLOCK: usize = 8 << 10;
    const BIG: usize = 100 << 10;

    let dir = scratch("plain-giant-record");
    let path = dir.join("giant.txt");
    let mut text = String::new();
    text.push_str("row one needle\n");
    let mut big = "x".repeat(BIG);
    big.replace_range(BLOCK * 3 + 100..BLOCK * 3 + 106, "needle");
    text.push_str(&big);
    text.push('\n');
    text.push_str(&"y".repeat(BIG));
    text.push('\n');
    text.push_str("row last nothing\n");
    fs::write(&path, text.as_bytes()).expect("fixture written");

    for make in [
        (|| Opts {
            count: true,
            ..Opts::default()
        }) as fn() -> Opts,
        || Opts {
            files_with: true,
            ..Opts::default()
        },
        || Opts {
            files_without: true,
            ..Opts::default()
        },
        || Opts {
            quiet: true,
            ..Opts::default()
        },
        || Opts {
            count: true,
            invert: true,
            ..Opts::default()
        },
    ] {
        let whole = scan_whole_or_windowed(make(), &path, None);
        let windowed = scan_whole_or_windowed(make(), &path, Some(BLOCK));
        assert_eq!(windowed, whole);
    }
    let counted = scan_whole_or_windowed(
        Opts {
            count: true,
            ..Opts::default()
        },
        &path,
        Some(BLOCK),
    );
    assert_eq!(&counted, b"2\n");
}

#[test]
fn a_walk_in_path_order_enters_a_directory_where_its_name_comes_up() {
    let dir = scratch("path-order");
    for rel in ["a/b.txt", "a.txt", "sub/c.txt", "sub.txt"] {
        let p = dir.join(rel);
        fs::create_dir_all(p.parent().expect("parent")).expect("dir");
        fs::write(&p, b"x\n").expect("file");
    }
    let start = path_bytes(dir.0.clone());
    let starts = vec![start];
    let o = walk_opts(false);
    let mut res = RunResult::default();

    let mut path_order: Vec<String> = Vec::new();
    walk_order(&starts, &o, true, &mut res, EntryOrder::Path, &mut |p| {
        path_order.push(String::from_utf8_lossy(p.bytes()).into_owned());
        true
    });
    let named = |rel: &str| format!("{}/{}", dir.0.display(), rel);
    assert_eq!(
        path_order,
        vec![
            named("a/b.txt"),
            named("a.txt"),
            named("sub/c.txt"),
            named("sub.txt")
        ]
    );

    let mut fs_order: Vec<String> = Vec::new();
    walk_order(&starts, &o, true, &mut res, EntryOrder::Fs, &mut |p| {
        fs_order.push(String::from_utf8_lossy(p.bytes()).into_owned());
        true
    });
    let mut sorted = fs_order.clone();
    sorted.sort();
    let mut want = vec![
        named("a/b.txt"),
        named("a.txt"),
        named("sub/c.txt"),
        named("sub.txt"),
    ];
    want.sort();
    assert_eq!(sorted, want);
}

#[test]
fn a_double_star_crosses_only_whole_components() {
    assert!(glob_match(b"a**b.txt", b"aZZb.txt"));
    assert!(!glob_match(b"a**b.txt", b"a/b.txt"));
    assert!(glob_match(b"a/**/b.txt", b"a/b.txt"));
    assert!(glob_match(b"a/**/b.txt", b"a/x/b.txt"));
    assert!(glob_match(b"a/**/b.txt", b"a/x/y/b.txt"));
    assert!(!glob_match(b"a/**/b.txt", b"ab.txt"));
    assert!(glob_match(b"**/b.txt", b"a/x/b.txt"));
    assert!(!glob_match(b"**/b.txt", b"xb.txt"));
    assert!(glob_match(b"a/**", b"a/x/y/z"));
}

// ────────────────────────────────────────────────────────────────────────────
// New regression tests for scheduler & bug fixes
// ────────────────────────────────────────────────────────────────────────────

/// Regression: `absolute(b"/")` previously panicked with index-out-of-bounds
/// because `p[1] == b':'` was evaluated before `p.len() > 1`.
#[test]
fn absolute_handles_single_byte_root_without_panicking() {
    assert_eq!(absolute(b"/"), b"/");
    assert_eq!(absolute(b"\\"), b"/");
}

/// Regression: parallel chunked scan with `--heading` must emit the file
/// heading exactly once at the very start of the file's output, never raced
/// into the middle or duplicated across chunks.
#[test]
fn parallel_chunks_emit_heading_once_at_start_even_when_head_has_no_match() {
    // 10 MiB buffer with NO matches in the first 3 MiB, then matches in two
    // separate later chunks (around 5 MiB and 9 MiB).
    let filler = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcde\n"; // 64 B
    let mut buf = Vec::with_capacity(10 << 20);
    for _ in 0..((5 << 20) / 64) {
        buf.extend_from_slice(filler.as_bytes());
    }
    buf.extend_from_slice(b"MATCH_ONE_NEEDLE\n");
    for _ in 0..((4 << 20) / 64) {
        buf.extend_from_slice(filler.as_bytes());
    }
    buf.extend_from_slice(b"MATCH_TWO_NEEDLE\n");

    let p = engine::build(&[b"NEEDLE".to_vec()], &default_build()).expect("pattern compiles");
    let s = Searcher {
        p: Arc::new(p),
        o: Opts {
            heading: true,
            line_number: true,
            ..Opts::default()
        },
    };
    let caps = SearchCapabilities::of(&s);
    let name = b"big_heading_fixture.log";

    let mut out = Vec::new();
    let mut emit = |b: &[u8]| out.extend_from_slice(b);
    let (selected, _) = scan_chunks(&s, &caps, &buf, name, true, 0, &mut emit);
    assert!(selected);

    let text = String::from_utf8(out).expect("utf8 output");
    // Strip optional leading blank line if another test already flipped HEADING_PRINTED.
    let trimmed = text.strip_prefix('\n').unwrap_or(&text);
    let lines: Vec<&str> = trimmed.lines().collect();
    assert_eq!(lines.len(), 3, "expected 1 heading + 2 matches, got: {lines:?}");
    assert_eq!(lines[0], "big_heading_fixture.log");
    assert!(lines[1].ends_with(":MATCH_ONE_NEEDLE"));
    assert!(lines[2].ends_with(":MATCH_TWO_NEEDLE"));
}

/// Regression: `run_ordered_windowed` delivers items strictly in index order
/// across multiple windows while running in parallel on the unified pool.
#[test]
fn ordered_windowed_preserves_index_order_across_windows() {
    let n = 64usize;
    let mut seen = Vec::new();
    pool::run_ordered_windowed(
        n,
        4,
        7,
        || 0usize,
        |counter, idx| {
            *counter += 1;
            idx * 3 + 1
        },
        |k, vals| {
            for (i, val) in vals.into_iter().enumerate() {
                seen.push((k + i, val));
            }
            Some(9)
        },
    );
    assert_eq!(seen.len(), n);
    for (idx, val) in seen {
        assert_eq!(val, idx * 3 + 1);
    }
}

/// Memory hygiene: `FileScanner::recycle_out` reuses buffers up to `RETAIN_CAP`
/// and drops oversized buffers so worker RSS does not stay pinned after a spike.
#[test]
fn file_scanner_drops_oversized_output_buffers_instead_of_retaining_them() {
    let mut scanner = FileScanner::new(1 << 20, Encoding::Auto, false, BinaryPolicy::Skip);
    let small = Vec::with_capacity(32 * 1024);
    scanner.recycle_out(small);
    assert_eq!(scanner.out.capacity(), 32 * 1024);

    let huge = Vec::with_capacity(RETAIN_CAP * 4);
    scanner.out.clear();
    let prev = std::mem::take(&mut scanner.out);
    drop(prev);
    scanner.recycle_out(huge);
    assert_eq!(
        scanner.out.capacity(),
        0,
        "oversized buffer must not be pinned in worker scratch"
    );
}

/// Regression: nested `pool::run_bounded` calls inside an active pool group
/// (the pattern used when a recursive walk splits a straggler file into chunks)
/// must complete without deadlocking or oversubscribing.
#[test]
fn nested_pool_groups_complete_without_deadlock() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    let outer_done = AtomicUsize::new(0);
    let inner_done = AtomicUsize::new(0);
    pool::run_bounded(8, || {
        pool::run_bounded(4, || {
            inner_done.fetch_add(1, Ordering::Relaxed);
        });
        outer_done.fetch_add(1, Ordering::Relaxed);
    });
    assert!(outer_done.load(Ordering::Relaxed) >= 1);
    assert!(inner_done.load(Ordering::Relaxed) >= outer_done.load(Ordering::Relaxed));
}

/// End-to-end check: `run_recursive` over a tree containing small files,
/// `.gitignore` exclusions, and a >5 MiB straggler file completes cleanly with
/// exact match verdicts.
#[test]
fn recursive_walk_with_straggler_and_gitignore_succeeds() {
    let dir = scratch("recursive-straggler");
    fs::create_dir(dir.join(".git")).expect(".git");
    fs::write(dir.join(".gitignore"), b"*.skip\n").expect(".gitignore");
    for d in 0..12 {
        let sub = dir.join(format!("pkg_{d:02}"));
        fs::create_dir_all(&sub).expect("subdir");
        for f in 0..8 {
            fs::write(sub.join(format!("f_{f}.txt")), b"plain line\n").expect("file");
        }
        fs::write(sub.join("ignored.skip"), b"STRAGGLER_TARGET\n").expect("ignored");
    }
    // 5 MiB straggler carrying one match near the end.
    let mut big = "a".repeat(63) + "\n";
    let mut payload = Vec::with_capacity(5 << 20);
    for _ in 0..((5 << 20) / 64) {
        payload.extend_from_slice(big.as_bytes());
    }
    big.clear();
    payload.extend_from_slice(b"found STRAGGLER_TARGET here\n");
    fs::write(dir.join("pkg_00").join("straggler.log"), &payload).expect("straggler");

    let p = engine::build(&[b"STRAGGLER_TARGET".to_vec()], &default_build()).expect("pattern");
    let s = Searcher {
        p: Arc::new(p),
        o: Opts {
            quiet: true,
            ..Opts::default()
        },
    };
    let mut o = walk_opts(false);
    o.mode = Mode::Search;
    o.use_ignore = true;
    o.use_ignore_vcs = true;
    o.hidden = false;
    let res = super::run_recursive(&s, vec![path_bytes(dir.0.clone())], true, 1 << 20, o);
    assert!(res.selected);
    assert!(!res.error);
}

fn strip_json_elapsed(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut rest = s;
    while let Some(i) = rest.find("\"elapsed\":{") {
        out.push_str(&rest[..i]);
        out.push_str("\"elapsed\":{}");
        let after = &rest[i + "\"elapsed\":{".len()..];
        if let Some(close) = after.find('}') {
            rest = &after[close + 1..];
        } else {
            rest = "";
            break;
        }
    }
    out.push_str(rest);
    out
}

/// Parallel chunked `--json` must emit one `begin`, identical `match` records
/// (exact `line_number`, `absolute_offset`, `submatches`), and one `end` with
/// exact `bytes_printed`, `bytes_searched`, `matched_lines`, and `matches`.
#[test]
fn parallel_chunked_json_matches_serial_exactly() {
    let filler = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcde\n"; // 64 B
    let mut buf = Vec::with_capacity(11 << 20);
    // Chunk 0 (no match in first 256 KiB head chunk, match at ~1 MiB)
    for _ in 0..((1 << 20) / 64) {
        buf.extend_from_slice(filler.as_bytes());
    }
    buf.extend_from_slice(b"first \"quoted\" NEEDLE and second NEEDLE here\n");
    // Gap across chunk boundary with zero matches in middle chunk
    for _ in 0..((5 << 20) / 64) {
        buf.extend_from_slice(filler.as_bytes());
    }
    buf.extend_from_slice(b"middle\tNEEDLE\ttab\n");
    for _ in 0..((4 << 20) / 64) {
        buf.extend_from_slice(filler.as_bytes());
    }
    buf.extend_from_slice(b"final NEEDLE line"); // unterminated last line

    let p = engine::build(&[b"NEEDLE".to_vec()], &default_build()).expect("pattern");
    let s = Searcher {
        p: Arc::new(p),
        o: Opts {
            json: true,
            ..Opts::default()
        },
    };
    let caps = SearchCapabilities::of(&s);
    assert!(caps.chunkable, "--json must be parallel chunkable");
    let name = b"big_json_fixture.log";

    let mut serial = Vec::new();
    let mut noop = |_: &[u8]| {};
    let soc = s.scan_with_flush(&buf, name, true, &mut serial, 0, &mut noop, None);

    let mut parallel = Vec::new();
    let mut emit = |b: &[u8]| parallel.extend_from_slice(b);
    let (psel, _) = scan_chunked(&s, &caps, &buf, name, true, &mut emit);

    assert_eq!(psel, soc.selected);
    let st = strip_json_elapsed(std::str::from_utf8(&serial).expect("serial utf8"));
    let pt = strip_json_elapsed(std::str::from_utf8(&parallel).expect("parallel utf8"));
    assert_eq!(pt, st, "parallel --json must match serial byte-for-byte");
}

/// Parallel sparse-context scanning (`-C`, `-A`, `-B`, `-n`, `--heading`) must
/// match serial output byte-for-byte across chunk boundaries, merged adjacent
/// groups, overlapping context windows, and disjoint `--` separators.
#[test]
fn parallel_chunked_context_matches_serial_on_chunk_boundaries() {
    // 20 MiB buffer (5 chunks of 4 MiB) with matches carefully placed near
    // chunk boundaries and in a strictly disjoint later chunk.
    let filler = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcde\n"; // 64 B
    let mut buf = Vec::with_capacity(20 << 20);
    // Chunk 0 (~4 MiB): put a match on the very last line of chunk 0
    for _ in 0..(((4 << 20) / 64) - 1) {
        buf.extend_from_slice(filler.as_bytes());
    }
    buf.extend_from_slice(b"boundary_end_NEEDLE_0123456789abcdef0123456789abcdef0123456789a\n");
    // Chunk 1 starts immediately with a match (0-line gap -> must NOT emit `--`)
    buf.extend_from_slice(b"boundary_beg_NEEDLE_0123456789abcdef0123456789abcdef0123456789a\n");
    for _ in 0..(((4 << 20) / 64) - 3) {
        buf.extend_from_slice(filler.as_bytes());
    }
    // 2 lines before end of chunk 1 + 1 line into chunk 2 (overlaps with -C 2)
    buf.extend_from_slice(b"near_end_c1_NEEDLE_0123456789abcdef0123456789abcdef0123456789ab\n");
    buf.extend_from_slice(filler.as_bytes());
    buf.extend_from_slice(filler.as_bytes());
    buf.extend_from_slice(b"near_beg_c2_NEEDLE_0123456789abcdef0123456789abcdef0123456789ab\n");
    // 5 empty chunks (~20 MiB) then one disjoint match in chunk 8 (4/9 chunks
    // match, so sparse parallel context runs and MUST emit `--` before chunk 8).
    for _ in 0..((21 << 20) / 64) {
        buf.extend_from_slice(filler.as_bytes());
    }
    buf.extend_from_slice(b"disjoint_c8_NEEDLE_0123456789abcdef0123456789abcdef0123456789ab\n");
    for _ in 0..((3 << 20) / 64) {
        buf.extend_from_slice(filler.as_bytes());
    }

    let cases: &[(usize, usize, bool, bool)] = &[
        (2, 2, true, false),  // -C 2 -n
        (0, 2, true, false),  // -A 2 -n
        (2, 0, true, false),  // -B 2 -n
        (2, 2, false, false), // -C 2 without line numbers
        (2, 2, true, true),   // -C 2 -n --heading
    ];
    for &(before, after, line_number, heading) in cases {
        let p = engine::build(&[b"NEEDLE".to_vec()], &default_build()).expect("pattern");
        let s = Searcher {
            p: Arc::new(p),
            o: Opts {
                before,
                after,
                line_number,
                heading,
                ..Opts::default()
            },
        };
        let caps = SearchCapabilities::of(&s);
        assert!(caps.context_chunkable);
        let name = b"ctx_fixture.log";

        let mut serial = Vec::new();
        let mut noop = |_: &[u8]| {};
        let soc = s.scan_with_flush(&buf, name, true, &mut serial, 0, &mut noop, None);

        let mut parallel = Vec::new();
        let mut emit = |b: &[u8]| parallel.extend_from_slice(b);
        let psel = scan_chunked_context(&s, &buf, name, true, &mut emit)
            .expect("sparse context should execute in parallel");

        assert_eq!(psel, soc.selected);
        // Strip optional leading blank line when heading toggled global HEADING_PRINTED.
        let s_slice = serial.strip_prefix(b"\n").unwrap_or(&serial);
        let p_slice = parallel.strip_prefix(b"\n").unwrap_or(&parallel);
        assert_eq!(
            String::from_utf8_lossy(p_slice),
            String::from_utf8_lossy(s_slice),
            "mismatch for before={before} after={after} line_number={line_number} heading={heading}"
        );
    }
}

#[test]
fn loader_warm_reuse_and_trim_return_exact_file_bytes() {
    let dir = scratch("loader-warm-reuse");
    let small: Vec<u8> = (0..4096u32).map(|i| (i % 95 + 32) as u8).collect();
    let warm: Vec<u8> = (0..65_536u32).map(|i| ((i * 3) % 95 + 32) as u8).collect();
    let tiny: Vec<u8> = (0..1234u32).map(|i| ((i * 5) % 95 + 32) as u8).collect();
    let oversize: Vec<u8> = (0..300_000u32).map(|i| ((i * 7) % 95 + 32) as u8).collect();
    fs::write(dir.join("empty.txt"), b"").expect("empty");
    fs::write(dir.join("small.txt"), &small).expect("small");
    fs::write(dir.join("warm.txt"), &warm).expect("warm");
    fs::write(dir.join("tiny.txt"), &tiny).expect("tiny");
    fs::write(dir.join("oversize.txt"), &oversize).expect("oversize");

    let mut loader = super::loader::Loader::new(1 << 20, Encoding::Auto, false);
    // Sequence: grow -> warm reuse (zero-memset path) -> empty -> > RETAIN_CAP -> trim & regrow
    for (fname, expected) in [
        ("small.txt", &small[..]),
        ("warm.txt", &warm[..]),
        ("tiny.txt", &tiny[..]),
        ("empty.txt", &[][..]),
        ("oversize.txt", &oversize[..]),
        ("small.txt", &small[..]),
    ] {
        let full = path_bytes(dir.join(fname));
        loader.set_known(Some(expected.len() as u64));
        let got = match loader.load(&full) {
            Ok(b) => b,
            Err(super::loader::LoadErr::Dir) => panic!("unexpected Dir for {fname}"),
            Err(super::loader::LoadErr::Io(e)) => panic!("load failed for {fname}: {e}"),
        };
        assert_eq!(got, expected, "content mismatch for {fname}");
    }
}

#[cfg(unix)]
#[test]
fn loader_early_binary_precheck_skips_binary_but_keeps_utf16_bom() {
    let dir = scratch("loader-bin-precheck");
    // 96 KiB binary archive with NUL at offset 16.
    let mut bin = vec![b'A'; 96 << 10];
    bin[16] = 0;
    fs::write(dir.join("archive.a"), &bin).expect("bin");

    // 96 KiB UTF-16LE BOM text (contains NUL bytes every second byte, MUST NOT be skipped!).
    let mut u16le = Vec::with_capacity(96 << 10);
    u16le.extend_from_slice(&[0xFF, 0xFE]);
    for _ in 0..48_000 {
        u16le.extend_from_slice(&[b'x', 0]);
    }
    fs::write(dir.join("utf16.txt"), &u16le).expect("u16");

    let mut loader = super::loader::Loader::new(1 << 20, Encoding::Auto, false);
    let bin_path = path_bytes(dir.join("archive.a"));
    let u16_path = path_bytes(dir.join("utf16.txt"));

    // With skip_binary=true: binary file is skipped via 4 KiB pread without allocating/mapping.
    let r_bin = loader.load_checked(&bin_path, true);
    assert!(matches!(r_bin, Ok(None)), "large binary must skip early");

    // With skip_binary=false (explicit operand): binary file is still loaded for binary notice.
    let r_bin_keep = loader.load_checked(&bin_path, false);
    assert!(matches!(r_bin_keep, Ok(Some(b)) if b.len() == bin.len()));

    // UTF-16LE BOM file MUST NOT be skipped by the early NUL check; it decodes to UTF-8.
    let r_u16 = loader.load_checked(&u16_path, true);
    assert!(matches!(r_u16, Ok(Some(b)) if b.len() == 48_000 && b.iter().all(|&c| c == b'x')));
}

#[test]
fn run_ordered_pipelined_preserves_order_and_cancellation() {
    for &n in &[0usize, 1, 5, 64] {
        for &workers in &[1usize, 4] {
            for &cap in &[1usize, 2, 8] {
                let mut seen = Vec::new();
                super::pool::run_ordered_pipelined(
                    n,
                    workers,
                    cap,
                    || 7usize,
                    |st, j| j * 10 + *st,
                    |j, val| {
                        assert_eq!(val, j * 10 + 7);
                        seen.push(j);
                        true
                    },
                );
                let expected: Vec<usize> = (0..n).collect();
                assert_eq!(seen, expected, "n={n} w={workers} cap={cap}");
            }
        }
    }
    // Early cancellation stops emission at item 5 cleanly without hanging.
    let mut seen = Vec::new();
    super::pool::run_ordered_pipelined(
        64,
        4,
        4,
        || (),
        |_, j| j,
        |j, _| {
            seen.push(j);
            j < 5
        },
    );
    assert_eq!(seen, vec![0, 1, 2, 3, 4, 5]);
}

#[test]
fn chunked_fused_line_hits_and_zero_copy_invert_match_serial() {
    // 5 MiB synthetic buffer (> CHUNK_MIN = 4 MiB) to exercise multi-chunk
    // Phase 2c (`-n` fused line hits) and Phase 4 (`-v` zero-copy defer).
    let mut buf = Vec::with_capacity(5 << 20);
    for i in 0..70_000usize {
        if i % 1500 == 17 || i == 69_999 {
            buf.extend_from_slice(format!("row_{i:06}_RARE_MARKER_777_padding_0123456789abcdef0123456789\n").as_bytes());
        } else {
            buf.extend_from_slice(format!("row_{i:06}_normal_data_line_padding_0123456789abcdef0123456789\n").as_bytes());
        }
    }
    let pats = vec![b"RARE_MARKER_777".to_vec()];
    let mut b = default_build();
    b.fixed = true;
    let prog = Arc::new(engine::build(&pats, &b).unwrap());

    // 1. `-n` (exercises Phase 2c fused single-pass L2-tiled line hits)
    let mut o_n = Opts::default();
    o_n.line_number = true;
    let s_n = Searcher {
        p: Arc::clone(&prog),
        o: o_n,
    };
    let mut serial_n = Vec::new();
    let mut noop = |_: &[u8]| {};
    s_n.scan_from(&buf, b"big.log", true, &mut serial_n, 0, &mut noop, 0, None);
    let mut chunked_n = Vec::new();
    let caps_n = super::file_scan::SearchCapabilities::of(&s_n);
    super::file_scan::scan_chunked(&s_n, &caps_n, &buf, b"big.log", true, &mut |bytes: &[u8]| {
        chunked_n.extend_from_slice(bytes);
    });
    assert_eq!(chunked_n, serial_n, "chunked Phase 2c -n diverged from serial");

    // 2. `-v` (exercises Phase 4 zero-copy 4 MiB bulk invert defer)
    let mut o_v = Opts::default();
    o_v.invert = true;
    let s_v = Searcher {
        p: Arc::clone(&prog),
        o: o_v,
    };
    let mut serial_v = Vec::new();
    s_v.scan_from(&buf, b"big.log", false, &mut serial_v, 0, &mut noop, 0, None);
    let mut chunked_v = Vec::new();
    let caps_v = super::file_scan::SearchCapabilities::of(&s_v);
    super::file_scan::scan_chunked(&s_v, &caps_v, &buf, b"big.log", false, &mut |bytes: &[u8]| {
        chunked_v.extend_from_slice(bytes);
    });
    assert_eq!(chunked_v, serial_v, "chunked zero-copy -v diverged from serial");
}
