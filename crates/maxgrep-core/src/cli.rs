//! `maxgrep` — an index-free search engine that chooses its scan strategy from
//! the pattern's own structure and from a probe of the buffer it will search.

use crate::scan::{Opts, Searcher};
use crate::walk::{mmap_floor, Mode, RunResult, Sort, WalkOpts};
use crate::{budget, engine, scan, walk};
use std::io::IsTerminal;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

/// Whether this run is following ripgrep's command line, which it does when it
/// is invoked under ripgrep's own name.
///
/// A project that substituted this binary for `rg` spawns the path it used to
/// spawn, so the name it is reached by is `rg` and the command line it sends is
/// ripgrep's. The two disagree about short flags — `-r` is `--replace` there and
/// `-r` is `--recursive` here, `-L` is `--follow` there and
/// `--files-without-match` here — so which one is in force is decided before
/// the first argument is read, from `argv[0]` alone.
static RG: AtomicBool = AtomicBool::new(false);

/// Whether this run follows ripgrep's command line.
fn rg_mode() -> bool {
    RG.load(Ordering::Relaxed)
}

/// Whether `argv[0]` is ripgrep's own name, which selects that command line.
///
/// The stem alone decides, so `rg`, `rg.exe` and a versioned `rg-15.0.0` all
/// select it, while `maxgrep` and any other name do not.
fn invoked_as_rg(arg0: &[u8]) -> bool {
    let name = match arg0.iter().rposition(|&c| c == b'/' || c == b'\\') {
        Some(i) => &arg0[i + 1..],
        None => arg0,
    };
    let stem = match name.iter().rposition(|&c| c == b'.') {
        Some(0) | None => name,
        Some(i) => &name[..i],
    };
    let stem = match stem.iter().position(|&c| c == b'-') {
        Some(i) => &stem[..i],
        None => stem,
    };
    stem.eq_ignore_ascii_case(b"rg")
}

/// The ripgrep release whose command line this binary follows, which is what
/// `--version` reports beside this binary's own version.
const RG_COMPAT_VERSION: &str = "15.0.0";

/// One argument as text, for the `ignore` crate's matchers, whose patterns and
/// type names are UTF-8 by construction.
fn lossy(b: &[u8]) -> String {
    String::from_utf8_lossy(b).into_owned()
}

/// Whether an operand names a directory, which is what decides whether a
/// ripgrep search covers one file or a tree.
fn is_dir(p: &[u8]) -> bool {
    std::path::Path::new(&lossy(p)).is_dir()
}

/// Whether standard input holds data to search.
///
/// ripgrep searches it when it is a pipe or a regular file, and searches the
/// working directory otherwise: a terminal, a character device like the null
/// device a spawn that ignores standard input attaches, or a closed descriptor
/// all mean there is nothing piped in.
fn stdin_holds_data() -> bool {
    #[cfg(unix)]
    {
        use std::os::fd::AsRawFd;
        let mut st = std::mem::MaybeUninit::<libc::stat>::uninit();
        // SAFETY: `fstat` writes one `stat` into a live, correctly aligned
        // buffer and reads nothing else; the buffer is read only when it says it
        // wrote.
        let ok = unsafe { libc::fstat(std::io::stdin().as_raw_fd(), st.as_mut_ptr()) } == 0;
        if !ok {
            return false;
        }
        // SAFETY: the call above succeeded, so the buffer is initialized.
        let st = unsafe { st.assume_init() };
        let kind = st.st_mode & libc::S_IFMT;
        kind == libc::S_IFIFO || kind == libc::S_IFREG
    }
    #[cfg(windows)]
    {
        use windows_sys::Win32::Storage::FileSystem::{
            GetFileType, FILE_TYPE_DISK, FILE_TYPE_PIPE,
        };
        use windows_sys::Win32::System::Console::{GetStdHandle, STD_INPUT_HANDLE};
        // SAFETY: `GetStdHandle` and `GetFileType` take the handle they are given
        // and read no memory; the standard-input handle is the process's own.
        let kind = unsafe { GetFileType(GetStdHandle(STD_INPUT_HANDLE)) };
        kind == FILE_TYPE_PIPE || kind == FILE_TYPE_DISK
    }
    #[cfg(not(any(unix, windows)))]
    {
        false
    }
}

/// `RIPGREP_CONFIG_PATH`: the arguments a run takes before its command line's.
///
/// The arguments a configuration file contributes, in the order the file names
/// them.
///
/// ripgrep reads them from the file the variable names, one argument per line,
/// with blank lines and lines beginning `#` skipped. A file it cannot read is a
/// warning and not a failure: ripgrep says so and searches anyway, because a
/// stale path in a host's environment must not turn every search into an error.
/// `--no-config` is the flag that asks for none of this, and a run under this
/// binary's own name reads no file at all: the variable is ripgrep's, and so is
/// the command line it configures.
fn config_args() -> Vec<Vec<u8>> {
    let path = match std::env::var_os("RIPGREP_CONFIG_PATH") {
        Some(p) if !p.is_empty() => p,
        _ => return Vec::new(),
    };
    let text = match std::fs::read(&path) {
        Ok(t) => t,
        Err(e) => {
            let msg = format!(
                "maxgrep: failed to read the file specified in RIPGREP_CONFIG_PATH: {}: {}\n",
                lossy(&os_bytes(path)),
                e
            );
            walk::emit_stderr(walk::under_prog(&msg).as_bytes());
            return Vec::new();
        }
    };
    let mut args = Vec::new();
    for line in text.split(|&c| c == b'\n') {
        let line = line.strip_suffix(b"\r").unwrap_or(line);
        // ripgrep trims each line (Unicode whitespace, so a non-breaking space
        // counts) and then skips the blanks and the comments. The line is
        // decoded lossily first, which is what makes an invalid byte a
        // replacement character in the flag it breaks rather than a raw byte.
        let line = String::from_utf8_lossy(line);
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        args.push(line.as_bytes().to_vec());
    }
    args
}

/// `--max-filesize`: a byte count with an optional K, M or G suffix, as
/// ripgrep accepts it.
fn parse_size(v: &[u8]) -> Option<u64> {
    // ripgrep accepts only the upper-case suffixes; a lower-case one is an
    // invalid size there, not a size this build should read.
    let (digits, mult) = match v.last()? {
        b'K' => (&v[..v.len() - 1], 1u64 << 10),
        b'M' => (&v[..v.len() - 1], 1u64 << 20),
        b'G' => (&v[..v.len() - 1], 1u64 << 30),
        _ => (v, 1),
    };
    parse_u64(digits)?.checked_mul(mult)
}

/// `--sort`: `path` orders the results by path and `none` leaves them in
/// traversal order, which is ripgrep's spelling. A file name sorts by its whole
/// path, because a walk's results are paths.
/// `--sort`: the order a run promises its output in.
///
/// `modified` is ripgrep's too, and it sorts by modification time — oldest
/// first, which is what its 15.0.0 and 15.1.0 binaries do, its own help
/// ("newest first") notwithstanding — and by path where two files share one.
fn parse_sort(v: &[u8]) -> Result<Sort, String> {
    match v {
        b"path" => Ok(Sort::Path),
        b"modified" => Ok(Sort::Modified),
        b"accessed" => Ok(Sort::Accessed),
        b"created" => Ok(Sort::Created),
        b"none" => Ok(Sort::None),
        _ => Err(format!(
            "maxgrep: invalid --sort value '{}'; expected none, path, modified, accessed or created\n",
            String::from_utf8_lossy(v)
        )),
    }
}

/// The ripgrep flags this binary does not implement, each because accepting it
/// would answer a different question than the one asked: they change which
/// records are selected, how they are written, or what a count reports.
///
/// A flag that only asks for a different engine, a different buffer or a
/// different table size is not here — those are preferences this binary already
/// resolves its own way, and the answer it gives is the same one.
fn rg_unsupported(name: &[u8]) -> bool {
    const UNSUPPORTED: &[&[u8]] = &[
        b"pre",
        b"pre-glob",
        b"binary",
        b"trim",
        b"ignore-file-case-insensitive",
        b"max-columns",
        b"max-columns-preview",
        b"passthru",
        b"byte-offset",
        b"count-matches",
        b"sortr",
        b"crlf",
        b"auto-hybrid-regex",
        b"stop-on-nonmatch",
        b"one-file-system",
        b"type-clear",
        b"colors",
        b"hyperlink-format",
        b"hostname-bin",
        b"field-match-separator",
        b"field-context-separator",
        b"context-separator",
        b"debug",
        b"trace",
        b"generate",
        // GNU grep's file filters, which this binary's own command line has and
        // ripgrep's does not. A drop-in that quietly applied them would answer a
        // different question than the `rg` it replaced — which refuses them —
        // and a filter is exactly the kind of flag that changes what is
        // searched.
        b"include",
        b"exclude",
        b"exclude-dir",
        // The same rule for the rest of GNU grep's spellings: a run under
        // ripgrep's name must not honour a flag ripgrep would have refused.
        b"recursive",
        b"silent",
        b"basic-regexp",
        b"extended-regexp",
        b"colour",
    ];
    UNSUPPORTED.contains(&name)
}

/// `--encoding`: `none` searches the bytes as they are, `auto` lets a
/// byte-order mark decide, and any other value is an encoding label resolved by
/// the WHATWG label table, so a name means the one thing it means everywhere.
fn parse_encoding(v: &[u8]) -> Result<walk::Encoding, String> {
    match v {
        b"none" => Ok(walk::Encoding::Bytes),
        b"auto" => Ok(walk::Encoding::Auto),
        _ => match encoding_rs::Encoding::for_label(v) {
            Some(e) => Ok(walk::Encoding::Named(e)),
            None => Err(format!(
                "maxgrep: unknown encoding '{}'\n",
                String::from_utf8_lossy(v)
            )),
        },
    }
}

/// The choice of what a run prints: a count, a list of names, a list of names
/// without matches, or the JSON stream. They are one choice rather than four
/// switches, and the last one given wins, which is how ripgrep resolves
/// `--json -l` (names) against `-l --json` (the stream).
fn set_output_mode(o: &mut Opts, run_mode: &mut Mode, mode: u8) {
    o.count = mode == b'c';
    o.files_with = mode == b'l';
    o.files_without = mode == b'L';
    o.json = mode == b'j';
    // The last of these modes wins in ripgrep, so asking for one of them after
    // `--files` or `--type-list` is a search again.
    *run_mode = Mode::Search;
}

/// `--color`: `always` and `ansi` colour unconditionally, `never` does not, and
/// `auto` colours only when stdout is a terminal, which is ripgrep's spelling
/// and its default.
fn parse_color(v: &[u8], out_is_tty: bool, rg: bool) -> Result<bool, String> {
    match v {
        b"always" | b"ansi" => Ok(true),
        b"never" => Ok(false),
        b"auto" => Ok(out_is_tty),
        _ if rg => Err(format!(
            "maxgrep: error parsing flag --color: choice '{}' is unrecognized\n",
            String::from_utf8_lossy(v)
        )),
        _ => Err(format!(
            "maxgrep: invalid --color value '{}'; expected always, ansi, auto or never\n",
            String::from_utf8_lossy(v)
        )),
    }
}

/// The message a short flag with a required value prints when the value is
/// missing: ripgrep's wording under its command line, GNU's under this binary's.
fn missing_value(c: u8, rg: bool) -> String {
    if rg {
        format!(
            "maxgrep: missing value for flag -{}: missing argument for option '-{}'\n",
            c as char, c as char
        )
    } else {
        format!("maxgrep: option requires an argument -- '{}'\n", c as char)
    }
}

/// The message an unknown short flag prints: ripgrep's wording under its
/// command line, GNU's under this binary's.
fn unrecognized_short(c: u8, rg: bool) -> String {
    if rg {
        format!("maxgrep: unrecognized flag -{}\n", c as char)
    } else {
        format!(
            "maxgrep: invalid option -- '{}'\nTry 'maxgrep --help' for more information.\n",
            c as char
        )
    }
}

/// The `--type`/`--type-add` table: 224 built-in definitions, then the user's
/// own, then the selections.
fn build_types(add: &[Vec<u8>], sel: &[(String, bool)]) -> Result<ignore::types::Types, String> {
    let mut b = ignore::types::TypesBuilder::new();
    b.add_defaults();
    for def in add {
        b.add_def(&lossy(def))
            .map_err(|e| format!("maxgrep: invalid type definition '{}': {}\n", lossy(def), e))?;
    }
    for (name, negated) in sel {
        if *negated {
            b.negate(name);
        } else {
            b.select(name);
        }
    }
    b.build().map_err(|e| match e {
        ignore::Error::UnrecognizedFileType(name) => {
            format!("maxgrep: unrecognized file type: {name}\n")
        }
        e => format!("maxgrep: {e}\n"),
    })
}

/// The `--glob`/`--iglob` overrides: ripgrep's gitignore-style globs, where the
/// last glob that matches decides and a whitelist entry is searched even where
/// an ignore file would exclude it.
fn build_overrides(
    globs: &[(Vec<u8>, bool)],
    glob_ci: bool,
) -> Result<ignore::overrides::Override, String> {
    let mut b = ignore::overrides::OverrideBuilder::new(".");
    for (g, ci) in globs {
        b.case_insensitive(glob_ci || *ci)
            .map_err(|e| format!("maxgrep: {e}\n"))?;
        b.add(&lossy(g)).map_err(|e| format!("maxgrep: {e}\n"))?;
    }
    b.build().map_err(|e| format!("maxgrep: {e}\n"))
}

/// The help this binary prints when it is invoked under ripgrep's own name.
///
/// It is not ripgrep's text — that is ripgrep's to write — but it is its shape:
/// the same usage lines, and a flag list that is the set this build actually
/// implements. Every other flag ripgrep spells that this build does not is
/// refused by name, so a reader of this list never has to guess which of them
/// would have been honoured silently.
const RG_USAGE: &str = "\
maxgrep — an index-free search engine that follows ripgrep's command line

USAGE:
    rg [OPTIONS] PATTERN [PATH ...]
    rg [OPTIONS] -e PATTERN ... [PATH ...]
    rg [OPTIONS] -f PATTERNFILE ... [PATH ...]
    rg [OPTIONS] --files [PATH ...]
    rg [OPTIONS] --type-list
    command | rg [OPTIONS] PATTERN
    rg [OPTIONS] --help
    rg [OPTIONS] --version

A directory operand is searched recursively; with no operand the working
directory is searched, unless standard input is a pipe or a regular file, which
is searched instead. Exit status is 0 when something matched, 1 when nothing
did, and 2 on an error.

PATTERN SELECTION
    -e, --regexp=PATTERN       use PATTERN for matching (repeatable)
    -f, --file=PATFILE         read patterns from PATFILE, one per line
    -i, --ignore-case          case-insensitive matching
    -s, --case-sensitive       case-sensitive matching (the default)
    -S, --smart-case           case-insensitive unless a pattern has uppercase
    -w, --word-regexp          match whole words only
    -x, --line-regexp          match whole lines only
    -F, --fixed-strings        treat patterns as literal strings
    -P, --pcre2                use PCRE2: look-around, backreferences
        --pcre2-unicode        Unicode mode for -P (default)
        --no-pcre2-unicode     byte mode for -P
    -U, --multiline            let a pattern match across lines
        --multiline-dotall     let `.` match a line terminator under -U
    -v, --invert-match         select non-matching lines
    -m, --max-count=NUM        stop after NUM matching lines per file

OUTPUT
    -n, --line-number          prefix each line with its line number
    -N, --no-line-number       drop the line number
    -H, --with-filename        print the file name with each match
    -I, --no-filename          suppress the file name prefix
    -c, --count               print a count of matching lines per file
    -l, --files-with-matches   print only the names of files with matches
        --files-without-match  print only the names of files without matches
    -o, --only-matching        print only the matched parts
        --column               print the column of the first match
        --vimgrep              one line per match, with line, column and path
    -r, --replace=STR          print each match replaced, with $0, $1, $name
    -A, --after-context=NUM    print NUM lines after each match
    -B, --before-context=NUM   print NUM lines before each match
    -C, --context=NUM          print NUM lines around each match
        --heading              print the file name on a line of its own
    -p, --pretty               --color=always --heading --line-number
        --color=WHEN           always, ansi, auto or never (default: auto)
        --json                 print records as JSON objects, one per line
        --stats                print a summary of the search
    -q, --quiet                print nothing; exit 0 on the first match
        --files                print the files that would be searched
        --type-list            print the file types and their globs

PATHS AND FILTERS
    -g, --glob=GLOB            include or exclude paths matching GLOB
        --iglob=GLOB           the same, case-insensitively
        --glob-case-insensitive
    -t, --type=TYPE            search only files of TYPE
    -T, --type-not=TYPE        skip files of TYPE
        --type-add=TYPE:GLOBS  add a type definition
        --hidden               search hidden files and directories
    -u, --unrestricted         lower the filters one level per use
        --no-ignore            do not respect ignore files
        --no-ignore-vcs        --no-ignore-dot     --no-ignore-global
        --no-ignore-exclude    --no-ignore-parent  --no-ignore-files
        --ignore-file=PATH     add a gitignore-format file
        --require-git          --no-require-git
    -L, --follow               follow symbolic links
    -d, --max-depth=NUM        descend at most NUM directories
        --max-filesize=SIZE    skip files larger than SIZE
        --sort=SORTBY          none, path or modified
        --null                 print a NUL after each path
    -z, --search-zip           search compressed files
    -a, --text                 search binary files as text
        --binary               search binary files (default)
    -E, --encoding=ENC         read files with the named encoding
        --no-messages          suppress error messages
    -j, --threads=NUM          threads to use
        --no-config            do not read a configuration file
    -h, --help                 print this help
    -V, --version              print version information
";

/// `--version`: ripgrep's own first line when this run follows ripgrep's
/// command line, with this binary's name and version in the parenthetical, so a
/// caller that reads a version out of the first line gets one and a reader can
/// still tell which of the two they have.
fn print_version() {
    let mut s = String::new();
    if rg_mode() {
        s.push_str(&format!(
            "ripgrep {} (maxgrep {})\n\ncompat:maxgrep {} answers the ripgrep {} command line; the version above is the command line's and not this binary's\n",
            RG_COMPAT_VERSION,
            env!("CARGO_PKG_VERSION"),
            env!("CARGO_PKG_VERSION"),
            RG_COMPAT_VERSION
        ));
        #[cfg(feature = "pcre2")]
        {
            s.push_str("features:+pcre2\n\n");
            walk::emit_stdout(s.as_bytes());
            print_pcre2_version();
            return;
        }
        #[cfg(not(feature = "pcre2"))]
        {
            s.push_str("features:-pcre2\n");
        }
    } else {
        s.push_str(&format!("maxgrep {}\n", env!("CARGO_PKG_VERSION")));
    }
    walk::emit_stdout(s.as_bytes());
}

fn print_pcre2_version() {
    #[cfg(feature = "pcre2")]
    {
        let (major, minor) = pcre2::version();
        let mut builder = pcre2::bytes::RegexBuilder::new();
        builder.jit(true);
        let jit = match builder.build("a") {
            Ok(_) => "available",
            Err(_) => "unavailable",
        };
        let line = format!("PCRE2 {major}.{minor} is available (JIT is {jit})\n");
        walk::emit_stdout(line.as_bytes());
    }
    #[cfg(not(feature = "pcre2"))]
    {
        walk::emit_stdout(b"PCRE2 is not available in this lean build.\n");
    }
}

const USAGE: &str = "\
usage: maxgrep [OPTIONS] PATTERN [FILE ...]
       maxgrep [OPTIONS] -e PATTERN ... [FILE ...]
       maxgrep [OPTIONS] -r PATTERN [PATH ...]

Pattern selection:
  -e, --regexp=PATTERN      use PATTERN for matching (repeatable)
  -f, --file=PATFILE        read patterns from PATFILE, one per line
  -i, --ignore-case         case-insensitive match
  -S, --smart-case          case-insensitive unless a pattern has an uppercase
  -s, --case-sensitive      case-sensitive match
  -w, --word-regexp         match whole words only
  -x, --line-regexp         match whole lines only
  -F, --fixed-strings       patterns are literal strings
  -P, --pcre2               use PCRE2: look-around, backreferences, recursion
      --pcre2-unicode       Unicode mode for -P (default)
      --no-pcre2-unicode    byte mode for -P: ASCII classes, one byte per `.`
  -E, --extended-regexp     ERE (the default)
  -G, --basic-regexp        alias for -E
  -v, --invert-match        select non-matching lines

Output control:
  -c, --count               print a count of matching lines per file
  -l, --files-with-matches  print only names of files with matches
  -L, --files-without-match print only names of files without matches
  -o, --only-matching       print only the matched parts
  -n, --line-number         prefix each line with its line number
      --column              prefix each line with the column of its match
      --vimgrep             one line per match, with line, column and file name
      --replace=STR         print each match replaced, with $0, $1 and $name
      --heading             print the file name on a line of its own
      --color[=WHEN]        always, ansi, auto or never (default: auto)
      --stats               print search statistics after the results
      --json                print one JSON object per record, and a summary
      --sort=SORT           path or none; path orders the results by path
  -H, --with-filename       print the file name for each match
  -h, --no-filename         suppress file name prefixes
  -q, --quiet, --silent     suppress all normal output
  -m, --max-count=N         stop after N matching lines per file
  -A, --after-context=N     print N lines after a match
  -B, --before-context=N    print N lines before a match
  -C, --context=N           print N lines of context
  -Z, -0, --null            print NUL after a file name
  -z, --search-zip          search compressed files (gzip)
      --null-data           treat records as NUL-separated

Input control:
  -U, --multiline           let a pattern match across records
      --multiline-dotall    with -U, let `.` match a record separator
      --encoding=NAME       read files as NAME (auto, none, utf-16le, ...)

File selection:
  -r, -R, --recursive       search directories recursively
  -g, --glob=GLOB           search paths matching GLOB; `!` excludes (repeatable)
      --iglob=GLOB          as --glob, matched case insensitively
      --glob-case-insensitive  match every --glob case insensitively
  -t, --type=TYPE           search only files of TYPE (repeatable)
  -T, --type-not=TYPE       skip files of TYPE
      --type-add=TYPESPEC   define a type, NAME:GLOB or NAME:include:OTHER
      --type-list           print all file types and their globs, then exit
      --include=GLOB        search only files matching GLOB
      --exclude=GLOB        skip files matching GLOB
      --exclude-dir=GLOB    skip directories matching GLOB
      --no-ignore           do not read .gitignore / .ignore / .rgignore
      --no-ignore-vcs       do not read .gitignore or .git/info/exclude
      --no-ignore-dot       do not read .ignore or .rgignore
      --no-ignore-global    do not read the global gitignore
      --no-ignore-exclude   do not read .git/info/exclude
      --no-ignore-parent    do not read ignore files above the search path
      --ignore-file=PATH    read rules from PATH, above every ignore file
      --require-git         read git rules only inside a repository
      --hidden              search hidden files and directories too
  -u, --unrestricted        --no-ignore; twice also --hidden; thrice also -a
  -d, --max-depth=N         descend at most N levels below each operand
      --max-filesize=NUM    skip files larger than NUM bytes (K, M, G suffix)
      --buffer-hint=NUM     work within NUM bytes of heap (K, M, G suffix);
                            default: resolved from the cgroup, the address-space
                            limit, or the machine's free memory. `--mem-budget` is
                            the same flag under the name it had before 0.1.3
      --mem-report          print the memory the run resolved to work with, then
                            exit
  -j, --threads=N           search with N threads
  -a, --text                treat binary files as text
  -I                        skip binary files (default)
  -s, --no-messages         suppress error messages

Other:
      --help                show this help and exit
  -V, --version             show version and exit
";

static EMBED_LOCK: Mutex<()> = Mutex::new(());

/// Execute the full `maxgrep` / `rg` / `grep` CLI inside an embedded shell or resident daemon.
///
/// Routes all stdout/stderr through `sink`, optionally feeds `stdin_slice` as piped input
/// (without touching OS fd 0), and resets all per-run global state cleanly.
pub fn run_embedded(
    prog_name: &'static str,
    args: &[Vec<u8>],
    rg_default: bool,
    stdin_slice: Option<&[u8]>,
    is_tty: bool,
    sink: Arc<dyn walk::OutputSink>,
) -> i32 {
    let _guard = EMBED_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let prev_sink = walk::swap_output_sink(Some(sink));
    scan::reset_scan_state();
    walk::reset_output_state();
    walk::reset_max_threads();
    walk::set_path_sep(b'/');
    walk::set_out_sep(0);

    let mut rg = rg_default;
    match dialect(args.iter()) {
        Some(Ok(Some(forced))) => rg = forced,
        Some(Ok(None)) => {}
        Some(Err(msg)) => {
            walk::emit_stderr(msg.as_bytes());
            walk::swap_output_sink(prev_sink);
            return 2;
        }
        None => {}
    }
    RG.store(rg, Ordering::Relaxed);
    walk::set_prog(if rg { "rg" } else { prog_name });
    if rg && cfg!(windows) {
        walk::set_path_sep(b'\\');
    }

    let code = match run_inner(args, stdin_slice, is_tty) {
        Ok(c) => c,
        Err(msg) => {
            walk::emit_stderr(walk::under_prog(&msg).as_bytes());
            2
        }
    };
    walk::swap_output_sink(prev_sink);
    code
}

/// Standalone direct entry (when invoked directly as `rg`/`maxgrep` without embedded capture).
pub fn run_direct(arg0: &[u8], args: &[Vec<u8>]) -> i32 {
    let _guard = EMBED_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    scan::reset_scan_state();
    walk::reset_output_state();
    walk::reset_max_threads();
    walk::set_path_sep(b'/');
    walk::set_out_sep(0);
    let mut rg = invoked_as_rg(arg0);
    match dialect(args.iter()) {
        Some(Ok(Some(forced))) => rg = forced,
        Some(Ok(None)) => {}
        Some(Err(msg)) => {
            walk::emit_stderr(msg.as_bytes());
            return 2;
        }
        None => {
            if let Some(v) = std::env::var_os("MAXGREP_DIALECT") {
                let v = os_bytes(v);
                match parse_dialect(&v) {
                    Some(Ok(Some(forced))) => rg = forced,
                    Some(Ok(None)) => {}
                    _ => {
                        let m = format!(
                            "maxgrep: MAXGREP_DIALECT names '{}'; expected rg or native\n",
                            String::from_utf8_lossy(&v)
                        );
                        walk::emit_stderr(m.as_bytes());
                        return 2;
                    }
                }
            }
        }
    }
    RG.store(rg, Ordering::Relaxed);
    walk::set_prog(if rg { "rg" } else { "maxgrep" });
    if rg && cfg!(windows) {
        walk::set_path_sep(b'\\');
    }
    match run_inner(args, None, std::io::stdout().is_terminal()) {
        Ok(code) => code,
        Err(msg) => {
            walk::emit_stderr(walk::under_prog(&msg).as_bytes());
            2
        }
    }
}

/// `--dialect=NAME` on the command line, as the force this run obeys.
///
/// Read before the arguments are parsed, because which command line they are
/// parsed by is what it decides. `Some(Ok(None))` is `auto`: the name this
/// binary was invoked as keeps deciding.
fn dialect<'a>(args: impl Iterator<Item = &'a Vec<u8>>) -> Option<Result<Option<bool>, String>> {
    let mut args = args.peekable();
    while let Some(a) = args.next() {
        // Everything after `--` is an operand, so a `--dialect` there names a
        // path and not this run's command line.
        if a == b"--" {
            return None;
        }
        let value: &[u8] = if let Some(v) = a.strip_prefix(b"--dialect=") {
            v
        } else if a == b"--dialect" {
            match args.peek() {
                Some(v) => v,
                None => {
                    return Some(Err(
                        "maxgrep: option '--dialect' requires an argument\n".into()
                    ))
                }
            }
        } else {
            continue;
        };
        return Some(parse_dialect(value).unwrap_or_else(|| {
            Err(format!(
                "maxgrep: --dialect names '{}'; expected rg, native or auto\n",
                String::from_utf8_lossy(value)
            ))
        }));
    }
    None
}

/// Which command line a dialect name asks for: `Some(true)` for ripgrep's,
/// `Some(false)` for this binary's own, and `None` for `auto`, which leaves the
/// decision to the name this binary was invoked as.
fn parse_dialect(v: &[u8]) -> Option<Result<Option<bool>, String>> {
    match v {
        b"rg" => Some(Ok(Some(true))),
        b"native" | b"maxgrep" => Some(Ok(Some(false))),
        b"auto" => Some(Ok(None)),
        _ => None,
    }
}

#[cfg(unix)]
fn os_bytes(s: std::ffi::OsString) -> Vec<u8> {
    use std::os::unix::ffi::OsStringExt;
    s.into_vec()
}

#[cfg(not(unix))]
fn os_bytes(s: std::ffi::OsString) -> Vec<u8> {
    s.to_string_lossy().into_owned().into_bytes()
}

/// Whether a pattern states an uppercase character, which is what makes `-S`
/// search the whole pattern set exactly.
///
/// The bytes are the pattern as it was written, so an escape that names an
/// uppercase byte counts: `\x41`, `\x{41}`, `\u0041` and `\u{41}` are all `A`,
/// and ripgrep searches each of them exactly where a scan for an uppercase byte
/// finds nothing and folds the case.
///
/// A class that is one POSIX class on its own also counts, measured rather than
/// derived: `[[:upper:]]` and `[[:lower:]]` are searched exactly by ripgrep and
/// `[[:upper:]x]`, `[x[:upper:]]` and `[[:alpha:]]` are not, which is the
/// distinction between a class whose only content is a named class and one that
/// says anything else.
fn states_uppercase(pat: &[u8]) -> bool {
    if pat.starts_with(b"[[:") && pat.ends_with(b":]]") && pat.len() > 6 {
        let name = &pat[3..pat.len() - 3];
        if !name.is_empty() && name.iter().all(|c| c.is_ascii_lowercase()) {
            return true;
        }
    }
    let mut i = 0usize;
    while i < pat.len() {
        let b = pat[i];
        if b == b'\\' {
            let (c, span) = escape_char(&pat[i..]);
            if c.is_some_and(|c| c.is_ascii_uppercase()) {
                return true;
            }
            i += span.max(1);
            continue;
        }
        if b.is_ascii_uppercase() {
            return true;
        }
        i += 1;
    }
    false
}

/// The ASCII byte an escape at the start of `pat` names, and how many of its
/// bytes the escape occupies. `(None, n)` for an escape that names no ASCII
/// byte, which is every other one: `\n`, `\w`, `\p{...}`, and a `\u` above
/// `0x7f`.
fn escape_char(pat: &[u8]) -> (Option<u8>, usize) {
    let hex = |s: &[u8]| -> Option<u8> {
        let s = std::str::from_utf8(s).ok()?;
        u8::from_str_radix(s, 16).ok()
    };
    let width = match pat.get(1) {
        Some(b'x') => 2,
        Some(b'u') => 4,
        _ => return (None, 2),
    };
    if pat.get(2) == Some(&b'{') {
        return match pat[3..].iter().position(|&c| c == b'}') {
            Some(j) => (hex(&pat[3..3 + j]), j + 5),
            // An unterminated brace is the parser's error to report.
            None => (None, pat.len()),
        };
    }
    let end = (2 + width).min(pat.len());
    (hex(&pat[2..end]), end)
}

fn parse_u64(b: &[u8]) -> Option<u64> {
    // ripgrep parses flag values through Rust's integer parser, which accepts a
    // leading '+'; its help and this binary's both say NUM.
    let b = b.strip_prefix(b"+").unwrap_or(b);
    if b.is_empty() {
        return None;
    }
    let mut n: u64 = 0;
    for &c in b {
        if !c.is_ascii_digit() {
            return None;
        }
        n = n.checked_mul(10)?.checked_add((c - b'0') as u64)?;
    }
    Some(n)
}

/// `--stats`: ripgrep's summary, printed after the results and preceded by a
/// blank line, to stdout. The counters are global because the three writers that
/// reach stdout each see only their own blocks; this reads them once, at the end
/// of the run.
fn print_stats(elapsed: std::time::Duration) {
    use std::sync::atomic::Ordering::Relaxed;
    let s = &scan::STATS;
    let line = |out: &mut Vec<u8>, label: &str, n: u64| {
        out.extend_from_slice(n.to_string().as_bytes());
        out.push(b' ');
        out.extend_from_slice(label.as_bytes());
        out.push(b'\n');
    };
    let mut out = Vec::with_capacity(256);
    out.push(b'\n');
    line(&mut out, "matches", s.matches.load(Relaxed));
    line(&mut out, "matched lines", s.matched_lines.load(Relaxed));
    line(
        &mut out,
        "files contained matches",
        s.files_with_matches.load(Relaxed),
    );
    line(&mut out, "files searched", s.files_searched.load(Relaxed));
    line(&mut out, "bytes printed", s.bytes_printed.load(Relaxed));
    line(&mut out, "bytes searched", s.bytes_searched.load(Relaxed));
    let seconds = |nanos: u64| format!("{:.6}", nanos as f64 / 1e9);
    out.extend_from_slice(seconds(s.search_nanos.load(Relaxed)).as_bytes());
    out.extend_from_slice(b" seconds spent searching\n");
    out.extend_from_slice(seconds(elapsed.as_nanos() as u64).as_bytes());
    out.extend_from_slice(b" seconds total\n");
    // Written straight to stdout: `write_out` counts what it writes, and the
    // summary is not part of the bytes it reports.
    walk::emit_stdout(&out);
}

/// A nanosecond count as ripgrep's `summary` writes it: the alphabetical
/// `human, nanos, secs` its own map order gives.
fn json_elapsed_into(out: &mut Vec<u8>, nanos: u64) {
    out.extend_from_slice(
        format!(
            "{{\"human\":\"{:.6}s\",\"nanos\":{},\"secs\":{}}}",
            nanos as f64 / 1e9,
            nanos % 1_000_000_000,
            nanos / 1_000_000_000
        )
        .as_bytes(),
    );
}

/// `--json`: the run's `summary` object, the last line of the stream. Its two
/// objects use the orders ripgrep writes: the outer one is `data` then `type`,
/// and both inner maps are alphabetical, unlike a file's own `end` object.
fn print_json_summary(elapsed: std::time::Duration) {
    use std::sync::atomic::Ordering::Relaxed;
    let s = &scan::STATS;
    let mut out = Vec::with_capacity(320);
    out.extend_from_slice(b"{\"data\":{\"elapsed_total\":");
    json_elapsed_into(&mut out, elapsed.as_nanos() as u64);
    out.extend_from_slice(b",\"stats\":{");
    out.extend_from_slice(
        format!(
            "\"bytes_printed\":{},\"bytes_searched\":{},\"elapsed\":",
            s.bytes_printed.load(Relaxed),
            s.bytes_searched.load(Relaxed)
        )
        .as_bytes(),
    );
    json_elapsed_into(&mut out, s.search_nanos.load(Relaxed));
    out.extend_from_slice(
        format!(
            ",\"matched_lines\":{},\"matches\":{},\"searches\":{},\"searches_with_match\":{}}}}},\"type\":\"summary\"}}\n",
            s.matched_lines.load(Relaxed),
            s.matches.load(Relaxed),
            s.files_searched.load(Relaxed),
            s.files_with_matches.load(Relaxed)
        )
        .as_bytes(),
    );
    walk::emit_stdout(&out);
}

fn run_inner(args: &[Vec<u8>], stdin_slice: Option<&[u8]>, out_is_tty: bool) -> Result<i32, String> {
    let rg = rg_mode();
    let mut o = Opts::default();
    let mut patterns: Vec<Vec<u8>> = Vec::new();
    let mut fixed = false;
    let mut ci = false;
    let mut word = false;
    let mut line_regexp = false;
    let mut recursive = false;
    let mut follow = false;
    let mut with_filename: Option<bool> = None;
    // `--no-column`: the column was asked to be off, which `--vimgrep` must not
    // turn back on.
    let mut no_column = false;
    // `-A`, `-B` and `-C`: the window the run prints around a match. They are
    // read as three separate options and resolved once, after the arguments are
    // read, the way ripgrep and GNU grep resolve them.
    let mut after_opt: Option<usize> = None;
    let mut before_opt: Option<usize> = None;
    let mut context_opt: Option<usize> = None;
    let mut no_ignore = false;
    let mut hidden = false;
    let mut include: Vec<Vec<u8>> = Vec::new();
    let mut exclude: Vec<Vec<u8>> = Vec::new();
    let mut exclude_dir: Vec<Vec<u8>> = Vec::new();
    let mut skip_binary = true;
    // ripgrep's scope flags. Each is built once, after the arguments are read,
    // and applied only while files are being listed: an invocation that does
    // not pass them carries exactly the cost it carried before they existed.
    let mut globs: Vec<(Vec<u8>, bool)> = Vec::new();
    let mut glob_ci = false;
    let mut type_add: Vec<Vec<u8>> = Vec::new();
    let mut type_sel: Vec<(String, bool)> = Vec::new();

    let mut pattern_files: Vec<Vec<u8>> = Vec::new();
    let mut smart_case = false;
    let mut unrestricted = 0u32;
    // `--multiline-dotall`: with `-U`, `.` also matches the record separator.
    let mut dotall = false;
    // `-P`: compile with PCRE2, which is the only engine that can run a
    // look-around or a backreference. It searches in Unicode mode unless
    // `--no-pcre2-unicode` takes UTF and the character properties away together.
    let mut pcre2 = false;
    // `--engine=auto`: try the automaton engines and fall back to PCRE2 when the
    // pattern cannot be compiled there. `-P`/`--engine=pcre2` and
    // `--engine=default` are the two explicit answers and both clear this.
    let mut engine_auto = false;
    let mut pcre2_unicode = true;
    // Ignore-source switches, `--ignore-file` and `--require-git`, plus the two
    // scan-scope flags. Every one of them is read while a chain or a listing is
    // built, never per record.
    let mut no_ignore_vcs = false;
    let mut no_ignore_dot = false;
    let mut no_ignore_global = false;
    let mut no_ignore_exclude = false;
    let mut no_ignore_parent = false;
    let mut ignore_files: Vec<Vec<u8>> = Vec::new();
    let mut require_git = false;
    let mut max_depth: Option<usize> = None;
    let mut max_filesize: Option<u64> = None;
    let mut threads: Option<usize> = None;
    let mut mem_budget: Option<u64> = None;
    let mut mem_report = false;
    // `--regex-size-limit` and `--dfa-size-limit`: the two compilation ceilings,
    // left to this build's own defaults when they are not given.
    let mut regex_size_limit: Option<usize> = None;
    let mut dfa_size_limit: Option<usize> = None;
    // `-f -`: the patterns came from standard input, which is therefore spent.
    let mut patterns_from_stdin = false;
    // Whether `-e` or `-f` named the patterns. A pattern file that holds no
    // pattern leaves nothing to search for, which is an error in ripgrep and
    // GNU grep both — not a request to read the first operand as one.
    let mut pattern_given = false;
    // `--no-mmap`: a file is copied into the heap rather than mapped. On by
    // default, and only a Unix build can map at all.
    let mut mmap = true;
    // `--sort`: order the results, which costs the parallelism the walk would
    // otherwise have, as it does in ripgrep.
    let mut sort = Sort::None;
    let mut mode = Mode::Search;
    let mut no_ignore_files = false;
    let mut no_require_git = false;
    let mut include_zero = false;

    // ripgrep reads a configuration file named by `RIPGREP_CONFIG_PATH` and
    // takes its arguments before the command line's, unless `--no-config` says
    // not to. The scan is for that flag alone, so the file can be read before
    // the arguments it is prepended to are parsed.
    let mut all: Vec<Vec<u8>>;
    let mut args: &[Vec<u8>] = args;
    if rg && !args.iter().any(|a| a == b"--no-config") {
        let cfg = config_args();
        if !cfg.is_empty() {
            all = cfg;
            all.extend_from_slice(args);
            args = &all;
        }
    }

    let mut i = 0usize;
    // Operands collected here rather than after the loop: a flag is read
    // wherever it stands, so `rg alpha -n dir` and `grep -c alpha dir -n` mean
    // what they mean in ripgrep and GNU grep, whose own readers both permute.
    // Only `--` ends the options, and everything after it is an operand.
    let mut operands: Vec<Vec<u8>> = Vec::new();
    while i < args.len() {
        let a: &[u8] = &args[i];
        if a == b"--" {
            i += 1;
            operands.extend_from_slice(&args[i..]);
            break;
        }
        if a.is_empty() || a[0] != b'-' || a == b"-" {
            operands.push(a.to_vec());
            i += 1;
            continue;
        }
        if a.starts_with(b"--") {
            let (name, inline) = match a.iter().position(|&c| c == b'=') {
                Some(p) => (&a[2..p], Some(&a[p + 1..])),
                None => (&a[2..], None),
            };
            // A value-taking long option either carries `=VALUE` or consumes
            // the next argument.
            macro_rules! val {
                () => {
                    match inline {
                        Some(v) => v.to_vec(),
                        None => {
                            i += 1;
                            if i >= args.len() {
                                let name = String::from_utf8_lossy(name);
                                return Err(if rg {
                                    format!(
                                        "maxgrep: missing value for flag --{name}: missing argument for option '--{name}'\n"
                                    )
                                } else {
                                    format!("maxgrep: option '--{name}' requires an argument\n")
                                });
                            }
                            args[i].clone()
                        }
                    }
                };
            }
            macro_rules! num {
                () => {{
                    let v = val!();
                    match parse_u64(&v) {
                        Some(n) => n as usize,
                        None => {
                            return Err(format!(
                                "maxgrep: invalid argument '{}'\n",
                                String::from_utf8_lossy(&v)
                            ))
                        }
                    }
                }};
            }
            macro_rules! size {
                () => {{
                    let v = val!();
                    match parse_size(&v) {
                        Some(n) => n,
                        None => {
                            return Err(format!(
                                "maxgrep: invalid size '{}'\n",
                                String::from_utf8_lossy(&v)
                            ))
                        }
                    }
                }};
            }
            // A flag this binary's own line has and ripgrep's does not is refused
            // here rather than in the fallback, because those are exactly the
            // flags with an arm below: `--include` would otherwise be applied
            // silently under ripgrep's name, where ripgrep refuses it.
            if rg && rg_unsupported(name) {
                return Err(format!(
                    "maxgrep: '--{}' is not implemented by this build\n",
                    String::from_utf8_lossy(name)
                ));
            }
            match name {
                b"regexp" => {
                    pattern_given = true;
                    patterns.push(val!())
                }
                // `-i` and `-S` are one answer or the other, and ripgrep's
                // command line lets the later one win: `-S -i` searches case
                // insensitively, and `-i -S` searches a pattern with an
                // uppercase letter exactly. This binary's own line takes `-i`
                // and `-S` together, and there `-i` decides.
                b"ignore-case" => {
                    if rg {
                        smart_case = false;
                    }
                    ci = true;
                }
                b"invert-match" => o.invert = true,
                // The `--no-` forms ripgrep has for the flags this binary
                // implements. Each names the behaviour this build already has or
                // turns one off, so each is answered rather than refused: a
                // search that asked for no case folding, no fixed strings, no
                // hidden entries, no decompression or no inversion gets exactly
                // that.
                //
                // `--no-unicode` is the one that has something to turn off: the
                // automaton engines are byte engines already, but PCRE2 is a
                // Unicode engine unless it is told otherwise, and ripgrep's
                // `--no-unicode` turns that off too. A `-P` search that asked
                // for byte semantics must get byte semantics.
                b"no-unicode" => pcre2_unicode = false,
                b"no-invert-match" => o.invert = false,
                b"no-fixed-strings" => fixed = false,
                b"no-hidden" => hidden = false,
                b"no-search-zip" => o.zip = false,
                // This binary reports nothing about ignore files, so there is
                // nothing for the flag to suppress.
                b"no-ignore-messages" => {}
                b"count" => set_output_mode(&mut o, &mut mode, b'c'),
                b"files-with-matches" => set_output_mode(&mut o, &mut mode, b'l'),
                b"files-without-match" => set_output_mode(&mut o, &mut mode, b'L'),
                b"line-number" => {
                    o.line_number = true;
                    o.no_line_number = false;
                }
                b"only-matching" => o.only_matching = true,
                b"quiet" | b"silent" => o.quiet = true,
                // `-w` and `-x` are one boundary or the other, and ripgrep's
                // command line lets the later one win: `-x -w` searches for whole
                // words. GNU grep's own line takes both at once, and there `-x`
                // already decides the answer, so only ripgrep's line makes them
                // exclusive.
                b"word-regexp" => {
                    if rg {
                        line_regexp = false;
                    }
                    word = true;
                }
                b"line-regexp" => {
                    if rg {
                        word = false;
                    }
                    line_regexp = true;
                }
                b"fixed-strings" => fixed = true,
                b"extended-regexp" | b"basic-regexp" => fixed = false,
                b"max-count" => o.max_count = Some(num!() as u64),
                b"after-context" => after_opt = Some(num!()),
                b"before-context" => before_opt = Some(num!()),
                b"context" => context_opt = Some(num!()),
                b"with-filename" => with_filename = Some(true),
                b"no-filename" => with_filename = Some(false),
                b"recursive" => recursive = true,
                b"include" => include.push(val!()),
                b"exclude" => exclude.push(val!()),
                b"exclude-dir" => exclude_dir.push(val!()),
                b"no-ignore" => {
                    no_ignore = true;
                    no_ignore_vcs = true;
                    no_ignore_dot = true;
                    no_ignore_global = true;
                    no_ignore_exclude = true;
                    no_ignore_parent = true;
                }
                b"no-ignore-vcs" => no_ignore_vcs = true,
                b"no-ignore-dot" => no_ignore_dot = true,
                b"no-ignore-global" => no_ignore_global = true,
                b"no-ignore-exclude" => no_ignore_exclude = true,
                b"no-ignore-parent" => no_ignore_parent = true,
                b"ignore-file" => ignore_files.push(val!()),
                b"require-git" => require_git = true,
                b"max-depth" | b"maxdepth" => max_depth = Some(num!()),
                b"max-filesize" => max_filesize = Some(size!()),
                // This binary's own name for how much memory the run works with,
                // and the spelling it had before 0.1.3. The old one promised a
                // ceiling it is not: it sizes the windows, the tables and the
                // walk's batches, and it bounds the text `-z` and `--encoding`
                // produce, but it does not cap an allocation a mode's own output
                // decides. Both spellings are one flag.
                b"buffer-hint" | b"mem-budget" => {
                    let v = size!();
                    // A hint of zero is not a hint: every consumer reads 0 as "no
                    // limit", so accepting it would switch the limit off while
                    // looking like the tightest possible setting.
                    if v == 0 {
                        return Err(format!(
                            "maxgrep: --{} must name a size above zero\n",
                            String::from_utf8_lossy(name)
                        ));
                    }
                    mem_budget = Some(v);
                }
                b"mem-report" => mem_report = true,
                b"threads" => threads = Some(num!().max(1)),
                b"hidden" => hidden = true,
                // `--sort-files` is `--sort=path`, which is what ripgrep's own
                // help says it is.
                b"sort-files" => sort = Sort::Path,
                // `--path-separator`: the byte printed between the components of
                // a path, one byte as ripgrep requires. It changes the printed
                // path only — the walk still joins and opens with the
                // platform's own separator, so a tree is searched under any
                // requested byte.
                b"path-separator" => {
                    let v = val!();
                    if v.len() != 1 {
                        return Err(format!(
                            "maxgrep: --path-separator requires a single byte, not '{}'\n",
                            String::from_utf8_lossy(&v)
                        ));
                    }
                    walk::set_out_sep(v[0]);
                }
                // `--unicode` asks for Unicode case folding and word tests,
                // which this build does not have: its `-i` folds ASCII and its
                // `-w` tests ASCII word bytes, as its own README says. Answered
                // by name rather than accepted, because accepting it would
                // promise a language the search does not have. Its inverse is
                // what this build does, and is accepted above.
                b"unicode" => {
                    return Err("maxgrep: '--unicode' is not implemented by this build; \
                         case folding and the word test are ASCII here\n"
                        .into())
                }
                // `--follow` is what the usage text lists and what `-L` spells
                // where this run follows ripgrep's command line; both reach the
                // same walk option, as they do in ripgrep.
                b"follow" => follow = true,
                b"glob" => globs.push((val!(), glob_ci)),
                b"iglob" => globs.push((val!(), true)),
                b"glob-case-insensitive" => glob_ci = true,
                b"type" => type_sel.push((lossy(&val!()), false)),
                b"type-not" => type_sel.push((lossy(&val!()), true)),
                b"type-add" => type_add.push(val!()),
                b"type-list" => {
                    mode = Mode::TypeList;
                    o.count = false;
                    o.files_with = false;
                    o.files_without = false;
                    o.json = false;
                }
                b"file" => {
                    pattern_given = true;
                    pattern_files.push(val!())
                }
                b"smart-case" => {
                    if rg {
                        ci = false;
                    }
                    smart_case = true;
                }
                // `-s`, which ripgrep also spells in full. It is the switch that
                // undoes `-i` and `-S` that came before it, so it is where the
                // last flag to speak about case wins.
                b"case-sensitive" => {
                    ci = false;
                    smart_case = false;
                }
                b"unrestricted" => unrestricted += 1,
                b"text" | b"binary-files=text" => skip_binary = false,
                b"binary-files=without-match" => skip_binary = true,
                b"no-messages" => o.no_messages = true,
                b"vimgrep" => {
                    o.vimgrep = true;
                    // A vimgrep listing carries the line number, the column and
                    // the file name, but it does not take any of them away from a
                    // flag that asked for them to be off: ripgrep keeps
                    // `--no-filename` and `--no-line-number` whichever order the
                    // two flags come in, and only fills in what was not said.
                    if !o.no_line_number {
                        o.line_number = true;
                    }
                    if !no_column {
                        o.column = true;
                    }
                    with_filename = with_filename.or(Some(true));
                    // A vimgrep listing is never headed, in any order.
                    o.heading = false;
                }
                b"replace" => o.replace = Some(val!()),
                b"null" => o.name_sep = 0,
                b"null-data" => {
                    o.rec_sep = 0;
                    skip_binary = false;
                }
                // Under ripgrep's name `--color` takes its value either
                // attached (`--color=never`) or as the next argument
                // (`--color never`), and a missing value is an error there. On
                // this binary's own GNU-shaped line the value is optional and
                // attached only, so `--color` alone still means `always`.
                b"color" => {
                    o.color = match inline {
                        Some(v) => parse_color(v, out_is_tty, rg)?,
                        None if rg => {
                            i += 1;
                            if i >= args.len() {
                                return Err(
                                    "maxgrep: missing value for flag --color: missing argument for option '--color'\n"
                                        .into(),
                                );
                            }
                            parse_color(&args[i], out_is_tty, rg)?
                        }
                        None => true,
                    }
                }
                b"colour" if !rg => {
                    o.color = match inline {
                        Some(v) => parse_color(v, out_is_tty, rg)?,
                        None => true,
                    }
                }
                // ripgrep never heads a vimgrep listing, whatever order the
                // flags come in, so a heading asked before or after one is
                // refused.
                b"heading" => o.heading = !o.vimgrep,
                b"no-heading" => o.heading = false,
                // A column is named by its line, so the flag implies
                // `--line-number` the way ripgrep's does.
                b"column" => {
                    o.column = true;
                    no_column = false;
                    o.line_number = true;
                    o.no_line_number = false;
                }
                b"no-column" => {
                    o.column = false;
                    no_column = true;
                }
                b"stats" => o.stats = true,
                b"multiline" => o.multiline = true,
                b"multiline-dotall" => dotall = true,
                b"pcre2" => {
                    pcre2 = true;
                    engine_auto = false;
                }
                b"pcre2-unicode" => pcre2_unicode = true,
                b"no-pcre2-unicode" => pcre2_unicode = false,
                b"encoding" => o.encoding = parse_encoding(&val!())?,
                b"search-zip" => o.zip = true,
                b"json" => set_output_mode(&mut o, &mut mode, b'j'),
                b"help" => {
                    if rg {
                        walk::emit_stdout(RG_USAGE.as_bytes());
                    } else {
                        walk::emit_stdout(USAGE.as_bytes());
                    }
                    return Ok(0);
                }
                b"version" => {
                    print_version();
                    return Ok(0);
                }
                // A query about the build rather than a search, like
                // `--type-list`: it needs no pattern and no operand.
                // `--dialect` has already been obeyed: which command line is
                // being read was decided before this argument was parsed, and
                // reading it again here is what keeps it from being taken for an
                // operand.
                b"dialect" => {
                    let _ = val!();
                }
                b"pcre2-version" => {
                    print_pcre2_version();
                    return Ok(0);
                }
                b"sort" => sort = parse_sort(&val!())?,
                // ripgrep's `--no-config`: read no configuration file. There is
                // none to read unless `RIPGREP_CONFIG_PATH` names one, and this
                // is the flag that says not to.
                // ripgrep's `--no-config`: read no configuration file. Whether
                // one would be read is settled before the arguments are parsed
                // (the file has to be, to be prepended to them), so this flag is
                // already answered by the time it is read here.
                b"no-config" => {}
                // ripgrep's `--files`: report the paths the walk keeps and read
                // none of the files.
                b"files" => {
                    mode = Mode::List;
                    o.count = false;
                    o.files_with = false;
                    o.files_without = false;
                    o.json = false;
                }
                b"no-line-number" => {
                    o.line_number = false;
                    o.no_line_number = true;
                }
                b"no-require-git" => no_require_git = true,
                // ripgrep accepts a negated form of these flags and turns the
                // flag off. The ones with no implementation here are accepted
                // as the no-ops they are there: they turn off what is already
                // off, which is what those flags ask for.
                b"no-multiline" => o.multiline = false,
                b"no-multiline-dotall" => dotall = false,
                b"no-pcre2" => {
                    pcre2 = false;
                    engine_auto = false;
                }
                b"no-text" | b"no-binary" => skip_binary = true,
                b"no-follow" => follow = false,
                b"no-glob-case-insensitive" => glob_ci = false,
                b"no-encoding" => o.encoding = walk::Encoding::Bytes,
                b"no-json" => o.json = false,
                b"no-stats" => o.stats = false,
                b"no-sort-files" => sort = Sort::None,
                b"no-include-zero" => include_zero = false,
                b"no-pre"
                | b"no-crlf"
                | b"no-auto-hybrid-regex"
                | b"no-one-file-system"
                | b"no-block-buffered"
                | b"no-byte-offset"
                | b"no-context-separator"
                | b"no-line-buffered"
                | b"no-max-columns-preview"
                | b"no-trim"
                | b"no-ignore-file-case-insensitive" => {}
                b"no-ignore-files" => no_ignore_files = true,
                b"include-zero" => include_zero = true,
                // `--pretty` is `--color=always --heading --line-number`, which
                // is the whole of it in ripgrep too.
                b"pretty" => {
                    o.color = true;
                    o.heading = true;
                    o.line_number = true;
                    o.no_line_number = false;
                }
                // Tuning knobs of ripgrep's own engines and of its buffering.
                // None of them changes which records are selected or how they
                // are written, so accepting one is accepting a preference this
                // binary already resolves its own way. `--no-mmap` is the
                // exception: it asks for a different way of *reading*, which is
                // a thing this binary does either way, so it is honoured by
                // raising the size a file must reach to be mapped.
                b"mmap" => {}
                b"no-mmap" => mmap = false,
                b"block-buffered" | b"line-buffered" => {}
                // `--engine`: the last of the three answers wins. `pcre2` is
                // `-P`, `default` compiles with the automaton engines only, and
                // `auto` tries those first and falls back to PCRE2 when the
                // pattern cannot be compiled there (a look-around, a
                // backreference, or a pattern over the size ceiling).
                b"engine" => match val!().as_slice() {
                    b"pcre2" => {
                        pcre2 = true;
                        engine_auto = false;
                    }
                    b"default" => {
                        pcre2 = false;
                        engine_auto = false;
                    }
                    b"auto" => {
                        pcre2 = false;
                        engine_auto = true;
                    }
                    other => {
                        return Err(format!(
                            "maxgrep: invalid --engine value '{}'\n",
                            String::from_utf8_lossy(other)
                        ))
                    }
                },
                // The two compilation ceilings. They were accepted and dropped,
                // which left a pattern ripgrep compiles (`a{1000000}`) refused
                // here with no way to raise the limit that refused it.
                b"dfa-size-limit" => dfa_size_limit = Some(size!() as usize),
                b"regex-size-limit" => regex_size_limit = Some(size!() as usize),
                _ => {
                    let name = String::from_utf8_lossy(name);
                    return Err(if rg {
                        format!("maxgrep: unrecognized flag --{name}\n")
                    } else {
                        format!(
                            "maxgrep: unrecognized option '--{name}'\nTry 'maxgrep --help' for more information.\n"
                        )
                    });
                }
            }
            i += 1;
            continue;
        }
        // Short cluster.
        let mut j = 1usize;
        while j < a.len() {
            let c = a[j];
            let rest = &a[j + 1..];
            match c {
                // ripgrep's own reading of the letters it and this binary
                // spell differently. Each one is guarded by the mode, so the
                // same letter keeps this binary's meaning on its own command
                // line: `-r` is `--replace` there and `--recursive` here, `-L`
                // is `--follow` there and `--files-without-match` here.
                b'r' | b'R' if rg => {
                    if c == b'R' {
                        return Err(unrecognized_short(c, rg));
                    }
                    let v: Vec<u8> = if !rest.is_empty() {
                        rest.to_vec()
                    } else {
                        i += 1;
                        if i >= args.len() {
                            return Err(missing_value(b'r', rg));
                        }
                        args[i].clone()
                    };
                    o.replace = Some(v);
                    break;
                }
                b'L' if rg => follow = true,
                b'h' if rg => {
                    walk::emit_stdout(RG_USAGE.as_bytes());
                    return Ok(0);
                }
                b'I' if rg => with_filename = Some(false),
                b'N' if rg => {
                    o.line_number = false;
                    o.no_line_number = true;
                }
                b's' if rg => {
                    ci = false;
                    smart_case = false;
                }
                b'p' if rg => {
                    o.color = true;
                    o.heading = true;
                    o.line_number = true;
                    o.no_line_number = false;
                }
                b'b' if rg => {
                    return Err("maxgrep: '-b' is not implemented by this build\n".into());
                }
                b'M' if rg => {
                    return Err("maxgrep: '-M' is not implemented by this build\n".into());
                }
                b'E' if rg => {
                    let v: Vec<u8> = if !rest.is_empty() {
                        rest.to_vec()
                    } else {
                        i += 1;
                        if i >= args.len() {
                            return Err(missing_value(b'E', rg));
                        }
                        args[i].clone()
                    };
                    o.encoding = parse_encoding(&v)?;
                    break;
                }
                b'G' if rg => {
                    return Err(unrecognized_short(c, rg));
                }
                b'i' => {
                    if rg {
                        smart_case = false;
                    }
                    ci = true;
                }
                b'v' => o.invert = true,
                b'c' => set_output_mode(&mut o, &mut mode, b'c'),
                b'l' => set_output_mode(&mut o, &mut mode, b'l'),
                b'L' => set_output_mode(&mut o, &mut mode, b'L'),
                b'n' => {
                    o.line_number = true;
                    o.no_line_number = false;
                }
                b'o' => o.only_matching = true,
                b'q' => o.quiet = true,
                b'w' => {
                    if rg {
                        line_regexp = false;
                    }
                    word = true;
                }
                b'x' => {
                    if rg {
                        word = false;
                    }
                    line_regexp = true;
                }
                b'F' => fixed = true,
                b'U' => o.multiline = true,
                b'P' => {
                    pcre2 = true;
                    engine_auto = false;
                }
                b'E' | b'G' => fixed = false,
                b'H' => with_filename = Some(true),
                b'h' => with_filename = Some(false),
                b'a' => skip_binary = false,
                b'I' => skip_binary = true,
                b's' => o.no_messages = true,
                b'Z' if !rg => o.name_sep = 0,
                b'0' => o.name_sep = 0,
                b'S' => {
                    if rg {
                        ci = false;
                    }
                    smart_case = true;
                }
                b'u' => unrestricted += 1,
                b'g' | b't' | b'T' | b'f' | b'd' | b'j' => {
                    let v: Vec<u8> = if !rest.is_empty() {
                        rest.to_vec()
                    } else {
                        i += 1;
                        if i >= args.len() {
                            return Err(missing_value(c, rg));
                        }
                        args[i].clone()
                    };
                    match c {
                        b'g' => globs.push((v, glob_ci)),
                        b't' => type_sel.push((lossy(&v), false)),
                        b'T' => type_sel.push((lossy(&v), true)),
                        b'f' => {
                            pattern_given = true;
                            pattern_files.push(v)
                        }
                        _ => {
                            let n = parse_u64(&v).ok_or_else(|| {
                                format!(
                                    "maxgrep: invalid argument '{}'\n",
                                    String::from_utf8_lossy(&v)
                                )
                            })? as usize;
                            if c == b'd' {
                                max_depth = Some(n);
                            } else {
                                threads = Some(n.max(1));
                            }
                        }
                    }
                    break;
                }
                // `-z` is ripgrep's `--search-zip`; GNU grep's `-z` is
                // `--null-data`, which keeps its long spelling.
                b'z' => o.zip = true,
                b'r' | b'R' => {
                    recursive = true;
                    if c == b'R' {
                        follow = true;
                    }
                }
                b'V' => {
                    print_version();
                    return Ok(0);
                }
                b'e' => {
                    pattern_given = true;
                    if !rest.is_empty() {
                        patterns.push(rest.to_vec());
                    } else {
                        i += 1;
                        if i >= args.len() {
                            return Err(missing_value(b'e', rg));
                        }
                        patterns.push(args[i].clone());
                    }
                    break;
                }
                b'm' | b'A' | b'B' | b'C' => {
                    let v: Vec<u8> = if !rest.is_empty() {
                        rest.to_vec()
                    } else {
                        i += 1;
                        if i >= args.len() {
                            return Err(missing_value(c, rg));
                        }
                        args[i].clone()
                    };
                    let n = parse_u64(&v).ok_or_else(|| {
                        format!(
                            "maxgrep: invalid argument '{}'\n",
                            String::from_utf8_lossy(&v)
                        )
                    })? as usize;
                    match c {
                        b'm' => o.max_count = Some(n as u64),
                        b'A' => after_opt = Some(n),
                        b'B' => before_opt = Some(n),
                        _ => context_opt = Some(n),
                    }
                    break;
                }
                _ => return Err(unrecognized_short(c, rg)),
            }
            j += 1;
        }
        i += 1;
    }

    // `--type-list` is a query about the table the type flags select from, so
    // it needs no pattern and no operand. The definitions are ripgrep's, and
    // they are printed in the order and the form ripgrep prints them.
    if mode == Mode::TypeList {
        let types = build_types(&type_add, &[])?;
        let mut buf = String::new();
        for def in types.definitions() {
            buf.push_str(&format!("{}: {}\n", def.name(), def.globs().join(", ")));
        }
        walk::emit_stdout(buf.as_bytes());
        return Ok(0);
    }

    if mem_report {
        let mem = budget::resolve(mem_budget);
        budget::set(&mem);
        let mib = |b: u64| b as f64 / (1024.0 * 1024.0);
        let (states, total) = budget::table_states();
        let report = format!(
            "maxgrep: memory budget: {:.1} MiB heap, {:.1} MiB mapping, from {} (ceiling {:.1} MiB)\n\
             maxgrep:   analyzer: flat table up to {states} states ({total} total), step table up to {} KiB\n\
             maxgrep:   walk: one directory listing held up to {} KiB, a wider one listed in batches\n\
             maxgrep:   adaptive: pressure={}, scratch retain {} KiB/worker, readahead={}\n",
            mib(mem.heap),
            mib(mem.map),
            mem.source.name(),
            mib(mem.limit),
            budget::step_words() * 4 / 1024,
            budget::walk_bytes() / 1024,
            mem.pressure.name(),
            budget::retain_cap() / 1024,
            if budget::allow_readahead() { "on" } else { "off" },
        );
        walk::emit_stderr(report.as_bytes());
        return Ok(0);
    }

    // `-f FILE`: one pattern per line, in the order the files are named. A
    // final newline ends the last pattern rather than adding an empty one; an
    // empty line in the middle is an empty pattern, which every record matches.
    //
    // Read before the operands are, because a pattern file *is* a pattern: `-f
    // pats.txt src` names no positional pattern, and taking `src` for one would
    // search the wrong thing — which is what happened before a case for it
    // existed.
    for f in &pattern_files {
        // `-f -` reads the patterns from standard input, which is what a pipe
        // into a search whose patterns are computed uses. The stream is spent
        // afterwards, so the search below cannot also read it: ripgrep searches
        // the working directory in that case rather than an empty stream, and
        // `patterns_from_stdin` is what says so.
        let text = if f == b"-" {
            let mut text = Vec::new();
            std::io::Read::read_to_end(&mut std::io::stdin(), &mut text)
                .map_err(|e| format!("maxgrep: (standard input): {e}\n"))?;
            patterns_from_stdin = true;
            text
        } else {
            std::fs::read(lossy(f))
                .map_err(|e| format!("maxgrep: {}: {}\n", String::from_utf8_lossy(f), e))?
        };
        let mut rest: &[u8] = &text;
        while !rest.is_empty() {
            let (line, tail) = match rest.iter().position(|&c| c == b'\n') {
                Some(nl) => (&rest[..nl], &rest[nl + 1..]),
                None => (rest, &rest[rest.len()..]),
            };
            patterns.push(line.strip_suffix(b"\r").unwrap_or(line).to_vec());
            rest = tail;
        }
    }

    // Operands: if no `-e` and no `-f`, the first operand is the pattern.
    // `--files` takes no pattern at all: every operand names a path to list.
    // An `-e`/`-f` that supplied no pattern leaves nothing to search for —
    // a pattern file can be empty — which is the error ripgrep and GNU grep
    // report, never a reason to read an operand as the pattern.
    if patterns.is_empty() && mode != Mode::List {
        if pattern_given {
            // `-f`/`-e` supplied no pattern: nothing is searched, which is
            // the silent no-match both ripgrep and GNU grep report.
            return Ok(1);
        }
        if operands.is_empty() {
            return Err("maxgrep: no pattern given\n".into());
        }
        patterns.push(operands.remove(0));
    }

    // `-u`/`--unrestricted`, one step per use, as ripgrep's does: the first
    // drops the ignore files, the second also searches hidden entries, the
    // third also searches binary files.
    if unrestricted >= 1 {
        no_ignore = true;
    }
    if unrestricted >= 2 {
        hidden = true;
    }
    if unrestricted >= 3 {
        skip_binary = false;
    }
    if no_ignore_files {
        ignore_files.clear();
    }
    // `--files` runs no pattern at all, so the engine is built over an empty one:
    // the walk reports paths and never consults it.
    if mode == Mode::List && patterns.is_empty() {
        patterns.push(Vec::new());
    }
    // A listing is a walk: `--files` reports the paths the walk keeps, so a
    // directory operand is a tree to list and no operand means the working
    // directory. Reaching the explicit-file scan instead reported the directory
    // as an error and searched a named file with the empty pattern.
    if mode == Mode::List {
        recursive = true;
    }
    // ripgrep's command line is recursive by default: a directory operand is a
    // tree to search, not an error. Its stdin rule is the other side of the same
    // decision — with no operand it searches the working directory, unless
    // standard input is a pipe or a regular file, which is data to read.
    let strip_root = (rg || mode == Mode::List) && operands.is_empty();
    if rg {
        recursive = true;
        // `-c` reports the files that matched, and `--include-zero` is what asks
        // for the ones that did not. This binary's own line reports every file
        // it read, as GNU grep does.
        o.omit_zero_count = !include_zero;
        // ripgrep has required a repository for the git-sourced ignore files
        // since its 14th release: outside one, a `.gitignore` is not a rule it
        // reads. `.ignore` and `.rgignore` are read anywhere, in both.
        if !no_require_git {
            require_git = true;
        }
    }

    // `-S`: a pattern set with no uppercase character is searched case
    // insensitively, and one uppercase character anywhere makes the whole set
    // exact.
    if smart_case && !ci && !patterns.iter().any(|p| states_uppercase(p)) {
        ci = true;
    }

    o.skip_binary = skip_binary;

    // The window `-A`, `-B` and `-C` name, resolved the way ripgrep and GNU grep
    // resolve it: `-C` fills in the side `-A`/`-B` did not name, and neither
    // cancels the other. `-A1 -C0` therefore keeps the one line after the match,
    // and `-C0` on its own asks for no context at all.
    let (before, after) = match (before_opt, after_opt, context_opt) {
        (Some(b), Some(a), _) => (b, a),
        (Some(b), None, Some(c)) => (b, c),
        (None, Some(a), Some(c)) => (c, a),
        (None, None, Some(c)) => (c, c),
        (Some(b), None, None) => (b, 0),
        (None, Some(a), None) => (0, a),
        (None, None, None) => (0, 0),
    };
    o.before = before;
    o.after = after;

    // The memory budget, resolved once and before anything allocates (cached
    // across resident daemon invocations within 250 ms for 0-syscall startup).
    budget::resolve_and_set_cached(mem_budget);

    // `-j/--threads`: record the size; the pool is built at the first parallel
    // entry point in the walk. A run that answers from a probe never reaches
    // one, and building the pool up front paid for threads it never used. A
    // run that does not pass the flag keeps the machine's own count, which is
    // what every earlier run used.
    if let Some(n) = threads {
        walk::set_max_threads(n);
        walk::request_pool_size(n);
    }

    // `-m 0` reports no match, and ripgrep answers it before compiling the
    // pattern: an invalid pattern is a silent exit 1 there, not a parse error.
    // A listing never reaches the pattern, so it is not this shortcut's case.
    if rg && mode == Mode::Search && o.max_count == Some(0) {
        return Ok(1);
    }

    let build = |pcre2: bool| {
        engine::build_cached(
            &patterns,
            &engine::Build {
                ci,
                word,
                line_regexp,
                fixed,
                sep: o.rec_sep,
                multiline: o.multiline,
                dotall,
                pcre2,
                pcre2_unicode,
                regex_size_limit,
                dfa_size_limit,
            },
        )
    };
    // `--engine=auto` asks for the fallback ripgrep implements: the automaton
    // engines first, PCRE2 for the pattern they cannot compile. Both failing is
    // one error naming each engine's own reason.
    let program = if engine_auto && !pcre2 {
        match build(false) {
            Ok(program) => program,
            Err(default) => match build(true) {
                Ok(program) => program,
                Err(pcre2_error) => {
                    let strip = |e: &str| {
                        e.strip_prefix("maxgrep: ")
                            .unwrap_or(e)
                            .trim_end()
                            .to_string()
                    };
                    return Err(format!(
                        "maxgrep: regex could not be compiled with either the default regex engine or with PCRE2.\n\ndefault regex engine error:\n{}\n\nPCRE2 regex engine error:\n{}\n",
                        strip(&default),
                        strip(&pcre2_error)
                    ));
                }
            },
        }
    } else {
        build(pcre2)?
    };
    let searcher = Searcher { p: program, o };

    // A `-` operand names standard input, as it does in ripgrep and GNU grep.
    // It is one more operand for the name question, and the stream is searched
    // after any paths named alongside it. Only one `-` is read once.
    let stdin_operand = operands.iter().any(|p| p.as_slice() == b"-") && mode != Mode::List;
    // `--files -` lists standard input as the path `<stdin>`, which is what
    // ripgrep does; a search reads the stream instead of naming it.
    let paths: Vec<Vec<u8>> = operands
        .iter()
        .filter(|p| p.as_slice() != b"-" || mode == Mode::List)
        .cloned()
        .collect();
    let stdin_spent = patterns_from_stdin;

    // ripgrep reads standard input when it holds data and no operand names
    // something else; this binary's own line reads it whenever it has no operand
    // at all. `--files` lists paths and never reads a stream.
    let has_stdin = match stdin_slice {
        Some(s) => !s.is_empty(),
        None => stdin_holds_data(),
    };
    let implicit_stdin = if rg {
        mode != Mode::List && paths.is_empty() && !stdin_spent && has_stdin
    } else {
        !recursive && paths.is_empty()
    };
    // A `-` operand names the stream beside the paths, which are searched too,
    // rather than instead.
    let from_stdin = implicit_stdin || (stdin_operand && !stdin_spent);

    // ripgrep prints the path with each match when the search covers more than
    // one file — several operands, or one that is a directory — and prints the
    // records alone when a single file is named, stdin included. This binary's
    // own line asks the same question of its recursion instead, because that is
    // what decides it there: a directory operand is only searched under `-r`.
    // A `-` beside other operands is a second source, so its records are named.
    let stdin_alone = from_stdin && !stdin_spent && paths.is_empty();
    let show_name = with_filename.unwrap_or(if rg {
        (!from_stdin || !stdin_alone)
            && (paths.is_empty()
                || paths.len() > 1
                || stdin_operand
                || paths.iter().any(|p| is_dir(p)))
    } else {
        recursive || paths.len() > 1 || (stdin_operand && !paths.is_empty())
    });

    // `--stats` counts while the walk runs, and `--json` reports the same
    // numbers in its summary; the counters are global because the three writers
    // that reach stdout each see only their own blocks.
    scan::STATS.on.store(
        searcher.o.stats || searcher.o.json,
        std::sync::atomic::Ordering::Relaxed,
    );
    let run_started = std::time::Instant::now();

    // The paths named alongside a `-` are searched first, and the stream after
    // them, so a consumer that stops early (`-m`, `-q`) on the files does not
    // leave the stream unread. Both runs feed one exit status.
    // The implicit stream is the whole search: no path was named, so nothing is
    // walked beside it. A `-` operand is beside the paths it came with, which
    // are searched first so an early stop on the files leaves the stream
    // unread. Both runs feed one exit status.
    let mut res: RunResult = if !implicit_stdin && recursive {
        let starts = if paths.is_empty() {
            vec![b".".to_vec()]
        } else {
            paths.clone()
        };
        let walk_opts = WalkOpts {
            mode,
            use_ignore: !no_ignore,
            hidden,
            include,
            exclude,
            exclude_dir,
            follow,
            // Built only when the flags are given: an invocation without them
            // walks exactly as it did before these flags existed.
            overrides: match globs.is_empty() {
                true => None,
                false => Some(Arc::new(build_overrides(&globs, glob_ci)?)),
            },
            types: match type_sel.is_empty() && type_add.is_empty() {
                true => None,
                false => Some(Arc::new(build_types(&type_add, &type_sel)?)),
            },
            use_ignore_vcs: !no_ignore_vcs,
            use_ignore_dot: !no_ignore_dot,
            use_ignore_global: !no_ignore_global,
            use_ignore_exclude: !no_ignore_exclude,
            use_ignore_parent: !no_ignore_parent,
            // `--require-git` is one `stat` per start path, and only when it is
            // asked for. Whether the tree it starts in is a repository is the
            // walk's own question: it asks per chain, because one operand in a
            // repository says nothing about the next one.
            git_required: require_git,
            ignore_files,
            max_depth,
            max_filesize,
            sort,
            strip_root,
        };
        walk::run_recursive(
            &searcher,
            starts,
            show_name,
            mmap_floor(1 << 20, mmap),
            walk_opts,
        )
    } else if !implicit_stdin && !paths.is_empty() {
        walk::run_files(&searcher, &paths, show_name, mmap_floor(128 << 10, mmap))
    } else {
        RunResult::default()
    };
    if from_stdin {
        let stream = match stdin_slice {
            Some(slice) => walk::run_slice(&searcher, slice, show_name),
            None => walk::run_stdin(&searcher, show_name, mmap_floor(1 << 20, mmap)),
        };
        res.selected |= stream.selected;
        res.error |= stream.error;
    }

    // `-m 0` stops the run before it prints anything, and ripgrep keeps its
    // summary with it: a run that was told to report no match reports no
    // summary either.
    if searcher.o.max_count != Some(0) {
        if searcher.o.json {
            print_json_summary(run_started.elapsed());
        } else if searcher.o.stats && mode == Mode::Search {
            // A listing reads nothing, so its counters are all zero; ripgrep
            // prints no summary at all for it.
            print_stats(run_started.elapsed());
        }
    }

    Ok(if searcher.o.quiet {
        if res.selected {
            0
        } else if res.error {
            2
        } else {
            1
        }
    } else if res.error {
        2
    } else if res.selected {
        0
    } else {
        1
    })
}
