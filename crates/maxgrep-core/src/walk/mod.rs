//! Traversal, file loading, unified scheduling, and search drivers.
//!
//! Organized into orthogonal layers:
//! - `path`: OS path helpers, packed listing arenas, symlink cycle detection
//! - `ignore`: `.gitignore`/`.ignore`/override/type filters and directory listings
//! - `output`: atomic stdout/stderr emission, coalescing sinks, diagnostics
//! - `loader`: mmap + read-ahead and heap-bounded file loading
//! - `pool`: single unified work-stealing thread pool & bounded window primitives
//! - `file_scan`: unified single-file execution engine (block streaming, parallel
//!   chunking, parallel verdicts, whole-buffer scanning)
//! - `driver`: recursive work-stealing walk, sorted walk, and explicit operands
//! - `stdin`: standard-input drivers

mod driver;
mod file_scan;
mod ignore;
mod loader;
mod output;
mod path;
mod pool;
mod stdin;

#[cfg(test)]
mod tests;

use std::sync::Arc;

pub use driver::{run_files, run_recursive};
pub use ignore::report_unreadable_ignore_files;
pub use loader::{mmap_floor, Encoding, LoadErr, Loader};
pub use output::{
    emit_stderr, emit_stdout, prog, reset_output_state, set_prog, swap_output_sink, under_prog,
    OutputSink,
};
pub use path::{open_file, out_sep, push_path, set_out_sep, set_path_sep};
pub use pool::{
    max_threads, parallel_any, request_pool_size, reset_max_threads, run_bounded,
    run_ordered_pipelined, run_ordered_windowed, set_max_threads,
};
pub use stdin::{run_slice, run_stdin};

/// What a walk does with each file it keeps.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    /// Search the file's contents and report the records that match.
    Search,
    /// Report the file's path and read nothing: ripgrep's `--files`.
    List,
    /// Report the file types and their globs: ripgrep's `--type-list`.
    TypeList,
}

/// Output ordering requested by `--sort`.
#[derive(Clone, Copy, PartialEq, Eq, Default)]
pub enum Sort {
    #[default]
    None,
    Path,
    Modified,
    Accessed,
    Created,
}

/// Options governing directory traversal and filtering.
pub struct WalkOpts {
    pub mode: Mode,
    pub use_ignore: bool,
    pub hidden: bool,
    pub include: Vec<Vec<u8>>,
    pub exclude: Vec<Vec<u8>>,
    pub exclude_dir: Vec<Vec<u8>>,
    pub follow: bool,
    pub overrides: Option<Arc<::ignore::overrides::Override>>,
    pub types: Option<Arc<::ignore::types::Types>>,
    pub use_ignore_vcs: bool,
    pub use_ignore_dot: bool,
    pub use_ignore_global: bool,
    pub use_ignore_exclude: bool,
    pub use_ignore_parent: bool,
    pub git_required: bool,
    pub ignore_files: Vec<Vec<u8>>,
    pub max_depth: Option<usize>,
    pub max_filesize: Option<u64>,
    pub sort: Sort,
    pub strip_root: bool,
}

#[derive(Default)]
pub struct RunResult {
    pub selected: bool,
    pub error: bool,
}
