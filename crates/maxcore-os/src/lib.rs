//! `maxcore-os`: Windows-native OS bypass layer and cross-platform POSIX virtual primitives.
//!
//! Provides physical-limit OS operations for both `maxgrep-core` and `maxsh`:
//! - AVX2-accelerated UTF-8 <-> UTF-16 stack path transcoding (`path`)
//! - Agent-friendly POSIX <-> Windows path resolution & `/dev/*` virtual devices (`path`)
//! - Zero-copy read-only file mapping (`CreateFileMappingW`/`MapViewOfFile` + `PrefetchVirtualMemory` on Windows, `mmap` on Unix) (`mmap`)
//! - Batch directory enumeration (`NtQueryDirectoryFileEx` / `FindFirstFileExW(LARGE_FETCH)`) with inline metadata & `FileId` (`dir`)
//! - POSIX-semantics delete/rename, ReFS reflink copy, fast `stat` (`fs_ops`)
//! - Win32 Job Object process-tree isolation, `PATH` cache, shebang inspection, working-set trim (`proc`)
//! - Fast `wyhash` 64-bit hashing (`hash`)

pub mod dir;
pub mod fs_ops;
pub mod hash;
pub mod mmap;
pub mod path;
pub mod proc;
#[cfg(unix)]
pub mod unix_spawn;
#[cfg(windows)]
pub mod win_spawn;

pub use dir::{read_dir_fast, FastDirEntry};
pub use fs_ops::{copy_file_fast, fast_stat, rename_fast, unlink_fast, FastMeta};
pub use hash::wyhash;
pub use mmap::FileMap;
pub use path::{
    is_virtual_dev, normalize_posix, resolve_path, to_posix_display, VirtualDev,
};
pub use proc::{
    find_executable_in_path, initial_os_cwd, inspect_shebang, kill_process_tree,
    redirect_stdin_to_null, terminate_root_job, trim_working_set, working_set_bytes,
    CachedEnvBlock, PathCache, ResolvedExe, Shebang,
};
