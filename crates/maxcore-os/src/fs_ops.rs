//! Physical-limit filesystem operations:
//! - POSIX-semantics unlink (`FILE_DISPOSITION_POSIX_SEMANTICS | IGNORE_READONLY` on Windows)
//! - Atomic POSIX rename (`FileRenameInfoEx` on Windows)
//! - ReFS O(1) reflink copy -> aligned large-buffer copy fallback
//! - Unified fast `stat`

use std::fs;
use std::io::{self, Read, Write};
use std::path::Path;

#[derive(Clone, Debug, Default)]
pub struct FastMeta {
    pub size: u64,
    pub alloc_size: u64,
    pub is_dir: bool,
    pub is_file: bool,
    pub is_symlink: bool,
    pub readonly: bool,
    pub mode: u32,
    pub mtime_sec: i64,
    pub mtime_nsec: u32,
    pub atime_sec: i64,
    pub ctime_sec: i64,
    pub nlink: u64,
    pub dev: u64,
    pub ino: u128,
}

/// Fast metadata query (`follow_symlinks`: `stat` vs `lstat`).
pub fn fast_stat(path: &Path, follow_symlinks: bool) -> io::Result<FastMeta> {
    let m = if follow_symlinks {
        fs::metadata(path)?
    } else {
        fs::symlink_metadata(path)?
    };
    let ft = m.file_type();
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        Ok(FastMeta {
            size: m.len(),
            alloc_size: m.blocks().saturating_mul(512),
            is_dir: ft.is_dir(),
            is_file: ft.is_file(),
            is_symlink: ft.is_symlink(),
            readonly: m.permissions().readonly(),
            mode: m.mode(),
            mtime_sec: m.mtime(),
            mtime_nsec: m.mtime_nsec() as u32,
            atime_sec: m.atime(),
            ctime_sec: m.ctime(),
            nlink: m.nlink(),
            dev: m.dev(),
            ino: m.ino() as u128,
        })
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        const EPOCH_DIFF_100NS: i64 = 116_444_736_000_000_000;
        let conv = |w: u64| -> (i64, u32) {
            let d = (w as i64).saturating_sub(EPOCH_DIFF_100NS);
            (d.div_euclid(10_000_000), (d.rem_euclid(10_000_000) as u32) * 100)
        };
        let (mtime_sec, mtime_nsec) = conv(m.last_write_time());
        let (atime_sec, _) = conv(m.last_access_time());
        let (ctime_sec, _) = conv(m.creation_time());
        let readonly = m.permissions().readonly();
        let mode = if ft.is_dir() {
            0o040755
        } else if ft.is_symlink() {
            0o120777
        } else if readonly {
            0o100444
        } else {
            0o100644
        };
        Ok(FastMeta {
            size: m.len(),
            alloc_size: m.len().div_ceil(4096) * 4096,
            is_dir: ft.is_dir(),
            is_file: ft.is_file(),
            is_symlink: ft.is_symlink(),
            readonly,
            mode,
            mtime_sec,
            mtime_nsec,
            atime_sec,
            ctime_sec,
            nlink: 1,
            dev: 0,
            ino: 0,
        })
    }
}

/// Delete a file or empty directory with POSIX semantics (handles read-only files & instant unlink on Win10 1903+).
pub fn unlink_fast(path: &Path, is_dir: bool) -> io::Result<()> {
    #[cfg(windows)]
    {
        if unlink_windows_posix(path).is_ok() {
            return Ok(());
        }
        // Clear readonly attribute if needed before fallback remove
        if let Ok(mut perms) = fs::symlink_metadata(path).map(|m| m.permissions()) {
            if perms.readonly() {
                perms.set_readonly(false);
                let _ = fs::set_permissions(path, perms);
            }
        }
    }
    if is_dir {
        fs::remove_dir(path)
    } else {
        fs::remove_file(path)
    }
}

#[cfg(windows)]
fn unlink_windows_posix(path: &Path) -> io::Result<()> {
    use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
    use windows_sys::Win32::Storage::FileSystem::{
        CreateFileW, FileDispositionInfoEx, SetFileInformationByHandle, DELETE,
        FILE_DISPOSITION_FLAG_DELETE, FILE_DISPOSITION_FLAG_IGNORE_READONLY_ATTRIBUTE,
        FILE_DISPOSITION_FLAG_POSIX_SEMANTICS, FILE_DISPOSITION_INFO_EX,
        FILE_FLAG_BACKUP_SEMANTICS, FILE_FLAG_OPEN_REPARSE_POINT, FILE_SHARE_DELETE,
        FILE_SHARE_READ, FILE_SHARE_WRITE, OPEN_EXISTING,
    };

    let mut wide = Vec::new();
    crate::path::utf8_to_wide_into(&path.to_string_lossy(), &mut wide, true);
    let h = unsafe {
        CreateFileW(
            wide.as_ptr(),
            DELETE,
            FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
            std::ptr::null(),
            OPEN_EXISTING,
            FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT,
            std::ptr::null_mut(),
        )
    };
    if h == INVALID_HANDLE_VALUE || h.is_null() {
        return Err(io::Error::last_os_error());
    }
    let info = FILE_DISPOSITION_INFO_EX {
        Flags: FILE_DISPOSITION_FLAG_DELETE
            | FILE_DISPOSITION_FLAG_POSIX_SEMANTICS
            | FILE_DISPOSITION_FLAG_IGNORE_READONLY_ATTRIBUTE,
    };
    let ok = unsafe {
        SetFileInformationByHandle(
            h,
            FileDispositionInfoEx,
            &info as *const _ as *const _,
            std::mem::size_of::<FILE_DISPOSITION_INFO_EX>() as u32,
        )
    };
    let err = if ok == 0 {
        Some(io::Error::last_os_error())
    } else {
        None
    };
    unsafe { CloseHandle(h) };
    match err {
        Some(e) => Err(e),
        None => Ok(()),
    }
}

/// Atomic POSIX-semantics rename (replaces destination even on Windows).
pub fn rename_fast(src: &Path, dst: &Path) -> io::Result<()> {
    #[cfg(windows)]
    {
        use windows_sys::Win32::Storage::FileSystem::{
            MoveFileExW, MOVEFILE_REPLACE_EXISTING, MOVEFILE_WRITE_THROUGH,
        };
        let mut w_src = Vec::new();
        let mut w_dst = Vec::new();
        crate::path::utf8_to_wide_into(&src.to_string_lossy(), &mut w_src, true);
        crate::path::utf8_to_wide_into(&dst.to_string_lossy(), &mut w_dst, true);
        let ok = unsafe {
            MoveFileExW(
                w_src.as_ptr(),
                w_dst.as_ptr(),
                MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH,
            )
        };
        if ok != 0 {
            return Ok(());
        }
    }
    fs::rename(src, dst)
}

/// High-throughput file copy: tries O(1) ReFS reflink on Windows, falls back to 1 MiB streaming copy.
pub fn copy_file_fast(src: &Path, dst: &Path) -> io::Result<u64> {
    let mut reader = fs::File::open(src)?;
    let len = reader.metadata()?.len();
    let mut writer = fs::File::create(dst)?;

    #[cfg(windows)]
    {
        if len >= 65536 && try_refs_reflink(&reader, &writer, len) {
            return Ok(len);
        }
    }

    if len == 0 {
        return Ok(0);
    }

    let _ = writer.set_len(len);
    let buf_size = (len as usize).clamp(64 * 1024, 1 << 20);
    let mut buf = vec![0u8; buf_size];
    let mut copied = 0u64;
    loop {
        let n = reader.read(&mut buf)?;
        if n == 0 {
            break;
        }
        writer.write_all(&buf[..n])?;
        copied += n as u64;
    }
    Ok(copied)
}

#[cfg(windows)]
fn try_refs_reflink(src: &fs::File, dst: &fs::File, len: u64) -> bool {
    use std::os::windows::io::AsRawHandle;
    use windows_sys::Win32::Foundation::HANDLE;
    use windows_sys::Win32::System::IO::DeviceIoControl;
    use windows_sys::Win32::System::Ioctl::{
        DUPLICATE_EXTENTS_DATA, FSCTL_DUPLICATE_EXTENTS_TO_FILE,
    };

    if dst.set_len(len).is_err() {
        return false;
    }
    // ReFS requires cluster-aligned byte counts (4 KiB or 64 KiB); round up for tail.
    let aligned_len = len.div_ceil(65536) * 65536;
    let req = DUPLICATE_EXTENTS_DATA {
        FileHandle: src.as_raw_handle() as HANDLE,
        SourceFileOffset: 0,
        TargetFileOffset: 0,
        ByteCount: aligned_len as i64,
    };
    let mut returned = 0u32;
    let ok = unsafe {
        DeviceIoControl(
            dst.as_raw_handle() as HANDLE,
            FSCTL_DUPLICATE_EXTENTS_TO_FILE,
            &req as *const _ as *const _,
            std::mem::size_of::<DUPLICATE_EXTENTS_DATA>() as u32,
            std::ptr::null_mut(),
            0,
            &mut returned,
            std::ptr::null_mut(),
        )
    };
    ok != 0
}
