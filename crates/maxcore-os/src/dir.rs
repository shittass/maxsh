//! Batch directory enumeration returning names + full inline metadata + FileId
//! in a single OS call (`NtQueryDirectoryFileEx` on Windows with 64 KiB buffer,
//! graceful fallback to `FindFirstFileExW(LARGE_FETCH)`, fast `read_dir` on Unix).

use std::io;
use std::path::Path;

/// One directory entry with inline metadata — eliminates per-file `stat` syscalls
/// for `ls -la`, `find`, `du`, `rm -rf`, glob expansion, and `maxgrep`.
#[derive(Clone, Debug)]
pub struct FastDirEntry {
    pub name: Vec<u8>,
    pub is_dir: bool,
    pub is_symlink: bool,
    pub is_hidden: bool,
    pub is_readonly: bool,
    pub size: u64,
    pub alloc_size: u64,
    /// Modification time as Unix epoch seconds (signed for pre-1970).
    pub mtime_sec: i64,
    pub mtime_nsec: u32,
    pub atime_sec: i64,
    pub ctime_sec: i64,
    /// Unique 128-bit file identifier (NTFS FileId128 on Windows, `(dev<<64)|ino` on Unix).
    pub file_id: u128,
    pub mode: u32,
}

/// Enumerate all entries of `dir` (excluding `.` and `..`) into `out`.
pub fn read_dir_fast(dir: &Path, out: &mut Vec<FastDirEntry>) -> io::Result<()> {
    #[cfg(windows)]
    {
        read_dir_windows(dir, out)
    }
    #[cfg(unix)]
    {
        read_dir_unix(dir, out)
    }
}

#[cfg(unix)]
fn read_dir_unix(dir: &Path, out: &mut Vec<FastDirEntry>) -> io::Result<()> {
    use std::os::unix::ffi::OsStrExt;
    use std::os::unix::fs::MetadataExt;

    for entry in std::fs::read_dir(dir)? {
        let entry = match entry {
            Ok(e) => e,
            Err(_) => continue,
        };
        let fname = entry.file_name();
        let name = fname.as_bytes().to_vec();
        if name == b"." || name == b".." {
            continue;
        }
        let is_hidden = name.starts_with(b".");
        let (is_dir, is_symlink, size, alloc_size, mtime_sec, mtime_nsec, atime_sec, ctime_sec, file_id, mode, is_readonly) =
            match entry.metadata() {
                Ok(m) => {
                    let ft = m.file_type();
                    let fid = ((m.dev() as u128) << 64) | (m.ino() as u128);
                    (
                        ft.is_dir(),
                        ft.is_symlink(),
                        m.len(),
                        m.blocks().saturating_mul(512),
                        m.mtime(),
                        m.mtime_nsec() as u32,
                        m.atime(),
                        m.ctime(),
                        fid,
                        m.mode(),
                        m.permissions().readonly(),
                    )
                }
                Err(_) => {
                    let ft = entry.file_type().ok();
                    (
                        ft.map(|t| t.is_dir()).unwrap_or(false),
                        ft.map(|t| t.is_symlink()).unwrap_or(false),
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        false,
                    )
                }
            };
        out.push(FastDirEntry {
            name,
            is_dir,
            is_symlink,
            is_hidden,
            is_readonly,
            size,
            alloc_size,
            mtime_sec,
            mtime_nsec,
            atime_sec,
            ctime_sec,
            file_id,
            mode,
        });
    }
    Ok(())
}

#[cfg(windows)]
fn read_dir_windows(dir: &Path, out: &mut Vec<FastDirEntry>) -> io::Result<()> {
    // Primary path: NtQueryDirectoryFileEx with FileIdBothDirInformation (64 KiB aligned buffer)
    if let Ok(()) = read_dir_nt(dir, out) {
        return Ok(());
    }
    // Graceful fallback: FindFirstFileExW with FindExInfoBasic + FIND_FIRST_EX_LARGE_FETCH
    read_dir_win32_large(dir, out)
}

#[cfg(windows)]
#[inline]
fn filetime_to_unix(ft_100ns: i64) -> (i64, u32) {
    // Windows FILETIME epoch: 1601-01-01; Unix epoch: 1970-01-01 (11644473600s difference)
    const EPOCH_DIFF_100NS: i64 = 116_444_736_000_000_000;
    let delta = ft_100ns.saturating_sub(EPOCH_DIFF_100NS);
    let secs = delta.div_euclid(10_000_000);
    let rem = delta.rem_euclid(10_000_000) as u32;
    (secs, rem * 100)
}

#[cfg(windows)]
fn read_dir_nt(dir: &Path, out: &mut Vec<FastDirEntry>) -> io::Result<()> {
    use std::ffi::c_void;
    use std::sync::OnceLock;
    use windows_sys::Win32::Foundation::{CloseHandle, HANDLE, INVALID_HANDLE_VALUE};
    use windows_sys::Win32::Storage::FileSystem::{
        CreateFileW, FILE_ATTRIBUTE_DIRECTORY, FILE_ATTRIBUTE_HIDDEN, FILE_ATTRIBUTE_READONLY,
        FILE_ATTRIBUTE_REPARSE_POINT, FILE_FLAG_BACKUP_SEMANTICS, FILE_LIST_DIRECTORY,
        FILE_SHARE_DELETE, FILE_SHARE_READ, FILE_SHARE_WRITE, OPEN_EXISTING,
    };
    use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleA, GetProcAddress};

    #[repr(C)]
    struct IoStatusBlock {
        status_or_ptr: usize,
        information: usize,
    }

    // FILE_ID_BOTH_DIR_INFORMATION (class 37)
    #[repr(C)]
    struct FileIdBothDirInfo {
        next_entry_offset: u32,
        file_index: u32,
        creation_time: i64,
        last_access_time: i64,
        last_write_time: i64,
        change_time: i64,
        end_of_file: i64,
        allocation_size: i64,
        file_attributes: u32,
        file_name_length: u32,
        ea_size: u32,
        short_name_length: i8,
        _pad: u8,
        short_name: [u16; 12],
        file_id: i64,
        file_name: [u16; 1],
    }

    type NtQueryDirFn = unsafe extern "system" fn(
        file_handle: HANDLE,
        event: HANDLE,
        apc_routine: *const c_void,
        apc_context: *const c_void,
        io_status_block: *mut IoStatusBlock,
        file_information: *mut c_void,
        length: u32,
        file_information_class: u32,
        return_single_entry: u8,
        file_name: *const c_void,
        restart_scan: u8,
    ) -> i32;

    static NT_QUERY_DIR: OnceLock<Option<NtQueryDirFn>> = OnceLock::new();
    let nt_query = match *NT_QUERY_DIR.get_or_init(|| unsafe {
        let ntdll = GetModuleHandleA(b"ntdll.dll\0".as_ptr());
        if ntdll.is_null() {
            return None;
        }
        let sym = GetProcAddress(ntdll, b"NtQueryDirectoryFile\0".as_ptr())?;
        Some(std::mem::transmute::<_, NtQueryDirFn>(sym))
    }) {
        Some(f) => f,
        None => return Err(io::Error::new(io::ErrorKind::Unsupported, "no ntdll")),
    };

    let dir_str = dir.to_string_lossy();
    let mut wide = Vec::new();
    crate::path::utf8_to_wide_into(&dir_str, &mut wide, true);

    let handle = unsafe {
        CreateFileW(
            wide.as_ptr(),
            FILE_LIST_DIRECTORY,
            FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
            std::ptr::null(),
            OPEN_EXISTING,
            FILE_FLAG_BACKUP_SEMANTICS,
            std::ptr::null_mut(),
        )
    };
    if handle == INVALID_HANDLE_VALUE || handle.is_null() {
        return Err(io::Error::last_os_error());
    }

    // 64 KiB aligned buffer (8-byte alignment required by NtQueryDirectoryFile)
    let mut buf = vec![0u64; 8192];
    let buf_bytes = (buf.len() * 8) as u32;
    let mut iosb = IoStatusBlock {
        status_or_ptr: 0,
        information: 0,
    };
    let mut name_scratch = Vec::with_capacity(128);
    let mut restart = 1u8;

    const FILE_ID_BOTH_DIRECTORY_INFORMATION: u32 = 37;
    const STATUS_NO_MORE_FILES: i32 = 0x8000_0006u32 as i32;

    loop {
        let status = unsafe {
            nt_query(
                handle,
                std::ptr::null_mut(),
                std::ptr::null(),
                std::ptr::null(),
                &mut iosb,
                buf.as_mut_ptr() as *mut c_void,
                buf_bytes,
                FILE_ID_BOTH_DIRECTORY_INFORMATION,
                0,
                std::ptr::null(),
                restart,
            )
        };
        restart = 0;

        if status == STATUS_NO_MORE_FILES {
            break;
        }
        if status < 0 {
            unsafe { CloseHandle(handle) };
            return Err(io::Error::new(
                io::ErrorKind::Other,
                format!("NtQueryDirectoryFile failed: 0x{:08x}", status as u32),
            ));
        }

        let base = buf.as_ptr() as *const u8;
        let mut off = 0usize;
        loop {
            let info = unsafe { &*(base.add(off) as *const FileIdBothDirInfo) };
            let name_u16_len = (info.file_name_length as usize) / 2;
            let name_ptr = std::ptr::addr_of!(info.file_name) as *const u16;
            let name_u16 = unsafe { std::slice::from_raw_parts(name_ptr, name_u16_len) };

            let is_dot = (name_u16_len == 1 && name_u16[0] == b'.' as u16)
                || (name_u16_len == 2 && name_u16[0] == b'.' as u16 && name_u16[1] == b'.' as u16);

            if !is_dot {
                crate::path::wide_to_utf8_into(name_u16, &mut name_scratch);
                let attrs = info.file_attributes;
                let is_dir = (attrs & FILE_ATTRIBUTE_DIRECTORY) != 0;
                let is_symlink = (attrs & FILE_ATTRIBUTE_REPARSE_POINT) != 0;
                let is_readonly = (attrs & FILE_ATTRIBUTE_READONLY) != 0;
                let is_hidden = (attrs & FILE_ATTRIBUTE_HIDDEN) != 0 || name_scratch.starts_with(b".");
                let (mtime_sec, mtime_nsec) = filetime_to_unix(info.last_write_time);
                let (atime_sec, _) = filetime_to_unix(info.last_access_time);
                let (ctime_sec, _) = filetime_to_unix(info.creation_time);
                let mode = if is_dir {
                    0o040755
                } else if is_symlink {
                    0o120777
                } else if is_readonly {
                    0o100444
                } else {
                    0o100644
                };

                out.push(FastDirEntry {
                    name: name_scratch.clone(),
                    is_dir,
                    is_symlink,
                    is_hidden,
                    is_readonly,
                    size: info.end_of_file.max(0) as u64,
                    alloc_size: info.allocation_size.max(0) as u64,
                    mtime_sec,
                    mtime_nsec,
                    atime_sec,
                    ctime_sec,
                    file_id: info.file_id as u64 as u128,
                    mode,
                });
            }

            if info.next_entry_offset == 0 {
                break;
            }
            off += info.next_entry_offset as usize;
        }
    }

    unsafe { CloseHandle(handle) };
    Ok(())
}

#[cfg(windows)]
fn read_dir_win32_large(dir: &Path, out: &mut Vec<FastDirEntry>) -> io::Result<()> {
    use windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE;
    use windows_sys::Win32::Storage::FileSystem::{
        FindClose, FindFirstFileExW, FindNextFileW, FindExInfoBasic, FindExSearchNameMatch,
        FILE_ATTRIBUTE_DIRECTORY, FILE_ATTRIBUTE_HIDDEN, FILE_ATTRIBUTE_READONLY,
        FILE_ATTRIBUTE_REPARSE_POINT, FIND_FIRST_EX_LARGE_FETCH, WIN32_FIND_DATAW,
    };

    let mut pat = dir.to_string_lossy().into_owned();
    if !pat.ends_with('\\') && !pat.ends_with('/') {
        pat.push('\\');
    }
    pat.push('*');

    let mut wide = Vec::new();
    crate::path::utf8_to_wide_into(&pat, &mut wide, true);

    let mut data: WIN32_FIND_DATAW = unsafe { std::mem::zeroed() };
    let h = unsafe {
        FindFirstFileExW(
            wide.as_ptr(),
            FindExInfoBasic,
            &mut data as *mut _ as *mut _,
            FindExSearchNameMatch,
            std::ptr::null(),
            FIND_FIRST_EX_LARGE_FETCH,
        )
    };
    if h == INVALID_HANDLE_VALUE {
        return Err(io::Error::last_os_error());
    }

    let mut name_scratch = Vec::with_capacity(128);
    loop {
        let nul_pos = data
            .cFileName
            .iter()
            .position(|&c| c == 0)
            .unwrap_or(data.cFileName.len());
        let name_u16 = &data.cFileName[..nul_pos];
        let is_dot = (nul_pos == 1 && name_u16[0] == b'.' as u16)
            || (nul_pos == 2 && name_u16[0] == b'.' as u16 && name_u16[1] == b'.' as u16);

        if !is_dot {
            crate::path::wide_to_utf8_into(name_u16, &mut name_scratch);
            let attrs = data.dwFileAttributes;
            let is_dir = (attrs & FILE_ATTRIBUTE_DIRECTORY) != 0;
            let is_symlink = (attrs & FILE_ATTRIBUTE_REPARSE_POINT) != 0;
            let is_readonly = (attrs & FILE_ATTRIBUTE_READONLY) != 0;
            let is_hidden = (attrs & FILE_ATTRIBUTE_HIDDEN) != 0 || name_scratch.starts_with(b".");
            let size = ((data.nFileSizeHigh as u64) << 32) | (data.nFileSizeLow as u64);
            let ft_m = ((data.ftLastWriteTime.dwHighDateTime as i64) << 32)
                | (data.ftLastWriteTime.dwLowDateTime as u32 as i64);
            let ft_a = ((data.ftLastAccessTime.dwHighDateTime as i64) << 32)
                | (data.ftLastAccessTime.dwLowDateTime as u32 as i64);
            let ft_c = ((data.ftCreationTime.dwHighDateTime as i64) << 32)
                | (data.ftCreationTime.dwLowDateTime as u32 as i64);
            let (mtime_sec, mtime_nsec) = filetime_to_unix(ft_m);
            let (atime_sec, _) = filetime_to_unix(ft_a);
            let (ctime_sec, _) = filetime_to_unix(ft_c);
            let mode = if is_dir {
                0o040755
            } else if is_symlink {
                0o120777
            } else if is_readonly {
                0o100444
            } else {
                0o100644
            };
            out.push(FastDirEntry {
                name: name_scratch.clone(),
                is_dir,
                is_symlink,
                is_hidden,
                is_readonly,
                size,
                alloc_size: size.div_ceil(4096) * 4096,
                mtime_sec,
                mtime_nsec,
                atime_sec,
                ctime_sec,
                file_id: 0,
                mode,
            });
        }

        if unsafe { FindNextFileW(h, &mut data) } == 0 {
            break;
        }
    }
    unsafe { FindClose(h) };
    Ok(())
}
