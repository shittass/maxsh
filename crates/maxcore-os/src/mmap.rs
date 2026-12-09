//! Zero-copy read-only file mapping for Windows (`CreateFileMappingW` + `MapViewOfFile`
//! + `PrefetchVirtualMemory`) and Unix (`mmap` + `madvise`).

use std::fs::File;
use std::io;
use std::path::Path;

/// Immutable memory-mapped view of a regular file.
pub struct FileMap {
    ptr: *const u8,
    len: usize,
    #[cfg(windows)]
    mapping: windows_sys::Win32::Foundation::HANDLE,
}

// SAFETY: `FileMap` owns an immutable read-only kernel view unmapped exclusively on `Drop`.
unsafe impl Send for FileMap {}
unsafe impl Sync for FileMap {}

impl FileMap {
    /// Open and map a file by path. Returns `Ok(None)` if the file is empty (0 bytes).
    pub fn open(path: &Path, sequential: bool) -> io::Result<Option<Self>> {
        let file = File::open(path)?;
        Self::from_file(&file, sequential)
    }

    /// Map an already-open `File`. Returns `Ok(None)` if the file is empty.
    pub fn from_file(file: &File, sequential: bool) -> io::Result<Option<Self>> {
        let meta = file.metadata()?;
        if !meta.is_file() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "cannot mmap non-regular file",
            ));
        }
        let size = meta.len();
        if size == 0 {
            return Ok(None);
        }
        let len = usize::try_from(size)
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "file exceeds usize"))?;

        #[cfg(unix)]
        {
            use std::os::fd::AsRawFd;
            unsafe { Self::from_raw_fd(file.as_raw_fd(), len, sequential).map(Some) }
        }
        #[cfg(windows)]
        {
            use std::os::windows::io::AsRawHandle;
            unsafe { Self::from_raw_handle(file.as_raw_handle(), len, sequential).map(Some) }
        }
    }

    #[cfg(unix)]
    pub unsafe fn from_raw_fd(fd: i32, len: usize, sequential: bool) -> io::Result<Self> {
        let p = libc::mmap(
            std::ptr::null_mut(),
            len,
            libc::PROT_READ,
            libc::MAP_PRIVATE,
            fd,
            0,
        );
        if p == libc::MAP_FAILED {
            return Err(io::Error::last_os_error());
        }
        if sequential {
            let _ = libc::madvise(p, len, libc::MADV_SEQUENTIAL);
        }
        Ok(FileMap {
            ptr: p as *const u8,
            len,
        })
    }

    #[cfg(windows)]
    pub unsafe fn from_raw_handle(
        handle: *mut std::ffi::c_void,
        len: usize,
        sequential: bool,
    ) -> io::Result<Self> {
        use windows_sys::Win32::Foundation::{CloseHandle, HANDLE};
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, MapViewOfFile, FILE_MAP_READ, PAGE_READONLY,
        };

        let h: HANDLE = handle as HANDLE;
        let mapping = CreateFileMappingW(h, std::ptr::null(), PAGE_READONLY, 0, 0, std::ptr::null());
        if mapping.is_null() {
            return Err(io::Error::last_os_error());
        }
        let view = MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, len);
        if view.Value.is_null() {
            let err = io::Error::last_os_error();
            CloseHandle(mapping);
            return Err(err);
        }
        let ptr = view.Value as *const u8;
        if sequential && len >= (4 << 20) {
            prefetch_windows(ptr, len.min(64 << 20));
        }
        Ok(FileMap { ptr, len, mapping })
    }

    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        // SAFETY: `ptr..ptr+len` is valid for the lifetime of `self`.
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl Drop for FileMap {
    fn drop(&mut self) {
        #[cfg(unix)]
        unsafe {
            libc::munmap(self.ptr as *mut libc::c_void, self.len);
        }
        #[cfg(windows)]
        unsafe {
            use windows_sys::Win32::Foundation::CloseHandle;
            use windows_sys::Win32::System::Memory::{UnmapViewOfFile, MEMORY_MAPPED_VIEW_ADDRESS};
            UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS {
                Value: self.ptr as *mut std::ffi::c_void,
            });
            CloseHandle(self.mapping);
        }
    }
}

/// Hint Windows memory manager to asynchronously fault pages for cold sequential scans.
#[cfg(windows)]
unsafe fn prefetch_windows(ptr: *const u8, len: usize) {
    use std::sync::OnceLock;
    use windows_sys::Win32::Foundation::HANDLE;
    use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleA, GetProcAddress};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;

    #[repr(C)]
    struct Win32MemoryRangeEntry {
        virtual_address: *mut std::ffi::c_void,
        number_of_bytes: usize,
    }
    type PrefetchFn = unsafe extern "system" fn(
        HANDLE,
        usize,
        *const Win32MemoryRangeEntry,
        u32,
    ) -> i32;

    static PREFETCH: OnceLock<Option<PrefetchFn>> = OnceLock::new();
    let f = *PREFETCH.get_or_init(|| {
        let k32 = GetModuleHandleA(b"kernel32.dll\0".as_ptr());
        if k32.is_null() {
            return None;
        }
        let sym = GetProcAddress(k32, b"PrefetchVirtualMemory\0".as_ptr())?;
        Some(std::mem::transmute::<_, PrefetchFn>(sym))
    });

    if let Some(prefetch) = f {
        let entry = Win32MemoryRangeEntry {
            virtual_address: ptr as *mut std::ffi::c_void,
            number_of_bytes: len,
        };
        let _ = prefetch(GetCurrentProcess(), 1, &entry, 0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn mmap_roundtrip() {
        let tmp = std::env::temp_dir().join("maxcore_os_mmap_test.txt");
        {
            let mut f = File::create(&tmp).unwrap();
            f.write_all(b"hello physical limit mmap!\n").unwrap();
        }
        let m = FileMap::open(&tmp, true).unwrap().unwrap();
        assert_eq!(m.as_slice(), b"hello physical limit mmap!\n");
        let _ = std::fs::remove_file(&tmp);
    }
}
