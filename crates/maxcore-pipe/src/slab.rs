//! Zero-copy immutable byte slabs passed across in-process pipeline stages.

use std::sync::Arc;

use maxcore_os::FileMap;

/// Reference-counted immutable byte region enabling zero-copy `cat | grep`,
/// zero-copy `tee` fan-out, and static page reuse for `yes` / `/dev/zero`.
#[derive(Clone)]
pub enum DataSlab {
    /// Zero-copy slice directly into a memory-mapped file (`MapViewOfFile` / `mmap`).
    Mapped {
        map: Arc<FileMap>,
        off: usize,
        len: usize,
    },
    /// Shared heap buffer (O(1) clone for `tee` fan-out).
    Shared {
        buf: Arc<Vec<u8>>,
        off: usize,
        len: usize,
    },
    /// Static immutable bytes (e.g., 64 KiB zero page or pre-filled `yes` block).
    Static(&'static [u8]),
}

impl DataSlab {
    #[inline]
    pub fn from_vec(v: Vec<u8>) -> Self {
        let len = v.len();
        Self::Shared {
            buf: Arc::new(v),
            off: 0,
            len,
        }
    }

    #[inline]
    pub fn from_map(map: Arc<FileMap>) -> Self {
        let len = map.len();
        Self::Mapped { map, off: 0, len }
    }

    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        match self {
            Self::Mapped { map, off, len } => &map.as_slice()[*off..*off + *len],
            Self::Shared { buf, off, len } => &buf[*off..*off + *len],
            Self::Static(s) => s,
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        match self {
            Self::Mapped { len, .. } | Self::Shared { len, .. } => *len,
            Self::Static(s) => s.len(),
        }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Zero-copy subslice (O(1) refcount bump).
    #[inline]
    pub fn subslice(&self, start: usize, end: usize) -> Self {
        let cur_len = self.len();
        let s = start.min(cur_len);
        let e = end.clamp(s, cur_len);
        let n = e - s;
        match self {
            Self::Mapped { map, off, .. } => Self::Mapped {
                map: Arc::clone(map),
                off: *off + s,
                len: n,
            },
            Self::Shared { buf, off, .. } => Self::Shared {
                buf: Arc::clone(buf),
                off: *off + s,
                len: n,
            },
            Self::Static(sl) => Self::Static(&sl[s..e]),
        }
    }
}
