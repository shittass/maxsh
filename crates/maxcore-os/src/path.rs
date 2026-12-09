//! Agent-friendly POSIX <-> Windows path resolution, virtual `/dev/*` devices,
//! and AVX2-accelerated UTF-8 <-> UTF-16 stack transcoding.

use std::path::{Path, PathBuf};

/// Virtual POSIX devices handled directly in user space without OS kernel pitfalls.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VirtualDev {
    Null,
    Zero,
    Urandom,
    Stdin,
    Stdout,
    Stderr,
    Fd(u32),
}

/// Detect whether `p` names a POSIX virtual device (`/dev/null`, `/dev/fd/N`, etc.).
#[inline]
pub fn is_virtual_dev(p: &[u8]) -> Option<VirtualDev> {
    if !p.starts_with(b"/dev/") {
        if cfg!(windows) && (p.eq_ignore_ascii_case(b"NUL") || p.eq_ignore_ascii_case(b"\\\\.\\NUL"))
        {
            return Some(VirtualDev::Null);
        }
        return None;
    }
    match &p[5..] {
        b"null" => Some(VirtualDev::Null),
        b"zero" => Some(VirtualDev::Zero),
        b"urandom" | b"random" => Some(VirtualDev::Urandom),
        b"stdin" => Some(VirtualDev::Stdin),
        b"stdout" => Some(VirtualDev::Stdout),
        b"stderr" => Some(VirtualDev::Stderr),
        rest if rest.starts_with(b"fd/") => {
            let num = std::str::from_utf8(&rest[3..]).ok()?.parse::<u32>().ok()?;
            Some(VirtualDev::Fd(num))
        }
        _ => None,
    }
}

/// Convert a POSIX-style drive prefix (`/c/Users/...` or `/mnt/c/Users/...`)
/// to a native Windows path (`C:\Users\...`) when running on Windows.
/// On Unix, returns the path unchanged.
pub fn translate_posix_drive(raw: &str) -> Option<String> {
    if !cfg!(windows) {
        return None;
    }
    let bytes = raw.as_bytes();
    // `/mnt/c/...` or `/mnt/c`
    if bytes.len() >= 6
        && bytes[0] == b'/'
        && bytes[1..5].eq_ignore_ascii_case(b"mnt/")
        && bytes[5].is_ascii_alphabetic()
        && (bytes.len() == 6 || bytes[6] == b'/')
    {
        let drive = bytes[5].to_ascii_uppercase() as char;
        let rest = if bytes.len() > 6 { &raw[6..] } else { "/" };
        let mut out = String::with_capacity(rest.len() + 2);
        out.push(drive);
        out.push(':');
        for ch in rest.chars() {
            out.push(if ch == '/' { '\\' } else { ch });
        }
        return Some(out);
    }
    // `/c/...` or `/c`
    if bytes.len() >= 2
        && bytes[0] == b'/'
        && bytes[1].is_ascii_alphabetic()
        && (bytes.len() == 2 || bytes[2] == b'/')
    {
        let drive = bytes[1].to_ascii_uppercase() as char;
        let rest = if bytes.len() > 2 { &raw[2..] } else { "/" };
        let mut out = String::with_capacity(rest.len() + 2);
        out.push(drive);
        out.push(':');
        for ch in rest.chars() {
            out.push(if ch == '/' { '\\' } else { ch });
        }
        return Some(out);
    }
    None
}

/// Resolve `raw` against `cwd` with lexical `.` / `..` folding and cross-platform
/// drive handling. Never mangles non-path flags; always returns a normalized OS `PathBuf`.
pub fn resolve_path(cwd: &Path, raw: &str) -> PathBuf {
    if raw.is_empty() {
        return cwd.to_path_buf();
    }

    // Preserve POSIX virtual devices (`/dev/null`, `/dev/zero`, `/dev/urandom`, `/dev/stdin`, ...)
    // intact so `IoReader::open_path` / `IoWriter::open_path` handle them with zero syscalls AND
    // direct OS opens on Windows succeed via `NUL`.
    if let Some(dev) = is_virtual_dev(raw.as_bytes()) {
        #[cfg(windows)]
        {
            if dev == VirtualDev::Null {
                return PathBuf::from("NUL");
            }
        }
        let _ = dev;
        return PathBuf::from(raw);
    }

    // Check POSIX drive prefix on Windows first.
    if let Some(win_abs) = translate_posix_drive(raw) {
        return lexical_normalize(Path::new(&win_abs));
    }

    #[cfg(not(windows))]
    let p = Path::new(raw);
    let combined = if is_abs_str(raw) {
        #[cfg(windows)]
        {
            if raw.starts_with('/') && !raw.starts_with("//") {
                // Root-relative POSIX path like `/tmp/foo` -> map onto current drive root
                let mut root = drive_root_of(cwd);
                root.push(&raw[1..].replace('/', "\\"));
                root
            } else {
                PathBuf::from(raw.replace('/', "\\"))
            }
        }
        #[cfg(not(windows))]
        {
            p.to_path_buf()
        }
    } else {
        #[cfg(windows)]
        {
            cwd.join(raw.replace('/', "\\"))
        }
        #[cfg(not(windows))]
        {
            cwd.join(p)
        }
    };

    lexical_normalize(&combined)
}

#[inline]
fn is_abs_str(s: &str) -> bool {
    let b = s.as_bytes();
    if b.is_empty() {
        return false;
    }
    if b[0] == b'/' || b[0] == b'\\' {
        return true;
    }
    b.len() >= 2 && b[0].is_ascii_alphabetic() && b[1] == b':'
}

#[cfg(windows)]
fn drive_root_of(cwd: &Path) -> PathBuf {
    let s = cwd.to_string_lossy();
    let b = s.as_bytes();
    if b.len() >= 2 && b[1] == b':' {
        PathBuf::from(format!("{}:\\", (b[0] as char).to_ascii_uppercase()))
    } else {
        PathBuf::from("C:\\")
    }
}

/// Pure lexical normalization (folds `.` and `..` without touching the filesystem).
pub fn lexical_normalize(path: &Path) -> PathBuf {
    use std::path::Component;
    let mut out = PathBuf::new();
    for comp in path.components() {
        match comp {
            Component::Prefix(p) => out.push(p.as_os_str()),
            Component::RootDir => out.push(comp.as_os_str()),
            Component::CurDir => {}
            Component::ParentDir => {
                if !out.pop() {
                    // Only push `..` if path is relative
                    if !out.has_root() {
                        out.push("..");
                    }
                }
            }
            Component::Normal(c) => out.push(c),
        }
    }
    if out.as_os_str().is_empty() {
        out.push(".");
    }
    out
}

/// Normalize any path to forward-slash POSIX display string (`C:/Users/foo` or `/tmp/foo`),
/// ideal for consistent agent output without backslash escaping surprises.
pub fn to_posix_display(path: &Path) -> String {
    let s = path.to_string_lossy();
    let stripped = s.strip_prefix(r"\\?\").unwrap_or(&s);
    if stripped.contains('\\') {
        stripped.replace('\\', "/")
    } else {
        stripped.to_owned()
    }
}

/// Normalize a byte path to forward slashes.
pub fn normalize_posix(raw: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(raw.len());
    for &b in raw {
        out.push(if b == b'\\' { b'/' } else { b });
    }
    out
}

// ────────────────────────────────────────────────────────────────────────────
// AVX2-accelerated UTF-8 -> UTF-16LE NUL-terminated path encoder (zero-alloc)
// ────────────────────────────────────────────────────────────────────────────

/// Encode UTF-8 bytes into a NUL-terminated UTF-16 buffer `out` (clears `out` first).
/// On x86_64 with AVX2, pure-ASCII segments widen 16 bytes -> 16 `u16` per `vpmovzxbw`.
/// On Windows, automatically prepends `\\?\` when an absolute path exceeds 240 UTF-16 units.
pub fn utf8_to_wide_into(src: &str, out: &mut Vec<u16>, auto_long_prefix: bool) {
    out.clear();
    let bytes = src.as_bytes();
    let needs_prefix = cfg!(windows)
        && auto_long_prefix
        && bytes.len() >= 240
        && bytes.len() >= 3
        && bytes[1] == b':'
        && !src.starts_with(r"\\?\");

    out.reserve(bytes.len() + if needs_prefix { 5 } else { 1 });
    if needs_prefix {
        out.extend_from_slice(&[b'\\' as u16, b'\\' as u16, b'?' as u16, b'\\' as u16]);
    }

    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") {
            let consumed = unsafe { widen_ascii_avx2(bytes, out) };
            if consumed == bytes.len() {
                out.push(0);
                return;
            }
            for ch in src[consumed..].chars() {
                let mut buf = [0u16; 2];
                let slice = ch.encode_utf16(&mut buf);
                out.extend_from_slice(slice);
            }
            out.push(0);
            return;
        }
    }

    for ch in src.chars() {
        let mut buf = [0u16; 2];
        let slice = ch.encode_utf16(&mut buf);
        out.extend_from_slice(slice);
    }
    out.push(0);
}

/// Widen leading pure-ASCII prefix (converting `/` -> `\` on Windows if needed? No,
/// caller normalizes separators if desired; this widens raw ASCII bytes 16 at a time).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn widen_ascii_avx2(bytes: &[u8], out: &mut Vec<u16>) -> usize {
    use std::arch::x86_64::*;
    let len = bytes.len();
    let mut i = 0usize;
    let ptr = bytes.as_ptr();
    while i + 16 <= len {
        let v = _mm_loadu_si128(ptr.add(i) as *const __m128i);
        if _mm_movemask_epi8(v) != 0 {
            break;
        }
        let wide = _mm256_cvtepu8_epi16(v);
        let cur = out.len();
        out.reserve(16);
        _mm256_storeu_si256(out.as_mut_ptr().add(cur) as *mut __m256i, wide);
        out.set_len(cur + 16);
        i += 16;
    }
    while i < len && bytes[i] < 0x80 {
        out.push(bytes[i] as u16);
        i += 1;
    }
    i
}

/// Fast UTF-16LE slice -> UTF-8 `Vec<u8>` with AVX2 ASCII pack fast path.
pub fn wide_to_utf8_into(wide: &[u16], out: &mut Vec<u8>) {
    out.clear();
    out.reserve(wide.len());

    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") {
            let consumed = unsafe { narrow_ascii_avx2(wide, out) };
            if consumed == wide.len() {
                return;
            }
            for r in char::decode_utf16(wide[consumed..].iter().copied()) {
                let c = r.unwrap_or('\u{FFFD}');
                let mut buf = [0u8; 4];
                out.extend_from_slice(c.encode_utf8(&mut buf).as_bytes());
            }
            return;
        }
    }

    for r in char::decode_utf16(wide.iter().copied()) {
        let c = r.unwrap_or('\u{FFFD}');
        let mut buf = [0u8; 4];
        out.extend_from_slice(c.encode_utf8(&mut buf).as_bytes());
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn narrow_ascii_avx2(wide: &[u16], out: &mut Vec<u8>) -> usize {
    use std::arch::x86_64::*;
    let len = wide.len();
    let mut i = 0usize;
    let ptr = wide.as_ptr();
    let high_mask = _mm256_set1_epi16(0xFF80u16 as i16);
    while i + 16 <= len {
        let v = _mm256_loadu_si256(ptr.add(i) as *const __m256i);
        if _mm256_testz_si256(v, high_mask) == 0 {
            break;
        }
        let lo = _mm256_castsi256_si128(v);
        let hi = _mm256_extracti128_si256(v, 1);
        let packed = _mm_packus_epi16(lo, hi);
        let cur = out.len();
        out.reserve(16);
        _mm_storeu_si128(out.as_mut_ptr().add(cur) as *mut __m128i, packed);
        out.set_len(cur + 16);
        i += 16;
    }
    while i < len && wide[i] < 0x80 {
        out.push(wide[i] as u8);
        i += 1;
    }
    i
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn avx2_wide_roundtrip() {
        let mut w = Vec::new();
        let mut b = Vec::new();
        let samples = [
            "C:/Users/Rjian/Desktop/maxsh/crates/maxcore-os/src/path.rs",
            "hello-世界-🦀-test-1234567890abcdef",
            "",
            "a",
        ];
        for s in samples {
            utf8_to_wide_into(s, &mut w, false);
            assert_eq!(*w.last().unwrap(), 0);
            wide_to_utf8_into(&w[..w.len() - 1], &mut b);
            assert_eq!(std::str::from_utf8(&b).unwrap(), s);
        }
    }

    #[test]
    fn virtual_dev_detection() {
        assert_eq!(is_virtual_dev(b"/dev/null"), Some(VirtualDev::Null));
        assert_eq!(is_virtual_dev(b"/dev/zero"), Some(VirtualDev::Zero));
        assert_eq!(is_virtual_dev(b"/dev/fd/3"), Some(VirtualDev::Fd(3)));
        assert_eq!(is_virtual_dev(b"/tmp/null"), None);
    }
}
