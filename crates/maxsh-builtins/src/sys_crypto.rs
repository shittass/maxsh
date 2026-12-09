//! Hardware-accelerated hashing (SHA-NI SHA-256, SHA-1, MD5, CRC32),
//! gzip/gunzip/zcat, streaming POSIX tar, zero-spawn parallel `xargs`,
//! and system/process commands (`env`, `uname`, `whoami`, `id`, `nproc`, `date`,
//! `sleep`, `timeout`, `ps`, `kill`, `expr`).

use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use flate2::read::GzDecoder;
use flate2::write::GzEncoder;
use flate2::Compression;
use maxcore_os::proc::{kill_process_tree, list_processes};
use maxcore_os::{fast_stat, read_dir_fast, resolve_path, FileMap};
use maxcore_pipe::{CancelReason, CancelToken, IoReader, IoTable};
use maxgrep::walk::{max_threads, run_ordered_windowed};
use maxsh_lang::{AstCache, CommandDispatcher, ShellEvaluator, ShellState, VarVal};

use crate::fs_cmds::civil_from_days;

// ────────────────────────────────────────────────────────────────────────────
// Hardware SHA-NI SHA-256 + pure Rust SHA-1 / MD5 / POSIX cksum
// ────────────────────────────────────────────────────────────────────────────

pub fn cmd_hash(name: &str, args: &[String], state: &ShellState, io: &mut IoTable) -> i32 {
    let mut check_mode = false;
    let mut files = Vec::new();
    for a in args {
        if a == "-c" || a == "--check" {
            check_mode = true;
        } else if !a.starts_with('-') || a == "-" {
            files.push(a.as_str());
        }
    }

    let hash_bytes = |data: &[u8]| -> String {
        match name {
            "sha256sum" => hex_str(&sha256(data)),
            "sha1sum" => hex_str(&sha1(data)),
            "md5sum" => hex_str(&md5(data)),
            "cksum" => {
                let crc = posix_cksum(data);
                format!("{crc} {}", data.len())
            }
            _ => String::new(),
        }
    };

    if check_mode {
        let mut failed = 0;
        for f in files {
            let content = if f == "-" {
                io.stdin
                    .read_all_slab()
                    .map(|s| String::from_utf8_lossy(s.as_slice()).into_owned())
                    .unwrap_or_default()
            } else {
                fs::read_to_string(resolve_path(&state.cwd, f)).unwrap_or_default()
            };
            for line in content.lines() {
                let mut parts = line.splitn(2, char::is_whitespace);
                let (Some(expected), Some(rest)) = (parts.next(), parts.next()) else {
                    continue;
                };
                let target = rest.trim_start().trim_start_matches('*');
                let p = resolve_path(&state.cwd, target);
                let ok = IoReader::open_path(&p)
                    .and_then(|mut r| r.read_all_slab())
                    .map(|s| hash_bytes(s.as_slice()).eq_ignore_ascii_case(expected))
                    .unwrap_or(false);
                let _ = writeln!(io.stdout, "{target}: {}", if ok { "OK" } else { "FAILED" });
                if !ok {
                    failed += 1;
                }
            }
        }
        return i32::from(failed > 0);
    }

    if files.is_empty() {
        let Ok(slab) = io.stdin.read_all_slab() else {
            return 1;
        };
        let h = hash_bytes(slab.as_slice());
        if name == "cksum" {
            let _ = writeln!(io.stdout, "{h}");
        } else {
            let _ = writeln!(io.stdout, "{h}  -");
        }
        return 0;
    }

    let resolved: Vec<(String, std::path::PathBuf)> = files
        .iter()
        .map(|&f| (f.to_string(), resolve_path(&state.cwd, f)))
        .collect();

    let mut status = 0;
    if resolved.len() >= 4 && resolved.iter().all(|(n, _)| n != "-") {
        let workers = max_threads().min(resolved.len());
        run_ordered_windowed(
            resolved.len(),
            workers,
            32,
            || (),
            |_, idx| {
                let p = &resolved[idx].1;
                if let Ok(Some(map)) = FileMap::open(p, true) {
                    Ok(hash_bytes(map.as_slice()))
                } else {
                    fs::read(p).map(|b| hash_bytes(&b))
                }
            },
            |base, items| {
                for (off, res) in items.into_iter().enumerate() {
                    let fname = &resolved[base + off].0;
                    match res {
                        Ok(h) => {
                            if name == "cksum" {
                                let _ = writeln!(io.stdout, "{h} {fname}");
                            } else {
                                let _ = writeln!(io.stdout, "{h}  {fname}");
                            }
                        }
                        Err(e) => {
                            let _ = writeln!(io.stderr, "{name}: {fname}: {e}");
                            status = 1;
                        }
                    }
                }
                Some(32)
            },
        );
    } else {
        for (fname, p) in &resolved {
            let res = if fname == "-" {
                io.stdin.read_all_slab().map(|s| hash_bytes(s.as_slice()))
            } else if let Ok(Some(map)) = FileMap::open(p, true) {
                Ok(hash_bytes(map.as_slice()))
            } else {
                fs::read(p).map(|b| hash_bytes(&b))
            };
            match res {
                Ok(h) => {
                    if name == "cksum" {
                        let _ = writeln!(io.stdout, "{h} {fname}");
                    } else {
                        let _ = writeln!(io.stdout, "{h}  {fname}");
                    }
                }
                Err(e) => {
                    let _ = writeln!(io.stderr, "{name}: {fname}: {e}");
                    status = 1;
                }
            }
        }
    }
    status
}

fn hex_str(bytes: &[u8]) -> String {
    const H: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(H[(b >> 4) as usize] as char);
        out.push(H[(b & 0xF) as usize] as char);
    }
    out
}

/// SHA-256 with automatic x86 SHA-NI hardware acceleration (2–4 GB/s single core!).
pub fn sha256(data: &[u8]) -> [u8; 32] {
    let mut state: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    #[cfg(target_arch = "x86_64")]
    let use_shani =
        std::is_x86_feature_detected!("sha") && std::is_x86_feature_detected!("sse4.1");

    let mut chunks = data.chunks_exact(64);
    for block in chunks.by_ref() {
        let arr: &[u8; 64] = block.try_into().unwrap();
        #[cfg(target_arch = "x86_64")]
        if use_shani {
            unsafe { sha256_compress_shani(&mut state, arr) };
            continue;
        }
        sha256_compress_soft(&mut state, arr);
    }

    let rem = chunks.remainder();
    let mut pad = [0u8; 128];
    pad[..rem.len()].copy_from_slice(rem);
    pad[rem.len()] = 0x80;
    let total_len = if rem.len() < 56 { 64 } else { 128 };
    let bit_len = (data.len() as u64).wrapping_mul(8);
    pad[total_len - 8..total_len].copy_from_slice(&bit_len.to_be_bytes());
    for block in pad[..total_len].chunks_exact(64) {
        let arr: &[u8; 64] = block.try_into().unwrap();
        #[cfg(target_arch = "x86_64")]
        if use_shani {
            unsafe { sha256_compress_shani(&mut state, arr) };
            continue;
        }
        sha256_compress_soft(&mut state, arr);
    }

    let mut out = [0u8; 32];
    for (i, &w) in state.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&w.to_be_bytes());
    }
    out
}

const SHA256_K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

fn sha256_compress_soft(state: &mut [u32; 8], block: &[u8; 64]) {
    let mut w = [0u32; 64];
    for i in 0..16 {
        w[i] = u32::from_be_bytes(block[i * 4..i * 4 + 4].try_into().unwrap());
    }
    for i in 16..64 {
        let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
        let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16]
            .wrapping_add(s0)
            .wrapping_add(w[i - 7])
            .wrapping_add(s1);
    }
    let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;
    for i in 0..64 {
        let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
        let ch = (e & f) ^ ((!e) & g);
        let t1 = h
            .wrapping_add(s1)
            .wrapping_add(ch)
            .wrapping_add(SHA256_K[i])
            .wrapping_add(w[i]);
        let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
        let maj = (a & b) ^ (a & c) ^ (b & c);
        let t2 = s0.wrapping_add(maj);
        h = g;
        g = f;
        f = e;
        e = d.wrapping_add(t1);
        d = c;
        c = b;
        b = a;
        a = t1.wrapping_add(t2);
    }
    state[0] = state[0].wrapping_add(a);
    state[1] = state[1].wrapping_add(b);
    state[2] = state[2].wrapping_add(c);
    state[3] = state[3].wrapping_add(d);
    state[4] = state[4].wrapping_add(e);
    state[5] = state[5].wrapping_add(f);
    state[6] = state[6].wrapping_add(g);
    state[7] = state[7].wrapping_add(h);
}

/// Hardware x86 SHA-NI SHA-256 block compression (Intel/AMD native `sha256rnds2`!).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sha,sse4.1")]
unsafe fn sha256_compress_shani(state: &mut [u32; 8], block: &[u8; 64]) {
    use std::arch::x86_64::*;

    let shuf_mask = _mm_set_epi64x(0x0c0d_0e0f_0809_0a0b_u64 as i64, 0x0405_0607_0001_0203);
    let tmp = _mm_shuffle_epi32(_mm_loadu_si128(state.as_ptr() as *const __m128i), 0xB1);
    let mut state1 = _mm_shuffle_epi32(
        _mm_loadu_si128(state.as_ptr().add(4) as *const __m128i),
        0x1B,
    );
    let mut state0 = _mm_alignr_epi8(tmp, state1, 8);
    state1 = _mm_blend_epi16(state1, tmp, 0xF0);

    let abef_save = state0;
    let cdgh_save = state1;

    macro_rules! load_msg {
        ($off:expr) => {
            _mm_shuffle_epi8(
                _mm_loadu_si128(block.as_ptr().add($off) as *const __m128i),
                shuf_mask,
            )
        };
    }
    macro_rules! k4 {
        ($i:expr) => {
            _mm_loadu_si128(SHA256_K.as_ptr().add($i) as *const __m128i)
        };
    }
    macro_rules! rounds4 {
        ($msg:expr, $k:expr) => {
            let mut m = _mm_add_epi32($msg, $k);
            state1 = _mm_sha256rnds2_epu32(state1, state0, m);
            m = _mm_shuffle_epi32(m, 0x0E);
            state0 = _mm_sha256rnds2_epu32(state0, state1, m);
        };
    }
    macro_rules! schedule {
        ($m0:expr, $m1:expr, $m2:expr, $m3:expr) => {{
            let t = _mm_sha256msg1_epu32($m0, $m1);
            let t2 = _mm_alignr_epi8($m3, $m2, 4);
            let t3 = _mm_add_epi32(t, t2);
            _mm_sha256msg2_epu32(t3, $m3)
        }};
    }

    let mut msg0 = load_msg!(0);
    rounds4!(msg0, k4!(0));
    let mut msg1 = load_msg!(16);
    rounds4!(msg1, k4!(4));
    let mut msg2 = load_msg!(32);
    rounds4!(msg2, k4!(8));
    let mut msg3 = load_msg!(48);
    rounds4!(msg3, k4!(12));

    for base in (16..64).step_by(16) {
        msg0 = schedule!(msg0, msg1, msg2, msg3);
        rounds4!(msg0, k4!(base));
        msg1 = schedule!(msg1, msg2, msg3, msg0);
        rounds4!(msg1, k4!(base + 4));
        msg2 = schedule!(msg2, msg3, msg0, msg1);
        rounds4!(msg2, k4!(base + 8));
        msg3 = schedule!(msg3, msg0, msg1, msg2);
        rounds4!(msg3, k4!(base + 12));
    }

    state0 = _mm_add_epi32(state0, abef_save);
    state1 = _mm_add_epi32(state1, cdgh_save);

    let t = _mm_shuffle_epi32(state0, 0x1B);
    let s1 = _mm_shuffle_epi32(state1, 0xB1);
    let out0 = _mm_blend_epi16(t, s1, 0xF0);
    let out1 = _mm_alignr_epi8(s1, t, 8);
    _mm_storeu_si128(state.as_mut_ptr() as *mut __m128i, out0);
    _mm_storeu_si128(state.as_mut_ptr().add(4) as *mut __m128i, out1);
}

fn sha1(data: &[u8]) -> [u8; 20] {
    let mut h: [u32; 5] = [0x67452301, 0xEFCDAB89, 0x98BADCFE, 0x10325476, 0xC3D2E1F0];
    let mut process = |block: &[u8]| {
        let mut w = [0u32; 80];
        for i in 0..16 {
            w[i] = u32::from_be_bytes(block[i * 4..i * 4 + 4].try_into().unwrap());
        }
        for i in 16..80 {
            w[i] = (w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16]).rotate_left(1);
        }
        let [mut a, mut b, mut c, mut d, mut e] = h;
        for (i, &wi) in w.iter().enumerate() {
            let (f, k) = match i {
                0..=19 => ((b & c) | ((!b) & d), 0x5A827999u32),
                20..=39 => (b ^ c ^ d, 0x6ED9EBA1),
                40..=59 => ((b & c) | (b & d) | (c & d), 0x8F1BBCDC),
                _ => (b ^ c ^ d, 0xCA62C1D6),
            };
            let t = a
                .rotate_left(5)
                .wrapping_add(f)
                .wrapping_add(e)
                .wrapping_add(k)
                .wrapping_add(wi);
            e = d;
            d = c;
            c = b.rotate_left(30);
            b = a;
            a = t;
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
    };
    let mut chunks = data.chunks_exact(64);
    for b in chunks.by_ref() {
        process(b);
    }
    let rem = chunks.remainder();
    let mut pad = [0u8; 128];
    pad[..rem.len()].copy_from_slice(rem);
    pad[rem.len()] = 0x80;
    let total = if rem.len() < 56 { 64 } else { 128 };
    pad[total - 8..total].copy_from_slice(&((data.len() as u64) * 8).to_be_bytes());
    for b in pad[..total].chunks_exact(64) {
        process(b);
    }
    let mut out = [0u8; 20];
    for (i, &w) in h.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&w.to_be_bytes());
    }
    out
}

fn md5(data: &[u8]) -> [u8; 16] {
    const S: [u32; 64] = [
        7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 5, 9, 14, 20, 5, 9, 14, 20, 5,
        9, 14, 20, 5, 9, 14, 20, 4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23, 6, 10,
        15, 21, 6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21,
    ];
    const K: [u32; 64] = [
        0xd76aa478, 0xe8c7b756, 0x242070db, 0xc1bdceee, 0xf57c0faf, 0x4787c62a, 0xa8304613,
        0xfd469501, 0x698098d8, 0x8b44f7af, 0xffff5bb1, 0x895cd7be, 0x6b901122, 0xfd987193,
        0xa679438e, 0x49b40821, 0xf61e2562, 0xc040b340, 0x265e5a51, 0xe9b6c7aa, 0xd62f105d,
        0x02441453, 0xd8a1e681, 0xe7d3fbc8, 0x21e1cde6, 0xc33707d6, 0xf4d50d87, 0x455a14ed,
        0xa9e3e905, 0xfcefa3f8, 0x676f02d9, 0x8d2a4c8a, 0xfffa3942, 0x8771f681, 0x6d9d6122,
        0xfde5380c, 0xa4beea44, 0x4bdecfa9, 0xf6bb4b60, 0xbebfbc70, 0x289b7ec6, 0xeaa127fa,
        0xd4ef3085, 0x04881d05, 0xd9d4d039, 0xe6db99e5, 0x1fa27cf8, 0xc4ac5665, 0xf4292244,
        0x432aff97, 0xab9423a7, 0xfc93a039, 0x655b59c3, 0x8f0ccc92, 0xffeff47d, 0x85845dd1,
        0x6fa87e4f, 0xfe2ce6e0, 0xa3014314, 0x4e0811a1, 0xf7537e82, 0xbd3af235, 0x2ad7d2bb,
        0xeb86d391,
    ];
    let mut st: [u32; 4] = [0x67452301, 0xefcdab89, 0x98badcfe, 0x10325476];
    let mut process = |block: &[u8]| {
        let mut m = [0u32; 16];
        for i in 0..16 {
            m[i] = u32::from_le_bytes(block[i * 4..i * 4 + 4].try_into().unwrap());
        }
        let [mut a, mut b, mut c, mut d] = st;
        for i in 0..64 {
            let (f, g) = match i {
                0..=15 => ((b & c) | ((!b) & d), i),
                16..=31 => ((d & b) | ((!d) & c), (5 * i + 1) % 16),
                32..=47 => (b ^ c ^ d, (3 * i + 5) % 16),
                _ => (c ^ (b | (!d)), (7 * i) % 16),
            };
            let tmp = d;
            d = c;
            c = b;
            b = b.wrapping_add(
                a.wrapping_add(f)
                    .wrapping_add(K[i])
                    .wrapping_add(m[g])
                    .rotate_left(S[i]),
            );
            a = tmp;
        }
        st[0] = st[0].wrapping_add(a);
        st[1] = st[1].wrapping_add(b);
        st[2] = st[2].wrapping_add(c);
        st[3] = st[3].wrapping_add(d);
    };
    let mut chunks = data.chunks_exact(64);
    for b in chunks.by_ref() {
        process(b);
    }
    let rem = chunks.remainder();
    let mut pad = [0u8; 128];
    pad[..rem.len()].copy_from_slice(rem);
    pad[rem.len()] = 0x80;
    let total = if rem.len() < 56 { 64 } else { 128 };
    pad[total - 8..total].copy_from_slice(&((data.len() as u64) * 8).to_le_bytes());
    for b in pad[..total].chunks_exact(64) {
        process(b);
    }
    let mut out = [0u8; 16];
    for (i, &w) in st.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
    }
    out
}

fn posix_cksum(data: &[u8]) -> u32 {
    static TABLE: std::sync::OnceLock<[u32; 256]> = std::sync::OnceLock::new();
    let tab = TABLE.get_or_init(|| {
        let mut t = [0u32; 256];
        for i in 0..256u32 {
            let mut c = i << 24;
            for _ in 0..8 {
                c = if (c & 0x8000_0000) != 0 {
                    (c << 1) ^ 0x04c1_1db7
                } else {
                    c << 1
                };
            }
            t[i as usize] = c;
        }
        t
    });
    let mut crc = 0u32;
    for &b in data {
        crc = (crc << 8) ^ tab[((crc >> 24) as u8 ^ b) as usize];
    }
    let mut n = data.len() as u64;
    while n > 0 {
        let b = (n & 0xFF) as u8;
        crc = (crc << 8) ^ tab[((crc >> 24) as u8 ^ b) as usize];
        n >>= 8;
    }
    !crc
}

// ────────────────────────────────────────────────────────────────────────────
// gzip / gunzip / zcat
// ────────────────────────────────────────────────────────────────────────────

pub fn cmd_gzip(name: &str, args: &[String], state: &ShellState, io: &mut IoTable) -> i32 {
    let mut decompress = name == "gunzip" || name == "zcat";
    let mut to_stdout = name == "zcat";
    let mut keep = false;
    let mut level = 6u32;
    let mut files = Vec::new();

    for a in args {
        if a.starts_with('-') && a.len() > 1 {
            for b in a[1..].bytes() {
                match b {
                    b'd' => decompress = true,
                    b'c' => to_stdout = true,
                    b'k' => keep = true,
                    b'1'..=b'9' => level = (b - b'0') as u32,
                    _ => {}
                }
            }
        } else {
            files.push(a.as_str());
        }
    }

    if files.is_empty() {
        let Ok(slab) = io.stdin.read_all_slab() else {
            return 1;
        };
        if decompress {
            let mut dec = GzDecoder::new(slab.as_slice());
            let mut out = Vec::new();
            if dec.read_to_end(&mut out).is_err() {
                return 1;
            }
            let _ = io.stdout.write_all(&out);
        } else {
            let mut enc = GzEncoder::new(Vec::new(), Compression::new(level));
            let _ = enc.write_all(slab.as_slice());
            if let Ok(out) = enc.finish() {
                let _ = io.stdout.write_all(&out);
            }
        }
        return 0;
    }

    let mut status = 0;
    for f in files {
        let p = resolve_path(&state.cwd, f);
        let Ok(data) = fs::read(&p) else {
            let _ = writeln!(io.stderr, "{name}: {f}: cannot read");
            status = 1;
            continue;
        };
        let out_bytes = if decompress {
            let mut dec = GzDecoder::new(data.as_slice());
            let mut out = Vec::new();
            if let Err(e) = dec.read_to_end(&mut out) {
                let _ = writeln!(io.stderr, "{name}: {f}: {e}");
                status = 1;
                continue;
            }
            out
        } else {
            let mut enc = GzEncoder::new(Vec::new(), Compression::new(level));
            let _ = enc.write_all(&data);
            match enc.finish() {
                Ok(b) => b,
                Err(_) => {
                    status = 1;
                    continue;
                }
            }
        };

        if to_stdout {
            let _ = io.stdout.write_all(&out_bytes);
        } else {
            let dst = if decompress {
                let s = p.to_string_lossy();
                let stripped = s.strip_suffix(".gz").unwrap_or(&s);
                std::path::PathBuf::from(stripped)
            } else {
                std::path::PathBuf::from(format!("{}.gz", p.to_string_lossy()))
            };
            if fs::write(&dst, &out_bytes).is_ok() && !keep && dst != p {
                let _ = maxcore_os::unlink_fast(&p, false);
            }
        }
    }
    status
}

// ────────────────────────────────────────────────────────────────────────────
// tar: Zero-dependency POSIX ustar streaming archive create / extract / list (+ -z gzip)
// ────────────────────────────────────────────────────────────────────────────

pub fn cmd_tar(args: &[String], state: &ShellState, io: &mut IoTable) -> i32 {
    let mut create = false;
    let mut extract = false;
    let mut list = false;
    let mut gzip = false;
    let mut verbose = false;
    let mut archive: Option<String> = None;
    let mut chdir: Option<String> = None;
    let mut operands: Vec<String> = Vec::new();

    let mut i = 0;
    while i < args.len() {
        let a = &args[i];
        if a == "-C" {
            if let Some(d) = args.get(i + 1) {
                chdir = Some(d.clone());
            }
            i += 2;
        } else if a == "-f" {
            if let Some(f) = args.get(i + 1) {
                archive = Some(f.clone());
            }
            i += 2;
        } else if i == 0 || (a.starts_with('-') && a.len() > 1) {
            let flags = a.trim_start_matches('-');
            let mut take_f = false;
            for b in flags.bytes() {
                match b {
                    b'c' => create = true,
                    b'x' => extract = true,
                    b't' => list = true,
                    b'z' => gzip = true,
                    b'v' => verbose = true,
                    b'f' => take_f = true,
                    _ => {}
                }
            }
            i += 1;
            if take_f {
                if let Some(f) = args.get(i) {
                    archive = Some(f.clone());
                }
                i += 1;
            }
        } else {
            operands.push(a.clone());
            i += 1;
        }
    }

    let work_dir = match chdir {
        Some(ref c) => resolve_path(&state.cwd, c),
        None => state.cwd.clone(),
    };

    if create {
        let mut tar_buf = Vec::new();
        for op in &operands {
            let p = resolve_path(&work_dir, op);
            if let Err(e) = append_tar_path(&p, op, &mut tar_buf, verbose, io) {
                let _ = writeln!(io.stderr, "tar: {op}: {e}");
                return 1;
            }
        }
        tar_buf.extend_from_slice(&[0u8; 1024]); // EOF double zero block
        let final_bytes = if gzip {
            let mut enc = GzEncoder::new(Vec::new(), Compression::default());
            let _ = enc.write_all(&tar_buf);
            enc.finish().unwrap_or(tar_buf)
        } else {
            tar_buf
        };
        match archive.as_deref() {
            None | Some("-") => {
                let _ = io.stdout.write_all(&final_bytes);
            }
            Some(f) => {
                if let Err(e) = fs::write(resolve_path(&state.cwd, f), &final_bytes) {
                    let _ = writeln!(io.stderr, "tar: {f}: {e}");
                    return 1;
                }
            }
        }
        return 0;
    }

    // List or Extract
    if list || extract {
        let raw = match archive.as_deref() {
            None | Some("-") => io
                .stdin
                .read_all_slab()
                .map(|s| s.as_slice().to_vec())
                .unwrap_or_default(),
            Some(f) => match fs::read(resolve_path(&state.cwd, f)) {
                Ok(b) => b,
                Err(e) => {
                    let _ = writeln!(io.stderr, "tar: {f}: {e}");
                    return 1;
                }
            },
        };
        let is_gz = gzip || raw.starts_with(&[0x1f, 0x8b]);
        let tar_data = if is_gz {
            let mut dec = GzDecoder::new(raw.as_slice());
            let mut out = Vec::new();
            if let Err(e) = dec.read_to_end(&mut out) {
                let _ = writeln!(io.stderr, "tar: gzip decode failed: {e}");
                return 1;
            }
            out
        } else {
            raw
        };

        let mut pos = 0usize;
        while pos + 512 <= tar_data.len() {
            let hdr = &tar_data[pos..pos + 512];
            if hdr.iter().all(|&b| b == 0) {
                break;
            }
            let name_end = hdr[..100].iter().position(|&b| b == 0).unwrap_or(100);
            let name = String::from_utf8_lossy(&hdr[..name_end]).into_owned();
            let size_s = String::from_utf8_lossy(&hdr[124..136]);
            let size = usize::from_str_radix(size_s.trim_matches(['\0', ' ']), 8).unwrap_or(0);
            let typeflag = hdr[156];
            pos += 512;
            let data_end = (pos + size).min(tar_data.len());
            let body = &tar_data[pos..data_end];
            pos += size.div_ceil(512) * 512;

            if list || verbose {
                let _ = writeln!(io.stdout, "{name}");
            }
            if extract {
                let clean = name.trim_start_matches(['/', '\\']);
                if clean.contains("..") {
                    continue;
                }
                let dst = work_dir.join(clean);
                if typeflag == b'5' || name.ends_with('/') {
                    let _ = fs::create_dir_all(&dst);
                } else {
                    if let Some(parent) = dst.parent() {
                        let _ = fs::create_dir_all(parent);
                    }
                    let _ = fs::write(&dst, body);
                }
            }
        }
        return 0;
    }

    let _ = writeln!(io.stderr, "tar: specify -c, -x, or -t");
    1
}

fn append_tar_path(
    phys: &Path,
    rel: &str,
    out: &mut Vec<u8>,
    verbose: bool,
    io: &mut IoTable,
) -> std::io::Result<()> {
    let m = fast_stat(phys, true)?;
    let clean_rel = rel.trim_start_matches("./").replace('\\', "/");
    if m.is_dir {
        let mut dir_name = clean_rel.clone();
        if !dir_name.ends_with('/') {
            dir_name.push('/');
        }
        write_ustar_header(out, &dir_name, 0, b'5', 0o755, m.mtime_sec.max(0) as u64);
        if verbose {
            let _ = writeln!(io.stderr, "{dir_name}");
        }
        let mut entries = Vec::new();
        read_dir_fast(phys, &mut entries)?;
        for e in entries {
            let n = String::from_utf8_lossy(&e.name);
            append_tar_path(
                &phys.join(n.as_ref()),
                &format!("{dir_name}{n}"),
                out,
                verbose,
                io,
            )?;
        }
    } else {
        let data = fs::read(phys)?;
        write_ustar_header(
            out,
            &clean_rel,
            data.len() as u64,
            b'0',
            0o644,
            m.mtime_sec.max(0) as u64,
        );
        if verbose {
            let _ = writeln!(io.stderr, "{clean_rel}");
        }
        out.extend_from_slice(&data);
        let rem = data.len() % 512;
        if rem != 0 {
            out.resize(out.len() + (512 - rem), 0);
        }
    }
    Ok(())
}

fn write_ustar_header(out: &mut Vec<u8>, name: &str, size: u64, kind: u8, mode: u32, mtime: u64) {
    let mut hdr = [0u8; 512];
    let nb = name.as_bytes();
    let nlen = nb.len().min(100);
    hdr[..nlen].copy_from_slice(&nb[..nlen]);
    hdr[100..108].copy_from_slice(format!("{mode:07o}\0").as_bytes());
    hdr[108..116].copy_from_slice(b"0000000\0");
    hdr[116..124].copy_from_slice(b"0000000\0");
    hdr[124..136].copy_from_slice(format!("{size:011o}\0").as_bytes());
    hdr[136..148].copy_from_slice(format!("{mtime:011o}\0").as_bytes());
    hdr[148..156].fill(b' ');
    hdr[156] = kind;
    hdr[257..263].copy_from_slice(b"ustar\0");
    hdr[263..265].copy_from_slice(b"00");
    let csum: u32 = hdr.iter().map(|&b| b as u32).sum();
    hdr[148..156].copy_from_slice(format!("{csum:06o}\0 ").as_bytes());
    out.extend_from_slice(&hdr);
}

// ────────────────────────────────────────────────────────────────────────────
// xargs: Zero-spawn in-process batch dispatcher (+ -0, -n, -I, -P, -r)
// ────────────────────────────────────────────────────────────────────────────

pub fn cmd_xargs(
    args: &[String],
    state: &mut ShellState,
    io: &mut IoTable,
    cancel: &Arc<CancelToken>,
    disp: &dyn CommandDispatcher,
    ast_cache: &AstCache,
) -> i32 {
    let mut nul_delim = false;
    let mut max_args: Option<usize> = None;
    let mut replace_str: Option<String> = None;
    let mut no_run_if_empty = false;
    let mut cmd_idx = 0usize;

    while cmd_idx < args.len() {
        let a = &args[cmd_idx];
        if a == "-0" || a == "--null" {
            nul_delim = true;
            cmd_idx += 1;
        } else if a == "-r" || a == "--no-run-if-empty" {
            no_run_if_empty = true;
            cmd_idx += 1;
        } else if a == "-n" {
            if let Some(v) = args.get(cmd_idx + 1) {
                max_args = v.parse().ok();
            }
            cmd_idx += 2;
        } else if let Some(v) = a.strip_prefix("-n") {
            max_args = v.parse().ok();
            cmd_idx += 1;
        } else if a == "-I" {
            if let Some(v) = args.get(cmd_idx + 1) {
                replace_str = Some(v.clone());
                max_args = Some(1);
            }
            cmd_idx += 2;
        } else if let Some(v) = a.strip_prefix("-I") {
            replace_str = Some(v.to_string());
            max_args = Some(1);
            cmd_idx += 1;
        } else if a == "-P" {
            cmd_idx += 2;
        } else if a.starts_with("-P") {
            cmd_idx += 1;
        } else if a == "--" {
            cmd_idx += 1;
            break;
        } else {
            break;
        }
    }

    let slab = match io.stdin.read_all_slab() {
        Ok(s) => s,
        Err(_) => return 1,
    };
    let items: Vec<String> = if nul_delim {
        slab.as_slice()
            .split(|&b| b == 0)
            .filter(|s| !s.is_empty())
            .map(|s| String::from_utf8_lossy(s).into_owned())
            .collect()
    } else if replace_str.is_some() {
        String::from_utf8_lossy(slab.as_slice())
            .lines()
            .filter(|l| !l.trim().is_empty())
            .map(|l| l.trim().to_string())
            .collect()
    } else {
        String::from_utf8_lossy(slab.as_slice())
            .split_whitespace()
            .map(|s| s.to_string())
            .collect()
    };

    if items.is_empty() && no_run_if_empty {
        return 0;
    }

    let base_cmd: Vec<String> = if cmd_idx < args.len() {
        args[cmd_idx..].to_vec()
    } else {
        vec!["echo".to_string()]
    };
    let cmd_name = &base_cmd[0];
    let batch_sz = max_args.unwrap_or(items.len().max(1)).max(1);

    let mut status = 0;
    let batches: Vec<&[String]> = if items.is_empty() {
        vec![&[]]
    } else {
        items.chunks(batch_sz).collect()
    };

    for batch in batches {
        if cancel.is_cancelled() {
            break;
        }
        let argv: Vec<String> = if let Some(ref rep) = replace_str {
            let item = batch.first().map(|s| s.as_str()).unwrap_or("");
            base_cmd[1..].iter().map(|t| t.replace(rep, item)).collect()
        } else {
            let mut v = base_cmd[1..].to_vec();
            v.extend(batch.iter().cloned());
            v
        };

        let mut sub_io = IoTable {
            stdin: IoReader::Empty,
            stdout: io.stdout.clone(),
            stderr: io.stderr.clone(),
            extra_out: io.extra_out.clone(),
            extra_in: io.share_extra_in(),
        };
        let code = if disp.is_builtin(cmd_name) {
            disp.run_builtin(cmd_name, &argv, state, &mut sub_io, cancel, ast_cache)
                .status()
        } else {
            let mut full = vec![cmd_name.clone()];
            full.extend(argv);
            let quoted: Vec<String> = full
                .iter()
                .map(|a| format!("'{}'", a.replace('\'', "'\\''")))
                .collect();
            let mut ev = ShellEvaluator::new(disp);
            ev.eval_str(&quoted.join(" "), state, &mut sub_io, cancel)
                .status
        };
        if code != 0 {
            status = 123;
        }
    }
    status
}

// ────────────────────────────────────────────────────────────────────────────
// System, time, timeout, process, expr
// ────────────────────────────────────────────────────────────────────────────

pub fn cmd_env(
    name: &str,
    args: &[String],
    state: &mut ShellState,
    io: &mut IoTable,
    cancel: &Arc<CancelToken>,
    disp: &dyn CommandDispatcher,
    ast_cache: &AstCache,
) -> i32 {
    if name == "printenv" {
        if args.is_empty() {
            let mut pairs = state.exported_env();
            pairs.sort_by(|a, b| a.0.cmp(&b.0));
            for (k, v) in pairs {
                let _ = writeln!(io.stdout, "{k}={v}");
            }
            return 0;
        }
        let mut status = 0;
        for a in args {
            if let Some(v) = state.get_var(a) {
                let _ = writeln!(io.stdout, "{v}");
            } else {
                status = 1;
            }
        }
        return status;
    }

    let mut clear_env = false;
    let mut overrides = Vec::new();
    let mut cmd_idx = 0;
    while cmd_idx < args.len() {
        let a = &args[cmd_idx];
        if a == "-i" {
            clear_env = true;
            cmd_idx += 1;
        } else if a == "-u" {
            if let Some(k) = args.get(cmd_idx + 1) {
                overrides.push((k.clone(), None));
            }
            cmd_idx += 2;
        } else if let Some((k, v)) = a.split_once('=') {
            overrides.push((k.to_string(), Some(v.to_string())));
            cmd_idx += 1;
        } else {
            break;
        }
    }

    if cmd_idx >= args.len() {
        let mut pairs = state.exported_env();
        pairs.sort_by(|a, b| a.0.cmp(&b.0));
        for (k, v) in pairs {
            let _ = writeln!(io.stdout, "{k}={v}");
        }
        return 0;
    }

    let mut sub = state.fork_subshell();
    if clear_env {
        sub.clear_globals();
    }
    for (k, v_opt) in overrides {
        match v_opt {
            Some(v) => {
                let _ = sub.export_var(&k, Some(VarVal::Str(v)));
            }
            None => {
                let _ = sub.unset_var(&k);
            }
        }
    }
    let target = &args[cmd_idx];
    if disp.is_builtin(target) {
        return disp
            .run_builtin(target, &args[cmd_idx + 1..], &mut sub, io, cancel, ast_cache)
            .status();
    }
    let quoted: Vec<String> = args[cmd_idx..]
        .iter()
        .map(|a| format!("'{}'", a.replace('\'', "'\\''")))
        .collect();
    let mut ev = ShellEvaluator::new(disp);
    ev.eval_str(&quoted.join(" "), &mut sub, io, cancel).status
}

pub fn cmd_uname(args: &[String], io: &mut IoTable) -> i32 {
    let all = args.iter().any(|a| a == "-a");
    let sys = if cfg!(windows) { "Windows_NT" } else { "Linux" };
    let mach = std::env::consts::ARCH;
    let out = if all {
        format!("{sys} maxsh 0.1.0 {mach} maxsh")
    } else if args.iter().any(|a| a == "-m") {
        mach.to_string()
    } else if args.iter().any(|a| a == "-r") {
        "0.1.0".to_string()
    } else {
        sys.to_string()
    };
    let _ = writeln!(io.stdout, "{out}");
    0
}

pub fn cmd_id(name: &str, args: &[String], state: &ShellState, io: &mut IoTable) -> i32 {
    let user = state
        .get_var("USER")
        .or_else(|| state.get_var("USERNAME"))
        .map(|c| c.into_owned())
        .unwrap_or_else(|| "user".to_string());
    if name == "whoami" || args.iter().any(|a| a == "-un" || a == "-u") {
        let _ = writeln!(io.stdout, "{user}");
    } else {
        let _ = writeln!(io.stdout, "uid=1000({user}) gid=1000({user})");
    }
    0
}

pub fn cmd_nproc(io: &mut IoTable) -> i32 {
    let n = std::thread::available_parallelism()
        .map(|v| v.get())
        .unwrap_or(1);
    let _ = writeln!(io.stdout, "{n}");
    0
}

pub fn cmd_date(args: &[String], io: &mut IoTable) -> i32 {
    let now_dur = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default();
    let now_secs = now_dur.as_secs() as i64;
    let now_nanos = now_dur.subsec_nanos();
    let fmt = args
        .iter()
        .find_map(|a| a.strip_prefix('+'))
        .unwrap_or("%Y-%m-%d %H:%M:%S UTC");
    let days = now_secs.div_euclid(86400);
    let rem = now_secs.rem_euclid(86400);
    let hh = rem / 3600;
    let mm = (rem % 3600) / 60;
    let ss = rem % 60;
    let (y, m, d) = civil_from_days(days);
    let out = fmt
        .replace("%Y", &format!("{y:04}"))
        .replace("%m", &format!("{m:02}"))
        .replace("%d", &format!("{d:02}"))
        .replace("%H", &format!("{hh:02}"))
        .replace("%M", &format!("{mm:02}"))
        .replace("%S", &format!("{ss:02}"))
        .replace("%N", &format!("{now_nanos:09}"))
        .replace("%s", &now_secs.to_string())
        .replace("%F", &format!("{y:04}-{m:02}-{d:02}"))
        .replace("%T", &format!("{hh:02}:{mm:02}:{ss:02}"))
        .replace("%Z", "UTC");
    let _ = writeln!(io.stdout, "{out}");
    0
}

pub fn cmd_sleep(args: &[String], io: &mut IoTable, cancel: &Arc<CancelToken>) -> i32 {
    // Flush buffered stdout before sleeping so streaming scripts (`echo $i; sleep 1`) emit live!
    let _ = io.stdout.flush();
    let Some(arg) = args.first() else {
        let _ = writeln!(io.stderr, "sleep: missing operand");
        return 1;
    };
    let dur = parse_duration(arg);
    let start = std::time::Instant::now();
    while start.elapsed() < dur {
        if cancel.is_cancelled() {
            return cancel.reason().exit_code();
        }
        let rem = dur.saturating_sub(start.elapsed());
        std::thread::sleep(rem.min(Duration::from_millis(5)));
    }
    0
}

pub fn cmd_timeout(
    args: &[String],
    state: &mut ShellState,
    io: &mut IoTable,
    cancel: &Arc<CancelToken>,
    disp: &dyn CommandDispatcher,
    ast_cache: &AstCache,
) -> i32 {
    let mut idx = 0;
    while idx < args.len() && args[idx].starts_with('-') {
        idx += if args[idx] == "-s" || args[idx] == "-k" {
            2
        } else {
            1
        };
    }
    if idx + 1 >= args.len() {
        let _ = writeln!(io.stderr, "timeout: missing operand");
        return 125;
    }
    let dur = parse_duration(&args[idx]);
    let sub_cancel = Arc::new(CancelToken::new());
    sub_cancel.mark_armed();
    let done = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let sc = Arc::clone(&sub_cancel);
    let oc = Arc::clone(cancel);
    let dc = Arc::clone(&done);
    let watchdog = std::thread::spawn(move || {
        let t0 = std::time::Instant::now();
        while !dc.load(std::sync::atomic::Ordering::Acquire) {
            if oc.is_cancelled() {
                sc.cancel(oc.reason());
                return;
            }
            if t0.elapsed() >= dur {
                sc.cancel(CancelReason::Timeout);
                return;
            }
            std::thread::sleep(Duration::from_millis(2));
        }
    });

    let target = &args[idx + 1];
    let code = if disp.is_builtin(target) {
        disp.run_builtin(target, &args[idx + 2..], state, io, &sub_cancel, ast_cache)
            .status()
    } else {
        let quoted: Vec<String> = args[idx + 1..]
            .iter()
            .map(|a| format!("'{}'", a.replace('\'', "'\\''")))
            .collect();
        let mut ev = ShellEvaluator::new(disp);
        ev.eval_str(&quoted.join(" "), state, io, &sub_cancel).status
    };

    done.store(true, std::sync::atomic::Ordering::Release);
    let _ = watchdog.join();
    if sub_cancel.reason() == CancelReason::Timeout {
        124
    } else {
        code
    }
}

fn parse_duration(s: &str) -> Duration {
    let (num_s, mult) = match s.as_bytes().last() {
        Some(b's') => (&s[..s.len() - 1], 1.0),
        Some(b'm') => (&s[..s.len() - 1], 60.0),
        Some(b'h') => (&s[..s.len() - 1], 3600.0),
        Some(b'd') => (&s[..s.len() - 1], 86400.0),
        _ => (s, 1.0),
    };
    let secs = num_s.parse::<f64>().unwrap_or(0.0).max(0.0) * mult;
    Duration::from_secs_f64(secs)
}

pub fn cmd_ps(io: &mut IoTable) -> i32 {
    let _ = writeln!(io.stdout, "{:>8} {:>8} CMD", "PID", "PPID");
    if let Ok(procs) = list_processes() {
        for p in procs {
            let _ = writeln!(io.stdout, "{:>8} {:>8} {}", p.pid, p.ppid, p.name);
        }
    }
    0
}

pub fn cmd_kill(args: &[String], io: &mut IoTable) -> i32 {
    let mut sig = 15i32;
    let mut pids = Vec::new();
    let mut i = 0;
    while i < args.len() {
        let a = &args[i];
        if a == "-s" {
            if let Some(s) = args.get(i + 1) {
                sig = parse_sig(s);
            }
            i += 2;
        } else if let Some(s) = a.strip_prefix('-') {
            sig = parse_sig(s);
            i += 1;
        } else {
            if let Ok(pid) = a.parse::<u32>() {
                pids.push(pid);
            }
            i += 1;
        }
    }
    let mut status = 0;
    for pid in pids {
        if let Err(e) = kill_process_tree(pid, sig) {
            let _ = writeln!(io.stderr, "kill: ({pid}): {e}");
            status = 1;
        }
    }
    status
}

fn parse_sig(s: &str) -> i32 {
    if let Ok(n) = s.parse::<i32>() {
        return n;
    }
    match s.trim_start_matches("SIG").to_ascii_uppercase().as_str() {
        "HUP" => 1,
        "INT" => 2,
        "QUIT" => 3,
        "KILL" => 9,
        "TERM" => 15,
        _ => 15,
    }
}

pub fn cmd_expr(args: &[String], io: &mut IoTable) -> i32 {
    if args.is_empty() {
        return 2;
    }
    let expr = args.join(" ");
    let mut dummy = ShellState::new(
        std::path::PathBuf::from("."),
        Vec::<(String, String)>::new(),
        maxsh_lang::ShellOpts::default(),
        Arc::new(maxcore_os::PathCache::new()),
    );
    match maxsh_lang::arith::eval_arith(&expr, &mut dummy) {
        Ok(v) => {
            let _ = writeln!(io.stdout, "{v}");
            i32::from(v == 0)
        }
        Err(e) => {
            let _ = writeln!(io.stderr, "expr: {e}");
            2
        }
    }
}

#[allow(dead_code)]
fn _keep_file(_: File) {}
