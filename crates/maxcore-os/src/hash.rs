//! Zero-dependency `wyhash` (v4 final) for ultra-fast 64-bit hashing of scripts,
//! environment snapshots, diff lines, and cache keys.

#[inline(always)]
fn wymul(a: u64, b: u64) -> (u64, u64) {
    let r = (a as u128) * (b as u128);
    (r as u64, (r >> 64) as u64)
}

#[inline(always)]
fn wymix(a: u64, b: u64) -> u64 {
    let (lo, hi) = wymul(a, b);
    lo ^ hi
}

#[inline(always)]
fn wyr8(p: &[u8]) -> u64 {
    u64::from_le_bytes(p[..8].try_into().unwrap())
}

#[inline(always)]
fn wyr4(p: &[u8]) -> u64 {
    u32::from_le_bytes(p[..4].try_into().unwrap()) as u64
}

#[inline(always)]
fn wyr3(p: &[u8], k: usize) -> u64 {
    ((p[0] as u64) << 16) | ((p[k >> 1] as u64) << 8) | (p[k - 1] as u64)
}

const S0: u64 = 0xa076_1d64_78bd_642f;
const S1: u64 = 0xe703_7ed1_a0b4_28db;
const S2: u64 = 0x8ebc_6af0_9c88_c6e3;
const S3: u64 = 0x5899_65cc_7537_4cc3;

/// Compute 64-bit `wyhash` of `data` with `seed`.
#[inline]
pub fn wyhash(data: &[u8], mut seed: u64) -> u64 {
    seed ^= wymix(seed ^ S0, S1);
    let len = data.len();
    let (a, b) = if len <= 16 {
        if len >= 4 {
            (
                (wyr4(data) << 32) | wyr4(&data[(len >> 3) << 2..]),
                (wyr4(&data[len - 4..]) << 32) | wyr4(&data[len - 4 - ((len >> 3) << 2)..]),
            )
        } else if len > 0 {
            (wyr3(data, len), 0)
        } else {
            (0, 0)
        }
    } else {
        let mut i = len;
        let mut p = data;
        if i > 48 {
            let mut see1 = seed;
            let mut see2 = seed;
            while i > 48 {
                seed = wymix(wyr8(p) ^ S1, wyr8(&p[8..]) ^ seed);
                see1 = wymix(wyr8(&p[16..]) ^ S2, wyr8(&p[24..]) ^ see1);
                see2 = wymix(wyr8(&p[32..]) ^ S3, wyr8(&p[40..]) ^ see2);
                p = &p[48..];
                i -= 48;
            }
            seed ^= see1 ^ see2;
        }
        while i > 16 {
            seed = wymix(wyr8(p) ^ S1, wyr8(&p[8..]) ^ seed);
            p = &p[16..];
            i -= 16;
        }
        (wyr8(&data[len - 16..]), wyr8(&data[len - 8..]))
    };
    let a = a ^ S1;
    let b = b ^ seed;
    let (lo, hi) = wymul(a, b);
    wymix(lo ^ S0 ^ (len as u64), hi ^ S1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wyhash_deterministic_and_distinct() {
        let h0 = wyhash(b"", 0);
        let h1 = wyhash(b"hello", 0);
        let h2 = wyhash(b"hello!", 0);
        let h3 = wyhash(&[b'x'; 257], 42);
        let h4 = wyhash(&[b'x'; 257], 42);
        assert_ne!(h0, h1);
        assert_ne!(h1, h2);
        assert_eq!(h3, h4);
    }
}
