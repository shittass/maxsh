//! SIMD byte-set, byte-count, case-insensitive, and nibble-LUT scanners.
//!
//! Two length regimes govern every scanner here:
//!
//! * **Short runs** (a few bytes to a few dozen bytes): an inlined SSE2 loop
//!   keeps constants in XMM registers with zero function-call or runtime
//!   dispatch overhead. Unsigned byte range checks `lo <= b <= hi` use the
//!   2-instruction biased signed compare (`psubb` + `pcmpgtb`), cutting work
//!   by 3x over saturating subtraction.
//! * **Long runs** (64+ bytes): a runtime-cached AVX2 (`AtomicU8`, one relaxed
//!   load) path scans 32 or 64 bytes per iteration using 256-bit vectors,
//!   `vptest` zero checks, and `vpshufb` nibble-LUT classifiers that test
//!   arbitrary multi-range classes (`\w`, hex, `\s`, up to 8 distinct
//!   high-nibble row patterns) in 5 vector instructions per 32 bytes.

#[cfg(target_arch = "x86_64")]
use std::sync::atomic::{AtomicU8, Ordering};

/// Ranges one `Skip::Ranges` may hold. Five covers `\w` with the separator.
pub const MAX_RANGES: usize = 8;

/// Haystack length up to which a single/double/triple-byte scan stays inlined.
const SHORT_RUN: usize = 32;

/// Haystack length above which range/nibble scans dispatch to AVX2 (32/64B).
#[cfg(target_arch = "x86_64")]
const AVX2_MIN: usize = 64;

// ────────────────────────────────────────────────────────────────────────────
// Runtime x86_64 feature cache (1 relaxed load per hot check)
// ────────────────────────────────────────────────────────────────────────────

#[cfg(target_arch = "x86_64")]
static CPU_CAPS: AtomicU8 = AtomicU8::new(0);

#[cfg(target_arch = "x86_64")]
#[cold]
fn init_cpu_caps() -> u8 {
    let mut v = 1u8;
    if std::is_x86_feature_detected!("ssse3") {
        v |= 2;
    }
    if std::is_x86_feature_detected!("avx2") {
        v |= 4 | 2;
        if std::is_x86_feature_detected!("bmi1") && std::is_x86_feature_detected!("popcnt") {
            v |= 8;
        }
    }
    CPU_CAPS.store(v, Ordering::Relaxed);
    v
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
pub fn has_avx2() -> bool {
    let v = CPU_CAPS.load(Ordering::Relaxed);
    if v != 0 {
        return (v & 4) != 0;
    }
    (init_cpu_caps() & 4) != 0
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
pub fn has_avx2_bmi1() -> bool {
    let v = CPU_CAPS.load(Ordering::Relaxed);
    if v != 0 {
        return (v & 8) != 0;
    }
    (init_cpu_caps() & 8) != 0
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
pub fn has_ssse3() -> bool {
    let v = CPU_CAPS.load(Ordering::Relaxed);
    if v != 0 {
        return (v & 2) != 0;
    }
    (init_cpu_caps() & 2) != 0
}

// ────────────────────────────────────────────────────────────────────────────
// Biased signed range helper
// ────────────────────────────────────────────────────────────────────────────

/// Convert an unsigned range `lo..=hi` (with `hi - lo < 255`) into `(bias, limit)`
/// such that `((b.wrapping_sub(bias)) as i8) < limit` iff `lo <= b <= hi`.
#[inline(always)]
const fn range_bias_limit(lo: u8, hi: u8) -> (i8, i8) {
    let w = hi - lo;
    (lo.wrapping_add(128) as i8, w.wrapping_sub(127) as i8)
}

/// Bitmask doubling: bit `i` of the returned `u64` is 1 iff bits `i..i+k` of
/// `x` are all 1 (`1 <= k <= 64`). Runs in `ceil(log2(k))` shift-ANDs.
#[inline(always)]
pub(crate) fn run_mask_u64(mut x: u64, k: usize) -> u64 {
    debug_assert!((1..=64).contains(&k));
    let mut rem = k - 1;
    let mut shift = 1usize;
    while rem > 0 {
        let take = shift.min(rem);
        x &= x >> take;
        rem -= take;
        shift <<= 1;
    }
    x
}

/// Precompute the 5-step shift schedule for `1 <= k <= 32` so hot SIMD loops
/// execute branchless `apply_run_shifts` with zero loop control overhead.
#[inline(always)]
fn run_shifts(k: usize) -> [u32; 5] {
    debug_assert!((1..=32).contains(&k));
    let mut shifts = [0u32; 5];
    let mut rem = k - 1;
    let mut step = 1usize;
    let mut idx = 0usize;
    while rem > 0 {
        let take = step.min(rem);
        shifts[idx] = take as u32;
        rem -= take;
        step <<= 1;
        idx += 1;
    }
    shifts
}

#[inline(always)]
fn apply_run_shifts(mut w: u64, s: [u32; 5]) -> u64 {
    w &= w >> s[0];
    w &= w >> s[1];
    w &= w >> s[2];
    w &= w >> s[3];
    w &= w >> s[4];
    w
}

// ────────────────────────────────────────────────────────────────────────────
// Exact 2-`pshufb` / 2-`vpshufb` nibble lookup table for arbitrary byte sets
// ────────────────────────────────────────────────────────────────────────────

/// Exact vectorized byte-set classifier via low/high nibble shuffle masks.
///
/// A byte `b` belongs to the set iff `(lo[b & 0x0f] & hi[b >> 4]) != 0`.
/// Any byte set whose 16 high-nibble rows (or 16 low-nibble columns) contain
/// at most 8 distinct non-zero 16-bit patterns is represented with zero false
/// positives and zero false negatives — covering `\w`, `[0-9a-fA-F]`,
/// `[A-Z0-9_]`, `\s`, and most multi-range character classes in 5 vector
/// instructions per 32 bytes.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct NibbleLut {
    pub lo: [u8; 16],
    pub hi: [u8; 16],
}

impl NibbleLut {
    /// Build an exact `NibbleLut` for the 256-entry membership bitmap `bits`,
    /// or `None` if neither rows nor columns fit in 8 bit planes.
    pub fn try_from_bitset(bits: &[bool; 256]) -> Option<NibbleLut> {
        if let Some(lut) = Self::build_by_rows(bits) {
            return Some(lut);
        }
        Self::build_by_cols(bits)
    }

    /// Build an exact `NibbleLut` from a slice of inclusive byte ranges.
    pub fn try_from_ranges(ranges: &[(u8, u8)]) -> Option<NibbleLut> {
        let mut bits = [false; 256];
        for &(lo, hi) in ranges {
            for b in lo..=hi {
                bits[b as usize] = true;
            }
        }
        Self::try_from_bitset(&bits)
    }

    fn build_by_rows(bits: &[bool; 256]) -> Option<NibbleLut> {
        let mut lo = [0u8; 16];
        let mut hi = [0u8; 16];
        let mut unique = [0u16; 8];
        let mut n = 0usize;
        for h in 0..16usize {
            let mut row = 0u16;
            for l in 0..16usize {
                if bits[(h << 4) | l] {
                    row |= 1u16 << l;
                }
            }
            if row == 0 {
                continue;
            }
            let slot = match unique[..n].iter().position(|&r| r == row) {
                Some(k) => k,
                None => {
                    if n == 8 {
                        return None;
                    }
                    unique[n] = row;
                    let k = n;
                    n += 1;
                    for (l, lo_entry) in lo.iter_mut().enumerate() {
                        if (row >> l) & 1 != 0 {
                            *lo_entry |= 1u8 << k;
                        }
                    }
                    k
                }
            };
            hi[h] = 1u8 << slot;
        }
        Some(NibbleLut { lo, hi })
    }

    fn build_by_cols(bits: &[bool; 256]) -> Option<NibbleLut> {
        let mut lo = [0u8; 16];
        let mut hi = [0u8; 16];
        let mut unique = [0u16; 8];
        let mut n = 0usize;
        for l in 0..16usize {
            let mut col = 0u16;
            for h in 0..16usize {
                if bits[(h << 4) | l] {
                    col |= 1u16 << h;
                }
            }
            if col == 0 {
                continue;
            }
            let slot = match unique[..n].iter().position(|&c| c == col) {
                Some(k) => k,
                None => {
                    if n == 8 {
                        return None;
                    }
                    unique[n] = col;
                    let k = n;
                    n += 1;
                    for (h, hi_entry) in hi.iter_mut().enumerate() {
                        if (col >> h) & 1 != 0 {
                            *hi_entry |= 1u8 << k;
                        }
                    }
                    k
                }
            };
            lo[l] = 1u8 << slot;
        }
        Some(NibbleLut { lo, hi })
    }

    /// Exact O(1) scalar membership test (two L1 loads + AND, branchless).
    #[inline(always)]
    pub fn contains_byte(&self, b: u8) -> bool {
        (self.lo[(b & 0x0f) as usize] & self.hi[(b >> 4) as usize]) != 0
    }
}

/// First offset in `hay` whose byte is accepted by `lut`.
#[inline]
pub fn first_in_nibble_lut(hay: &[u8], lut: &NibbleLut) -> Option<usize> {
    #[cfg(target_arch = "x86_64")]
    {
        if hay.len() >= 32 && has_avx2_bmi1() {
            // SAFETY: `has_avx2_bmi1()` verified AVX2 + BMI1 + POPCNT support.
            return unsafe { first_in_nibble_lut_avx2(hay, lut) };
        }
        if hay.len() >= 16 && has_ssse3() {
            // SAFETY: `has_ssse3()` verified SSSE3 support.
            return unsafe { first_in_nibble_lut_ssse3(hay, lut) };
        }
    }
    hay.iter().position(|&b| lut.contains_byte(b))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,bmi1,popcnt")]
unsafe fn first_in_nibble_lut_avx2(hay: &[u8], lut: &NibbleLut) -> Option<usize> {
    use std::arch::x86_64::*;
    let lo128 = _mm_loadu_si128(lut.lo.as_ptr().cast::<__m128i>());
    let hi128 = _mm_loadu_si128(lut.hi.as_ptr().cast::<__m128i>());
    let lo_v = _mm256_broadcastsi128_si256(lo128);
    let hi_v = _mm256_broadcastsi128_si256(hi128);
    let mask_0f = _mm256_set1_epi8(0x0f);
    let zero = _mm256_setzero_si256();
    let ptr = hay.as_ptr();
    let len = hay.len();
    let mut i = 0usize;

    while i + 64 <= len {
        let v0 = _mm256_loadu_si256(ptr.add(i).cast::<__m256i>());
        let v1 = _mm256_loadu_si256(ptr.add(i + 32).cast::<__m256i>());
        let m0 = _mm256_and_si256(
            _mm256_shuffle_epi8(lo_v, _mm256_and_si256(v0, mask_0f)),
            _mm256_shuffle_epi8(hi_v, _mm256_and_si256(_mm256_srli_epi16(v0, 4), mask_0f)),
        );
        let m1 = _mm256_and_si256(
            _mm256_shuffle_epi8(lo_v, _mm256_and_si256(v1, mask_0f)),
            _mm256_shuffle_epi8(hi_v, _mm256_and_si256(_mm256_srli_epi16(v1, 4), mask_0f)),
        );
        let both = _mm256_or_si256(m0, m1);
        if _mm256_testz_si256(both, both) == 0 {
            let z0 = !(_mm256_movemask_epi8(_mm256_cmpeq_epi8(m0, zero)) as u32);
            if z0 != 0 {
                return Some(i + z0.trailing_zeros() as usize);
            }
            let z1 = !(_mm256_movemask_epi8(_mm256_cmpeq_epi8(m1, zero)) as u32);
            return Some(i + 32 + z1.trailing_zeros() as usize);
        }
        i += 64;
    }
    if i + 32 <= len {
        let v0 = _mm256_loadu_si256(ptr.add(i).cast::<__m256i>());
        let m0 = _mm256_and_si256(
            _mm256_shuffle_epi8(lo_v, _mm256_and_si256(v0, mask_0f)),
            _mm256_shuffle_epi8(hi_v, _mm256_and_si256(_mm256_srli_epi16(v0, 4), mask_0f)),
        );
        if _mm256_testz_si256(m0, m0) == 0 {
            let z0 = !(_mm256_movemask_epi8(_mm256_cmpeq_epi8(m0, zero)) as u32);
            return Some(i + z0.trailing_zeros() as usize);
        }
        i += 32;
    }
    if i + 16 <= len {
        let v0 = _mm_loadu_si128(ptr.add(i).cast::<__m128i>());
        let m0f = _mm_set1_epi8(0x0f);
        let m0 = _mm_and_si128(
            _mm_shuffle_epi8(lo128, _mm_and_si128(v0, m0f)),
            _mm_shuffle_epi8(hi128, _mm_and_si128(_mm_srli_epi16(v0, 4), m0f)),
        );
        let z0 = (!(_mm_movemask_epi8(_mm_cmpeq_epi8(m0, _mm_setzero_si128())) as u32)) & 0xffff;
        if z0 != 0 {
            return Some(i + z0.trailing_zeros() as usize);
        }
        i += 16;
    }
    hay[i..]
        .iter()
        .position(|&b| lut.contains_byte(b))
        .map(|j| i + j)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "ssse3")]
unsafe fn first_in_nibble_lut_ssse3(hay: &[u8], lut: &NibbleLut) -> Option<usize> {
    use std::arch::x86_64::*;
    let lo_v = _mm_loadu_si128(lut.lo.as_ptr().cast::<__m128i>());
    let hi_v = _mm_loadu_si128(lut.hi.as_ptr().cast::<__m128i>());
    let mask_0f = _mm_set1_epi8(0x0f);
    let zero = _mm_setzero_si128();
    let ptr = hay.as_ptr();
    let len = hay.len();
    let mut i = 0usize;
    while i + 16 <= len {
        let v = _mm_loadu_si128(ptr.add(i).cast::<__m128i>());
        let m = _mm_and_si128(
            _mm_shuffle_epi8(lo_v, _mm_and_si128(v, mask_0f)),
            _mm_shuffle_epi8(hi_v, _mm_and_si128(_mm_srli_epi16(v, 4), mask_0f)),
        );
        let z = (!(_mm_movemask_epi8(_mm_cmpeq_epi8(m, zero)) as u32)) & 0xffff;
        if z != 0 {
            return Some(i + z.trailing_zeros() as usize);
        }
        i += 16;
    }
    hay[i..]
        .iter()
        .position(|&b| lut.contains_byte(b))
        .map(|j| i + j)
}

// ────────────────────────────────────────────────────────────────────────────
// Vectorized byte counting (`count_byte`: AVX2 128B/iter + SSE2 64B/iter)
// ────────────────────────────────────────────────────────────────────────────

/// Count occurrences of `needle` in `hay` at memory bandwidth (branchless SIMD
/// `vpcmpeqb` + `vpsubb` + `vpsadbw`, zero per-hit loop iterations).
#[inline]
pub fn count_byte(needle: u8, hay: &[u8]) -> u64 {
    #[cfg(target_arch = "x86_64")]
    {
        if hay.len() >= 128 && has_avx2_bmi1() {
            // SAFETY: `has_avx2_bmi1()` verified AVX2 + BMI1 + POPCNT support.
            return unsafe { count_byte_avx2(needle, hay) };
        }
        if hay.len() >= 16 {
            // SAFETY: SSE2 is part of the x86_64 baseline.
            return unsafe { count_byte_sse2(needle, hay) };
        }
    }
    let mut n = 0u64;
    for &b in hay {
        n += u64::from(b == needle);
    }
    n
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,bmi1,popcnt")]
unsafe fn count_byte_avx2(needle: u8, hay: &[u8]) -> u64 {
    use std::arch::x86_64::*;
    let v_needle = _mm256_set1_epi8(needle as i8);
    let zero = _mm256_setzero_si256();
    let mut total_v = zero;
    let ptr = hay.as_ptr();
    let len = hay.len();
    let mut i = 0usize;

    // 4×32 = 128 bytes per inner iter; up to 255 inner iters = 32,640 bytes
    // before reducing u8 counters via `_mm256_sad_epu8` so lanes never wrap.
    while i + 128 <= len {
        let mut acc0 = zero;
        let mut acc1 = zero;
        let mut acc2 = zero;
        let mut acc3 = zero;
        let block_end = (i + 255 * 128).min(len - ((len - i) % 128));
        while i < block_end {
            let v0 = _mm256_loadu_si256(ptr.add(i).cast::<__m256i>());
            let v1 = _mm256_loadu_si256(ptr.add(i + 32).cast::<__m256i>());
            let v2 = _mm256_loadu_si256(ptr.add(i + 64).cast::<__m256i>());
            let v3 = _mm256_loadu_si256(ptr.add(i + 96).cast::<__m256i>());
            acc0 = _mm256_sub_epi8(acc0, _mm256_cmpeq_epi8(v0, v_needle));
            acc1 = _mm256_sub_epi8(acc1, _mm256_cmpeq_epi8(v1, v_needle));
            acc2 = _mm256_sub_epi8(acc2, _mm256_cmpeq_epi8(v2, v_needle));
            acc3 = _mm256_sub_epi8(acc3, _mm256_cmpeq_epi8(v3, v_needle));
            i += 128;
        }
        let s01 = _mm256_add_epi64(_mm256_sad_epu8(acc0, zero), _mm256_sad_epu8(acc1, zero));
        let s23 = _mm256_add_epi64(_mm256_sad_epu8(acc2, zero), _mm256_sad_epu8(acc3, zero));
        total_v = _mm256_add_epi64(total_v, _mm256_add_epi64(s01, s23));
    }

    let mut lanes = [0u64; 4];
    _mm256_storeu_si256(lanes.as_mut_ptr().cast::<__m256i>(), total_v);
    let mut count = lanes[0] + lanes[1] + lanes[2] + lanes[3];

    while i + 32 <= len {
        let v = _mm256_loadu_si256(ptr.add(i).cast::<__m256i>());
        let m = _mm256_movemask_epi8(_mm256_cmpeq_epi8(v, v_needle)) as u32;
        count += m.count_ones() as u64;
        i += 32;
    }
    if i + 16 <= len {
        let v = _mm_loadu_si128(ptr.add(i).cast::<__m128i>());
        let n128 = _mm_set1_epi8(needle as i8);
        let m = (_mm_movemask_epi8(_mm_cmpeq_epi8(v, n128)) as u32) & 0xffff;
        count += m.count_ones() as u64;
        i += 16;
    }
    for &b in &hay[i..] {
        count += u64::from(b == needle);
    }
    count
}

#[cfg(target_arch = "x86_64")]
#[inline]
unsafe fn count_byte_sse2(needle: u8, hay: &[u8]) -> u64 {
    use std::arch::x86_64::*;
    let v_needle = _mm_set1_epi8(needle as i8);
    let zero = _mm_setzero_si128();
    let mut total_v = zero;
    let ptr = hay.as_ptr();
    let len = hay.len();
    let mut i = 0usize;

    while i + 64 <= len {
        let mut acc0 = zero;
        let mut acc1 = zero;
        let mut acc2 = zero;
        let mut acc3 = zero;
        let block_end = (i + 255 * 64).min(len - ((len - i) % 64));
        while i < block_end {
            let v0 = _mm_loadu_si128(ptr.add(i).cast::<__m128i>());
            let v1 = _mm_loadu_si128(ptr.add(i + 16).cast::<__m128i>());
            let v2 = _mm_loadu_si128(ptr.add(i + 32).cast::<__m128i>());
            let v3 = _mm_loadu_si128(ptr.add(i + 48).cast::<__m128i>());
            acc0 = _mm_sub_epi8(acc0, _mm_cmpeq_epi8(v0, v_needle));
            acc1 = _mm_sub_epi8(acc1, _mm_cmpeq_epi8(v1, v_needle));
            acc2 = _mm_sub_epi8(acc2, _mm_cmpeq_epi8(v2, v_needle));
            acc3 = _mm_sub_epi8(acc3, _mm_cmpeq_epi8(v3, v_needle));
            i += 64;
        }
        let s01 = _mm_add_epi64(_mm_sad_epu8(acc0, zero), _mm_sad_epu8(acc1, zero));
        let s23 = _mm_add_epi64(_mm_sad_epu8(acc2, zero), _mm_sad_epu8(acc3, zero));
        total_v = _mm_add_epi64(total_v, _mm_add_epi64(s01, s23));
    }

    let mut lanes = [0u64; 2];
    _mm_storeu_si128(lanes.as_mut_ptr().cast::<__m128i>(), total_v);
    let mut count = lanes[0] + lanes[1];

    while i + 16 <= len {
        let v = _mm_loadu_si128(ptr.add(i).cast::<__m128i>());
        let m = (_mm_movemask_epi8(_mm_cmpeq_epi8(v, v_needle)) as u32) & 0xffff;
        count += m.count_ones() as u64;
        i += 16;
    }
    for &b in &hay[i..] {
        count += u64::from(b == needle);
    }
    count
}

// ────────────────────────────────────────────────────────────────────────────
// Single-byte and range scanners (inlined 2-insn SSE2 head + AVX2 tail)
// ────────────────────────────────────────────────────────────────────────────

/// First offset in `hay` whose byte lies in `lo..=hi`.
#[inline(always)]
pub fn first_in_range(hay: &[u8], lo: u8, hi: u8) -> Option<usize> {
    if lo == hi {
        return first_in_bytes(hay, 1, [lo, 0, 0]);
    }
    if lo == 0 && hi == 255 {
        return (!hay.is_empty()).then_some(0);
    }
    first_in_ranges(hay, &[(lo, hi)])
}

/// First offset in `hay` whose byte is one of the first `n` bytes of `b`.
#[inline(always)]
pub fn first_in_bytes(hay: &[u8], n: u8, b: [u8; 3]) -> Option<usize> {
    if hay.len() > SHORT_RUN {
        return match n {
            1 => memchr::memchr(b[0], hay),
            2 => memchr::memchr2(b[0], b[1], hay),
            _ => memchr::memchr3(b[0], b[1], b[2], hay),
        };
    }
    #[cfg(target_arch = "x86_64")]
    // SAFETY: SSE2 is part of the x86_64 baseline, so it is always there.
    unsafe {
        match n {
            1 => bytes_head::<1>(hay, b),
            2 => bytes_head::<2>(hay, b),
            _ => bytes_head::<3>(hay, b),
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    hay.iter().position(|&c| b[..n as usize].contains(&c))
}

/// First offset of one of `n` bytes within the first `head` bytes of `hay`.
#[inline(always)]
pub fn first_in_bytes_head(hay: &[u8], n: u8, b: [u8; 3], head: usize) -> Option<usize> {
    let window = &hay[..hay.len().min(head)];
    #[cfg(target_arch = "x86_64")]
    // SAFETY: SSE2 is part of the x86_64 baseline, so it is always there.
    unsafe {
        match n {
            1 => bytes_head::<1>(window, b),
            2 => bytes_head::<2>(window, b),
            _ => bytes_head::<3>(window, b),
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    window.iter().position(|&c| b[..n as usize].contains(&c))
}

/// First offset in `hay` whose byte lies in any of `ranges`, which must hold
/// between one and `MAX_RANGES` ranges.
///
/// Always checks the first 32 bytes with an inlined 2-instruction SSE2 scan
/// before calling into AVX2, so short skip jumps in `dense_scan` / `dense_count`
/// never pay a non-inlined call or `vzeroupper` transition.
#[inline(always)]
pub fn first_in_ranges(hay: &[u8], ranges: &[(u8, u8)]) -> Option<usize> {
    debug_assert!(!ranges.is_empty() && ranges.len() <= MAX_RANGES);
    if hay.is_empty() {
        return None;
    }
    for &(lo, hi) in ranges {
        if lo == 0 && hi == 255 {
            return Some(0);
        }
    }
    #[cfg(target_arch = "x86_64")]
    // SAFETY: SSE2 is baseline; AVX2 is checked via `has_avx2()`.
    unsafe {
        if hay.len() >= AVX2_MIN + 32 && has_avx2() {
            let head = &hay[..32];
            let found = match ranges.len() {
                1 => ranges_head::<1>(head, ranges),
                2 => ranges_head::<2>(head, ranges),
                3 => ranges_head::<3>(head, ranges),
                4 => ranges_head::<4>(head, ranges),
                _ => ranges_head_n(head, ranges),
            };
            if found.is_some() {
                return found;
            }
            let tail = &hay[32..];
            return match ranges.len() {
                1 => ranges_avx2::<1>(tail, ranges),
                2 => ranges_avx2::<2>(tail, ranges),
                3 => ranges_avx2::<3>(tail, ranges),
                4 => ranges_avx2::<4>(tail, ranges),
                _ => ranges_avx2_n(tail, ranges),
            }
            .map(|j| 32 + j);
        }
        match ranges.len() {
            1 => ranges_head::<1>(hay, ranges),
            2 => ranges_head::<2>(hay, ranges),
            3 => ranges_head::<3>(hay, ranges),
            4 => ranges_head::<4>(hay, ranges),
            _ => ranges_head_n(hay, ranges),
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    ranges_scalar(hay, ranges)
}

/// First offset in `hay` where `k` consecutive bytes lie in `ranges` (`1 <= k <= 32`).
#[inline]
pub fn find_run_in_ranges(hay: &[u8], ranges: &[(u8, u8)], k: usize) -> Option<usize> {
    debug_assert!(!ranges.is_empty() && ranges.len() <= MAX_RANGES);
    debug_assert!((1..=32).contains(&k));
    if hay.len() < k {
        return None;
    }
    if k == 1 {
        return first_in_ranges(hay, ranges);
    }
    for &(lo, hi) in ranges {
        if lo == 0 && hi == 255 {
            return Some(0);
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if hay.len() >= 32 && has_avx2_bmi1() {
            // SAFETY: `has_avx2_bmi1()` verified AVX2 + BMI1 + POPCNT support.
            return unsafe {
                match ranges.len() {
                    1 => find_run_ranges_avx2::<1>(hay, ranges, k),
                    2 => find_run_ranges_avx2::<2>(hay, ranges, k),
                    3 => find_run_ranges_avx2::<3>(hay, ranges, k),
                    4 => find_run_ranges_avx2::<4>(hay, ranges, k),
                    _ => find_run_ranges_avx2_n(hay, ranges, k),
                }
            };
        }
        // SAFETY: SSE2 is part of the x86_64 baseline.
        return unsafe { find_run_ranges_sse2(hay, ranges, k) };
    }
    #[cfg(not(target_arch = "x86_64"))]
    find_run_scalar(hay, |b| in_ranges(b, ranges), k)
}

/// First offset in `hay` where `k` consecutive bytes are accepted by `lut` (`1 <= k <= 32`).
#[inline]
pub fn find_run_in_nibble_lut(hay: &[u8], lut: &NibbleLut, k: usize) -> Option<usize> {
    debug_assert!((1..=32).contains(&k));
    if hay.len() < k {
        return None;
    }
    if k == 1 {
        return first_in_nibble_lut(hay, lut);
    }
    #[cfg(target_arch = "x86_64")]
    {
        if hay.len() >= 32 && has_avx2_bmi1() {
            // SAFETY: `has_avx2_bmi1()` verified AVX2 + BMI1 + POPCNT support.
            return unsafe { find_run_nibble_avx2(hay, lut, k) };
        }
        if hay.len() >= 16 && has_ssse3() {
            // SAFETY: `has_ssse3()` verified SSSE3 support.
            return unsafe { find_run_nibble_ssse3(hay, lut, k) };
        }
    }
    find_run_scalar(hay, |b| lut.contains_byte(b), k)
}

/// Whether `hay` holds `k` consecutive bytes from `ranges` (`1 <= k <= 32`).
#[inline(always)]
pub fn has_run_in_ranges(hay: &[u8], ranges: &[(u8, u8)], k: usize) -> bool {
    find_run_in_ranges(hay, ranges, k).is_some()
}

/// Whether `hay` holds `k` consecutive bytes accepted by `lut` (`1 <= k <= 32`).
#[inline(always)]
pub fn has_run_in_nibble_lut(hay: &[u8], lut: &NibbleLut, k: usize) -> bool {
    find_run_in_nibble_lut(hay, lut, k).is_some()
}

#[cfg_attr(target_arch = "x86_64", allow(dead_code))]
#[inline]
fn find_run_scalar(hay: &[u8], pred: impl Fn(u8) -> bool, k: usize) -> Option<usize> {
    let mut run = 0usize;
    for (i, &b) in hay.iter().enumerate() {
        if pred(b) {
            run += 1;
            if run >= k {
                return Some(i + 1 - k);
            }
        } else {
            run = 0;
        }
    }
    None
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,bmi1,popcnt")]
unsafe fn find_run_ranges_avx2<const N: usize>(
    hay: &[u8],
    ranges: &[(u8, u8)],
    k: usize,
) -> Option<usize> {
    use std::arch::x86_64::*;
    let mut bias = [_mm256_setzero_si256(); N];
    let mut limit = [_mm256_setzero_si256(); N];
    for idx in 0..N {
        let (b, l) = range_bias_limit(ranges[idx].0, ranges[idx].1);
        bias[idx] = _mm256_set1_epi8(b);
        limit[idx] = _mm256_set1_epi8(l);
    }
    let shifts = run_shifts(k);
    let ptr = hay.as_ptr();
    let len = hay.len();
    let mut i = 0usize;
    let mut prev = 0u32;

    // 64B/iter (2x32B) with 64-bit branchless run-doubling and boundary guard.
    while i + 64 <= len {
        let v0 = _mm256_loadu_si256(ptr.add(i).cast::<__m256i>());
        let v1 = _mm256_loadu_si256(ptr.add(i + 32).cast::<__m256i>());
        let mut a0 = _mm256_cmpgt_epi8(limit[0], _mm256_sub_epi8(v0, bias[0]));
        let mut a1 = _mm256_cmpgt_epi8(limit[0], _mm256_sub_epi8(v1, bias[0]));
        for r in 1..N {
            a0 = _mm256_or_si256(a0, _mm256_cmpgt_epi8(limit[r], _mm256_sub_epi8(v0, bias[r])));
            a1 = _mm256_or_si256(a1, _mm256_cmpgt_epi8(limit[r], _mm256_sub_epi8(v1, bias[r])));
        }
        let m0 = _mm256_movemask_epi8(a0) as u32;
        let m1 = _mm256_movemask_epi8(a1) as u32;
        // Boundary check only if last byte of previous 64B block AND first byte of this block matched.
        if ((prev as i32) < 0) & ((m0 & 1) != 0) {
            let wb = (prev as u64) | ((m0 as u64) << 32);
            let rb = apply_run_shifts(wb, shifts);
            if rb != 0 {
                return Some(i + rb.trailing_zeros() as usize - 32);
            }
        }
        let w64 = (m0 as u64) | ((m1 as u64) << 32);
        if w64 != 0 {
            let r = apply_run_shifts(w64, shifts);
            if r != 0 {
                return Some(i + r.trailing_zeros() as usize);
            }
        }
        prev = m1;
        i += 64;
    }

    while i + 32 <= len {
        let v = _mm256_loadu_si256(ptr.add(i).cast::<__m256i>());
        let mut acc = _mm256_cmpgt_epi8(limit[0], _mm256_sub_epi8(v, bias[0]));
        for r in 1..N {
            acc = _mm256_or_si256(acc, _mm256_cmpgt_epi8(limit[r], _mm256_sub_epi8(v, bias[r])));
        }
        let cur = _mm256_movemask_epi8(acc) as u32;
        if (cur | prev) != 0 {
            let w = (prev as u64) | ((cur as u64) << 32);
            let r = apply_run_shifts(w, shifts);
            if r != 0 {
                return Some(i + r.trailing_zeros() as usize - 32);
            }
        }
        prev = cur;
        i += 32;
    }
    let mut run = prev.leading_ones() as usize;
    for (j, &b) in hay[i..].iter().enumerate() {
        if in_ranges(b, ranges) {
            run += 1;
            if run >= k {
                return Some(i + j + 1 - k);
            }
        } else {
            run = 0;
        }
    }
    None
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,bmi1,popcnt")]
unsafe fn find_run_ranges_avx2_n(hay: &[u8], ranges: &[(u8, u8)], k: usize) -> Option<usize> {
    use std::arch::x86_64::*;
    let n = ranges.len();
    let mut bias = [_mm256_setzero_si256(); MAX_RANGES];
    let mut limit = [_mm256_setzero_si256(); MAX_RANGES];
    for idx in 0..n {
        let (b, l) = range_bias_limit(ranges[idx].0, ranges[idx].1);
        bias[idx] = _mm256_set1_epi8(b);
        limit[idx] = _mm256_set1_epi8(l);
    }
    let shifts = run_shifts(k);
    let ptr = hay.as_ptr();
    let len = hay.len();
    let mut i = 0usize;
    let mut prev = 0u32;

    while i + 64 <= len {
        let v0 = _mm256_loadu_si256(ptr.add(i).cast::<__m256i>());
        let v1 = _mm256_loadu_si256(ptr.add(i + 32).cast::<__m256i>());
        let mut a0 = _mm256_cmpgt_epi8(limit[0], _mm256_sub_epi8(v0, bias[0]));
        let mut a1 = _mm256_cmpgt_epi8(limit[0], _mm256_sub_epi8(v1, bias[0]));
        for r in 1..n {
            a0 = _mm256_or_si256(a0, _mm256_cmpgt_epi8(limit[r], _mm256_sub_epi8(v0, bias[r])));
            a1 = _mm256_or_si256(a1, _mm256_cmpgt_epi8(limit[r], _mm256_sub_epi8(v1, bias[r])));
        }
        let m0 = _mm256_movemask_epi8(a0) as u32;
        let m1 = _mm256_movemask_epi8(a1) as u32;
        if ((prev as i32) < 0) & ((m0 & 1) != 0) {
            let wb = (prev as u64) | ((m0 as u64) << 32);
            let rb = apply_run_shifts(wb, shifts);
            if rb != 0 {
                return Some(i + rb.trailing_zeros() as usize - 32);
            }
        }
        let w64 = (m0 as u64) | ((m1 as u64) << 32);
        if w64 != 0 {
            let r = apply_run_shifts(w64, shifts);
            if r != 0 {
                return Some(i + r.trailing_zeros() as usize);
            }
        }
        prev = m1;
        i += 64;
    }

    while i + 32 <= len {
        let v = _mm256_loadu_si256(ptr.add(i).cast::<__m256i>());
        let mut acc = _mm256_cmpgt_epi8(limit[0], _mm256_sub_epi8(v, bias[0]));
        for r in 1..n {
            acc = _mm256_or_si256(acc, _mm256_cmpgt_epi8(limit[r], _mm256_sub_epi8(v, bias[r])));
        }
        let cur = _mm256_movemask_epi8(acc) as u32;
        if (cur | prev) != 0 {
            let w = (prev as u64) | ((cur as u64) << 32);
            let r = apply_run_shifts(w, shifts);
            if r != 0 {
                return Some(i + r.trailing_zeros() as usize - 32);
            }
        }
        prev = cur;
        i += 32;
    }
    let mut run = prev.leading_ones() as usize;
    for (j, &b) in hay[i..].iter().enumerate() {
        if in_ranges(b, ranges) {
            run += 1;
            if run >= k {
                return Some(i + j + 1 - k);
            }
        } else {
            run = 0;
        }
    }
    None
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,bmi1,popcnt")]
unsafe fn find_run_nibble_avx2(hay: &[u8], lut: &NibbleLut, k: usize) -> Option<usize> {
    use std::arch::x86_64::*;
    let lo_v = _mm256_broadcastsi128_si256(_mm_loadu_si128(lut.lo.as_ptr().cast::<__m128i>()));
    let hi_v = _mm256_broadcastsi128_si256(_mm_loadu_si128(lut.hi.as_ptr().cast::<__m128i>()));
    let mask_0f = _mm256_set1_epi8(0x0f);
    let zero = _mm256_setzero_si256();
    let shifts = run_shifts(k);
    let ptr = hay.as_ptr();
    let len = hay.len();
    let mut i = 0usize;
    let mut prev = 0u32;

    // 64B/iter (2x32B) parallel vpshufb hiding vector latency + 64-bit branchless run check.
    while i + 64 <= len {
        let v0 = _mm256_loadu_si256(ptr.add(i).cast::<__m256i>());
        let v1 = _mm256_loadu_si256(ptr.add(i + 32).cast::<__m256i>());
        let m0v = _mm256_and_si256(
            _mm256_shuffle_epi8(lo_v, _mm256_and_si256(v0, mask_0f)),
            _mm256_shuffle_epi8(hi_v, _mm256_and_si256(_mm256_srli_epi16(v0, 4), mask_0f)),
        );
        let m1v = _mm256_and_si256(
            _mm256_shuffle_epi8(lo_v, _mm256_and_si256(v1, mask_0f)),
            _mm256_shuffle_epi8(hi_v, _mm256_and_si256(_mm256_srli_epi16(v1, 4), mask_0f)),
        );
        let m0 = !(_mm256_movemask_epi8(_mm256_cmpeq_epi8(m0v, zero)) as u32);
        let m1 = !(_mm256_movemask_epi8(_mm256_cmpeq_epi8(m1v, zero)) as u32);
        if ((prev as i32) < 0) & ((m0 & 1) != 0) {
            let wb = (prev as u64) | ((m0 as u64) << 32);
            let rb = apply_run_shifts(wb, shifts);
            if rb != 0 {
                return Some(i + rb.trailing_zeros() as usize - 32);
            }
        }
        let w64 = (m0 as u64) | ((m1 as u64) << 32);
        if w64 != 0 {
            let r = apply_run_shifts(w64, shifts);
            if r != 0 {
                return Some(i + r.trailing_zeros() as usize);
            }
        }
        prev = m1;
        i += 64;
    }

    while i + 32 <= len {
        let v = _mm256_loadu_si256(ptr.add(i).cast::<__m256i>());
        let m = _mm256_and_si256(
            _mm256_shuffle_epi8(lo_v, _mm256_and_si256(v, mask_0f)),
            _mm256_shuffle_epi8(hi_v, _mm256_and_si256(_mm256_srli_epi16(v, 4), mask_0f)),
        );
        let cur = !(_mm256_movemask_epi8(_mm256_cmpeq_epi8(m, zero)) as u32);
        if (cur | prev) != 0 {
            let w = (prev as u64) | ((cur as u64) << 32);
            let r = apply_run_shifts(w, shifts);
            if r != 0 {
                return Some(i + r.trailing_zeros() as usize - 32);
            }
        }
        prev = cur;
        i += 32;
    }
    let mut run = prev.leading_ones() as usize;
    for (j, &b) in hay[i..].iter().enumerate() {
        if lut.contains_byte(b) {
            run += 1;
            if run >= k {
                return Some(i + j + 1 - k);
            }
        } else {
            run = 0;
        }
    }
    None
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "ssse3")]
unsafe fn find_run_nibble_ssse3(hay: &[u8], lut: &NibbleLut, k: usize) -> Option<usize> {
    use std::arch::x86_64::*;
    let lo_v = _mm_loadu_si128(lut.lo.as_ptr().cast::<__m128i>());
    let hi_v = _mm_loadu_si128(lut.hi.as_ptr().cast::<__m128i>());
    let mask_0f = _mm_set1_epi8(0x0f);
    let zero = _mm_setzero_si128();
    let ptr = hay.as_ptr();
    let len = hay.len();
    let mut i = 0usize;
    let mut carry = 0usize;

    while i + 16 <= len {
        let v = _mm_loadu_si128(ptr.add(i).cast::<__m128i>());
        let m = _mm_and_si128(
            _mm_shuffle_epi8(lo_v, _mm_and_si128(v, mask_0f)),
            _mm_shuffle_epi8(hi_v, _mm_and_si128(_mm_srli_epi16(v, 4), mask_0f)),
        );
        let cur = (!(_mm_movemask_epi8(_mm_cmpeq_epi8(m, zero)) as u32)) & 0xffff;
        if carry + (cur.trailing_ones() as usize) >= k {
            return Some(i - carry);
        }
        if k <= 16 && cur != 0 {
            let r = run_mask_u64(cur as u64, k);
            if r != 0 {
                return Some(i + r.trailing_zeros() as usize);
            }
        }
        carry = if cur == 0xffff {
            carry + 16
        } else {
            (cur as u16).leading_ones() as usize
        };
        i += 16;
    }
    let mut run = carry;
    for (j, &b) in hay[i..].iter().enumerate() {
        if lut.contains_byte(b) {
            run += 1;
            if run >= k {
                return Some(i + j + 1 - k);
            }
        } else {
            run = 0;
        }
    }
    None
}

#[cfg(target_arch = "x86_64")]
#[inline]
unsafe fn find_run_ranges_sse2(hay: &[u8], ranges: &[(u8, u8)], k: usize) -> Option<usize> {
    let mut carry = 0usize;
    let mut i = 0usize;
    while i + 16 <= hay.len() {
        let cur = mask_in_ranges(hay.as_ptr().add(i), ranges) as u32;
        if carry + (cur.trailing_ones() as usize) >= k {
            return Some(i - carry);
        }
        if k <= 16 && cur != 0 {
            let r = run_mask_u64(cur as u64, k);
            if r != 0 {
                return Some(i + r.trailing_zeros() as usize);
            }
        }
        carry = if cur == 0xffff {
            carry + 16
        } else {
            (cur as u16).leading_ones() as usize
        };
        i += 16;
    }
    let mut run = carry;
    for (j, &b) in hay[i..].iter().enumerate() {
        if in_ranges(b, ranges) {
            run += 1;
            if run >= k {
                return Some(i + j + 1 - k);
            }
        } else {
            run = 0;
        }
    }
    None
}

/// The mask of the 16 bytes at `ptr`: one bit per byte, set when the byte lies
/// in one of `ranges` (2-instruction biased signed range test per range).
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn mask_in_ranges(ptr: *const u8, ranges: &[(u8, u8)]) -> u16 {
    use std::arch::x86_64::*;
    let b = _mm_loadu_si128(ptr.cast::<__m128i>());
    let mut acc = _mm_setzero_si128();
    for &(lo, hi) in ranges {
        let (bias, limit) = range_bias_limit(lo, hi);
        let hit = _mm_cmpgt_epi8(_mm_set1_epi8(limit), _mm_sub_epi8(b, _mm_set1_epi8(bias)));
        acc = _mm_or_si128(acc, hit);
    }
    _mm_movemask_epi8(acc) as u16
}

/// Whether `b` lies in one of `ranges`.
#[inline(always)]
pub fn in_ranges(b: u8, ranges: &[(u8, u8)]) -> bool {
    ranges.iter().any(|&(lo, hi)| lo <= b && b <= hi)
}

/// Portable fallback for targets without SSE2.
#[cfg_attr(target_arch = "x86_64", allow(dead_code))]
fn ranges_scalar(hay: &[u8], ranges: &[(u8, u8)]) -> Option<usize> {
    hay.iter().position(|&b| in_ranges(b, ranges))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn ranges_avx2<const N: usize>(hay: &[u8], ranges: &[(u8, u8)]) -> Option<usize> {
    use std::arch::x86_64::*;
    let mut bias = [_mm256_setzero_si256(); N];
    let mut limit = [_mm256_setzero_si256(); N];
    for k in 0..N {
        let (b, l) = range_bias_limit(ranges[k].0, ranges[k].1);
        bias[k] = _mm256_set1_epi8(b);
        limit[k] = _mm256_set1_epi8(l);
    }
    let ptr = hay.as_ptr();
    let len = hay.len();
    let mut i = 0usize;
    while i + 64 <= len {
        let v0 = _mm256_loadu_si256(ptr.add(i).cast::<__m256i>());
        let v1 = _mm256_loadu_si256(ptr.add(i + 32).cast::<__m256i>());
        let mut a0 = _mm256_cmpgt_epi8(limit[0], _mm256_sub_epi8(v0, bias[0]));
        let mut a1 = _mm256_cmpgt_epi8(limit[0], _mm256_sub_epi8(v1, bias[0]));
        for k in 1..N {
            a0 = _mm256_or_si256(a0, _mm256_cmpgt_epi8(limit[k], _mm256_sub_epi8(v0, bias[k])));
            a1 = _mm256_or_si256(a1, _mm256_cmpgt_epi8(limit[k], _mm256_sub_epi8(v1, bias[k])));
        }
        let both = _mm256_or_si256(a0, a1);
        if _mm256_testz_si256(both, both) == 0 {
            let m0 = _mm256_movemask_epi8(a0) as u32;
            if m0 != 0 {
                return Some(i + m0.trailing_zeros() as usize);
            }
            let m1 = _mm256_movemask_epi8(a1) as u32;
            return Some(i + 32 + m1.trailing_zeros() as usize);
        }
        i += 64;
    }
    if i + 32 <= len {
        let v0 = _mm256_loadu_si256(ptr.add(i).cast::<__m256i>());
        let mut a0 = _mm256_cmpgt_epi8(limit[0], _mm256_sub_epi8(v0, bias[0]));
        for k in 1..N {
            a0 = _mm256_or_si256(a0, _mm256_cmpgt_epi8(limit[k], _mm256_sub_epi8(v0, bias[k])));
        }
        let m0 = _mm256_movemask_epi8(a0) as u32;
        if m0 != 0 {
            return Some(i + m0.trailing_zeros() as usize);
        }
        i += 32;
    }
    ranges_head::<N>(&hay[i..], ranges).map(|j| i + j)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn ranges_avx2_n(hay: &[u8], ranges: &[(u8, u8)]) -> Option<usize> {
    use std::arch::x86_64::*;
    let n = ranges.len();
    let mut bias = [_mm256_setzero_si256(); MAX_RANGES];
    let mut limit = [_mm256_setzero_si256(); MAX_RANGES];
    for k in 0..n {
        let (b, l) = range_bias_limit(ranges[k].0, ranges[k].1);
        bias[k] = _mm256_set1_epi8(b);
        limit[k] = _mm256_set1_epi8(l);
    }
    let ptr = hay.as_ptr();
    let len = hay.len();
    let mut i = 0usize;
    while i + 32 <= len {
        let v = _mm256_loadu_si256(ptr.add(i).cast::<__m256i>());
        let mut acc = _mm256_cmpgt_epi8(limit[0], _mm256_sub_epi8(v, bias[0]));
        for k in 1..n {
            acc = _mm256_or_si256(acc, _mm256_cmpgt_epi8(limit[k], _mm256_sub_epi8(v, bias[k])));
        }
        let m = _mm256_movemask_epi8(acc) as u32;
        if m != 0 {
            return Some(i + m.trailing_zeros() as usize);
        }
        i += 32;
    }
    ranges_head_n(&hay[i..], ranges).map(|j| i + j)
}

/// Scan for the first byte in one of `N` ranges using 2-insn biased signed compares.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn ranges_head<const N: usize>(hay: &[u8], ranges: &[(u8, u8)]) -> Option<usize> {
    use std::arch::x86_64::*;
    let mut bias = [_mm_setzero_si128(); N];
    let mut limit = [_mm_setzero_si128(); N];
    for k in 0..N {
        let (b, l) = range_bias_limit(ranges[k].0, ranges[k].1);
        bias[k] = _mm_set1_epi8(b);
        limit[k] = _mm_set1_epi8(l);
    }
    let mut i = 0usize;
    while i + 16 <= hay.len() {
        let b = _mm_loadu_si128(hay.as_ptr().add(i).cast::<__m128i>());
        let mut acc = _mm_cmpgt_epi8(limit[0], _mm_sub_epi8(b, bias[0]));
        for k in 1..N {
            acc = _mm_or_si128(acc, _mm_cmpgt_epi8(limit[k], _mm_sub_epi8(b, bias[k])));
        }
        let m = _mm_movemask_epi8(acc) as u32;
        if m != 0 {
            return Some(i + m.trailing_zeros() as usize);
        }
        i += 16;
    }
    hay[i..]
        .iter()
        .position(|&c| in_ranges(c, ranges))
        .map(|j| i + j)
}

/// The same scan for a range count only known at run time.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn ranges_head_n(hay: &[u8], ranges: &[(u8, u8)]) -> Option<usize> {
    use std::arch::x86_64::*;
    let n = ranges.len();
    let mut i = 0usize;
    while i + 16 <= hay.len() {
        let b = _mm_loadu_si128(hay.as_ptr().add(i).cast::<__m128i>());
        let mut acc = _mm_setzero_si128();
        for &(lo, hi) in &ranges[..n] {
            let (bias, limit) = range_bias_limit(lo, hi);
            acc = _mm_or_si128(
                acc,
                _mm_cmpgt_epi8(_mm_set1_epi8(limit), _mm_sub_epi8(b, _mm_set1_epi8(bias))),
            );
        }
        let m = _mm_movemask_epi8(acc) as u32;
        if m != 0 {
            return Some(i + m.trailing_zeros() as usize);
        }
        i += 16;
    }
    hay[i..]
        .iter()
        .position(|&c| in_ranges(c, ranges))
        .map(|j| i + j)
}

// ────────────────────────────────────────────────────────────────────────────
// Case-insensitive folding & masked comparison (`(b | mask) == folded`)
// ────────────────────────────────────────────────────────────────────────────

/// Whether `hay` (raw) equals `needle` (already `A`-`Z` folded), folding the
/// haystack as it is compared.
#[inline(always)]
pub fn fold_eq(hay: &[u8], needle: &[u8]) -> bool {
    debug_assert_eq!(hay.len(), needle.len());
    #[cfg(target_arch = "x86_64")]
    // SAFETY: SSE2 is part of the x86_64 baseline, so it is always there.
    unsafe {
        fold_eq_sse2(hay, needle)
    }
    #[cfg(not(target_arch = "x86_64"))]
    hay.iter().zip(needle).all(|(&a, &b)| fold(a) == b)
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn fold_eq_sse2(hay: &[u8], needle: &[u8]) -> bool {
    use std::arch::x86_64::*;
    let (bias_val, limit_val) = range_bias_limit(b'A', b'Z');
    let bias = _mm_set1_epi8(bias_val);
    let limit = _mm_set1_epi8(limit_val);
    let bit = _mm_set1_epi8(0x20);
    let mut i = 0usize;
    while i + 16 <= hay.len() {
        let v = _mm_loadu_si128(hay.as_ptr().add(i).cast::<__m128i>());
        let is_up = _mm_cmpgt_epi8(limit, _mm_sub_epi8(v, bias));
        let folded = _mm_or_si128(v, _mm_and_si128(is_up, bit));
        let n = _mm_loadu_si128(needle.as_ptr().add(i).cast::<__m128i>());
        if _mm_movemask_epi8(_mm_cmpeq_epi8(folded, n)) != 0xffff {
            return false;
        }
        i += 16;
    }
    hay[i..]
        .iter()
        .zip(&needle[i..])
        .all(|(&a, &b)| fold(a) == b)
}

/// Exact case-insensitive equality using precomputed letter mask `mask`, where
/// `mask[i] = if folded[i].is_ascii_lowercase() { 0x20 } else { 0x00 }`.
///
/// For every byte `b` and folded byte `f`:
/// - when `f` is `'a'..='z'`, `(b | 0x20) == f` iff `b == f || b == f - 0x20`;
/// - otherwise `(b | 0x00) == f` iff `b == f`.
/// This reduces ASCII case-insensitive comparison to a single bitwise OR + EQ
/// across SWAR (`u16`/`u32`/`u64`) and SSE2/AVX2 lanes with zero loops for
/// needles up to 32 bytes.
#[inline(always)]
pub fn fold_eq_masked(hay: &[u8], folded: &[u8], mask: &[u8]) -> bool {
    debug_assert_eq!(hay.len(), folded.len());
    debug_assert_eq!(hay.len(), mask.len());
    let len = hay.len();
    let hp = hay.as_ptr();
    let fp = folded.as_ptr();
    let mp = mask.as_ptr();

    // SAFETY: Every pointer load below is strictly within `0..len`.
    unsafe {
        if len < 16 {
            if len >= 8 {
                let h0 = hp.cast::<u64>().read_unaligned();
                let m0 = mp.cast::<u64>().read_unaligned();
                let f0 = fp.cast::<u64>().read_unaligned();
                if (h0 | m0) != f0 {
                    return false;
                }
                let off = len - 8;
                let h1 = hp.add(off).cast::<u64>().read_unaligned();
                let m1 = mp.add(off).cast::<u64>().read_unaligned();
                let f1 = fp.add(off).cast::<u64>().read_unaligned();
                return (h1 | m1) == f1;
            }
            if len >= 4 {
                let h0 = hp.cast::<u32>().read_unaligned();
                let m0 = mp.cast::<u32>().read_unaligned();
                let f0 = fp.cast::<u32>().read_unaligned();
                if (h0 | m0) != f0 {
                    return false;
                }
                let off = len - 4;
                let h1 = hp.add(off).cast::<u32>().read_unaligned();
                let m1 = mp.add(off).cast::<u32>().read_unaligned();
                let f1 = fp.add(off).cast::<u32>().read_unaligned();
                return (h1 | m1) == f1;
            }
            if len >= 2 {
                let h0 = hp.cast::<u16>().read_unaligned();
                let m0 = mp.cast::<u16>().read_unaligned();
                let f0 = fp.cast::<u16>().read_unaligned();
                if (h0 | m0) != f0 {
                    return false;
                }
                return (*hp.add(len - 1) | *mp.add(len - 1)) == *fp.add(len - 1);
            }
            return len == 0 || (*hp | *mp) == *fp;
        }

        #[cfg(target_arch = "x86_64")]
        {
            use std::arch::x86_64::*;
            let mut i = 0usize;
            while i + 16 <= len {
                let h = _mm_loadu_si128(hp.add(i).cast::<__m128i>());
                let m = _mm_loadu_si128(mp.add(i).cast::<__m128i>());
                let f = _mm_loadu_si128(fp.add(i).cast::<__m128i>());
                if _mm_movemask_epi8(_mm_cmpeq_epi8(_mm_or_si128(h, m), f)) != 0xffff {
                    return false;
                }
                i += 16;
            }
            if i < len {
                let off = len - 16;
                let h = _mm_loadu_si128(hp.add(off).cast::<__m128i>());
                let m = _mm_loadu_si128(mp.add(off).cast::<__m128i>());
                let f = _mm_loadu_si128(fp.add(off).cast::<__m128i>());
                return _mm_movemask_epi8(_mm_cmpeq_epi8(_mm_or_si128(h, m), f)) == 0xffff;
            }
            return true;
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let mut i = 0usize;
            while i + 8 <= len {
                let h = hp.add(i).cast::<u64>().read_unaligned();
                let m = mp.add(i).cast::<u64>().read_unaligned();
                let f = fp.add(i).cast::<u64>().read_unaligned();
                if (h | m) != f {
                    return false;
                }
                i += 8;
            }
            let off = len - 8;
            let h = hp.add(off).cast::<u64>().read_unaligned();
            let m = mp.add(off).cast::<u64>().read_unaligned();
            let f = fp.add(off).cast::<u64>().read_unaligned();
            (h | m) == f
        }
    }
}

/// `b` in lower case, through a table.
#[inline(always)]
pub fn fold(b: u8) -> u8 {
    FOLD[b as usize]
}

static FOLD: [u8; 256] = fold_table();

const fn fold_table() -> [u8; 256] {
    let mut t = [0u8; 256];
    let mut i = 0usize;
    while i < 256 {
        let b = i as u8;
        t[i] = if b >= b'A' && b <= b'Z' { b + 32 } else { b };
        i += 1;
    }
    t
}

/// Scan for the first byte equal to one of `N` bytes.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn bytes_head<const N: usize>(hay: &[u8], b: [u8; 3]) -> Option<usize> {
    use std::arch::x86_64::*;
    let mut n = [_mm_setzero_si128(); N];
    for (slot, &byte) in n.iter_mut().zip(b.iter()) {
        *slot = _mm_set1_epi8(byte as i8);
    }
    let mut i = 0usize;
    while i + 16 <= hay.len() {
        let v = _mm_loadu_si128(hay.as_ptr().add(i).cast::<__m128i>());
        let mut acc = _mm_setzero_si128();
        for &needle in &n[..N] {
            acc = _mm_or_si128(acc, _mm_cmpeq_epi8(v, needle));
        }
        let m = _mm_movemask_epi8(acc) as u32;
        if m != 0 {
            return Some(i + m.trailing_zeros() as usize);
        }
        i += 16;
    }
    hay[i..]
        .iter()
        .position(|&c| b[..N].contains(&c))
        .map(|j| i + j)
}

// ────────────────────────────────────────────────────────────────────────────
// Case-insensitive 2-byte packed-pair & 2-byte Slim Teddy scanners
// ────────────────────────────────────────────────────────────────────────────

/// Find the first offset in `hay` matching `(folded, mask)` case-insensitively,
/// filtering candidate start positions by two rarest anchor offsets `(at1, at2)`.
///
/// Requires `folded.len() >= 2`, `folded.len() == mask.len()`, and `at1, at2 < folded.len()`.
#[inline]
pub fn find_ci_pair(
    hay: &[u8],
    folded: &[u8],
    mask: &[u8],
    at1: usize,
    at2: usize,
) -> Option<usize> {
    let nlen = folded.len();
    debug_assert!(nlen >= 2 && mask.len() == nlen && at1 < nlen && at2 < nlen);
    if hay.len() < nlen {
        return None;
    }
    let end = hay.len() - nlen + 1;
    let b1 = folded[at1];
    let m1 = mask[at1];
    let b2 = folded[at2];
    let m2 = mask[at2];

    #[cfg(target_arch = "x86_64")]
    {
        // Fast inline SSE2 probe for the first 16 candidate positions so dense
        // matches never pay an AVX2 call or `vzeroupper`.
        if end >= 16 {
            // SAFETY: SSE2 is baseline; `15 + max(at1, at2) <= hay.len() - 1`.
            unsafe {
                use std::arch::x86_64::*;
                let ptr = hay.as_ptr();
                let v1 = _mm_loadu_si128(ptr.add(at1).cast::<__m128i>());
                let v2 = _mm_loadu_si128(ptr.add(at2).cast::<__m128i>());
                let eq1 = _mm_cmpeq_epi8(_mm_or_si128(v1, _mm_set1_epi8(m1 as i8)), _mm_set1_epi8(b1 as i8));
                let eq2 = _mm_cmpeq_epi8(_mm_or_si128(v2, _mm_set1_epi8(m2 as i8)), _mm_set1_epi8(b2 as i8));
                let mut bits = _mm_movemask_epi8(_mm_and_si128(eq1, eq2)) as u32;
                while bits != 0 {
                    let j = bits.trailing_zeros() as usize;
                    if fold_eq_masked(&hay[j..j + nlen], folded, mask) {
                        return Some(j);
                    }
                    bits &= bits - 1;
                }
            }
            if end >= 48 && has_avx2_bmi1() {
                // SAFETY: `has_avx2_bmi1()` verified AVX2 + BMI1 + POPCNT support.
                return unsafe { find_ci_pair_avx2(hay, 16, end, folded, mask, at1, at2) };
            }
            // SAFETY: SSE2 is baseline.
            return unsafe { find_ci_pair_sse2(hay, 16, end, folded, mask, at1, at2) };
        }
    }

    find_ci_pair_scalar(hay, 0, end, folded, mask, at1, at2)
}

#[inline(always)]
fn find_ci_pair_scalar(
    hay: &[u8],
    start: usize,
    end: usize,
    folded: &[u8],
    mask: &[u8],
    at1: usize,
    at2: usize,
) -> Option<usize> {
    let nlen = folded.len();
    let b1 = folded[at1];
    let m1 = mask[at1];
    let b2 = folded[at2];
    let m2 = mask[at2];
    let mut i = start;
    while i < end {
        if (hay[i + at1] | m1) == b1
            && (hay[i + at2] | m2) == b2
            && fold_eq_masked(&hay[i..i + nlen], folded, mask)
        {
            return Some(i);
        }
        i += 1;
    }
    None
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,bmi1,popcnt")]
unsafe fn find_ci_pair_avx2(
    hay: &[u8],
    i: usize,
    end: usize,
    folded: &[u8],
    mask: &[u8],
    at1: usize,
    at2: usize,
) -> Option<usize> {
    match (mask[at1] != 0, mask[at2] != 0) {
        (false, false) => find_ci_pair_avx2_spec::<false, false>(hay, i, end, folded, mask, at1, at2),
        (true, false) => find_ci_pair_avx2_spec::<true, false>(hay, i, end, folded, mask, at1, at2),
        (false, true) => find_ci_pair_avx2_spec::<false, true>(hay, i, end, folded, mask, at1, at2),
        (true, true) => find_ci_pair_avx2_spec::<true, true>(hay, i, end, folded, mask, at1, at2),
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,bmi1,popcnt")]
unsafe fn find_ci_pair_avx2_spec<const M1: bool, const M2: bool>(
    hay: &[u8],
    mut i: usize,
    end: usize,
    folded: &[u8],
    mask: &[u8],
    at1: usize,
    at2: usize,
) -> Option<usize> {
    use std::arch::x86_64::*;
    let nlen = folded.len();
    let vb1 = _mm256_set1_epi8(folded[at1] as i8);
    let vm1 = _mm256_set1_epi8(mask[at1] as i8);
    let vb2 = _mm256_set1_epi8(folded[at2] as i8);
    let vm2 = _mm256_set1_epi8(mask[at2] as i8);
    let ptr = hay.as_ptr();

    while i + 64 <= end {
        let a0 = _mm256_loadu_si256(ptr.add(i + at1).cast::<__m256i>());
        let b0 = _mm256_loadu_si256(ptr.add(i + at2).cast::<__m256i>());
        let f_a0 = if M1 { _mm256_or_si256(a0, vm1) } else { a0 };
        let f_b0 = if M2 { _mm256_or_si256(b0, vm2) } else { b0 };
        let h0 = _mm256_and_si256(_mm256_cmpeq_epi8(f_a0, vb1), _mm256_cmpeq_epi8(f_b0, vb2));

        let a1 = _mm256_loadu_si256(ptr.add(i + 32 + at1).cast::<__m256i>());
        let b1 = _mm256_loadu_si256(ptr.add(i + 32 + at2).cast::<__m256i>());
        let f_a1 = if M1 { _mm256_or_si256(a1, vm1) } else { a1 };
        let f_b1 = if M2 { _mm256_or_si256(b1, vm2) } else { b1 };
        let h1 = _mm256_and_si256(_mm256_cmpeq_epi8(f_a1, vb1), _mm256_cmpeq_epi8(f_b1, vb2));

        let both = _mm256_or_si256(h0, h1);
        if _mm256_testz_si256(both, both) == 0 {
            let mut m0 = _mm256_movemask_epi8(h0) as u32;
            while m0 != 0 {
                let pos = i + m0.trailing_zeros() as usize;
                if fold_eq_masked(&hay[pos..pos + nlen], folded, mask) {
                    return Some(pos);
                }
                m0 &= m0 - 1;
            }
            let mut m1 = _mm256_movemask_epi8(h1) as u32;
            while m1 != 0 {
                let pos = i + 32 + m1.trailing_zeros() as usize;
                if fold_eq_masked(&hay[pos..pos + nlen], folded, mask) {
                    return Some(pos);
                }
                m1 &= m1 - 1;
            }
        }
        i += 64;
    }
    if i + 32 <= end {
        let a0 = _mm256_loadu_si256(ptr.add(i + at1).cast::<__m256i>());
        let b0 = _mm256_loadu_si256(ptr.add(i + at2).cast::<__m256i>());
        let f_a0 = if M1 { _mm256_or_si256(a0, vm1) } else { a0 };
        let f_b0 = if M2 { _mm256_or_si256(b0, vm2) } else { b0 };
        let h0 = _mm256_and_si256(_mm256_cmpeq_epi8(f_a0, vb1), _mm256_cmpeq_epi8(f_b0, vb2));
        if _mm256_testz_si256(h0, h0) == 0 {
            let mut m0 = _mm256_movemask_epi8(h0) as u32;
            while m0 != 0 {
                let pos = i + m0.trailing_zeros() as usize;
                if fold_eq_masked(&hay[pos..pos + nlen], folded, mask) {
                    return Some(pos);
                }
                m0 &= m0 - 1;
            }
        }
        i += 32;
    }
    find_ci_pair_sse2(hay, i, end, folded, mask, at1, at2)
}

#[cfg(target_arch = "x86_64")]
#[inline]
unsafe fn find_ci_pair_sse2(
    hay: &[u8],
    mut i: usize,
    end: usize,
    folded: &[u8],
    mask: &[u8],
    at1: usize,
    at2: usize,
) -> Option<usize> {
    use std::arch::x86_64::*;
    let nlen = folded.len();
    let vb1 = _mm_set1_epi8(folded[at1] as i8);
    let vm1 = _mm_set1_epi8(mask[at1] as i8);
    let vb2 = _mm_set1_epi8(folded[at2] as i8);
    let vm2 = _mm_set1_epi8(mask[at2] as i8);
    let ptr = hay.as_ptr();

    while i + 16 <= end {
        let a0 = _mm_loadu_si128(ptr.add(i + at1).cast::<__m128i>());
        let b0 = _mm_loadu_si128(ptr.add(i + at2).cast::<__m128i>());
        let h0 = _mm_and_si128(
            _mm_cmpeq_epi8(_mm_or_si128(a0, vm1), vb1),
            _mm_cmpeq_epi8(_mm_or_si128(b0, vm2), vb2),
        );
        let mut m0 = _mm_movemask_epi8(h0) as u32;
        while m0 != 0 {
            let pos = i + m0.trailing_zeros() as usize;
            if fold_eq_masked(&hay[pos..pos + nlen], folded, mask) {
                return Some(pos);
            }
            m0 &= m0 - 1;
        }
        i += 16;
    }
    find_ci_pair_scalar(hay, i, end, folded, mask, at1, at2)
}

/// 2-byte Slim Teddy nibble masks (8 buckets) for case-insensitive multi-literal
/// search. Both case forms of ASCII letters are pre-populated into the LUTs at
/// build time, so the inner AVX2/SSSE3 loop performs zero case-folding work.
#[derive(Clone, Copy)]
pub struct Teddy2Masks {
    pub lo0: [u8; 16],
    pub hi0: [u8; 16],
    pub lo1: [u8; 16],
    pub hi1: [u8; 16],
}

impl Teddy2Masks {
    pub const fn empty() -> Self {
        Teddy2Masks {
            lo0: [0; 16],
            hi0: [0; 16],
            lo1: [0; 16],
            hi1: [0; 16],
        }
    }

    pub fn add_pair(&mut self, b0: u8, b1: u8, bucket: usize) {
        let bit = 1u8 << bucket;
        Self::insert_ci(&mut self.lo0, &mut self.hi0, b0, bit);
        Self::insert_ci(&mut self.lo1, &mut self.hi1, b1, bit);
    }

    pub fn add_pair_cs(&mut self, b0: u8, b1: u8, bucket: usize) {
        let bit = 1u8 << bucket;
        Self::insert_cs(&mut self.lo0, &mut self.hi0, b0, bit);
        Self::insert_cs(&mut self.lo1, &mut self.hi1, b1, bit);
    }

    fn insert_cs(lo: &mut [u8; 16], hi: &mut [u8; 16], b: u8, bit: u8) {
        lo[(b & 0x0f) as usize] |= bit;
        hi[(b >> 4) as usize] |= bit;
    }

    fn insert_ci(lo: &mut [u8; 16], hi: &mut [u8; 16], b: u8, bit: u8) {
        let lower = b.to_ascii_lowercase();
        lo[(lower & 0x0f) as usize] |= bit;
        hi[(lower >> 4) as usize] |= bit;
        let upper = lower.to_ascii_uppercase();
        if upper != lower {
            lo[(upper & 0x0f) as usize] |= bit;
            hi[(upper >> 4) as usize] |= bit;
        }
    }
}

/// 3-byte Slim Teddy nibble masks (8 buckets) supporting both case-sensitive
/// and ASCII case-insensitive multi-literal search with single-load `vpalignr`.
#[derive(Clone, Copy)]
pub struct Teddy3Masks {
    pub lo0: [u8; 16],
    pub hi0: [u8; 16],
    pub lo1: [u8; 16],
    pub hi1: [u8; 16],
    pub lo2: [u8; 16],
    pub hi2: [u8; 16],
}

impl Teddy3Masks {
    pub const fn empty() -> Self {
        Teddy3Masks {
            lo0: [0; 16],
            hi0: [0; 16],
            lo1: [0; 16],
            hi1: [0; 16],
            lo2: [0; 16],
            hi2: [0; 16],
        }
    }

    pub fn add_triple(&mut self, b0: u8, b1: u8, b2: u8, bucket: usize, ci: bool) {
        let bit = 1u8 << bucket;
        if ci {
            Teddy2Masks::insert_ci(&mut self.lo0, &mut self.hi0, b0, bit);
            Teddy2Masks::insert_ci(&mut self.lo1, &mut self.hi1, b1, bit);
            Teddy2Masks::insert_ci(&mut self.lo2, &mut self.hi2, b2, bit);
        } else {
            Teddy2Masks::insert_cs(&mut self.lo0, &mut self.hi0, b0, bit);
            Teddy2Masks::insert_cs(&mut self.lo1, &mut self.hi1, b1, bit);
            Teddy2Masks::insert_cs(&mut self.lo2, &mut self.hi2, b2, bit);
        }
    }
}

/// 3-byte 16-bucket Fat Teddy nibble masks for AVX2 (lanes 0..16 hold buckets
/// `0..8`, lanes 16..32 hold buckets `8..16`), eliminating bucket cross-product
/// collisions for 9..=64 patterns with ZERO `vperm2i128` lane crossings.
#[derive(Clone, Copy)]
pub struct FatTeddy3Masks {
    pub lo0: [u8; 32],
    pub hi0: [u8; 32],
    pub lo1: [u8; 32],
    pub hi1: [u8; 32],
    pub lo2: [u8; 32],
    pub hi2: [u8; 32],
}

impl FatTeddy3Masks {
    pub const fn empty() -> Self {
        FatTeddy3Masks {
            lo0: [0; 32],
            hi0: [0; 32],
            lo1: [0; 32],
            hi1: [0; 32],
            lo2: [0; 32],
            hi2: [0; 32],
        }
    }

    fn insert(lo: &mut [u8; 32], hi: &mut [u8; 32], b: u8, bucket: usize, ci: bool) {
        let lane_off = if bucket < 8 { 0usize } else { 16usize };
        let bit = 1u8 << (bucket & 7);
        if ci {
            let lower = b.to_ascii_lowercase();
            lo[lane_off + (lower & 0x0f) as usize] |= bit;
            hi[lane_off + (lower >> 4) as usize] |= bit;
            let upper = lower.to_ascii_uppercase();
            if upper != lower {
                lo[lane_off + (upper & 0x0f) as usize] |= bit;
                hi[lane_off + (upper >> 4) as usize] |= bit;
            }
        } else {
            lo[lane_off + (b & 0x0f) as usize] |= bit;
            hi[lane_off + (b >> 4) as usize] |= bit;
        }
    }

    pub fn add_triple(&mut self, b0: u8, b1: u8, b2: u8, bucket: usize, ci: bool) {
        Self::insert(&mut self.lo0, &mut self.hi0, b0, bucket, ci);
        Self::insert(&mut self.lo1, &mut self.hi1, b1, bucket, ci);
        Self::insert(&mut self.lo2, &mut self.hi2, b2, bucket, ci);
    }
}

/// Scan `slice` (which starts at `anchor_off` of the haystack) with 3-byte Slim
/// Teddy masks, calling `verify(pos, bucket_mask)` in strictly ascending `pos`
/// order for `0 <= pos < end` (`end + 2 <= slice.len()`).
#[inline]
pub fn find_teddy3<F>(
    slice: &[u8],
    end: usize,
    masks: &Teddy3Masks,
    mut verify: F,
) -> Option<(usize, usize)>
where
    F: FnMut(usize, u8) -> Option<usize>,
{
    if end == 0 || slice.len() < 3 {
        return None;
    }
    debug_assert!(end + 2 <= slice.len());
    #[cfg(target_arch = "x86_64")]
    {
        if slice.len() >= 32 && has_avx2_bmi1() {
            // SAFETY: `has_avx2_bmi1()` verified AVX2 + BMI1 + POPCNT support.
            return unsafe { find_teddy3_avx2(slice, end, masks, verify) };
        }
    }
    find_teddy3_scalar(slice, 0, end, masks, &mut verify)
}

#[inline(always)]
fn find_teddy3_scalar<F>(
    slice: &[u8],
    mut i: usize,
    end: usize,
    masks: &Teddy3Masks,
    verify: &mut F,
) -> Option<(usize, usize)>
where
    F: FnMut(usize, u8) -> Option<usize>,
{
    while i < end {
        let b0 = slice[i];
        let b1 = slice[i + 1];
        let b2 = slice[i + 2];
        let c0 = masks.lo0[(b0 & 0x0f) as usize] & masks.hi0[(b0 >> 4) as usize];
        let c1 = masks.lo1[(b1 & 0x0f) as usize] & masks.hi1[(b1 >> 4) as usize];
        let c2 = masks.lo2[(b2 & 0x0f) as usize] & masks.hi2[(b2 >> 4) as usize];
        let cand = c0 & c1 & c2;
        if cand != 0 {
            if let Some(len) = verify(i, cand) {
                return Some((i, len));
            }
        }
        i += 1;
    }
    None
}

/// Single-load 64B/iter AVX2 3-byte Slim Teddy using `vperm2i128` + `vpalignr`:
/// loads each haystack byte ONCE and computes nibble extraction ONCE for all 3
/// masks (saving 67% of loads and 67% of nibble shifts).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,bmi1,popcnt")]
unsafe fn find_teddy3_avx2<F>(
    slice: &[u8],
    end: usize,
    masks: &Teddy3Masks,
    mut verify: F,
) -> Option<(usize, usize)>
where
    F: FnMut(usize, u8) -> Option<usize>,
{
    use std::arch::x86_64::*;
    let lo0 = _mm256_broadcastsi128_si256(_mm_loadu_si128(masks.lo0.as_ptr().cast::<__m128i>()));
    let hi0 = _mm256_broadcastsi128_si256(_mm_loadu_si128(masks.hi0.as_ptr().cast::<__m128i>()));
    let lo1 = _mm256_broadcastsi128_si256(_mm_loadu_si128(masks.lo1.as_ptr().cast::<__m128i>()));
    let hi1 = _mm256_broadcastsi128_si256(_mm_loadu_si128(masks.hi1.as_ptr().cast::<__m128i>()));
    let lo2 = _mm256_broadcastsi128_si256(_mm_loadu_si128(masks.lo2.as_ptr().cast::<__m128i>()));
    let hi2 = _mm256_broadcastsi128_si256(_mm_loadu_si128(masks.hi2.as_ptr().cast::<__m128i>()));
    let mask_0f = _mm256_set1_epi8(0x0f);
    let zero = _mm256_setzero_si256();
    let ptr = slice.as_ptr();
    let slen = (end + 2).min(slice.len());
    let mut i = 0usize;
    let mut prev_m0 = zero;
    let mut prev_m1 = zero;
    let mut buf = [0u8; 32];

    while i + 64 <= slen {
        // Chunk A: bytes i..i+32
        let va = _mm256_loadu_si256(ptr.add(i).cast::<__m256i>());
        let loa = _mm256_and_si256(va, mask_0f);
        let hia = _mm256_and_si256(_mm256_srli_epi16(va, 4), mask_0f);
        let m0a = _mm256_and_si256(_mm256_shuffle_epi8(lo0, loa), _mm256_shuffle_epi8(hi0, hia));
        let m1a = _mm256_and_si256(_mm256_shuffle_epi8(lo1, loa), _mm256_shuffle_epi8(hi1, hia));
        let m2a = _mm256_and_si256(_mm256_shuffle_epi8(lo2, loa), _mm256_shuffle_epi8(hi2, hia));
        let b0a = _mm256_permute2x128_si256::<0x21>(prev_m0, m0a);
        let b1a = _mm256_permute2x128_si256::<0x21>(prev_m1, m1a);
        let s0a = _mm256_alignr_epi8::<14>(m0a, b0a);
        let s1a = _mm256_alignr_epi8::<15>(m1a, b1a);
        let cand_a = _mm256_and_si256(_mm256_and_si256(s0a, s1a), m2a);

        // Chunk B: bytes i+32..i+64
        let vb = _mm256_loadu_si256(ptr.add(i + 32).cast::<__m256i>());
        let lob = _mm256_and_si256(vb, mask_0f);
        let hib = _mm256_and_si256(_mm256_srli_epi16(vb, 4), mask_0f);
        let m0b = _mm256_and_si256(_mm256_shuffle_epi8(lo0, lob), _mm256_shuffle_epi8(hi0, hib));
        let m1b = _mm256_and_si256(_mm256_shuffle_epi8(lo1, lob), _mm256_shuffle_epi8(hi1, hib));
        let m2b = _mm256_and_si256(_mm256_shuffle_epi8(lo2, lob), _mm256_shuffle_epi8(hi2, hib));
        let b0b = _mm256_permute2x128_si256::<0x21>(m0a, m0b);
        let b1b = _mm256_permute2x128_si256::<0x21>(m1a, m1b);
        let s0b = _mm256_alignr_epi8::<14>(m0b, b0b);
        let s1b = _mm256_alignr_epi8::<15>(m1b, b1b);
        let cand_b = _mm256_and_si256(_mm256_and_si256(s0b, s1b), m2b);

        prev_m0 = m0b;
        prev_m1 = m1b;

        let both = _mm256_or_si256(cand_a, cand_b);
        if _mm256_testz_si256(both, both) == 0 {
            let mut ma = !(_mm256_movemask_epi8(_mm256_cmpeq_epi8(cand_a, zero)) as u32);
            if ma != 0 {
                _mm256_storeu_si256(buf.as_mut_ptr().cast::<__m256i>(), cand_a);
                while ma != 0 {
                    let j = ma.trailing_zeros() as usize;
                    let pos = i + j - 2;
                    if pos < end {
                        if let Some(len) = verify(pos, buf[j]) {
                            return Some((pos, len));
                        }
                    }
                    ma &= ma - 1;
                }
            }
            let mut mb = !(_mm256_movemask_epi8(_mm256_cmpeq_epi8(cand_b, zero)) as u32);
            if mb != 0 {
                _mm256_storeu_si256(buf.as_mut_ptr().cast::<__m256i>(), cand_b);
                while mb != 0 {
                    let j = mb.trailing_zeros() as usize;
                    let pos = i + 32 + j - 2;
                    if pos < end {
                        if let Some(len) = verify(pos, buf[j]) {
                            return Some((pos, len));
                        }
                    }
                    mb &= mb - 1;
                }
            }
        }
        i += 64;
    }

    if i + 32 <= slen {
        let va = _mm256_loadu_si256(ptr.add(i).cast::<__m256i>());
        let loa = _mm256_and_si256(va, mask_0f);
        let hia = _mm256_and_si256(_mm256_srli_epi16(va, 4), mask_0f);
        let m0a = _mm256_and_si256(_mm256_shuffle_epi8(lo0, loa), _mm256_shuffle_epi8(hi0, hia));
        let m1a = _mm256_and_si256(_mm256_shuffle_epi8(lo1, loa), _mm256_shuffle_epi8(hi1, hia));
        let m2a = _mm256_and_si256(_mm256_shuffle_epi8(lo2, loa), _mm256_shuffle_epi8(hi2, hia));
        let b0a = _mm256_permute2x128_si256::<0x21>(prev_m0, m0a);
        let b1a = _mm256_permute2x128_si256::<0x21>(prev_m1, m1a);
        let s0a = _mm256_alignr_epi8::<14>(m0a, b0a);
        let s1a = _mm256_alignr_epi8::<15>(m1a, b1a);
        let cand_a = _mm256_and_si256(_mm256_and_si256(s0a, s1a), m2a);
        if _mm256_testz_si256(cand_a, cand_a) == 0 {
            let mut ma = !(_mm256_movemask_epi8(_mm256_cmpeq_epi8(cand_a, zero)) as u32);
            _mm256_storeu_si256(buf.as_mut_ptr().cast::<__m256i>(), cand_a);
            while ma != 0 {
                let j = ma.trailing_zeros() as usize;
                let pos = i + j - 2;
                if pos < end {
                    if let Some(len) = verify(pos, buf[j]) {
                        return Some((pos, len));
                    }
                }
                ma &= ma - 1;
            }
        }
        i += 32;
    }

    find_teddy3_scalar(slice, i.saturating_sub(2), end, masks, &mut verify)
}

/// Scan `slice` with 3-byte 16-bucket Fat Teddy (`verify(pos, bucket_mask_u16)`).
#[inline]
pub fn find_fat_teddy3<F>(
    slice: &[u8],
    end: usize,
    masks: &FatTeddy3Masks,
    mut verify: F,
) -> Option<(usize, usize)>
where
    F: FnMut(usize, u16) -> Option<usize>,
{
    if end == 0 || slice.len() < 3 {
        return None;
    }
    debug_assert!(end + 2 <= slice.len());
    #[cfg(target_arch = "x86_64")]
    {
        if slice.len() >= 16 && has_avx2_bmi1() {
            // SAFETY: `has_avx2_bmi1()` verified AVX2 + BMI1 + POPCNT support.
            return unsafe { find_fat_teddy3_avx2(slice, end, masks, verify) };
        }
    }
    find_fat_teddy3_scalar(slice, 0, end, masks, &mut verify)
}

#[inline(always)]
fn find_fat_teddy3_scalar<F>(
    slice: &[u8],
    mut i: usize,
    end: usize,
    masks: &FatTeddy3Masks,
    verify: &mut F,
) -> Option<(usize, usize)>
where
    F: FnMut(usize, u16) -> Option<usize>,
{
    while i < end {
        let b0 = slice[i];
        let b1 = slice[i + 1];
        let b2 = slice[i + 2];
        let (l0, h0) = ((b0 & 0x0f) as usize, (b0 >> 4) as usize);
        let (l1, h1) = ((b1 & 0x0f) as usize, (b1 >> 4) as usize);
        let (l2, h2) = ((b2 & 0x0f) as usize, (b2 >> 4) as usize);
        let lo_b = (masks.lo0[l0] & masks.hi0[h0])
            & (masks.lo1[l1] & masks.hi1[h1])
            & (masks.lo2[l2] & masks.hi2[h2]);
        let hi_b = (masks.lo0[16 + l0] & masks.hi0[16 + h0])
            & (masks.lo1[16 + l1] & masks.hi1[16 + h1])
            & (masks.lo2[16 + l2] & masks.hi2[16 + h2]);
        let cand = (lo_b as u16) | ((hi_b as u16) << 8);
        if cand != 0 {
            if let Some(len) = verify(i, cand) {
                return Some((i, len));
            }
        }
        i += 1;
    }
    None
}

/// 32B/iter (2x16B) 16-bucket AVX2 Fat Teddy: tests 16 buckets simultaneously
/// with zero `vperm2i128` crossings (each 128-bit lane shifts independently!).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,bmi1,popcnt")]
unsafe fn find_fat_teddy3_avx2<F>(
    slice: &[u8],
    end: usize,
    masks: &FatTeddy3Masks,
    mut verify: F,
) -> Option<(usize, usize)>
where
    F: FnMut(usize, u16) -> Option<usize>,
{
    use std::arch::x86_64::*;
    let lo0 = _mm256_loadu_si256(masks.lo0.as_ptr().cast::<__m256i>());
    let hi0 = _mm256_loadu_si256(masks.hi0.as_ptr().cast::<__m256i>());
    let lo1 = _mm256_loadu_si256(masks.lo1.as_ptr().cast::<__m256i>());
    let hi1 = _mm256_loadu_si256(masks.hi1.as_ptr().cast::<__m256i>());
    let lo2 = _mm256_loadu_si256(masks.lo2.as_ptr().cast::<__m256i>());
    let hi2 = _mm256_loadu_si256(masks.hi2.as_ptr().cast::<__m256i>());
    let mask_0f = _mm256_set1_epi8(0x0f);
    let zero = _mm256_setzero_si256();
    let ptr = slice.as_ptr();
    let slen = (end + 2).min(slice.len());
    let mut i = 0usize;
    let mut prev_m0 = zero;
    let mut prev_m1 = zero;
    let mut buf = [0u8; 32];

    while i + 32 <= slen {
        let va = _mm256_broadcastsi128_si256(_mm_loadu_si128(ptr.add(i).cast::<__m128i>()));
        let loa = _mm256_and_si256(va, mask_0f);
        let hia = _mm256_and_si256(_mm256_srli_epi16(va, 4), mask_0f);
        let m0a = _mm256_and_si256(_mm256_shuffle_epi8(lo0, loa), _mm256_shuffle_epi8(hi0, hia));
        let m1a = _mm256_and_si256(_mm256_shuffle_epi8(lo1, loa), _mm256_shuffle_epi8(hi1, hia));
        let m2a = _mm256_and_si256(_mm256_shuffle_epi8(lo2, loa), _mm256_shuffle_epi8(hi2, hia));
        let s0a = _mm256_alignr_epi8::<14>(m0a, prev_m0);
        let s1a = _mm256_alignr_epi8::<15>(m1a, prev_m1);
        let cand_a = _mm256_and_si256(_mm256_and_si256(s0a, s1a), m2a);

        let vb = _mm256_broadcastsi128_si256(_mm_loadu_si128(ptr.add(i + 16).cast::<__m128i>()));
        let lob = _mm256_and_si256(vb, mask_0f);
        let hib = _mm256_and_si256(_mm256_srli_epi16(vb, 4), mask_0f);
        let m0b = _mm256_and_si256(_mm256_shuffle_epi8(lo0, lob), _mm256_shuffle_epi8(hi0, hib));
        let m1b = _mm256_and_si256(_mm256_shuffle_epi8(lo1, lob), _mm256_shuffle_epi8(hi1, hib));
        let m2b = _mm256_and_si256(_mm256_shuffle_epi8(lo2, lob), _mm256_shuffle_epi8(hi2, hib));
        let s0b = _mm256_alignr_epi8::<14>(m0b, m0a);
        let s1b = _mm256_alignr_epi8::<15>(m1b, m1a);
        let cand_b = _mm256_and_si256(_mm256_and_si256(s0b, s1b), m2b);

        prev_m0 = m0b;
        prev_m1 = m1b;

        let both = _mm256_or_si256(cand_a, cand_b);
        if _mm256_testz_si256(both, both) == 0 {
            let ma_raw = !(_mm256_movemask_epi8(_mm256_cmpeq_epi8(cand_a, zero)) as u32);
            let mut ma = (ma_raw & 0xffff) | (ma_raw >> 16);
            if ma != 0 {
                _mm256_storeu_si256(buf.as_mut_ptr().cast::<__m256i>(), cand_a);
                while ma != 0 {
                    let j = ma.trailing_zeros() as usize;
                    let pos = i + j - 2;
                    if pos < end {
                        let bmask = (buf[j] as u16) | ((buf[16 + j] as u16) << 8);
                        if let Some(len) = verify(pos, bmask) {
                            return Some((pos, len));
                        }
                    }
                    ma &= ma - 1;
                }
            }
            let mb_raw = !(_mm256_movemask_epi8(_mm256_cmpeq_epi8(cand_b, zero)) as u32);
            let mut mb = (mb_raw & 0xffff) | (mb_raw >> 16);
            if mb != 0 {
                _mm256_storeu_si256(buf.as_mut_ptr().cast::<__m256i>(), cand_b);
                while mb != 0 {
                    let j = mb.trailing_zeros() as usize;
                    let pos = i + 16 + j - 2;
                    if pos < end {
                        let bmask = (buf[j] as u16) | ((buf[16 + j] as u16) << 8);
                        if let Some(len) = verify(pos, bmask) {
                            return Some((pos, len));
                        }
                    }
                    mb &= mb - 1;
                }
            }
        }
        i += 32;
    }

    if i + 16 <= slen {
        let va = _mm256_broadcastsi128_si256(_mm_loadu_si128(ptr.add(i).cast::<__m128i>()));
        let loa = _mm256_and_si256(va, mask_0f);
        let hia = _mm256_and_si256(_mm256_srli_epi16(va, 4), mask_0f);
        let m0a = _mm256_and_si256(_mm256_shuffle_epi8(lo0, loa), _mm256_shuffle_epi8(hi0, hia));
        let m1a = _mm256_and_si256(_mm256_shuffle_epi8(lo1, loa), _mm256_shuffle_epi8(hi1, hia));
        let m2a = _mm256_and_si256(_mm256_shuffle_epi8(lo2, loa), _mm256_shuffle_epi8(hi2, hia));
        let s0a = _mm256_alignr_epi8::<14>(m0a, prev_m0);
        let s1a = _mm256_alignr_epi8::<15>(m1a, prev_m1);
        let cand_a = _mm256_and_si256(_mm256_and_si256(s0a, s1a), m2a);
        if _mm256_testz_si256(cand_a, cand_a) == 0 {
            let ma_raw = !(_mm256_movemask_epi8(_mm256_cmpeq_epi8(cand_a, zero)) as u32);
            let mut ma = (ma_raw & 0xffff) | (ma_raw >> 16);
            _mm256_storeu_si256(buf.as_mut_ptr().cast::<__m256i>(), cand_a);
            while ma != 0 {
                let j = ma.trailing_zeros() as usize;
                let pos = i + j - 2;
                if pos < end {
                    let bmask = (buf[j] as u16) | ((buf[16 + j] as u16) << 8);
                    if let Some(len) = verify(pos, bmask) {
                        return Some((pos, len));
                    }
                }
                ma &= ma - 1;
            }
        }
        i += 16;
    }

    find_fat_teddy3_scalar(slice, i.saturating_sub(2), end, masks, &mut verify)
}

/// Scan `hay` with 2-byte Slim Teddy masks, calling `verify(pos, bucket_mask)`
/// in strictly ascending `pos` order for every candidate position `pos < end`.
/// Returns the first `Some((pos, len))` reported by `verify`.
#[inline]
pub fn find_teddy2<F>(
    hay: &[u8],
    end: usize,
    masks: &Teddy2Masks,
    mut verify: F,
) -> Option<(usize, usize)>
where
    F: FnMut(usize, u8) -> Option<usize>,
{
    if end == 0 || hay.len() < 2 {
        return None;
    }
    debug_assert!(end < hay.len());
    #[cfg(target_arch = "x86_64")]
    {
        if hay.len() >= 32 && has_avx2_bmi1() {
            // SAFETY: `has_avx2_bmi1()` verified AVX2 + BMI1 + POPCNT support.
            return unsafe { find_teddy2_avx2(hay, end, masks, verify) };
        }
        if end >= 16 && has_ssse3() {
            // SAFETY: `has_ssse3()` verified SSSE3 support.
            return unsafe { find_teddy2_ssse3(hay, 0, end, masks, verify) };
        }
    }
    find_teddy2_scalar(hay, 0, end, masks, &mut verify)
}

#[inline(always)]
fn find_teddy2_scalar<F>(
    hay: &[u8],
    mut i: usize,
    end: usize,
    masks: &Teddy2Masks,
    verify: &mut F,
) -> Option<(usize, usize)>
where
    F: FnMut(usize, u8) -> Option<usize>,
{
    while i < end {
        let b0 = hay[i];
        let b1 = hay[i + 1];
        let c0 = masks.lo0[(b0 & 0x0f) as usize] & masks.hi0[(b0 >> 4) as usize];
        let c1 = masks.lo1[(b1 & 0x0f) as usize] & masks.hi1[(b1 >> 4) as usize];
        let cand = c0 & c1;
        if cand != 0 {
            if let Some(len) = verify(i, cand) {
                return Some((i, len));
            }
        }
        i += 1;
    }
    None
}

/// Single-load 64B/iter AVX2 2-byte Slim Teddy using `vperm2i128` + `vpalignr`:
/// loads each haystack byte ONCE and shares nibble extraction across both masks.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,bmi1,popcnt")]
unsafe fn find_teddy2_avx2<F>(
    hay: &[u8],
    end: usize,
    masks: &Teddy2Masks,
    mut verify: F,
) -> Option<(usize, usize)>
where
    F: FnMut(usize, u8) -> Option<usize>,
{
    use std::arch::x86_64::*;
    let lo0 = _mm256_broadcastsi128_si256(_mm_loadu_si128(masks.lo0.as_ptr().cast::<__m128i>()));
    let hi0 = _mm256_broadcastsi128_si256(_mm_loadu_si128(masks.hi0.as_ptr().cast::<__m128i>()));
    let lo1 = _mm256_broadcastsi128_si256(_mm_loadu_si128(masks.lo1.as_ptr().cast::<__m128i>()));
    let hi1 = _mm256_broadcastsi128_si256(_mm_loadu_si128(masks.hi1.as_ptr().cast::<__m128i>()));
    let mask_0f = _mm256_set1_epi8(0x0f);
    let zero = _mm256_setzero_si256();
    let ptr = hay.as_ptr();
    let slen = (end + 1).min(hay.len());
    let mut i = 0usize;
    let mut prev_m0 = zero;
    let mut buf = [0u8; 32];

    while i + 64 <= slen {
        let va = _mm256_loadu_si256(ptr.add(i).cast::<__m256i>());
        let loa = _mm256_and_si256(va, mask_0f);
        let hia = _mm256_and_si256(_mm256_srli_epi16(va, 4), mask_0f);
        let m0a = _mm256_and_si256(_mm256_shuffle_epi8(lo0, loa), _mm256_shuffle_epi8(hi0, hia));
        let m1a = _mm256_and_si256(_mm256_shuffle_epi8(lo1, loa), _mm256_shuffle_epi8(hi1, hia));
        let b0a = _mm256_permute2x128_si256::<0x21>(prev_m0, m0a);
        let s0a = _mm256_alignr_epi8::<15>(m0a, b0a);
        let cand_a = _mm256_and_si256(s0a, m1a);

        let vb = _mm256_loadu_si256(ptr.add(i + 32).cast::<__m256i>());
        let lob = _mm256_and_si256(vb, mask_0f);
        let hib = _mm256_and_si256(_mm256_srli_epi16(vb, 4), mask_0f);
        let m0b = _mm256_and_si256(_mm256_shuffle_epi8(lo0, lob), _mm256_shuffle_epi8(hi0, hib));
        let m1b = _mm256_and_si256(_mm256_shuffle_epi8(lo1, lob), _mm256_shuffle_epi8(hi1, hib));
        let b0b = _mm256_permute2x128_si256::<0x21>(m0a, m0b);
        let s0b = _mm256_alignr_epi8::<15>(m0b, b0b);
        let cand_b = _mm256_and_si256(s0b, m1b);

        prev_m0 = m0b;

        let both = _mm256_or_si256(cand_a, cand_b);
        if _mm256_testz_si256(both, both) == 0 {
            let mut ma = !(_mm256_movemask_epi8(_mm256_cmpeq_epi8(cand_a, zero)) as u32);
            if ma != 0 {
                _mm256_storeu_si256(buf.as_mut_ptr().cast::<__m256i>(), cand_a);
                while ma != 0 {
                    let j = ma.trailing_zeros() as usize;
                    let pos = i + j - 1;
                    if pos < end {
                        if let Some(len) = verify(pos, buf[j]) {
                            return Some((pos, len));
                        }
                    }
                    ma &= ma - 1;
                }
            }
            let mut mb = !(_mm256_movemask_epi8(_mm256_cmpeq_epi8(cand_b, zero)) as u32);
            if mb != 0 {
                _mm256_storeu_si256(buf.as_mut_ptr().cast::<__m256i>(), cand_b);
                while mb != 0 {
                    let j = mb.trailing_zeros() as usize;
                    let pos = i + 32 + j - 1;
                    if pos < end {
                        if let Some(len) = verify(pos, buf[j]) {
                            return Some((pos, len));
                        }
                    }
                    mb &= mb - 1;
                }
            }
        }
        i += 64;
    }

    if i + 32 <= slen {
        let va = _mm256_loadu_si256(ptr.add(i).cast::<__m256i>());
        let loa = _mm256_and_si256(va, mask_0f);
        let hia = _mm256_and_si256(_mm256_srli_epi16(va, 4), mask_0f);
        let m0a = _mm256_and_si256(_mm256_shuffle_epi8(lo0, loa), _mm256_shuffle_epi8(hi0, hia));
        let m1a = _mm256_and_si256(_mm256_shuffle_epi8(lo1, loa), _mm256_shuffle_epi8(hi1, hia));
        let b0a = _mm256_permute2x128_si256::<0x21>(prev_m0, m0a);
        let s0a = _mm256_alignr_epi8::<15>(m0a, b0a);
        let cand_a = _mm256_and_si256(s0a, m1a);
        if _mm256_testz_si256(cand_a, cand_a) == 0 {
            let mut ma = !(_mm256_movemask_epi8(_mm256_cmpeq_epi8(cand_a, zero)) as u32);
            _mm256_storeu_si256(buf.as_mut_ptr().cast::<__m256i>(), cand_a);
            while ma != 0 {
                let j = ma.trailing_zeros() as usize;
                let pos = i + j - 1;
                if pos < end {
                    if let Some(len) = verify(pos, buf[j]) {
                        return Some((pos, len));
                    }
                }
                ma &= ma - 1;
            }
        }
        i += 32;
    }

    find_teddy2_ssse3(hay, i.saturating_sub(1), end, masks, verify)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "ssse3")]
unsafe fn find_teddy2_ssse3<F>(
    hay: &[u8],
    mut i: usize,
    end: usize,
    masks: &Teddy2Masks,
    mut verify: F,
) -> Option<(usize, usize)>
where
    F: FnMut(usize, u8) -> Option<usize>,
{
    use std::arch::x86_64::*;
    let lo0 = _mm_loadu_si128(masks.lo0.as_ptr().cast::<__m128i>());
    let hi0 = _mm_loadu_si128(masks.hi0.as_ptr().cast::<__m128i>());
    let lo1 = _mm_loadu_si128(masks.lo1.as_ptr().cast::<__m128i>());
    let hi1 = _mm_loadu_si128(masks.hi1.as_ptr().cast::<__m128i>());
    let mask_0f = _mm_set1_epi8(0x0f);
    let zero = _mm_setzero_si128();
    let ptr = hay.as_ptr();
    let mut buf = [0u8; 16];

    while i + 16 <= end {
        let v0 = _mm_loadu_si128(ptr.add(i).cast::<__m128i>());
        let v1 = _mm_loadu_si128(ptr.add(i + 1).cast::<__m128i>());
        let c0 = _mm_and_si128(
            _mm_shuffle_epi8(lo0, _mm_and_si128(v0, mask_0f)),
            _mm_shuffle_epi8(hi0, _mm_and_si128(_mm_srli_epi16(v0, 4), mask_0f)),
        );
        let c1 = _mm_and_si128(
            _mm_shuffle_epi8(lo1, _mm_and_si128(v1, mask_0f)),
            _mm_shuffle_epi8(hi1, _mm_and_si128(_mm_srli_epi16(v1, 4), mask_0f)),
        );
        let cand = _mm_and_si128(c0, c1);
        let mut ma = (!(_mm_movemask_epi8(_mm_cmpeq_epi8(cand, zero)) as u32)) & 0xffff;
        if ma != 0 {
            _mm_storeu_si128(buf.as_mut_ptr().cast::<__m128i>(), cand);
            while ma != 0 {
                let j = ma.trailing_zeros() as usize;
                if let Some(len) = verify(i + j, buf[j]) {
                    return Some((i + j, len));
                }
                ma &= ma - 1;
            }
        }
        i += 16;
    }

    find_teddy2_scalar(hay, i, end, masks, &mut verify)
}

// ────────────────────────────────────────────────────────────────────────────
// ClassFactor SIMD matchers (`ClassAtom`, bitmask factor, 2-anchor factor)
// ────────────────────────────────────────────────────────────────────────────

/// Compact compiled byte-class matcher used by `ClassFactor`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ClassAtom {
    Byte(u8),
    Range(u8, u8),
    Nibble(NibbleLut),
    Ranges(u8, [(u8, u8); MAX_RANGES]),
}

impl ClassAtom {
    pub fn from_ranges(ranges: &[(u8, u8)]) -> ClassAtom {
        debug_assert!(!ranges.is_empty() && ranges.len() <= MAX_RANGES);
        if ranges.len() == 1 {
            let (lo, hi) = ranges[0];
            if lo == hi {
                return ClassAtom::Byte(lo);
            }
            return ClassAtom::Range(lo, hi);
        }
        if let Some(lut) = NibbleLut::try_from_ranges(ranges) {
            return ClassAtom::Nibble(lut);
        }
        let mut arr = [(0u8, 0u8); MAX_RANGES];
        arr[..ranges.len()].copy_from_slice(ranges);
        ClassAtom::Ranges(ranges.len() as u8, arr)
    }

    #[inline(always)]
    pub fn contains(&self, b: u8) -> bool {
        match *self {
            ClassAtom::Byte(x) => b == x,
            ClassAtom::Range(lo, hi) => lo <= b && b <= hi,
            ClassAtom::Nibble(ref lut) => lut.contains_byte(b),
            ClassAtom::Ranges(n, ref r) => in_ranges(b, &r[..n as usize]),
        }
    }

    #[inline]
    pub fn find_run(&self, hay: &[u8], k: usize) -> Option<usize> {
        match *self {
            ClassAtom::Byte(b) => {
                if k == 1 {
                    first_in_bytes(hay, 1, [b, 0, 0])
                } else {
                    find_run_in_ranges(hay, &[(b, b)], k)
                }
            }
            ClassAtom::Range(lo, hi) => find_run_in_ranges(hay, &[(lo, hi)], k),
            ClassAtom::Nibble(ref lut) => find_run_in_nibble_lut(hay, lut, k),
            ClassAtom::Ranges(n, ref r) => find_run_in_ranges(hay, &r[..n as usize], k),
        }
    }
}

/// Find the first offset in `hay` matching a multi-class factor of length
/// `len` (`2 <= len <= 32`) described by `classes` (at most 4 distinct atoms,
/// with `classes[0]` chosen as the narrowest/lead class) and `segments`
/// `(class_idx, start_off, run_len)` covering `0..len`.
#[inline]
pub fn find_bitmask_factor(
    hay: &[u8],
    len: usize,
    classes: &[ClassAtom],
    segments: &[(u8, u8, u8)],
) -> Option<usize> {
    debug_assert!((2..=32).contains(&len));
    debug_assert!(!classes.is_empty() && classes.len() <= 4);
    debug_assert!(!segments.is_empty());
    if hay.len() < len {
        return None;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if hay.len() >= 32 && has_avx2_bmi1() {
            // SAFETY: `has_avx2_bmi1()` verified AVX2 + BMI1 + POPCNT support.
            return unsafe { find_bitmask_factor_avx2(hay, len, classes, segments) };
        }
    }
    find_bitmask_factor_scalar(hay, 0, len, classes, segments)
}

#[inline(always)]
fn find_bitmask_factor_scalar(
    hay: &[u8],
    start: usize,
    len: usize,
    classes: &[ClassAtom],
    segments: &[(u8, u8, u8)],
) -> Option<usize> {
    if hay.len() < len {
        return None;
    }
    let last = hay.len() - len + 1;
    let mut pos = start;
    'outer: while pos < last {
        for &(ci, off, run) in segments {
            let atom = &classes[ci as usize];
            let base = pos + off as usize;
            for j in 0..run as usize {
                if !atom.contains(hay[base + j]) {
                    pos += 1;
                    continue 'outer;
                }
            }
        }
        return Some(pos);
    }
    None
}

#[cfg(target_arch = "x86_64")]
enum AvxAtom {
    Byte(std::arch::x86_64::__m256i),
    Range {
        bias: std::arch::x86_64::__m256i,
        limit: std::arch::x86_64::__m256i,
    },
    All,
    Nibble {
        lo: std::arch::x86_64::__m256i,
        hi: std::arch::x86_64::__m256i,
    },
    Ranges {
        n: usize,
        bias: [std::arch::x86_64::__m256i; MAX_RANGES],
        limit: [std::arch::x86_64::__m256i; MAX_RANGES],
    },
}

#[cfg(target_arch = "x86_64")]
impl AvxAtom {
    #[target_feature(enable = "avx2")]
    unsafe fn from_atom(atom: &ClassAtom) -> AvxAtom {
        use std::arch::x86_64::*;
        match *atom {
            ClassAtom::Byte(b) => AvxAtom::Byte(_mm256_set1_epi8(b as i8)),
            ClassAtom::Range(0, 255) => AvxAtom::All,
            ClassAtom::Range(lo, hi) => {
                let (b, l) = range_bias_limit(lo, hi);
                AvxAtom::Range {
                    bias: _mm256_set1_epi8(b),
                    limit: _mm256_set1_epi8(l),
                }
            }
            ClassAtom::Nibble(ref lut) => AvxAtom::Nibble {
                lo: _mm256_broadcastsi128_si256(_mm_loadu_si128(lut.lo.as_ptr().cast::<__m128i>())),
                hi: _mm256_broadcastsi128_si256(_mm_loadu_si128(lut.hi.as_ptr().cast::<__m128i>())),
            },
            ClassAtom::Ranges(n, ref r) => {
                let mut bias = [_mm256_setzero_si256(); MAX_RANGES];
                let mut limit = [_mm256_setzero_si256(); MAX_RANGES];
                for k in 0..n as usize {
                    if r[k].0 == 0 && r[k].1 == 255 {
                        return AvxAtom::All;
                    }
                    let (b, l) = range_bias_limit(r[k].0, r[k].1);
                    bias[k] = _mm256_set1_epi8(b);
                    limit[k] = _mm256_set1_epi8(l);
                }
                AvxAtom::Ranges {
                    n: n as usize,
                    bias,
                    limit,
                }
            }
        }
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn mask(
        &self,
        v: std::arch::x86_64::__m256i,
        mask_0f: std::arch::x86_64::__m256i,
        zero: std::arch::x86_64::__m256i,
    ) -> u32 {
        use std::arch::x86_64::*;
        match *self {
            AvxAtom::Byte(b) => _mm256_movemask_epi8(_mm256_cmpeq_epi8(v, b)) as u32,
            AvxAtom::Range { bias, limit } => {
                _mm256_movemask_epi8(_mm256_cmpgt_epi8(limit, _mm256_sub_epi8(v, bias))) as u32
            }
            AvxAtom::All => u32::MAX,
            AvxAtom::Nibble { lo, hi } => {
                let m = _mm256_and_si256(
                    _mm256_shuffle_epi8(lo, _mm256_and_si256(v, mask_0f)),
                    _mm256_shuffle_epi8(hi, _mm256_and_si256(_mm256_srli_epi16(v, 4), mask_0f)),
                );
                !(_mm256_movemask_epi8(_mm256_cmpeq_epi8(m, zero)) as u32)
            }
            AvxAtom::Ranges { n, ref bias, ref limit } => {
                let mut acc = _mm256_cmpgt_epi8(limit[0], _mm256_sub_epi8(v, bias[0]));
                for k in 1..n {
                    acc = _mm256_or_si256(
                        acc,
                        _mm256_cmpgt_epi8(limit[k], _mm256_sub_epi8(v, bias[k])),
                    );
                }
                _mm256_movemask_epi8(acc) as u32
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
trait AvxMaskFast {
    unsafe fn mask(&self, v: std::arch::x86_64::__m256i) -> u32;
}

#[cfg(target_arch = "x86_64")]
struct FastByte(std::arch::x86_64::__m256i);

#[cfg(target_arch = "x86_64")]
impl AvxMaskFast for FastByte {
    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn mask(&self, v: std::arch::x86_64::__m256i) -> u32 {
        use std::arch::x86_64::*;
        _mm256_movemask_epi8(_mm256_cmpeq_epi8(v, self.0)) as u32
    }
}

#[cfg(target_arch = "x86_64")]
struct FastRange {
    bias: std::arch::x86_64::__m256i,
    limit: std::arch::x86_64::__m256i,
}

#[cfg(target_arch = "x86_64")]
impl AvxMaskFast for FastRange {
    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn mask(&self, v: std::arch::x86_64::__m256i) -> u32 {
        use std::arch::x86_64::*;
        _mm256_movemask_epi8(_mm256_cmpgt_epi8(self.limit, _mm256_sub_epi8(v, self.bias))) as u32
    }
}

#[cfg(target_arch = "x86_64")]
struct FastNibble {
    lo: std::arch::x86_64::__m256i,
    hi: std::arch::x86_64::__m256i,
    mask_0f: std::arch::x86_64::__m256i,
    zero: std::arch::x86_64::__m256i,
}

#[cfg(target_arch = "x86_64")]
impl AvxMaskFast for FastNibble {
    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn mask(&self, v: std::arch::x86_64::__m256i) -> u32 {
        use std::arch::x86_64::*;
        let m = _mm256_and_si256(
            _mm256_shuffle_epi8(self.lo, _mm256_and_si256(v, self.mask_0f)),
            _mm256_shuffle_epi8(
                self.hi,
                _mm256_and_si256(_mm256_srli_epi16(v, 4), self.mask_0f),
            ),
        );
        !(_mm256_movemask_epi8(_mm256_cmpeq_epi8(m, self.zero)) as u32)
    }
}

/// Monomorphized 64B/iter AVX2 kernel for 2-class 2-segment factors
/// (e.g. `[A-Z][A-Z0-9_]{10}`, `[a-z]+[0-9]{4}`): zero enum dispatch inside
/// the inner loop, all SIMD constants hoisted into YMM registers, branchless
/// 64-bit run-doubling, and lazy boundary reload.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,bmi1,popcnt")]
unsafe fn find_bitmask_2x2_fast<A0: AvxMaskFast, A1: AvxMaskFast>(
    hay: &[u8],
    len: usize,
    classes: &[ClassAtom],
    segments: &[(u8, u8, u8)],
    a0: A0,
    a1: A1,
) -> Option<usize> {
    use std::arch::x86_64::*;
    let (c0, off0, run0) = (segments[0].0 as usize, segments[0].1 as usize, segments[0].2 as usize);
    let (c1, off1, run1) = (segments[1].0 as usize, segments[1].1 as usize, segments[1].2 as usize);
    let s0_shifts = run_shifts(run0);
    let s1_shifts = run_shifts(run1);
    let lead_off = if c0 == 0 { off0 } else { off1 };
    let valid_cur_mask: u64 = if len == 1 {
        u64::MAX
    } else {
        (1u64 << (65 - len)).wrapping_sub(1)
    };
    let ptr = hay.as_ptr();
    let hlen = hay.len();
    let mut i = 0usize;
    let mut p0_hi = 0u32;
    let mut p1_hi = 0u32;
    let mut p1_valid = true;

    while i + 64 <= hlen {
        let v0 = _mm256_loadu_si256(ptr.add(i).cast::<__m256i>());
        let v1 = _mm256_loadu_si256(ptr.add(i + 32).cast::<__m256i>());
        let m0a = a0.mask(v0);
        let m0b = a0.mask(v1);
        let cur0_64 = (m0a as u64) | ((m0b as u64) << 32);
        if (cur0_64 | (p0_hi as u64)) == 0 {
            p0_hi = 0;
            p1_valid = false;
            i += 64;
            continue;
        }
        let m1a = a1.mask(v0);
        let m1b = a1.mask(v1);

        // Check boundary `i-32..i` only if lead class can place a match there.
        if i >= 32 && (p0_hi != 0 || (lead_off > 0 && m0a != 0)) {
            if !p1_valid {
                let vp = _mm256_loadu_si256(ptr.add(i - 32).cast::<__m256i>());
                p1_hi = a1.mask(vp);
            }
            let wb = [
                (p0_hi as u64) | ((m0a as u64) << 32),
                (p1_hi as u64) | ((m1a as u64) << 32),
            ];
            let sb0 = if run0 == 1 { wb[c0] } else { apply_run_shifts(wb[c0], s0_shifts) };
            let sb1 = if run1 == 1 { wb[c1] } else { apply_run_shifts(wb[c1], s1_shifts) };
            let acc_b = ((sb0 >> off0) & (sb1 >> off1)) & 0xffff_ffff;
            if acc_b != 0 {
                return Some(i + acc_b.trailing_zeros() as usize - 32);
            }
        }

        // Check full 64-byte interior `i..i+64` for positions `pos <= 64 - len`.
        let wc = [cur0_64, (m1a as u64) | ((m1b as u64) << 32)];
        let sc0 = if run0 == 1 { wc[c0] } else { apply_run_shifts(wc[c0], s0_shifts) };
        let sc1 = if run1 == 1 { wc[c1] } else { apply_run_shifts(wc[c1], s1_shifts) };
        let acc_c = ((sc0 >> off0) & (sc1 >> off1)) & valid_cur_mask;
        if acc_c != 0 {
            return Some(i + acc_c.trailing_zeros() as usize);
        }

        p0_hi = m0b;
        p1_hi = m1b;
        p1_valid = true;
        i += 64;
    }

    let tail_start = i.saturating_sub(len - 1);
    find_bitmask_factor_scalar(hay, tail_start, len, classes, segments)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,bmi1,popcnt")]
unsafe fn find_bitmask_factor_avx2(
    hay: &[u8],
    len: usize,
    classes: &[ClassAtom],
    segments: &[(u8, u8, u8)],
) -> Option<usize> {
    use std::arch::x86_64::*;
    let ncls = classes.len();
    let mask_0f = _mm256_set1_epi8(0x0f);
    let zero = _mm256_setzero_si256();
    let compiled: [AvxAtom; 4] = [
        AvxAtom::from_atom(&classes[0]),
        if ncls > 1 { AvxAtom::from_atom(&classes[1]) } else { AvxAtom::All },
        if ncls > 2 { AvxAtom::from_atom(&classes[2]) } else { AvxAtom::All },
        if ncls > 3 { AvxAtom::from_atom(&classes[3]) } else { AvxAtom::All },
    ];
    let ptr = hay.as_ptr();
    let hlen = hay.len();

    // Monomorphized 64B/iter fast dispatch for 2-class 2-segment factors with
    // zero enum branches in the inner loop (covers `[A-Z][A-Z0-9_]{k}`, etc.).
    if ncls == 2 && segments.len() == 2 && hlen >= 64 {
        macro_rules! run_fast {
            ($a0:expr, $a1:expr) => {
                return find_bitmask_2x2_fast(hay, len, classes, segments, $a0, $a1)
            };
        }
        match (&compiled[0], &compiled[1]) {
            (AvxAtom::Range { bias: b0, limit: l0 }, AvxAtom::Nibble { lo: lo1, hi: hi1 }) => run_fast!(
                FastRange { bias: *b0, limit: *l0 },
                FastNibble { lo: *lo1, hi: *hi1, mask_0f, zero }
            ),
            (AvxAtom::Range { bias: b0, limit: l0 }, AvxAtom::Range { bias: b1, limit: l1 }) => run_fast!(
                FastRange { bias: *b0, limit: *l0 },
                FastRange { bias: *b1, limit: *l1 }
            ),
            (AvxAtom::Nibble { lo: lo0, hi: hi0 }, AvxAtom::Nibble { lo: lo1, hi: hi1 }) => run_fast!(
                FastNibble { lo: *lo0, hi: *hi0, mask_0f, zero },
                FastNibble { lo: *lo1, hi: *hi1, mask_0f, zero }
            ),
            (AvxAtom::Nibble { lo: lo0, hi: hi0 }, AvxAtom::Range { bias: b1, limit: l1 }) => run_fast!(
                FastNibble { lo: *lo0, hi: *hi0, mask_0f, zero },
                FastRange { bias: *b1, limit: *l1 }
            ),
            (AvxAtom::Byte(b0), AvxAtom::Range { bias: b1, limit: l1 }) => run_fast!(
                FastByte(*b0),
                FastRange { bias: *b1, limit: *l1 }
            ),
            (AvxAtom::Byte(b0), AvxAtom::Nibble { lo: lo1, hi: hi1 }) => run_fast!(
                FastByte(*b0),
                FastNibble { lo: *lo1, hi: *hi1, mask_0f, zero }
            ),
            (AvxAtom::Range { bias: b0, limit: l0 }, AvxAtom::Byte(b1)) => run_fast!(
                FastRange { bias: *b0, limit: *l0 },
                FastByte(*b1)
            ),
            (AvxAtom::Nibble { lo: lo0, hi: hi0 }, AvxAtom::Byte(b1)) => run_fast!(
                FastNibble { lo: *lo0, hi: *hi0, mask_0f, zero },
                FastByte(*b1)
            ),
            (AvxAtom::Byte(b0), AvxAtom::Byte(b1)) => run_fast!(FastByte(*b0), FastByte(*b1)),
            _ => {}
        }
    }

    let mut prev = [0u32; 4];
    let mut prev_valid = true;
    let mut i = 0usize;

    // Fallback 32B/iter specialized loop for 2-class 2-segment factors (short hay or Ranges atom).
    if ncls == 2 && segments.len() == 2 {
        let (c0, off0, run0) = (segments[0].0 as usize, segments[0].1 as usize, segments[0].2 as usize);
        let (c1, off1, run1) = (segments[1].0 as usize, segments[1].1 as usize, segments[1].2 as usize);
        let mut p0 = 0u32;
        let mut p1 = 0u32;
        let mut p1_valid = true;
        while i + 32 <= hlen {
            let v = _mm256_loadu_si256(ptr.add(i).cast::<__m256i>());
            let cur0 = compiled[0].mask(v, mask_0f, zero);
            if (cur0 | p0) == 0 {
                p0 = 0;
                p1_valid = false;
                i += 32;
                continue;
            }
            if !p1_valid && i >= 32 {
                let vp = _mm256_loadu_si256(ptr.add(i - 32).cast::<__m256i>());
                p1 = compiled[1].mask(vp, mask_0f, zero);
                p1_valid = true;
            }
            let cur1 = compiled[1].mask(v, mask_0f, zero);
            let w = [
                (p0 as u64) | ((cur0 as u64) << 32),
                (p1 as u64) | ((cur1 as u64) << 32),
            ];
            let s0 = if run0 == 1 { w[c0] } else { run_mask_u64(w[c0], run0) };
            let s1 = if run1 == 1 { w[c1] } else { run_mask_u64(w[c1], run1) };
            let acc = (s0 >> off0) & (s1 >> off1);
            if acc != 0 {
                return Some(i + acc.trailing_zeros() as usize - 32);
            }
            p0 = cur0;
            p1 = cur1;
            i += 32;
        }
        let tail_start = i.saturating_sub(len - 1);
        return find_bitmask_factor_scalar(hay, tail_start, len, classes, segments);
    }

    while i + 32 <= hlen {
        let v = _mm256_loadu_si256(ptr.add(i).cast::<__m256i>());
        let cur0 = compiled[0].mask(v, mask_0f, zero);
        if (cur0 | prev[0]) == 0 {
            prev[0] = 0;
            prev_valid = false;
            i += 32;
            continue;
        }
        if !prev_valid && i >= 32 {
            let vp = _mm256_loadu_si256(ptr.add(i - 32).cast::<__m256i>());
            for c in 1..ncls {
                prev[c] = compiled[c].mask(vp, mask_0f, zero);
            }
            prev_valid = true;
        }
        let mut cur = [0u32; 4];
        cur[0] = cur0;
        for c in 1..ncls {
            cur[c] = compiled[c].mask(v, mask_0f, zero);
        }
        let mut w = [0u64; 4];
        for c in 0..ncls {
            w[c] = (prev[c] as u64) | ((cur[c] as u64) << 32);
        }
        let mut acc = u64::MAX;
        for &(ci, off, run) in segments {
            let wc = w[ci as usize];
            let seg = if run == 1 {
                wc
            } else {
                run_mask_u64(wc, run as usize)
            };
            acc &= seg >> (off as usize);
            if acc == 0 {
                break;
            }
        }
        if acc != 0 {
            return Some(i + acc.trailing_zeros() as usize - 32);
        }
        prev = cur;
        i += 32;
    }

    let tail_start = i.saturating_sub(len - 1);
    find_bitmask_factor_scalar(hay, tail_start, len, classes, segments)
}

/// Find the first offset `pos` (`0 <= pos <= hay.len() - len`) where exact
/// anchor bytes `hay[pos + a1] == b1` and `hay[pos + a2] == b2` and
/// `verify(pos)` returns true.
#[inline]
pub fn find_anchored_factor<F>(
    hay: &[u8],
    len: usize,
    a1: usize,
    b1: u8,
    a2: usize,
    b2: u8,
    mut verify: F,
) -> Option<usize>
where
    F: FnMut(usize) -> bool,
{
    debug_assert!(len >= 2 && a1 < len && a2 < len);
    if hay.len() < len {
        return None;
    }
    let end = hay.len() - len + 1;
    #[cfg(target_arch = "x86_64")]
    {
        if end >= 16 {
            // Inline 16-candidate SSE2 head probe so near hits pay zero call overhead.
            // SAFETY: SSE2 is baseline; `15 + max(a1, a2) <= hay.len() - 1`.
            unsafe {
                use std::arch::x86_64::*;
                let ptr = hay.as_ptr();
                let v1 = _mm_loadu_si128(ptr.add(a1).cast::<__m128i>());
                let v2 = _mm_loadu_si128(ptr.add(a2).cast::<__m128i>());
                let h = _mm_and_si128(
                    _mm_cmpeq_epi8(v1, _mm_set1_epi8(b1 as i8)),
                    _mm_cmpeq_epi8(v2, _mm_set1_epi8(b2 as i8)),
                );
                let mut m = _mm_movemask_epi8(h) as u32;
                while m != 0 {
                    let j = m.trailing_zeros() as usize;
                    if verify(j) {
                        return Some(j);
                    }
                    m &= m - 1;
                }
            }
            if end >= 48 && has_avx2() {
                // SAFETY: `has_avx2()` verified AVX2 support.
                return unsafe { find_anchored_factor_avx2(hay, 16, end, a1, b1, a2, b2, verify) };
            }
            // SAFETY: SSE2 is baseline.
            return unsafe { find_anchored_factor_sse2(hay, 16, end, a1, b1, a2, b2, verify) };
        }
    }
    find_anchored_factor_scalar(hay, 0, end, a1, b1, a2, b2, &mut verify)
}

#[inline(always)]
fn find_anchored_factor_scalar<F>(
    hay: &[u8],
    mut i: usize,
    end: usize,
    a1: usize,
    b1: u8,
    a2: usize,
    b2: u8,
    verify: &mut F,
) -> Option<usize>
where
    F: FnMut(usize) -> bool,
{
    while i < end {
        if hay[i + a1] == b1 && hay[i + a2] == b2 && verify(i) {
            return Some(i);
        }
        i += 1;
    }
    None
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn find_anchored_factor_avx2<F>(
    hay: &[u8],
    mut i: usize,
    end: usize,
    a1: usize,
    b1: u8,
    a2: usize,
    b2: u8,
    mut verify: F,
) -> Option<usize>
where
    F: FnMut(usize) -> bool,
{
    use std::arch::x86_64::*;
    let vb1 = _mm256_set1_epi8(b1 as i8);
    let vb2 = _mm256_set1_epi8(b2 as i8);
    let ptr = hay.as_ptr();

    while i + 64 <= end {
        let h0 = _mm256_and_si256(
            _mm256_cmpeq_epi8(_mm256_loadu_si256(ptr.add(i + a1).cast::<__m256i>()), vb1),
            _mm256_cmpeq_epi8(_mm256_loadu_si256(ptr.add(i + a2).cast::<__m256i>()), vb2),
        );
        let h1 = _mm256_and_si256(
            _mm256_cmpeq_epi8(_mm256_loadu_si256(ptr.add(i + 32 + a1).cast::<__m256i>()), vb1),
            _mm256_cmpeq_epi8(_mm256_loadu_si256(ptr.add(i + 32 + a2).cast::<__m256i>()), vb2),
        );
        let both = _mm256_or_si256(h0, h1);
        if _mm256_testz_si256(both, both) == 0 {
            let mut m0 = _mm256_movemask_epi8(h0) as u32;
            while m0 != 0 {
                let pos = i + m0.trailing_zeros() as usize;
                if verify(pos) {
                    return Some(pos);
                }
                m0 &= m0 - 1;
            }
            let mut m1 = _mm256_movemask_epi8(h1) as u32;
            while m1 != 0 {
                let pos = i + 32 + m1.trailing_zeros() as usize;
                if verify(pos) {
                    return Some(pos);
                }
                m1 &= m1 - 1;
            }
        }
        i += 64;
    }
    if i + 32 <= end {
        let h0 = _mm256_and_si256(
            _mm256_cmpeq_epi8(_mm256_loadu_si256(ptr.add(i + a1).cast::<__m256i>()), vb1),
            _mm256_cmpeq_epi8(_mm256_loadu_si256(ptr.add(i + a2).cast::<__m256i>()), vb2),
        );
        if _mm256_testz_si256(h0, h0) == 0 {
            let mut m0 = _mm256_movemask_epi8(h0) as u32;
            while m0 != 0 {
                let pos = i + m0.trailing_zeros() as usize;
                if verify(pos) {
                    return Some(pos);
                }
                m0 &= m0 - 1;
            }
        }
        i += 32;
    }
    find_anchored_factor_sse2(hay, i, end, a1, b1, a2, b2, verify)
}

#[cfg(target_arch = "x86_64")]
#[inline]
unsafe fn find_anchored_factor_sse2<F>(
    hay: &[u8],
    mut i: usize,
    end: usize,
    a1: usize,
    b1: u8,
    a2: usize,
    b2: u8,
    mut verify: F,
) -> Option<usize>
where
    F: FnMut(usize) -> bool,
{
    use std::arch::x86_64::*;
    let vb1 = _mm_set1_epi8(b1 as i8);
    let vb2 = _mm_set1_epi8(b2 as i8);
    let ptr = hay.as_ptr();
    while i + 16 <= end {
        let h0 = _mm_and_si128(
            _mm_cmpeq_epi8(_mm_loadu_si128(ptr.add(i + a1).cast::<__m128i>()), vb1),
            _mm_cmpeq_epi8(_mm_loadu_si128(ptr.add(i + a2).cast::<__m128i>()), vb2),
        );
        let mut m0 = _mm_movemask_epi8(h0) as u32;
        while m0 != 0 {
            let pos = i + m0.trailing_zeros() as usize;
            if verify(pos) {
                return Some(pos);
            }
            m0 &= m0 - 1;
        }
        i += 16;
    }
    find_anchored_factor_scalar(hay, i, end, a1, b1, a2, b2, &mut verify)
}

// ────────────────────────────────────────────────────────────────────────────
// JSON escape scanner (`< 0x20`, `"`, or `\`)
// ────────────────────────────────────────────────────────────────────────────

/// First offset in `bytes` that needs escaping in a JSON string (`b < 0x20`,
/// `b == b'"'`, or `b == b'\\'`).
#[inline]
pub fn first_json_escape(bytes: &[u8]) -> Option<usize> {
    #[cfg(target_arch = "x86_64")]
    {
        if bytes.len() >= 32 && has_avx2() {
            // SAFETY: `has_avx2()` verified AVX2 support.
            return unsafe { first_json_escape_avx2(bytes) };
        }
        if bytes.len() >= 16 {
            // SAFETY: SSE2 is part of the x86_64 baseline.
            return unsafe { first_json_escape_sse2(bytes) };
        }
    }
    bytes
        .iter()
        .position(|&b| b < 0x20 || b == b'"' || b == b'\\')
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn first_json_escape_avx2(bytes: &[u8]) -> Option<usize> {
    use std::arch::x86_64::*;
    let (ctrl_bias, ctrl_lim) = range_bias_limit(0x00, 0x1f);
    let v_bias = _mm256_set1_epi8(ctrl_bias);
    let v_lim = _mm256_set1_epi8(ctrl_lim);
    let v_quote = _mm256_set1_epi8(b'"' as i8);
    let v_slash = _mm256_set1_epi8(b'\\' as i8);
    let ptr = bytes.as_ptr();
    let len = bytes.len();
    let mut i = 0usize;
    while i + 32 <= len {
        let v = _mm256_loadu_si256(ptr.add(i).cast::<__m256i>());
        let ctrl = _mm256_cmpgt_epi8(v_lim, _mm256_sub_epi8(v, v_bias));
        let q = _mm256_cmpeq_epi8(v, v_quote);
        let s = _mm256_cmpeq_epi8(v, v_slash);
        let hit = _mm256_or_si256(ctrl, _mm256_or_si256(q, s));
        let m = _mm256_movemask_epi8(hit) as u32;
        if m != 0 {
            return Some(i + m.trailing_zeros() as usize);
        }
        i += 32;
    }
    first_json_escape_sse2(&bytes[i..]).map(|j| i + j)
}

#[cfg(target_arch = "x86_64")]
#[inline]
unsafe fn first_json_escape_sse2(bytes: &[u8]) -> Option<usize> {
    use std::arch::x86_64::*;
    let (ctrl_bias, ctrl_lim) = range_bias_limit(0x00, 0x1f);
    let v_bias = _mm_set1_epi8(ctrl_bias);
    let v_lim = _mm_set1_epi8(ctrl_lim);
    let v_quote = _mm_set1_epi8(b'"' as i8);
    let v_slash = _mm_set1_epi8(b'\\' as i8);
    let ptr = bytes.as_ptr();
    let len = bytes.len();
    let mut i = 0usize;
    while i + 16 <= len {
        let v = _mm_loadu_si128(ptr.add(i).cast::<__m128i>());
        let ctrl = _mm_cmpgt_epi8(v_lim, _mm_sub_epi8(v, v_bias));
        let q = _mm_cmpeq_epi8(v, v_quote);
        let s = _mm_cmpeq_epi8(v, v_slash);
        let hit = _mm_or_si128(ctrl, _mm_or_si128(q, s));
        let m = _mm_movemask_epi8(hit) as u32;
        if m != 0 {
            return Some(i + m.trailing_zeros() as usize);
        }
        i += 16;
    }
    bytes[i..]
        .iter()
        .position(|&b| b < 0x20 || b == b'"' || b == b'\\')
        .map(|j| i + j)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn biased_range_matches_scalar_for_all_endpoints() {
        let all: Vec<u8> = (0..=255u8).collect();
        for &(lo, hi) in &[
            (0u8, 0u8),
            (0, 1),
            (0, 127),
            (0, 128),
            (0, 254),
            (0, 255),
            (b'0', b'9'),
            (b'A', b'Z'),
            (127, 128),
            (128, 255),
            (200, 255),
            (255, 255),
        ] {
            let mut hay = vec![lo.wrapping_sub(1); 100];
            hay[73] = lo;
            assert_eq!(first_in_range(&hay, lo, hi), if lo == 0 && hi == 255 { Some(0) } else { Some(73) });
            hay[73] = hi;
            assert_eq!(first_in_range(&hay, lo, hi), if lo == 0 && hi == 255 { Some(0) } else { Some(73) });
            assert_eq!(
                first_in_range(&all, lo, hi),
                all.iter().position(|&b| lo <= b && b <= hi)
            );
        }
    }

    #[test]
    fn nibble_lut_is_exact_on_standard_classes() {
        let classes: &[&[(u8, u8)]] = &[
            &[(b'0', b'9')],
            &[(b'A', b'Z'), (b'a', b'z'), (b'_', b'_')],
            &[(b'0', b'9'), (b'A', b'Z'), (b'_', b'_'), (b'a', b'z')],
            &[(b'0', b'9'), (b'A', b'F'), (b'a', b'f')],
            &[(b'\t', b'\r'), (b' ', b' ')],
        ];
        for &ranges in classes {
            let lut = NibbleLut::try_from_ranges(ranges).expect("standard class fits in NibbleLut");
            for b in 0..=255u8 {
                assert_eq!(lut.contains_byte(b), in_ranges(b, ranges), "byte {b:#x}");
            }
            for pos in [0usize, 1, 15, 16, 31, 32, 63, 64, 95, 129] {
                let mut hay = vec![0x01u8; pos + 70];
                hay[pos] = ranges[0].0;
                assert_eq!(first_in_nibble_lut(&hay, &lut), Some(pos));
            }
        }
    }

    #[test]
    fn count_byte_matches_scalar_across_block_boundaries() {
        for &len in &[0usize, 1, 15, 16, 31, 32, 63, 64, 127, 128, 129, 4096, 32640, 32641, 70000] {
            let mut hay = vec![b'a'; len];
            for i in (0..len).step_by(7) {
                hay[i] = b'\n';
            }
            let expected = hay.iter().filter(|&&b| b == b'\n').count() as u64;
            assert_eq!(count_byte(b'\n', &hay), expected, "len={len}");
            // Also test all-matching buffer (triggers 255-iter overflow boundary!)
            let all_nl = vec![b'\n'; len];
            assert_eq!(count_byte(b'\n', &all_nl), len as u64, "all_nl len={len}");
        }
    }

    #[test]
    fn find_run_matches_scalar_across_block_boundaries() {
        let ranges = &[(b'0', b'9'), (b'a', b'f')];
        let lut = NibbleLut::try_from_ranges(ranges).unwrap();
        for k in [1usize, 2, 3, 7, 12, 16, 17, 31, 32] {
            for start in [0usize, 1, 14, 15, 16, 30, 31, 32, 33, 60, 64] {
                let mut hay = vec![b'z'; start + k + 40];
                for j in 0..k {
                    hay[start + j] = b'5';
                }
                assert_eq!(find_run_in_ranges(&hay, ranges, k), Some(start), "k={k} start={start}");
                assert_eq!(find_run_in_nibble_lut(&hay, &lut, k), Some(start), "lut k={k} start={start}");
                // Shorten by 1 -> must not match
                hay[start + k / 2] = b'z';
                assert_eq!(find_run_in_ranges(&hay, ranges, k), if k == 1 { None } else { None });
                assert_eq!(find_run_in_nibble_lut(&hay, &lut, k), None);
            }
        }
    }

    #[test]
    fn fold_eq_masked_is_exact_for_all_lengths_and_bytes() {
        let samples: &[&[u8]] = &[
            b"",
            b"a",
            b"[",
            b"ab",
            b"abc",
            b"abcd",
            b"error!",
            b"return 0;",
            b"std::sync::atomic::Ordering",
            b"ABCDEFGHIJKLMNOPQRSTUVWXYZ_0123456789_[]{}^`",
        ];
        for &pat in samples {
            let folded: Vec<u8> = pat.iter().map(u8::to_ascii_lowercase).collect();
            let mask: Vec<u8> = folded
                .iter()
                .map(|&b| if b.is_ascii_lowercase() { 0x20 } else { 0 })
                .collect();
            let upper: Vec<u8> = pat.iter().map(u8::to_ascii_uppercase).collect();
            assert!(fold_eq_masked(pat, &folded, &mask));
            assert!(fold_eq_masked(&upper, &folded, &mask));
            assert!(fold_eq_masked(&folded, &folded, &mask));
            for i in 0..pat.len() {
                let mut bad = pat.to_vec();
                bad[i] ^= 0x01;
                if fold(bad[i]) != folded[i] {
                    assert!(!fold_eq_masked(&bad, &folded, &mask));
                }
                // Check `[` (0x5B) vs `{` (0x7B) trap: differ by 0x20, NOT letters!
                if folded[i] == b'[' || folded[i] == b'{' {
                    let mut trap = folded.clone();
                    trap[i] ^= 0x20;
                    assert!(!fold_eq_masked(&trap, &folded, &mask));
                }
            }
        }
    }

    #[test]
    fn teddy2_teddy3_and_fat_teddy3_match_scalar_across_all_boundaries() {
        let positions = [0usize, 1, 14, 15, 16, 30, 31, 32, 33, 62, 63, 64, 65, 95, 129];

        // 2-byte Slim Teddy (single-load vpalignr AVX2)
        let mut m2 = Teddy2Masks::empty();
        m2.add_pair(b'q', b'z', 3);
        m2.add_pair_cs(b'X', b'9', 7);
        for &pos in &positions {
            let mut hay = vec![b'.'; pos + 70];
            hay[pos] = b'Q';
            hay[pos + 1] = b'z';
            let end = hay.len() - 1;
            let got = find_teddy2(&hay, end, &m2, |p, bm| {
                ((bm & (1 << 3)) != 0 && hay[p].eq_ignore_ascii_case(&b'q') && hay[p + 1].eq_ignore_ascii_case(&b'z'))
                    .then_some(2)
            });
            assert_eq!(got, Some((pos, 2)), "teddy2 pos={pos}");
        }

        // 3-byte Slim Teddy (8 buckets, CS & CI)
        let mut m3 = Teddy3Masks::empty();
        m3.add_triple(b'q', b'z', b'7', 5, true);
        for &pos in &positions {
            let mut hay = vec![b'.'; pos + 70];
            hay[pos] = b'Q';
            hay[pos + 1] = b'Z';
            hay[pos + 2] = b'7';
            let end = hay.len() - 2;
            let got = find_teddy3(&hay, end, &m3, |p, bm| {
                ((bm & (1 << 5)) != 0
                    && hay[p].eq_ignore_ascii_case(&b'q')
                    && hay[p + 1].eq_ignore_ascii_case(&b'z')
                    && hay[p + 2] == b'7')
                    .then_some(3)
            });
            assert_eq!(got, Some((pos, 3)), "teddy3 pos={pos}");
        }

        // 3-byte 16-bucket Fat Teddy (both low lane bucket 2 and high lane bucket 13)
        let mut mf = FatTeddy3Masks::empty();
        mf.add_triple(b'k', b'v', b'4', 2, true);
        mf.add_triple(b'W', b'9', b'J', 13, false);
        for &pos in &positions {
            for (pat, bucket) in [(b"Kv4", 2usize), (b"W9J", 13usize)] {
                let mut hay = vec![b'.'; pos + 70];
                hay[pos..pos + 3].copy_from_slice(pat);
                let end = hay.len() - 2;
                let got = find_fat_teddy3(&hay, end, &mf, |p, bm| {
                    ((bm & (1u16 << bucket)) != 0 && &hay[p..p + 3] == pat).then_some(3)
                });
                assert_eq!(got, Some((pos, 3)), "fat_teddy3 bucket={bucket} pos={pos}");
            }
        }
    }

    #[test]
    fn bitmask_2x2_fast_matches_scalar_across_64b_boundaries() {
        let c0 = ClassAtom::Range(b'A', b'Z');
        let c1 = ClassAtom::Nibble(
            NibbleLut::try_from_ranges(&[(b'0', b'9'), (b'A', b'Z'), (b'_', b'_')]).unwrap(),
        );
        let classes = [c0, c1];
        let segments = [(0u8, 0u8, 1u8), (1u8, 1u8, 10u8)];
        let len = 11usize;
        for pos in [0usize, 1, 21, 22, 31, 32, 33, 53, 54, 63, 64, 65, 95, 127, 128] {
            let mut hay = vec![b' '; pos + 90];
            hay[pos..pos + len].copy_from_slice(b"A0123456789");
            assert_eq!(
                find_bitmask_factor(&hay, len, &classes, &segments),
                Some(pos),
                "2x2 fast pos={pos}"
            );
            // Break one byte in middle -> must not match
            hay[pos + 5] = b' ';
            assert_eq!(
                find_bitmask_factor(&hay, len, &classes, &segments),
                None,
                "2x2 broken pos={pos}"
            );
        }
    }
}
