//! Pattern analysis and the matching engines.
//!
//! The engine ladder this file builds:
//!
//! * a literal pattern (or an all-literal alternation) is matched by SIMD
//!   substring search — `memmem`'s Two-Way scanner with its rare-byte prefilter
//!   for one pattern, `aho-corasick`'s packed/Teddy searcher for several
//!   (`ascii_case_insensitive` expands the case variants into that set);
//! * a regex is first reduced to a set of literals **every match must contain**,
//!   derived from the parsed pattern rather than from its text, which then acts
//!   as a SIMD prefilter, so only candidate records reach the automaton;
//! * a regex that yields no literal is reduced instead to a **class factor**: a
//!   run of byte classes every match must contain, read off the same parsed
//!   pattern (`\d{3}` needs three digits in a row). It is the necessary
//!   condition the one-byte first-byte set cannot express, and it settles a
//!   buffer or a record the automaton would have had to walk;
//! * a dense regex additionally gets a hand-built flat transition table
//!   (`trans[state << 8 | byte]`, match states numbered last) that a byte-driven
//!   pass can walk directly, several bytes per dependent load through a class
//!   step table, which is what makes a pattern with no literal to jump to
//!   cheap on a buffer whose every record has to be looked at.

use std::cell::RefCell;
use std::collections::hash_map::Entry;
use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use aho_corasick::{packed, AhoCorasick, AhoCorasickBuilder, Span};
use memchr::memmem;
use regex_automata::dfa::{dense, Automaton, StartKind};
use regex_automata::util::primitives::StateID;
use regex_automata::util::syntax;
use regex_automata::{Input, MatchKind};
use regex_syntax::hir::{Hir, HirKind};

/// One match and its capture groups: the whole match's start and end, then each
/// group's span in order, with `usize::MAX` for a group that did not participate.
pub type Captures = (usize, usize, Vec<(usize, usize)>);

use crate::simd;

static WORD_LUT: [bool; 256] = {
    let mut t = [false; 256];
    let mut i = 0usize;
    while i < 256 {
        let b = i as u8;
        t[i] = (b >= b'0' && b <= b'9')
            || (b >= b'A' && b <= b'Z')
            || (b >= b'a' && b <= b'z')
            || b == b'_';
        i += 1;
    }
    t
};

/// ASCII word byte, for `-w` boundaries.
#[inline(always)]
pub fn is_word(b: u8) -> bool {
    WORD_LUT[b as usize]
}

/// Whether `-w` accepts the match `s..e` in `hay`: no word byte on either side
/// of it.
///
/// The two ends of `hay` are haystack ends, where there is no byte to test —
/// which is what ripgrep's `-w` does, and what makes the outer ends of a record
/// free: the byte just outside a record is its separator, never a word byte.
#[inline]
pub fn word_ok(hay: &[u8], s: usize, e: usize) -> bool {
    !(s > 0 && is_word(hay[s - 1])) && !(e < hay.len() && is_word(hay[e]))
}

/// Number of `sep` bytes in `hay`. Branchless SIMD (`vpcmpeqb` + `vpsubb` +
/// `vpsadbw`) via `simd::count_byte`, running at memory bandwidth regardless
/// of separator density.
///
/// The separator is a parameter rather than `\n` because `-z/--null-data` moves
/// the record boundary to NUL, and a line number counted over a buffer has to
/// count the byte the records were cut on.
#[inline]
pub fn count_seps(sep: u8, hay: &[u8]) -> u64 {
    simd::count_byte(sep, hay)
}

/// Number of `\n` bytes in `hay`, for the callers whose records are always
/// newline-separated (the multiline chunk splitter).
#[inline]
pub fn count_newlines(hay: &[u8]) -> u64 {
    count_seps(b'\n', hay)
}

/// A pattern with no regex metacharacter matches identically as a literal, so it
/// can take the SIMD path instead of the automaton.
pub fn pattern_is_literal(p: &[u8]) -> bool {
    !p.iter().any(|&b| {
        matches!(
            b,
            b'.' | b'*'
                | b'+'
                | b'?'
                | b'('
                | b')'
                | b'['
                | b']'
                | b'{'
                | b'}'
                | b'|'
                | b'^'
                | b'$'
                | b'\\'
        )
    })
}

// ────────────────────────────────────────────────────────────────────────────
// Literal engine
// ────────────────────────────────────────────────────────────────────────────

enum LitInner {
    /// One case-sensitive pattern: `memmem`'s Two-Way scanner plus its rare-byte
    /// prefilter — spend the search's time in the skipping loop, not the compare.
    One {
        f: Box<memmem::Finder<'static>>,
        len: usize,
    },
    /// One case-insensitive pattern: the needle folded, scanned by anchoring on
    /// one of its bytes and comparing the rest with a folded vector.
    Ci(CiLit),
    /// Two or more case-sensitive patterns: the packed vector scanner, which
    /// reads several bytes per vector step and only compares the positions whose
    /// fingerprint a needle can occupy. Its matches are leftmost-first — the
    /// branch written first at the leftmost position — which is what the
    /// alternation it replaces reports, so `-o` and a resumed count read the same
    /// span either way.
    ///
    /// `max` is the longest needle: the searcher does not report it, and a block
    /// boundary keeps that many bytes for a straddling occurrence.
    Packed {
        s: Box<packed::Searcher>,
        max: usize,
    },
    /// Two to 64 ASCII-case-insensitive patterns (`min_len >= 2`): 2-byte Slim
    /// Teddy with both letter cases pre-encoded in the nibble LUTs so the inner
    /// AVX2/SSSE3 scan performs zero case-folding work, verified with
    /// `(hay | mask) == folded` in strict leftmost-first order.
    CiTeddy(Box<CiTeddy>),
    /// Fallback when neither packed nor CiTeddy applies (e.g. >64 patterns or
    /// 1-byte case-insensitive branch).
    Many(Box<AhoCorasick>),
}

/// Bytes of the haystack single-byte `CiLit::find` looks at before falling back
/// to `memchr`.
const CI_HEAD: usize = 32;

struct CiLit {
    /// The needle, `A`-`Z` folded to `a`-`z`.
    folded: Box<[u8]>,
    /// Per-byte fold mask: `0x20` for ASCII lowercase letters, `0x00` otherwise.
    mask: Box<[u8]>,
    /// Rarest byte offset in `folded`.
    at1: usize,
    /// Second rarest distinct byte offset (used when `folded.len() >= 2`).
    at2: usize,
    /// Single-byte anchor forms (used when `folded.len() == 1`).
    forms: [u8; 3],
    /// How many entries of `forms` are distinct.
    n: u8,
}

impl CiLit {
    fn new(needle: &[u8]) -> CiLit {
        let folded: Vec<u8> = needle.iter().map(u8::to_ascii_lowercase).collect();
        let mask: Vec<u8> = folded
            .iter()
            .map(|&b| if b.is_ascii_lowercase() { 0x20 } else { 0x00 })
            .collect();
        let at1 = (0..folded.len())
            .min_by_key(|&i| rarity(folded[i]))
            .unwrap_or(0);
        let at2 = if folded.len() >= 2 {
            (0..folded.len())
                .filter(|&i| i != at1)
                .min_by_key(|&i| {
                    // Prefer rarer byte; break ties by preferring a distinct byte
                    // value and greater separation from `at1`.
                    let same_byte = u8::from(folded[i] == folded[at1]);
                    let dist = i.abs_diff(at1);
                    (rarity(folded[i]), same_byte, std::cmp::Reverse(dist))
                })
                .unwrap_or(0)
        } else {
            0
        };
        let lo = folded[at1];
        let up = lo.to_ascii_uppercase();
        let forms = [lo, up, 0];
        let n = if up == lo { 1 } else { 2 };
        CiLit {
            folded: folded.into_boxed_slice(),
            mask: mask.into_boxed_slice(),
            at1,
            at2,
            forms,
            n,
        }
    }

    /// First occurrence at or after `from`.
    #[inline]
    fn find(&self, hay: &[u8], from: usize) -> Option<(usize, usize)> {
        let len = self.folded.len();
        if from + len > hay.len() {
            return None;
        }
        if len >= 2 {
            let j = simd::find_ci_pair(&hay[from..], &self.folded, &self.mask, self.at1, self.at2)?;
            return Some((from + j, from + j + len));
        }
        let rest = &hay[from..];
        let j = match simd::first_in_bytes_head(rest, self.n, self.forms, CI_HEAD) {
            Some(j) => j,
            None => {
                if rest.len() <= CI_HEAD {
                    return None;
                }
                CI_HEAD + simd::first_in_bytes(&rest[CI_HEAD..], self.n, self.forms)?
            }
        };
        Some((from + j, from + j + 1))
    }
}

struct TeddyPat {
    /// Raw pattern bytes (exact when `!ci`, ASCII-lowercased when `ci`).
    bytes: Box<[u8]>,
    /// Case-fold mask (`0x20` on ASCII letters when `ci`, empty when `!ci`).
    mask: Box<[u8]>,
    idx: u8,
}

enum TeddyPlan {
    /// 2-byte Slim Teddy (8 buckets, `min_len == 2`).
    Slim2 {
        masks: simd::Teddy2Masks,
        buckets: [Vec<TeddyPat>; 8],
    },
    /// 3-byte Slim Teddy (8 buckets, `min_len >= 3`, `pats.len() <= 8` — 0 collisions!).
    Slim3 {
        masks: simd::Teddy3Masks,
        buckets: [Vec<TeddyPat>; 8],
    },
    /// 3-byte 16-bucket Fat Teddy (`min_len >= 3`, `9 <= pats.len() <= 64`).
    Fat3 {
        masks: simd::FatTeddy3Masks,
        buckets: [Vec<TeddyPat>; 16],
    },
}

/// Unified SIMD Teddy multi-literal engine supporting both case-sensitive and
/// ASCII case-insensitive sets (2..=64 patterns) with rarest-window anchoring.
struct CiTeddy {
    plan: TeddyPlan,
    ci: bool,
    anchor_off: usize,
    min_len: usize,
    max_len: usize,
}

impl CiTeddy {
    fn new(pats: &[Vec<u8>], ci: bool) -> Option<CiTeddy> {
        if pats.len() < 2 || pats.len() > 64 {
            return None;
        }
        let min_len = pats.iter().map(Vec::len).min().unwrap_or(0);
        if min_len < 2 || (!ci && min_len < 3) {
            return None;
        }
        let max_len = pats.iter().map(Vec::len).max().unwrap_or(0);
        let width = if min_len >= 3 { 3usize } else { 2usize };

        // Pick the shared window offset `off` in `0..=min_len - width` with the
        // lowest summed byte rarity across all patterns (minimizing false hits).
        let prepared: Vec<(Vec<u8>, Vec<u8>)> = pats
            .iter()
            .map(|p| {
                if ci {
                    let folded: Vec<u8> = p.iter().map(u8::to_ascii_lowercase).collect();
                    let mask: Vec<u8> = folded
                        .iter()
                        .map(|&b| if b.is_ascii_lowercase() { 0x20 } else { 0x00 })
                        .collect();
                    (folded, mask)
                } else {
                    (p.clone(), Vec::new())
                }
            })
            .collect();

        let mut best_off = 0usize;
        let mut best_score = u32::MAX;
        for off in 0..=min_len - width {
            let mut score = 0u32;
            for (bytes, _) in &prepared {
                for k in 0..width {
                    score += rarity(bytes[off + k]) as u32;
                }
            }
            if score < best_score {
                best_score = score;
                best_off = off;
            }
        }

        let plan = if width == 3 && pats.len() > 16 {
            let mut masks = simd::FatTeddy3Masks::empty();
            let mut buckets: [Vec<TeddyPat>; 16] = std::array::from_fn(|_| Vec::new());
            for (idx, (bytes, mask)) in prepared.into_iter().enumerate() {
                let bucket = idx & 15;
                masks.add_triple(
                    bytes[best_off],
                    bytes[best_off + 1],
                    bytes[best_off + 2],
                    bucket,
                    ci,
                );
                buckets[bucket].push(TeddyPat {
                    bytes: bytes.into_boxed_slice(),
                    mask: mask.into_boxed_slice(),
                    idx: idx as u8,
                });
            }
            TeddyPlan::Fat3 { masks, buckets }
        } else if width == 3 {
            let mut masks = simd::Teddy3Masks::empty();
            let mut buckets: [Vec<TeddyPat>; 8] = std::array::from_fn(|_| Vec::new());
            for (idx, (bytes, mask)) in prepared.into_iter().enumerate() {
                let bucket = idx & 7;
                masks.add_triple(
                    bytes[best_off],
                    bytes[best_off + 1],
                    bytes[best_off + 2],
                    bucket,
                    ci,
                );
                buckets[bucket].push(TeddyPat {
                    bytes: bytes.into_boxed_slice(),
                    mask: mask.into_boxed_slice(),
                    idx: idx as u8,
                });
            }
            TeddyPlan::Slim3 { masks, buckets }
        } else {
            let mut masks = simd::Teddy2Masks::empty();
            let mut buckets: [Vec<TeddyPat>; 8] = std::array::from_fn(|_| Vec::new());
            for (idx, (bytes, mask)) in prepared.into_iter().enumerate() {
                let bucket = idx & 7;
                if ci {
                    masks.add_pair(bytes[best_off], bytes[best_off + 1], bucket);
                } else {
                    masks.add_pair_cs(bytes[best_off], bytes[best_off + 1], bucket);
                }
                buckets[bucket].push(TeddyPat {
                    bytes: bytes.into_boxed_slice(),
                    mask: mask.into_boxed_slice(),
                    idx: idx as u8,
                });
            }
            TeddyPlan::Slim2 { masks, buckets }
        };

        Some(CiTeddy {
            plan,
            ci,
            anchor_off: best_off,
            min_len,
            max_len,
        })
    }

    #[inline(always)]
    fn verify_bucket(
        h: &[u8],
        hlen: usize,
        pos: usize,
        ci: bool,
        bucket: &[TeddyPat],
        best: &mut Option<(u8, usize)>,
    ) {
        for pat in bucket {
            if best.is_some_and(|(idx, _)| pat.idx >= idx) {
                break;
            }
            let plen = pat.bytes.len();
            if pos + plen <= hlen {
                let matched = if ci {
                    simd::fold_eq_masked(&h[pos..pos + plen], &pat.bytes, &pat.mask)
                } else {
                    &h[pos..pos + plen] == &pat.bytes[..]
                };
                if matched {
                    *best = Some((pat.idx, plen));
                    break;
                }
            }
        }
    }

    #[inline]
    fn find(&self, hay: &[u8], from: usize) -> Option<(usize, usize)> {
        if from + self.min_len > hay.len() {
            return None;
        }
        let h = &hay[from..];
        let hlen = h.len();
        let end = hlen - self.min_len + 1;
        let ci = self.ci;
        let slice = &h[self.anchor_off..];
        let (pos, mlen) = match &self.plan {
            TeddyPlan::Slim3 { masks, buckets } => {
                simd::find_teddy3(slice, end, masks, |pos, mut bmask| {
                    let mut best: Option<(u8, usize)> = None;
                    while bmask != 0 {
                        let b = bmask.trailing_zeros() as usize;
                        bmask &= bmask - 1;
                        Self::verify_bucket(h, hlen, pos, ci, &buckets[b], &mut best);
                    }
                    best.map(|(_, len)| len)
                })?
            }
            TeddyPlan::Fat3 { masks, buckets } => {
                simd::find_fat_teddy3(slice, end, masks, |pos, mut bmask| {
                    let mut best: Option<(u8, usize)> = None;
                    while bmask != 0 {
                        let b = bmask.trailing_zeros() as usize;
                        bmask &= bmask - 1;
                        Self::verify_bucket(h, hlen, pos, ci, &buckets[b], &mut best);
                    }
                    best.map(|(_, len)| len)
                })?
            }
            TeddyPlan::Slim2 { masks, buckets } => {
                simd::find_teddy2(slice, end, masks, |pos, mut bmask| {
                    let mut best: Option<(u8, usize)> = None;
                    while bmask != 0 {
                        let b = bmask.trailing_zeros() as usize;
                        bmask &= bmask - 1;
                        Self::verify_bucket(h, hlen, pos, ci, &buckets[b], &mut best);
                    }
                    best.map(|(_, len)| len)
                })?
            }
        };
        Some((from + pos, from + pos + mlen))
    }
}

/// Rough rarity of a byte in the text a search runs over; lower is rarer.
///
/// Only the anchor choice uses it. It is a heuristic — a wrong answer costs
/// speed, not correctness — and it is the same idea as the frequency table
/// `memchr`'s packed-pair prefilter is built from.
///
/// Letters carry their own ranks rather than sharing one, because a needle is
/// usually all letters: `the` has three, and an anchor that cannot tell them
/// apart lands on the first of them, `t`, which is the second most common letter
/// in English prose and half again as common as the `h` the rank is there to
/// find. The bands are coarse on purpose — `e` and `t` differ by a third, `t`
/// and `h` by a half, and the scale below them has to stay meaningful.
fn rarity(b: u8) -> u8 {
    match b {
        b'\n' | b'\r' | b'\t' => 4,
        b'0'..=b'9' | b' ' => 3,
        b'a'..=b'z' => LETTER_RARITY[(b - b'a') as usize],
        b'A'..=b'Z' | b'_' | b'-' | b'.' | b',' | b'/' | b'=' | b':' | b';' | b'"' | b'\'' => 2,
        _ => 1,
    }
}

/// English letter rarity by position in the alphabet, `a` first; lower is rarer.
static LETTER_RARITY: [u8; 26] = [
    6, 4, 4, 5, 6, 4, 4, 5, 5, 3, 3, 5, 4, 5, 5, 4, 3, 5, 5, 6, 4, 4, 4, 3, 4, 3,
];

/// A set of literal patterns that all match under the same options.
pub struct LitSet {
    inner: LitInner,
    word: bool,
    line: bool,
}

impl LitSet {
    /// `None` when no literal form can represent the patterns (an empty pattern,
    /// or one carrying a separator byte, which would break line derivation).
    pub fn new(pats: &[Vec<u8>], ci: bool, word: bool, line: bool) -> Option<LitSet> {
        if pats.is_empty() || pats.iter().any(|p| p.is_empty() || p.contains(&b'\n')) {
            return None;
        }
        // Case folding only changes a byte that is an ASCII letter, so a pattern
        // set with no letter in it searches the same bytes either way. Without
        // this, `-i '/'` built an Aho-Corasick automaton for a needle folding
        // cannot touch, which measured 15% slower on `-o` and 75% on
        // `-c --stats` over the same search without the flag.
        let ci = ci && pats.iter().any(|p| p.iter().any(u8::is_ascii_alphabetic));
        // A branch that is a prefix of another cannot carry a boundary option:
        // the boundary test rejects the shorter branch, and the resume point is
        // already past the start of the longer one, so `-w bac` with the set
        // `ba|bac` reported no match where the wrapped pattern finds one.
        if (word || line) && !no_prefix(pats, ci) {
            return None;
        }
        // Every multi-pattern form finds all branches in one forward search.
        // Independent searches of each remaining suffix rescan an absent branch
        // once per hit of another branch, even with only two fixed needles.
        let packed_inner = || {
            let mut b = packed::Config::new()
                .match_kind(packed::MatchKind::LeftmostFirst)
                .builder();
            b.extend(pats.iter());
            b.build().map(|s| LitInner::Packed {
                s: Box::new(s),
                max: pats.iter().map(Vec::len).max().unwrap_or(0),
            })
        };
        let automaton = || {
            AhoCorasickBuilder::new()
                // Leftmost-first, not the crate's default earliest end: a
                // folded set has no packed scanner to give it that order, and
                // the alternation it stands for reports the branch written first
                // at the leftmost position.
                .match_kind(aho_corasick::MatchKind::LeftmostFirst)
                .ascii_case_insensitive(ci)
                .prefilter(true)
                .build(pats)
                .ok()
                .map(|ac| LitInner::Many(Box::new(ac)))
        };
        let inner = if pats.len() == 1 && !ci {
            let f = memmem::Finder::new(&pats[0]).into_owned();
            LitInner::One {
                f: Box::new(f),
                len: pats[0].len(),
            }
        } else if pats.len() == 1 {
            LitInner::Ci(CiLit::new(&pats[0]))
        } else if !ci {
            CiTeddy::new(pats, false)
                .map(|t| LitInner::CiTeddy(Box::new(t)))
                .or_else(packed_inner)
                .or_else(automaton)?
        } else {
            CiTeddy::new(pats, true)
                .map(|t| LitInner::CiTeddy(Box::new(t)))
                .or_else(automaton)?
        };
        Some(LitSet { inner, word, line })
    }

    /// The longest needle. A block boundary in a stream has to keep this many
    /// bytes of the record it cuts for an occurrence straddling the boundary —
    /// or a `-w`/`-x` test waiting for its neighbour byte — to still be seen.
    pub fn max_len(&self) -> usize {
        match &self.inner {
            LitInner::One { len, .. } => *len,
            LitInner::Ci(c) => c.folded.len(),
            LitInner::Packed { max, .. } => *max,
            LitInner::CiTeddy(t) => t.max_len,
            LitInner::Many(ac) => ac.max_pattern_len(),
        }
    }

    /// Whether a match needs non-word neighbours on both sides.
    pub(crate) fn word(&self) -> bool {
        self.word
    }

    /// Whether a match must cover its whole record.
    pub(crate) fn line(&self) -> bool {
        self.line
    }

    /// Whether this literal set runs on a fallback Aho-Corasick automaton
    /// (compute-bound rather than SIMD memory-bandwidth-bound).
    pub(crate) fn is_automaton(&self) -> bool {
        matches!(self.inner, LitInner::Many(_))
    }

    /// Whether a block-fed summary stream should settle records with the
    /// literal finder even when its first screen reads sparse.
    pub fn prefers_literal_stream(&self) -> bool {
        matches!(self.inner, LitInner::Packed { .. } | LitInner::CiTeddy(_))
    }

    /// Whether a large-file `-c` may divide the stream into record-aligned
    /// chunks. Every form reads a chunk on its own: the finders hold no cursor,
    /// and a chunk's count is the count of the records in it. Measured over a
    /// 755 MB file of 40,513 records under `-i`, where the folded set is the only
    /// form left on the automaton: 1,660 ms serial against 373 ms across chunks.
    pub fn parallel_stream(&self) -> bool {
        true
    }

    /// First occurrence at or after `from`, with `-w`/`-x` boundaries enforced.
    /// A rejected candidate resumes one byte later, so an occurrence that fails
    /// the boundary test cannot mask a later one.
    #[inline]
    pub fn find_from(&self, hay: &[u8], from: usize) -> Option<(usize, usize)> {
        if from > hay.len() {
            return None;
        }
        let mut start = from;
        loop {
            let (s, e) = self.raw_find(hay, start)?;
            if self.boundaries_ok(hay, s, e) {
                return Some((s, e));
            }
            start = s + 1;
            if start > hay.len() {
                return None;
            }
        }
    }

    /// First occurrence at or after `from`, ignoring `-w`/`-x`.
    #[inline]
    fn raw_find(&self, hay: &[u8], from: usize) -> Option<(usize, usize)> {
        match &self.inner {
            LitInner::One { f, len } => {
                let j = f.find(&hay[from..])?;
                Some((from + j, from + j + *len))
            }
            LitInner::Ci(c) => c.find(hay, from),
            LitInner::Packed { s, .. } => {
                let m = s.find_in(hay, Span::from(from..hay.len()))?;
                Some((m.start(), m.end()))
            }
            LitInner::CiTeddy(t) => t.find(hay, from),
            LitInner::Many(ac) => {
                let m = ac.find(&hay[from..])?;
                Some((from + m.start(), from + m.end()))
            }
        }
    }

    /// How many occurrences `hay` holds.
    ///
    /// Every per-match consumer walks matches through `Searcher::next_match`,
    /// which enters `find_from` once per match. On a record holding five
    /// occurrences of a one-byte literal, counting them that way cost 36.5 ms
    /// over an 84 MB file where the scan itself cost 9.0 — the per-match call is
    /// the whole difference. The engine's own iterator answers the count in one
    /// call over the record, and only the modes that need each match's span still
    /// walk them.
    ///
    /// A needle with a boundary option cannot use it: a rejected candidate
    /// resumes one byte past itself, which is what `find_from` does and an
    /// iterator does not.
    pub fn count(&self, hay: &[u8]) -> u64 {
        if self.word || self.line {
            let mut n = 0u64;
            let mut from = 0usize;
            while let Some((s, e)) = self.find_from(hay, from) {
                n += 1;
                from = if e > s { e } else { s + 1 };
                if from > hay.len() {
                    break;
                }
            }
            return n;
        }
        match &self.inner {
            LitInner::One { f, .. } => f.find_iter(hay).count() as u64,
            LitInner::Ci(c) => {
                let mut n = 0u64;
                let mut from = 0usize;
                while let Some((_, e)) = c.find(hay, from) {
                    n += 1;
                    from = e;
                }
                n
            }
            LitInner::Packed { s, .. } => s.find_iter(hay).count() as u64,
            LitInner::CiTeddy(t) => {
                let mut n = 0u64;
                let mut from = 0usize;
                while let Some((_, e)) = t.find(hay, from) {
                    n += 1;
                    from = e;
                }
                n
            }
            LitInner::Many(ac) => ac.find_iter(hay).count() as u64,
        }
    }

    #[inline]
    fn boundaries_ok(&self, hay: &[u8], s: usize, e: usize) -> bool {
        if self.line {
            return (s == 0 || hay[s - 1] == b'\n') && (e == hay.len() || hay[e] == b'\n');
        }
        if self.word {
            return word_ok(hay, s, e);
        }
        true
    }
}

// ────────────────────────────────────────────────────────────────────────────
// Regex verifier
// ────────────────────────────────────────────────────────────────────────────

/// The meta regex engine with an explicitly chosen strategy set: the fully
/// compiled DFA strategy is off, because for line-oriented patterns the lazy DFA
/// wins and the dense table below covers the dense case far better.
pub struct ReEngine {
    pub re: regex_automata::meta::Regex,
    /// Which program this engine belongs to, so a cache built for one program is
    /// never used to search another.
    id: usize,
}

/// The programs this process has built, in order. The scan builds one per run;
/// the unit tests build one per case, and the two must not share an automaton's
/// cache — a cache holds the states of the automaton that made it, and reading
/// it for another one answers with state that belongs to a different pattern.
static PROGRAMS: AtomicUsize = AtomicUsize::new(0);

thread_local! {
    /// One cache per thread per program, so a search in a run pays no cache
    /// construction after the first and a second program in the same process
    /// rebuilds rather than reusing.
    static RE_CACHE: RefCell<Option<(usize, regex_automata::meta::Cache)>> =
        const { RefCell::new(None) };
}

/// RAII guard holding a checked-out thread-local `regex_automata::meta::Cache`
/// for the duration of one buffer scan, eliminating per-record TLS lookups and
/// `RefCell` borrows while returning the cache cleanly on drop (even on panic).
pub struct ReCacheGuard {
    id: usize,
    cache: Option<regex_automata::meta::Cache>,
}

impl ReCacheGuard {
    #[inline(always)]
    pub fn cache_mut(&mut self) -> &mut regex_automata::meta::Cache {
        self.cache.as_mut().expect("ReCacheGuard cache present")
    }
}

impl Drop for ReCacheGuard {
    fn drop(&mut self) {
        if let Some(cache) = self.cache.take() {
            let _ = RE_CACHE.try_with(|slot| {
                if let Ok(mut slot) = slot.try_borrow_mut() {
                    *slot = Some((self.id, cache));
                }
            });
        }
    }
}

impl ReEngine {
    /// The engine for `re`, with this program's own cache identity.
    fn new(re: regex_automata::meta::Regex) -> ReEngine {
        ReEngine {
            re,
            id: PROGRAMS.fetch_add(1, Ordering::Relaxed),
        }
    }

    /// Check out this thread's cache once for a whole buffer scan.
    #[inline]
    pub fn checkout_cache(&self) -> ReCacheGuard {
        let cache = RE_CACHE.with(|slot| {
            let mut slot = slot.borrow_mut();
            match slot.take() {
                Some((id, c)) if id == self.id => c,
                _ => regex_automata::meta::Cache::new(&self.re),
            }
        });
        ReCacheGuard {
            id: self.id,
            cache: Some(cache),
        }
    }

    #[inline]
    pub fn is_match_with(&self, cache: &mut regex_automata::meta::Cache, hay: &[u8]) -> bool {
        let input = Input::new(hay);
        self.re.search_with(cache, &input).is_some()
    }

    #[inline]
    pub fn find_from_with(
        &self,
        cache: &mut regex_automata::meta::Cache,
        hay: &[u8],
        from: usize,
    ) -> Option<(usize, usize)> {
        if from > hay.len() {
            return None;
        }
        let input = Input::new(hay).span(from..hay.len());
        self.re.search_with(cache, &input).map(|m| (m.start(), m.end()))
    }

    #[inline]
    fn with_cache<R>(&self, f: impl FnOnce(&mut regex_automata::meta::Cache) -> R) -> R {
        RE_CACHE.with(|slot| {
            let mut slot = slot.borrow_mut();
            if slot.as_ref().is_none_or(|(id, _)| *id != self.id) {
                *slot = Some((self.id, regex_automata::meta::Cache::new(&self.re)));
            }
            match slot.as_mut() {
                Some((_, cache)) => f(cache),
                // The slot was just given a cache, so this cannot be reached.
                None => unreachable!("the cache slot was filled above"),
            }
        })
    }

    /// Does the pattern match anywhere in `hay`? Used to verify one line.
    #[inline]
    pub fn is_match(&self, hay: &[u8]) -> bool {
        let input = Input::new(hay);
        self.with_cache(|c| self.re.search_with(c, &input).is_some())
    }

    /// First match at or after `from`, for whole-region (absolute-anchor) scans.
    #[inline]
    pub fn find_from(&self, hay: &[u8], from: usize) -> Option<(usize, usize)> {
        if from > hay.len() {
            return None;
        }
        let input = Input::new(hay).span(from..hay.len());
        self.with_cache(|c| self.re.search_with(c, &input).map(|m| (m.start(), m.end())))
    }

    /// First match at or after `from`, with its capture groups, for
    /// `--replace`. Group spans are absolute in `hay`, and a group that did not
    /// participate is `usize::MAX`.
    pub fn captures_from(&self, hay: &[u8], from: usize) -> Option<Captures> {
        if from > hay.len() {
            return None;
        }
        let input = Input::new(hay).span(from..hay.len());
        self.with_cache(|c| {
            let mut caps = self.re.create_captures();
            self.re.search_captures_with(c, &input, &mut caps);
            caps.get_match()?;
            let spans = (0..self.re.captures_len())
                .map(|i| {
                    caps.get_group(i)
                        .map_or((usize::MAX, usize::MAX), |s| (s.start, s.end))
                })
                .collect();
            let m = caps.get_match()?;
            Some((m.start(), m.end(), spans))
        })
    }
}

// ────────────────────────────────────────────────────────────────────────────
// PCRE2 backtracking engine (`-P`)
// ────────────────────────────────────────────────────────────────────────────

/// The backtracking engine, for the patterns no automaton can express:
/// look-around, backreferences, recursion, atomic groups. `-P` selects it, and
/// the crate compiles PCRE2 with `PCRE2_MATCH_INVALID_UTF` set — which it always
/// `PCRE2_MATCH_INVALID_UTF`, which the crate always sets, so a record that is
/// not valid UTF-8 is searched rather than refused.
///
/// Neither of the accelerators the other engines get can be derived from such a
/// pattern: there is no flat transition table for a backreference, and no
/// literal every match must contain for a look-around. So this engine is handed
/// one record at a time, and its JIT is what makes that affordable.
#[cfg(feature = "pcre2")]
pub struct Pcre2Engine {
    pub re: pcre2::bytes::Regex,
}

#[cfg(not(feature = "pcre2"))]
pub struct Pcre2Engine;

#[cfg(feature = "pcre2")]
impl Pcre2Engine {
    /// Does the pattern match anywhere in `hay`? Used to verify one record.
    ///
    /// A match-time failure — PCRE2's match or depth limit on a pathological
    /// record — reads as "no match": the run is per record, and abandoning a
    /// file over one of them answers less than the search can.
    #[inline]
    pub fn is_match(&self, hay: &[u8]) -> bool {
        self.re.is_match(hay).unwrap_or(false)
    }

    /// First match at or after `from`, for the whole-region path `-U` takes.
    #[inline]
    pub fn find_from(&self, hay: &[u8], from: usize) -> Option<(usize, usize)> {
        if from > hay.len() {
            return None;
        }
        self.re
            .find_at(hay, from)
            .ok()
            .flatten()
            .map(|m| (m.start(), m.end()))
    }

    /// First match at or after `from`, with its capture groups, for
    /// `--replace`. A group that did not participate is `usize::MAX`, as it is
    /// for the automaton engine.
    pub fn captures_from(&self, hay: &[u8], from: usize) -> Option<Captures> {
        if from > hay.len() {
            return None;
        }
        let mut locs = self.re.capture_locations();
        let m = self
            .re
            .captures_read_at(&mut locs, hay, from)
            .ok()
            .flatten()?;
        let spans = (0..self.re.captures_len())
            .map(|i| locs.get(i).unwrap_or((usize::MAX, usize::MAX)))
            .collect();
        Some((m.start(), m.end(), spans))
    }
}

#[cfg(not(feature = "pcre2"))]
impl Pcre2Engine {
    #[inline]
    pub fn is_match(&self, _hay: &[u8]) -> bool {
        false
    }
    #[inline]
    pub fn find_from(&self, _hay: &[u8], _from: usize) -> Option<(usize, usize)> {
        None
    }
    pub fn captures_from(&self, _hay: &[u8], _from: usize) -> Option<Captures> {
        None
    }
}

// ────────────────────────────────────────────────────────────────────────────
// Dense flat-table DFA
// ────────────────────────────────────────────────────────────────────────────

/// A transition table re-numbered out of the `regex-automata` dense DFA:
/// `trans[state << 8 | byte]`. The 256 stride drops the byte-class indirection
/// (one plain load per byte instead of a class lookup plus a table load), and
/// non-match states are numbered first so "this state is a match" is a single
/// compare against `match_min`. Match states get no rows: the scan acts on a
/// match and restarts the line, so it never transitions out of one.
///
/// States are `u16`, which halves the table the byte loop walks; with the state
/// cap below the whole table stays cache-resident.
pub struct Dense {
    pub trans: Vec<u16>,
    /// Start state at the very beginning of the scanned run (no look-behind).
    pub start0: u16,
    /// Start state one byte after a separator, so `^` is a line start.
    pub start_ln: u16,
    /// First match-state id; `state >= match_min` means the byte just consumed
    /// revealed a match ending at it.
    pub match_min: u16,
    /// Per state: the bytes that change it, when few enough that a SIMD skip
    /// pays. Every other byte leaves the state alone, so a run of them can be
    /// jumped over without touching the table. This is the same accelerator a
    /// lazy DFA builds for itself; a hand-written table has to be given one.
    /// Match states get `Walk`, because the scan acts on reaching one.
    pub skip: Vec<Skip>,
    /// Whether any non-match state in `skip` is `Skip::Dead` (lets the hot DFA
    /// loop omit per-step dead-state checks when false).
    pub has_dead: bool,
    /// Multi-byte class transitions, empty when the automaton is too large or
    /// too wide for the table to pay. See `build_steps`.
    pub step: Vec<u32>,
    /// Bytes one `step` entry consumes: 2, 4, 8, or 0 when there is no table.
    pub step_len: u32,
    /// Byte to class id, the index `step` is built over.
    pub cls: [u8; 256],
    /// `log2` of the padded class count `step` is laid out in.
    pub cls_shift: u32,
}

/// How a scan crosses bytes that cannot move the DFA.
///
/// Every state has a set of bytes that move it; any byte outside that set
/// leaves it where it is, so a run of them costs nothing to cross. `memchr`
/// covers that set when it is at most three single bytes, which is not what a
/// character class yields — `[0-9]` is a range and `[A-Za-z0-9_]` is four — so
/// the set is kept as ranges and tested with `simd`.
///
/// The set is exactly the bytes the transition row moves on, the separator
/// included only when the row moves on it. A row that leaves a state alone at
/// a separator says the separator cannot change where the automaton stands, so
/// crossing it without looking is what the table would have done anyway.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Skip {
    /// No useful set: every byte has to be tested against the table.
    Walk,
    /// No byte moves the state at all, so nothing reachable from it can ever
    /// match: the rest of the record cannot hold a match, and the scan may leave
    /// the record instead of walking it.
    ///
    /// Measured, this changes nothing on the shapes it was written for: a
    /// `[0-9]{a,b}` automaton's start state self-loops on every non-digit and
    /// moves on a digit, so it is never a sink, and the walks that lose on narrow
    /// records lose for a different reason. It is kept because a sink state is
    /// reachable in general — any pattern whose continuation is impossible ends in
    /// one — and leaving a record is what a sink state means.
    Dead,
    /// At most three bytes move the state, so `memchr` finds them.
    Bytes(u8, [u8; 3]),
    /// Exactly one contiguous range moves the state.
    Range(u8, u8),
    /// Exact 2-`vpshufb` nibble lookup table for multi-range byte sets (`\w`, hex, etc.).
    Nibble(simd::NibbleLut),
    /// Between two and `simd::MAX_RANGES` ranges move the state.
    Ranges(u8, [(u8, u8); simd::MAX_RANGES]),
}

impl Skip {
    /// Whether a scan has anything to skip with. A `Walk` state has to be fed
    /// to the table one byte at a time, and a `Dead` one is not walked at all.
    #[inline]
    pub fn moves(&self) -> bool {
        !matches!(self, Skip::Walk | Skip::Dead)
    }

    /// First offset in `hay` holding a byte that moves the state, or `None`
    /// when the rest of `hay` leaves it where it is.
    #[inline]
    pub fn find(&self, hay: &[u8]) -> Option<usize> {
        match *self {
            Skip::Walk | Skip::Dead => None,
            Skip::Bytes(n, b) => simd::first_in_bytes(hay, n, b),
            Skip::Range(lo, hi) => simd::first_in_range(hay, lo, hi),
            Skip::Nibble(ref lut) => simd::first_in_nibble_lut(hay, lut),
            Skip::Ranges(n, r) => simd::first_in_ranges(hay, &r[..n as usize]),
        }
    }

    /// Whether `b` itself moves the state, which makes `find` answer zero.
    #[inline]
    pub fn contains(&self, b: u8) -> bool {
        match *self {
            Skip::Walk | Skip::Dead => false,
            Skip::Bytes(n, bytes) => bytes[..n as usize].contains(&b),
            Skip::Range(lo, hi) => lo <= b && b <= hi,
            Skip::Nibble(ref lut) => lut.contains_byte(b),
            Skip::Ranges(n, r) => r[..n as usize].iter().any(|&(lo, hi)| lo <= b && b <= hi),
        }
    }
}

/// Max byte classes the step table is built over. Sixteen classes is a shift of
/// four, so the index is shifts and ors rather than multiplies; a wider alphabet
/// makes the table `classes^len` times the size of a narrow one, and the search
/// for a step length drops a length for it.
const STEP_MAX_CLASSES: usize = 16;

/// Steps the table is built for, longest first. The walk is bound by the chain
/// through the state, so a step's length is the number of bytes one link of that
/// chain carries, and the table's size is the bound on it: the longest length
/// whose table fits `STEP_MAX_WORDS` is the one taken.
const STEP_LENGTHS: [u32; 3] = [8, 4, 2];

/// Index of the step entry for state `row` over the next `L` bytes of `hay` at
/// `i`: the state's row in the high bits, then each byte's class in its place.
///
/// `L` is a constant at every call site, so the loop unrolls into that many
/// loads and shifts. The caller guarantees `i + L <= hay.len()`, which every
/// call site checks against the step length it is about to use.
#[inline(always)]
pub fn step_index<const L: usize>(
    row: usize,
    cls: &[u8; 256],
    shift: usize,
    hay: &[u8],
    i: usize,
) -> usize {
    let mut idx = row << (shift * L);
    let mut k = 0usize;
    while k < L {
        // SAFETY: callers guarantee `i + L <= hay.len()`, and any `u8` is `< 256`.
        let b = unsafe { *hay.get_unchecked(i + k) as usize };
        let c = unsafe { *cls.get_unchecked(b) as usize };
        idx |= c << (shift * (L - 1 - k));
        k += 1;
    }
    idx
}

/// Multi-byte transitions over byte classes, for walks that have run out of
/// skippable bytes.
///
/// The byte loop is bound by the load-to-load latency of `trans[state][byte]`:
/// each step's address depends on the previous step's value, so the walk runs at
/// one L1 round trip per byte however few instructions it is. Composing several
/// steps into one table entry cuts the number of those dependent loads by the
/// step length, which is where the whole gain is. It only pays when the
/// transition table has few enough distinct byte columns: two bytes with
/// identical columns over every state are one class, and a class alphabet is
/// usually two (a character class and everything else) where the byte alphabet
/// is 256.
///
/// An entry carries the first position in the step whose state is a match, so an
/// accept is still reported at the byte that revealed it: the low byte is that
/// position plus one, or zero when the step holds no accept, and bits 8 and up
/// are the state after the whole step.
struct Steps {
    entries: Vec<u32>,
    len: u32,
    cls: [u8; 256],
    shift: u32,
}

/// Build the class step table for `trans`, or `None` when the alphabet or the
/// size of the table makes it too large to pay for.
fn build_steps(trans: &[u16], nstates: usize, match_min: u16) -> Option<Steps> {
    // The word cap comes from the memory budget, so a run with little of it
    // builds the same table it built before any of this existed and a run with a
    // lot builds a longer step. The step's length is where that shows: see
    // `budget::step_words`.
    //
    // There is deliberately no state cap here. The table's size is
    // `states * classes^len` and the word cap above already bounds it, so a state
    // cap only decides which automata may have one. Tying it to the flat table's
    // cap denied the step table to an automaton larger than that cap even when the
    // flat table itself had been built, because the two are compared against
    // different counts: the flat table against the non-match states, this against
    // all of them. Measured on a 601-state automaton with 400 non-match states,
    // the flat table alone costs 20.7 ms where the flat table plus a step table
    // costs 14.8. At the default budget the flat table's cap is 4096, so this
    // changes nothing there; a run with a small budget, where that cap is 256, is
    // where it shows.
    let max_words = crate::budget::step_words();
    if nstates == 0 {
        return None;
    }
    // Byte classes: bytes whose transition is equal in every state. The scan
    // costs one pass per candidate class, so it is bounded by the class cap and
    // gives up as soon as a seventeenth class appears.
    let mut cls = [0u8; 256];
    let mut reps = [0u8; STEP_MAX_CLASSES + 1];
    let mut ncls = 0usize;
    for b in 0..256usize {
        let mut class = usize::MAX;
        for (k, &rep) in reps[..ncls].iter().enumerate() {
            let r = rep as usize;
            let mut same = true;
            for s in 0..nstates {
                if trans[(s << 8) | b] != trans[(s << 8) | r] {
                    same = false;
                    break;
                }
            }
            if same {
                class = k;
                break;
            }
        }
        if class == usize::MAX {
            if ncls == STEP_MAX_CLASSES {
                return None;
            }
            reps[ncls] = b as u8;
            class = ncls;
            ncls += 1;
        }
        cls[b] = class as u8;
    }
    let mut cls_shift = 0u32;
    while (1usize << cls_shift) < ncls {
        cls_shift += 1;
    }
    let sh = cls_shift as usize;
    let width = 1usize << sh;
    let step_len = *STEP_LENGTHS
        .iter()
        .find(|&&l| nstates << (sh * l as usize) <= max_words)?;
    let step_len = step_len as usize;
    // Built by doubling, not by walking each entry's own bytes. The entry for a
    // `2k`-byte step is the entry for its first `k` bytes followed by the entry
    // for its second `k` from wherever the first half ended, so every entry
    // costs one lookup in the previous level rather than `step_len` transitions.
    // Walking each entry's bytes instead cost about two hundred instructions per
    // entry, which on a large automaton is most of the run's start-up.
    //
    // The state an entry carries is read only where the entry holds no accept:
    // the walk stops at the byte that revealed a match, so the states after it
    // are never used. That is what lets the accept's position be carried up by
    // adding `k` to the second half's own position.
    let mut cur: Vec<u32> = vec![0u32; nstates << sh];
    for s in 0..nstates {
        for c in 0..width {
            let st = trans[(s << 8) | reps[c] as usize] as u32;
            cur[(s << sh) | c] = if st >= match_min as u32 {
                (st << 8) | 1
            } else {
                st << 8
            };
        }
    }
    let mut k = 1usize;
    while k < step_len {
        let half = sh * k;
        let half_mask = (1usize << half) - 1;
        let mut next = vec![0u32; nstates << (half * 2)];
        for s in 0..nstates {
            let sbase = s << (half * 2);
            for idx in 0..(1usize << (half * 2)) {
                let a = cur[(s << half) | (idx >> half)];
                let e = if a & 0xff != 0 {
                    a
                } else {
                    let b = cur[((a as usize >> 8) << half) | (idx & half_mask)];
                    if b & 0xff != 0 {
                        (b & !0xff) | ((b & 0xff) + k as u32)
                    } else {
                        b
                    }
                };
                next[sbase | idx] = e;
            }
        }
        cur = next;
        k *= 2;
    }
    let entries = cur;
    Some(Steps {
        entries,
        len: step_len as u32,
        cls,
        shift: cls_shift,
    })
}

/// The `Skip` for a state whose moving-byte set is `row`, a 256-entry row of
/// the transition table for state `self_id`.
fn classify_skip(row: &[u16], self_id: u16) -> Skip {
    let mut ranges = [(0u8, 0u8); simd::MAX_RANGES];
    let mut bits = [false; 256];
    let mut n = 0usize;
    let mut bytes = [0u8; 3];
    let mut nbytes = 0usize;
    let mut count = 0usize;
    let mut overflow = false;
    for b in 0..=255u8 {
        if row[b as usize] == self_id {
            continue;
        }
        bits[b as usize] = true;
        count += 1;
        if nbytes < 3 {
            bytes[nbytes] = b;
            nbytes += 1;
        }
        match n {
            0 => {
                ranges[0] = (b, b);
                n = 1;
            }
            _ => {
                if ranges[n - 1].1 as u16 + 1 == b as u16 {
                    ranges[n - 1].1 = b;
                } else if n < simd::MAX_RANGES {
                    ranges[n] = (b, b);
                    n += 1;
                } else {
                    overflow = true;
                }
            }
        }
    }
    if count == 0 {
        return Skip::Dead;
    }
    if count > 128 {
        return Skip::Walk;
    }
    if n == 1 {
        return Skip::Range(ranges[0].0, ranges[0].1);
    }
    if nbytes == count && nbytes <= 3 {
        return Skip::Bytes(nbytes as u8, bytes);
    }
    // For >= 3 ranges (or > MAX_RANGES), exact 2-`vpshufb` `NibbleLut` beats
    // multi-range compare chains by 2x-3x (e.g. `\w`, `[a-z0-9_]\n`, hex).
    if n >= 3 || overflow {
        if let Some(lut) = simd::NibbleLut::try_from_bitset(&bits) {
            return Skip::Nibble(lut);
        }
    }
    if overflow {
        return Skip::Walk;
    }
    Skip::Ranges(n as u8, ranges)
}

fn extract_table(dfa: &dense::DFA<Vec<u32>>, s0: StateID, sln: StateID) -> Option<Arc<Dense>> {
    use std::collections::{HashMap, VecDeque};
    if dfa.is_match_state(s0) || dfa.is_match_state(sln) {
        return None;
    }
    // Walk the closure from the two start states. Every state reached is
    // numbered and gets a transition row, match states included, so the scan
    // can keep walking bytes instead of stopping at each match. Non-match
    // states keep the low ids so "this is a match" stays a single compare.
    let mut kind: HashMap<StateID, u8> = HashMap::new();
    let mut nonmatch: Vec<StateID> = Vec::new();
    let mut matches: Vec<StateID> = Vec::new();
    let mut queue = VecDeque::new();
    // The two caps the table is built under, sized by the memory budget: see
    // `budget::table_states`. They decide whether this pattern is searched by a
    // byte-driven walk over a table or by a per-record automaton, which is the
    // one place the budget changes which algorithm a search runs.
    let (max_states, max_total) = crate::budget::table_states();
    for &s in &[s0, sln] {
        if let Entry::Vacant(e) = kind.entry(s) {
            e.insert(0);
            nonmatch.push(s);
            queue.push_back(s);
        }
    }
    while let Some(s) = queue.pop_front() {
        for b in 0..=255u8 {
            let t = dfa.next_state(s, b);
            if kind.contains_key(&t) {
                continue;
            }
            let k = if dfa.is_match_state(t) { 1u8 } else { 0u8 };
            kind.insert(t, k);
            if k == 0 {
                if nonmatch.len() >= max_states {
                    return None;
                }
                nonmatch.push(t);
            } else {
                matches.push(t);
            }
            if nonmatch.len() + matches.len() > max_total {
                return None;
            }
            queue.push_back(t);
        }
    }
    let n_non = nonmatch.len();
    let mut ids: HashMap<StateID, u32> = HashMap::with_capacity(n_non + matches.len());
    for (i, &s) in nonmatch.iter().enumerate() {
        ids.insert(s, i as u32);
    }
    for (j, &s) in matches.iter().enumerate() {
        ids.insert(s, (n_non + j) as u32);
    }
    if n_non + matches.len() > u16::MAX as usize {
        return None;
    }
    let n_match = matches.len();
    // Every state gets a row, match states included, so a scan that only needs
    // "did this line match" can keep walking bytes without stopping to find the
    // line end.
    let mut trans = vec![0u16; (n_non + n_match) << 8];
    for (i, &s) in nonmatch.iter().enumerate() {
        let row = &mut trans[i << 8..(i + 1) << 8];
        for b in 0..=255u8 {
            row[b as usize] = ids[&dfa.next_state(s, b)] as u16;
        }
    }
    for (j, &s) in matches.iter().enumerate() {
        let idx = n_non + j;
        let row = &mut trans[idx << 8..(idx + 1) << 8];
        for b in 0..=255u8 {
            row[b as usize] = ids[&dfa.next_state(s, b)] as u16;
        }
    }
    // For each non-match state, the bytes that move it. A scan that returns on
    // reaching a match state is already at a match, and one that keeps walking
    // through it has nothing left to accelerate, so match states get `Walk`.
    let mut skip = vec![Skip::Walk; n_non + n_match];
    for i in 0..n_non {
        skip[i] = classify_skip(&trans[i * 256..i * 256 + 256], i as u16);
    }
    let steps = build_steps(&trans, n_non + n_match, n_non as u16);
    let (step, step_len, cls, cls_shift) = match steps {
        Some(s) => (s.entries, s.len, s.cls, s.shift),
        None => (Vec::new(), 0, [0u8; 256], 0),
    };
    let has_dead = skip[..n_non].iter().any(|s| *s == Skip::Dead);
    Some(Arc::new(Dense {
        trans,
        start0: ids[&s0] as u16,
        start_ln: ids[&sln] as u16,
        match_min: n_non as u16,
        skip,
        has_dead,
        step,
        step_len,
        cls,
        cls_shift,
    }))
}

/// Build our own transition table for `pat`: determinize it once with
/// `regex-automata` (accelerators off so every state is a plain table row), then
/// re-number into a flat table. `None` for oversized DFAs or build failures;
/// the per-line engine still applies in those cases.
///
/// `size_limit` is `--dfa-size-limit`, and `DFA_DEFAULT` when the flag was not
/// given: it is the size past which this table is not built, so raising it is
/// what lets a pattern whose table is larger search through the table at all.
pub fn build_dense(pat: &str, ci: bool, sep: u8, size_limit: usize) -> Option<Arc<Dense>> {
    if sep != b'\n' {
        return None;
    }
    let dfa = dense::Builder::new()
        .configure(
            dense::Config::new()
                .match_kind(MatchKind::All)
                .accelerate(false)
                .dfa_size_limit(Some(size_limit)),
        )
        .syntax(
            syntax::Config::new()
                .utf8(false)
                .unicode(false)
                .multi_line(true)
                .case_insensitive(ci),
        )
        .build(pat)
        .ok()?;
    let start0 = dfa
        .start_state_forward(&Input::new(&[sep][..]).span(0..0))
        .ok()?;
    let start_ln = dfa
        .start_state_forward(&Input::new(&[sep, sep][..]).span(1..1))
        .ok()?;
    extract_table(&dfa, start0, start_ln)
}

// ────────────────────────────────────────────────────────────────────────────
// Trailing-literal verification
// ────────────────────────────────────────────────────────────────────────────

/// A flattened backward automaton (`u16` transition table, `dead = 0`,
/// `match >= match_min`) for the part of a pattern that precedes its trailing
/// literal.
///
/// Flattening removes `regex-automata`'s byte-class lookup and stride multiply
/// on every backward byte, and `eoi_match` resolves matches anchored at the
/// start of a record without falling back to a forward verification pass.
pub struct RevSuffix {
    trans: Vec<u16>,
    eoi_match: Vec<bool>,
    start: u16,
    match_min: u16,
    /// Length of the trailing literal. A prefilter hit of another length is a
    /// different literal, so the backward scan does not apply to it.
    pub lit_len: usize,
}

impl RevSuffix {
    /// Whether the pattern's prefix matches a run of bytes ending at `hi`.
    #[inline]
    pub fn accepts(&self, buf: &[u8], lo: usize, hi: usize) -> bool {
        let mut st = self.start;
        let match_min = self.match_min;
        if st >= match_min {
            return true;
        }
        if st == 0 {
            return false;
        }
        let trans = &self.trans;
        let mut i = hi;
        while i > lo {
            i -= 1;
            // SAFETY: `st < match_min`, `trans.len() == nstates << 8`, `i < buf.len()`.
            st = unsafe { *trans.get_unchecked((st as usize) << 8 | *buf.get_unchecked(i) as usize) };
            if st >= match_min {
                return true;
            }
            if st == 0 {
                return false;
            }
        }
        self.eoi_match[st as usize]
    }
}

/// The trailing literal of a pattern and the part before it, or `None`.
///
/// `None` when the pattern does not end in a literal, and when the part before
/// it carries a look-around: an anchor or a word boundary names a position in
/// the buffer, and running it backward over a record asks a different question.
fn trailing_literal(h: &Hir) -> Option<(Hir, Vec<u8>)> {
    let HirKind::Concat(parts) = strip_captures(h).kind() else {
        return None;
    };
    let (last, head) = parts.split_last()?;
    let HirKind::Literal(lit) = strip_captures(last).kind() else {
        return None;
    };
    let lit = lit.0.to_vec();
    if head.is_empty() || lit.is_empty() {
        return None;
    }
    let prefix = if head.len() == 1 {
        head[0].clone()
    } else {
        Hir::concat(head.to_vec())
    };
    if !prefix.properties().look_set().is_empty() {
        return None;
    }
    Some((prefix, lit))
}

/// `h` with any captures around it removed.
fn strip_captures(h: &Hir) -> &Hir {
    let mut cur = h;
    while let HirKind::Capture(c) = cur.kind() {
        cur = &c.sub;
    }
    cur
}

/// The pattern that matches the reversal of everything `h` matches, or `None`
/// when `h` has no reversal.
///
/// A concatenation reverses its order, a literal reverses its bytes, a class
/// and a repetition keep their own, and an alternation reverses every branch. A
/// look-around has no reversal, because it names a position rather than a
/// sequence of bytes.
fn reverse_hir(h: &Hir) -> Option<Hir> {
    match h.kind() {
        HirKind::Empty => Some(Hir::empty()),
        HirKind::Literal(lit) => {
            let mut b = lit.0.to_vec();
            b.reverse();
            Some(Hir::literal(b))
        }
        HirKind::Class(class) => Some(Hir::class(class.clone())),
        HirKind::Look(_) => None,
        HirKind::Repetition(rep) => Some(Hir::repetition(regex_syntax::hir::Repetition {
            min: rep.min,
            max: rep.max,
            greedy: rep.greedy,
            sub: Box::new(reverse_hir(&rep.sub)?),
        })),
        HirKind::Capture(cap) => Some(Hir::capture(regex_syntax::hir::Capture {
            index: cap.index,
            name: cap.name.clone(),
            sub: Box::new(reverse_hir(&cap.sub)?),
        })),
        HirKind::Concat(parts) => {
            let mut out = Vec::with_capacity(parts.len());
            for p in parts.iter().rev() {
                out.push(reverse_hir(p)?);
            }
            Some(Hir::concat(out))
        }
        HirKind::Alternation(parts) => {
            let mut out = Vec::with_capacity(parts.len());
            for p in parts {
                out.push(reverse_hir(p)?);
            }
            Some(Hir::alternation(out))
        }
    }
}

/// Build the backward automaton for `prefix`, the part of a pattern before its
/// trailing literal `lit`.
///
/// `None` when the prefix has no reversal or is too large to determinize, which
/// leaves the caller with the record walk it had before.
fn build_rev_suffix(prefix: &Hir, lit: &[u8], size_limit: usize) -> Option<Arc<RevSuffix>> {
    let rev = reverse_hir(prefix)?;
    let nfa = regex_automata::nfa::thompson::Compiler::new()
        .syntax(
            syntax::Config::new()
                .utf8(false)
                .unicode(false)
                .multi_line(true),
        )
        .build_from_hir(&rev)
        .ok()?;
    let dfa = dense::Builder::new()
        .configure(
            dense::Config::new()
                .match_kind(MatchKind::All)
                // Anchored, and that is the whole of the proof's soundness. The
                // walk below starts on the last byte before the literal and
                // moves backward, so the reversed prefix has to match from
                // *that* byte. An unanchored automaton carries the search's
                // restart in its start state: a byte that cannot move it leaves
                // it where it stood, so it would accept a prefix ending
                // anywhere in the window. `[A-Za-z]+ing` then agreed with every
                // record whose literal had a letter two bytes or more before it
                // — `zz ing` matched, and `a ing` did not only because the walk
                // ran out of window before reaching the `a`.
                .start_kind(StartKind::Anchored)
                .accelerate(false)
                .dfa_size_limit(Some(size_limit)),
        )
        .build_from_nfa(&nfa)
        .ok()?;
    let start = dfa
        .start_state_forward(
            &Input::new(b"\n")
                .span(0..0)
                .anchored(regex_automata::Anchored::Yes),
        )
        .ok()?;

    // Flatten the small anchored reverse DFA into `trans[state << 8 | byte]`
    // with `0 = dead`, `1..match_min = live non-match`, `>= match_min = match`.
    use std::collections::VecDeque;
    const REV_MAX_STATES: usize = 2048;
    if dfa.is_match_state(start) {
        return Some(Arc::new(RevSuffix {
            trans: vec![0u16; 256],
            eoi_match: vec![false, true],
            start: 1,
            match_min: 1,
            lit_len: lit.len(),
        }));
    }
    if dfa.is_dead_state(start) {
        return Some(Arc::new(RevSuffix {
            trans: vec![0u16; 256],
            eoi_match: vec![false],
            start: 0,
            match_min: 1,
            lit_len: lit.len(),
        }));
    }
    let mut nonmatch: Vec<StateID> = vec![start];
    let mut matches: Vec<StateID> = Vec::new();
    let mut seen: HashMap<StateID, u8> = HashMap::new();
    seen.insert(start, 1);
    let mut queue = VecDeque::new();
    queue.push_back(start);
    while let Some(s) = queue.pop_front() {
        for b in 0..=255u8 {
            let t = dfa.next_state(s, b);
            if dfa.is_dead_state(t) || seen.contains_key(&t) {
                continue;
            }
            if dfa.is_match_state(t) {
                seen.insert(t, 2);
                matches.push(t);
            } else {
                seen.insert(t, 1);
                nonmatch.push(t);
                if nonmatch.len() + 1 > REV_MAX_STATES {
                    return None;
                }
                queue.push_back(t);
            }
        }
    }
    let match_min = (1 + nonmatch.len()) as u16;
    if 1 + nonmatch.len() + matches.len() > u16::MAX as usize {
        return None;
    }
    let mut ids: HashMap<StateID, u16> = HashMap::with_capacity(nonmatch.len() + matches.len());
    for (i, &s) in nonmatch.iter().enumerate() {
        ids.insert(s, (1 + i) as u16);
    }
    for (j, &s) in matches.iter().enumerate() {
        ids.insert(s, match_min + j as u16);
    }
    // Only dead (0) and live non-match (1..match_min) states need transition rows.
    let mut trans = vec![0u16; (match_min as usize) << 8];
    let mut eoi_match = vec![false; match_min as usize];
    for (i, &s) in nonmatch.iter().enumerate() {
        let id = 1 + i;
        let row = &mut trans[id << 8..(id + 1) << 8];
        for b in 0..=255u8 {
            let t = dfa.next_state(s, b);
            row[b as usize] = if dfa.is_dead_state(t) { 0 } else { ids[&t] };
        }
        eoi_match[id] = dfa.is_match_state(dfa.next_eoi_state(s));
    }
    Some(Arc::new(RevSuffix {
        trans,
        eoi_match,
        start: 1,
        match_min,
        lit_len: lit.len(),
    }))
}

// ────────────────────────────────────────────────────────────────────────────
// Counting matches of a class repetition ending in a literal
// ────────────────────────────────────────────────────────────────────────────

/// Counts the matches of a pattern of the form `<class>+ <literal>` or
/// `<class>* <literal>` without asking the engine for each one.
///
/// Such a pattern matches inside one run of the class: a match is `[q, s + k)`
/// where every byte of `[q, s)` is in the class and the literal sits at `s`.
/// Two properties make the count computable from the literal's occurrences
/// alone. The leftmost-first match starts at the leftmost such `q`, and for a
/// single run of one class the run before a later occurrence begins no earlier
/// than the run before an earlier one, so the first occurrence with a usable run
/// gives that start. And the repetition is greedy, so the match ends at the
/// *last* occurrence of the literal still inside that run — `[A-Za-z]+ing` over
/// `aingbing` is one match, not two.
///
/// Counting a literal's occurrences needs no engine: `LitSet` walks them with a
/// vector search. On the 569 MB corpus that is the difference between 129 ms and
/// 497 ms for the same pattern, because the alternative is a full search per
/// match, each with its own strategy dispatch and reverse scan for the start.
pub struct SuffixCount {
    /// Bytes the repetition accepts.
    class: [bool; 256],
    /// Whether the repetition needs at least one byte of the run.
    plus: bool,
    /// The literal that ends every match.
    lit: Box<[u8]>,
}

impl SuffixCount {
    /// The number of non-overlapping leftmost-first matches in `hay`.
    pub fn count(&self, hay: &[u8], lit: &LitSet) -> u64 {
        let k = self.lit.len();
        let mut n = 0u64;
        // Where the next occurrence of the literal is searched from. A rejected
        // occurrence is stepped over so the search moves, which is not the same
        // as the previous match's end: the run a later match starts in may
        // begin before the occurrence that was rejected.
        let mut pos = 0usize;
        // Where the previous match ended, which is the one bound a later match
        // may not start before.
        let mut matched_to = 0usize;
        while let Some((s, _)) = lit.find_from(hay, pos) {
            if s + k > hay.len() {
                break;
            }
            // The start of the run of class bytes the literal's left side sits
            // in, never before where the previous match ended.
            let mut q = s;
            while q > 0 && self.class[hay[q - 1] as usize] {
                q -= 1;
            }
            if q < matched_to {
                q = matched_to;
            }
            // `plus` needs one class byte between the match's start and the
            // literal; the byte before the literal decides it, whatever the
            // previous match's end clipped the run to.
            if self.plus && q >= s {
                pos = s + 1;
                continue;
            }
            // The run can carry the match no further than its first byte
            // outside the class.
            let mut r = q;
            while r < hay.len() && self.class[hay[r] as usize] {
                r += 1;
            }
            // The greedy repetition takes the last occurrence of the literal
            // that this run still reaches. The search is bounded by the run's
            // end rather than by the record: searching the record for the next
            // occurrence to find that it sits past the run costs the rest of the
            // record for every match, which is the whole of what this exists to
            // avoid.
            let mut last = s;
            let mut probe = s + 1;
            while let Some((t, _)) = lit.find_from(&hay[..r], probe) {
                last = t;
                probe = t + 1;
            }
            n += 1;
            pos = last + k;
            matched_to = pos;
        }
        n
    }
}

/// The counter for `h`, or `None` when `h` is not `<class>+ <literal>` or
/// `<class>* <literal>`.
fn suffix_count_of(h: &Hir) -> Option<SuffixCount> {
    let HirKind::Concat(parts) = strip_captures(h).kind() else {
        return None;
    };
    let (last, head) = parts.split_last()?;
    let HirKind::Literal(lit) = strip_captures(last).kind() else {
        return None;
    };
    if head.len() != 1 {
        return None;
    }
    // The repetition has to be the whole of what precedes the literal, greedy,
    // and unbounded: a bounded one stops the match before the run does, and a
    // lazy one takes the first occurrence rather than the last.
    let HirKind::Repetition(rep) = strip_captures(&head[0]).kind() else {
        return None;
    };
    if !rep.greedy || rep.max.is_some() || rep.min > 1 {
        return None;
    }
    let HirKind::Class(class) = strip_captures(&rep.sub).kind() else {
        return None;
    };
    let mut set = [false; 256];
    match class {
        regex_syntax::hir::Class::Bytes(bytes) => {
            for range in bytes.iter() {
                for b in range.start()..=range.end() {
                    set[b as usize] = true;
                }
            }
        }
        // A Unicode class is not a set of bytes, so the run it describes is not
        // a run over the bytes being scanned.
        regex_syntax::hir::Class::Unicode(_) => return None,
    }
    if lit.0.is_empty() {
        return None;
    }
    Some(SuffixCount {
        class: set,
        plus: rep.min >= 1,
        lit: lit.0.to_vec().into_boxed_slice(),
    })
}

// ────────────────────────────────────────────────────────────────────────────
// Required-literal extraction from the parsed pattern
// ────────────────────────────────────────────────────────────────────────────

/// Literals every match must contain, or `None` when no usable set exists.
///
/// Sound because: a concatenation matches all of its children, so any child's
/// required literal is required overall; an alternation matches exactly one
/// branch, so the union of the branches' required literals is required overall.
/// A repetition requires its body only when `min >= 1`.
fn required_literals(hir: &Hir, min_len: usize, max_alts: usize) -> Option<Vec<Vec<u8>>> {
    match hir.kind() {
        HirKind::Literal(lit) => {
            let b: &[u8] = &lit.0;
            if b.len() >= min_len && !b.contains(&b'\n') {
                Some(vec![b.to_vec()])
            } else {
                None
            }
        }
        HirKind::Concat(parts) => {
            let mut best: Option<Vec<Vec<u8>>> = None;
            for p in parts {
                if let Some(v) = required_literals(p, min_len, max_alts) {
                    let better = match &best {
                        None => true,
                        Some(b) => score(&v) < score(b),
                    };
                    if better {
                        best = Some(v);
                    }
                }
            }
            best
        }
        HirKind::Alternation(branches) => {
            let mut acc: Vec<Vec<u8>> = Vec::new();
            for b in branches {
                acc.extend(required_literals(b, min_len, max_alts)?);
                if acc.len() > max_alts {
                    return None;
                }
            }
            acc.sort();
            acc.dedup();
            if acc.is_empty() {
                None
            } else {
                Some(acc)
            }
        }
        HirKind::Repetition(rep) => {
            if rep.min >= 1 {
                required_literals(&rep.sub, min_len, max_alts)
            } else {
                None
            }
        }
        HirKind::Capture(cap) => required_literals(&cap.sub, min_len, max_alts),
        _ => None,
    }
}

/// Branches of a raw `a|b|c` pattern, when the pattern is one alternation of
/// literal branches and none is a prefix of another.
///
/// The raw form is checked before the parser so that the common agent shape
/// skips the HIR parse as well as the automaton. A backslash, class, anchor or
/// group sends the pattern to the parser, which reads the same language; a
/// pattern that is not UTF-8 keeps the parser's own error, since only `-F`
/// accepts raw bytes. At most 64 branches: an alternation that large is a
/// dictionary, which is what AC is for.
fn literal_alternation_raw(patterns: &[Vec<u8>], ci: bool) -> Option<Vec<Vec<u8>>> {
    if patterns.len() != 1 {
        return None;
    }
    let p = patterns[0].as_slice();
    if !p.contains(&b'|') || std::str::from_utf8(p).is_err() {
        return None;
    }
    let mut pats = Vec::new();
    for branch in p.split(|&b| b == b'|') {
        if branch.len() < 2 || !pattern_is_literal(branch) {
            return None;
        }
        pats.push(branch.to_vec());
        if pats.len() > 64 {
            return None;
        }
    }
    // A branch that starts inside another is still this set: every form below
    // reads the leftmost branch, and the set has no branch that is a prefix of
    // another, so no two branches can match at one position.
    no_prefix(&pats, ci).then_some(pats)
}

/// Whether no pattern in `pats` is a prefix of another, under the case folding
/// the search will apply.
///
/// Sorting puts a prefix immediately before every key it prefixes, so adjacent
/// pairs decide it and a thousand-branch alternation costs a sort rather than a
/// quadratic scan.
fn no_prefix(pats: &[Vec<u8>], ci: bool) -> bool {
    let mut keys: Vec<Vec<u8>> = pats
        .iter()
        .map(|p| {
            if ci {
                p.to_ascii_lowercase()
            } else {
                p.clone()
            }
        })
        .collect();
    keys.sort();
    !keys.windows(2).any(|w| w[1].starts_with(&w[0]))
}

/// Branches of a pure literal alternation, when every branch is at least two
/// bytes and no branch is a prefix of another.
///
/// The prefix test is what keeps `-o`, colour and `-x` identical: two branches
/// that start at the same position are ordered by the pattern that wrote them
/// first, so the shorter one is the one a leftmost-first reading reports, and
/// `^(?:…)$` would have to retry the longer branch to satisfy the end anchor. A
/// branch starting inside another is fine — at most one branch can match at any
/// position — and the leftmost start is then the first match in every reading.
fn pure_literal_alternation(hir: &Hir, ci: bool) -> Option<Vec<Vec<u8>>> {
    let HirKind::Alternation(branches) = hir.kind() else {
        return None;
    };
    if branches.len() < 2 || branches.len() > 64 {
        return None;
    }
    let mut pats = Vec::with_capacity(branches.len());
    for b in branches {
        let HirKind::Literal(lit) = b.kind() else {
            return None;
        };
        if lit.0.len() < 2 || lit.0.contains(&b'\n') {
            return None;
        }
        pats.push(lit.0.to_vec());
    }
    no_prefix(&pats, ci).then_some(pats)
}

/// Prefer the longest literal; break ties on the fewest alternatives. A longer
/// literal is a rarer one, so the skip loop runs longer between verifications.
fn score(v: &[Vec<u8>]) -> (i64, usize) {
    let max = v.iter().map(|l| l.len()).max().unwrap_or(0) as i64;
    (-max, v.len())
}

/// True when the pattern can consume a newline byte. A dense table walks the raw
/// buffer, so such a pattern could report a match a line-oriented search must
/// not; the dense path is skipped for it.
fn can_match_newline(hir: &Hir) -> bool {
    can_match_byte(hir, b'\n')
}

/// True when some part of the pattern can consume the byte `b`.
///
/// A may-question, not a must: an alternation answers for its branches, a
/// repetition for its body whatever its bounds (a `x*` can still consume `b`
/// wherever `x` can). `Empty` and `Look` consume no byte at all, which is also
/// why `^`, `$` and `\b` do not add one to the answer.
fn can_match_byte(hir: &Hir, b: u8) -> bool {
    match hir.kind() {
        HirKind::Literal(lit) => lit.0.contains(&b),
        HirKind::Class(c) => class_has(c, b),
        HirKind::Concat(v) | HirKind::Alternation(v) => v.iter().any(|h| can_match_byte(h, b)),
        HirKind::Repetition(r) => can_match_byte(&r.sub, b),
        HirKind::Capture(c) => can_match_byte(&c.sub, b),
        HirKind::Empty | HirKind::Look(_) => false,
    }
}

/// True when the class holds the byte `b`.
///
/// A `Unicode` class describes scalar values rather than bytes, so `b` is read
/// as the scalar its value names. Every byte this is asked about is ASCII — the
/// record separators `\n` and `\0` — where the byte and scalar readings name the
/// same member.
fn class_has(c: &regex_syntax::hir::Class, b: u8) -> bool {
    match c {
        regex_syntax::hir::Class::Bytes(cb) => {
            cb.ranges().iter().any(|r| r.start() <= b && b <= r.end())
        }
        regex_syntax::hir::Class::Unicode(cu) => {
            let ch = b as char;
            cu.ranges().iter().any(|r| r.start() <= ch && ch <= r.end())
        }
    }
}

/// True when the literal set holds the record separator byte.
///
/// Under the default separator this is always false, and provably so: both
/// literal construction sites sit behind a guard that sends any pattern carrying
/// a `\n` to the parser (which is where "the literal `\n` is not allowed in a
/// regex" comes from), so no pattern reaching the literal engine holds it.
///
/// A separator the scanner was moved to is not screened that way. `--null-data`
/// makes `\0` the record byte, and a literal pattern may carry a `\0` through
/// this path, so there the answer is read off the patterns rather than asserted.
fn literal_matches_sep(pats: &[Vec<u8>], sep: u8) -> bool {
    pats.iter().any(|p| p.contains(&sep))
}

/// True when the pattern uses an absolute anchor, which is not per-line: such a
/// pattern cannot be verified one line at a time.
fn has_abs_anchor(hir: &Hir) -> bool {
    match hir.kind() {
        HirKind::Look(l) => matches!(
            l,
            regex_syntax::hir::Look::Start | regex_syntax::hir::Look::End
        ),
        HirKind::Concat(v) | HirKind::Alternation(v) => v.iter().any(has_abs_anchor),
        HirKind::Repetition(r) => has_abs_anchor(&r.sub),
        HirKind::Capture(c) => has_abs_anchor(&c.sub),
        _ => false,
    }
}

/// Whether the pattern asserts a line boundary: `^` or `$` compiled under the
/// multi-line mode `-U` turns on, which is `Look::StartLF`/`EndLF`. `\A` and
/// `\z` are the absolute ones and are not this.
fn has_line_anchor(hir: &Hir) -> bool {
    match hir.kind() {
        HirKind::Look(l) => matches!(
            l,
            regex_syntax::hir::Look::StartLF | regex_syntax::hir::Look::EndLF
        ),
        HirKind::Concat(v) | HirKind::Alternation(v) => v.iter().any(has_line_anchor),
        HirKind::Repetition(r) => has_line_anchor(&r.sub),
        HirKind::Capture(c) => has_line_anchor(&c.sub),
        _ => false,
    }
}

/// The bytes that can begin a match, as merged ranges.
pub struct FirstSet {
    pub ranges: Vec<(u8, u8)>,
    /// The pattern's language is exactly one byte from this set, so a line
    /// containing such a byte matches and nothing further has to be checked.
    pub exact: bool,
}

impl FirstSet {
    /// Whether `line` holds a byte that could begin a match. A plain range test
    /// with no dependent load, so it vectorises; it rejects most non-matching
    /// lines before the automaton is consulted at all.
    #[inline]
    pub fn contains(&self, line: &[u8]) -> bool {
        simd::first_in_ranges(line, &self.ranges).is_some()
    }
}

/// Collect the bytes that can begin a match into `out`, or `false` when the set
/// cannot be described (a non-ASCII class, or too many ranges to be a filter).
///
/// A zero-width element contributes no byte and does not stop the walk, which is
/// how an anchor or a word boundary in front of the pattern is skipped over.
fn first_bytes(hir: &Hir, out: &mut Vec<(u8, u8)>) -> bool {
    match hir.kind() {
        HirKind::Empty | HirKind::Look(_) => true,
        HirKind::Literal(lit) => {
            let b = lit.0[0];
            out.push((b, b));
            true
        }
        HirKind::Class(c) => match c {
            regex_syntax::hir::Class::Bytes(cb) => {
                for r in cb.ranges() {
                    out.push((r.start(), r.end()));
                }
                true
            }
            regex_syntax::hir::Class::Unicode(cu) => {
                for r in cu.ranges() {
                    if r.start() > '\u{7f}' || r.end() > '\u{7f}' {
                        return false;
                    }
                    out.push((r.start() as u8, r.end() as u8));
                }
                true
            }
        },
        HirKind::Concat(parts) => {
            for p in parts {
                if !first_bytes(p, out) {
                    return false;
                }
                // A part that cannot match empty fixes the first byte; later
                // parts cannot begin a match.
                if p.properties().minimum_len() != Some(0) {
                    return true;
                }
            }
            true
        }
        HirKind::Alternation(branches) => {
            for p in branches {
                if !first_bytes(p, out) {
                    return false;
                }
            }
            true
        }
        HirKind::Repetition(r) => first_bytes(&r.sub, out),
        HirKind::Capture(c) => first_bytes(&c.sub, out),
    }
}

/// Sort, merge, and bound a collected byte set. `None` when it is empty or so
/// broad that testing it costs more than it saves.
fn normalize_ranges(mut v: Vec<(u8, u8)>) -> Option<Vec<(u8, u8)>> {
    const MAX_RANGES: usize = 8;
    const MAX_COVERED: u32 = 160;
    if v.is_empty() {
        return None;
    }
    v.sort_unstable();
    let mut out: Vec<(u8, u8)> = Vec::with_capacity(v.len());
    for (lo, hi) in v {
        match out.last_mut() {
            Some(last) if lo <= last.1.saturating_add(1) => {
                if hi > last.1 {
                    last.1 = hi;
                }
            }
            _ => out.push((lo, hi)),
        }
    }
    let covered: u32 = out.iter().map(|&(lo, hi)| hi as u32 - lo as u32 + 1).sum();
    if out.len() > MAX_RANGES || covered > MAX_COVERED {
        return None;
    }
    Some(out)
}

// ────────────────────────────────────────────────────────────────────────────
// Class factors
// ────────────────────────────────────────────────────────────────────────────

/// A run of consecutive byte classes that every match of the pattern contains.
///
/// The first-byte set is a one-byte condition: a record that holds no byte a
/// match could begin with cannot match. It is weak whenever the pattern needs
/// more than one byte to be there. `\d{3}` needs three digits in a row, and a
/// record holding a single digit satisfies the one-byte test while being unable
/// to match anywhere — a test that costs a pass over the record and rejects
/// nothing.
///
/// A class factor is the stronger condition, and it comes from the pattern's own
/// shape: every match contains these positions, in this order, each restricted
/// to one byte class. The test is one vector pass, so it costs about what the
/// first-byte test costs and settles a record the automaton would have had to
/// walk.
///
/// Sound because a concatenation matches its children in order and contiguously,
/// so a run of single-byte class children is present in the text; a repetition
/// with `min >= 2` repeats its body at least twice in a row, so the same run is
/// present twice over. A node that may be absent (`min == 0`), a branch of an
/// alternation, and a look-around end the run instead of extending it.
/// Compiled SIMD execution plan for a `ClassFactor`.
enum FactorPlan {
    /// Every position draws from the same class (`2 <= len <= 32`).
    Uniform(simd::ClassAtom),
    /// Multi-class factor (`2 <= len <= 32`, `<= 4` distinct classes).
    /// `classes[0]` is always the narrowest class for fast empty-block skipping.
    Bitmask {
        classes: Vec<simd::ClassAtom>,
        segments: Vec<(u8, u8, u8)>,
    },
    /// Fixed factor (`2 <= len <= 64`) containing at least two exact literal
    /// anchor bytes `(a1, b1), (a2, b2)`.
    Anchored {
        a1: usize,
        b1: u8,
        a2: usize,
        b2: u8,
        extra_lits: Vec<(usize, u8)>,
        class_checks: Vec<(usize, simd::ClassAtom)>,
    },
    /// Generic fallback for factors with >4 distinct classes and <2 literal anchors.
    Generic {
        lead_off: usize,
        lead_ranges: Vec<(u8, u8)>,
        atoms: Vec<simd::ClassAtom>,
    },
}

pub struct ClassFactor {
    /// The byte set of each position of the factor.
    pub sets: Vec<Vec<(u8, u8)>>,
    plan: FactorPlan,
    /// True iff a record matches the full regex iff it contains this factor.
    pub exact_line: bool,
    /// True iff every leftmost-first match of the full regex is exact length
    /// `sets.len()` beginning at `find_from(hay, from)`.
    pub exact_span: bool,
}

/// The longest unanchored bitmask/uniform factor (`u64` two-block window).
const MAX_FACTOR: usize = 32;

/// The longest literal-anchored exact factor (covers 36-byte UUIDs, hashes, etc.).
const MAX_ANCHORED_FACTOR: usize = 64;

impl ClassFactor {
    fn compile(sets: Vec<Vec<(u8, u8)>>, exact_line: bool, exact_span: bool) -> ClassFactor {
        let len = sets.len();
        let plan = if len <= MAX_FACTOR && sets.windows(2).all(|w| w[0] == w[1]) {
            FactorPlan::Uniform(simd::ClassAtom::from_ranges(&sets[0]))
        } else {
            // Check for >= 2 exact single-byte literal anchors (dates, timestamps, UUIDs).
            let mut lits: Vec<(usize, u8)> = Vec::new();
            for (i, s) in sets.iter().enumerate() {
                if s.len() == 1 && s[0].0 == s[0].1 {
                    lits.push((i, s[0].0));
                }
            }
            if lits.len() >= 2 {
                let p1 = (0..lits.len())
                    .min_by_key(|&k| rarity(lits[k].1))
                    .unwrap_or(0);
                let (a1, b1) = lits[p1];
                let p2 = (0..lits.len())
                    .filter(|&k| k != p1)
                    .min_by_key(|&k| {
                        let same = u8::from(lits[k].1 == b1);
                        let dist = lits[k].0.abs_diff(a1);
                        (rarity(lits[k].1), same, std::cmp::Reverse(dist))
                    })
                    .unwrap_or(0);
                let (a2, b2) = lits[p2];
                let extra_lits: Vec<(usize, u8)> = lits
                    .into_iter()
                    .filter(|&(pos, _)| pos != a1 && pos != a2)
                    .collect();
                let mut class_checks: Vec<(usize, simd::ClassAtom)> = Vec::new();
                for (i, s) in sets.iter().enumerate() {
                    if !(s.len() == 1 && s[0].0 == s[0].1) {
                        class_checks.push((i, simd::ClassAtom::from_ranges(s)));
                    }
                }
                FactorPlan::Anchored {
                    a1,
                    b1,
                    a2,
                    b2,
                    extra_lits,
                    class_checks,
                }
            } else {
                // Deduplicate distinct position sets to see if Bitmask plan applies.
                let mut unique: Vec<Vec<(u8, u8)>> = Vec::new();
                let mut pos_cls: Vec<usize> = Vec::with_capacity(len);
                for s in &sets {
                    let idx = match unique.iter().position(|u| u == s) {
                        Some(k) => k,
                        None => {
                            let k = unique.len();
                            unique.push(s.clone());
                            k
                        }
                    };
                    pos_cls.push(idx);
                }
                if len <= MAX_FACTOR && unique.len() <= 4 {
                    // Place narrowest class at index 0 for fast empty-block skipping.
                    let narrow = (0..unique.len())
                        .min_by_key(|&k| set_width(&unique[k]))
                        .unwrap_or(0);
                    if narrow != 0 {
                        unique.swap(0, narrow);
                        for c in &mut pos_cls {
                            if *c == 0 {
                                *c = narrow;
                            } else if *c == narrow {
                                *c = 0;
                            }
                        }
                    }
                    let classes: Vec<simd::ClassAtom> = unique
                        .iter()
                        .map(|r| simd::ClassAtom::from_ranges(r))
                        .collect();
                    let mut segments: Vec<(u8, u8, u8)> = Vec::new();
                    let mut i = 0usize;
                    while i < len {
                        let c = pos_cls[i];
                        let mut j = i + 1;
                        while j < len && pos_cls[j] == c {
                            j += 1;
                        }
                        segments.push((c as u8, i as u8, (j - i) as u8));
                        i = j;
                    }
                    FactorPlan::Bitmask { classes, segments }
                } else {
                    let lead_off = (0..len)
                        .min_by_key(|&k| set_width(&sets[k]))
                        .unwrap_or(0);
                    let lead_ranges = sets[lead_off].clone();
                    let atoms = sets
                        .iter()
                        .map(|r| simd::ClassAtom::from_ranges(r))
                        .collect();
                    FactorPlan::Generic {
                        lead_off,
                        lead_ranges,
                        atoms,
                    }
                }
            }
        };
        ClassFactor {
            sets,
            plan,
            exact_line,
            exact_span,
        }
    }

    #[inline(always)]
    pub fn len(&self) -> usize {
        self.sets.len()
    }

    /// First offset `pos >= from` in `hay` where this factor occurs.
    #[inline]
    pub fn find_from(&self, hay: &[u8], from: usize) -> Option<usize> {
        let len = self.sets.len();
        if len < 2 || from + len > hay.len() {
            return None;
        }
        let h = &hay[from..];
        let rel = match &self.plan {
            FactorPlan::Uniform(atom) => atom.find_run(h, len),
            FactorPlan::Bitmask { classes, segments } => {
                simd::find_bitmask_factor(h, len, classes, segments)
            }
            FactorPlan::Anchored {
                a1,
                b1,
                a2,
                b2,
                extra_lits,
                class_checks,
            } => simd::find_anchored_factor(h, len, *a1, *b1, *a2, *b2, |pos| {
                for &(off, lit) in extra_lits {
                    if h[pos + off] != lit {
                        return false;
                    }
                }
                for &(off, ref atom) in class_checks {
                    if !atom.contains(h[pos + off]) {
                        return false;
                    }
                }
                true
            }),
            FactorPlan::Generic {
                lead_off,
                lead_ranges,
                atoms,
            } => {
                let end = h.len() - len + 1;
                let mut base = 0usize;
                let mut found = None;
                while base < end {
                    let slice = &h[base + *lead_off..end + *lead_off];
                    let Some(off) = simd::first_in_ranges(slice, lead_ranges) else {
                        break;
                    };
                    let pos = base + off;
                    if atoms
                        .iter()
                        .enumerate()
                        .all(|(j, atom)| j == *lead_off || atom.contains(h[pos + j]))
                    {
                        found = Some(pos);
                        break;
                    }
                    base = pos + 1;
                }
                found
            }
        }?;
        Some(from + rel)
    }

    /// Exact match span `(start, end)` at or after `from` when `self.exact_span` holds.
    #[inline]
    pub fn find_span(&self, hay: &[u8], from: usize) -> Option<(usize, usize)> {
        debug_assert!(self.exact_span);
        let s = self.find_from(hay, from)?;
        Some((s, s + self.sets.len()))
    }

    /// Whether `hay` holds the factor anywhere.
    #[inline]
    pub fn contains(&self, hay: &[u8]) -> bool {
        self.find_from(hay, 0).is_some()
    }
}

/// Flatten top-level `Concat` and `Capture` nodes for exact-factor analysis.
fn flatten_concat<'a>(hir: &'a Hir, out: &mut Vec<&'a Hir>) {
    match hir.kind() {
        HirKind::Empty => {}
        HirKind::Capture(c) => flatten_concat(&c.sub, out),
        HirKind::Concat(parts) => {
            for p in parts {
                flatten_concat(p, out);
            }
        }
        _ => out.push(hir),
    }
}

/// Extract an exact byte-class/literal factor when the entire pattern is
/// equivalent to a fixed sequence of byte sets (with optional unbounded or
/// ranged repetition of a single byte class at the first and/or last position).
fn extract_exact_factor(hir: &Hir, sep: u8) -> Option<ClassFactor> {
    if !hir.properties().look_set().is_empty() {
        return None;
    }
    let mut parts = Vec::new();
    flatten_concat(hir, &mut parts);
    if parts.is_empty() {
        return None;
    }
    let mut sets: Vec<Vec<(u8, u8)>> = Vec::new();
    let mut has_class = false;
    let mut any_variable = false;
    let mut lit_count = 0usize;
    let nparts = parts.len();

    for (idx, p) in parts.iter().enumerate() {
        let node = strip_captures(p);
        match node.kind() {
            HirKind::Literal(lit) => {
                if lit.0.contains(&sep) {
                    return None;
                }
                if sets.len() + lit.0.len() > MAX_ANCHORED_FACTOR {
                    return None;
                }
                for &b in lit.0.iter() {
                    sets.push(vec![(b, b)]);
                    lit_count += 1;
                }
            }
            HirKind::Class(regex_syntax::hir::Class::Bytes(cb)) => {
                let ranges: Vec<(u8, u8)> = cb.ranges().iter().map(|r| (r.start(), r.end())).collect();
                if ranges.iter().any(|&(lo, hi)| lo <= sep && sep <= hi) {
                    return None;
                }
                let norm = normalize_ranges(ranges)?;
                if sets.len() + 1 > MAX_ANCHORED_FACTOR {
                    return None;
                }
                if norm.len() == 1 && norm[0].0 == norm[0].1 {
                    lit_count += 1;
                } else {
                    has_class = true;
                }
                sets.push(norm);
            }
            HirKind::Repetition(rep) => {
                if rep.min == 0 {
                    return None;
                }
                let is_fixed = rep.max == Some(rep.min);
                if !is_fixed && idx != 0 && idx != nparts - 1 {
                    return None;
                }
                let sub = strip_captures(&rep.sub);
                let norm = match sub.kind() {
                    HirKind::Class(regex_syntax::hir::Class::Bytes(cb)) => {
                        let ranges: Vec<(u8, u8)> =
                            cb.ranges().iter().map(|r| (r.start(), r.end())).collect();
                        if ranges.iter().any(|&(lo, hi)| lo <= sep && sep <= hi) {
                            return None;
                        }
                        normalize_ranges(ranges)?
                    }
                    HirKind::Literal(lit) if lit.0.len() == 1 && lit.0[0] != sep => {
                        vec![(lit.0[0], lit.0[0])]
                    }
                    _ => return None,
                };
                let count = rep.min as usize;
                if sets.len().saturating_add(count) > MAX_ANCHORED_FACTOR {
                    return None;
                }
                if norm.len() == 1 && norm[0].0 == norm[0].1 {
                    lit_count += count;
                } else {
                    has_class = true;
                }
                for _ in 0..count {
                    sets.push(norm.clone());
                }
                if !is_fixed {
                    any_variable = true;
                }
            }
            _ => return None,
        }
    }

    if !has_class || sets.len() < 2 {
        return None;
    }
    if sets.len() > MAX_FACTOR && lit_count < 2 {
        return None;
    }
    let exact_span = !any_variable;
    Some(ClassFactor::compile(sets, true, exact_span))
}

/// What a node contributes to a class factor.
enum FactorPart {
    /// These positions, and the factor may continue past the node.
    Positions(Vec<Vec<(u8, u8)>>),
    /// These positions, and the factor ends here: the node may be followed by
    /// text of its own.
    PositionsThenMore(Vec<Vec<(u8, u8)>>),
    /// The node contributes nothing and the factor continues.
    Nothing,
    /// The node cannot take part in a factor.
    No,
}

/// The class factor of the pattern, or `None` when it has none worth testing.
///
/// Prefers an exact factor (which settles records or exact spans without any
/// automaton); otherwise extracts the best necessary contiguous factor.
fn class_factor(hir: &Hir, sep: u8) -> Option<ClassFactor> {
    if let Some(exact) = extract_exact_factor(hir, sep) {
        return Some(exact);
    }
    let mut best: Vec<Vec<(u8, u8)>> = Vec::new();
    let mut run: Vec<Vec<(u8, u8)>> = Vec::new();
    collect_factor(hir, sep, &mut run, &mut best);
    if best.len() < 2 || best.len() > MAX_FACTOR {
        return None;
    }
    Some(ClassFactor::compile(best, false, false))
}

/// Walk the pattern, keeping the run of class positions that is open and the
/// best run found so far.
fn collect_factor(hir: &Hir, sep: u8, run: &mut Vec<Vec<(u8, u8)>>, best: &mut Vec<Vec<(u8, u8)>>) {
    match hir.kind() {
        HirKind::Concat(parts) => {
            for p in parts {
                match factor_part(p, sep) {
                    FactorPart::Positions(mut ps) => run.append(&mut ps),
                    FactorPart::PositionsThenMore(mut ps) => {
                        run.append(&mut ps);
                        keep_factor(best, std::mem::take(run));
                    }
                    FactorPart::Nothing => {}
                    FactorPart::No => keep_factor(best, std::mem::take(run)),
                }
            }
            keep_factor(best, std::mem::take(run));
        }
        _ => {
            match factor_part(hir, sep) {
                FactorPart::Positions(mut ps) | FactorPart::PositionsThenMore(mut ps) => {
                    // The node's own positions are a factor of their own, and the
                    // run around them ends here.
                    keep_factor(best, std::mem::take(run));
                    keep_factor(best, std::mem::take(&mut ps));
                }
                FactorPart::Nothing => {}
                FactorPart::No => keep_factor(best, std::mem::take(run)),
            }
        }
    }
}

/// Keep the better of the two candidate factors.
///
/// The first position decides how the factor is tested: a narrow first set makes
/// the candidate scan cheap, and it is what the test spends. A run of one
/// position is dropped, because the first-byte set already asks that question
/// and answers it for less.
fn keep_factor(best: &mut Vec<Vec<(u8, u8)>>, cand: Vec<Vec<(u8, u8)>>) {
    if cand.len() < 2 {
        return;
    }
    if best.is_empty() {
        *best = cand;
        return;
    }
    let cw = set_width(&cand[0]);
    let bw = set_width(&best[0]);
    if cw < bw || (cw == bw && cand.len() > best.len()) {
        *best = cand;
    }
}

/// How many bytes a set covers.
fn set_width(ranges: &[(u8, u8)]) -> u32 {
    ranges
        .iter()
        .map(|&(lo, hi)| hi as u32 - lo as u32 + 1)
        .sum()
}

/// The class positions a node contributes, and whether the factor may continue
/// past it.
///
/// Only class positions are used. A literal is a run of exact bytes, which the
/// literal prefilter already looks for and finds with a substring search, so a
/// factor of literals would say nothing the prefilter does not.
fn factor_part(hir: &Hir, sep: u8) -> FactorPart {
    match hir.kind() {
        HirKind::Empty => FactorPart::Nothing,
        HirKind::Class(regex_syntax::hir::Class::Bytes(cb)) => {
            let ranges: Vec<(u8, u8)> = cb.ranges().iter().map(|r| (r.start(), r.end())).collect();
            // A class holding the separator could match across records, so it
            // cannot be a position of a per-record factor.
            if ranges.iter().any(|&(lo, hi)| lo <= sep && sep <= hi) {
                return FactorPart::No;
            }
            // A class too wide to test cheaply settles nothing, and a class with
            // too many ranges is not a filter.
            match normalize_ranges(ranges) {
                Some(r) => FactorPart::Positions(vec![r]),
                None => FactorPart::No,
            }
        }
        // A Unicode class is not a byte set, and the engine searches bytes.
        HirKind::Class(regex_syntax::hir::Class::Unicode(_)) => FactorPart::No,
        // A literal is the prefilter's business.
        HirKind::Literal(_) => FactorPart::No,
        HirKind::Concat(parts) => {
            let mut acc: Vec<Vec<(u8, u8)>> = Vec::new();
            for p in parts {
                match factor_part(p, sep) {
                    FactorPart::Positions(mut ps) => acc.append(&mut ps),
                    FactorPart::PositionsThenMore(mut ps) => {
                        acc.append(&mut ps);
                        return FactorPart::PositionsThenMore(acc);
                    }
                    FactorPart::Nothing => {}
                    FactorPart::No => return FactorPart::No,
                }
            }
            FactorPart::Positions(acc)
        }
        HirKind::Repetition(rep) => {
            // A repetition that may match nothing is not required to be there.
            if rep.min == 0 {
                return FactorPart::No;
            }
            let FactorPart::Positions(ps) = factor_part(&rep.sub, sep) else {
                return match factor_part(&rep.sub, sep) {
                    FactorPart::Nothing => FactorPart::Nothing,
                    _ => FactorPart::No,
                };
            };
            let width = ps.len();
            if width == 0 {
                return FactorPart::Nothing;
            }
            let total = width.saturating_mul(rep.min as usize);
            if total > MAX_FACTOR {
                return FactorPart::No;
            }
            let mut out = Vec::with_capacity(total);
            for _ in 0..rep.min {
                out.extend(ps.iter().cloned());
            } // The repetition may be followed by more of itself, so the factor
              // ends at the copies the pattern requires.
            match rep.max {
                Some(max) if max <= rep.min => FactorPart::Positions(out),
                _ => FactorPart::PositionsThenMore(out),
            }
        }
        HirKind::Capture(cap) => factor_part(&cap.sub, sep),
        // An alternation matches one branch, and a look-around consumes
        // nothing: neither can be part of a run of positions.
        _ => FactorPart::No,
    }
}

// ────────────────────────────────────────────────────────────────────────────
// Program
// ────────────────────────────────────────────────────────────────────────────

pub enum Engines {
    /// Every pattern is a literal: a candidate hit *is* a match.
    Fixed(LitSet),
    /// A regex, optionally with a literal prefilter that narrows candidates.
    Re { re: ReEngine, pre: Option<LitSet> },
    /// `-P`: a backtracking pattern, verified one record at a time.
    Pcre2(Pcre2Engine),
}

/// The hand-built flat DFA, built when a search first asks for it.
///
/// Determinizing a pattern is a fixed cost proportional to its automaton, paid
/// before any byte is read: on this host, 1 ms for a 66-state pattern, 5 ms for
/// a 400-bound repetition and 36 ms for a 1600-bound one. A search that never
/// reaches a buffer the pattern can occur in never needs the table, so the build
/// waits for the first caller that does instead of happening at compile time.
///
/// The whole program is shared, so one build serves every thread and every
/// buffer, and `get_ref` is safe to call from the scan's hot paths.
pub struct DenseSlot {
    /// What `build_dense` needs, kept because the build can happen long after
    /// the pattern was compiled. `None` for a pattern that gets no table: one
    /// that can match the record separator, a non-`\n` separator, or a literal
    /// or PCRE2 pattern, none of which use one.
    src: Option<(Box<str>, bool, u8, usize)>,
    built: OnceLock<Option<Arc<Dense>>>,
}

impl DenseSlot {
    /// A slot that has nothing to build.
    fn none() -> Self {
        DenseSlot {
            src: None,
            built: OnceLock::new(),
        }
    }

    /// A slot that builds `pat`'s flat table on the first `get`.
    fn deferred(pat: &str, ci: bool, sep: u8, size_limit: usize) -> Self {
        DenseSlot {
            src: Some((pat.into(), ci, sep, size_limit)),
            built: OnceLock::new(),
        }
    }

    /// The flat table, determinizing the pattern on the first call that asks.
    ///
    /// Borrowed rather than cloned because the record path asks once per
    /// candidate line, where cloning would be an atomic increment each time.
    pub fn get_ref(&self) -> Option<&Arc<Dense>> {
        self.built
            .get_or_init(|| match self.src.as_ref() {
                Some((pat, ci, sep, size_limit)) => build_dense(pat, *ci, *sep, *size_limit),
                None => None,
            })
            .as_ref()
    }

    /// Whether this pattern gets a flat table at all, without building one.
    pub fn has_table(&self) -> bool {
        match self.built.get() {
            Some(built) => built.is_some(),
            None => self.src.is_some(),
        }
    }

    /// Whether a build is still ahead of this pattern.
    ///
    /// The first-byte test exists to avoid determinizing, so it stops being
    /// worth a pass of its own once the table is there: a buffer the pattern
    /// cannot occur in then ends at the walk's own skip, at the same cost, and
    /// the test would be a second scan of every buffer in the tree for nothing.
    /// A pattern that never gets a table never reaches that point, so it keeps
    /// the test for every buffer.
    pub fn pending_build(&self) -> bool {
        self.built.get().is_none()
    }
}

pub struct Program {
    pub engines: Engines,
    /// Capture-group names, for `--replace`'s `$name` and `${name}`. A literal
    /// search has no groups, so this is empty for one.
    pub names: HashMap<String, usize>,
    /// Hand-built flat DFA, for the dense whole-region pass and for verifying a
    /// single line without the lazy DFA's per-call setup.
    pub dense: DenseSlot,
    /// Backward automaton for a pattern that ends in a literal, which settles a
    /// candidate record without walking it from its start. See `RevSuffix`.
    pub rev: Option<Arc<RevSuffix>>,
    /// Counter for a pattern of the form `<class>+ <literal>`, which the modes
    /// that only need how many matches a record holds use in place of asking the
    /// engine for each one. See `SuffixCount`.
    pub count_suffix: Option<Arc<SuffixCount>>,
    /// The regex may be verified one line at a time (no absolute anchor).
    pub verify_per_line: bool,
    /// The pattern matches the empty string and has no look-around, so it
    /// matches at every position of every line. Nothing has to be verified.
    pub every_line: bool,
    /// The pattern can match the record separator byte this run uses, so a
    /// search for it cannot be answered one record at a time.
    pub matches_sep: bool,
    /// The bytes that can begin a match, when they are cheap to test.
    pub first_set: Option<FirstSet>,
    /// A run of byte classes every match must contain, when the pattern has one
    /// worth testing. This is the stronger of the two necessary conditions on a
    /// record: the first set asks for one byte, the factor asks for the shape
    /// the pattern needs.
    pub class_factor: Option<ClassFactor>,
    /// The pattern asserts a line boundary (`^` or `$` under `-U`'s multi-line
    /// mode). What needs this is `-U --json`'s object boundary, which ripgrep
    /// draws differently for these patterns: see `scan_multiline`.
    pub line_anchor: bool,
}

impl Program {
    /// Whether `buf` is proved to hold no match by the pattern's first byte set.
    ///
    /// Every match begins with a byte from that set, so a buffer holding none of
    /// them cannot match anything — whatever engine the pattern would have been
    /// given, and whether or not the search is anchored. The set exists only for
    /// a pattern that must consume a byte, so a pattern that can match the empty
    /// string is never answered for here.
    ///
    /// The test is one vector pass, and it is what keeps `dense` from being
    /// determinized for corpus the pattern cannot occur in.
    pub fn buffer_cannot_match(&self, buf: &[u8]) -> bool {
        if let Some(fs) = self.first_set.as_ref() {
            if simd::first_in_ranges(buf, &fs.ranges).is_none() {
                return true;
            }
        }
        // The class factor is the stronger condition, and unlike the first-byte
        // test it has to read the whole buffer: it proves absence rather than
        // stopping at the first hit. So it is asked second, after the cheap test
        // has let the buffer through.
        //
        // It is asked only where the scan it guards is the expensive one. A
        // pattern with a literal prefilter is searched by `memmem`, at about
        // 33 GB/s on this host, while the factor's own pass is about 9.5 GB/s —
        // so there the factor would cost three times the scan it replaces, and
        // the search is better off. A pattern without one is searched by the
        // flat table or the record walk, at about 2 GB/s, and there the factor
        // is the cheaper of the two. This is the sieve rule the cost model
        // states — a sieve is worth running while the thing it guards is still
        // expensive — with the route's throughput as the measurement.
        match self.class_factor.as_ref() {
            Some(f) if self.has_no_prefilter() => !f.contains(buf),
            _ => false,
        }
    }

    /// Whether the pattern has no literal every match must contain.
    ///
    /// A pattern that does has one is searched by a substring scan, which is the
    /// fast route; a pattern that does not is searched by the automaton.
    fn has_no_prefilter(&self) -> bool {
        matches!(&self.engines, Engines::Re { pre: None, .. })
    }
}

/// Build the fastest engine set that matches `patterns` under the given options.
/// What a pattern is compiled under: the flags that change the language and the
/// record separator the scanner works with.
#[derive(Clone, PartialEq, Eq, Hash)]
pub struct Build {
    pub ci: bool,
    pub word: bool,
    pub line_regexp: bool,
    pub fixed: bool,
    pub sep: u8,
    /// `-U`: a match may span records, so the pattern is applied to the whole
    /// buffer and nothing may assume a match lies inside one record.
    pub multiline: bool,
    /// `--multiline-dotall`: `.` may match the record separator.
    pub dotall: bool,
    /// `-P`: compile with PCRE2 instead of the automaton engines.
    pub pcre2: bool,
    /// `-P` searches in UTF mode with Unicode character properties, which
    /// `--no-pcre2-unicode` turns off for both at once. PCRE2 makes UTF and
    /// Unicode properties two options; this treats them as one, because a
    /// pattern compiled for bytes should not keep Unicode's property tables.
    pub pcre2_unicode: bool,
    /// `--regex-size-limit`: the size past which the pattern's automaton is not
    /// compiled at all. `None` keeps this build's own default, which is where
    /// the flag's purpose lies — a pattern ripgrep compiles (`a{1000000}`, for
    /// one) was refused here with no way to raise the ceiling.
    pub regex_size_limit: Option<usize>,
    /// `--dfa-size-limit`: the size past which the hand-built flat table is not
    /// built, and the search falls back to the per-record engine. `None` keeps
    /// this build's own default, as above.
    pub dfa_size_limit: Option<usize>,
}

/// The automaton size a pattern may reach before it is refused, when
/// `--regex-size-limit` does not say. ripgrep's default is 100 MiB; this one is
/// where the tables this binary builds were measured to be affordable, and the
/// flag is what raises it.
pub const NFA_DEFAULT: usize = 10 << 20;

/// The flat table's own ceiling when `--dfa-size-limit` does not say.
pub const DFA_DEFAULT: usize = 4 << 20;

/// The backward automaton's ceiling, which is its own because that automaton is
/// built from a prefix and is meant to be small.
pub const REV_DFA_DEFAULT: usize = 1 << 20;

/// `-U` is what makes a pattern that matches the record separator usable, so
/// without it such a pattern is an error rather than a search that can never
/// match. The separator is the run's own: under `--null-data` NUL ends a record
/// and a literal newline is an ordinary byte. Only a literal separator counts: a
/// class that includes it (`[\n]`) still matches the records that carry its
/// other bytes.
fn literal_sep(hir: &Hir, sep: u8) -> bool {
    match hir.kind() {
        HirKind::Literal(lit) => lit.0.contains(&sep),
        HirKind::Concat(v) | HirKind::Alternation(v) => v.iter().any(|h| literal_sep(h, sep)),
        HirKind::Repetition(r) => literal_sep(&r.sub, sep),
        HirKind::Capture(c) => literal_sep(&c.sub, sep),
        _ => false,
    }
}

/// The message for a pattern the parser refused.
///
/// `pat` is the pattern as this binary compiles it, which is the shape ripgrep
/// compiles too: every pattern in a non-capturing group, joined by `|`, with the
/// word and line wrappers around the lot. The parser's own reading of it — the
/// pattern, a caret under the byte it stopped at, and the reason — is the
/// message, so a caller that reads ripgrep's diagnostics (`regex parse error` is
/// how they are told from other failures) reads the same one here.
fn pattern_error(pat: &str) -> String {
    // The two constructs the automaton refuses are the ones the backtracking
    // engine exists for, and ripgrep's message tells the caller so. The advice
    // is ripgrep's own text, appended after the parser's reading of the
    // pattern, and it is what turns a refusal into an instruction.
    const PCRE2_ADVICE: &str = "\nConsider enabling PCRE2 with the --pcre2 flag, \
        which can handle backreferences\nand look-around.\n";
    let advice = |e: &regex_syntax::Error| match e {
        regex_syntax::Error::Parse(e) => match e.kind() {
            regex_syntax::ast::ErrorKind::UnsupportedBackreference
            | regex_syntax::ast::ErrorKind::UnsupportedLookAround => PCRE2_ADVICE,
            _ => "",
        },
        regex_syntax::Error::Translate(_) => "",
        _ => "",
    };
    match regex_syntax::ParserBuilder::new()
        .utf8(false)
        .unicode(false)
        .multi_line(true)
        .build()
        .parse(pat)
    {
        Err(e) => format!("maxgrep: {e}\n{}", advice(&e)),
        // The pattern is the one that failed to compile above, so this parse
        // cannot succeed on its own: the failure was the compiled form's own
        // limit, which has no parse to report.
        Ok(_) => "maxgrep: error parsing pattern\n".to_string(),
    }
}

/// Cached program builder for resident shells and repeated CLI invocations.
///
/// Keyed by `(patterns, Build, table_states)` in a 32-entry MRU table so
/// repeated regex/literal queries skip HIR parsing, automaton compilation, and
/// SIMD mask building while keeping `ReEngine::id` identical (preserving
/// thread-local `regex_automata::meta::Cache` warmth).
pub fn build_cached(patterns: &[Vec<u8>], b: &Build) -> Result<Arc<Program>, String> {
    const CAP: usize = 32;
    #[derive(PartialEq, Eq)]
    struct Key {
        patterns: Vec<Vec<u8>>,
        build: Build,
        table_states: (usize, usize),
    }
    static CACHE: OnceLock<Mutex<Vec<(Key, Arc<Program>)>>> = OnceLock::new();
    let table_states = crate::budget::table_states();
    // Skip caching giant `-f` pattern lists (> 64 patterns or > 8 KiB total)
    // so large pattern files never bloat resident memory.
    let cacheable = patterns.len() <= 64
        && patterns.iter().map(Vec::len).sum::<usize>() <= 8192;
    if cacheable {
        let mu = CACHE.get_or_init(|| Mutex::new(Vec::with_capacity(CAP)));
        let mut g = mu.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(pos) = g.iter().position(|(k, _)| {
            k.table_states == table_states
                && k.build == *b
                && k.patterns.len() == patterns.len()
                && k.patterns.iter().zip(patterns.iter()).all(|(a, b)| a == b)
        }) {
            let entry = g.remove(pos);
            let prog = Arc::clone(&entry.1);
            g.push(entry);
            return Ok(prog);
        }
    }
    let prog = Arc::new(build(patterns, b)?);
    if cacheable {
        let mu = CACHE.get_or_init(|| Mutex::new(Vec::with_capacity(CAP)));
        let mut g = mu.lock().unwrap_or_else(|e| e.into_inner());
        if g.len() >= CAP {
            g.remove(0);
        }
        g.push((
            Key {
                patterns: patterns.to_vec(),
                build: b.clone(),
                table_states,
            },
            Arc::clone(&prog),
        ));
    }
    Ok(prog)
}

pub fn build(patterns: &[Vec<u8>], b: &Build) -> Result<Program, String> {
    let Build {
        ci,
        word,
        line_regexp,
        fixed,
        sep,
        multiline,
        dotall,
        pcre2,
        regex_size_limit,
        dfa_size_limit,
        ..
    } = *b;
    let nfa_limit = regex_size_limit.unwrap_or(NFA_DEFAULT);
    let table_limit = dfa_size_limit.unwrap_or(DFA_DEFAULT);
    let rev_limit = dfa_size_limit.unwrap_or(REV_DFA_DEFAULT);
    // Literal fast path: `-F`, or a pattern with no metacharacter. SIMD beats
    // any automaton for these, and they are what a code search mostly asks for.
    //
    // Under `-P` it is taken only where the two engines cannot be told apart: a
    // literal set with no case folding and no `-w` matches exactly the bytes
    // PCRE2 would, because it is PCRE2's Unicode folding and its `(?<!\w)` word
    // test that the literal engine does not reproduce. A pattern with a newline
    // byte is left to PCRE2 as well, since a literal search would have to
    // decide what a record is.
    let all_literal = patterns.iter().all(|p| pattern_is_literal(p));
    // A size limit is a promise about the compiled regex, and ripgrep keeps it
    // for every pattern: it compiles one whatever the pattern looks like. The
    // literal fast paths build no automaton, so under an explicit
    // `--regex-size-limit` they are skipped and the pattern goes to the compile
    // below, where the same limit is applied. Left unset, the fast paths stand
    // and the flag's ceiling bounds only the automaton. A pattern that is not
    // valid UTF-8 has no other engine, so its fast path stays.
    let size_limited =
        regex_size_limit.is_some() && patterns.iter().all(|p| std::str::from_utf8(p).is_ok());
    // `fn|const|let` is an alternation of literals, and it should not pay for a
    // HIR parse and an automaton when the raw text already says so. The parsed
    // form below catches the same language written with grouping or escapes;
    // this catches the shape an agent writes.
    let raw_alt = if fixed || all_literal {
        None
    } else {
        literal_alternation_raw(patterns, ci)
    };
    if !size_limited
        && (fixed || all_literal || raw_alt.is_some())
        && !patterns.iter().any(|p| p.contains(&b'\n'))
        && !(pcre2 && (ci || word))
    {
        let pats: &[Vec<u8>] = raw_alt.as_deref().unwrap_or(patterns);
        if let Some(ls) = LitSet::new(pats, ci, word, line_regexp) {
            // Only attach a deferred flat DFA when the alternation fell back to
            // the byte-at-a-time Aho-Corasick automaton. SIMD Packed and CiTeddy
            // already run at memory bandwidth, so building a DFA table on a few
            // dense chunks wastes ~15–20 ms of serial startup time.
            let dense = if raw_alt.is_some()
                && ls.is_automaton()
                && !multiline
                && !word
                && !line_regexp
                && sep == b'\n'
            {
                match std::str::from_utf8(&patterns[0]) {
                    Ok(p) => DenseSlot::deferred(p, ci, sep, table_limit),
                    Err(_) => DenseSlot::none(),
                }
            } else {
                DenseSlot::none()
            };
            return Ok(Program {
                engines: Engines::Fixed(ls),
                names: HashMap::new(),
                dense,
                rev: None,
                count_suffix: None,
                // A literal search is a match at a position, which under `-U`
                // says nothing about which record carries it.
                verify_per_line: !multiline,
                every_line: false,
                // `\n` never reaches this path, so this is false under the
                // default separator; see `literal_matches_sep`.
                matches_sep: literal_matches_sep(pats, sep),
                first_set: None,
                // A literal is exact bytes, which the literal prefilter already
                // looks for.
                class_factor: None,
                // A literal has no assertion of its own.
                line_anchor: false,
            });
        }
    }
    if pcre2 {
        return build_pcre2(patterns, b);
    }

    // Regex path.
    let mut alt = String::new();
    for (i, p) in patterns.iter().enumerate() {
        if i > 0 {
            alt.push('|');
        }
        let s = std::str::from_utf8(p)
            .map_err(|_| "pattern is not valid UTF-8 (only -F accepts raw bytes)".to_string())?;
        alt.push_str("(?:");
        // `-F` reaches this path only when a pattern holds a newline byte, and
        // then every byte of it is a literal: escaping it is what keeps the
        // regex engine from reading a metacharacter inside a fixed string.
        let text = if fixed {
            regex_syntax::escape(s)
        } else {
            s.to_string()
        };
        alt.push_str(&text);
        alt.push(')');
    }
    // `-w` is stated in the pattern as the half boundaries ripgrep uses:
    // `\b{start-half}` holds where the byte before is not a word byte and
    // `\b{end-half}` where the byte after is not, which is "no word byte on
    // either side" and not `\b`'s transition — `\b-2\b` cannot match the `-2` of
    // `foo -2 bar`, where `-w` can. Stated inside the pattern rather than tested
    // on the match afterwards, because leftmost-first chooses among the
    // pattern's alternatives and lengths with the boundary already known: a
    // test after the fact rejected the `a` that `a|ab` prefers in `ab` and
    // never saw the `ab` behind it, and rejected the `a-` of `[a-z]-?` in `a-b`
    // where the `a` before it is a word.
    let mut pat = alt;
    if line_regexp {
        pat = format!("^(?:{})$", pat);
    } else if word {
        pat = format!(r"\b{{start-half}}(?:{})\b{{end-half}}", pat);
    }

    let parse = |ci: bool| -> Option<Hir> {
        regex_syntax::ParserBuilder::new()
            .utf8(false)
            .unicode(false)
            .multi_line(true)
            .dot_matches_new_line(dotall)
            .case_insensitive(ci)
            .build()
            .parse(&pat)
            .ok()
    };

    // `-i` folds literals into classes, which would hide them from the
    // extractor; the case-sensitive parse keeps them as literal bytes and the
    // prefilter is then matched case-insensitively.
    let probe = parse(false).or_else(|| parse(true));
    if !multiline {
        if let Some(h) = probe.as_ref() {
            if literal_sep(h, sep) {
                // The message names the separator the run uses, because that is
                // the byte the search cannot match without `-U`.
                let named = if sep == 0 { "\\0" } else { "\\n" };
                return Err(format!(
                    "maxgrep: the literal \"{named}\" is not allowed in a regex\n\n\
                     Consider enabling multiline mode with the --multiline flag (or -U for short).\n\
                     When multiline mode is enabled, new line characters can be matched.\n"
                ));
            }
        }
    }
    // The language the engine actually runs. The parse above prefers the
    // case-sensitive form because `-i` folds a literal into a class and the
    // literal extractor needs literal bytes; under `-i` that is a different
    // language — `[a-z]+` matches `ABC` — and the first byte set is a necessary
    // condition for a match, so it has to be read off this one.
    let effective = if ci {
        parse(true).or_else(|| probe.clone())
    } else {
        probe.clone()
    };
    // An alternation whose branches are all literals is a literal set, and the
    // literal engine is cheaper than an automaton both to build and to run: an
    // agent's usual `fn|const|let` cost 0.8–1.9 ms more on 3–97 KB inputs and
    // 5.5 ms on 181 KB under the regex path. The fast path is taken only where
    // the two engines are indistinguishable:
    //
    // - no branch may be a prefix of another, because two branches matching at
    //   one position would be ordered by length rather than by the branch that
    //   was written first, which is what `-o`, colour and the `-x` end anchor
    //   read;
    // - every branch is at least two bytes, the length below which a
    //   one-byte jump is cheaper than an automaton;
    // - `-w` and `-x` are excluded because their wrapped pattern is no longer a
    //   pure alternation; both keep the existing engines.
    if !size_limited && !multiline && !word && !line_regexp {
        if let Some(pats) = probe.as_ref().and_then(|h| pure_literal_alternation(h, ci)) {
            if let Some(ls) = LitSet::new(&pats, ci, false, false) {
                let dense = if sep == b'\n' && ls.is_automaton() {
                    DenseSlot::deferred(&pat, ci, sep, table_limit)
                } else {
                    DenseSlot::none()
                };
                return Ok(Program {
                    engines: Engines::Fixed(ls),
                    names: HashMap::new(),
                    dense,
                    rev: None,
                    count_suffix: None,
                    verify_per_line: true,
                    every_line: false,
                    // A branch carrying `\n` is rejected by
                    // `pure_literal_alternation`, so this is false under the
                    // default separator; see `literal_matches_sep`.
                    matches_sep: literal_matches_sep(&pats, sep),
                    first_set: None,
                    // A branch is exact bytes, which the literal engine already
                    // looks for.
                    class_factor: None,
                    line_anchor: false,
                });
            }
        }
    }
    let mut every_line = false;
    let mut first_set: Option<FirstSet> = None;
    let mut factor: Option<ClassFactor> = None;
    let mut line_anchor = false;
    let (verify_per_line, dense) = match &probe {
        Some(h) => {
            let abs = has_abs_anchor(h);
            line_anchor = has_line_anchor(h);
            // No table under `-w`: the table answers "this record holds a
            // match" without saying where it is, and the boundary test needs
            // the match's own two ends. A table over the pattern alone would
            // accept every record the boundary test then has to reject, so the
            // record walk is what settles these records.
            let dense = if sep == b'\n' && !multiline && !word && !can_match_newline(h) {
                DenseSlot::deferred(&pat, ci, sep, table_limit)
            } else {
                DenseSlot::none()
            };
            // A pattern that can match the empty string and carries no
            // look-around is satisfied at every position, so every line is
            // selected and no verification is needed at all. One that can
            // match empty *with* a look-around (`x*$`) is not "every line",
            // but its match may begin without consuming any byte, so a
            // first-byte filter would reject lines the pattern accepts: no
            // first set may be built for any pattern that can match empty.
            //
            // Nothing is settled without the regex under `-w`: an empty match
            // is on a word boundary only where neither of the bytes around it
            // is a word byte, which is a question about the record and not
            // about the pattern's own language.
            let props = h.properties();
            every_line = !word && props.minimum_len() == Some(0) && props.look_set().is_empty();
            if !every_line && props.minimum_len() != Some(0) {
                if let Some(eh) = effective.as_ref() {
                    let mut raw = Vec::new();
                    if first_bytes(eh, &mut raw) {
                        if let Some(ranges) = normalize_ranges(raw) {
                            first_set = Some(FirstSet {
                                ranges,
                                exact: matches!(eh.kind(), HirKind::Class(_)),
                            });
                        }
                    }
                    // The class factor is read off the same effective pattern,
                    // for the same reason: under `-i` the language that runs is
                    // the folded one, and a factor read off the case-sensitive
                    // parse would name bytes the engine never sees.
                    factor = class_factor(eh, sep);
                }
            }
            (!abs && !multiline, dense)
        }
        None => (!multiline, DenseSlot::none()),
    };

    let re = regex_automata::meta::Regex::builder()
        .syntax(
            syntax::Config::new()
                .utf8(false)
                .unicode(false)
                .multi_line(true)
                .dot_matches_new_line(dotall)
                .case_insensitive(ci),
        )
        .configure(
            regex_automata::meta::Config::new()
                .dfa(false)
                // An empty match may sit between the bytes of a multi-byte
                // character, because the haystack is bytes and not necessarily
                // UTF-8 at all. Left at its default, the engine skips to the
                // next character boundary and loses those positions — which is
                // where `-o 'x*'` in a file of multi-byte lines differs from
                // a boundary-respecting scan, by one record per character.
                .utf8_empty(false)
                .nfa_size_limit(Some(nfa_limit))
                .hybrid_cache_capacity(2 << 20),
        )
        .build(&pat)
        .map_err(|e| match e.size_limit() {
            // The flag names the ceiling and this message names the flag's
            // number, which is how a caller learns that raising the flag is the
            // fix. A parse error has its own message; this failure has no parse.
            Some(limit) => {
                format!("maxgrep: compiled regex exceeds size limit of {limit}\n")
            }
            None => pattern_error(&pat),
        })?;

    // A prefilter is only usable when the match must sit on the line that
    // carries the literal, which an absolute anchor breaks.
    //
    // The literal may be a single byte. `[a-z]+@[a-z]+` must contain `@`, and
    // jumping between the bytes that do occur is what makes such a pattern
    // cheap; requiring three bytes left it with no prefilter at all, so the
    // whole buffer was searched for a pattern that matches almost nowhere. A
    // literal most lines carry is the opposite case, and `literal_is_dense`
    // decides it per buffer.
    let pre = if verify_per_line {
        probe
            .as_ref()
            .and_then(|h| required_literals(h, 1, 64))
            .and_then(|lits| {
                if ci && lits.iter().any(|l| l.iter().any(|&b| b >= 0x80)) {
                    return None;
                }
                LitSet::new(&lits, ci, false, false)
            })
    } else {
        None
    };

    // A pattern ending in a literal can be settled by running what precedes that
    // literal backward from it, which is what `scan_jump` does instead of
    // walking the record from its start. The prefilter has to be that same
    // literal and nothing else: a hit of another length would be read as this
    // one, and a pattern whose literal is not what the prefilter extracts has no
    // backward proof.
    //
    // Not under `-w`: the backward proof says the record holds a match and says
    // nothing about where the match begins, which is the end the boundary test
    // reads.
    let rev = if verify_per_line && !ci && !word && pre.is_some() {
        probe.as_ref().and_then(|h| {
            let (prefix, lit) = trailing_literal(h)?;
            let lits = required_literals(h, 1, 64)?;
            if lits.len() != 1 || lits[0] != lit {
                return None;
            }
            build_rev_suffix(&prefix, &lit, rev_limit)
        })
    } else {
        None
    };

    // A pattern of the form `<class>+ <literal>` can count its matches without
    // the engine, but only when the literal the prefilter scans for is the
    // literal it ends with and nothing about the search folds case or anchors
    // the match.
    let count_suffix = if verify_per_line && !ci && !word && !line_regexp && pre.is_some() {
        probe.as_ref().and_then(|h| {
            let counter = suffix_count_of(h)?;
            let lits = required_literals(h, 1, 64)?;
            if lits.len() != 1 || lits[0].as_slice() != &counter.lit[..] {
                return None;
            }
            Some(Arc::new(counter))
        })
    } else {
        None
    };

    let names = re
        .group_info()
        .all_names()
        .filter_map(|(_, i, n)| n.map(|n| (n.to_string(), i)))
        .collect();

    // Whether the compiled language holds the record separator, which is what
    // decides between a count over the whole buffer and a count per record.
    // `probe` is the pattern as it was wrapped, so `-x`'s anchors and `-w`'s half
    // boundaries are already part of the language asked about; neither adds a
    // byte. The case-sensitive parse answers it under `-i` too, because folding
    // maps letters to letters and a separator is not one.
    //
    // A pattern with no HIR at all is one whose compile failed just below, so
    // this value is never read; the conservative `true` says so.
    let matches_sep = probe.as_ref().is_none_or(|h| can_match_byte(h, sep));

    Ok(Program {
        engines: Engines::Re {
            re: ReEngine::new(re),
            pre,
        },
        names,
        dense,
        rev,
        count_suffix,
        verify_per_line,
        every_line,
        matches_sep,
        first_set,
        class_factor: factor,
        line_anchor,
    })
}

/// The HIR of the pattern set `build_pcre2` compiles, for the one question about
/// a backtracking pattern that can still be answered statically: whether it can
/// consume the record separator.
///
/// The text read here is the one the non-PCRE2 path builds — every pattern in
/// `(?:)`, escaped under `-F`, joined by `|` — rather than the PCRE2 text itself,
/// because `-w`'s `(?<!\w)` and `-x`'s `(?m:^)` are syntax `regex-syntax` does
/// not carry. Neither wrapper can widen the language, so leaving them out can
/// only report "can match the separator" for a pattern that a wrapper then
/// rejects: the answer is never a wrong false.
///
/// `None` when the pattern is not in the language `regex-syntax` reads at all —
/// a backreference, a look-around, a recursion — which is exactly the set only
/// PCRE2 can answer.
fn pcre2_hir(patterns: &[Vec<u8>], b: &Build) -> Option<Hir> {
    let mut alt = String::new();
    for (i, p) in patterns.iter().enumerate() {
        if i > 0 {
            alt.push('|');
        }
        alt.push_str("(?:");
        // The patterns were checked as UTF-8 before this is called; a caller
        // that skipped it gets `None`, which reads as "cannot be answered".
        let s = std::str::from_utf8(p).ok()?;
        alt.push_str(&if b.fixed {
            regex_syntax::escape(s)
        } else {
            s.to_string()
        });
        alt.push(')');
    }
    regex_syntax::ParserBuilder::new()
        .utf8(false)
        .unicode(false)
        .multi_line(b.multiline)
        .dot_matches_new_line(b.dotall)
        .case_insensitive(b.ci)
        .build()
        .parse(&alt)
        .ok()
}

/// Compile `-P` with PCRE2.
///
/// Each pattern is wrapped in `(?:)`, the set is joined by `|`, and `-x` or `-w`
/// wraps the whole of it, so a pattern either compiles or is refused with the
/// byte offset PCRE2 itself reports.
#[cfg(feature = "pcre2")]
fn build_pcre2(patterns: &[Vec<u8>], b: &Build) -> Result<Program, String> {
    let mut pats = Vec::with_capacity(patterns.len());
    for p in patterns {
        let s = std::str::from_utf8(p)
            .map_err(|_| "pattern is not valid UTF-8 (only -F accepts raw bytes)".to_string())?;
        pats.push(match b.fixed {
            true => format!("(?:{})", pcre2::escape(s)),
            false => format!("(?:{})", s),
        });
    }
    let mut pat = pats.join("|");
    if b.line_regexp {
        pat = format!(r"(?m:^)(?:{})(?m:$)", pat);
    } else if b.word {
        // The look-around form rather than `\b`: `\b-2\b` cannot match the `-2`
        // in `foo -2 bar`, where `-w` can, and `\w` is a Unicode class here
        // because this engine runs in Unicode mode.
        pat = format!(r"(?<!\w)(?:{})(?!\w)", pat);
    }

    let mut builder = pcre2::bytes::RegexBuilder::new();
    builder
        .caseless(b.ci)
        // `multi_line` only under `-U`, because without it every record is its
        // own subject: that is what makes `^`, `$` and `\A` record-relative,
        // and it is what makes the anchors record-relative.
        .multi_line(b.multiline)
        .dotall(b.dotall)
        .utf(b.pcre2_unicode)
        .ucp(b.pcre2_unicode);
    // The JIT is what makes one backtracking call per record affordable, and it
    // is the choice that makes a record its own subject.
    builder.jit_if_available(true);
    let re = builder.build(&pat).map_err(|e| format!("maxgrep: {e}\n"))?;
    let names = re
        .capture_names()
        .iter()
        .enumerate()
        .filter_map(|(i, n)| n.as_ref().map(|n| (n.clone(), i)))
        .collect();
    Ok(Program {
        engines: Engines::Pcre2(Pcre2Engine { re }),
        names,
        // A backreference has no flat table, and a look-around no literal every
        // match must contain: this engine gets neither accelerator.
        dense: DenseSlot::none(),
        rev: None,
        count_suffix: None,
        verify_per_line: !b.multiline,
        every_line: false,
        // Read off the pattern's own language rather than assumed: `-P '\n'` and
        // `-P '(?s).'` can match the separator, `-P '\w'` cannot. A pattern
        // `regex-syntax` cannot read at all (a backreference, a look-around) has
        // no static answer, so it is taken as able to cross a record.
        matches_sep: pcre2_hir(patterns, b).is_none_or(|h| can_match_byte(&h, b.sep)),
        first_set: None,
        // PCRE2 has its own syntax tree, and a pattern `regex-syntax` cannot
        // read — a backreference, a look-around — has no static answer at all.
        class_factor: None,
        // PCRE2 has its own syntax tree and is not asked this question: the
        // `--json` object boundary is a property of the `-U` scan, which the
        // regex engines reach.
        line_anchor: false,
    })
}

#[cfg(not(feature = "pcre2"))]
fn build_pcre2(_patterns: &[Vec<u8>], _b: &Build) -> Result<Program, String> {
    Err("maxgrep: PCRE2 support is not compiled in this lean build (enable feature `pcre2`)\n"
        .to_string())
}

#[cfg(test)]
mod matches_sep_tests {
    use super::{build, Build};

    /// A build under the options a case states; every other flag is off, so a
    /// case's answer is its own pattern's.
    fn under(sep: u8, f: impl FnOnce(&mut Build)) -> Build {
        let mut b = Build {
            ci: false,
            word: false,
            line_regexp: false,
            fixed: false,
            sep,
            multiline: false,
            dotall: false,
            pcre2: false,
            pcre2_unicode: true,
            regex_size_limit: None,
            dfa_size_limit: None,
        };
        f(&mut b);
        b
    }

    /// The answer for `pats` under `b`. Panics when the pattern does not compile,
    /// because a case that is refused is not a case about this fact.
    fn answer(pats: &[&[u8]], b: &Build) -> bool {
        let pats: Vec<Vec<u8>> = pats.iter().map(|p| p.to_vec()).collect();
        build(&pats, b)
            .unwrap_or_else(|e| panic!("{:?} refused: {e}", pats))
            .matches_sep
    }

    /// A pattern that reaches the literal engine holds no `\n`: the guard above
    /// the two literal construction sites sends any pattern carrying one to the
    /// parser, so the literal answer under the default separator is false. A
    /// `-F` pattern that does carry a `\n` leaves the literal path, and the
    /// parser then answers honestly that it holds the separator.
    #[test]
    fn the_literal_engine_holds_no_newline() {
        let nl = under(b'\n', |_| {});
        let fixed = under(b'\n', |b| b.fixed = true);
        assert!(!answer(&[b"abc"], &nl));
        // `-F` keeps the dot a byte rather than a class, so it is a literal too.
        assert!(!answer(&[b"a.b"], &fixed));
        assert!(!answer(&[b"ab", b"cd"], &nl));
        assert!(!answer(&[b"a\0b"], &nl));
        assert!(answer(
            &[b"a\nb"],
            &under(b'\n', |b| {
                b.fixed = true;
                b.multiline = true;
            })
        ));
    }

    /// Under `--null-data` the separator is `\0`, and a literal may carry it
    /// through the literal path: that is the one case the literal engine answers
    /// true, and the reason the answer is read off the patterns instead of
    /// asserted false.
    #[test]
    fn a_literal_set_answers_for_the_separator_it_is_given() {
        let nul = under(b'\0', |_| {});
        assert!(answer(&[b"a\0b"], &nul));
        assert!(!answer(&[b"ab"], &nul));
        assert!(answer(&[b"ab", b"c\0"], &nul));
        // The same pattern under the default separator holds no `\n`.
        assert!(!answer(&[b"ab", b"c\0"], &under(b'\n', |_| {})));
    }

    /// A regex answers for the separator's own byte: `.` excludes `\n` but not
    /// `\0`; `\s` includes `\n` and not `\0`; an anchor adds no byte.
    #[test]
    fn a_regex_answers_for_the_separator_byte() {
        let nl = under(b'\n', |_| {});
        let nul = under(b'\0', |_| {});
        let cases: &[(&[u8], bool, bool)] = &[
            // pattern, can match `\n`, can match `\0`
            (b".", false, true),
            (b"\\s", true, false),
            (b"\\d", false, false),
            (b"[^a]", true, true),
            (b"ab", false, false),
            (b"a|b", false, false),
            (b"^ab$", false, false),
            (b"\\bab\\b", false, false),
            (b"a{2,3}", false, false),
        ];
        for &(pat, newline, zero) in cases {
            assert_eq!(
                answer(&[pat], &nl),
                newline,
                "{:?} versus \\n",
                String::from_utf8_lossy(pat)
            );
            assert_eq!(
                answer(&[pat], &nul),
                zero,
                "{:?} versus \\0",
                String::from_utf8_lossy(pat)
            );
        }
        // A literal newline inside the regex language is the plainest yes.
        assert!(answer(&[b"a\nb"], &under(b'\n', |b| b.multiline = true)));
        // `--multiline-dotall` is what makes `.` hold a newline.
        assert!(answer(
            &[b"."],
            &under(b'\n', |b| {
                b.multiline = true;
                b.dotall = true;
            })
        ));
        // Folding cannot move a separator into or out of a letter's class.
        assert!(!answer(&[b"aB"], &under(b'\n', |b| b.ci = true)));
    }

    /// The `-w` and `-x` wrappers are part of the language asked about, and
    /// neither adds a byte: they are assertions, not classes.
    #[test]
    fn the_boundary_wrappers_add_no_separator() {
        let nl = under(b'\n', |_| {});
        assert!(!answer(&[b"ab"], &under(b'\n', |b| b.word = true)));
        assert!(!answer(&[b"ab"], &under(b'\n', |b| b.line_regexp = true)));
        // The unwrapped pattern still decides the class bytes.
        assert!(answer(&[b"[^a]"], &under(b'\n', |b| b.word = true)));
        assert!(!answer(&[b"ab"], &nl));
    }

    /// `-P` answers off the same HIR, and a pattern only PCRE2 can read is taken
    /// as able to cross a record: there is no static answer to give, and
    /// under-reporting is the direction that would make the scanner count a
    /// whole-buffer pattern per record.
    #[cfg(feature = "pcre2")]
    #[test]
    fn pcre2_answers_off_the_pattern_language() {
        let nl = under(b'\n', |b| b.pcre2 = true);
        assert!(!answer(&[b"."], &nl));
        assert!(answer(&[b"(?s)."], &nl));
        assert!(answer(&[b"\\s"], &nl));
        assert!(answer(
            &[b"a\nb"],
            &under(b'\n', |b| {
                b.pcre2 = true;
                b.multiline = true;
            })
        ));
        assert!(!answer(&[b"\\w"], &nl));
        // A backreference has no `regex-syntax` HIR, so it is treated as able to
        // hold the separator.
        assert!(answer(&[b"(a)\\1"], &nl));
        // `-F` under `-P` is still a literal: the metacharacter is a byte.
        assert!(!answer(
            &[b"."],
            &under(b'\n', |b| {
                b.pcre2 = true;
                b.fixed = true;
            })
        ));
        assert!(answer(
            &[b"a\0b"],
            &under(b'\0', |b| {
                b.pcre2 = true;
            })
        ));
    }
}

#[cfg(test)]
mod literal_set_tests {
    use super::{AhoCorasickBuilder, LitInner, LitSet};

    fn naive_find(
        hay: &[u8],
        pats: &[Vec<u8>],
        from: usize,
        word: bool,
        line: bool,
    ) -> Option<(usize, usize)> {
        let is_word = |b: u8| b.is_ascii_alphanumeric() || b == b'_';
        for s in from..hay.len() {
            for p in pats {
                let e = s + p.len();
                if e > hay.len() || hay[s..e] != *p {
                    continue;
                }
                if line && !((s == 0 || hay[s - 1] == b'\n') && (e == hay.len() || hay[e] == b'\n'))
                {
                    continue;
                }
                if word && ((s > 0 && is_word(hay[s - 1])) || (e < hay.len() && is_word(hay[e]))) {
                    continue;
                }
                return Some((s, e));
            }
        }
        None
    }

    /// Exercise the fallback even on a host that builds the packed scanner.
    fn automaton(pats: &[Vec<u8>], word: bool, line: bool) -> LitSet {
        LitSet {
            inner: LitInner::Many(Box::new(
                AhoCorasickBuilder::new()
                    .match_kind(aho_corasick::MatchKind::LeftmostFirst)
                    .build(pats)
                    .unwrap(),
            )),
            word,
            line,
        }
    }

    #[test]
    fn small_sets_keep_branch_order_and_overlapping_spans() {
        type Case<'a> = (&'a [&'a [u8]], &'a [u8], (usize, usize), u64);
        let cases: &[Case<'_>] = &[
            (&[b"ab", b"a"], b"ababa", (0, 2), 3),
            (&[b"a", b"ab"], b"ababa", (0, 1), 3),
            (&[b"abcd", b"b"], b"abcd", (0, 4), 1),
            (&[b"ab", b"b", b"a"], b"ababa", (0, 2), 3),
            (&[b"ab", b"a", b"b", b"ba"], b"ababa", (0, 2), 3),
            (&[b"zz", b"\0a", b"\xffb"], b"x\0a\xffb", (1, 3), 2),
        ];
        for &(pats, hay, first, count) in cases {
            let pats: Vec<Vec<u8>> = pats.iter().map(|p| p.to_vec()).collect();
            let selected = LitSet::new(&pats, false, false, false).unwrap();
            for ls in [selected, automaton(&pats, false, false)] {
                assert_eq!(ls.find_from(hay, 0), Some(first), "{pats:?}");
                assert_eq!(ls.count(hay), count, "{pats:?}");
            }
        }
    }

    #[test]
    fn small_sets_match_a_byte_oracle_at_every_resume_offset() {
        let patterns: &[&[&[u8]]] = &[
            &[b"ab", b"b"],
            &[b"ab", b"a"],
            &[b"a", b"ab"],
            &[b"zz", b"aa"],
            &[b"ab", b"b", b"a"],
            &[b"aa", b"zz", b"bbb"],
            &[b"ab", b"b", b"a", b"ba"],
            &[b"aa", b"zz", b"bbb", b"_"],
        ];
        for pats in patterns {
            let pats: Vec<Vec<u8>> = pats.iter().map(|p| p.to_vec()).collect();
            for (word, line) in [(false, false), (true, false), (false, true)] {
                // Prefix alternatives with a boundary option use the regex
                // path, because a rejected branch can expose another at its start.
                let Some(selected) = LitSet::new(&pats, false, word, line) else {
                    continue;
                };
                let fallback = automaton(&pats, word, line);
                for len in 0..=5u32 {
                    for mut value in 0..5usize.pow(len) {
                        let mut hay = vec![0; len as usize];
                        for byte in &mut hay {
                            *byte = b"ab_ \n"[value % 5];
                            value /= 5;
                        }
                        for from in 0..=hay.len() + 1 {
                            let expected = naive_find(&hay, &pats, from, word, line);
                            for ls in [&selected, &fallback] {
                                assert_eq!(
                                    ls.find_from(&hay, from),
                                    expected,
                                    "pats={pats:?}, hay={hay:?}, from={from}, word={word}, line={line}"
                                );
                            }
                        }
                        let mut count = 0;
                        let mut from = 0;
                        while let Some((_, end)) = naive_find(&hay, &pats, from, word, line) {
                            count += 1;
                            from = end;
                        }
                        assert_eq!(selected.count(&hay), count);
                        assert_eq!(fallback.count(&hay), count);
                    }
                }
            }
        }
    }

    #[test]
    fn an_absent_needle_does_not_hide_repeated_hits_in_either_order() {
        for records in [1024, 32768, 131072] {
            let hay = b"aa\n".repeat(records);
            for pats in [
                vec![b"aa".to_vec(), b"zz".to_vec()],
                vec![b"zz".to_vec(), b"aa".to_vec()],
                vec![b"zz".to_vec(), b"aa".to_vec(), b"bb".to_vec()],
                vec![
                    b"zz".to_vec(),
                    b"bb".to_vec(),
                    b"cc".to_vec(),
                    b"aa".to_vec(),
                ],
            ] {
                let ls = LitSet::new(&pats, false, false, false).unwrap();
                let mut from = 0;
                let mut found = 0;
                while let Some((s, e)) = ls.find_from(&hay, from) {
                    assert_eq!((s, e), (3 * found, 3 * found + 2));
                    found += 1;
                    from = e + 1;
                }
                assert_eq!(found, records);
                assert_eq!(ls.count(&hay), records as u64);
            }
        }
    }

    #[test]
    fn ci_lit_and_ci_teddy_match_ac_oracle() {
        let pat_sets: &[&[&[u8]]] = &[
            &[b"a"],
            &[b"fn"],
            &[b"Error"],
            &[b"unsafe impl"],
            &[b"std::sync::atomic::Ordering"],
            &[b"error", b"warning", b"critical", b"fatal"],
            &[b"ab", b"abc"],
            &[b"abc", b"ab"],
            &[b"[a]", b"{b}", b"FOO_BAR", b"foo_baz", b"qux1", b"qux2", b"qux3", b"qux4", b"qux5"],
            // 12 patterns -> Slim3 (2/bucket)
            &[
                b"p01x", b"p02y", b"p03z", b"p04w", b"p05a", b"p06b",
                b"p07c", b"p08d", b"p09e", b"p10f", b"p11g", b"qux5",
            ],
            // 20 patterns -> Fat3 (16 buckets)
            &[
                b"k01a", b"k02b", b"k03c", b"k04d", b"k05e", b"k06f", b"k07g", b"k08h",
                b"k09i", b"k10j", b"k11k", b"k12l", b"k13m", b"k14n", b"k15o", b"k16p",
                b"k17q", b"k18r", b"k19s", b"qux5",
            ],
        ];
        let mut hay = b"prefix {A} [B] UnSaFe ImPl STD::SYNC::ATOMIC::ORDERING ".to_vec();
        hay.extend_from_slice(&b"xxxx_YYYY_zzzz ".repeat(12));
        hay.extend_from_slice(b"AbC eRrOr WaRnInG cRiTiCaL FaTaL QuX5 [a] {B} fn K19s P11G\n");
        for pats in pat_sets {
            let pats: Vec<Vec<u8>> = pats.iter().map(|p| p.to_vec()).collect();
            for ci in [true, false] {
                let ls = LitSet::new(&pats, ci, false, false).unwrap();
                let oracle = LitSet {
                    inner: LitInner::Many(Box::new(
                        AhoCorasickBuilder::new()
                            .match_kind(aho_corasick::MatchKind::LeftmostFirst)
                            .ascii_case_insensitive(ci)
                            .build(&pats)
                            .unwrap(),
                    )),
                    word: false,
                    line: false,
                };
                for from in 0..=hay.len() {
                    assert_eq!(
                        ls.find_from(&hay, from),
                        oracle.find_from(&hay, from),
                        "ci={ci} pats={pats:?} from={from}"
                    );
                }
                assert_eq!(ls.count(&hay), oracle.count(&hay), "count ci={ci} pats={pats:?}");
            }
        }
    }
}
