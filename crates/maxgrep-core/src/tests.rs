//! The behaviours this binary is checked on, as fixed inputs and fixed expected
//! outputs.
//!
//! Every case here was a defect or a near miss once, and each one is written
//! against an expectation stated in the test rather than against another tool's
//! output: the differential suites under `tests/` compare this binary with
//! ripgrep and GNU grep, which answers "does it agree" and cannot answer "is the
//! agreement itself right" — a rule both tools get wrong, or a mode neither
//! suite covers, passes there and fails here.
//!
//! The cases are the ones the audit of this project named, and the modes they
//! sit in are the ones the suites' `-c`/`-o`/line-selection comparisons never
//! reached: `-w` on a regex, the empty record under `-U`, the counters behind
//! `--stats`, and the record separator the line numbers are counted with.

use crate::engine::{self, Build, Engines, LitSet, Program};
use crate::scan::{Opts, Outcome, Searcher};

/// One buffer scanned the way a file operand is scanned.
fn scan(buf: &[u8], pats: &[&str], o: Opts, b: Build) -> (Vec<u8>, Outcome) {
    let owned: Vec<Vec<u8>> = pats.iter().map(|p| p.as_bytes().to_vec()).collect();
    let p = match engine::build(&owned, &b) {
        Ok(p) => p,
        Err(e) => panic!("{pats:?} did not compile: {e}"),
    };
    let searcher = Searcher {
        p: std::sync::Arc::new(p),
        o,
    };
    let mut out = Vec::new();
    let mut flush = |_: &[u8]| {};
    let outcome = searcher.scan_from(buf, b"", false, &mut out, 0, &mut flush, 0, None);
    (out, outcome)
}

/// The flag set one case varies, with every flag that changes the language off.
fn build(ci: bool, word: bool) -> Build {
    Build {
        ci,
        word,
        line_regexp: false,
        fixed: false,
        sep: b'\n',
        multiline: false,
        dotall: false,
        pcre2: false,
        pcre2_unicode: false,
        // `--regex-size-limit`/`--dfa-size-limit`: the build's own defaults,
        // which is what a case that does not ask about them wants.
        regex_size_limit: None,
        dfa_size_limit: None,
    }
}

/// `build` with `-U`.
fn multiline(ci: bool, word: bool) -> Build {
    Build {
        multiline: true,
        ..build(ci, word)
    }
}

/// `build` with `--regex-size-limit`, for the case that needs a pattern this
/// build's own ceiling refuses.
fn with_regex_limit(limit: usize) -> Build {
    Build {
        regex_size_limit: Some(limit),
        ..build(false, false)
    }
}

// ── what the two compilation ceilings admit ─────────────────────────────────

/// `--regex-size-limit` raises the automaton size a pattern may cost. Without a
/// way to raise it, a pattern ripgrep compiles — a million-fold repetition, whose
/// NFA is large — was refused here and there was nothing the caller could do.
#[test]
fn the_regex_size_limit_admits_a_large_pattern() {
    let owned = vec![b"a{1000000}".to_vec()];
    assert!(
        engine::build(&owned, &build(false, false)).is_err(),
        "the build's own ceiling refuses it"
    );
    assert!(
        engine::build(&owned, &with_regex_limit(64 << 20)).is_ok(),
        "--regex-size-limit accepts it"
    );
}

// ── `-w` on a pattern that is not a literal ─────────────────────────────────

/// A match between two non-word bytes is a whole word, and the pattern that
/// finds it need not be a literal: `-w` was compiled into the pattern as
/// `\b(?:…)\b`, and `\b` is a transition rather than a boundary, so `\b-2\b`
/// could not match the `-2` of `foo -2 bar`.
#[test]
fn word_accepts_a_match_between_non_word_bytes() {
    let (out, oc) = scan(
        b"foo -2 bar\n",
        &["-[0-9]"],
        Opts::default(),
        build(false, true),
    );
    assert_eq!(out, b"foo -2 bar\n");
    assert!(oc.selected, "the record is selected");
}

/// The other direction of the same mistake: `\b-\b` matched the `-` of `a-b`,
/// where the bytes on both sides are word bytes and `-w` has nothing to accept.
#[test]
fn word_rejects_a_match_inside_a_word() {
    let (out, oc) = scan(b"a-b\n", &["[-]"], Opts::default(), build(false, true));
    assert!(out.is_empty(), "output was {out:?}");
    assert!(!oc.selected);

    let (out, oc) = scan(b"xax\n", &["[a-z]"], Opts::default(), build(false, true));
    assert!(out.is_empty(), "output was {out:?}");
    assert!(!oc.selected);
}

/// Every match of a `-w` search is on a boundary, and a rejected candidate
/// leaves the later ones reachable: `ab` and `b` are whole words here, and the
/// `a` inside `x-ab` — bounded by a word byte — is not offered.
#[test]
fn word_keeps_every_bounded_match() {
    let (out, _) = scan(
        b"x-ab cd\n",
        &["[a-z]+"],
        Opts {
            only_matching: true,
            ..Opts::default()
        },
        build(false, true),
    );
    assert_eq!(out, b"x\nab\ncd\n");
}

/// A pattern that matches the empty string matches nothing under `-w`: an empty
/// match sits against whatever byte follows it, so it is a whole word only
/// between two non-word bytes, and no position in `abc` is.
#[test]
fn word_rejects_the_empty_match() {
    let (out, oc) = scan(b"abc\n", &["x*"], Opts::default(), build(false, true));
    assert!(out.is_empty(), "output was {out:?}");
    assert!(!oc.selected);

    let (out, oc) = scan(b"abc\n", &[""], Opts::default(), build(false, true));
    assert!(out.is_empty(), "output was {out:?}");
    assert!(!oc.selected);
}

// ── an alternation of literals ──────────────────────────────────────────────

/// The literal-set fast path for `one|three` must select the same records the
/// automaton it replaces selects.
#[test]
fn literal_alternation_matches_the_automaton() {
    let input = b"one two three\nfour\nthree two one\n";
    let (alt, _) = scan(input, &["one|three"], Opts::default(), build(false, false));
    let (set, _) = scan(
        input,
        &["one", "three"],
        Opts::default(),
        build(false, false),
    );
    assert_eq!(alt, set);
    assert_eq!(alt, b"one two three\nthree two one\n");
}

/// A branch that is a prefix of another keeps the regex engine: Aho-Corasick's
/// earliest end would report `ab` where the regex's leftmost-first reading
/// reports `a`.
#[test]
fn prefix_branches_keep_the_regex_choice() {
    let (out, _) = scan(
        b"ab\n",
        &["a|ab"],
        Opts {
            only_matching: true,
            ..Opts::default()
        },
        build(false, false),
    );
    assert_eq!(out, b"a\n");
}

/// Branches that can overlap keep the leftmost-first span even without a prefix:
/// over `abcd`, `abcd|b` is `abcd`, not the earliest ending `b` an automaton
/// reports. The overlap alone does not send the set to the automaton.
#[test]
fn overlapping_branches_keep_the_leftmost_span() {
    let (out, _) = scan(
        b"abcd\n",
        &["abcd|b"],
        Opts {
            only_matching: true,
            ..Opts::default()
        },
        build(false, false),
    );
    assert_eq!(out, b"abcd\n");
}

/// The same set arriving as separate patterns reaches the literal set without
/// the alternation reader, and must report the same span.
#[test]
fn a_fixed_literal_set_keeps_the_leftmost_span() {
    let (out, _) = scan(
        b"abcd\n",
        &["abcd", "b"],
        Opts {
            only_matching: true,
            ..Opts::default()
        },
        Build {
            fixed: true,
            ..build(false, false)
        },
    );
    assert_eq!(out, b"abcd\n");
}

/// Five branches reach the packed scanner rather than the automaton, and the
/// span is still the branch written first at the leftmost position.
#[test]
fn five_branches_read_the_leftmost_span() {
    let (out, _) = scan(
        b"abcd\nxbd\n",
        &["abcd", "b", "c", "d", "e"],
        Opts {
            only_matching: true,
            ..Opts::default()
        },
        build(false, false),
    );
    assert_eq!(out, b"abcd\nb\nd\n");
}

/// The count a five-branch set reports is the count the branch order implies: a
/// match inside an earlier one is not a second match.
#[test]
fn five_branches_count_the_branches_they_report() {
    let (out, _) = scan(
        b"abcd\nbd\nzz\n",
        &["abcd", "b", "c", "d", "e"],
        Opts {
            count: true,
            ..Opts::default()
        },
        build(false, false),
    );
    assert_eq!(out, b"2\n");
}

/// A regex whose required literals can start inside one another — the set the
/// prefilter is built from — still selects the records the pattern matches.
#[test]
fn a_prefilter_of_overlapping_literals_selects_the_matching_records() {
    let (out, _) = scan(
        b"ab1\nbcd2\nzz\n",
        &["(?:ab|bcd|cd|de|ef)[0-9]+"],
        Opts {
            only_matching: true,
            ..Opts::default()
        },
        build(false, false),
    );
    assert_eq!(out, b"ab1\nbcd2\n");
}

/// `-w` with a branch that prefixes another: the boundary test rejects the
/// shorter branch at a position, and a resume point past it must not lose the
/// longer branch, which starts at the same position. `-w bac` over `bac` with
/// the set `ba|cc|bac` reported nothing before.
#[test]
fn word_keeps_a_branch_that_prefixes_another() {
    let (out, _) = scan(
        b"bac\nba\n",
        &["ba", "cc", "bac"],
        Opts {
            line_number: true,
            ..Opts::default()
        },
        build(false, true),
    );
    assert_eq!(out, b"1:bac\n2:ba\n");
}

/// The same set under `-x`: the end anchor rejects `ba` in `bac`, and the branch
/// that reaches the end of the record is the longer one.
#[test]
fn line_regexp_keeps_a_branch_that_prefixes_another() {
    let (out, _) = scan(
        b"bac\nba\n",
        &["ba", "bac"],
        Opts {
            line_number: true,
            ..Opts::default()
        },
        Build {
            line_regexp: true,
            ..build(false, false)
        },
    );
    assert_eq!(out, b"1:bac\n2:ba\n");
}

/// `-F` makes the pipe a literal byte; the raw alternation reader must not
/// split a pattern it is told to read literally.
#[test]
fn fixed_mode_keeps_a_pipe_literal() {
    let (out, _) = scan(
        b"a|b\nab\n",
        &["a|b"],
        Opts::default(),
        Build {
            fixed: true,
            ..build(false, false)
        },
    );
    assert_eq!(out, b"a|b\n");
}

/// The parsed form reaches the same set through grouping.
#[test]
fn grouped_literal_alternation_takes_the_same_set() {
    let (out, _) = scan(
        b"foo bar baz\nqux\n",
        &["(?:foo|baz)"],
        Opts::default(),
        build(false, false),
    );
    assert_eq!(out, b"foo bar baz\n");
}

// ── `-U`: the record a match covers ─────────────────────────────────────────

/// An empty record is a record. The run that emitted the records a match covers
/// emitted none when that record was empty, so a match the selection logic had
/// already found printed nothing at all.
#[test]
fn multiline_prints_an_empty_record() {
    let (out, oc) = scan(
        b"a\n\nb\n",
        &["^$"],
        Opts {
            multiline: true,
            line_number: true,
            ..Opts::default()
        },
        multiline(false, false),
    );
    assert_eq!(out, b"2:\n");
    assert!(oc.selected);
}

/// The same record reached through a match that ends where a record ends: `$`
/// matches at the end of every record, and the empty one is the second.
#[test]
fn multiline_prints_the_empty_record_of_a_dollar_match() {
    let (out, _) = scan(
        b"a\n\nb\n",
        &["$"],
        Opts {
            multiline: true,
            line_number: true,
            ..Opts::default()
        },
        multiline(false, false),
    );
    assert_eq!(out, b"1:a\n2:\n3:b\n");
}

/// `-c` under `-U` counts the records a match begins in, which is what ripgrep
/// counts there: `a\nb` matches twice and covers four records, and the answer is
/// two.
#[test]
fn multiline_count_is_the_records_a_match_begins_in() {
    let (_, oc) = scan(
        b"a\nb\na\nb\n",
        &["a\\nb"],
        Opts {
            multiline: true,
            count: true,
            ..Opts::default()
        },
        multiline(false, false),
    );
    assert_eq!(oc.count, 2);
}

/// A match that begins inside a record counts that record once, however many
/// times it matches within it.
#[test]
fn multiline_count_credits_one_record_once() {
    let (_, oc) = scan(
        b"aaa\n",
        &["a"],
        Opts {
            multiline: true,
            count: true,
            ..Opts::default()
        },
        multiline(false, false),
    );
    assert_eq!(oc.count, 1);
}

/// With `-o` the count is the number of matches, which is what ripgrep's `-c -o`
/// asks for.
#[test]
fn multiline_count_of_matches_is_asked_for_by_the_match_span() {
    let (_, oc) = scan(
        b"aaa\n",
        &["a"],
        Opts {
            multiline: true,
            count: true,
            only_matching: true,
            ..Opts::default()
        },
        multiline(false, false),
    );
    assert_eq!(oc.count, 3);
}

/// The empty pattern matches everywhere, so under `-U` it matches in every
/// record: three records, which is what ripgrep's `-U -c ''` reports and what
/// the five matches the walk finds are not.
#[test]
fn multiline_count_of_the_empty_pattern_is_every_record() {
    let (_, oc) = scan(
        b"a\n\nb\n",
        &[""],
        Opts {
            multiline: true,
            count: true,
            ..Opts::default()
        },
        multiline(false, false),
    );
    assert_eq!(oc.count, 3);
}

// ── the counters behind `--stats` and `--json` ──────────────────────────────

/// The counter for `<class>+ <literal>` walks the literal's occurrences itself,
/// and the first one cannot end a match: the run of class bytes before it is
/// empty, so the match that begins there is `aa`'s. Stepping over that
/// occurrence stepped over the match too, which the line-selection paths never
/// noticed because they do not ask for a count.
#[test]
fn a_class_repetition_counts_the_match_its_first_occurrence_hides() {
    let (_, oc) = scan(
        b"aa\n",
        &["[a-z]+a"],
        Opts {
            count: true,
            only_matching: true,
            ..Opts::default()
        },
        build(false, false),
    );
    assert_eq!(oc.count, 1);
}

/// The counter itself, over the shapes a run of class bytes takes: no match
/// where the run is empty, one where it carries the match to the last
/// occurrence the run reaches.
#[test]
fn the_class_repetition_counter_agrees_with_the_engine() {
    let owned = vec![b"[a-z]+a".to_vec()];
    let p: Program = engine::build(&owned, &build(false, false)).expect("the pattern compiles");
    let counter = p
        .count_suffix
        .as_ref()
        .expect("a class repetition gets a counter");
    let Engines::Re { pre, .. } = &p.engines else {
        panic!("a regex pattern compiles to the regex engine");
    };
    let lit = pre.as_ref().expect("a required literal");
    assert_eq!(counter.count(b"aa", lit), 1);
    assert_eq!(counter.count(b"aaa", lit), 1);
    assert_eq!(counter.count(b"aab", lit), 1);
    assert_eq!(counter.count(b"baab", lit), 1);
    assert_eq!(counter.count(b"xy", lit), 0);
    assert_eq!(counter.count(b"", lit), 0);
}

/// `-c -o` counts matches rather than records, and a record whose matches the
/// byte-driven passes never counted is a record they answered for: the count was
/// the number of records the pattern matched in.
#[test]
fn counting_matches_counts_a_record_that_matches_everywhere() {
    let (_, oc) = scan(
        b"abc\n",
        &[""],
        Opts {
            count: true,
            only_matching: true,
            ..Opts::default()
        },
        build(false, false),
    );
    assert_eq!(oc.count, 4);

    let (_, oc) = scan(
        b"a\n\nb\n",
        &[""],
        Opts {
            count: true,
            only_matching: true,
            ..Opts::default()
        },
        build(false, false),
    );
    assert_eq!(oc.count, 5);
}

// ── the record separator ────────────────────────────────────────────────────

/// `--null-data` moves the record boundary to NUL, and a line number counts the
/// separators the buffer was cut on: counting the newlines in it numbered the
/// second record as the first.
#[test]
fn null_data_numbers_records_by_its_own_separator() {
    let b = Build {
        sep: 0,
        ..build(false, false)
    };
    let (out, _) = scan(
        b"a\0b\0",
        &["b"],
        Opts {
            line_number: true,
            rec_sep: 0,
            ..Opts::default()
        },
        b,
    );
    assert_eq!(out, b"2:b\0");
}

/// The same walk with the default separator, so the test above is about the
/// separator and not about the count having moved.
#[test]
fn newline_records_are_numbered_by_newlines() {
    let (out, _) = scan(
        b"a\nb\n",
        &["b"],
        Opts {
            line_number: true,
            ..Opts::default()
        },
        build(false, false),
    );
    assert_eq!(out, b"2:b\n");
}

// ── `-U --json`: one object per record, and what it carries ─────────────────

/// How many times `needle` occurs in `hay`.
fn count(hay: &[u8], needle: &str) -> usize {
    let n = needle.as_bytes();
    hay.windows(n.len()).filter(|w| *w == n).count()
}

/// One record per object, not one per match: every match in a record is a
/// `submatch` of that record's object, which is how ripgrep writes them and what
/// keeps the object from carrying the record once per match in it.
#[test]
fn multiline_json_writes_one_object_per_record() {
    let (out, _) = scan(
        b"aaa\n",
        &["a"],
        Opts {
            multiline: true,
            json: true,
            ..Opts::default()
        },
        multiline(false, false),
    );
    assert_eq!(count(&out, "\"type\":\"match\""), 1, "output was {out:?}");
    assert_eq!(count(&out, "\"match\":{\"text\":\"a\"}"), 3);
}

/// The record text is written once however many matches it holds. Written per
/// match, a record of `n` bytes holding `n` matches wrote `n * n` bytes: the
/// 2.8 MB single record the audit measured produced 15.6 GB of output.
#[test]
fn multiline_json_carries_a_record_once() {
    let mut buf = Vec::new();
    for _ in 0..50 {
        buf.extend_from_slice(b"abcdefghij");
    }
    buf.push(b'\n');
    let (out, _) = scan(
        &buf,
        &["a"],
        Opts {
            multiline: true,
            json: true,
            ..Opts::default()
        },
        multiline(false, false),
    );
    assert_eq!(
        count(&out, "\"match\":{\"text\":\"a\"}"),
        50,
        "one per match"
    );
    assert_eq!(
        count(&out, "abcdefghij"),
        50,
        "the record's own bytes appear once, not once per match"
    );
}

/// Two matches that cover records which are contiguous are one object: their
/// `lines` run from the first match's first record to the second's last.
#[test]
fn multiline_json_joins_contiguous_matches_that_span_records() {
    let (out, _) = scan(
        b"a\nb\na\nb\n",
        &["a\\nb"],
        Opts {
            multiline: true,
            json: true,
            ..Opts::default()
        },
        multiline(false, false),
    );
    assert_eq!(count(&out, "\"type\":\"match\""), 1, "output was {out:?}");
    assert_eq!(
        count(&out, "\"lines\":{\"text\":\"a\\nb\\na\\nb\\n\"}"),
        1,
        "the object covers all four records"
    );
    assert_eq!(count(&out, "\"match\":{\"text\":\"a\\nb\"}"), 2);
}

/// A record with no match between them is where the object stops: matches that
/// cover the first two records and the last two are two objects.
#[test]
fn multiline_json_splits_matches_separated_by_a_record() {
    let (out, _) = scan(
        b"a\nb\nY\na\nb\n",
        &["a\\nb"],
        Opts {
            multiline: true,
            json: true,
            ..Opts::default()
        },
        multiline(false, false),
    );
    assert_eq!(count(&out, "\"type\":\"match\""), 2, "output was {out:?}");
    assert_eq!(count(&out, "\"lines\":{\"text\":\"a\\nb\\n\"}"), 2);
}

/// Where no match covers more than one record, the object boundary is the record
/// itself: two matches on adjacent records are two objects, and two in one
/// record are one.
#[test]
fn multiline_json_keeps_matches_of_different_records_apart() {
    let (out, _) = scan(
        b"aa\naa\n",
        &["aa"],
        Opts {
            multiline: true,
            json: true,
            ..Opts::default()
        },
        multiline(false, false),
    );
    assert_eq!(count(&out, "\"type\":\"match\""), 2, "output was {out:?}");
}

// ── `-U`: what a run prints, and what it counts ─────────────────────────────

/// A pattern that asserts a line boundary (`^`, `$` under `-U`) has its matches
/// on adjacent records merged into one `--json` object, where a pattern without
/// the assertion splits them one per record.
///
/// The match positions are the same in both cases: `^a` and `\ba` find one `a` at
/// the start of each record of `aa\naa\n`, and ripgrep reports one object for the
/// first and two for the second. Measured over four record shapes and fifteen
/// patterns on 15.1.0.
#[test]
fn multiline_json_merges_an_anchored_patterns_adjacent_records() {
    let objects = |pat: &str| {
        let (out, _) = scan(
            b"aa\naa\n",
            &[pat],
            Opts {
                multiline: true,
                json: true,
                ..Opts::default()
            },
            multiline(false, false),
        );
        let text = String::from_utf8(out).expect("json output is text");
        text.matches("\"type\":\"match\"").count()
    };
    // The assertion merges the two records into one object, and the object is
    // the whole file: one `submatch` per record, one `lines.text`.
    assert_eq!(objects("^a"), 1);
    assert_eq!(objects("a$"), 1);
    assert_eq!(objects("^"), 1);
    // The same matches without the assertion are two objects.
    assert_eq!(objects("\\ba"), 2);
    assert_eq!(objects("a"), 2);
    // A record with no match between two that have one still splits, because the
    // object only grows across *adjacent* records.
    let (out, _) = scan(
        b"aa\nzz\naa\n",
        &["^a"],
        Opts {
            multiline: true,
            json: true,
            ..Opts::default()
        },
        multiline(false, false),
    );
    let text = String::from_utf8(out).expect("json output is text");
    assert_eq!(text.matches("\"type\":\"match\"").count(), 2);
}

/// A record after the first is printed even when nothing asks for a line
/// number. The line number is what says whether a record has already been
/// printed, so a run that only counted separators for `-n`, `--json` and
/// `--stats` suppressed every record after the first: `-U ''` over `aa\naa\n`
/// printed one record where ripgrep prints two, and `-U -o a` printed one `a`
/// of four.
#[test]
fn multiline_prints_every_record_without_a_line_number() {
    let (out, _) = scan(
        b"aa\naa\n",
        &[""],
        Opts {
            multiline: true,
            ..Opts::default()
        },
        multiline(false, false),
    );
    assert_eq!(out, b"aa\naa\n");
}

/// `-o` prints the match, so the record a previous match printed does not
/// suppress it: `a` matches four times in `aa\naa\n` and every one is a line.
#[test]
fn multiline_only_matching_prints_every_match() {
    let (out, _) = scan(
        b"aa\naa\n",
        &["a"],
        Opts {
            multiline: true,
            only_matching: true,
            ..Opts::default()
        },
        multiline(false, false),
    );
    assert_eq!(out, b"a\na\na\na\n");
}

/// An empty part of a spanning match is not a line: ripgrep prints `a` and `b`
/// for a match covering `aa\n\nbb`, and nothing at all for a match that is one
/// separator. An empty *match* is still one line, which is the case where the
/// match holds no separator.
#[test]
fn multiline_only_matching_skips_an_empty_part() {
    let (out, _) = scan(
        b"aa\n\nbb\n",
        &["a\\n\\nb"],
        Opts {
            multiline: true,
            only_matching: true,
            line_number: true,
            ..Opts::default()
        },
        multiline(false, false),
    );
    assert_eq!(out, b"1:a\n3:b\n");

    let (out, _) = scan(
        b"aa\n\n",
        &["\\n"],
        Opts {
            multiline: true,
            only_matching: true,
            line_number: true,
            ..Opts::default()
        },
        multiline(false, false),
    );
    assert!(out.is_empty(), "output was {out:?}");

    let (out, _) = scan(
        b"aa\n",
        &[""],
        Opts {
            multiline: true,
            only_matching: true,
            line_number: true,
            ..Opts::default()
        },
        multiline(false, false),
    );
    assert_eq!(out, b"1:\n1:\n1:\n");
}

/// `-A` prints the records after a match under `-U` too, and the window stops
/// where the next selected record begins. The one-match lookahead this used
/// reported the record the next match *in the same record* begins in, which lies
/// behind the window and stopped it at once, so no after-context was printed at
/// all.
#[test]
fn multiline_after_context_stops_at_the_next_selected_record() {
    let (out, _) = scan(
        b"aa\nbb\ncc\n",
        &["a"],
        Opts {
            multiline: true,
            line_number: true,
            after: 1,
            ..Opts::default()
        },
        multiline(false, false),
    );
    assert_eq!(out, b"1:aa\n2-bb\n");

    // `zz` is context; the third record is a match of its own, so the window
    // stops before it and it is printed as a selected line.
    let (out, _) = scan(
        b"aa\nzz\naa\n",
        &["a"],
        Opts {
            multiline: true,
            line_number: true,
            after: 1,
            ..Opts::default()
        },
        multiline(false, false),
    );
    assert_eq!(out, b"1:aa\n2-zz\n3:aa\n");

    // A record two records away is not reached by `-A1`.
    let (out, _) = scan(
        b"aa\nzz\n\n",
        &["a"],
        Opts {
            multiline: true,
            line_number: true,
            after: 1,
            ..Opts::default()
        },
        multiline(false, false),
    );
    assert_eq!(out, b"1:aa\n2-zz\n");
}

/// `--stats` counts matched *records*, and the records a match covers are the
/// ones from its first byte to its last: four matches in one record are one
/// matched line, and a match covering three records is three. Summing the range
/// per match counted a record once for every match in it — 200 lines for a
/// 200-match record where ripgrep says 2.
#[test]
fn multiline_stats_count_matched_records() {
    // Read from the `end` object rather than from the counters: those are
    // process-wide and these tests run in parallel, and the object is what a
    // consumer reads anyway.
    let stats = |buf: &[u8], pat: &str| {
        let (out, _) = scan(
            buf,
            &[pat],
            Opts {
                multiline: true,
                json: true,
                ..Opts::default()
            },
            multiline(false, false),
        );
        let text = String::from_utf8(out).expect("json output is text");
        let at = text
            .find("\"matched_lines\":")
            .expect("the end object carries matched_lines");
        let rest = &text[at + "\"matched_lines\":".len()..];
        let end = rest.find(',').expect("a field follows matched_lines");
        rest[..end]
            .parse::<u64>()
            .expect("matched_lines is a number")
    };
    // Four matches in one record, and two records of two matches each.
    assert_eq!(stats(b"aa bb aa\n", "a"), 1);
    assert_eq!(stats(b"aa xx\naa\n", "a"), 2);
    // A match that covers two records counts both, and one covering three
    // counts three — including the empty record between the outer two.
    assert_eq!(stats(b"aa\nbb\naa\n", "a\\nb"), 2);
    assert_eq!(stats(b"aa\n\nbb\n", "a\\n\\nb"), 3);
    // Two matches that each end on a separator cover three records between
    // them, not four: the separator's own record is the one it ends.
    assert_eq!(stats(b"aa\naa\naa\n", "a\\n"), 3);
}

// ── the line that stands in for a binary file's records ─────────────────────

/// A file named on the command line is searched whatever it holds, and what it
/// holds is not printed: ripgrep writes instead the line that names the byte
/// which made the file binary. The byte is written as two characters, a
/// backslash and a zero, and this is the only place in the crate that says so —
/// the differential suites treat the two binaries' binary rules as a known
/// difference, so a notice that spelled the escape wrong passed every one of
/// them.
#[test]
fn the_binary_notice_names_the_byte_it_stopped_at() {
    let owned = vec![b"needle".to_vec()];
    let p = engine::build(&owned, &build(false, false)).expect("the pattern compiles");
    let searcher = Searcher {
        p: std::sync::Arc::new(p),
        o: Opts::default(),
    };
    let mut out = Vec::new();
    let mut flush = |_: &[u8]| {};
    let oc = searcher.scan_from(
        b"needle\x00tail\nneedle\n",
        b"f",
        true,
        &mut out,
        0,
        &mut flush,
        0,
        Some(7),
    );
    assert_eq!(
        out, b"f: binary file matches (found \"\\0\" byte around offset 7)\n",
        "the notice is the one ripgrep writes, byte for byte"
    );
    assert!(
        oc.selected,
        "a file whose records were replaced by the notice still counts as selected"
    );
}

/// `-i` folds a 16-byte needle: the vector compare is where a swapped operand
/// pair once made the whole path case-sensitive from exactly that length on.
#[test]
fn ci_folds_a_needle_of_sixteen_bytes() {
    let (out, _) = scan(
        b"XABCDEFGHIJKLMNOP\n",
        &["abcdefghijklmnop"],
        Opts { ..Opts::default() },
        engine::Build {
            ci: true,
            ..build(false, false)
        },
    );
    assert_eq!(out, b"XABCDEFGHIJKLMNOP\n");
}

/// `-B` above the old 64-slot ring kept only 64 records, where neither ripgrep
/// nor GNU grep caps it: a match 100 records in reports 100 before it.
#[test]
fn before_context_is_not_capped_at_sixty_four() {
    let mut buf = Vec::with_capacity(400);
    for i in 0..100u32 {
        push_u64_test(&mut buf, i);
        buf.extend_from_slice(b"\n");
    }
    buf.extend_from_slice(b"zz5\n");
    let (out, _) = scan(
        &buf,
        &["zz5"],
        Opts {
            before: 100,
            ..Opts::default()
        },
        build(true, false),
    );
    let lines = out.iter().filter(|&&b| b == b'\n').count();
    assert_eq!(lines, 101, "the 100 before-records and the match itself");
}

/// Append the decimal form of `v`, for the `-B` case's numbered records.
fn push_u64_test(out: &mut Vec<u8>, v: u32) {
    let s = v.to_string();
    out.extend_from_slice(s.as_bytes());
}

/// `-c` reports the cap `-m` names, not the file's whole tally: the count past
/// the cap is not merely unprinted, it is not counted.
#[test]
fn count_respects_the_max_count_cap() {
    let (out, oc) = scan(
        b"alpha\nbeta\nalpha\nalpha\n",
        &["alpha"],
        Opts {
            count: true,
            max_count: Some(1),
            ..Opts::default()
        },
        build(false, false),
    );
    assert_eq!(out, b"1\n");
    assert!(oc.selected, "a capped count is still a match");
}

/// The cap `-m` names stops the matches but not the after-context of the last
/// one: `-m 1 -A 2` prints the capped match and the two records after it, even
/// when one of those is itself a match.
#[test]
fn max_count_still_drains_the_after_context() {
    let (out, _) = scan(
        b"alpha one\nbeta two\ngamma alpha three\ndelta\n",
        &["alpha"],
        Opts {
            max_count: Some(1),
            after: 2,
            ..Opts::default()
        },
        build(false, false),
    );
    assert_eq!(out, b"alpha one\nbeta two\ngamma alpha three\n");
}

/// An absolute-anchor pattern inverts: `-v '\Aa'` reports the records the
/// buffer-wide match does not begin, which the whole-region pass never crossed.
#[test]
fn absolute_anchor_inverts_over_the_record_walk() {
    let (out, oc) = scan(
        b"a\nfoo\nbar\n",
        &["\\Aa"],
        Opts {
            invert: true,
            ..Opts::default()
        },
        build(false, false),
    );
    assert_eq!(out, b"foo\nbar\n");
    assert!(oc.selected);
}

/// The same pattern's context windows are the neighbours of the matched record,
/// which the whole-region pass also never reached.
#[test]
fn absolute_anchor_carries_its_after_context() {
    let (out, _) = scan(
        b"a\nfoo\nbar\n",
        &["\\Aa"],
        Opts {
            after: 1,
            ..Opts::default()
        },
        build(false, false),
    );
    assert_eq!(out, b"a\nfoo\n");
}

/// A pattern the flat table refuses — over the state cap — is a scan that
/// falls back to the record walk, not a panic. The exact refusal shape is the
/// cap's, so the case names a pattern just over it.
#[test]
fn a_context_search_survives_a_refused_table() {
    let pat: String = "[a-z]{4096}".to_string();
    let (out, _) = scan(
        b"abc\ndef\n",
        &[&pat],
        Opts {
            after: 1,
            ..Opts::default()
        },
        build(false, false),
    );
    assert_eq!(out, b"", "the pattern cannot match; the scan says so");
}

/// A self-overlapping needle keeps its span when searched alongside other
/// branches, including when the caller resumes inside the first occurrence.
#[test]
fn a_self_overlapping_needle_keeps_its_span() {
    let pats: Vec<Vec<u8>> = ["fn", "const", "let", "return"]
        .iter()
        .map(|p| p.as_bytes().to_vec())
        .collect();
    let ls = LitSet::new(&pats, false, false, false).expect("plain literals compile");
    assert_eq!(ls.find_from(b"return let", 0), Some((0, 6)));
    assert_eq!(ls.find_from(b"return let", 1), Some((7, 10)));
    assert_eq!(ls.count(b"return let"), 2);
}

// ────────────────────────────────────────────────────────────────────────────
// Class factors
// ────────────────────────────────────────────────────────────────────────────

/// The class factor a pattern derives, if it has one.
fn factor_of(pat: &str) -> Option<crate::engine::ClassFactor> {
    let owned = vec![pat.as_bytes().to_vec()];
    let p = engine::build(&owned, &build(false, false)).expect("the pattern compiles");
    p.class_factor
}

/// A matcher that does not know about class factors, so a pattern and its
/// factor can be asked about the same text independently.
fn independent_regex(pat: &str) -> regex_automata::meta::Regex {
    regex_automata::meta::Regex::builder()
        .syntax(
            regex_automata::util::syntax::Config::new()
                .utf8(false)
                .unicode(false)
                .multi_line(true),
        )
        .build(pat)
        .expect("the pattern compiles")
}

/// A deterministic source of bytes, so a failure names the same input twice.
fn lcg(state: &mut u64) -> u64 {
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    *state >> 33
}

/// A pattern whose shape is a run of bytes derives that run, and one whose
/// shape is a single byte does not.
#[test]
fn a_class_factor_is_the_run_the_pattern_requires() {
    let f = factor_of("\\d{3}").expect("three digits are a factor");
    assert_eq!(f.sets.len(), 3);
    assert_eq!(f.sets, vec![vec![(b'0', b'9')]; 3]);

    let f = factor_of("[0-9]{2,}").expect("two or more digits are a factor");
    assert_eq!(f.sets.len(), 2);
    assert_eq!(f.sets, vec![vec![(b'0', b'9')]; 2]);

    let f = factor_of("(\\d\\d){2}").expect("a repeated pair is a factor");
    assert_eq!(f.sets.len(), 4);

    // One byte is the first-byte set's business, and exact bytes are the
    // literal prefilter's.
    assert!(factor_of("\\d").is_none());
    assert!(factor_of("\\d+").is_none());
    assert!(factor_of("abc").is_none());
    assert!(factor_of("\\d{3}").is_some());
}

/// A run that straddles the block boundary of the run-length scan is still a
/// run. The scan works 16 bytes at a time and carries the tail of one block
/// into the head of the next, and this is the case that catches a carry that
/// is not carried.
#[test]
fn a_class_factor_sees_a_run_across_the_block_boundary() {
    let f = factor_of("\\d{3}").expect("three digits are a factor");
    for pad in 0..32usize {
        let mut text = vec![b'a'; pad];
        text.extend_from_slice(b"123");
        text.extend_from_slice(&[b'a'; 40]);
        assert!(
            f.contains(&text),
            "a three-digit run at offset {pad} was not found"
        );
        // And the same digits, broken, are not a run.
        let mut text = vec![b'a'; pad];
        text.extend_from_slice(b"12");
        text.push(b'a');
        text.push(b'3');
        text.extend_from_slice(&[b'a'; 40]);
        assert!(
            !f.contains(&text),
            "a broken run at offset {pad} was taken for a run"
        );
    }
}

/// The factor is asked only where the scan it guards is the expensive one.
///
/// A pattern with a literal every match must contain is searched by a substring
/// scan, which is faster than the factor's own pass; there the factor would cost
/// more than the search it replaces. A pattern without one is searched by the
/// automaton, and there the factor settles a buffer the automaton would have had
/// to walk.
#[test]
fn a_class_factor_is_not_asked_behind_a_literal_prefilter() {
    // A buffer that holds a byte the pattern can start with ('i') and none of
    // the factor's bytes: eight hex bytes in a row.
    let buf = b"a needle in a haystack";

    let owned = vec![br#"id": "[0-9a-f]{8}"#.to_vec()];
    let p = engine::build(&owned, &build(false, false)).expect("the pattern compiles");
    assert!(
        p.class_factor.is_some(),
        "the pattern has a class factor to begin with"
    );
    assert!(
        !p.buffer_cannot_match(buf),
        "behind a literal prefilter the factor is not asked, so the buffer is not proved empty"
    );

    let owned = vec![br#"[0-9a-f]{8}"#.to_vec()];
    let p = engine::build(&owned, &build(false, false)).expect("the pattern compiles");
    assert!(
        p.class_factor.is_some(),
        "the pattern has a class factor to begin with"
    );
    assert!(
        p.buffer_cannot_match(buf),
        "with no literal prefilter the factor is asked, and it settles the buffer"
    );
}

/// The factor is a necessary condition: a text the pattern matches always
/// holds it. This is the property the whole sieve rests on, and a derivation
/// that breaks it would make the search miss matches.
#[test]
fn a_class_factor_is_a_necessary_condition() {
    const PATTERNS: &[&str] = &[
        "\\d{3}",
        "\\d{2,}",
        "\\d{2,5}",
        "\\w{4}",
        "\\w{2,5}",
        "[0-9]{3}",
        "[a-z]{3}[0-9]{2}",
        "x\\d{3}y",
        "\\d{3}\\.\\d{3}",
        "(\\d\\d){2}",
        "(\\d\\d){2,}",
        "\\d{2}\\d",
        "[0-9]{2}[^0-9]",
        "\\w+\\d{2}",
        "\\d{3}|abc",
        "abc|\\d{2}",
        "\\d{2}",
        "\\s{3}",
        "\\S{4}",
    ];
    // The alphabet is chosen so the patterns match often enough for the check
    // to say something.
    const ALPHABET: &[u8] = b"0123456789abcz .-_";
    let mut state = 0x5eed_1234_u64;
    for pat in PATTERNS {
        let Some(factor) = factor_of(pat) else {
            continue;
        };
        let re = independent_regex(pat);
        for _ in 0..3000 {
            let len = (lcg(&mut state) % 24) as usize + 1;
            let mut text = Vec::with_capacity(len);
            for _ in 0..len {
                text.push(ALPHABET[(lcg(&mut state) as usize) % ALPHABET.len()]);
            }
            if re.is_match(&text) {
                assert!(
                    factor.contains(&text),
                    "the pattern {pat:?} matched {text:?} but the factor is absent"
                );
            }
        }
    }
}

/// A factor may not cross a record boundary, so no position of it may hold the
/// record separator. A class that holds the separator cannot be a position of
/// a per-record factor at all, which is what this checks from both sides: the
/// factor of `\d{3}` exists when the separator is a newline and does not exist
/// when the separator is a digit.
#[test]
fn a_class_factor_never_holds_the_record_separator() {
    let owned = vec![b"\\d{3}".to_vec()];

    let mut b = build(false, false);
    b.sep = b'\n';
    let p = engine::build(&owned, &b).expect("the pattern compiles");
    let factor = p.class_factor.expect("three digits are a factor");
    for set in &factor.sets {
        assert!(
            !set.iter().any(|&(lo, hi)| lo <= b'\n' && b'\n' <= hi),
            "the factor holds the separator"
        );
    }

    // The separator is a digit here, so the digit class could match across a
    // record boundary and cannot be used.
    let mut b = build(false, false);
    b.sep = b'0';
    let p = engine::build(&owned, &b).expect("the pattern compiles");
    assert!(
        p.class_factor.is_none(),
        "a class holding the separator cannot be a position of a factor"
    );
}

#[test]
fn scan_jump_invert_and_tiled_fixed_plain_match_oracle() {
    // Build a >300 KiB buffer spanning multiple 256 KiB L2 tiles, containing
    // empty lines, consecutive matches straddling the 256 KiB tile boundary,
    // and an unterminated final line.
    let mut buf = Vec::with_capacity(320 << 10);
    let mut expected_match = Vec::new();
    let mut expected_match_n = Vec::new();
    let mut expected_inv = Vec::new();
    let mut expected_inv_n = Vec::new();
    let mut expected_inv_c = 0u64;

    let total_lines = 4501usize;
    for i in 1..=total_lines {
        let line: Vec<u8> = if i == 1 || i == 2 || (3600..=3610).contains(&i) || i == total_lines {
            format!("line_{i:05}_NEEDLE_HIT_payload_padding_0123456789abcdef0123456789").into_bytes()
        } else if i % 500 == 0 {
            Vec::new() // empty line
        } else {
            format!("line_{i:05}_normal_log_payload_padding_0123456789abcdef0123456789").into_bytes()
        };
        let is_hit = line.windows(10).any(|w| w == b"NEEDLE_HIT");
        buf.extend_from_slice(&line);
        if i < total_lines {
            buf.push(b'\n');
        }
        if is_hit {
            expected_match.extend_from_slice(&line);
            expected_match.push(b'\n');
            expected_match_n.extend_from_slice(format!("{i}:").as_bytes());
            expected_match_n.extend_from_slice(&line);
            expected_match_n.push(b'\n');
        } else {
            expected_inv_c += 1;
            expected_inv.extend_from_slice(&line);
            expected_inv.push(b'\n');
            expected_inv_n.extend_from_slice(format!("{i}:").as_bytes());
            expected_inv_n.extend_from_slice(&line);
            expected_inv_n.push(b'\n');
        }
    }

    let pats = vec![b"NEEDLE_HIT".to_vec()];
    let mut b = build(false, false);
    b.fixed = true;
    let p = std::sync::Arc::new(engine::build(&pats, &b).unwrap());
    let mut noop = |_: &[u8]| {};

    // 1. Plain fixed match (coalesced contiguous runs + unterminated final line)
    let mut s = Searcher {
        p: std::sync::Arc::clone(&p),
        o: Opts::default(),
    };
    let mut out = Vec::new();
    s.scan_from(&buf, b"f", false, &mut out, 0, &mut noop, 0, None);
    assert_eq!(out, expected_match, "plain fixed match mismatch");

    // 2. L2-tiled `-n` across 256 KiB boundary with consecutive matches
    let mut o_n = Opts::default();
    o_n.line_number = true;
    s = Searcher {
        p: std::sync::Arc::clone(&p),
        o: o_n,
    };
    out.clear();
    s.scan_from(&buf, b"f", false, &mut out, 0, &mut noop, 0, None);
    assert_eq!(out, expected_match_n, "L2-tiled -n mismatch");

    // 3. Plain `-v` (scan_jump_invert + emit_bulk_span + empty lines)
    let mut o_v = Opts::default();
    o_v.invert = true;
    s = Searcher {
        p: std::sync::Arc::clone(&p),
        o: o_v,
    };
    out.clear();
    s.scan_from(&buf, b"f", false, &mut out, 0, &mut noop, 0, None);
    assert_eq!(out, expected_inv, "plain -v mismatch");

    // 4. `-vn` (scan_jump_invert + LineCounter)
    let mut o_vn = Opts::default();
    o_vn.invert = true;
    o_vn.line_number = true;
    s = Searcher {
        p: std::sync::Arc::clone(&p),
        o: o_vn,
    };
    out.clear();
    s.scan_from(&buf, b"f", false, &mut out, 0, &mut noop, 0, None);
    assert_eq!(out, expected_inv_n, "-vn mismatch");

    // 5. `-vc` (L2-tiled count_inverted_fast)
    let mut o_vc = Opts::default();
    o_vc.invert = true;
    o_vc.count = true;
    s = Searcher {
        p: std::sync::Arc::clone(&p),
        o: o_vc,
    };
    out.clear();
    let oc = s.scan_from(&buf, b"f", false, &mut out, 0, &mut noop, 0, None);
    assert_eq!(oc.count, expected_inv_c, "-vc count mismatch");
    assert_eq!(out, format!("{expected_inv_c}\n").into_bytes());
}
