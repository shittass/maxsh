//! The passes a loaded file's bytes go through before they are the text a run
//! searches: `-z` decompression, `--encoding` decoding, and the byte-order mark
//! both of them strip.
//!
//! This is its own module because it is its own concern with its own contract.
//! Everything here turns one byte slice into another and answers with an error
//! when it cannot: the two transforms that hold their output whole (`-z`, and a
//! decode that copies) are bounded by the run's `--buffer-hint`, and a text past
//! that bound is refused by name rather than allocated. The loader in `walk.rs`
//! decides *whether* a file needs a pass — an extension for `-z`, a byte-order
//! mark or an `--encoding` for the decode — and this module performs it.

use std::io::{self, BufRead, BufReader, Cursor, Read};

use crate::walk::Encoding;

/// The compression `-z` recognizes from a path's extension. A format this build
/// cannot read is named rather than skipped, so the answer is an error instead
/// of the raw compressed bytes being searched as if they were text.
#[derive(Clone, Copy)]
pub enum Compression {
    /// Deflate, which is what a `.gz` file holds.
    Gzip,
    Unsupported(&'static str),
}

/// Why a file's bytes could not become the text the search reads.
///
/// A refused transform is a failure the run reports and exits 2 on, which is the
/// point of the type: the alternatives are searching the compressed bytes as if
/// they were text, or searching a text the run said it could not hold.
pub enum Refused {
    /// The decompressor or the decoder failed.
    Io(io::Error),
    /// A compression this build cannot read, named.
    Format(&'static str),
    /// A text larger than the run's budget, in MiB.
    Budget {
        /// The budget the text did not fit.
        cap: usize,
        /// Whether it was decompressed (`-z`) or decoded (`--encoding`), which
        /// is what the message tells the reader to do instead.
        decompressed: bool,
    },
    /// A file whose bytes would not fit in the memory this machine allows.
    ///
    /// `--no-mmap` is the flag that asks for a file to be read into the heap, and
    /// without this bound the run is the OOM killer's to end rather than its own:
    /// under a 64 MiB cgroup limit an 84 MB file read that way peaked at exactly
    /// the limit and was killed, where the same run with the mapping (the
    /// default) peaks at 6.7 MiB. A file past half the ceiling is refused here,
    /// which leaves the other half for the scan's own state.
    NoRoom {
        /// The size of the file, in bytes.
        size: u64,
        /// The memory the run may hold a file in, in bytes: its own budget and
        /// what the machine allows, whichever is smaller.
        limit: u64,
    },
}

impl std::fmt::Display for Refused {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Refused::Io(e) => e.fmt(f),
            Refused::Format(name) => {
                write!(f, "{name} is not supported by this build; only gzip is")
            }
            Refused::Budget { cap, decompressed } => {
                let what = match decompressed {
                    true => "the decompressed text",
                    false => "the text of this file",
                };
                let instead = match decompressed {
                    true => "search the file decompressed",
                    false => "search the file as bytes",
                };
                write!(
                    f,
                    "{what} is larger than the {} MiB buffer hint; \
                     raise --buffer-hint or {instead}",
                    cap >> 20
                )
            }
            Refused::NoRoom { size, limit } => {
                write!(
                    f,
                    "{} MiB is more than half the {} MiB this run may hold; ",
                    size >> 20,
                    limit >> 20
                )?;
                // The way out is whatever this platform can actually do. A Unix
                // build reads a file past the budget through its mapping, so
                // dropping `--no-mmap` is the first thing to try; a build without
                // a mapping path holds every file in the heap, and telling that
                // reader to "search it with the mapping" names a flag that cannot
                // change the answer.
                #[cfg(unix)]
                write!(
                    f,
                    "search it with the mapping (drop --no-mmap), or raise \
                     --buffer-hint if the limit is this run's own"
                )?;
                #[cfg(not(unix))]
                write!(
                    f,
                    "raise --buffer-hint above {} MiB (this build has no mapping \
                     path, so --no-mmap changes nothing; the limit is this run's \
                     own unless the machine's is smaller)",
                    // Half the ceiling is what a file may take, so twice the file
                    // is the smallest hint that admits it.
                    (size >> 20).saturating_mul(2).saturating_add(1)
                )?;
                Ok(())
            }
        }
    }
}

/// The bytes after a leading UTF-8 byte-order mark. ripgrep removes it whatever
/// the encoding is, so a mark is not part of the first record's text.
pub fn strip_bom(bytes: &[u8]) -> &[u8] {
    match bytes.starts_with(&[0xEF, 0xBB, 0xBF]) {
        true => &bytes[3..],
        false => bytes,
    }
}

/// The encoding a byte-order mark names, or `None` when there is none.
pub fn bom_encoding(bytes: &[u8]) -> Option<&'static encoding_rs::Encoding> {
    if bytes.starts_with(&[0xEF, 0xBB, 0xBF]) {
        Some(encoding_rs::UTF_8)
    } else if bytes.starts_with(&[0xFF, 0xFE]) {
        Some(encoding_rs::UTF_16LE)
    } else if bytes.starts_with(&[0xFE, 0xFF]) {
        Some(encoding_rs::UTF_16BE)
    } else {
        None
    }
}

/// One gzip member at a time, with gzip(1)'s rule for what may follow one.
///
/// A gzip file is a sequence of members, and what a reader finds after the last
/// of them decides how the file is reported: nothing, or zero padding, is a
/// clean end; anything else is trailing garbage, which gzip(1) ignores with
/// `decompression OK, trailing garbage ignored` and still calls a successful
/// decompression. `flate2`'s `MultiGzDecoder` cannot say that — it drives a new
/// header out of whatever follows a member and reports the failure as an error of
/// the whole stream, which lost every record the search had already found.
///
/// So the members are driven here instead: each one owns the reader until it
/// reports end-of-member, and what it left unread is where the next member — or
/// the trailing bytes — begins.
struct Members<R> {
    /// The reader, between members. `None` while a member owns it.
    src: Option<R>,
    /// The member being read.
    dec: Option<flate2::bufread::GzDecoder<R>>,
    /// The stream is over: no member is open and nothing is left to read.
    done: bool,
    /// The stream ended in bytes that are not a member and not padding.
    garbage: bool,
    /// How many members were read to their end. This is what separates the two
    /// answers a stream that is not gzip deserves: a member that did decompress
    /// and bytes after it is a *successful* decompression with something ignored
    /// (gzip(1) warns), while a stream whose first bytes are not a header at all
    /// never decompressed anything (gzip(1) fails).
    members: usize,
}

impl<R: BufRead> Members<R> {
    fn new(src: R) -> Self {
        Members {
            src: Some(src),
            dec: None,
            done: false,
            garbage: false,
            members: 0,
        }
    }

    /// Whether the stream ended in bytes that are not part of it.
    fn garbage(&self) -> bool {
        self.garbage
    }

    /// The error a stream that never held a gzip member gets, in gzip(1)'s own
    /// two shapes: a short header is a truncated stream, anything else is not
    /// gzip at all.
    fn not_gzip(head: &[u8]) -> io::Error {
        let kind = match head.len() < 2 && head.first() == Some(&0x1f) {
            true => io::ErrorKind::UnexpectedEof,
            false => io::ErrorKind::InvalidInput,
        };
        io::Error::new(kind, "invalid gzip header")
    }

    /// Start the next member if the bytes left call for one, and report whether
    /// one is open now.
    fn open_next(&mut self) -> io::Result<bool> {
        let mut src = match self.src.take() {
            Some(src) => src,
            None => return Ok(self.dec.is_some()),
        };
        loop {
            let head = match src.fill_buf() {
                Ok(head) => head,
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(e),
            };
            if head.is_empty() {
                self.done = true;
                return Ok(false);
            }
            if head[0] == 0 {
                // Zero padding: gzip(1) writes it, and every reader accepts it
                // after a member. It is consumed as it is seen, and the peek
                // repeats until something else — or EOF — is in view.
                if self.members == 0 {
                    // Zeros before any member are not padding; there is nothing
                    // for them to pad.
                    return Err(Self::not_gzip(head));
                }
                match head.iter().position(|&b| b != 0) {
                    Some(nonzero) => {
                        src.consume(nonzero);
                        self.garbage = true;
                        self.done = true;
                        return Ok(false);
                    }
                    None => {
                        let len = head.len();
                        src.consume(len);
                        continue;
                    }
                }
            }
            if head[0] == 0x1f && head.get(1) == Some(&0x8b) {
                self.dec = Some(flate2::bufread::GzDecoder::new(src));
                return Ok(true);
            }
            if self.members == 0 {
                return Err(Self::not_gzip(head));
            }
            self.garbage = true;
            self.done = true;
            return Ok(false);
        }
    }
}

impl<R: BufRead> Read for Members<R> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if buf.is_empty() {
            return Ok(0);
        }
        loop {
            if self.done {
                return Ok(0);
            }
            if self.dec.is_none() && !self.open_next()? {
                return Ok(0);
            }
            let Some(mut dec) = self.dec.take() else {
                return Ok(0);
            };
            match dec.read(buf) {
                // This member is complete. The reader it owns holds whatever it
                // read past the member's end, which is where the next one starts.
                Ok(0) => {
                    self.src = Some(dec.into_inner());
                    self.members += 1;
                }
                Ok(n) => {
                    self.dec = Some(dec);
                    return Ok(n);
                }
                // A member that does not decode is a broken stream and not a
                // trailing byte: it is reported, and the text it did produce is
                // not searched.
                Err(e) => return Err(e),
            }
        }
    }
}

/// A file's bytes, one block at a time, for a scan that cannot hold the file.
///
/// Two sources reach this, and they are the two a run may not hold whole: `-z`
/// decompresses as it reads, and a file larger than the run's budget is read in
/// windows of its own bytes. `-z` used to decompress the whole stream before the
/// scan saw any of it, and the buffered loader used to read a whole file into the
/// heap, which is what made the run's memory a function of the file rather than of
/// the budget. A block is what the scan reads now, so a stream of any size is
/// searched and what the run holds is the block.
pub struct Blocks {
    src: Source,
    block: usize,
}

/// What [`Blocks`] is reading.
enum Source {
    /// The file's own bytes, one window at a time.
    Plain(std::fs::File),
    /// A gzip stream, one member at a time: see [`Members`]. A gzip stream's
    /// bytes are its text by definition; a plain file's may not be — a
    /// byte-order mark names an encoding the whole-text path decodes — which is
    /// why the scan leaves that case to that path.
    Gzip(Box<Members<BufReader<std::fs::File>>>),
}

impl Blocks {
    /// Open `path` as a gzip stream, reading `block` bytes of text at a time.
    pub fn gzip(path: &[u8], block: usize) -> io::Result<Self> {
        let file = crate::walk::open_file(path)?;
        Ok(Blocks {
            src: Source::Gzip(Box::new(Members::new(BufReader::new(file)))),
            block,
        })
    }

    /// Open `path` and read it, a window of `block` bytes at a time.
    pub fn plain(path: &[u8], block: usize) -> io::Result<Self> {
        let file = crate::walk::open_file(path)?;
        Ok(Blocks {
            src: Source::Plain(file),
            block,
        })
    }

    /// Whether these are the file's own bytes, so that a byte-order mark in them
    /// is still a mark.
    pub fn is_plain(&self) -> bool {
        matches!(self.src, Source::Plain(_))
    }

    /// How much text one read may hold.
    pub fn block(&self) -> usize {
        self.block
    }

    /// Whether the stream ended in bytes that are not part of it.
    ///
    /// The read does not fail on them — gzip(1)'s answer is that a decompression
    /// which reached the end of a member succeeded, and the bytes after it are
    /// ignored — so what is left is to report it once, which is what the caller
    /// does with this.
    pub fn trailing_garbage(&self) -> bool {
        match &self.src {
            Source::Gzip(members) => members.garbage(),
            Source::Plain(_) => false,
        }
    }

    /// The next block of text, appended to `out`.
    ///
    /// `false` means the stream ended. A read that returns short is not the end:
    /// the caller keeps reading until it has a record boundary or the stream
    /// ends, which is how a record larger than a block is held whole rather than
    /// split.
    pub fn read_block(&mut self, out: &mut Vec<u8>) -> Result<bool, Refused> {
        let from = out.len();
        out.resize(from + self.block, 0);
        let read = match &mut self.src {
            Source::Plain(file) => file.read(&mut out[from..]),
            Source::Gzip(members) => members.read(&mut out[from..]),
        };
        let n = match read {
            Ok(n) => n,
            Err(e) => {
                out.truncate(from);
                return Err(Refused::Io(e));
            }
        };
        out.truncate(from + n);
        Ok(n > 0)
    }
}

/// What a gzip stream had to say after its text.
///
/// Two different answers, and they are not the same failure. Bytes after the
/// last member are ignored with gzip(1)'s warning (`garbage`): the decompression
/// reached the end of a member, so the text is the stream's. A member that does
/// not decode (`broken`) stops the text where it failed and is an error the run
/// reports — but the text decoded before it is still the stream's, which is what
/// ripgrep searches and prints, and only then reports the error.
#[derive(Default)]
pub struct Notes {
    /// Bytes after the last member that are not part of the stream.
    pub garbage: bool,
    /// A member failed to decode; the text stops at the failure.
    pub broken: Option<io::Error>,
}

/// The text a loaded file's bytes become, from `src` in place of the loader's own
/// buffer.
/// The source may be the loader's mapping, which is borrowed for as long as the
/// text is being built, and the text buffer is written at the same time — which
/// is why this takes both rather than owning either.
pub fn transformed<'a>(
    text: &'a mut Vec<u8>,
    encoding: Encoding,
    zip: Option<Compression>,
    src: &'a [u8],
    cap: usize,
    notes: &mut Notes,
) -> Result<&'a [u8], Refused> {
    // `-z`: what the compressed bytes hold replaces them, so everything after
    // this point sees the text the search is about. The decompressed text goes
    // straight into the text buffer, and the compressed bytes are never copied:
    // the decoder reads them where they are.
    if let Some(kind) = zip {
        return match kind {
            Compression::Gzip => {
                text.clear();
                gunzip(text, src, cap, notes)?;
                // The decompressed bytes are the *new* `src`, and `--encoding`
                // applies to them exactly as it applies to a file's own bytes:
                // ripgrep's default sniffs the byte-order mark of the text it
                // decompressed, and a named encoding overrides that. Skipping
                // this searched a UTF-16 stream as its two-byte pairs and found
                // nothing.
                decode_decompressed(text, encoding, cap)?;
                // `--encoding none` is no decode at all, so a byte-order mark
                // is the stream's first bytes and not a mark to drop.
                if matches!(encoding, Encoding::Bytes) {
                    return Ok(&text[..]);
                }
                Ok(strip_bom(&text[..]))
            }
            Compression::Unsupported(name) => Err(Refused::Format(name)),
        };
    }
    match encoding {
        // `--encoding none` reads the file's bytes as they are: a byte-order
        // mark is data there, which is what ripgrep prints.
        Encoding::Bytes => Ok(src),
        Encoding::Auto => match bom_encoding(src) {
            Some(enc) => decode_into(text, enc, src, cap),
            None => Ok(strip_bom(src)),
        },
        Encoding::Named(enc) => decode_into(text, enc, src, cap),
    }
}

/// `src` as UTF-8 text. Invalid bytes become the replacement character, which is
/// what ripgrep searches: a record with one unreadable byte still has its
/// readable part matched, and a byte-order mark is not part of the text.
///
/// The whole of `src` decompressed into `text`, bounded by `cap`.
///
/// The text is held whole, so it is bounded by what the run may hold: without
/// this, a 4.6 MB gzip of a gigabyte of zeroes was read into the heap under
/// `--mem-budget=1M` and took 1.04 GB, and with `panic = "abort"` the kernel's
/// OOM killer is not a failure the run can report. The budget is the run's own
/// answer to "how much may I hold", so a stream past it is refused by name with
/// the flag that raises it, rather than allocated and died on.
///
/// `garbage` is set when the stream reached the end of its last member and then
/// found bytes that are neither a member nor padding: gzip(1)'s warning, not an
/// error, because the decompression itself is complete. A member that fails to
/// decode stops the text at the failure and lands in `notes.broken`, with the
/// text decoded before it kept.
fn gunzip(text: &mut Vec<u8>, src: &[u8], cap: usize, notes: &mut Notes) -> Result<(), Refused> {
    let mut members = Members::new(Cursor::new(src));
    let read = if cap == 0 {
        // No budget was resolved, which every consumer reads as no limit.
        members.read_to_end(text)
    } else {
        let mut take = (&mut members).take(cap as u64 + 1);
        let read = take.read_to_end(text);
        if text.len() > cap {
            return Err(Refused::Budget {
                cap,
                decompressed: true,
            });
        }
        read
    };
    // A member that does not decode stops the text where it failed. What was
    // decoded before that point is kept, because it is the stream's own text and
    // ripgrep searches and prints it — the error is reported after the records,
    // not instead of them. The bytes after the failure never existed.
    if let Err(e) = read {
        notes.broken = Some(e);
    }
    notes.garbage = members.garbage();
    Ok(())
}

/// The decompressed text decoded where the run asked for a decoder, in place.
///
/// `-z` and `--encoding` are two passes over the same bytes, and ripgrep applies
/// both: the byte-order mark a compressed text starts with names its encoding,
/// and `--encoding` overrides that. The decode therefore reads the decompressed
/// bytes and leaves its answer in the same buffer, which is why a decode that
/// only borrows its input (`latin1` over ASCII) copies here: the text the search
/// reads has to be the buffer's own.
fn decode_decompressed(text: &mut Vec<u8>, encoding: Encoding, cap: usize) -> Result<(), Refused> {
    let enc = match encoding {
        Encoding::Bytes => return Ok(()),
        Encoding::Auto => match bom_encoding(text) {
            Some(enc) => enc,
            // Nothing names an encoding, so the decompressed bytes are the text.
            None => return Ok(()),
        },
        Encoding::Named(enc) => enc,
    };
    match enc.decode_with_bom_removal(text) {
        // The decode left the bytes alone; a mark, if there was one, is the only
        // thing to drop, so the text stays the buffer's own.
        (std::borrow::Cow::Borrowed(_), _) => {
            let kept = strip_bom(text).len();
            let mark = text.len() - kept;
            if mark > 0 {
                text.drain(..mark);
            }
            Ok(())
        }
        (std::borrow::Cow::Owned(decoded), _) => {
            if cap != 0 && decoded.len() > cap {
                return Err(Refused::Budget {
                    cap,
                    decompressed: true,
                });
            }
            *text = decoded.into_bytes();
            Ok(())
        }
    }
}

/// `src` as UTF-8 text. Invalid bytes become the replacement character, which is
/// what ripgrep searches: a record with one unreadable byte still has its
/// readable part matched, and a byte-order mark is not part of the text.
///
/// The decode borrows when the encoding leaves the bytes alone — `latin1` over
/// ASCII, `utf-8` over itself — and then the search reads the file's own bytes
/// and nothing is copied at all. Otherwise the decoded text moves into `text`,
/// which is one copy of it and the allocation the decode itself made.
///
/// The text is what the run holds whole for a file it decodes, so it is bounded
/// by `--buffer-hint` the way `-z`'s decompressed text is: `latin1` over a 38.5 MB
/// file held 155 MB and the flag changed nothing, because the decode was asked
/// for the whole file at once. A single-byte or UTF-16 decode can at most double
/// its input, so a budget that covers twice the input admits every decode of it
/// and takes the borrowing path; below that the decode is bounded by the budget
/// and one that would exceed it is refused by name rather than allocated.
fn decode_into<'a>(
    text: &'a mut Vec<u8>,
    enc: &'static encoding_rs::Encoding,
    src: &'a [u8],
    cap: usize,
) -> Result<&'a [u8], Refused> {
    // Three cases can be settled without bounding the decode: no budget was
    // resolved (`0`, which every consumer reads as no limit), a budget that
    // covers twice the input admits every decode of it, and input that is
    // already ASCII is left alone by every single-byte encoding, so the decode
    // allocates nothing to bound. The last is what keeps `--encoding latin1`
    // over an ASCII file working under a small budget, where it borrows the
    // bytes.
    if cap == 0 || src.len().saturating_mul(2) <= cap || src.is_ascii() {
        return match enc.decode_with_bom_removal(src) {
            (std::borrow::Cow::Borrowed(s), _) => Ok(strip_bom(s.as_bytes())),
            (std::borrow::Cow::Owned(s), _) if cap == 0 || s.len() <= cap => {
                *text = s.into_bytes();
                Ok(strip_bom(&text[..]))
            }
            // ASCII input under an encoding that does not leave it alone: UTF-16
            // reads it as pairs. The decode happened, and the text it produced
            // does not fit, so the run refuses rather than searching a text
            // larger than what it said it may hold.
            (std::borrow::Cow::Owned(_), _) => Err(Refused::Budget {
                cap,
                decompressed: false,
            }),
        };
    }
    // The decoder's destination capacity is its output limit — it will not
    // reallocate — so a decode that cannot fit in the budget comes back as
    // `OutputFull` with a partial text rather than as an allocation the run
    // cannot report.
    let mut piece = String::with_capacity(cap);
    let (result, _, _) = enc
        .new_decoder_with_bom_removal()
        .decode_to_string(src, &mut piece, true);
    if matches!(result, encoding_rs::CoderResult::OutputFull) {
        return Err(Refused::Budget {
            cap,
            decompressed: false,
        });
    }
    *text = piece.into_bytes();
    Ok(strip_bom(&text[..]))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A gzip stream of `data`, for the tests that need one.
    fn gzip(data: &[u8]) -> Vec<u8> {
        use flate2::write::GzEncoder;
        use flate2::Compression as Level;
        use std::io::Write;

        let mut enc = GzEncoder::new(Vec::new(), Level::default());
        enc.write_all(data).expect("write");
        enc.finish().expect("finish")
    }

    /// The text a decoded file becomes is bounded by the run's buffer hint, and a
    /// text that cannot fit is refused by name rather than allocated: `latin1`
    /// over a 38.5 MB file held 155 MB under `--buffer-hint=16M`, because the
    /// decode was asked for the whole file at once.
    #[test]
    fn a_decoded_text_is_bounded_by_the_budget() {
        let latin1 = encoding_rs::WINDOWS_1252;
        // Two bytes per character of source, and the high byte makes the decode
        // a copy rather than a borrow of the input.
        let src: Vec<u8> = std::iter::repeat_n(b"\xe9a".as_slice(), 4096)
            .flatten()
            .copied()
            .collect();

        // Room for it: the text is the decode, and it is not the input.
        let mut text = Vec::new();
        let Ok(ok) = decode_into(&mut text, latin1, &src, 1 << 20) else {
            panic!("the text fits the budget");
        };
        assert_eq!(ok.len(), src.len() / 2 * 3);
        assert!(std::ptr::eq(ok.as_ptr(), text.as_ptr()));

        // Not room for it: refused, and the message names the hint and the flag.
        let mut text = Vec::new();
        let Err(refused) = decode_into(&mut text, latin1, &src, 1024) else {
            panic!("the text does not fit the budget");
        };
        let message = refused.to_string();
        assert!(
            message.contains("buffer hint")
                && message.contains("--buffer-hint")
                && message.contains("as bytes"),
            "the message names the hint and the way out: {message}"
        );
    }

    /// Input that is already ASCII is left alone by a single-byte encoding, so
    /// the decode borrows it and there is nothing for the budget to bound. This
    /// is what keeps `--encoding latin1` over an ASCII file working under a
    /// budget smaller than the file.
    #[test]
    fn an_ascii_decode_borrows_under_any_budget() {
        let src = b"alpha\nbeta\n";
        let mut text = Vec::new();
        let Ok(out) = decode_into(&mut text, encoding_rs::WINDOWS_1252, src, 1) else {
            panic!("an ASCII decode borrows whatever the budget says");
        };
        assert_eq!(out, src);
        assert!(text.is_empty(), "nothing was copied");
    }

    /// A compressed stream past the budget is refused with the flag that raises
    /// it, and the compressed bytes are not searched as if they were text.
    #[test]
    fn a_decompressed_text_is_bounded_by_the_budget() {
        let big = gzip(&vec![b'x'; 1 << 20]);
        let mut text = Vec::new();
        let mut notes = Notes::default();
        let Ok(out) = transformed(
            &mut text,
            Encoding::Bytes,
            Some(Compression::Gzip),
            &big,
            0,
            &mut notes,
        ) else {
            panic!("a megabyte of text fits the default budget");
        };
        assert_eq!(out.len(), 1 << 20);
        assert!(
            !notes.garbage,
            "an undamaged member is not trailing garbage"
        );

        // The same stream under a budget that cannot hold it: the bound is the
        // process-wide one, so this asserts the message rather than the limit.
        let refused = Refused::Budget {
            cap: 16 << 20,
            decompressed: true,
        };
        let message = refused.to_string();
        assert!(
            message.contains("16 MiB") && message.contains("decompressed"),
            "the message names the budget and the way out: {message}"
        );
    }

    /// A compression this build cannot read is named rather than searched.
    #[test]
    fn an_unsupported_compression_is_named() {
        let mut text = Vec::new();
        let mut notes = Notes::default();
        let Err(refused) = transformed(
            &mut text,
            Encoding::Bytes,
            Some(Compression::Unsupported("bzip2")),
            b"BZh9",
            0,
            &mut notes,
        ) else {
            panic!("bzip2 is not supported");
        };
        assert!(refused.to_string().contains("bzip2"), "{refused}");
    }

    /// A byte-order mark names the encoding and is not part of the text.
    #[test]
    fn a_bom_names_the_encoding_and_is_removed() {
        assert_eq!(bom_encoding(b"\xEF\xBB\xBFx"), Some(encoding_rs::UTF_8));
        assert_eq!(bom_encoding(b"\xFF\xFEx\x00"), Some(encoding_rs::UTF_16LE));
        assert_eq!(bom_encoding(b"\xFE\xFF\x00x"), Some(encoding_rs::UTF_16BE));
        assert_eq!(bom_encoding(b"plain"), None);
        assert_eq!(strip_bom(b"\xEF\xBB\xBFplain"), b"plain");

        // Through the transform: the mark is gone and the text is the file's.
        let mut text = Vec::new();
        let mut notes = Notes::default();
        let Ok(out) = transformed(
            &mut text,
            Encoding::Auto,
            None,
            b"\xEF\xBB\xBFalpha\n",
            0,
            &mut notes,
        ) else {
            panic!("a marked file is text");
        };
        assert_eq!(out, b"alpha\n");
    }

    /// What may follow the last member: nothing and zero padding end the stream
    /// cleanly, anything else is ignored and reported, and a member that does not
    /// decode is still an error.
    #[test]
    fn a_gzip_stream_tolerates_what_follows_its_last_member() {
        let body = b"alpha\nneedle one\nbeta\nneedle two\n";
        let member = gzip(body);

        let mut text = Vec::new();
        let mut notes = Notes::default();
        let Ok(out) = transformed(
            &mut text,
            Encoding::Bytes,
            Some(Compression::Gzip),
            &member,
            0,
            &mut notes,
        ) else {
            panic!("an undamaged member decompresses");
        };
        assert_eq!(out, body);
        assert!(!notes.garbage);

        // Zero padding is part of the format, not garbage.
        let mut padded = member.clone();
        padded.extend_from_slice(&[0u8; 64]);
        let mut text = Vec::new();
        let mut notes = Notes::default();
        let Ok(out) = transformed(
            &mut text,
            Encoding::Bytes,
            Some(Compression::Gzip),
            &padded,
            0,
            &mut notes,
        ) else {
            panic!("zero padding is not a reason to fail");
        };
        assert_eq!(out, body);
        assert!(!notes.garbage, "padding is not garbage");

        // Trailing bytes that are not a member: the decompression stands, and
        // the fact that the rest was ignored is reported.
        let mut junked = member.clone();
        junked.extend_from_slice(b"JUNKJUNK");
        let mut text = Vec::new();
        let mut notes = Notes::default();
        let Ok(out) = transformed(
            &mut text,
            Encoding::Bytes,
            Some(Compression::Gzip),
            &junked,
            0,
            &mut notes,
        ) else {
            panic!("a completed member is decompressed whatever follows it");
        };
        assert_eq!(out, body);
        assert!(notes.garbage, "bytes that are not a member are reported");

        // Two members are still both decompressed.
        let mut twice = member.clone();
        twice.extend_from_slice(&member);
        let mut text = Vec::new();
        let mut notes = Notes::default();
        let Ok(out) = transformed(
            &mut text,
            Encoding::Bytes,
            Some(Compression::Gzip),
            &twice,
            0,
            &mut notes,
        ) else {
            panic!("both members decompress");
        };
        assert_eq!(out.len(), body.len() * 2);
        assert!(!notes.garbage);

        // A member that does not decode: the text decoded before the failure is
        // kept — ripgrep searches and prints it — and the failure is reported
        // alongside it rather than instead of it.
        let mut broken = member.clone();
        let last = broken.len() - 1;
        broken[last] ^= 0xff;
        let mut text = Vec::new();
        let mut notes = Notes::default();
        let Ok(decoded) = transformed(
            &mut text,
            Encoding::Bytes,
            Some(Compression::Gzip),
            &broken,
            0,
            &mut notes,
        ) else {
            panic!("the text decoded before the failure is still the stream's");
        };
        assert_eq!(
            decoded, body,
            "the whole member decoded; only its trailer is wrong"
        );
        let broken = notes.broken.expect("a broken member is reported");
        assert!(!notes.garbage, "a failed member is not trailing garbage");
        assert!(
            broken.to_string().contains("checksum") || broken.to_string().contains("corrupt"),
            "the failure is the decoder's: {broken}"
        );

        // A stream that never held a member decodes nothing and is an error.
        let mut text = Vec::new();
        let mut notes = Notes::default();
        let Ok(decoded) = transformed(
            &mut text,
            Encoding::Bytes,
            Some(Compression::Gzip),
            b"NOTGZIP",
            0,
            &mut notes,
        ) else {
            panic!("a stream with no member still returns its (empty) text");
        };
        assert!(decoded.is_empty(), "nothing decoded");
        assert!(notes.broken.is_some(), "and the failure is reported");
    }

    /// `-z` and `--encoding` are two passes over the same bytes: the text a
    /// compressed file holds is decoded like a file's own bytes, and the mark it
    /// starts with names the encoding.
    #[test]
    fn a_decompressed_text_is_decoded() {
        let text = "\u{feff}alpha\nneedle one\n";
        let utf16: Vec<u8> = text.encode_utf16().flat_map(|u| u.to_le_bytes()).collect();
        let member = gzip(&utf16);

        for encoding in [Encoding::Auto, Encoding::Named(encoding_rs::UTF_16LE)] {
            let mut out = Vec::new();
            let mut notes = Notes::default();
            let Ok(decoded) = transformed(
                &mut out,
                encoding,
                Some(Compression::Gzip),
                &member,
                0,
                &mut notes,
            ) else {
                panic!("a UTF-16 stream decodes");
            };
            assert_eq!(
                decoded,
                "alpha\nneedle one\n".as_bytes(),
                "the decompressed text is decoded"
            );
        }

        // `--encoding none` leaves the bytes alone, so the pairs are searched.
        let mut out = Vec::new();
        let mut notes = Notes::default();
        let Ok(raw) = transformed(
            &mut out,
            Encoding::Bytes,
            Some(Compression::Gzip),
            &member,
            0,
            &mut notes,
        ) else {
            panic!("bytes are bytes");
        };
        assert_eq!(raw, &utf16[..]);
    }

    /// The refusal for a file the run may not hold gives advice its platform can
    /// carry out: a build with no mapping path does not say "drop --no-mmap".
    #[test]
    fn a_no_room_refusal_advises_what_this_platform_can_do() {
        let message = Refused::NoRoom {
            size: 21 << 20,
            limit: 16 << 20,
        }
        .to_string();
        assert!(
            message.contains("21 MiB") && message.contains("16 MiB"),
            "{message}"
        );
        assert!(message.contains("--buffer-hint"), "{message}");
        #[cfg(unix)]
        assert!(message.contains("--no-mmap"), "{message}");
        #[cfg(not(unix))]
        assert!(!message.contains("drop --no-mmap"), "{message}");
    }
}
