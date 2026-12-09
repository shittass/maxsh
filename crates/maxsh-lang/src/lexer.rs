//! SIMD-accelerated POSIX.1-2024 + Bash lexer using `maxgrep::simd::NibbleLut`
//! (`vpshufb`) to scan unquoted literal spans at 32 bytes/step, with complete
//! quoting, `$(...)`, `$((...))`, `${...}`, `((...))`, and heredoc support.

use std::sync::OnceLock;

use maxgrep::simd::{first_in_nibble_lut, NibbleLut};

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Tok {
    Word(String),
    IoNumber(u32),
    Newline,
    Pipe,        // |
    PipeAnd,     // |&
    AndIf,       // &&
    OrIf,        // ||
    Semi,        // ;
    DSemi,       // ;;
    SemiAnd,     // ;&
    DSemiAnd,    // ;;&
    Amp,         // &
    LParen,      // (
    RParen,      // )
    DLParen(String), // (( ... )) arithmetic command body
    Less,        // <
    Greater,     // >
    DGreater,    // >>
    Clobber,     // >|
    LessGreat,   // <>
    LessAnd,     // <&
    GreatAnd,    // >&
    AndGreat,    // &>
    AndDGreat,   // &>>
    TLess,       // <<<
    HereDoc {
        body: String,
        expand: bool,
        strip_tabs: bool,
    },
    Eof,
}

/// Static AVX2/SSSE3 `NibbleLut` matching unquoted word stop bytes:
/// ` `, `\t`, `\r`, `\n`, `|`, `&`, `;`, `<`, `>`, `(`, `)`, `'`, `"`, `\`, `$`, `` ` ``
fn word_stop_lut() -> &'static NibbleLut {
    static LUT: OnceLock<NibbleLut> = OnceLock::new();
    LUT.get_or_init(|| {
        let mut bits = [false; 256];
        for &b in b" \t\r\n|&;<>()'\"\\$`" {
            bits[b as usize] = true;
        }
        NibbleLut::try_from_bitset(&bits).expect("shell stop set fits in 8 nibble planes")
    })
}

struct PendingHeredoc {
    tok_idx: usize,
    delim: String,
    strip_tabs: bool,
}

/// Tokenize a full POSIX/Bash script into a flat `Vec<Tok>` (including resolved heredocs).
pub fn tokenize(input: &str) -> Result<Vec<Tok>, String> {
    let bytes = input.as_bytes();
    let mut pos = 0usize;
    let mut toks: Vec<Tok> = Vec::with_capacity(input.len() / 5 + 8);
    let mut pending_heredocs: Vec<PendingHeredoc> = Vec::new();
    let lut = word_stop_lut();

    while pos < bytes.len() {
        // Skip horizontal whitespace
        while pos < bytes.len() && (bytes[pos] == b' ' || bytes[pos] == b'\t' || bytes[pos] == b'\r')
        {
            pos += 1;
        }
        if pos >= bytes.len() {
            break;
        }

        // Line continuation outside quotes: `\` + `\n` (or `\r\n`)
        if bytes[pos] == b'\\' {
            if pos + 1 < bytes.len() && bytes[pos + 1] == b'\n' {
                pos += 2;
                continue;
            }
            if pos + 2 < bytes.len() && bytes[pos + 1] == b'\r' && bytes[pos + 2] == b'\n' {
                pos += 3;
                continue;
            }
        }

        // Comment `#` starts at token boundary
        if bytes[pos] == b'#' {
            if let Some(nl) = memchr::memchr(b'\n', &bytes[pos..]) {
                pos += nl;
            } else {
                pos = bytes.len();
            }
            continue;
        }

        // Newline (also consumes any queued heredoc bodies!)
        if bytes[pos] == b'\n' {
            pos += 1;
            toks.push(Tok::Newline);
            if !pending_heredocs.is_empty() {
                for hd in pending_heredocs.drain(..) {
                    let body = consume_heredoc_body(input, &mut pos, &hd.delim, hd.strip_tabs);
                    if let Tok::HereDoc { body: ref mut b, .. } = toks[hd.tok_idx] {
                        *b = body;
                    }
                }
            }
            continue;
        }

        // Multi-char operators
        let rest = &bytes[pos..];
        if rest.starts_with(b"&&") {
            toks.push(Tok::AndIf);
            pos += 2;
            continue;
        }
        if rest.starts_with(b"||") {
            toks.push(Tok::OrIf);
            pos += 2;
            continue;
        }
        if rest.starts_with(b"|&") {
            toks.push(Tok::PipeAnd);
            pos += 2;
            continue;
        }
        if rest.starts_with(b";;&") {
            toks.push(Tok::DSemiAnd);
            pos += 3;
            continue;
        }
        if rest.starts_with(b";;") {
            toks.push(Tok::DSemi);
            pos += 2;
            continue;
        }
        if rest.starts_with(b";&") {
            toks.push(Tok::SemiAnd);
            pos += 2;
            continue;
        }
        if rest.starts_with(b"&>>") {
            toks.push(Tok::AndDGreat);
            pos += 3;
            continue;
        }
        if rest.starts_with(b"&>") {
            toks.push(Tok::AndGreat);
            pos += 2;
            continue;
        }
        if rest.starts_with(b"<<<") {
            toks.push(Tok::TLess);
            pos += 3;
            continue;
        }
        if rest.starts_with(b"<<-") || rest.starts_with(b"<<") {
            let strip_tabs = rest.starts_with(b"<<-");
            pos += if strip_tabs { 3 } else { 2 };
            while pos < bytes.len() && (bytes[pos] == b' ' || bytes[pos] == b'\t') {
                pos += 1;
            }
            let raw_delim = read_word(input, &mut pos, lut)?;
            if raw_delim.is_empty() {
                return Err("expected heredoc delimiter after '<<'".into());
            }
            let (delim, quoted) = strip_heredoc_delim(&raw_delim);
            let idx = toks.len();
            toks.push(Tok::HereDoc {
                body: String::new(),
                expand: !quoted,
                strip_tabs,
            });
            pending_heredocs.push(PendingHeredoc {
                tok_idx: idx,
                delim,
                strip_tabs,
            });
            continue;
        }
        if rest.starts_with(b">>") {
            toks.push(Tok::DGreater);
            pos += 2;
            continue;
        }
        if rest.starts_with(b">|") {
            toks.push(Tok::Clobber);
            pos += 2;
            continue;
        }
        if rest.starts_with(b"<>") {
            toks.push(Tok::LessGreat);
            pos += 2;
            continue;
        }
        if rest.starts_with(b"<&") {
            toks.push(Tok::LessAnd);
            pos += 2;
            continue;
        }
        if rest.starts_with(b">&") {
            toks.push(Tok::GreatAnd);
            pos += 2;
            continue;
        }
        if rest.starts_with(b"((") {
            // Check if this is `(( expr ))` (and not a subshell of a subshell `((cmd); cmd)`).
            if let Some((expr, end_pos)) = try_read_arith_cmd(input, pos) {
                toks.push(Tok::DLParen(expr));
                pos = end_pos;
                continue;
            }
        }

        // Single-char operators
        match bytes[pos] {
            b'|' => {
                toks.push(Tok::Pipe);
                pos += 1;
                continue;
            }
            b';' => {
                toks.push(Tok::Semi);
                pos += 1;
                continue;
            }
            b'&' => {
                toks.push(Tok::Amp);
                pos += 1;
                continue;
            }
            b'(' => {
                toks.push(Tok::LParen);
                pos += 1;
                continue;
            }
            b')' => {
                toks.push(Tok::RParen);
                pos += 1;
                continue;
            }
            b'<' if !rest.starts_with(b"<(") => {
                toks.push(Tok::Less);
                pos += 1;
                continue;
            }
            b'>' if !rest.starts_with(b">(") => {
                toks.push(Tok::Greater);
                pos += 1;
                continue;
            }
            _ => {}
        }

        // Read word (also checks IO_NUMBER like `2>&1` or `3>file`)
        let start = pos;
        let word = read_word(input, &mut pos, lut)?;
        if pos < bytes.len()
            && (bytes[pos] == b'<' || bytes[pos] == b'>')
            && !word.is_empty()
            && word.bytes().all(|b| b.is_ascii_digit())
            && bytes[start..pos].iter().all(|b| b.is_ascii_digit())
        {
            if let Ok(fd) = word.parse::<u32>() {
                toks.push(Tok::IoNumber(fd));
                continue;
            }
        }
        toks.push(Tok::Word(word));
    }

    toks.push(Tok::Eof);
    Ok(toks)
}

fn try_read_arith_cmd(input: &str, start: usize) -> Option<(String, usize)> {
    let bytes = input.as_bytes();
    let mut i = start + 2;
    let mut depth = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'(' {
            depth += 1;
            i += 1;
        } else if bytes[i] == b')' {
            if depth == 0 {
                if i + 1 < bytes.len() && bytes[i + 1] == b')' {
                    return Some((input[start + 2..i].to_string(), i + 2));
                }
                return None;
            }
            depth -= 1;
            i += 1;
        } else if bytes[i] == b'\'' {
            i += 1;
            while i < bytes.len() && bytes[i] != b'\'' {
                i += 1;
            }
            if i < bytes.len() {
                i += 1;
            }
        } else {
            i += 1;
        }
    }
    None
}

/// Read one shell word using SIMD `NibbleLut` fast jumps over plain runs.
fn read_word(input: &str, pos: &mut usize, lut: &NibbleLut) -> Result<String, String> {
    let bytes = input.as_bytes();
    let mut out = String::new();

    while *pos < bytes.len() {
        // SIMD fast skip over plain word characters!
        let rem = &bytes[*pos..];
        let jump = first_in_nibble_lut(rem, lut).unwrap_or(rem.len());
        if jump > 0 {
            out.push_str(&input[*pos..*pos + jump]);
            *pos += jump;
            if *pos >= bytes.len() {
                break;
            }
        }

        let b = bytes[*pos];
        match b {
            b' ' | b'\t' | b'\r' | b'\n' | b'|' | b'&' | b';' | b')' => break,
            b'<' | b'>' => {
                // Process substitution `<(...)` / `>(...)` stays attached to word!
                if *pos + 1 < bytes.len() && bytes[*pos + 1] == b'(' {
                    let s = *pos;
                    *pos += 2;
                    scan_balanced_paren(bytes, pos)?;
                    out.push_str(&input[s..*pos]);
                } else {
                    break;
                }
            }
            b'(' => {
                // Array assignment `arr=(a b c)` keeps `(...)` attached if immediately after `=`!
                if out.ends_with('=') {
                    let s = *pos;
                    *pos += 1;
                    scan_balanced_paren(bytes, pos)?;
                    out.push_str(&input[s..*pos]);
                } else {
                    break;
                }
            }
            b'\\' => {
                if *pos + 1 < bytes.len() && bytes[*pos + 1] == b'\n' {
                    *pos += 2;
                    continue;
                }
                if *pos + 2 < bytes.len() && bytes[*pos + 1] == b'\r' && bytes[*pos + 2] == b'\n' {
                    *pos += 3;
                    continue;
                }
                out.push('\\');
                *pos += 1;
                if *pos < bytes.len() {
                    let ch = input[*pos..].chars().next().unwrap();
                    out.push(ch);
                    *pos += ch.len_utf8();
                }
            }
            b'\'' => {
                let s = *pos;
                *pos += 1;
                if let Some(rel) = memchr::memchr(b'\'', &bytes[*pos..]) {
                    *pos += rel + 1;
                    out.push_str(&input[s..*pos]);
                } else {
                    return Err("unterminated single quote".into());
                }
            }
            b'"' => {
                let s = *pos;
                *pos += 1;
                scan_double_quoted(bytes, pos)?;
                out.push_str(&input[s..*pos]);
            }
            b'`' => {
                let s = *pos;
                *pos += 1;
                while *pos < bytes.len() {
                    if bytes[*pos] == b'\\' && *pos + 1 < bytes.len() {
                        *pos += 2;
                        continue;
                    }
                    if bytes[*pos] == b'`' {
                        *pos += 1;
                        break;
                    }
                    *pos += 1;
                }
                out.push_str(&input[s..*pos]);
            }
            b'$' => {
                let s = *pos;
                *pos += 1;
                if *pos < bytes.len() {
                    match bytes[*pos] {
                        b'(' => {
                            *pos += 1;
                            if *pos < bytes.len() && bytes[*pos] == b'(' {
                                *pos += 1;
                                scan_balanced_dparen(bytes, pos)?;
                            } else {
                                scan_balanced_paren(bytes, pos)?;
                            }
                        }
                        b'{' => {
                            *pos += 1;
                            scan_balanced_brace(bytes, pos)?;
                        }
                        b'\'' => {
                            // ANSI-C quoting `$'...'`
                            *pos += 1;
                            while *pos < bytes.len() {
                                if bytes[*pos] == b'\\' && *pos + 1 < bytes.len() {
                                    *pos += 2;
                                    continue;
                                }
                                if bytes[*pos] == b'\'' {
                                    *pos += 1;
                                    break;
                                }
                                *pos += 1;
                            }
                        }
                        _ => {}
                    }
                }
                out.push_str(&input[s..*pos]);
            }
            _ => {
                let ch = input[*pos..].chars().next().unwrap();
                out.push(ch);
                *pos += ch.len_utf8();
            }
        }
    }

    Ok(out)
}

fn scan_double_quoted(bytes: &[u8], pos: &mut usize) -> Result<(), String> {
    while *pos < bytes.len() {
        match bytes[*pos] {
            b'\\' if *pos + 1 < bytes.len() => *pos += 2,
            b'"' => {
                *pos += 1;
                return Ok(());
            }
            b'$' if *pos + 1 < bytes.len() && bytes[*pos + 1] == b'(' => {
                *pos += 2;
                if *pos < bytes.len() && bytes[*pos] == b'(' {
                    *pos += 1;
                    scan_balanced_dparen(bytes, pos)?;
                } else {
                    scan_balanced_paren(bytes, pos)?;
                }
            }
            b'$' if *pos + 1 < bytes.len() && bytes[*pos + 1] == b'{' => {
                *pos += 2;
                scan_balanced_brace(bytes, pos)?;
            }
            _ => *pos += 1,
        }
    }
    Err("unterminated double quote".into())
}

fn scan_balanced_paren(bytes: &[u8], pos: &mut usize) -> Result<(), String> {
    let mut depth = 1usize;
    while *pos < bytes.len() {
        match bytes[*pos] {
            b'\\' if *pos + 1 < bytes.len() => *pos += 2,
            b'\'' => {
                *pos += 1;
                if let Some(rel) = memchr::memchr(b'\'', &bytes[*pos..]) {
                    *pos += rel + 1;
                } else {
                    return Err("unterminated single quote inside $(...)".into());
                }
            }
            b'"' => {
                *pos += 1;
                scan_double_quoted(bytes, pos)?;
            }
            b'(' => {
                depth += 1;
                *pos += 1;
            }
            b')' => {
                depth -= 1;
                *pos += 1;
                if depth == 0 {
                    return Ok(());
                }
            }
            _ => *pos += 1,
        }
    }
    Err("unterminated '(' / '$(...)'".into())
}

fn scan_balanced_dparen(bytes: &[u8], pos: &mut usize) -> Result<(), String> {
    let mut inner = 0usize;
    while *pos < bytes.len() {
        match bytes[*pos] {
            b'(' => {
                inner += 1;
                *pos += 1;
            }
            b')' => {
                if inner == 0 && *pos + 1 < bytes.len() && bytes[*pos + 1] == b')' {
                    *pos += 2;
                    return Ok(());
                }
                inner = inner.saturating_sub(1);
                *pos += 1;
            }
            _ => *pos += 1,
        }
    }
    Err("unterminated '$((...))'".into())
}

fn scan_balanced_brace(bytes: &[u8], pos: &mut usize) -> Result<(), String> {
    let mut depth = 1usize;
    while *pos < bytes.len() {
        match bytes[*pos] {
            b'\\' if *pos + 1 < bytes.len() => *pos += 2,
            b'\'' => {
                *pos += 1;
                if let Some(rel) = memchr::memchr(b'\'', &bytes[*pos..]) {
                    *pos += rel + 1;
                } else {
                    return Err("unterminated single quote in ${...}".into());
                }
            }
            b'"' => {
                *pos += 1;
                scan_double_quoted(bytes, pos)?;
            }
            b'{' => {
                depth += 1;
                *pos += 1;
            }
            b'}' => {
                depth -= 1;
                *pos += 1;
                if depth == 0 {
                    return Ok(());
                }
            }
            _ => *pos += 1,
        }
    }
    Err("unterminated '${...}'".into())
}

fn strip_heredoc_delim(raw: &str) -> (String, bool) {
    let mut out = String::with_capacity(raw.len());
    let mut quoted = false;
    let mut chars = raw.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '\'' | '"' => quoted = true,
            '\\' => {
                quoted = true;
                if let Some(n) = chars.next() {
                    out.push(n);
                }
            }
            _ => out.push(c),
        }
    }
    (out, quoted)
}

fn consume_heredoc_body(input: &str, pos: &mut usize, delim: &str, strip_tabs: bool) -> String {
    let bytes = input.as_bytes();
    let mut body = String::new();
    while *pos < bytes.len() {
        let line_start = *pos;
        let line_end = match memchr::memchr(b'\n', &bytes[*pos..]) {
            Some(rel) => {
                *pos += rel + 1;
                line_start + rel
            }
            None => {
                *pos = bytes.len();
                bytes.len()
            }
        };
        let mut line = &input[line_start..line_end];
        if let Some(s) = line.strip_suffix('\r') {
            line = s;
        }
        let check = if strip_tabs {
            line.trim_start_matches('\t')
        } else {
            line
        };
        if check == delim {
            break;
        }
        body.push_str(check);
        body.push('\n');
    }
    body
}
