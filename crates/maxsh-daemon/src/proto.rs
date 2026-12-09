//! Compact zero-dependency binary wire protocol between Thin Shim and Resident Daemon.
//!
//! Avoids `serde`/`bincode` bloat and supports 8-byte environment-hash delta caching
//! so repeated Shim invocations never retransmit 20 KiB environment blocks.

use std::io::{self, Read, Write};

pub const PROTO_MAGIC: [u8; 4] = *b"MXS1";

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MsgKind {
    ExecReq = 1,
    StatusReq = 2,
    ShutdownReq = 3,
    EnvNeedFull = 4,
    EnvFull = 5,
    StdoutChunk = 6,
    StderrChunk = 7,
    ExitResp = 8,
    StatusResp = 9,
    StdinChunk = 10,
    StdinEof = 11,
}

impl MsgKind {
    pub fn from_u8(v: u8) -> io::Result<Self> {
        match v {
            1 => Ok(Self::ExecReq),
            2 => Ok(Self::StatusReq),
            3 => Ok(Self::ShutdownReq),
            4 => Ok(Self::EnvNeedFull),
            5 => Ok(Self::EnvFull),
            6 => Ok(Self::StdoutChunk),
            7 => Ok(Self::StderrChunk),
            8 => Ok(Self::ExitResp),
            9 => Ok(Self::StatusResp),
            10 => Ok(Self::StdinChunk),
            11 => Ok(Self::StdinEof),
            _ => Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("unknown proto tag {v}"),
            )),
        }
    }
}

/// Write a single framed packet: `[kind: u8][len: u32 LE][payload]`.
pub fn write_frame(w: &mut impl Write, kind: MsgKind, payload: &[u8]) -> io::Result<()> {
    let mut hdr = [0u8; 5];
    hdr[0] = kind as u8;
    hdr[1..5].copy_from_slice(&(payload.len() as u32).to_le_bytes());
    w.write_all(&hdr)?;
    if !payload.is_empty() {
        w.write_all(payload)?;
    }
    Ok(())
}

/// Read a single framed packet.
pub fn read_frame(r: &mut impl Read) -> io::Result<(MsgKind, Vec<u8>)> {
    let mut hdr = [0u8; 5];
    r.read_exact(&mut hdr)?;
    let kind = MsgKind::from_u8(hdr[0])?;
    let len = u32::from_le_bytes(hdr[1..5].try_into().unwrap()) as usize;
    if len > (64 << 20) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "frame exceeds 64 MiB limit",
        ));
    }
    let mut buf = vec![0u8; len];
    if len > 0 {
        r.read_exact(&mut buf)?;
    }
    Ok((kind, buf))
}

#[derive(Clone, Debug)]
pub struct ExecRequest {
    pub applet: String,
    pub cwd: String,
    pub env_hash: u64,
    pub posix_mode: bool,
    pub json_output: bool,
    pub has_stdin: bool,
    pub timeout_ms: u64,
    pub max_output_bytes: u64,
    pub session_id: String,
    pub args: Vec<String>,
}

impl ExecRequest {
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(256);
        out.extend_from_slice(&PROTO_MAGIC);
        put_str(&mut out, &self.applet);
        put_str(&mut out, &self.cwd);
        out.extend_from_slice(&self.env_hash.to_le_bytes());
        let flags = u8::from(self.posix_mode)
            | (u8::from(self.json_output) << 1)
            | (u8::from(self.has_stdin) << 2);
        out.push(flags);
        out.extend_from_slice(&self.timeout_ms.to_le_bytes());
        out.extend_from_slice(&self.max_output_bytes.to_le_bytes());
        put_str(&mut out, &self.session_id);
        out.extend_from_slice(&(self.args.len() as u32).to_le_bytes());
        for a in &self.args {
            put_str(&mut out, a);
        }
        out
    }

    pub fn decode(buf: &[u8]) -> io::Result<Self> {
        let mut cur = 0usize;
        if buf.len() < 4 || buf[..4] != PROTO_MAGIC {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "bad magic"));
        }
        cur += 4;
        let applet = get_str(buf, &mut cur)?;
        let cwd = get_str(buf, &mut cur)?;
        let env_hash = get_u64(buf, &mut cur)?;
        let flags = get_u8(buf, &mut cur)?;
        let timeout_ms = get_u64(buf, &mut cur)?;
        let max_output_bytes = get_u64(buf, &mut cur)?;
        let session_id = get_str(buf, &mut cur)?;
        let argc = get_u32(buf, &mut cur)? as usize;
        let mut args = Vec::with_capacity(argc.min(1024));
        for _ in 0..argc {
            args.push(get_str(buf, &mut cur)?);
        }
        Ok(Self {
            applet,
            cwd,
            env_hash,
            posix_mode: (flags & 1) != 0,
            json_output: (flags & 2) != 0,
            has_stdin: (flags & 4) != 0,
            timeout_ms,
            max_output_bytes,
            session_id,
            args,
        })
    }
}

pub fn encode_env(pairs: &[(String, String)]) -> Vec<u8> {
    let mut out = Vec::with_capacity(pairs.len() * 48);
    out.extend_from_slice(&(pairs.len() as u32).to_le_bytes());
    for (k, v) in pairs {
        put_str(&mut out, k);
        put_str(&mut out, v);
    }
    out
}

pub fn decode_env(buf: &[u8]) -> io::Result<Vec<(String, String)>> {
    let mut cur = 0usize;
    let n = get_u32(buf, &mut cur)? as usize;
    let mut pairs = Vec::with_capacity(n.min(4096));
    for _ in 0..n {
        let k = get_str(buf, &mut cur)?;
        let v = get_str(buf, &mut cur)?;
        pairs.push((k, v));
    }
    Ok(pairs)
}

#[inline]
fn put_str(out: &mut Vec<u8>, s: &str) {
    let b = s.as_bytes();
    out.extend_from_slice(&(b.len() as u32).to_le_bytes());
    out.extend_from_slice(b);
}

#[inline]
fn get_u8(buf: &[u8], cur: &mut usize) -> io::Result<u8> {
    if *cur + 1 > buf.len() {
        return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "eof u8"));
    }
    let v = buf[*cur];
    *cur += 1;
    Ok(v)
}

#[inline]
fn get_u32(buf: &[u8], cur: &mut usize) -> io::Result<u32> {
    if *cur + 4 > buf.len() {
        return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "eof u32"));
    }
    let v = u32::from_le_bytes(buf[*cur..*cur + 4].try_into().unwrap());
    *cur += 4;
    Ok(v)
}

#[inline]
fn get_u64(buf: &[u8], cur: &mut usize) -> io::Result<u64> {
    if *cur + 8 > buf.len() {
        return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "eof u64"));
    }
    let v = u64::from_le_bytes(buf[*cur..*cur + 8].try_into().unwrap());
    *cur += 8;
    Ok(v)
}

#[inline]
fn get_str(buf: &[u8], cur: &mut usize) -> io::Result<String> {
    let n = get_u32(buf, cur)? as usize;
    if *cur + n > buf.len() {
        return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "eof str"));
    }
    let s = String::from_utf8_lossy(&buf[*cur..*cur + n]).into_owned();
    *cur += n;
    Ok(s)
}
