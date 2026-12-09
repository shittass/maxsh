//! Agent-friendly bounded output capture: retains head 60% + rolling tail 40%
//! with exact SIMD byte/line accounting so huge command output never OOMs or
//! blows up an AI agent's context window while preserving both initial errors
//! and final summaries.

use std::collections::VecDeque;

/// Smart bounded output collector for AI agent execution modes (`--max-output`, `--agent-rpc`).
pub struct BoundedCapture {
    max_bytes: usize,
    head_cap: usize,
    tail_cap: usize,
    head: Vec<u8>,
    tail: VecDeque<u8>,
    pub total_bytes: u64,
    pub total_lines: u64,
    pub truncated: bool,
}

impl BoundedCapture {
    pub fn new(max_bytes: usize) -> Self {
        let max_bytes = max_bytes.max(128);
        let head_cap = (max_bytes * 3) / 5;
        let tail_cap = max_bytes.saturating_sub(head_cap);
        Self {
            max_bytes,
            head_cap,
            tail_cap,
            head: Vec::with_capacity(head_cap.min(64 * 1024)),
            tail: VecDeque::new(),
            total_bytes: 0,
            total_lines: 0,
            truncated: false,
        }
    }

    pub fn push(&mut self, bytes: &[u8]) {
        if bytes.is_empty() {
            return;
        }
        self.total_bytes += bytes.len() as u64;
        self.total_lines += memchr::memchr_iter(b'\n', bytes).count() as u64;

        let mut rest = bytes;
        if !self.truncated {
            let room = self.head_cap.saturating_sub(self.head.len());
            if rest.len() <= room {
                self.head.extend_from_slice(rest);
                return;
            }
            if room > 0 {
                self.head.extend_from_slice(&rest[..room]);
                rest = &rest[room..];
            }
            // Buffer into tail; only mark truncated once total > max_bytes
            if self.tail.len() + rest.len() <= self.tail_cap {
                self.tail.extend(rest.iter().copied());
                return;
            }
            self.truncated = true;
        }

        if self.tail_cap == 0 {
            return;
        }
        if rest.len() >= self.tail_cap {
            self.tail.clear();
            let start = rest.len() - self.tail_cap;
            self.tail.extend(rest[start..].iter().copied());
        } else {
            let need_drop = (self.tail.len() + rest.len()).saturating_sub(self.tail_cap);
            if need_drop > 0 {
                self.tail.drain(..need_drop);
            }
            self.tail.extend(rest.iter().copied());
        }
    }

    /// Materialize the final output bytes (verbatim if not truncated, or head + marker + tail).
    pub fn finish(&self) -> Vec<u8> {
        if !self.truncated {
            let mut out = Vec::with_capacity(self.head.len() + self.tail.len());
            out.extend_from_slice(&self.head);
            let (a, b) = self.tail.as_slices();
            out.extend_from_slice(a);
            out.extend_from_slice(b);
            return out;
        }
        let omitted = self
            .total_bytes
            .saturating_sub((self.head.len() + self.tail.len()) as u64);
        let marker = format!(
            "\n... [maxsh truncated {} bytes (total {} bytes, {} lines, limit {} bytes)] ...\n",
            omitted, self.total_bytes, self.total_lines, self.max_bytes
        );
        let mut out = Vec::with_capacity(self.head.len() + marker.len() + self.tail.len());
        out.extend_from_slice(&self.head);
        out.extend_from_slice(marker.as_bytes());
        let (a, b) = self.tail.as_slices();
        out.extend_from_slice(a);
        out.extend_from_slice(b);
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bounded_capture_preserves_head_and_tail() {
        let mut cap = BoundedCapture::new(200);
        for i in 0..100 {
            cap.push(format!("line-{i:04}-payload\n").as_bytes());
        }
        assert!(cap.truncated);
        assert_eq!(cap.total_lines, 100);
        let out = String::from_utf8(cap.finish()).unwrap();
        assert!(out.starts_with("line-0000-payload"));
        assert!(out.contains("maxsh truncated"));
        assert!(out.ends_with("line-0099-payload\n"));
    }
}
