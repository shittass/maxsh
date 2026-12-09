//! Bounded in-process zero-copy `DataSlab` pipe channel with backpressure
//! and immediate upstream early-exit cancellation on reader drop.

use std::collections::VecDeque;
use std::io;
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use crate::cancel::CancelToken;
use crate::slab::DataSlab;

/// Result of a timed readiness check on a reader (`read -t`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WaitStatus {
    Ready,
    Timeout,
    Eof,
}

const DEFAULT_CAP_SLABS: usize = 64;

struct PipeState {
    queue: VecDeque<DataSlab>,
    cap: usize,
    tx_count: usize,
    rx_alive: bool,
}

struct PipeShared {
    mu: Mutex<PipeState>,
    not_empty: Condvar,
    not_full: Condvar,
    cancel: Arc<CancelToken>,
}

/// Sender half of an in-process zero-copy pipe.
pub struct PipeTx {
    shared: Arc<PipeShared>,
}

/// Receiver half of an in-process zero-copy pipe.
pub struct PipeRx {
    shared: Arc<PipeShared>,
    cur: Option<DataSlab>,
    cur_pos: usize,
}

/// Create a bounded in-process zero-copy pipe linked to `cancel`.
pub fn pipe_channel(cancel: Arc<CancelToken>) -> (PipeTx, PipeRx) {
    let shared = Arc::new(PipeShared {
        mu: Mutex::new(PipeState {
            queue: VecDeque::with_capacity(DEFAULT_CAP_SLABS),
            cap: DEFAULT_CAP_SLABS,
            tx_count: 1,
            rx_alive: true,
        }),
        not_empty: Condvar::new(),
        not_full: Condvar::new(),
        cancel,
    });
    (
        PipeTx {
            shared: Arc::clone(&shared),
        },
        PipeRx {
            shared,
            cur: None,
            cur_pos: 0,
        },
    )
}

impl Clone for PipeTx {
    fn clone(&self) -> Self {
        let mut g = self.shared.mu.lock().unwrap_or_else(|e| e.into_inner());
        g.tx_count += 1;
        Self {
            shared: Arc::clone(&self.shared),
        }
    }
}

impl PipeTx {
    /// Send a `DataSlab` zero-copy; returns `BrokenPipe` immediately if receiver dropped.
    pub fn send_slab(&self, slab: DataSlab) -> io::Result<()> {
        if slab.is_empty() {
            return Ok(());
        }
        let mut g = self.shared.mu.lock().unwrap_or_else(|e| e.into_inner());
        while g.rx_alive && g.queue.len() >= g.cap && !self.shared.cancel.is_cancelled() {
            g = self
                .shared
                .not_full
                .wait(g)
                .unwrap_or_else(|e| e.into_inner());
        }
        if !g.rx_alive || self.shared.cancel.is_cancelled() {
            return Err(io::Error::new(io::ErrorKind::BrokenPipe, "broken pipe"));
        }
        g.queue.push_back(slab);
        self.shared.not_empty.notify_one();
        Ok(())
    }

    pub fn send_bytes(&self, bytes: &[u8]) -> io::Result<()> {
        if bytes.is_empty() {
            return Ok(());
        }
        // Chunk large writes into 256 KiB L2-hot slabs for smooth pipeline streaming
        const CHUNK: usize = 256 * 1024;
        for part in bytes.chunks(CHUNK) {
            self.send_slab(DataSlab::from_vec(part.to_vec()))?;
        }
        Ok(())
    }
}

impl Drop for PipeTx {
    fn drop(&mut self) {
        let mut g = self.shared.mu.lock().unwrap_or_else(|e| e.into_inner());
        g.tx_count = g.tx_count.saturating_sub(1);
        if g.tx_count == 0 {
            self.shared.not_empty.notify_all();
        }
    }
}

impl PipeRx {
    /// Receive the next `DataSlab` zero-copy, or `None` on EOF.
    pub fn recv_slab(&mut self) -> Option<DataSlab> {
        if let Some(slab) = self.cur.take() {
            if self.cur_pos < slab.len() {
                let rem = slab.subslice(self.cur_pos, slab.len());
                self.cur_pos = 0;
                return Some(rem);
            }
            self.cur_pos = 0;
        }
        let mut g = self.shared.mu.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if let Some(slab) = g.queue.pop_front() {
                self.shared.not_full.notify_one();
                return Some(slab);
            }
            if g.tx_count == 0 {
                return None;
            }
            g = self
                .shared
                .not_empty
                .wait(g)
                .unwrap_or_else(|e| e.into_inner());
        }
    }

    /// Push an unconsumed tail slab back to the front of this receiver so the next
    /// consumer (`read`, `cat`, `head`, `awk`) observes the exact unread byte stream.
    pub fn unread_slab(&mut self, slab: DataSlab) {
        if slab.is_empty() {
            return;
        }
        if let Some(prev) = self.cur.take() {
            if self.cur_pos < prev.len() {
                let mut g = self.shared.mu.lock().unwrap_or_else(|e| e.into_inner());
                g.queue.push_front(prev.subslice(self.cur_pos, prev.len()));
            }
        }
        self.cur = Some(slab);
        self.cur_pos = 0;
    }

    /// Wait up to `timeout` for at least one byte to become readable without consuming it.
    pub fn wait_readable(&mut self, timeout: Duration) -> WaitStatus {
        if self.cur.as_ref().is_some_and(|s| self.cur_pos < s.len()) {
            return WaitStatus::Ready;
        }
        let mut g = self.shared.mu.lock().unwrap_or_else(|e| e.into_inner());
        if !g.queue.is_empty() {
            return WaitStatus::Ready;
        }
        if g.tx_count == 0 {
            return WaitStatus::Eof;
        }
        if timeout.is_zero() {
            return WaitStatus::Timeout;
        }
        let deadline = Instant::now() + timeout;
        loop {
            if !g.queue.is_empty() {
                return WaitStatus::Ready;
            }
            if g.tx_count == 0 {
                return WaitStatus::Eof;
            }
            let now = Instant::now();
            if now >= deadline {
                return WaitStatus::Timeout;
            }
            let rem = deadline.saturating_duration_since(now);
            let (ng, res) = self
                .shared
                .not_empty
                .wait_timeout(g, rem)
                .unwrap_or_else(|e| e.into_inner());
            g = ng;
            if res.timed_out() && g.queue.is_empty() && g.tx_count > 0 {
                return WaitStatus::Timeout;
            }
        }
    }

    /// Close receiver early (e.g., `head -n 10` satisfied) so upstream producers get `BrokenPipe`.
    pub fn close_early(&mut self) {
        let mut g = self.shared.mu.lock().unwrap_or_else(|e| e.into_inner());
        g.rx_alive = false;
        g.queue.clear();
        self.shared.not_full.notify_all();
    }

    /// Read bytes into `out` until `delim` (consumed, NOT appended) or `max_bytes` reached or EOF.
    /// Returns `(saw_delim, hit_eof)`.
    pub fn read_until_delim(
        &mut self,
        delim: u8,
        max_bytes: Option<usize>,
        out: &mut Vec<u8>,
    ) -> (bool, bool) {
        let mut read_count = 0usize;
        loop {
            if let Some(lim) = max_bytes {
                if read_count >= lim {
                    return (false, false);
                }
            }
            if let Some(ref slab) = self.cur {
                let slice = slab.as_slice();
                if self.cur_pos < slice.len() {
                    let avail = &slice[self.cur_pos..];
                    let cap = match max_bytes {
                        Some(lim) => avail.len().min(lim - read_count),
                        None => avail.len(),
                    };
                    let search = &avail[..cap];
                    if let Some(rel) = memchr::memchr(delim, search) {
                        out.extend_from_slice(&search[..rel]);
                        self.cur_pos += rel + 1;
                        if self.cur_pos >= slice.len() {
                            self.cur = None;
                            self.cur_pos = 0;
                        }
                        return (true, false);
                    }
                    out.extend_from_slice(search);
                    read_count += cap;
                    self.cur_pos += cap;
                    if self.cur_pos >= slice.len() {
                        self.cur = None;
                        self.cur_pos = 0;
                    }
                    continue;
                }
                self.cur = None;
                self.cur_pos = 0;
            }
            match self.recv_slab() {
                Some(slab) => {
                    self.cur = Some(slab);
                    self.cur_pos = 0;
                }
                None => return (false, true),
            }
        }
    }
}

impl io::Read for PipeRx {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if buf.is_empty() {
            return Ok(0);
        }
        loop {
            if let Some(ref slab) = self.cur {
                let slice = slab.as_slice();
                let avail = slice.len() - self.cur_pos;
                if avail > 0 {
                    let take = avail.min(buf.len());
                    buf[..take].copy_from_slice(&slice[self.cur_pos..self.cur_pos + take]);
                    self.cur_pos += take;
                    if self.cur_pos >= slice.len() {
                        self.cur = None;
                        self.cur_pos = 0;
                    }
                    return Ok(take);
                }
                self.cur = None;
                self.cur_pos = 0;
            }
            match self.recv_slab() {
                Some(slab) => {
                    self.cur = Some(slab);
                    self.cur_pos = 0;
                }
                None => return Ok(0),
            }
        }
    }
}

impl Drop for PipeRx {
    fn drop(&mut self) {
        let mut g = self.shared.mu.lock().unwrap_or_else(|e| e.into_inner());
        g.rx_alive = false;
        g.queue.clear();
        self.shared.not_full.notify_all();
    }
}
