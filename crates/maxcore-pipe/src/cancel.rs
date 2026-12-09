//! Sub-microsecond cooperative cancellation across pipeline stages, subshells,
//! timeouts, and `Ctrl+C` (`SIGINT`).

use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CancelReason {
    Running = 0,
    BrokenPipe = 1,
    SigInt = 2,
    Timeout = 3,
    Killed = 4,
}

impl CancelReason {
    #[inline]
    pub fn from_u8(v: u8) -> Self {
        match v {
            0 => Self::Running,
            1 => Self::BrokenPipe,
            2 => Self::SigInt,
            3 => Self::Timeout,
            _ => Self::Killed,
        }
    }

    #[inline]
    pub fn exit_code(self) -> i32 {
        match self {
            Self::Running => 0,
            Self::BrokenPipe => 141, // 128 + SIGPIPE
            Self::SigInt => 130,     // 128 + SIGINT
            Self::Timeout => 124,    // GNU timeout convention
            Self::Killed => 137,     // 128 + SIGKILL
        }
    }
}

/// Wait-free cancellation token checked in hot loops via a single relaxed load.
#[derive(Default)]
pub struct CancelToken {
    state: AtomicU8,
    armed: AtomicBool,
}

impl CancelToken {
    #[inline]
    pub fn new() -> Self {
        Self {
            state: AtomicU8::new(0),
            armed: AtomicBool::new(false),
        }
    }

    /// Mark that a watchdog / async canceller is attached to this token.
    /// When unarmed, external process waits can block directly in the OS kernel with zero polling!
    #[inline]
    pub fn mark_armed(&self) {
        self.armed.store(true, Ordering::Release);
    }

    #[inline(always)]
    pub fn is_armed(&self) -> bool {
        self.armed.load(Ordering::Relaxed)
    }

    #[inline(always)]
    pub fn is_cancelled(&self) -> bool {
        self.state.load(Ordering::Relaxed) != 0
    }

    #[inline]
    pub fn reason(&self) -> CancelReason {
        CancelReason::from_u8(self.state.load(Ordering::Acquire))
    }

    /// Record the first cancellation reason (does not overwrite an earlier reason).
    #[inline]
    pub fn cancel(&self, reason: CancelReason) {
        let code = reason as u8;
        if code != 0 {
            let _ = self.state.compare_exchange(
                0,
                code,
                Ordering::AcqRel,
                Ordering::Relaxed,
            );
        }
    }

    #[inline]
    pub fn reset(&self) {
        self.state.store(0, Ordering::Release);
    }
}
