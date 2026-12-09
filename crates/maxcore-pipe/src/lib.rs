//! `maxcore-pipe`: Zero-copy in-process pipeline fabric, slab buffers, atomic
//! cancellation tokens, virtual FD table, and agent-friendly smart bounded capture.

pub mod cancel;
pub mod capture;
pub mod channel;
pub mod io_table;
pub mod slab;

pub use cancel::{CancelReason, CancelToken};
pub use capture::BoundedCapture;
pub use channel::{pipe_channel, PipeRx, PipeTx, WaitStatus};
pub use io_table::{flush_global_stdout, set_stdout_line_buffered, IoReader, IoTable, IoWriter};
pub use slab::DataSlab;
