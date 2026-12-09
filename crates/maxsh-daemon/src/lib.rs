//! `maxsh-daemon`: Zero-startup-latency resident daemon, Named Pipe / Unix socket
//! binary IPC transport, environment-hash delta caching, persistent multi-session
//! state, and first-class AI agent NDJSON RPC server.

pub mod agent_rpc;
pub mod client;
pub mod proto;
pub mod server;
pub mod transport;

pub use agent_rpc::{exec_one_json, run_agent_rpc_stdio, AgentExecResult};
pub use client::{
    daemon_status, daemon_stop, ensure_daemon_running, try_exec_via_daemon, DaemonExecOutcome,
};
pub use server::run_daemon_forever;
pub use transport::daemon_endpoint_name;
