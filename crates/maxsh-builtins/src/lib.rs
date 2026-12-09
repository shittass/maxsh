//! `maxsh-builtins`: Complete physical-limit POSIX + Bash + Agent-Friendly coreutils
//! and shell builtins registry, sharing `maxgrep-core`, `maxcore-os`, and `maxcore-pipe`.

pub mod awk_engine;
pub mod fs_cmds;
pub mod grep_cmd;
pub mod jq_cmd;
pub mod shell_builtins;
pub mod stream;
pub mod structured;
pub mod sys_crypto;

use std::sync::Arc;

use maxcore_pipe::{CancelToken, IoTable};
use maxsh_lang::{AstCache, CommandDispatcher, FlowControl, ShellState};

/// Canonical list of all applet names supported by single-EXE multi-call dispatch
/// and `maxsh --install-links`.
pub const APPLET_NAMES: &[&str] = &[
    "sh", "bash", "maxsh", "grep", "egrep", "fgrep", "rg", "maxgrep",
    "cat", "wc", "head", "tail", "tr", "cut", "uniq", "paste", "tee", "nl", "rev",
    "fold", "expand", "unexpand", "base64", "hexdump", "xxd", "od", "yes", "seq",
    "sort", "sed", "awk", "gawk", "jq", "cmp", "diff", "comm", "join", "shuf", "split",
    "ls", "find", "tree", "du", "rm", "cp", "mv", "mkdir", "rmdir", "touch", "ln",
    "stat", "chmod", "readlink", "realpath", "basename", "dirname", "mktemp", "df",
    "sha256sum", "sha1sum", "md5sum", "cksum", "gzip", "gunzip", "zcat", "tar",
    "xargs", "env", "printenv", "uname", "whoami", "id", "nproc", "date", "sleep",
    "timeout", "ps", "kill", "expr", "which", "echo", "printf", "pwd", "test", "true", "false",
];

/// Zero-sized global builtin dispatcher implementing `maxsh_lang::CommandDispatcher`.
#[derive(Clone, Copy, Default)]
pub struct BuiltinRegistry;

impl BuiltinRegistry {
    pub fn list_names() -> &'static [&'static str] {
        APPLET_NAMES
    }
}

impl CommandDispatcher for BuiltinRegistry {
    fn is_builtin(&self, name: &str) -> bool {
        matches!(
            name,
            // Shell special & regular builtins
            ":" | "true" | "false" | "echo" | "printf" | "cd" | "pwd" | "export"
                | "unset" | "readonly" | "local" | "declare" | "typeset" | "set"
                | "shopt" | "shift" | "exit" | "return" | "break" | "continue"
                | "eval" | "exec" | "source" | "." | "test" | "[" | "read"
                | "mapfile" | "readarray" | "trap" | "type" | "command" | "builtin"
                | "which" | "alias" | "unalias" | "hash" | "umask" | "times" | "getopts"
                | "jobs" | "wait" | "time" | "sh" | "bash"
            // Search (maxgrep-core)
            | "grep" | "egrep" | "fgrep" | "rg" | "maxgrep"
            // Byte & line streams (SIMD / zero-copy)
            | "cat" | "wc" | "head" | "tail" | "tr" | "cut" | "uniq" | "paste"
                | "tee" | "nl" | "rev" | "fold" | "expand" | "unexpand" | "base64"
                | "hexdump" | "xxd" | "od" | "yes" | "seq"
            // Structured / algorithmic text
            | "sort" | "sed" | "awk" | "gawk" | "jq" | "cmp" | "diff" | "comm" | "join" | "shuf" | "split"
            // Filesystem & directory tree (WinNT bypass)
            | "ls" | "find" | "tree" | "du" | "rm" | "cp" | "mv" | "mkdir" | "rmdir"
                | "touch" | "ln" | "stat" | "chmod" | "readlink" | "realpath"
                | "basename" | "dirname" | "mktemp" | "df"
            // Crypto, compression, archive, process & system
            | "sha256sum" | "sha1sum" | "md5sum" | "cksum" | "gzip" | "gunzip" | "zcat"
                | "tar" | "xargs" | "env" | "printenv" | "uname" | "whoami" | "id"
                | "nproc" | "date" | "sleep" | "timeout" | "ps" | "kill" | "expr"
        )
    }

    fn run_builtin(
        &self,
        name: &str,
        args: &[String],
        state: &mut ShellState,
        io: &mut IoTable,
        cancel: &Arc<CancelToken>,
        ast_cache: &AstCache,
    ) -> FlowControl {
        match name {
            // Shell special & regular builtins
            ":" | "true" => FlowControl::Normal(0),
            "false" => FlowControl::Normal(1),
            "echo" => FlowControl::Normal(shell_builtins::cmd_echo(args, io)),
            "printf" => FlowControl::Normal(shell_builtins::cmd_printf(args, state, io)),
            "cd" => FlowControl::Normal(shell_builtins::cmd_cd(args, state, io)),
            "pwd" => FlowControl::Normal(shell_builtins::cmd_pwd(args, state, io)),
            "export" => FlowControl::Normal(shell_builtins::cmd_export(args, state, io)),
            "unset" => FlowControl::Normal(shell_builtins::cmd_unset(args, state, io)),
            "readonly" => FlowControl::Normal(shell_builtins::cmd_readonly(args, state, io)),
            "local" => FlowControl::Normal(shell_builtins::cmd_local(args, state, io)),
            "declare" | "typeset" => {
                FlowControl::Normal(shell_builtins::cmd_declare(args, state, io))
            }
            "set" => FlowControl::Normal(shell_builtins::cmd_set(args, state, io)),
            "shopt" => FlowControl::Normal(shell_builtins::cmd_shopt(args, state, io)),
            "shift" => FlowControl::Normal(shell_builtins::cmd_shift(args, state, io)),
            "exit" => shell_builtins::cmd_exit(args, state),
            "return" => shell_builtins::cmd_return(args, state),
            "break" => shell_builtins::cmd_break(args),
            "continue" => shell_builtins::cmd_continue(args),
            "eval" => shell_builtins::cmd_eval(args, state, io, cancel, self, ast_cache),
            "exec" => shell_builtins::cmd_exec(args, state, io, cancel, self, ast_cache),
            "source" | "." => shell_builtins::cmd_source(args, state, io, cancel, self, ast_cache),
            "test" | "[" => FlowControl::Normal(shell_builtins::cmd_test(name, args, state, io)),
            "read" => FlowControl::Normal(shell_builtins::cmd_read(args, state, io, cancel)),
            "mapfile" | "readarray" => {
                FlowControl::Normal(shell_builtins::cmd_mapfile(args, state, io))
            }
            "trap" => FlowControl::Normal(shell_builtins::cmd_trap(args, state, io)),
            "type" => FlowControl::Normal(shell_builtins::cmd_type(args, state, io, self)),
            "which" => FlowControl::Normal(shell_builtins::cmd_which(args, state, io, self)),
            "command" | "builtin" => {
                shell_builtins::cmd_command(name, args, state, io, cancel, self, ast_cache)
            }
            "alias" | "unalias" | "hash" | "umask" | "times" | "jobs" | "wait" => {
                FlowControl::Normal(shell_builtins::cmd_misc(name, args, state, io, cancel))
            }
            "getopts" => FlowControl::Normal(shell_builtins::cmd_getopts(args, state, io)),
            "time" => shell_builtins::cmd_time(args, state, io, cancel, self, ast_cache),
            "sh" | "bash" => {
                shell_builtins::cmd_subshell_interp(name, args, state, io, cancel, self, ast_cache)
            }

            // Search (full maxgrep SIMD/Teddy/DFA/parallel engine)
            "grep" | "egrep" | "fgrep" | "rg" | "maxgrep" => {
                FlowControl::Normal(grep_cmd::cmd_grep(name, args, state, io))
            }

            // Byte & line streams (SIMD / zero-copy)
            "cat" => FlowControl::Normal(stream::cmd_cat(args, state, io, cancel)),
            "wc" => FlowControl::Normal(stream::cmd_wc(args, state, io, cancel)),
            "head" => FlowControl::Normal(stream::cmd_head(args, state, io, cancel)),
            "tail" => FlowControl::Normal(stream::cmd_tail(args, state, io, cancel)),
            "tr" => FlowControl::Normal(stream::cmd_tr(args, io, cancel)),
            "cut" => FlowControl::Normal(stream::cmd_cut(args, state, io, cancel)),
            "uniq" => FlowControl::Normal(stream::cmd_uniq(args, state, io, cancel)),
            "paste" => FlowControl::Normal(stream::cmd_paste(args, state, io)),
            "tee" => FlowControl::Normal(stream::cmd_tee(args, state, io, cancel)),
            "nl" => FlowControl::Normal(stream::cmd_nl(args, state, io)),
            "rev" => FlowControl::Normal(stream::cmd_rev(args, state, io)),
            "fold" => FlowControl::Normal(stream::cmd_fold(args, state, io)),
            "expand" | "unexpand" => FlowControl::Normal(stream::cmd_expand(name == "unexpand", args, state, io)),
            "base64" => FlowControl::Normal(stream::cmd_base64(args, state, io)),
            "hexdump" | "xxd" | "od" => FlowControl::Normal(stream::cmd_hexdump(name, args, state, io)),
            "yes" => FlowControl::Normal(stream::cmd_yes(args, io, cancel)),
            "seq" => FlowControl::Normal(stream::cmd_seq(args, io, cancel)),

            // Structured / algorithmic text
            "sort" => FlowControl::Normal(structured::cmd_sort(args, state, io, cancel)),
            "sed" => FlowControl::Normal(structured::cmd_sed(args, state, io, cancel)),
            "awk" | "gawk" => FlowControl::Normal(structured::cmd_awk(args, state, io, cancel)),
            "jq" => FlowControl::Normal(jq_cmd::cmd_jq(args, state, io)),
            "cmp" => FlowControl::Normal(structured::cmd_cmp(args, state, io)),
            "diff" => FlowControl::Normal(structured::cmd_diff(args, state, io)),
            "comm" => FlowControl::Normal(structured::cmd_comm(args, state, io)),
            "join" => FlowControl::Normal(structured::cmd_join(args, state, io)),
            "shuf" => FlowControl::Normal(structured::cmd_shuf(args, state, io)),
            "split" => FlowControl::Normal(structured::cmd_split(args, state, io)),

            // Filesystem & directory tree
            "ls" => FlowControl::Normal(fs_cmds::cmd_ls(args, state, io)),
            "find" => FlowControl::Normal(fs_cmds::cmd_find(args, state, io, cancel, self, ast_cache)),
            "tree" => FlowControl::Normal(fs_cmds::cmd_tree(args, state, io)),
            "du" => FlowControl::Normal(fs_cmds::cmd_du(args, state, io)),
            "rm" => FlowControl::Normal(fs_cmds::cmd_rm(args, state, io)),
            "cp" => FlowControl::Normal(fs_cmds::cmd_cp(args, state, io)),
            "mv" => FlowControl::Normal(fs_cmds::cmd_mv(args, state, io)),
            "mkdir" => FlowControl::Normal(fs_cmds::cmd_mkdir(args, state, io)),
            "rmdir" => FlowControl::Normal(fs_cmds::cmd_rmdir(args, state, io)),
            "touch" => FlowControl::Normal(fs_cmds::cmd_touch(args, state, io)),
            "ln" => FlowControl::Normal(fs_cmds::cmd_ln(args, state, io)),
            "stat" => FlowControl::Normal(fs_cmds::cmd_stat(args, state, io)),
            "chmod" => FlowControl::Normal(fs_cmds::cmd_chmod(args, state, io)),
            "readlink" => FlowControl::Normal(fs_cmds::cmd_readlink(args, state, io)),
            "realpath" => FlowControl::Normal(fs_cmds::cmd_realpath(args, state, io)),
            "basename" => FlowControl::Normal(fs_cmds::cmd_basename(args, io)),
            "dirname" => FlowControl::Normal(fs_cmds::cmd_dirname(args, io)),
            "mktemp" => FlowControl::Normal(fs_cmds::cmd_mktemp(args, state, io)),
            "df" => FlowControl::Normal(fs_cmds::cmd_df(args, state, io)),

            // Crypto, compression, archive, process & system
            "sha256sum" | "sha1sum" | "md5sum" | "cksum" => {
                FlowControl::Normal(sys_crypto::cmd_hash(name, args, state, io))
            }
            "gzip" | "gunzip" | "zcat" => {
                FlowControl::Normal(sys_crypto::cmd_gzip(name, args, state, io))
            }
            "tar" => FlowControl::Normal(sys_crypto::cmd_tar(args, state, io)),
            "xargs" => {
                FlowControl::Normal(sys_crypto::cmd_xargs(args, state, io, cancel, self, ast_cache))
            }
            "env" | "printenv" => {
                FlowControl::Normal(sys_crypto::cmd_env(name, args, state, io, cancel, self, ast_cache))
            }
            "uname" => FlowControl::Normal(sys_crypto::cmd_uname(args, io)),
            "whoami" | "id" => FlowControl::Normal(sys_crypto::cmd_id(name, args, state, io)),
            "nproc" => FlowControl::Normal(sys_crypto::cmd_nproc(io)),
            "date" => FlowControl::Normal(sys_crypto::cmd_date(args, io)),
            "sleep" => FlowControl::Normal(sys_crypto::cmd_sleep(args, io, cancel)),
            "timeout" => {
                FlowControl::Normal(sys_crypto::cmd_timeout(args, state, io, cancel, self, ast_cache))
            }
            "ps" => FlowControl::Normal(sys_crypto::cmd_ps(io)),
            "kill" => FlowControl::Normal(sys_crypto::cmd_kill(args, io)),
            "expr" => FlowControl::Normal(sys_crypto::cmd_expr(args, io)),

            _ => FlowControl::Normal(127),
        }
    }
}
