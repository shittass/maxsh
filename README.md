# `maxsh` — Agent-Friendly, Physical-Limit POSIX/Bash Shell for Windows

Built upon `maxgrep`'s zero-bloat SIMD/DFA/work-stealing engine, `maxsh` compiles into a **single small Windows executable (`dist/maxsh.exe`)** combining:

1. **Zero-Startup-Latency Resident Daemon** (`\\.\pipe\maxsh-<USER>-<ELEV>-<VER>`):
   - Auto-starts once in detached windowless mode (`DETACHED_PROCESS | CREATE_NO_WINDOW`).
   - Caches parsed ASTs (`AstCache`), `PATH` executable lookups (`PathCache`), client environment blocks (8-byte `wyhash` delta), and persistent multi-session states (`--session <id>`).
   - Auto-trims working set after 30 s idle (`SetProcessWorkingSetSizeEx`).
2. **First-Class Agent-Friendly Execution**:
   - `--agent-rpc`: Persistent NDJSON stdio server (**< 50 μs/cmd**, zero `CreateProcess`, stateful sessions, hard `timeout_ms` killing Win32 Job Object process trees, smart head-60% + tail-40% `max_output_bytes` truncation).
   - `--json -c "..."`: One-shot structured JSON output (`{exit_code, stdout, stderr, truncated, stdout_bytes, stderr_bytes, timed_out, duration_us, cwd}`).
   - Transparent POSIX & Windows paths (`C:/...`, `C:\...`, `/c/...`, `/mnt/c/...`, `/dev/null`, `/dev/zero`) without MSYS path-mangling bugs.
3. **POSIX.1-2024 + Bash Engine (Forkless CoW `ShellState`)**:
   - SIMD `NibbleLut` (`vpshufb`) lexer, complete 7-step word expansion, `$((...))` / `((...))` 64-bit arithmetic, `[[ ... =~ ... ]]` regex (`BASH_REMATCH`), arrays, functions + `local`, heredocs, redirections, traps, subshells `< 1 μs` without `fork()`.
   - **Zero-Copy In-Process Pipelines & Whole-Pipeline Fusion** (`cat file | grep`, `cat file | wc`, `yes | head` instant `CancelToken` abort).
4. **75+ Physical-Limit Builtins & Coreutils** (Single EXE + zero-byte NTFS hardlinks via `--install-links`):
   - **Search**: full `maxgrep` (`grep`, `egrep`, `fgrep`, `rg`, `maxgrep`) upgraded with Windows `CreateFileMappingW` + `MapViewOfFile` + `PrefetchVirtualMemory`.
   - **Streams**: zero-copy `cat`, AVX2 `wc` (`-c` O(1) stat, `-l` `count_byte`, `-w` AVX2 whitespace edge scan, `-m` AVX2 UTF-8), early-cancel `head`, backward-seek `tail`, LUT `tr`, `cut`, `uniq`, zero-copy `tee`, `paste`, `nl`, `rev`, `fold`, `expand`/`unexpand`, `base64`, `hexdump`/`xxd`/`od`, `yes`, `seq`.
   - **Structured**: parallel inline-prefix `sort`, `sed` (`-n`, `-e`, `-i`, `s///`), lazy-field `awk`, `cmp`, `wyhash`-Myers unified `diff -u`, `comm`, `join`, `shuf`, `split`.
   - **Filesystem (WinNT Bypass)**: `NtQueryDirectoryFileEx` zero-extra-stat `ls`, parallel work-stealing `find` (with in-process `-exec`), `tree`, `du`, parallel POSIX-delete `rm`, ReFS-reflink `cp`, atomic `mv`, `mkdir`, `rmdir`, `touch`, `ln`, `stat`, `chmod`, `readlink`, `realpath`, `basename`, `dirname`, `mktemp`, `df`.
   - **Crypto / Archive / System**: hardware **SHA-NI** `sha256sum`, `sha1sum`, `md5sum`, `cksum`, `gzip`/`gunzip`/`zcat`, `tar`, zero-spawn `xargs`, `env`, `printenv`, `uname`, `whoami`, `id`, `nproc`, `date`, cancelable `sleep`, Job-Object `timeout`, `ps`, `kill`, `expr`.

## Quick Start (Windows)

```powershell
# Start resident daemon (or let the first command auto-start it)
.\dist\maxsh.exe --daemon-start
.\dist\maxsh.exe --daemon-status

# Run POSIX/Bash pipelines at physical limits
.\dist\maxsh.exe -c "find crates -name '*.rs' | xargs wc -l | sort -n | tail -n 10"

# One-shot agent-friendly structured JSON with timeout and output budget
.\dist\maxsh.exe --json --timeout 5000 --max-output 65536 -c "rg -n 'fn main' crates"

# Persistent zero-latency Agent NDJSON RPC
echo '{"id":1,"session":"agent1","cmd":"cd crates && ls"}' | .\dist\maxsh.exe --agent-rpc

# Install zero-byte NTFS hardlinks (sh.exe, bash.exe, grep.exe, rg.exe, find.exe, ...)
.\dist\maxsh.exe --install-links .\bin
```

## Build

```bash
# Windows x64 single release EXE (from WSL2)
CARGO_TARGET_DIR=/root/.cache/maxsh-target cargo build --release --target x86_64-pc-windows-gnu --bin maxsh

# Run full workspace unit + E2E test suite
CARGO_TARGET_DIR=/root/.cache/maxsh-target cargo test --workspace
```

## License

maxsh is licensed under the **GNU General Public License v3.0** (GPL-3.0-only).
See [LICENSE](LICENSE) for the full text. License texts for the statically linked
third-party crates are collected in `THIRD_PARTY_LICENSES.md` and
`THIRD_PARTY_LICENSE_TEXTS.txt`.
