//! End-to-end integration tests for `maxsh`:
//! - POSIX.1-2024 + Bash syntax, expansions, CoW subshells, arithmetic, functions, traps
//! - Zero-copy pipelines, early-cancel `yes | head`, whole-pipeline fusion
//! - Full physical-limit coreutils (maxgrep, AVX2 wc, SHA-NI sha256sum, sort, sed, awk, diff, find, tar, xargs)
//! - Agent-friendly `--agent-rpc` NDJSON persistent session, smart truncation, hard timeout
//! - Resident daemon IPC round-trip & persistent `--session`

use std::io::Write;
use std::process::{Command, Stdio};

fn maxsh_bin() -> &'static str {
    env!("CARGO_BIN_EXE_maxsh")
}

fn run_sh(script: &str) -> (i32, String, String) {
    let out = Command::new(maxsh_bin())
        .args(["--standalone", "-c", script])
        .output()
        .expect("failed to execute maxsh");
    (
        out.status.code().unwrap_or(-1),
        String::from_utf8_lossy(&out.stdout).into_owned(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

#[test]
fn posix_shell_language_and_expansions() {
    let (code, out, err) = run_sh(
        r#"
set -e
x=hello
echo "${x}_world" "${#x}" "${x^^}" "${x/l/L}" "${x//l/L}"
echo "${unset_var:-fallback}"
path="/usr/local/bin/maxsh.exe"
echo "${path##*/}" "${path%/*}"
echo $((1 + 2 * 3 ** 2))
sum=0
for ((i = 1; i <= 10; i++)); do
    ((sum += i))
done
echo "sum=$sum"
echo {a,b}{1..3}
"#,
    );
    assert_eq!(code, 0, "stderr: {err}");
    let lines: Vec<&str> = out.lines().collect();
    assert_eq!(lines[0], "hello_world 5 HELLO heLlo heLLo");
    assert_eq!(lines[1], "fallback");
    assert_eq!(lines[2], "maxsh.exe /usr/local/bin");
    assert_eq!(lines[3], "19");
    assert_eq!(lines[4], "sum=55");
    assert_eq!(lines[5], "a1 a2 a3 b1 b2 b3");
}

#[test]
fn forkless_cow_subshell_and_functions_and_bash_regex() {
    let (code, out, err) = run_sh(
        r#"
v=outer
(v=inner; echo "sub:$v")
echo "main:$v"

greet() {
    local who="$1"
    echo "hi $who ($#)"
    return 7
}
greet agent || echo "rc=$?"

if [[ "error-42-fatal" =~ error-([0-9]+)-([a-z]+) ]]; then
    echo "match:${BASH_REMATCH[1]}:${BASH_REMATCH[2]}"
fi

case "hello.rs" in
    *.py) echo "py" ;;
    *.rs) echo "rust" ;;
esac
"#,
    );
    assert_eq!(code, 0, "stderr: {err}");
    assert_eq!(
        out,
        "sub:inner\nmain:outer\nhi agent (1)\nrc=7\nmatch:42:fatal\nrust\n"
    );
}

#[test]
fn heredoc_herestring_and_zero_copy_pipelines_and_early_cancel() {
    let t0 = std::time::Instant::now();
    let (code, out, err) = run_sh(
        r#"
yes "fast" | head -n 5 | wc -l
cat <<'EOF' | grep -c 'alpha'
alpha one
beta two
alpha three
EOF
grep -Eo '[0-9]+' <<< "port=8080 host=127" | tr '\n' ','
echo ""
seq 1 100 | grep 5 | wc -l
printf '+added\nplain\n+second\n' | grep -c '^+'
printf 'foo\nbar\nbaz\n' | grep -c 'foo\|bar'
"#,
    );
    let elapsed = t0.elapsed();
    assert_eq!(code, 0, "stderr: {err}");
    assert!(
        elapsed.as_secs() < 5,
        "yes | head must cancel immediately, took {elapsed:?}"
    );
    let lines: Vec<&str> = out.lines().map(|l| l.trim()).collect();
    assert_eq!(lines[0], "5");
    assert_eq!(lines[1], "2");
    assert_eq!(lines[2], "8080,127,");
    assert_eq!(lines[3], "19");
    assert_eq!(lines[4], "2");
    assert_eq!(lines[5], "2");
}

#[test]
fn coreutils_sort_sed_awk_diff_cut_uniq_base64_sha256() {
    let tmp = std::env::temp_dir().join(format!("maxsh_e2e_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();
    let tmp_s = tmp.to_string_lossy().replace('\\', "/");

    let script = format!(
        r#"
cd "{tmp_s}"
printf "3,banana\n1,apple\n2,cherry\n1,apple\n" > data.csv
sort -t, -k1,1n -u data.csv | cut -d, -f2 | tr '\n' ' '; echo ""
sed -n '2,3p' data.csv | sed 's/apple/APPLE/g'
awk -F, 'BEGIN {{ s=0 }} {{ s += $1 }} END {{ print s }}' data.csv
printf "abc" | sha256sum | awk '{{ print $1 }}'
printf "hello maxsh" | base64 | base64 -d; echo ""
printf "a\nb\nc\n" > f1.txt
printf "a\nB\nc\nd\n" > f2.txt
diff -u f1.txt f2.txt || true
"#
    );
    let (code, out, err) = run_sh(&script);
    let _ = std::fs::remove_dir_all(&tmp);

    assert_eq!(code, 0, "stderr: {err}");
    assert!(out.contains("apple cherry banana"), "out: {out}");
    assert!(out.contains("1,APPLE\n2,cherry\n"), "out: {out}");
    assert!(out.contains("\n7\n"), "out: {out}");
    // NIST SHA-256("abc") = ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad
    assert!(
        out.contains("ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"),
        "SHA-256 mismatch! out: {out}"
    );
    assert!(out.contains("hello maxsh\n"), "out: {out}");
    assert!(out.contains("-b\n+B\n c\n+d\n"), "diff mismatch! out: {out}");
}

#[test]
fn fs_tools_find_xargs_ls_tar_gzip_cp_mv_rm() {
    let tmp = std::env::temp_dir().join(format!("maxsh_fs_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();
    let tmp_s = tmp.to_string_lossy().replace('\\', "/");

    let script = format!(
        r#"
set -e
cd "{tmp_s}"
mkdir -p src/sub
echo "fn main() {{}}" > src/main.rs
echo "pub fn helper() {{}}" > src/sub/helper.rs
echo "ignored" > src/readme.txt
find src -name '*.rs' | wc -l
find src -name '*.rs' | xargs grep -h 'fn ' | sort
tar -czf pack.tar.gz src
mkdir extracted
tar -xzf pack.tar.gz -C extracted
cmp -s src/main.rs extracted/src/main.rs && echo "TAR_OK"
cp -r src src_copy
mv src_copy src_moved
rm -rf src_moved
test ! -d src_moved && echo "RM_OK"
"#
    );
    let (code, out, err) = run_sh(&script);
    let _ = std::fs::remove_dir_all(&tmp);

    assert_eq!(code, 0, "stderr: {err}");
    assert!(out.contains("2\n"), "out: {out}");
    assert!(out.contains("fn main() {}\npub fn helper() {}\n"), "out: {out}");
    assert!(out.contains("TAR_OK\n"), "out: {out}");
    assert!(out.contains("RM_OK\n"), "out: {out}");
}

#[test]
fn agent_rpc_persistent_state_truncation_and_timeout() {
    let mut child = Command::new(maxsh_bin())
        .arg("--agent-rpc")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn --agent-rpc");

    {
        let mut stdin = child.stdin.take().unwrap();
        // 1. Export stateful var in session "s1"
        writeln!(
            stdin,
            r#"{{"id":1,"session":"s1","cmd":"export AGENT_TOKEN=xyz123; echo ready"}}"#
        )
        .unwrap();
        // 2. Read stateful var in same session "s1"
        writeln!(
            stdin,
            r#"{{"id":2,"session":"s1","cmd":"echo $AGENT_TOKEN"}}"#
        )
        .unwrap();
        // 3. Test smart bounded truncation (max_output_bytes = 200)
        writeln!(
            stdin,
            r#"{{"id":3,"session":"s1","cmd":"seq 1 500","max_output_bytes":200}}"#
        )
        .unwrap();
        // 4. Test hard timeout (100 ms kills sleep 5 -> exit_code 124, timed_out:true)
        writeln!(
            stdin,
            r#"{{"id":4,"session":"s1","cmd":"sleep 5","timeout_ms":100}}"#
        )
        .unwrap();
        writeln!(stdin, r#"{{"close":true}}"#).unwrap();
    }

    let out = child.wait_with_output().unwrap();
    assert!(out.status.success());
    let text = String::from_utf8_lossy(&out.stdout);
    let lines: Vec<&str> = text.lines().collect();
    assert_eq!(lines.len(), 4, "got: {text}");
    assert!(lines[0].contains(r#""id":1"#) && lines[0].contains(r#""stdout":"ready\n""#));
    assert!(lines[1].contains(r#""id":2"#) && lines[1].contains(r#""stdout":"xyz123\n""#));
    assert!(
        lines[2].contains(r#""truncated":true"#) && lines[2].contains("maxsh truncated"),
        "expected truncation: {}",
        lines[2]
    );
    assert!(
        lines[3].contains(r#""exit_code":124"#) && lines[3].contains(r#""timed_out":true"#),
        "expected timeout: {}",
        lines[3]
    );
}

#[test]
fn resident_daemon_ipc_and_env_cache_roundtrip() {
    // Ensure a clean daemon start even if an older daemon instance is running
    let _ = Command::new(maxsh_bin()).arg("--daemon-stop").status();
    std::thread::sleep(std::time::Duration::from_millis(50));
    let st = Command::new(maxsh_bin())
        .arg("--daemon-start")
        .status()
        .unwrap();
    assert!(st.success());

    let out1 = Command::new(maxsh_bin())
        .args(["--session", "test_sess", "-c", "MYV=42; echo $((MYV + 8))"])
        .output()
        .unwrap();
    assert!(out1.status.success());
    assert_eq!(String::from_utf8_lossy(&out1.stdout), "50\n");

    let out2 = Command::new(maxsh_bin())
        .args(["--session", "test_sess", "-c", "echo $MYV"])
        .output()
        .unwrap();
    assert!(out2.status.success());
    assert_eq!(String::from_utf8_lossy(&out2.stdout), "42\n");

    let status_out = Command::new(maxsh_bin())
        .arg("--daemon-status")
        .output()
        .unwrap();
    assert!(status_out.status.success());
    let st_text = String::from_utf8_lossy(&status_out.stdout);
    assert!(st_text.contains("maxsh daemon online"), "status: {st_text}");
    assert!(st_text.contains("env_cache_hits: 1"), "status: {st_text}");

    let _ = Command::new(maxsh_bin()).arg("--daemon-stop").status();
}

#[test]
fn jq_sort_sed_awk_and_fast_loops() {
    // 1. Built-in jq
    let out = Command::new(maxsh_bin())
        .args([
            "--standalone",
            "-c",
            r#"echo '{"items":[{"k":"b","v":2},{"k":"a","v":10},{"k":"c","v":5}]}' | jq -r '.items | map(select(.v >= 5)) | sort_by(.k) | .[] | "\(.k)=\(.v)"'"#,
        ])
        .output()
        .unwrap();
    assert!(out.status.success(), "stderr={}", String::from_utf8_lossy(&out.stderr));
    assert_eq!(String::from_utf8_lossy(&out.stdout), "a=10\nc=5\n");

    // 2. Schwartzian sort -n (including negatives & floats)
    let out = Command::new(maxsh_bin())
        .args([
            "--standalone",
            "-c",
            r#"printf "10\n-3\n2.5\n0\n-100\n2\n" | sort -n | paste -s -d,"#,
        ])
        .output()
        .unwrap();
    assert!(out.status.success());
    assert_eq!(String::from_utf8_lossy(&out.stdout), "-100,-3,0,2,2.5,10\n");

    // 3. Whole-buffer memmem sed + compiled AWK
    let out = Command::new(maxsh_bin())
        .args([
            "--standalone",
            "-c",
            r#"printf "a,10\nb,20\na,30\n" | sed 's/a/x/g' | awk -F, '$2 >= 20 {s += $2; c[$1]++} END{print s, c["x"], c["b"]}'"#,
        ])
        .output()
        .unwrap();
    assert!(out.status.success());
    assert_eq!(String::from_utf8_lossy(&out.stdout), "50 1 1\n");

    // 4. Fast `while [ ]`, `s="${s}a"`, `${s:0:3}`, `cat /dev/null`
    let out = Command::new(maxsh_bin())
        .args([
            "--standalone",
            "-c",
            r#"i=0; while [ $i -lt 500 ]; do i=$((i+1)); done; s=; for j in 1 2 3 4 5; do s="${s}a"; done; cat /dev/null; echo $i ${#s} ${s:0:3}"#,
        ])
        .output()
        .unwrap();
    assert!(out.status.success());
    assert_eq!(String::from_utf8_lossy(&out.stdout), "500 5 aaa\n");
}

#[test]
fn regression_nounset_streaming_flush_and_poll_capture() {
    use std::io::BufRead;
    use std::time::Instant;

    // 1. `set -u` must still fail on unset `s="${s}a"` self-append fast path
    let out = Command::new(maxsh_bin())
        .args(["--standalone", "-c", r#"set -u; s="${s}a"; echo "$s""#])
        .output()
        .unwrap();
    assert!(!out.status.success());
    assert!(
        String::from_utf8_lossy(&out.stderr).contains("unbound variable"),
        "stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );

    // 2. Streaming flush before `sleep`: first line must arrive BEFORE sleep completes!
    let t0 = Instant::now();
    let mut child = Command::new(maxsh_bin())
        .args([
            "--standalone",
            "-c",
            "echo first; sleep 0.35; echo second",
        ])
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let mut reader = std::io::BufReader::new(child.stdout.take().unwrap());
    let mut first_line = String::new();
    reader.read_line(&mut first_line).unwrap();
    let first_ms = t0.elapsed().as_millis();
    assert_eq!(first_line, "first\n");
    assert!(
        first_ms < 250,
        "expected first line to flush before 350ms sleep, got {first_ms}ms"
    );
    let mut second_line = String::new();
    reader.read_line(&mut second_line).unwrap();
    assert_eq!(second_line, "second\n");
    assert!(child.wait().unwrap().success());

    // 3. Zero-thread Unix poll() external capture in `--agent-rpc` (stdout + stderr concurrently)
    let mut rpc = Command::new(maxsh_bin())
        .arg("--agent-rpc")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    {
        let mut stdin = rpc.stdin.take().unwrap();
        writeln!(
            stdin,
            r#"{{"id":1,"cmd":"/bin/sh -c 'echo out_ok; echo err_ok >&2'"}}"#
        )
        .unwrap();
        writeln!(stdin, r#"{{"close":true}}"#).unwrap();
    }
    let out = rpc.wait_with_output().unwrap();
    assert!(out.status.success());
    let s = String::from_utf8_lossy(&out.stdout);
    assert!(s.contains(r#""stdout":"out_ok\n""#), "got: {s}");
    assert!(s.contains(r#""stderr":"err_ok\n""#), "got: {s}");
}

#[test]
fn extern_fast_spawn_redirs_env_cwd_and_timeout() {
    let dir = std::env::temp_dir().join(format!("maxsh_ext_test_{}", std::process::id()));
    let _ = std::fs::create_dir_all(&dir);
    let f_out = dir.join("out.txt");
    let f_out_s = f_out.to_string_lossy().to_string();

    // 1. Direct file redirection (`> file`), prefilled stdin (`echo | /usr/bin/tr`),
    //    `2>&1` same-sink single-pipe merge, temp prefix env override (`env_gen`), and `cd` (`addchdir_np`).
    let mut rpc = Command::new(maxsh_bin())
        .arg("--agent-rpc")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    {
        let mut stdin = rpc.stdin.take().unwrap();
        writeln!(
            stdin,
            r#"{{"id":1,"cmd":"/bin/sh -c 'echo direct_file_ok' > {}"}}"#,
            f_out_s
        )
        .unwrap();
        writeln!(
            stdin,
            r#"{{"id":2,"cmd":"/bin/sh -c 'echo e1; echo e2 >&2' 2>&1"}}"#
        )
        .unwrap();
        writeln!(
            stdin,
            r#"{{"id":3,"cmd":"TMP_K=hello123 /bin/sh -c 'printf %s $TMP_K'; printf :; /bin/sh -c 'printf %s $TMP_K'"}}"#
        )
        .unwrap();
        writeln!(
            stdin,
            r#"{{"id":4,"cmd":"cd /tmp && /bin/pwd"}}"#
        )
        .unwrap();
        writeln!(
            stdin,
            r#"{{"id":5,"cmd":"/bin/sleep 5","timeout_ms":120}}"#
        )
        .unwrap();
        writeln!(
            stdin,
            r#"{{"id":6,"cmd":"printf 'hello_stdin' | /bin/cat"}}"#
        )
        .unwrap();
        writeln!(stdin, r#"{{"close":true}}"#).unwrap();
    }
    let out = rpc.wait_with_output().unwrap();
    assert!(out.status.success());
    let lines: Vec<&str> = std::str::from_utf8(&out.stdout).unwrap().lines().collect();
    assert_eq!(lines.len(), 6, "out={}", String::from_utf8_lossy(&out.stdout));
    assert_eq!(std::fs::read_to_string(&f_out).unwrap(), "direct_file_ok\n");
    assert!(lines[1].contains(r#""stdout":"e1\ne2\n""#) && lines[1].contains(r#""stderr":"""#), "l1={}", lines[1]);
    assert!(lines[2].contains(r#""stdout":"hello123:""#), "l2={}", lines[2]);
    assert!(lines[3].contains(r#""stdout":"/tmp\n""#), "l3={}", lines[3]);
    assert!(lines[4].contains(r#""exit_code":124"#) && lines[4].contains(r#""timed_out":true"#), "l4={}", lines[4]);
    assert!(lines[5].contains(r#""stdout":"hello_stdin""#), "l5={}", lines[5]);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn grep_kernel_regressions_rpc_threads_fused_pipe_and_invert() {
    let dir = std::env::temp_dir().join(format!("maxsh_grep_reg_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let f_in = dir.join("sample.txt");
    let f_out = dir.join("fused_out.txt");
    std::fs::write(&f_in, "alpha\nbeta\ngamma\ndelta").unwrap();
    let f_in_s = f_in.to_string_lossy().replace('\\', "/");
    let f_out_s = f_out.to_string_lossy().replace('\\', "/");

    let mut rpc = Command::new(maxsh_bin())
        .arg("--agent-rpc")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn --agent-rpc");

    {
        let mut stdin = rpc.stdin.take().unwrap();
        // 1. Run `-j 1` first, then default multi-threaded grep in the SAME resident session.
        writeln!(stdin, r#"{{"id":1,"cmd":"grep -j 1 -c beta '{}'"}}"#, f_in_s).unwrap();
        writeln!(stdin, r#"{{"id":2,"cmd":"grep -vn beta '{}'"}}"#, f_in_s).unwrap();
        // 2. Fused producer|filter pipeline with output redirection + pipefail semantics.
        writeln!(
            stdin,
            r#"{{"id":3,"cmd":"printf 'one\\ntwo\\nthree\\n' | grep two > '{}'; echo $?"}}"#,
            f_out_s
        )
        .unwrap();
        writeln!(
            stdin,
            r#"{{"id":4,"cmd":"set -o pipefail; false | grep -q anything; echo $?"}}"#
        )
        .unwrap();
        // 3. Shell function shadowing `grep` MUST bypass pipeline fusion!
        writeln!(
            stdin,
            r#"{{"id":5,"cmd":"grep() {{ echo FUNC_OVERRIDE; }}; printf 'hi\\n' | grep hi"}}"#
        )
        .unwrap();
        writeln!(stdin, r#"{{"close":true}}"#).unwrap();
    }
    let out = rpc.wait_with_output().unwrap();
    assert!(out.status.success());
    let text = String::from_utf8_lossy(&out.stdout);
    let lines: Vec<&str> = text.lines().collect();
    assert_eq!(lines.len(), 5, "got: {text}");
    assert!(lines[0].contains(r#""stdout":"1\n""#), "l0={}", lines[0]);
    assert!(
        lines[1].contains(r#""stdout":"1:alpha\n3:gamma\n4:delta\n""#),
        "l1={}",
        lines[1]
    );
    assert!(lines[2].contains(r#""stdout":"0\n""#), "l2={}", lines[2]);
    assert_eq!(std::fs::read_to_string(&f_out).unwrap(), "two\n");
    assert!(lines[3].contains(r#""stdout":"1\n""#), "l3={}", lines[3]);
    assert!(lines[4].contains(r#""stdout":"FUNC_OVERRIDE\n""#), "l4={}", lines[4]);

    let _ = std::fs::remove_dir_all(&dir);
}
