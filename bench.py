#!/usr/bin/env python3
"""Physical-limit & agent-latency benchmark suite for maxsh."""
import json
import os
import subprocess
import sys
import tempfile
import time

BIN = sys.argv[1]


def bench_agent_rpc(n_cmds: int = 500):
    p = subprocess.Popen(
        [BIN, "--agent-rpc"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
    )
    # Warmup
    p.stdin.write('{"id":0,"session":"bench","cmd":"x=1; echo ok"}\n')
    p.stdin.flush()
    _ = p.stdout.readline()

    t0 = time.perf_counter()
    for i in range(1, n_cmds + 1):
        p.stdin.write(f'{{"id":{i},"session":"bench","cmd":"((x++)); echo $x"}}\n')
        p.stdin.flush()
        line = p.stdout.readline()
    elapsed = time.perf_counter() - t0
    p.stdin.write('{"close":true}\n')
    p.stdin.flush()
    p.wait()
    us_per_cmd = (elapsed * 1e6) / n_cmds
    print(f"[Agent RPC] {n_cmds} stateful commands: {elapsed*1000:.2f} ms total -> {us_per_cmd:.1f} us/cmd")


def bench_throughput():
    size_mb = 64
    block = (b"2026-12-09 INFO worker-042 processed request_id=abc12345 latency_ms=1.23 status=200\n" * 128)
    with tempfile.NamedTemporaryFile(delete=False) as tf:
        path = tf.name
        written = 0
        target = size_mb * 1024 * 1024
        while written < target:
            tf.write(block)
            written += len(block)

    try:
        # 1. wc -l (AVX2 count_byte on mmap)
        t0 = time.perf_counter()
        r = subprocess.run([BIN, "--standalone", "-c", f"wc -l '{path}'"], capture_output=True, text=True)
        dt = time.perf_counter() - t0
        print(f"[wc -l] {written/1e6:.1f} MB in {dt*1000:.2f} ms -> {(written/1e9)/dt:.2f} GB/s | out={r.stdout.strip()}")

        # 2. wc -w (AVX2 word edge scan on mmap)
        t0 = time.perf_counter()
        r = subprocess.run([BIN, "--standalone", "-c", f"wc -w '{path}'"], capture_output=True, text=True)
        dt = time.perf_counter() - t0
        print(f"[wc -w] {written/1e6:.1f} MB in {dt*1000:.2f} ms -> {(written/1e9)/dt:.2f} GB/s | out={r.stdout.strip()}")

        # 3. wc -c (O(1) stat)
        t0 = time.perf_counter()
        r = subprocess.run([BIN, "--standalone", "-c", f"wc -c '{path}'"], capture_output=True, text=True)
        dt = time.perf_counter() - t0
        print(f"[wc -c O(1) stat] {written/1e6:.1f} MB in {dt*1000:.2f} ms | out={r.stdout.strip()}")

        # 4. grep -c (maxgrep SIMD/parallel chunked)
        t0 = time.perf_counter()
        r = subprocess.run([BIN, "--standalone", "-c", f"grep -c 'status=200' '{path}'"], capture_output=True, text=True)
        dt = time.perf_counter() - t0
        print(f"[grep -c] {written/1e6:.1f} MB in {dt*1000:.2f} ms -> {(written/1e9)/dt:.2f} GB/s | out={r.stdout.strip()}")

        # 5. Fused `cat bigfile | grep -c 'NONEXISTENT'`
        t0 = time.perf_counter()
        r = subprocess.run([BIN, "--standalone", "-c", f"cat '{path}' | grep -c 'NONEXISTENT'"], capture_output=True, text=True)
        dt = time.perf_counter() - t0
        print(f"[Fused cat|grep -c miss] {written/1e6:.1f} MB in {dt*1000:.2f} ms -> {(written/1e9)/dt:.2f} GB/s | out={r.stdout.strip()}")

        # 6. tail -n 5 (O(output) backward seek on 64 MB file)
        t0 = time.perf_counter()
        r = subprocess.run([BIN, "--standalone", "-c", f"tail -n 5 '{path}' | wc -l"], capture_output=True, text=True)
        dt = time.perf_counter() - t0
        print(f"[tail -n 5 reverse-seek] {written/1e6:.1f} MB in {dt*1000:.2f} ms | lines={r.stdout.strip()}")

        # 7. sha256sum (Hardware SHA-NI)
        t0 = time.perf_counter()
        r = subprocess.run([BIN, "--standalone", "-c", f"sha256sum '{path}'"], capture_output=True, text=True)
        dt = time.perf_counter() - t0
        print(f"[sha256sum SHA-NI] {written/1e6:.1f} MB in {dt*1000:.2f} ms -> {(written/1e9)/dt:.2f} GB/s | hash={r.stdout.strip()[:16]}...")

        # 8. Subshell 1000x forkless CoW loop
        t0 = time.perf_counter()
        r = subprocess.run(
            [BIN, "--standalone", "-c", "for ((i=0; i<1000; i++)); do (x=$i); done; echo done"],
            capture_output=True,
            text=True,
        )
        dt = time.perf_counter() - t0
        print(f"[1000x forkless subshell] {dt*1000:.2f} ms -> {(dt*1e6)/1000:.1f} us/subshell")
    finally:
        os.unlink(path)


if __name__ == "__main__":
    bench_agent_rpc()
    bench_throughput()
