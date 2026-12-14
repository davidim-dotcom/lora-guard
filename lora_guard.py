#!/usr/bin/env python3
"""lora-guard: a watchdog for LoRA / fine-tuning runs on a personal GPU.

It runs your training command, reads the progress bar from the log, and if
training silently slows down (typically because VRAM spilled into shared
system memory), it stops the run, frees the GPU, and starts it again so the
trainer resumes from its last saved checkpoint.

Zero dependencies (standard library only). Works on Windows and Linux.

    python lora_guard.py --log train.log -- python run.py config/my_lora.yaml
"""
from __future__ import annotations

import argparse
import os
import re
import shutil
import signal
import statistics
import subprocess
import sys
import time

__version__ = "0.1.0"

# tqdm-style progress: "  123/2000 [12:34<1:23:45,  4.56s/it" or "... 1.25it/s"
STEP_RE = re.compile(r"(\d+)/(\d+)\s*\[[^\]]*?([\d.]+)\s*(s/it|it/s)")
# Progress bars that are not training steps (sample image generation etc.)
DEFAULT_IGNORE = r"generating samples|generating images|sampling images|sample_images"

WIN = os.name == "nt"


# ----------------------------------------------------------------- helpers
def _say(msg: str, log_path: str | None = None) -> None:
    line = f"[lora-guard {time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    if log_path:
        try:
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(line + "\n")
        except OSError:
            pass


def gpu_report() -> str:
    """One-line VRAM summary plus GPU processes, via nvidia-smi if present."""
    smi = shutil.which("nvidia-smi")
    if not smi:
        return "nvidia-smi not found"
    try:
        g = subprocess.run(
            [smi, "--query-gpu=name,memory.used,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=15).stdout.strip()
        p = subprocess.run(
            [smi, "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=15).stdout.strip()
    except (OSError, subprocess.SubprocessError) as e:
        return f"nvidia-smi failed: {e}"
    out = []
    for row in g.splitlines():
        parts = [x.strip() for x in row.split(",")]
        if len(parts) == 3:
            out.append(f"{parts[0]}: {parts[1]}/{parts[2]} MiB used")
    procs = []
    for row in p.splitlines():
        parts = [x.strip() for x in row.split(",")]
        if len(parts) >= 3:
            name = os.path.basename(parts[1].replace("\\", "/")) or parts[1]
            mem = parts[-1] if parts[-1].isdigit() else ""
            procs.append(f"{name}({mem} MiB)" if mem else name)
    if procs:
        more = f" +{len(procs) - 6} more" if len(procs) > 6 else ""
        out.append("GPU processes: " + ", ".join(procs[:6]) + more)
    return " | ".join(out) or g


def _processes() -> list[tuple[int, str]]:
    """(pid, command line) for every process we can see."""
    out: list[tuple[int, str]] = []
    if WIN:
        ps = ("Get-CimInstance Win32_Process | ForEach-Object { "
              "\"$($_.ProcessId)`t$($_.CommandLine)\" }")
        r = subprocess.run(["powershell", "-NoProfile", "-Command", ps],
                           capture_output=True, text=True, errors="ignore")
        for row in r.stdout.splitlines():
            pid, _, cl = row.partition("\t")
            if pid.strip().isdigit() and cl:
                out.append((int(pid), cl))
    else:
        for d in os.listdir("/proc"):
            if d.isdigit():
                try:
                    with open(f"/proc/{d}/cmdline", "rb") as f:
                        cl = f.read().replace(b"\0", b" ").decode("utf-8", "ignore").strip()
                except OSError:
                    continue
                if cl:
                    out.append((int(d), cl))
    return out


def kill_matching(patterns: list[str]) -> list[int]:
    """Stop processes whose command line matches any regex (e.g. a ComfyUI server).
    Never touches lora-guard itself or its parent shell."""
    regs = [re.compile(p) for p in patterns]
    safe = {os.getpid(), os.getppid()}
    hit = [pid for pid, cl in _processes()
           if pid not in safe and "lora_guard" not in cl and any(r.search(cl) for r in regs)]
    for pid in hit:
        if WIN:
            subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True)
        else:
            try:
                os.kill(pid, signal.SIGTERM)
            except (ProcessLookupError, PermissionError):
                pass
    return hit


def kill_tree(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    if WIN:
        subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True)
    else:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
            proc.wait(timeout=20)
        except (ProcessLookupError, subprocess.TimeoutExpired):
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
    try:
        proc.wait(timeout=30)
    except subprocess.TimeoutExpired:
        pass


def last_progress(log_path: str, ignore: re.Pattern) -> tuple[int, int, float] | None:
    """(step, total, seconds_per_step) from the newest progress bar, or None.

    Returns None while the newest bar belongs to sample generation, so slow
    sample rendering is never mistaken for slow training.
    """
    try:
        size = os.path.getsize(log_path)
        with open(log_path, "rb") as f:
            f.seek(max(0, size - 8000))
            text = f.read().decode("utf-8", "ignore")
    except OSError:
        return None
    lines = [l for l in text.replace("\r", "\n").split("\n") if STEP_RE.search(l)]
    if not lines or ignore.search(lines[-1]):
        return None
    step, total, val, unit = STEP_RE.findall(lines[-1])[-1]
    val = float(val)
    sec = val if unit == "s/it" else (1.0 / val if val > 0 else float("inf"))
    return int(step), int(total), sec


# ----------------------------------------------------------------- core
def run_guarded(
    cmd: list[str],
    log: str = "lora_guard_train.log",
    cwd: str | None = None,
    slow: float | None = None,
    slow_factor: float = 3.0,
    warmup_steps: int = 10,
    baseline_samples: int = 6,
    patience: float = 300,
    retries: int = 3,
    time_limit_min: float | None = None,
    check_every: float = 30,
    kill_before: list[str] | None = None,
    expect: str | None = None,
    ignore: str = DEFAULT_IGNORE,
    restart_wait: float = 10,
    retry_on_crash: bool = False,
) -> int:
    """Run `cmd` under the watchdog. Returns 0 on success, otherwise:
    the trainer's own non-zero exit code, 3 = gave up after retries, 4 = time limit."""
    ign = re.compile(ignore, re.I)
    kill_before = kill_before or []
    end = time.time() + time_limit_min * 60 if time_limit_min else None
    baseline: float | None = None
    samples: list[float] = []

    for attempt in range(retries + 1):
        if kill_before:
            stopped = kill_matching(kill_before)
            if stopped:
                _say(f"stopped GPU-hungry processes before start: {stopped}", log)
                time.sleep(3)
        mode = "a" if attempt else "w"
        with open(log, mode, encoding="utf-8") as f:
            if attempt:
                f.write(f"\n=== lora-guard restart {attempt}/{retries} ===\n")
            f.flush()
        _say(f"start (attempt {attempt + 1}/{retries + 1}) - {gpu_report()}", log)

        with open(log, "a", encoding="utf-8") as f:
            kw = {"creationflags": 0} if WIN else {"start_new_session": True}
            proc = subprocess.Popen(cmd, cwd=cwd, stdout=f, stderr=subprocess.STDOUT, **kw)
            first_step: int | None = None
            slow_since: float | None = None
            restarted = False
            while proc.poll() is None:
                time.sleep(check_every)
                if end and time.time() > end:
                    _say("time limit reached - stopping", log)
                    kill_tree(proc)
                    return 4
                prog = last_progress(log, ign)
                if not prog:
                    slow_since = None
                    continue
                step, total, sec = prog
                if first_step is None:
                    first_step = step
                # learn the normal speed once, from steps after the warm-up
                if slow is None and baseline is None and step - first_step >= warmup_steps:
                    samples.append(sec)
                    if len(samples) >= baseline_samples:
                        baseline = statistics.median(samples)
                        _say(f"normal speed ~ {baseline:.2f}s/step; slow above "
                             f"{baseline * slow_factor:.2f}s/step", log)
                limit = slow if slow is not None else (baseline * slow_factor if baseline else None)
                if limit is None or sec <= limit:
                    slow_since = None
                    continue
                slow_since = slow_since or time.time()
                if time.time() - slow_since >= patience:
                    _say(f"slow: {sec:.2f}s/step at {step}/{total} (limit {limit:.2f}) for "
                         f"{patience:.0f}s - {gpu_report()} - restarting from last checkpoint", log)
                    kill_tree(proc)
                    time.sleep(restart_wait)
                    restarted = True
                    break
            if not restarted:
                rc = proc.returncode
                if rc != 0 and retry_on_crash and attempt < retries:
                    _say(f"trainer crashed (exit {rc}) - {gpu_report()} - restarting", log)
                    time.sleep(restart_wait)
                    continue
                if rc == 0 and expect and not os.path.exists(expect):
                    _say(f"trainer exited 0 but {expect} is missing", log)
                    return 1
                _say(f"trainer finished with exit code {rc}", log)
                return rc
    _say("out of retries - giving up", log)
    return 0 if expect and os.path.exists(expect) else 3


# ----------------------------------------------------------------- CLI
def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--" not in argv:
        if "-h" not in argv and "--help" not in argv and "--version" not in argv:
            print("usage: lora_guard.py [options] -- <training command ...>  (see --help)",
                  file=sys.stderr)
            return 2
        cmd: list[str] = []
    else:
        i = argv.index("--")
        argv, cmd = argv[:i], argv[i + 1:]

    ap = argparse.ArgumentParser(
        prog="lora_guard.py",
        description="Watch a LoRA/fine-tuning run; restart it from the last checkpoint "
                    "when it silently slows down.")
    ap.add_argument("--log", default="lora_guard_train.log", help="where trainer output goes")
    ap.add_argument("--cwd", help="working directory for the training command")
    ap.add_argument("--slow", type=float,
                    help="fixed limit in seconds per step (default: learn it from the run)")
    ap.add_argument("--slow-factor", type=float, default=3.0,
                    help="auto mode: slow = this many times the normal speed (default 3)")
    ap.add_argument("--warmup-steps", type=int, default=10,
                    help="steps to skip before measuring normal speed (default 10)")
    ap.add_argument("--patience", type=float, default=300,
                    help="seconds the run must stay slow before a restart (default 300)")
    ap.add_argument("--retries", type=int, default=3, help="max restarts (default 3)")
    ap.add_argument("--time-limit", type=float, help="stop after this many minutes in total")
    ap.add_argument("--check-every", type=float, default=30, help="seconds between checks")
    ap.add_argument("--kill-before", action="append", default=[], metavar="REGEX",
                    help="stop processes whose command line matches, before every (re)start; "
                         "repeatable. e.g. 'main.py.*--port 8188' for ComfyUI")
    ap.add_argument("--expect", help="file that must exist at the end (the final LoRA)")
    ap.add_argument("--ignore", default=DEFAULT_IGNORE,
                    help="regex for progress bars that are not training steps")
    ap.add_argument("--retry-on-crash", action="store_true",
                    help="also restart when the trainer exits with an error (e.g. CUDA out of memory)")
    ap.add_argument("--version", action="version", version=__version__)
    a = ap.parse_args(argv)
    if not cmd:
        ap.error("no training command given after --")
    return run_guarded(cmd, log=a.log, cwd=a.cwd, slow=a.slow, slow_factor=a.slow_factor,
                       warmup_steps=a.warmup_steps, patience=a.patience, retries=a.retries,
                       time_limit_min=a.time_limit, check_every=a.check_every,
                       kill_before=a.kill_before, expect=a.expect, ignore=a.ignore,
                       retry_on_crash=a.retry_on_crash)


if __name__ == "__main__":
    sys.exit(main())
