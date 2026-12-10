#!/usr/bin/env python3
"""Nightly local coding scoreboard: the same model inside Claude Code, three ways.

  plain      stock mlx_lm.server + claude-code-router (the usual DIY setup)
  ccl        claude-code-local's proxy with the repair layer OFF
  ccl+repair claude-code-local's proxy with the repair layer ON

Same weights file, same Claude Code version, same agent12 tasks and judges,
same clean Claude config (no CLAUDE.md, hooks, MCP or memory), same per-task
timeout. Only the layer between Claude Code and the model changes.
ccl vs ccl+repair moves exactly one variable: the repair layer.
plain vs ccl moves the whole proxy (prompting, tool format, parsing).

Arm order rotates by date so no arm always runs first on a cold machine.
A run that saw another GPU job is marked `contended`; contended rows are
kept for the record and left out of the headline.

  python3 scoreboard/run.py                       # default model, easy suite
  python3 scoreboard/run.py --suite hard --arms ccl,ccl+repair
  python3 scoreboard/run.py --dry-run             # print the plan only
"""

import argparse
import datetime
import json
import os
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
AGENT12 = Path(os.environ.get("AGENT12_DIR", "~/Desktop/PROJECTS/agent12")).expanduser()
MLX_PY = os.path.expanduser(os.environ.get("MLX_PYTHON", "~/.local/mlx-server/bin/python3"))
# The plain arm gets a clean `pip install mlx-lm` venv: what a new user has
# today. (The proxy's own venv pins mlx_lm 0.31.2, whose server crashes with
# "no Stream(gpu, 0) in current thread" on mlx 0.32 — not a fair baseline.)
PLAIN_PY = os.path.expanduser(os.environ.get("PLAIN_PYTHON", "~/.local/ccl-plain-venv/bin/python3"))
MEM_CLIENT = os.path.expanduser("~/SongForgeM5/mem_client.py")
HOLD_LEASE = REPO / "launchers" / "lib" / "hold_mem_lease.py"
# 12/09: Matt's everyday model Qwen4 35B-A3B (DaisyRose deleted). The ccl arms run it through proxy/server.py, which
# hands Qwen4 to ~/.local/localone/qwen4_engine.py; stock mlx_lm.server (the "plain" arm) has no qwen4_moe yet.
DEFAULT_MODEL = os.path.expanduser("~/.cache/huggingface/hub/Qwen4-35B-A3B-FP8-MLX-mxfp8")
MODEL_PORT, ROUTER_PORT = 4021, 3466
ARMS = ["plain", "ccl", "ccl+repair"]


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def get_json(url, timeout=3):
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return json.loads(r.read())
    except Exception:
        return None


def wait_http(url, secs):
    end = time.time() + secs
    while time.time() < end:
        try:
            urllib.request.urlopen(url, timeout=2)
            return True
        except urllib.error.HTTPError:
            return True  # something is answering
        except Exception:
            time.sleep(2)
    return False


def other_gpu_jobs():
    """Big programs that aren't ours, as forge_guard sees them. `ps` can't be
    used: MLX keeps weights in GPU memory, so a 57GB training run shows ~0.3GB
    RSS. Recorded, never killed."""
    st = get_json("http://127.0.0.1:8790/") or {}
    return [{"pid": h.get("pid"), "mem_gb": h.get("mem_gb"), "label": h.get("label"),
             "cmd": " ".join(subprocess.run(["ps", "-o", "command=", "-p", str(h.get("pid"))],
                                            capture_output=True, text=True).stdout.split())[:120]}
            for h in st.get("hogs", [])
            if (h.get("mem_gb") or 0) >= 8 and h.get("label") != "ccl-scoreboard"] + [
        # A job between stages can hold a seat with nothing resident yet.
        {"pid": None, "mem_gb": l.get("gb"), "label": l.get("name"), "cmd": f"lease {l.get('name')}"}
        for l in (get_json("http://127.0.0.1:8790/api/state") or {}).get("leases", [])
        if not str(l.get("name", "")).startswith("ccl-scoreboard")]


def songforge_busy():
    st = get_json("http://127.0.0.1:8767/api/status")
    return bool(st and st.get("jobs_running", 0) > 0)


class Lease:
    def __init__(self, gb):
        self.gb, self.id = gb, None

    def take(self, timeout):
        r = subprocess.run(["/usr/bin/python3", MEM_CLIENT, "wait", "ccl-scoreboard",
                            str(self.gb), "--timeout", str(timeout)],
                           capture_output=True, text=True)
        # exit 1 + a "not granted" line on stdout means no seat
        lines = r.stdout.strip().splitlines()
        self.id = lines[-1].strip() if r.returncode == 0 and lines else None
        return self.id

    def hold(self, pid):
        if self.id:
            subprocess.Popen(["/usr/bin/python3", str(HOLD_LEASE), self.id, str(pid)],
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def release(self):
        if self.id:
            subprocess.run(["/usr/bin/python3", MEM_CLIENT, "release", self.id],
                           capture_output=True)
            self.id = None


def start(cmd, env, logfile):
    f = open(logfile, "w")
    return subprocess.Popen(cmd, env=env, stdout=f, stderr=subprocess.STDOUT,
                            start_new_session=True)


def stop(proc):
    if proc and proc.poll() is None:
        os.killpg(proc.pid, signal.SIGTERM)
        try:
            proc.wait(20)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)


def bring_up(arm, model, workdir):
    """Start the arm's servers; return (procs, base_url)."""
    procs = []
    try:
        return _bring_up(arm, model, workdir, procs)
    except Exception:
        tear_down(procs)
        raise


def _bring_up(arm, model, workdir, procs):
    env = dict(os.environ, HF_HUB_OFFLINE="1")
    if arm == "plain":
        procs.append(start([PLAIN_PY, "-m", "mlx_lm.server", "--model", model,
                            "--host", "127.0.0.1", "--port", str(MODEL_PORT)],
                           env, workdir / "mlx_lm_server.log"))
        if not wait_http(f"http://127.0.0.1:{MODEL_PORT}/v1/models", 600):
            raise RuntimeError("mlx_lm.server never came up")
        # claude-code-router in its own HOME so Matt's real ccr (:3456) and its
        # config are never touched.
        home = workdir / "ccr-home"
        (home / ".claude-code-router").mkdir(parents=True, exist_ok=True)
        cfg = {
            "PORT": ROUTER_PORT, "LOG": False,
            "Providers": [{"name": "local",
                           "api_base_url": f"http://127.0.0.1:{MODEL_PORT}/v1/chat/completions",
                           "api_key": "local", "models": [model],
                           "transformer": {"use": ["openai"]}}],
            "Router": {k: f"local,{model}" for k in
                       ("default", "background", "think", "longContext", "webSearch")},
        }
        (home / ".claude-code-router" / "config.json").write_text(json.dumps(cfg, indent=1))
        # `ccr start` stays in the foreground; run it as our own child.
        procs.append(start(["ccr", "start"], dict(env, HOME=str(home)),
                           workdir / "ccr.log"))
        if not wait_http(f"http://127.0.0.1:{ROUTER_PORT}/", 60):
            raise RuntimeError("claude-code-router never came up")
        return procs, f"http://127.0.0.1:{ROUTER_PORT}"

    env.update(MLX_MODEL=model, MLX_PORT=str(MODEL_PORT),
               CCL_TOOL_REPAIR="1" if arm == "ccl+repair" else "0",
               CCL_FAILURE_DIR=str(workdir / "tool-failures"))
    procs.append(start([MLX_PY, str(REPO / "proxy" / "server.py")], env,
                       workdir / "proxy.log"))
    if not wait_http(f"http://127.0.0.1:{MODEL_PORT}/health", 600):
        raise RuntimeError("claude-code-local proxy never came up")
    return procs, f"http://127.0.0.1:{MODEL_PORT}"


def tear_down(procs):
    for p in reversed(procs):
        stop(p)


def run_arm(arm, model, suite, run_id, workdir, task_timeout):
    procs, base = bring_up(arm, model, workdir)
    try:
        # Clean Claude Code: an empty config dir means no CLAUDE.md, hooks,
        # MCP servers, memory or plugins ride along with the task.
        cfg_dir = workdir / "claude-config"
        cfg_dir.mkdir(exist_ok=True)
        cmd = (f"CLAUDE_CONFIG_DIR={shlex.quote(str(cfg_dir))} "
               f"ANTHROPIC_BASE_URL={base} ANTHROPIC_API_KEY=local "
               f"DISABLE_AUTOUPDATER=1 DISABLE_TELEMETRY=1 "
               f"claude -p {{prompt}} --permission-mode bypassPermissions "
               f"--strict-mcp-config --model claude-sonnet-4-6")
        # Sandboxes outside $HOME: Claude Code reads every ancestor's
        # CLAUDE.md / .claude/CLAUDE.md, and under ~/ that pulled the user's
        # own ~/.claude/CLAUDE.md into the tasks (2026-11-19 first run).
        env = dict(os.environ, AGENT12_CMD=cmd, AGENT12_CMD_TIMEOUT=str(task_timeout),
                   AGENT12_SANDBOX_ROOT="/private/tmp/agent12/sandboxes",
                   AGENT12_MODEL_LABEL=f"{Path(model).parts[-3] if 'snapshots' in model else model} [{arm}]")
        t0 = time.time()
        r = subprocess.run([sys.executable, "runner.py", "--suite", suite,
                            "--adapter", "command", "--run", run_id],
                           cwd=AGENT12, env=env, capture_output=True, text=True)
        (workdir / "runner.out").write_text(r.stdout + r.stderr)
        res_file = AGENT12 / "results" / f"{run_id}.json"
        res = json.loads(res_file.read_text()) if res_file.exists() else {"error": r.stderr[-2000:]}
        res["wall_s"] = round(time.time() - t0, 1)
        return res
    finally:
        tear_down(procs)


def summarize(day_dir):
    rows = []
    for f in sorted(day_dir.glob("*.json")):
        r = json.loads(f.read_text())
        rows.append((r["arm"], r.get("score", "err"), r.get("wall_s", 0),
                     r.get("repairs", 0), r.get("contended", False)))
    lines = ["| arm | score | wall | repairs | contended |", "|---|---|---|---|---|"]
    for arm, score, wall, rep, cont in rows:
        lines.append(f"| {arm} | {score} | {wall/60:.1f} min | {rep} | {'yes' if cont else 'no'} |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--suite", default="easy", choices=["easy", "hard"])
    ap.add_argument("--arms", default=",".join(ARMS))
    # forge_guard caps non-forge seats near 50GB; the launchers ask 48 for this model
    ap.add_argument("--lease-gb", type=int, default=48)
    ap.add_argument("--lease-wait", type=int, default=1800, help="seconds to wait for room")
    ap.add_argument("--task-timeout", type=int, default=900)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    arms = [a for a in args.arms.split(",") if a]
    for a in arms:
        if a not in ARMS:
            raise SystemExit(f"unknown arm {a!r}; pick from {ARMS}")
    day = datetime.date.today()
    k = day.toordinal() % len(arms)
    arms = arms[k:] + arms[:k]  # rotate start arm by date
    day_dir = HERE / "results" / day.isoformat()
    log(f"model={args.model}\n  suite={args.suite} arms={arms} -> {day_dir}")
    if args.dry_run:
        return

    if songforge_busy():
        raise SystemExit("Song Forge has a customer job running; not starting.")
    day_dir.mkdir(parents=True, exist_ok=True)
    # Never queue for memory while another big job runs: a waiting lease makes
    # forge_guard evict "unregistered" hogs to make room, and on 11/19 that
    # SIGTERMed a 10-hour training run twice (02:41, 03:14). Wait it out instead.
    waited = 0
    while other_gpu_jobs():
        if waited >= args.lease_wait:
            raise SystemExit("another big job held the machine the whole window; not starting.")
        if waited % 1800 == 0:
            log(f"another big job is running ({other_gpu_jobs()[0]['cmd'][:80]}); waiting")
        time.sleep(60)
        waited += 60
    lease = Lease(args.lease_gb)
    log(f"asking forge_guard for {args.lease_gb}GB (waiting up to {args.lease_wait}s)")
    if not lease.take(args.lease_wait):
        raise SystemExit(f"forge_guard would not give {args.lease_gb}GB in {args.lease_wait}s; not starting.")
    claude_v = subprocess.run(["claude", "--version"], capture_output=True, text=True).stdout.strip()
    lease.hold(os.getpid())
    caff = subprocess.Popen(["caffeinate", "-ims", "-w", str(os.getpid())])
    try:
        for arm in arms:
            while songforge_busy():
                log("Song Forge job running; waiting")
                time.sleep(60)
            before = other_gpu_jobs()
            run_id = f"sb-{day.isoformat()}-{args.suite}-{arm.replace('+', '_')}"
            workdir = Path(tempfile.mkdtemp(prefix=f"ccl-sb-{arm.replace('+', '_')}-"))
            log(f"arm {arm}: start (workdir {workdir})")
            try:
                res = run_arm(arm, args.model, args.suite, run_id, workdir, args.task_timeout)
            except Exception as e:  # noqa: BLE001
                res = {"error": f"{type(e).__name__}: {e}"}
            after = other_gpu_jobs()
            fails = workdir / "tool-failures"
            records = [json.loads(l) for f in fails.glob("*.jsonl") for l in f.open()] \
                if fails.exists() else []
            res.update(arm=arm, model=args.model, suite=args.suite, claude_code=claude_v,
                       other_jobs=before + [j for j in after if j not in before],
                       contended=bool(before or after),
                       repairs=sum(1 for r in records if r.get("kind") == "tool_call"),
                       tool_failure_records=records)
            (day_dir / f"{args.suite}-{arm.replace('+', '_')}.json").write_text(
                json.dumps(res, indent=1))
            log(f"arm {arm}: {res.get('score', res.get('error'))}"
                f"{'  (contended)' if res['contended'] else ''}")
            shutil.rmtree(workdir / "claude-config", ignore_errors=True)
    finally:
        lease.release()
        caff.terminate()
    table = summarize(day_dir)
    (day_dir / "SUMMARY.md").write_text(table + "\n")
    print(table)


if __name__ == "__main__":
    main()
