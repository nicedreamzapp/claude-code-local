#!/usr/bin/env python3
"""Turn scoreboard tool-failure logs into the public dataset of where local
models break inside Claude Code.

Only scoreboard runs feed it: agent12 sandboxes with synthetic tasks, never
anyone's real sessions. One row per tool call that broke (the model's call
needed repair, or Claude Code returned an error for it).

A row is `verified` when we saw Claude Code's own verdict on the call (the
tool_result that came back), so `accepted` is Claude Code's answer, not ours.
Rows without that verdict are kept but marked unverified; the published
split is verified-only.

  python3 scoreboard/export_dataset.py                 # -> scoreboard/dataset/
  python3 scoreboard/export_dataset.py --results scoreboard/results/2026-11-19
"""

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
SANDBOX_RE = re.compile(r"/[^\s\"']*/sandboxes/[^/\s\"']+/([^/\s\"']+)")
HOME_RE = re.compile(r"/(?:Users|home)/[^/\s\"']+")


def scrub(obj, task):
    """Sandbox paths -> /work/<task>; any other home dir -> ~."""
    s = json.dumps(obj, ensure_ascii=False)
    s = SANDBOX_RE.sub(lambda m: f"/work/{m.group(1)}", s)
    s = HOME_RE.sub("~", s)
    return json.loads(s)


def task_of(cwd):
    m = SANDBOX_RE.search(cwd or "")
    return m.group(1) if m else None


def model_name(path):
    m = re.search(r"models--([^/]+)--([^/]+)", path or "")
    return f"{m.group(1)}/{m.group(2)}" if m else (path or "unknown")


def failure_class(events, accepted, result_head):
    unfixed = [e for e in events if e.get("repaired") is False]
    if unfixed:
        return unfixed[0]["code"]
    if events:
        return events[0]["code"]
    if accepted is False:
        # Claude Code rejected a well-formed call: classify by its message.
        h = (result_head or "").lower()
        for key, cls in (("string to replace not found", "edit_old_string_not_found"),
                         ("has not been read yet", "edit_before_read"),
                         ("file has been modified since", "stale_read"),
                         ("does not exist", "path_not_found"),
                         ("found multiple", "edit_old_string_ambiguous"),
                         ("invalid", "tool_input_invalid"),
                         ("timed out", "timeout"),
                         ("command failed", "bash_nonzero"),
                         ("exit code", "bash_nonzero")):
            if key in h:
                return cls
        return "tool_error_other"
    return None


def load(results_dirs):
    calls, outcomes, runs = {}, {}, []
    for d in results_dirs:
        for f in sorted(Path(d).glob("*.json")):
            run = json.loads(f.read_text())
            runs.append({"file": str(f), "arm": run.get("arm"), "score": run.get("score"),
                         "contended": run.get("contended")})
            for r in run.get("tool_failure_records", []):
                r = dict(r, arm=run.get("arm"), run_file=f.name)
                if r.get("kind") == "tool_call":
                    calls[r["tool_use_id"]] = r
                elif r.get("kind") == "outcome":
                    outcomes[r["tool_use_id"]] = r
                elif r.get("kind") == "unparsed_tool_call":
                    calls["unparsed-" + hashlib.sha1(
                        (r.get("ts", "") + r.get("raw_text", "")).encode()).hexdigest()[:12]] = r
    return calls, outcomes, runs


def build_rows(calls, outcomes):
    rows = []
    ids = set(calls) | {i for i, o in outcomes.items() if o.get("events") or o.get("is_error")}
    for tid in sorted(ids):
        c, o = calls.get(tid, {}), outcomes.get(tid)
        events = c.get("events") or [{"code": e} for e in (o or {}).get("events", [])]
        accepted = None if o is None else not o.get("is_error")
        cls = failure_class(events, accepted, (o or {}).get("result_head"))
        if cls is None:
            continue
        cwd = c.get("cwd") or (o or {}).get("cwd")
        task = task_of(cwd)
        row = {
            "id": hashlib.sha1(tid.encode()).hexdigest()[:16],
            "model": model_name(c.get("model") or (o or {}).get("model")),
            "arm": c.get("arm") or (o or {}).get("arm"),
            "repair_layer": c.get("repair_on", (o or {}).get("repair_on")),
            "task": task,
            "failure_class": cls,
            "event_codes": [e["code"] if isinstance(e, dict) else e for e in events],
            "repaired": bool(events) and all(
                isinstance(e, dict) and e.get("repaired", True) for e in events),
            "tool_called": c.get("tool_in"),
            "tool_sent": c.get("tool_out") or (o or {}).get("tool"),
            "args_from_model": c.get("args_in"),
            "args_sent": c.get("args_out") if c else (o or {}).get("args"),
            "model_output_tail": c.get("raw_text"),
            "accepted_by_claude_code": accepted,
            "claude_code_result_head": (o or {}).get("result_head"),
            "verified": o is not None or c.get("kind") == "unparsed_tool_call",
        }
        rows.append(scrub(row, task))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", nargs="*", default=None)
    ap.add_argument("--out", default=str(HERE / "dataset"))
    args = ap.parse_args()
    dirs = args.results or sorted(p for p in (HERE / "results").glob("*") if p.is_dir())
    calls, outcomes, runs = load(dirs)
    rows = build_rows(calls, outcomes)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    verified = [r for r in rows if r["verified"]]
    with open(out / "failures.jsonl", "w") as f:
        for r in verified:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(out / "failures_unverified.jsonl", "w") as f:
        for r in rows:
            if not r["verified"]:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    by_class = Counter(r["failure_class"] for r in verified)
    stats = {"rows_verified": len(verified), "rows_unverified": len(rows) - len(verified),
             "by_class": dict(by_class.most_common()),
             "by_model": dict(Counter(r["model"] for r in verified)),
             "repaired_and_accepted": sum(1 for r in verified
                                          if r["repaired"] and r["accepted_by_claude_code"]),
             "runs": runs}
    (out / "stats.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps({k: v for k, v in stats.items() if k != "runs"}, indent=1))


if __name__ == "__main__":
    main()
