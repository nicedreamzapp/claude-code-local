#!/usr/bin/env python3
"""Model watchdog — the agent that keeps every model working with every tool. Runs on the MINI only.

Matt, 2026-10-16: "I want an agent to be on this all the time and working and doing this stuff."
Every few hours (LaunchAgent com.nicedreamz.model-watchdog) this:
  1. smoke-tests the toolbox itself (orders, inbox, ledger, memory, web, browser, shipping queue)
  2. asks Grok and the top free OpenRouter models a real question that needs a tool
  3. between 3 and 5 AM, if Song Forge is idle and nothing big is loaded, does the same on the
     mini's local Gemma
When something fails, a helper agent gets the failure and tries to fix it (backups first), then the
check runs again. Matt gets ONE short text only if it is still broken after that. Every run is
written to the HQ ledger and to ~/.cache/model-watchdog/last.json.

Never runs on the M5: the M5 is Matt's machine, not a place for background agents.
"""
import json, os, re, signal, socket, subprocess, sys, threading, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.chdir(os.path.expanduser("~/Desktop/PROJECTS/ineedhemp website"))
import hq_tools as h  # noqa: E402
import keepgoing as kg  # noqa: E402

OUT = os.path.expanduser("~/.cache/model-watchdog")
os.makedirs(OUT, exist_ok=True)
PY = sys.executable
QUESTION = "How many paid orders are waiting to ship right now? Answer in one sentence with the number."


class TooSlow(Exception):
    pass


def _too_slow(*_):
    raise TooSlow("no answer in 90s")


def toolbox_checks():
    checks = {
        "Orders": lambda: h.orders(),
        "Inbox": lambda: h.inbox(),
        "Ledger": lambda: h.ledger("order"),
        "MemorySearch": lambda: h.memory_search("shipping"),
        "WebSearch": lambda: h.web_search("divine tribe v5"),
        "ShippingQueue": lambda: h.shipping_queue(),
        "BrowserOpen": lambda: h.browser_open("https://ineedhemp.com"),
    }
    res = {}
    for name, fn in checks.items():
        # 2026-10-16: the 6:22 AM run hung inside one check for 6+ hours and nothing else ran.
        # Every check now gets 90 seconds, no matter what it is waiting on.
        signal.signal(signal.SIGALRM, _too_slow)
        signal.alarm(90)
        try:
            out = fn()
            res[name] = (not str(out).startswith("ERROR"), str(out)[:160])
        except Exception as e:
            res[name] = (False, f"{type(e).__name__}: {e}")
        finally:
            signal.alarm(0)
    try:
        h._release()
    except Exception:
        pass
    return res


SLOW_S = 150   # a handoff reply slower than this feels stalled to Matt


def ask(env_extra, timeout=300):
    # the ⚒ line is how we know a tool actually ran, and agent.py only prints it
    # when AGENT_SHOW_TOOLS=1 (hidden from chat on 2026-10-17). Without it every
    # model that answered correctly was scored "used no tool".
    env = dict(os.environ, PYTHONUNBUFFERED="1", AGENT_SHOW_TOOLS="1",
                   AGENT_QUIET_LOAD="1", **env_extra)
    env.pop("CLAUDE_SESSION_LABEL", None)
    t0 = time.time()
    try:
        r = subprocess.run([PY, os.path.join(HERE, "agent.py"), "-p", QUESTION], env=env,
                           capture_output=True, text=True, timeout=timeout)
        out = (r.stdout or "") + (r.stderr or "")
    except subprocess.TimeoutExpired:
        return False, f"no answer in {timeout}s"
    used_tool = "⚒ Orders" in out or "⚒ ShippingQueue" in out
    # the answer is on stdout; stderr is load chatter and library warnings
    noise = re.compile(r"memory released|warn|resource_tracker|reserving|loading |^\s*[⚒⟲]|^\s{4}", re.I)
    last = [l for l in (r.stdout or "").strip().splitlines() if l.strip() and not noise.search(l)]
    answer = last[-1] if last else ""
    # a spelled count is a number too: "zero" when the queue is empty, "one" when it is not
    has_number = bool(re.search(
        r"\d|\b(zero|one|two|three|four|five|six|seven|eight|nine|ten|none|nothing)\b",
        answer, re.I))
    # "no" was in the list and matched "now", so an overload message scored as a
    # pass (2026-10-17). A real count or "none"/"nothing" is enough.
    ok = used_tool and has_number and "Traceback" not in out and "too busy" not in answer
    # 2026-10-20: Dots passed every run while it answered a real handoff in Chinese and stalled.
    # A mostly Chinese/Japanese/Korean answer, or one that took longer than SLOW_S, now fails.
    secs = time.time() - t0
    letters = [ch for ch in answer if ch.isalpha()]
    cjk = sum(1 for ch in letters if "\u3040" <= ch <= "\u30ff" or "\u3400" <= ch <= "\u9fff" or "\uac00" <= ch <= "\ud7af")
    why = ""
    if letters and cjk / len(letters) > 0.3:
        ok, why = False, ", answered in Chinese/Japanese/Korean"
    elif secs > SLOW_S:
        ok, why = False, f", too slow (over {SLOW_S}s)"
    return ok, f"{answer[:160]} ({secs:.0f}s{'' if used_tool else ', used no tool'}{why})"


def model_checks():
    res = {}
    # Grok is paid per token and its auto top-up is off (Matt, 2026-10-18): the watchdog no longer spends it.
    for o in kg.openrouter_options(3):   # 10/20: every model a handoff can reach first
        res[o["title"]] = ask(dict(AGENT_TITLE=o["title"], AGENT_MODEL=o["model"], AGENT_BACKEND="http",
                                   AGENT_BASE_URL=o["base"], AGENT_AUTH_TOKEN=o["key"], AGENT_LEASE_GB="0"))
    hour = time.localtime().tm_hour
    gemma = os.path.expanduser("~/.cache/huggingface/hub/gemma-4-31b-it-abliterated-VL-mlx-8bit")
    if 3 <= hour < 5 and os.path.isdir(gemma) and not kg.big_model_loaded() and forge_idle():
        venv = os.path.expanduser("~/.local/gemma-chat-venv/bin/python")
        global PY
        saved, PY = PY, (venv if os.path.exists(venv) else PY)
        try:
            res["Gemma 4 (local)"] = ask(dict(AGENT_TITLE="Gemma 4", AGENT_MODEL=gemma, AGENT_BACKEND="mlx",
                                              AGENT_DIALECT="prompted", AGENT_LEASE_GB="36",
                                              AGENT_LEASE_NAME="watchdog-gemma"), timeout=600)
        finally:
            PY = saved
    return res


def forge_idle():
    try:
        import urllib.request
        d = json.load(urllib.request.urlopen("http://127.0.0.1:8767/api/status", timeout=3))
        return not d.get("jobs_running") and not d.get("queue_depth")
    except Exception:
        return True   # forge down = nothing of a customer's to protect


def try_fix(failures):
    lines = "\n".join(f"- {k}: {v}" for k, v in failures.items())
    task = (f"You are the model watchdog. These checks just failed on the Mac mini:\n{lines}\n\n"
            "Diagnose why using your tools. The engine is in ~/Desktop/PROJECTS/Local AI Setup/agent "
            "(agent.py, hq_tools.py, keepgoing.py). You may fix a clear bug there: copy the file to "
            "<name>.bak-watchdog-<time> first, change as little as possible, and never touch keys, "
            "Song Forge, or anything outward-facing. If the cause is outside (a provider down, a key "
            "out of credit), change nothing and say so. End with one sentence: what was wrong and "
            "whether you fixed it.")
    return h.helper(task)[-1200:]


def ledger(summary, status):
    try:
        sys.path.insert(0, os.path.expanduser("~/Scripts/hq-ledger"))
        import hqlog
        hqlog.log_action("watchdog", summary[:400], status=status, actor="model-watchdog")
    except Exception:
        pass


def text_matt(msg):
    sh = os.path.expanduser("~/.claude/imessage-send.sh")
    if os.path.exists(sh):
        subprocess.run([sh, msg[:300]], capture_output=True, timeout=60)


def main():
    # whole run: 30 minutes at most, then the process ends itself so the next run can start
    t = threading.Timer(1800, lambda: os._exit(3)); t.daemon = True; t.start()
    import faulthandler
    faulthandler.dump_traceback_later(600, exit=False)   # if a run ever stalls, the log shows where
    print(time.strftime("%H:%M:%S"), "watchdog start", flush=True)
    if socket.gethostname().lower().startswith("dtribe") or os.path.expanduser("~") == "/Users/dtribe":
        print("watchdog runs on the mini only")
        return 0
    started = time.strftime("%Y-%m-%d %H:%M")
    tb = toolbox_checks(); print(time.strftime("%H:%M:%S"), "toolbox done", flush=True)
    md = model_checks(); print(time.strftime("%H:%M:%S"), "models done", flush=True)
    results = {"toolbox": tb, "models": md}
    fails = {f"{grp}/{k}": v[1] for grp, d in results.items() for k, v in d.items() if not v[0]}
    fix_note = ""
    if fails:
        fix_note = try_fix(fails)
        again = {"toolbox": toolbox_checks(), "models": model_checks()}
        still = {f"{grp}/{k}": v[1] for grp, d in again.items() for k, v in d.items() if not v[0]}
        results["after_fix"] = again
    else:
        still = {}
    rec = {"started": started, "finished": time.strftime("%H:%M"), "results": results,
           "failed_first": fails, "still_failing": still, "fix_note": fix_note}
    json.dump(rec, open(os.path.join(OUT, "last.json"), "w"), indent=1, default=str)
    with open(os.path.join(OUT, "history.log"), "a") as f:
        f.write(f"{started} ok={not still} first_fail={list(fails)} still={list(still)}\n")
    total = sum(len(d) for d in results.values() if isinstance(d, dict)) if not fails else \
        sum(len(d) for k, d in results.items() if k != "after_fix")
    if not fails:
        ledger(f"all {total} model and tool checks passed", "ok")
    elif not still:
        ledger(f"fixed on its own: {', '.join(fails)}. {fix_note[-200:]}", "ok")
    else:
        ledger(f"still failing after a fix attempt: {', '.join(still)}", "failed")
        text_matt("Model watchdog: " + ", ".join(k.split("/")[-1] for k in still)
                  + " still not working after I tried to fix it. Details are in the HQ ledger.")
    print(json.dumps({"ok": not still, "first_fail": list(fails), "still": list(still)}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
