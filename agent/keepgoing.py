#!/usr/bin/env python3
"""keepgoing — pick up this folder's last conversation on another model, with the full toolbox.

2026-10-16 rewrite. The old keepgoing resumed the conversation inside the other
coding app on a borrowed model: that app's own tools, its own rulebook, its name
all over the screen, and a menu that offered models that were not even set up.
Matt: "it needs to drop all [those] instructions and make our own", "only offer
what is available and live, the 5 best", "no [app] command anywhere or the word
on the screen".

Now: read the last conversation from its transcript, keep the actual talk (his
messages and the answers, not the tool noise), and start OUR agent engine with
it as "where we left off". Same toolbox and house rules as every launcher.

Menu = only models that answer right now, best first, at most 5:
  OpenRouter free models      — only ones OpenRouter lists right now as free + tool-capable
  Gemma 4 / Qwen 3.8 (local)  — only on a Mac that may run them, with nothing else big loaded
"""
import glob, json, os, re, subprocess, sys, time, urllib.error, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
HOME = os.path.expanduser("~")
BIZ = os.path.join(HOME, "Desktop/PROJECTS/ineedhemp website")
PY = os.path.join(HOME, ".local/mlx-server/bin/python3")
C = dict(dim="\033[2m", b="\033[1m", red="\033[31m", grn="\033[32m", off="\033[0m")


def say(m=""):
    print(m, flush=True)


def env_file(path):
    vals = {}
    try:
        for line in open(path):
            m = re.match(r"\s*(?:export\s+)?([A-Z0-9_]+)\s*=\s*(.*)\s*$", line)
            if m:
                vals[m.group(1)] = m.group(2).strip().strip('"').strip("'")
    except OSError:
        pass
    return vals


KEYS = {**env_file(os.path.join(BIZ, ".env")), **env_file(os.path.join(HOME, ".config/free-api/keys.env"))}


# ─── the conversation to carry over ─────────────────────────────────────────

def last_transcript(cwd):
    slug = re.sub(r"[^A-Za-z0-9]", "-", cwd)
    files = glob.glob(os.path.join(HOME, ".claude/projects", slug, "*.jsonl"))
    return max(files, key=os.path.getmtime) if files else None


def carryover(path, max_chars=24000):
    """His words and the answers, newest last, trimmed from the old end."""
    turns = []
    for line in open(path, errors="replace"):
        try:
            ev = json.loads(line)
        except ValueError:
            continue
        if ev.get("type") not in ("user", "assistant") or ev.get("isSidechain"):
            continue
        content = (ev.get("message") or {}).get("content")
        if isinstance(content, str):
            text = content
        else:
            text = "\n".join(b.get("text", "") for b in content or []
                             if isinstance(b, dict) and b.get("type") == "text")
        text = re.sub(r"(?s)<system-reminder>.*?</system-reminder>", "", text).strip()
        if not text or text.startswith("<command-") or text.startswith("Caveat:"):
            continue
        who = "Matt" if ev["type"] == "user" else "You (earlier)"
        turns.append(f"{who}: {text[:3000]}")
    out, size = [], 0
    for t in reversed(turns):
        if size + len(t) > max_chars:
            break
        out.append(t)
        size += len(t)
    return list(reversed(out)), len(turns)


# ─── what is live right now ─────────────────────────────────────────────────

def get_json(url, headers=None, timeout=8):
    req = urllib.request.Request(url, headers=headers or {})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def grok_option():
    # Grok removed for good (Matt 10/21 11:32 PM: "waste of money"); never offered again.
    return None
    key = None
    if not key:
        return None
    try:
        ids = {m["id"] for m in get_json("https://api.x.ai/v1/models",
                                          {"Authorization": "Bearer " + key})["data"]}
    except Exception:
        return None
    model = next((m for m in ("grok-4.7", "grok-4.6", "grok-4.5") if m in ids), None)
    if not model:
        return None
    return {"label": f"Grok ({model}, paid per use)", "title": "Grok", "model": model,
            "backend": "http", "base": "https://api.x.ai", "key": key, "ctx": 256000}


# best-for-real-work first; anything else live that is free and tool-capable follows by context size
# The ranking is hand-judged in ONE file on each Mac (order + blocked), no live benchmarking:
# Matt, 2026-10-16: "i just want you to guess your best". These are only the fallback.
def _judged():
    try:
        return json.load(open(os.path.join(HOME, ".config/free-api/judged.json")))
    except Exception:
        return {}


OR_PREFERRED = _judged().get("order") or ["nvidia/nemotron-3-super-120b-a12b:free", "poolside/laguna-s-2.1:free"]
OR_JUDGED_BLOCK = set(_judged().get("blocked") or [])


BLOCKED_FILE = os.path.join(HOME, ".cache", "keepgoing-or-blocked.json")


def _load_blocked():
    try:
        d = json.load(open(BLOCKED_FILE))
        return {m: t for m, t in d.items() if time.time() - t < 86400}
    except Exception:
        return {}


def _save_blocked(d):
    try:
        os.makedirs(os.path.dirname(BLOCKED_FILE), exist_ok=True)
        json.dump(d, open(BLOCKED_FILE, "w"))
    except OSError:
        pass


def _probe_openrouter(model, key):
    body = json.dumps({"model": model, "max_tokens": 1,
                       "messages": [{"role": "user", "content": "hi"}]}).encode()
    req = urllib.request.Request("https://openrouter.ai/api/v1/messages", data=body, headers={
        "content-type": "application/json", "x-api-key": key, "authorization": "Bearer " + key,
        "anthropic-version": "2023-06-01", "HTTP-Referer": "https://ineedhemp.com",
        "X-Title": "Divine Tribe HQ"})
    # True = works, False = refuses for real (403/404: hide for a day),
    # None = busy or slow right now (429/5xx/timeout: skip this time, don't hide)
    try:
        with urllib.request.urlopen(req, timeout=25) as r:
            return r.status == 200
    except urllib.error.HTTPError as e:
        return False if e.code in (401, 402, 403, 404) else None
    except Exception:
        return None


def openrouter_options(limit):
    key = KEYS.get("OPENROUTER_API_KEY")
    if not key or limit <= 0:
        return []
    try:
        data = get_json("https://openrouter.ai/api/v1/models")["data"]
    except Exception:
        return []
    live = {m["id"]: (m.get("context_length") or 0, m.get("name") or m["id"]) for m in data
            if m["id"].endswith(":free") and "tools" in (m.get("supported_parameters") or [])}
    live = {k: v for k, v in live.items() if k not in OR_JUDGED_BLOCK}
    order = [m for m in OR_PREFERRED if m in live]
    order += sorted((m for m in live if m not in order), key=lambda m: -live[m][0])
    # Listed is not the same as usable: some free models answer 403 "only on
    # agentic harnesses" (approved apps only). Probe each candidate with a
    # one-token request and remember refusals for a day so the menu never
    # offers a model that will fail.
    blocked = _load_blocked()
    ok = []
    for m in order:
        if len(ok) >= limit:
            break
        if m in blocked:
            continue
        res = _probe_openrouter(m, key)
        if res:
            ok.append(m)
        elif res is False:
            blocked[m] = time.time()
    _save_blocked(blocked)
    order = ok
    return [{"label": f"{live[m][1].replace(' (free)', '')} (free, OpenRouter)", "title": live[m][1],
             "model": m, "backend": "http", "base": "https://openrouter.ai/api", "key": key,
             "ctx": live[m][0] or 131072} for m in order[:limit]]


def big_model_loaded():
    out = subprocess.run(["ps", "-axo", "rss=,command="], capture_output=True, text=True).stdout
    for line in out.splitlines():
        parts = line.split(None, 1)
        if len(parts) == 2 and parts[0].isdigit() and int(parts[0]) > 12 * 1048576 \
                and "ython" in parts[1].split()[0] and not re.search(r"SongForge|forge_|ace", parts[1]):
            return True
    return False


def local_options():
    if os.path.exists(os.path.join(HOME, ".config/free-api/no-local-models")) or big_model_loaded():
        return []
    opts = []
    gemma = os.path.join(HOME, ".cache/huggingface/hub/models--donedynamics--Qwen3.8-27B-heretic-VL-MLX-bf16/snapshots/71c53db66b6a7ad02b6fa29b618e9cb02e2bf43a")
    if os.path.isdir(gemma):
        opts.append({"label": "Gemma 4 31B on this Mac (local, pauses Song Forge)", "title": "Gemma 4",
                     "model": gemma, "backend": "mlx", "dialect": "prompted", "gb": "48", "local": True})
    qwen = glob.glob(os.path.join(HOME, ".cache/huggingface/hub/models--donedynamics--Qwen3.8-27B-heretic-VL-MLX-bf16"))
    if qwen:
        opts.append({"label": "Qwen 3.8 27B on this Mac (local, pauses Song Forge)", "title": "Qwen 3.8",
                     "model": "donedynamics/Qwen3.8-27B-heretic-VL-MLX-bf16", "backend": "mlx",
                     "dialect": "native", "gb": "48", "local": True})
    return opts


# ─── run ────────────────────────────────────────────────────────────────────

def main():
    cwd = os.getcwd()
    say("")
    tp = last_transcript(cwd)
    turns, total = carryover(tp) if tp else ([], 0)
    if tp:
        ago = int((time.time() - os.path.getmtime(tp)) / 60)
        when = f"{ago} min ago" if ago < 120 else f"{ago // 60} hours ago"
        say(f"  Picking up where you left off in {os.path.basename(cwd)}: "
            f"{total} messages, last active {when}.")
    else:
        say(f"  No earlier conversation in {os.path.basename(cwd)}, starting fresh.")
    say("")
    say(f"{C['dim']}  checking which models are live…{C['off']}")

    opts = []
    g = grok_option()
    if g:
        opts.append(g)
    loc = local_options()
    say(f"{C['dim']}  testing the free models (a second each)…{C['off']}")
    try:   # today's free-request count; costs nothing
        _k = KEYS.get("OPENROUTER_API_KEY")
        _q = get_json("https://openrouter.ai/api/v1/key", {"Authorization": "Bearer " + _k})["data"]["free_model_daily_requests"]
        say(f"{C['dim']}  {_q['limit'] - _q['used']} of {_q['limit']} free requests left today (resets 5 PM Pacific){C['off']}")
    except Exception:
        pass
    opts += openrouter_options(5 - len(opts) - min(len(loc), 2))
    opts += loc[: 5 - len(opts)]
    if not opts:
        say(f"  {C['red']}Nothing is live right now: no free OpenRouter model "
            f"listed, and no local model allowed here.{C['off']}")
        return 1

    say("")
    for i, o in enumerate(opts, 1):
        say(f"   {C['b']}{i}{C['off']}  {o['label']}")
    say("")
    try:
        pick = input("  Number (Enter = 1, q = quit): ").strip().lower()
    except (EOFError, KeyboardInterrupt):
        return 0
    if pick == "q":
        return 0
    try:
        o = opts[(int(pick) if pick else 1) - 1]
    except (ValueError, IndexError):
        say("  not one of the numbers.")
        return 1

    note = os.path.join(HOME, ".cache", "keepgoing-carryover.md")
    os.makedirs(os.path.dirname(note), exist_ok=True)
    with open(note, "w") as f:
        if turns:
            f.write("WHERE WE LEFT OFF\nThis is the conversation Matt was just having in this folder, "
                    "with you on the other side. Carry on from the last message as if there was no "
                    "break. Don't recap it to him.\n"
                    "Do ONLY what Matt's last message asked. Before editing, deleting, sending or "
                    "installing anything he did not ask for in that message, stop and ask him in one "
                    "plain sentence. Always answer in English.\n\n" + "\n\n".join(turns) + "\n")
    env = dict(os.environ, AGENT_TITLE=o["title"], AGENT_MODEL=o["model"], AGENT_BACKEND=o["backend"],
               AGENT_CARRYOVER=note if turns else "", PYTHONUNBUFFERED="1")
    if o["backend"] == "http":
        env.update(AGENT_BASE_URL=o["base"], AGENT_AUTH_TOKEN=o["key"], AGENT_CTX_LIMIT=str(o["ctx"]),
                   AGENT_LEASE_GB="0", AGENT_WHERE="over the network")
    else:
        env.update(AGENT_DIALECT=o["dialect"], AGENT_LEASE_GB=o["gb"], AGENT_LEASE_NAME="keepgoing-local")
    try:   # 10/20: a record of which model each handoff ran on
        os.makedirs(os.path.join(HOME, ".claude", "logs"), exist_ok=True)
        with open(os.path.join(HOME, ".claude", "logs", "keepgoing-picks.log"), "a") as lf:
            lf.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} cwd={cwd} model={o['model']} backend={o['backend']} "
                     f"carryover={'yes' if turns else 'no'}\n")
    except Exception:
        pass
    say(f"\n  Continuing on {o['title']}…\n")
    agent = [PY, os.path.join(HERE, "agent.py")] + sys.argv[1:]   # e.g. -p "..." for a one-shot
    if o.get("local"):
        # pause Song Forge for the length of the session, the way the launchers do
        lib = os.path.join(HERE, "..", "launchers", "lib", "local-common.sh")
        script = f'source "{lib}"; pause_songforge_while_running; "$@"'
        os.execvpe("bash", ["bash", "-c", script, "keepgoing"] + agent, env)
    os.execvpe(agent[0], agent, env)


if __name__ == "__main__":
    sys.exit(main() or 0)
