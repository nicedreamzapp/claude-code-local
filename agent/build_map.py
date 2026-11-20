#!/usr/bin/env python3
"""build_map.py: write agent/system-map.md, the map of Matt's system, from the LIVE sources.

Added 2026-10-24. Claude Code sessions get the project CLAUDE.md router, rules/*.md, the
memory index and a picture of where everything lives; the free cloud model and the local
models on agent.py did not, so they said things like "that comes from OpenRouter's launcher,
point me at it". agent.py calls load() at every start, so the map is always rebuilt from:

  ~/Desktop/PROJECTS/ineedhemp website/CLAUDE.md   (always-on rules, router table)
  ~/Desktop/PROJECTS/ineedhemp website/rules/*.md   (listed with absolute paths)
  ~/.claude/projects/<ineedhemp>/memory/MEMORY.md   (memory index, absolute paths)
  the real machine                                  ("where things live", only what exists)

Plain code, no model call, well under a second. It must never break a launch: any error
falls back to the last good map on disk, else to nothing.

  python3 build_map.py            rebuild both maps, print their sizes
  python3 build_map.py --short    print the short map (for small-context local models)
"""
import os
import re
import socket
import subprocess
import sys
from pathlib import Path

HOME = Path.home()
HERE = Path(__file__).resolve().parent
OUT = HERE / "system-map.md"
OUT_SHORT = HERE / "system-map-short.md"
PROJECT = HOME / "Desktop/PROJECTS/ineedhemp website"
LOCAL_AI = HOME / "Desktop/PROJECTS/Local AI Setup"
MEMDIR = HOME / ".claude/projects" / (str(PROJECT).replace("/", "-").replace(" ", "-")) / "memory"
HQ_REPO = next((p for p in (HOME / "Documents/divine-tribe-hq", HOME / "Desktop/PROJECTS/divine-tribe-hq")
                if p.exists()), HOME / "Documents/divine-tribe-hq")   # mini / M5
SHORT_CTX = 32768          # contexts at or below this get the short map


def _machine():
    try:
        n = subprocess.run(["scutil", "--get", "ComputerName"], capture_output=True,
                           text=True, timeout=3).stdout.lower()
    except Exception:
        n = socket.gethostname().lower()
    if "mini" in n:
        return "mini"
    if os.name == "nt":
        return "pc"
    return "m5"


def _tidy(s):
    """Say it to HQ, not to Claude, and drop the dated quotes that only cost tokens."""
    s = re.sub(r"\s*\((?:Matt )?\d{1,2}/\d{1,2}[^()]*\)", "", s)
    s = re.sub(r'\s*Matt \d{1,2}/\d{1,2}: "[^"]*"\.?', "", s)
    s = re.sub(r"\s*\(added \d{4}-\d{2}-\d{2}[^)]*\)", "", s)
    s = s.replace("Claude Code sessions", "HQ sessions").replace("Claude Code", "HQ")
    s = re.sub(r"\bClaude\b", "HQ", s)
    s = s.replace("**", "")
    return s.strip()


def _section(text, title_re):
    """Lines of the '## ' section whose title matches, up to the next '## ' or '---'."""
    out, on = [], False
    for ln in text.splitlines():
        if ln.startswith("## "):
            if on:
                break
            on = bool(re.search(title_re, ln, re.I))
            continue
        if on and ln.strip() == "---":
            break
        if on:
            out.append(ln)
    return out


def _bullets(lines, drop=("AskUserQuestion",), first_sentence=False):
    """Join wrapped bullet lines; one string per bullet."""
    items, cur = [], None
    for ln in lines:
        if ln.lstrip().startswith("- "):
            if cur:
                items.append(cur)
            cur = ln.strip()[2:]
        elif cur is not None and ln.strip():
            cur += " " + ln.strip()
        elif cur is not None:
            items.append(cur)
            cur = None
    if cur:
        items.append(cur)
    keep = []
    for b in items:
        if any(d in b for d in drop):
            continue
        b = _tidy(b)
        if first_sentence:
            m = re.match(r"(.+?[.!?])(\s|$)", b)
            b = m.group(1) if m else b
        keep.append("- " + b)
    return keep


def _rules_table(claude_md):
    rows = []
    for ln in claude_md.splitlines():
        m = re.match(r"\|\s*`(rules/[\w.-]+\.md)`\s*\|\s*(.+?)\s*\|\s*$", ln)
        if m:
            rows.append(f"- {PROJECT / m.group(1)} : {m.group(2)}")
    if not rows:  # router format changed: list the folder instead
        rows = [f"- {p}" for p in sorted((PROJECT / "rules").glob("*.md"))]
    return rows


def _memory_index(short=False):
    idx = MEMDIR / "MEMORY.md"
    text = idx.read_text(errors="replace")
    out, topics, sect = [], [], None
    for ln in text.splitlines():
        if ln.startswith("## "):
            sect = None
            if not short and "Topic clusters" not in ln and "Filing" not in ln:
                sect = [ln[3:].strip(), []]
                out.append(sect)
            continue
        t = re.match(r"\|\s*\[(topics/[\w.-]+\.md)\]\([^)]*\)\s*\|\s*(.+?)\s*\|", ln)
        if t:
            topics.append(f"- {t.group(1)} : {t.group(2)}")
            continue
        if short or not ln.startswith("- ["):
            continue
        files = re.findall(r"\]\(([^)]+\.md)\)", ln)
        if files:
            if sect is None:
                sect = ["More", []]
                out.append(sect)
            sect[1] += files
    # file names only: they already say what's inside, and the full index would not fit a
    # small model. MemorySearch finds by meaning; Read opens one.
    out = [f"{name}: {', '.join(files)}" for name, files in out if files]
    return topics, out


def _where(machine):
    """Hand-written map of the machines, keeping only lines whose path exists here."""
    L = []

    def add(path, what):
        p = Path(os.path.expanduser(str(path)))
        if p.exists():
            L.append(f"- {p} : {what}")

    launchers = LOCAL_AI / "launchers"
    L.append(f"This machine: the {'Mac mini (always on, home)' if machine == 'mini' else 'M5 laptop' if machine == 'm5' else 'shop PC'}.")
    add(launchers, "the double-click launchers for every model on this engine; each one prints its own startup banner (the echo lines at the top) and then execs agent.py")
    for f in sorted(launchers.glob("*.command")):
        add(f, {
            "Divine Tribe HQ Free.command": "HQ Cloud: the free OpenRouter model. Its banner = this file's echo lines + pick_free_model.py's report",
            "Gemma 4 Chat.command": "Gemma 4 31B, local MLX, runs agent.py with tools",
            "SuperGemma.command": "SuperGemma 12B, local MLX, runs agent/chat.py (plain chat)",
            "Browser Agent.command": "Gemma browser agent (~/.local/browser-agent/agent.py)",
            "Grok.command": "retired 10/21, launches nothing",
        }.get(f.name, "launcher"))
    add(launchers / "lib", "helpers the launchers source (Song Forge pause on the mini)")
    add(HOME / ".config/free-api", "HQ Cloud config. keys.env holds the OpenRouter key (never print it); pick_free_model.py picks the best free model at launch; free_model_state.json caches the pick + context size; judged.json = model scores")
    a = LOCAL_AI / "agent"
    add(a / "agent.py", "THIS engine: tools (Bash/Read/Write/Edit/Glob/Grep), system prompt (build_system), REPL, banner (BANNER constant), MLX + HTTP backends")
    add(a / "hq_tools.py", "the HQ toolbox: browser, email, orders, memory, shipping, machines, FindOnComputer, CodeMap")
    add(a / "house.md", "how you work for Matt (loaded into your prompt)")
    add(a / "hq-rules.md", "the HQ rulebook (loaded into your prompt)")
    add(a / "build_map.py", "builds this map (system-map.md) at every start from the live files")
    add(a / "keepgoing.py", "hands a live conversation over to another model")
    add(a / "watchdog.py", "model watchdog (tests the handoff models); repo copy in divine-tribe-hq shared/agent")
    add(a / "chat_store.py", "saved chat sessions")
    if machine == "mini":
        add(HOME / "Scripts/tribe-dock", "Moonstone dock on THIS machine (server.js, config.json = launchers + peers, update.log). Live copy: never hand-edit it")
    add(HOME / "Desktop/PROJECTS/tribe-dock", "Moonstone dock on the M5 (live copy, never hand-edit)")
    L.append(f"- Moonstone dock folders: M5 ~/Desktop/PROJECTS/tribe-dock, mini ~/Scripts/tribe-dock, PC %APPDATA%\\ineedhemp\\tribe-dock.")
    add(HQ_REPO, "divine-tribe-hq, the source repo for Moonstone, hooks, rules and plans (git)")
    add(HQ_REPO / "shared/moonstone", "Moonstone SOURCE. Edit here, commit, push: updater.js deploys to M5, mini and PC within minutes. Never patch a dock folder")
    add(HQ_REPO / "shared/master-claude.md", "source of the project CLAUDE.md (edit this, not the live copy)")
    add(HQ_REPO / "shared/rules", "source of the rules/*.md files")
    add(HQ_REPO / "shared/hooks", "prompt hooks (other live chats, ledger) installed on every machine")
    add(HQ_REPO / "plans", "build plans and designs")
    add(HQ_REPO / "daily-log", "daily logs of what was done")
    add(PROJECT, "the business folder: .env (all API keys, never print), scripts/, wordpress/, content/")
    add(HOME / "Scripts", "Matt's helper scripts (fia_m5.py, broker_client.py, browser-agent/broker)")
    add(HOME / ".local/bin", "commands on PATH: chat-send, hq-log, speak, phone, keepgoing, mini-status, reply-customer")
    add(HOME / ".local/bin/chat-send", "tell another Moonstone chat something: chat-send <id> \"msg\" (also: list, inbox, whoami)")
    add(HOME / ".local/bin/hq-log", "the HQ ledger: hq-log search \"<term>\" = what was already done (or the Ledger tool)")
    add(HOME / ".local/bin/mini", "run a command on the mini from the M5: mini -t 30 'cmd'")
    add(MEMDIR, "Matt's memory: MEMORY.md index + topics/*.md + one file per fact")
    add(HOME / ".claude/CLAUDE.md", "Matt's global rules for every session")
    L.append("- Other machines: MiniRun / M5Run / PcRun / VpsRun tools; VPS is `ssh vps` (root@5.252.55.128, tiny box).")
    L.append("- Moonstone peers: config.json \"peers\"; GET http://127.0.0.1:18897/api/version = M5 dock, 18896 mini, 18898 PC.")
    return L


def build(short=False):
    claude_md = (PROJECT / "CLAUDE.md").read_text(errors="replace")
    machine = _machine()
    P = []
    P.append("SYSTEM MAP (built from the live files at startup; this is the same map Matt's Claude sessions get)")
    P.append("")
    P.append("You built and run this system. Never tell Matt you can't find or access something on his machines, "
             "and never ask him to point you at a file: search with your tools first (Grep, Glob, Read, Bash "
             "`find ~ -name ...`, FindOnComputer, MemorySearch). Every path below is real on this machine.")
    P.append("")
    P.append("BEFORE YOU ACT, READ THE MATCHING RULE FILE IN FULL with Read (never grep it for a keyword; a grep once missed a hard rule):")
    P += _rules_table(claude_md)
    P.append(f"Matt's global rules: {HOME / '.claude/CLAUDE.md'}")
    P.append("")
    P.append("ALWAYS-ON HARD RULES (from the project CLAUDE.md):")
    P += _bullets(_section(claude_md, r"Always-on hard rules"), first_sentence=short)
    if not short:
        P.append("")
        P.append("HOW MATT WORKS WITH YOU:")
        P += _bullets(_section(claude_md, r"HOW WE WORK TOGETHER"))
    P.append("")
    P.append("WHERE THINGS LIVE:")
    P += _where(machine)
    P.append("")
    topics, index = _memory_index(short)
    P.append(f"MEMORY (folder {MEMDIR}; read a file with Read on that folder + the name, or MemoryRead). "
             "Read the matching topics file in full before acting on that topic:")
    P += topics
    if index:
        P.append("Memory index by section (file names; each is one fact or rule):")
        P += index
    return "\n".join(P) + "\n"


def _write(path, text):
    tmp = path.with_suffix(".md.tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def load(ctx_limit=None):
    """The map for this launch. Rebuild from live files; on any error use the last good one."""
    try:
        short = bool(ctx_limit) and int(ctx_limit) <= SHORT_CTX
    except (TypeError, ValueError):
        short = False
    # 11/15: a launcher can ask for the short map on a big-context model too (Qwen 3.8: every
    # extra 1k tokens of start-up text is ~1.3 s on every full re-read)
    if os.environ.get("AGENT_MAP") == "short":
        short = True
    target = OUT_SHORT if short else OUT
    try:
        text = build(short=short)
        if len(text) > 800:          # a gutted source must not overwrite a good map
            _write(target, text)
            return text
    except Exception:
        pass
    try:
        return target.read_text()
    except Exception:
        return ""


if __name__ == "__main__":
    if "--short" in sys.argv:
        sys.stdout.write(load(ctx_limit=SHORT_CTX))
        sys.exit(0)
    for short, path in ((False, OUT), (True, OUT_SHORT)):
        text = load(ctx_limit=SHORT_CTX if short else None)
        print(f"{path.name}: {len(text.encode())} bytes, {text.count(chr(10))} lines")
