#!/usr/bin/env python3
"""Start the agent engine with a preset, from any machine (written for the Windows PC, 2026-10-16).

    python launch.py <preset> [agent args...]

Keys are read here from the machine's own key file and handed over in the environment, never on a
command line. The Grok preset was removed for good 10/21 (Matt: "waste of money"); never re-add it.
"""
import os, re, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
WIN = os.name == "nt"
KEYFILES = [os.path.join(os.environ.get("APPDATA", ""), "ineedhemp", "secrets", "ineedhemp-website.env"),
            os.path.expanduser("~/Desktop/PROJECTS/ineedhemp website/.env"),
            os.path.expanduser("~/.config/free-api/keys.env")]


def keys():
    vals = {}
    for f in KEYFILES:
        try:
            for line in open(f, encoding="utf-8-sig"):
                m = re.match(r"\s*(?:export\s+)?([A-Z0-9_]+)\s*=\s*(.*)\s*$", line)
                if m and m.group(1) not in vals:
                    vals[m.group(1)] = m.group(2).strip().strip('"').strip("'")
        except OSError:
            pass
    return vals


PRESETS = {}

if __name__ == "__main__":
    name = sys.argv[1] if len(sys.argv) > 1 else ""
    if name not in PRESETS:
        sys.exit(f"  no preset {name!r} (Grok was removed for good 10/21)")
    # UTF-8 mode: Windows otherwise reads files as cp1252 and the memory files break (2026-10-16)
    env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8", PYTHONUTF8="1", **PRESETS[name](keys()))
    if not env.get("AGENT_AUTH_TOKEN"):
        sys.exit(f"  no key for {name} in this machine's key file")
    home = os.path.expanduser("~/OneDrive/Desktop/ineedhemp website" if WIN else "~/Desktop/PROJECTS/ineedhemp website")
    if os.path.isdir(home):
        os.chdir(home)
    sys.exit(subprocess.call([sys.executable, os.path.join(HERE, "agent.py")] + sys.argv[2:], env=env))
