#!/usr/bin/env python3
"""Use Claude Code with a model server you already run (Ollama, omlx, LM Studio, vLLM...), on this
machine or another one on your network, instead of the model setup.sh installs.

  python3 bin/own-server.py setup [URL] [--model NAME] [--context N]   check the server and save it
  python3 bin/own-server.py run [claude args]                          start Claude Code on it
  python3 bin/own-server.py status                                     show what is saved
  python3 bin/own-server.py off                                        forget it, remove its launcher

The server has to speak the Anthropic Messages API (POST /v1/messages). If it needs a key, setup
asks for it, or reads it from CCL_SERVER_KEY.

Nothing here edits ~/.claude, ~/.claude.json or your shell files: the server address is only given
to the Claude Code that `run` starts, so plain `claude` always stays on your normal account.
"""
import argparse
import getpass
import json
import os
import shlex
import shutil
import sys
import urllib.error
import urllib.parse
import urllib.request

IS_MAC = sys.platform == "darwin"
MIN_CTX = 32768            # Claude Code's first request (system prompt + tools) needs about this much
DEFAULT_CTX = 200_000      # what keep going assumes when a server doesn't say
MARK = "claude-code-local own-server launcher"
SETUP_HINT = "python3 " + shlex.quote(os.path.abspath(__file__)) + " setup"


class ServerError(Exception):
    pass


def config_path():
    return os.path.join(os.path.expanduser("~"), ".config", "claude-code-local", "own-server.json")


def launcher_path():
    home = os.path.expanduser("~")
    if IS_MAC:
        return os.path.join(home, "Desktop", "Claude Own Server.command")
    return os.path.join(home, ".local", "bin", "claude-own")


def clean_url(raw):
    """What people paste -> the base URL Claude Code wants (it adds /v1/messages itself)."""
    url = (raw or "").strip()
    if "://" not in url:
        url = "http://" + url
    p = urllib.parse.urlsplit(url)
    try:
        ok = p.scheme in ("http", "https") and p.hostname and (p.port is None or p.port > 0)
    except ValueError:
        ok = False
    if not ok or p.username or p.query or p.fragment:
        raise ServerError(f"That doesn't look like a server address: {raw!r}. "
                          "Example: http://localhost:11434")
    path = p.path.rstrip("/")
    for tail in ("/v1/messages", "/v1/chat/completions", "/v1/models", "/v1"):
        if path.endswith(tail):
            path = path[:-len(tail)]
            break
    return f"{p.scheme}://{p.netloc}{path}"


def call(url, key="", body=None, timeout=10):
    headers = {"anthropic-version": "2023-06-01", "Authorization": f"Bearer {key or 'local'}"}
    data = None
    if body is not None:
        data = json.dumps(body).encode()
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def list_models(url, key=""):
    """[(name, context or 0)] from /v1/models. Raises ServerError if the server can't be reached
    or refuses the key; a server without that endpoint just gives an empty list."""
    try:
        data = call(url + "/v1/models", key)
    except urllib.error.HTTPError as e:
        if e.code in (401, 403):
            raise ServerError(f"{url} refused the key (HTTP {e.code}).")
        return []
    except ValueError:
        return []
    except OSError as e:
        raise ServerError(f"Can't reach {url} ({getattr(e, 'reason', e)}). Is the server running? If it "
                          "is on another machine, it also has to accept connections from the network.")
    out = []
    items = data.get("data") if isinstance(data, dict) else None
    for m in items if isinstance(items, list) else []:
        if isinstance(m, dict) and isinstance(m.get("id"), str):
            ctx = m.get("max_model_len")
            out.append((m["id"], ctx if isinstance(ctx, int) and ctx > 0 else 0))
    return out


def check_messages(url, model, key="", timeout=300):
    """One small real request with a tool, the way Claude Code talks. True if the model called it."""
    body = {"model": model, "max_tokens": 2048,
            "tools": [{"name": "get_time", "description": "Get the current time in a city.",
                       "input_schema": {"type": "object", "properties": {"city": {"type": "string"}},
                                        "required": ["city"]}}],
            "messages": [{"role": "user", "content": "Use the get_time tool for Paris."}]}
    try:
        reply = call(url + "/v1/messages", key, body, timeout)
    except urllib.error.HTTPError as e:
        detail = e.read(400).decode("utf-8", "replace").strip()
        if e.code in (401, 403):
            raise ServerError(f"{url} refused the key (HTTP {e.code}).")
        if e.code in (404, 405, 501) and "model" not in detail.lower():
            raise ServerError(f"{url} has no /v1/messages, so Claude Code can't talk to it directly. "
                              "Update the server (Ollama needs 0.14 or newer), or put a translator "
                              "such as claude-code-proxy in front of it.")
        raise ServerError(f"{url} answered HTTP {e.code}: {detail}")
    except ValueError:
        raise ServerError(f"{url}/v1/messages didn't answer with JSON.")
    except OSError as e:
        raise ServerError(f"No answer from {model} on {url} ({getattr(e, 'reason', e)}).")
    if not isinstance(reply, dict) or not isinstance(reply.get("content"), list):
        raise ServerError(f"{url}/v1/messages didn't answer in Anthropic's format.")
    return any(isinstance(b, dict) and b.get("type") == "tool_use" and b.get("name") == "get_time"
               for b in reply["content"])


def ollama_context(url, model, key=""):
    """The context Ollama really loaded this model with (0 if this isn't Ollama)."""
    try:
        for m in call(url + "/api/ps", key).get("models") or []:
            if model in (m.get("name"), m.get("model")) or m.get("name") == model + ":latest":
                return int(m.get("context_length") or 0)
    except (OSError, ValueError, TypeError, AttributeError):
        pass
    return 0


def load():
    try:
        with open(config_path()) as f:
            cfg = json.load(f)
    except (OSError, ValueError):
        return None
    return cfg if isinstance(cfg, dict) and cfg.get("url") and cfg.get("model") else None


def save(cfg):
    path = config_path()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.{os.getpid()}.tmp"
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)  # it may hold a key
    with os.fdopen(fd, "w") as f:
        json.dump(cfg, f, indent=2)
        f.write("\n")
    os.replace(tmp, path)


def is_our_launcher(path):
    try:
        with open(path, errors="replace") as f:
            return MARK in f.read(500)
    except OSError:
        return False


def write_launcher():
    path = launcher_path()
    if os.path.lexists(path) and not is_our_launcher(path):
        print(f"  {path} already exists and isn't ours, so it was left alone.")
        return None
    os.makedirs(os.path.dirname(path), exist_ok=True)
    py = "/usr/bin/env python3"
    with open(path, "w") as f:
        f.write(f"#!/bin/bash\n# {MARK}\nexec {py} {shlex.quote(os.path.abspath(__file__))} run \"$@\"\n")
    os.chmod(path, 0o755)
    return path


def pick_model(models):
    names = [n for n, _ in models]
    if len(names) == 1:
        return names[0]
    if not sys.stdin.isatty():
        raise ServerError("Which model? Add --model NAME" + (": " + ", ".join(names) if names else "."))
    if not names:
        return input("  The server doesn't list its models. Model name: ").strip()
    print("\n  Models on that server:")
    for i, n in enumerate(names, 1):
        print(f"    {i}) {n}")
    while True:
        a = input("  Which one? ").strip()
        if a in names:
            return a
        if a.isdigit() and 1 <= int(a) <= len(names):
            return names[int(a) - 1]


def cmd_setup(a):
    raw = a.url
    if not raw:
        if not sys.stdin.isatty():
            raise ServerError("Which server? Give its address, e.g. setup http://localhost:11434")
        raw = input("  Server address [http://localhost:11434]: ").strip() or "http://localhost:11434"
    url = clean_url(raw)
    key = os.environ.get("CCL_SERVER_KEY", "")
    try:
        models = list_models(url, key)
    except ServerError as e:
        if "refused the key" not in str(e) or not sys.stdin.isatty():
            raise
        key = getpass.getpass("  This server wants an API key: ").strip()
        models = list_models(url, key)
    model = a.model or pick_model(models)
    if not model:
        raise ServerError("No model name given.")
    print(f"  Testing {model} on {url} (loading it can take a few minutes) ...", flush=True)
    tools = check_messages(url, model, key)
    ctx = a.context or dict(models).get(model) or ollama_context(url, model, key)

    save({"url": url, "model": model, "key": key, "context": ctx})
    launcher = write_launcher()
    print(f"\n  ✓ Claude Code can use {model} on {url}")
    if not tools:
        print("  ! The model answered but didn't call the test tool. Claude Code needs tool calls to\n"
              "    read and edit files, so a different model may work better.")
    if not ctx:
        print(f"  · The server doesn't say how much context it gives the model. Claude Code will assume\n"
              f"    {DEFAULT_CTX}; if yours is smaller, run setup again with --context N.")
    elif ctx < MIN_CTX:
        print(f"  ! Its context is only {ctx} tokens and Claude Code needs {MIN_CTX} or more, so replies\n"
              "    will be empty or confused. Raise it on the server (Ollama: restart it with\n"
              "    OLLAMA_CONTEXT_LENGTH=65536), then run setup again.")
    if launcher:
        print(f"  Start it:    {launcher}")
    print("  Switch back: just type claude. Your normal Claude was not changed.")
    print(f"  Remove it:   python3 {shlex.quote(os.path.abspath(__file__))} off")
    return 0


def claude_env(cfg, environ=None):
    env = dict(os.environ if environ is None else environ)
    # Anything here would win over, or fight with, the server we were asked to use.
    for k in ("ANTHROPIC_API_KEY", "ANTHROPIC_CUSTOM_HEADERS", "CLAUDE_CODE_SUBAGENT_MODEL",
              "CLAUDE_CODE_USE_BEDROCK", "CLAUDE_CODE_USE_VERTEX", "CLAUDE_CODE_USE_FOUNDRY"):
        env.pop(k, None)
    env["ANTHROPIC_BASE_URL"] = cfg["url"]
    env["ANTHROPIC_AUTH_TOKEN"] = cfg.get("key") or "local"
    for k in ("ANTHROPIC_MODEL", "ANTHROPIC_DEFAULT_HAIKU_MODEL", "ANTHROPIC_DEFAULT_SONNET_MODEL",
              "ANTHROPIC_DEFAULT_OPUS_MODEL"):
        env[k] = cfg["model"]
    env["CLAUDE_CODE_MAX_CONTEXT_TOKENS"] = str(cfg.get("context") or DEFAULT_CTX)
    env.setdefault("API_TIMEOUT_MS", "600000")
    env.update({"CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1", "DISABLE_AUTOUPDATER": "1",
                "CLAUDE_CODE_DISABLE_OFFICIAL_MARKETPLACE_AUTOINSTALL": "1"})
    return env


def settings_override():
    """The ANTHROPIC_ settings in ~/.claude/settings.json "env", which beat the environment."""
    base = os.environ.get("CLAUDE_CONFIG_DIR") or os.path.join(os.path.expanduser("~"), ".claude")
    try:
        with open(os.path.join(base, "settings.json")) as f:
            env = json.load(f).get("env")
    except (OSError, ValueError, AttributeError):
        return []
    return sorted(k for k in env if k.startswith("ANTHROPIC_")) if isinstance(env, dict) else []


def find_claude():
    home = os.path.expanduser("~")
    for c in (shutil.which("claude"), home + "/.local/bin/claude", home + "/.claude/local/claude",
              "/opt/homebrew/bin/claude", "/usr/local/bin/claude"):
        if c and os.access(c, os.X_OK):
            return c
    raise ServerError("Claude Code isn't installed. Get it with: "
                      "curl -fsSL https://claude.ai/install.sh | bash")


def cmd_run(args):
    cfg = load()
    if not cfg:
        raise ServerError(f"No server saved yet. Run: {SETUP_HINT}")
    clash = settings_override()
    if clash:
        raise ServerError(f"~/.claude/settings.json sets {', '.join(clash)}, which would override your "
                          "server. Take that out of its \"env\" block, then try again.")
    claude = find_claude()
    list_models(cfg["url"], cfg.get("key", ""))  # a clear message now beats Claude Code retrying
    if 0 < (cfg.get("context") or 0) < MIN_CTX:
        print(f"  ! This server's context was {cfg['context']} tokens at setup; Claude Code needs "
              f"{MIN_CTX} or more.")
    print(f"\n  Claude Code on {cfg['model']} at {cfg['url']}\n", flush=True)
    os.execve(claude, [claude, "--model", cfg["model"]] + args, claude_env(cfg))


def cmd_status():
    cfg = load()
    if not cfg:
        print("No server of your own is set up.")
        return 1
    print(f"Server:  {cfg['url']}\nModel:   {cfg['model']}\nContext: {cfg.get('context') or 'not reported'}"
          f"\nKey:     {'saved' if cfg.get('key') else 'none'}")
    return 0


def cmd_off():
    gone = []
    if os.path.exists(config_path()):
        os.remove(config_path())
        gone.append(config_path())
    if is_our_launcher(launcher_path()):
        os.remove(launcher_path())
        gone.append(launcher_path())
    for g in gone:
        print(f"✓ Removed {g}")
    if not gone:
        print("· No server of your own was set up")
    return 0


def main(argv):
    if argv[:1] == ["run"]:   # everything after run belongs to claude
        return cmd_run(argv[1:])
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("setup")
    s.add_argument("url", nargs="?")
    s.add_argument("--model")
    s.add_argument("--context", type=int, default=0)
    for name in ("run", "status", "off"):
        sub.add_parser(name)
    a = ap.parse_args(argv)
    return {"setup": lambda: cmd_setup(a), "status": cmd_status, "off": cmd_off}[a.cmd]()


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except ServerError as e:
        sys.exit(f"✗ {e}")
    except (KeyboardInterrupt, EOFError):
        sys.exit("\nStopped. Nothing was changed.")
