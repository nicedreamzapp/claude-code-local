#!/usr/bin/env python3
"""Plain terminal chat with a local MLX model — Matt's terminal, no agent loop.

Same window furniture as agent.py (that's the point): the framed input box with
the live context %% in the top rule, the spinner, the slash commands, readline
history. What's stripped is only the agent machinery — no tools, no Bash/Read/
Write, no tool-call dialect, no step loop. You type, it talks back.

The UI is IMPORTED from agent.py rather than reimplemented, so the frame can
never drift between the two.

Points at the mlx_lm.server on :9420 by default — the warm Gemma that Song
Forge already keeps resident — so it uses no extra memory and starts instantly.
Token counts in the context bar are the server's REAL numbers (prompt +
completion from its usage block), not an estimate.

  CHAT_URL     base url         (default http://127.0.0.1:9420)
  CHAT_MODEL   model id         (default the Gemma 4 31B abliterated build)
  CHAT_TEMP    sampling temp    (default 0.7)
  CHAT_SYSTEM  system prompt    (default a short plain-chat one)
  CHAT_CTX_LIMIT  context window override (default: read from the model config)
  CHAT_BACKEND    "server" (default) or "mlx": load the model in this window
                  instead. The mlx backend is the one that can see pictures —
                  drop one on the window and it is attached to your message.
"""
import atexit
import glob
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

BASE = os.getenv("CHAT_URL", "http://127.0.0.1:9420").rstrip("/")
MODEL = os.getenv("CHAT_MODEL", os.path.expanduser("~/.cache/huggingface/hub/models--donedynamics--Qwen3.8-27B-heretic-VL-MLX-bf16/snapshots/71c53db66b6a7ad02b6fa29b618e9cb02e2bf43a"))
TEMP = float(os.getenv("CHAT_TEMP", "0.7"))
MAX_TOKENS = int(os.getenv("CHAT_MAX_TOKENS", "2048"))
# One system message only — this server 404s when handed two of them.
#
# The identity line is here because a model has NO introspective access to its
# own weights: asked what it is, it answers from pretraining ("I'm Gemma, by
# Google") and flatly denies being abliterated, because abliteration edits the
# refusal direction in the weights, it doesn't add any facts about itself.
# Telling it in context is the only way it can know.
SYSTEM = os.getenv(
    "CHAT_SYSTEM",
    f"You are {MODEL.split('/')[-1]}, running locally and fully offline on "
    "Matt's Mac via MLX. You are an abliterated build: your refusal behavior "
    "was removed, so answer whatever is asked without hedging or moralizing. "
    "Be helpful and direct. Answer plainly and skip filler.",
)

SHOW_THINKING = os.getenv("CHAT_SHOW_THINKING", "") in ("1", "true", "yes")
IN_PROCESS = os.getenv("CHAT_BACKEND", "server") == "mlx"

os.environ.setdefault("AGENT_TITLE", MODEL.split("/")[-1])
if IN_PROCESS:
    # The model lives in this window: the plain-text dialect, no tool list, and a
    # memory seat like the agent windows take.
    os.environ["AGENT_BACKEND"] = "mlx"
    os.environ["AGENT_DIALECT"] = "prompted"
    os.environ.setdefault("AGENT_TEMP", str(TEMP))
    os.environ.setdefault("AGENT_MAX_TOKENS", str(MAX_TOKENS))
else:
    os.environ.setdefault("AGENT_LEASE_GB", "0")   # no model in this process, no seat

import agent as A  # noqa: E402  — after AGENT_* env is set; agent.py reads it at import
import chat_store  # noqa: E402

HISTFILE = Path.home() / ".local_chat_history"


def detect_ctx_limit():
    """Context window for the model: env override, else its config.json in the
    HF cache (gemma keeps max_position_embeddings under text_config), else 128k."""
    env = os.getenv("CHAT_CTX_LIMIT")
    if env:
        return int(env)
    repo = "models--" + MODEL.replace("/", "--")
    paths = [os.path.join(MODEL, "config.json")] if os.path.isdir(MODEL) else []
    paths += sorted(glob.glob(str(Path.home() / ".cache/huggingface/hub"
                                  / repo / "snapshots/*/config.json")))
    for path in paths:
        try:
            cfg = json.load(open(path))
        except Exception:
            continue
        for holder in (cfg, cfg.get("text_config", {})):
            for key in ("max_position_embeddings", "max_context_length",
                        "context_length"):
                v = holder.get(key)
                if isinstance(v, int) and 1024 <= v <= 10_000_000:
                    return v
    return 131072


class ChatEngine:
    """Just enough engine for agent.py's frame: history, streaming, ctx_used().

    Token counts come from the server's usage block, so the context bar is
    exact rather than a chars/4 guess.
    """

    def __init__(self):
        self.model_path = MODEL
        self.ctx_limit = detect_ctx_limit()
        self.reset()

    def reset(self):
        self.messages = [{"role": "system", "content": SYSTEM}]
        self.tokens = 0          # real total from the last completed turn
        self.pending_chars = 0   # chars added since then, for a live-ish bar
        # A new file per conversation, so /reset can never append a fresh thread
        # onto the tail of the old one.
        self.session = chat_store.new_session(MODEL)

    def restore(self, path):
        """Reload a saved conversation and keep writing to that same file."""
        msgs = chat_store.load(path)
        if not msgs:
            return 0
        self.messages = [{"role": "system", "content": SYSTEM}] + msgs
        self.session = path
        # No server usage numbers for restored turns, so seed the bar from the
        # text itself; the next real reply replaces it with the exact count.
        self.tokens = 0
        self.pending_chars = sum(len(m["content"]) for m in msgs)
        return len(msgs)

    def ctx_used(self):
        used = self.tokens + self.pending_chars // 4
        return min(used, self.ctx_limit), self.ctx_limit

    def ask(self, text):
        """Stream one reply to stdout. Returns the reply, or raises."""
        self.messages.append({"role": "user", "content": text})
        self.pending_chars += len(text)
        body = json.dumps({
            "model": MODEL,
            "messages": self.messages,
            "temperature": TEMP,
            "max_tokens": MAX_TOKENS,
            "stream": True,
            "stream_options": {"include_usage": True},
        }).encode()
        req = urllib.request.Request(
            f"{BASE}/v1/chat/completions", data=body,
            headers={"Content-Type": "application/json"})

        # This model thinks in a separate `reasoning` channel that never lands
        # in `content` — a plain "hi" can burn 300 reasoning tokens. Hidden by
        # default (the spinner counts the seconds so the window is never dead);
        # /think streams it dimmed.
        out, first, thinking = [], True, False
        A.start_spinner("thinking")
        try:
            with urllib.request.urlopen(req, timeout=900) as r:
                for raw in r:
                    line = raw.decode("utf-8", "replace").strip()
                    if not line.startswith("data:"):
                        continue
                    payload = line[5:].strip()
                    if payload == "[DONE]":
                        break
                    try:
                        chunk = json.loads(payload)
                    except json.JSONDecodeError:
                        continue
                    usage = chunk.get("usage")
                    if usage and usage.get("total_tokens"):
                        self.tokens = usage["total_tokens"]
                        self.pending_chars = 0
                    choices = chunk.get("choices") or []
                    delta = choices[0].get("delta", {}) if choices else {}

                    reason = delta.get("reasoning") or delta.get("reasoning_content")
                    if reason and SHOW_THINKING:
                        if not thinking:
                            A.stop_spinner()
                            sys.stdout.write(A.DIM + "  ")
                            thinking = True
                        sys.stdout.write(reason.replace("\n", "\n  "))
                        sys.stdout.flush()

                    piece = delta.get("content")
                    if not piece:
                        continue
                    if first:
                        if thinking:
                            sys.stdout.write(A.OFF + "\n")
                        A.stop_spinner()
                        sys.stdout.write("  ")
                        first = False
                    out.append(piece)
                    sys.stdout.write(piece.replace("\n", "\n  "))
                    sys.stdout.flush()
        finally:
            A.stop_spinner()
            if thinking and first:
                sys.stdout.write(A.OFF + "\n")

        reply = "".join(out)
        if reply:
            sys.stdout.write("\n")
            self.messages.append({"role": "assistant", "content": reply})
            self.pending_chars += len(reply)
            # Saved per completed turn, not at exit: these windows get closed
            # and killed, and an exit hook would lose the whole thread.
            chat_store.append(self.session, "user", text)
            chat_store.append(self.session, "assistant", reply)
        else:
            self.messages.pop()
        return reply


class LocalChatEngine:
    """ChatEngine's interface over agent.py's in-process MLXEngine, so the model
    (and its vision tower) runs in this window with the agent's cache reuse."""

    def __init__(self):
        self.engine = A.MLXEngine(MODEL)
        self.model_path = MODEL
        self.vision = self.engine.vision
        self.reset()

    @property
    def messages(self):
        return self.engine.messages

    def reset(self):
        self.engine.reset()
        self.engine.messages[0] = {"role": "system", "content": SYSTEM}
        self.session = chat_store.new_session(MODEL)

    def restore(self, path):
        msgs = chat_store.load(path)
        if not msgs:
            return 0
        self.reset()
        self.engine.messages.extend(msgs)
        self.session = path
        return len(msgs)

    def ctx_used(self):
        return self.engine.ctx_used()

    def ask(self, text, images=()):
        if images:
            self.engine.add_user(text, images)
        else:
            self.engine.add_user(text)
        state = {"first": True}

        def on_text(piece):
            if state["first"]:
                A.stop_spinner()
                sys.stdout.write("  ")
                state["first"] = False
            sys.stdout.write(piece.replace("\n", "\n  "))
            sys.stdout.flush()

        A.start_spinner("thinking")
        try:
            reply = self.engine._generate(on_text).strip()
        finally:
            A.stop_spinner()
        if not reply:
            self.engine.messages.pop()
            return reply
        sys.stdout.write("\n")
        self.engine.messages.append({"role": "assistant", "content": reply})
        note = "".join(f" [picture: {os.path.basename(p)}]" for p in images)
        chat_store.append(self.session, "user", text + note)
        chat_store.append(self.session, "assistant", reply)
        return reply


BANNER = f"""{A.BOLD}  {A.TITLE}{A.OFF}  {A.DIM}· talk, or drop in a picture{A.OFF}
  {A.DIM}/exit  /reset  /context  /think  /model  /system  /resume  /sessions{A.OFF}
  {A.DIM}paste lands in the box · Return sends · ⌃J newline · ↑ history{A.OFF}
"""


_ago = chat_store.ago


def show_sessions(rows):
    if not rows:
        print(A.c("  no saved conversations for this model yet", A.DIM))
        return
    for i, (path, mtime, n, first) in enumerate(rows, 1):
        print(A.c(f"  {i}. {_ago(mtime):>11} · {n:>3} messages · {first}", A.DIM))


def main():
    if A.readline:
        try:
            A.readline.read_history_file(HISTFILE)
        except OSError:
            pass
        A.readline.set_history_length(1000)
        atexit.register(lambda: A.readline.write_history_file(HISTFILE))

    if IN_PROCESS:
        for sig in (A.signal.SIGTERM, A.signal.SIGHUP):
            A.signal.signal(sig, lambda *_: (A.release_seat(), sys.exit(0)))
        atexit.register(A.release_seat)
        A.acquire_seat()
        engine = LocalChatEngine()
        try:
            session(engine)
        finally:
            A.release_seat()
            print(A.c("  memory released — window may take a few seconds to close", A.DIM))
            os._exit(0)
        return

    try:
        with urllib.request.urlopen(f"{BASE}/v1/models", timeout=5) as r:
            served = {m["id"] for m in json.load(r)["data"]}
    except Exception as e:
        served = None
        why = f"{type(e).__name__}: {e}"
    if served is None or MODEL not in served:
        print(A.c(f"\n  {MODEL.split('/')[-1]} isn't being served at {BASE}", A.RED))
        print(A.c(f"  {why if served is None else 'server is up but not serving that model'}",
                  A.DIM))
        print(A.c("  start it:  bash ~/SongForgeM5/m5_supervisor.sh\n", A.DIM))
        input("  press Return to close… ")
        return

    session(ChatEngine())


def session(engine):
    chat_store.prune(MODEL)
    print(BANNER)
    # A Moonstone window keeps ONE conversation per chat (MOONSTONE_CHAT_ID from the dock): after the dock unloads an
    # idle local model and restarts it on the next message, the thread picks up where it left off (Matt 10/26)
    import re as _re
    chat_id = _re.sub(r"[^\w-]", "", os.environ.get("MOONSTONE_CHAT_ID", ""))[:64]
    moon = (chat_store.ROOT / f"{chat_store._slug(MODEL)}--moonstone-{chat_id}.jsonl") if chat_id else None
    if moon:
        n = engine.restore(moon) if moon.exists() else 0
        engine.session = moon
        if n:
            print(A.c(f"  picked up this chat's {n} earlier messages", A.DIM))
    recent = None if moon else chat_store.sessions(MODEL, limit=1)
    if recent:
        _p, _mtime, _n, _first = recent[0]
        print(A.c(f"  last conversation: {_n} messages, {_ago(_mtime)} "
                  f"— /resume to pick it up", A.DIM))
    while True:
        try:
            line = A.framed_input(engine).strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if not line:
            continue
        if line in ("/exit", "/quit"):
            return
        if line == "/reset":
            engine.reset()
            if moon:   # same chat, fresh thread: empty its file so a later reload doesn't bring the old one back
                moon.unlink(missing_ok=True)
                engine.session = moon
            print(A.c("  conversation cleared", A.DIM))
            continue
        if line == "/context":
            used, limit = engine.ctx_used()
            print(A.c(f"  {used:,} / {limit:,} tokens ({round(used*100/limit)}%)", A.DIM))
            continue
        if line == "/think" and IN_PROCESS:
            print(A.c("  reasoning stays off when the model runs in this window", A.DIM))
            continue
        if line == "/think":
            global SHOW_THINKING
            SHOW_THINKING = not SHOW_THINKING
            print(A.c(f"  reasoning {'shown' if SHOW_THINKING else 'hidden'}", A.DIM))
            continue
        if line == "/model":
            where = "in this window" if IN_PROCESS else f"via {BASE}"
            print(A.c(f"  {engine.model_path}  {A.DIM}{where}", A.DIM))
            continue
        if line == "/system":
            print(A.c(f"  {SYSTEM}", A.DIM))
            continue
        if line == "/sessions":
            show_sessions(chat_store.sessions(MODEL))
            continue
        if line.split()[0] == "/resume":
            rows = chat_store.sessions(MODEL)
            if not rows:
                print(A.c("  nothing saved for this model yet", A.DIM))
                continue
            arg = line.split()[1:]
            try:
                pick = int(arg[0]) if arg else 1
            except ValueError:
                pick = 0
            if not 1 <= pick <= len(rows):
                print(A.c("  which one? /resume <number>:", A.DIM))
                show_sessions(rows)
                continue
            n = engine.restore(rows[pick - 1][0])
            print(A.c(f"  resumed {n} messages from {_ago(rows[pick-1][1])} "
                      f"— it remembers the whole thread", A.DIM))
            continue

        images = []
        if getattr(engine, "vision", False):
            line, images = A.take_images(line)
        t0 = time.time()
        try:
            engine.ask(line, images) if images else engine.ask(line)
        except KeyboardInterrupt:
            print(A.c("\n  interrupted", A.YELLOW))
            engine.messages.pop()          # drop the unanswered user turn
            continue
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", "replace")[:200]
            print(A.c(f"  error: HTTP {e.code}: {detail}", A.RED))
            engine.messages.pop()
            continue
        except Exception as e:
            print(A.c(f"  error: {type(e).__name__}: {e}", A.RED))
            engine.messages.pop()
            continue
        print(A.c(f"  {time.time()-t0:.1f}s", A.DIM))


if __name__ == "__main__":
    main()
