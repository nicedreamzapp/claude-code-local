---
title: Use your own model server with Claude Code (Ollama, omlx and others)
description: >-
  Point Claude Code at a model server you already run, on this machine or your
  network, and switch back to normal Claude by typing claude.
---

# Use your own server

Already running a model server? Claude Code Local can use it instead of downloading a model. It works on macOS and Linux, and the server can be on this machine or another one on your network.

```bash
cd ~/claude-code-local
python3 bin/own-server.py setup http://localhost:11434
```

On a Mac, the installer asks whether you want our model or your own server. To skip the question, or to do it on Linux:

```bash
curl -fsSL https://raw.githubusercontent.com/nicedreamzapp/claude-code-local/main/install.sh | bash -s -- --server http://localhost:11434
```

Setup lists the server's models, sends the one you pick a small test request with a tool, and saves it only if that works. Then start it with **`Claude Own Server.command`** on your Desktop (Mac) or `claude-own` (Linux).

## Switch back to normal Claude

Type `claude`. Your own server is only used by the launcher above. Setup doesn't edit your Claude settings or your shell files, so your normal Claude stays as it was.

To remove it completely:

```bash
python3 bin/own-server.py off
```

`uninstall.sh` removes it too.

## What the server needs

- **The Anthropic Messages API** (`/v1/messages`). Ollama has it since 0.14. A server that only speaks OpenAI's format needs a translator in front, such as [claude-code-proxy](https://github.com/1rgs/claude-code-proxy).
- **At least 32K of context**, 64K is better. Claude Code's first request is large, and a smaller window gives empty or confused replies. Setup warns you when the server reports less. For Ollama, start it with `OLLAMA_CONTEXT_LENGTH=65536 ollama serve`.
- **A model that can call tools.** Setup tests this and tells you if the model didn't.

We test this with Ollama. Using it with something else? Tell us how it went in [#103](https://github.com/nicedreamzapp/claude-code-local/issues/103).

## Commands

| Command | What it does |
|---|---|
| `setup [URL] [--model NAME] [--context N]` | Checks the server and saves it. `--context` is for servers that don't report their context size |
| `run [claude args]` | Starts Claude Code on it, for example `run --continue` |
| `status` | Shows what is saved |
| `off` | Removes the saved server and the launcher |

If your server needs a key, setup asks for it, or reads it from `CCL_SERVER_KEY`. It is saved in `~/.config/claude-code-local/own-server.json`, readable only by you.

Your prompts and files go to the address you give. If a Claude settings file (yours, the project's or your company's) would send them, or your real API key, somewhere else, `run` stops and tells you which file. Over plain `http` to another machine they aren't encrypted, so use a network you trust.
