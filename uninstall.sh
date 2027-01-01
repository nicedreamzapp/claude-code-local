#!/bin/bash
# Claude Code Local — Uninstall
# Removes everything setup.sh created. Does NOT uninstall Homebrew or Python.
#
# Usage: bash uninstall.sh [--keep-models] [--with voice,browser,... | --all] [--purge]
#   --keep-models   Skip deleting downloaded HuggingFace models (can be 18-75 GB)
#   --with LIST     Also remove these add-ons (voice browser phone remote moonstone failover)
#   --all           Also remove every add-on
#   --purge         With --with/--all: add-ons delete their data and config too

set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
KEEP_MODELS=0
WITH=""
PURGE=""
while [ $# -gt 0 ]; do
  case "$1" in
    --keep-models) KEEP_MODELS=1 ;;
    --with) WITH="${WITH:+$WITH,}${2:-}"; shift ;;
    --with=*) WITH="${WITH:+$WITH,}${1#--with=}" ;;
    --all) WITH="all" ;;
    --purge) PURGE="--purge" ;;
    -h|--help)
      sed -n '5,9p' "$0"
      exit 0
      ;;
    *) echo "Unknown option: $1 (try --help)"; exit 1 ;;
  esac
  shift
done

echo ""
echo "╔══════════════════════════════════════════════════╗"
echo "║     Claude Code Local — Uninstall                ║"
echo "╚══════════════════════════════════════════════════╝"
echo ""

removed=0

# ── Desktop launcher ──────────────────────────────────────────
LAUNCHER="$HOME/Desktop/Claude Local.command"
if [ -f "$LAUNCHER" ]; then
  rm "$LAUNCHER"
  echo "✓ Removed desktop launcher: $LAUNCHER"
  removed=$((removed + 1))
else
  echo "· Desktop launcher not found (already removed)"
fi

# ── Your own server (bin/own-server.py): saved address + launcher ──
if command -v python3 >/dev/null 2>&1; then
  python3 "$SCRIPT_DIR/bin/own-server.py" off || true
fi

# ── MLX server symlink dir ────────────────────────────────────
SERVER_DIR="$HOME/.local/mlx-native-server"
if [ -d "$SERVER_DIR" ]; then
  rm -rf "$SERVER_DIR"
  echo "✓ Removed MLX server dir: $SERVER_DIR"
  removed=$((removed + 1))
else
  echo "· MLX server dir not found (already removed)"
fi

# ── MLX virtualenv ────────────────────────────────────────────
MLX_VENV="$HOME/.local/mlx-server"
if [ -d "$MLX_VENV" ]; then
  rm -rf "$MLX_VENV"
  echo "✓ Removed MLX virtualenv: $MLX_VENV"
  removed=$((removed + 1))
else
  echo "· MLX virtualenv not found (already removed)"
fi

# ── "keep going" command and its shell rc line ─────────────────
# setup.sh writes it to ~/.zshrc; portable/setup-linux.sh to ~/.bashrc (and ~/.zshrc if present).
KG="$HOME/.local/bin/keepgoing"
if [ -L "$KG" ] && readlink "$KG" | grep -q "/bin/keepgoing$"; then
  rm -f "$KG"
  echo "✓ Removed $KG"
fi
for RC in "$HOME/.zshrc" "$HOME/.bashrc"; do
  if [ -f "$RC" ] && grep -q "scripts/keepgoing-shell.sh" "$RC"; then
    tmp="$(mktemp)"
    grep -v -e "scripts/keepgoing-shell.sh" -e '^# Claude Code Local: type "keep going"' "$RC" >"$tmp" || true
    cat "$tmp" >"$RC" && rm -f "$tmp"
    echo "✓ Removed the keep going line from ~/$(basename "$RC")"
  fi
done

# ── Auto keep going hook in ~/.claude/settings.json ────────────
# setup.sh only prints this hook for people to paste in, so it can be there by hand.
# Take out just our limit-handoff.py entries (backup first) and leave everything else.
CLAUDE_SETTINGS="$HOME/.claude/settings.json"
if [ -f "$CLAUDE_SETTINGS" ] && grep -q "limit-handoff.py" "$CLAUDE_SETTINGS" && command -v python3 >/dev/null 2>&1; then
  if python3 - "$CLAUDE_SETTINGS" 2>/dev/null <<'PY'
import json, shutil, sys, time
path = sys.argv[1]
with open(path) as f:
    data = json.load(f)
hooks = data.get("hooks")
if not isinstance(hooks, dict):
    sys.exit(1)
changed = False
for event in list(hooks):
    groups = hooks[event]
    if not isinstance(groups, list):
        continue
    kept_groups = []
    for g in groups:
        inner = g.get("hooks") if isinstance(g, dict) else None
        if isinstance(inner, list):
            kept = [h for h in inner if "limit-handoff.py" not in str(h.get("command", "") if isinstance(h, dict) else h)]
            if len(kept) != len(inner):
                changed = True
                if not kept:
                    continue
                g = dict(g, hooks=kept)
        kept_groups.append(g)
    if kept_groups:
        hooks[event] = kept_groups
    else:
        del hooks[event]
if not changed:
    sys.exit(1)
if not hooks:
    del data["hooks"]
shutil.copy2(path, path + ".bak-ccl-uninstall-" + time.strftime("%Y%m%d%H%M%S"))
with open(path, "w") as f:
    json.dump(data, f, indent=2)
    f.write("\n")
PY
  then
    echo "✓ Removed the auto keep going hook from ~/.claude/settings.json (backup saved next to it)"
    removed=$((removed + 1))
  else
    echo "· ~/.claude/settings.json mentions limit-handoff.py but couldn't be edited safely; remove that hook by hand"
  fi
fi

# Anything still pointing Claude at a local server would keep it in local mode.
# We don't know if the user set these on purpose, so point them out instead of deleting.
LOCAL_URL_RE='ANTHROPIC_BASE_URL.*(localhost|127\.0\.0\.1)'
for F in "$CLAUDE_SETTINGS" "$HOME/.zshrc" "$HOME/.bashrc" "$HOME/.zprofile" "$HOME/.bash_profile"; do
  if [ -f "$F" ] && grep -qE "$LOCAL_URL_RE" "$F"; then
    echo "! $F still sets ANTHROPIC_BASE_URL to a local server; remove that line to get regular Claude back"
  fi
done
if printf '%s' "${ANTHROPIC_BASE_URL:-}" | grep -qE 'localhost|127\.0\.0\.1'; then
  echo "! This terminal still has ANTHROPIC_BASE_URL=$ANTHROPIC_BASE_URL; open a new terminal (or run: unset ANTHROPIC_BASE_URL ANTHROPIC_API_KEY)"
fi

# The iMessage phone scripts in ~/.claude/ belong to the "phone" add-on
# (claude-screen-to-phone); remove them with --with phone.

# ── Stop the running MLX server ───────────────────────────────
# Only a server started from our server.py; anything else on the port is left alone.
CCL_PORT="${CCL_PORT:-4000}"
MLX_PID=$(lsof -ti "tcp:$CCL_PORT" -sTCP:LISTEN 2>/dev/null || true)
stopped=0
for pid in $MLX_PID; do
  if ps -ww -o command= -p "$pid" 2>/dev/null | grep -q "mlx-native-server/server.py\|proxy/server.py"; then
    kill "$pid" 2>/dev/null || true
    echo "✓ Stopped MLX server (PID $pid)"
    stopped=1
  fi
done
[ "$stopped" -eq 1 ] || echo "· No Claude Code Local server running on :$CCL_PORT"

# ── MLX server log ────────────────────────────────────────────
CCL_STATE_DIR="${XDG_STATE_HOME:-$HOME/.local/state}/claude-code-local"
if [ -d "$CCL_STATE_DIR" ] && [ ! -L "$CCL_STATE_DIR" ]; then
  rm -rf "$CCL_STATE_DIR"
  echo "✓ Removed $CCL_STATE_DIR (server log, Narrative Gemma prompt)"
fi
# Old /tmp names from earlier versions, only if they are ours and not symlinks.
for old in /tmp/mlx-server.log "/tmp/mlx-server-$(id -un).log" /tmp/narrative_gemma_combined_prompt.md; do
  if [ -O "$old" ] && [ ! -L "$old" ]; then
    rm -f "$old"
    echo "✓ Removed $old"
  fi
done

# ── Downloaded models (optional) ──────────────────────────────
HF_CACHE="$HOME/.cache/huggingface/hub"
if [ "$KEEP_MODELS" -eq 1 ]; then
  echo ""
  echo "· Keeping downloaded models in $HF_CACHE (--keep-models)"
elif [ -d "$HF_CACHE" ]; then
  # Only list the models setup.sh might have downloaded
  MODEL_DIRS=(
    "models--mlx-community--Qwen4-35B-A3B-4bit"
    "models--mlx-community--Qwen4-35B-A3B-8bit"
    "models--lmstudio-community--Qwen3.8-27B-MLX-8bit"
    "models--divinetribe--gemma-4-31b-it-abliterated-4bit-mlx"
    "models--divinetribe--gemma-4-12B-it-abliterated-4bit-mlx-text"
    "models--divinetribe--Hermes-4-14B-abliterated-4bit-mlx"
    "models--mlx-community--gemma-4-e4b-it-4bit"
    # small-Mac tier (scripts/mac-tier.sh), flat folders
    "Qwen3.5-4B-bf16"
    "Qwen3.5-2B-MLX-8bit"
    # older setup.sh picks
    "models--mlx-community--Qwen3.5-122B-A10B-4bit"
    "models--mlx-community--Qwen3.5-4B-4bit"
  )

  models_removed=0
  for d in "${MODEL_DIRS[@]}"; do
    if [ -d "$HF_CACHE/$d" ]; then
      SIZE=$(du -sh "$HF_CACHE/$d" 2>/dev/null | cut -f1)
      rm -rf "${HF_CACHE:?}/$d"
      echo "✓ Removed model $d ($SIZE)"
      models_removed=$((models_removed + 1))
    fi
  done

  if [ "$models_removed" -eq 0 ]; then
    echo "· No Claude Code Local models found in HuggingFace cache"
  fi
else
  echo "· No HuggingFace cache found"
fi

# ── Add-ons (each repo's own uninstaller) ─────────────────────
if [ -n "$WITH" ]; then
  bash "$SCRIPT_DIR/scripts/addons.sh" uninstall "$WITH" ${PURGE:+"$PURGE"} || true
fi

echo ""
echo "╔══════════════════════════════════════════════════╗"
echo "║     Uninstall complete.                          ║"
echo "╠══════════════════════════════════════════════════╣"
echo "║                                                  ║"
echo "║  NOT removed (shared system tools):              ║"
echo "║  · Homebrew                                      ║"
echo "║  · Python 3.12                                   ║"
echo "║  · Claude Code CLI                               ║"
echo "║                                                  ║"
echo "║  Add-ons stay unless you pass --with or --all.   ║"
echo "║  To reinstall: bash setup.sh                     ║"
echo "║                                                  ║"
echo "╚══════════════════════════════════════════════════╝"
echo ""
