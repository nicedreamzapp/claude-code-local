# Local coding scoreboard

The same local model, inside the real Claude Code, three ways. Only the layer
between Claude Code and the model changes.

| arm | what sits between Claude Code and the model |
|---|---|
| `plain` | claude-code-router + stock `mlx_lm.server` (clean `pip install mlx-lm`): the usual DIY setup |
| `ccl` | claude-code-local's proxy, tool-call repair **off** |
| `ccl+repair` | claude-code-local's proxy, tool-call repair **on** |

`ccl` vs `ccl+repair` moves exactly one thing: the repair layer.
`plain` vs `ccl` moves the whole proxy (prompting, tool format, parsing).

## Fair-test rules

- Same weights file for every arm, same Claude Code version, same tasks.
- Tasks and judges come from [agent12](https://github.com/nicedreamzapp/agent12):
  every judge is checked against a known-good and a known-bad answer before it
  scores anything, and judges read the files on disk, never the model's claims.
- Each task gets a fresh sandbox and a clean Claude Code config: no CLAUDE.md,
  hooks, MCP servers, memory or plugins ride along.
- Same per-task timeout for every arm. A model that can't finish in time fails.
- The first arm rotates by date, so no arm always runs on a cold machine.
- A run that shared the machine with another big job is marked `contended`
  and left out of the headline.

## Run it

```bash
python3 scoreboard/run.py                        # default model, easy suite (12 tasks)
python3 scoreboard/run.py --suite hard           # 8 harder tasks
python3 scoreboard/run.py --model <path-or-repo> --arms ccl,ccl+repair
python3 scoreboard/export_dataset.py             # failure logs -> dataset/
```

Results land in `scoreboard/results/<date>/`, one JSON per arm plus `SUMMARY.md`.
On the M5 the runner asks the memory guard for room and will not start while
another big job is running.

## Results

### 2026-11-19, easy suite (12 tasks), Qwen3.8-27B heretic VL, MLX bf16, M5 Max 128 GB, Claude Code 2.1.310

| arm | score | wall | repairs | machine shared? |
|---|---|---|---|---|
| `ccl` | 12/12 | 17.9 min | n/a (off) | no |
| `ccl+repair` | 12/12 | 14.0 min | 2 | no |
| `plain` | 9/12 | 16.3 min | n/a | no |

- All three `plain` failures were the same thing: Claude Code reported
  `API Error: The response stream was malformed` partway through the task.
  The break is in the router/server stream, not in the model's answer.
- Both repairs were the same fix: `Edit` with `replace_all: "true"` as a
  string, converted to a real boolean. Claude Code accepted both repaired calls.
- The easy suite doesn't separate `ccl` from `ccl+repair` for this model:
  both scored 12/12. The wall-time gap is one run and not a result.
- One run, one model, 12 tasks. Treat these as a first reading, not a ranking.

A first attempt the same morning was thrown out: the sandboxes sat under the
user's home folder and Claude Code pulled in the user's own
`~/.claude/CLAUDE.md`. Sandboxes now live in `/private/tmp`.

## The failure dataset

Every tool call that broke is logged: what the model sent, what the repair
layer changed, and what Claude Code said when it ran the call. A row counts as
verified only when Claude Code's own verdict came back, so "accepted" means
Claude Code accepted it, not that we think it should have. Only scoreboard
sandboxes feed it, never anyone's real sessions. See `dataset/README.md`.
