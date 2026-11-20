---
license: mit
task_categories:
- text-generation
tags:
- agents
- tool-use
- claude-code
- local-llm
- mlx
- evaluation
pretty_name: Where local models break inside Claude Code
---

# Where local models break inside Claude Code

Tool calls from local models running inside the real Claude Code that came out
broken, and what happened to each one.

Collected by the [claude-code-local](https://github.com/nicedreamzapp/claude-code-local)
nightly scoreboard on Apple Silicon (MLX). Tasks are synthetic coding tasks
from [agent12](https://github.com/nicedreamzapp/agent12); no real user
sessions are included. Sandbox paths are rewritten to `/work/<task>`.

## What a row is

One tool call that either needed repair before Claude Code could run it, or
that Claude Code ran and returned an error for.

| field | meaning |
|---|---|
| `model` | Hugging Face id of the weights |
| `arm` | `ccl` (repair off) or `ccl+repair` (repair on) |
| `task` | agent12 task the call came from |
| `failure_class` | main problem, e.g. `key_alias`, `path_relative`, `tool_name_alias`, `edit_old_string_not_found`, `unparsed_tool_call` |
| `event_codes` | every problem found in the call |
| `repaired` | the repair layer fixed every problem it found |
| `tool_called` / `tool_sent` | tool name the model used / name sent to Claude Code |
| `args_from_model` / `args_sent` | arguments before and after repair |
| `model_output_tail` | last 4,000 characters of the model's raw output |
| `accepted_by_claude_code` | Claude Code ran the call without an error |
| `claude_code_result_head` | first 300 characters of Claude Code's tool result |
| `verified` | Claude Code's verdict was observed (always true in `failures.jsonl`) |

## Verification

A row is verified only when the `tool_result` for that exact call came back
from Claude Code on the next request. `accepted_by_claude_code` is Claude
Code's answer, not ours. Rows without a verdict (the session ended first) are
kept separately in `failures_unverified.jsonl` and are not part of the main
split.

## Stats

_First release pending._
