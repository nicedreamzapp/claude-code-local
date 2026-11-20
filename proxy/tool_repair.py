"""Tool-call repair layer for local models inside Claude Code.

Local models get the tool *name* right most of the time and the *arguments*
wrong in a handful of predictable ways: a relative path where Claude Code
demands an absolute one, `path` instead of `file_path`, "true" as a string,
`read_file` instead of `Read`. Claude Code rejects those calls and the session
stalls. This module checks every call against the tool's real input_schema,
fixes what can be fixed without guessing, and records every break and fix so
the failures can be counted and published.

Pure functions, no model or server state: `repair_tool_call()` is unit-tested
on its own (tests/test_tool_repair.py) and called from server._finish_response.

Env:
  CCL_TOOL_REPAIR=0   turn repair off (old behaviour: only drop extra keys).
                      The scoreboard uses this for its "no repair" arm.
  CCL_FAILURE_LOG=0   don't write the failure log.
  CCL_FAILURE_DIR     where the log goes (default ~/.claude-code-local/tool-failures)
"""

import difflib
import json
import os
import re
import time

REPAIR_ON = os.environ.get("CCL_TOOL_REPAIR", "1") != "0"
LOG_ON = os.environ.get("CCL_FAILURE_LOG", "1") != "0"
LOG_DIR = os.path.expanduser(
    os.environ.get("CCL_FAILURE_DIR", "~/.claude-code-local/tool-failures"))

# Names local models reach for, mapped to Claude Code's tools. Only used when
# the target tool is actually in the request.
TOOL_ALIASES = {
    "bash": "Bash", "shell": "Bash", "run": "Bash", "run_command": "Bash",
    "execute": "Bash", "execute_command": "Bash", "terminal": "Bash",
    "run_shell_command": "Bash", "exec": "Bash",
    "read": "Read", "read_file": "Read", "cat": "Read", "view": "Read",
    "open_file": "Read", "view_file": "Read",
    "write": "Write", "write_file": "Write", "create_file": "Write",
    "save_file": "Write",
    "edit": "Edit", "edit_file": "Edit", "replace": "Edit",
    "str_replace": "Edit", "str_replace_editor": "Edit", "replace_in_file": "Edit",
    "multiedit": "MultiEdit", "multi_edit": "MultiEdit",
    "grep": "Grep", "search": "Grep", "search_files": "Grep", "ripgrep": "Grep",
    "glob": "Glob", "find_files": "Glob", "list_files": "Glob", "find": "Glob",
    "ls": "LS", "list_directory": "LS", "list_dir": "LS",
    "todowrite": "TodoWrite", "todo_write": "TodoWrite", "todo": "TodoWrite",
    "webfetch": "WebFetch", "web_fetch": "WebFetch", "fetch": "WebFetch",
    "websearch": "WebSearch", "web_search": "WebSearch",
    "task": "Task", "agent": "Agent",
}

# Wrong argument names, mapped to the name the schema wants. Applied only when
# the wrong key is NOT in the schema and the right key IS and is still empty.
KEY_ALIASES = {
    "file_path": ["path", "file", "filename", "filepath", "file_name", "fname",
                  "target_file", "absolute_path"],
    "command": ["cmd", "bash", "shell", "script", "code", "commands"],
    "old_string": ["old", "old_str", "old_text", "search", "find", "original",
                   "from", "target"],
    "new_string": ["new", "new_str", "new_text", "replacement", "replace", "to",
                   "with"],
    "content": ["contents", "text", "data", "file_content", "body", "file_text",
                "code"],
    "pattern": ["regex", "query", "search", "glob", "expression", "term"],
    "path": ["dir", "directory", "folder", "cwd", "root", "search_path",
             "file_path"],
    "url": ["link", "uri", "href", "website"],
    "prompt": ["question", "instruction", "instructions"],
    "todos": ["items", "tasks", "todo_list", "list"],
    "description": ["desc", "summary"],
}

# Tools whose file_path Claude Code requires to be absolute.
ABSOLUTE_PATH_KEYS = {"file_path", "notebook_path"}

# Only Claude Code's own environment block. A bare "Working directory:" also
# shows up inside task prompts, e.g. "(Working directory: /x/t07)" — matching
# that gave a cwd ending in ")" (scoreboard 2026-11-19).
_CWD_RE = re.compile(r"Primary working directory:[ \t]*(\S[^\n]*)")


def _texts(content):
    if isinstance(content, str):
        return [content]
    if isinstance(content, list):
        return [b.get("text", "") for b in content
                if isinstance(b, dict) and isinstance(b.get("text"), str)]
    return []


def find_cwd(body):
    """Claude Code states the session's working directory in an environment
    block: the system prompt in older versions, the first user message in 2.x.
    The latest statement wins (it moves when the session changes directory)."""
    found = None
    for text in _texts(body.get("system", "")):
        for m in _CWD_RE.finditer(text):
            found = m.group(1).strip()
    for msg in body.get("messages", []):
        if msg.get("role") != "user":
            continue
        for text in _texts(msg.get("content")):
            for m in _CWD_RE.finditer(text):
                found = m.group(1).strip()
    return found


def tool_schema_map(tools):
    return {t.get("name", ""): (t.get("input_schema") or {}) for t in tools or []}


def _resolve_name(name, schemas, events):
    if name in schemas:
        return name
    lower = {n.lower(): n for n in schemas}
    if name.lower() in lower:
        fixed = lower[name.lower()]
        events.append({"code": "tool_name_case", "from": name, "to": fixed})
        return fixed
    alias = TOOL_ALIASES.get(name.lower().replace("-", "_"))
    if alias and alias in schemas:
        events.append({"code": "tool_name_alias", "from": name, "to": alias})
        return alias
    close = difflib.get_close_matches(name, list(schemas), n=1, cutoff=0.85)
    if close:
        events.append({"code": "tool_name_fuzzy", "from": name, "to": close[0]})
        return close[0]
    events.append({"code": "tool_unknown", "name": name, "repaired": False})
    return name


def _coerce(value, spec, key, events):
    """Bring a value to the schema's type when the intent is unambiguous."""
    want = spec.get("type")
    if isinstance(want, list):
        return value
    if want == "boolean" and isinstance(value, str) and value.strip().lower() in ("true", "false"):
        events.append({"code": "type_bool_from_str", "key": key})
        return value.strip().lower() == "true"
    if want in ("integer", "number") and isinstance(value, str):
        s = value.strip()
        try:
            v = int(s) if want == "integer" else float(s)
            events.append({"code": "type_num_from_str", "key": key})
            return v
        except ValueError:
            return value
    if want == "integer" and isinstance(value, float) and value.is_integer():
        events.append({"code": "type_int_from_float", "key": key})
        return int(value)
    if want == "string" and isinstance(value, (int, float)) and not isinstance(value, bool):
        events.append({"code": "type_str_from_num", "key": key})
        return str(value)
    if want == "string" and isinstance(value, (dict, list)):
        # Write content handed over as a JSON object, e.g. package.json.
        events.append({"code": "type_str_from_json", "key": key})
        return json.dumps(value, indent=2)
    if want == "array" and isinstance(value, str):
        s = value.strip()
        if s.startswith("["):
            try:
                v = json.loads(s)
                events.append({"code": "type_array_from_str", "key": key})
                return v
            except ValueError:
                pass
    if want == "object" and isinstance(value, str) and value.strip().startswith("{"):
        try:
            v = json.loads(value)
            events.append({"code": "type_object_from_str", "key": key})
            return v
        except ValueError:
            pass
    enum = spec.get("enum")
    if enum and isinstance(value, str) and value not in enum:
        low = {str(e).lower(): e for e in enum}
        if value.lower() in low:
            events.append({"code": "enum_case", "key": key})
            return low[value.lower()]
    return value


def repair_tool_call(name, arguments, tools, cwd=None):
    """Return (name, input, events). `events` lists every problem found; each
    has a `code`, and unfixable ones carry `repaired: False`."""
    schemas = tool_schema_map(tools)
    events = []

    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
            events.append({"code": "args_json_string"})
        except ValueError:
            events.append({"code": "args_not_json", "repaired": False})
            arguments = {}
    if not isinstance(arguments, dict):
        events.append({"code": "args_not_object", "type": type(arguments).__name__,
                       "repaired": False})
        arguments = {}

    if not schemas:
        return name, arguments, events

    if not REPAIR_ON:
        # Old behaviour, kept for the scoreboard's no-repair arm: drop keys the
        # schema doesn't declare (Claude Code rejects them outright).
        schema = schemas.get(name)
        if schema is None:
            events.append({"code": "tool_unknown", "name": name, "repaired": False})
            return name, arguments, events
        props = schema.get("properties") or {}
        dropped = [k for k in arguments if k not in props]
        if dropped:
            events.append({"code": "extra_keys_dropped", "keys": dropped})
        return name, {k: v for k, v in arguments.items() if k in props}, events

    name = _resolve_name(name, schemas, events)
    schema = schemas.get(name)
    if schema is None:
        return name, arguments, events
    props = schema.get("properties") or {}
    required = list(schema.get("required") or [])
    args = dict(arguments)

    # Some models wrap everything one level down: {"input": {...}} / {"arguments": {...}}
    if len(args) == 1:
        (only_k, only_v), = args.items()
        if only_k not in props and isinstance(only_v, dict) and only_k in (
                "input", "arguments", "args", "parameters", "params", name.lower()):
            events.append({"code": "args_nested", "key": only_k})
            args = dict(only_v)

    # Rename wrong keys.
    for want, aliases in KEY_ALIASES.items():
        if want not in props or args.get(want) not in (None, ""):
            continue
        for a in aliases:
            if a in args and a not in props:
                args[want] = args.pop(a)
                events.append({"code": "key_alias", "from": a, "to": want})
                break
    # camelCase / dashes: filePath -> file_path, old-string -> old_string
    for k in list(args):
        if k in props:
            continue
        snake = re.sub(r"(?<!^)(?=[A-Z])", "_", k).lower().replace("-", "_")
        if snake in props and snake not in args:
            args[snake] = args.pop(k)
            events.append({"code": "key_case", "from": k, "to": snake})

    # One required key still missing and one stray key left: that's the one.
    missing = [r for r in required if r not in args]
    extra = [k for k in args if k not in props]
    if len(missing) == 1 and len(extra) == 1:
        stray = extra[0]
        want = missing[0]
        if (props.get(want, {}).get("type") == "string") == isinstance(args[stray], str):
            args[want] = args.pop(stray)
            events.append({"code": "key_guess_single", "from": stray, "to": want})

    extra = [k for k in args if k not in props]
    if extra:
        for k in extra:
            args.pop(k)
        events.append({"code": "extra_keys_dropped", "keys": extra})

    for k in list(args):
        args[k] = _coerce(args[k], props.get(k, {}), k, events)

    # Absolute paths.
    for k in ABSOLUTE_PATH_KEYS:
        v = args.get(k)
        if k in props and isinstance(v, str) and v:
            if v.startswith("~"):
                args[k] = os.path.expanduser(v)
                events.append({"code": "path_tilde", "key": k})
            elif not os.path.isabs(v):
                if cwd:
                    args[k] = os.path.normpath(os.path.join(cwd, v))
                    events.append({"code": "path_relative", "key": k})
                else:
                    events.append({"code": "path_relative", "key": k, "repaired": False})

    # Problems we can see but must not guess at.
    for r in required:
        if r not in args:
            events.append({"code": "missing_required", "key": r, "repaired": False})
    if name == "Edit" and args.get("old_string") is not None and \
            args.get("old_string") == args.get("new_string"):
        events.append({"code": "edit_noop", "repaired": False})
    if name == "Bash" and isinstance(args.get("command"), str) and not args["command"].strip():
        events.append({"code": "bash_empty", "repaired": False})

    return name, args, events


def log_failure(record):
    """Append one record to today's JSONL. Never raises: logging must not be
    able to break a session."""
    if not LOG_ON:
        return
    try:
        os.makedirs(LOG_DIR, exist_ok=True)
        record = dict(record)
        record.setdefault("ts", time.strftime("%Y-%m-%dT%H:%M:%S%z"))
        record.setdefault("repair_on", REPAIR_ON)
        path = os.path.join(LOG_DIR, time.strftime("%Y-%m-%d") + ".jsonl")
        with open(path, "a") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    except Exception:
        pass


# ─── Outcomes: did Claude Code accept the call we sent? ──────────────────────
# Every logged tool_use id waits here; when Claude Code sends the matching
# tool_result back on the next request we log whether it errored. That turns
# "we changed the arguments" into "the changed call actually ran".
_pending = {}
_PENDING_MAX = 500


def track(tool_use_id, record):
    if len(_pending) >= _PENDING_MAX:
        _pending.pop(next(iter(_pending)))
    args = json.dumps(record.get("args_out"), ensure_ascii=False)
    _pending[tool_use_id] = {"tool": record.get("tool_out"), "model": record.get("model"),
                             "cwd": record.get("cwd"),
                             "args": args[:2000], "args_truncated": len(args) > 2000,
                             "events": [e["code"] for e in record.get("events", [])]}


def note_tool_results(body):
    """Call once per incoming request."""
    if not _pending:
        return
    for msg in body.get("messages", []):
        if msg.get("role") != "user" or not isinstance(msg.get("content"), list):
            continue
        for block in msg["content"]:
            if not isinstance(block, dict) or block.get("type") != "tool_result":
                continue
            info = _pending.pop(block.get("tool_use_id"), None)
            if info is None:
                continue
            content = block.get("content")
            text = content if isinstance(content, str) else " ".join(
                c.get("text", "") for c in content or [] if isinstance(c, dict))
            log_failure({"kind": "outcome", "tool_use_id": block.get("tool_use_id"),
                         **info,
                         "is_error": bool(block.get("is_error")),
                         "result_head": text[:300]})
