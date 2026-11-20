"""Unit tests for proxy/tool_repair.py against Claude Code's real tool schemas
(tests/fixtures/claude_code_tools.json, captured from a live `claude -p`).

    python3 tests/test_tool_repair.py
"""

import json
import os
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "proxy"))
os.environ["CCL_FAILURE_DIR"] = tempfile.mkdtemp()
import tool_repair  # noqa: E402

TOOLS = json.load(open(os.path.join(HERE, "fixtures", "claude_code_tools.json")))
CWD = "/Users/me/proj"


def fix(name, args, cwd=CWD):
    return tool_repair.repair_tool_call(name, args, TOOLS, cwd)


def codes(events):
    return [e["code"] for e in events]


class Clean(unittest.TestCase):
    def test_valid_call_untouched(self):
        args = {"file_path": "/Users/me/proj/a.py"}
        name, out, ev = fix("Read", args)
        self.assertEqual((name, out, ev), ("Read", args, []))

    def test_valid_bash_untouched(self):
        args = {"command": "ls -la", "description": "List files"}
        self.assertEqual(fix("Bash", args)[2], [])


class Names(unittest.TestCase):
    def test_case(self):
        self.assertEqual(fix("bash", {"command": "ls"})[0], "Bash")

    def test_alias(self):
        name, out, ev = fix("read_file", {"path": "a.py"})
        self.assertEqual(name, "Read")
        self.assertEqual(out, {"file_path": "/Users/me/proj/a.py"})
        self.assertEqual(codes(ev), ["tool_name_alias", "key_alias", "path_relative"])

    def test_alias_only_if_tool_present(self):
        # Grep isn't in this Claude Code's tool list: don't invent it.
        name, _, ev = fix("ripgrep", {"pattern": "x"})
        self.assertEqual(name, "ripgrep")
        self.assertIn("tool_unknown", codes(ev))
        self.assertFalse(ev[-1]["repaired"])

    def test_unknown_kept_and_flagged(self):
        name, _, ev = fix("launch_rocket", {"x": 1})
        self.assertEqual(name, "launch_rocket")
        self.assertEqual(ev[0]["code"], "tool_unknown")


class Keys(unittest.TestCase):
    def test_cmd(self):
        self.assertEqual(fix("Bash", {"cmd": "pwd"})[1], {"command": "pwd"})

    def test_camel(self):
        _, out, ev = fix("Read", {"filePath": "/a/b.py"})
        self.assertEqual(out, {"file_path": "/a/b.py"})
        self.assertEqual(codes(ev), ["key_case"])

    def test_edit_aliases(self):
        _, out, _ = fix("Edit", {"path": "x.py", "old": "a", "new": "b"})
        self.assertEqual(out, {"file_path": "/Users/me/proj/x.py",
                               "old_string": "a", "new_string": "b"})

    def test_write_text(self):
        _, out, _ = fix("Write", {"file_path": "/t/a.txt", "text": "hi"})
        self.assertEqual(out, {"file_path": "/t/a.txt", "content": "hi"})

    def test_extra_dropped(self):
        _, out, ev = fix("Read", {"file_path": "/a", "reason": "look"})
        self.assertEqual(out, {"file_path": "/a"})
        self.assertEqual(codes(ev), ["extra_keys_dropped"])

    def test_single_guess(self):
        _, out, ev = fix("Bash", {"shell_cmd": "make"})
        self.assertEqual(out, {"command": "make"})
        self.assertIn("key_guess_single", codes(ev))

    def test_nested(self):
        _, out, ev = fix("Bash", {"arguments": {"command": "ls"}})
        self.assertEqual(out, {"command": "ls"})
        self.assertEqual(codes(ev), ["args_nested"])

    def test_alias_does_not_overwrite(self):
        _, out, _ = fix("Read", {"file_path": "/a", "path": "/b"})
        self.assertEqual(out, {"file_path": "/a"})


class Types(unittest.TestCase):
    def test_args_as_json_string(self):
        _, out, ev = fix("Bash", '{"command": "ls"}')
        self.assertEqual(out, {"command": "ls"})
        self.assertEqual(codes(ev), ["args_json_string"])

    def test_bool_str(self):
        _, out, _ = fix("Edit", {"file_path": "/a", "old_string": "x",
                                 "new_string": "y", "replace_all": "true"})
        self.assertIs(out["replace_all"], True)

    def test_num_str(self):
        _, out, _ = fix("Read", {"file_path": "/a", "offset": "10", "limit": "50"})
        self.assertEqual((out["offset"], out["limit"]), (10, 50))

    def test_write_json_content(self):
        _, out, ev = fix("Write", {"file_path": "/a/p.json", "content": {"name": "x"}})
        self.assertEqual(json.loads(out["content"]), {"name": "x"})
        self.assertIn("type_str_from_json", codes(ev))

    def test_bad_number_left_alone(self):
        _, out, _ = fix("Read", {"file_path": "/a", "limit": "lots"})
        self.assertEqual(out["limit"], "lots")


class Paths(unittest.TestCase):
    def test_relative(self):
        self.assertEqual(fix("Read", {"file_path": "src/a.py"})[1]["file_path"],
                         "/Users/me/proj/src/a.py")

    def test_dotdot(self):
        self.assertEqual(fix("Read", {"file_path": "./x/../b.py"})[1]["file_path"],
                         "/Users/me/proj/b.py")

    def test_tilde(self):
        out = fix("Read", {"file_path": "~/a.py"})[1]["file_path"]
        self.assertEqual(out, os.path.expanduser("~/a.py"))

    def test_relative_without_cwd_flagged(self):
        _, out, ev = fix("Read", {"file_path": "a.py"}, cwd=None)
        self.assertEqual(out["file_path"], "a.py")
        self.assertFalse(ev[-1]["repaired"])


class Unfixable(unittest.TestCase):
    def test_missing_required(self):
        _, _, ev = fix("Edit", {"file_path": "/a", "old_string": "x"})
        self.assertEqual([(e["code"], e["key"]) for e in ev if e["code"] == "missing_required"],
                         [("missing_required", "new_string")])

    def test_edit_noop(self):
        _, _, ev = fix("Edit", {"file_path": "/a", "old_string": "x", "new_string": "x"})
        self.assertEqual(codes(ev), ["edit_noop"])

    def test_args_garbage(self):
        _, out, ev = fix("Bash", "not json at all")
        self.assertEqual(out, {})
        self.assertIn("args_not_json", codes(ev))


class Cwd(unittest.TestCase):
    def test_from_first_user_message(self):
        body = {"system": "x", "messages": [{"role": "user", "content": [
            {"type": "text", "text": "<system-reminder>\n - Primary working directory: /p/q\n - Is a git"}]}]}
        self.assertEqual(tool_repair.find_cwd(body), "/p/q")

    def test_latest_wins(self):
        body = {"system": "Primary working directory: /old", "messages": [
            {"role": "user", "content": "Primary working directory: /new\n"}]}
        self.assertEqual(tool_repair.find_cwd(body), "/new")

    def test_task_prompt_line_ignored(self):
        body = {"messages": [{"role": "user", "content": [
            {"type": "text", "text": " - Primary working directory: /p/t07\n"},
            {"type": "text", "text": "(Working directory: /p/t07)\n\nCreate config.json"}]}]}
        self.assertEqual(tool_repair.find_cwd(body), "/p/t07")

    def test_none(self):
        self.assertIsNone(tool_repair.find_cwd({"messages": []}))


class Log(unittest.TestCase):
    def test_writes_jsonl(self):
        tool_repair.log_failure({"kind": "t", "events": []})
        files = os.listdir(tool_repair.LOG_DIR)
        self.assertEqual(len(files), 1)
        with open(os.path.join(tool_repair.LOG_DIR, files[0])) as f:
            kinds = [json.loads(l)["kind"] for l in f]
        self.assertIn("t", kinds)


class Outcome(unittest.TestCase):
    def test_tool_result_logged(self):
        tool_repair.track("toolu_1", {"tool_out": "Edit", "args_out": {"file_path": "/a"},
                                      "events": [{"code": "key_alias"}]})
        tool_repair.note_tool_results({"messages": [{"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": "toolu_1", "is_error": True,
             "content": "String to replace not found in file."}]}]})
        recs = [json.loads(l) for f in os.listdir(tool_repair.LOG_DIR)
                for l in open(os.path.join(tool_repair.LOG_DIR, f))]
        out = [r for r in recs if r["kind"] == "outcome"]
        self.assertEqual(len(out), 1)
        self.assertTrue(out[0]["is_error"])
        self.assertEqual(out[0]["events"], ["key_alias"])
        self.assertIn("not found", out[0]["result_head"])
        # a second request repeating history must not log it twice
        tool_repair.note_tool_results({"messages": [{"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": "toolu_1", "content": "x"}]}]})
        recs2 = [l for f in os.listdir(tool_repair.LOG_DIR)
                 for l in open(os.path.join(tool_repair.LOG_DIR, f))]
        self.assertEqual(len(recs2), len(recs))


if __name__ == "__main__":
    unittest.main(verbosity=1)
