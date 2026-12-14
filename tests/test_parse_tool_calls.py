"""parse_tool_calls in proxy/server.py: every model output format it reads.

scripts/test_parse_tool_calls.py keeps its regression cases (and still runs
as part of this suite); this file covers each format branch end to end.
"""
import pytest

from server import (
    _decode_string_args,
    _gemma4_args,
    parse_tool_calls,
    recover_garbled_tool_json,
)

Q = '<|"|>'  # Gemma 4's string delimiter


def calls(text):
    found, _ = parse_tool_calls(text)
    return [(c["name"], c["arguments"]) for c in found]


# ─── Format 0: Gemma 4 native ────────────────────────────────────────────────

@pytest.mark.parametrize("opener", ["<|tool_call>call:", "<|tool_call>", "<tool_call:"])
def test_gemma4_all_three_openers(opener):
    text = f"{opener}Bash{{command:{Q}ls -la{Q}}}<tool_call|>"
    assert calls(text) == [("Bash", {"command": "ls -la"})]


def test_gemma4_nested_array_and_dash_key():
    text = (f"<|tool_call>call:Grep{{pattern:{Q}foo{Q},-i:true,"
            f"paths:[{Q}a{Q},{Q}b{Q}]}}<tool_call|>")
    assert calls(text) == [("Grep", {"pattern": "foo", "-i": True, "paths": ["a", "b"]})]


def test_gemma4_string_with_quotes_and_newlines_survives():
    body = 'print("hi")\nx = {"a": 1}'
    text = f"<|tool_call>call:Write{{file_path:{Q}/t.py{Q},content:{Q}{body}{Q}}}<tool_call|>"
    assert calls(text) == [("Write", {"file_path": "/t.py", "content": body})]


def test_gemma4_two_calls_and_surrounding_prose():
    text = (f"Let me look.\n<|tool_call>call:Read{{file_path:{Q}/a{Q}}}<tool_call|>"
            f"<|tool_call>call:Read{{file_path:{Q}/b{Q}}}<tool_call|>")
    found, remaining = parse_tool_calls(text)
    assert [c["arguments"]["file_path"] for c in found] == ["/a", "/b"]
    assert remaining == "Let me look."


def test_gemma4_stray_closing_angle_is_tolerated():
    text = f"<tool_call:Bash{{command:{Q}pwd{Q}}}><tool_call|>"
    assert calls(text) == [("Bash", {"command": "pwd"})]


def test_gemma4_dotted_tool_name():
    text = f"<|tool_call>call:ns.tool{{q:{Q}x{Q}}}<tool_call|>"
    assert calls(text) == [("ns.tool", {"q": "x"})]


def test_gemma4_dashed_mcp_tool_name():
    # MCP tool names carry the server name, which often has a dash.
    text = f"<|tool_call>call:mcp__chrome-devtools__click{{uid:{Q}12{Q}}}<tool_call|>"
    assert calls(text) == [("mcp__chrome-devtools__click", {"uid": "12"})]


def test_gemma4_call_with_no_arguments():
    # chrome-devtools list_pages takes no arguments; the call still has to go out.
    text = "<|tool_call>call:list_pages{}<tool_call|>"
    assert calls(text) == [("list_pages", {})]


def test_gemma4_unparseable_body_is_dropped_not_raised():
    found, _ = parse_tool_calls("<|tool_call>no braces here<tool_call|>")
    assert found == []


# ─── _gemma4_args ────────────────────────────────────────────────────────────

def test_gemma4_args_quotes_bare_keys():
    assert _gemma4_args(f"a:{Q}x{Q},b:2,c:null") == {"a": "x", "b": 2, "c": None}


def test_gemma4_args_nested_object():
    assert _gemma4_args(f"opts:{{deep:{Q}v{Q}}}") == {"opts": {"deep": "v"}}


def test_gemma4_args_invalid_returns_none():
    assert _gemma4_args("a:unquoted words") is None


def test_gemma4_args_empty_is_empty_dict():
    assert _gemma4_args("") == {}


# ─── Format 0.5: Llama 3.3 raw JSON ──────────────────────────────────────────

def test_llama_raw_json():
    text = '{"type": "function", "name": "Bash", "parameters": {"command": "ls"}}'
    assert calls(text) == [("Bash", {"command": "ls"})]


def test_llama_parameters_as_json_string():
    text = '{"type": "function", "name": "Bash", "parameters": "{\\"command\\": \\"ls\\"}"}'
    assert calls(text) == [("Bash", {"command": "ls"})]


@pytest.mark.parametrize("params", ['"ls -la"', "null", "[1, 2]"])
def test_llama_non_object_parameters_do_not_raise(params):
    # Non-object parameters used to crash the log line's .keys() and 500 the request.
    text = f'{{"type": "function", "name": "Bash", "parameters": {params}}}'
    found, _ = parse_tool_calls(text)
    assert [c["name"] for c in found] == ["Bash"]


def test_llama_non_function_type_is_ignored():
    found, remaining = parse_tool_calls('{"type": "text", "name": "x"} hello')
    assert found == []
    assert "hello" in remaining


# ─── Format 1: <tool_call>JSON</tool_call> ───────────────────────────────────

def test_tool_call_tag_json_and_remaining_text():
    text = 'Running it.\n<tool_call>\n{"name": "Bash", "arguments": {"command": "ls"}}\n</tool_call>'
    found, remaining = parse_tool_calls(text)
    assert [(c["name"], c["arguments"]) for c in found] == [("Bash", {"command": "ls"})]
    assert remaining == "Running it."


def test_tool_call_tag_array_of_calls():
    text = ('<tool_call>[{"name": "Read", "arguments": {"file_path": "/a"}},'
            '{"name": "Read", "arguments": {"file_path": "/b"}}]</tool_call>')
    assert calls(text) == [("Read", {"file_path": "/a"}), ("Read", {"file_path": "/b"})]


def test_tool_call_tag_scalar_json_is_skipped():
    assert calls('<tool_call>"just a string"</tool_call>') == []


def test_tool_call_tag_empty_is_skipped():
    assert calls("<tool_call>   </tool_call>") == []


def test_function_format_inside_tool_call_tag():
    text = ("<tool_call>\n<function=Bash>\n<parameter=command>\nls -la\n</parameter>\n"
            "</function>\n</tool_call>")
    assert calls(text) == [("Bash", {"command": "ls -la"})]


def test_garbled_json_inside_tool_call_tag_is_recovered():
    text = '<tool_call>{"name": "Bash", "parameter=command>cd /tmp && ls</parameter></tool_call>'
    assert calls(text) == [("Bash", {"command": "cd /tmp && ls"})]


def test_unrecoverable_tool_call_tag_yields_nothing():
    assert calls("<tool_call>{not json, no name}</tool_call>") == []


# ─── Format 2: <function=...> ────────────────────────────────────────────────

def test_function_parameter_format():
    text = ("<function=Edit><parameter=file_path>/a.py</parameter>"
            "<parameter=old_string>x</parameter><parameter=new_string>y</parameter></function>")
    assert calls(text) == [("Edit", {"file_path": "/a.py", "old_string": "x", "new_string": "y"})]


# ─── Format 3 / 3.5: <|tool_call|> and <tools> ───────────────────────────────

def test_pipe_tool_call_tags():
    text = '<|tool_call|>{"name": "Glob", "arguments": {"pattern": "*.py"}}<|/tool_call|>'
    assert calls(text) == [("Glob", {"pattern": "*.py"})]


def test_qwen25_tools_wrapper_with_parameters_key():
    text = '<tools>{"name": "Bash", "parameters": {"command": "pwd"}}</tools>'
    assert calls(text) == [("Bash", {"command": "pwd"})]


def test_qwen25_tools_wrapper_array():
    text = '<tools>[{"name": "Bash", "arguments": {"command": "a"}}, {"nope": 1}]</tools>'
    assert calls(text) == [("Bash", {"command": "a"})]


# ─── Format 3.6 / 3.7: fenced and bare JSON ──────────────────────────────────

def test_markdown_fence_alternate_keys():
    text = '```tool_call\n{"tool": "Read", "input": {"file_path": "/x"}}\n```'
    assert calls(text) == [("Read", {"file_path": "/x"})]


def test_markdown_fence_that_is_not_a_tool_call_is_left_alone():
    text = 'Example config:\n```json\n{"port": 4000}\n```'
    found, remaining = parse_tool_calls(text)
    assert found == []
    assert '"port": 4000' in remaining


def test_bare_json_back_to_back():
    text = ('{"name": "Bash", "arguments": {"command": "a"}}\n'
            '{"name": "Bash", "arguments": {"command": "b"}}')
    found, remaining = parse_tool_calls(text)
    assert [c["arguments"]["command"] for c in found] == ["a", "b"]
    assert remaining == ""


def test_plain_prose_is_not_a_tool_call():
    found, remaining = parse_tool_calls("The answer is 42.")
    assert found == []
    assert remaining == "The answer is 42."


# ─── Format 4: tagless garble ────────────────────────────────────────────────

def test_tagless_with_name():
    text = 'Sure. "name": "Bash" <parameter=command>ls</parameter>'
    found, remaining = parse_tool_calls(text)
    assert [(c["name"], c["arguments"]) for c in found] == [("Bash", {"command": "ls"})]
    assert remaining == "Sure."


@pytest.mark.parametrize("param,tool", [
    ("command", "Bash"), ("file_path", "Read"), ("pattern", "Glob"),
])
def test_tagless_name_inferred_from_parameter(param, tool):
    assert calls(f"<parameter={param}>v</parameter>") == [(tool, {param: "v"})]


# ─── Dedup and string arguments ──────────────────────────────────────────────

def test_identical_calls_are_deduplicated_but_parallel_calls_kept():
    one = '<tool_call>{"name": "Read", "arguments": {"file_path": "/a"}}</tool_call>'
    two = '<tool_call>{"name": "Read", "arguments": {"file_path": "/b"}}</tool_call>'
    assert calls(one + one + two) == [("Read", {"file_path": "/a"}), ("Read", {"file_path": "/b"})]


def test_openai_style_string_arguments_are_decoded():
    text = '<tool_call>{"name": "Bash", "arguments": "{\\"command\\": \\"ls\\"}"}</tool_call>'
    assert calls(text) == [("Bash", {"command": "ls"})]


@pytest.mark.parametrize("value,expected", [
    ('{"a": 1}', {"a": 1}),
    ("not json", "not json"),
    ("[1, 2]", "[1, 2]"),
    ({"a": 1}, {"a": 1}),
    (None, None),
])
def test_decode_string_args(value, expected):
    assert _decode_string_args(value) == expected


# ─── recover_garbled_tool_json ───────────────────────────────────────────────

def test_recover_pattern_a_parameter_equals():
    got = recover_garbled_tool_json('{"name": "Edit", "parameter=file_path>/a.py</parameter>')
    assert got == {"name": "Edit", "arguments": {"file_path": "/a.py"}}


def test_recover_pattern_b_parameter_underscore():
    got = recover_garbled_tool_json('{"name": "Bash", "<parameter_command>["rm -rf build"]')
    assert got == {"name": "Bash", "arguments": {"command": "rm -rf build"}}


def test_recover_pattern_c_broken_arguments_object():
    got = recover_garbled_tool_json('{"name": "Read", "arguments": {"file_path": "/x", "limit": "5"')
    assert got == {"name": "Read", "arguments": {"file_path": "/x", "limit": "5"}}


def test_recover_pattern_d_single_argument_tool():
    got = recover_garbled_tool_json('{"name": "Bash", ls -la /tmp"}')
    assert got == {"name": "Bash", "arguments": {"command": "ls -la /tmp"}}


def test_recover_without_a_name_gives_up():
    assert recover_garbled_tool_json('{"arguments": {"x": "y"}}') is None


def test_recover_unknown_tool_with_no_arguments_gives_up():
    assert recover_garbled_tool_json('{"name": "Mystery"}') is None


# ─── Format 0b: Gemma 4 call with the opening marker missing ─────────────────
# Gemma 4 31B 8-bit, 10/29, Claude Code asked for budget.html: 4 of 4 tries
# ended with the page printed as text and no file. The output had the closer
# and the <|"|> delimiters but no <|tool_call>call:Write{content: head.

CLAUDE_CODE_TOOLS = [
    {"name": "Bash", "input_schema": {"type": "object", "required": ["command"],
        "properties": {"command": {"type": "string"}, "timeout": {"type": "number"}}}},
    {"name": "Read", "input_schema": {"type": "object", "required": ["file_path"],
        "properties": {"file_path": {"type": "string"}, "limit": {"type": "number"}}}},
    {"name": "Write", "input_schema": {"type": "object", "required": ["file_path", "content"],
        "properties": {"file_path": {"type": "string"}, "content": {"type": "string"}}}},
    {"name": "Edit", "input_schema": {"type": "object",
        "required": ["file_path", "old_string", "new_string"],
        "properties": {"file_path": {"type": "string"}, "old_string": {"type": "string"},
                       "new_string": {"type": "string"}, "replace_all": {"type": "boolean"}}}},
]

PAGE = ('<!DOCTYPE html>\n<html lang="en">\n<head>\n    <title>Monthly Budget</title>\n'
        '    <style>body { font-family: system-ui; }</style>\n</head>\n<body>\n'
        '    <div class="total-row"><span class="total-amount">$2,780.00</span></div>\n'
        '<script>const x = {"a": 1};</script>\n</body>\n</html>\n')


def tcalls(text, tools=CLAUDE_CODE_TOOLS):
    found, rest = parse_tool_calls(text, tools)
    return [(c["name"], c["arguments"]) for c in found], rest


def test_budget_write_with_no_opener_and_no_first_key_is_recovered():
    # The tail on screen: ...</html>\n<|"|>,file_path:<|"|>budget.html<|"|>}<tool_call|>
    text = f'{PAGE}{Q},file_path:{Q}budget.html{Q}}}<tool_call|>'
    found, rest = tcalls(text)
    assert found == [("Write", {"file_path": "budget.html", "content": PAGE.rstrip("\n")})]
    assert rest == ""


def test_budget_write_with_name_but_no_opener_is_recovered():
    text = f'call:Write{{content:{Q}{PAGE}{Q},file_path:{Q}budget.html{Q}}}<tool_call|>'
    assert tcalls(text) == ([("Write", {"content": PAGE, "file_path": "budget.html"})], "")


def test_prose_before_a_named_call_stays_as_text():
    text = f'Here is the page.\nWrite{{file_path:{Q}b.html{Q},content:{Q}{PAGE}{Q}}}<tool_call|>'
    assert tcalls(text) == ([("Write", {"file_path": "b.html", "content": PAGE})],
                            "Here is the page.")


def test_nameless_argument_list_matched_to_the_one_tool_it_fits():
    text = f'{{file_path:{Q}a.py{Q},old_string:{Q}x{Q},new_string:{Q}y{Q}}}<tool_call|>'
    assert tcalls(text)[0] == [("Edit", {"file_path": "a.py", "old_string": "x", "new_string": "y"})]


def test_nameless_argument_list_that_fits_two_tools_is_not_guessed():
    # Two declared tools take the same arguments: no way to tell which was meant.
    tools = [{"name": "A", "input_schema": {"required": ["path"], "properties": {"path": {}}}},
             {"name": "B", "input_schema": {"required": ["path"], "properties": {"path": {}}}}]
    text = f'{{path:{Q}/x{Q}}}<tool_call|>'
    assert tcalls(text, tools)[0] == []


def test_undeclared_tool_name_is_not_recovered():
    text = f'call:Delete{{file_path:{Q}/x{Q},content:{Q}y{Q}}}<tool_call|>'
    found, rest = tcalls(text)
    assert found == [] and "<tool_call|>" in rest


def test_arguments_that_do_not_fit_the_schema_are_not_recovered():
    text = f'Write{{file_path:{Q}/x{Q},colour:{Q}y{Q}}}<tool_call|>'
    assert tcalls(text)[0] == []


def test_no_recovery_without_declared_tools():
    text = f'{PAGE}{Q},file_path:{Q}budget.html{Q}}}<tool_call|>'
    assert parse_tool_calls(text)[0] == []


def test_code_block_with_json_is_not_a_tool_call():
    text = ('Here is a config:\n```json\n{"file_path": "budget.html", "content": "<html></html>"}\n```\n'
            'Save it as config.json.')
    found, rest = tcalls(text)
    assert found == [] and rest == text


def test_prose_naming_a_tool_is_not_a_tool_call():
    text = "I would use Write{file_path, content} or Read to do that, then Bash to run it."
    found, rest = tcalls(text)
    assert found == [] and rest == text


def test_full_gemma4_call_still_wins_with_tools_declared():
    text = f'<|tool_call>call:Write{{file_path:{Q}a{Q},content:{Q}b{Q}}}<tool_call|>'
    assert tcalls(text) == ([("Write", {"file_path": "a", "content": "b"})], "")


def test_dangling_closer_counts_as_tool_intent_for_the_retry():
    from server import TOOL_INTENT_PHRASES
    assert any(p in f'{PAGE}{Q}}}<tool_call|>'.lower() for p in TOOL_INTENT_PHRASES)


# ─── <function=Name> with each argument as its own element ───────────────────
# Qwen 3.5 0.8B Q8_0 on llama.cpp (Android phone test, 10/30): "I'll create
# add.py" then this call, logged as "function-in-tag but no params" and sent
# on with no arguments; Claude Code stopped after 1 turn, 2 of 2 tries. The log
# kept the first 100 chars (through "<conte"); the rest follows that shape.
ADD_PY_PATH = "/data/data/com.termux/files/home/ccl-test/work/add.py"
QWEN_ADD_PY = (
    "I'll create a Python script that adds 2+3 and prints the result.\n\n"
    "<tool_call>\n<function=Write>\n"
    f"<file_path>{ADD_PY_PATH}</file_path>\n"
    "<content>\nresult = 2 + 3\nprint(result)\n</content>\n"
    "</function>\n</tool_call>"
)


def test_qwen_element_arguments_in_tool_call_tag_are_recovered():
    found, rest = tcalls(QWEN_ADD_PY)
    assert found == [("Write", {"file_path": ADD_PY_PATH,
                                "content": "result = 2 + 3\nprint(result)"})]
    assert rest == "I'll create a Python script that adds 2+3 and prints the result."


def test_qwen_element_arguments_without_tool_call_tag_are_recovered():
    text = (f"<function=Write>\n<file_path>/w/a.html</file_path>\n"
            f"<content>\n<div><content>x</content></div>\n</content>\n</function>")
    # The value's own markup stays inside the value.
    found, _ = tcalls(text)
    assert found[0][0] == "Write" and found[0][1]["file_path"] == "/w/a.html"
    assert found[0][1]["content"].startswith("<div><content>x")


def test_element_arguments_need_a_declared_tool_and_its_schema():
    # Format 2 still passes the bare <function=X> through with no arguments,
    # as before; what matters is that no argument is read out of the elements.
    undeclared = "<tool_call>\n<function=Upload>\n<file_path>/a</file_path>\n</function>\n</tool_call>"
    assert all(args == {} for _, args in tcalls(undeclared)[0])
    missing = "<tool_call>\n<function=Write>\n<file_path>/a</file_path>\n</function>\n</tool_call>"
    assert all(args == {} for _, args in tcalls(missing)[0])
    assert all(c["arguments"] == {} for c in parse_tool_calls(QWEN_ADD_PY)[0])  # no tools, no guess
