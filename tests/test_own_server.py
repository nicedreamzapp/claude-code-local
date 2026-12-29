"""bin/own-server.py: use a model server you already run, and get cleanly back off it."""
import http.server
import json
import os
import shutil
import socket
import stat
import subprocess
import sys
import threading

import pytest

from conftest import ROOT

TOOL = ROOT / "bin" / "own-server.py"
pytestmark = pytest.mark.skipif(os.name == "nt", reason="macOS and Linux only")
LAUNCHER = "Desktop/Claude Own Server.command" if sys.platform == "darwin" else ".local/bin/claude-own"
CONFIG = ".config/claude-code-local/own-server.json"


@pytest.fixture
def server():
    """A fake model server. Change .opts to make it behave differently."""
    opts = {"models": ["qwen"], "messages": True, "tool": True, "key": None, "ctx": 65536}
    seen = []

    class H(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def send(self, code, obj):
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def refused(self):
            if opts["key"] and self.headers.get("Authorization") != "Bearer " + opts["key"]:
                self.send(401, {"error": "bad key"})
                return True

        def do_GET(self):
            if self.refused():
                return
            if self.path == "/v1/models":
                self.send(200, {"data": [{"id": m} for m in opts["models"]]})
            elif self.path == "/api/ps" and opts["ctx"]:
                self.send(200, {"models": [{"name": m, "context_length": opts["ctx"]} for m in opts["models"]]})
            else:
                self.send(404, {})

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen.append((self.path, body))
            if self.refused():
                return
            if not opts["messages"]:
                return self.send(404, {"error": "not found"})
            block = ({"type": "tool_use", "id": "1", "name": "get_time", "input": {"city": "Paris"}}
                     if opts["tool"] else {"type": "text", "text": "noon"})
            self.send(200, {"type": "message", "content": [block]})

    s = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    s.opts, s.seen, s.url = opts, seen, f"http://127.0.0.1:{s.server_port}"
    yield s
    s.shutdown()
    s.server_close()


def tool(home, *args, **env):
    path = f"{home}/bin:{os.path.dirname(sys.executable)}:/usr/bin:/bin"
    return subprocess.run([sys.executable, str(TOOL), *args], stdin=subprocess.DEVNULL, text=True,
                          capture_output=True, timeout=60, env={"HOME": str(home), "PATH": path, **env})


def fake_claude(home):
    d = home / "bin"
    d.mkdir()
    (d / "claude").write_text(f"#!{sys.executable}\nimport json, os, sys\n"
                              "print('RAN ' + json.dumps({'argv': sys.argv[1:], 'env': dict(os.environ)}))\n")
    (d / "claude").chmod(0o755)


def ran(r):
    line = [x for x in r.stdout.splitlines() if x.startswith("RAN ")]
    assert line, r.stdout + r.stderr
    return json.loads(line[0][4:])


@pytest.mark.parametrize("suffix", ["", "/", "/v1", "/v1/", "/v1/messages"])
def test_setup_saves_a_clean_address(tmp_path, server, suffix):
    r = tool(tmp_path, "setup", server.url + suffix)
    assert r.returncode == 0, r.stdout + r.stderr
    cfg = json.loads((tmp_path / CONFIG).read_text())
    assert cfg == {"url": server.url, "model": "qwen", "key": "", "context": 65536}
    assert stat.S_IMODE((tmp_path / CONFIG).stat().st_mode) == 0o600
    assert os.access(tmp_path / LAUNCHER, os.X_OK)
    assert server.seen[0][0] == "/v1/messages" and server.seen[0][1]["tools"]


def test_address_without_a_scheme(tmp_path, server):
    assert tool(tmp_path, "setup", server.url.replace("http://", "")).returncode == 0
    assert json.loads((tmp_path / CONFIG).read_text())["url"] == server.url


def test_a_port_that_is_not_http(tmp_path):
    s = socket.create_server(("127.0.0.1", 0))

    def answer():
        c, _ = s.accept()
        c.recv(1000)
        c.sendall(b"SSH-2.0-nope\r\n")
        c.close()
    threading.Thread(target=answer, daemon=True).start()
    r = tool(tmp_path, "setup", f"http://127.0.0.1:{s.getsockname()[1]}")
    s.close()
    assert r.returncode == 1 and "Traceback" not in r.stderr


@pytest.mark.parametrize("bad", ["ftp://x", "http://", "http://h:notaport", "http://[::1", "http://u:p@h"])
def test_bad_address(tmp_path, bad):
    r = tool(tmp_path, "setup", bad)
    assert r.returncode == 1 and "server address" in r.stderr and "Traceback" not in r.stderr


def test_failed_setup_changes_nothing(tmp_path, server):
    server.opts["messages"] = False
    r = tool(tmp_path, "setup", server.url)
    assert r.returncode == 1 and "no /v1/messages" in r.stderr
    dead = tool(tmp_path, "setup", "http://127.0.0.1:1")
    assert dead.returncode == 1 and "Can't reach" in dead.stderr
    assert not (tmp_path / CONFIG).exists() and not (tmp_path / LAUNCHER).exists()


def test_several_models_need_a_choice(tmp_path, server):
    server.opts["models"] = ["a", "b"]
    r = tool(tmp_path, "setup", server.url)
    assert r.returncode == 1 and "a, b" in r.stderr
    assert tool(tmp_path, "setup", server.url, "--model", "b").returncode == 0
    assert json.loads((tmp_path / CONFIG).read_text())["model"] == "b"


def test_warnings(tmp_path, server):
    server.opts.update(ctx=4096, tool=False)
    out = tool(tmp_path, "setup", server.url).stdout
    assert "only 4096 tokens" in out and "didn't call the test tool" in out
    server.opts["ctx"] = 0
    assert "doesn't say how much context" in tool(tmp_path, "setup", server.url).stdout


def test_key(tmp_path, server):
    server.opts["key"] = "s3cret"
    assert "refused the key" in tool(tmp_path, "setup", server.url).stderr
    r = tool(tmp_path, "setup", server.url, CCL_SERVER_KEY="s3cret")
    assert r.returncode == 0 and "s3cret" not in r.stdout + r.stderr
    assert "s3cret" not in tool(tmp_path, "status").stdout


def test_run_points_only_that_claude_at_the_server(tmp_path, server):
    fake_claude(tmp_path)
    (tmp_path / ".claude").mkdir()
    (tmp_path / ".claude" / "settings.json").write_text('{"model": "opus"}')
    (tmp_path / ".zshrc").write_text("# mine\n")
    tool(tmp_path, "setup", server.url)
    got = ran(tool(tmp_path, "run", "-p", "hi there", ANTHROPIC_API_KEY="sk-real",
                   CLAUDE_CODE_USE_BEDROCK="1", CLAUDE_CODE_USE_MANTLE="1",
                   ANTHROPIC_UNIX_SOCKET="/x"))
    assert got["argv"] == ["--model", "qwen", "-p", "hi there"]
    env = got["env"]
    assert env["ANTHROPIC_BASE_URL"] == server.url and env["ANTHROPIC_AUTH_TOKEN"] == "local"
    assert env["ANTHROPIC_DEFAULT_HAIKU_MODEL"] == "qwen"
    assert env["CLAUDE_CODE_MAX_CONTEXT_TOKENS"] == "65536"
    assert "ANTHROPIC_API_KEY" not in env and not [k for k in env if k.startswith("CLAUDE_CODE_USE_")]
    assert "ANTHROPIC_UNIX_SOCKET" not in env
    # the promise: nothing of the user's own setup is edited
    assert (tmp_path / ".claude" / "settings.json").read_text() == '{"model": "opus"}'
    assert (tmp_path / ".zshrc").read_text() == "# mine\n"
    assert not (tmp_path / ".claude.json").exists()


def test_launcher_runs_it(tmp_path, server):
    fake_claude(tmp_path)
    tool(tmp_path, "setup", server.url)
    r = subprocess.run([str(tmp_path / LAUNCHER), "-c"], capture_output=True, text=True, timeout=60,
                       env={"HOME": str(tmp_path), "PATH": f"{tmp_path}/bin:/usr/bin:/bin"})
    assert ran(r)["argv"] == ["--model", "qwen", "-c"]


@pytest.mark.parametrize("where", [".claude/settings.json", "proj/.claude/settings.json",
                                   "proj/.claude/settings.local.json"])
@pytest.mark.parametrize("settings, name", [
    ({"env": {"ANTHROPIC_BASE_URL": "http://x"}}, "ANTHROPIC_BASE_URL"),
    ({"env": {"CLAUDE_CODE_USE_BEDROCK": "1"}}, "CLAUDE_CODE_USE_BEDROCK"),
    ({"apiKeyHelper": "echo sk-real"}, "apiKeyHelper")])
def test_run_refuses_when_settings_would_reroute_it(tmp_path, server, monkeypatch, where, settings, name):
    fake_claude(tmp_path)
    tool(tmp_path, "setup", server.url)
    (tmp_path / "proj" / "sub").mkdir(parents=True)
    f = tmp_path / where
    f.parent.mkdir(parents=True, exist_ok=True)
    monkeypatch.chdir(tmp_path / "proj" / "sub")
    f.write_text(json.dumps({"env": {"FOO": "1", "CLAUDE_CODE_USE_VERTEX": "0"}}))
    assert ran(tool(tmp_path, "run"))
    f.write_text(json.dumps(settings))
    r = tool(tmp_path, "run")
    assert r.returncode == 1 and name in r.stderr and str(f) in r.stderr and "RAN" not in r.stdout


@pytest.mark.parametrize("script", ["setup.sh", "install.sh"])
@pytest.mark.parametrize("args", [["--server"], ["--server="], ["--server", "--no-addons"],
                                  ["--server-model", "b"]])
def test_incomplete_flags_stop_with_a_message(tmp_path, script, args):
    r = subprocess.run(["bash", str(ROOT / script), *args], capture_output=True, text=True, timeout=30,
                       stdin=subprocess.DEVNULL, env={"HOME": str(tmp_path), "PATH": "/usr/bin:/bin"})
    assert r.returncode == 1 and "--server" in r.stdout and not list(tmp_path.iterdir())


def test_off_and_uninstall_remove_everything(tmp_path, server):
    tool(tmp_path, "setup", server.url)
    assert tool(tmp_path, "off").returncode == 0
    assert not (tmp_path / CONFIG).exists() and not (tmp_path / LAUNCHER).exists()
    assert "No server saved" in tool(tmp_path, "run").stderr
    assert tool(tmp_path, "off").returncode == 0

    tool(tmp_path, "setup", server.url)
    r = subprocess.run(["bash", str(ROOT / "uninstall.sh"), "--keep-models"], capture_output=True, text=True,
                       timeout=60, env={"HOME": str(tmp_path), "PATH": os.environ["PATH"], "CCL_PORT": "1"})
    assert r.returncode == 0, r.stdout + r.stderr
    assert not (tmp_path / CONFIG).exists() and not (tmp_path / LAUNCHER).exists()


def test_someone_elses_launcher_is_left_alone(tmp_path, server):
    p = tmp_path / LAUNCHER
    p.parent.mkdir(parents=True)
    p.write_text("mine")
    assert "left alone" in tool(tmp_path, "setup", server.url).stdout
    tool(tmp_path, "off")
    assert p.read_text() == "mine"


@pytest.mark.skipif(sys.platform != "darwin" or os.uname().machine != "arm64", reason="setup.sh is macOS only")
def test_setup_sh_server_flag_skips_the_model(tmp_path, server):
    fake_claude(tmp_path)
    (tmp_path / "bin" / "brew").write_text("#!/bin/bash\necho BREW-CALLED\n")
    (tmp_path / "bin" / "brew").chmod(0o755)
    r = subprocess.run([shutil.which("bash"), str(ROOT / "setup.sh"), "--server", server.url, "--server-model",
                        "qwen", "--no-addons"], capture_output=True, text=True, timeout=60,
                       env={"HOME": str(tmp_path), "PATH": f"{tmp_path}/bin:/usr/bin:/bin:/usr/sbin",
                            "KIT_NONINTERACTIVE": "1"})
    assert r.returncode == 0, r.stdout + r.stderr
    assert "BREW-CALLED" not in r.stdout and not (tmp_path / ".local" / "mlx-server").exists()
    assert json.loads((tmp_path / CONFIG).read_text())["model"] == "qwen"
    assert not (tmp_path / ".zshrc").exists()
