"""The harness boundary: whose session an id is, when a turn starts fresh
instead of resuming, and what the Codex adapter does around its CLI
(proved with a stand-in `codex` on PATH, so no model is called).
Run: python3 -m unittest test_harness -v"""
import json
import os
import stat
import tempfile
import textwrap
import unittest
from unittest import mock

import harness_claude
import harness_codex
import main
from shared import Turn

SESSION = "01a21e5e-5c1d-7093-b2f5-0108bd2a6d5b"


class FakeHarness:
    NAME = "codex"

    def __init__(self, path=None, state=(0, 0.0)):
        self.path, self.state = path, state

    def find_session(self, session_id):
        return self.path

    def session_state(self, path):
        return self.state


class SessionOwner(unittest.TestCase):
    def test_a_bare_id_is_a_claude_code_session(self):
        self.assertEqual(main.split_session("abc-123"), ("claude-code", "abc-123"))

    def test_a_prefixed_id_names_its_harness(self):
        self.assertEqual(main.split_session(f"codex:{SESSION}"), ("codex", SESSION))
        self.assertEqual(main.split_session("claude-code:abc"), ("claude-code", "abc"))

    def test_an_unknown_prefix_is_part_of_the_id(self):
        self.assertEqual(main.split_session("other:abc"), ("claude-code", "other:abc"))

    def test_empty_is_no_session(self):
        self.assertEqual(main.split_session(""), ("claude-code", ""))
        self.assertEqual(main.split_session(None), ("claude-code", ""))

    def test_reported_ids_round_trip(self):
        for harness in (harness_claude, harness_codex):
            reported = main.public_session(harness, SESSION)
            self.assertEqual(main.split_session(reported), (harness.NAME, SESSION))
        # Threads started before there was a choice keep working: bare stays bare.
        self.assertEqual(main.public_session(harness_claude, SESSION), SESSION)


class ReplacedReason(unittest.TestCase):
    def test_no_session_is_nothing_to_replace(self):
        self.assertEqual(main.replaced_reason(FakeHarness(), "codex", "", 0, 0), "")

    def test_another_harness_session_is_not_resumed(self):
        reason = main.replaced_reason(FakeHarness(path="/x"), "claude-code", "abc", 0, 0)
        self.assertIn("codex in place of claude-code", reason)

    def test_a_session_missing_from_the_runner_is_not_resumed(self):
        reason = main.replaced_reason(FakeHarness(path=None), "codex", "abc", 0, 0)
        self.assertIn("not on this runner", reason)

    def test_a_present_session_is_resumed(self):
        self.assertEqual(main.replaced_reason(FakeHarness(path="/x"), "codex", "abc", 0, 0), "")

    def test_limits_apply_to_a_present_session(self):
        harness = FakeHarness(path="/x", state=(500_000, 5.0))
        with mock.patch.object(main, "log"):
            self.assertEqual(main.replaced_reason(harness, "codex", "abc", 600_000, 0), "")
        self.assertIn("500,000", main.replaced_reason(harness, "codex", "abc", 400_000, 0))


class Instructions(unittest.TestCase):
    def build(self, harness, workdir):
        project = {"name": "Demo", "viewer": "ana"}
        synced = [{"rel": "README.md", "bytes": 20}]
        memory = [{"rel": "MEMORY.md", "bytes": 10}]
        return main.build_instructions(harness, workdir, "acme/demo", project, synced, "the user ana", "", "memory/", memory)[0]

    def setUp(self):
        self.workdir = tempfile.mkdtemp()
        os.makedirs(os.path.join(self.workdir, "context"))
        os.makedirs(os.path.join(self.workdir, "memory"))
        with open(os.path.join(self.workdir, "context", "README.md"), "w") as f:
            f.write("The codeword is MARIGOLD.\n")
        with open(os.path.join(self.workdir, "memory", "MEMORY.md"), "w") as f:
            f.write("- [Tone](tone.md): plain\n")

    def test_claude_imports_and_codex_inlines(self):
        claude = self.build(harness_claude, self.workdir)
        self.assertIn("@context/README.md", claude)
        self.assertNotIn("MARIGOLD", claude)
        codex = self.build(harness_codex, self.workdir)
        self.assertNotIn("@context/README.md", codex)
        self.assertIn("The codeword is MARIGOLD.", codex)
        self.assertIn("- [Tone](tone.md): plain", codex)

    def test_each_harness_names_its_own_tools(self):
        self.assertIn("Write the file with Write", self.build(harness_claude, self.workdir))
        codex = self.build(harness_codex, self.workdir)
        self.assertNotIn("with Write", codex)
        self.assertNotIn("WebFetch", codex)

    def test_a_large_file_is_named_not_inlined(self):
        with open(os.path.join(self.workdir, "context", "README.md"), "w") as f:
            f.write("x" * (harness_codex.INLINE_MAX_BYTES + 1))
        lines = harness_codex.include(self.workdir, "context/README.md")
        self.assertEqual(len(lines), 1)
        self.assertIn("cat context/README.md", lines[0])


class CodexRecords(unittest.TestCase):
    def rollout(self, home, session=SESSION):
        folder = os.path.join(home, "sessions", "2026", "11", "27")
        os.makedirs(folder)
        path = os.path.join(folder, f"rollout-2026-11-27T12-57-10-{session}.jsonl")
        events = [
            {"timestamp": "2026-11-27T18:57:10.000Z", "type": "session_meta", "payload": {"id": session}},
            self.count("2026-11-27T18:57:20.000Z", 20_000, 69_050, 57_856, 435),
            self.count("2026-11-27T18:57:44.000Z", 23_940, 116_838, 104_832, 525),
        ]
        with open(path, "w") as f:
            f.write("\n".join(json.dumps(e) for e in events) + "\n")
        return path

    def count(self, stamp, last, total, cached, out):
        return {
            "timestamp": stamp,
            "type": "event_msg",
            "payload": {
                "type": "token_count",
                "info": {
                    "last_token_usage": {"input_tokens": last},
                    "total_token_usage": {"input_tokens": total, "cached_input_tokens": cached, "output_tokens": out},
                },
                "rate_limits": {
                    "primary": {"used_percent": 12.4, "window_minutes": 300},
                    "secondary": {"used_percent": 3.0, "window_minutes": 10080},
                },
            },
        }

    def test_a_session_is_found_by_its_id_in_the_codex_home(self):
        with tempfile.TemporaryDirectory() as home, mock.patch.dict(os.environ, {"CODEX_HOME": home}):
            path = self.rollout(home)
            self.assertEqual(harness_codex.find_session(SESSION), path)
            self.assertIsNone(harness_codex.find_session("11111111-2222-7333-8444-555555555555"))
            self.assertIsNone(harness_codex.find_session("*"))
            self.assertIsNone(harness_codex.find_session(""))

    def test_size_is_the_last_step_and_idle_is_since_it(self):
        with tempfile.TemporaryDirectory() as home:
            path = self.rollout(home)
            now = 1795805864 + 30 * 60  # half an hour after 18:57:44Z
            tokens, idle = harness_codex.session_state(path, now=now)
            self.assertEqual(tokens, 23_940)
            self.assertAlmostEqual(idle, 30, delta=0.1)

    def test_an_empty_record_has_no_size(self):
        with tempfile.NamedTemporaryFile("w", suffix=".jsonl") as f:
            f.write(json.dumps({"type": "session_meta"}) + "\n")
            f.flush()
            self.assertEqual(harness_codex.session_state(f.name), (0, 0.0))

    def test_a_turn_is_the_growth_of_the_thread_totals(self):
        before = {"input_tokens": 69_050, "cached_input_tokens": 57_856, "output_tokens": 435}
        after = {"input_tokens": 116_838, "cached_input_tokens": 104_832, "output_tokens": 525}
        usage = harness_codex.turn_usage(before, after)
        self.assertEqual(usage["cache_read_input_tokens"], 46_976)
        self.assertEqual(usage["input_tokens"], 47_788 - 46_976)
        self.assertEqual(usage["output_tokens"], 90)
        self.assertIn("47788 in / 90 out", main.usage_line(usage))

    def test_the_allowance_is_said_in_windows(self):
        with tempfile.TemporaryDirectory() as home:
            limits = harness_codex.session_totals(self.rollout(home))["limits"]
        self.assertEqual(harness_codex.limits_line(limits), "12% of the 5 hour window, 3% of the 7 day window")
        self.assertEqual(harness_codex.limits_line({}), "")


class CodexWords(unittest.TestCase):
    def test_a_toml_string_survives_what_instructions_hold(self):
        text = 'He said "hi"\n\tpath C:\\x \u00e9 \U0001f600 \x7f end'
        encoded = harness_codex.toml_string(text)
        self.assertTrue(encoded.startswith('"') and encoded.endswith('"'))
        self.assertNotIn("\n", encoded)
        self.assertNotIn("\x7f", encoded)
        self.assertNotIn("\\ud83d", encoded)  # TOML has no surrogate pairs
        try:
            import tomllib
        except ImportError:  # Python older than 3.11
            return
        self.assertEqual(tomllib.loads(f"v = {encoded}")["v"], text)

    def test_the_profile_lets_only_the_notebook_be_written(self):
        with_notebook = " ".join(harness_codex.permission_flags(True))
        without = " ".join(harness_codex.permission_flags(False))
        self.assertIn('"memory" = "write"', with_notebook)
        self.assertNotIn("write", without)
        for flags in (with_notebook, without):
            self.assertIn('"." = "read"', flags)
            self.assertIn("network.enabled=false", flags)

    def test_changes_are_named_once_each(self):
        before = {"context/a.md": "1", "context/b.md": "1", "memory/x.md": "1"}
        now = {"context/a.md": "2", "context/b.md": "1", "memory/y.md": "1"}
        note = harness_codex.changes_note(before, now)
        self.assertIn("context/a.md (changed)", note)
        self.assertIn("memory/y.md (new)", note)
        self.assertIn("memory/x.md (removed)", note)
        self.assertNotIn("context/b.md", note)
        self.assertEqual(harness_codex.changes_note(now, dict(now)), "")

    def test_items_become_log_lines(self):
        line, error = harness_codex.describe_item({"type": "command_execution", "command": "cat a", "exit_code": 1, "aggregated_output": "no"})
        self.assertEqual(line, "[tool] shell cat a")
        self.assertEqual(error, "[tool error] exit 1: no")
        line, error = harness_codex.describe_item({"type": "mcp_tool_call", "server": "datatorch", "tool": "whoami", "arguments": {}, "error": {"message": "refused"}})
        self.assertEqual(line, "[tool] mcp__datatorch__whoami")
        self.assertEqual(error, "[tool error] refused")
        self.assertEqual(harness_codex.describe_item({"type": "reasoning"}), (None, None))


FAKE_CODEX = textwrap.dedent(
    """\
    #!/usr/bin/env python3
    # A stand-in for the codex CLI: says what it was asked, never calls a model.
    import json, os, sys
    args = sys.argv[1:]
    record = os.environ["FAKE_CODEX_RECORD"]
    mode = os.environ.get("FAKE_CODEX_MODE", "ok")
    if args[:2] == ["features", "list"]:
        print("apps stable true\\nmulti_agent stable true\\nshell_tool stable true")
        sys.exit(0)
    if args[0] == "sandbox":
        if mode == "open-sandbox":
            # A sandbox that confines nothing: run the probe as it is.
            os.execv("/bin/sh", ["/bin/sh", "-c", args[-1]])
        if mode == "no-sandbox":
            print("sandbox unavailable", file=sys.stderr)
            sys.exit(1)
        print("NOTEBOOK_WRITE\\nPROBE_DONE" if '"memory" = "write"' in " ".join(args) else "PROBE_DONE")
        sys.exit(0)
    with open(record, "w") as f:
        json.dump({"args": args, "stdin": sys.stdin.read(), "key": os.environ.get("DATATORCH_MCP_KEY"),
                   "leaked": sorted(k for k in os.environ if k in ("DATATORCH_API_KEY", "OPENAI_API_KEY", "SOME_TOKEN"))}, f)
    def emit(event): print(json.dumps(event), flush=True)
    emit({"type": "thread.started", "thread_id": "aaaa1111-2222-7333-8444-555555555555"})
    emit({"type": "turn.started"})
    if mode == "limit":
        emit({"type": "error", "message": "You've hit your usage limit."})
        emit({"type": "turn.failed", "error": {"message": "You've hit your usage limit."}})
        sys.exit(1)
    emit({"type": "item.completed", "item": {"type": "agent_message", "text": "I will look."}})
    emit({"type": "item.completed", "item": {"type": "command_execution", "command": "cat context/README.md", "exit_code": 0, "aggregated_output": "ok"}})
    emit({"type": "item.completed", "item": {"type": "agent_message", "text": "The answer a::b::c."}})
    emit({"type": "turn.completed", "usage": {"input_tokens": 10, "output_tokens": 2}})
    """
)


class CodexTurn(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.bin = os.path.join(self.tmp, "bin")
        self.workdir = os.path.join(self.tmp, "work")
        self.home = os.path.join(self.tmp, "codex-home")
        for folder in (self.bin, self.home, os.path.join(self.workdir, "context"), os.path.join(self.workdir, "memory")):
            os.makedirs(folder)
        cli = os.path.join(self.bin, "codex")
        with open(cli, "w") as f:
            f.write(FAKE_CODEX)
        os.chmod(cli, os.stat(cli).st_mode | stat.S_IEXEC)
        with open(os.path.join(self.workdir, "context", "README.md"), "w") as f:
            f.write("one\n")
        self.record = os.path.join(self.tmp, "record.json")
        self.env = {
            "PATH": self.bin + os.pathsep + os.environ.get("PATH", ""),
            "CODEX_HOME": self.home,
            "FAKE_CODEX_RECORD": self.record,
            "DATATORCH_API_KEY": "user-key",
            "OPENAI_API_KEY": "openai-key",
            "SOME_TOKEN": "token",
        }

    def turn(self, **changes):
        base = dict(
            workdir=self.workdir,
            message="hello",
            resume_id="",
            session_id="unused",
            model="gpt-test",
            max_turns=0,
            instructions='Be brief.\nSay "hi".',
            mcp_url="https://example.test/api/mcp/acme/demo",
            mcp_key="agent-key",
            notebook=True,
            reasoning_effort="",
        )
        return Turn(**{**base, **changes})

    def run_turn(self, mode="ok", **changes):
        logged = []
        env = {**self.env, "FAKE_CODEX_MODE": mode}
        with mock.patch.dict(os.environ, env), mock.patch.object(harness_codex, "log", logged.append):
            result = harness_codex.run_turn(self.turn(**changes))
        with open(self.record) as f:
            return result, json.load(f), logged

    def test_a_turn_reports_its_last_words_and_its_session(self):
        result, sent, logged = self.run_turn()
        self.assertEqual(result.reply, "The answer a::b::c.")
        self.assertFalse(result.is_error)
        self.assertEqual(result.session_id, "aaaa1111-2222-7333-8444-555555555555")
        self.assertEqual(result.transcript_lines, 6)
        self.assertEqual(result.steps, 2)
        self.assertIn("[tool] shell cat context/README.md", logged)
        self.assertEqual(sent["stdin"], "hello")

    def test_the_cli_gets_the_agent_key_and_none_of_the_runners(self):
        _, sent, _ = self.run_turn()
        self.assertEqual(sent["key"], "agent-key")
        self.assertEqual(sent["leaked"], [])
        joined = " ".join(sent["args"])
        self.assertNotIn("agent-key", joined)  # by variable name, never on the command line
        self.assertIn('env_http_headers={"datatorch-api-key" = "DATATORCH_MCP_KEY"}', joined)
        self.assertIn('shell_environment_policy.inherit="core"', joined)
        self.assertIn("--ignore-user-config", sent["args"])
        self.assertIn('approval_policy="never"', joined)

    def test_only_features_this_cli_knows_are_switched_off(self):
        _, sent, _ = self.run_turn()
        off = [sent["args"][i + 1] for i, a in enumerate(sent["args"]) if a == "--disable"]
        self.assertEqual(off, ["apps", "multi_agent"])

    def test_resume_names_the_session_and_keeps_the_message_on_stdin(self):
        _, sent, _ = self.run_turn(resume_id=SESSION)
        self.assertEqual(sent["args"][:3], ["exec", "resume", SESSION])
        self.assertEqual(sent["args"][-1], "-")

    def test_instructions_travel_as_one_toml_value(self):
        _, sent, _ = self.run_turn()
        value = next(a for a in sent["args"] if a.startswith("developer_instructions="))
        self.assertEqual(json.loads(value.split("=", 1)[1]), 'Be brief.\nSay "hi".')

    def test_a_resumed_session_is_told_what_changed_since_it_looked(self):
        first, _, _ = self.run_turn()
        with open(os.path.join(self.workdir, "context", "README.md"), "w") as f:
            f.write("two\n")
        _, sent, _ = self.run_turn(resume_id=first.session_id)
        self.assertIn("context/README.md (changed)", sent["stdin"])
        self.assertTrue(sent["stdin"].endswith("\n\nhello"))
        _, sent, _ = self.run_turn(resume_id=first.session_id)
        self.assertEqual(sent["stdin"], "hello")  # told once

    def test_a_usage_limit_is_an_error_with_its_sentence(self):
        result, _, _ = self.run_turn(mode="limit")
        self.assertTrue(result.is_error)
        self.assertIn("usage limit", result.reply)
        self.assertFalse(result.overflow)

    def test_a_sandbox_that_does_not_hold_stops_the_turn(self):
        if os.path.exists(self.record):
            os.remove(self.record)
        with mock.patch.dict(os.environ, {**self.env, "FAKE_CODEX_MODE": "open-sandbox"}), mock.patch.object(harness_codex, "log"):
            with self.assertRaises(SystemExit):
                harness_codex.run_turn(self.turn())
        self.assertFalse(os.path.exists(self.record), "the model was called although the sandbox did not hold")

    def test_a_sandbox_that_cannot_start_stops_the_turn(self):
        with mock.patch.dict(os.environ, {**self.env, "FAKE_CODEX_MODE": "no-sandbox"}), mock.patch.object(harness_codex, "log"):
            with self.assertRaises(SystemExit):
                harness_codex.run_turn(self.turn())
        self.assertFalse(os.path.exists(self.record))

    def test_a_personal_codex_home_is_said(self):
        with open(os.path.join(self.home, "AGENTS.md"), "w") as f:
            f.write("my own rules\n")
        _, _, logged = self.run_turn()
        self.assertTrue(any("holds its own AGENTS.md" in line for line in logged))
        os.remove(os.path.join(self.home, "AGENTS.md"))
        _, _, logged = self.run_turn()
        self.assertFalse(any("holds its own AGENTS.md" in line for line in logged))


FAKE_CLAUDE = textwrap.dedent(
    """\
    #!/usr/bin/env python3
    # A stand-in for the claude CLI: keeps a session file as Claude Code does
    # and says what it was asked, never calls a model.
    import json, os, sys
    args = sys.argv[1:]
    def after(flag): return args[args.index(flag) + 1] if flag in args else None
    session = after("--resume") or after("--session-id")
    mode = os.environ.get("FAKE_CLAUDE_MODE", "ok")
    with open(after("--mcp-config")) as f:
        mcp = json.load(f)
    with open(os.environ["FAKE_CLAUDE_RECORD"], "w") as f:
        json.dump({"args": args, "stdin": sys.stdin.read(), "mcp": mcp, "cwd": os.getcwd(),
                   "leaked": sorted(k for k in os.environ if k in ("DATATORCH_API_KEY", "OPENAI_API_KEY", "SOME_TOKEN")),
                   "login": os.environ.get("CLAUDE_CODE_OAUTH_TOKEN")}, f)
    folder = os.path.join(os.environ["CLAUDE_CONFIG_DIR"], "projects", "-work")
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, session + ".jsonl"), "a") as f:
        f.write(json.dumps({"type": "user", "n": 1}) + "\\n" + json.dumps({"type": "assistant", "n": 2}) + "\\n")
    def emit(event): print(json.dumps(event), flush=True)
    emit({"type": "system", "subtype": "init", "model": after("--model"), "mcp_servers": [{"name": "datatorch", "status": "connected"}], "tools": ["Read"]})
    emit({"type": "assistant", "message": {"content": [{"type": "text", "text": "Looking."}, {"type": "tool_use", "name": "Read", "input": {"file_path": "context/README.md"}}]}})
    if mode == "full":
        emit({"type": "result", "subtype": "success", "is_error": True, "result": "Prompt is too long", "session_id": session, "num_turns": 1, "usage": {}})
        sys.exit(1)
    emit({"type": "result", "subtype": "success", "is_error": False, "result": "Done.", "session_id": session, "num_turns": 2,
          "usage": {"input_tokens": 3, "cache_read_input_tokens": 100, "cache_creation_input_tokens": 7, "output_tokens": 9}})
    """
)


class ClaudeTurn(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.bin = os.path.join(self.tmp, "bin")
        self.workdir = os.path.join(self.tmp, "work")
        self.config = os.path.join(self.tmp, "claude-config")
        for folder in (self.bin, self.config, self.workdir):
            os.makedirs(folder)
        cli = os.path.join(self.bin, "claude")
        with open(cli, "w") as f:
            f.write(FAKE_CLAUDE)
        os.chmod(cli, os.stat(cli).st_mode | stat.S_IEXEC)
        self.record = os.path.join(self.tmp, "record.json")
        self.env = {
            "PATH": self.bin + os.pathsep + os.environ.get("PATH", ""),
            "CLAUDE_CONFIG_DIR": self.config,
            "FAKE_CLAUDE_RECORD": self.record,
            "CLAUDE_CODE_OAUTH_TOKEN": "claude-login",
            "DATATORCH_API_KEY": "user-key",
            "OPENAI_API_KEY": "openai-key",
            "SOME_TOKEN": "token",
        }

    def run_turn(self, mode="ok", **changes):
        base = dict(
            workdir=self.workdir,
            message="hello",
            resume_id="",
            session_id=SESSION,
            model="claude-test",
            max_turns=30,
            instructions="# Instructions\n",
            mcp_url="https://example.test/api/mcp/acme/demo",
            mcp_key="agent-key",
            notebook=True,
        )
        logged = []
        with mock.patch.dict(os.environ, {**self.env, "FAKE_CLAUDE_MODE": mode}), mock.patch.object(harness_claude, "log", logged.append):
            result = harness_claude.run_turn(Turn(**{**base, **changes}))
        with open(self.record) as f:
            return result, json.load(f), logged

    def pairs(self, args):
        return {a: args[i + 1] for i, a in enumerate(args[:-1]) if a.startswith("--")}

    def test_a_new_thread_starts_the_session_it_was_given(self):
        result, sent, logged = self.run_turn()
        flags = self.pairs(sent["args"])
        self.assertEqual(flags["--session-id"], SESSION)
        self.assertNotIn("--resume", sent["args"])
        self.assertEqual(flags["--model"], "claude-test")
        self.assertEqual(flags["--max-turns"], "30")
        self.assertEqual(result.reply, "Done.")
        self.assertEqual(result.session_id, SESSION)
        self.assertEqual((result.outcome, result.steps), ("success", 2))
        self.assertIn("110 in / 9 out", main.usage_line(result.usage))
        self.assertIn("[tool] Read context/README.md", logged)
        self.assertEqual(sent["stdin"], "hello")
        self.assertEqual(os.path.realpath(sent["cwd"]), os.path.realpath(self.workdir))

    def test_the_instructions_are_the_working_directorys_claude_md(self):
        self.run_turn(instructions="# Mine\n")
        with open(os.path.join(self.workdir, "CLAUDE.md")) as f:
            self.assertEqual(f.read(), "# Mine\n")

    def test_tools_are_the_listed_ones_and_writes_stay_in_the_notebook(self):
        _, sent, _ = self.run_turn()
        flags = self.pairs(sent["args"])
        self.assertEqual(flags["--tools"], "Read,Write,Edit,WebFetch,WebSearch")
        self.assertEqual(flags["--allowedTools"], "WebFetch,WebSearch,mcp__datatorch,Write(memory/**),Edit(memory/**)")
        self.assertEqual(flags["--disallowedTools"], "Write(context/**),Edit(context/**),Write(CLAUDE.md),Edit(CLAUDE.md)")
        self.assertEqual(flags["--setting-sources"], "project")
        self.assertIn("--strict-mcp-config", sent["args"])

    def test_without_a_notebook_nothing_can_be_written(self):
        _, sent, _ = self.run_turn(notebook=False)
        flags = self.pairs(sent["args"])
        self.assertEqual(flags["--tools"], "Read,WebFetch,WebSearch")
        self.assertEqual(flags["--allowedTools"], "WebFetch,WebSearch,mcp__datatorch")
        self.assertNotIn("--disallowedTools", sent["args"])

    def test_the_key_lives_in_a_file_only_for_the_turn(self):
        _, sent, _ = self.run_turn()
        server = sent["mcp"]["mcpServers"]["datatorch"]
        self.assertEqual(server["headers"], {"datatorch-api-key": "agent-key"})
        self.assertEqual(server["url"], "https://example.test/api/mcp/acme/demo")
        path = self.pairs(sent["args"])["--mcp-config"]
        self.assertFalse(os.path.exists(path), "the MCP config outlived the turn")
        self.assertFalse(os.path.realpath(path).startswith(os.path.realpath(self.workdir)))
        self.assertEqual(sent["leaked"], [])
        self.assertEqual(sent["login"], "claude-login")

    def test_a_resumed_turn_records_only_its_own_lines(self):
        first, _, _ = self.run_turn()
        self.assertEqual(first.transcript_lines, 2)
        second, sent, _ = self.run_turn(resume_id=SESSION, session_id="ignored")
        self.assertEqual(self.pairs(sent["args"])["--resume"], SESSION)
        self.assertNotIn("--session-id", sent["args"])
        self.assertEqual(second.transcript_lines, 2)
        self.assertEqual(second.transcript.count(b"\n"), 2)

    def test_a_full_session_is_reported_as_overflow(self):
        result, _, _ = self.run_turn(mode="full", resume_id=SESSION)
        self.assertTrue(result.is_error)
        self.assertTrue(result.overflow)

    def test_a_missing_session_is_not_found(self):
        with mock.patch.dict(os.environ, self.env):
            self.assertIsNone(harness_claude.find_session("11111111-2222-7333-8444-555555555555"))


if __name__ == "__main__":
    unittest.main()
