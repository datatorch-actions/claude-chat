"""The Codex harness: one turn through headless `codex exec`.

Codex has no tool list to narrow: its agent works through a shell. What
the turn allows is enforced by Codex's OS sandbox instead (Seatbelt on
macOS, Landlock and bubblewrap on Linux), under a permission profile this
adapter passes on the command line:

- the shell reads the working directory and the system's own files, and
  nothing else of the machine (not the home directory, not Codex's login);
- it writes only inside memory/, and only when the agent has a notebook;
- it has no network. The project's MCP server is called by the Codex
  process itself, outside the sandbox, with the key in a variable the
  shell never inherits;
- the runner user's own Codex config is ignored, and the desktop features
  that would hand the agent that person's connected apps, plugins, browser
  or computer are switched off.

Before every turn the adapter proves the sandbox on this runner (see
prove_sandbox) and fails the turn if it does not hold, so a machine where
Codex cannot confine the agent never runs one.

Codex's own web tool runs on OpenAI's side, not in the shell, so the
agent can look things up on the web as the Claude harness's agent can.

Two things of the runner user's Codex home still reach the agent, because
Codex has no switch for them: its global AGENTS.md and its skills. A
runner meant for agents should have its own home: set CODEX_HOME in the
runner's environment and run `codex login` once with it.

Codex reads its instructions when a session starts and never again, so a
resumed session does not see what changed in context/ or the notebook
since. The adapter remembers what each session last saw (.sessions/ in
the working directory) and opens a resumed turn by naming the files that
changed, for the agent to read again.
"""

import calendar
import glob
import hashlib
import json
import os
import shutil
import subprocess
import time

from shared import (
    MCP_SERVER,
    MEMORY_LOCAL_DIR,
    Result,
    Turn,
    child_environment,
    elapsed_ms,
    fail,
    log,
)

NAME = "codex"
# Pinned: the CLI's own default, and a person's config, may be the dearest
# model, and a subscription's allowance is shared with that person's own use.
DEFAULT_MODEL = "gpt-6.1-terra"
PROFILE = "datatorch"
# The MCP key's name in the Codex process's environment. The agent's shell
# does not inherit it (shell_environment_policy below).
KEY_ENV = "DATATORCH_MCP_KEY"
# An API-billed operator's key. A subscription needs none: Codex reads its
# own login from its home.
CHILD_ENV_KEEP = {"CODEX_API_KEY"}
# Largest file the instructions carry inline; a larger one is named instead.
INLINE_MAX_BYTES = 64 * 1024
# What each session last saw of the folders its instructions were built from.
SESSIONS_DIR = ".sessions"
WATCHED_FOLDERS = ("context", MEMORY_LOCAL_DIR)
# Features of the Codex desktop build that reach past the turn: the runner
# user's connected apps and plugins, a browser, the computer, other agents.
# Only those this CLI version knows are switched off (an unknown name is an
# error).
OFF_FEATURES = (
    "apps",
    "plugins",
    "remote_plugin",
    "plugin_sharing",
    "plugin_discovery_prefetch",
    "tool_suggest",
    "skill_search",
    "skill_mcp_dependency_install",
    "multi_agent",
    "multi_agent_v2",
    "browser_use",
    "browser_use_external",
    "browser_use_full_cdp_access",
    "in_app_browser",
    "in_app_chat",
    "in_app_local_automation",
    "computer_use",
    "image_generation",
    "hooks",
    "goals",
    "memories",
)

# The lines of the agent's instructions that name this harness's tools.
WORDS = {
    "reach": (
        "- Your shell reads inside this directory only and has no network; your web tool "
        "reaches the web. Do the work yourself: do not start other agents."
    ),
    "no_notebook": (
        "- You cannot write files. If something in context/ is wrong or stale, "
        "say exactly what should change and why."
    ),
    "notebook": (
        f"- The only place you may write is `{MEMORY_LOCAL_DIR}/`, your memory notebook "
        "(see Memory below). If something in context/ is wrong or stale, say exactly what "
        "should change and why; a decision on it goes through the project's context-edit "
        "door, never into memory."
    ),
    "write_file": "Write the file",
}


def include(workdir: str, rel: str) -> list:
    """How the instructions pull a file of the working directory in. Codex
    imports nothing by itself, so the file's text goes in as it is now."""
    path = os.path.join(workdir, *rel.split("/"))
    try:
        with open(path, "rb") as f:
            content = f.read()
    except OSError:
        return [f"(`{rel}` could not be read when this turn started.)"]
    if len(content) > INLINE_MAX_BYTES:
        return [f"(`{rel}` is {len(content) // 1024} KB: read it with `cat {rel}` when it is relevant.)"]
    return [f"### {rel}", "", content.decode("utf-8", "replace").rstrip(), ""]


def find_cli() -> str:
    found = shutil.which("codex")
    if found:
        return found
    for fallback in (
        os.path.expanduser("~/.local/bin/codex"),
        # The ChatGPT desktop app carries the CLI without putting it on PATH.
        "/Applications/ChatGPT.app/Contents/Resources/codex-cli/bin/codex",
    ):
        if os.path.exists(fallback):
            return fallback
    fail(
        "codex CLI not found on PATH. Install it on the runner "
        "(npm install -g @openai/codex) and run `codex login` once."
    )


def codex_home() -> str:
    return os.getenv("CODEX_HOME") or os.path.expanduser("~/.codex")


def session_store() -> str:
    """Where this harness keeps its sessions, for a log line."""
    return codex_home()


def has_personal_instructions(home: str) -> bool:
    """True when the Codex home holds a global AGENTS.md or any skill:
    the two things of a person's setup Codex gives the agent regardless."""
    try:
        if os.path.getsize(os.path.join(home, "AGENTS.md")) > 0:
            return True
    except OSError:
        pass
    try:
        return any(not name.startswith(".") for name in os.listdir(os.path.join(home, "skills")))
    except OSError:
        return False


def find_session(session_id: str):
    """The session's rollout file on this runner, or None."""
    if not session_id or any(c in session_id for c in "*?[]/\\"):
        return None
    matches = glob.glob(
        os.path.join(codex_home(), "sessions", "**", f"rollout-*-{session_id}.jsonl"), recursive=True
    )
    return max(matches, key=os.path.getmtime) if matches else None


def session_totals(path) -> dict:
    """What a session's record says of its size: the input its last step
    sent (`last`), the thread's running totals (`total`), when that was
    (`stamp`), and the login's allowance (`limits`). Empty when it holds
    no step to read."""
    found = {}
    if not path:
        return found
    try:
        with open(path, "rb") as f:
            for line in f:
                if b'"token_count"' not in line:
                    continue
                try:
                    event = json.loads(line)
                except ValueError:
                    continue
                payload = event.get("payload") or {}
                info = payload.get("info") or {}
                if payload.get("type") != "token_count" or not info:
                    continue
                found = {
                    "last": int((info.get("last_token_usage") or {}).get("input_tokens") or 0),
                    "total": info.get("total_token_usage") or {},
                    "stamp": event.get("timestamp"),
                    "limits": payload.get("rate_limits") or {},
                }
    except OSError:
        return {}
    return found


def session_state(path, now: float = None):
    """How large a session is and how long it has sat: (tokens, minutes).
    Tokens are what its last step sent to the model, which is what resuming
    it sends again. (0, 0) when the record holds no step to read."""
    totals = session_totals(path)
    if not totals.get("last"):
        return 0, 0.0
    last = None
    if totals.get("stamp"):
        try:
            last = calendar.timegm(time.strptime(str(totals["stamp"])[:19], "%Y-%m-%dT%H:%M:%S"))
        except ValueError:
            last = None
    if last is None:
        last = os.path.getmtime(path)
    now = time.time() if now is None else now
    return totals["last"], max(0.0, (now - last) / 60)


def snapshot(workdir: str) -> dict:
    """What the agent's folders hold right now: path -> content hash."""
    found = {}
    for folder in WATCHED_FOLDERS:
        base = os.path.join(workdir, folder)
        for root, dirs, files in os.walk(base):
            dirs[:] = [d for d in dirs if not d.startswith(".")]
            for name in files:
                if name.startswith("."):
                    continue
                path = os.path.join(root, name)
                try:
                    with open(path, "rb") as f:
                        digest = hashlib.sha256(f.read()).hexdigest()
                except OSError:
                    continue
                found[os.path.relpath(path, workdir).replace(os.sep, "/")] = digest
    return found


def snapshot_path(workdir: str, session_id: str):
    if not session_id or not all(c.isalnum() or c == "-" for c in session_id):
        return None
    return os.path.join(workdir, SESSIONS_DIR, f"codex-{session_id}.json")


def load_snapshot(workdir: str, session_id: str):
    """What the session last saw, or None when it left no note of it."""
    path = snapshot_path(workdir, session_id)
    try:
        with open(path, encoding="utf-8") as f:
            seen = json.load(f)
        return seen if isinstance(seen, dict) else None
    except (OSError, ValueError, TypeError):
        return None


def save_snapshot(workdir: str, session_id: str, seen: dict):
    path = snapshot_path(workdir, session_id)
    if not path:
        return
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(seen, f)
    except OSError as ex:
        log(f"[session] could not note what session {session_id} saw ({ex})")


def changes_note(before: dict, now: dict) -> str:
    """The opening of a resumed turn when the agent's folders changed since
    its session last looked; empty when they did not."""
    parts = [f"{rel} (changed)" for rel in sorted(now) if rel in before and before[rel] != now[rel]]
    parts += [f"{rel} (new)" for rel in sorted(now) if rel not in before]
    parts += [f"{rel} (removed)" for rel in sorted(before) if rel not in now]
    if not parts:
        return ""
    return (
        "(Note from the chat runner: since your last turn in this session these files changed in "
        f"the project: {', '.join(parts)}. What you remember of them is out of date; read them "
        "again before you rely on them. Do not mention this note.)"
    )


def turn_usage(before: dict, after: dict) -> dict:
    """A turn's own tokens, in the shape shared.usage_line reads. Codex
    reports a thread's running totals, and counts cached input inside
    input, so a turn is the difference and uncached input is what is left."""

    def grew(name):
        return max(0, int(after.get(name) or 0) - int(before.get(name) or 0))

    read, written = grew("cached_input_tokens"), grew("cache_write_input_tokens")
    return {
        "input_tokens": max(0, grew("input_tokens") - read - written),
        "cache_read_input_tokens": read,
        "cache_creation_input_tokens": written,
        "output_tokens": grew("output_tokens"),
    }


def limits_line(limits: dict) -> str:
    """How much of the login's allowance is used, when Codex says."""
    parts = []
    for name in ("primary", "secondary"):
        window = limits.get(name) or {}
        if window.get("used_percent") is None:
            continue
        minutes = int(window.get("window_minutes") or 0)
        span = f"{minutes // 1440} day" if minutes >= 1440 else f"{minutes // 60} hour"
        parts.append(f"{float(window['used_percent']):.0f}% of the {span} window")
    return ", ".join(parts)


def toml_string(value: str) -> str:
    """A TOML basic string. JSON's escapes are TOML's, save that TOML has
    no surrogate pairs (so non-ASCII stays as it is) and forbids a raw DEL."""
    return json.dumps(value, ensure_ascii=False).replace("\x7f", "\\u007f")


def known_features(cli: str) -> set:
    try:
        out = subprocess.run([cli, "features", "list"], capture_output=True, text=True, timeout=30).stdout
    except (OSError, subprocess.SubprocessError):
        return set()
    return {line.split()[0] for line in out.splitlines() if line.strip()}


def permission_flags(notebook: bool) -> list:
    """The profile: what the agent's shell may read and write."""
    roots = '"." = "read"' + (f', "{MEMORY_LOCAL_DIR}" = "write"' if notebook else "")
    return [
        "-c",
        f'permissions.{PROFILE}.filesystem={{":minimal" = "read", ":workspace_roots" = {{{roots}}}}}',
        "-c",
        f"permissions.{PROFILE}.network.enabled=false",
        "-c",
        f'default_permissions="{PROFILE}"',
    ]


def prove_sandbox(cli: str, workdir: str, notebook: bool):
    """Run a probe inside the sandbox this turn's agent would get, and fail
    the turn unless it is refused what the agent must be refused: reading
    the runner user's home, and writing anywhere in the working directory
    but the notebook."""
    home = os.path.expanduser("~")
    mark = f".dt-probe-{os.getpid()}"
    script = (
        f'ls "{home}" >/dev/null 2>&1 && echo HOME_READ; '
        f"(echo x > {mark}) 2>/dev/null && echo ROOT_WRITE; rm -f {mark} 2>/dev/null; "
        f"(echo x > {MEMORY_LOCAL_DIR}/{mark}) 2>/dev/null && echo NOTEBOOK_WRITE; "
        f"rm -f {MEMORY_LOCAL_DIR}/{mark} 2>/dev/null; echo PROBE_DONE"
    )
    try:
        done = subprocess.run(
            [cli, "sandbox", "-C", workdir, *permission_flags(notebook), "-P", PROFILE, "--", "/bin/sh", "-c", script],
            cwd=workdir,
            capture_output=True,
            text=True,
            timeout=60,
        )
    except (OSError, subprocess.SubprocessError) as ex:
        fail(f"Codex could not start its sandbox on this runner ({ex}); the turn was not run.")
    seen = set(done.stdout.split())
    if "PROBE_DONE" not in seen:
        fail(
            "Codex could not start its sandbox on this runner, so the agent could not be "
            f"confined and the turn was not run. {done.stderr.strip()[-400:]}"
        )
    broken = []
    if "HOME_READ" in seen:
        broken.append("the agent's shell could read the runner user's home directory")
    if "ROOT_WRITE" in seen:
        broken.append("the agent's shell could write outside its notebook")
    if notebook and "NOTEBOOK_WRITE" not in seen:
        broken.append("the agent's shell could not write its notebook")
    if not notebook and "NOTEBOOK_WRITE" in seen:
        broken.append("the agent's shell could write although it has no notebook")
    if broken:
        fail("Codex's sandbox does not hold on this runner: " + "; ".join(broken) + ". The turn was not run.")


def command(turn: Turn, cli: str) -> list:
    cmd = [cli, "exec"]
    if turn.resume_id:
        cmd += ["resume", turn.resume_id]
    cmd += [
        "--json",
        # The runner user's own config (model, MCP servers, approvals) is
        # not the agent's; their login still is.
        "--ignore-user-config",
        "--skip-git-repo-check",
        "-m",
        turn.model,
        *permission_flags(turn.notebook),
        # Headless: nothing can answer a prompt, so what the profile does
        # not allow is refused.
        "-c",
        'approval_policy="never"',
        # The agent's shell gets a bare environment: none of the runner's
        # keys, and not the MCP key this process holds.
        "-c",
        'shell_environment_policy.inherit="core"',
        # No AGENTS.md of the working directory: the instructions go in
        # with every start, so a resumed session gets this turn's copy.
        "-c",
        "project_doc_max_bytes=0",
        "-c",
        f"developer_instructions={toml_string(turn.instructions)}",
        "-c",
        f"mcp_servers.{MCP_SERVER}.url={toml_string(turn.mcp_url)}",
        "-c",
        f'mcp_servers.{MCP_SERVER}.env_http_headers={{"datatorch-api-key" = "{KEY_ENV}"}}',
        # The project's own tools are the agent's to call: the key's role
        # is the limit, as it is for every other caller of that server.
        "-c",
        f'mcp_servers.{MCP_SERVER}.default_tools_approval_mode="approve"',
    ]
    if turn.reasoning_effort:
        cmd += ["-c", f"model_reasoning_effort={toml_string(turn.reasoning_effort)}"]
    known = known_features(cli)
    for feature in OFF_FEATURES:
        if feature in known:
            cmd += ["--disable", feature]
    # The message comes on stdin.
    return cmd + ["-"]


def describe_item(item: dict):
    """(log line, error line or None) for one finished item of a turn."""
    kind = item.get("type")
    if kind == "agent_message":
        text = (item.get("text") or "").strip()
        return (f"[agent] {text[:400]}" if text else None), None
    if kind == "command_execution":
        line = f"[tool] shell {str(item.get('command') or '')[:160]}".rstrip()
        code = item.get("exit_code")
        error = None
        if code not in (0, None):
            error = f"[tool error] exit {code}: {str(item.get('aggregated_output') or '').strip()[:300]}"
        return line, error
    if kind == "mcp_tool_call":
        args = item.get("arguments")
        detail = json.dumps(args)[:160] if args else ""
        line = f"[tool] mcp__{item.get('server')}__{item.get('tool')} {detail}".rstrip()
        failure = item.get("error")
        error = None
        if failure:
            text = failure.get("message") if isinstance(failure, dict) else str(failure)
            error = f"[tool error] {str(text)[:300]}"
        return line, error
    if kind in ("reasoning", None):
        return None, None
    return f"[tool] {kind}", None


def run_codex(cmd: list, message: str, workdir: str, env: dict):
    """Run one turn, streaming events to the log. Returns what the stream
    said: {thread_id, reply, failure, completed, tools, lines, stderr, code}."""
    seen = {"thread_id": "", "reply": "", "failure": "", "completed": False, "tools": 0, "lines": []}
    first_item = True
    launched = time.monotonic()
    proc = subprocess.Popen(
        cmd,
        cwd=workdir,
        env=env,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    # The message goes in on stdin, never argv: no flag parsing of a
    # message that starts with "-", no argv size limit.
    proc.stdin.write(message)
    proc.stdin.close()
    for raw in proc.stdout:
        line = raw.strip()
        if not line:
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            log(line)
            continue
        seen["lines"].append(raw if raw.endswith("\n") else raw + "\n")
        etype = event.get("type")
        if etype == "thread.started":
            seen["thread_id"] = event.get("thread_id") or ""
            log(f"[init] codex thread {seen['thread_id']}")
        elif etype == "item.completed":
            item = event.get("item") or {}
            if first_item:
                first_item = False
                log(f"[startup] cli_to_first_assistant_ms={elapsed_ms(launched)} first_assistant_unix_ms={time.time_ns() // 1_000_000}")
            if item.get("type") == "agent_message" and (item.get("text") or "").strip():
                # A turn may speak before it works; its answer is what it says last.
                seen["reply"] = item["text"].strip()
            elif item.get("type") not in ("reasoning", None):
                seen["tools"] += 1
            for text in describe_item(item):
                if text:
                    log(text)
        elif etype == "turn.completed":
            seen["completed"] = True
        elif etype in ("turn.failed", "error"):
            error = event.get("error") if etype == "turn.failed" else event
            text = (error or {}).get("message") if isinstance(error, dict) else str(error)
            seen["failure"] = str(text or "the turn failed")
    seen["code"] = proc.wait()
    seen["stderr"] = proc.stderr.read()[-2000:]
    proc.stdout.close()
    proc.stderr.close()
    return seen


def context_overflow(text: str) -> bool:
    text = (text or "").lower()
    return "context window" in text or "context_window_exceeded" in text or "context length" in text


def run_turn(turn: Turn) -> Result:
    cli = find_cli()
    home = codex_home()
    if has_personal_instructions(home):
        log(
            f"[codex] {home} holds its own AGENTS.md or skills, which Codex also gives the agent. "
            "Give the runner its own Codex home (CODEX_HOME) to keep a person's instructions out."
        )
    prove_started = time.monotonic()
    prove_sandbox(cli, turn.workdir, turn.notebook)
    log(f"[startup] sandbox_probe_ms={elapsed_ms(prove_started)}")

    message = turn.message
    if turn.resume_id:
        last_seen = load_snapshot(turn.workdir, turn.resume_id)
        note = changes_note(last_seen, snapshot(turn.workdir)) if last_seen is not None else ""
        if note:
            log(f"[session] the resumed session is told what changed: {note[note.index('project: ') + 9 : note.index('. What')]}")
            message = f"{note}\n\n{message}"

    before = session_totals(find_session(turn.resume_id)) if turn.resume_id else {}
    env = child_environment(os.environ, CHILD_ENV_KEEP)
    env[KEY_ENV] = turn.mcp_key
    seen = run_codex(command(turn, cli), message, turn.workdir, env)
    if not seen["lines"]:
        log("No events from codex CLI.")
        fail(seen["stderr"] or "codex exited without output.")

    session_id = seen["thread_id"] or turn.resume_id or turn.session_id
    # After the turn, so the agent's own writes are not news to it next time.
    save_snapshot(turn.workdir, session_id, snapshot(turn.workdir))
    is_error = bool(seen["failure"]) or not seen["completed"] or seen["code"] != 0
    reply = seen["reply"]
    if is_error:
        reply = seen["failure"] or reply or seen["stderr"]
    after = session_totals(find_session(session_id)) if session_id else {}
    if after.get("limits"):
        used = limits_line(after["limits"])
        if used:
            log(f"[usage] this Codex login has used {used}")
    return Result(
        reply=reply,
        is_error=is_error,
        session_id=session_id,
        outcome="error" if is_error else "success",
        steps=seen["tools"] + 1,
        usage=turn_usage(before.get("total") or {}, after.get("total") or {}),
        overflow=is_error and context_overflow(f"{reply}\n{seen['stderr']}"),
        stderr_tail=seen["stderr"],
        transcript="".join(seen["lines"]).encode("utf-8"),
        transcript_lines=len(seen["lines"]),
    )
