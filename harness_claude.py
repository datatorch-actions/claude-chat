"""The Claude Code harness: one turn through headless `claude -p`.

What the turn allows, as Claude Code enforces it: only the listed
built-in tools exist in the session at all (no Bash); Read is confined to
the working directory by the headless default; Write and Edit exist only
with a notebook and are allowed only inside memory/; only the project's
MCP server is loaded; the runner user's own settings are ignored; and the
process inherits none of the runner's credentials but its own login.
"""

import calendar
import glob
import json
import os
import shutil
import subprocess
import tempfile
import time

from shared import (
    MCP_SERVER,
    MEMORY_LOCAL_DIR,
    Result,
    Turn,
    child_environment,
    count_lines,
    elapsed_ms,
    fail,
    log,
)

NAME = "claude-code"
INSTRUCTIONS_FILE = "CLAUDE.md"
# Pinned rather than the CLI default, which differs per runner machine.
DEFAULT_MODEL = "claude-opus-5-5"
BUILTIN_TOOLS = "Read,WebFetch,WebSearch"
MEMORY_TOOLS = "Read,Write,Edit,WebFetch,WebSearch"
CHILD_ENV_KEEP = {"CLAUDE_CODE_OAUTH_TOKEN", "ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN"}

# The lines of the agent's instructions that name this harness's tools.
WORDS = {
    "reach": "- Read works inside this directory only. WebFetch and WebSearch reach the web.",
    "no_notebook": (
        "- You cannot run shell commands or write files. If something in context/ "
        "is wrong or stale, say exactly what should change and why."
    ),
    "notebook": (
        f"- You cannot run shell commands. The only place you may write is `{MEMORY_LOCAL_DIR}/`, "
        "your memory notebook (see Memory below). If something in context/ is wrong or stale, say "
        "exactly what should change and why; a decision on it goes through the project's "
        "context-edit door, never into memory."
    ),
    "write_file": "Write the file with Write",
}


def include(workdir: str, rel: str) -> list:
    """How the instructions pull a file of the working directory in: Claude
    Code imports `@path` lines of CLAUDE.md itself, on every start."""
    return [f"@{rel}"]


def find_cli() -> str:
    found = shutil.which("claude")
    if found:
        return found
    fallback = os.path.expanduser("~/.local/bin/claude")
    if os.path.exists(fallback):
        return fallback
    fail(
        "claude CLI not found on PATH or in ~/.local/bin. "
        "Install it on the runner: curl -fsSL https://claude.ai/install.sh | bash"
    )


def config_dir() -> str:
    return os.getenv("CLAUDE_CONFIG_DIR") or os.path.expanduser("~/.claude")


def session_store() -> str:
    """Where this harness keeps its sessions, for a log line."""
    return config_dir()


def find_session(session_id: str):
    """The session's transcript on this runner, or None."""
    matches = glob.glob(os.path.join(config_dir(), "projects", "*", f"{session_id}.jsonl"))
    return max(matches, key=os.path.getmtime) if matches else None


def session_state(path, now: float = None):
    """How large a session is and how long it has sat: (tokens, minutes).
    Tokens are what its last step sent to the model (fresh, cache-read and
    cache-written input together), which is what resuming it sends again.
    (0, 0) when the transcript holds no step to read."""
    tokens, stamp = 0, None
    try:
        with open(path, "rb") as f:
            for line in f:
                if b'"usage"' not in line:
                    continue
                try:
                    event = json.loads(line)
                except ValueError:
                    continue
                if event.get("type") != "assistant" or event.get("isSidechain"):
                    continue
                usage = (event.get("message") or {}).get("usage") or {}
                size = (
                    int(usage.get("input_tokens") or 0)
                    + int(usage.get("cache_read_input_tokens") or 0)
                    + int(usage.get("cache_creation_input_tokens") or 0)
                )
                if size:
                    tokens, stamp = size, event.get("timestamp")
        if not tokens:
            return 0, 0.0
        last = None
        if stamp:
            try:
                last = calendar.timegm(time.strptime(str(stamp)[:19], "%Y-%m-%dT%H:%M:%S"))
            except ValueError:
                last = None
        if last is None:
            last = os.path.getmtime(path)
        now = time.time() if now is None else now
        return tokens, max(0.0, (now - last) / 60)
    except OSError:
        return 0, 0.0


def context_overflow(reply: str, stderr_tail: str) -> bool:
    """True when the model refused because the resumed session no longer
    fits its context window (Claude Code reports it as the result text)."""
    text = f"{reply}\n{stderr_tail or ''}".lower()
    return "prompt is too long" in text or ("context window" in text and "exceed" in text)


def read_result(result_event, stderr_tail):
    """The reply text and whether the agent ended in error; fails the step
    when claude produced no result event at all."""
    if result_event is None:
        log("No result event from claude CLI.")
        fail(stderr_tail or "claude exited without output.")
    reply = result_event.get("result") or ""
    is_error = bool(result_event.get("is_error")) or (
        result_event.get("subtype") not in (None, "success")
    )
    return reply, is_error


def describe_tool(block: dict) -> str:
    name = block.get("name", "?")
    args = block.get("input") or {}
    detail = (
        args.get("description")
        or args.get("file_path")
        or args.get("url")
        or args.get("query")
        or (json.dumps(args)[:160] if args else "")
    )
    return f"[tool] {name} {str(detail)[:160]}".rstrip()


def run_claude(cmd: list, message: str, workdir: str, env: dict):
    """Run one turn, streaming events to the log. Returns (result, stderr)."""
    result_event = None
    first_assistant = True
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
    for line in proc.stdout:
        line = line.strip()
        if not line:
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            log(line)
            continue
        etype = event.get("type")
        if etype == "result":
            result_event = event
        elif etype == "system" and event.get("subtype") == "init":
            servers = ", ".join(
                f"{s.get('name')}={s.get('status')}" for s in event.get("mcp_servers") or []
            )
            tools = ", ".join(event.get("tools") or [])
            log(f"[init] model {event.get('model')}; mcp {servers or 'none'}; tools {tools}")
        elif etype == "assistant":
            if first_assistant:
                first_assistant = False
                log(f"[startup] cli_to_first_assistant_ms={elapsed_ms(launched)} first_assistant_unix_ms={time.time_ns() // 1_000_000}")
            for block in (event.get("message") or {}).get("content") or []:
                if block.get("type") == "text" and block.get("text", "").strip():
                    log(f"[agent] {block['text'].strip()[:400]}")
                elif block.get("type") == "tool_use":
                    log(describe_tool(block))
        elif etype == "user":
            for block in (event.get("message") or {}).get("content") or []:
                if isinstance(block, dict) and block.get("type") == "tool_result" and block.get("is_error"):
                    content = block.get("content")
                    text = content if isinstance(content, str) else json.dumps(content)
                    log(f"[tool error] {text[:300]}")
    proc.wait()
    return result_event, proc.stderr.read()[-2000:]


def command(turn: Turn, mcp_path: str) -> list:
    cmd = [
        find_cli(),
        "-p",
        "--output-format",
        "stream-json",
        "--verbose",
        # The governance: only these built-ins exist in the session at
        # all (no Bash; Write and Edit only with a notebook, and then
        # only inside memory/, since in -p mode a tool call no rule allows
        # is refused), only this MCP server is loaded, and the runner
        # user's own settings (allow rules, hooks) are ignored.
        "--tools",
        MEMORY_TOOLS if turn.notebook else BUILTIN_TOOLS,
        "--allowedTools",
        f"WebFetch,WebSearch,mcp__{MCP_SERVER}"
        + (f",Write({MEMORY_LOCAL_DIR}/**),Edit({MEMORY_LOCAL_DIR}/**)" if turn.notebook else ""),
        "--strict-mcp-config",
        "--mcp-config",
        mcp_path,
        "--setting-sources",
        "project",
    ]
    if turn.notebook:
        cmd += ["--disallowedTools", "Write(context/**),Edit(context/**),Write(CLAUDE.md),Edit(CLAUDE.md)"]
    cmd += ["--resume", turn.resume_id] if turn.resume_id else ["--session-id", turn.session_id]
    if turn.max_turns > 0:
        cmd += ["--max-turns", str(turn.max_turns)]
    cmd += ["--model", turn.model]
    return cmd


def run_turn(turn: Turn) -> Result:
    with open(os.path.join(turn.workdir, INSTRUCTIONS_FILE), "w") as f:
        f.write(turn.instructions)

    session_id = turn.resume_id or turn.session_id
    before_path = find_session(session_id) if turn.resume_id else None
    before_lines = count_lines(before_path)

    # The MCP config carries the key, so it lives outside the working
    # directory (Read cannot reach it) and only for this turn.
    secret_dir = tempfile.mkdtemp(prefix="claude-chat-")
    mcp_path = os.path.join(secret_dir, "mcp.json")
    fd = os.open(mcp_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        json.dump(
            {
                "mcpServers": {
                    MCP_SERVER: {
                        "type": "http",
                        "url": turn.mcp_url,
                        "headers": {"datatorch-api-key": turn.mcp_key},
                    }
                }
            },
            f,
        )
    try:
        env = child_environment(os.environ, CHILD_ENV_KEEP)
        result_event, stderr_tail = run_claude(command(turn, mcp_path), turn.message, turn.workdir, env)
        reply, is_error = read_result(result_event, stderr_tail)
    finally:
        shutil.rmtree(secret_dir, ignore_errors=True)

    session_id = result_event.get("session_id") or session_id
    # The record: this turn's slice of the session transcript.
    transcript, transcript_lines = None, 0
    after_path = find_session(session_id)
    if after_path:
        with open(after_path, "rb") as f:
            lines = f.readlines()
        same_file = before_path and os.path.samefile(before_path, after_path)
        turn_lines = lines[before_lines:] if same_file else lines
        transcript, transcript_lines = b"".join(turn_lines), len(turn_lines)
    return Result(
        reply=reply,
        is_error=is_error,
        session_id=session_id,
        outcome=str(result_event.get("subtype")),
        steps=result_event.get("num_turns"),
        usage=result_event.get("usage") or {},
        overflow=is_error and context_overflow(reply, stderr_tail),
        stderr_tail=stderr_tail,
        transcript=transcript,
        transcript_lines=transcript_lines,
    )
