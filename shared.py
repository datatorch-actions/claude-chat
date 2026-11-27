"""What the turn (main.py) and every harness adapter share: the step's
log and outputs, the names both sides agree on, and the shape of one
turn as an adapter sees it.

A harness is the program that conducts the conversation on the runner
(Claude Code, Codex). The turn decides what the agent may reach, in
DataTorch's terms: read its working directory, write only its notebook,
call the project's MCP server as itself, and see none of the runner's
credentials. Each adapter turns that into whatever its CLI enforces.
"""

import json
import os
import sys
import time
from dataclasses import dataclass

MCP_SERVER = "datatorch"
# The memory notebook: a folder of the project mirrored to <workdir>/memory,
# the only place the agent may write. Its index is imported like context/.
MEMORY_LOCAL_DIR = "memory"
MEMORY_INDEX = "MEMORY.md"

# What the harness process may inherit. It needs its own login and nothing
# else: the DataTorch credentials belong to this script (context sync,
# transcript upload) and to the MCP connection, never to the model's
# environment, where a tool could expose them.
CHILD_ENV_DROP_SUFFIXES = ("_KEY", "_TOKEN", "_SECRET", "_PASSWORD", "_PASS")


def log(message: str):
    # The runner parses any stdout line holding two "::" as an output
    # (`::name::<json>`), so agent text such as "a::b::c" would break the
    # step. Defuse the separator in everything that is not an output.
    # flush: a piped stdout is block-buffered, which would hold every log
    # line until the action exits.
    print(str(message).replace("::", ": :"), flush=True)


def output(name: str, value):
    print(f"::{name}::{json.dumps(value)}", flush=True)


def fail(message: str):
    print(message, file=sys.stderr, flush=True)
    sys.exit(1)


def elapsed_ms(started: float) -> int:
    return round((time.monotonic() - started) * 1000)


def count_lines(path) -> int:
    if not path or not os.path.exists(path):
        return 0
    with open(path, "rb") as f:
        return sum(1 for _ in f)


def child_environment(parent: dict, keep=()) -> dict:
    """The parent's environment minus every secret the harness does not
    need. `keep` names the harness's own login variables."""
    env = {}
    for name, value in parent.items():
        if name in keep:
            env[name] = value
            continue
        if name.startswith("DATATORCH_") and name != "DATATORCH_API_URL":
            continue
        if name.upper().endswith(CHILD_ENV_DROP_SUFFIXES):
            continue
        env[name] = value
    return env


def usage_line(usage: dict) -> str:
    """Input tokens of a turn, split by what they cost: read from the
    cache (cheap), written to it (dear), and neither."""
    read = int(usage.get("cache_read_input_tokens") or 0)
    written = int(usage.get("cache_creation_input_tokens") or 0)
    plain = int(usage.get("input_tokens") or 0)
    return (
        f"{plain + read + written} in / {int(usage.get('output_tokens') or 0)} out tokens "
        f"(input: {read} read from cache, {written} written to cache, {plain} uncached)"
    )


@dataclass
class Turn:
    """One message to answer, as the turn hands it to a harness."""

    workdir: str
    message: str
    # The harness's own id of the session to resume; empty starts a new one.
    resume_id: str
    # The id a new session should take, for a harness that lets the caller
    # choose it. A harness that names its own sessions ignores it.
    session_id: str
    model: str
    max_turns: int
    # The agent's standing instructions, already in the harness's own words
    # (its `words` and `include`).
    instructions: str
    # The project's MCP server and the key to call it with.
    mcp_url: str
    mcp_key: str
    # Whether the agent has a notebook this turn (it may write memory/).
    notebook: bool
    reasoning_effort: str = ""


@dataclass
class Result:
    """What a harness reports back for one turn."""

    reply: str
    is_error: bool
    # The harness's own id of the session the turn ran in.
    session_id: str
    # How the turn ended, in the harness's word (success, error_max_turns...).
    outcome: str
    steps: int
    # Token counts in the shape usage_line reads.
    usage: dict
    # True when the resumed session no longer fits the model's context
    # window, so every later turn would fail the same way.
    overflow: bool
    stderr_tail: str
    # This turn's part of the session record, to upload under chat/; None
    # when the harness kept none.
    transcript: bytes = None
    transcript_lines: int = 0
