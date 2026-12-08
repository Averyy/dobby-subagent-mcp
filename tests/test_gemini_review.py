"""Gemini multi-lens review evidence: only verified children are ever reported."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from dobby_subagent_mcp.backends.gemini.review import (
    collect_review_evidence,
    review_details,
    review_verdict,
    review_worker_result,
    write_lens_agents,
)
from dobby_subagent_mcp.models import Completeness, ReviewAgent
from dobby_subagent_mcp.prompts import ReviewAssignment


AGENTS = [ReviewAgent.CORRECTNESS, ReviewAgent.SECURITY]
NAMES = ["dobby_review_correctness", "dobby_review_security"]
PARENT = "00000000-0000-0000-0000-000000000000"
CHILDREN = ["11111111-1111-1111-1111-111111111111", "22222222-2222-2222-2222-222222222222"]
ASSIGNMENTS = {name: ReviewAssignment(name, f'{{"lens":"{name}"}}', digit * 64, "m")
               for name, digit in zip(NAMES, "ab", strict=True)}


def _message(name: str, **overrides) -> str:
    body = {
        "summary": f"Dobby assignment {ASSIGNMENTS[name].digest}: looked", "completeness": "full",
        "important_facts": [f"finding from {name}"], "next_steps": [], "files_changed": [], "warnings": [],
        "refused": False, "file_diffs": [],
    }
    body.update(overrides)
    return json.dumps(body)


def _send(message: str, recipient: str = PARENT) -> dict:
    return {"name": "send_message", "args": {"Recipient": json.dumps(recipient), "Message": json.dumps(message)}}


def _invoke(type_name: str, **extra_args: object) -> dict:
    args = {
        "Prompt": json.dumps("Run your assignment."),
        "Role": json.dumps("Reviewer"),
        "TypeName": json.dumps(type_name),
        **{key: json.dumps(val) for key, val in extra_args.items()},
    }
    return {"name": "invoke_subagent", "args": args}


def _transcript_path(home: Path, conversation_id: str) -> Path:
    return (
        home / ".gemini/antigravity-cli/brain" / conversation_id / ".system_generated/logs/transcript_full.jsonl"
    )


def _transcript(home: Path, child: str, *calls: dict, source: str = "MODEL", trailing_partial: bool = True) -> Path:
    path = _transcript_path(home, child)
    path.parent.mkdir(parents=True, exist_ok=True)
    suffix = '{"truncated' if trailing_partial else ""
    path.write_text(
        "".join(json.dumps({"source": source, "tool_calls": [call]}) + "\n" for call in calls) + suffix,
        encoding="utf-8",
    )
    return path


def _parent_transcript(home: Path, *calls: dict, trailing_partial: bool = False) -> Path:
    default_calls = calls or tuple(_invoke(name) for name in NAMES) + ({"name": "finish", "args": {}},)
    return _transcript(home, PARENT, *default_calls, trailing_partial=trailing_partial)


def _stream(*started: tuple[str, str], extra: tuple[dict, ...] = ()) -> str:
    events: list[dict] = [{"event": "init", "conversation_id": PARENT}]
    for name, child in started:
        for entry in ({"type_name": name}, {"type_name": name, "conversation_id": child}):
            events.append({"event": "step_update", "step_update": {"subagent_info": {"subagents": [entry]}}})
    return "".join(json.dumps(event) + "\n" for event in [*events, *extra])


def _healthy(home: Path) -> str:
    _parent_transcript(home)
    for name, child in zip(NAMES, CHILDREN, strict=True):
        _transcript(home, child, _send(_message(name)))
    return _stream(*zip(NAMES, CHILDREN, strict=True))


MODEL = "gemini-4-neon"
EFFORT = "high"


def _collect(stdout: str, home: Path, *, interrupted: bool = False):
    return collect_review_evidence(
        stdout, home, AGENTS, ASSIGNMENTS, model=MODEL, reasoning_effort=EFFORT, interrupted=interrupted
    )


@pytest.mark.parametrize("name", [["define_subagent"], {"tool": "x"}, 7])
def test_a_tool_call_whose_name_is_not_a_string_is_unparseable_even_on_the_last_line(
    tmp_path: Path, name: object
) -> None:
    stdout = _healthy(tmp_path)
    parent_path = _transcript_path(tmp_path, PARENT)
    child_path = _transcript_path(tmp_path, CHILDREN[1])
    odd = json.dumps({"source": "MODEL", "tool_calls": [{"name": name, "args": {}}]})
    parent_path.write_text(parent_path.read_text(encoding="utf-8").rstrip("\n") + "\n" + odd + "\n", encoding="utf-8")
    child_path.write_text(child_path.read_text(encoding="utf-8").rstrip("\n") + "\n" + odd + "\n", encoding="utf-8")

    evidence = _collect(stdout, tmp_path)

    assert evidence.manifest_validated is False
    assert any("unparseable JSON on line" in issue for issue in evidence.global_issues)
    assert "unparseable JSON on line" in (evidence.lenses[1].coverage_issue or "")


def test_partial_lens_contributes_findings_and_blocked_lens_only_warnings(tmp_path: Path) -> None:
    stdout = _healthy(tmp_path)
    _transcript(
        tmp_path,
        CHILDREN[0],
        _send(
            _message(
                NAMES[0],
                completeness="partial",
                summary=f"Dobby assignment {ASSIGNMENTS[NAMES[0]].digest}: partial check",
                important_facts=["partial finding"],
                next_steps=["follow up"],
            )
        ),
    )
    _transcript(
        tmp_path,
        CHILDREN[1],
        _send(_message(NAMES[1], completeness="blocked", warnings=["blocked warn"])),
    )

    evidence = _collect(stdout, tmp_path)
    result = review_worker_result(evidence)

    assert result.completeness == Completeness.PARTIAL
    assert result.summary == "correctness: partial check"
    assert result.important_facts == ["[correctness] partial finding"]
    assert result.next_steps == ["follow up"]
    assert "blocked warn" in result.warnings
    assert (
        "Review execution manifest reports 0 completed, 1 partial, 1 blocked, and 0 failed of 2 selected review agents"
        in result.warnings
    )


# ------------------------------------------------------------------ invoke_subagent Model/Workspace


def _honest_invoke(type_name: str, **extra: object) -> dict:
    """The live parent's shape: plain (not JSON-encoded) argument strings."""
    return {
        "name": "invoke_subagent",
        "args": {"Prompt": "Run your assignment.", "Role": "Security Reviewer", "TypeName": type_name, **extra},
    }


def test_a_lens_failed_by_its_invoke_arguments_shows_none_of_its_delivered_text(tmp_path: Path) -> None:
    """The argument check runs after the child's result has been read and verified.

    That lens's integrity still failed, so it contributes no caller-visible text
    at all: its manifest entry carries the neutral placeholder, and the review is
    an error even though the other lens delivered.
    """
    stdout = _healthy(tmp_path)
    digest = ASSIGNMENTS[NAMES[1]].digest
    _transcript(tmp_path, CHILDREN[1], _send(_message(NAMES[1], summary=f"Dobby assignment {digest}: security text")))
    _parent_transcript(tmp_path, _honest_invoke(NAMES[0]), _honest_invoke(NAMES[1], Model="gemini-4-pro"))

    evidence = _collect(stdout, tmp_path)
    details = review_details(evidence, AGENTS)
    verdict = review_verdict(evidence, AGENTS)

    assert evidence.lenses[1].result is not None and evidence.lenses[1].integrity_issue
    assert evidence.usable_count == 1
    assert [agent.summary for agent in details.execution_manifest.agents] == [
        "looked",
        "No usable result was verified for this lens.",
    ]
    assert "security text" not in details.model_dump_json()
    assert "security text" not in review_worker_result(evidence).model_dump_json()
    assert verdict.usable is False


def _tool_step(info: object = None, **step: object) -> dict:
    body = dict(step)
    if info is not None:
        body["tool_info"] = info
    return {"event": "step_update", "step_update": body}


@pytest.mark.parametrize(
    "extra, global_fragment",
    [
        # Unselected, missing, and non-string TypeName.
        (_tool_step({"name": "invoke_subagent", "parameters": {"TypeName": "dobby_review_ux"}}), "subagent type"),
        (_tool_step({"name": "invoke_subagent", "parameters": {"Prompt": "x"}}), "subagent type"),
        (_tool_step({"name": "invoke_subagent", "parameters": {"TypeName": ["x"]}}), "subagent type"),
        # Non-object arguments.
        (_tool_step({"name": "invoke_subagent", "parameters": "TypeName"}), "non-object arguments"),
        (_tool_step({"name": "invoke_subagent", "parameters": None}), "non-object arguments"),
        # A forbidden tool reported only through step.tool_name.
        (_tool_step({"parameters": {}}, tool_name="define_subagent"), "define_subagent"),
        (_tool_step(tool_name="run_workflow"), "run_workflow"),
        # An announced but unselected type, before its conversation id arrives.
        (_tool_step(subagent_info={"subagents": [{"type_name": "dobby_review_ux"}]}), "unexpected subagent"),
        (_tool_step(subagent_info={"subagents": [{}]}), "unexpected subagent"),
        (_tool_step(subagent_info={"subagents": [{"type_name": ["x"]}]}), "unexpected subagent"),
        (_tool_step(subagent_info={"subagents": ["entry"]}), "not an object"),
    ],
)
def test_stdout_invoke_type_and_arguments_are_global_issues(
    tmp_path: Path, extra: dict, global_fragment: str
) -> None:
    _healthy(tmp_path)

    evidence = _collect(_stream(*zip(NAMES, CHILDREN, strict=True), extra=(extra,)), tmp_path)

    assert any(global_fragment in issue for issue in evidence.global_issues)
    assert review_worker_result(evidence).important_facts == []


@pytest.mark.parametrize("no_repo", [True, False])
def test_a_review_with_no_repository_never_tells_a_reviewer_to_stay_in_one(tmp_path: Path, no_repo: bool) -> None:
    from dobby_subagent_mcp.backends.gemini.review import parent_prompt
    from dobby_subagent_mcp.review_agents import selected_review_agent_definitions

    lens_root = Path(__file__).resolve().parents[1] / "src/dobby_subagent_mcp/assets/codex_agents"
    definitions = selected_review_agent_definitions(AGENTS)

    write_lens_agents(tmp_path, AGENTS, ASSIGNMENTS, lens_root, "{}", no_repo=no_repo)
    parent = parent_prompt(definitions, None if no_repo else Path("/repo"))

    lenses = [(tmp_path / ".gemini/config/agents" / f"{name}.md").read_text(encoding="utf-8") for name in NAMES]
    for lens in lenses:
        assert ("There is no repository." in lens) is no_repo
        assert ("stay inside the files and folders your assignment names and never ask to bypass" in lens) is no_repo
        assert ("stay inside the repository and never ask to bypass the sandbox." in lens) is not no_repo
        assert ("use absolute repository paths" in lens) is not no_repo
    if no_repo:
        assert parent.startswith(
            "You coordinate a multi-lens review of the files and folders each reviewer's assignment names. You do "
            "not review anything yourself.\n\n"
        )
    else:
        assert parent.startswith(
            "You coordinate a multi-lens code review of the repository at /repo. You do not review anything "
            "yourself.\n\n"
        )


# ------------------------------------------------------------------ parent messages to reviewers
#
# agy's parent can message a running subagent by conversation id
# (send_message), or every active one with Recipient='@children'. A steered
# reviewer still attests its assignment, so the parent's call is the evidence.

UNKNOWN_CONVERSATION = "99999999-9999-9999-9999-999999999998"


@pytest.mark.parametrize(
    ("message", "rendered"),
    [
        (_send("stop", recipient="@children"), "'@children'"),
        (_send("stop", recipient=PARENT), repr(PARENT)),
        (_send("stop", recipient=UNKNOWN_CONVERSATION), repr(UNKNOWN_CONVERSATION)),
        (_send("stop", recipient=NAMES[1]), repr(NAMES[1])),
        ({"name": "send_message", "args": {"Message": json.dumps("stop")}}, "None"),
        ({"name": "send_message", "args": "not an object"}, "None"),
    ],
    ids=["broadcast", "parent-itself", "unknown-conversation", "type-name", "no-recipient", "non-object-args"],
)
def test_a_parent_message_to_no_started_lens_is_a_global_issue(
    tmp_path: Path, message: dict, rendered: str
) -> None:
    stdout = _healthy(tmp_path)
    _parent_transcript(tmp_path, _invoke(NAMES[0]), _invoke(NAMES[1]), message)

    evidence = _collect(stdout, tmp_path)

    assert evidence.global_issues == [f"parent transcript send_message named no started lens: {rendered}"]
    assert evidence.manifest_validated is False
    assert [lens.integrity_issue for lens in evidence.lenses] == [None, None]
    assert review_worker_result(evidence).important_facts == []
    assert review_verdict(evidence, AGENTS).usable is False


# ------------------------------------------------------------------ interrupted runs and brain/

STRAY = "99999999-9999-9999-9999-999999999999"


def _stray(home: Path, name: str = STRAY) -> Path:
    path = home / ".gemini/antigravity-cli/brain" / name
    path.mkdir(parents=True)
    return path


def _one_lens_unannounced(home: Path) -> str:
    """Both lenses invoked, but only the first child's identity reached stdout."""
    _parent_transcript(home)
    _transcript(home, CHILDREN[0], _send(_message(NAMES[0])))
    return _stream((NAMES[0], CHILDREN[0]))


@pytest.mark.parametrize("kind", ["not-a-uuid", "uuid-newline", "file", "symlink", "corrupt", "unreadable"])
def test_interrupted_run_keeps_other_unexpected_entries_global(tmp_path: Path, kind: str) -> None:
    stdout = _one_lens_unannounced(tmp_path)
    brain = tmp_path / ".gemini/antigravity-cli/brain"
    if kind == "not-a-uuid":
        (brain / "stray").mkdir()
    elif kind == "uuid-newline":
        (brain / f"{STRAY}\n").mkdir()
    elif kind == "file":
        (brain / STRAY).write_text("x", encoding="utf-8")
    elif kind == "symlink":
        target = tmp_path / "elsewhere"
        target.mkdir()
        (brain / STRAY).symlink_to(target, target_is_directory=True)
    elif kind == "corrupt":
        _stray(tmp_path)
        path = _transcript_path(tmp_path, STRAY)
        path.parent.mkdir(parents=True)
        path.write_text("{bad\n" + json.dumps({"source": "MODEL", "tool_calls": []}) + "\n", encoding="utf-8")
    else:
        _stray(tmp_path)
        path = _transcript_path(tmp_path, STRAY)
        path.parent.mkdir(parents=True)
        path.write_bytes(b"\xff\xfe")

    evidence = _collect(stdout, tmp_path, interrupted=True)

    assert any("unexpected entry in private brain directory" in issue for issue in evidence.global_issues)
    assert evidence.warnings == []


# ------------------------------------------------------------------ transcript reading


def test_a_symlinked_or_non_directory_home_is_never_read(tmp_path: Path) -> None:
    real_home = tmp_path / "real"
    stdout = _healthy(real_home)
    link_home = tmp_path / "link"
    link_home.symlink_to(real_home, target_is_directory=True)
    file_home = tmp_path / "file"
    file_home.write_text("x", encoding="utf-8")

    assert "private brain directory traverses a symlink" in _collect(stdout, link_home).global_issues
    assert (
        "private brain directory is unreadable (NotADirectoryError)" in _collect(stdout, file_home).global_issues
    )
    assert _collect(stdout, real_home).manifest_validated is True


def _counted_transcript(home: Path, child: str, *calls: dict) -> None:
    """A child transcript whose model calls carry token counts, as agy writes them."""
    path = _transcript_path(home, child)
    path.parent.mkdir(parents=True, exist_ok=True)
    entries = [
        {"source": "USER_EXPLICIT", "content": "Run your assignment."},
        *({"source": "MODEL", "input_tokens": 100, "cache_read_tokens": 40, "output_tokens": 7, "tool_calls": [call]}
          for call in calls),
    ]
    path.write_text("".join(json.dumps(entry) + "\n" for entry in entries), encoding="utf-8")


@pytest.mark.parametrize(
    ("calls", "failure"),
    [
        ([_send(_message(NAMES[1]))], None),
        ([{"name": "define_subagent", "args": {}}], "integrity"),
        ([_send(_message(NAMES[1], files_changed=["x"]))], "integrity"),
        ([_send("not json")], "coverage"),
        ([], "coverage"),
    ],
)
def test_a_reviewers_tokens_are_recorded_whatever_its_verdict(
    tmp_path: Path, calls: list[dict], failure: str | None
) -> None:
    stdout = _healthy(tmp_path)
    _counted_transcript(tmp_path, CHILDREN[1], {"name": "read_file", "args": {}}, *calls)

    lens = _collect(stdout, tmp_path).lenses[1]

    count = 1 + len(calls)
    assert lens.tokens is not None
    assert (lens.tokens.input_tokens, lens.tokens.cached_input_tokens, lens.tokens.output_tokens) == (
        140 * count, 40 * count, 7 * count,
    )
    assert lens.tokens.reasoning_tokens is None
    assert (lens.integrity_issue is not None, lens.coverage_issue is not None) == (
        failure == "integrity", failure == "coverage",
    )
