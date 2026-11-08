from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest
from test_structured_agent import SampleLlmConfig, _outcome

from tiny_coder.context_tools import acknowledge_context_write
from tiny_coder.line_edit import text_revision
from tiny_coder.llm import LlmChatOutcome, ToolCall
from tiny_coder.staged_file_tools import (
    TemporaryFileTools,
)
from tiny_coder.state import State
from tiny_coder.structured_agent import (
    BEFORE_CALL,
    AgentCall,
    StructuredInput,
    create_structured_agent,
)
from tiny_coder.tool_node import Tool, tool


def bind(workspace: TemporaryFileTools) -> Tool[..., str]:
    """Apply the consumer's invocation-local allowlist and current revisions."""
    return tool(
        workspace.write_file,
        parameters={
            "path": {"type": "string", "enum": list(workspace.originals)},
            "expected_revision": {
                "type": "string",
                "enum": list(
                    dict.fromkeys(text_revision(text) for text in workspace.contents().values())
                ),
            },
        },
    )


def invoke(tool: Tool[..., str], state: State, **arguments: object) -> str:
    return asyncio.run(tool.invoke(state, json.dumps(arguments)))


def test_native_writes_preserve_progress_and_return_only_save_metadata(tmp_path: Path) -> None:
    async def run() -> None:
        with TemporaryFileTools({"one.md": "first\n"}, directory=tmp_path / ".cache") as workspace:
            result = json.loads(
                await workspace.write_file(
                    {}, "one.md", "FIRST\nsecond\n", text_revision("first\n")
                )
            )
            assert result == {
                "path": "one.md",
                "applied": True,
                "temporary": True,
                "changed": True,
                "revision": text_revision("FIRST\nsecond\n"),
                "total_lines": 2,
                "chars": 13,
            }
            assert workspace.changes() == {"one.md": "FIRST\nsecond\n"}
            with pytest.raises(ValueError, match="stale"):
                await workspace.write_file({}, "one.md", "invalid", text_revision("first\n"))
            assert workspace.read("one.md") == "FIRST\nsecond\n"
            assert workspace.recovery_path == "one.md"
            await workspace.write_file({}, "one.md", "complete\n", result["revision"])
            assert workspace.recovery_path is None
        assert not workspace.root.exists()

    asyncio.run(run())


def test_rejected_validation_and_cancellation_preserve_disk_state(tmp_path: Path) -> None:
    async def run() -> None:
        async def validate(state: State, path: str, content: str) -> None:
            if content == "forbidden":
                raise ValueError("remove forbidden content")
            if content == "cancel":
                raise asyncio.CancelledError

        with TemporaryFileTools(
            {"one.md": "first"}, directory=tmp_path, validate=validate
        ) as workspace:
            await workspace.write_file({}, "one.md", "accepted", text_revision("first"))
            for content, exception in [
                ("forbidden", ValueError),
                ("cancel", asyncio.CancelledError),
            ]:
                with pytest.raises(exception):
                    await workspace.write_file({}, "one.md", content, text_revision("accepted"))
                assert workspace.read("one.md") == "accepted"
                assert workspace.originals["one.md"] == "first"
                assert workspace.changes() == {"one.md": "accepted"}

    asyncio.run(run())


@pytest.mark.parametrize("invalid", ["../outside.md", "/absolute.md", "unknown.md"])
def test_write_tool_rejects_paths_outside_allowlist(tmp_path: Path, invalid: str) -> None:
    with TemporaryFileTools({"one.md": "first"}, directory=tmp_path) as workspace:
        result = invoke(
            bind(workspace),
            {},
            path=invalid,
            content="updated",
            expected_revision=text_revision("first"),
        )
        assert result.startswith("error:") and "path" in result
        assert workspace.read("one.md") == "first" and not workspace.changes()


@pytest.mark.parametrize(
    "invalid",
    [
        {"content": ""},
        {"content": 7},
        {"expected_revision": ""},
        {"expected_revision": True},
        {"old_start": 1},
    ],
)
def test_inferred_write_constraints_reject_invalid_arguments(
    tmp_path: Path, invalid: dict[str, object]
) -> None:
    with TemporaryFileTools({"one.md": "first"}, directory=tmp_path) as workspace:
        result = invoke(
            bind(workspace),
            {},
            **{
                "path": "one.md",
                "content": "updated",
                "expected_revision": text_revision("first"),
                **invalid,
            },
        )
        feedback = json.loads(result.removeprefix("error: invalid arguments: "))
        assert feedback["executed"] is False
        assert feedback["errors"][0]["loc"] == list(invalid)
        assert workspace.read("one.md") == "first" and not workspace.written


def test_successful_write_updates_complete_read_receipt(tmp_path: Path) -> None:
    before, after = "first\n", "FIRST\nsecond\n"
    state: State = {
        "context_reads": {"one.md": {"revision": text_revision(before), "ranges": [[1, 1]]}}
    }
    with TemporaryFileTools({"one.md": before}, directory=tmp_path) as workspace:
        asyncio.run(workspace.write_file(state, "one.md", after, text_revision(before)))
        assert state["context_reads"]["one.md"] == {
            "revision": text_revision(after),
            "ranges": [[1, 2]],
        }


def test_bound_paths_edit_existing_files_and_keep_original_snapshots_on_disk(
    tmp_path: Path,
) -> None:
    path = tmp_path / "draft.md"
    path.write_text("first\n", encoding="utf-8", newline="\n")

    async def run() -> None:
        with TemporaryFileTools({"draft.md": path}, directory=tmp_path / ".cache") as workspace:
            assert workspace.originals["draft.md"] == "first\n"
            path.write_text("external\n", encoding="utf-8", newline="\n")
            assert workspace.read("draft.md") == "external\n"
            await workspace.write_file({}, "draft.md", "updated\n", text_revision("external\n"))
            assert path.read_text(encoding="utf-8") == "updated\n"
            assert workspace.originals["draft.md"] == "first\n"
            assert workspace.changes() == {"draft.md": "updated\n"}
            root = workspace.root
        assert not root.exists()
        assert path.read_text(encoding="utf-8") == "updated\n"

    asyncio.run(run())


def test_working_copy_uses_cache_in_current_directory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    with TemporaryFileTools({"one.md": "first"}) as workspace:
        root = workspace.root.resolve()
        assert root.parent == tmp_path / ".cache"
        assert workspace.read("one.md") == "first"
    assert not root.exists()


def test_custom_cache_cleanup_preserves_other_tasks_and_files(tmp_path: Path) -> None:
    cache = tmp_path / "story" / ".cache"
    with TemporaryFileTools({"one.md": "first"}, directory=cache) as first:
        unrelated = cache / "other.txt"
        unrelated.write_text("keep", encoding="utf-8", newline="\n")
        with TemporaryFileTools({"one.md": "second"}, directory=cache) as second:
            second_root = second.root
            assert first.root.parent == second.root.parent == cache
            assert first.root != second.root
        assert not second_root.exists()
        assert first.read("one.md") == "first"
    assert not first.root.exists()
    assert unrelated.read_text(encoding="utf-8") == "keep"


def test_full_writes_require_latest_revision_and_validate_before_writing() -> None:
    async def validate(state: State, path: str, content: str) -> None:
        if content == "bad":
            raise ValueError("replace bad with complete valid content")

    with TemporaryFileTools(
        {"one.md": "first", "two.md": "second", "@output/summary.md": ""}, validate=validate
    ) as workspace:
        tool = bind(workspace)
        arguments = dict(path="one.md", content="updated", expected_revision=text_revision("first"))
        assert json.loads(invoke(tool, {}, **arguments))["applied"]
        assert "expected_revision" in invoke(tool, {}, **arguments)
        assert "stale" in invoke(
            tool, {}, **{**arguments, "expected_revision": text_revision("second")}
        )
        refreshed = bind(workspace)
        assert "complete valid content" in invoke(
            refreshed,
            {},
            **{**arguments, "content": "bad", "expected_revision": text_revision("updated")},
        )
        assert workspace.read("one.md") == "updated"
        invoke(
            refreshed,
            {},
            path="@output/summary.md",
            content="summary",
            expected_revision=text_revision(""),
        )
        invoke(
            refreshed,
            {},
            **{**arguments, "content": "revised", "expected_revision": text_revision("updated")},
        )
        assert workspace.changes() == {"one.md": "revised", "@output/summary.md": "summary"}
        assert workspace.originals["one.md"] == "first"
        assert not (workspace.root / "@output").exists()


def test_write_schema_enum_compatibility_and_extra_argument_rejection() -> None:
    with TemporaryFileTools({"one.md": "first"}) as workspace:
        tool = bind(workspace)
        for name in ("path", "expected_revision"):
            assert set(tool.parameters["properties"][name]) == {"type", "enum"}
        assert tool.parameters["properties"]["content"]["minLength"] == 1
        result = invoke(
            tool,
            {},
            path="one.md",
            content="valid",
            expected_revision=text_revision("first"),
            unexpected=True,
        )
        assert "unexpected" in result and not workspace.written


@pytest.mark.parametrize("ranges", [[], [[1, 1]], [[1, 2]]])
def test_only_fully_read_source_is_acknowledged_after_edit(ranges: list[list[int]]) -> None:
    before, after = "first\nsecond\n", "FIRST\ninserted\nsecond\n"
    state: State = {
        "context_reads": {"one.md": {"revision": text_revision(before), "ranges": ranges}}
    }
    acknowledge_context_write(state, "one.md", before, after)
    if ranges == [[1, 2]]:
        assert state["context_reads"]["one.md"] == {
            "revision": text_revision(after),
            "ranges": [[1, 3]],
        }
    else:
        assert state["context_reads"]["one.md"]["revision"] == text_revision(before)
    unread: State = {}
    acknowledge_context_write(unread, "unread.md", before, after)
    assert not unread


@pytest.mark.parametrize("ending", ["success", "failure", "cancellation"])
def test_workspace_lifetime_spans_rounds_and_cleans_up_on_exit(
    monkeypatch: pytest.MonkeyPatch, ending: str
) -> None:
    roots: list[Path] = []
    calls: list[AgentCall] = []
    ready = asyncio.Event()

    async def prepare(call: AgentCall) -> None:
        calls.append(call)
        workspace = call.invocation_data.get("workspace")
        if not isinstance(workspace, TemporaryFileTools):
            workspace = call.invocation_resources.enter_context(
                TemporaryFileTools({"one.md": "first"})
            )
            call.invocation_data["workspace"] = workspace
            roots.append(workspace.root)
        call.tools.append(bind(workspace))

    async def llm(**kwargs: Any) -> LlmChatOutcome:
        call = calls[-1]
        workspace = call.invocation_data["workspace"]
        assert isinstance(workspace, TemporaryFileTools) and workspace.root.exists()
        if call.turn == 1:
            return _outcome(
                tool_calls=(
                    ToolCall(
                        id="edit",
                        type="function",
                        function={
                            "name": "write_file",
                            "arguments": json.dumps(
                                {
                                    "path": "one.md",
                                    "content": "updated",
                                    "expected_revision": text_revision("first"),
                                }
                            ),
                        },
                    ),
                )
            )
        assert workspace.read("one.md") == "updated"
        if ending == "failure":
            raise RuntimeError("transport failed")
        if ending == "cancellation":
            ready.set()
            await asyncio.Future[None]()
        return _outcome(text="done")

    monkeypatch.setattr("tiny_coder.structured_agent.stream_llm_chat", llm)

    async def run() -> None:
        agent = create_structured_agent(llm_config=SampleLlmConfig())
        agent.events.subscribe(BEFORE_CALL, prepare)
        task = asyncio.create_task(agent.invoke(StructuredInput(prompt="edit")))
        if ending == "cancellation":
            await ready.wait()
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        elif ending == "failure":
            with pytest.raises(RuntimeError, match="transport failed"):
                await task
        else:
            assert (await task).text == "done"
            await agent.invoke(StructuredInput(prompt="again"))

    asyncio.run(run())
    assert all(not root.exists() for root in roots)
    assert calls[0].invocation_data is calls[1].invocation_data
    if ending == "success":
        assert len(roots) == 2 and calls[0].invocation_data is not calls[-1].invocation_data


def test_concurrent_invocations_have_independent_working_copies(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    workspaces: list[TemporaryFileTools] = []
    both_started = asyncio.Event()

    async def prepare(call: AgentCall) -> None:
        workspace = call.invocation_resources.enter_context(
            TemporaryFileTools({"one.md": call.messages[-1]["content"]})
        )
        call.invocation_data["workspace"] = workspace
        workspaces.append(workspace)
        if len(workspaces) == 2:
            both_started.set()
        await both_started.wait()
        assert workspace.read("one.md") == call.messages[-1]["content"]

    async def llm(**kwargs: Any) -> LlmChatOutcome:
        return _outcome(text="done")

    monkeypatch.setattr("tiny_coder.structured_agent.stream_llm_chat", llm)

    async def run() -> None:
        agent = create_structured_agent(llm_config=SampleLlmConfig())
        agent.events.subscribe(BEFORE_CALL, prepare)
        await asyncio.gather(
            agent.invoke(StructuredInput(prompt="first")),
            agent.invoke(StructuredInput(prompt="second")),
        )

    asyncio.run(run())
    assert len({workspace.root for workspace in workspaces}) == 2
    assert all(not workspace.root.exists() for workspace in workspaces)
