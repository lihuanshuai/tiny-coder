from __future__ import annotations

import argparse
from collections.abc import Awaitable, Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest

from tiny_coder import cli
from tiny_coder.llm import LlmChatOutcome, LlmConfig
from tiny_coder.structured_agent import create_structured_agent
from tiny_coder.terminal import TerminalSession, run_terminal


@pytest.fixture
def model_calls(monkeypatch: pytest.MonkeyPatch) -> list[list[str]]:
    calls: list[list[str]] = []

    async def complete(
        *,
        llm_cfg: LlmConfig,
        messages: Sequence[Mapping[str, Any]],
        tools: Sequence[object],
        on_chunk: Callable[[str], Awaitable[None]],
        **kwargs: Any,
    ) -> LlmChatOutcome:
        assert llm_cfg.llm_model == "mock-model"
        assert tools
        prompts = [str(item["content"]) for item in messages if item["role"] == "user"]
        calls.append(prompts)
        answer = f"Reply to {prompts[-1]}"
        await on_chunk(answer)
        return LlmChatOutcome(
            text=answer,
            tool_calls=(),
            prompt_eval_count=1,
            eval_count=2,
            client_wall_time_ms=1,
            started_at="2026-01-01T00:00:00Z",
            completed_at="2026-01-01T00:00:00Z",
            llm={},
        )

    monkeypatch.setattr("tiny_coder.structured_agent.stream_llm_chat", complete)
    return calls


def test_direct_cli_runs_agent_without_opening_terminal(
    tmp_path: Path,
    model_calls: list[list[str]],
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert cli.main(["--model", "mock-model", "-C", str(tmp_path), "review this"]) == 0
    assert model_calls == [["review this"]]
    assert capsys.readouterr().out == "Reply to review this\n"
    assert not (tmp_path / ".cache").exists()


def test_interactive_agent_submits_bare_prompts_in_one_conversation(
    tmp_path: Path, model_calls: list[list[str]], monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("textual")
    from tiny_coder.tui import TerminalApp

    async def open_terminal(session: TerminalSession) -> int:
        async with session.agent:
            app = TerminalApp(session)
            async with app.run_test() as pilot:
                for prompt in ("/help", "first turn", "second turn"):
                    app.input.load_text(prompt)
                    app.submit()
                    assert app.command_task is not None
                    await app.command_task
                    await pilot.pause()
                assert app.history.entries == ["/help", "first turn", "second turn"]
                app.action_leave()
        return app.exit_code

    monkeypatch.setattr(cli, "run_terminal", open_terminal)
    assert cli.main(["--model", "mock-model", "-C", str(tmp_path)]) == 0
    assert model_calls == [["first turn"], ["first turn", "second turn"]]


def test_application_plugin_uses_its_own_cli_arguments_and_terminal_layout(tmp_path: Path) -> None:
    pytest.importorskip("textual")
    from textual.app import ComposeResult
    from textual.widgets import Static

    from tiny_coder.tui import TerminalApp

    class Session(TerminalSession):
        async def command(self, text: str) -> int:
            return 0

    class CustomApp(TerminalApp):
        def compose(self) -> ComposeResult:
            yield Static(self.session.directory.name, id="workspace-name")
            yield from super().compose()

        async def run_async(self, *args: Any, **kwargs: Any) -> int | None:
            async with self.run_test():
                assert str(self.query_one("#workspace-name", Static).content) == tmp_path.name
                self.action_leave()
            return self.return_value

    def build_parser() -> argparse.ArgumentParser:
        parser = argparse.ArgumentParser(prog="sample")
        parser.add_argument("--workdir", type=Path, required=True)
        return parser

    async def run(parser: argparse.ArgumentParser, args: argparse.Namespace) -> int:
        assert parser.prog == "sample"
        agent = create_structured_agent(
            llm_config=LlmConfig(
                base_url="http://localhost:1234/v1",
                llm_model="mock-model",
                num_ctx=4096,
                temperature=0.1,
                think=False,
                timeout=30,
            )
        )
        session = Session(agent, args.workdir, args.workdir / "history")
        return await run_terminal(session, app_factory=CustomApp)

    assert cli.run_cli(cli.CliPlugin(build_parser, run), ["--workdir", str(tmp_path)]) == 0
