from __future__ import annotations

import argparse
import asyncio
import os
import sys
from collections.abc import Awaitable, Callable, Coroutine, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Generic, TypeVar

from openai import OpenAIError

from tiny_coder.agent_extensions import StreamOutput
from tiny_coder.file_tools import FileTools
from tiny_coder.llm import LlmConfig
from tiny_coder.structured_agent import StructuredAgent, StructuredInput, create_structured_agent
from tiny_coder.terminal import TerminalSession, run_terminal

_ParserT = TypeVar("_ParserT", bound=argparse.ArgumentParser)


@dataclass(frozen=True)
class CliPlugin(Generic[_ParserT]):
    """Define an application's arguments and asynchronous CLI entry point."""

    build_parser: Callable[[], _ParserT]
    run: Callable[[_ParserT, argparse.Namespace], Coroutine[Any, Any, int]]
    interrupt_message: str = "Interrupted."


def run_cli(plugin: CliPlugin[_ParserT], argv: Sequence[str] | None = None) -> int:
    """Run an application's CLI plugin."""
    parser = plugin.build_parser()
    try:
        args = parser.parse_args(argv)
        return asyncio.run(plugin.run(parser, args))
    except (OSError, ValueError) as error:
        parser.exit(2, f"{parser.prog}: error: {error}\n")
    except KeyboardInterrupt:
        parser.exit(130, f"\n{plugin.interrupt_message}\n")


class _AgentSession(TerminalSession):
    accepts_prompts = True
    help_footer = "直接输入需求开始或继续对话。Ctrl+J 换行，/exit 或 Ctrl+Q 退出。"

    def __init__(self, agent: StructuredAgent, workspace: Path) -> None:
        super().__init__(agent, workspace, workspace / ".cache" / "tiny-coder.history")
        self.banner = f"工作目录：{workspace}\n输入需求开始对话，Ctrl+J 换行，/help 查看帮助。"
        self.conversation = agent.conversation()

    def command(self, text: str) -> Awaitable[int]:
        if text.startswith("/"):
            raise ValueError(f"Unknown terminal command: {text}. Type /help for help.")
        return self.send_prompt(text)

    async def send_prompt(self, prompt: str) -> int:
        await self.conversation.send(StructuredInput(prompt=prompt))
        return 0


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tiny-coder",
        description="Run a coding agent against a Responses-compatible endpoint.",
    )
    parser.add_argument("prompt", nargs="?", help="task to run once; omit for the terminal")
    parser.add_argument("--model", default=os.environ.get("OPENAI_MODEL"), help="model ID")
    parser.add_argument(
        "--base-url",
        default=os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1",
        help="Responses API base URL (default: OPENAI_BASE_URL or OpenAI)",
    )
    parser.add_argument("--workspace", "-C", type=Path, default=Path.cwd(), help="workspace root")
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--timeout", type=float, default=120.0, help="API timeout in seconds")
    parser.add_argument("--think", action="store_true", help="enable model reasoning")
    return parser


async def _run_agent(_parser: argparse.ArgumentParser, args: argparse.Namespace) -> int:
    workspace = args.workspace.expanduser().resolve()
    if not workspace.is_dir():
        raise ValueError(f"workspace is not a directory: {workspace}")
    if not args.model:
        raise ValueError("set --model or OPENAI_MODEL")
    if args.prompt is not None and not args.prompt.strip():
        raise ValueError("prompt must not be blank")
    config = LlmConfig(
        base_url=args.base_url,
        llm_model=args.model,
        num_ctx=32768,
        temperature=args.temperature,
        think=args.think,
        timeout=args.timeout,
    )
    agent = create_structured_agent(
        llm_config=config,
        system_prompt="You are a coding agent. Use the tools to inspect and edit the workspace.",
        tools=FileTools(workspace).tools,
        extensions=(StreamOutput(),),
        max_attempts=3,
    )
    session = _AgentSession(agent, workspace)
    try:
        if args.prompt is None:
            return await run_terminal(session)
        async with agent:
            return await session.send_prompt(args.prompt)
    except (OpenAIError, RuntimeError) as error:
        print(f"tiny-coder: {error}", file=sys.stderr)
        return 1


def main(argv: Sequence[str] | None = None) -> int:
    return run_cli(CliPlugin(_build_parser, _run_agent), argv)
