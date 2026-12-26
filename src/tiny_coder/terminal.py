from __future__ import annotations

import asyncio
import shlex
import signal
from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import dataclass
from datetime import datetime
from itertools import groupby
from pathlib import Path
from shutil import copyfile
from types import FrameType
from typing import TYPE_CHECKING, Literal, TypeVar

from tiny_coder.steering import Steering
from tiny_coder.structured_agent import StructuredAgent

if TYPE_CHECKING:
    from tiny_coder.tui import TerminalApp

InputMode = Literal["followup", "steering"]


def split_command(text: str) -> list[str]:
    """Split a terminal command, preserving Windows path backslashes."""
    lexer = shlex.shlex(text, posix=False)
    lexer.whitespace_split = True
    lexer.commenters = ""
    return [
        token[1:-1] if len(token) >= 2 and token[0] == token[-1] and token[0] in "\"'" else token
        for token in lexer
    ]


@dataclass(frozen=True)
class Completion:
    text: str
    start_position: int
    display_meta: str = ""


class CommandHistory:
    """Read and append the prompt-toolkit multiline history format."""

    def __init__(self, path: Path, *, previous: Path | None = None) -> None:
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        if previous is not None and not path.exists() and previous.is_file():
            copyfile(previous, path)
        self.entries: list[str] = []
        lines: list[str] = []
        if path.exists():
            with path.open(encoding="utf-8", newline="\n") as stream:
                for line in stream.read().splitlines():
                    if line.startswith("+"):
                        lines.append(line[1:])
                    elif lines:
                        self.entries.append("\n".join(lines))
                        lines = []
            if lines:
                self.entries.append("\n".join(lines))
        self.entries = [entry for entry, _ in groupby(self.entries)]

    def append(self, text: str) -> None:
        if self.entries and self.entries[-1] == text:
            return
        with self.path.open("a", encoding="utf-8", newline="\n") as stream:
            stream.write(f"\n# {datetime.now()}\n")
            stream.writelines(f"+{line}\n" for line in text.split("\n"))
        self.entries.append(text)


class TerminalSession(ABC):
    """Supply commands and presentation settings for one interactive agent session."""

    accepts_prompts = False
    logger_name = "tiny_coder"
    prompt_hint = "请先输入一条指令，输入 /help 查看。"
    banner = "输入 /help 查看指令。"
    help_footer = "输入 /exit 退出终端。"

    def __init__(self, agent: StructuredAgent, directory: Path, history: Path) -> None:
        self.agent = agent
        self.directory = directory
        self.history_path = history
        self.previous_history_path: Path | None = None
        self._command_task: asyncio.Future[int] | None = None
        self._interrupted = False
        self.steering: Steering | None = None

    @property
    def input_mode(self) -> InputMode:
        return "followup"

    def command_help(self) -> Iterable[tuple[str, str]]:
        return ()

    def completions(self, text: str) -> Iterable[Completion]:
        if text.startswith("/"):
            commands = (*self.command_help(), ("/help", "查看指令"), ("/exit", "退出终端"))
            for command, help_text in commands:
                if command.startswith(text):
                    yield Completion(command, -len(text), help_text)

    def configure(self, text: str) -> bool:
        """Apply an immediate session command and report whether it was handled."""
        return False

    @abstractmethod
    def command(self, text: str) -> Awaitable[int]:
        """Validate an input and return its execution coroutine."""

    async def execute(
        self, text: str, *, followup: str | None = None, handle_sigint: bool = True
    ) -> int:
        if self.configure(text):
            return 0
        self._interrupted = False
        steering = Steering()
        self.steering = steering
        previous_handler = signal.getsignal(signal.SIGINT) if handle_sigint else None
        try:
            if handle_sigint:
                signal.signal(signal.SIGINT, self._interrupt_command)
            with steering.activate():
                if followup:
                    steering.add(followup)
                self._command_task = asyncio.ensure_future(self.command(text))
                return await self._command_task
        except asyncio.CancelledError:
            if not self._interrupted:
                raise
            print("\n已中断当前指令。/exit 或 Ctrl+Q 退出。")
            return 130
        finally:
            if steering.pending:
                print(f"\n有 {steering.pending} 条补充要求未送达模型，当前任务已结束。")
            self.steering = None
            self._command_task = None
            if previous_handler is not None:
                signal.signal(signal.SIGINT, previous_handler)

    def steer(self, text: str) -> bool:
        task = self._command_task
        if self.steering is None or task is None or task.done() or self._interrupted:
            return False
        self.steering.add(text)
        return True

    def _interrupt_command(self, signum: int, frame: FrameType | None) -> None:
        self.interrupt()

    def interrupt(self) -> None:
        if self._interrupted:
            return
        self._interrupted = True
        task = self._command_task
        if task is not None:
            task.get_loop().call_soon_threadsafe(task.cancel)


_SessionT = TypeVar("_SessionT", bound=TerminalSession)


async def run_terminal(
    session: _SessionT,
    *,
    app_factory: Callable[[_SessionT], TerminalApp] | None = None,
) -> int:
    """Run the optional Textual interface for a configured session."""
    if app_factory is None:
        try:
            # Load the optional interface only for interactive invocations.
            from tiny_coder.tui import TerminalApp
        except ModuleNotFoundError as error:
            if error.name in {"rich", "textual"}:
                raise ValueError(
                    "Install tiny-coder[tui] to start the interactive terminal."
                ) from error
            raise
        app_factory = TerminalApp

    async with session.agent:
        app = app_factory(session)
        try:
            result = await app.run_async()
            if app.external_cancelled:
                raise asyncio.CancelledError
            if app.command_error is not None:
                raise app.command_error
            return result or 0
        finally:
            await app.stop_command()
