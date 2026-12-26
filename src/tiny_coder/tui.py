from __future__ import annotations

import asyncio
import logging
import sys
from collections import deque
from copy import copy
from typing import TextIO

from pydantic import BaseModel
from rich.ansi import AnsiDecoder
from rich.cells import cell_len
from rich.segment import Segment
from rich.text import Text
from textual import events
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.content import Content
from textual.geometry import Size
from textual.scroll_view import ScrollView
from textual.selection import Selection
from textual.strip import Strip
from textual.visual import Visual
from textual.widgets import Footer, Static, TextArea

from tiny_coder.terminal import CommandHistory, Completion, TerminalSession


class CommandOutput(ScrollView):
    """Keep bounded rendered lines and redraw only the unfinished stream line."""

    MAX_LINES = 2000
    MAX_PENDING = 32768

    def __init__(self) -> None:
        super().__init__(id="output")
        self.completed: deque[Text] = deque(maxlen=self.MAX_LINES)
        self.newlines: deque[bool] = deque(maxlen=self.MAX_LINES)
        self.line_number = 0
        self.strips: deque[Strip] = deque(maxlen=self.MAX_LINES)
        self.pending = ""
        self.partial: list[Strip] = []
        self.decoder = AnsiDecoder()
        self.fragments: list[str] = []

    def append(self, text: str) -> None:
        self.fragments.append(text)

    def _render_text(self, text: Text, line_number: int) -> list[Strip]:
        width = max(1, self.scrollable_content_region.width)
        strips = Visual.to_strips(
            self,
            Content.from_rich_text(text),
            width,
            None,
            self.visual_style,
            apply_selection=False,
        )
        return [
            strip.apply_offsets(
                next(
                    (
                        segment.style.meta["offset"][0]
                        for segment in strip
                        if segment.style and "offset" in segment.style.meta
                    ),
                    0,
                ),
                line_number,
            )
            for strip in strips
        ]

    def get_selection(self, selection: Selection) -> tuple[str, str]:
        selected: list[str] = []
        lines = [*self.completed, copy(self.decoder).decode_line(self.pending)]
        newlines = [*self.newlines, False]
        for index, (line, newline) in enumerate(
            zip(lines, newlines), start=self.line_number - len(self.completed)
        ):
            if (span := selection.get_span(index)) is not None:
                start, end = span
                selected.append(line.plain[start : None if end == -1 else end])
                if end == -1 and newline:
                    selected.append("\n")
        return "".join(selected), ""

    def flush(self) -> None:
        if not self.fragments:
            return
        follow = self.is_vertical_scroll_end and self.text_selection is None
        self.pending += "".join(self.fragments)
        self.fragments.clear()
        evicted = 0
        while "\n" in self.pending or len(self.pending) > self.MAX_PENDING:
            newline = self.pending.find("\n")
            if 0 <= newline <= self.MAX_PENDING:
                line, self.pending = self.pending.split("\n", 1)
            else:
                line, self.pending = (
                    self.pending[: self.MAX_PENDING],
                    self.pending[self.MAX_PENDING :],
                )
            text = self.decoder.decode_line(line)
            self.completed.append(text)
            self.newlines.append(0 <= newline <= self.MAX_PENDING)
            strips = self._render_text(text, self.line_number)
            self.line_number += 1
            evicted += max(0, len(self.strips) + len(strips) - self.MAX_LINES)
            self.strips.extend(strips)
        # Decode from the last complete line's state; a split escape sequence is
        # reparsed with its next fragment, without changing the committed state.
        self.partial = (
            self._render_text(copy(self.decoder).decode_line(self.pending), self.line_number)
            if self.pending
            else []
        )
        if evicted and self.text_selection is not None:
            self.screen.clear_selection()
        self.virtual_size = Size(
            self.scrollable_content_region.width, len(self.strips) + len(self.partial)
        )
        self.refresh()
        if follow:
            self.scroll_end(animate=False, x_axis=False)
        elif evicted:
            self.scroll_to(y=max(0, self.scroll_y - evicted), animate=False, immediate=True)

    def on_resize(self) -> None:
        self.strips.clear()
        for index, text in enumerate(self.completed, start=self.line_number - len(self.completed)):
            self.strips.extend(self._render_text(text, index))
        self.partial = (
            self._render_text(copy(self.decoder).decode_line(self.pending), self.line_number)
            if self.pending
            else []
        )
        self.virtual_size = Size(
            self.scrollable_content_region.width, len(self.strips) + len(self.partial)
        )

    def render_line(self, y: int) -> Strip:
        index = y + int(self.scroll_y)
        if index < len(self.strips):
            strip = self.strips[index]
        elif index - len(self.strips) < len(self.partial):
            strip = self.partial[index - len(self.strips)]
        else:
            return Strip.blank(self.size.width, self.rich_style)
        strip = strip.apply_style(self.rich_style)
        first = next(iter(strip), None)
        if self.text_selection is not None and first is not None and first.style is not None:
            x, line_number = first.style.meta["offset"]
            if (span := self.text_selection.get_span(line_number)) is not None:
                start, end = span
                start_cell = cell_len(strip.text[: max(0, start - x)])
                end_cell = (
                    strip.cell_length if end == -1 else cell_len(strip.text[: max(0, end - x)])
                )
                style = self.screen.get_component_rich_style("screen--selection", partial=True)
                strip = Strip.join(
                    (
                        strip.crop(0, start_cell),
                        Strip(
                            Segment.apply_style(strip.crop(start_cell, end_cell), post_style=style)
                        ),
                        strip.crop(end_cell),
                    )
                )
        return strip


class CommandInput(TextArea):
    async def on_key(self, event: events.Key) -> None:
        app = self.app
        if not isinstance(app, TerminalApp):
            return
        if event.key in ("up", "down") and not app.candidates:
            return
        if event.key in ("enter", "ctrl+j", "tab", "up", "down", "right"):
            event.prevent_default()
            event.stop()
            if event.key == "ctrl+j":
                self.insert("\n")
            elif event.key == "enter":
                if app.selected is not None:
                    app.accept_completion()
                else:
                    app.submit()
            elif event.key == "tab":
                app.select_completion(1)
            elif event.key in ("up", "down"):
                direction = -1 if event.key == "up" else 1
                app.select_completion(direction)
            elif app.history_suggestion and self.cursor_location == self.document.end:
                self.load_text(self.text + app.history_suggestion)
                self.move_cursor(self.document.end)
            else:
                self.action_cursor_right()


class QueuedCommand(BaseModel):
    command: str
    followup: str | None = None


class TerminalApp(App[int]):
    CSS = """
    #status { height: 1; background: $primary; color: auto; }
    #output { height: 1fr; }
    #followups { height: auto; max-height: 5; padding: 0 1; background: $surface; }
    #suggestions { height: auto; max-height: 5; }
    #command { height: 5; border: round $primary; }
    """
    BINDINGS = [
        Binding("ctrl+up", "recall(-1)", "上一条历史", priority=True),
        Binding("ctrl+down", "recall(1)", "下一条历史", priority=True),
        Binding("pageup", "output_page_up", "向上翻页", priority=True),
        Binding("pagedown", "output_page_down", "向下翻页", priority=True),
        Binding("ctrl+end", "output_end", "最新输出", priority=True),
        Binding("ctrl+c", "interrupt", "中断任务", priority=True),
        Binding("ctrl+q", "leave", "退出", priority=True),
    ]

    def __init__(self, session: TerminalSession) -> None:
        super().__init__()
        self.theme = "atom-one-light"
        self.session = session
        self.history = CommandHistory(session.history_path, previous=session.previous_history_path)
        self.candidates: list[Completion] = []
        self.selected: int | None = None
        self.history_suggestion = ""
        self.preview_text: str | None = None
        self.preview_cursor: tuple[int, int] | None = None
        self.completion_base = ""
        self.completion_cursor = 0
        self.history_index = len(self.history.entries)
        self.draft = ""
        self.command_task: asyncio.Task[int] | None = None
        self.queue: deque[QueuedCommand] = deque()
        self.current_command: str | None = None
        self.command_error: BaseException | None = None
        self.external_cancelled = False
        self.exit_code = 0
        self.closing = False
        self.cancel_requested = False
        self.screen_active = False
        self.output = CommandOutput()
        self.input = CommandInput(id="command")
        self.initial_streams = (sys.stdout, sys.stderr)
        self.capture_stderr: TextIO | None = None
        self.saved_streams: list[tuple[logging.StreamHandler[TextIO], TextIO]] = []

    def compose(self) -> ComposeResult:
        yield Static(self.status_text(), id="status")
        yield self.output
        yield Static("", id="followups", markup=False)
        yield Static("", id="suggestions", markup=False)
        yield self.input
        yield Footer()

    def on_mount(self) -> None:
        self.screen_active = True
        self.update_status()
        self.begin_capture_print(self)
        self.capture_stderr = sys.stderr
        # Existing stderr handlers may predate Textual's stream proxy.
        for handler in logging.getLogger(self.session.logger_name).handlers:
            if (
                isinstance(handler, logging.StreamHandler)
                and not isinstance(handler, logging.FileHandler)
                and handler.stream in self.initial_streams
            ):
                self.saved_streams.append((handler, handler.stream))
                handler.setStream(sys.stderr)
        self.set_interval(0.05, self.output.flush)
        self.input.focus()
        self.output.append(self.session.banner + "\n")

    def on_unmount(self) -> None:
        self.screen_active = False
        for handler, stream in self.saved_streams:
            handler.setStream(stream)
        # Commands may reconfigure this logger while the capture is active.
        for handler in logging.getLogger(self.session.logger_name).handlers:
            if (
                isinstance(handler, logging.StreamHandler)
                and not isinstance(handler, logging.FileHandler)
                and handler.stream is self.capture_stderr
            ):
                handler.setStream(self.initial_streams[1])

    def on_print(self, event: events.Print) -> None:
        self.output.append(event.text)

    def on_text_area_changed(self, event: TextArea.Changed) -> None:
        self.update_suggestions()

    def on_text_area_selection_changed(self, event: TextArea.SelectionChanged) -> None:
        self.update_suggestions()

    def update_suggestions(self) -> None:
        if (
            self.input.text == self.preview_text
            and self.input.cursor_location == self.preview_cursor
        ):
            return
        self.preview_text = None
        row, column = self.input.cursor_location
        before = "\n".join(
            self.input.text.split("\n")[:row] + [self.input.text.split("\n")[row][:column]]
        )
        self.candidates = list(self.session.completions(before)) if before else []
        self.selected = None
        self.history_suggestion = next(
            (
                entry[len(self.input.text) :]
                for entry in reversed(self.history.entries)
                if self.input.text
                and entry.startswith(self.input.text)
                and entry != self.input.text
            ),
            "",
        )
        self.show_suggestions()

    def show_suggestions(self) -> None:
        entries = [
            f"{'›' if index == self.selected else ' '} {item.text}  {item.display_meta}"
            for index, item in enumerate(self.candidates)
        ]
        if self.selected is not None:
            entries = entries[max(0, self.selected - 2) : self.selected + 3]
        self.query_one("#suggestions", Static).update(
            "\n".join(entries[:5])
            or (f"→ {self.history_suggestion}" if self.history_suggestion else "")
        )

    def select_completion(self, direction: int) -> None:
        if self.candidates:
            if self.selected is None:
                self.completion_base = self.input.text
                row, column = self.input.cursor_location
                self.completion_cursor = (
                    sum(len(line) + 1 for line in self.input.text.split("\n")[:row]) + column
                )
            self.selected = (
                (self.selected if self.selected is not None else (-1 if direction > 0 else 0))
                + direction
            ) % len(self.candidates)
            completion = self.candidates[self.selected]
            start = self.completion_cursor + completion.start_position
            self.preview_text = (
                self.completion_base[:start]
                + completion.text
                + self.completion_base[self.completion_cursor :]
            )
            self.input.load_text(self.preview_text)
            before = self.preview_text[: start + len(completion.text)]
            self.input.move_cursor((before.count("\n"), len(before.rsplit("\n", 1)[-1])))
            self.preview_cursor = self.input.cursor_location
            self.show_suggestions()

    def accept_completion(self) -> None:
        if self.selected is None:
            return
        self.candidates = []
        self.selected = None
        self.query_one("#suggestions", Static).update("")

    def action_recall(self, direction: int) -> None:
        if self.history_index == len(self.history.entries):
            self.draft = self.input.text
        self.history_index = max(0, min(len(self.history.entries), self.history_index + direction))
        self.input.load_text(
            self.history.entries[self.history_index]
            if self.history_index < len(self.history.entries)
            else self.draft
        )
        self.input.move_cursor(self.input.document.end)

    def submit(self) -> None:
        text = self.input.text.strip()
        exit_requested = text in ("/exit", "/quit", ":q", ":quit")
        if exit_requested and (
            self.command_task is None
            or self.session.input_mode == "steering"
            or self.cancel_requested
        ):
            self.action_leave()
            return
        if self.closing:
            return
        if not text:
            return
        if self.cancel_requested and self.command_task is not None:
            self.output.append("当前任务正在取消，输入未提交。\n")
            return
        try:
            configured = self.session.configure(text)
        except (ValueError, SystemExit) as error:
            if isinstance(error, ValueError):
                self.output.append(f"配置失败：{error}\n")
            return
        if configured:
            self.remember(text)
            self.update_status()
            return
        if exit_requested:
            command = QueuedCommand(command="/exit")
        elif not text.startswith("/"):
            if not self.session.accepts_prompts and self.current_command is None:
                self.output.append(self.session.prompt_hint + "\n")
                return
            if self.command_task is not None and self.session.input_mode == "steering":
                if not self.session.steer(text):
                    self.output.append("当前任务未运行或正在结束，补充要求未提交。\n")
                    return
                self.remember(text)
                self.output.append(f"\n补充要求已排队，将用于后续模型调用：{text}\n")
                return
            if self.session.accepts_prompts:
                command = QueuedCommand(command=text)
            else:
                assert self.current_command is not None
                command = QueuedCommand(command=self.current_command, followup=text)
        else:
            command = QueuedCommand(command=text)
        if self.command_task is not None:
            if self.session.input_mode == "steering":
                self.output.append("已有指令执行中；Ctrl+C 可取消。\n")
                return
            self.queue.append(command)
            self.remember(text)
            self.update_status()
            return
        self.remember(text)
        self.start_command(command)

    def remember(self, text: str) -> None:
        self.history.append(text)
        self.history_index = len(self.history.entries)
        self.input.load_text("")

    def status_text(self) -> str:
        state = "执行中" if self.command_task is not None else "就绪"
        return (
            f"{self.session.directory.name} · {state} · {self.session.input_mode}"
            f" · 排队 {len(self.queue)}"
        )

    def update_status(self) -> None:
        self.query_one("#status", Static).update(self.status_text())
        self.input.border_title = (
            ("追加任务" if self.session.input_mode == "followup" else "补充要求")
            if self.command_task is not None
            else "输入指令"
        )
        self.update_queue()

    def update_queue(self) -> None:
        panel = self.query_one("#followups", Static)
        panel.display = bool(self.queue)
        preview = Text(no_wrap=True, overflow="ellipsis")
        if self.queue:
            preview.append(f"待执行 · {len(self.queue)}", style="bold")
        for index, command in enumerate(self.queue):
            if index == 3:
                preview.append(f"\n还有 {len(self.queue) - index} 条")
                break
            content = " ".join((command.followup or command.command).split())
            kind = "追加" if command.followup else "指令"
            preview.append(f"\n{index + 1}. {kind}：{content}")
        panel.update(preview)

    def start_command(self, command: QueuedCommand) -> None:
        if command.command not in ("/help", "/exit"):
            self.current_command = command.command
        if command.followup:
            self.output.append(f"\n追加任务\n> {command.followup}\n")
        else:
            self.output.append(f"\n> {command.command}\n")
        self.cancel_requested = False
        self.command_task = asyncio.create_task(self.execute(command))
        self.update_status()
        # Textual enables eager tasks in run_async: a fast command may finish
        # before create_task returns. Release the slot in a scheduled callback.
        self.command_task.add_done_callback(self.command_finished)

    async def execute(self, command: QueuedCommand) -> int:
        try:
            if self.cancel_requested:
                return 130
            elif command.command == "/exit":
                self.closing = True
            elif command.command == "/help":
                lines = [
                    f"{name}：{description}" for name, description in self.session.command_help()
                ]
                lines.append(self.session.help_footer)
                self.output.append("\n".join(lines) + "\n")
            else:
                return await self.session.execute(
                    command.command, followup=command.followup, handle_sigint=False
                )
        except SystemExit as error:
            return int(error.code or 0)
        except Exception as error:
            logging.getLogger(__name__).exception("terminal command failed")
            self.output.append(f"指令失败：{error}\n")
            return 1
        return 0

    def command_finished(self, task: asyncio.Task[int]) -> None:
        self.command_task = None
        status = 0
        if task.cancelled():
            self.external_cancelled = True
            self.closing = True
        elif (error := task.exception()) is not None:
            self.command_error = error
            self.closing = True
        else:
            status = task.result()
            self.exit_code = max(self.exit_code, status)
        if status and self.queue:
            self.output.append(f"当前指令失败，已丢弃 {len(self.queue)} 条排队任务。\n")
        if status or self.closing or self.cancel_requested or not self.screen_active:
            self.queue.clear()
        elif self.queue:
            self.start_command(self.queue.popleft())
        if self.screen_active:
            self.update_status()
            self.output.flush()
        if self.closing:
            self.exit(self.exit_code)

    def action_output_page_up(self) -> None:
        self.output.scroll_page_up(animate=False)

    def action_output_page_down(self) -> None:
        self.output.scroll_page_down(animate=False)

    def action_output_end(self) -> None:
        self.output.scroll_end(animate=False, x_axis=False)

    def action_interrupt(self) -> None:
        if self.command_task is None:
            return
        self.queue.clear()
        self.update_queue()
        self.cancel_requested = True
        self.session.interrupt()
        self.query_one("#status", Static).update("取消中；等待清理")

    def action_leave(self) -> None:
        self.closing = True
        self.queue.clear()
        if self.screen_active:
            self.update_queue()
        if self.command_task is None:
            self.exit(self.exit_code)
        else:
            self.cancel_requested = True
            self.session.interrupt()

    async def stop_command(self) -> None:
        self.queue.clear()
        task = self.command_task
        if task is not None:
            self.cancel_requested = True
            self.session.interrupt()
            await task
