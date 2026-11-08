from __future__ import annotations

import json
from collections.abc import Awaitable, Callable, Iterator, Mapping
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from types import TracebackType
from typing import Annotated

from pydantic import Field

from tiny_coder.context_tools import acknowledge_context_write
from tiny_coder.line_edit import text_lines, text_revision
from tiny_coder.state import State

FilePath = Annotated[str, Field(min_length=1)]
FileContent = Annotated[str, Field(min_length=1)]
FileRevision = Annotated[str, Field(min_length=1)]


class _FileContents(Mapping[str, str]):
    def __init__(self, paths: Mapping[str, Path]) -> None:
        self.paths = dict(paths)

    def __getitem__(self, path: str) -> str:
        with self.paths[path].open(encoding="utf-8", newline="\n") as source:
            return source.read()

    def __iter__(self) -> Iterator[str]:
        return iter(self.paths)

    def __len__(self) -> int:
        return len(self.paths)


class TemporaryFileTools:
    """Edit allowlisted working copies; the caller validates and publishes changes.

    Each successful operation changes the temporary file immediately. Subsequent
    reads and edits use its new content and revision. No edit queue is retained.
    Use as a context manager to clean up on success, failure or cancellation.
    String values create owned copies; Path values bind existing caller-owned
    temporary files directly. Closing removes only owned files and snapshots.
    """

    def __init__(
        self,
        files: Mapping[str, str | Path],
        *,
        directory: Path = Path(".cache"),
        validate: Callable[[State, str, str], Awaitable[None]] | None = None,
    ) -> None:
        self.validate = validate
        self.written: set[str] = set()
        self.recovery_path: str | None = None
        directory.mkdir(parents=True, exist_ok=True)
        self._directory = TemporaryDirectory(prefix="tiny-coder-", dir=directory)
        self.root = Path(self._directory.name)
        # Logical paths may be virtual. Never use them as filesystem paths.
        self._paths = {
            path: content if isinstance(content, Path) else self.root / f"{i}.txt"
            for i, (path, content) in enumerate(files.items())
        }
        originals = {path: self.root / f"{i}.original" for i, path in enumerate(files)}
        try:
            for path, content in files.items():
                if not isinstance(content, Path):
                    self._write(path, content)
                copyfile(self._paths[path], originals[path])
            self.originals: Mapping[str, str] = _FileContents(originals)
        except BaseException:
            self.close()
            raise

    def __enter__(self) -> TemporaryFileTools:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    def close(self) -> None:
        self._directory.cleanup()

    def read(self, path: str) -> str:
        with self._paths[path].open(encoding="utf-8", newline="\n") as source:
            return source.read()

    def contents(self) -> dict[str, str]:
        return {path: self.read(path) for path in self._paths}

    def changes(self) -> dict[str, str]:
        return {
            path: content
            for path in self.originals
            if path in self.written
            if (content := self.read(path)) != self.originals[path]
        }

    def _write(self, path: str, content: str) -> None:
        with self._paths[path].open("w", encoding="utf-8", newline="\n") as target:
            target.write(content)

    async def write_file(
        self, state: State, path: FilePath, content: FileContent, expected_revision: FileRevision
    ) -> str:
        """Validate and save complete content to the current temporary copy.

        Callers perform local or structured edits before passing the resulting
        content. Revision and domain validation run before any write.
        """
        source = self.read(path)
        current = text_revision(source)
        if expected_revision != current:
            self.recovery_path = path
            raise ValueError(
                f"write_file {path}: expected_revision is stale. Read this "
                f"working copy again and use revision {current}; no change applied. "
                "Earlier successful edits remain."
            )
        if self.validate is not None:
            await self.validate(state, path, content)
        self._write(path, content)
        self.written.add(path)
        self.recovery_path = None
        acknowledge_context_write(state, path, source, content)
        return json.dumps(
            {
                "path": path,
                "applied": True,
                "temporary": True,
                "changed": source != content,
                "revision": text_revision(content),
                "total_lines": len(text_lines(content)),
                "chars": len(content),
            },
            ensure_ascii=False,
        )
