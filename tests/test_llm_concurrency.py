from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import pytest

from tiny_coder.llm_concurrency import request_slot

_WORKER = """
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, sys.argv[1])
from tiny_coder.llm_concurrency import request_slot

Path.home = staticmethod(lambda: Path(sys.argv[2]))

async def run():
    print("waiting", flush=True)
    async with request_slot("http://localhost:18210/v1", 2):
        print("acquired", flush=True)
        await asyncio.to_thread(sys.stdin.readline)

asyncio.run(run())
"""


def test_limit_is_shared_across_working_directories(tmp_path: Path) -> None:
    async def run() -> None:
        processes: list[asyncio.subprocess.Process] = []
        try:
            for index in range(3):
                cwd = tmp_path / str(index)
                cwd.mkdir()
                process = await asyncio.create_subprocess_exec(
                    sys.executable,
                    "-c",
                    _WORKER,
                    str(Path(__file__).resolve().parents[1] / "src"),
                    str(tmp_path),
                    cwd=cwd,
                    stdin=asyncio.subprocess.PIPE,
                    stdout=asyncio.subprocess.PIPE,
                )
                processes.append(process)
                assert process.stdout is not None
                assert (await asyncio.wait_for(process.stdout.readline(), 10)).strip() == b"waiting"
                if index < 2:
                    assert (
                        await asyncio.wait_for(process.stdout.readline(), 10)
                    ).strip() == b"acquired"
            waiting = processes[-1].stdout
            assert waiting is not None
            with pytest.raises(TimeoutError):
                await asyncio.wait_for(waiting.readline(), 0.3)
            processes[0].kill()
            assert (await asyncio.wait_for(waiting.readline(), 10)).strip() == b"acquired"
        finally:
            for process in processes:
                if process.returncode is None:
                    try:
                        process.kill()
                    except ProcessLookupError:
                        pass
            await asyncio.gather(*(process.wait() for process in processes))

    asyncio.run(run())


def test_wait_is_cancellable_and_other_ports_are_independent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(Path, "home", staticmethod(lambda: tmp_path))

    async def run() -> None:
        async with request_slot("http://LOCALHOST:18210/v1", 1):
            async with asyncio.timeout(1):
                async with request_slot("http://localhost:18211/v1", 1):
                    pass
            with pytest.raises(TimeoutError):
                async with asyncio.timeout(0.2):
                    async with request_slot("http://localhost:18210/other", 1):
                        pytest.fail("the origin's slot is already held")
        async with asyncio.timeout(1):
            async with request_slot("http://localhost:18210/v1", 1):
                pass

    asyncio.run(run())
