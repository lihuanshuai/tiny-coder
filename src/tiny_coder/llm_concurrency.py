"""Request slots shared by tiny-coder processes running as the same user."""

from __future__ import annotations

import asyncio
import errno
import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from hashlib import sha256
from pathlib import Path
from typing import BinaryIO
from urllib.parse import urlsplit

if sys.platform == "win32":
    import msvcrt
else:
    import fcntl


def _try_lock(slot: BinaryIO) -> bool:
    try:
        if sys.platform == "win32":
            msvcrt.locking(slot.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            fcntl.flock(slot.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as error:
        if error.errno not in {errno.EACCES, errno.EAGAIN, errno.EDEADLK}:
            raise
        return False
    return True


@asynccontextmanager
async def request_slot(base_url: str, limit: int) -> AsyncIterator[None]:
    url = urlsplit(base_url)
    port = url.port or {"http": 80, "https": 443}.get(url.scheme)
    origin = f"{url.scheme}://{url.hostname}:{port}"
    directory = Path.home() / ".tiny-coder" / "llm-locks" / sha256(origin.encode()).hexdigest()
    directory.mkdir(parents=True, exist_ok=True)
    while True:
        for index in range(limit):
            # An open handle keeps the lock alive. Closing it releases the slot,
            # including when a process exits before completing the request.
            with (directory / str(index)).open("a+b") as slot:
                slot.seek(0)
                if _try_lock(slot):
                    yield
                    return
        await asyncio.sleep(0.1)
