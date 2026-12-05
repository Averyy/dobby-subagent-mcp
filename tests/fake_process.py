"""A base for fake worker processes written as ``communicate(payload) -> (stdout, stderr)``.

The runner reads a worker only through its pipes. ``StreamingFake`` presents a
fake's ``communicate`` as those pipes: closing stdin runs it with everything
written, and what it returns becomes stdout and stderr, each followed by EOF.
``wait`` returns once ``returncode`` is set, so a fake that sets it in
``communicate``, up front, or in ``kill``/``terminate`` behaves as a process
would. Helpers that call ``communicate`` directly still can.
"""

from __future__ import annotations

import asyncio


class _Stdin:
    def __init__(self, owner: StreamingFake) -> None:
        self._owner = owner
        self._payload = bytearray()

    def write(self, data: bytes) -> None:
        self._payload.extend(data)

    async def drain(self) -> None:
        return None

    def close(self) -> None:
        return None

    async def wait_closed(self) -> None:
        await self._owner._run_communicate(bytes(self._payload))


class StreamingFake:
    pid = None

    def _pipes(self) -> tuple[_Stdin, asyncio.StreamReader, asyncio.StreamReader]:
        if "_fake_pipes" not in self.__dict__:
            self._fake_pipes = (_Stdin(self), asyncio.StreamReader(), asyncio.StreamReader())
        return self._fake_pipes

    @property
    def stdin(self) -> _Stdin:
        return self._pipes()[0]

    @property
    def stdout(self) -> asyncio.StreamReader:
        return self._pipes()[1]

    @property
    def stderr(self) -> asyncio.StreamReader:
        return self._pipes()[2]

    async def _run_communicate(self, payload: bytes) -> None:
        _stdin, stdout, stderr = self._pipes()
        try:
            out, err = await self.communicate(payload)  # type: ignore[attr-defined]
            stdout.feed_data(out)
            stderr.feed_data(err)
        finally:
            stdout.feed_eof()
            stderr.feed_eof()

    async def wait(self) -> int | None:
        while getattr(self, "returncode", None) is None:
            await asyncio.sleep(0.005)
        return self.returncode  # type: ignore[attr-defined]
