"""A single full-duplex FC connection. Only this module owns the socket."""

import asyncio
import json
import logging
from collections.abc import Awaitable, Callable

import websockets
from websockets.exceptions import ConnectionClosed

from . import protocol
from .protocol import Event

logger = logging.getLogger(__name__)


class OmniSessionClosedError(ConnectionError):
    """Raised when the upstream Omni backend terminates the session."""

    def __init__(self, reason: str = "") -> None:
        self.reason = reason
        detail = f" ({reason})" if reason else ""
        super().__init__(f"Omni closed the session{detail}")


class OmniClient:
    def __init__(self, url: str):
        self.url = url
        self._outgoing: asyncio.Queue[Event] = asyncio.Queue(maxsize=8)

    def send(self, message: Event) -> None:
        # Never silently drop a tool result or build up seconds of stale media.
        self._outgoing.put_nowait(message)

    def discard_pending_media(self) -> None:
        """On revocation drop unsent frames while preserving tool results in order."""
        for _ in range(self._outgoing.qsize()):
            message = self._outgoing.get_nowait()
            self._outgoing.task_done()
            if message["type"] != "input.append":
                self._outgoing.put_nowait(message)

    async def _write(self, ws) -> None:
        while True:
            message = await self._outgoing.get()
            await ws.send(json.dumps(message))
            self._outgoing.task_done()

    async def run(self, init: Event, on_event: Callable[[Event], Awaitable[None]]) -> None:
        # websockets' receive queue provides bounded reader backpressure.
        async with websockets.connect(self.url, open_timeout=10, close_timeout=2, max_queue=32, max_size=4 << 20) as ws:
            await ws.send(json.dumps(init))
            closed = False
            try:
                async with asyncio.timeout(30):
                    first = protocol.parse(await ws.recv())
                if first["type"] != "session.created":
                    if first["type"] == "session.closed":
                        closed = True
                        raise OmniSessionClosedError(str(first.get("reason") or ""))
                    raise ValueError("Omni initialization rejected")
                await on_event(first)
                async with asyncio.TaskGroup() as group:
                    group.create_task(self._write(ws))
                    while True:
                        event = protocol.parse(await ws.recv())
                        if event["type"] == "session.closed":
                            closed = True
                            raise OmniSessionClosedError(str(event.get("reason") or ""))
                        await on_event(event)
            finally:
                # The writer has stopped, so close cannot race an input.append.
                if not closed:
                    try:
                        async with asyncio.timeout(2):
                            await ws.send(json.dumps(protocol.session_close()))
                            while protocol.parse(await ws.recv())["type"] != "session.closed":
                                pass
                    except (TimeoutError, ConnectionClosed, ValueError):
                        logger.warning("Omni closed without acknowledging session.close")
