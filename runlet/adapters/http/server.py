"""HTTP surface for a kernel: conversations, turns, events and the SSE tail.

Run it with any ASGI server::

    app = create_app(kernel)
    uvicorn.run(app, host="127.0.0.1", port=8000)

The routes mirror the production control plane: one subscription per
conversation (``GET /conversations/{id}/stream``) that replays after the cursor
and then streams live frames; ``Last-Event-ID`` resumes a reconnect.
"""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Header, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from ...ports.storage import (
    ConversationExists,
    ConversationNotFound,
    NoRunningTurn,
    TurnIdConflict,
    TurnInProgress,
)
from ...runtime.runlet import Runlet


class NewConversation(BaseModel):
    conversation_id: str | None = None
    title: str | None = None
    working_dir: str | None = None
    metadata: dict[str, Any] | None = None


class TurnBody(BaseModel):
    text: str = ""
    turn_id: str | None = None
    input: dict[str, Any] | None = None


class SteerBody(BaseModel):
    text: str = Field(min_length=1)
    steer_id: str | None = None


class RecoverBody(BaseModel):
    now: float | None = None


def _http_error(exc: Exception) -> HTTPException:
    if isinstance(exc, ConversationNotFound):
        return HTTPException(status_code=404, detail=str(exc))
    if isinstance(exc, (TurnInProgress, TurnIdConflict, NoRunningTurn)):
        return HTTPException(status_code=409, detail=str(exc))
    if isinstance(exc, ValueError):
        return HTTPException(status_code=400, detail=str(exc))
    return HTTPException(status_code=500, detail="internal error")


def create_app(
    kernel: Runlet,
    *,
    ui_dir: str | Path | None = None,
    cors_origins: Sequence[str] | None = None,
) -> FastAPI:
    """Build the FastAPI app for one Runlet instance.

    ``ui_dir`` mounts the built React inspector at ``/`` (API routes keep
    precedence); ``cors_origins`` enables CORS for a separately served UI.
    """

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        await kernel.start()
        try:
            yield
        finally:
            await kernel.close()

    app = FastAPI(title="runlet", version="0.1.0", lifespan=lifespan)
    app.state.kernel = kernel
    if cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=list(cors_origins),
            allow_credentials=False,
            allow_methods=["*"],
            allow_headers=["*"],
        )

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {"status": "ok", "instance_id": kernel.instance_id}

    @app.post("/conversations", status_code=201)
    async def create_conversation(body: NewConversation) -> dict[str, Any]:
        try:
            return await kernel.create_conversation(
                conversation_id=body.conversation_id,
                title=body.title,
                working_dir=body.working_dir,
                metadata=body.metadata,
            )
        except Exception as exc:  # noqa: BLE001
            if isinstance(exc, ConversationExists):
                raise HTTPException(status_code=409, detail=str(exc)) from exc
            raise _http_error(exc) from exc

    @app.get("/conversations")
    async def list_conversations(
        limit: int = Query(default=50, ge=1, le=200), offset: int = Query(default=0, ge=0)
    ) -> dict[str, Any]:
        return {"conversations": await kernel.list_conversations(limit=limit, offset=offset)}

    @app.get("/conversations/{conversation_id}")
    async def get_conversation(conversation_id: str) -> dict[str, Any]:
        conversation = await kernel.get_conversation(conversation_id)
        if conversation is None:
            raise HTTPException(status_code=404, detail="conversation not found")
        return conversation

    @app.post("/conversations/{conversation_id}/turns")
    async def submit_turn(conversation_id: str, body: TurnBody) -> dict[str, Any]:
        try:
            return await kernel.submit_turn(
                conversation_id, body.text, turn_id=body.turn_id, input=body.input
            )
        except Exception as exc:  # noqa: BLE001
            raise _http_error(exc) from exc

    @app.post("/conversations/{conversation_id}/steer")
    async def steer(conversation_id: str, body: SteerBody) -> dict[str, Any]:
        try:
            return await kernel.steer(conversation_id, body.text, steer_id=body.steer_id)
        except Exception as exc:  # noqa: BLE001
            raise _http_error(exc) from exc

    @app.post("/conversations/{conversation_id}/cancel")
    async def cancel(conversation_id: str) -> dict[str, Any]:
        try:
            return await kernel.cancel(conversation_id)
        except Exception as exc:  # noqa: BLE001
            raise _http_error(exc) from exc

    @app.get("/conversations/{conversation_id}/events")
    async def list_events(
        conversation_id: str,
        after: int = Query(default=0, ge=0),
        limit: int = Query(default=500, ge=1, le=1000),
        turn_id: str | None = Query(default=None),
    ) -> dict[str, Any]:
        try:
            events = await kernel.get_events(
                conversation_id, after=after, limit=limit, turn_id=turn_id
            )
        except Exception as exc:  # noqa: BLE001
            raise _http_error(exc) from exc
        return {"events": events}

    @app.get("/conversations/{conversation_id}/stream")
    async def stream_events(
        conversation_id: str,
        request: Request,
        after: int = Query(default=0, ge=0),
        last_event_id: str | None = Header(default=None, alias="Last-Event-ID"),
    ) -> StreamingResponse:
        conversation = await kernel.get_conversation(conversation_id)
        if conversation is None:
            raise HTTPException(status_code=404, detail="conversation not found")
        try:
            cursor = max(after, int(last_event_id or "0"))
        except ValueError:
            cursor = after

        async def generate():
            try:
                async for frame in kernel.stream(conversation_id, after=cursor):
                    if await request.is_disconnected():
                        break
                    yield frame
            except asyncio.CancelledError:
                raise

        return StreamingResponse(
            generate(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.post("/maintenance/recover")
    async def recover(body: RecoverBody | None = None) -> dict[str, Any]:
        now = body.now if body is not None else None
        recovered = await kernel.recover_stale(now=now)
        return {"recovered": recovered}

    if ui_dir is not None:
        directory = Path(ui_dir)
        if not directory.is_dir():
            raise FileNotFoundError(f"inspector UI directory not found: {directory}")
        app.mount("/", StaticFiles(directory=str(directory), html=True), name="inspector")

    return app


__all__ = ["create_app"]
