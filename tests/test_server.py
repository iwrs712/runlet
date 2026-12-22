from __future__ import annotations

import asyncio

import httpx
import pytest

from runlet import Runlet, RunletConfig, create_app
from runlet.testing import ScriptedModel


async def wait_for_end(client: httpx.AsyncClient, conversation_id: str) -> dict:
    for _ in range(200):
        response = await client.get(f"/conversations/{conversation_id}/events")
        events = response.json()["events"]
        if any(item["kind"] == "turn.ended" for item in events):
            return {"events": events}
        await asyncio.sleep(0.01)
    raise TimeoutError("turn did not end")


async def test_http_api_end_to_end(db_url):
    model = ScriptedModel([{"content": "http answer"}])
    kernel = Runlet(
        RunletConfig(database_url=db_url, model=model, recovery_interval=None, recover_on_start=False)
    )
    await kernel.setup()
    app = create_app(kernel)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        created = await client.post("/conversations", json={"title": "via http"})
        assert created.status_code == 201
        conversation = created.json()
        conversation_id = conversation["id"]
        assert conversation["state"] == "idle"

        submitted = await client.post(
            f"/conversations/{conversation_id}/turns",
            json={"text": "say hi", "turn_id": "http-turn-1"},
        )
        assert submitted.status_code == 200
        body = submitted.json()
        assert body["turn_id"] == "http-turn-1"
        assert body["accepted_sequence"] == 1

        replay = await client.post(
            f"/conversations/{conversation_id}/turns",
            json={"text": "say hi", "turn_id": "http-turn-1"},
        )
        assert replay.json()["idempotent"] is True

        await wait_for_end(client, conversation_id)
        detail = (await client.get(f"/conversations/{conversation_id}")).json()
        assert detail["state"] == "completed"

        events = (await client.get(f"/conversations/{conversation_id}/events")).json()["events"]
        kinds = [item["kind"] for item in events]
        assert kinds == ["turn.started", "message", "turn.ended"]
        assert events[1]["data"]["text"] == "http answer"
        assert events[2]["data"]["outcome"] == "completed"

        filtered = await client.get(
            f"/conversations/{conversation_id}/events", params={"turn_id": "http-turn-1", "after": 1}
        )
        assert [item["kind"] for item in filtered.json()["events"]] == ["message", "turn.ended"]

        listed = await client.get("/conversations")
        assert [item["id"] for item in listed.json()["conversations"]] == [conversation_id]

        missing = await client.get("/conversations/nope/events")
        assert missing.status_code == 404

        steer = await client.post(f"/conversations/{conversation_id}/steer", json={"text": "late"})
        assert steer.status_code == 409

        cancelled = await client.post(f"/conversations/{conversation_id}/cancel")
        assert cancelled.status_code == 200
        assert cancelled.json()["cancelled"] is False

        recover = await client.post("/maintenance/recover", json={})
        assert recover.status_code == 200
        assert recover.json() == {"recovered": 0}

    await kernel.close()


async def test_turn_in_progress_and_id_conflict_http_errors(db_url):
    entered = asyncio.Event()
    release = asyncio.Event()

    async def slow(_messages, _tools):
        entered.set()
        await release.wait()
        return {"content": "done"}

    model = ScriptedModel([slow])
    kernel = Runlet(
        RunletConfig(database_url=db_url, model=model, recovery_interval=None, recover_on_start=False)
    )
    await kernel.setup()
    app = create_app(kernel)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        one = (await client.post("/conversations", json={})).json()["id"]
        two = (await client.post("/conversations", json={})).json()["id"]
        first = await client.post(f"/conversations/{one}/turns", json={"text": "first", "turn_id": "shared"})
        assert first.status_code == 200
        await asyncio.wait_for(entered.wait(), timeout=2)
        conflict = await client.post(f"/conversations/{one}/turns", json={"text": "second"})
        assert conflict.status_code == 409
        cross = await client.post(f"/conversations/{two}/turns", json={"text": "x", "turn_id": "shared"})
        assert cross.status_code == 409
        release.set()
        await wait_for_end(client, one)
    await kernel.close()


async def test_ui_static_hosting_and_cors(db_url, tmp_path):
    (tmp_path / "index.html").write_text("<!doctype html><title>runlet inspector</title>", encoding="utf-8")
    model = ScriptedModel([])
    kernel = Runlet(
        RunletConfig(database_url=db_url, model=model, recovery_interval=None, recover_on_start=False)
    )
    app = create_app(kernel, ui_dir=tmp_path, cors_origins=["http://localhost:5173"])
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        index = await client.get("/")
        assert index.status_code == 200
        assert "runlet inspector" in index.text
        health = await client.get("/health")
        assert health.status_code == 200
        preflight = await client.options(
            "/conversations",
            headers={
                "Origin": "http://localhost:5173",
                "Access-Control-Request-Method": "POST",
            },
        )
        assert preflight.status_code in (200, 204)
        assert preflight.headers.get("access-control-allow-origin") == "http://localhost:5173"
    await kernel.close()
