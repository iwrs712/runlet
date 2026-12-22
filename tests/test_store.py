from __future__ import annotations

import time

import pytest

from runlet import (
    ConversationExists,
    ConversationNotFound,
    NoRunningTurn,
    RunletStore,
    TurnIdConflict,
    TurnInProgress,
    events as ev,
)


async def test_conversation_crud_and_metadata(db_url):
    store = RunletStore(db_url)
    await store.create_tables()
    conversation = await store.create_conversation(
        conversation_id="conv-1", title=None, metadata={"a": 1}
    )
    assert conversation.state == "idle"
    assert conversation.title == "New conversation"
    with pytest.raises(ConversationExists):
        await store.create_conversation(conversation_id="conv-1")
    assert (await store.get_conversation("conv-1")).meta == {"a": 1}
    updated = await store.update_meta("conv-1", {"b": 2})
    assert updated.meta == {"a": 1, "b": 2}
    assert [item.id for item in await store.list_conversations()] == ["conv-1"]
    assert await store.get_conversation("missing") is None
    await store.close()


async def test_admission_is_idempotent_and_single_active_turn(db_url):
    store = RunletStore(db_url)
    await store.create_tables()
    await store.create_conversation(conversation_id="conv-1")
    await store.create_conversation(conversation_id="conv-2")

    first = await store.admit_turn(
        "conv-1", turn_id="t1", text="hello world", owner="o1", lease_seconds=30
    )
    assert first.idempotent is False
    assert first.event.kind == ev.TURN_STARTED
    assert first.event.seq == 1
    assert first.event.data["input"] == {"type": "message", "text": "hello world"}

    replay = await store.admit_turn("conv-1", turn_id="t1", text="different")
    assert replay.idempotent is True
    assert replay.event.seq == first.event.seq

    with pytest.raises(TurnIdConflict):
        await store.admit_turn("conv-2", turn_id="t1", text="other conversation")

    with pytest.raises(TurnInProgress):
        await store.admit_turn("conv-1", turn_id="t2", text="second")

    conversation = await store.get_conversation("conv-1")
    assert conversation.state == "running"
    assert conversation.running_turn_id == "t1"
    assert conversation.title == "hello world"
    await store.close()


async def test_events_are_ordered_and_paged(db_url):
    store = RunletStore(db_url)
    await store.create_tables()
    await store.create_conversation(conversation_id="conv-1")
    await store.admit_turn("conv-1", turn_id="t1", text="go")
    second = await store.append_event(
        "conv-1", ev.MESSAGE, turn_id="t1", role=ev.ASSISTANT, data={"text": "hi", "final": False}
    )
    third = await store.append_event(
        "conv-1", ev.MESSAGE, turn_id="t1", role=ev.ASSISTANT, data={"text": "done", "final": True}
    )
    assert [second.seq, third.seq] == [2, 3]
    events = await store.list_events("conv-1", after=1)
    assert [item.kind for item in events] == [ev.MESSAGE, ev.MESSAGE]
    assert events[0].data["text"] == "hi"
    only_final = await store.list_events("conv-1", after=0, limit=10)
    assert [item.seq for item in only_final] == [1, 2, 3]
    page = await store.list_events("conv-1", after=0, limit=2)
    assert [item.seq for item in page] == [1, 2]
    assert await store.list_events("conv-1", kinds=[ev.STEER]) == []
    await store.close()


async def test_steer_joins_the_running_turn(db_url):
    store = RunletStore(db_url)
    await store.create_tables()
    await store.create_conversation(conversation_id="conv-1")
    with pytest.raises(NoRunningTurn):
        await store.admit_steer("conv-1", text="too early")
    await store.admit_turn("conv-1", turn_id="t1", text="go")
    admission = await store.admit_steer("conv-1", steer_id="s1", text="also do this")
    assert admission.turn_id == "t1"
    assert admission.event.kind == ev.STEER
    assert admission.event.seq == 2
    again = await store.admit_steer("conv-1", steer_id="s1", text="also do this")
    assert again.idempotent is True
    assert again.event.seq == admission.event.seq
    await store.close()


async def test_suspension_round_trip(db_url):
    store = RunletStore(db_url)
    await store.create_tables()
    await store.create_conversation(conversation_id="conv-1")
    await store.admit_turn("conv-1", turn_id="t1", text="question?")
    snapshot = {
        "version": 1,
        "state": {"messages": [{"role": "assistant", "content": ""}]},
        "done": {},
        "pending": "call-1",
        "payload": {"kind": "ask_user", "tool_call_id": "call-1", "questions": [{"question": "Which?"}]},
    }
    ended = await store.finish_turn(
        "conv-1", "t1", outcome=ev.AWAITING_INPUT, suspension=snapshot
    )
    assert ended is not None and ended.kind == ev.TURN_ENDED
    conversation = await store.get_conversation("conv-1")
    assert conversation.state == ev.AWAITING_INPUT
    assert conversation.suspended_turn_id == "t1"

    answer = await store.admit_turn("conv-1", turn_id="t2", text="blue")
    assert answer.event.data["input"] == {"type": "answer", "text": "blue"}
    loaded = await store.load_turn("conv-1", "t2")
    assert loaded is not None
    assert loaded.suspension == snapshot
    finished = await store.finish_turn("conv-1", "t2", outcome=ev.COMPLETED)
    assert finished is not None
    conversation = await store.get_conversation("conv-1")
    assert conversation.state == ev.COMPLETED
    assert conversation.suspended_turn_id is None
    # A second finish for the same turn is ignored.
    assert await store.finish_turn("conv-1", "t2", outcome=ev.FAILED) is None
    await store.close()


async def test_cancel_running_and_parked_turns(db_url):
    store = RunletStore(db_url)
    await store.create_tables()
    await store.create_conversation(conversation_id="conv-1")
    await store.admit_turn("conv-1", turn_id="t1", text="go")
    turn_id = await store.request_cancel("conv-1")
    assert turn_id == "t1"
    assert await store.cancel_requested("conv-1", "t1") is True
    assert await store.cancel_requested("conv-1", "other") is False
    await store.finish_turn("conv-1", "t1", outcome=ev.CANCELLED)
    assert (await store.get_conversation("conv-1")).state == ev.CANCELLED

    await store.admit_turn("conv-1", turn_id="t2", text="ask")
    await store.finish_turn(
        "conv-1", "t2", outcome=ev.AWAITING_INPUT, suspension={"version": 1, "state": {}, "pending": "c", "payload": {}, "done": {}}
    )
    assert await store.request_cancel("conv-1") is None
    conversation = await store.get_conversation("conv-1")
    assert conversation.state == ev.CANCELLED
    assert conversation.suspended_turn_id is None
    assert await store.load_turn("conv-1", "t2") is None
    await store.close()


async def test_leases_checkpoints_and_recovery_claim(db_url):
    store = RunletStore(db_url)
    await store.create_tables()
    await store.create_conversation(conversation_id="conv-1")
    now = time.time()
    await store.admit_turn(
        "conv-1", turn_id="t1", text="go", owner="owner-a", lease_seconds=30
    )
    assert await store.stale_turns(now=now) == []
    assert await store.try_claim_recovery("conv-1", "t1", "owner-b", 30, now=now) is False
    assert await store.touch_lease("conv-1", "t1", "owner-a", 30) is True
    assert await store.touch_lease("conv-1", "t1", "owner-b", 30) is False

    await store.save_checkpoint(
        "conv-1", "t1", phase="tools", state={"messages": [{"role": "user", "content": "go"}]}
    )
    checkpoint = await store.load_checkpoint("conv-1", "t1")
    assert checkpoint is not None and checkpoint.phase == "tools"
    assert checkpoint.state["messages"][0]["content"] == "go"

    future = now + 120
    assert await store.stale_turns(now=future) == [("conv-1", "t1")]
    assert await store.try_claim_recovery("conv-1", "t1", "owner-b", 30, now=future) is True
    assert await store.touch_lease("conv-1", "t1", "owner-a", 30) is False
    assert await store.touch_lease("conv-1", "t1", "owner-b", 30) is True

    await store.finish_turn("conv-1", "t1", outcome=ev.COMPLETED)
    assert await store.load_checkpoint("conv-1", "t1") is None
    assert (await store.get_conversation("conv-1")).lease_owner is None
    await store.close()


async def test_missing_conversation_raises(db_url):
    store = RunletStore(db_url)
    await store.create_tables()
    with pytest.raises(ConversationNotFound):
        await store.admit_turn("nope", text="hi")
    with pytest.raises(ConversationNotFound):
        await store.append_event("nope", ev.MESSAGE)
    with pytest.raises(ConversationNotFound):
        await store.request_cancel("nope")
    await store.close()


async def test_timestamps_round_trip_with_utc_offset(db_url):
    store = RunletStore(db_url)
    await store.create_tables()
    conversation = await store.create_conversation(conversation_id="conv-utc")
    assert conversation.to_dict()["created_at"].endswith("+00:00")
    event = await store.append_event("conv-utc", ev.MESSAGE, turn_id="t1", role=ev.ASSISTANT, data={"text": "hi"})
    assert event.at is not None and event.at.endswith("+00:00")
    replayed = await store.list_events("conv-utc")
    assert replayed[0].at is not None and replayed[0].at.endswith("+00:00")
    await store.close()
