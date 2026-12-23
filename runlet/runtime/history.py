"""Projection of durable events into the dialogue the model reads."""

from __future__ import annotations

import json
from typing import Any, Mapping

from ..core import events as ev
from ..ports.storage import Store

_SPOKEN = frozenset({ev.COMPLETED, ev.FAILED, ev.CANCELLED, ev.INTERRUPTED})


async def project_history(
    store: Store, conversation_id: str, *, before_seq: int
) -> list[dict[str, Any]]:
    """The dialogue from earlier spoken turns before ``before_seq``.

    Only dialogue is projected (user texts, final assistant messages,
    questions and steer messages); old tool rounds are not replayed.
    """

    events: list[ev.Event] = []
    cursor = 0
    while True:
        page = await store.list_events(
            conversation_id,
            after=cursor,
            limit=500,
            kinds=[ev.TURN_STARTED, ev.TURN_ENDED, ev.MESSAGE, ev.STEER, ev.QUESTION],
        )
        if not page:
            break
        stop = False
        for item in page:
            if item.seq is None:
                continue
            if item.seq >= before_seq:
                stop = True
                break
            events.append(item)
            cursor = item.seq
        if stop or len(page) < 500:
            break

    outcome: dict[str, str] = {}
    for item in events:
        if item.kind == ev.TURN_ENDED:
            outcome[item.turn_id] = str(item.data.get("outcome") or "")

    def spoken(turn_id: str) -> bool:
        return outcome.get(turn_id) in _SPOKEN

    history: list[dict[str, Any]] = []
    for item in events:
        data = item.data
        if item.kind == ev.STEER:
            text = str(data.get("text") or "").strip()
            if text:
                history.append({"role": "user", "content": text})
            continue
        if not spoken(item.turn_id):
            continue
        if item.kind == ev.TURN_STARTED:
            turn_input = data.get("input") if isinstance(data.get("input"), Mapping) else {}
            text = str(turn_input.get("text") or "").strip()
            if not text and isinstance(turn_input.get("answers"), Mapping):
                text = json.dumps(dict(turn_input["answers"]), ensure_ascii=False)
            if text:
                history.append({"role": "user", "content": text})
        elif item.kind == ev.MESSAGE:
            text = str(data.get("text") or "").strip()
            if text and data.get("final"):
                history.append({"role": "assistant", "content": text})
        elif item.kind == ev.QUESTION:
            if data.get("kind") == "approval":
                note = str(data.get("note") or "").strip()
                question = note or f"Approve running tool {data.get('tool_name') or 'tool'}?"
            else:
                asked = data.get("questions")
                if not isinstance(asked, list):
                    asked = [{"question": data.get("question")}]
                texts = [
                    str(entry.get("question") or "").strip()
                    for entry in asked
                    if isinstance(entry, Mapping)
                ]
                if not any(texts):
                    fields = data.get("fields")
                    if isinstance(fields, list):
                        texts = [
                            f"{entry.get('name')}: {entry.get('description') or ''}".strip(": ")
                            for entry in fields
                            if isinstance(entry, Mapping) and entry.get("name")
                        ]
                question = "\n".join(text for text in texts if text)
            if question:
                history.append({"role": "assistant", "content": question})
    return history


__all__ = ["project_history"]
