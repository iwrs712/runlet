#!/usr/bin/env python3
"""Human-in-the-loop suspension: a tool parks the turn, the answer resumes it.

    python examples/approval_flow.py

The third model response only exists so the demo can run offline; the parts
that matter are the real ``ask_user`` tool, the ``awaiting_input`` ending, the
stored ``LoopSnapshot`` and the resumed tool call seen by the model.
"""

from __future__ import annotations

import asyncio
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from runlet import Runlet, RunletConfig, events as ev  # noqa: E402
from runlet.testing import ScriptedModel, wait_for_state  # noqa: E402


async def main() -> None:
    workdir = Path(tempfile.mkdtemp(prefix="runlet-approval-"))
    model = ScriptedModel(
        [
            {
                "reasoning": "Deploying needs the operator's approval first.",
                "tool_calls": [
                    {
                        "id": "ask-1",
                        "name": "ask_user",
                        "arguments": {
                            "question": "Deploy release v2 to production?",
                            "options": ["Yes", "No"],
                        },
                    }
                ],
            },
            {"content": "Understood — deployment cancelled. Nothing was changed."},
        ]
    )
    kernel = Runlet(
        RunletConfig(
            database_url=f"sqlite+aiosqlite:///{workdir / 'runlet.db'}",
            model=model,
            system_prompt="You are an operations agent. Ask before anything irreversible.",
            recovery_interval=None,
        )
    )
    await kernel.start()
    try:
        conversation = await kernel.create_conversation(title="approval flow")
        conversation_id = conversation["id"]
        await kernel.submit_turn(conversation_id, "Please deploy release v2 to production.")
        await wait_for_state(kernel, conversation_id, ev.AWAITING_INPUT)

        events = await kernel.get_events(conversation_id)
        question = [item for item in events if item["kind"] == ev.QUESTION][-1]
        asked = question["data"]["questions"][0]
        labels = [item["label"] if isinstance(item, dict) else item for item in asked.get("options", [])]
        print(f"agent asks : {asked['question']}  options={labels}")
        print(f"turn ended : {[i for i in events if i['kind'] == ev.TURN_ENDED][-1]['data']['outcome']}")

        # The answer is an ordinary message; admission types it as "answer".
        await kernel.submit_turn(conversation_id, "No")
        await wait_for_state(kernel, conversation_id, ev.COMPLETED)
        events = await kernel.get_events(conversation_id)
        print(f"final state: {[i for i in events if i['kind'] == ev.TURN_ENDED][-1]['data']['outcome']}")
        print(f"agent says : {[i for i in events if i['kind'] == ev.MESSAGE][-1]['data']['text']}")

        resumed_result = [m for m in model.calls[1]["messages"] if m.get("role") == "tool"][-1]
        print(f"resumed tool result the model saw: {resumed_result['content']}")
    finally:
        await kernel.close()


if __name__ == "__main__":
    asyncio.run(main())
