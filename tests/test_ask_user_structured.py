from __future__ import annotations

import json

from runlet import Runlet, RunletConfig, events as ev
from runlet.testing import ScriptedModel, events_of_kind, wait_for_state, wait_for_turn


async def test_ask_user_structured_questions_and_fields_round_trip(db_url):
    model = ScriptedModel(
        [
            {
                "tool_calls": [
                    {
                        "id": "ask-1",
                        "name": "ask_user",
                        "arguments": {
                            "questions": [
                                {
                                    "question": "Which databases should be provisioned?",
                                    "key": "databases",
                                    "header": "Databases",
                                    "options": [
                                        "Postgres",
                                        {"label": "Redis", "description": "Cache and queue"},
                                    ],
                                    "multi_select": True,
                                    "required": True,
                                }
                            ],
                            "fields": [
                                {
                                    "name": "retries",
                                    "type": "integer",
                                    "description": "How many retries?",
                                    "required": False,
                                    "default": 3,
                                },
                                {
                                    "name": "dry_run",
                                    "type": "boolean",
                                    "description": "Run in dry-run mode?",
                                },
                                {"name": "tags", "type": "array", "description": "Release tags"},
                                {
                                    "name": "mode",
                                    "type": "str",
                                    "description": "Deployment mode",
                                    "options": ["fast", "safe"],
                                },
                            ],
                        },
                    }
                ]
            },
            {"content": "Configured from your answers."},
        ]
    )
    kernel = Runlet(
        RunletConfig(
            database_url=db_url,
            model=model,
            providers=[],
            recovery_interval=None,
        )
    )
    await kernel.setup()
    conversation_id = (await kernel.create_conversation())["id"]
    await kernel.submit_turn(conversation_id, "configure the deployment")
    await wait_for_state(kernel, conversation_id, ev.AWAITING_INPUT)

    events = await kernel.get_events(conversation_id)
    question = events_of_kind(events, ev.QUESTION)[-1]["data"]
    assert question["kind"] == "ask_user"
    assert question["call_id"] == "ask-1"
    assert question["questions"][0]["key"] == "databases"
    assert question["questions"][0]["multi_select"] is True
    assert question["questions"][0]["options"] == [
        {"label": "Postgres"},
        {"label": "Redis", "description": "Cache and queue"},
    ]
    fields = {item["name"]: item for item in question["fields"]}
    assert fields["retries"]["type"] == "int"
    assert fields["retries"]["default"] == 3
    assert fields["dry_run"]["type"] == "bool"
    assert fields["tags"]["type"] == "list"
    assert fields["mode"]["options"] == ["fast", "safe"]

    await kernel.submit_turn(
        conversation_id,
        "",
        input={
            "answers": {
                "databases": ["Postgres", "Redis"],
                "retries": "5",
                "dry_run": "yes",
                "tags": '["v1", "v2"]',
                "mode": "fast",
            }
        },
    )
    events = await wait_for_turn(kernel, conversation_id)
    assert events_of_kind(events, ev.TURN_ENDED)[-1]["data"]["outcome"] == ev.COMPLETED
    tool_message = [m for m in model.calls[1]["messages"] if m.get("role") == "tool"][-1]
    payload = json.loads(tool_message["content"])
    assert not payload.get("is_error")
    structured = json.loads(payload["content"].split("The user answered:\n", 1)[1])
    assert structured == {
        "databases": ["Postgres", "Redis"],
        "retries": 5,
        "dry_run": True,
        "tags": ["v1", "v2"],
        "mode": "fast",
    }
    await kernel.close()


async def test_ask_user_structured_answer_validation_errors_are_returned_to_model(db_url):
    model = ScriptedModel(
        [
            {
                "tool_calls": [
                    {
                        "id": "ask-2",
                        "name": "ask_user",
                        "arguments": {
                            "fields": [
                                {"name": "project_name", "type": "str", "description": "Project name"},
                                {"name": "retries", "type": "int", "description": "Retries"},
                            ]
                        },
                    }
                ]
            },
            {"content": "I still need the project name."},
        ]
    )
    kernel = Runlet(
        RunletConfig(
            database_url=db_url,
            model=model,
            allow_ask_user=True,
            recovery_interval=None,
        )
    )
    await kernel.setup()
    conversation_id = (await kernel.create_conversation())["id"]
    await kernel.submit_turn(conversation_id, "start")
    await wait_for_state(kernel, conversation_id, ev.AWAITING_INPUT)
    await kernel.submit_turn(
        conversation_id,
        "",
        input={"answers": {"retries": "not-a-number"}},
    )
    events = await wait_for_turn(kernel, conversation_id)
    assert events_of_kind(events, ev.TURN_ENDED)[-1]["data"]["outcome"] == ev.COMPLETED
    tool_message = [m for m in model.calls[1]["messages"] if m.get("role") == "tool"][-1]
    payload = json.loads(tool_message["content"])
    assert payload["is_error"] is True
    assert payload["error_type"] == "validation_error"
    assert "project_name is required" in payload["content"]
    assert "retries must be an integer" in payload["content"]
    await kernel.close()
