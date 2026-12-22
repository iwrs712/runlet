#!/usr/bin/env python3
"""A coding agent on top of runlet.

Runs one task in a real sandbox with a real model:

    # local sandbox + any OpenAI-compatible endpoint
    export RUNLET_MODEL=my-model
    export RUNLET_MODEL_BASE_URL=http://localhost:4000/v1
    export OPENAI_API_KEY=...
    python examples/coding_agent.py "Create a Python CLI that prints the first 20 primes, run it, and verify the output."

    # E2B sandbox (pip install runlet[e2b] and set E2B_API_KEY)
    python examples/coding_agent.py --sandbox e2b --e2b-template base "Build a tiny todo API and test it with curl."

No API key or cloud account? See ``examples/offline_demo.py`` for the same
kernel driven by a scripted model.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from runlet import (  # noqa: E402
    Runlet,
    RunletConfig,
    LocalSandboxProvider,
    OpenAIChatClient,
)
from runlet.e2b_sandbox import E2BSandboxProvider  # noqa: E402

SYSTEM_PROMPT = """You are a coding agent working inside a sandbox workspace.

- Use the `bash`, `read`, `write`, `edit`, `glob` and `grep` tools to inspect and change the workspace. Prefer `read`/`write`/`edit` over shell redirection for file work.
- Work in the workspace directory you are given; use relative paths for the file tools.
- Verify your work by running it (the `bash` tool returns the exit code, stdout and stderr).
- Do not start a long-running server that never exits; test it with a short-lived request or a timeout.
- When done, reply with a concise summary of what you changed and how you verified it.
"""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("task", nargs="?", default="Create hello.py that prints 'hello from runlet', run it, and report the output.")
    parser.add_argument("--sandbox", choices=("local", "e2b"), default="local")
    parser.add_argument("--model", default=None, help="model name (default: $RUNLET_MODEL or $OPENAI_BASE_URL defaults)")
    parser.add_argument("--base-url", default=None, help="OpenAI-compatible base URL (default: $RUNLET_MODEL_BASE_URL or $OPENAI_BASE_URL)")
    parser.add_argument("--api-key", default=None, help="API key (default: $OPENAI_API_KEY)")
    parser.add_argument("--e2b-template", default=None, help="E2B template name (default: the E2B default template)")
    parser.add_argument("--sandbox-timeout", type=int, default=1800, help="E2B sandbox lifetime in seconds")
    parser.add_argument("--local-root", default=None, help="directory for local sandboxes (default: a temp dir)")
    parser.add_argument("--db", default="./coding_agent.db", help="SQLite database path")
    parser.add_argument("--keep", action="store_true", help="leave the local sandbox directory in place after the run")
    parser.add_argument("--answer", default=None, help="answer for one ask_user question, then continue")
    return parser.parse_args()


async def main() -> int:
    args = parse_args()
    if args.sandbox == "e2b":
        sandbox = E2BSandboxProvider(template=args.e2b_template, timeout=args.sandbox_timeout)
    else:
        sandbox = LocalSandboxProvider(root_dir=args.local_root)
    model = OpenAIChatClient(
        base_url=args.base_url,
        api_key=args.api_key,
        model=args.model,
    )
    kernel = Runlet(
        RunletConfig(
            database_url=f"sqlite+aiosqlite:///{args.db}",
            model=model,
            system_prompt=SYSTEM_PROMPT,
            sandbox=sandbox,
            recovery_interval=30.0,
        )
    )
    await kernel.start()
    try:
        conversation = await kernel.create_conversation(title=args.task[:60])
        conversation_id = conversation["id"]
        print(f"conversation : {conversation_id}")
        print(f"sandbox      : {args.sandbox}")
        if isinstance(sandbox, LocalSandboxProvider):
            print(f"local root   : {sandbox.base_dir}")
        print("-" * 72)

        async def run_until_ended(after: int) -> tuple[str, int]:
            outcome = ""
            cursor = after
            async for raw_frame in kernel.stream(conversation_id, after=after):
                payload = None
                for line in raw_frame.splitlines():
                    if line.startswith("data: "):
                        payload = json.loads(line[len("data: ") :])
                        break
                if payload is None:
                    continue  # keepalive
                if payload.get("seq") is not None:
                    cursor = int(payload["seq"])
                kind = payload["kind"]
                data = payload.get("data") or {}
                if kind == "delta.text":
                    print(data.get("text", ""), end="", flush=True)
                elif kind == "delta.reasoning":
                    continue
                elif kind == "message":
                    if data.get("text"):
                        print(f"\n[assistant] {data['text']}")
                elif kind == "tool" and data.get("status") == "running":
                    summary = data.get("input") or {}
                    shown = summary.get("command") or summary.get("path") or ""
                    print(f"[tool] {data.get('name')}: {str(shown)[:120]}")
                elif kind == "tool" and data.get("status") in {"error", "rejected"}:
                    print(f"[tool] {data.get('name')} -> {data.get('status')}")
                elif kind == "question":
                    print(f"\n[question] {json.dumps(data, ensure_ascii=False)}")
                elif kind == "notice":
                    print(f"[notice] {data}")
                elif kind == "turn.ended":
                    outcome = str(data.get("outcome") or "")
                    reason = data.get("reason")
                    print(f"\n[turn.ended] outcome={outcome} reason={reason}")
                    break
            return outcome, cursor

        submitted = await kernel.submit_turn(conversation_id, args.task)
        outcome, cursor = await run_until_ended(0)
        pending_answer = args.answer
        while outcome == "awaiting_input":
            if pending_answer is not None:
                answer, pending_answer = pending_answer, None
            elif sys.stdin.isatty():
                answer = input("answer> ")
            else:
                print("The agent is waiting for an answer; rerun with --answer \"...\" or run interactively.")
                break
            await kernel.submit_turn(conversation_id, answer)
            outcome, cursor = await run_until_ended(cursor)

        final = await kernel.get_conversation(conversation_id)
        sandbox_id = (final or {}).get("metadata", {}).get("sandbox_id")
        print(f"sandbox id   : {sandbox_id}")
        return 0
    finally:
        await kernel.close()


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
