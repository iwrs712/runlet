#!/usr/bin/env python3
"""Serve the HTTP + SSE API for a Runlet kernel.

    # offline: no API key needed; echoes the user's message
    python examples/http_server.py --offline
    # real model: uses RUNLET_MODEL, RUNLET_MODEL_BASE_URL, OPENAI_API_KEY
    python examples/http_server.py --port 8000

Then, in another terminal:

    CID=$(curl -s -X POST localhost:8000/conversations \\
      -H 'content-type: application/json' -d '{}' | python3 -c 'import sys,json;print(json.load(sys.stdin)["id"])')
    curl -s -X POST localhost:8000/conversations/$CID/turns \\
      -H 'content-type: application/json' -d '{"text":"hello"}'
    curl -N localhost:8000/conversations/$CID/stream
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import uvicorn  # noqa: E402

from runlet import (  # noqa: E402
    LocalSandboxProvider,
    OpenAIChatClient,
    Runlet,
    RunletConfig,
    create_app,
)


class EchoModel:
    """A tiny offline model so the HTTP API can be tried without API keys."""

    async def stream(self, messages, tools, *, model=None, system_prompt=None):
        last_user = next(
            (str(m.get("content") or "") for m in reversed(messages) if m.get("role") == "user"),
            "",
        )
        text = f"[offline echo] you said: {last_user}"
        yield {"type": "text_delta", "content": text}
        yield {
            "type": "done",
            "message": {"role": "assistant", "content": text},
            "usage": {"input_tokens": 5, "output_tokens": 5},
            "model": "offline-echo",
        }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--offline", action="store_true", help="use the offline echo model instead of a real one")
    parser.add_argument("--db", default="./runlet-server.db", help="SQLite database path")
    args = parser.parse_args()

    model = EchoModel() if args.offline else OpenAIChatClient()
    kernel = Runlet(
        RunletConfig(
            database_url=f"sqlite+aiosqlite:///{args.db}",
            model=model,
            sandbox=LocalSandboxProvider(),
            recovery_interval=30.0,
        )
    )
    app = create_app(kernel)
    print(f"Runlet HTTP API on http://{args.host}:{args.port}  (offline={args.offline})")
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
