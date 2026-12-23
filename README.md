# Runlet

[![CI](https://github.com/iwrs712/runlet/actions/workflows/ci.yml/badge.svg)](https://github.com/iwrs712/runlet/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**Durable execution for tool-using LLM agents.**

Runlet is the control plane between a chat UI and a sandbox: an event-sourced
turn log, a tool loop, a reconnectable SSE tail, and crash recovery that resumes
a turn from its last checkpoint instead of losing it. It is extracted from
Runlet's production multi-tenant agent control plane and ships with pluggable
models (OpenAI-compatible), sandboxes (E2B or local), tools and event buses.

```text
HTTP / SSE clients
  │  POST /turns  POST /steer  POST /cancel        GET /events  GET /stream
  ▼
Runlet
  ├─ RunletStore   PostgreSQL or SQLite: conversations, events, suspensions,
  │                checkpoints, execution leases
  ├─ EventBus      in-process bounded fan-out, or Redis Pub/Sub for many processes
  ├─ Turn runner   admission → model call ∥ sandbox preparation → ToolLoop
  │                → durable events + live frames
  ├─ Tools         sandbox toolbox (bash, read, write, edit, glob, grep), ask_user,
  │                your tools/providers (pydantic schemas, validation, retries)
  └─ Sandbox       SandboxProvider: E2B (official SDK) or LocalSandbox (dev/tests)
```

## Why Runlet

- **Turns are durable records, not in-memory loops.** Every event has a
  per-conversation `seq` assigned under the row lock; a retried turn is
  idempotent and a crash resumes from the last checkpoint.
- **One subscription per conversation.** Replay after the cursor, a `state`
  frame, then live deltas and durable events. Reconnects resume with
  `Last-Event-ID`; a lost live frame is recovered by a database catch-up.
- **Tools are first-class contracts.** Pydantic or JSON Schema definitions are
  sent to the model and validated before execution; bad arguments are retried
  and pruned from history; failures are fingerprinted so a loop is reminded once
  and then stopped.
- **Humans can interrupt.** A tool suspends the turn into `awaiting_input`; the
  next message resumes that same tool call without re-running previous tools.
- **The edges are protocols.** Swap the model client, sandbox provider, event
  bus, tool providers, event vocabulary or lifecycle hooks without touching the
  loop.

## Architecture

Runlet is a hexagonal (ports & adapters) package with one-way dependencies;
`tests/test_layering.py` fails the build if a layer imports outward.

```text
HTTP / SSE client
        │
        ▼
adapters/http/server.py (inbound adapter)
        │
        ▼
runtime/   Runlet façade · TurnRunner · history · recovery · config
        │
        ├──▶ tools/     ToolRegistry (composite) · RegistryToolExecutor · providers
        ├──▶ ports/     Store · ModelClient · SandboxProvider · EventBus (interfaces + records)
        └──▶ adapters/  storage (SQLAlchemy) · models (httpx) · sandboxes (E2B/local) · bus (memory/Redis)
                     │
                     ▼
core/   events · control · messages · tools contracts · retry · guardrails · loop state machine
        (pure domain; imports nothing outward — no I/O, no HTTP, no SQL, no SDKs)
```

| Layer | Package | Responsibility and rule |
|---|---|---|
| Domain | `runlet.core` | Value objects, event vocabulary, tool/executor contracts, retry policy and the `ToolLoop` state machine. No external dependencies beyond the standard library. |
| Ports | `runlet.ports` | The interfaces the runtime depends on: `Store`, `ModelClient`, `SandboxProvider`, `EventBus`, plus records and errors. Depends only on `core`. |
| Tools | `runlet.tools` | `ToolRegistry` composing `ToolProvider`s, `RegistryToolExecutor`, `@tool` + pydantic schema inlining, built-in `ask_user` and the sandbox toolbox. Depends on `core` and `ports`. |
| Adapters | `runlet.adapters.*` | Concrete port implementations: OpenAI-compatible model client, E2B/local sandboxes, SQLAlchemy storage, in-memory/Redis buses, and the inbound FastAPI/SSE server. |
| Application | `runlet.runtime` | The `Runlet` façade (admission, streaming, cancellation, recovery, dispatch), `TurnRunner` (one turn: model rounds, sandbox preparation, ending), dialogue projection, recovery helpers, `RunletConfig`/`Hooks`. Acts as the composition root for defaults. |

Design patterns used, and where:

- **Ports & Adapters (dependency inversion).** `Runlet` and `TurnRunner` never name a concrete database, SDK or HTTP library; they talk to `ports.*` protocols. Swapping a backend is adding an adapter.
- **Facade.** `Runlet` is the application-facing API; the package `__init__` re-exports one stable surface; `TurnRunner` encapsulates one turn's execution behind `run()`.
- **Repository.** `ports.storage.Store` returns plain records (`Conversation`, `Admission`, `Checkpoint`, …); `adapters.storage.RunletStore` owns row-locked event appends, leases and checkpoints.
- **State machine.** `core.loop.ToolLoop` transitions explicitly through `before_model → model → tools/guard`, with `LoopSnapshot` as the serialisable parked state.
- **Strategy.** `ModelClient`, `SandboxProvider`, `EventBus`, `ToolProvider` and `RetryPolicy` are interchangeable strategies selected by configuration.
- **Composite.** `ToolRegistry` treats many `ToolProvider`s as one validated tool catalog.
- **Template Method.** `BaseToolProvider` supplies default `close`/`continuation_required` hooks for providers.
- **Observer / Pub-Sub.** `EventBus` fans durable events and live frames to subscribers; `Hooks` let an embedding application observe model calls and turn endings without coupling to internals.
- **Dependency injection / composition root.** `RunletConfig(store=..., bus=..., model=..., sandbox=..., providers=...)` — tests inject `ScriptedModel`, `LocalSandboxProvider`, and any store.
- **Value objects / DTOs.** `Event`, `ToolCall`, `ToolContext`, `ToolResult`, `LoopSnapshot`, `Conversation`, `Admission`.

Layering is enforced by `tests/test_layering.py` (AST-based import checks): `core` imports nothing outward, `ports` only `core`, `tools` only `core`/`ports`/`tools`, and adapters only inward (the HTTP adapter may call the runtime).

## Installation

```bash
# from this repository
git clone https://github.com/iwrs712/runlet.git
cd runlet
uv venv && uv sync --extra dev            # or: pip install -e ".[dev]"

# extras
pip install -e ".[e2b]"                   # E2B sandboxes (official SDK)
pip install -e ".[mcp]"                   # MCP client (official mcp SDK; Streamable HTTP + stdio)
pip install -e ".[observability]"         # OpenTelemetry + Langfuse hooks
pip install -e ".[postgres]"              # asyncpg
pip install -e ".[redis]"                 # Redis Pub/Sub event bus
```

Requires Python 3.11+. SQLite and the local sandbox are used by default, so
nothing beyond the base dependencies is needed to run the examples and tests.

### Try it offline (no API key)

```bash
python examples/offline_demo.py    # real Runlet run + local sandbox, scripted model
python examples/approval_flow.py   # ask_user suspends the turn; the answer resumes it
python examples/custom_tools.py    # pydantic tool schema + billing/settlement hooks
python examples/recovery_demo.py   # process dies mid-tool; a new one resumes it
python examples/http_server.py --offline   # HTTP API + SSE on :8000
python -m pytest                   # full suite, no network
```

### Real model and E2B sandbox

```bash
export OPENAI_API_KEY=...                    # any OpenAI-compatible endpoint
export RUNLET_MODEL_BASE_URL=http://localhost:4000/v1
export RUNLET_MODEL=my-model
export E2B_API_KEY=...                       # https://e2b.dev (only for --sandbox e2b)

python examples/coding_agent.py "Create hello.py that prints hello, run it, and report the output."
python examples/coding_agent.py --sandbox e2b --e2b-template base "Build a tiny HTTP API and test it with curl."
```

`coding_agent.py` streams the turn to your terminal, executes tools in the
sandbox, prints tool calls and assistant messages, and waits for an answer when
the agent asks a question. Use `--sandbox local` (default) to run tools in a
temporary directory on this machine.

| Environment variable | Used by | Purpose |
|---|---|---|
| `RUNLET_MODEL` | `OpenAIChatClient` | model name (overridden per conversation by `metadata["model"]`) |
| `RUNLET_MODEL_BASE_URL` / `OPENAI_BASE_URL` | `OpenAIChatClient` | OpenAI-compatible base URL (default `https://api.openai.com/v1`) |
| `OPENAI_API_KEY` | `OpenAIChatClient` | bearer token sent to the model endpoint |
| `E2B_API_KEY` | `E2BSandboxProvider` | E2B cloud credential (read by the `e2b` SDK) |

## Embedding Runlet

```python
from runlet import Runlet, RunletConfig, LocalSandboxProvider, OpenAIChatClient

kernel = Runlet(RunletConfig(
    database_url="sqlite+aiosqlite:///./agent.db",   # or postgresql+asyncpg://...
    model=OpenAIChatClient(base_url="http://localhost:4000/v1", model="my-model"),
    sandbox=LocalSandboxProvider(),                  # or E2BSandboxProvider()
    system_prompt="You are a helpful coding agent.",
))
await kernel.start()                                 # creates tables + recovers stale turns

conv = await kernel.create_conversation(title="my task")
submitted = await kernel.submit_turn(conv["id"], "Write a file and run it.")
async for frame in kernel.stream(conv["id"], after=submitted["accepted_sequence"] - 1):
    ...                                              # SSE frames: durable events + live deltas
```

### HTTP + SSE server

```python
from runlet import create_app

app = create_app(kernel)        # uvicorn app:app --port 8000
```

`examples/http_server.py` wraps this, including an `--offline` echo model so the
API can be tried without credentials:

```bash
python examples/http_server.py --offline
# in another shell:
CID=$(curl -s -X POST localhost:8000/conversations -H 'content-type: application/json' -d '{}' \
      | python3 -c 'import sys,json;print(json.load(sys.stdin)["id"])')
curl -s -X POST localhost:8000/conversations/$CID/turns \
     -H 'content-type: application/json' -d '{"text":"hello"}'
curl -N localhost:8000/conversations/$CID/stream
```

| Method | Path | Meaning |
|---|---|---|
| `POST` | `/conversations` | create (`201`); optional `title`, `working_dir`, `metadata` |
| `GET` | `/conversations` | list |
| `GET` | `/conversations/{id}` | one conversation + derived `state` |
| `POST` | `/conversations/{id}/turns` | admit a turn (`text`, optional `turn_id`, `input`); idempotent on `turn_id` |
| `POST` | `/conversations/{id}/steer` | join the running turn (`text`, optional `steer_id`) |
| `POST` | `/conversations/{id}/cancel` | record a durable stop; interrupts the local run |
| `GET` | `/conversations/{id}/events` | durable events (`after`, `limit`, `turn_id`) |
| `GET` | `/conversations/{id}/stream` | SSE: replay after cursor, `state` frame, live frames (`Last-Event-ID` supported) |
| `POST` | `/maintenance/recover` | run one recovery pass (`{"recovered": n}`) |
| `GET` | `/health` | liveness |

Conflicts are `409` (`turn_in_progress`, reusing a `turn_id` across
conversations, steering with no running turn); a missing conversation is `404`.

## Inspector UI

![Runlet Inspector](inspector/screenshot.png)

The repository ships a React + TypeScript inspector (`inspector/`, built with
Vite) that talks to the HTTP API and the SSE tail:

- conversation sidebar with live state dots and creation/refresh;
- turn timeline: user / answer / steer bubbles, streaming model text and
  reasoning, expandable tool cards (input, output, status, duration), structured
  question cards (option chips, multi-select, typed fields) and approval cards
  (Approve / Reject) with answer-and-resume, and a turn footer with outcome,
  reason, timings and token usage;
- steer while a turn runs, cancel the turn, and trigger a recovery pass;
- a raw JSON event inspector plus conversation metadata tab — click any event
  card to inspect its envelope;
- reconnectable SSE connection indicator, light/dark theme.

### Run it

```bash
# build the SPA once; Runlet then serves it from `/`
cd inspector
npm install
npm run build
cd ..
python examples/http_server.py --offline        # http://127.0.0.1:8000/  (UI + API)

# development with hot reload (Vite proxies /conversations, /health, /maintenance to :8000)
python examples/http_server.py --offline
cd inspector && npm run dev                     # http://localhost:5173
```

`examples/http_server.py` mounts `inspector/dist` when it exists and enables
CORS. For your own server use `create_app(kernel, ui_dir="inspector/dist",
cors_origins=["*"])`. When the UI is served from a different origin, build with
`VITE_API_BASE=https://api.example.com` (e.g. in `inspector/.env.local`).

## Declarative agents

`Agent` describes an agent as data (Python dataclasses or YAML) and builds a
configured `Runlet`:

```yaml
# agent.yaml — run with: python examples/declarative_agent.py --yaml agent.yaml "your task"
name: coding-agent
instructions: |
  You are a concise coding agent. Use the sandbox tools to inspect and change files.
  Track multi-step work with todo and mark every item done before answering.
model:
  name: gpt-4o-mini
  base_url: http://localhost:4000/v1
  api_key_env: OPENAI_API_KEY
sandbox:
  type: e2b              # "local" (temporary directory), "e2b", or "none"
  template: base
  timeout: 1800
tools: [sandbox, todo, ask_user]
mcp_servers:
  - name: docs
    url: http://localhost:49984/mcp
  - name: filesystem
    transport: stdio
    command: npx
    args: ["-y", "@modelcontextprotocol/server-filesystem", "/tmp"]
database_url: sqlite+aiosqlite:///./agent.yaml.db
recovery_interval: 30
# otel: {service_name: coding-agent}   # endpoint from OTEL_EXPORTER_OTLP_ENDPOINT
# langfuse: true                       # keys from LANGFUSE_PUBLIC_KEY / LANGFUSE_SECRET_KEY
```

```python
from runlet import Agent

agent = Agent.from_yaml("agent.yaml")       # or Agent.from_dict({...}) / Agent(...)
kernel = agent.build()                      # a configured Runlet
await kernel.start()
```

A default `Agent()` has **no tools** (`tools=()`), like a bare model client.
Built-in tools are named and opt-in: `"sandbox"` (bash/read/write/edit/glob/grep),
`"todo"` and `"ask_user"`. The usual starter set is exported as `BASIC_TOOLS`:

```python
from runlet import BASIC_TOOLS, Agent

agent = Agent(
    model=...,                              # ModelSpec / mapping / name / ModelClient
    sandbox="local",                        # "local", "e2b", "none" or a SandboxSpec/provider
    tools=list(BASIC_TOOLS),                # ("sandbox", "todo", "ask_user")
)
```

In Python, `tools` may also contain custom `@tool` objects or `ToolProvider`
instances; `model` may be a `ModelSpec`, a mapping, a model name, or any
`ModelClient` (tests pass `ScriptedModel` directly); `sandbox` may be a
`SandboxSpec`, a mapping, `"local"`, `"e2b"`, `"none"`, or a `SandboxProvider`.
`instructions_file` in YAML loads the prompt relative to the YAML file. See
`examples/declarative_agent.py` (offline) and `examples/agent.yaml`.

## Core concepts

### Events

Durable events carry `{seq, turn_id, kind, role, at, data}`:

| kind | data |
|---|---|
| `turn.started` | `input: {type: "message" \| "answer", text, ...}` |
| `message` | `text`, `reasoning`, `final` |
| `tool` | `call_id`, `name`, `input`, `status` (`running` / `ok` / `error` / `rejected`), `output`, `duration_ms` |
| `steer` | `steer_id`, `text` |
| `question` | `kind` (`ask_user` or `approval`), `call_id`, `questions`/`fields` or `tool_name`/`arguments`/`note` (the payload the parking tool suspended with) |
| `turn.ended` | `outcome` (`completed` / `awaiting_input` / `failed` / `cancelled` / `interrupted`), `reason`, `detail`, `usage`, `timings` |
| `compaction` | reserved for context compaction |

Live frames carry no `seq`: `delta.text`, `delta.reasoning`, `tool.started`,
`notice`, `state`.

Extend the vocabulary per instance:

```python
from runlet import RunletConfig, Vocabulary

vocab = Vocabulary().extended(durable={"artifact"}, live={"progress"})
kernel = Runlet(RunletConfig(vocabulary=vocab, ...))
await kernel.append_event(conv_id, "artifact", turn_id=turn_id, data={"path": "out.md"})
```

### Tools

```python
from pydantic import BaseModel, Field
from runlet import FunctionToolProvider, RunletConfig, tool

class DeployArgs(BaseModel):
    service: str = Field(description="service name")

@tool(args_model=DeployArgs)
async def deploy(args, context):
    """Deploy one service."""          # schema + description go to the model
    return f"deployed {args['service']}"

kernel = Runlet(RunletConfig(
    model=...,
    providers=[FunctionToolProvider([deploy])],
))
```

A tool returns a string, a mapping (`{"content": ..., "is_error": ...}`), or a
`ToolResult`. Raising an exception becomes a failed tool result. To pause for
the human:

```python
from runlet import suspend

answer = suspend(context.tool_call_id, {"kind": "confirm", "question": "Proceed?"})
```

**Structured `ask_user`.** The built-in `ask_user` tool accepts either
`questions` (choice/feedback prompts with `options`, optional `{label,
description}` entries, `multi_select`, `allow_custom`, `header`, `key`) or
`fields` (typed form fields: `name`, `type` in `str/int/float/bool/list/dict`,
`description`, `required`, `default`, `options`) or both in one call. The turn
parks with a `question` event carrying the normalized schema; the answer is a
structured map, either as `input={"answers": {"key": value, ...}}` on
`submit_turn` (or the HTTP turn body) or a plain string for a single legacy
question. Values are coerced to the declared field types and required fields are
validated; validation errors are returned to the model as a tool error. The
resumed tool result is JSON (`{"key": value, ...}`), and the Inspector renders
the form (option chips, multi-select, typed inputs, checkboxes).

**Approval gate (`requires_confirmation`).** Any tool can declare
`requires_confirmation=True` (plus an optional `confirmation_note`) on
`@tool(...)` or `ToolDefinition`:

```python
@tool(name="delete_data", description="Delete data",
      requires_confirmation=True, confirmation_note="Delete production data?")
async def delete_data(args, context):
    ...
```

Before the tool runs, `RegistryToolExecutor` parks the turn through the same
suspension snapshot: the question event has `kind = "approval"`, `tool_name`,
`arguments`, `note` and approve/reject labels; the tool is **not** called yet.
Resume with `input={"answers": {"approved": True}}` (or `"yes"`) to execute it,
or `{"approved": False}` (or `"no"`) to reject — rejection records a `tool`
event with status `rejected`, returns an `approval_denied` tool error to the
model, and never runs the tool. Confirmation-gated tools are never batched with
concurrent read-only calls. The Inspector shows an approval card with
Approve / Reject buttons. See `examples/hitl_demo.py`.

Validation uses the same JSON Schema sent to the model; harmless scalar
coercions (`"5"` → `5`) are normalized first. Calls whose arguments fail
validation are returned to the model to retry but never written to the durable
transcript or later requests. See `examples/custom_tools.py` and
`examples/approval_flow.py`.


**Built-in tools.** `tools=["sandbox", "todo", "ask_user"]` gives the model:

| tool | what it does |
|---|---|
| `bash`, `read`, `write`, `edit`, `glob`, `grep` | sandbox toolbox over the `SandboxProvider` (file read/write, command execution, search) |
| `todo` | conversation-scoped task list (`init` / `append` / `start` / `done` / `drop` / `block` / `unblock` / `rm` / `view`), persisted in conversation metadata; while any item is open the loop nudges the model to continue (`continuation_required`) |
| `ask_user` | suspend the turn on structured questions / typed fields; the answer resumes the same tool call |

**MCP client.** `MCPToolProvider` connects to MCP servers through the official
`mcp` SDK (the `mcp` extra; imported lazily). Both Streamable HTTP and stdio
transports are supported:

```python
from runlet import MCPServerConfig, MCPToolProvider, Runlet, RunletConfig

kernel = Runlet(RunletConfig(
    model=...,
    providers=[MCPToolProvider(servers=[
        MCPServerConfig(name="docs", url="http://localhost:49984/mcp",
                        headers={"authorization": "Bearer ..."}),
        MCPServerConfig(name="filesystem", transport="stdio", command="npx",
                        args=["-y", "@modelcontextprotocol/server-filesystem", "/tmp"]),
    ])],
))
```

Server tools are exposed as `mcp__<server>_<tool>` (sanitized, lexicographically
deterministic on collisions), their JSON Schema is preserved as-is, and
`tools/list` is cached for 300s per server set. A failing server is isolated:
its tools are missing for that turn while other servers still load, and
`diagnostics()` reports each server's state. Every MCP operation is bounded by a
timeout (default 30s, max 300s) and honors turn cancellation. See
`examples/mcp_agent.py`.

### Sandboxes

`SandboxProvider` has two methods: `create(conversation_id, metadata)` and
`connect(sandbox_id)`. Runlet stores the returned sandbox id in the
conversation metadata, reconnects on the next turn (and after a restart), and
creates a fresh one if the old one is gone. The model call starts immediately;
the sandbox prepares beside it, and only a tool call waits for preparation. A
preparation failure fails the turn as `workspace_unavailable` without losing
the model response.

**E2B** (`E2BSandboxProvider`):

```python
from runlet import E2BSandboxProvider, Runlet, RunletConfig

kernel = Runlet(RunletConfig(
    model=...,
    sandbox=E2BSandboxProvider(template="base", timeout=1800),  # E2B_API_KEY from env
))
```

It uses `AsyncSandbox.create` / `AsyncSandbox.connect` / `commands.run` /
`files.*` from the official `e2b` package (the `e2b` extra; imported lazily).
The default working directory is `/home/user/workspace`. Set
`pause_on_close=True` to pause instead of kill on `close()`. The adapter is
covered by tests against a fake SDK; supply real `E2B_API_KEY` for live
sandboxes.

**Local** (`LocalSandboxProvider(root_dir=None)`): one temporary directory per
conversation (or under `root_dir`, which also makes sandboxes reconnectable
after a restart). File tools use logical paths (`/workspace/src/app.py`);
commands run in the real host directory, so `pwd` shows the host path. It is a
development and test convenience, **not** a security boundary.

Built-in sandbox tools: `bash`, `read`, `write`, `edit`, `glob`, `grep`, plus
`ask_user` when enabled.

### Models

`ModelClient` is a streaming protocol:

```python
async for item in client.stream(messages, tools, model=..., system_prompt=...):
    # {"type": "text_delta", "content": str}
    # {"type": "reasoning_delta", "content": str}
    # {"type": "tool_call_delta", "index": int, "id": str, "name": str, "arguments": str}
    # {"type": "done", "message": {...}, "usage": {...}, "model": str}
```

`OpenAIChatClient` implements it for any OpenAI-compatible
`/chat/completions`. Throttling (429, honors `Retry-After` with exponential
backoff) and upstream transport failures (5xx, dropped streams, timeouts) are
classified separately and retried on their own budgets
(`RunletConfig.model_retry`); 4xx errors are not retried. `ScriptedModel` in
`runlet.testing` drives deterministic tests.

## Durable execution and recovery

A turn is an attempted execution under a lease:

- Admission reserves `running_turn_id` and a lease (`lease_owner`,
  `lease_expires_at`). The runner heartbeats it (`heartbeat_seconds`). A local
  run that loses its lease stops itself.
- After every model round and every tool round the loop writes a checkpoint
  (`phase`: `tools` or `guard`; `before_model` exists while the first model call
  is in flight): the messages, `continue_required`, nudges, failure streak,
  transient call ids, workspace-mutated flag and steer cursor.
- `Runlet.recover_stale()` (called by `start()`, every `recovery_interval`
  seconds, or `POST /maintenance/recover`) selects running turns with an expired
  lease and claims each with one conditional `UPDATE`. Then:
  - **phase `before_model`** → the same request is sent to the model again
    (model calls have no side effects; hooks receive a stable turn/call id so a
    billing hook can deduplicate by it);
  - **phase `tools`** → any call with a terminal `tool` event is restored from
    that event; a call with a `running` event and no terminal is closed as
    `tool_interrupted` and **not re-run** (at-most-once for started side
    effects); a call the model requested but that never started is executed now;
  - **phase `guard`** → the loop continues at the guard (which re-enters the
    model after a tool round, or runs the finish check before completing).
- A turn parked as `awaiting_input` is resumed by the next `submit_turn`
  (automatically typed `answer`); the stored `LoopSnapshot` re-enters only the
  suspended tool call with the human's answer. Other tools that already ran are
  served from the snapshot's `done` map.
- Cancelling marks `cancel_turn_id` durably and signals the local run; other
  processes observe the durable flag within a polling tick.

`recover_stale()` accepts `now=` for tests and deterministic operators. A turn
that cannot be recovered can be cancelled via `POST /cancel` (its
`cancel_turn_id` stops any resuming run). `examples/recovery_demo.py`
demonstrates the whole flow.

## Observability

Both integrations are optional extras, lazy-imported, disabled unless configured,
and never fail a turn (errors are logged and swallowed). Compose them with your
own hooks using `combine_hooks`:

```python
from runlet import RunletConfig, combine_hooks, create_otel_hooks, create_langfuse_hooks

hooks = combine_hooks(
    create_otel_hooks(service_name="my-agent"),   # endpoint: OTEL_EXPORTER_OTLP_ENDPOINT
    create_langfuse_hooks(environment="prod"),    # keys: LANGFUSE_PUBLIC_KEY / LANGFUSE_SECRET_KEY
    my_hooks,
)
kernel = Runlet(RunletConfig(model=..., hooks=hooks))
```

**OpenTelemetry** (`pip install -e ".[otel]"`): emits one `runlet.turn` span per
turn with `runlet.model` and `runlet.tool` child spans (model, call id, token
usage, tool name/status/error type, turn outcome/reason/timings), plus metrics
`runlet.turns`, `runlet.turn.duration` (ms), `runlet.model.calls`,
`runlet.model.tokens`, `runlet.model.duration`, `runlet.tool.calls` and
`runlet.tool.duration`. `on_shutdown` (called by `Runlet.close()`) flushes and
shuts down owned providers.

**Langfuse** (`pip install -e ".[langfuse]"`): one trace (`runlet.turn`) per
turn grouped by `conversation_id` (`session_id`), one `runlet.model` generation
per model call (input/output/messages, model, usage details, duration), one
`runlet.tool` observation per tool call (input/output/status/duration).

In declarative agents, set `otel: true` / `langfuse: true` (or pass option
mappings) instead of building hooks by hand. See `examples/observability.py`.

## Hooks

```python
from runlet import Hooks, RunletConfig

async def charge(conversation_id, turn_id, call_id, model, usage):
    # idempotent fact id, e.g. f"{turn_id}:{call_id}"
    ...

async def settled(conversation_id, turn_id, outcome, reason, detail, usage, timings):
    ...

kernel = Runlet(RunletConfig(
    model=...,
    hooks=Hooks(on_model_call=charge, on_turn_end=settled),
))
```

Hook events: `on_turn_start`, `on_model_call` (model, usage, duration_ms,
input, output), `on_tool_start` / `on_tool_end` (tool name, call id, arguments,
status, duration_ms, error_type, output), `on_turn_end` (outcome, reason,
detail, usage, timings) and `on_shutdown` (called by `Runlet.close()`). Hook
errors are logged and never fail a turn; `combine_hooks(*hooks)` fans events out
to several hooks and isolates each callback.

## Running on several processes

Events and checkpoints live in PostgreSQL, so any process can serve a stream and
recover another process's turn after its lease expires. For live frames across
processes use the Redis bus (one Pub/Sub subscription per process, the same
design as production):

```python
from runlet import Runlet, RunletConfig, RedisEventBus

bus = await RedisEventBus.create("redis://localhost:6379/0")
kernel = Runlet(RunletConfig(
    database_url="postgresql+asyncpg://...",
    bus=bus,
    model=...,
))
```

Durable events are still read from PostgreSQL; Pub/Sub only carries the tail,
so a dropped frame costs latency, never an event.

## Repository layout

```text
runlet/
  __init__.py            public façade (single stable import surface)
  py.typed
  core/                  domain layer — no I/O
    events.py            event vocabulary, envelopes, SSE framing, json_safe
    control.py           ControlFlow / Suspended / suspend / resuming
    messages.py          model/tool message envelope helpers
    tools.py             ToolCall, ToolContext, ToolDefinition, ToolResult, ToolProvider, ToolExecutor protocols
    hooks.py             Hooks dataclass + combine_hooks fan-out
    guardrails.py        failure fingerprints/streaks, continuation nudges, safety fuses
    retry.py             model error vocabulary + RetryPolicy/backoff helpers
    loop.py              ToolLoop state machine, LoopSnapshot, suspension resume, finish check
  ports/                 hexagonal interfaces (depend on core only)
    storage.py           Store protocol + records + errors
    model.py             ModelClient protocol
    sandbox.py           Sandbox / SandboxProvider protocols, results, path guard
    bus.py               EventBus protocol + bounded Subscription
  tools/                 tool layer
    registry.py          ToolRegistry (composite), @tool, pydantic schema inlining, FunctionToolProvider
    executor.py          RegistryToolExecutor: durable tool events, argument retry pruning, approval gate
    providers.py         AskUserProvider: structured questions/fields (suspension showcase)
    sandbox_tools.py     SandboxToolProvider: bash/read/write/edit/glob/grep
    todo.py              TodoProvider: conversation-scoped todo list + continuation
  adapters/
    models/openai.py     OpenAIChatClient over httpx + usage normalisation
    sandboxes/local.py   LocalSandboxProvider (development and tests)
    sandboxes/e2b.py     E2BSandboxProvider (official e2b SDK, lazy import)
    mcp.py               MCPToolProvider: Streamable HTTP / stdio MCP client (lazy mcp SDK)
    observability/otel.py      create_otel_hooks: spans + metrics
    observability/langfuse.py  create_langfuse_hooks: turn traces + generations
    storage/orm.py       SQLAlchemy rows
    storage/store.py     RunletStore (row-locked seq, leases, checkpoints)
    bus/memory.py        InMemoryEventBus
    bus/redis.py         RedisEventBus (one Pub/Sub per process)
    http/server.py       FastAPI app factory + SSE endpoint
  runtime/               application layer
    config.py            RunletConfig, call_hook
    state.py             StoreConversationState (tool-visible conversation metadata)
    history.py           project_history (dialogue projection from events)
    recovery.py          checkpoint and tool-event recovery helpers
    turn.py              TurnRunner + settle_turn
    runlet.py            Runlet façade
    agent.py             declarative Agent / ModelSpec / SandboxSpec + YAML loader
  testing.py             ScriptedModel and wait helpers
inspector/               React + TypeScript inspector SPA (Vite)
  src/App.tsx            conversation loading, SSE stream loop, commands
  src/api.ts             typed HTTP client
  src/stream.ts          fetch-based SSE parser
  src/components/        Sidebar, ConversationHeader, Timeline, TurnBlock,
                         ToolCard, QuestionCard, Composer, InspectorPanel, ...
  src/styles.css         dark/light theme variables and layout
  vite.config.ts         dev proxy to :8000
  screenshot.png
examples/                offline_demo, approval_flow, hitl_demo, custom_tools,
                         recovery_demo, http_server, coding_agent,
                         declarative_agent, agent.yaml, mcp_agent, observability
tests/                   behaviour tests + layering guards (test_layering.py)
.github/workflows/       CI: pytest + offline demo (Python 3.11–3.13) + inspector build
```

## Contributing

Issues and pull requests are welcome. Keep tests offline and deterministic
(`ScriptedModel` + `LocalSandboxProvider`), and run:

```bash
python -m pytest -q
python examples/offline_demo.py
cd inspector && npm run build
```

## License

MIT — see [LICENSE](LICENSE).
