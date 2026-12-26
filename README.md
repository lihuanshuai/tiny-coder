# tiny-coder

`tiny-coder` is a small graph runtime for local LLM coding agents. A run is a directed graph of
async node functions over a mutable `dict` state. The same engine provides three things:

- **Graph execution** — ordered nodes, direct edges, and conditional routing.
- **Tool calling** — `stream_llm_chat` speaks the OpenAI tools protocol, and `ToolNode` executes the
  assistant's tool calls against registered `Tool` objects.
- **Checkpointing** — after every node, `JsonCheckpointer` writes the full state so a run can resume
  exactly where it stopped.

```text
        ┌─────────────────────────────┐
        │           Graph             │
        │  llm ──tool_calls──> tools  │
        │   ▲                     │   │
        │   └─────────────────────┘   │
        └──────────────┬──────────────┘
                       │ after each node
                       v
                 Checkpointer
```

## Installation

```powershell
uv sync
```

## Quick Start

### Command line

Install `tiny-coder` to run one task at a time, or `tiny-coder[tui]` for the interactive terminal.
From a checkout, use these uv commands to run the agent.

```bash
uv run tiny-coder --model YOUR_MODEL "Summarize this workspace"
uv run --extra tui tiny-coder --model YOUR_MODEL
```

Set `OPENAI_MODEL` to omit `--model`. Set `OPENAI_API_KEY` for authenticated providers. Use
`OPENAI_BASE_URL` or `--base-url` for a Responses-compatible server other than the default OpenAI
endpoint. The agent uses the current directory as its workspace. Pass `-C DIR` to select another
workspace. The agent can inspect and edit workspace files and run shell commands with your process
permissions.

The terminal keeps a conversation across prompts and saves input history in
`.cache/tiny-coder.history` within the workspace. Enter submits, Ctrl+J adds a newline, Ctrl+C
interrupts the active task, and `/exit` or Ctrl+Q closes the terminal.

### CLI plugins

An application supplies its argument parser and asynchronous command handler as a `CliPlugin`
from `tiny_coder.cli`. The handler receives the initialized parser and parsed arguments. The
application's console script calls `run_cli()` with its plugin.

```python
from tiny_coder.cli import CliPlugin, run_cli

plugin = CliPlugin(build_parser, run_application)


def main() -> int:
    return run_cli(plugin)
```

For the shared interactive interface, subclass `tiny_coder.terminal.TerminalSession` and pass an
instance to `run_terminal(session)`. Implement `command(text)` to validate the input and return
its awaitable. A session can also supply command help, completions, immediate configuration
commands, and its history path. `run_terminal` manages the session agent's lifecycle.

For a customized interface, subclass `tiny_coder.tui.TerminalApp` and pass it as
`run_terminal(session, app_factory=MyApp)` from the plugin's interactive handler. The subclass
can extend `compose()` for layout, `CSS` for styling, and `BINDINGS` for shortcuts. Keep the
widgets produced by `super().compose()` when using the inherited terminal actions.

### Python API

Define an LLM node, register a `ToolNode`, and route between them with a conditional edge.

```python
import asyncio
from pathlib import Path

from tiny_coder.checkpoint import JsonCheckpointer
from tiny_coder.file_tools import FileTools
from tiny_coder.graph import END, Graph
from tiny_coder.llm import LlmConfig, stream_llm_chat
from tiny_coder.state import State
from tiny_coder.tool_node import ToolNode, has_tool_calls


class LocalLlmConfig(LlmConfig):
    base_url: str = "http://localhost:11434/v1"
    llm_model: str = "local-model"
    num_ctx: int = 8192
    temperature: float = 0.1
    think: bool = False
    timeout: float = 600.0
    max_output_tokens: int = 8192
    max_concurrent_requests: int = 1


SYSTEM = "You are a coding agent. Use tools to inspect and change the workspace."

config = LocalLlmConfig()
tools = FileTools(Path.cwd()).tools


async def llm_node(state: State) -> dict[str, object]:
    async def stream(chunk: str) -> None:
        print(chunk, end="", flush=True)

    outcome = await stream_llm_chat(
        llm_cfg=config,
        messages=[{"role": "system", "content": SYSTEM}, *state["messages"]},
        tools=tools,
        on_chunk=stream,
    )
    print()
    return {"messages": [outcome.message]}


graph = Graph()
graph.add_node("llm", llm_node)
graph.add_node("tools", ToolNode(tools))
graph.add_edge("tools", "llm")
graph.add_conditional_edges(
    "llm",
    lambda state: "tools" if has_tool_calls(state) else END,
    {"tools": "tools", END: END},
)

checkpointer = JsonCheckpointer(Path(".tiny-coder/checkpoint.json"))
final = asyncio.run(
    graph.run(
        {"messages": [{"role": "user", "content": "Add a docstring to app.py."}]},
        checkpointer=checkpointer,
    )
)
```

The first node added becomes the entry point; use `graph.set_entry("llm")` to be explicit. The
default reducer appends new items for the `messages` key and replaces every other key.

Set `max_concurrent_requests` to a positive integer to share a request limit across local
processes under the same user and server origin (scheme, host, and port). Use the same value
for every process calling that origin. Requests wait asynchronously before the HTTP timeout
starts. Each request holds its slot until the stream closes. The default `None` leaves
concurrency to the caller.

## Tools

Define tools with `@tool`: the function name, docstring, type annotations and defaults provide
the tool definition. `Annotated` and Pydantic `Field` add argument descriptions and constraints.

```python
from typing import Annotated

from pydantic import Field

from tiny_coder.tool_node import tool


@tool
async def search(query: Annotated[str, Field(min_length=1, description="What to search for.")]) -> str:
    """Search the web for one query."""
    return await my_search(query)
```

Register the resulting object in `tools=[search]`. All handlers must use `async def`;
synchronous handlers are rejected during definition. An optional `state: State` parameter is
injected by the runtime and excluded from the model's arguments. Other parameters must be typed named arguments.
Results may be strings or JSON-serializable values. Handlers receive validated Python values,
including nested Pydantic models, rather than dictionaries dumped from those models.

`Tool[P, R]` and `ToolHandler[P, R]` retain the parameter signature and result type through
`ParamSpec` and `TypeVar`. Calling `await search.handler(query="...")` is type checked against the
original signature and returns its declared result type. Schema overrides
preserve these types. `invoke(state, json_arguments)` is the dynamic model boundary and always
returns a serialized string; heterogeneous agent tool registries use `Tool[..., Any]`.

Schemas are always inferred from the signature. Use a Pydantic model as a parameter type for
structured inputs and custom validators; it appears as a nested object in the tool arguments.
`name` and `description` can override the inferred metadata. `Tool.from_model(Model, handler)`
remains available for explicit model-based definitions; its handler receives `state` as the first
positional argument.

For invocation-specific constraints, `search.with_parameters(query={"type": "string", "enum":
allowed_queries})` returns an independent definition. Each override replaces that field's entire
JSON Schema. Both the overridden schema and the original Pydantic validators run before execution;
unknown fields and invalid model arguments are rejected with targeted feedback.

`ToolNode(tools)` reads the last message, executes each `tool_calls` entry by name, and returns
`{"messages": [...]}` tool result messages. Unknown tools, invalid arguments, and handler exceptions
become `error: ...` tool results instead of aborting the run.

Built-in workspace tools live in `tiny_coder.file_tools`:

- `search_files`, `read_file`, `edit_file`, `write_file`, `list_dir`, `run_command`.

`workspace = FileTools(root)` binds these operations to one workspace root and blocks paths that
escape it. `workspace.tools` lazily builds and reuses the tool definitions. Register selected methods
directly with `agent.register_tools(workspace.read_file, workspace.search_files)`.

`agent.register_tools(..., replace=True)` explicitly replaces defaults by name for future invocations.
In lifecycle callbacks, `call.register_tools(..., replace=True)` overrides only the current call.
Duplicates in one batch are rejected even with replacement enabled. Pass an existing definition to
`tool(existing, description=..., parameters=...)` to update metadata without rebuilding its argument
model; the original definition remains unchanged.

Use `search_files` to find literal text or a regex, then `read_file` to inspect a line range.
Both return original line numbers and a source `revision`. `read_file` returns JSON with
`path`, `revision`, `total_lines`, and numbered `content`.

`edit_file` takes `path`, `expected_revision`, and `replacements`, for example:

```json
{"path":"notes.md","expected_revision":"<revision from read_file>","replacements":[{"old_start":12,"old_count":3,"new_text":"Complete replacement lines"}]}
```

Include `old_text` in a replacement to use adaptive positioning: line numbers become hints,
and the source fragment identifies the location. A unique exact match takes priority over
limited whitespace, punctuation, or typo tolerance. Ambiguous matches fail with source
candidates. Unchanged context is preserved and only minimal changed lines are written;
insertion can use an existing anchor in both `old_text` and `new_text`. Revision checks still apply.

The diff-style fields `old_start` and `old_count` identify the first original line (1-based)
and number of lines. All ranges refer to the same read, regardless of other edits in the batch.
Empty `new_text` deletes the range; without `old_text`, `old_count=0` inserts before `old_start`
(use `old_start=N+1` to append to an N-line file). With `old_text`, count the anchor lines too.
New positions and line counts are calculated, not supplied by the caller.
Replacement content contains complete lines without the displayed line-number prefixes.
Overlapping ranges and stale revisions are rejected before writing. `write_file` creates a
file or replaces its full content; overwriting also requires `expected_revision`.

For Python callers, `ApplyPatch(path, content=...)` writes a complete file. Line edits use
`ApplyPatch(path, replacements=[LineReplacement(...)], expected_revision=text_revision(source))`.
`LineReplacement` and `text_revision` live in `tiny_coder.line_edit`. Callers using the former
`start_line`/`end_line`/`content` fields must migrate to `old_start`/`old_count`/`new_text`,
with `old_count=end_line-start_line+1`. `TextReplacement` and `from_text`/`to_text` are not supported.

## Structured Agent (Factory)

`create_structured_agent` builds a reusable agent. Call `invoke` for each task:

```python
from pydantic import BaseModel

from tiny_coder.structured_agent import StructuredInput, create_structured_agent


class Plan(BaseModel):
    summary: str
    steps: list[str]


agent = create_structured_agent(
    llm_config=LocalLlmConfig(),
    response_model=Plan,
    system_prompt="You are a planning assistant.",
    max_steps=3,
)


async def main():
    result = await agent.invoke(StructuredInput(prompt="Plan the refactoring."))
    plan = result.model(Plan)
    if plan is not None:
        print(plan.summary)
    revision = await agent.invoke(
        StructuredInput(prompt="Revise the plan.", llm_config=LocalLlmConfig(temperature=0.5))
    )
    print(revision.text)


asyncio.run(main())
```

All agents share `invoke(input)` and `send(input)`. Implement `_invoke(input)` in custom
agents; the base class owns the public entrypoints and lifecycle checks. `StructuredAgent`
accepts `StructuredInput`, which holds the prompt, messages, optional LLM settings, and context.
Both entrypoints accept the same input object.

Each invocation starts fresh messages and attempt counters and reuses the same graph.
Omitted configuration, schema, and system prompt inherit the agent's defaults.
Overrides are local to that invocation. Register the execution budget (`max_steps`), tools,
callbacks, and extensions when creating the agent. Each invocation gets a
fresh step counter under that budget. Use `agent.spawn` and `child.send` to dispatch child tasks.

Tools can be combined with structured output. The agent routes `tool_calls` through a `ToolNode`,
then returns the final structured response:

```python
from tiny_coder.file_tools import FileTools

agent = create_structured_agent(
    llm_config=LocalLlmConfig(),
    response_model=Plan,
    tools=FileTools(Path.cwd()).tools,
    max_steps=20,
)
```

Tools perform operations, and a final assistant response ends the loop. A response model
uses Responses JSON-schema output and validates the final text before acceptance. Rejected
final responses receive validation feedback as a user message; failed tool calls receive tool
results. Both continue the same conversation so the model can repair the result.

Set `max_attempts=3` to enable bounded transport and validation retries, and use an optional async
`accept(call, output)` callback for business validation. Successful context tool rounds do not
consume this failure budget; `max_steps` still bounds the entire loop. No output extension is
needed for the default parser. Use either `max_attempts` or an explicit `RetryPolicy`.

For multiple task turns, open an isolated conversation:

```python
conversation = agent.conversation()
await conversation.send(StructuredInput(prompt="Inspect the current design."))
result = await conversation.send(StructuredInput(prompt="Now revise it using those findings."))
```

Each conversation retains successful user, assistant and tool messages and serializes its sends.
Public state, including read receipts, also carries over; LLM settings and failure counters are
reset for each send. `StructuredInput(state=...)` can supply application state, while messages
and runtime settings always come from their explicit input fields.
Failed invocations leave the last successful transcript intact; tool side effects are not rolled
back. Ordinary `agent.invoke` and `agent.send` still start independent tasks. Input-specific tools
can be supplied with `StructuredInput(tools=[...])` without mutating the agent defaults.

For program-selected context, expose snapshots through `ContextTools` instead of interpolating
file contents into prompts:

```python
from tiny_coder.context_tools import ContextFile, ContextTools

agent = create_structured_agent(
    llm_config=LocalLlmConfig(),
    response_model=Plan,
    system_prompt="Use list_files and read_file to inspect context, then return the final JSON response.",
    max_attempts=3,
    extensions=(ContextTools([
        ContextFile(path="design.md", content=design_source, required=True),
    ]),),
)
result = await agent.invoke(StructuredInput(prompt="Plan the refactoring."))
```

The tools are `list_files`, `read_file` (full files or line ranges), and `grep` (regex location).
They only expose the supplied snapshots and never access the filesystem or write files.
`required=True` blocks final acceptance until every line of the current revision has been read;
disjoint reads can cover a file, but grep hits cannot. A callable snapshot provider receiving
`AgentCall` may publish a revised in-memory draft or different context for each invocation.
`list_files` marks already-read current revisions with `read=true`; conversations can reuse
those reads, while changed revisions require a new read.
These tools share names with workspace file tools; choose the appropriate toolset rather than
registering duplicate names. File write permissions and persistence remain application-owned.

Register async subscribers with `agent.events.subscribe(event, handler)`. Typed event keys
`BEFORE_CALL`, `RESPONSE_RECEIVED`, `BEFORE_OUTPUT`, `AFTER_CALL`, `CALL_FAILED`, and
`CHUNK_RECEIVED` carry an `AgentCall`. `RESPONSE_RECEIVED` records raw outcomes, including rejected
submissions. `BEFORE_OUTPUT` runs context preflight checks before output acceptance callbacks.
Subscribers run in registration order and are awaited. Before-call subscribers may update
`messages`, `system_prompt`, and `llm_config`. After-call subscribers inspect `outcome`;
failure subscribers receive `error` and any completed outcome. Set `call.retry` to request
another LLM call. Errors propagate unless a failure subscriber requests a retry.

```python
from tiny_coder.structured_agent import AFTER_CALL, CALL_FAILED, AgentCall


async def validate(call: AgentCall) -> None:
    if call.outcome is not None and not call.outcome.tool_calls:
        if call.outcome.model(Plan) is None:
            raise ValueError("Expected a JSON object.")


async def retry_validation(call: AgentCall) -> None:
    if isinstance(call.error, ValueError) and call.attempt < 3:
        call.messages.append({"role": "user", "content": str(call.error)})
        call.retry = True


agent.events.subscribe(AFTER_CALL, validate)
agent.events.subscribe(CALL_FAILED, retry_validation)
```

A before-call subscriber can supply messages for `agent.invoke(StructuredInput())` without a prompt.
Call contexts and attempt counters are local to each invocation. Custom values placed
in `call.state` must be JSON-compatible when checkpointing.

`max_steps` (default `100`) bounds both LLM calls and tool-node executions, including subscriber-requested
retries, and raises `GraphError` when exceeded.

`CALL_STARTED` runs before preparation. Register attempt resources with
`call.resources.enter_context(...)` or `call.resources.callback(...)`; they are released
before failure dispatch, including on cancellation. Subscribe to `EXCHANGE_RECEIVED`
for raw `LlmExchange` records. Stream and exchange callbacks on the LLM API are unchanged.

## Agent Communication

An `Agent` owns its children directly. `spawn(name, factory)` creates a child once per
name and returns the same instance on subsequent calls. Only the main agent may spawn;
children cannot spawn further agents, including through a main-agent reference while
processing a scheduled task.

`child.send(input)` schedules `child.invoke(input)` and returns an ordinary `asyncio.Task`.
Await it to receive the result or error. Tasks sent to one child run serially; different
children can run concurrently. Use `asyncio.shield(task)` when cancelling a wait should
leave the scheduled task running.

```python
from tiny_coder.agent import Agent


class Worker(Agent[str, str]):
    async def _invoke(self, input: str) -> str:
        return input.upper()


async def main():
    async with Agent[str, str]() as main:
        worker = main.spawn("worker", Worker)
        print(await worker.send("task input"))
```

`StructuredAgent` inherits this capability and can spawn other structured agents. A business
agent can inherit `Agent` and reuse a structured agent in its `_invoke` method. Each invocation
retains its own configuration, schema, and retry state. Keep the main agent open across tasks
to reuse its children. Closing it cancels and joins outstanding work in itself and its children.
Each agent owns an `EventBus`. `invoke` dispatches through that bus, then publishes
`agent.invoked` with an `Invocation` containing `input` and `output`. Subscribers can await
another agent's work. `send` uses the same dispatch with serial scheduling.

## Composable Capabilities

Pass `extensions=(...)` to `create_structured_agent` to register capabilities once, or compose
them during setup with `agent.use(*extensions)`. Subscribers run in registration order. Each extension must inherit
`AgentExtension` and implement `register(events: EventBus)` to subscribe its async handlers.
Registration rejects objects that do not inherit `AgentExtension` with `TypeError`.

The capabilities in `tiny_coder.agent_extensions` can be used independently:

- `JinjaPrompt`: render the initial system/user templates once from a mapping or a callback.
- `StreamOutput`: display raw text or a JSON string field; optionally limit raw response size.
- `StructuredOutput`: parse the final response and optionally validate or persist it through
  an async `accept(call, output)` callback. The accepted model is available as `result.output`.
- `RetryPolicy`: bound retries for transient API errors and `ValueError`/`OSError`. Validation
  failures add `call.feedback` and select `validation_llm_config` when supplied.

```python
from jinja2 import Environment
from tiny_coder.agent_extensions import JinjaPrompt, RetryPolicy, StreamOutput, StructuredOutput
from tiny_coder.structured_agent import AgentCall, StructuredInput, create_structured_agent

env = Environment()

def prompt_variables(call: AgentCall) -> dict[str, object]:
    return {"topic": call.context}

agent = create_structured_agent(
    llm_config=LocalLlmConfig(),
    response_model=Plan,
    extensions=(
        JinjaPrompt(
            system="You are a planner.",
            user=env.from_string("Plan {{ topic }}."),
            variables=prompt_variables,
        ),
        StreamOutput(field="summary"),
        RetryPolicy(max_attempts=3),
        StructuredOutput(),
    ),
)

async def generate(topic: str):
    return await agent.invoke(StructuredInput(context=topic))
```

`JinjaPrompt` renders once per invocation and leaves its initial messages unchanged on retries.
Corrections arrive in later messages, and completed tool exchanges are retained. Use
`ContextTools` for context that the model must fetch or re-read after a revision. `CallRecording`
records the conversation and submission arguments, including rejected candidates.

For task-dependent options, supply callbacks receiving `AgentCall`: `JinjaPrompt.system/user`,
`StreamOutput.field/max_chars/enabled`, and `RetryPolicy.max_attempts/validation_llm_config`.
The registered extensions are reused; resolved stream settings remain local to each call.

Pass application data through `StructuredInput(context=...)`; hooks access it through `call.context`.
Extensions own their private state. Context, feedback, and streaming state are isolated between
concurrent invocations and excluded from checkpoints.
An extension can register a context manager with `hooks.add_scope(scope)` to manage state for
each LLM attempt. Scopes surround `before_call`, streaming, and `after_call`, and unwind before
`on_error`, including on cancellation. `StreamOutput` uses a scoped `ContextVar` so nested calls
restore the outer stream automatically.

## Structured Output

Requests use `/v1/responses`, including native function calls, `function_call_output`, and
`text.format` for structured output. The endpoint must support Responses; there is no Chat
Completions fallback. Conversation state, including reasoning items, is replayed locally with
`store=false`. A named tool choice is `{"type": "function", "name": "tool_name"}`.

`stream_llm_chat(..., client=client)` accepts a caller-owned `AsyncOpenAI` client for connection
reuse and custom transport settings. The caller must close the injected client; streams are
closed after each request, including failures. Without injection, the function creates and closes
its own client.

Any node can request a JSON-schema response instead of tool calls:

```python
from pydantic import BaseModel

from tiny_coder.llm import schema_response_format, stream_llm_chat


class Plan(BaseModel):
    summary: str
    steps: list[str]


outcome = await stream_llm_chat(
    llm_cfg=config,
    messages=[{"role": "user", "content": "Plan the change."}],
    response_format=schema_response_format(Plan),
)
plan = outcome.model(Plan)
```

## Checkpointing

`JsonCheckpointer` stores one checkpoint after each node: the step counter, the next node name, and
the full JSON state. Resume a crashed or interrupted run with:

```python
final = asyncio.run(graph.run(resume=True, checkpointer=checkpointer))
```

`Graph.run` takes `max_steps` (default `100`) as a loop guard and raises `GraphError` when exceeded.
Any object satisfying the `Checkpointer` protocol can replace `JsonCheckpointer`.

## Custom State and Reducers

State is a plain `dict[str, Any]`. Node functions return a partial update; the graph merges it using
a per-key reducer (replace by default, append for `messages`).

```python
graph.set_reducer("findings", lambda current, update: [*(current or []), *update])
```

## Development

```powershell
uv sync
uv run pytest
uv run ruff check .
uv run ruff format --check .
uv run mypy src/tiny_coder tests
uv run pre-commit run --all-files
```

Text file reads and writes must explicitly use `encoding="utf-8"` and `newline="\n"`.
