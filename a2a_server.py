"""Run the writer agent as an A2A server (the baseline handoff).

A2A (Agent2Agent) is the most widely used agent-to-agent protocol, so it is
our baseline before AHP. In A2A:

- The agent that is called (this writer) is the SERVER. It publishes an
  "Agent Card" at /.well-known/agent-card.json saying who it is, what it can do
  (skills) and where to send messages.
- The agent that calls it (the researcher) is the CLIENT. It sends a Message
  made of Parts: a text part with the writing objective, and a data part with
  the research brief JSON.
- The server answers with a Task that moves through states:
      submitted -> working -> completed      (article returned as an Artifact)
                          -> input-required  (writer needs more research)
                          -> failed
  "input-required" is how the writer hands the task back. The researcher
  replies on the same task with more research and the writer continues.

A2A's contextId plays the role of AHP's Thread ID: we use it as the LangGraph
thread_id, so every message in the same context continues the same draft.

The research brief is accepted in two forms, because senders differ:
  - a data part (A2A's structured JSON part), or
  - a text part holding JSON (what the researcher server returns today).

Security: every request except the public Agent Card must carry an
"x-api-key" header matching WRITER_A2A_API_KEY (same scheme as the researcher).

Run:
    python a2a_server.py                     # http://localhost:9002
    python a2a_server.py --host 0.0.0.0 --public-url http://<your-ip>:9002
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import secrets
import sys
from pathlib import Path

import uvicorn
from dotenv import load_dotenv
from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import JSONResponse

from a2a.helpers import get_data_parts, new_data_part
from a2a.server.agent_execution.agent_executor import AgentExecutor
from a2a.server.agent_execution.context import RequestContext
from a2a.server.events.event_queue import EventQueue
from a2a.server.request_handlers import DefaultRequestHandler
from a2a.server.routes import create_agent_card_routes, create_jsonrpc_routes
from a2a.server.tasks.inmemory_task_store import InMemoryTaskStore
from a2a.server.tasks.task_updater import TaskUpdater
from a2a.types import (
    AgentCapabilities,
    AgentCard,
    AgentInterface,
    AgentSkill,
    APIKeySecurityScheme,
    Part,
    SecurityRequirement,
    SecurityScheme,
    StringList,
    Task,
    TaskState,
    TaskStatus,
)

from writer_agent import build_writer_agent
from writer_agent.resources import resource_from_brief

log = logging.getLogger("writer.a2a")

RPC_PATH = "/a2a/jsonrpc"
API_KEY_HEADER = "x-api-key"
RESUME_TEXT = "Here is the additional research you asked for. Use it to finish the document."


# --------------------------------------------------------- message parsing
def split_message(parts) -> tuple[str, list[dict]]:
    """Split an A2A message into (instruction text, research briefs).

    A brief is any JSON object with a "findings" list, sent either as a data
    part or as a text part containing JSON (e.g. media_type application/json).
    All other text is the instruction.
    """
    texts: list[str] = []
    briefs: list[dict] = []
    for part in parts:
        for data in get_data_parts([part]):
            if isinstance(data, dict) and "findings" in data:
                briefs.append(data)
        if not part.text:
            continue
        looks_json = part.media_type == "application/json" or part.text.lstrip().startswith("{")
        if looks_json:
            try:
                data = json.loads(part.text)
            except json.JSONDecodeError:
                data = None
            if isinstance(data, dict) and "findings" in data:
                briefs.append(data)
                continue
        texts.append(part.text)
    return "\n".join(texts).strip(), briefs


# ---------------------------------------------------------------- security
class ApiKeyMiddleware(BaseHTTPMiddleware):
    """Require the x-api-key header on everything except the public Agent Card."""

    def __init__(self, app, api_keys: set[str]):
        super().__init__(app)
        self.api_keys = api_keys

    async def dispatch(self, request, call_next):
        if request.url.path.startswith("/.well-known/"):  # discovery stays public
            return await call_next(request)
        supplied = request.headers.get(API_KEY_HEADER, "").encode()
        if not any(secrets.compare_digest(supplied, k.encode()) for k in self.api_keys):
            return JSONResponse({"error": "unauthorized"}, status_code=401)
        return await call_next(request)


# ------------------------------------------------------------- agent card
def build_agent_card(public_url: str, requires_key: bool = True) -> AgentCard:
    """The writer's public description. Clients read this before calling."""
    security = {}
    if requires_key:  # tell clients, in the card itself, that a key is needed
        security = dict(
            security_schemes={"apiKey": SecurityScheme(api_key_security_scheme=APIKeySecurityScheme(
                name=API_KEY_HEADER, location="header",
                description="Shared key, agreed out of band."))},
            security_requirements=[SecurityRequirement(schemes={"apiKey": StringList()})],
        )
    return AgentCard(
        **security,
        name="Writer Agent",
        description=(
            "Turns a research brief into a structured, cited markdown document. "
            "Asks for more research (input-required) when the brief is not enough."
        ),
        version="0.1.0",
        capabilities=AgentCapabilities(streaming=True, push_notifications=False),
        default_input_modes=["text/plain", "application/json"],
        default_output_modes=["text/markdown", "application/json"],
        skills=[
            AgentSkill(
                id="write_cited_document",
                name="Write a cited document",
                description=(
                    "Send a text part with the writing objective and a data part with the "
                    "research brief JSON: {objective, findings[{claim, source_url, "
                    "source_title, note}], open_questions[]}. Returns the document as a "
                    "text/markdown artifact."
                ),
                tags=["writing", "report", "citations"],
                examples=["Write a 400-word explainer on what MCP is, for CS students."],
                input_modes=["text/plain", "application/json"],
                output_modes=["text/markdown", "application/json"],
            )
        ],
        supported_interfaces=[
            AgentInterface(
                protocol_binding="JSONRPC",
                protocol_version="1.0",
                url=public_url.rstrip("/") + RPC_PATH,
            )
        ],
    )


# --------------------------------------------------------------- executor
class WriterExecutor(AgentExecutor):
    """Bridges A2A and LangGraph: one A2A message -> one writer turn."""

    def __init__(self, agent) -> None:
        self.agent = agent

    async def execute(self, context: RequestContext, event_queue: EventQueue) -> None:
        task_id, context_id = context.task_id, context.context_id
        if not context.message or not task_id or not context_id:
            return

        # A brand-new task must be announced before any status update.
        if context.current_task is None:
            await event_queue.enqueue_event(
                Task(
                    id=task_id,
                    context_id=context_id,
                    status=TaskStatus(state=TaskState.TASK_STATE_SUBMITTED),
                    history=[context.message],
                )
            )
        updater = TaskUpdater(event_queue=event_queue, task_id=task_id, context_id=context_id)

        try:
            await self._run_writer(context, updater)
        except Exception as exc:  # report the error to the caller instead of hanging
            log.exception("Writer failed")
            await updater.failed(
                updater.new_agent_message([Part(text=f"Writer error: {type(exc).__name__}: {exc}")])
            )

    async def cancel(self, context: RequestContext, event_queue: EventQueue) -> None:
        updater = TaskUpdater(event_queue, context.task_id or "", context.context_id or "")
        await updater.cancel()

    async def _run_writer(self, context: RequestContext, updater: TaskUpdater) -> None:
        # contextId = conversation = LangGraph thread. Same context, same draft.
        config = {"configurable": {"thread_id": context.context_id}, "recursion_limit": 60}
        snapshot = await self.agent.aget_state(config)
        existing = (snapshot.values or {}).get("resources") or {}

        # 1. Unpack the A2A message: instruction text + research brief(s).
        text, briefs = split_message(context.message.parts)
        if not text and not briefs:
            await updater.failed(updater.new_agent_message(
                [Part(text="Send a text part with the objective and/or a data part with a research brief.")]))
            return

        payload: dict = {"messages": [{"role": "user", "content": text or RESUME_TEXT}]}
        if briefs:
            resources = dict(existing)
            for brief in briefs:
                n = len(resources) + 1
                name = "research_brief.json" if n == 1 else f"research_brief_{n}.json"
                resources[name] = resource_from_brief(name, brief)
            payload["resources"] = resources

        await updater.start_work(updater.new_agent_message(
            [Part(text=f"Writer started ({len(briefs)} research brief(s) received).")]))

        # 2. Run the writer, streaming each tool call back as a 'working' update.
        called: list[str] = []
        async for update in self.agent.astream(payload, config, stream_mode="updates"):
            for data in update.values():
                for message in (data or {}).get("messages", []):
                    for call in getattr(message, "tool_calls", None) or []:
                        called.append(call["name"])
                        await updater.update_status(
                            TaskState.TASK_STATE_WORKING,
                            updater.new_agent_message([Part(text=f"-> {call['name']}")]),
                        )

        state = (await self.agent.aget_state(config)).values
        last = state["messages"][-1]

        # 3a. Hand-back: the writer called request_more_research -> input-required.
        if getattr(last, "type", "") == "tool" and getattr(last, "name", "") == "request_more_research":
            gaps = state.get("gaps") or []
            await updater.requires_input(updater.new_agent_message([
                Part(text="I need more research before I can write this:\n"
                     + "\n".join(f"- {g}" for g in gaps)),
                new_data_part({"gaps": gaps, "draft_so_far": state.get("sections") or {}},
                              "application/json"),
            ]))
            return

        # 3b. Done: return the saved document as an artifact.
        saved = state.get("saved_path")
        if "save_draft" in called and saved and Path(saved).is_file():
            await updater.add_artifact(
                parts=[Part(text=Path(saved).read_text(encoding="utf-8"), media_type="text/markdown")],
                name=Path(saved).name,
                last_chunk=True,
            )
            await updater.complete(updater.new_agent_message([Part(text=last.text)]))
            return

        # 3c. The writer answered without saving (e.g. a question about the draft).
        await updater.complete(updater.new_agent_message([Part(text=last.text or "(no reply)")]))


# -------------------------------------------------------------------- app
def build_app(public_url: str, agent=None, api_keys: set[str] | None = None) -> Starlette:
    """api_keys: accepted x-api-key values. Empty/None = no auth (local dev only)."""
    card = build_agent_card(public_url, requires_key=bool(api_keys))
    handler = DefaultRequestHandler(
        agent_executor=WriterExecutor(agent or build_writer_agent()),
        task_store=InMemoryTaskStore(),
        agent_card=card,
    )
    routes = create_agent_card_routes(agent_card=card) + create_jsonrpc_routes(
        request_handler=handler, rpc_url=RPC_PATH
    )
    middleware = [Middleware(ApiKeyMiddleware, api_keys=api_keys)] if api_keys else []
    return Starlette(routes=routes, middleware=middleware)


def main() -> None:
    load_dotenv()
    api_keys = {k.strip() for k in os.getenv("WRITER_A2A_API_KEY", "").split(",") if k.strip()}
    if not api_keys and os.getenv("WRITER_A2A_ALLOW_NO_AUTH") != "1":
        sys.exit(
            "WRITER_A2A_API_KEY is not set. Generate one with:\n"
            '  python -c "import secrets; print(secrets.token_urlsafe(32))"\n'
            "and put it in writer/.env, or set WRITER_A2A_ALLOW_NO_AUTH=1 for local testing only."
        )
    parser = argparse.ArgumentParser(description="Serve the writer agent over A2A.")
    parser.add_argument("--host", default=os.getenv("WRITER_A2A_HOST", "127.0.0.1"),
                        help="127.0.0.1 = this computer only; 0.0.0.0 = reachable on your network.")
    parser.add_argument("--port", type=int, default=int(os.getenv("WRITER_A2A_PORT", "9002")))
    parser.add_argument("--public-url", default=os.getenv("WRITER_A2A_PUBLIC_URL"),
                        help="URL other machines use to reach this server (goes in the Agent Card).")
    args = parser.parse_args()
    public_url = args.public_url or f"http://localhost:{args.port}"

    logging.basicConfig(level=logging.INFO)
    log.info("Agent Card: %s/.well-known/agent-card.json", public_url.rstrip("/"))
    log.info("Auth: %s", "x-api-key required" if api_keys else "OFF (local testing only)")
    uvicorn.run(build_app(public_url, api_keys=api_keys), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
