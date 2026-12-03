"""One A2A client for both agents (researcher and writer).

    result = await call_agent(url, "What is MCP?", api_key=KEY)
    result = await call_agent(url, "Write ...", data=brief, api_key=KEY, context_id=ctx)

How it talks to an agent (A2A v1.0, JSON-RPC):
1. GET  <url>/.well-known/agent-card.json   -> where to send messages
2. POST SendMessage with returnImmediately=true -> the agent creates a Task and
   answers at once, while the work continues on the server
3. POST GetTask every few seconds until the task stops
   (completed, input-required, failed, ...)

Why polling instead of one long streaming request: tunnels like ngrok cut HTTP
requests that stay open for minutes, and research or writing can take that long.
The researcher group's a2a_chat.py uses the same approach.
"""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from dataclasses import dataclass, field

import httpx
from google.protobuf.json_format import MessageToJson

from a2a.client import ClientConfig, create_client
from a2a.helpers import get_data_parts, get_message_text, new_data_part
from a2a.types import (
    GetTaskRequest, Message, Part, Role, SendMessageConfiguration,
    SendMessageRequest, TaskState,
)

RUNNING = {TaskState.TASK_STATE_SUBMITTED, TaskState.TASK_STATE_WORKING}
STATE_NAMES = {
    TaskState.TASK_STATE_COMPLETED: "completed",
    TaskState.TASK_STATE_INPUT_REQUIRED: "input_required",
    TaskState.TASK_STATE_AUTH_REQUIRED: "auth_required",
    TaskState.TASK_STATE_FAILED: "failed",
    TaskState.TASK_STATE_CANCELED: "canceled",
    TaskState.TASK_STATE_REJECTED: "rejected",
    TaskState.TASK_STATE_WORKING: "working",
    TaskState.TASK_STATE_SUBMITTED: "submitted",
}


@dataclass
class AgentResult:
    state: str                    # completed | input_required | failed | ...
    task_id: str
    context_id: str
    message: str = ""             # the agent's last status message (e.g. its question)
    status_data: list = field(default_factory=list)   # JSON parts of that message
    artifacts: list = field(default_factory=list)     # [{"name", "text", "data"}]
    bytes_sent: int = 0           # size of the message we sent (for the AHP comparison)
    latency_s: float = 0.0

    def json_artifact(self, key: str = "findings") -> dict | None:
        """The first artifact that is a JSON object containing `key`, whether it
        was sent as a data part or as JSON text."""
        for a in self.artifacts:
            for d in a["data"]:
                if isinstance(d, dict) and key in d:
                    return d
            try:
                d = json.loads(a["text"]) if a["text"] else None
            except json.JSONDecodeError:
                d = None
            if isinstance(d, dict) and key in d:
                return d
        return None

    def text_artifact(self) -> tuple[str | None, str | None]:
        """(name, text) of the first text artifact, e.g. the writer's article."""
        for a in self.artifacts:
            if a["text"]:
                return a["name"], a["text"]
        return None, None


async def call_agent(
    url: str,
    text: str = "",
    data: dict | None = None,
    *,
    api_key: str | None = None,
    context_id: str | None = None,
    task_id: str | None = None,
    poll_s: float = 3.0,
    max_wait_s: float = 30 * 60,
    on_progress=print,
    httpx_client: httpx.AsyncClient | None = None,
    label: str = "agent",
) -> AgentResult:
    """Send one message and wait until the task stops running.

    context_id: reuse to keep one conversation/thread (A2A's equivalent of AHP's Thread ID).
    task_id: set to answer a task that is input-required.
    """
    parts = [Part(text=text)] if text else []
    if data is not None:
        parts.append(new_data_part(data, "application/json"))
    message = Message(
        role=Role.ROLE_USER, message_id=str(uuid.uuid4()), parts=parts,
        context_id=context_id or str(uuid.uuid4()), task_id=task_id or None,
    )
    sent = len(MessageToJson(message).encode())

    headers = {"ngrok-skip-browser-warning": "true"}
    if api_key:
        headers["x-api-key"] = api_key
    own = httpx_client is None
    http = httpx_client or httpx.AsyncClient(timeout=httpx.Timeout(60, connect=10))
    http.headers.update(headers)

    started = time.perf_counter()
    try:
        client = await create_client(url, client_config=ClientConfig(
            streaming=False, polling=True, httpx_client=http,
            supported_protocol_bindings=["JSONRPC"]))
        request = SendMessageRequest(
            message=message,
            configuration=SendMessageConfiguration(return_immediately=True))

        task = None
        async for event in client.send_message(request):
            if event.HasField("task"):
                task = event.task
            elif event.HasField("message"):  # agent replied without a task
                return AgentResult("completed", "", message.context_id,
                                   message=get_message_text(event.message), bytes_sent=sent,
                                   latency_s=round(time.perf_counter() - started, 2))
        if task is None:
            raise RuntimeError(f"{label}: no task in the reply")

        last_seen = None
        while True:
            note = _status_text(task)
            if on_progress and note and note != last_seen:
                on_progress(f"  [{label}:{STATE_NAMES.get(task.status.state, task.status.state)}] {note}")
                last_seen = note
            if task.status.state not in RUNNING:
                break
            if time.perf_counter() - started > max_wait_s:
                raise TimeoutError(f"{label}: gave up after {max_wait_s:.0f}s")
            await asyncio.sleep(poll_s)
            try:
                task = await client.get_task(GetTaskRequest(id=task.id))
            except (httpx.HTTPError, OSError) as exc:  # tunnel hiccup: keep polling
                if on_progress:
                    on_progress(f"  ({label} poll failed, retrying: {str(exc)[:100]})")
    finally:
        if own:
            await http.aclose()

    status_msg = task.status.message if task.status.HasField("message") else None
    return AgentResult(
        state=STATE_NAMES.get(task.status.state, str(task.status.state)),
        task_id=task.id,
        context_id=task.context_id,
        message=_status_text(task),
        status_data=get_data_parts(status_msg.parts) if status_msg else [],
        artifacts=[{
            "name": a.name,
            "text": "".join(p.text for p in a.parts if p.text),
            "data": get_data_parts(a.parts),
        } for a in task.artifacts],
        bytes_sent=sent,
        latency_s=round(time.perf_counter() - started, 2),
    )


def _status_text(task) -> str:
    if not task.status.HasField("message"):
        return ""
    return get_message_text(task.status.message, delimiter=" ").strip()
