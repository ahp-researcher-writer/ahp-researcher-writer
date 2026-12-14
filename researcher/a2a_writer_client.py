"""Client for the writer agent's A2A server (the researcher calls the writer).

Settings (researcher/.env):
    WRITER_URL           default http://127.0.0.1:9002/a2a/jsonrpc  (full URL, used as is)
    WRITER_A2A_API_KEY   the writer's key (sent as the x-api-key header)
"""
import os
import time
import uuid

import httpx
from dotenv import load_dotenv

load_dotenv()

WRITER_URL = os.getenv("WRITER_URL", "http://127.0.0.1:9002/a2a/jsonrpc")
WRITER_KEY = os.getenv("WRITER_A2A_API_KEY", "").split(",")[0].strip()
POLL_SECONDS = 3
MAX_WAIT_SECONDS = 20 * 60

RUNNING = {"TASK_STATE_SUBMITTED", "TASK_STATE_WORKING"}
INPUT_REQUIRED = "TASK_STATE_INPUT_REQUIRED"
COMPLETED = "TASK_STATE_COMPLETED"

HEADERS = {"Content-Type": "application/json", "A2A-Version": "1.0"}
if WRITER_KEY:
    HEADERS["x-api-key"] = WRITER_KEY


def _rpc(http: httpx.Client, method: str, params: dict) -> dict:
    payload = {"jsonrpc": "2.0", "id": str(uuid.uuid4()), "method": method, "params": params}
    r = http.post(WRITER_URL, headers=HEADERS, json=payload)
    if r.status_code >= 400:
        raise RuntimeError(f"Writer HTTP {r.status_code} from {WRITER_URL}: {r.text[:800]}")
    body = r.json()
    if "error" in body:
        raise RuntimeError(f"Writer error: {body['error']}")
    return body["result"]


def call_writer(texts: list, task_id=None, context_id=None, on_poll=None) -> dict:
    """Send one message (one text part per item) and wait until the writer stops running.

    Blocking, so run it in a thread from async code. Returns the final task dict.
    Pass task_id and context_id to continue the same draft (after INPUT_REQUIRED).
    on_poll(task) is called after every poll, e.g. to show what the writer is doing.
    """
    message = {
        "messageId": str(uuid.uuid4()),
        "role": "ROLE_USER",
        "parts": [{"text": t} for t in texts],
    }
    if task_id:
        message["taskId"] = task_id
    if context_id:
        message["contextId"] = context_id

    with httpx.Client(timeout=httpx.Timeout(60.0)) as http:
        task = _rpc(http, "SendMessage", {
            "message": message,
            "configuration": {"returnImmediately": True},
        })["task"]
        start = time.time()
        while task["status"]["state"] in RUNNING:
            if time.time() - start > MAX_WAIT_SECONDS:
                raise TimeoutError("The writer did not finish in time.")
            time.sleep(POLL_SECONDS)
            try:
                res = _rpc(http, "GetTask", {"id": task["id"]})
                task = res.get("task", res)
            except (httpx.HTTPError, RuntimeError):
                continue                      # transient hiccup: keep polling
            if on_poll:
                on_poll(task)
    return task


# ------------------------------------------------------------ reading replies
def status_text(task: dict) -> str:
    msg = task["status"].get("message") or {}
    return "\n".join(p.get("text", "") for p in msg.get("parts", []) if p.get("text"))


def extract_gaps(task: dict) -> list:
    """The writer's request for more research.

    It sends a text part ("I need more research...\\n- gap") and a data part
    {"gaps": [...], "draft_so_far": {...}}. Prefer the data part, fall back to the
    "- " lines of the text.
    """
    msg = task["status"].get("message") or {}
    parts = msg.get("parts", [])
    for p in parts:
        data = p.get("data")
        if isinstance(data, dict) and isinstance(data.get("gaps"), list):
            return [str(g).strip() for g in data["gaps"] if str(g).strip()]
    gaps = []
    for p in parts:
        for line in (p.get("text") or "").splitlines():
            line = line.strip()
            if line.startswith("- "):
                gaps.append(line[2:].strip())
    return gaps


def extract_report(task: dict) -> str:
    """The finished markdown document (the writer's artifact), or "" if none."""
    for art in task.get("artifacts", []):
        for p in art.get("parts", []):
            if p.get("text"):
                return p["text"]
    return ""