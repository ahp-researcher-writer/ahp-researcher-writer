"""Interactive client: send a request, answer clarifying questions by typing.

Uses non-blocking SendMessage + GetTask polling, so no single HTTP request
stays open for minutes (ngrok and other proxies cut long requests).

Usage:
    python3 a2a_chat.py
    python3 a2a_chat.py "your research question"

Reads from .env (or the environment):
    PUBLIC_URL   base URL of the researcher, e.g. https://xxxx.ngrok-free.dev
    A2A_API_KEY  the key the server expects (first one is used)
"""
import json
import os
import sys
import time
import uuid

import httpx
from dotenv import load_dotenv

load_dotenv()

URL = os.getenv("PUBLIC_URL", "http://127.0.0.1:9999").rstrip("/") + "/"
KEY = os.getenv("A2A_API_KEY", "").split(",")[0].strip()
POLL_SECONDS = 5
MAX_WAIT_SECONDS = 30 * 60   # give up waiting after 30 minutes
HEADERS = {
    "Content-Type": "application/json",
    "A2A-Version": "1.0",
    "ngrok-skip-browser-warning": "true",
}
if KEY:
    HEADERS["x-api-key"] = KEY

RUNNING = {"TASK_STATE_SUBMITTED", "TASK_STATE_WORKING"}


def rpc(http: httpx.Client, method: str, params: dict) -> dict:
    payload = {"jsonrpc": "2.0", "id": str(uuid.uuid4()), "method": method, "params": params}
    r = http.post(URL, headers=HEADERS, json=payload)
    if r.status_code >= 400:
        raise RuntimeError(f"HTTP {r.status_code} from {URL}\n{r.text[:1500]}")
    body = r.json()
    if "error" in body:
        raise RuntimeError(body["error"])
    return body["result"]


def send(http: httpx.Client, text: str, task_id=None, context_id=None) -> dict:
    """Send a message and return immediately with the task (still running)."""
    message = {
        "messageId": str(uuid.uuid4()),
        "role": "ROLE_USER",
        "parts": [{"text": text}],
    }
    if task_id:
        message["taskId"] = task_id
    if context_id:
        message["contextId"] = context_id
    result = rpc(http, "SendMessage", {
        "message": message,
        "configuration": {"returnImmediately": True},
    })
    return result["task"]


def wait_for_task(http: httpx.Client, task: dict) -> dict:
    """Poll GetTask until the task stops running."""
    start = time.time()
    while task["status"]["state"] in RUNNING:
        if time.time() - start > MAX_WAIT_SECONDS:
            raise TimeoutError("Gave up waiting for the task to finish.")
        time.sleep(POLL_SECONDS)
        print(".", end="", flush=True)
        try:
            task = rpc(http, "GetTask", {"id": task["id"]})
            task = task.get("task", task)
        except (httpx.HTTPError, RuntimeError) as e:
            # transient tunnel/server hiccup: keep polling
            print(f"\n(poll failed, retrying: {str(e)[:120]})", flush=True)
    print()
    return task


def status_text(task: dict) -> str:
    msg = task["status"].get("message") or {}
    return "\n".join(p.get("text", "") for p in msg.get("parts", []))


def main() -> None:
    question = " ".join(sys.argv[1:]) or input("Research question: ").strip()
    with httpx.Client(timeout=httpx.Timeout(60.0)) as http:
        print("\nSending... (research can take several minutes)")
        task = wait_for_task(http, send(http, question))

        while True:
            state = task["status"]["state"]

            if state == "TASK_STATE_INPUT_REQUIRED":
                print("\nAgent asks:\n" + status_text(task) + "\n")
                answer = input("Your answer: ").strip()
                print("\nSending... (research can take several minutes)")
                task = wait_for_task(
                    http, send(http, answer, task["id"], task["contextId"])
                )
                continue

            if state == "TASK_STATE_COMPLETED":
                for art in task.get("artifacts", []):
                    for part in art.get("parts", []):
                        text = part.get("text")
                        if not text:
                            continue
                        try:
                            data = json.loads(text)
                        except json.JSONDecodeError:
                            print(text)
                            continue
                        os.makedirs("outputs", exist_ok=True)
                        with open("outputs/research_output.json", "w", encoding="utf-8") as f:
                            json.dump(data, f, indent=2, ensure_ascii=False)
                        with open(f"outputs/research_{task['id']}.json", "w", encoding="utf-8") as f:
                            json.dump(data, f, indent=2, ensure_ascii=False)
                        print(f"Done: {len(data.get('findings', []))} findings.")
                        print("Saved to outputs/research_output.json")
                print("Context ID:", task["contextId"])
                followup = input("What additional information do you need? (Enter to finish): ").strip()
                if not followup:
                    return
                task = wait_for_task(http, send(http, followup, context_id=task["contextId"]))
                continue

            print(f"Stopped with state {state}:\n{status_text(task)}")
            return


if __name__ == "__main__":
    main()