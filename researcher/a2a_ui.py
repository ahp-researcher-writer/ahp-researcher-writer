"""Chat UI for the researcher agent.

Run (next to a2a_chat.py, with your .env):
    pip install streamlit
    streamlit run a2a_ui.py
"""
import json
import time

import httpx
import streamlit as st

from a2a_chat import POLL_SECONDS, RUNNING, URL, rpc, send, status_text

st.set_page_config(page_title="Researcher Agent", page_icon="🔎")
st.title("🔎 Researcher Agent")
st.caption(f"Connected to {URL}")

# ----- session state -----
ss = st.session_state
ss.setdefault("messages", [])        
ss.setdefault("task_id", None)       # set only while the agent is waiting for our answer
ss.setdefault("context_id", None)
ss.setdefault("last_output", None)   # latest findings JSON, for download

with st.sidebar:
    if st.button("New conversation"):
        for k in ("messages", "task_id", "context_id", "last_output"):
            ss.pop(k, None)
        st.rerun()
    if ss.last_output:
        st.download_button(
            "Download findings (JSON)",
            data=json.dumps(ss.last_output, indent=2, ensure_ascii=False),
            file_name="research_output.json",
            mime="application/json",
        )


def format_output(data: dict) -> str:
    findings = data.get("findings", [])
    lines = [f"**Research finished: {len(findings)} findings**\n"]
    for i, f in enumerate(findings, 1):
        title = f.get("source_title") or "unknown source"
        url = f.get("source_url")
        src = f"[{title}]({url})" if url else title
        lines.append(f"{i}. {f.get('claim', '')}  \n   *Source: {src}*")
        if f.get("note"):
            lines.append(f"   \n   *Note: {f['note']}*")
    if data.get("open_questions"):
        lines.append("\n**Open questions**")
        lines += [f"- {q}" for q in data["open_questions"]]
    return "\n".join(lines)


def run(text: str) -> dict:
    """Send the message, then poll until the task stops running."""
    with httpx.Client(timeout=httpx.Timeout(60.0)) as http:
        task = send(http, text, ss.task_id, ss.context_id)
        start = time.time()
        with st.status("Researching... this can take several minutes") as status:
            while task["status"]["state"] in RUNNING:
                time.sleep(POLL_SECONDS)
                try:
                    res = rpc(http, "GetTask", {"id": task["id"]})
                    task = res.get("task", res)
                except (httpx.HTTPError, RuntimeError):
                    pass  # transient tunnel/server hiccup: keep polling
                status.update(label=f"Researching... {int(time.time() - start)}s")
            status.update(label="Finished", state="complete")
    return task


# ----- history -----
for m in ss.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])

# ----- input -----
placeholder = "Type your answer..." if ss.task_id else "Ask a research question..."
if prompt := st.chat_input(placeholder):
    ss.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    try:
        task = run(prompt)
        state = task["status"]["state"]

        if state == "TASK_STATE_INPUT_REQUIRED":
            ss.task_id, ss.context_id = task["id"], task["contextId"]
            reply = status_text(task)
        elif state == "TASK_STATE_COMPLETED":
            ss.task_id = ss.context_id = None
            reply = "Done, but no findings came back."
            for art in task.get("artifacts", []):
                for part in art.get("parts", []):
                    try:
                        data = json.loads(part.get("text", ""))
                    except json.JSONDecodeError:
                        continue
                    ss.last_output = data
                    reply = format_output(data)
        else:
            ss.task_id = ss.context_id = None
            reply = f"Stopped with state `{state}`:\n\n{status_text(task)}"
    except Exception as e:
        ss.task_id = ss.context_id = None
        reply = f"Request failed:\n\n```\n{e}\n```"

    ss.messages.append({"role": "assistant", "content": reply})
    st.rerun()