# Researcher → Writer over A2A (baseline handoff)

Before AHP, the agents hand off with **A2A (Agent2Agent) v1.0**, the most widely
used agent-to-agent protocol (Python `a2a-sdk` 1.3.1+). Later we run the same
topics through AHP and compare the numbers.

## The three pieces

```mermaid
sequenceDiagram
    participant U as You
    participant P as Orchestrator<br/>pipeline/run_a2a.py
    participant R as Researcher server :9999<br/>researcher/a2a_server.py
    participant W as Writer server :9002<br/>writer/a2a_server.py
    U->>P: --query "Write a 600-word overview of ..."
    P->>R: SendMessage(text=query)  [x-api-key]
    R-->>P: input-required? (clarifying question)
    U->>P: your answer
    P->>R: SendMessage(text=answer, same task)
    R-->>P: completed + artifact: research JSON
    P->>W: SendMessage(text=query, data=research JSON)  [x-api-key]
    alt research is enough
        W-->>P: completed + artifact: article (markdown)
    else writer needs more
        W-->>P: input-required + data {gaps, draft_so_far}
        P->>R: SendMessage("Research these questions: ...")
        R-->>P: completed + more research JSON
        P->>W: SendMessage(data=more research, SAME writer task)
        W-->>P: completed + article
    end
    P->>U: article saved + run logged for Ragas
```

- The **researcher** and the **writer** are both A2A *servers*. Neither calls the other.
- The **orchestrator** is the A2A *client* of both. It moves the work between them.
- One `context_id` is used for the whole job on both agents. That's A2A's version of AHP's Thread ID.
- The client **polls** (`SendMessage` with `returnImmediately`, then `GetTask` every few
  seconds) instead of keeping one long request open, because tunnels like ngrok cut long requests.

## The A2A ideas you need

| A2A idea | What it is | In our code |
| --- | --- | --- |
| **Agent Card** | Public JSON at `/.well-known/agent-card.json`: name, skills, where to send messages, which auth is needed. | `card` in each `a2a_server.py` |
| **Message + Parts** | What a client sends: `text` parts, `data` (JSON) parts, file parts. | Query = text part, research = data part |
| **Task** | Created for each request. States: `submitted → working → completed / input-required / failed`. | Each executor moves its task through these |
| **input-required** | "I need something from you". The client answers on the **same task id**. | Researcher: clarifying question. Writer: needs more research |
| **Artifact** | The task's output. | Researcher: research JSON. Writer: the article |
| **contextId** | Groups tasks into one conversation. | Writer uses it as its LangGraph thread |

## Files

```
researcher/a2a_server.py, a2a_executor.py, research_service.py   # researcher group
writer/a2a_server.py                                             # writer as an A2A server
writer/tests/test_a2a.py                                         # tests (no API key needed)
pipeline/a2a_client.py                                           # call_agent(): polling A2A client for both agents
pipeline/run_a2a.py                                              # the orchestrator
```

## Setup (once)

1. Install from the repo root: `python -m pip install -r requirements.txt -r writer/requirements.txt`
2. Make two A2A keys, one per server:
   `python -c "import secrets; print(secrets.token_urlsafe(32))"`
3. Put them in the env files (copy each `.env.example` to `.env`):
   - `researcher/.env`: `A2A_API_KEY=<researcher key>` (plus their OpenRouter/Tavily keys)
   - `writer/.env`: `WRITER_A2A_API_KEY=<writer key>` (plus `OPENAI_API_KEY`)
   - `pipeline/.env`: `RESEARCHER_A2A_API_KEY=<researcher key>` and `WRITER_A2A_API_KEY=<writer key>`

## Run it (one computer, three terminals)

```bash
# terminal 1: researcher
cd researcher && python a2a_server.py           # http://127.0.0.1:9999
# terminal 2: writer
cd writer && python a2a_server.py               # http://localhost:9002
# terminal 3: orchestrator (from the repo root)
python pipeline/run_a2a.py --query "Write a 600-word neutral overview of the main branches of Islam for students."
```

The article lands in `pipeline/outputs/`. The run is logged to `writer/eval/runs.jsonl`
with `protocol="a2a"`. Score it with `cd writer && python -m eval.evaluate_writer eval/runs.jsonl`.

To test only the writer, without the researcher running:
`python pipeline/run_a2a.py --query "..." --brief writer/sample_data/research_brief.json`

To check that a server is up, open its Agent Card in a browser, e.g.
http://localhost:9002/.well-known/agent-card.json. No key is needed for the card.

## Two laptops

Each server must put an address the *other* machine can reach in its card, not `localhost`:
- writer: `python a2a_server.py --host 0.0.0.0 --public-url http://<writer-ip>:9002`
- researcher: set `HOST=0.0.0.0` and `PUBLIC_URL=http://<researcher-ip>:9999` in `researcher/.env`
- orchestrator: `--researcher-url http://<researcher-ip>:9999 --writer-url http://<writer-ip>:9002`

On networks that block device-to-device traffic (often university Wi-Fi), use a tunnel
(ngrok or `cloudflared tunnel --url http://localhost:9002`) and use its https URL in both places.

## What gets measured (for the AHP comparison)

Per run: Ragas `faithfulness`, `coverage`, `quality`, plus `handoff_bytes` (what the
orchestrator sent the writer), `handoff_rounds` (1 + hand-backs), `latency_s` (writer)
and `research_s`.

## A2A vs AHP (from the AHP spec in this repo)

| AHP concept | A2A in our setup |
| --- | --- |
| Objective | Text part |
| Resources | Data part (the research JSON) |
| Conversation sample | Not sent: the writer gets only the query and the research |
| Thread ID | `contextId` |
| Idempotency key | None: a retried message starts a second run |
| Auth | Shared `x-api-key` per server, declared in the Agent Card |
| Receiver returns a redirect URL for the **user** to continue | Receiver returns the **result** to the caller |
| User confirms what is shared | No confirmation step |

AHP moves a *user's* conversation to another app. A2A is one agent delegating to
another and getting the answer back. Our flow is delegation, so say so when you
compare the two.

## Known limits (fine for a baseline)

- Tasks and drafts live in memory: restarting a server forgets them.
- Neither server supports cancelling a running task.
- One writer hand-back round by default (`--max-rounds`).
