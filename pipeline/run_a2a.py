"""Orchestrator: user -> Researcher (A2A server) -> Writer (A2A server).

Neither agent calls the other directly. This script is the A2A client of both:

    1. sends your question to the researcher server        (researcher/a2a_server.py, :9999)
       - if the researcher asks a clarifying question, you answer it here
    2. sends the research JSON + your request to the writer (writer/a2a_server.py, :9002)
    3. if the writer hands back (input-required) with questions, sends them to
       the researcher, then gives the new research to the SAME writer task
    4. saves the article and logs the run for Ragas (protocol="a2a")

One context_id is used for the whole job on both agents: that is A2A's version
of AHP's Thread ID.

Run (from the repo root, both servers already running):
    python pipeline/run_a2a.py --query "Write a 600-word overview of ... for students."
    # skip the researcher and send an existing brief:
    python pipeline/run_a2a.py --query "..." --brief writer/sample_data/research_brief.json

Settings (pipeline/.env or environment):
    RESEARCHER_A2A_URL, RESEARCHER_A2A_API_KEY, WRITER_A2A_URL, WRITER_A2A_API_KEY
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
import uuid
from pathlib import Path

from dotenv import load_dotenv

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from a2a_client import AgentResult, call_agent  # noqa: E402


async def ask_researcher(question: str, cfg: dict, context_id: str) -> dict | None:
    """Get a research brief from the researcher server, answering its
    clarifying questions by typing."""
    reply = await call_agent(cfg["researcher_url"], question, api_key=cfg["researcher_key"],
                             context_id=context_id, label="researcher")
    while reply.state == "input_required":
        print(f"\nResearcher asks:\n{reply.message}\n")
        answer = input("Your answer: ").strip()
        reply = await call_agent(cfg["researcher_url"], answer, api_key=cfg["researcher_key"],
                                 context_id=reply.context_id, task_id=reply.task_id,
                                 label="researcher")
    brief = reply.json_artifact("findings") if reply.state == "completed" else None
    if brief is None:
        print(f"Researcher stopped ({reply.state}): {reply.message}")
    return brief


def writer_gaps(reply: AgentResult) -> list[str]:
    for d in reply.status_data:
        if isinstance(d, dict) and d.get("gaps"):
            return [str(g) for g in d["gaps"]]
    return [reply.message] if reply.message else []


def findings_as_notes(briefs: list[dict]) -> list[str]:
    """One note per finding, so Ragas checks the article against real claims."""
    return [
        f"{f.get('claim', '')} (source: {f.get('source_title') or f.get('source_url') or 'unknown'})"
        for b in briefs for f in b.get("findings", [])
    ]


async def main() -> None:
    load_dotenv(HERE / ".env")
    p = argparse.ArgumentParser(description="Researcher -> Writer over A2A.")
    p.add_argument("--query", required=True, help="What the user wants written.")
    p.add_argument("--researcher-url", default=os.getenv("RESEARCHER_A2A_URL", "http://127.0.0.1:9999"))
    p.add_argument("--writer-url", default=os.getenv("WRITER_A2A_URL", "http://127.0.0.1:9002"))
    p.add_argument("--brief", help="Skip the researcher: send this research_brief.json to the writer.")
    p.add_argument("--max-rounds", type=int, default=1, help="Writer hand-backs to answer.")
    p.add_argument("--no-log", action="store_true", help="Don't log the run for evaluation.")
    args = p.parse_args()
    cfg = {
        "researcher_url": args.researcher_url,
        "researcher_key": os.getenv("RESEARCHER_A2A_API_KEY"),
        "writer_url": args.writer_url,
        "writer_key": os.getenv("WRITER_A2A_API_KEY"),
    }
    context_id = str(uuid.uuid4())  # one thread for the whole job
    print(f"Thread (context_id): {context_id}")

    # 1. Research.
    t0 = time.perf_counter()
    if args.brief:
        brief = json.loads(Path(args.brief).read_text(encoding="utf-8"))
    else:
        print(f"Asking the researcher at {cfg['researcher_url']} (this can take several minutes)...")
        brief = await ask_researcher(args.query, cfg, context_id)
        if brief is None:
            return
    research_s = round(time.perf_counter() - t0, 2)
    briefs = [brief]
    print(f"Research ready: {len(brief.get('findings', []))} findings.\n"
          f"Handing off to the writer at {cfg['writer_url']}...")

    # 2. Hand off to the writer: request as text, research as a data part.
    reply = await call_agent(cfg["writer_url"], args.query, brief, api_key=cfg["writer_key"],
                             context_id=context_id, label="writer")
    handoff_bytes, writer_s, rounds = reply.bytes_sent, reply.latency_s, 1

    # 3. Hand-back loop: the writer needs more research.
    while reply.state == "input_required" and rounds <= args.max_rounds:
        gaps = writer_gaps(reply)
        print(f"\nWriter handed back {len(gaps)} question(s):", *gaps, sep="\n  - ")
        if args.brief:
            print("(--brief mode: no researcher to ask, stopping here)")
            break
        t1 = time.perf_counter()
        more = await ask_researcher(
            "Research these specific questions and give sourced findings:\n"
            + "\n".join(f"- {g}" for g in gaps), cfg, context_id)
        research_s += round(time.perf_counter() - t1, 2)
        if more is None:
            break
        briefs.append(more)
        reply = await call_agent(cfg["writer_url"], "", more, api_key=cfg["writer_key"],
                                 context_id=context_id, task_id=reply.task_id, label="writer")
        handoff_bytes += reply.bytes_sent
        writer_s += reply.latency_s
        rounds += 1

    # 4. Result.
    print(f"\nFinal state: {reply.state} after {rounds} writer handoff(s), "
          f"{handoff_bytes} bytes sent, writer time {writer_s:.1f}s")
    name, article = reply.text_artifact()
    if reply.state != "completed" or not article:
        print("No article.", reply.message)
        return

    out = HERE / "outputs" / (name or "a2a_article.md")
    out.parent.mkdir(exist_ok=True)
    out.write_text(article, encoding="utf-8")
    print(f"Article saved to {out}")

    if not args.no_log:
        sys.path.insert(0, str(HERE.parent / "writer"))
        from eval.log_run import log_run

        run_id = log_run(
            protocol="a2a", topic=args.query, research_notes=findings_as_notes(briefs),
            article=article, thread_id=context_id, handoff_rounds=rounds,
            handoff_bytes=handoff_bytes, latency_s=writer_s, research_s=research_s,
        )
        print(f"[eval] Logged run {run_id} to writer/eval/runs.jsonl")


if __name__ == "__main__":
    asyncio.run(main())
