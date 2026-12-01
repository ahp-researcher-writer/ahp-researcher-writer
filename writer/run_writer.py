"""Run the writer agent from the terminal.

Example:
    python run_writer.py \
        --objective "Write a 100-word explainer on what MCP is, for CS students." \
        --resources sample_data \
        --thread demo-1

After the first draft you can type follow-up requests ("make it shorter",
"add a conclusion") on the same thread. Press Enter on an empty line to quit.

Evaluation: the first draft of every run is saved to eval/runs.jsonl so it can be
scored with `python -m eval.evaluate_writer eval/runs.jsonl`.
    --protocol baseline|ahp   label for the run (default: baseline)
    --no-log                  don't save this run (e.g. when just testing prompts)
    --no-chat                 exit after the first draft (for running many topics)
"""

from __future__ import annotations

import argparse
import time
import uuid
from pathlib import Path

from dotenv import load_dotenv

from eval.log_run import log_run
from writer_agent import build_writer_agent, load_resources


def run_turn(agent, payload: dict, config: dict) -> dict:
    """Stream one turn, printing each tool call so you can see the agent work.
    Returns the agent's state after the turn."""
    for update in agent.stream(payload, config, stream_mode="updates"):
        for node, data in update.items():
            for message in (data or {}).get("messages", []):
                for call in getattr(message, "tool_calls", None) or []:
                    args = ", ".join(f"{k}={str(v)[:60]!r}" for k, v in call["args"].items())
                    print(f"  -> {call['name']}({args})")
                if node == "tools":
                    print(f"     {message.text[:200]}")

    state = agent.get_state(config).values
    last = state["messages"][-1]
    print("\nWriter:", last.text)
    if state.get("saved_path"):
        print(f"Draft file: {state['saved_path']}")
    if state.get("gaps"):
        print("Gaps for the researcher:", *state["gaps"], sep="\n  - ")
    return state


def resources_to_notes(resources) -> list[str]:
    """Turn whatever load_resources() returned into a list of text chunks for the evaluator."""
    if resources is None:
        return []
    if isinstance(resources, str):
        return [resources]
    if isinstance(resources, dict):
        items = resources.values()
    else:
        items = resources
    notes = []
    for item in items:
        if isinstance(item, str):
            notes.append(item)
        elif isinstance(item, dict):
            text = item.get("text") or item.get("content") or item.get("page_content")
            notes.append(str(text) if text else str(item))
        else:
            text = getattr(item, "text", None) or getattr(item, "content", None) \
                or getattr(item, "page_content", None)
            notes.append(str(text) if text else str(item))
    return [n for n in notes if n.strip()]


def article_from_state(state: dict) -> str:
    """The draft file holds the full article; the last chat message may only be a summary."""
    saved = state.get("saved_path")
    if saved and Path(saved).is_file():
        return Path(saved).read_text(encoding="utf-8")
    return state["messages"][-1].text


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Run the writer agent.")
    parser.add_argument("--objective", required=True, help="What to write.")
    parser.add_argument("--resources", default="sample_data", help="Folder with research files.")
    parser.add_argument("--thread", default=None, help="Thread ID (reuse to continue).")
    parser.add_argument("--protocol", default="baseline", help="Label for evaluation: baseline or ahp.")
    parser.add_argument("--no-log", action="store_true", help="Don't save this run for evaluation.")
    parser.add_argument("--no-chat", action="store_true", help="Exit after the first draft.")
    args = parser.parse_args()

    agent = build_writer_agent()
    config = {
        "configurable": {"thread_id": args.thread or str(uuid.uuid4())},
        "recursion_limit": 60,
    }
    print(f"Thread: {config['configurable']['thread_id']}\n")

    resources = load_resources(args.resources)
    first = {
        "messages": [{"role": "user", "content": args.objective}],
        "resources": resources,
    }
    started = time.perf_counter()
    state = run_turn(agent, first, config)
    elapsed = round(time.perf_counter() - started, 2)

    if not args.no_log:
        run_id = log_run(
            protocol=args.protocol,
            topic=args.objective,
            research_notes=resources_to_notes(resources),
            article=article_from_state(state),
            latency_s=elapsed,
            thread_id=config["configurable"]["thread_id"],
            resources_folder=args.resources,
        )
        print(f"\n[eval] First draft saved for scoring (run {run_id}, {elapsed}s).")

    if args.no_chat:
        return

    while True:
        follow_up = input("\nYou (Enter to quit): ").strip()
        if not follow_up:
            break
        run_turn(agent, {"messages": [{"role": "user", "content": follow_up}]}, config)


if __name__ == "__main__":
    main()
