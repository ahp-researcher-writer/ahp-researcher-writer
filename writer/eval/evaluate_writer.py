"""
Score the writer agent's articles with Ragas.

For every logged run it computes three scores (all 0-1, higher is better):

  faithfulness  - share of the article's claims that the researcher's notes support
                  (low = the writer invented things or context was lost in the handoff)
  coverage      - how much of the research's key information made it into the article
                  (low = the handoff/minimization dropped findings)
  quality       - 1-5 rubric score from a judge LLM, rescaled to 0-1
                  (does it answer the brief, is it structured, clear, coherent)

Usage:
    export OPENAI_API_KEY=...
    python eval/evaluate_writer.py eval/runs.jsonl            # writes eval/results.csv
    python eval/evaluate_writer.py eval/runs.jsonl --out my_results.csv

Each line of runs.jsonl is one pipeline run (see log_run.py):
    {"run_id": "...", "protocol": "baseline" | "ahp", "topic": "...",
     "research_notes": ["finding 1", "finding 2", ...], "article": "..."}
"""

import argparse
import asyncio
import csv
import json
import os
import statistics
from collections import defaultdict
from pathlib import Path

from dotenv import dotenv_values
from openai import AsyncOpenAI
from ragas.llms import llm_factory
from ragas.metrics.collections import DomainSpecificRubrics, Faithfulness, SummaryScore

# Use a different (ideally stronger) model than the writer, so it isn't grading itself.
JUDGE_MODEL = os.getenv("EVAL_JUDGE_MODEL", "gpt-4o-mini")
MAX_PARALLEL_RUNS = int(os.getenv("EVAL_MAX_PARALLEL", "4"))
JUDGE_MAX_TOKENS = int(os.getenv("EVAL_JUDGE_MAX_TOKENS", "8192"))

WRITER_RUBRIC = {
    "score1_description": "Does not address the topic, or is mostly incoherent.",
    "score2_description": "Touches the topic but misses the main point; poorly organized or hard to follow.",
    "score3_description": "Addresses the topic with a basic structure, but has gaps, repetition, or unclear passages.",
    "score4_description": "Clearly addresses the topic, well organized and readable, with minor issues.",
    "score5_description": "Fully addresses the topic; clear structure (intro, body, conclusion), coherent flow, "
                          "precise language, and no filler or repetition.",
}


def build_metrics():
    # Take only the API key from writer/.env, so other variables (or an old key saved
    # in Windows) can't interfere with the judge's OpenAI client.
    env_file = Path(__file__).resolve().parent.parent / ".env"
    api_key = dotenv_values(env_file).get("OPENAI_API_KEY") or os.getenv("OPENAI_API_KEY")
    client = AsyncOpenAI(api_key=api_key, base_url="https://api.openai.com/v1")
    # Ragas caps each judge reply at 1024 tokens by default. Faithfulness writes a verdict
    # for every claim in the article, which runs past that for a 400+ word article.
    llm = llm_factory(JUDGE_MODEL, client=client, max_tokens=JUDGE_MAX_TOKENS)
    return {
        "faithfulness": Faithfulness(llm=llm),
        # length_penalty is meant for short summaries; an article is allowed to be long.
        "coverage": SummaryScore(llm=llm, length_penalty=False),
        "quality": DomainSpecificRubrics(llm=llm, rubrics=WRITER_RUBRIC),
    }


async def score_run(run, metrics):
    notes, article, topic = run["research_notes"], run["article"], run["topic"]
    calls = {
        "faithfulness": metrics["faithfulness"].ascore(
            user_input=topic, response=article, retrieved_contexts=notes),
        "coverage": metrics["coverage"].ascore(
            reference_contexts=notes, response=article),
        "quality": metrics["quality"].ascore(
            user_input=topic, response=article),
    }
    results = await asyncio.gather(*calls.values(), return_exceptions=True)

    row = {"run_id": run["run_id"], "protocol": run["protocol"], "topic": topic}
    for name, res in zip(calls, results):
        if isinstance(res, Exception):
            root = res
            while root.__cause__ is not None:  # unwrap retry wrappers to the real error
                root = root.__cause__
            row[name], row[f"{name}_error"] = None, f"{type(root).__name__}: {root}"[:500]
            row["_root_exc"] = root
            continue
        value = float(res.value)
        row[name] = (value - 1) / 4 if name == "quality" else value  # rubric 1-5 -> 0-1
        if name == "quality" and res.reason:
            row["quality_reason"] = res.reason
    return row


async def score_all(runs, metrics):
    sem = asyncio.Semaphore(MAX_PARALLEL_RUNS)

    async def guarded(run):
        async with sem:
            row = await score_run(run, metrics)
            print(f"  scored {row['run_id']} ({row['protocol']})")
            return row

    return await asyncio.gather(*(guarded(r) for r in runs))


def load_runs(path):
    runs = []
    with open(path, encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            run = json.loads(line)
            missing = {"run_id", "protocol", "topic", "research_notes", "article"} - run.keys()
            if missing:
                raise ValueError(f"{path}:{line_no} is missing {sorted(missing)}")
            if isinstance(run["research_notes"], str):
                run["research_notes"] = [run["research_notes"]]
            runs.append(run)
    return runs


def write_csv(rows, out_path):
    fields = ["run_id", "protocol", "topic", "faithfulness", "coverage", "quality",
              "quality_reason", "faithfulness_error", "coverage_error", "quality_error"]
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def print_summary(rows):
    by_protocol = defaultdict(list)
    for row in rows:
        by_protocol[row["protocol"]].append(row)

    print(f"\n{'protocol':<12}{'runs':>6}{'faithfulness':>16}{'coverage':>14}{'quality':>13}")
    for protocol, group in sorted(by_protocol.items()):
        cells = []
        for metric in ("faithfulness", "coverage", "quality"):
            vals = [r[metric] for r in group if r.get(metric) is not None]
            if not vals:
                cells.append("n/a")
            elif len(vals) == 1:
                cells.append(f"{vals[0]:.2f}")
            else:
                cells.append(f"{statistics.mean(vals):.2f} ±{statistics.stdev(vals):.2f}")
        print(f"{protocol:<12}{len(group):>6}{cells[0]:>16}{cells[1]:>14}{cells[2]:>13}")

    failed = sum(1 for r in rows for m in ("faithfulness", "coverage", "quality") if r.get(m) is None)
    if failed:
        print(f"\n{failed} metric call(s) failed - see the *_error columns in the CSV.")
        first = next((r["_root_exc"] for r in rows if "_root_exc" in r), None)
        if first is not None:
            import traceback
            print("\nFirst error in full (paste this if you need help):\n")
            traceback.print_exception(first)


def main():
    parser = argparse.ArgumentParser(description="Score writer-agent runs with Ragas.")
    parser.add_argument("runs", help="path to runs.jsonl")
    parser.add_argument("--out", default="eval/results.csv", help="where to write per-run scores")
    args = parser.parse_args()

    runs = load_runs(args.runs)
    print(f"Scoring {len(runs)} runs with judge model {JUDGE_MODEL} ...")
    rows = asyncio.run(score_all(runs, build_metrics()))
    write_csv(rows, args.out)
    print_summary(rows)
    print(f"\nPer-run scores written to {args.out}")


if __name__ == "__main__":
    main()
