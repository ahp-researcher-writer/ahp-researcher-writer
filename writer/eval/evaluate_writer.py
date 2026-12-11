"""
Score the writer agent's articles with Ragas, with the judge's reasoning for every score.

For every logged run it computes three scores (all 0-1, higher is better):

  faithfulness  - share of the article's claims that the researcher's notes support
                  (low = the writer invented things or context was lost in the handoff)
  coverage      - share of questions about the research that the article can answer
                  (low = the handoff/minimization dropped findings)
  quality       - 1-5 rubric score from a judge LLM, rescaled to 0-1
                  (does it answer the brief, is it structured, clear, coherent)

and saves WHY each score came out that way:

  faithfulness  - every claim the judge found, supported or not, and the judge's reason
  coverage      - every question built from the research, and whether the article answers it
  quality       - the judge's written feedback against the rubric

Usage (from the writer folder):
    python -m eval.evaluate_writer eval/runs.jsonl                 # score only runs not scored yet
    python -m eval.evaluate_writer eval/runs.jsonl --last          # score the most recent run
    python -m eval.evaluate_writer eval/runs.jsonl --run-id 34a104de [more ids]
    python -m eval.evaluate_writer eval/runs.jsonl --all           # rescore everything
                                                                   # (e.g. after changing the judge or rubric)

Outputs:
    eval/scores.jsonl         every scoring, with full reasoning (append-only; latest per run wins)
    eval/results.csv          one row per run: scores + short reasons, for Excel
    eval/reports/<run_id>.md  readable report per run: each claim, each question, the feedback

Each line of runs.jsonl is one pipeline run (see log_run.py):
    {"run_id": "...", "protocol": "baseline" | "ahp", "topic": "...",
     "research_notes": ["finding 1", "finding 2", ...], "article": "..."}
"""

import argparse
import asyncio
import csv
import json
import math
import os
import statistics
import traceback
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

# Ragas sends anonymous usage statistics by default; switch that off before importing it.
os.environ.setdefault("RAGAS_DO_NOT_TRACK", "true")

from dotenv import dotenv_values  # noqa: E402
from openai import AsyncOpenAI  # noqa: E402
from ragas.llms import llm_factory  # noqa: E402
from ragas.metrics.collections import DomainSpecificRubrics, Faithfulness, SummaryScore  # noqa: E402

# Use a different (ideally stronger) model than the writer, so it isn't grading itself.
JUDGE_MODEL = os.getenv("EVAL_JUDGE_MODEL", "gpt-6-sol")
MAX_PARALLEL_RUNS = int(os.getenv("EVAL_MAX_PARALLEL", "4"))
JUDGE_MAX_TOKENS = int(os.getenv("EVAL_JUDGE_MAX_TOKENS", "8192"))

EVAL_DIR = Path(__file__).resolve().parent
SCORES_PATH = EVAL_DIR / "scores.jsonl"
REPORTS_DIR = EVAL_DIR / "reports"
METRICS = ("faithfulness", "coverage", "quality")

WRITER_RUBRIC = {
    "score1_description": "Does not address the topic, or is mostly incoherent.",
    "score2_description": "Touches the topic but misses the main point; poorly organized or hard to follow.",
    "score3_description": "Addresses the topic with a basic structure, but has gaps, repetition, or unclear passages.",
    "score4_description": "Clearly addresses the topic, well organized and readable, with minor issues.",
    "score5_description": "Fully addresses the topic; clear structure (intro, body, conclusion), coherent flow, "
                          "precise language, and no filler or repetition.",
}


# --------------------------------------------------------------------------- metrics
def build_metrics():
    # Take only the API key from writer/.env, so other variables (or an old key saved
    # in Windows) can't interfere with the judge's OpenAI client.
    env_file = EVAL_DIR.parent / ".env"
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


# Ragas' Faithfulness and SummaryScore return only a number, so these two functions run the
# same steps as their ascore() methods (ragas 0.4.4) and keep each step's output as the
# reasoning. The score is computed by Ragas' own code, so it is identical to ascore().

async def faithfulness_with_reasons(metric, topic, article, notes):
    statements = await metric._create_statements(topic, article)
    if not statements:
        return None, {"claims": [], "summary": "The judge found no claims in the article."}
    verdicts = await metric._create_verdicts(statements, "\n".join(notes))
    score = metric._compute_score(verdicts)
    claims = [{"claim": v.statement, "supported": bool(v.verdict), "reason": v.reason}
              for v in verdicts.statements]
    supported = sum(c["supported"] for c in claims)
    unsupported = [c["claim"] for c in claims if not c["supported"]]
    summary = f"{supported} of {len(claims)} claims are supported by the research."
    if unsupported:
        summary += " Not supported: " + " | ".join(unsupported)
    return score, {"claims": claims, "summary": summary}


async def coverage_with_reasons(metric, article, notes):
    text = "\n".join(notes)
    keyphrases = await metric._extract_keyphrases(text) or []
    questions = await metric._generate_questions(text, keyphrases)
    if not questions:
        raise ValueError("The judge could not build any questions from the research notes.")
    answers = await metric._generate_answers(article, questions)
    if not answers:
        raise ValueError("The judge returned no answers for the coverage questions.")
    score = metric._compute_qa_score(answers)
    checked = [{"question": q, "answered": a.strip() == "1"} for q, a in zip(questions, answers)]
    answered = sum(c["answered"] for c in checked)
    missed = [c["question"] for c in checked if not c["answered"]]
    summary = f"The article answers {answered} of {len(checked)} questions built from the research."
    if missed:
        summary += " Not answered: " + " | ".join(missed)
    if len(questions) != len(answers):
        summary += f" (Note: judge gave {len(answers)} answers for {len(questions)} questions.)"
    return score, {"keyphrases": keyphrases, "questions": checked, "summary": summary}


async def quality_with_reasons(metric, topic, article):
    result = await metric.ascore(user_input=topic, response=article)
    rubric_score = float(result.value)
    feedback = result.reason or ""
    summary = f"Rubric score {rubric_score:g}/5. {feedback}".strip()
    return (rubric_score - 1) / 4, {"rubric_score": rubric_score, "feedback": feedback, "summary": summary}


# --------------------------------------------------------------------------- scoring
def _clean(value):
    """NaN (e.g. an article with no claims) is stored as None so it is never averaged in."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    return float(value)


async def score_run(run, metrics):
    notes, article, topic = run["research_notes"], run["article"], run["topic"]
    calls = {
        "faithfulness": faithfulness_with_reasons(metrics["faithfulness"], topic, article, notes),
        "coverage": coverage_with_reasons(metrics["coverage"], article, notes),
        "quality": quality_with_reasons(metrics["quality"], topic, article),
    }
    results = await asyncio.gather(*calls.values(), return_exceptions=True)

    record = {
        "run_id": run["run_id"], "protocol": run["protocol"], "topic": topic,
        "judge_model": JUDGE_MODEL,
        "scored_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "scores": {}, "reasons": {}, "errors": {},
    }
    for name, res in zip(calls, results):
        if isinstance(res, Exception):
            root = res
            while root.__cause__ is not None:  # unwrap retry wrappers to the real error
                root = root.__cause__
            record["scores"][name] = None
            record["errors"][name] = f"{type(root).__name__}: {root}"[:500]
            record.setdefault("_root_exc", root)
            continue
        score, reasons = res
        record["scores"][name] = _clean(score)
        record["reasons"][name] = reasons
    return record


async def score_all(runs, metrics):
    sem = asyncio.Semaphore(MAX_PARALLEL_RUNS)

    async def guarded(run):
        async with sem:
            record = await score_run(run, metrics)
            print_run(record)
            return record

    return await asyncio.gather(*(guarded(r) for r in runs))


# --------------------------------------------------------------------------- files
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


def load_scores():
    """Latest scoring per run_id (scores.jsonl is append-only)."""
    latest = {}
    if SCORES_PATH.exists():
        with open(SCORES_PATH, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    record = json.loads(line)
                    latest[record["run_id"]] = record
    return latest


def save_scores(records):
    with open(SCORES_PATH, "a", encoding="utf-8") as f:
        for record in records:
            clean = {k: v for k, v in record.items() if not k.startswith("_")}
            f.write(json.dumps(clean, ensure_ascii=False) + "\n")


def write_csv(latest, out_path):
    fields = ["run_id", "protocol", "topic", "judge_model", "scored_at",
              "faithfulness", "faithfulness_reason", "coverage", "coverage_reason",
              "quality", "quality_reason", "errors"]
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="", encoding="utf-8-sig") as f:  # -sig: Excel shows ± correctly
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for r in latest.values():
            row = {k: r.get(k) for k in ("run_id", "protocol", "topic", "judge_model", "scored_at")}
            for m in METRICS:
                row[m] = r["scores"].get(m)
                row[f"{m}_reason"] = r["reasons"].get(m, {}).get("summary", "")
            row["errors"] = " | ".join(f"{k}: {v}" for k, v in r.get("errors", {}).items())
            writer.writerow(row)


def fmt(value):
    return "n/a" if value is None else f"{value:.2f}"


def write_report(record):
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    s, why, errors = record["scores"], record["reasons"], record.get("errors", {})
    lines = [
        f"# Run {record['run_id']} ({record['protocol']})",
        "",
        f"- Topic: {record['topic']}",
        f"- Judge: {record['judge_model']}, scored {record['scored_at']}",
        f"- Faithfulness {fmt(s.get('faithfulness'))} · Coverage {fmt(s.get('coverage'))} · "
        f"Quality {fmt(s.get('quality'))}",
        "",
        f"## Faithfulness: {fmt(s.get('faithfulness'))}",
        "",
    ]
    if "faithfulness" in errors:
        lines.append(f"Failed: {errors['faithfulness']}")
    else:
        f = why.get("faithfulness", {})
        lines.append(f.get("summary", "").split(" Not supported:")[0])
        lines.append("")
        for c in f.get("claims", []):
            mark = "SUPPORTED" if c["supported"] else "NOT SUPPORTED"
            lines += [f"- **{mark}**: {c['claim']}", f"  - Why: {c['reason']}"]
    lines += ["", f"## Coverage: {fmt(s.get('coverage'))}", ""]
    if "coverage" in errors:
        lines.append(f"Failed: {errors['coverage']}")
    else:
        c = why.get("coverage", {})
        lines.append(c.get("summary", "").split(" Not answered:")[0])
        if c.get("keyphrases"):
            lines += ["", "Key phrases the judge took from the research: " + ", ".join(c["keyphrases"])]
        lines.append("")
        for q in c.get("questions", []):
            mark = "ANSWERED" if q["answered"] else "NOT ANSWERED"
            lines.append(f"- **{mark}**: {q['question']}")
    lines += ["", f"## Quality: {fmt(s.get('quality'))}", ""]
    if "quality" in errors:
        lines.append(f"Failed: {errors['quality']}")
    else:
        q = why.get("quality", {})
        lines += [f"Rubric score: {q.get('rubric_score', 0):g} / 5 (rescaled to 0-1 above)", "",
                  q.get("feedback", "")]
    path = REPORTS_DIR / f"{record['run_id']}.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


# --------------------------------------------------------------------------- output
def print_run(record):
    s, why = record["scores"], record["reasons"]
    print(f"\nRun {record['run_id']} ({record['protocol']})")
    for m in METRICS:
        reason = why.get(m, {}).get("summary") or record["errors"].get(m, "")
        if len(reason) > 160:
            reason = reason[:157] + "..."
        print(f"  {m:<13}{fmt(s.get(m)):>5}  {reason}")


def print_summary(latest):
    by_protocol = defaultdict(list)
    for r in latest.values():
        by_protocol[r["protocol"]].append(r)

    print(f"\nAll scored runs so far\n{'protocol':<12}{'runs':>6}{'faithfulness':>16}{'coverage':>14}{'quality':>13}")
    for protocol, group in sorted(by_protocol.items()):
        cells = []
        for m in METRICS:
            vals = [r["scores"].get(m) for r in group if r["scores"].get(m) is not None]
            if not vals:
                cells.append("n/a")
            elif len(vals) == 1:
                cells.append(f"{vals[0]:.2f}")
            else:
                cells.append(f"{statistics.mean(vals):.2f} ±{statistics.stdev(vals):.2f}")
        print(f"{protocol:<12}{len(group):>6}{cells[0]:>16}{cells[1]:>14}{cells[2]:>13}")

    judges = {r["judge_model"] for r in latest.values()}
    if len(judges) > 1:
        print(f"\nWarning: these runs were scored by different judges ({', '.join(sorted(judges))}). "
              "Rescore with --all before comparing them.")


# --------------------------------------------------------------------------- main
def pick_runs(runs, latest, args):
    if args.all:
        return runs
    if args.last:
        return runs[-1:]
    if args.run_id:
        wanted = set(args.run_id)
        chosen = [r for r in runs if r["run_id"] in wanted]
        unknown = wanted - {r["run_id"] for r in chosen}
        if unknown:
            print(f"Not found in {args.runs}: {', '.join(sorted(unknown))}")
        return chosen
    # Default: runs never scored, plus runs whose last scoring had a failed metric.
    return [r for r in runs if r["run_id"] not in latest or latest[r["run_id"]].get("errors")]


def main():
    parser = argparse.ArgumentParser(description="Score writer-agent runs with Ragas.")
    parser.add_argument("runs", help="path to runs.jsonl")
    parser.add_argument("--out", default=str(EVAL_DIR / "results.csv"), help="per-run scores for Excel")
    which = parser.add_mutually_exclusive_group()
    which.add_argument("--run-id", nargs="+", help="score these runs (even if already scored)")
    which.add_argument("--last", action="store_true", help="score only the most recent run")
    which.add_argument("--all", action="store_true", help="rescore every run")
    args = parser.parse_args()

    runs = load_runs(args.runs)
    latest = load_scores()
    todo = pick_runs(runs, latest, args)

    if not todo:
        print("Nothing new to score. Use --last, --run-id or --all to rescore.")
    else:
        print(f"Scoring {len(todo)} run(s) with judge model {JUDGE_MODEL} ...")
        records = asyncio.run(score_all(todo, build_metrics()))
        save_scores(records)
        for record in records:
            latest[record["run_id"]] = record
            write_report(record)
        print(f"\nFull reasoning per run: {REPORTS_DIR}{os.sep}<run_id>.md")

        failed = [r for r in records if r.get("errors")]
        if failed:
            print(f"\n{len(failed)} run(s) had a failed metric; they will be retried next time.")
            root = failed[0].get("_root_exc")
            if root is not None:
                print("\nFirst error in full (paste this if you need help):\n")
                traceback.print_exception(root)

    if latest:
        write_csv(latest, args.out)
        print_summary(latest)
        print(f"\nPer-run scores and reasons: {args.out}")


if __name__ == "__main__":
    main()