# Writer-agent evaluation (Ragas)

Scores every researcher → writer run on three things, so the baseline handoff and AHP
can be compared with numbers:

| Score | Question it answers | Ragas metric |
|---|---|---|
| faithfulness | Is every claim in the article backed by the research notes? | `Faithfulness` |
| coverage | Did the article keep the research's key information? | `SummaryScore` (no length penalty) |
| quality | Does it answer the brief, clearly and coherently? (1–5 rubric → 0–1) | `DomainSpecificRubrics` |

## Setup

```bash
pip install "ragas>=0.4.4,<0.5" openai
export OPENAI_API_KEY=...
```

Pin the Ragas version: its API changed between 0.3 and 0.4 and will change again at 1.0,
and many tutorials online still use the old `ragas.metrics` / `SingleTurnSample` imports.
This code uses the new `ragas.metrics.collections` API.

## 1. Log runs

At the end of each pipeline run:

```python
from eval.log_run import log_run

log_run(protocol="baseline",            # or "ahp"
        topic=user_request,
        research_notes=researcher_output, # what the researcher produced, before the handoff
        article=writer_output,
        tokens=total_tokens, latency_s=elapsed)   # optional extras
```

Run the **same set of topics** (20–30) through both protocols, a few times each.

## 2. Score

```bash
python -m eval.evaluate_writer eval/runs.jsonl
```

Prints mean ± std per protocol and writes per-run scores (plus the judge's reasoning for
the quality score) to `eval/results.csv`.

## Settings

- `EVAL_JUDGE_MODEL` (default `gpt-4o-mini`) – use a different, ideally stronger, model
  than the writer so it isn't grading itself.
- `EVAL_MAX_PARALLEL` (default 4) – lower it if you hit OpenAI rate limits.

## Before trusting the numbers

Have the team score ~10 articles by hand on the same three questions and check the judge
agrees. Note in the report that an LLM judge is used and which model.
