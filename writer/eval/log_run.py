"""
Call log_run() at the end of each researcher -> writer pipeline run to save what the
evaluator needs. One JSON object per line, appended to eval/runs.jsonl.

    from eval.log_run import log_run

    research_notes = researcher_output          # what the writer actually received
    article = writer_output
    log_run(protocol="baseline", topic=user_request,
            research_notes=research_notes, article=article)

Important: log the research notes as the *researcher produced them*, before the handoff.
Then faithfulness/coverage measure what the handoff (and the writer) did with them.
"""

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_PATH = Path(__file__).parent / "runs.jsonl"


def log_run(protocol, topic, research_notes, article, path=DEFAULT_PATH, **extra):
    """protocol: "baseline" or "ahp". research_notes: list of strings or one string.
    extra: anything else worth keeping, e.g. tokens=..., latency_s=..."""
    if isinstance(research_notes, str):
        research_notes = [research_notes]
    record = {
        "run_id": uuid.uuid4().hex[:8],
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "protocol": protocol,
        "topic": topic,
        "research_notes": [str(n) for n in research_notes],
        "article": str(article),
        **extra,
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
    return record["run_id"]
