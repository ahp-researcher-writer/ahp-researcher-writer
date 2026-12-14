"""Researcher -> writer -> (gaps?) -> researcher -> writer -> report.

run_pipeline(question) does the whole loop and returns:
    {"report": "<markdown>", "research": {...first findings...},
     "extra_research": [...gap findings...], "rounds": n, "writer_state": "..."}

It raises ClarificationNeeded if the researcher needs a clarifying answer first, so
the UI can ask the user (same as before).
"""
import difflib
import json
import os
import re
import uuid

from a2a_executor import ClarificationNeeded
from research_service import run_research
import a2a_writer_client as wc
from event_log import log
import usage_tracker

MAX_ROUNDS = int(os.getenv("WRITER_MAX_ROUNDS", "2"))   # how often the writer may send us back
MAX_GAPS = int(os.getenv("WRITER_MAX_GAPS", "4"))       # gaps researched per round
MAX_EXTRA = int(os.getenv("WRITER_MAX_EXTRA", "25"))    # most new findings sent back per round
MAX_TOTAL = int(os.getenv("WRITER_MAX_FINDINGS", "40"))  # most findings sent to the writer for a follow-up

OBJECTIVE_TEMPLATE = os.getenv(
    "WRITER_OBJECTIVE_TEMPLATE",
    "Write a clear, well-structured document with citations that answers: {question}",
)

FORCE_HANDBACK = os.getenv("FORCE_HANDBACK") == "1"      # testing only, leave unset normally

STOP_TEXT = (
    "No further research is available. Write the document with the resources you "
    "already have. State clearly what could not be confirmed, and do not call "
    "request_more_research again."
)


def _noop(_msg: str) -> None:
    pass


def strip_clarification(text: str) -> str:
    """Remove the '(Clarification: ...)' note the executor adds, so the writer never sees it."""
    return re.sub(r"\s*\(Clarification.*\)\s*$", "", text, flags=re.S).strip()


def make_objective(question: str) -> str:
    """The writer needs a writing task. Keep the user's own wording if it already is one."""
    q = strip_clarification(question)
    if q.lower().startswith("write"):
        return q
    return OBJECTIVE_TEMPLATE.format(question=q)


def gap_brief(gap: str, question: str) -> str:
    return (
        f"Research ONLY this missing information: {gap}\n"
        f"Context (the document being written): {strip_clarification(question)}\n"
        "The writer already has the general background, so do not research it again.\n"
        "Prefer official documentation and primary sources.\n"
        "(Clarification: not needed, start the research.)"
    )


def is_known(f: dict, known: list) -> bool:
    """True if the writer already received this finding (same claim and URL, or a near copy)."""
    claim = f.get("claim", "").lower()
    for k in known:
        kc = k.get("claim", "").lower()
        if claim == kc or difflib.SequenceMatcher(None, claim, kc).ratio() > 0.85:
            return True
    return False


def prior_findings(history: list) -> list:
    """Findings of earlier research in this conversation (first research and any gap research)."""
    out = []
    for entry in history or []:
        ro = entry.get("research_output") or {}
        for part in [ro] + list(ro.get("extra_research") or []):
            for f in part.get("findings", []):
                if f.get("claim") and not is_known(f, out):
                    out.append(f)
    return out


def research_gaps(gaps: list, question: str, on_status=_noop, round_no: int = 1, known: list = None, run: str = "") -> dict:
    """Run one research per gap and merge the findings into one brief."""
    known = known or []
    findings, open_q, seen = [], [], set()
    for i, gap in enumerate(gaps[:MAX_GAPS], 1):
        usage_tracker.set_phase(f"round {round_no} gap {i}")
        on_status(f"Round {round_no}/{MAX_ROUNDS}: researching missing information "
                  f"({i}/{min(len(gaps), MAX_GAPS)})...")
        log(run, "Researcher", "Researcher", f"Research gap {i}/{min(len(gaps), MAX_GAPS)}: {gap}")
        try:
            out = run_research(gap_brief(gap, question))
        except ClarificationNeeded:
            open_q.append(gap)               # nobody to ask here: report it as unanswered
            continue
        except Exception as e:               # one failed gap must not lose the whole run
            log(run, "Researcher", "Researcher", f"Gap {i} failed: {' '.join(str(e).split())[:300]}", error=type(e).__name__)
            open_q.append(gap)
            continue
        new = 0
        for f in out.get("findings", []):
            key = (f.get("source_url", ""), f.get("claim", ""))
            if key not in seen and not is_known(f, known) and len(findings) < MAX_EXTRA:
                seen.add(key)
                findings.append(f)
                new += 1
        log(run, "Researcher", "Researcher", f"Gap {i} done: {new} new findings", new=new)
        caveats = [q for q in out.get("open_questions", []) if q]
        if caveats:                          # say what is actually missing, in the researcher's words
            open_q.extend(q for q in caveats if q not in open_q)
        elif not new:                        # nothing found and no explanation: report the gap itself
            open_q.append(gap)
    for gap in gaps[MAX_GAPS:]:
        open_q.append(gap)
    done = gaps[:MAX_GAPS]
    return {"objective": "Additional research for: " + "; ".join(done),
            "findings": findings, "open_questions": open_q}


def effective_question(question: str, research: dict) -> str:
    """What the user really asked. After a clarification, the real question is inside the
    clarification answer (for example "hi", then the topic), so use the research brief,
    which the researcher wrote from the whole conversation."""
    if "(Clarification" in question and research.get("objective"):
        return research["objective"]
    return question


def run_pipeline(question: str, on_status=_noop, history: list = None) -> dict:
    """Run the whole loop. Any failure is written to the event log with its reason."""
    run = uuid.uuid4().hex[:6]
    usage_tracker.set_run(run)
    try:
        return _run_pipeline(question, on_status, run, history)
    except ClarificationNeeded:
        raise                                          # not a failure: the UI asks the user
    except Exception as e:
        log(run, "Researcher", "UI", "FAILED: " + " ".join(str(e).split())[:500], error=type(e).__name__)
        raise


def _run_pipeline(question: str, on_status, run: str, history: list = None) -> dict:
    topic = question
    log(run, "UI", "Researcher", "Question: " + " ".join(question.split())[:200])

    if FORCE_HANDBACK:
        # TEST ONLY: give the writer no research, so it must hand back and we research the gaps.
        research = {"objective": question, "findings": [], "open_questions": []}
        texts = [make_objective(question)]
    else:
        on_status("Researching...")
        usage_tracker.set_phase("research")
        # may raise ClarificationNeeded; earlier research of this conversation steers a follow-up
        research = run_research(question, history) if history else run_research(question)
        topic = effective_question(question, research)
        prior = prior_findings(history)
        if prior:    # follow-up: the writer gets the earlier findings together with the new ones
            new = [f for f in research.get("findings", []) if not is_known(f, prior)]
            research = {**research, "findings": (prior + new)[:MAX_TOTAL]}
            log(run, "Researcher", "Researcher",
                f"Follow-up: {len(prior)} earlier findings + {len(new)} new, {len(research['findings'])} sent")
        log(run, "Researcher", "Researcher",
            f"Research done: {len(research.get('findings', []))} findings, "
            f"{len(research.get('open_questions', []))} open questions, "
            f"source mode {research.get('source_mode', '?')}")
        texts = [make_objective(topic), json.dumps(research, ensure_ascii=False)]

    on_status("Writing the draft...")
    log(run, "Researcher", "Writer", f"SendMessage: objective + {len(research.get('findings', []))} findings")
    task = wc.call_writer(texts)
    task_id, context_id = task["id"], task["contextId"]
    log(run, "Writer", "Researcher", f"Task {task_id[:8]} is {task['status']['state']}", state=task["status"]["state"])

    extra, rounds = [], 0
    sent = list(research.get("findings", []))      # everything the writer already has
    while task["status"]["state"] == wc.INPUT_REQUIRED:
        rounds += 1
        gaps = wc.extract_gaps(task)
        log(run, "Writer", "Researcher", f"Needs more information: {len(gaps)} gaps", gaps=gaps)

        if rounds > MAX_ROUNDS or not gaps:
            on_status("Round limit reached. Asking the writer to finish...")
            log(run, "Researcher", "Writer", "Round limit reached: write with what you have")
            task = wc.call_writer([STOP_TEXT], task_id, context_id)
            log(run, "Writer", "Researcher", f"Task is {task['status']['state']}", state=task["status"]["state"])
            if task["status"]["state"] == wc.INPUT_REQUIRED:   # still refuses: stop here
                break
            continue

        on_status(f"The writer needs more information (round {rounds}/{MAX_ROUNDS})...")
        more = research_gaps(gaps, topic, on_status, rounds, known=sent, run=run)
        sent.extend(more["findings"])
        extra.append(more)

        on_status("Writing the draft...")
        log(run, "Researcher", "Writer",
            f"Round {rounds}: {len(more['findings'])} new findings, {len(more['open_questions'])} still open")
        task = wc.call_writer([json.dumps(more, ensure_ascii=False)], task_id, context_id)
        log(run, "Writer", "Researcher", f"Task is {task['status']['state']}", state=task["status"]["state"])

    usage_tracker.set_phase("")
    state = task["status"]["state"]
    report = wc.extract_report(task)
    if state != wc.COMPLETED or not report:
        raise RuntimeError(
            f"The writer ended in state {state} without a document: {wc.status_text(task)[:500]}"
        )
    log(run, "Researcher", "UI", f"Report ready after {rounds} hand-back round(s)")
    return {"report": report, "research": research, "extra_research": extra,
            "rounds": rounds, "writer_state": state}