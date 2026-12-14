"""Evaluation for the researcher agent.

Works on whatever you have:
  --file  outputs/research_output.json   a saved artifact (what a2a_chat.py writes)
  --a2a                                  call the running A2A researcher, evaluate its artifact
  --run                                  run the full local agent (also gives raw_notes + report)
Extras:
  --report outputs/research_report.md    also evaluate an existing report (with --file)
  --write                                with --a2a: write a report locally from the artifact, evaluate it too
  --answer "text"                        with --a2a: answer the agent's clarifying question on the same task
  --no-llm                               skip LLM judges (programmatic checks only)
  --verify N                             claim verification: fetch the cited pages of N sampled findings,
                                         check each claim against its page (LLM verdict, lexical if --no-llm)
  --config my_query.json                 optional: {"query": "...", "criteria": [...], "preferred_domains": [...]}
                                         Without "criteria", they are derived automatically from the query (LLM),
                                         so the brief check works for any query. preferred_domains is optional.

What is checked
  schema    artifact matches the Finding/ResearchOutput contract
  findings  URLs present/valid/grounded, source diversity, preferred sources,
            signs the regex fallback parser failed or truncated claims
  brief     (LLM) criteria captured? unwarranted assumptions?   [brief = artifact "objective"]
  claims    (--verify) does the cited page actually support the claim?
  report    (LLM) coverage + faithfulness; (code) no invented URLs
  a2a       final task state, time, polls, artifact size

Env: OPENAI_API_KEY (the judge uses OpenAI), JUDGE_MODEL (default gpt-6-luna),
     PUBLIC_URL + A2A_API_KEY for --a2a (same as a2a_chat.py).
"""
import argparse
from html.parser import HTMLParser
import json
import os
import re
import time
import uuid
from typing import List, Literal, Optional
from urllib.parse import urlparse

from dotenv import load_dotenv
from pydantic import BaseModel, Field, ValidationError

from source_policy import SCHOLARLY_DOMAINS
from prompt import (
    BRIEF_CRITERIA_PROMPT, BRIEF_HALLUCINATION_PROMPT,
    REPORT_COVERAGE_PROMPT, FAITHFULNESS_PROMPT, CLAIM_VERIFY_PROMPT, CRITERIA_EXTRACT_PROMPT,
)

load_dotenv()


# ===== CONTRACT (keep in sync with research_agent.py; copied so evaluation needs no API keys to import) =====

class Finding(BaseModel):
    claim: str
    source_url: str
    source_title: str
    note: str = ""


class ResearchOutput(BaseModel):
    objective: str
    findings: List[Finding]
    open_questions: List[str] = Field(default_factory=list)
    source_mode: str = "general"


def format_findings(out: dict) -> str:
    lines = []
    for i, f in enumerate(out["findings"], 1):
        src = f["source_title"] or "unknown source"
        if f["source_url"]:
            src += f" ({f['source_url']})"
        lines.append(f"[{i}] {f['claim']}\n    Source: {src}")
        if f.get("note"):
            lines.append(f"    Researcher note: {f['note']}")
    if out.get("open_questions"):
        lines.append("\nOPEN QUESTIONS:")
        lines += [f"- {q}" for q in out["open_questions"]]
    return "\n".join(lines)


# ===== JUDGE =====

class CriterionEvaluation(BaseModel):
    reasoning: str = Field(description="Evidence from the text for the judgment.")
    is_captured: bool = Field(description="True if the criterion is adequately represented.")


class NoAssumptionsEvaluation(BaseModel):
    reasoning: str = Field(description="Which details (if any) were not in the user's request.")
    no_assumptions: bool = Field(description="True (pass) if the brief adds no unwarranted assumptions.")


class CriteriaList(BaseModel):
    criteria: List[str] = Field(description="Short, checkable requirements the user stated. Nothing the user did not say.")


class FaithfulnessEvaluation(BaseModel):
    unsupported_claims: List[str] = Field(default_factory=list, description="Claims in the report not supported by the findings.")
    misattributed_claims: List[str] = Field(default_factory=list, description="Claims cited to a source that does not say that.")
    faithful: bool = Field(description="True if no material unsupported or misattributed claims.")


_judge_model = None


def _text_of(content) -> str:
    """Plain text from a message's content (str, or a list of blocks)."""
    if isinstance(content, str):
        return content
    parts = []
    for block in content or []:
        if isinstance(block, str):
            parts.append(block)
        elif isinstance(block, dict) and block.get("type") in ("text", "output_text"):
            parts.append(block.get("text", ""))
    return "".join(parts)


def _judge(schema, prompt: str):
    """Call the OpenAI judge. Retries, then falls back to plain-JSON parsing.
    Returns None only if both fail, so one bad call never crashes the eval."""
    global _judge_model
    from langchain_core.messages import HumanMessage
    messages = [HumanMessage(content=prompt)]

    if _judge_model is None:
        try:
            from langchain.chat_models import init_chat_model
            _judge_model = init_chat_model(
                model=os.getenv("JUDGE_MODEL", "gpt-6-luna"),
                model_provider="openai",
                api_key=os.getenv("OPENAI_API_KEY"),
                max_retries=3,
                timeout=120,
            )
        except Exception as e:
            print(f"Judge model could not be created: {e}")
            return None

    # 1) structured output, with a few retries (covers rate limits and transient errors)
    last_err = None
    for attempt in range(3):
        try:
            return _judge_model.with_structured_output(schema).invoke(messages)
        except Exception as e:
            last_err = e
            time.sleep(2 * (attempt + 1))

    # 2) fallback: ask for plain JSON and validate it ourselves
    try:
        fields = json.dumps(schema.model_json_schema().get("properties", {}))
        resp = _judge_model.invoke([HumanMessage(
            content=prompt + "\n\nReply with ONLY a JSON object with these fields (no markdown): " + fields)])
        m = re.search(r"\{.*\}", _text_of(resp.content), re.S)
        return schema.model_validate_json(m.group(0))
    except Exception as e2:
        print(f"Judge call failed ({schema.__name__}).\n"
              f"  structured: {str(last_err)[:300]}\n  json fallback: {str(e2)[:300]}")
        return None


LOW_QUALITY_DOMAINS = ["facebook.com", "instagram.com", "quora.com", "youtube.com", "youtu.be", "reddit.com",
                       "tiktok.com", "x.com", "twitter.com", "pinterest.com", "github.com", "wikiwand.com"]


def _in(d: str, domains) -> bool:
    return any(d == p.lstrip(".") or d.endswith(p if p.startswith(".") else "." + p) for p in domains)


def _domain(url: str) -> str:
    return urlparse(url).netloc.lower().removeprefix("www.")


# ===== 1. SCHEMA =====

def check_schema(data) -> dict:
    try:
        ResearchOutput.model_validate(data)
        return {"valid": True, "error": ""}
    except (ValidationError, TypeError) as e:
        return {"valid": False, "error": str(e)[:300]}


# ===== 2. FINDINGS (no LLM) =====

def evaluate_findings(out: dict, raw_notes: Optional[List[str]] = None,
                      preferred_domains: Optional[List[str]] = None) -> dict:
    findings = out.get("findings", [])
    n = len(findings)
    with_url = [f for f in findings if f.get("source_url")]
    valid_url = [f for f in with_url if urlparse(f["source_url"]).scheme in ("http", "https")
                 and urlparse(f["source_url"]).netloc]
    domains = [_domain(f["source_url"]) for f in valid_url]
    claims = [f.get("claim", "") for f in findings]

    res = {
        "num_findings": n,
        "source_mode": out.get("source_mode"),
        "empty_findings": all(not c.strip() for c in claims),  # artifact "completed" but holds nothing
        "url_coverage": len(with_url) / n if n else None,
        "url_well_formed": len(valid_url) / len(with_url) if with_url else None,
        "unique_sources": len({f["source_url"] for f in valid_url}),
        "unique_domains": len(set(domains)),
        "findings_with_caveats": sum(1 for f in findings if f.get("note")),
        "open_questions": out.get("open_questions", []),
        # symptoms of the regex fallback in structure_findings going wrong
        "parse_fallback_suspected": n <= 1 and not with_url,
        "truncated_claims": sum(1 for c in claims if len(c) >= 1190),
        "duplicate_claims": n - len(set(c.strip() for c in claims)),
        "avg_claim_chars": round(sum(map(len, claims)) / n) if n else None,
        "stray_citation_markers": sum(1 for c in claims if re.search(r"\[\d+\]", c)),
        "short_claims": sum(1 for c in claims if len(c.strip()) < 25),
        "low_quality_share": (sum(_in(d, LOW_QUALITY_DOMAINS) for d in domains) / len(domains))
        if domains and out.get("source_mode") != "open" else None,  # social media is expected in open mode
        "scholarly_domain_share": (sum(_in(d, SCHOLARLY_DOMAINS) for d in domains) / len(domains)) if domains else None,
        "wikipedia_share": (sum(_in(d, ["wikipedia.org"]) for d in domains) / len(domains)) if domains else None,
    }
    if domains:  # which sites supplied the findings (domain -> number of findings)
        from collections import Counter
        res["top_domains"] = dict(Counter(domains).most_common(10))
        res["top_domain_share"] = round(max(Counter(domains).values()) / len(domains), 2)  # 1.0 = one site supplies everything
        urls = [f["source_url"] for f in valid_url]
        res["top_source_share"] = round(max(Counter(urls).values()) / len(urls), 2)       # same, per page
        res["concentrated"] = res["top_domain_share"] > 0.5  # most findings come from a single site
    if preferred_domains and domains:
        pref = [d for d in domains if _in(d, preferred_domains)]
        res["preferred_source_share"] = len(pref) / len(domains)
    if raw_notes is not None:  # only available locally; the A2A artifact does not carry it
        raw = "\n".join(raw_notes)
        res["url_grounding"] = (sum(f["source_url"] in raw for f in with_url) / len(with_url)) if with_url else None
    return res


# ===== 3. BRIEF (LLM) =====

def evaluate_brief_criteria(brief: str, criteria: List[str]) -> dict:
    results = []
    for c in criteria:
        ev = _judge(CriterionEvaluation, BRIEF_CRITERIA_PROMPT.format(criterion=c, research_brief=brief))
        results.append({"criterion": c, "captured": ev.is_captured if ev else None,
                        "reasoning": ev.reasoning if ev else "judge failed"})
    scored = [r for r in results if r["captured"] is not None]
    return {"score": sum(r["captured"] for r in scored) / len(scored) if scored else None, "details": results}


def evaluate_brief_hallucination(brief: str, criteria: List[str]) -> dict:
    ev = _judge(NoAssumptionsEvaluation,
                BRIEF_HALLUCINATION_PROMPT.format(research_brief=brief, success_criteria="\n".join(criteria)))
    return {"passed": ev.no_assumptions if ev else None, "reasoning": ev.reasoning if ev else "judge failed"}


# ===== 4. REPORT =====

def evaluate_report_coverage(report: str, items: List[str]) -> dict:
    results = []
    for item in items:
        ev = _judge(CriterionEvaluation, REPORT_COVERAGE_PROMPT.format(criterion=item, report=report))
        results.append({"item": item, "covered": ev.is_captured if ev else None,
                        "reasoning": ev.reasoning if ev else "judge failed"})
    scored = [r for r in results if r["covered"] is not None]
    return {"score": sum(r["covered"] for r in scored) / len(scored) if scored else None, "details": results}


def evaluate_faithfulness(report: str, out: dict) -> dict:
    ev = _judge(FaithfulnessEvaluation, FAITHFULNESS_PROMPT.format(findings=format_findings(out), report=report))
    return ev.model_dump() if ev else {"faithful": None, "unsupported_claims": [], "misattributed_claims": []}


def evaluate_report_citations(report: str, out: dict) -> dict:
    known = {f["source_url"] for f in out.get("findings", []) if f.get("source_url")}
    cited = {u.rstrip(".,;") for u in re.findall(r"https?://[^\s)\]>]+", report)}
    return {
        "urls_in_report": len(cited),
        "invented_urls": sorted(u for u in cited if u not in known),  # should be empty
        "has_sources_section": bool(re.search(r"^#+\s*Sources", report, re.M | re.I)),
        "report_words": len(report.split()),
    }


# ===== 4b. CLAIM VERIFICATION: does the cited page actually say it? =====

class ClaimVerdict(BaseModel):
    reasoning: str = Field(description="Which passage supports or contradicts the claim.")
    verdict: Literal["supported", "partially_supported", "not_supported"]


_STOP = set("that this with from have were been their which there about would also into than they them these those "
            "such more most some other over only both each very".split())
_page_cache: dict = {}


class _TextExtractor(HTMLParser):
    def __init__(self):
        super().__init__()
        self.parts, self._skip = [], 0

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style", "noscript", "svg"):
            self._skip += 1

    def handle_endtag(self, tag):
        if tag in ("script", "style", "noscript", "svg") and self._skip:
            self._skip -= 1

    def handle_data(self, data):
        if not self._skip:
            self.parts.append(data)


def fetch_page_text(url: str, timeout: float = 20.0) -> Optional[str]:
    """Download a page (HTML or PDF) and return plain text; None if unreachable."""
    if url in _page_cache:
        return _page_cache[url]
    text = None
    try:
        import httpx, io
        r = httpx.get(url, timeout=timeout, follow_redirects=True, headers={
            "User-Agent": "research-eval/0.1 (student project; contact: you@example.com)",
            "Accept": "text/html,application/pdf;q=0.9,*/*;q=0.8",
        })
        ctype = r.headers.get("content-type", "").lower()
        if r.status_code != 200:
            print(f"fetch {r.status_code}: {url}")
        elif "pdf" in ctype or url.lower().endswith(".pdf"):
            from pypdf import PdfReader
            reader = PdfReader(io.BytesIO(r.content))
            raw = " ".join((p.extract_text() or "") for p in reader.pages[:40])
            text = re.sub(r"\s+", " ", raw).strip()[:600_000] or None
        elif "html" in ctype or "text" in ctype:
            p = _TextExtractor()
            p.feed(r.text[:3_000_000])
            text = re.sub(r"\s+", " ", " ".join(p.parts)).strip()[:600_000] or None
    except Exception as e:
        print(f"fetch failed: {url} ({str(e)[:80]})")
        text = None
    _page_cache[url] = text
    return text


def _numbers(s: str) -> set:
    return {n.replace(",", "") for n in re.findall(r"\d[\d,]*\.?\d*", s)}


def _words(s: str) -> set:
    return {w for w in re.findall(r"[a-z]{4,}", s.lower()) if w not in _STOP}


def best_passages(text: str, claim: str, k: int = 4, max_chars: int = 2500) -> str:
    """Keyword retrieval: the sentences of the page that overlap most with the claim (plus neighbours)."""
    claim_tokens = _words(claim) | _numbers(claim)
    sents = re.split(r"(?<=[.!?])\s+", text)
    scored = sorted(range(len(sents)),
                    key=lambda i: -len(claim_tokens & (_words(sents[i]) | _numbers(sents[i]))))[:k]
    keep = sorted({j for i in scored for j in (i - 1, i, i + 1) if 0 <= j < len(sents)})
    return " ".join(sents[j] for j in keep)[:max_chars]


def lexical_verdict(text: str, claim: str) -> dict:
    """Cheap heuristic (no LLM): how many of the claim's words and numbers occur on the page."""
    cw, cn = _words(claim), _numbers(claim)
    pw, pn = _words(text), _numbers(text)
    cov = len(cw & pw) / len(cw) if cw else 1.0
    nums_ok = cn <= pn
    verdict = ("supported" if nums_ok and cov >= 0.7 else
               "partially_supported" if cov >= 0.45 else "not_supported")
    return {"verdict": verdict, "word_coverage": round(cov, 2), "numbers_found": nums_ok}


def verify_claims(out: dict, n: int = 15, use_llm: bool = True, seed: int = 0) -> dict:
    """Sample n findings, fetch each cited page, and check the claim against it."""
    import random
    from concurrent.futures import ThreadPoolExecutor
    cands = [f for f in out.get("findings", []) if f.get("source_url") and f.get("claim", "").strip()]
    random.Random(seed).shuffle(cands)
    sample = cands[:n]
    with ThreadPoolExecutor(max_workers=5) as ex:  # fetch pages in parallel
        pages = dict(zip([f["source_url"] for f in sample], ex.map(lambda f: fetch_page_text(f["source_url"]), sample)))

    details = []
    for f in sample:
        claim, url, text = f["claim"], f["source_url"], pages[f["source_url"]]
        row = {"claim": claim[:160], "url": url}
        if not text:
            row.update(verdict="unreachable", method="fetch")
        else:
            lex = lexical_verdict(text, claim)
            row.update(method="lexical", **lex)
            if use_llm:
                ev = _judge(ClaimVerdict, CLAIM_VERIFY_PROMPT.format(claim=claim, passages=best_passages(text, claim)))
                if ev:
                    row.update(verdict=ev.verdict, method="llm", reasoning=ev.reasoning)
        details.append(row)

    count = lambda v: sum(1 for d in details if d["verdict"] == v)
    reachable = len(details) - count("unreachable")
    return {
        "checked": len(details),
        "unreachable": count("unreachable"),
        "supported": count("supported"),
        "partially_supported": count("partially_supported"),
        "not_supported": count("not_supported"),
        "supported_rate": round(count("supported") / reachable, 2) if reachable else None,
        "supported_or_partial_rate": round((count("supported") + count("partially_supported")) / reachable, 2) if reachable else None,
        "details": details,
    }


# ===== 5. COMBINED =====

def evaluate_output(out: dict, criteria: Optional[List[str]], report: Optional[str] = None,
                    raw_notes: Optional[List[str]] = None, preferred_domains: Optional[List[str]] = None,
                    required_items: Optional[List[str]] = None, use_llm: bool = True,
                    verify_n: int = 0) -> dict:
    """Evaluate a researcher artifact (dict with objective/findings/open_questions)."""
    res = {"schema": check_schema(out)}
    if not res["schema"]["valid"]:
        return res
    res["findings"] = evaluate_findings(out, raw_notes, preferred_domains)
    if verify_n:
        res["claim_verification"] = verify_claims(out, verify_n, use_llm)
    if use_llm and criteria:
        res["brief"] = {
            "criteria": evaluate_brief_criteria(out["objective"], criteria),
            "hallucination": evaluate_brief_hallucination(out["objective"], criteria),
        }
    if report:
        res["report"] = {"citations": evaluate_report_citations(report, out)}
        if use_llm and (required_items or criteria):
            res["report"]["coverage"] = evaluate_report_coverage(report, required_items or criteria)
            res["report"]["faithfulness"] = evaluate_faithfulness(report, out)
    return res


# ===== 6. SOURCES OF THE ARTIFACT =====

def fetch_via_a2a(query: str, answers: Optional[List[str]] = None, poll_s: int = 5, max_wait_s: int = 1800) -> dict:
    """Same wire protocol as a2a_chat.py: SendMessage(returnImmediately) + GetTask polling.
    If the agent asks a clarifying question (INPUT_REQUIRED), the next item of `answers` is sent on the same task."""
    import httpx
    url = os.getenv("PUBLIC_URL", "http://127.0.0.1:9999").rstrip("/") + "/"
    key = os.getenv("A2A_API_KEY", "").split(",")[0].strip()
    headers = {"Content-Type": "application/json", "A2A-Version": "1.0", "ngrok-skip-browser-warning": "true"}
    if key:
        headers["x-api-key"] = key

    def rpc(http, method, params):
        r = http.post(url, headers=headers, json={"jsonrpc": "2.0", "id": str(uuid.uuid4()),
                                                  "method": method, "params": params})
        r.raise_for_status()
        body = r.json()
        if "error" in body:
            raise RuntimeError(body["error"])
        return body["result"]

    t0, polls, used = time.time(), 0, 0
    answers = list(answers or [])
    with httpx.Client(timeout=httpx.Timeout(60.0)) as http:
        task = rpc(http, "SendMessage", {
            "message": {"messageId": str(uuid.uuid4()), "role": "ROLE_USER", "parts": [{"text": query}]},
            "configuration": {"returnImmediately": True},
        })["task"]
        while True:
            while task["status"]["state"] in {"TASK_STATE_SUBMITTED", "TASK_STATE_WORKING"}:
                if time.time() - t0 > max_wait_s:
                    raise TimeoutError("task did not finish")
                time.sleep(poll_s)
                polls += 1
                try:
                    task = rpc(http, "GetTask", {"id": task["id"]})
                    task = task.get("task", task)
                except Exception as e:  # transient tunnel hiccup
                    print(f"poll failed, retrying: {str(e)[:100]}")
            if task["status"]["state"] == "TASK_STATE_INPUT_REQUIRED" and answers:
                reply = answers.pop(0)
                used += 1
                print(f"Agent asked a question; answering: {reply[:80]}")
                task = rpc(http, "SendMessage", {
                    "message": {"messageId": str(uuid.uuid4()), "role": "ROLE_USER", "parts": [{"text": reply}],
                                "taskId": task["id"], "contextId": task["contextId"]},
                    "configuration": {"returnImmediately": True},
                })["task"]
                continue
            break

    state = task["status"]["state"]
    msg = task["status"].get("message") or {}
    status_text = "\n".join(p.get("text", "") for p in msg.get("parts", []))
    out, size = None, 0
    for art in task.get("artifacts", []):
        for part in art.get("parts", []):
            if part.get("text"):
                size += len(part["text"].encode())
                try:
                    out = json.loads(part["text"])
                except json.JSONDecodeError:
                    pass
            elif part.get("data") is not None:
                out = part["data"]
    return {"state": state, "elapsed_s": round(time.time() - t0, 1), "polls": polls,
            "artifact_bytes": size, "status_text": status_text, "output": out, "clarifications": used}


def run_local(query: str) -> dict:
    from langchain_core.messages import HumanMessage
    from research_agent import agent
    return agent.invoke({"messages": [HumanMessage(content=query)]})


def write_report(out: dict) -> str:
    from research_agent import final_report_generation
    return final_report_generation({"research_brief": out["objective"], "research_output": out})["final_report"]


# ===== EXAMPLE QUERY (from run.py) =====

QUERY = (
    "Provide a factual overview of the main branches of Islam (Sunni, Shia, Ibadi). "
    "For each branch, cover: historical origins and the key events behind the split, "
    "core theological and legal differences (including major schools of jurisprudence), "
    "approximate global population share, and main geographic distribution. "
    "Use scholarly or authoritative sources (academic publications, Pew Research, "
    "encyclopedias) and present the branches neutrally without favoring any."
)
CRITERIA = [
    "Covers three branches: Sunni, Shia, Ibadi",
    "Covers historical origins and the key events behind the split for each branch",
    "Covers core theological and legal differences, including major schools of jurisprudence",
    "Gives approximate global population share for each branch",
    "Gives main geographic distribution for each branch",
    "Uses scholarly or authoritative sources (academic publications, Pew Research, encyclopedias)",
    "Presents the branches neutrally without favoring any",
]
PREFERRED_DOMAINS = ["pewresearch.org", "britannica.com", "oxfordreference.com", "oxfordbibliographies.com",
                     "iep.utm.edu", ".edu", "jstor.org"]


def derive_criteria(request: str) -> Optional[List[str]]:
    """Turn any user request into a checklist of what it explicitly asks for (works for every query)."""
    ev = _judge(CriteriaList, CRITERIA_EXTRACT_PROMPT.format(request=request))
    items = [c.strip() for c in (ev.criteria if ev else []) if c.strip()]
    return items[:12] or None


def resolve_criteria(cfg: dict, query_given: Optional[str], answers: List[str], is_file: bool, use_llm: bool):
    """Where the brief criteria come from: config > derived from the query > built-in example. Returns (criteria, source)."""
    if cfg.get("criteria"):
        return cfg["criteria"], "config"
    if query_given:
        request = query_given
        if answers:
            request += "\nUser's answers to clarifying questions: " + " | ".join(answers)
        derived = derive_criteria(request) if use_llm else None
        return derived, ("derived from the query" if derived else "none (needs the LLM judge; rerun without --no-llm)")
    if is_file:
        return None, "none (a saved artifact does not contain the original request; pass --query or --config)"
    return CRITERIA, "built-in example (Islam query)"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--file")
    src.add_argument("--a2a", action="store_true")
    src.add_argument("--run", action="store_true")
    ap.add_argument("--report")
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--no-llm", action="store_true")
    ap.add_argument("--verify", type=int, default=0, metavar="N",
                    help="fetch the cited pages of N sampled findings and check each claim against them")
    ap.add_argument("--query")
    ap.add_argument("--answer", action="append", default=[],
                    help="reply to a clarifying question from the agent (repeat for several rounds); --a2a only")
    ap.add_argument("--config")
    ap.add_argument("--out", default="outputs/evaluation.json")
    a = ap.parse_args()

    cfg = json.load(open(a.config, encoding="utf-8")) if a.config else {}
    query_given = a.query or cfg.get("query")
    query = query_given or QUERY
    criteria, criteria_source = resolve_criteria(cfg, query_given, a.answer, bool(a.file), not a.no_llm)
    preferred = cfg.get("preferred_domains") or (PREFERRED_DOMAINS if criteria_source.startswith("built-in") else None)
    print(f"Brief criteria: {criteria_source}")

    report, raw_notes, extra = None, None, {}
    if a.file:
        out = json.load(open(a.file, encoding="utf-8"))
        if a.report:
            report = open(a.report, encoding="utf-8").read()
    elif a.a2a:
        r = fetch_via_a2a(query, a.answer)
        extra["a2a"] = {k: r[k] for k in ("state", "elapsed_s", "polls", "artifact_bytes", "clarifications")}
        if r["state"] != "TASK_STATE_COMPLETED" or r["output"] is None:
            extra["a2a"]["status_text"] = r["status_text"][:500]
            _save(a.out, extra)
            hint = ("\nRe-run with --answer \"your reply\" to answer the question automatically."
                    if r["state"] == "TASK_STATE_INPUT_REQUIRED" else "")
            raise SystemExit(f"A2A task ended in {r['state']}: {r['status_text'][:300]}{hint}")
        out = r["output"]
        os.makedirs("outputs", exist_ok=True)
        json.dump(out, open("outputs/research_output.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False)
        if a.write:
            report = write_report(out)
    else:
        t0 = time.time()
        result = run_local(query)
        if not result.get("research_output"):
            raise SystemExit("Agent asked for clarification:\n" + str(result["messages"][-1].content))
        out, report, raw_notes = result["research_output"], result.get("final_report"), result.get("raw_notes", [])
        extra["run"] = {"elapsed_s": round(time.time() - t0, 1)}

    res = evaluate_output(out, criteria, report=report, raw_notes=raw_notes,
                          preferred_domains=preferred, use_llm=not a.no_llm, verify_n=a.verify)
    res.update(extra)
    res["criteria_used"] = {"source": criteria_source, "criteria": criteria}
    _save(a.out, res)
    print(json.dumps(res, indent=2, ensure_ascii=False))


def _save(path, data):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    json.dump(data, open(path, "w", encoding="utf-8"), indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()