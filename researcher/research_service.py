from dotenv import load_dotenv
load_dotenv()

from langchain_core.messages import HumanMessage

from a2a_executor import ClarificationNeeded
from research_agent import agent


def finding_key(finding: dict) -> tuple[str, str, str]:
    """Exact normalized claim + source + caveat; preserve independent sources."""
    return (
        " ".join(finding.get("claim", "").split()).casefold(),
        finding.get("source_url", "").strip(),
        " ".join(finding.get("note", "").split()).casefold(),
    )


def remove_duplicate_findings(output: dict, history: list[dict]) -> dict:
    """Return only new findings, without mutating the original output or history."""
    seen = {
        finding_key(finding)
        for entry in history
        for finding in entry.get("research_output", {}).get("findings", [])
    }
    findings = []
    for finding in output.get("findings", []):
        key = finding_key(finding)
        if key not in seen:
            findings.append(finding)
            seen.add(key)
    return {**output, "findings": findings}


def run_research(brief: str, history: list[dict] | None = None) -> dict:
    history = history or []
    result = agent.invoke({
        "messages": [HumanMessage(content=brief)],
        "previous_research": history,
    })
    output = result.get("research_output")
    if not output:
        # The agent asked a clarifying question instead of researching.
        raise ClarificationNeeded(str(result["messages"][-1].content))
    if not any(str(f.get("claim", "")).strip() for f in output.get("findings", [])):
        raise RuntimeError("Research produced no findings (empty compression and no parsable search results).")
    if history:
        filtered = remove_duplicate_findings(output, history)
        removed = len(output.get("findings", [])) - len(filtered["findings"])
        print(f"[HISTORY] Findings removed as duplicates: {removed}")
        if removed and not filtered["findings"]:
            filtered["open_questions"] = [*filtered.get("open_questions", []),
                "No additional distinct findings were produced in this round."]
        output = filtered
    return output