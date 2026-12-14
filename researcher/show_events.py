"""Show what the agents said to each other in a run.

    python show_events.py              timeline of the latest run
    python show_events.py --mermaid    the same as a Mermaid sequence diagram (paste into mermaid.live)
    python show_events.py <run id>     a specific run (the id is in events.jsonl)
"""
import json
import os
import sys

PATH = os.getenv("EVENT_LOG", "events.jsonl")
args = [a for a in sys.argv[1:] if not a.startswith("--")]
mermaid = "--mermaid" in sys.argv

try:
    events = [json.loads(l) for l in open(PATH, encoding="utf-8") if l.strip()]
except FileNotFoundError:
    sys.exit(f"No {PATH} yet. Run a question first.")
if not events:
    sys.exit("The event log is empty.")

run = args[0] if args else events[-1]["run"]
events = [e for e in events if e["run"] == run]
t0 = events[0]["t"]

if mermaid:
    clean = lambda t: t.replace(";", ",").replace("#", "").replace("\n", " ")[:90]
    print("sequenceDiagram")
    print("    participant UI")
    print("    participant Researcher")
    print("    participant Writer")
    for e in events:
        print(f"    {e['src']}->>{e['dst']}: {clean(e['text'])}")
else:
    print(f"Run {run}")
    for e in events:
        print(f"+{e['t'] - t0:6.1f}s  {e['src']:<10} -> {e['dst']:<10} {e['text']}")