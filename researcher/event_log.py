"""Tiny event log: one JSON line per message between the UI, the researcher and the writer.

Written to events.jsonl (change with EVENT_LOG). Read it with show_events.py.
"""
import json
import os
import time

PATH = os.getenv("EVENT_LOG", "events.jsonl")


def log(run: str, src: str, dst: str, text: str, **data) -> None:
    rec = {"t": round(time.time(), 2), "run": run, "src": src, "dst": dst, "text": text, **data}
    try:
        with open(PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
    except OSError:
        pass  # logging must never break a run