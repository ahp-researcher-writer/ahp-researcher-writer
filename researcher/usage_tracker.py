import csv, os, threading
from datetime import datetime
from langchain_core.callbacks import BaseCallbackHandler

_lock = threading.Lock()
LOG_FILE = "my_usage.csv"


class UsageLogger(BaseCallbackHandler):
    """Logs token usage of every LLM call to a CSV file."""

    def on_llm_end(self, response, **kwargs):
        prompt = completion = total = 0
        for gens in response.generations:
            for g in gens:
                um = getattr(getattr(g, "message", None), "usage_metadata", None)
                if um:
                    prompt += um.get("input_tokens", 0)
                    completion += um.get("output_tokens", 0)
                    total += um.get("total_tokens", 0)
        if not total:  # fallback for providers that only fill llm_output
            tu = (response.llm_output or {}).get("token_usage", {})
            prompt = tu.get("prompt_tokens", 0)
            completion = tu.get("completion_tokens", 0)
            total = tu.get("total_tokens", 0)

        with _lock:  # the A2A executor runs research in a worker thread
            new = not os.path.exists(LOG_FILE)
            with open(LOG_FILE, "a", newline="") as f:
                w = csv.writer(f)
                if new:
                    w.writerow(["time", "prompt", "completion", "total"])
                w.writerow([datetime.now().isoformat(timespec="seconds"),
                            prompt, completion, total])


usage_logger = UsageLogger()