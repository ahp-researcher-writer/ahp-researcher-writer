import csv, os, threading
from datetime import datetime
from langchain_core.callbacks import BaseCallbackHandler

_lock = threading.Lock()
LOG_FILE = os.getenv("USAGE_LOG", "my_usage.csv")
AGENT = os.getenv("USAGE_AGENT", "researcher")  # set USAGE_AGENT=writer in the writer's .env
HEADER = ["time", "run_id", "agent", "node", "phase", "model", "prompt", "completion", "total"]

_ctx = {"run": "", "phase": ""}  # which pipeline run / step the next LLM calls belong to
_nodes = {}  # LangChain call id -> LangGraph node name


def set_run(run_id: str):
    """Call once at the start of a pipeline run (use the same id as event_log)."""
    _ctx["run"], _ctx["phase"] = run_id or "", ""


def set_phase(phase: str):
    """Label what the next calls are for: research, round 1 gap 2, ..."""
    _ctx["phase"] = phase or ""


def _prepare_file():
    """Start a new file if the existing one has the old 4-column header."""
    if not os.path.exists(LOG_FILE):
        return
    with open(LOG_FILE, newline="") as f:
        first = f.readline().strip().split(",")
    if first != HEADER:
        os.rename(LOG_FILE, LOG_FILE.replace(".csv", "") + "_old_" + datetime.now().strftime("%Y%m%d%H%M%S") + ".csv")


class UsageLogger(BaseCallbackHandler):
    """Logs token usage of every LLM call to a CSV file, with run, agent, node and phase."""

    def _remember(self, run_id, metadata):
        if run_id is not None and metadata:
            _nodes[run_id] = (metadata.get("langgraph_node") or "", metadata.get("ls_model_name") or "")

    def on_chat_model_start(self, serialized, messages, *, run_id=None, metadata=None, **kwargs):
        self._remember(run_id, metadata)

    def on_llm_start(self, serialized, prompts, *, run_id=None, metadata=None, **kwargs):
        self._remember(run_id, metadata)

    def on_llm_end(self, response, *, run_id=None, **kwargs):
        try:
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
            node, model = _nodes.pop(run_id, ("", ""))
            with _lock:  # the A2A executor runs research in a worker thread
                _prepare_file()
                new = not os.path.exists(LOG_FILE)
                with open(LOG_FILE, "a", newline="") as f:
                    w = csv.writer(f)
                    if new:
                        w.writerow(HEADER)
                    w.writerow([datetime.now().isoformat(timespec="seconds"), _ctx["run"], AGENT,
                                node, _ctx["phase"], model, prompt, completion, total])
        except Exception as e:  # logging must never break a run
            print(f"usage logging failed: {e}")


usage_logger = UsageLogger()