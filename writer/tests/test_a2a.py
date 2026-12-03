"""End-to-end A2A tests: the pipeline's A2A client talks to the writer's A2A
server in-process (no network, no OpenAI key) with a scripted fake model.

Covers:
  - the Agent Card (and that it advertises the API key),
  - hand-back (input-required) then completion on the same task,
  - a brief sent as JSON *text*, the way the researcher server returns it,
  - the API key check,
  - malformed messages.
"""

import asyncio
import json
import sys
from pathlib import Path

import httpx
from a2a.helpers import new_text_part
from a2a.utils.errors import InvalidParamsError
from langchain_core.messages import AIMessage

from a2a_server import build_app, split_message
from tests.test_agent_smoke import ScriptedModel, call
from writer_agent import build_writer_agent

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT.parent / "pipeline"))
from a2a_client import call_agent  # noqa: E402

URL = "http://writer.test"
KEY = "test-key"
BRIEF = json.loads((ROOT / "sample_data" / "research_brief.json").read_text())

WRITE_AND_SAVE = [
    AIMessage("", tool_calls=[call("create_outline", 10, title="What is MCP?", sections=["Overview"])]),
    AIMessage("", tool_calls=[call("write_section", 11, heading="Overview",
                                   content="MCP links LLM apps to tools [1].")]),
    AIMessage("", tool_calls=[call("save_draft", 12)]),
    AIMessage("Saved a one-section explainer."),
]


def make_app(script, keys=frozenset({KEY})):
    return build_app(URL, agent=build_writer_agent(model=ScriptedModel(responses=list(script))),
                     api_keys=set(keys))


def http_for(app):
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url=URL)


async def ask(app, text, data=None, key=KEY, **kw):
    async with http_for(app) as http:
        return await call_agent(URL, text, data, api_key=key, httpx_client=http,
                                poll_s=0.02, on_progress=None, **kw)


def test_agent_card_is_public_and_declares_the_key():
    app = make_app([])

    async def go():
        async with http_for(app) as http:  # no key sent
            return (await http.get("/.well-known/agent-card.json")).json()

    card = asyncio.run(go())
    assert card["name"] == "Writer Agent"
    assert card["supportedInterfaces"][0]["url"] == URL + "/a2a/jsonrpc"
    assert card["securitySchemes"]["apiKey"]["apiKeySecurityScheme"]["name"] == "x-api-key"


def test_handback_then_complete(tmp_path, monkeypatch):
    monkeypatch.setenv("WRITER_OUTPUT_DIR", str(tmp_path))
    script = [
        AIMessage("", tool_calls=[call("request_more_research", 1,
                                       gaps=["How many MCP servers exist?"])]),
        *WRITE_AND_SAVE,
    ]
    app = make_app(script)
    more = {"objective": "MCP adoption", "findings": [
        {"claim": "There are many MCP servers.", "source_url": "https://x.example",
         "source_title": "X", "note": ""}], "open_questions": []}

    async def go():
        async with http_for(app) as http:
            kw = dict(api_key=KEY, httpx_client=http, poll_s=0.02, on_progress=None)
            first = await call_agent(URL, "Write a short explainer on MCP.", BRIEF, **kw)
            second = await call_agent(URL, "", more, context_id=first.context_id,
                                      task_id=first.task_id, **kw)
            return first, second

    first, second = asyncio.run(go())
    assert first.state == "input_required"
    assert first.status_data[0]["gaps"] == ["How many MCP servers exist?"]
    assert second.state == "completed"
    assert second.task_id == first.task_id and second.context_id == first.context_id
    name, article = second.text_artifact()
    assert name == "what-is-mcp.md"
    assert article.startswith("# What is MCP?") and "## References" in article


def test_brief_as_json_text_like_the_researcher_sends():
    """The researcher server returns its JSON as a text part (media_type
    application/json). The writer must treat that as research, not as the objective."""
    text, briefs = split_message([
        new_text_part("Write a short explainer on MCP."),
        new_text_part(json.dumps(BRIEF), media_type="application/json"),
    ])
    assert text == "Write a short explainer on MCP."
    assert briefs == [BRIEF]

    # JSON text without a media type is recognised too; ordinary text is not.
    text, briefs = split_message([new_text_part(json.dumps(BRIEF)), new_text_part("{not json")])
    assert briefs == [BRIEF] and text == "{not json"


def test_api_key_required():
    app = make_app([])
    for bad in (None, "wrong-key"):
        try:
            asyncio.run(ask(app, "hi", key=bad))
            rejected = False
        except Exception as exc:  # the SDK surfaces the 401 as an error
            rejected = "401" in str(exc) or "unauthorized" in str(exc).lower()
        assert rejected, f"request with key={bad!r} was not rejected"


def test_bad_messages_are_rejected():
    app = make_app([])

    async def go():
        try:  # A2A itself rejects a message with no parts
            await ask(app, "", None)
            protocol_rejected = False
        except InvalidParamsError:
            protocol_rejected = True
        # The writer rejects a message with neither an objective nor a brief
        reply = await ask(app, "", {"not": "a brief"})
        return protocol_rejected, reply

    protocol_rejected, reply = asyncio.run(go())
    assert protocol_rejected
    assert reply.state == "failed"
