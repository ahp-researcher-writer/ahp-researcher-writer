"""Checks the whole agent loop (graph + tools + state) with a scripted fake
model, so it runs without an API key and costs nothing."""

from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage

from writer_agent import build_writer_agent, load_resources
from writer_agent import tools as writer_tools
from writer_agent.state import DraftReview, DraftReviewIssue


class ScriptedModel(FakeMessagesListChatModel):
    """Returns the scripted messages in order; ignores the tools it's given."""

    def bind_tools(self, tools, **kwargs):
        return self


def call(tool_name, i, **args):
    return {"name": tool_name, "args": args, "id": f"call_{i}", "type": "tool_call"}


def run(script, tmp_path, monkeypatch, thread="t1"):
    monkeypatch.setenv("WRITER_OUTPUT_DIR", str(tmp_path))
    agent = build_writer_agent(model=ScriptedModel(responses=script))
    config = {"configurable": {"thread_id": thread}}
    agent.invoke(
        {
            "messages": [{"role": "user", "content": "Write a short explainer on MCP."}],
            "resources": load_resources("sample_data"),
        },
        config,
    )
    return agent.get_state(config).values


def test_full_writing_flow(tmp_path, monkeypatch):
    monkeypatch.setattr(
        writer_tools,
        "_review_draft_text",
        lambda objective, draft: DraftReview(passed=True),
    )
    script = [
        AIMessage("", tool_calls=[call("list_resources", 1)]),
        AIMessage("", tool_calls=[call("read_resource", 2, name="research_brief.json")]),
        AIMessage("", tool_calls=[call("get_sources", 3)]),
        AIMessage("", tool_calls=[call("create_outline", 4, title="What is MCP?",
                                       sections=["Overview", "How it works"])]),
        AIMessage("", tool_calls=[call("write_section", 5, heading="Overview",
                                       content="MCP links LLM apps to tools [1].")]),
        AIMessage("", tool_calls=[call("write_section", 6, heading="How it works",
                                       content="Servers use JSON-RPC [1]. Sampling was deprecated [2].")]),
        AIMessage("", tool_calls=[call("check_draft", 7)]),
        AIMessage("", tool_calls=[call("review_draft", 8)]),
        AIMessage("", tool_calls=[call("save_draft", 9)]),
        AIMessage("Done. I wrote a two-section explainer on MCP."),
    ]
    state = run(script, tmp_path, monkeypatch)

    assert state["outline"] == ["Overview", "How it works"]
    assert set(state["sections"]) == {"Overview", "How it works"}
    saved = (tmp_path / "what-is-mcp.md").read_text()
    assert saved.startswith("# What is MCP?")
    assert "## References" in saved
    assert state["messages"][-1].text.startswith("Done")


def test_failed_flow_review_discards_old_draft_before_rewriting(tmp_path, monkeypatch):
    old_text = "Rejected wording must not stay in agent history [1]."
    new_text = "Rewritten wording follows the reviewed flow [1]."
    reviews = iter(
        [
            DraftReview(
                passed=False,
                issues=[
                    DraftReviewIssue(
                        criterion="Logical progression",
                        sections=["Overview"],
                        problem="The section does not lead into the topic.",
                        guidance="Introduce the central concept before its details.",
                    )
                ],
            ),
            DraftReview(passed=True),
        ]
    )
    monkeypatch.setattr(
        writer_tools,
        "_review_draft_text",
        lambda objective, draft: next(reviews),
    )
    script = [
        AIMessage("", tool_calls=[call("create_outline", 1, title="MCP", sections=["Overview"])]),
        AIMessage("", tool_calls=[call("write_section", 2, heading="Overview", content=old_text)]),
        AIMessage("", tool_calls=[call("read_draft", 3)]),
        AIMessage("", tool_calls=[call("check_draft", 4)]),
        AIMessage("", tool_calls=[call("review_draft", 5)]),
        AIMessage("", tool_calls=[call("write_section", 6, heading="Overview", content=new_text)]),
        AIMessage("", tool_calls=[call("check_draft", 7)]),
        AIMessage("", tool_calls=[call("review_draft", 8)]),
        AIMessage("", tool_calls=[call("save_draft", 9)]),
        AIMessage("The revised draft passed review."),
    ]

    state = run(script, tmp_path, monkeypatch)

    history = "\n".join(
        f"{message.content} {getattr(message, 'tool_calls', [])}"
        for message in state["messages"]
    )
    saved = (tmp_path / "mcp.md").read_text(encoding="utf-8")
    assert old_text not in history
    assert new_text in saved
    assert old_text not in saved
    assert state["sections"] == {"Overview": new_text}
    assert state["review_status"] == "passed"


def test_second_failed_review_clears_draft_and_stops_retries(tmp_path, monkeypatch):
    rejected_texts = ["First rejected draft [1].", "Second rejected draft [1]."]
    monkeypatch.setattr(
        writer_tools,
        "_review_draft_text",
        lambda objective, draft: DraftReview(
            passed=False,
            issues=[
                DraftReviewIssue(
                    criterion="Transitions",
                    sections=["Overview"],
                    problem="The section does not connect its ideas.",
                    guidance="Add a transition that explains the relationship.",
                )
            ],
        ),
    )
    script = [
        AIMessage("", tool_calls=[call("create_outline", 1, title="MCP", sections=["Overview"])]),
        AIMessage("", tool_calls=[call("write_section", 2, heading="Overview",
                                       content=rejected_texts[0])]),
        AIMessage("", tool_calls=[call("review_draft", 3)]),
        AIMessage("", tool_calls=[call("write_section", 4, heading="Overview",
                                       content=rejected_texts[1])]),
        AIMessage("", tool_calls=[call("review_draft", 5)]),
        AIMessage("I could not produce a draft that passed review."),
    ]

    state = run(script, tmp_path, monkeypatch)
    history = "\n".join(
        f"{message.content} {getattr(message, 'tool_calls', [])}"
        for message in state["messages"]
    )

    assert state["sections"] == {}
    assert state["review_status"] == "exhausted"
    assert state["review_attempts"] == 2
    assert all(text not in history for text in rejected_texts)


def test_edit_after_review_requires_a_new_review(tmp_path, monkeypatch):
    monkeypatch.setattr(
        writer_tools,
        "_review_draft_text",
        lambda objective, draft: DraftReview(passed=True),
    )
    script = [
        AIMessage("", tool_calls=[call("create_outline", 1, title="MCP", sections=["Overview"])]),
        AIMessage("", tool_calls=[call("write_section", 2, heading="Overview",
                                       content="First version [1].")]),
        AIMessage("", tool_calls=[call("review_draft", 3)]),
        AIMessage("", tool_calls=[call("write_section", 4, heading="Overview",
                                       content="Edited after approval [1].")]),
        AIMessage("", tool_calls=[call("save_draft", 5)]),
        AIMessage("The edited draft needs another review."),
    ]

    state = run(script, tmp_path, monkeypatch)

    assert state["review_status"] == "pending"
    assert not state.get("saved_path")
    tool_replies = [m.text for m in state["messages"] if m.type == "tool"]
    assert any("must pass review_draft" in reply for reply in tool_replies)


def test_save_refuses_incomplete_draft(tmp_path, monkeypatch):
    script = [
        AIMessage("", tool_calls=[call("create_outline", 1, title="X", sections=["A", "B"])]),
        AIMessage("", tool_calls=[call("write_section", 2, heading="A", content="Text [1].")]),
        AIMessage("", tool_calls=[call("review_draft", 3)]),
        AIMessage("", tool_calls=[call("save_draft", 4)]),
        AIMessage("Stopping."),
    ]
    state = run(script, tmp_path, monkeypatch)
    assert not state.get("saved_path")
    tool_replies = [m.text for m in state["messages"] if m.type == "tool"]
    assert any("Complete the draft" in reply for reply in tool_replies)
    assert any(r.startswith("Not saved") for r in tool_replies)


def test_save_refuses_draft_without_flow_review(tmp_path, monkeypatch):
    script = [
        AIMessage("", tool_calls=[call("create_outline", 1, title="X", sections=["A"])]),
        AIMessage("", tool_calls=[call("write_section", 2, heading="A",
                                       content="A complete claim [1].")]),
        AIMessage("", tool_calls=[call("save_draft", 3)]),
        AIMessage("Stopping."),
    ]
    state = run(script, tmp_path, monkeypatch)

    assert not state.get("saved_path")
    tool_replies = [m.text for m in state["messages"] if m.type == "tool"]
    assert any("must pass review_draft" in reply for reply in tool_replies)


def test_request_more_research_ends_the_turn(tmp_path, monkeypatch):
    script = [
        AIMessage("", tool_calls=[call("request_more_research", 1,
                                       gaps=["How many MCP servers exist?"])]),
        AIMessage("This should never be reached."),
    ]
    state = run(script, tmp_path, monkeypatch)
    assert state["gaps"] == ["How many MCP servers exist?"]
    assert (tmp_path / "handback.json").exists()
    assert state["messages"][-1].type == "tool"  # stopped right after the tool
