"""The writer agent's state.

LangGraph keeps this state for each thread (conversation). We extend
LangChain's AgentState (which already holds `messages`) with the
writer's own working memory: the resources it was handed, the outline,
the sections written so far, and any research gaps it found.
"""

from typing import NotRequired

from langchain.agents import AgentState
from pydantic import BaseModel, Field
from typing_extensions import Literal, TypedDict


class Resource(TypedDict):
    """One piece of material handed to the writer (later: an AHP resource)."""

    description: str
    text: str


class DraftReviewIssue(BaseModel):
    criterion: str
    sections: list[str] = Field(default_factory=list)
    problem: str
    guidance: str


class DraftReview(BaseModel):
    passed: bool
    issues: list[DraftReviewIssue] = Field(default_factory=list)


class WriterState(AgentState):
    # Material handed over by the researcher, keyed by resource name.
    resources: NotRequired[dict[str, Resource]]
    # Document plan.
    title: NotRequired[str]
    outline: NotRequired[list[str]]
    # Section heading -> markdown body.
    sections: NotRequired[dict[str, str]]
    # Questions the research did not answer (triggers the hand-back).
    gaps: NotRequired[list[str]]
    # Review approval applies only to the current sections.
    review_status: NotRequired[Literal["pending", "passed", "exhausted"]]
    review_attempts: NotRequired[int]
    # Where the last saved draft was written.
    saved_path: NotRequired[str | None]
