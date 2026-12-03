from dotenv import load_dotenv
load_dotenv()

from langchain_core.messages import HumanMessage

from a2a_executor import ClarificationNeeded
from research_agent import agent


def run_research(brief: str) -> dict:
    result = agent.invoke({"messages": [HumanMessage(content=brief)]})
    output = result.get("research_output")
    if not output:
        # The agent asked a clarifying question instead of researching.
        raise ClarificationNeeded(str(result["messages"][-1].content))
    return output