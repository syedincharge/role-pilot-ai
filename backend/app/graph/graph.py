from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from app.graph.nodes import analyze_jd, draft, gather, score
from app.graph.state import RolePilotState


def approve(state: RolePilotState) -> dict:
    decision = interrupt({"scores": state["scores"], "drafts": state["drafts"]})
    return {"approval": decision}


def build_graph(checkpointer=None):
    g = StateGraph(RolePilotState)
    g.add_node("analyze_jd", analyze_jd)
    g.add_node("gather", gather)
    g.add_node("score", score)
    g.add_node("draft", draft)
    g.add_node("approve", approve)
    g.add_edge(START, "analyze_jd")
    g.add_edge("analyze_jd", "gather")
    g.add_edge("gather", "score")
    g.add_edge("score", "draft")
    g.add_edge("draft", "approve")
    g.add_edge("approve", END)
    return g.compile(checkpointer=checkpointer or InMemorySaver())
