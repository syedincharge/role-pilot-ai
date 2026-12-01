from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt
from sqlalchemy import text

from app.db import get_sessionmaker
from app.graph.nodes import analyze_jd, draft, gather, score
from app.graph.state import RolePilotState
from app.graph.nodes import analyze_jd, draft, gather, score, send

async def approve(state: RolePilotState) -> dict:
    drafts = state["drafts"]
    async with get_sessionmaker()() as session:
        rows = await session.execute(
            text("SELECT id, full_name FROM candidates WHERE id = ANY(:ids)"),
            {"ids": list(drafts)},
        )
        names = {r.id: r.full_name for r in rows}

    review = {
        cid: {
            "name": names.get(cid),
            "score": state["scores"][cid],
            "evidence": state["evidence"][cid],
            "draft": drafts[cid],
        }
        for cid in drafts
    }
    payload = {"review": review}
    while True:
        decision = interrupt(payload)
        bad = [i for i in decision.get("selected_ids", []) if i not in drafts]
        if decision.get("status") == "rejected" or not bad:
            return {"approval": decision}
        payload = {
            "review": review,
            "error": f"No draft for {bad}. Choose from {list(drafts)}.",
        }


def build_graph(checkpointer=None):
    g = StateGraph(RolePilotState)
    g.add_node("analyze_jd", analyze_jd)
    g.add_node("gather", gather)
    g.add_node("score", score)
    g.add_node("draft", draft)
    g.add_node("approve", approve)
    g.add_node("send", send)
    g.add_edge(START, "analyze_jd")
    g.add_edge("analyze_jd", "gather")
    g.add_edge("gather", "score")
    g.add_edge("score", "draft")
    g.add_edge("draft", "approve")
    g.add_edge("approve", "send")
    g.add_edge("send", END)
    return g.compile(checkpointer=checkpointer or InMemorySaver())
