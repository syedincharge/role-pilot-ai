import asyncio, json

from langgraph.types import Command

from app.graph.graph import build_graph

JD = (
    "Senior backend engineer. Must run Kafka in production, deploy on AWS, "
    "and operate Kubernetes. Strong communicator."
)


async def main() -> None:
    graph = build_graph()
    config = {"configurable": {"thread_id": "demo-1"}}

    result = await graph.ainvoke({"job_id": 809, "jd_text": JD}, config)
    print("PAUSED. Scores:", result["__interrupt__"][0].value["scores"])

    ids = input("Recruiter: candidate ids to approve (comma separated): ")
    decision = {
        "status": "approved",
        "selected_ids": [int(i) for i in ids.split(",")],
        "notes": "",
    }

    final = await graph.ainvoke(Command(resume=decision), config)
    print("APPROVAL:", json.dumps(final["approval"], indent=2))


asyncio.run(main(), loop_factory=asyncio.SelectorEventLoop)
