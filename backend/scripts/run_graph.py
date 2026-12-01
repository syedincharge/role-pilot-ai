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

    while "__interrupt__" in result:
        info = result["__interrupt__"][0].value
        if "error" in info:
            print("ERROR:", info["error"])
        for cid, r in info["review"].items():
            print(f"\n{cid}  {r['name']}  score={r['score']}")
            for req, quotes in r["evidence"].items():
                print(f"   {req}: {quotes[0]}")
        ids = input("\nRecruiter: ids to approve (comma separated): ")
        decision = {
            "status": "approved",
            "selected_ids": [int(i) for i in ids.split(",")],
            "notes": "",
        }
        result = await graph.ainvoke(Command(resume=decision), config)

    print("APPROVAL:", json.dumps(result["approval"], indent=2))


asyncio.run(main(), loop_factory=asyncio.SelectorEventLoop)
