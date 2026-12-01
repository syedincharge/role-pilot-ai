import asyncio
import json
import sys

from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.types import Command

from app.graph.graph import build_graph
from scripts.setup_checkpointer import pg_url

JD = (
    "Senior backend engineer. Must run Kafka in production, deploy on AWS, "
    "and operate Kubernetes. Strong communicator."
)


def show(result) -> None:
    if "__interrupt__" not in result:
        print("APPROVAL:", json.dumps(result["approval"], indent=2))
        return
    info = result["__interrupt__"][0].value
    if "error" in info:
        print("ERROR:", info["error"])
    for cid, r in info["review"].items():
        print(f"\n{cid}  {r['name']}  score={r['score']}")
        for req, quotes in r["evidence"].items():
            print(f"   {req}: {quotes[0]}")
    print("\nPAUSED. Waiting for the recruiter.")


async def main(mode: str, thread_id: str, ids: str = "") -> None:
    config = {"configurable": {"thread_id": thread_id}}
    async with AsyncPostgresSaver.from_conn_string(pg_url()) as saver:
        graph = build_graph(saver)
        if mode == "start":
            result = await graph.ainvoke({"job_id": 809, "jd_text": JD}, config)
        else:
            snap = await graph.aget_state(config)
            if "approve" not in snap.next:
                print(f"No run named '{thread_id}' is waiting for approval.")
                return
            decision = {
                "status": "approved",
                "selected_ids": [int(i) for i in ids.split(",")],
                "notes": "",
            }
            result = await graph.ainvoke(Command(resume=decision), config)
        show(result)


if __name__ == "__main__":
    asyncio.run(main(*sys.argv[1:]), loop_factory=asyncio.SelectorEventLoop)
