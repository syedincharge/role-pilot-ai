"""The graph's nodes. One function per step, each one testable on its own.

A node takes the state and returns a PARTIAL dict of only the keys it changed.
It never mutates what it was given: LangGraph owns the merge, and a node that
edits the snapshot in place
"""

import json
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

import httpx

from app.config import get_settings
from app.db import get_sessionmaker
from app.graph.state import RolePilotState
from app.ingest.embeddings import get_embedder
from app.retrieval.pipeline import shortlist

from langchain_core.runnables import RunnableConfig
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError

from app.mailer import send_email


MIN_REQUIREMENTS = 3
MAX_REQUIREMENTS = 6


class JdAnalysisError(Exception):
    """The job description could not be turned into usable requirements.

    Raised rather than returning fewer requirements, because every later node
    reads `requirements` as the question set: a run that proceeds with one
    requirement produces a shortlist that looks finished while ranking people
    on a single skill. Failing here is recoverable - the recruiter edits the
    JD and re-runs. A silently thin shortlist is not.
    """


JD_PROMPT = (
    "You read a job description and list the requirements a recruiter "
    "would check on a resume. "
    f"Return between {MIN_REQUIREMENTS} and {MAX_REQUIREMENTS} requirements. "
    "Each must be something a resume could show the person DID, "
    "for example 'built a CI/CD pipeline'. "
    "Name the skill plainly, e.g. 'Kafka' or 'AWS deployment'. "
    "Do not add words like 'in production' or 'ran'. "
    "Do not include soft skills such as communication. "
    'Reply ONLY with JSON: {"requirements": ["...", "..."]}'
)


@asynccontextmanager
async def _http(client: httpx.AsyncClient | None) -> AsyncGenerator[httpx.AsyncClient]:
    """Borrow the caller's client, or own one for the length of the call.

    LangGraph invokes a node with the state alone, so the node must be able to
    stand up its own connection. Everything else in this project injects the
    client instead - `judge`, `build_shortlist`, `pipeline.shortlist` - so a
    fan-out shares one pool and a test can pass a MockTransport. Supporting
    both keeps the node callable from the graph AND testable offline.

    A borrowed client is never closed here: the caller's `async with` owns its
    lifetime, and closing it would break the next node that shares it.
    """
    if client is not None:
        yield client
        return
    async with httpx.AsyncClient() as owned:
        yield owned


def _requirements_from(data: object) -> list[str]:
    """Normalise, deduplicate and bounds-check what the model returned.

    Lowercased and stripped because these strings are the key set of
    `evidence`: "AWS deployment" and "aws deployment " would otherwise be two
    headings that read identically to a recruiter, with one person's quotes
    split across them. Order is preserved - the model lists what the JD leads
    with, and that is a reasonable priority order.
    """
    if not isinstance(data, dict):
        raise JdAnalysisError(f"Expected a JSON object, got {type(data).__name__}")

    raw = data.get("requirements")
    if not isinstance(raw, list):
        # A bare string would otherwise iterate into one requirement per CHARACTER.
        raise JdAnalysisError(f"'requirements' must be a list, got {type(raw).__name__}")

    cleaned = [text for text in (str(item).strip().lower() for item in raw) if text]
    deduped = list(dict.fromkeys(cleaned))

    if len(deduped) < MIN_REQUIREMENTS:
        raise JdAnalysisError(
            f"Only {len(deduped)} usable requirements, need {MIN_REQUIREMENTS}. "
            "Is the job description specific about what the person must have done?"
        )
    return deduped[:MAX_REQUIREMENTS]


async def analyze_jd(
    state: RolePilotState, client: httpx.AsyncClient | None = None
) -> dict[str, list[str]]:
    """Turn a job description into the requirements the rest of the graph asks about.

    Reads
    -----
    `jd_text` - the job description as posted, unstructured prose.

    Returns
    -------
    `{"requirements": [...]}` and nothing else, so LangGraph merges one key.

    The 3-to-6 rule
    ---------------
    Between 3 and 6 requirements, and the bounds are a product decision, not a
    style preference:

    * Fewer than 3 and the shortlist is not a judgement - one requirement
      ranks candidates on a single skill, which is what a keyword search
      already does. Below the minimum this raises `JdAnalysisError`.
      Each requirement also costs a full `shortlist()` fan-out, k judge calls
      apiece, so the price is paid per question whether it discriminates or
      not.

    The prompt asks for at most 6 and `MAX_REQUIREMENTS` is a backstop. It
    keeps the FIRST 6, which is only defensible because the model was asked
    for the ones that decide the hire: a truncation means the prompt was
    ignored, it is not a way of choosing.

    Each requirement
    ----------------
    * Something a resume could show the person DID, phrased as the judge can
      check it - "built a CI/CD pipeline", not "strong communicator". An
      unjudgeable requirement costs a full fan-out and returns nothing.
    * Normalised and deduplicated, order preserved. Two JD lines that mean the
      same thing must not become two keys, because `requirements` doubles as
      the key set of `evidence` and a near-duplicate splits one person's
      quotes across two headings that read identically to a recruiter.
    * Short enough to read as a heading, because it IS one: the recruiter sees
      `"aws deployment": [quote]`.
    """
    settings = get_settings()

    async with _http(client) as http:
        response = await http.post(
            f"{settings.openrouter_base_url}/chat/completions",
            headers={"Authorization": f"Bearer {settings.openrouter_api_key}"},
            json={
                "model": settings.chat_model,
                "temperature": 0,
                "response_format": {"type": "json_object"},
                "messages": [
                    {"role": "system", "content": JD_PROMPT},
                    {"role": "user", "content": f"Job description:\n{state['jd_text']}"},
                ],
            },
            timeout=settings.chat_timeout_seconds,
        )

    if response.status_code != 200:
        raise JdAnalysisError(f"HTTP {response.status_code}: {response.text[:200]}")
    try:
        payload = json.loads(response.json()["choices"][0]["message"]["content"])
    except (KeyError, IndexError, ValueError) as exc:
        raise JdAnalysisError(f"Bad reply: {response.text[:200]}") from exc

    return {"requirements": _requirements_from(payload)}


async def gather(state: RolePilotState) -> dict:
    job_id = state["job_id"]
    evidence: dict[int, dict[str, list[str]]] = {}
    failures = 0
    embedder = get_embedder()
    async with get_sessionmaker()() as session, httpx.AsyncClient() as client:
        for req in state["requirements"]:
            found, errors = await shortlist(session, client, embedder, job_id=job_id, question=req)
            failures += errors
            for cand_id, quotes in found.items():
                evidence.setdefault(cand_id, {})[req] = quotes
    return {"evidence": evidence, "judge_failures": failures}


async def score(state: RolePilotState) -> dict:
    reqs = state["requirements"]
    evidence = state.get("evidence", {})
    scores = {cand_id: round(len(by_req) / len(reqs), 2) for cand_id, by_req in evidence.items()}
    return {"scores": scores}

DRAFT_PROMPT = (
    "You help a recruiter. You get job requirements and resume evidence "
    "for one candidate. Write 3 interview questions that probe the evidence, "
    "and a short, friendly outreach email BODY only: no greeting line, no sign-off. "
    "This is COLD OUTREACH: the candidate has NOT applied and does not know us. "
    "Never say 'your application', 'you applied' or 'thank you for applying'. "
    "Say we came across their experience and have a role that may fit. "
    "The email may only mention requirements that have evidence. "
    "Questions may probe missing requirements, but must not claim the candidate has them. "
    'Reply ONLY with JSON: {"questions": ["..."], "email": "..."}'
)
TOP_N = 3


async def draft(state: RolePilotState) -> dict:
    settings = get_settings()
    scores = state.get("scores", {})
    top = sorted(scores, key=scores.get, reverse=True)[:TOP_N]
    drafts = {}
    async with httpx.AsyncClient() as client:
        for cand_id in top:
            evidence = state["evidence"][cand_id]
            resp = await client.post(
                f"{settings.openrouter_base_url}/chat/completions",
                headers={"Authorization": f"Bearer {settings.openrouter_api_key}"},
                json={
                    "model": settings.chat_model,
                    "temperature": 0.3,
                    "response_format": {"type": "json_object"},
                    "messages": [
                        {"role": "system", "content": DRAFT_PROMPT},
                        {
                            "role": "user",
                            "content": json.dumps(
                                {
                                    "requirements": state["requirements"],
                                    "evidence": evidence,
                                }
                            ),
                        },
                    ],
                },
                timeout=60,
            )
            resp.raise_for_status()
            data = json.loads(resp.json()["choices"][0]["message"]["content"])
            drafts[cand_id] = {"questions": data["questions"], "email": data["email"]}
    return {"drafts": drafts}


RECRUITER = "The RolePilot Team"
SUBJECT = "A role that matches your experience"


async def send(state: RolePilotState, config: RunnableConfig) -> dict:
    approval = state.get("approval", {})
    if approval.get("status") != "approved":
        return {"sent": []}
    thread_id = config["configurable"]["thread_id"]
    key = {"t": thread_id}
    sent = []
    async with get_sessionmaker()() as session:
        for cid in approval.get("selected_ids", []):
            c = (
                await session.execute(
                    text("SELECT full_name, email FROM candidates WHERE id = :id"),
                    {"id": cid},
                )
            ).one()
            # 1. Claim first. The UNIQUE constraint refuses a second claim.
            try:
                await session.execute(
                    text(
                        "INSERT INTO sent_emails (thread_id, candidate_id, to_email, subject) "
                        "VALUES (:t, :c, :e, :s)"
                    ),
                    {**key, "c": cid, "e": c.email, "s": SUBJECT},
                )
                await session.commit()
            except IntegrityError:
                await session.rollback()
                print(f"SKIP {cid}: already sent in run {thread_id}")
                continue
            # 2. Fill placeholders here, in Python. The LLM never saw the name.
            body = (
                f"Hi {c.full_name},\n\n"
                f"{state['drafts'][cid]['email'].strip()}\n\n"
                f"Best regards,\n{RECRUITER}"
            )
            # 3. Send. If it fails, release the claim so a retry can send it.
            try:
                await send_email(c.email, SUBJECT, body)
                sent.append(cid)
            except Exception as e:
                await session.execute(
                    text(
                        "DELETE FROM sent_emails WHERE thread_id = :t AND candidate_id = :c"
                    ),
                    {**key, "c": cid},
                )
                await session.commit()
                print(f"FAILED {cid}: {type(e).__name__}: {e}")
    return {"sent": sent}
