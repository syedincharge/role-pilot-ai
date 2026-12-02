# RolePilot AI

AI recruiting workflow assistant: job description + PDF resumes in, evidence-cited shortlist,
interview questions and approved outreach out. Built with LangGraph, FastAPI and Postgres + pgvector.

## Run locally

```bash
cp .env.example .env            # then put your OpenRouter key in .env
docker compose up -d db         # Postgres 16 + pgvector
cd backend
uv sync                         # install Python dependencies into .venv
uv run uvicorn app.main:app --reload
curl localhost:8000/health      # expect "status": "ok" and a pgvector version
```

# Description

Job description + resumes in → evidence-backed shortlist, interview questions and outreach drafts out.
A recruiter approves before any email is sent.

**Stack:** LangGraph · FastAPI · Postgres + pgvector · OpenRouter (gpt-4o-mini, text-embedding-3-small) · React + TypeScript (Vite) · Mailtrap sandbox

## How it works
`analyze_jd → gather → score → draft → approve (human pause) → send`
- **analyze_jd:** turns the JD into 3-6 checkable requirements.
- **gather:** pgvector search + an LLM judge that quotes resume evidence for each requirement.
- **score:** the share of requirements with evidence.
- **draft:** interview questions + email body. The LLM never sees names or emails.
- **approve:** the graph pauses (checkpointed in Postgres) until the recruiter picks candidates.
- **send:** Python adds the name and sign-off; a `UNIQUE(thread_id, candidate_id)` row is claimed before sending, so no duplicates.

## Run locally (Windows)
Needs Docker, Python 3.12 + uv, Node 20+.

```
copy .env.example .env          :: add the OpenRouter key and Mailtrap credentials
docker compose up -d db
cd backend
uv sync
uv run alembic upgrade head
<<INGEST COMMAND>>
uv run uvicorn app.main:app --reload
```
In a second terminal:
```
cd frontend
npm install
npm run dev
```
Open http://localhost:5173.

## Demo
1. Paste a JD and click **Find candidates** (about 1 minute).
2. Review the 3 candidates: score, quoted evidence, draft email.
3. Tick one and click **Approve and send**. Check Mailtrap.
4. Approving the same run again returns 404, and the DB constraint blocks any duplicate.

## Known limits
- Scores tie often (e.g. 11 candidates at 0.67).
- A draft may ask about a skill the candidate lacks (phrased as a question).
- 404 should be 409 for an already-finished run.
- Setup assumes job 809 already exists in `jobs`; there is no seed script yet.
