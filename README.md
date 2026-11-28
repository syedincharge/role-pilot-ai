# RolePilot AI

AI recruiting workflow assistant: job description + PDF resumes in, evidence-cited shortlist,
interview questions and approved outreach out. Built with LangGraph, FastAPI and Postgres + pgvector.

## Run locally (Day 1)

```bash
cp .env.example .env            # then put your OpenRouter key in .env
docker compose up -d db         # Postgres 16 + pgvector
cd backend
uv sync                         # install Python dependencies into .venv
uv run uvicorn app.main:app --reload
curl localhost:8000/health      # expect "status": "ok" and a pgvector version
```

Step-by-step build notes live in [docs/steps](docs/steps).
