# React + TypeScript + Vite

This template provides a minimal setup to get React working in Vite with HMR and some ESLint rules.

Currently, two official plugins are available:

- [@vitejs/plugin-react](https://github.com/vitejs/vite-plugin-react/blob/main/packages/plugin-react) uses [Oxc](https://oxc.rs)
- [@vitejs/plugin-react-swc](https://github.com/vitejs/vite-plugin-react/blob/main/packages/plugin-react-swc) uses [SWC](https://swc.rs/)

## React Compiler

The React Compiler is not enabled on this template because of its impact on dev & build performances. To add it, see [this documentation](https://react.dev/learn/react-compiler/installation).

## Expanding the ESLint configuration

If you are developing a production application, we recommend updating the configuration to enable type-aware lint rules:

```js
export default defineConfig([
  globalIgnores(['dist']),
  {
    files: ['**/*.{ts,tsx}'],
    extends: [
      // Other configs...

      // Remove tseslint.configs.recommended and replace with this
      tseslint.configs.recommendedTypeChecked,
      // Alternatively, use this for stricter rules
      tseslint.configs.strictTypeChecked,
      // Optionally, add this for stylistic rules
      tseslint.configs.stylisticTypeChecked,

      // Other configs...
    ],
    languageOptions: {
      parserOptions: {
        project: ['./tsconfig.node.json', './tsconfig.app.json'],
        tsconfigRootDir: import.meta.dirname,
      },
      // other options...
    },
  },
])

```

You can also install [eslint-plugin-react-x](https://npmx.dev/package/eslint-plugin-react-x) and [eslint-plugin-react-dom](https://npmx.dev/package/eslint-plugin-react-dom) for React-specific lint rules:

```js
// eslint.config.js
import reactX from 'eslint-plugin-react-x'
import reactDom from 'eslint-plugin-react-dom'

export default defineConfig([
  globalIgnores(['dist']),
  {
    files: ['**/*.{ts,tsx}'],
    extends: [
      // Other configs...
      // Enable lint rules for React
      reactX.configs['recommended-typescript'],
      // Enable lint rules for React DOM
      reactDom.configs.recommended,
    ],
    languageOptions: {
      parserOptions: {
        project: ['./tsconfig.node.json', './tsconfig.app.json'],
        tsconfigRootDir: import.meta.dirname,
      },
      // other options...
    },
  },
])

```
# RolePilot AI

**A LangGraph hiring workflow.** Give it a job description. It finds the candidates whose resumes actually prove the requirements, quotes the evidence, writes interview questions and an outreach email, and then **stops and waits for a recruiter to approve** before any email is sent.

## Run locally
- Runs locally with Docker (Postgres + pgvector + a checkpointer). It is not deployed.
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

## Demo
1. Paste a JD and click **Find candidates** (about 1 minute).
2. Review the 3 candidates: score, quoted evidence, draft email.
3. Tick one and click **Approve and send**. Check Mailtrap.
4. Approving the same run again returns 404, and the DB constraint blocks any duplicate.


  ## 1. The problem

Recruiters get dozens of resumes per role. Keyword search finds every resume that *mentions* "Kafka", including "currently learning Kafka" and "compared Kafka with RabbitMQ in a document". A plain chatbot summary is worse: it can invent skills, and you cannot check where a claim came from.

RolePilot answers a narrower, more useful question: **"Who has evidence that they did this, and where exactly does it say so?"** Every match comes with a quote and a page number. A human makes the final call, and the system can never email the same candidate twice for the same run.

## 2. Features

- **JD to requirements.** An LLM turns free-text job descriptions into 3 to 6 checkable requirements (for example `kafka`, `aws deployment`). Fewer than 3 is an error, not a thin shortlist.
- **Evidence-backed shortlist (RAG).** Resume chunks are searched with pgvector, and an LLM judge keeps only chunks that prove the requirement. Each hit is a quote like `p1 experience: Deployed and operated production services on AWS for three years`.
- **Hallucination guard.** The judge must return an exact quote. Code checks the quote really appears in the chunk. If not, the verdict is thrown away.
- **Scoring.** Each candidate's score is the share of requirements with evidence (`1.0` = all of them).
- **Interview questions and outreach email** for the top 3 candidates.
- **Human approval.** The graph pauses at an `interrupt`. The pause is saved in Postgres, so it survives a server restart.
- **Safe sending.** Mailtrap sandbox SMTP. Each email is "claimed" in the database before it is sent, so a duplicate is impossible.
- **Privacy guardrail.** Names, emails, phone numbers and URLs are redacted before anything reaches the embedding model or the LLM. The LLM never sees who the candidate is.
- **React frontend.** One page: paste JD, review candidates, tick, approve.
- **Measured retrieval.** An eval over 30 synthetic resumes with planted "trap" lines: recall 0.94, precision 0.99, 0 traps.

## 3. Architecture

Full diagram and explanation: [architecture.md](architecture.md).

```mermaid
flowchart LR
    UI["React + TS (Vite)<br/>localhost:5173"] -->|"/api proxy"| API["FastAPI<br/>POST /runs<br/>GET /runs/{id}<br/>POST /runs/{id}/approve"]
    API --> G

    subgraph G["LangGraph workflow"]
        direction LR
        A["analyze_jd<br/>Job Analyst"] --> B["gather<br/>Evidence Retriever"] --> C["score<br/>Match Evaluator"] --> D["draft<br/>Interview Prep"] --> E{{"approve<br/>interrupt: human"}} --> F["send"]
    end

    B <-->|"vector search + LLM judge"| PG[("Postgres + pgvector")]
    G <-->|"checkpoints"| PG
    F -->|"claim row first"| PG
    A & B & D -->|"chat + embeddings"| OR["OpenRouter<br/>gpt-4o-mini<br/>text-embedding-3-small"]
    F -->|"SMTP"| MT["Mailtrap sandbox"]
```

### The agents

| Node | Role | Uses an LLM? | What it decides |
|---|---|---|---|
| `analyze_jd` | Job Analyst | Yes | Which 3 to 6 requirements the JD really asks for |
| `gather` | Evidence Retriever | Yes (judge) | Which resume chunks prove each requirement |
| `score` | Match Evaluator | No, plain Python | Share of requirements with evidence |
| `draft` | Interview Prep / Outreach | Yes | 3 interview questions and an email body per top candidate |
| `approve` | Human in the loop | No | Pauses the graph until the recruiter picks candidates |
| `send` | Mailer | No | Claims a `sent_emails` row, then sends via SMTP |

`score` is deliberately not an LLM. Counting is exact work, and exact work belongs in code.

## 4. Technology choices

| Choice | Why |
|---|---|
| **LangGraph** | Built-in `interrupt` plus a Postgres checkpointer give a real, restart-safe human approval step. |
| **FastAPI** | Async, typed request bodies with Pydantic, and free `/docs` for testing the API. |
| **Postgres + pgvector** | One database for app data, vectors and checkpoints. One fewer service to run than a separate vector DB. |
| **OpenRouter** | One API key for both chat and embeddings models. |
| **gpt-4o-mini** | Cheap and fast enough for many small judge calls (about 40 per requirement). |
| **text-embedding-3-small (1536 dims)** | Good quality for its price, and works through OpenRouter. |
| **SQLAlchemy + Alembic** | Versioned schema migrations, like Flyway in the Java world. |
| **uv** | Fast Python installs, with a lock file for repeatable setups. |
| **Mailtrap sandbox** | Real SMTP, but nothing reaches a real inbox. Safe for a demo. |
| **React + TypeScript + Vite** | Typed frontend with a dev proxy, so there is no CORS setup. |
| **Synthetic resumes (reportlab)** | 30 PDFs with known answers, so retrieval can be measured, not guessed. |

## 5. Setup (Windows `cmd`)

**You need:** Docker Desktop, Python 3.12 with [uv](https://docs.astral.sh/uv/), Node 20+, an OpenRouter API key, and a free Mailtrap sandbox inbox.

**1. Environment file**, from the repo root:
```
copy .env.example .env
```
Fill in `OPENROUTER_API_KEY`, `MAILTRAP_USER` and `MAILTRAP_PASSWORD`. Never commit `.env`.

**2. Database:**
```
docker compose up -d db
```

**3. Backend**, one-time setup:
```
cd backend
uv sync
uv run alembic upgrade head
uv run python -m scripts.setup_checkpointer
```
The last command creates LangGraph's checkpoint tables. It should print `checkpoint tables created`.

**4. Job and resumes (fresh database only).** The frontend uses job id `809`, so the job must exist with that id. This SQL is a sketch, not yet tested on a fresh database. Check the user and database names in `docker-compose.yml` first:
```
docker compose exec db psql -U rolepilot -d rolepilot -c "INSERT INTO users (id, email, full_name) VALUES (1, 'recruiter@example.com', 'Demo Recruiter'); INSERT INTO jobs (id, owner_id, title, description) VALUES (809, 1, 'Senior Backend Engineer', 'Kafka, AWS, Kubernetes');"
```
Then load the 30 synthetic resumes (from `backend`):
```
uv run python -m scripts.ingest_folder --job-id 809
```
It reads `data\resumes` by default. If that folder is empty, run `uv run python -m scripts.generate_resumes` first.

## 6. How to run

**Terminal 1**, the API (from `backend`):
```
uv run uvicorn app.main:app --reload
```
API docs: http://127.0.0.1:8000/docs

**Terminal 2**, the frontend (from `frontend`):
```
npm install
npm run dev
```
Open http://localhost:5173.

### API

| Method | Path | Body | Returns |
|---|---|---|---|
| POST | `/runs` | `{"job_id": 809, "jd_text": "..."}` | `{thread_id, review}`. The run is now paused at `approve`. |
| GET | `/runs/{thread_id}` | | The same review, with no LLM calls. 404 if the run is not paused at `approve`. |
| POST | `/runs/{thread_id}/approve` | `{"selected_ids": [806]}` | 200 `{thread_id, sent}`. 400 for an id with no draft (the run stays paused). 404 if the run is finished. |

## 7. Demo walkthrough

1. Open http://localhost:5173. The JD box is pre-filled: *Senior backend engineer. Must run Kafka in production, deploy on AWS, and operate Kubernetes.*
2. Click **Find candidates**. Four agents run, which takes about a minute.
3. Review the 3 candidate cards: the score, one quote per requirement with its page, and the draft email.
4. Tick one candidate and click **Approve and send**. The status shows `Emails sent to: <id>`.
5. Open the Mailtrap inbox. The email starts `Hi <full name>,` and ends `The RolePilot Team`.
6. Try to send again for the same run. The API returns 404, and the database's `UNIQUE (thread_id, candidate_id)` would block it anyway.

## 8. Engineering decisions worth knowing

- **The LLM reads chunks only.** It never gets names, emails or `resume_text`. Python adds the greeting from `candidates.full_name` and the sign-off.
- **"If it must be exact, code does it. If it can vary, the LLM does it."** Greeting, sign-off and scoring are code. Wording is the LLM.
- **At-most-once sending.** `send` inserts a `sent_emails` row *before* sending. If SMTP fails, the row is deleted so a retry can send. If two requests race, the unique constraint lets only one win.
- **Defense in depth against duplicates:** the UI disables the button while busy, the API refuses runs that are not paused at `approve`, and the database constraint is the final guard.
- **The checkpointer opens once,** in FastAPI's `lifespan`, like a connection-pool bean. It is not opened per request.
- **Blocking SMTP runs in a thread** (`asyncio.to_thread`), so it does not freeze the event loop.
- **The skills section is skipped in search.** A skills list is a claim, not evidence.

## 9. Retrieval evaluation

30 synthetic resumes, 10 questions, with labelled true evidence and "trap" lines (for example *"Compared Kafka against RabbitMQ in a design document"*).

| | Start | Final |
|---|---|---|
| Recall | 0.68 | **0.94** |
| Precision | 0.94 | **0.99** |
| Traps accepted | 3 | **0** |

The biggest gains came from retrieving wider (k from 20 to 40) and a stricter judge prompt. **Caveat:** the judge prompt was tuned on the same 10 questions it is measured on, so this is optimistic. A held-out question set is the next step.

## 10. Lessons learned

- **Wording changes results.** Same data, same judge: the requirement "used Kafka" found 12 candidates, but "ran kafka in production" found 5. The analyst and the judge were both adding strictness. Now the analyst names the skill plainly and the judge decides whether the person did it.
- **LLMs hallucinate even with evidence.** One draft claimed AWS experience for a candidate with no AWS evidence.
- **More prompt rules can break other rules.** Adding a "cold outreach" rule made the model drop the `{name}` placeholder. The fix was to move the greeting and sign-off into Python.
- **A crashed run leaves a checkpoint.** Resume logic must check that the run is paused at `approve`, not just that it exists.

## 11. Known limits

- Scores tie often, for example many candidates at 0.67. Ties are not broken.
- A draft email may ask about a skill the candidate has no evidence for. It is phrased as a question, but it is still a weakness.
- A finished run returns **404**. **409 Conflict** would be more accurate.
- Job 809 must exist before ingesting. There is no seed script, only the SQL in step 4.
- The frontend hardcodes job 809 and shows only the first quote per requirement. Interview questions are generated but not shown in the UI (they are in the API response).
- Not deployed. Langfuse tracing was planned but is not wired in.
- Redaction is regex-based. It removes names and contact details, but a university or company name can still hint at background.

## 12. Project structure

```
role-api/
├── docker-compose.yml        Postgres 16 + pgvector
├── backend/
│   ├── app/
│   │   ├── main.py           FastAPI app and the 3 run endpoints
│   │   ├── config.py         settings from .env
│   │   ├── models.py         SQLAlchemy tables
│   │   ├── mailer.py         Mailtrap SMTP
│   │   ├── ingest/           PDF parse, chunk, redact, embed
│   │   ├── retrieval/        pgvector search, LLM judge, shortlist
│   │   └── graph/            state.py, nodes.py, graph.py
│   ├── migrations/           Alembic
│   ├── scripts/              ingest_folder, setup_checkpointer, run_graph, eval_retrieval
│   ├── data/resumes/         30 synthetic PDFs
│   └── eval/labels.json      answer key for the eval
└── frontend/                 React + TS (Vite), src/App.tsx
```

