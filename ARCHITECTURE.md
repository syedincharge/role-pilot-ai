# RolePilot AI: Architecture

GitHub draws these diagrams by itself from the Mermaid code blocks. No image files are needed.

## 1. The whole system

```mermaid
flowchart TB
    subgraph FE["Frontend"]
        UI["React + TypeScript<br/>App.tsx, localhost:5173"]
        VP["Vite dev proxy<br/>/api to 127.0.0.1:8000"]
        UI --> VP
    end

    subgraph BE["Backend: FastAPI"]
        R1["POST /runs<br/>start a run"]
        R2["GET /runs/{id}<br/>read the paused review"]
        R3["POST /runs/{id}/approve<br/>resume with selected_ids"]
        LS["lifespan:<br/>opens AsyncPostgresSaver once"]
    end

    VP --> R1 & R2 & R3

    subgraph LG["LangGraph workflow (StateGraph)"]
        direction LR
        N1["analyze_jd<br/>Job Analyst<br/>LLM"]
        N2["gather<br/>Evidence Retriever<br/>RAG + LLM judge"]
        N3["score<br/>Match Evaluator<br/>plain Python"]
        N4["draft<br/>Interview Prep<br/>LLM, top 3"]
        N5{{"approve<br/>interrupt()<br/>human decides"}}
        N6["send<br/>claim row, then SMTP"]
        N1 --> N2 --> N3 --> N4 --> N5 --> N6
    end

    R1 -->|"ainvoke: runs until the interrupt"| N1
    R3 -->|"Command(resume=decision)"| N5

    subgraph DB["Postgres 16 + pgvector (Docker)"]
        T1[("jobs")]
        T2[("candidates<br/>full_name, email")]
        T3[("resume_chunks<br/>content, page, section,<br/>embedding vector(1536)")]
        T4[("sent_emails<br/>UNIQUE (thread_id, candidate_id)")]
        T5[("checkpoint tables<br/>AsyncPostgresSaver")]
    end

    N2 <-->|"cosine search, top 40"| T3
    N5 -->|"names for the recruiter only"| T2
    N6 -->|"1. INSERT claim"| T4
    N6 -->|"name + email"| T2
    LS --- T5
    LG -.->|"state saved after every node"| T5

    subgraph EXT["External services"]
        OR["OpenRouter<br/>chat: openai/gpt-4o-mini<br/>embeddings: openai/text-embedding-3-small"]
        MT["Mailtrap sandbox SMTP"]
        LF["Langfuse tracing<br/>(planned, not wired)"]
    end

    N1 & N2 & N4 -->|"HTTPS"| OR
    N6 -->|"2. send via SMTP"| MT
    LG -.-> LF

    style LF stroke-dasharray: 5 5
```

## 2. The RAG pipeline

Ingestion runs once per job (`scripts.ingest_folder`). Retrieval runs inside `gather`, once per requirement.

```mermaid
flowchart LR
    subgraph ING["Ingestion: once per resume"]
        P1["PDF file"] --> P2["Parse with PyMuPDF<br/>reject bad files, hash for duplicates"]
        P2 --> P3["Split by section and page<br/>header skipped, max 300 words"]
        P3 --> P4["Redact<br/>name, email, phone, URL"]
        P4 --> P5["Embed<br/>text-embedding-3-small<br/>1536 dims"]
        P5 --> P6[("resume_chunks<br/>+ skill tags")]
    end

    subgraph RET["Retrieval: once per requirement"]
        Q1["Requirement<br/>e.g. 'kafka'"] --> Q2["Embed the requirement"]
        Q2 --> Q3["pgvector cosine search<br/>top 40 chunks for this job<br/>skills section excluded"]
        Q3 --> Q4["LLM judge, in parallel<br/>reads chunk text only<br/>returns relevant + exact quote"]
        Q4 --> Q5{"Quote really in<br/>the chunk?"}
        Q5 -->|"yes"| Q6["Evidence<br/>p1 experience: 'Wrote Kafka consumers...'"]
        Q5 -->|"no"| Q7["Rejected<br/>hallucination guard"]
    end

    P6 --> Q3
```

**Why each step:**
- **Chunks never cross a page,** so every citation's page number is right.
- **The header is skipped and names are redacted,** so the model judges evidence, not the person.
- **The skills section is excluded from search.** "Kafka" in a skills list is a claim. "Wrote Kafka consumers" is evidence.
- **Wide retrieval, strict judge.** Search is cheap, so it takes 40 chunks. The judge throws most of them away. Raising k from 20 to 40 moved recall from 0.68 toward 0.94.
- **The quote check is code, not a prompt.** A prompt asks politely. A string check always runs.

## 3. One run, step by step

```mermaid
sequenceDiagram
    actor R as Recruiter
    participant UI as React UI
    participant API as FastAPI
    participant G as LangGraph
    participant DB as Postgres
    participant LLM as OpenRouter
    participant M as Mailtrap

    R->>UI: Paste JD, click "Find candidates"
    UI->>API: POST /runs {job_id: 809, jd_text}
    API->>G: ainvoke(thread_id = job809-xxxx)
    G->>LLM: analyze_jd: JD to 3-6 requirements
    loop each requirement
        G->>DB: vector search, top 40 chunks
        G->>LLM: judge each chunk (parallel)
    end
    G->>G: score = share of requirements with evidence
    G->>LLM: draft questions + email body (top 3)
    G->>DB: checkpoint saved, paused at approve
    API-->>UI: {thread_id, review}
    R->>UI: Tick candidate, click "Approve and send"
    UI->>API: POST /runs/{id}/approve {selected_ids}
    API->>G: Command(resume = decision)
    G->>DB: INSERT sent_emails (claim)
    G->>M: SMTP send: greeting with full name + body + sign-off
    API-->>UI: {sent: [...]}
    R->>UI: Approve the same run again
    UI->>API: POST /runs/{id}/approve
    API-->>UI: 404, the run is not waiting for approval
```

## 4. Graph state

The state is one `TypedDict`. Each node returns only the keys it changed, and LangGraph merges them.

| Key | Written by | Shape |
|---|---|---|
| `job_id`, `jd_text` | the API | `int`, `str` |
| `requirements` | `analyze_jd` | `list[str]`, 3 to 6 items |
| `evidence` | `gather` | `{candidate_id: {requirement: [quotes]}}` |
| `scores` | `score` | `{candidate_id: 0.0 to 1.0}` |
| `drafts` | `draft` | `{candidate_id: {"questions": [...], "email": str}}` |
| `approval` | `approve` (from the human) | `{"status", "selected_ids", "notes"}` |
| `sent` | `send` | `list[int]` |

## 5. Three guards against duplicate emails

| Layer | Guard | What it stops |
|---|---|---|
| UI | The button is disabled while a request runs | Double clicks |
| API | `approve` must be in `snapshot.next`, otherwise 404 | Approving a finished run |
| Database | `UNIQUE (thread_id, candidate_id)` on `sent_emails`, claimed **before** sending | Two requests racing. Only one INSERT can win. |

If SMTP fails after the claim, `send` deletes the claim so a retry can send. That makes sending **at most once** per candidate per run.

## 6. What the LLM sees, and what it never sees

| Sees | Never sees |
|---|---|
| The job description | Candidate names |
| Redacted resume chunks | Emails, phone numbers, URLs |
| Requirements and quoted evidence | `resume_text` (the full, unredacted resume) |

The recruiter does see names, in the review screen. Those come from the database, not from the model.
