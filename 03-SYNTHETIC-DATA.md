# Step 3: Synthetic resumes and the answer key

**Goal of this step:** 30 realistic PDF resumes you can upload in the demo, and `eval/labels.json`,
an answer key that says, for each of the 10 eval questions, exactly which resumes have real evidence,
the exact line that proves it, and which resumes contain a trap that must NOT count.

Without this file, "our RAG works" is an opinion. With it, it is a number.

## The key idea: build the answer key first, then the PDFs from it

The design doc said "draft resumes with an LLM, then label them by hand". I changed that, and you should
know why. Hand labels drift: you edit a resume, forget the label, and your eval silently measures a bug.

Instead, every resume is assembled from a small library of tagged lines (`eval/bullets.py`):

| Kind | Example | Used for |
| --- | --- | --- |
| Positive, tagged `Q02` | "Wrote Kafka consumers that processed two million payment events per day." | Real evidence for Q02 |
| Hard negative, tagged `Q02` | "Published audit events to Kafka from a producer service." | Mentions Kafka but is NOT consumer work. Catches lazy keyword search |
| Hard negative, tagged `Q03` | "AWS Certified Cloud Practitioner (2023)." | A certificate is not deployment experience |
| Filler | "Estimated tasks and tracked progress in Jira." | Makes resumes realistic in length and adds noise |

The generator picks lines with a fixed random seed, writes the PDFs, and writes `labels.json` **from the
same choices**. The PDFs and the key cannot disagree. A test then opens every PDF and confirms each
labeled line is really in the text.

## What you build

| File | What it does | Java comparison |
| --- | --- | --- |
| `backend/eval/bullets.py` | The 10 questions and the tagged line library | A test-fixture class full of constants |
| `backend/scripts/generate_resumes.py` | Builds 30 profiles, renders PDFs with ReportLab, writes labels | A test-data builder |
| `backend/data/resumes/*.pdf` | Output: the 30 resumes | `src/test/resources` |
| `backend/data/profiles.json` | Output: the data each PDF came from | |
| `backend/eval/labels.json` | Output: the answer key | Expected values in an assertion |
| `backend/tests/test_synthetic_data.py` | Checks the key against the PDFs | |

## Do it yourself, in this order

1. **Add two libraries:** `uv add reportlab "pymupdf>=1.26,<2"`.
    - ReportLab writes PDFs and is pure Python, so it works on Windows. (WeasyPrint, which the design doc
      mentioned, needs GTK installed on Windows. Not worth the hour.)
    - PyMuPDF reads PDFs. We need it again in Step 4. **Pin it below 2.** I tried the latest 2.x: it now
      pulls in an AI layout package with `onnxruntime` and `numpy`, about 190 MB we do not need, which
      would also bloat your Docker image. Always look at what a new dependency drags in (`uv tree`).
2. **Write `eval/bullets.py`.** Read every positive and ask: "could this line also answer a *different*
   question?" (see the trap below). Add an empty `eval/__init__.py` so `eval` is a package.
3. **Write `scripts/generate_resumes.py`** and run `uv run python -m scripts.generate_resumes`.
   It prints, per question, how many resumes are relevant and how many are hard negatives.
4. **Open three PDFs** from `data/resumes/` and read them like a recruiter would. Do they look real?
5. **Write `tests/test_synthetic_data.py`**, then `uv run pytest -q` (expect `6 passed`) and
   `uv run ruff check .`.
6. **Commit the answer key, not the PDFs:**
   `git add . && git commit -m "Step 3: synthetic resumes and eval labels"`.
   `backend/data/resumes/` is gitignored on purpose: the PDFs are binary and rebuildable from the seed,
   so only `labels.json` (small, diffable, and what the grader scores against) is committed. Anyone can
   regenerate the PDFs with `uv run python -m scripts.generate_resumes`.

Running it prints the per-question tally. The seed is fixed, so a clean checkout reproduces this
exactly:

```
Q01: 15 relevant, 5 hard negatives
Q02: 17 relevant, 4 hard negatives
Q03: 14 relevant, 8 hard negatives
Q04: 11 relevant, 8 hard negatives
Q05: 15 relevant, 5 hard negatives
Q06: 15 relevant, 6 hard negatives
Q07: 11 relevant, 6 hard negatives
Q08: 11 relevant, 6 hard negatives
Q09: 12 relevant, 7 hard negatives
Q10: 12 relevant, 8 hard negatives

seed 42, 30 profiles, 1 roll(s) to satisfy counts_ok
profiles -> data\profiles.json
labels   -> eval\labels.json
pdfs     -> data\resumes  (30 written)
resume length: 13 to 28 lines, median 20
```

The ten questions behind those ids are Q01 CI/CD pipeline, Q02 Kafka consumers, Q03 AWS deployment,
Q04 database performance tuning, Q05 on-call and incidents, Q06 a shipped public API, Q07 mentoring,
Q08 infrastructure as code, Q09 vector or semantic search, Q10 Kubernetes in production.

If the numbers differ, something in `bullets.py` or the order of the random calls has changed: same
seed plus same code must give the same output.

## The trap I fell into while building this (read this one)

My first version had the line "Ran production workloads on AWS **EKS**", tagged only as AWS evidence (Q03).
But EKS is Kubernetes, so that line is *also* evidence for Q10 (Kubernetes in production).
The candidate would count as "not relevant" for Q10, and when our retrieval correctly found them, the eval
would have scored it as a mistake. Two more lines had the same problem (ECS, and "30 services" hinting at
microservices). I rewrote all three.

**Lesson:** an answer key is only as good as its exclusivity. Each positive line must answer exactly one
question. This kind of bug never shows up as an error; it just makes your scores quietly wrong.

## A correction to our eval plan

The design doc said "Recall@5 per candidate". That is meaningless here: a 1 to 2 page resume becomes only
2 to 4 chunks, so the right chunk is *always* in that candidate's top 5. The score would be 1.0 and prove
nothing. I updated the doc to measure two things instead:

- **Recall@20 across the whole pool:** for a question, search all 30 resumes; how many labeled evidence
  chunks are in the top 20?
- **Hit@1 per candidate:** when the Evidence Retriever searches one resume, is the top chunk the labeled one?

Always check that a metric *can* fail before you trust it passing.

## Things that will trip a Java developer

- **`random.Random(SEED)` vs `random.random()`.** The first is an object with its own state, like
  `new Random(42)` in Java. The module-level functions share one global state, so any other code calling
  them changes your results. Always pass your own `Random` object around.
- **Dicts keep insertion order** (since Python 3.7). That is why `QUESTIONS` prints Q01 to Q10 in order.
  In Java you would need a `LinkedHashMap`.
- **`-(-a // b)` is ceiling division.** `//` floors toward negative infinity, so negating twice rounds up.
  `math.ceil(a / b)` is clearer if you prefer it.
- **`Path(__file__).resolve().parents[1]`** finds `backend/` no matter which folder you run from. Use it
  instead of relative paths like `"../data"`, which break when the working directory changes.

## Check your understanding

1. Why are hard negatives more useful for testing than more positives?
2. Why does a test open the PDFs to look for each labeled line, if the labels came from the same data?
3. Give one more line that would be a good hard negative for Q04 (database performance tuning),
   and say what weak retrieval mistake it would catch.

## Next: Step 4

Ingestion: validate the upload, hash it, parse each page with PyMuPDF, split by section, chunk, tag skills,
and embed with OpenRouter. At the end, all 30 resumes are searchable in Postgres.
