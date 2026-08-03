# PaperLens

**PaperLens** is an AI-powered academic paper reviewer. Upload a PDF and it ingests
the paper into a retrieval index, simulates a panel of reviewer personas that
critique it over traceable retrieval, fact-checks the paper's claims against the web,
and returns a publishability verdict with concrete suggestions.

Every answer is grounded in retrieved chunks, and every retrieval is logged — so you
can see *why* the reviewers reached their verdict, not just the verdict.

---

## Architecture

```mermaid
flowchart LR
    U["User"] --> FE["Next.js frontend (web/)"]
    FE -- "REST: /analyze · /runs · /runs/:id · /runs/:id/traces" --> API["FastAPI backend"]
    API --> PIPE["LangGraph pipeline"]

    PIPE --> EMB["bge-m3 embeddings — local, CPU"]
    PIPE --> DB[("Supabase Postgres + pgvector")]
    DB --> RR["Cohere rerank-v3.5"]
    PIPE --> GROQ["Groq — llama-3.3-70b, qwen3.6-27b"]
    PIPE --> GEM["Gemini 2.5 Flash"]
    PIPE --> SR["Web search — Tavily, ArXiv, Scholar"]
```

The backend is a FastAPI service that runs long reviews as `BackgroundTasks`, writing
status and traces to Postgres as it goes. The frontend polls `GET /runs/{id}` and
`GET /runs/{id}/traces`, so the processing screen shows real retrieval activity
instead of a spinner. Each LLM call names a `(provider, model)` pair and is paced by
a rate limiter with SDK-level backoff, since both providers are used on their free
tiers.

---

## How a review runs

```mermaid
flowchart TD
    A["Upload PDF"] --> B["Ingest — parse (pymupdf4llm + OCR fallback) → chunk → bge-m3 embed → pgvector"]
    B --> QA
    B --> FC

    subgraph QA ["QA branch"]
        direction TB
        Q1["Generate reviewer personas"] --> Q2["Generate questions per section"]
        Q2 --> Q3["Decompose into YES/NO sub-queries"]
        Q3 --> Q4["Answer over hybrid retrieval"]
        Q4 --> Q5["Compile into prose answers"]
        Q5 --> Q6["Critique per reviewer"]
        Q6 --> Q7["Summarise publishability"]
    end

    subgraph FC ["Fact-check branch"]
        direction TB
        F1["Extract 5 key claims"] --> F2["Web + academic search"]
        F2 --> F3["Likert 1–5 score vs evidence"]
    end

    Q7 --> M["Combine results"]
    F3 --> M
    M --> DONE["Verdict + fact score + suggestions"]
```

The two branches fan out from `START` **in parallel** via LangGraph
([`core/pipeline.py`](paperlens/app/core/pipeline.py)) and join at
`combine_results_node`. Ingestion happens once per run; every agent afterwards
retrieves by `paper_id`.

---

## The agents

The **QA branch** ([`agents/persona.py`](paperlens/app/agents/persona.py),
[`answer.py`](paperlens/app/agents/answer.py)) is two sub-graphs chained by
[`critic.py`](paperlens/app/agents/critic.py) — `generate_questions` → `generate_answers`:

| Agent | Role |
| --- | --- |
| **Reviewer personas** | Generate N distinct reviewer specialisations for the topic, each with prior personas in context so no two overlap. |
| **Question generator** | One review question per `(reviewer, section)` pair in a single call. |
| **Sub-query decomposer** | Breaks each question into 3 atomic YES/NO sub-queries — binary probes retrieve sharper chunks than open questions. |
| **Answerer** | Answers all sub-queries of a question in **one batched call** over hybrid retrieval, strictly grounded in the retrieved context. |
| **Compiler** | Synthesises the YES/NO evidence into a concise prose answer per question (binary evidence → synthesis reduces hallucination). |
| **Critic** | Turns each reviewer's `(question, answer)` set into a `{publishability, suggestions}` assessment. |
| **Summary** | Aggregates all reviewers into one final verdict + unified suggestions. |

The **fact-check branch** ([`agents/checker.py`](paperlens/app/agents/checker.py)) runs
as a LangGraph loop (`paper_parser` → `parse_claims` → `generate_query` → `search_web`
→ `verify_claim`, looping until every claim is scored): extract the 5 most important
claims via RAG → search (Tavily primary, ArXiv + Google Scholar as top-up) → score each
claim 1–5 on a Likert scale against the evidence. Claims with no evidence are excluded
from the mean rather than scored 0; `is_factual = average > 3`.

### Model routing

Per-task routing lives in [`config/models.py`](paperlens/app/config/models.py)
(`TASK_MODELS`, plus `ANSWERER_MODEL` / `COMPILER_MODEL`), resolved per call by
`chat.llm_for(task)`:

| Task | Model | Provider |
| --- | --- | --- |
| Reviewer personas | `gemini-2.5-flash` | Gemini |
| Question / sub-query generation | `qwen3.6-27b` (reasoning off) | Groq |
| Answerer — binary YES/NO grounding | `llama-3.3-70b-versatile` | Groq |
| Compiler — prose synthesis | `llama-3.3-70b-versatile` | Groq |
| Critic | `gemini-2.5-flash` | Gemini |
| Summary / final verdict | `gemini-2.5-flash` | Gemini |
| Fact-check Likert scorer | `llama-3.3-70b-versatile` | Groq |

`qwen3.6-27b` is a reasoning model, so it is invoked with `reasoning_effort="none"` —
otherwise it leaks `<think>` blocks that break JSON parsing. Gemini 2.5 Flash is
likewise run with `thinking_budget=0` for clean, fast structured output.

---

## Retrieval (RAG)

- **Parsing** — `pymupdf4llm` renders each page to markdown (preserving reading order,
  headings and tables); pages with little/no text fall back to Tesseract OCR.
  A `docling` backend is available behind `PARSER_BACKEND=docling`.
- **Chunking** — heading-aware, ~512 tokens with 64-token overlap.
- **Embeddings** — `BAAI/bge-m3` (1024-dim), run locally on CPU (no API cost).
- **Store** — Supabase Postgres + `pgvector`; a `hybrid_search` RPC fuses dense
  vector similarity with lexical search via Reciprocal Rank Fusion, returning 20
  candidates.
- **Rerank** — candidates are reranked with **Cohere `rerank-v3.5`**, keeping the best
  5. If the rerank call fails, the RRF order is used as-is.
- **Traces** — every retrieval (query, sub-query, chunk ids, latency, answer) is
  written to `retrieval_traces`, which the UI surfaces live and after the run.

---

## Frontend

`web/` is a **Next.js 16 / React 19 / Tailwind v4** app (light "Apple-Glass" theme,
Motion for transitions). Flow: upload → live processing view (phase stepper + a
downward-streaming box of reviewer questions) → review dashboard (publishability
verdict, fact score, reviewer suggestions, and the retrieval-trace accordion).

### Demo mode

Set by `NEXT_PUBLIC_DEMO_MODE` (**on by default**). In demo mode `web/lib/api.ts`
serves every call from canned data in [`web/lib/demo.ts`](web/lib/demo.ts) — **no
backend, no network, no API keys**. It pre-seeds two finished showcase runs
(*Attention Is All You Need* and *BERT*) with polished positive reviews, so the app
runs standalone for a presentation. Set `NEXT_PUBLIC_DEMO_MODE=0` in `web/.env.local`
to talk to the real FastAPI backend.

---

## Setup

### Backend

```bash
conda create -n paperlens python=3.11
conda activate paperlens
pip install -r requirements.txt
cp .env.example .env          # fill in your keys
```

Apply the SQL migrations (`supabase_schema.sql`, `supabase_migration_*.sql`) to your
Supabase project, then run the API:

```bash
python -m uvicorn paperlens.api.main:app --port 8077
```

Tesseract must be installed separately for OCR fallback. A legacy Streamlit entry
point (`streamlit_app.py`) also exists.

### Frontend

```bash
cd web
npm install
npm run dev        # http://localhost:3000  (demo mode is on by default)
```

To drive the real backend instead of demo data, set `NEXT_PUBLIC_DEMO_MODE=0` (and
`NEXT_PUBLIC_API_BASE`, default `http://127.0.0.1:8077`) in `web/.env.local`.

---

## API

| Method | Endpoint | Purpose |
| --- | --- | --- |
| `GET` | `/health` | Readiness + which required env vars are missing. |
| `POST` | `/analyze` | Multipart PDF upload (max 25 MB) → `{run_id, status}`. |
| `GET` | `/runs?limit=` | Recent runs. |
| `GET` | `/runs/{id}` | Run status, verdict, fact score, suggestions, token usage. |
| `DELETE` | `/runs/{id}` | Delete a run. |
| `GET` | `/runs/{id}/traces` | Retrieval traces for the run. |

---

## Environment variables

See [`.env.example`](.env.example).

| Variable | Purpose |
| --- | --- |
| `GROQ_API_KEY` | Groq LLM calls (grounding, synthesis, question generation, scoring). |
| `GEMINI_API_KEY` | Gemini calls (personas, critic, summary). |
| `COHERE_API_KEY` | Reranking. |
| `TAVILY_API_KEY` | Web search for fact-checking. |
| `SERPAPI_API_KEY` | Google Scholar search. |
| `SUPABASE_URL`, `SUPABASE_SERVICE_KEY` | pgvector store + run/trace persistence. |
| `FRONTEND_ORIGIN` | Extra CORS origin when the frontend is deployed. |
| `LANGSMITH_*` | Optional tracing. |

---

## Project structure

```text
paperlens/
├── api/              # FastAPI app (main.py), request/response schemas
├── app/
│   ├── agents/       # LangGraph nodes: persona, answer, critic, checker
│   ├── core/         # pipeline, graph state models, schemas
│   ├── rag/          # parsing, chunking, embedding, pgvector store, scoring, search
│   ├── utils/        # LLM client resolution + prompt helpers
│   ├── config/       # model routing + YAML prompts
│   └── service.py    # shared ingest + review orchestration
web/                  # Next.js frontend (App Router) + demo mode
benchmark/            # evaluation dataset + runner scripts
docs/                 # architecture report + interview handbook (LaTeX + PDF)
supabase_*.sql        # database schema + migrations
streamlit_app.py      # legacy Streamlit entry point
requirements.txt
```

---

## Notes & limitations

- Judges only what is *in* the paper — it cannot assess novelty against unseen prior work.
- Fact-check quality depends on live search availability (Tavily / ArXiv / Scholar).
- Free-tier LLM rate limits pace real runs; request pacing and batched answering
  mitigate this, but a full review still takes minutes.
- OCR requires a local Tesseract install.
