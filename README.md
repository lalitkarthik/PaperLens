# PaperLens

**PaperLens** is an AI-powered academic paper reviewer. Upload a PDF and it ingests
the paper into a local retrieval index, simulates a panel of reviewer personas that
critique it over traceable retrieval, fact-checks the paper's claims against the web,
and returns a publishability verdict with concrete suggestions.

Every answer is grounded in retrieved chunks, and every retrieval is logged — so you
can see *why* the reviewers reached their verdict, not just the verdict.

---

## Architecture

```mermaid
flowchart LR
    U["User"] --> FE["Next.js frontend (web/)"]
    FE -- "REST: /analyze /runs /traces /eval" --> API["FastAPI backend"]
    API --> PIPE["LangGraph pipeline"]

    PIPE --> EMB["bge-m3 embeddings — local, CPU"]
    PIPE --> DB[("Supabase Postgres + pgvector")]
    DB --> RR["Cohere rerank-v3.5"]
    PIPE --> GROQ["Groq pool — llama-3.3-70b, qwen3.6-27b"]
    PIPE --> GEM["Gemini pool — 2.5 Flash"]
    PIPE --> SR["Web search — Tavily, ArXiv, Scholar"]

    API --> EVAL["RAGAS eval — faithfulness, answer relevancy"]
    EVAL --> DB
```

The backend is a FastAPI service that runs long reviews as background tasks; the
frontend polls run status and streams retrieval activity while the pipeline works.
LLM traffic is spread across **two key pools** (Groq + Gemini) with per-key rate
limiters and self-healing quarantine of dead keys, so one throttled/blocked account
can't stall a run.

---

## How a review runs

```mermaid
flowchart TD
    A["Upload PDF"] --> B["Ingest — parse (PyMuPDF + OCR fallback) → chunk → bge-m3 embed → pgvector"]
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
    DONE -. on demand .-> RAGAS["RAGAS eval"]
```

The two branches run **in parallel** via LangGraph and merge into a single
`PaperReview`. Ingestion happens once per run; every agent afterwards retrieves by
`paper_id`.

---

## The agents

The **QA branch** ([`paperlens/app/agents/persona.py`](paperlens/app/agents/persona.py),
[`answer.py`](paperlens/app/agents/answer.py)):

| Agent | Role |
| --- | --- |
| **Reviewer personas** | Generate N distinct reviewer specialisations for the topic, each with prior personas in context so no two overlap. |
| **Question generator** | One review question per `(reviewer, section)` pair in a single call. |
| **Sub-query decomposer** | Breaks each question into ~3 atomic YES/NO sub-queries — binary probes retrieve sharper chunks than open questions. |
| **Answerer** | Answers all sub-queries of a question in **one batched call** over hybrid retrieval, strictly grounded in the retrieved context. |
| **Compiler** | Synthesises the YES/NO evidence into a concise prose answer per question (binary evidence → synthesis reduces hallucination). |
| **Critic** | Turns each reviewer's `(question, answer)` set into a `{publishability, suggestions}` assessment. |
| **Summary** | Aggregates all reviewers into one final verdict + unified suggestions. |

The **fact-check branch** ([`agents/checker.py`](paperlens/app/agents/checker.py)) runs
as a LangGraph loop: extract 5 key claims via RAG → search (Tavily primary, ArXiv +
Google Scholar as top-up) → score each claim 1–5 on a Likert scale against the
evidence. Claims with no evidence are excluded from the mean rather than scored 0;
`is_factual = average > 3`.

### Model routing

Per-task routing lives in [`config/models.py`](paperlens/app/config/models.py):

| Task | Model | Provider |
| --- | --- | --- |
| Reviewer personas, critic, summary | `gemini-2.5-flash` | Gemini |
| Question / sub-query generation | `qwen3.6-27b` (reasoning off) | Groq |
| Answerer + compiler (grounding) | `llama-3.3-70b-versatile` | Groq |
| Fact-check Likert scorer | `llama-3.3-70b-versatile` | Groq |
| RAGAS judge | `llama-3.3-70b-versatile` | Groq |

---

## Retrieval (RAG)

- **Parsing** — `pymupdf4llm` renders each page to markdown (preserving reading order,
  headings and tables); pages with little/no text fall back to Tesseract OCR.
- **Chunking** — heading-aware, ~512 tokens with 64-token overlap.
- **Embeddings** — `BAAI/bge-m3` (1024-dim), run locally on CPU (no API cost).
- **Store** — Supabase Postgres + `pgvector`; a `hybrid_search` RPC fuses dense
  vector similarity with BM25 lexical search via Reciprocal Rank Fusion.
- **Rerank** — the top candidates are reranked with **Cohere `rerank-v3.5`**, keeping
  the best 5.
- **Traces** — every retrieval (query, sub-query, chunk ids, ranks, latency, answer)
  is written to `retrieval_traces`, which the UI surfaces live and after the run.

## Evaluation (RAGAS)

On demand, a run's compiler traces (question → retrieved chunks → answer) are scored
with **faithfulness** and **answer relevancy** ([`eval/ragas_eval.py`](paperlens/app/eval/ragas_eval.py)),
judged by Groq `llama-3.3-70b` with bge-m3 embeddings, and stored in the `evals` table.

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

## Environment variables

See [`.env.example`](.env.example). Keys are pooled — each variable takes a
comma-separated list, one key per **separate account** (free-tier limits are per
account, so the aggregate ceiling scales with the pool).

| Variable | Purpose |
| --- | --- |
| `GROQ_API_KEYS` | Groq LLM pool (grounding, scoring, reasoning). |
| `GEMINI_API_KEYS` | Gemini pool (personas, critic, summary). Optional; Groq-only works. |
| `COHERE_API_KEY` | Reranking. |
| `TAVILY_API_KEY` | Web search for fact-checking. |
| `SERPAPI_API_KEY` | Google Scholar search. |
| `SUPABASE_URL`, `SUPABASE_SERVICE_KEY` | pgvector store + run/trace persistence. |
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
│   ├── eval/         # RAGAS evaluation
│   ├── utils/        # LLM key pools + prompt helpers
│   └── config/       # model routing + YAML prompts
├── eval/             # (RAGAS lives under app/eval)
web/                  # Next.js frontend (App Router) + demo mode
benchmark/            # evaluation dataset + runner scripts
supabase_*.sql        # database schema + migrations
streamlit_app.py      # legacy Streamlit entry point
requirements.txt
```

---

## Notes & limitations

- Judges only what is *in* the paper — it cannot assess novelty against unseen prior work.
- Fact-check quality depends on live search availability (Tavily / ArXiv / Scholar).
- Free-tier LLM rate limits pace real runs; the key pools and batching mitigate this.
- OCR requires a local Tesseract install.
