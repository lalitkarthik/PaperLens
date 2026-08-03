# PaperLens — How to Run

Two processes: the **FastAPI backend** (RAG + agent pipeline) and the **Next.js frontend** (`web/`).
Start the backend first, then the frontend. Windows PowerShell commands below.

> The frontend ships with **demo mode on by default** (`NEXT_PUBLIC_DEMO_MODE=1` in
> `web/.env.local`), which serves canned data with no backend and no API keys. Set it
> to `0` to drive the real pipeline described below.

---

## 0. One-time setup

```powershell
# Python env (already created as "paperlens")
conda activate paperlens
pip install -r requirements.txt

# Frontend deps
cd web
npm install
cd ..

# Env file
copy .env.example .env    # then fill in real keys (see section 1)
```

Tesseract must be installed separately (OCR fallback for image-heavy PDFs).

---

## 1. Required keys in `.env`

| Var | Needed for | Notes |
|-----|-----------|-------|
| `GROQ_API_KEY` | question/sub-query generation, answering, synthesis, Likert scoring | |
| `GEMINI_API_KEY` | reviewer personas, critic, summary | |
| `SUPABASE_URL` / `SUPABASE_SERVICE_KEY` | pgvector store | service role key |
| `COHERE_API_KEY` | reranking | |
| `TAVILY_API_KEY` / `SERPAPI_API_KEY` | fact-check search | |
| `FRONTEND_ORIGIN` | CORS | set to the frontend URL, e.g. `http://localhost:3000` |

`LANGSMITH_*` are optional (tracing).

---

## 2. Start the backend (terminal 1)

```powershell
conda activate paperlens
python -m uvicorn paperlens.api.main:app --port 8077 --reload
```

If `conda activate` misbehaves, use the env's python directly:

```powershell
C:/Users/Acer/miniconda3/envs/paperlens/python.exe -m uvicorn paperlens.api.main:app --port 8077
```

Health check (terminal 3 or browser): <http://localhost:8077/health>

---

## 3. Start the frontend (terminal 2)

```powershell
cd web
npm run dev
```

Open <http://localhost:3000>. Set `NEXT_PUBLIC_DEMO_MODE=0` and
`NEXT_PUBLIC_API_BASE=http://127.0.0.1:8077` in `web/.env.local` so it talks to the
backend instead of the canned demo data.

---

## 4. Full test run (confirm end-to-end)

API flow: `POST /analyze` → poll `GET /runs/{id}` until `done` → `GET /runs/{id}/traces`.

From the UI: upload a PDF, fill title/topic/reviewer count, submit, and wait for the
dashboard.

Quick API smoke test with curl:

```powershell
# kick off (multipart upload)
curl.exe -F "file=@sample.pdf" -F "title=Test" -F "topic=ML" http://localhost:8077/analyze
# -> returns a run id; poll:
curl.exe http://localhost:8077/runs/<RUN_ID>
# retrieval traces:
curl.exe http://localhost:8077/runs/<RUN_ID>/traces
```

**Sanity gate:** the run reaches `done` with a non-null `publishability` and
`fact_score`, and `/runs/{id}/traces` returns one row per sub-query.

Endpoints: `/health`, `POST /analyze`, `GET /runs`, `GET /runs/{id}`,
`DELETE /runs/{id}`, `GET /runs/{id}/traces`.

---

## 5. Model routing (per task)

Routing table is in [paperlens/app/config/models.py](paperlens/app/config/models.py) → `TASK_MODELS`
(+ `ANSWERER_MODEL` / `COMPILER_MODEL`). Resolved per call by `chat.llm_for(task)` in
[paperlens/app/utils/chat.py](paperlens/app/utils/chat.py), which counts tokens
provider-agnostically.

| Task | Model | Provider | Why |
|------|-------|----------|-----|
| generate_reviewers | Gemini 2.5 Flash | Gemini | personas frame the run, low volume |
| generate_questions | qwen3.6-27b | Groq | coherent structured output |
| generate_subqueries | qwen3.6-27b | Groq | high-volume decomposition |
| **answerer** (binary grounding) | llama-3.3-70b | Groq | root fix — 8b garbage poisoned the answers |
| **compiler** (synthesis) | llama-3.3-70b | Groq | drives answer faithfulness |
| review_and_suggest (critic) | Gemini 2.5 Flash | Gemini | most user-visible text |
| summary (verdict) | Gemini 2.5 Flash | Gemini | final call |
| Likert fact scorer | llama-3.3-70b | Groq | consistent 1–5 scoring |
| llama-3.1-8b | *demoted* | Groq | only non-critical mechanical calls |

Both providers are used on their free tiers, so requests are paced by a rate limiter
and the SDK backs off on 429s. Gemini 2.5 Flash is the tighter budget (a small daily
request cap), which is why it is reserved for the low-volume nodes.

**One tuning knob:** if Groq TPM strains from 70b doing both answerer+compiler, set
`ANSWERER_MODEL = SMART_MODEL` (qwen) and keep `COMPILER_MODEL = LLAMA_70B` — compiler
quality matters more for faithfulness.

To fall back to Groq-only, leave `GEMINI_API_KEY` unset **and** repoint the Gemini rows
in `TASK_MODELS` to `(GROQ_PROVIDER, SMART_MODEL)`.

---

## 5b. Demo papers (cleanest retrieval + confident verdict)

Clean, prose-heavy, canonical papers retrieve cleanly → a confident "accept". From `benchmark/papers.json`:

- **P001 — Attention Is All You Need** (best pick; clear structure, famous)
- **P002 — BERT**
- **P006 — LoRA**

Run one of these end-to-end for the demo. **Avoid** proof/equation-heavy theory,
surveys, and scanned PDFs — OCR noise wrecks chunks and tanks grounding quality.

---

## 6. Common issues

- **Backend won't import** → wrong env active. Confirm with `python -c "import paperlens"`.
- **CORS error in browser** → set `FRONTEND_ORIGIN=http://localhost:3000` in `.env`, restart backend.
- **429 / slow** → free-tier rate ceiling; runs are paced deliberately. Expect minutes, not seconds.
- **A server from a prior session is gone** → backends don't persist; restart uvicorn (section 2).
