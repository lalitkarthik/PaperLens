# PaperLens — How to Run

Two processes: the **FastAPI backend** (RAG + agent pipeline) and the **Next.js frontend** (`web/`).
Start the backend first, then the frontend. Windows PowerShell commands below.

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
| `GROQ_API_KEYS` | LLM calls (8b binary + qwen judge) | comma-separated pool, **one key per separate Groq account** |
| `GROQ_API_KEY` | fallback if pool unset | single key |
| `SUPABASE_URL` / `SUPABASE_SERVICE_KEY` | pgvector store | service role key |
| `COHERE_API_KEY` | reranking | |
| `TAVILY_API_KEY` / `SERPAPI_API_KEY` | fact-check search | |
| `FRONTEND_ORIGIN` | CORS | set to the frontend URL, e.g. `http://localhost:3000` |
| `GEMINI_API_KEYS` | personas, critic, summary, RAGAS judge | comma-separated, one per Google account (20 RPD/key) |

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

Open <http://localhost:3000>. It talks to the backend at port 8077.
(If the frontend uses an env var for the API base URL, set it in `web/.env.local`, e.g. `NEXT_PUBLIC_API_URL=http://localhost:8077`.)

---

## 4. Full test run (confirm end-to-end)

API flow: `POST /analyze` → poll `GET /runs/{id}` until done → `GET /traces` → `POST /runs/{id}/eval` → `GET /runs/{id}/eval`.

From the UI: upload a PDF, fill title/topic/sections/reviewer count, submit, wait for the dashboard, then run the eval.

Quick API smoke test with curl:

```powershell
# kick off (multipart upload)
curl.exe -F "file=@sample.pdf" -F "title=Test" -F "topic=ML" http://localhost:8077/analyze
# -> returns a run id; poll:
curl.exe http://localhost:8077/runs/<RUN_ID>
# eval:
curl.exe -X POST http://localhost:8077/runs/<RUN_ID>/eval
curl.exe http://localhost:8077/runs/<RUN_ID>/eval
```

**Sanity gate:** both RAGAS metrics (`faithfulness`, `answer_relevancy`) must come back non-null. Null = judge failed (check key pool / model availability).

Endpoints: `/health`, `POST /analyze`, `GET /runs`, `GET /runs/{id}`, `GET /traces`, `POST+GET /runs/{id}/eval`.

---

## 5. Model routing (4 models, per task)

Routing table is in [paperlens/app/config/models.py](paperlens/app/config/models.py) → `TASK_MODELS`
(+ `ANSWERER_MODEL` / `COMPILER_MODEL`). Resolved per call by `chat.llm_for(task)` in
[paperlens/app/utils/chat.py](paperlens/app/utils/chat.py), which round-robins the right pool
(Groq or Gemini) and counts tokens provider-agnostically.

| Task | Model | Pool | Why |
|------|-------|------|-----|
| generate_reviewers | Gemini 2.5 Flash | Gemini | personas frame the run, low volume |
| generate_questions | qwen3.6-27b | Groq | coherent, saves Gemini RPD |
| generate_subqueries | qwen3.6-27b | Groq | high-volume decomposition |
| **answerer** (binary grounding) | llama-3.3-70b | Groq | root fix — 8b garbage poisoned RAGAS |
| **compiler** (synthesis) | llama-3.3-70b | Groq | drives RAGAS faithfulness |
| review_and_suggest (critic) | Gemini 2.5 Flash | Gemini | most user-visible text |
| summary (verdict) | Gemini 2.5 Flash | Gemini | final call |
| RAGAS judge | Gemini 2.5 Flash | Gemini | reliable non-null scores |
| llama-3.1-8b | *demoted* | Groq | only non-critical mechanical calls |

**Gemini budget:** ~7 calls/run (reviewers+critic+summary) → 6 keys × 20 RPD = 120/day ≈ **~17 runs/day**, plus a few on-demand evals. If a Google key hits its 20 RPD, that key 429s till midnight — spread runs out.

**One tuning knob:** if Groq TPM strains from 70b doing both answerer+compiler, set `ANSWERER_MODEL = SMART_MODEL` (qwen) and keep `COMPILER_MODEL = LLAMA_70B` — compiler quality matters more for faithfulness.

To fall back to Groq-only, just leave `GEMINI_API_KEYS` unset **and** repoint the Gemini rows in `TASK_MODELS` to `(GROQ_PROVIDER, SMART_MODEL)`.

---

## 5b. Demo papers (best RAGAS + confident verdict)

Clean, prose-heavy, canonical papers retrieve cleanly → high faithfulness/relevancy and a confident "accept". From `benchmark/papers.json`:

- **P001 — Attention Is All You Need** (best pick; clear structure, famous)
- **P002 — BERT**
- **P006 — LoRA**

Run one of these end-to-end (analyze → eval) for the demo. **Avoid** proof/equation-heavy theory, surveys, and scanned PDFs — OCR noise wrecks chunks and tanks faithfulness.

---

## 6. Common issues

- **Backend won't import** → wrong env active. Confirm with `python -c "import paperlens"`.
- **CORS error in browser** → set `FRONTEND_ORIGIN=http://localhost:3000` in `.env`, restart backend.
- **RAGAS returns null** → judge model deprecated or all pool keys rate-limited. Fall back `JUDGE_MODEL=openai/gpt-oss-20b`.
- **429 / slow** → free-tier TPM ceiling. More pool keys (separate accounts) = more throughput.
- **A server from a prior session is gone** → backends don't persist; restart uvicorn (section 2).
```
