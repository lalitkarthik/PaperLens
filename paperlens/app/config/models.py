"""Central model + retrieval configuration. Single source of truth."""

# ── Providers ─────────────────────────────────────────────────────────────────
# Two pools live in chat.py: Groq (llama/qwen) and Gemini (google). Every LLM call
# names a (provider, model) so it round-robins the RIGHT pool.
GROQ_PROVIDER = "groq"
GEMINI_PROVIDER = "gemini"

# ── Model IDs ───────────────────────────────────────────────────────────────
# 8b: cheap, "sort of bad" — kept ONLY for non-critical mechanical calls.
LLM_MODEL = "llama-3.1-8b-instant"
LLM_TEMPERATURE = 0.2
# qwen3.6-27b: reasoning model → callers MUST pass reasoning_effort="none" (see
# get_chat_llm) or it leaks <think> blocks that break JSON parsing. Groq *preview*
# model — if pulled, fall back to openai/gpt-oss-20b. Used for question/subquery gen.
SMART_MODEL = "qwen/qwen3.6-27b"
# 70b: the grounding + synthesis workhorse. Strong enough to fix the garbage-in
# that 8b caused on the answerer/compiler (which drives RAGAS faithfulness), with
# far more RPD headroom than Gemini for those high-volume nodes.
LLAMA_70B = "llama-3.3-70b-versatile"
# Gemini 2.5 Flash: best quality of the pool but FREE-TIER 20 RPD/key — reserved
# for LOW-volume, high-value nodes (personas, critic, summary) + the RAGAS judge.
GEMINI_MODEL = "gemini-2.5-flash"

# ── Per-task routing ──────────────────────────────────────────────────────────
# The `_llm()` helpers in persona.py/answer.py resolve their model here via
# chat.llm_for(task). answerer/compiler go through store.answer* on Groq 70b
# (ANSWERER_MODEL/COMPILER_MODEL below), not this table.
TASK_MODELS = {
    "reviewers":  (GEMINI_PROVIDER, GEMINI_MODEL),   # personas frame the whole run
    "questions":  (GROQ_PROVIDER,   SMART_MODEL),    # qwen — coherent, saves Gemini RPD
    "subqueries": (GROQ_PROVIDER,   SMART_MODEL),    # qwen — high-volume decomposition
    "critic":     (GEMINI_PROVIDER, GEMINI_MODEL),   # most user-visible critique
    "summary":    (GEMINI_PROVIDER, GEMINI_MODEL),   # final verdict
    "judge":      (GEMINI_PROVIDER, GEMINI_MODEL),   # RAGAS — reliable non-null scores
}

# Grounding + synthesis run on Groq 70b (high volume; Gemini's 20 RPD can't cover
# them). Both are the real RAGAS-faithfulness levers — do NOT drop back to 8b.
ANSWERER_MODEL = LLAMA_70B   # binary YES/NO grounding (store.answer_batch)
COMPILER_MODEL = LLAMA_70B   # prose synthesis of the YES/NO subs (store.answer)

# Back-compat alias (still imported by older callers); routing now lives in TASK_MODELS.
JUDGE_MODEL = GEMINI_MODEL

# Per-call completion caps. Groq counts RESERVED completion tokens against the
# per-minute TPM budget, so an oversized max_tokens (the old 5000) makes a single
# request exceed the free-tier 6000 TPM ceiling and 413s. Keep these tight.
LLM_MAX_TOKENS = 1024      # default for general calls (search-query gen, scoring)
ANSWER_MAX_TOKENS = 16     # binary YES/NO answering — needs almost nothing
SYNTH_MAX_TOKENS = 768     # compiler synthesis, critique, summary, persona/question gen

# Groq free-tier rate handling. TPM=6000 is the binding constraint; pace requests
# and let the SDK back off (honoring Retry-After) on any 429s that still slip through.
GROQ_REQUESTS_PER_SECOND = 0.06   # ~1 call / 16s → stays under 6000 TPM for ~2.8k-token calls
GROQ_MAX_RETRIES = 8

# Gemini free-tier rate handling. 2.5 Flash = 5 RPM / 250K TPM / 20 RPD PER KEY.
# RPM is the per-request throttle we can enforce (RPD is a daily cap the limiter
# can't model — respect the ~run budget instead). One bucket per key in chat.py, so
# the aggregate scales with the pool. thinking_budget=0 disables Flash's thinking so
# it returns clean JSON fast instead of burning tokens/latency reasoning.
GEMINI_REQUESTS_PER_SECOND = 0.083   # 5 RPM per key
GEMINI_MAX_RETRIES = 5
GEMINI_THINKING_BUDGET = 0
BINARY_TOP_K = 3            # fewer chunks of context for cheap binary answers

# Batching: answer all sub-queries of a question in ONE call (fewer calls = the
# real speed lever under the TPM ceiling). Set False to revert to per-sub-query.
BATCH_ANSWER = True

# Embedding (local, CPU). Dimension MUST match the vector(N) column in Supabase.
EMBED_MODEL = "BAAI/bge-m3"
EMBED_DIM = 1024

# Reranker (Cohere)
RERANK_MODEL = "rerank-v3.5"

# Retrieval
HYBRID_CANDIDATES = 20   # candidates fetched by hybrid_search before rerank
TOP_K = 5                # chunks kept after rerank

# Chunking
CHUNK_TOKENS = 512
CHUNK_OVERLAP = 64

# Ingestion parser backend: "pymupdf" (fast, default) | "docling" (hi-fi, opt-in;
# requires `pip install docling`).
PARSER_BACKEND = "pymupdf"
