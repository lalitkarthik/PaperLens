"""RAGAS evaluation of a review run.

Scores the RAG triples already logged in retrieval_traces (question -> retrieved
chunks -> answer) with faithfulness + answer relevancy, and stores aggregate
scores in the evals table.

COST NOTE: RAGAS uses an LLM-as-judge, so this adds LLM calls. We judge with a
low-param reasoning model (JUDGE_MODEL) drawn from the shared Groq key pool and
SAMPLE a few traces so it stays under the TPM ceiling. Run on-demand, never
per-review. RAGAS wraps a single judge instance, so an eval run uses whichever
pool key round-robin hands it — one account per run, which is fine for on-demand
sampled eval.
"""
import logging

from langchain_core.embeddings import Embeddings

from paperlens.app.rag.store import SupabaseStore
from paperlens.app.rag.embedder import embed_documents, embed_query
from paperlens.app.utils.chat import get_chat_llm
from paperlens.app.config.models import LLAMA_70B, GROQ_PROVIDER

logger = logging.getLogger(__name__)


class _BGEEmbeddings(Embeddings):
    """Adapt our bge-m3 embedder to the LangChain Embeddings interface for RAGAS."""

    def embed_documents(self, texts):
        return embed_documents(texts)

    def embed_query(self, text):
        return embed_query(text)


def _build_samples(store, run_id, sample):
    """Pick compiler-style traces (real synthesized answers, not bare yes/no) and
    attach the retrieved chunk contents. Returns a list of RAGAS sample dicts."""
    traces = store.get_run_traces(run_id)
    # Compiler traces: a real question, an answer that isn't a batched JSON/bool.
    usable = [t for t in traces
              if t.get("sub_query") and " | " not in t["sub_query"]
              and (t.get("section") or "") != "fact_check"
              and t.get("answer") and len(t["answer"]) > 20]
    usable = usable[:sample]

    samples = []
    for t in usable:
        chunks = store.get_chunks_by_ids(t.get("chunk_ids") or [])
        contexts = [c["content"] for c in chunks] or ["(no context retrieved)"]
        # For compiler traces sub_query is the clean reviewer question, while query
        # is the giant synthesis prompt — prefer sub_query so answer_relevancy scores
        # the answer against the real question, not the prompt boilerplate.
        samples.append({
            "user_input": t.get("sub_query") or t.get("query"),
            "retrieved_contexts": contexts,
            "response": t["answer"],
        })
    return samples


def evaluate_run(run_id, sample=3, store=None):
    """Run RAGAS on a sample of the run's traces; persist scores to evals."""
    store = store or SupabaseStore()
    try:
        from ragas import evaluate, EvaluationDataset
        from ragas.metrics import Faithfulness, ResponseRelevancy
        from ragas.llms import LangchainLLMWrapper
        from ragas.embeddings import LangchainEmbeddingsWrapper
        from ragas.run_config import RunConfig

        samples = _build_samples(store, run_id, sample)
        if not samples:
            logger.warning(f"No usable traces to evaluate for run {run_id}")
            store.insert_eval(run_id, {"faithfulness": None, "answer_relevancy": None}, 0)
            return {"status": "no_usable_traces"}

        # Judge with Groq llama-3.3-70b, NOT Gemini. Faithfulness fans out into
        # 20-30 judge calls per eval (statement extraction + one NLI call per claim),
        # which blows Gemini 2.5 Flash's free-tier 20-requests/DAY cap and every score
        # comes back as a 429 -> NaN. Groq 70b has no daily-request wall (TPM-paced by
        # the pool limiter), is strong enough for the NLI, and the 8b it replaces was
        # what originally fumbled faithfulness. max_tokens must be generous: the NLI
        # verdicts JSON for many statements overflows 1024 and RAGAS then raises
        # LLMDidNotFinishException; 2048 gives it room. temperature=0 for stable judging.
        judge = LangchainLLMWrapper(
            get_chat_llm(model=LLAMA_70B, provider=GROQ_PROVIDER,
                         max_tokens=2048, temperature=0))
        emb = LangchainEmbeddingsWrapper(_BGEEmbeddings())
        dataset = EvaluationDataset.from_list(samples)

        # Faithfulness fans out into many sequential judge calls (statement
        # extraction + one NLI per claim). The judge is throttled to ~1 call/12s by
        # the pool rate-limiter, so RAGAS's default 180s per-sample timeout expires
        # mid-metric and every faithfulness score comes back NaN (answer_relevancy
        # needs far fewer calls, so it survives). Give the eval a generous timeout +
        # retry budget so faithfulness completes. On-demand + sampled, so slow is OK.
        run_config = RunConfig(timeout=900, max_retries=15, max_wait=90, max_workers=4)
        result = evaluate(
            dataset=dataset,
            metrics=[Faithfulness(llm=judge),
                     ResponseRelevancy(llm=judge, embeddings=emb)],
            run_config=run_config,
        )
        df = result.to_pandas()
        scores = {
            "faithfulness": _mean(df, "faithfulness"),
            "answer_relevancy": _mean(df, "answer_relevancy"),
        }
        store.insert_eval(run_id, scores, len(samples))
        logger.info(f"RAGAS eval for {run_id}: {scores}")
        return {"status": "done", **scores, "sample_size": len(samples)}
    except Exception as e:
        logger.error(f"RAGAS eval failed for {run_id}: {e}", exc_info=True)
        try:
            store.insert_eval(run_id, {"faithfulness": None, "answer_relevancy": None}, 0)
        except Exception:
            pass
        return {"status": "failed", "error": str(e)[:300]}


def _mean(df, col):
    if col not in df.columns:
        return None
    vals = [v for v in df[col].tolist() if v is not None and v == v]  # drop NaN
    return round(sum(vals) / len(vals), 4) if vals else None
