"""SupabaseStore: single boundary for persistence + hybrid retrieval + traces.

Replaces the old ChromaDB-based RAG class. Ingestion happens ONCE per run
(in streamlit_app) and every agent retrieves by paper_id.
"""
import os
import re
import json
import time
import logging
from dotenv import load_dotenv
from supabase import create_client
import cohere

from paperlens.app.rag.parsers import get_parser
from paperlens.app.rag.chunker import chunk_paper
from paperlens.app.rag.embedder import embed_documents, embed_query
from paperlens.app.utils.chat import invoke_llm_langchain
from paperlens.app.config import load_prompts
from paperlens.app.config.models import (
    LLM_MODEL, LLM_MAX_TOKENS, EMBED_MODEL, RERANK_MODEL,
    HYBRID_CANDIDATES, TOP_K, BINARY_TOP_K,
)
from langchain_core.messages import HumanMessage

logger = logging.getLogger(__name__)
load_dotenv()


def _vec_literal(vec):
    """pgvector via postgrest wants a string literal '[0.1,0.2,...]'."""
    return "[" + ",".join(f"{x:.7f}" for x in vec) + "]"


def _parse_bool_array(text, n):
    """Parse the LLM's {"answers": [bool,...]} into exactly n bools.

    Robust to code fences and extra prose. Falls back to per-token yes/true
    scanning, and finally to all-False (conservative, matches the old default).
    """
    def _coerce(v):
        if isinstance(v, bool):
            return v
        return str(v).strip().lower() in ("true", "yes", "1")

    try:
        m = re.search(r"\{.*\}", text, re.DOTALL)
        if m:
            obj = json.loads(m.group(0))
            arr = obj.get("answers", [])
            if isinstance(arr, list) and arr:
                out = [_coerce(v) for v in arr][:n]
                return out + [False] * (n - len(out))
    except Exception:
        pass
    # Fallback: scan for yes/true tokens in order.
    tokens = re.findall(r"\b(yes|no|true|false)\b", text.lower())
    if tokens:
        out = [t in ("yes", "true") for t in tokens][:n]
        return out + [False] * (n - len(out))
    return [False] * n


class SupabaseStore:
    def __init__(self):
        # Accept either the base project URL or a pasted REST endpoint
        # (…/rest/v1/); supabase-py wants the base URL only.
        url = os.environ["SUPABASE_URL"].strip().rstrip("/")
        if url.endswith("/rest/v1"):
            url = url[: -len("/rest/v1")]
        key = os.environ["SUPABASE_SERVICE_KEY"].strip()
        self.db = create_client(url, key)
        self.cohere = cohere.ClientV2(os.environ["COHERE_API_KEY"])
        self.prompts = load_prompts()["RAG_prompts"]

    # ---- ingestion -------------------------------------------------------
    def ingest(self, pdf_path, title, topic, filename, sections):
        parsed = get_parser().to_sections(pdf_path)
        chunks = chunk_paper(parsed)
        if not chunks:
            raise RuntimeError("No text extracted from PDF")

        char_count = sum(len(s.markdown) for s in parsed)
        page_count = max((s.page_end for s in parsed), default=0)
        paper = self.db.table("papers").insert({
            "title": title, "topic": topic, "filename": filename,
            "sections": list(sections), "page_count": page_count,
            "ocr_pages": 0, "char_count": char_count,
        }).execute().data[0]
        paper_id = paper["id"]

        embeddings = embed_documents([c["content"] for c in chunks])
        rows = [{
            "paper_id": paper_id,
            "content": c["content"],
            "section_title": c["section_title"],
            "section_index": c["section_index"],
            "chunk_index": c["chunk_index"],
            "page_start": c["page_start"],
            "page_end": c["page_end"],
            "token_count": c["token_count"],
            "chunk_type": c["chunk_type"],
            "heading_path": c["heading_path"],
            "embedding": _vec_literal(emb),
        } for c, emb in zip(chunks, embeddings)]

        for i in range(0, len(rows), 100):
            self.db.table("chunks").insert(rows[i:i + 100]).execute()
        logger.info(f"Ingested paper {paper_id}: {len(rows)} chunks")
        return paper_id

    # ---- run lifecycle ---------------------------------------------------
    def create_run(self, paper_id=None, status="queued"):
        row = self.db.table("runs").insert({
            "paper_id": paper_id, "status": status,
            "model_config": {"llm": LLM_MODEL, "rerank": RERANK_MODEL},
            "embedding_model": EMBED_MODEL,
        }).execute().data[0]
        return row["id"]

    def get_run(self, run_id):
        rows = self.db.table("runs").select("*").eq("id", run_id).execute().data
        return rows[0] if rows else None

    def delete_run(self, run_id):
        """Delete a run and everything hanging off it. If the run has a paper,
        delete the paper — that cascades to the run, its chunks, retrieval_traces
        and evals (FKs are `on delete cascade`), leaving no orphans. Runs with no
        paper (pending/failed-before-ingest) just drop the run row. Returns True
        if a run existed."""
        run = self.get_run(run_id)
        if not run:
            return False
        paper_id = run.get("paper_id")
        if paper_id:
            self.db.table("papers").delete().eq("id", paper_id).execute()
        else:
            self.db.table("runs").delete().eq("id", run_id).execute()
        return True

    def update_run(self, run_id, **fields):
        self.db.table("runs").update(fields).eq("id", run_id).execute()

    def list_runs(self, limit=20):
        return self.db.table("runs").select(
            "id, created_at, status, publishability, factual, fact_score, elapsed_s, "
            "papers(title, filename)"
        ).order("created_at", desc=True).limit(limit).execute().data

    def get_run_traces(self, run_id):
        return self.db.table("retrieval_traces").select("*").eq(
            "run_id", run_id).order("created_at").execute().data

    def get_chunks_by_ids(self, chunk_ids):
        if not chunk_ids:
            return []
        return self.db.table("chunks").select("id, content").in_(
            "id", list(chunk_ids)).execute().data

    def insert_eval(self, run_id, scores, sample_size):
        row = {"run_id": run_id, "sample_size": sample_size}
        row.update({k: v for k, v in scores.items() if v is not None})
        self.db.table("evals").insert(row).execute()

    def get_latest_eval(self, run_id):
        rows = self.db.table("evals").select("*").eq("run_id", run_id).order(
            "created_at", desc=True).limit(1).execute().data
        return rows[0] if rows else None

    # ---- retrieval -------------------------------------------------------
    def hybrid_retrieve(self, paper_id, query, top_k=TOP_K,
                        candidates=HYBRID_CANDIDATES):
        q_emb = embed_query(query)
        rows = self.db.rpc("hybrid_search", {
            "p_paper_id": paper_id,
            "query_embedding": _vec_literal(q_emb),
            "query_text": query,
            "match_count": candidates,
        }).execute().data or []

        if not rows:
            return []

        # Cohere rerank; fall back to RRF order on failure.
        try:
            rr = self.cohere.rerank(
                model=RERANK_MODEL, query=query,
                documents=[r["content"] for r in rows], top_n=min(top_k, len(rows)),
            )
            ordered = []
            for res in rr.results:
                row = dict(rows[res.index])
                row["rerank_score"] = res.relevance_score
                ordered.append(row)
            return ordered
        except Exception as e:
            logger.warning(f"Cohere rerank failed ({e}); using RRF order")
            for r in rows:
                r["rerank_score"] = None
            return rows[:top_k]

    def answer(self, query_text, paper_id, run_id=None,
               reviewer=None, section=None, sub_query=None,
               max_tokens=LLM_MAX_TOKENS, top_k=TOP_K, model=None):
        """Retrieve + LLM answer. Returns the same shape the old RAG.rag_query did.

        `max_tokens`/`top_k` are tuned per call type: binary YES/NO answering uses
        a tiny completion cap and fewer context chunks so a single request stays
        well under the Groq per-minute TPM ceiling.
        """
        start = time.perf_counter()
        retrieved = self.hybrid_retrieve(paper_id, query_text, top_k=top_k)

        context_parts, source_documents = [], []
        for i, r in enumerate(retrieved):
            loc = f"{r.get('section_title', '?')} · p.{r.get('page_start', '?')}"
            context_parts.append(f"[Document {i + 1}] ({loc}): {r['content']}")
            source_documents.append({"page_content": r["content"], "metadata": r})
        context = "\n\n".join(context_parts)

        prompt = self.prompts["human_message"].format(
            query_text=query_text, context=context)
        messages, in_tok, out_tok = invoke_llm_langchain(
            [HumanMessage(content=prompt)], max_tokens=max_tokens,
            model=model or LLM_MODEL)
        result = messages[-1].content
        latency_ms = int((time.perf_counter() - start) * 1000)

        if run_id:
            try:
                self.db.table("retrieval_traces").insert({
                    "run_id": run_id, "reviewer": reviewer, "section": section,
                    "query": query_text, "sub_query": sub_query,
                    "chunk_ids": [r["id"] for r in retrieved],
                    "scores": {"ranks": [{"id": r["id"],
                                          "section": r.get("section_title"),
                                          "heading_path": r.get("heading_path"),
                                          "page": r.get("page_start"),
                                          "chunk_type": r.get("chunk_type"),
                                          "vector_rank": r.get("vector_rank"),
                                          "bm25_rank": r.get("bm25_rank"),
                                          "rerank_score": r.get("rerank_score")}
                                         for r in retrieved]},
                    "answer": (result or "")[:2000], "latency_ms": latency_ms,
                }).execute()
            except Exception as e:
                logger.warning(f"Trace insert failed: {e}")

        return {
            "query_id": run_id, "query": query_text, "result": result,
            "source_documents": source_documents,
            "input_tokens": in_tok, "output_tokens": out_tok,
        }

    @staticmethod
    def _rank_rows(retrieved):
        return [{"id": r["id"], "section": r.get("section_title"),
                 "heading_path": r.get("heading_path"), "page": r.get("page_start"),
                 "chunk_type": r.get("chunk_type"),
                 "vector_rank": r.get("vector_rank"), "bm25_rank": r.get("bm25_rank"),
                 "rerank_score": r.get("rerank_score")} for r in retrieved]

    def answer_batch(self, sub_queries, paper_id, run_id=None,
                     retrieval_query=None, reviewer=None, section=None, model=None):
        """Answer N YES/NO sub-queries in ONE LLM call, sharing one retrieval.

        Fewer calls is the dominant speed lever under the Groq TPM ceiling.
        Returns {"answers": list[bool] aligned to sub_queries, tokens...}.
        """
        start = time.perf_counter()
        rq = retrieval_query or " ".join(sub_queries)
        retrieved = self.hybrid_retrieve(paper_id, rq, top_k=BINARY_TOP_K)

        context_parts = []
        for i, r in enumerate(retrieved):
            loc = f"{r.get('section_title', '?')} · p.{r.get('page_start', '?')}"
            context_parts.append(f"[Document {i + 1}] ({loc}): {r['content']}")
        context = "\n\n".join(context_parts)

        numbered = "\n".join(f"{i + 1}. {q}" for i, q in enumerate(sub_queries))
        prompt = self.prompts["batch_message"].format(context=context, questions=numbered)
        max_tokens = min(24 * len(sub_queries) + 32, 512)
        messages, in_tok, out_tok = invoke_llm_langchain(
            [HumanMessage(content=prompt)], max_tokens=max_tokens,
            model=model or LLM_MODEL)
        result = messages[-1].content
        answers = _parse_bool_array(result, len(sub_queries))
        latency_ms = int((time.perf_counter() - start) * 1000)

        if run_id:
            try:
                self.db.table("retrieval_traces").insert({
                    "run_id": run_id, "reviewer": reviewer, "section": section,
                    "query": rq, "sub_query": " | ".join(sub_queries),
                    "chunk_ids": [r["id"] for r in retrieved],
                    "scores": {"ranks": self._rank_rows(retrieved)},
                    "answer": (result or "")[:2000], "latency_ms": latency_ms,
                }).execute()
            except Exception as e:
                logger.warning(f"Trace insert failed: {e}")

        return {"answers": answers, "input_tokens": in_tok, "output_tokens": out_tok}
