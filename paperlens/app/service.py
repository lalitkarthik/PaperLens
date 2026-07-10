"""Service layer: the single implementation of ingest + review, shared by the
Streamlit UI and the FastAPI backend. Keeps the pipeline decoupled from any UI.
"""
import time
import logging
from pathlib import Path

from paperlens.app.rag.store import SupabaseStore
from paperlens.app.core.pipeline import create_paperlens_pipeline
from paperlens.app.core.schemas import Paper
from paperlens.app.core.states import (
    FactCheckerState, PaperState, QuestionState, TokenTracker,
)

logger = logging.getLogger(__name__)


def _build_state(paper: Paper, reviewers: int) -> PaperState:
    return PaperState(
        qa_results=QuestionState(messages=[], paper=paper, num_reviewers=reviewers,
                                 token_usage=TokenTracker(), reviewers=[], queries=[]),
        fact_checker_results=FactCheckerState(paper=paper),
    )


def create_pending_run(store: SupabaseStore | None = None) -> str:
    """Create a queued run up front so callers get a run_id to poll immediately."""
    store = store or SupabaseStore()
    return store.create_run(paper_id=None, status="queued")


def process_analysis(run_id: str, pdf_path, title: str, topic: str,
                     sections: list[str], reviewers: int,
                     store: SupabaseStore | None = None) -> PaperState | None:
    """Ingest the PDF then run the full review pipeline, updating run status
    through queued -> ingesting -> reviewing -> done/failed. Returns the final
    PaperState on success. Never raises to the caller of a BackgroundTask —
    failures are recorded on the run row.
    """
    store = store or SupabaseStore()
    pdf_path = Path(pdf_path)
    start = time.perf_counter()
    try:
        store.update_run(run_id, status="ingesting")
        paper_id = store.ingest(str(pdf_path), title, topic, pdf_path.name, sections)

        store.update_run(run_id, status="reviewing", paper_id=paper_id)
        paper = Paper(filepath=str(pdf_path), title=title, topic=topic,
                      filename=pdf_path.name, sections=list(sections),
                      paper_id=paper_id, run_id=run_id)
        final = create_paperlens_pipeline().invoke(
            _build_state(paper, reviewers), {"recursion_limit": 1000})
        ps = PaperState(**final)

        elapsed = time.perf_counter() - start
        store.update_run(
            run_id, status="done", elapsed_s=round(elapsed, 1),
            publishability=ps.overall_assessment.publishability,
            factual=ps.overall_assessment.factual,
            fact_score=ps.overall_assessment.fact_checker_score,
            suggestions=ps.overall_assessment.suggestions,
            qa_tokens=ps.qa_results.token_usage.net_tokens,
        )
        logger.info(f"Analysis {run_id} done in {elapsed:.1f}s")
        return ps
    except Exception as e:
        logger.error(f"Analysis {run_id} failed: {e}", exc_info=True)
        try:
            store.update_run(run_id, status="failed", error=str(e)[:1000])
        except Exception as inner:
            logger.error(f"Could not record failure for {run_id}: {inner}")
        return None
