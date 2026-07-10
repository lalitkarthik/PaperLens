import tempfile
import time
import os
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from paperlens.app.rag.store import SupabaseStore
from paperlens.app.service import create_pending_run, process_analysis


st.set_page_config(
    page_title="PaperLens",
    page_icon="PL",
    layout="wide",
    initial_sidebar_state="expanded",
)
load_dotenv()

st.markdown(
    """
    <style>
    .block-container { padding-top: 2rem; max-width: 1180px; }
    h1, h2, h3 { letter-spacing: 0; }
    .app-header {
        border-bottom: 1px solid #e8eaef;
        padding-bottom: 1rem;
        margin-bottom: 1.25rem;
    }
    .eyebrow {
        color: #526070;
        font-size: .82rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: .04em;
    }
    .panel {
        border: 1px solid #e6e9ef;
        border-radius: 8px;
        padding: 1rem 1.1rem;
        background: #ffffff;
    }
    .muted { color: #667085; }
    .status-ok { color: #0f766e; font-weight: 700; }
    .status-warn { color: #b45309; font-weight: 700; }
    </style>
    """,
    unsafe_allow_html=True,
)


def save_upload(uploaded_file, target_dir: Path) -> Path:
    safe_name = Path(uploaded_file.name).name
    target = target_dir / safe_name
    target.write_bytes(uploaded_file.getbuffer())
    return target


def run_analysis(pdf_path: Path, title: str, topic: str, sections: list[str], reviewers: int) -> tuple[dict, float]:
    required = ("TAVILY_API_KEY", "SUPABASE_URL",
                "SUPABASE_SERVICE_KEY", "COHERE_API_KEY")
    missing = [k for k in required if not os.getenv(k)]
    # GROQ: either the single key or the GROQ_API_KEYS pool satisfies it.
    if not (os.getenv("GROQ_API_KEY") or os.getenv("GROQ_API_KEYS")):
        missing.append("GROQ_API_KEY|GROQ_API_KEYS")
    if missing:
        raise RuntimeError(f"Missing required environment variables: {', '.join(missing)}")

    store = SupabaseStore()
    start = time.perf_counter()
    run_id = create_pending_run(store)
    # Streamlit runs the pipeline inline (blocking, with a spinner); the API runs
    # the same process_analysis in a BackgroundTask.
    ps = process_analysis(run_id, pdf_path, title, topic, sections, reviewers, store)
    elapsed = time.perf_counter() - start

    if ps is None:
        run = store.get_run(run_id) or {}
        raise RuntimeError(run.get("error") or "Analysis failed")

    result = {
        "run_id": run_id,
        "factual": ps.overall_assessment.factual,
        "fact_checker_score": ps.overall_assessment.fact_checker_score,
        "publishability": ps.overall_assessment.publishability,
        "suggestions": ps.overall_assessment.suggestions,
        "qa_tokens": ps.qa_results.token_usage.net_tokens,
        "fact_errors": ps.fact_checker_results.errors,
    }
    return result, elapsed


with st.sidebar:
    st.title("PaperLens")
    st.caption("AI-assisted research paper review")
    uploaded_file = st.file_uploader("PDF paper", type=["pdf"])
    paper_title = st.text_input("Paper title", value="")
    topic = st.text_input("Topic", value="Machine Learning")
    section_text = st.text_area(
        "Sections to review",
        value="Abstract\nIntroduction\nMethodology\nResults\nConclusion",
        height=140,
    )
    reviewers = st.slider("Reviewer personas", min_value=1, max_value=4, value=1)
    analyze = st.button("Analyze Paper", type="primary", use_container_width=True)

    st.divider()
    st.subheader("Recent runs")
    try:
        for run in SupabaseStore().list_runs(10):
            paper = run.get("papers") or {}
            st.caption(
                f"{paper.get('title') or paper.get('filename', '?')} — "
                f"{run.get('publishability') or run.get('status')} "
                f"({run.get('elapsed_s', '?')}s)"
            )
    except Exception as exc:
        st.caption(f"Runs unavailable: {exc}")

st.markdown(
    """
    <div class="app-header">
      <div class="eyebrow">Portfolio AI Engineer Project</div>
      <h1>PaperLens</h1>
      <p class="muted">Upload a research paper and generate a compact factuality and publishability review.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

left, right = st.columns([0.62, 0.38], gap="large")
with left:
    st.subheader("Review Dashboard")
    if not uploaded_file:
        st.info("Upload a PDF from the sidebar to begin.")
    elif not paper_title.strip():
        st.warning("Add a paper title before running analysis.")
    else:
        st.markdown(
            f"<div class='panel'><b>Ready:</b> {uploaded_file.name}<br><span class='muted'>{topic}</span></div>",
            unsafe_allow_html=True,
        )

with right:
    st.subheader("Configuration")
    sections = [line.strip() for line in section_text.splitlines() if line.strip()]
    st.write(f"Sections: {len(sections)}")
    st.write(f"Reviewer personas: {reviewers}")

if analyze:
    if not uploaded_file:
        st.error("Please upload a PDF.")
    elif not paper_title.strip():
        st.error("Please provide a paper title.")
    elif not sections:
        st.error("Please provide at least one section.")
    else:
        try:
            with tempfile.TemporaryDirectory() as temp_dir:
                pdf_path = save_upload(uploaded_file, Path(temp_dir))
                with st.spinner("Analyzing paper. This can take a few minutes while the agents query the PDF and external sources."):
                    results, elapsed = run_analysis(
                        pdf_path=pdf_path,
                        title=paper_title.strip(),
                        topic=topic.strip(),
                        sections=sections,
                        reviewers=reviewers,
                    )

            st.success("Analysis complete.")
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Factual", "Yes" if results["factual"] else "No")
            m2.metric("Fact Score", f"{results['fact_checker_score']:.2f}" if results["fact_checker_score"] is not None else "N/A")
            m3.metric("Publishability", results["publishability"] or "N/A")
            m4.metric("Runtime", f"{elapsed:.0f}s")

            if results["fact_errors"]:
                st.warning(results["fact_errors"])

            st.subheader("Suggestions")
            st.markdown(results["suggestions"] or "No suggestions returned.")

            with st.expander("Token usage"):
                st.write({"qa_tokens": results["qa_tokens"]})

            with st.expander("Retrieval trace (per sub-query)"):
                traces = SupabaseStore().get_run_traces(results["run_id"])
                if not traces:
                    st.caption("No traces recorded.")
                for t in traces:
                    st.markdown(f"**Q:** {t.get('sub_query') or t.get('query')}")
                    st.caption(
                        f"answer: {(t.get('answer') or '')[:200]}  ·  "
                        f"{t.get('latency_ms', '?')} ms  ·  "
                        f"section: {t.get('section') or '—'}"
                    )
                    ranks = (t.get("scores") or {}).get("ranks", [])
                    st.write([{"section": r.get("section") or r.get("heading_path"),
                               "page": r.get("page"),
                               "type": r.get("chunk_type"),
                               "vector_rank": r.get("vector_rank"),
                               "bm25_rank": r.get("bm25_rank"),
                               "rerank": r.get("rerank_score")} for r in ranks])
        except Exception as exc:
            st.error("Analysis failed.")
            st.exception(exc)
