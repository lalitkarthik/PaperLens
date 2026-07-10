"""PaperLens FastAPI backend (single-user, no auth).

Long reviews run as FastAPI BackgroundTasks; clients poll GET /runs/{id}.
"""
import os
import tempfile
import logging
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, UploadFile, File, Form, BackgroundTasks, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from paperlens.app.rag.store import SupabaseStore
from paperlens.app.service import create_pending_run, process_analysis
from paperlens.app.eval.ragas_eval import evaluate_run
from paperlens.api.schemas import AnalyzeResponse, RunStatus, EvalScores

load_dotenv()
logger = logging.getLogger(__name__)

# GROQ is checked separately: either the single GROQ_API_KEY or the GROQ_API_KEYS
# pool satisfies it.
REQUIRED_ENV = ("TAVILY_API_KEY", "SUPABASE_URL",
                "SUPABASE_SERVICE_KEY", "COHERE_API_KEY")
MAX_UPLOAD_MB = 25
DEFAULT_SECTIONS = "Abstract,Introduction,Methodology,Results,Conclusion"

app = FastAPI(title="PaperLens API", version="1.0")

# CORS: localhost for dev + the future Vercel origin (set FRONTEND_ORIGIN in env).
_origins = ["http://localhost:3000", "http://localhost:8501"]
if os.getenv("FRONTEND_ORIGIN"):
    _origins.append(os.environ["FRONTEND_ORIGIN"])
app.add_middleware(
    CORSMiddleware, allow_origins=_origins, allow_credentials=True,
    allow_methods=["*"], allow_headers=["*"],
)


def _store() -> SupabaseStore:
    return SupabaseStore()


@app.get("/health")
def health():
    missing = [k for k in REQUIRED_ENV if not os.getenv(k)]
    if not (os.getenv("GROQ_API_KEY") or os.getenv("GROQ_API_KEYS")):
        missing.append("GROQ_API_KEY|GROQ_API_KEYS")
    return {"status": "ok" if not missing else "degraded", "missing_env": missing}


def _run_and_cleanup(run_id, pdf_path, title, topic, sections, reviewers):
    try:
        process_analysis(run_id, pdf_path, title, topic, sections, reviewers)
    finally:
        try:
            os.remove(pdf_path)
        except OSError:
            pass


@app.post("/analyze", response_model=AnalyzeResponse, status_code=202)
async def analyze(
    background: BackgroundTasks,
    file: UploadFile = File(...),
    title: str = Form(...),
    topic: str = Form("Machine Learning"),
    sections: str = Form(DEFAULT_SECTIONS),
    reviewers: int = Form(1),
):
    if not (file.filename or "").lower().endswith(".pdf"):
        raise HTTPException(400, "Only PDF files are supported")
    data = await file.read()
    if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(400, f"File exceeds {MAX_UPLOAD_MB} MB")

    tmp = Path(tempfile.gettempdir()) / f"paperlens_{os.urandom(6).hex()}.pdf"
    tmp.write_bytes(data)
    section_list = [s.strip() for s in sections.split(",") if s.strip()]

    run_id = create_pending_run(_store())
    background.add_task(_run_and_cleanup, run_id, str(tmp), title.strip(),
                        topic.strip(), section_list, max(1, min(reviewers, 4)))
    return AnalyzeResponse(run_id=run_id, status="queued")


@app.get("/runs")
def list_runs(limit: int = 20):
    return _store().list_runs(limit)


@app.get("/runs/{run_id}", response_model=RunStatus)
def get_run(run_id: str):
    run = _store().get_run(run_id)
    if not run:
        raise HTTPException(404, "run not found")
    return RunStatus(**{k: run.get(k) for k in RunStatus.model_fields})


@app.delete("/runs/{run_id}", status_code=204)
def delete_run(run_id: str):
    if not _store().delete_run(run_id):
        raise HTTPException(404, "run not found")
    return None


@app.get("/runs/{run_id}/traces")
def get_traces(run_id: str):
    return _store().get_run_traces(run_id)


@app.post("/runs/{run_id}/eval", status_code=202)
def start_eval(run_id: str, background: BackgroundTasks, sample: int = 3):
    if not _store().get_run(run_id):
        raise HTTPException(404, "run not found")
    background.add_task(evaluate_run, run_id, sample)
    return {"run_id": run_id, "status": "eval_queued"}


@app.get("/runs/{run_id}/eval", response_model=EvalScores)
def get_eval(run_id: str):
    row = _store().get_latest_eval(run_id)
    if not row:
        return EvalScores(status="no_eval_yet")
    return EvalScores(status="done", faithfulness=row.get("faithfulness"),
                      answer_relevancy=row.get("answer_relevancy"),
                      sample_size=row.get("sample_size"))
