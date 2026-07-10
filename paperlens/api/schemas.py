from typing import Optional
from pydantic import BaseModel


class AnalyzeResponse(BaseModel):
    run_id: str
    status: str


class RunStatus(BaseModel):
    id: str
    paper_id: Optional[str] = None
    status: Optional[str] = None
    publishability: Optional[str] = None
    factual: Optional[bool] = None
    fact_score: Optional[float] = None
    suggestions: Optional[str] = None
    elapsed_s: Optional[float] = None
    qa_tokens: Optional[int] = None
    error: Optional[str] = None


class EvalScores(BaseModel):
    status: str
    faithfulness: Optional[float] = None
    answer_relevancy: Optional[float] = None
    sample_size: Optional[int] = None
