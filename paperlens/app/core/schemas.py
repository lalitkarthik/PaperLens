from pydantic import BaseModel, Field
from typing import List, Any, Dict, Sequence


class TokenTracker(BaseModel):
    net_input_tokens: int = Field(0, description="Number of input tokens")
    net_output_tokens: int = Field(0, description="Number of output tokens")
    net_tokens: int = Field(0, description="Number of tokens")


class Reviewer(BaseModel):
    id: int | None = Field(None, description="ID of the reviewer")
    specialisation: str | None = Field(None, description="Specialisation of the reviewer")
    questions: List[str] = Field(default_factory=list, description="Questions asked by the reviewer")
    review: str | None = Field(None, description="Review from this reviewer")
    suggestions: str | None = Field(None, description="Suggestions from this reviewer")


class QAPair(BaseModel):
    query: str | None = Field(None, description="Query string")
    answer: bool | str | None = Field(None, description="Answer string")
    references: List[str] = Field(
        default_factory=list, description="List of references related to the query and answer"
    )


class Paper(BaseModel):
    filepath: str | None = Field(None, description="Filepath of the paper")
    title: str | None = Field(None, description="Title of the paper")
    topic: str | None = Field(None, description="Topic of the paper")
    filename: str | None = Field(None, description="Filename of the paper")
    sections: Sequence[str] = Field(
        default_factory=list,
        description="A list of the sections present in the paper such as Abstract, "
        "Introduction etc.",
    )
    paper_id: str | None = Field(None, description="Supabase papers.id after ingest")
    run_id: str | None = Field(None, description="Supabase runs.id for this analysis")
    # class Config:
    #     frozen = True


class FRPair(BaseModel):
    """Fact-Reference Pair representing a claim and its verification"""

    claim: str = Field(description="The original claim to be fact-checked")
    search_query: str = Field(default="", description="Query used for searching")
    k_search_query: str = Field(
        default="", description="Query used for knowledge search"
    )
    search_results: List[Dict[str, Any]] = Field(
        default_factory=list, description="Results from web search"
    )
    k_search_results: List[Dict[str, Any]] = Field(
        default_factory=list, description="Results from knowledge search"
    )
    verification: Dict[str, Any] = Field(
        default_factory=dict, description="Verification results with scores"
    )
    k_verification: Dict[str, Any] = Field(
        default_factory=dict,
        description="Verification results with scores from knowledge search",
    )
