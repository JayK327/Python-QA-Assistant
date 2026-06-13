from typing import Optional
from pydantic import BaseModel, Field


class AskRequest(BaseModel):
    question: str = Field(..., min_length=5, max_length=1000)
    top_k: Optional[int] = Field(default=None, ge=1, le=20)


class SourceDoc(BaseModel):
    question_id: str
    title: str
    score: float


class AskResponse(BaseModel):
    question: str
    answer: str
    sources: list[SourceDoc]
    model: str


class HealthResponse(BaseModel):
    status: str
    index_ready: bool
    doc_count: int
