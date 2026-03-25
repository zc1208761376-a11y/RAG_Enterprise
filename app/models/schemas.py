from pydantic import BaseModel, Field
from typing import Any


class Chunk(BaseModel):
    chunk_id: str
    doc_id: str
    text: str
    title: str | None = None
    source: str | None = None
    answer_id: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class QueryRequest(BaseModel):
    question: str
    top_k: int | None = None


class Citation(BaseModel):
    chunk_id: str
    doc_id: str
    title: str | None = None
    score: float | None = None
    source: str | None = None
    snippet: str


class QueryResponse(BaseModel):
    answer: str
    citations: list[Citation]
    retrieval_mode: str = 'hybrid_rerank'
