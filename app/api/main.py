import time
from fastapi import FastAPI
from pydantic import BaseModel
from app.services.answer_service import AnswerService

app = FastAPI(title="中文 RAG", version="0.1.0")
answer_service = AnswerService()

class QueryRequest(BaseModel):
    question: str
    top_k: int = 5

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/query")
def query(req: QueryRequest):
    start = time.time()
    result = answer_service.answer(req.question, top_k=req.top_k)
    latency_ms = int((time.time() - start) * 1000)

    return {
        "question": result["question"],
        "answer": result["answer"],
        "citations": result["citations"],
        "retrieved_chunks": result["retrieved_chunks"],
        "latency_ms": latency_ms
    }