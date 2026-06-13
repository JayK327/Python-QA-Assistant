import logging

from fastapi import APIRouter, HTTPException

from app.models.schemas import AskRequest, AskResponse, HealthResponse
import app.services.rag_service as rag_service_module

logger = logging.getLogger(__name__)

router = APIRouter()


@router.get("/health", response_model=HealthResponse)
async def health():
    return HealthResponse(
        status="ok" if rag_service_module.rag_service.is_ready() else "initializing",
        index_ready=rag_service_module.rag_service.is_ready(),
        doc_count=rag_service_module.rag_service.doc_count(),
    )


@router.post("/ask", response_model=AskResponse)
async def ask(payload: AskRequest):
    if not rag_service_module.rag_service.is_ready():
        raise HTTPException(status_code=503, detail="Service is still initializing, try again shortly")

    try:
        return await rag_service_module.rag_service.ask(payload.question, top_k=payload.top_k)
    except Exception as e:
        logger.error(f"Error processing question: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="Failed to process question")
