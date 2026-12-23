import logging
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles

from app.core.config import settings
from app.schemas.api import AskRequest, AskResponse
from app.services.generation import generate_answer
from app.services.retrieval_service import ingest_documents, retrieve


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    indexed_count = ingest_documents()
    logger.info("Indexed %s document chunks at startup", indexed_count)
    yield


app = FastAPI(
    title=settings.app_name,
    description="Local technical-document RAG demo",
    lifespan=lifespan,
)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "app": settings.app_name}


@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest) -> AskResponse:
    try:
        retrieved_chunks = retrieve(
            request.query,
            candidate_k=request.candidate_k,
            top_k=request.top_k,
        )
        result = generate_answer(request.query, retrieved_chunks)
    except httpx.HTTPError as error:
        logger.exception("Ollama request failed")
        raise HTTPException(
            status_code=503,
            detail="The local answer-generation service is unavailable.",
        ) from error

    return AskResponse(
        answer=result["answer"],
        sources=result["sources"],
    )


app.mount(
    "/",
    StaticFiles(directory=Path(__file__).parent / "static", html=True),
    name="static",
)