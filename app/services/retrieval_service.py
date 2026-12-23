from pathlib import Path

from app.retrieval.fusion import reciprocal_rank_fusion
from app.retrieval.lexical import BM25Index
from app.retrieval.reranker import rerank
from app.schemas.document import DocumentChunk
from app.services.loader import load_text_file
from app.storage.vector_store import search_vectors, upsert_chunks


def ingest_documents(directory: str | Path = "data/sample_docs") -> int:
    document_dir = Path(directory)
    chunks: list[DocumentChunk] = []

    for file_path in sorted(document_dir.glob("*.txt")):
        chunks.extend(load_text_file(file_path))

    return upsert_chunks(chunks)


def retrieve(
    query: str,
    directory: str | Path = "data/sample_docs",
    candidate_k: int = 5,
    top_k: int = 3,
) -> list[dict]:
    document_dir = Path(directory)
    chunks: list[DocumentChunk] = []

    for file_path in sorted(document_dir.glob("*.txt")):
        chunks.extend(load_text_file(file_path))

    if not chunks:
        return []

    lexical_results = BM25Index(chunks).search(query, top_k=candidate_k)
    vector_results = search_vectors(query, top_k=candidate_k)
    fused_results = reciprocal_rank_fusion(
        [lexical_results, vector_results],
        top_k=candidate_k,
    )
    return rerank(query, fused_results, top_k=top_k)