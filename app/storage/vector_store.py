from functools import lru_cache

import chromadb

from app.core.config import settings
from app.retrieval.embeddings import embed_texts
from app.schemas.document import DocumentChunk


@lru_cache(maxsize=1)
def get_collection():
    client = chromadb.PersistentClient(path=settings.chroma_persist_dir)
    return client.get_or_create_collection(
        name="konnect_chunks",
        metadata={"hnsw:space": "cosine"},
    )


def upsert_chunks(chunks: list[DocumentChunk]) -> int:
    if not chunks:
        return 0

    metadata = []
    for chunk in chunks:
        item = {"source": chunk.source, **chunk.metadata}
        if chunk.page is not None:
            item["page"] = chunk.page
        metadata.append(item)

    get_collection().upsert(
        ids=[chunk.chunk_id for chunk in chunks],
        documents=[chunk.text for chunk in chunks],
        metadatas=metadata,
        embeddings=embed_texts([chunk.text for chunk in chunks]),
    )
    return len(chunks)


def search_vectors(query: str, top_k: int = 5) -> list[dict]:
    if top_k <= 0:
        raise ValueError("top_k must be greater than zero")

    results = get_collection().query(
        query_embeddings=embed_texts([query]),
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )

    matches = []
    for chunk_id, document, metadata, distance in zip(
        results["ids"][0],
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
        matches.append({
            "chunk_id": chunk_id,
            "text": document,
            "metadata": metadata,
            "distance": distance,
        })

    return matches