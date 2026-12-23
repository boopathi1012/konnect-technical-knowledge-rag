import re

from rank_bm25 import BM25Okapi

from app.schemas.document import DocumentChunk


def tokenize(text: str) -> list[str]:
    return re.findall(r"\b\w+\b", text.lower())


class BM25Index:
    def __init__(self, chunks: list[DocumentChunk]) -> None:
        self.chunks = chunks
        tokenized_chunks = [tokenize(chunk.text) for chunk in chunks]
        self.index = BM25Okapi(tokenized_chunks) if tokenized_chunks else None

    def search(self, query: str, top_k: int = 5) -> list[dict]:
        if top_k <= 0:
            raise ValueError("top_k must be greater than zero")
        if self.index is None:
            return []

        query_tokens = tokenize(query)
        if not query_tokens:
            return []

        scores = self.index.get_scores(query_tokens)
        ranked_indexes = sorted(
            range(len(self.chunks)),
            key=lambda index: scores[index],
            reverse=True,
        )

        return [
            {
                "chunk_id": self.chunks[index].chunk_id,
                "text": self.chunks[index].text,
                "metadata": {
                    "source": self.chunks[index].source,
                    **self.chunks[index].metadata,
                },
                "score": float(scores[index]),
            }
            for index in ranked_indexes
            if scores[index] > 0
        ][:top_k]