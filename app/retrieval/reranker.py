from functools import lru_cache

from sentence_transformers import CrossEncoder

from app.core.config import settings


@lru_cache(maxsize=1)
def get_reranker() -> CrossEncoder:
    return CrossEncoder(settings.reranker_model)


def rerank(
    query: str,
    candidates: list[dict],
    top_k: int = 5,
) -> list[dict]:
    if top_k <= 0:
        raise ValueError("top_k must be greater than zero")
    if not candidates:
        return []

    pairs = [[query, candidate["text"]] for candidate in candidates]
    scores = get_reranker().predict(pairs)

    reranked = []
    for candidate, score in zip(candidates, scores):
        reranked.append({
            **candidate,
            "reranker_score": float(score),
        })

    reranked.sort(
        key=lambda result: result["reranker_score"],
        reverse=True,
    )
    return reranked[:top_k]