def reciprocal_rank_fusion(
    result_lists: list[list[dict]],
    k: int = 60,
    top_k: int = 5,
) -> list[dict]:
    if k < 0:
        raise ValueError("k must be non-negative")
    if top_k <= 0:
        raise ValueError("top_k must be greater than zero")

    fused = {}

    for results in result_lists:
        for rank, result in enumerate(results, start=1):
            chunk_id = result["chunk_id"]

            if chunk_id not in fused:
                fused[chunk_id] = {
                    **result,
                    "rrf_score": 0.0,
                }

            fused[chunk_id]["rrf_score"] += 1 / (k + rank)

    ranked = sorted(
        fused.values(),
        key=lambda result: result["rrf_score"],
        reverse=True,
    )
    return ranked[:top_k]