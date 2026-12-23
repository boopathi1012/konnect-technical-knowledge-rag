import pytest

from app.retrieval.fusion import reciprocal_rank_fusion
from app.services.chunking import chunk_text


def test_chunk_text_returns_empty_for_blank_input():
    assert chunk_text("   ") == []


def test_chunk_text_keeps_short_text_in_one_chunk():
    assert chunk_text("KONNECT RAG demo") == ["KONNECT RAG demo"]


def test_chunk_text_rejects_overlap_equal_to_chunk_size():
    with pytest.raises(ValueError, match="overlap"):
        chunk_text("some text", chunk_size=10, overlap=10)


def test_rrf_ranks_shared_top_result_first():
    shared = {
        "chunk_id": "shared",
        "text": "shared result",
        "metadata": {"source": "shared.txt"},
    }
    left_only = {
        "chunk_id": "left",
        "text": "left result",
        "metadata": {"source": "left.txt"},
    }
    right_only = {
        "chunk_id": "right",
        "text": "right result",
        "metadata": {"source": "right.txt"},
    }

    results = reciprocal_rank_fusion(
        [[shared, left_only], [shared, right_only]],
        top_k=3,
    )

    assert results[0]["chunk_id"] == "shared"
    assert results[0]["rrf_score"] == pytest.approx(2 / 61)


def test_rrf_rejects_zero_top_k():
    with pytest.raises(ValueError, match="top_k"):
        reciprocal_rank_fusion([], top_k=0)