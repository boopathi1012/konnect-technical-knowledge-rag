import json
from pathlib import Path

from app.services.retrieval_service import ingest_documents, retrieve


def main() -> None:
    evaluation_file = Path(__file__).with_name("queries.json")
    cases = json.loads(evaluation_file.read_text(encoding="utf-8"))

    indexed_count = ingest_documents()
    print(f"Indexed chunks: {indexed_count}")

    hits = 0
    for case in cases:
        results = retrieve(
            case["question"],
            candidate_k=3,
            top_k=1,
        )
        actual = results[0]["chunk_id"] if results else None
        expected = case["expected_chunk_id"]
        hit = actual == expected
        hits += int(hit)

        print(
            f"{'PASS' if hit else 'MISS'} | "
            f"expected={expected} actual={actual} | "
            f"{case['question']}"
        )

    print(f"Top-1 hit rate: {hits}/{len(cases)} ({hits / len(cases):.0%})")


if __name__ == "__main__":
    main()