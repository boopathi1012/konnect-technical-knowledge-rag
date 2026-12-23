def chunk_text(
    text: str,
    chunk_size: int = 800,
    overlap: int = 120,
) -> list[str]:
    """Split text into overlapping chunks, preferring word boundaries."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be non-negative and smaller than chunk_size")

    normalized_text = " ".join(text.split())
    if not normalized_text:
        return []

    chunks = []
    start = 0

    while start < len(normalized_text):
        end = min(start + chunk_size, len(normalized_text))

        if end < len(normalized_text):
            boundary = normalized_text.rfind(
                " ",
                start + chunk_size // 2,
                end,
            )
            if boundary > start:
                end = boundary

        chunks.append(normalized_text[start:end].strip())

        if end == len(normalized_text):
            break

        next_start = max(end - overlap, start + 1)
        overlap_boundary = normalized_text.rfind(" ", start, next_start)
        start = overlap_boundary + 1 if overlap_boundary != -1 else next_start

    return chunks