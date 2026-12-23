from pathlib import Path

from app.schemas.document import DocumentChunk
from app.services.chunking import chunk_text


def load_text_file(
    file_path: str | Path,
    chunk_size: int = 800,
    overlap: int = 120,
) -> list[DocumentChunk]:
    path = Path(file_path)
    text = path.read_text(encoding="utf-8")
    chunks = chunk_text(text, chunk_size=chunk_size, overlap=overlap)

    return [
        DocumentChunk(
            chunk_id=f"{path.stem}-{index}",
            text=chunk,
            source=path.name,
            metadata={"file_path": str(path)},
        )
        for index, chunk in enumerate(chunks, start=1)
    ]