from pydantic import BaseModel, Field


class DocumentChunk(BaseModel):
    chunk_id: str
    text: str
    source: str
    page: int | None = None
    metadata: dict[str, str | int | float | bool] = Field(default_factory=dict)