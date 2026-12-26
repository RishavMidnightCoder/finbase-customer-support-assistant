"""Request and response models for the chat API."""
from pydantic import BaseModel, ConfigDict, Field


class ChatRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    question: str = Field(min_length=1, max_length=500)
    conversation_id: str = Field(min_length=1, max_length=64)


class Source(BaseModel):
    id: int
    document: str
    page: int
    section: str


class ChatResponse(BaseModel):
    answer: str
    sources: list[Source]
    grounded: bool