from pydantic import BaseModel, Field


class AssistantResponse(BaseModel):
    transcript: str
    intent: str
    reply: str


class SpeakRequest(BaseModel):
    text: str = Field(min_length=1, max_length=500)
