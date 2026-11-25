from pydantic import BaseModel


class AssistantResponse(BaseModel):
    transcript: str
    intent: str
    reply: str
