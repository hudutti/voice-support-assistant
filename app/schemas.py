from pydantic import BaseModel, Field


class AssistantResponse(BaseModel):
    transcript: str
    intent: str
    reply: str
    reply_audio_b64: str | None = None  # WAV, base64; set when audio_reply=true


class SpeakRequest(BaseModel):
    text: str = Field(min_length=1, max_length=500)


class TextRequest(BaseModel):
    text: str = Field(min_length=1, max_length=1000)


class TextResponse(BaseModel):
    intent: str
    reply: str
    reply_audio_b64: str | None = None
