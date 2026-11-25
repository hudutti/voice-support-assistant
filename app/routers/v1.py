from fastapi import APIRouter, File, HTTPException, UploadFile

from app import services
from app.schemas import AssistantResponse

router = APIRouter(prefix="/v1", tags=["assistant"])


@router.post("/voice", response_model=AssistantResponse)
async def handle_voice(file: UploadFile = File(...)) -> AssistantResponse:
    audio = await file.read()
    if not audio:
        raise HTTPException(status_code=400, detail="Empty audio file")
    transcript = await services.transcribe(audio)
    intent = await services.classify_intent(transcript)
    reply = await services.generate_reply(transcript, intent)
    return AssistantResponse(transcript=transcript, intent=intent, reply=reply)
