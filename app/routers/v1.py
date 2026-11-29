import base64

from fastapi import APIRouter, File, HTTPException, Response, UploadFile

from app import services
from app.schemas import AssistantResponse, SpeakRequest, TextRequest, TextResponse

router = APIRouter(prefix="/v1", tags=["assistant"])


@router.post("/voice", response_model=AssistantResponse)
async def handle_voice(file: UploadFile = File(...), audio_reply: bool = False) -> AssistantResponse:
    """Voice in, text out. With ?audio_reply=true the reply is also returned as base64 WAV speech."""
    audio = await file.read()
    if not audio:
        raise HTTPException(status_code=400, detail="Empty audio file")
    transcript = await services.transcribe(audio)
    intent = await services.classify_intent(transcript)
    reply = await services.generate_reply(transcript, intent)
    reply_audio = None
    if audio_reply:
        from app import tts

        spoken = reply.split("] ", 1)[-1]  # drop the "[intent] " prefix
        reply_audio = base64.b64encode(await tts.synthesize(spoken)).decode()
    return AssistantResponse(transcript=transcript, intent=intent, reply=reply, reply_audio_b64=reply_audio)


@router.post("/speak", response_class=Response, responses={200: {"content": {"audio/wav": {}}}})
async def speak(req: SpeakRequest) -> Response:
    """Text-to-speech: returns the spoken text as a WAV file."""
    from app import tts

    return Response(content=await tts.synthesize(req.text), media_type="audio/wav")


@router.post("/text", response_model=TextResponse)
async def handle_text(req: TextRequest, audio_reply: bool = False) -> TextResponse:
    """Text in, text out (same pipeline as /voice, minus speech-to-text)."""
    intent = await services.classify_intent(req.text)
    reply = await services.generate_reply(req.text, intent)
    reply_audio = None
    if audio_reply:
        from app import tts

        reply_audio = base64.b64encode(await tts.synthesize(reply.split("] ", 1)[-1])).decode()
    return TextResponse(intent=intent, reply=reply, reply_audio_b64=reply_audio)
