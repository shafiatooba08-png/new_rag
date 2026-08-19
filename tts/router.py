from fastapi import APIRouter
from fastapi.responses import FileResponse
from pydantic import BaseModel

from .service import TTSService


router = APIRouter(
    prefix="/tts",
    tags=["TTS"]
)

tts_service = TTSService()


class TTSRequest(BaseModel):
    text: str


@router.post("/generate")
async def generate_speech(request: TTSRequest):
    filepath = tts_service.generate_audio(request.text)
    return FileResponse(
        filepath,
        media_type="audio/wav",
        filename="response.wav"
    )