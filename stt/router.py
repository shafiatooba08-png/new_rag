import os
import uuid

from fastapi import APIRouter, UploadFile, File
from pydub import AudioSegment

from .service import SpeechToTextService


router = APIRouter(
    prefix="/voice",
    tags=["STT"]
)


stt_service = SpeechToTextService()


@router.post("/transcribe")
async def transcribe_audio(
    file: UploadFile = File(...)
):

    os.makedirs(
        "audio_uploads",
        exist_ok=True
    )

    raw_filename = os.path.join(
        "audio_uploads",
        f"{uuid.uuid4()}.webm"
    )

    wav_filename = raw_filename.replace(".webm", ".wav")

    with open(raw_filename, "wb") as f:
        contents = await file.read()
        f.write(contents)

    try:
        audio = AudioSegment.from_file(raw_filename)
        audio.export(wav_filename, format="wav")

        text = stt_service.transcribe_file(
            wav_filename
        )

    finally:
        if os.path.exists(raw_filename):
            os.remove(raw_filename)
        if os.path.exists(wav_filename):
            os.remove(wav_filename)

    return {
        "text": text
    }