import pyttsx3
import uuid
import os


class TTSService:

    def __init__(self):

        self.engine = pyttsx3.init()

        self.engine.setProperty(
            "rate",
            150
        )

        self.engine.setProperty(
            "volume",
            1.0
        )


    def generate_audio(
        self,
        text
    ):

        os.makedirs(
            "audio",
            exist_ok=True
        )


        filename = (
            f"response_{uuid.uuid4()}.wav"
        )


        filepath = os.path.join(
            "audio",
            filename
        )


        self.engine.save_to_file(
            text,
            filepath
        )


        self.engine.runAndWait()


        return filepath