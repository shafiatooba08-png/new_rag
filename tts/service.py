import pyttsx3
import uuid
import os


class TTSService:

    def __init__(self):

        self.engine = None

        self.rate = 150
        self.volume = 1.0

    def _get_engine(self):

        if self.engine is None:

            self.engine = pyttsx3.init("sapi5")

            self.engine.setProperty(
                "rate",
                self.rate
            )

            self.engine.setProperty(
                "volume",
                self.volume
            )

        return self.engine

    def generate_audio(self, text):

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

        engine = self._get_engine()

        engine.save_to_file(
            text,
            filepath
        )

        engine.runAndWait()

        return filepath