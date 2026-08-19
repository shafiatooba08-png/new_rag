import sounddevice as sd
import speech_recognition as sr
from scipy.io.wavfile import write


class SpeechToTextService:

    def __init__(self):
        self.recognizer = sr.Recognizer()


    def listen(self) -> str:

        duration = 5
        sample_rate = 16000

        print("Speak now...")

        audio = sd.rec(
            int(duration * sample_rate),
            samplerate=sample_rate,
            channels=1,
            dtype="int16"
        )

        sd.wait()

        file_name = "recorded_audio.wav"

        write(
            file_name,
            sample_rate,
            audio
        )

        print("Processing...")


        with sr.AudioFile(file_name) as source:

            audio_data = self.recognizer.record(
                source
            )


        try:
            return self.recognizer.recognize_google(
                audio_data
            )

        except sr.UnknownValueError:
            return "Could not understand audio."

        except sr.RequestError:
            return "Speech recognition service unavailable."


    def transcribe_file(self, file_path: str) -> str:

        with sr.AudioFile(file_path) as source:

            audio_data = self.recognizer.record(
                source
            )

        try:
            return self.recognizer.recognize_google(
                audio_data
            )

        except sr.UnknownValueError:
            return "Could not understand audio."

        except sr.RequestError:
            return "Speech recognition service unavailable."