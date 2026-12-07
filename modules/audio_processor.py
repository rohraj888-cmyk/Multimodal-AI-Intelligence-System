import whisper
import os

class AudioProcessor:

    def __init__(self):
        print("Loading Whisper audio model...")
        self.model = whisper.load_model("tiny")

    def process(self, audio_path):

        if not os.path.exists(audio_path):
            return {"error": "Audio file not found."}

        try:
            result = self.model.transcribe(audio_path)

            return {
                "transcription": result["text"],
                "language": result["language"]
            }

        except Exception as error:
            return {"error": str(error)}


if __name__ == "__main__":
    processor = AudioProcessor()
    print("Audio processor initialized successfully!")