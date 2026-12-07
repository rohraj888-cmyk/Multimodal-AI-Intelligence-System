class LLMEngine:

    def __init__(self):
        print("Initializing LLM Engine...")

    def generate_response(self, fused_data):

        if not fused_data:
            return "No information available to analyze."

        available_modalities = fused_data.get(
            "available_modalities", []
        )

        response = "Multimodal AI Analysis:\n"

        if "Text" in available_modalities:
            response += (
                "\nText Information: "
                + str(fused_data.get("text_information"))
            )

        if "Image" in available_modalities:
            response += (
                "\nImage Information: "
                + str(fused_data.get("image_information"))
            )

        if "Audio" in available_modalities:
            response += (
                "\nAudio Information: "
                + str(fused_data.get("audio_information"))
            )

        response += (
            "\n\nAll available modalities have been "
            "combined for analysis."
        )

        return response


if __name__ == "__main__":

    engine = LLMEngine()

    sample_data = {
        "text_information": {"text": "A person is walking"},
        "image_information": {"description": "A person outdoors"},
        "audio_information": {"transcription": "Someone is walking"},
        "available_modalities": ["Text", "Image", "Audio"]
    }

    result = engine.generate_response(sample_data)

    print("\nGenerated Response:")
    print(result)