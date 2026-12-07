class FusionEngine:

    def __init__(self):
        print("Initializing Multimodal Fusion Engine...")

    def fuse(self, text_data=None, image_data=None, audio_data=None):

        fused_data = {
            "text_information": text_data,
            "image_information": image_data,
            "audio_information": audio_data
        }

        available_inputs = []

        if text_data:
            available_inputs.append("Text")

        if image_data:
            available_inputs.append("Image")

        if audio_data:
            available_inputs.append("Audio")

        fused_data["available_modalities"] = available_inputs

        return fused_data


if __name__ == "__main__":

    fusion = FusionEngine()

    result = fusion.fuse(
        text_data={"text": "A person is walking"},
        image_data={"description": "A person outdoors"},
        audio_data={"transcription": "Someone is walking"}
    )

    print("\nFused Multimodal Data:")
    print(result)