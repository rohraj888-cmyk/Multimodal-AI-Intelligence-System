from transformers import pipeline
from PIL import Image

class ImageProcessor:
    def __init__(self):
        print("Loading CLIP image understanding model...")

        self.analyzer = pipeline(
            "zero-shot-image-classification",
            model="openai/clip-vit-base-patch32",
            device=-1
        )

    def process(self, image_path, labels=None):

        if labels is None:
            labels = [
                "a person",
                "an animal",
                "a vehicle",
                "a building",
                "nature",
                "food",
                "technology"
            ]

        try:
            image = Image.open(image_path).convert("RGB")

            results = self.analyzer(
                image,
                candidate_labels=labels
            )

            return {
                "image": image_path,
                "predictions": results[:5]
            }

        except Exception as error:
            return {"error": str(error)}


if __name__ == "__main__":
    processor = ImageProcessor()
    print("Image processor initialized successfully!")