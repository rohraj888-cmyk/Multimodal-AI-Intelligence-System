from transformers import pipeline

class TextProcessor:
    def __init__(self):
        print("Loading text analysis model...")
        self.analyzer = pipeline(
            "sentiment-analysis",
            model="distilbert-base-uncased-finetuned-sst-2-english"
        )

    def process(self, text):
        if not text or not text.strip():
            return {"error": "Please enter some text."}

        result = self.analyzer(text[:512])

        return {
            "input_text": text,
            "sentiment": result[0]["label"],
            "confidence": round(result[0]["score"], 4)
        }


if __name__ == "__main__":
    processor = TextProcessor()
    print(processor.process("This AI project is amazing!"))