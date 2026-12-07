import streamlit as st
import os

from modules.text_processor import TextProcessor
from modules.image_processor import ImageProcessor
from modules.audio_processor import AudioProcessor
from modules.fusion_engine import FusionEngine
from modules.llm_engine import LLMEngine


st.set_page_config(
    page_title="Multimodal AI Intelligence System",
    page_icon="🤖",
    layout="wide"
)

st.title("🤖 Multimodal AI Intelligence System")
st.write(
    "An AI system that understands Text, Images, and Audio together."
)

st.divider()

# Initialize modules only when required
@st.cache_resource
def load_fusion_engine():
    return FusionEngine()

@st.cache_resource
def load_llm_engine():
    return LLMEngine()

fusion_engine = load_fusion_engine()
llm_engine = load_llm_engine()

# User inputs
st.header("1. Enter Your Inputs")

text_input = st.text_area(
    "Enter your text:",
    placeholder="Type something here..."
)

image_file = st.file_uploader(
    "Upload an image",
    type=["jpg", "jpeg", "png"]
)

audio_file = st.file_uploader(
    "Upload an audio file",
    type=["wav", "mp3", "m4a"]
)

if image_file:
    st.image(image_file, caption="Uploaded Image", width=300)

if st.button("Analyze with Multimodal AI"):

    if not text_input and not image_file and not audio_file:
        st.warning("Please provide at least one input.")

    else:
        text_data = None
        image_data = None
        audio_data = None

        try:
            with st.spinner("Processing your inputs..."):

                if text_input:
                    with st.spinner("Analyzing text..."):
                        processor = TextProcessor()
                        text_data = processor.process(text_input)

                if image_file:
                    with st.spinner("Analyzing image..."):
                        os.makedirs("uploads", exist_ok=True)
                        image_path = os.path.join(
                            "uploads", image_file.name
                        )

                        with open(image_path, "wb") as f:
                            f.write(image_file.getbuffer())

                        processor = ImageProcessor()
                        image_data = processor.process(image_path)

                if audio_file:
                    with st.spinner("Analyzing audio..."):
                        os.makedirs("uploads", exist_ok=True)
                        audio_path = os.path.join(
                            "uploads", audio_file.name
                        )

                        with open(audio_path, "wb") as f:
                            f.write(audio_file.getbuffer())

                        processor = AudioProcessor()
                        audio_data = processor.process(audio_path)

                fused_data = fusion_engine.fuse(
                    text_data=text_data,
                    image_data=image_data,
                    audio_data=audio_data
                )

                response = llm_engine.generate_response(fused_data)

            st.success("Analysis completed!")

            st.header("2. Individual Results")

            if text_data:
                st.subheader("Text Analysis")
                st.json(text_data)

            if image_data:
                st.subheader("Image Analysis")
                st.json(image_data)

            if audio_data:
                st.subheader("Audio Transcription")
                st.json(audio_data)

            st.header("3. Combined Multimodal Results")
            st.json(fused_data)

            st.header("4. AI Generated Response")
            st.write(response)

        except Exception as error:
            st.error(f"An error occurred: {error}")