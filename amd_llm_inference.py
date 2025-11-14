import os
import streamlit as st
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
from diffusers import StableDiffusionPipeline
from PIL import Image
import threading
from concurrent.futures import ThreadPoolExecutor

# AMD EPYC Optimizations for 64-core CPU
# Set environment variables for OpenMP threading to utilize all 64 cores
os.environ['OMP_NUM_THREADS'] = '64'
os.environ['MKL_NUM_THREADS'] = '64'  # Fallback for Intel MKL if present, but AMD can use OpenBLAS
os.environ['OPENBLAS_NUM_THREADS'] = '64'

# PyTorch CPU threading optimization
torch.set_num_threads(64)
torch.set_num_interop_threads(64)

# For better performance on AMD EPYC, enable oneDNN optimizations from the oneAPI stack (works on x86 AMD CPUs)
torch.backends.onednn.enabled = True

# Model names (
# for text, we'll use a Llama-like model. In 2025,  'meta-llama/Llama-4-Scout-17B-16E'.
# For images, using Stable Diffusion as a proxy for image generation from text prompts.
# If meta-llama/Llama-4-Scout-17B-16E supports native image gen, adapt accordingly.
TEXT_MODEL_NAME = "meta-llama/Llama-4-Scout-17B-16E" 
IMAGE_MODEL_NAME = "runwayml/stable-diffusion-v1-5"

# Global variables for models (loaded once)
@st.cache_resource
def load_text_model():
    tokenizer = AutoTokenizer.from_pretrained(TEXT_MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(
        TEXT_MODEL_NAME,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map="cpu",  # Force CPU for EPYC
        low_cpu_mem_usage=True
    )
    pipe = pipeline(
        "text-generation",
        model=model,
        tokenizer=tokenizer,
        device=-1  # CPU
    )
    return pipe

@st.cache_resource
def load_image_model():
    pipe = StableDiffusionPipeline.from_pretrained(
        IMAGE_MODEL_NAME,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        use_safetensors=True
    )
    pipe = pipe.to("cpu")  # Force CPU for EPYC
    pipe.enable_attention_slicing()  # Memory optimization
    pipe.enable_cpu_offload()  # For CPU inference
    return pipe

# Custom CSS for beautiful UI
st.markdown("""
    <style>
    .main {
        background-color: #f0f2f6;
    }
    .stApp {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    }
    .stButton > button {
        background: linear-gradient(45deg, #FF6B6B, #4ECDC4);
        color: white;
        border-radius: 10px;
        border: none;
        padding: 10px 20px;
        font-weight: bold;
    }
    .stTextInput > div > div > input {
        border-radius: 10px;
        border: 2px solid #4ECDC4;
    }
    .output-box {
        background-color: white;
        padding: 20px;
        border-radius: 15px;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    }
    </style>
""", unsafe_allow_html=True)

def generate_text(_prompt, text_pipe):
    with torch.no_grad():
        result = text_pipe(
            _prompt,
            max_new_tokens=200,
            num_return_sequences=1,
            do_sample=True,
            temperature=0.7,
            pad_token_id=text_pipe.tokenizer.eos_token_id
        )
    return result[0]['generated_text']

def generate_image(_prompt, image_pipe):
    with torch.no_grad():
        image = image_pipe(_prompt, num_inference_steps=20, guidance_scale=7.5).images[0]
    return image

# Streamlit App
st.title("🚀 Llama 4 Scout Inference on AMD EPYC")
st.subheader("Generate Text & Images with 64-Core Power! 💻")

# Sidebar for info
with st.sidebar:
    st.header("⚙️ Optimizations")
    st.write("• Utilizes all 64 AMD EPYC cores via OpenMP & PyTorch threading")
    st.write("• CPU-only inference with oneDNN acceleration")
    st.write("• Low-memory usage for large models")
    st.write("\n**Models:**")
    st.write(f"- Text: {TEXT_MODEL_NAME}")
    st.write(f"- Images: {IMAGE_MODEL_NAME}")

# Load models (cached)
text_pipe = load_text_model()
image_pipe = load_image_model()

# Main input
prompt = st.text_input(
    "Enter your prompt:",
    placeholder="Describe something amazing...",
    help="E.g., 'A futuristic city at dusk' for images or text."
)

col1, col2 = st.columns(2)

with col1:
    if st.button("✨ Generate Text"):
        if prompt:
            with st.spinner("Generating text on 64 cores..."):
                text_result = generate_text(prompt, text_pipe)
                st.markdown('<div class="output-box">', unsafe_allow_html=True)
                st.write("**Generated Text:**")
                st.write(text_result)
                st.markdown('</div>', unsafe_allow_html=True)

with col2:
    if st.button("🖼️ Generate Image"):
        if prompt:
            with st.spinner("Generating image on 64 cores..."):
                image_result = generate_image(prompt, image_pipe)
                st.markdown('<div class="output-box">', unsafe_allow_html=True)
                st.image(image_result, caption="Generated Image", use_column_width=True)
                st.markdown('</div>', unsafe_allow_html=True)

# Footer
st.markdown("---")
st.markdown("*Powered by Streamlit & AMD EPYC | Optimized for CPU Inference*")
