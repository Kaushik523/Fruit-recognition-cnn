import os
import json
import numpy as np
import streamlit as st
from PIL import Image
import tensorflow as tf

# Configure Page
st.set_page_config(
    page_title="Fruit Recognition System",
    page_icon="🍎",
    layout="centered"
)

# Custom Premium Styling
st.markdown("""
<style>
    .main {
        background-color: #f7f9fc;
    }
    .reportview-container .main .block-container {
        padding-top: 2rem;
    }
    h1 {
        color: #1e293b;
        font-family: 'Outfit', 'Inter', sans-serif;
        font-weight: 700;
        text-align: center;
        margin-bottom: 0.5rem;
    }
    .subtitle {
        color: #64748b;
        font-family: 'Inter', sans-serif;
        text-align: center;
        margin-bottom: 2rem;
        font-size: 1.1rem;
    }
    .stAlert {
        border-radius: 12px;
    }
    .card {
        background-color: white;
        padding: 1.5rem;
        border-radius: 16px;
        box-shadow: 0 4px 6px -1px rgb(0 0 0 / 0.05), 0 2px 4px -2px rgb(0 0 0 / 0.05);
        margin-bottom: 1.5rem;
    }
</style>
""", unsafe_html=True)

# Helper Paths relative to app file location
APP_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(APP_DIR)
MODEL_PATH = os.path.join(BASE_DIR, "models", "best_fruit_model.keras")
CLASS_MAP_PATH = os.path.join(BASE_DIR, "data", "processed", "class_map.json")

@st.cache_resource
def load_classification_model():
    """
    Loads and caches the Keras classification model.
    """
    if not os.path.exists(MODEL_PATH):
        return None
    try:
        model = tf.keras.models.load_model(MODEL_PATH)
        return model
    except Exception:
        return None

@st.cache_data
def load_class_mapping():
    """
    Loads and caches the class name mapping.
    """
    if not os.path.exists(CLASS_MAP_PATH):
        return None
    try:
        with open(CLASS_MAP_PATH, "r") as f:
            class_map = json.load(f)
        # return classes in index order
        return [name for name, _ in sorted(class_map.items(), key=lambda x: x[1])]
    except Exception:
        return None

# Page Header
st.markdown("<h1>Fruit Recognition CNN</h1>", unsafe_html=True)
st.markdown("<p class='subtitle'>Upload an image of a fruit and our deep learning model will classify it instantly.</p>", unsafe_html=True)

# Load resources
model = load_classification_model()
class_names = load_class_mapping()

# Check resource status
if model is None or class_names is None:
    st.error("❌ **Error: Trained Model Artifacts Missing**")
    st.info("The model and class mappings must be generated first. Please run the training pipeline using standard commands: `python src/train.py` followed by `python src/evaluate.py`.")
else:
    # Sidebar listing target fruits
    st.sidebar.markdown("### Supported Fruit Classes")
    for f in class_names:
        st.sidebar.markdown(f"- 🍎 {f}")
        
    st.sidebar.markdown("---")
    st.sidebar.info("This CNN model uses MobileNetV2 transfer learning trained on a subset of Fruits-360.")

    # Image Upload Section
    st.markdown("<div class='card'>", unsafe_html=True)
    uploaded_file = st.file_uploader(
        "Choose an image file...",
        type=["jpg", "jpeg", "png"],
        help="Upload a JPEG or PNG image of a fruit"
    )
    st.markdown("</div>", unsafe_html=True)

    if uploaded_file is not None:
        try:
            # Process and display image
            img = Image.open(uploaded_file)
            
            col1, col2 = st.columns([1, 1], gap="large")
            
            with col1:
                st.markdown("### User Image Input")
                st.image(img, use_column_width=True, caption="Uploaded Image Preview")
                
            with col2:
                st.markdown("### Classification Results")
                
                # Perform inference prep
                with st.spinner("Analyzing image features..."):
                    # Process image to match network expected shape
                    if img.mode != 'RGB':
                        img = img.convert('RGB')
                    img_resized = img.resize((100, 100), Image.Resampling.LANCZOS)
                    img_array = np.array(img_resized, dtype=np.float32)
                    img_batch = np.expand_dims(img_array, axis=0)
                    
                    # Predict
                    preds = model.predict(img_batch, verbose=0)[0]
                    top_idx = int(np.argmax(preds))
                    top_conf = float(preds[top_idx])
                    top_class = class_names[top_idx]
                    
                # 1. Output result card
                st.metric(label="Predicted Fruit", value=top_class, delta=f"{top_conf*100:.1f}% Confidence")
                
                # Confidence Warning Threshold
                confidence_threshold = 0.60
                if top_conf < confidence_threshold:
                    st.warning(f"⚠️ **Low Confidence Dynamic Warning**: The model is not confident in this classification ({top_conf*100:.1f}%). Please ensure the image contains one of the supported fruits listed in the sidebar on a clean background.")
                else:
                    st.success("✅ High confidence match identifier!")
                
                st.markdown("---")
                st.markdown("**Top Class Probabilities:**")
                
                # Sort indices
                sorted_indices = np.argsort(preds)[::-1][:3]
                for idx in sorted_indices:
                    prob = float(preds[idx])
                    class_label = class_names[idx]
                    st.markdown(f"**{class_label}**")
                    st.progress(prob)
                    st.caption(f"{prob*100:.2f}% probability matching")
                    
        except Exception as e:
            st.error(f"Error parsing image input: {e}")
