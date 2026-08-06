import streamlit as st
import tensorflow as tf
import numpy as np
import os
import cv2

from PIL import Image

from gradcam import make_gradcam_heatmap
from gradcam import overlay_heatmap

from disease_info import disease_info


# ------------------------------------------------
# PAGE SETTINGS
# ------------------------------------------------

st.set_page_config(
    page_title="Explainable AI Skin Lesion Detection",
    page_icon="🩺",
    layout="wide"
)

# ------------------------------------------------
# MODEL PATH
# ------------------------------------------------

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_PATH = os.path.join(
    BASE_DIR,
    "models",
    "mobilenetv2_skin_lesion.keras"
)

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_PATH)

model = load_model()

# ------------------------------------------------
# CLASS NAMES
# ------------------------------------------------

class_names = [
    "Actinic Keratoses",
    "Basal Cell Carcinoma",
    "Benign Keratosis",
    "Dermatofibroma",
    "Melanoma",
    "Melanocytic Nevus",
    "Vascular Lesion"
]

# ------------------------------------------------
# TITLE
# ------------------------------------------------

st.title("Explainable AI Skin Lesion Detection")

st.write(
    "Upload a skin lesion image and let the AI predict the disease."
)

uploaded_file = st.file_uploader(
    "Choose a Skin Image",
    type=["jpg","jpeg","png"]
)

# ------------------------------------------------
# PREDICTION
# ------------------------------------------------

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.image(
        image,
        caption="Uploaded Image",
        use_container_width=True
    )

    resized = image.resize((224,224))

    img_array = np.array(resized).astype("float32") / 255.0

    img_array = np.expand_dims(img_array, axis=0)

    prediction = model.predict(img_array)

    predicted_index = np.argmax(prediction)

    confidence = float(np.max(prediction))

    disease = class_names[predicted_index]

    st.success(f"Prediction : {disease}")

    st.info(f"Confidence : {confidence*100:.2f}%")

    st.subheader("Prediction Probability")

    probability = {}

    for i,name in enumerate(class_names):
        probability[name] = float(prediction[0][i])

    st.bar_chart(probability)

    # --------------------------------------------
    # Grad-CAM
    # --------------------------------------------

    heatmap = make_gradcam_heatmap(
        img_array,
        model,
        "out_relu"
    )

    original = np.array(resized)

    gradcam = overlay_heatmap(
        original,
        heatmap
    )

    st.subheader("Grad-CAM Explanation")

    st.image(
        gradcam,
        caption="AI Attention Heatmap",
        use_container_width=True
    )

    # --------------------------------------------
    # Disease Information
    # --------------------------------------------

    info = disease_info[disease]

    st.subheader("Disease Description")

    st.write(info["description"])

    st.subheader("Risk")

    st.write(info["risk"])

    st.subheader("Treatment")

    st.write(info["treatment"])

    st.subheader("Prevention")

    st.write(info["prevention"])

st.markdown("---")

st.warning(
"""
⚠️ Medical Disclaimer

This application is intended for educational purposes only.

It should not be used as a replacement for professional medical diagnosis or treatment.
"""
)