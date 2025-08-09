import os
import gdown
import streamlit as st
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import tensorflow as tf
import gdown
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

# Helper function to download model from Google Drive
def download_model(file_id, output_name):
    url = f"https://drive.google.com/uc?id={file_id}"
    gdown.download(url, output_name, quiet=False)
                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            
MOBILENET_ID = "1llvFI0FUCYHUh8TUnpSVhSeFMaSClfKh"  
VGG16_ID = "1oK2PmqoDqTlOLAa2aglNprA2E63h-D4w"  

download_model(MOBILENET_ID, "mobilenet_model.h5")
download_model(VGG16_ID, "vgg16_model.h5")

# Load the models
mobilenet_model = load_model("mobilenet_model.h5")
vgg16_model = load_model("vgg16_model.h5")

# ---------------------------
# Classes
# ---------------------------
class_names = ['buildings', 'forest', 'glacier', 'mountain', 'sea', 'street']

# ---------------------------
# Streamlit UI
# ---------------------------
st.set_page_config(page_title="Intel Image Classifier", page_icon="🌍", layout="wide")

st.sidebar.title("⚙️ Settings")
model_choice = st.sidebar.radio("Choose model:", ("MobileNetV2", "VGG16"))

st.sidebar.markdown("### Supported Categories (Upload in these only)")
st.sidebar.markdown("""
- 🏛️ Buildings  
- 🌲 Forest  
- ❄️ Glacier  
- ⛰️ Mountain  
- 🌊 Sea  
- 🛣️ Street
""")

# Hero Section
st.markdown("""
<div style="text-align:center; padding: 10px 0;">
    <h1 style="color:#1f77b4; font-size: 40px;">Intel Image Classification</h1>
    <p style="font-size:18px; color:#555;">Classify images into 6 categories using pre-trained CNN models (MobileNet & VGG16)</p>
</div>
""", unsafe_allow_html=True)

# File Upload
uploaded_file = st.file_uploader("Upload an image (JPG/PNG)", type=["jpg", "png", "jpeg"])

# Prediction Function
def predict(img, model):
    img = img.resize((224, 224))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0) / 255.0
    predictions = model.predict(img_array)[0]
    predicted_class = class_names[np.argmax(predictions)]
    confidence = np.max(predictions) * 100
    top3_idx = predictions.argsort()[-3:][::-1]
    top3 = [(class_names[i], predictions[i]*100) for i in top3_idx]
    return predicted_class, confidence, top3, predictions

# Show Prediction
if uploaded_file is not None:
    img = Image.open(uploaded_file)
    st.image(img, caption="Uploaded Image", use_container_width=True)

    model = mobilenet_model if model_choice == "MobileNetV2" else vgg16_model
    predicted_class, confidence, top3, predictions = predict(img, model)

    st.markdown(f"""
    <div style="background:#f9f9f9; padding:20px; border-radius:12px; border:1px solid #ddd; margin-top:20px;">
        <h3 style="color:#333;">Predicted Class: <span style="color:#1f77b4;">{predicted_class}</span></h3>
        <p style="font-size:18px;">Confidence: <b>{confidence:.2f}%</b></p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### Top 3 Predictions")
    for cls, prob in top3:
        st.write(f"- **{cls}**: {prob:.2f}%")

    st.markdown("### Full Probability Distribution")
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.barh(class_names, predictions * 100, color='skyblue')
    ax.set_xlabel("Probability (%)")
    ax.set_xlim(0, 100)
    ax.invert_yaxis()
    ax.set_title("Class Probabilities")
    st.pyplot(fig)

else:
    st.info("Upload an image to see predictions.")

# Footer
st.markdown("""
<hr>
<div style="text-align:center; color:gray; font-size:14px;">
Built with ❤️ using Streamlit & TensorFlow
</div>
""", unsafe_allow_html=True)
