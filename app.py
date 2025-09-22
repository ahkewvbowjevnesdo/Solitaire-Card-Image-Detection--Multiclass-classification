import streamlit as st
from tensorflow.keras.models import load_model
import numpy as np
import os
from tensorflow.keras.preprocessing import image
from PIL import Image

ImgSize = (128,128)
model = load_model("Solitaire_Detect.keras")
DIR = r"C:\Users\user\Image Detection - Pr 03\Solitaire\Card Sets"

class_names = sorted(os.listdir(DIR))

st.title("Solitaire Card Detector")

uploaded = st.file_uploader("Upload your image here...", type = ["jpg","jpeg","png"])

if uploaded is not None:
    img = Image.open(uploaded).convert("RGB")
    st.image(img, caption="Uploaded image", use_container_width=True)

    img = img.resize(ImgSize)
    img_array = image.img_to_array(img)
    img_array = img_array/255.0
    img_array = np.expand_dims(img_array, axis = 0)

    prediction = model.predict(img_array)
    
    predicted_class = class_names[np.argmax(prediction)]

    st.success(f"Predicted class: **{predicted_class.upper()}**")
    
    
