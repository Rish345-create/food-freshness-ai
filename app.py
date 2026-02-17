import streamlit as st
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing import image
from PIL import Image

# Load model
model = tf.keras.models.load_model("fruit_freshness_model.h5")

st.title("🍎 Fruit Freshness Detection App")

uploaded_file = st.file_uploader("Upload a fruit image", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    img = Image.open(uploaded_file)
    st.image(img, caption="Uploaded Image", use_column_width=True)

    img = img.resize((150,150))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = img_array / 255.0

    prediction = model.predict(img_array)

    confidence = prediction[0][0]

    if confidence > 0.5:
        st.error(f"Prediction: Rotten ❌")
        st.write(f"Confidence: {confidence*100:.2f}%")
    else:
        st.success(f"Prediction: Fresh ✅")
        st.write(f"Confidence: {(1-confidence)*100:.2f}%")
