from flask import Flask, request, jsonify
from flask_cors import CORS
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing import image
from PIL import Image
import io

app = Flask(__name__)
CORS(app)  # Allow frontend HTML to call this API

# Load your trained model once at startup
model = tf.keras.models.load_model("fruit_freshness_model.h5")

@app.route("/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return jsonify({"error": "No image uploaded"}), 400

    file = request.files["image"]
    
    # Read and preprocess — exactly the same as your Streamlit app
    img = Image.open(io.BytesIO(file.read())).convert("RGB")
    img = img.resize((150, 150))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = img_array / 255.0

    prediction = model.predict(img_array)
    confidence = float(prediction[0][0])

    # Same logic as your Streamlit app:
    # confidence > 0.5 → Rotten, else → Fresh
    if confidence > 0.5:
        label = "Rotten"
        display_confidence = confidence
    else:
        label = "Fresh"
        display_confidence = 1 - confidence

    return jsonify({
        "label": label,
        "confidence": display_confidence
    })

if __name__ == "__main__":
    app.run(port=5000, debug=True)