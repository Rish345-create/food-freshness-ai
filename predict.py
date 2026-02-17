import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing import image
import sys

# Load trained model
model = tf.keras.models.load_model("fruit_freshness_model.h5")

# Path of image (change this to your test image)
img_path = "test.jpg"

# Load image
img = image.load_img(img_path, target_size=(150,150))
img_array = image.img_to_array(img)
img_array = np.expand_dims(img_array, axis=0)
img_array = img_array / 255.0

# Predict
prediction = model.predict(img_array)

if prediction[0][0] > 0.5:
    print("Prediction: Rotten")
else:
    print("Prediction: Fresh")
