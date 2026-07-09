from flask import Flask, render_template, request
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

import numpy as np
from PIL import Image
import os

app = Flask(__name__)

UPLOAD_FOLDER = "static/uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

model = load_model("mobilenet_weather.keras")

class_names = [
    "Cloudy",
    "Rain",
    "Shine",
    "Sunrise"
]


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    file = request.files["image"]

    filepath = os.path.join(
        UPLOAD_FOLDER,
        file.filename
    )

    file.save(filepath)

    image = Image.open(filepath).convert("RGB")

    image = image.resize((224,224))

    image = np.array(image).astype(np.float32)

    image = preprocess_input(image)

    image = np.expand_dims(image, axis=0)

    prediction = model.predict(
        image,
        verbose=0
    )

    predicted_class = class_names[
        np.argmax(prediction)
    ]

    confidence = float(
        np.max(prediction) * 100
    )

    return render_template(
        "result.html",
        prediction=predicted_class,
        confidence=f"{confidence:.2f}",
        image_path=filepath
    )


if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=7860
    )