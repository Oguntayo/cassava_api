import os
import threading
import tensorflow_hub as hub
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
from flask import Flask, request, jsonify
from flask_cors import CORS

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024  # 10 MiB

# Enable CORS for all routes
CORS(app)

MODEL_URL = "https://tfhub.dev/google/cropnet/classifier/cassava_disease_V1/2"
MAX_IMAGE_PIXELS = 25_000_000
model = None
model_lock = threading.Lock()


class ModelUnavailable(Exception):
    """Raised when the model cannot be loaded for a prediction."""


def get_model():
    """Load the model on demand so a Hub outage does not prevent app startup."""
    global model
    if model is None:
        with model_lock:
            if model is None:
                try:
                    model = hub.KerasLayer(MODEL_URL)
                except Exception as exc:
                    app.logger.exception("Failed to load the prediction model")
                    raise ModelUnavailable from exc
    return model

# Class mapping in the order returned by the CropNet classifier.
class_names = (
    "Bacterial Blight",
    "Brown Streak Disease",
    "Green Mite",
    "Mosaic Disease",
    "Healthy",
    "Unknown",
)


@app.route('/')
def home():
    return "Cassava Disease Detection API"

@app.route('/status', methods=['GET'])
def status():
    return jsonify({"status": "API is running"}), 200


@app.errorhandler(413)
def request_too_large(_error):
    return jsonify({"error": "Image upload exceeds the 10 MiB limit"}), 413


@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({"error": "No file provided"}), 400

    file = request.files['file']
    if file.filename == '':
        return jsonify({"error": "No file selected"}), 400

    try:
        with Image.open(file.stream) as source_image:
            if source_image.width * source_image.height > MAX_IMAGE_PIXELS:
                return jsonify({"error": "Image dimensions exceed the supported limit"}), 400
            image = ImageOps.exif_transpose(source_image).convert("RGB")
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError, ValueError):
        return jsonify({"error": "Invalid or unsupported image"}), 400

    image = image.resize((224, 224))
    image = np.asarray(image, dtype=np.float32) / np.float32(255.0)
    image = np.expand_dims(image, axis=0)

    try:
        predictions = np.asarray(get_model()(image))
    except ModelUnavailable:
        return jsonify({"error": "Prediction model is temporarily unavailable"}), 503
    except Exception:
        app.logger.exception("Prediction failed")
        return jsonify({"error": "Could not process this image"}), 500

    if predictions.shape != (1, len(class_names)) or not np.isfinite(predictions).all():
        app.logger.error("Prediction model returned an invalid output shape or value")
        return jsonify({"error": "Prediction model returned an invalid result"}), 500

    probabilities = predictions[0]
    predicted_class = int(np.argmax(probabilities))

    result = {
        "predicted_class": class_names[predicted_class],
        "confidence_scores": {
            class_names[i]: float(score) for i, score in enumerate(probabilities)
        },
    }

    return jsonify(result)

if __name__ == '__main__':
    app.run(debug=os.environ.get("FLASK_DEBUG") == "1")
