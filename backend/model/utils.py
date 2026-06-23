import os
import json
from pathlib import Path
from typing import Tuple

import cv2
import matplotlib
import matplotlib.cm as cm
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Model

from model.model import load_saved_model

matplotlib.use("Agg")

DEFAULT_CLASS_NAMES = ["Normal", "Pneumonia"]
MODEL_PATH = Path(__file__).resolve().parent / "saved_model" / "best_model.keras"
CLASS_NAMES_PATH = Path(__file__).resolve().parent / "saved_model" / "class_names.json"


_cached_model = None


def resolve_dataset_path() -> Path:
    """Resolve dataset path from environment variable or common relative paths."""
    env_path = os.getenv("DATASET_PATH")
    if env_path:
        return Path(env_path).expanduser().resolve()

    common_paths = [
        Path(__file__).resolve().parents[2] / "data" / "chest_xray",
        Path(__file__).resolve().parents[3] / "data" / "chest_xray",
        Path.cwd() / "data" / "chest_xray",
    ]

    for path in common_paths:
        if path.exists():
            return path.resolve()

    return common_paths[0].resolve()


def load_model_once():
    global _cached_model
    if _cached_model is None:
        _cached_model = load_saved_model(str(MODEL_PATH))
    return _cached_model


def load_class_names() -> list[str]:
    if CLASS_NAMES_PATH.exists():
        with open(CLASS_NAMES_PATH, "r", encoding="utf-8") as file:
            data = json.load(file)
        if isinstance(data, list) and data:
            return [str(item) for item in data]
    return DEFAULT_CLASS_NAMES


def decode_image_from_bytes(image_bytes: bytes) -> np.ndarray:
    """Decode bytes to a valid OpenCV RGB image."""
    np_arr = np.frombuffer(image_bytes, np.uint8)
    image = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Could not decode image. Please upload a valid X-ray image.")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def preprocess_image(image: np.ndarray) -> np.ndarray:
    """Resize to 224x224 and normalize to [0,1]."""
    resized = cv2.resize(image, (224, 224))
    normalized = resized.astype("float32") / 255.0
    return np.expand_dims(normalized, axis=0)


def get_prediction(model, original_image: np.ndarray) -> Tuple[str, float, np.ndarray, dict, int]:
    """Return class label, confidence, preprocessed tensor, all class probabilities, and predicted class index."""
    input_tensor = preprocess_image(original_image)
    raw_output = np.array(model.predict(input_tensor, verbose=0)[0], dtype="float32")

    # Backward compatibility for older binary sigmoid models.
    if raw_output.ndim == 0 or raw_output.shape[0] == 1:
        positive = float(raw_output[0]) if raw_output.ndim > 0 else float(raw_output)
        probs = np.array([1.0 - positive, positive], dtype="float32")
    else:
        probs = raw_output / (np.sum(raw_output) + 1e-8)

    class_names = load_class_names()
    if len(class_names) != len(probs):
        class_names = [f"Class {idx}" for idx in range(len(probs))]

    pred_idx = int(np.argmax(probs))
    prediction_label = class_names[pred_idx]
    confidence = float(probs[pred_idx])
    probabilities = {class_names[idx]: round(float(prob), 4) for idx, prob in enumerate(probs)}

    return prediction_label, confidence, input_tensor, probabilities, pred_idx


def _find_last_conv_layer_name(model: tf.keras.Model) -> str:
    for layer in reversed(model.layers):
        output_tensor = getattr(layer, "output", None)
        if output_tensor is not None:
            shape = getattr(output_tensor, "shape", None)
            if shape is not None and len(shape) == 4:
                return layer.name
    raise ValueError("Could not find a 4D convolutional layer for Grad-CAM.")


def make_gradcam_heatmap(
    img_array: np.ndarray,
    model: tf.keras.Model,
    last_conv_layer_name: str = None,
    pred_index: int | None = None,
):
    """Generate Grad-CAM heatmap."""
    if last_conv_layer_name is None:
        last_conv_layer_name = _find_last_conv_layer_name(model)

    grad_model = Model(
        [model.inputs],
        [model.get_layer(last_conv_layer_name).output, model.output],
    )

    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_array)
        if pred_index is None:
            pred_index = int(tf.argmax(predictions[0]))
        class_channel = predictions[:, pred_index]

    grads = tape.gradient(class_channel, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    conv_outputs = conv_outputs[0]
    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)

    heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-8)
    return heatmap.numpy()


def create_gradcam_overlay(
    model,
    input_tensor: np.ndarray,
    original_image: np.ndarray,
    output_path: str,
    pred_index: int | None = None,
) -> str:
    """Create and save Grad-CAM overlay image."""
    heatmap = make_gradcam_heatmap(input_tensor, model, pred_index=pred_index)

    heatmap = np.uint8(255 * heatmap)
    jet = cm.get_cmap("jet")
    jet_colors = jet(np.arange(256))[:, :3]
    jet_heatmap = jet_colors[heatmap]

    jet_heatmap = cv2.resize(jet_heatmap, (original_image.shape[1], original_image.shape[0]))
    jet_heatmap = np.uint8(255 * jet_heatmap)

    superimposed_img = cv2.addWeighted(original_image, 0.6, jet_heatmap, 0.4, 0)
    superimposed_img_bgr = cv2.cvtColor(superimposed_img, cv2.COLOR_RGB2BGR)

    cv2.imwrite(output_path, superimposed_img_bgr)
    return output_path
