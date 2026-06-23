from pathlib import Path

from tensorflow.keras import Model
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D
from tensorflow.keras.models import load_model


def build_model(input_shape=(224, 224, 3), num_classes: int = 2) -> Model:
    """Build transfer learning model using MobileNetV2."""
    base_model = MobileNetV2(
        input_shape=input_shape,
        include_top=False,
        weights="imagenet",
    )
    base_model.trainable = False

    x = GlobalAveragePooling2D()(base_model.output)
    x = Dense(128, activation="relu")(x)
    x = Dropout(0.5)(x)
    outputs = Dense(num_classes, activation="softmax")(x)

    model = Model(inputs=base_model.input, outputs=outputs)
    return model


def load_saved_model(model_path: str):
    """Load the best trained model from disk."""
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(f"Saved model not found at: {model_path}")
    return load_model(path)
