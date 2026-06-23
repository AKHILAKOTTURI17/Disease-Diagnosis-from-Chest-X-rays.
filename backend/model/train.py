import os
import json
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from tensorflow.keras.metrics import Precision, Recall
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.image import ImageDataGenerator

from model.model import build_model
from model.utils import resolve_dataset_path


IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = int(os.getenv("EPOCHS", "20"))
MODEL_SAVE_PATH = Path(__file__).resolve().parent / "saved_model" / "best_model.keras"
CLASS_NAMES_PATH = Path(__file__).resolve().parent / "saved_model" / "class_names.json"


VALID_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
PREFERRED_CLASS_ORDER = ["Normal", "Pneumonia", "Lung Opacity", "COVID-19", "Tuberculosis"]


def _find_covid19_radiography_root(dataset_path: Path) -> Path | None:
    """Find COVID-19 Radiography dataset root if standard train/val folders are unavailable."""
    candidates = [
        dataset_path,
        dataset_path / "COVID-19_Radiography_Dataset",
        dataset_path.parent / "COVID-19_Radiography_Dataset",
        dataset_path.parent / "archive (1)" / "COVID-19_Radiography_Dataset",
        dataset_path.parent / "archive(1)" / "COVID-19_Radiography_Dataset",
    ]

    for candidate in candidates:
        if (candidate / "Normal").exists() and (
            (candidate / "Viral Pneumonia").exists()
            or (candidate / "Lung_Opacity").exists()
            or (candidate / "COVID").exists()
            or (candidate / "Tuberculosis").exists()
            or (candidate / "TB").exists()
        ):
            return candidate
    return None


def _collect_images(folder: Path) -> list[str]:
    if not folder.exists():
        return []
    return [
        str(file)
        for file in folder.rglob("*")
        if file.is_file() and file.suffix.lower() in VALID_IMAGE_EXTENSIONS
    ]


def _create_generators_from_covid19_radiography(radiography_root: Path):
    """Create multi-class generators from COVID-19 Radiography dataset structure."""
    folder_to_label = {
        "Normal": "Normal",
        "Viral Pneumonia": "Pneumonia",
        "Lung_Opacity": "Lung Opacity",
        "COVID": "COVID-19",
        "Tuberculosis": "Tuberculosis",
        "TB": "Tuberculosis",
    }

    rows = []
    for folder_name, normalized_label in folder_to_label.items():
        class_folder = radiography_root / folder_name
        image_root = class_folder / "images" if (class_folder / "images").exists() else class_folder
        for path in _collect_images(image_root):
            rows.append({"filepath": path, "label": normalized_label})

    if not rows:
        raise FileNotFoundError(
            "Could not locate any class images in COVID-19 Radiography dataset root: "
            f"{radiography_root}"
        )

    data = pd.DataFrame(rows)
    if data["label"].nunique() < 2:
        raise ValueError("At least two classes are required for training.")

    train_df, val_df = train_test_split(
        data,
        test_size=0.2,
        random_state=42,
        stratify=data["label"],
    )

    class_list = [c for c in PREFERRED_CLASS_ORDER if c in set(data["label"])]
    extra_classes = sorted(set(data["label"]) - set(class_list))
    class_list.extend(extra_classes)

    train_datagen = ImageDataGenerator(
        rescale=1.0 / 255,
        rotation_range=15,
        horizontal_flip=True,
        zoom_range=0.15,
        shear_range=0.15,
    )
    val_datagen = ImageDataGenerator(rescale=1.0 / 255)

    train_gen = train_datagen.flow_from_dataframe(
        dataframe=train_df,
        x_col="filepath",
        y_col="label",
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        classes=class_list,
        shuffle=True,
    )

    val_gen = val_datagen.flow_from_dataframe(
        dataframe=val_df,
        x_col="filepath",
        y_col="label",
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        classes=class_list,
        shuffle=False,
    )

    print("Using COVID-19 Radiography dataset fallback.")
    print(f"Dataset root: {radiography_root}")
    print("Class mapping:", train_gen.class_indices)
    return train_gen, val_gen


def create_data_generators(dataset_path: Path):
    """Create train/validation generators with augmentation and normalization."""
    train_dir = dataset_path / "train"
    val_dir = dataset_path / "val"

    if train_dir.exists() and val_dir.exists():
        train_datagen = ImageDataGenerator(
            rescale=1.0 / 255,
            rotation_range=15,
            horizontal_flip=True,
            zoom_range=0.15,
            shear_range=0.15,
        )

        val_datagen = ImageDataGenerator(rescale=1.0 / 255)

        train_gen = train_datagen.flow_from_directory(
            train_dir,
            target_size=IMG_SIZE,
            batch_size=BATCH_SIZE,
            class_mode="categorical",
        )

        val_gen = val_datagen.flow_from_directory(
            val_dir,
            target_size=IMG_SIZE,
            batch_size=BATCH_SIZE,
            class_mode="categorical",
        )

        return train_gen, val_gen

    radiography_root = _find_covid19_radiography_root(dataset_path)
    if radiography_root is not None:
        return _create_generators_from_covid19_radiography(radiography_root)

    raise FileNotFoundError(
        "Expected dataset not found. Supported layouts:\n"
        f"1) Chest X-ray Pneumonia layout with train/val at: {dataset_path}\n"
        "2) COVID-19 Radiography dataset with disease class folders (Normal, Viral Pneumonia, COVID, Lung_Opacity, TB/Tuberculosis)."
    )


def get_class_weights(train_generator):
    """Compute class weights for imbalanced classes."""
    classes = train_generator.classes
    unique_classes = np.arange(len(train_generator.class_indices))
    class_weights = compute_class_weight(
        class_weight="balanced",
        classes=unique_classes,
        y=classes,
    )
    return {idx: weight for idx, weight in enumerate(class_weights)}


def get_ordered_class_names(class_indices: dict) -> list[str]:
    class_names = [""] * len(class_indices)
    for label, idx in class_indices.items():
        class_names[idx] = label
    return class_names


def save_class_names(class_names: list[str]):
    CLASS_NAMES_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(CLASS_NAMES_PATH, "w", encoding="utf-8") as file:
        json.dump(class_names, file, ensure_ascii=False, indent=2)


def train():
    dataset_path = resolve_dataset_path()
    print(f"Using dataset path: {dataset_path}")

    train_gen, val_gen = create_data_generators(dataset_path)
    class_names = get_ordered_class_names(train_gen.class_indices)
    num_classes = len(class_names)
    print("Detected classes:", class_names)

    model = build_model(input_shape=(224, 224, 3), num_classes=num_classes)
    model.compile(
        optimizer=Adam(learning_rate=1e-4),
        loss="categorical_crossentropy",
        metrics=["accuracy", Precision(name="precision"), Recall(name="recall")],
    )

    MODEL_SAVE_PATH.parent.mkdir(parents=True, exist_ok=True)
    save_class_names(class_names)

    callbacks = [
        EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True),
        ModelCheckpoint(
            filepath=str(MODEL_SAVE_PATH),
            monitor="val_loss",
            save_best_only=True,
            verbose=1,
        ),
    ]

    class_weights = get_class_weights(train_gen)

    history = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=EPOCHS,
        callbacks=callbacks,
        class_weight=class_weights,
    )

    print("Training complete. Best model saved at:", MODEL_SAVE_PATH)
    print("Class names saved at:", CLASS_NAMES_PATH)
    return history


if __name__ == "__main__":
    tf.random.set_seed(42)
    train()
