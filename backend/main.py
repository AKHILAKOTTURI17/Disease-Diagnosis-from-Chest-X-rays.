import os
import uuid
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from model.utils import (
    create_gradcam_overlay,
    decode_image_from_bytes,
    get_prediction,
    load_class_names,
    load_model_once,
)


BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
HEATMAP_DIR = STATIC_DIR / "heatmaps"
HEATMAP_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(
    title="AI-Based Disease Diagnosis API",
    description="Chest X-ray pneumonia diagnosis with explainability",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

MODEL = None


@app.get("/")
def health_check() -> dict:
    model_exists = (BASE_DIR / "model" / "saved_model" / "best_model.keras").exists()
    classes = load_class_names() if model_exists else []
    return {
        "status": "ok",
        "message": "Chest X-ray diagnosis API is running.",
        "model_ready": model_exists,
        "classes": classes,
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)) -> dict:
    global MODEL

    if MODEL is None:
        try:
            MODEL = load_model_once()
        except FileNotFoundError as exc:
            raise HTTPException(
                status_code=503,
                detail="Model file not found. Train the model first: python -m model.train",
            ) from exc

    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Please upload a valid image file.")

    image_bytes = await file.read()
    try:
        original_image = decode_image_from_bytes(image_bytes)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    prediction_label, confidence, input_tensor, class_probabilities, pred_idx = get_prediction(MODEL, original_image)

    file_name = f"{uuid.uuid4().hex}.png"
    heatmap_path = HEATMAP_DIR / file_name
    create_gradcam_overlay(
        model=MODEL,
        input_tensor=input_tensor,
        original_image=original_image,
        output_path=str(heatmap_path),
        pred_index=pred_idx,
    )

    return {
        "prediction": prediction_label,
        "confidence": round(float(confidence), 4),
        "class_probabilities": class_probabilities,
        "heatmap_url": f"/static/heatmaps/{file_name}",
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="0.0.0.0", port=int(os.getenv("PORT", "8000")), reload=False)
