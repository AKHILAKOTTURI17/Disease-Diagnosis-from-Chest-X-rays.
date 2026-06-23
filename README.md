# AI-Based Disease Diagnosis from Chest X-Ray Images using CNN

A complete end-to-end web application that classifies chest X-ray images as **Normal** or **Pneumonia** using a **MobileNetV2 transfer learning model**, exposes a **FastAPI inference API**, and provides a **React + Tailwind medical dashboard** with **Grad-CAM explainability**.

## Project Overview

This project includes:

- Model training pipeline with augmentation and callbacks
- Backend API for prediction and Grad-CAM generation
- Frontend for drag-and-drop upload, confidence display, and heatmap visualization
- Dockerized backend deployment support

## Project Structure

```text
xray-ai-diagnosis/
│
├── backend/
│   ├── main.py
│   ├── model/
│   │   ├── train.py
│   │   ├── model.py
│   │   ├── utils.py
│   │   ├── __init__.py
│   │   └── saved_model/
│   ├── static/
│   │   └── heatmaps/
│   ├── requirements.txt
│   └── Dockerfile
│
├── frontend/
│   ├── src/
│   │   ├── components/
│   │   │   ├── Upload.jsx
│   │   │   ├── Result.jsx
│   │   │   └── Heatmap.jsx
│   │   ├── App.jsx
│   │   ├── main.jsx
│   │   └── index.css
│   ├── index.html
│   ├── package.json
│   ├── tailwind.config.js
│   ├── postcss.config.js
│   └── vite.config.js
│
└── README.md
```

---

## 1) Installation

### Prerequisites

- Python 3.10+
- Node.js 18+
- npm 9+
- (Optional) Docker

### Clone / open project

```bash
cd xray-ai-diagnosis
```

---

## 2) Dataset Setup (Kaggle Chest X-Ray Pneumonia)

Use the dataset:

- **Chest X-Ray Images (Pneumonia)** from Kaggle

Expected folder format:

```text
data/chest_xray/
  train/
    NORMAL/
    PNEUMONIA/
  val/
    NORMAL/
    PNEUMONIA/
  test/
    NORMAL/
    PNEUMONIA/
```

### Automatic dataset path variable

The training script resolves path in this order:

1. `DATASET_PATH` environment variable
2. `backend/../data/chest_xray`
3. `project_root/data/chest_xray`

So either:

- Place dataset at `data/chest_xray`, or
- Set `DATASET_PATH` explicitly.

---

## 3) How to Train Model

From project root:

```bash
cd backend
pip install -r requirements.txt
```

Run training:

```bash
python -m model.train
```

Best model is saved to:

- `backend/model/saved_model/best_model.keras`

Training setup includes:

- Resize: 224x224
- Normalize: [0,1]
- Augmentation: rotation, horizontal flip, zoom, shear
- MobileNetV2 transfer learning (frozen base)
- Loss: binary crossentropy
- Optimizer: Adam
- Metrics: accuracy, precision, recall
- Callbacks: EarlyStopping, ModelCheckpoint

---

## 4) How to Run Backend (FastAPI)

```bash
cd backend
pip install -r requirements.txt
uvicorn main:app --host 0.0.0.0 --port 8000
```

API endpoints:

- `GET /` health check
- `POST /predict` image upload prediction

Example response:

```json
{
  "prediction": "Pneumonia",
  "confidence": 0.9472,
  "heatmap_url": "/static/heatmaps/<file>.png"
}
```

---

## 5) How to Run Frontend (React + Vite + Tailwind)

```bash
cd frontend
npm install
npm run dev
```

Frontend runs at:

- `http://localhost:5173`

By default frontend calls backend at:

- `http://localhost:8000`

Optional environment override:

- Create `frontend/.env` with:

```bash
VITE_API_URL=http://localhost:8000
```

---

## 6) Docker Instructions (Backend)

From project root:

```bash
cd backend
docker build -t xray-ai-backend .
docker run -p 8000:8000 xray-ai-backend
```

Container uses:

- Base image: `python:3.10-slim`
- Exposed port: `8000`

---

## 7) Features Implemented

- ✅ End-to-end image classification (Normal vs Pneumonia)
- ✅ Prediction confidence score
- ✅ Grad-CAM heatmap generation + overlay
- ✅ Drag-and-drop upload UI
- ✅ Loading spinner + robust error handling
- ✅ Confidence bar visualization
- ✅ Prediction history table
- ✅ Deployable backend with Docker

---

## 8) Future Improvements

- Add multi-class diagnosis (`Normal`, `Pneumonia`, `Tuberculosis`)
- Add user authentication and case management
- Store prediction history in a database
- Integrate PACS/RIS workflows
- Add model versioning and experiment tracking (MLflow)
- Add CI/CD and cloud deployment (Azure/AWS/GCP)

---

## 9) Important Note

This project is for **research and educational purposes only** and is **not a substitute for clinical diagnosis** by certified medical professionals.
