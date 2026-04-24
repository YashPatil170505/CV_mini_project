# 🚗 CV + CNN + Transformer Based Number Plate Recognition System

A complete end-to-end Number Plate Recognition (NPR) system using classical Computer Vision, CNN backbone, and Transformer-based character recognition — with a Flask web dashboard.

---

## 📁 Project Structure

```
hack/
├── app/
│   ├── static/           # CSS, JS, images for the dashboard
│   ├── templates/        # HTML templates
│   ├── __init__.py
│   ├── routes.py         # Flask API routes
│   └── dashboard.py      # Analytics & parking management
├── model/
│   ├── cnn_backbone.py   # CNN feature extractor (EfficientNet-style)
│   ├── transformer.py    # Transformer encoder-decoder for OCR
│   ├── pipeline.py       # Full inference pipeline
│   └── train.py          # Training script
├── cv_preprocessing/
│   ├── segmentation.py   # Thresholding, region growing, Canny
│   ├── corner_detection.py # Harris corner detector
│   └── plate_extractor.py  # Combined CV pipeline
├── postprocessing/
│   ├── duplicate_detection.py  # Levenshtein distance
│   └── location_intelligence.py # Parking zone mapping
├── data/
│   ├── sample_plates/    # Sample test images
│   └── dataset_loader.py # Dataset handling (70/15/15 split)
├── deployment/
│   ├── Dockerfile
│   ├── docker-compose.yml
│   └── .github/workflows/ci_cd.yml
├── requirements.txt
├── run.py                # Entry point
└── README.md
```

---

## 🚀 Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the web dashboard
```bash
python run.py
```

### 3. Open in browser
```
http://localhost:5000
```

---

## 🧠 How It Works

### Step 1 — Computer Vision Preprocessing
- **Thresholding** isolates bright number plate regions
- **Canny Edge Detection** finds plate boundaries
- **Harris Corner Detection** refines plate corners
- **Perspective Correction** straightens tilted plates

### Step 2 — CNN Feature Extraction
- Lightweight EfficientNet-style CNN extracts spatial features from the plate region

### Step 3 — Transformer OCR
- Transformer encoder-decoder reads character sequence from CNN features
- Uses CTC Loss for sequence alignment

### Step 4 — Post-Processing & Analytics
- Levenshtein distance for duplicate plate detection
- Parking zone mapping & occupancy tracking

### Step 5 — Dashboard
- Real-time plate recognition from uploaded images
- Analytics charts for parking management

---

## 📊 Tech Stack

| Component | Technology |
|-----------|-----------|
| Backend | Flask (Python) |
| CV Preprocessing | OpenCV |
| Deep Learning | PyTorch |
| Dashboard | HTML + CSS + Chart.js |
| Deployment | Docker + GitHub Actions |
| Dataset | Indian Number Plates (Kaggle) |
