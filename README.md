# 🧠 Explainable AI for Medical Imaging

> A **3-phase deep learning pipeline** for brain tumor and bone fracture detection with full explainability — using Grad-CAM, SHAP, and LIME to produce visual explanations that allow clinicians to audit and trust model predictions.

![Python](https://img.shields.io/badge/Python-3.10+-blue?style=flat-square&logo=python)
![PyTorch](https://img.shields.io/badge/PyTorch-CNN%20Training-orange?style=flat-square&logo=pytorch)
![OpenCV](https://img.shields.io/badge/OpenCV-Image%20Processing-green?style=flat-square)
![Grad-CAM](https://img.shields.io/badge/Grad--CAM-XAI-red?style=flat-square)
![SHAP](https://img.shields.io/badge/SHAP-Explainability-purple?style=flat-square)
![Flask](https://img.shields.io/badge/Flask-Web%20App-lightgrey?style=flat-square&logo=flask)
![Docker](https://img.shields.io/badge/Docker-Ready-blue?style=flat-square&logo=docker)

---

## 🎯 Overview

This project bridges the gap between AI performance and clinical trustworthiness by training high-accuracy CNN models for medical image diagnosis and wrapping them with **state-of-the-art explainability techniques**. The system targets:

- 🧠 **Brain Tumor Detection** — ≥92% accuracy on held-out test sets
- 🦴 **Bone Fracture Detection** — ≥95% accuracy on held-out test sets

All predictions are accompanied by visual heatmaps and feature attribution maps so clinicians can understand *why* the model made a decision.

---

## ✨ Features

- **🎯 High Accuracy** — ≥92% brain tumor, ≥95% bone fracture detection
- **🔍 Grad-CAM** — Class activation heatmaps highlighting the regions driving the prediction
- **📊 SHAP** — Shapley value-based pixel attribution for global + local explanations
- **🟡 LIME** — Local superpixel perturbation for model-agnostic explanations
- **🌐 Flask Web App** — Upload a scan, get a prediction + explanation overlay
- **🐳 Docker Support** — Containerized deployment with GPU support
- **📓 Jupyter Notebooks** — Fully documented 3-phase training pipeline

---

## 🏗️ Pipeline Phases

### Phase 1 — Preprocessing (`Phase1_XAI_Medical_Preprocessing.ipynb`)
- Dataset loading and validation (brain MRI + fracture X-ray images)
- CLAHE enhancement for low-contrast medical scans
- Data augmentation (flip, rotation, brightness, zoom)
- Train/validation/test splitting with class balance analysis

### Phase 2 — Model Training (`Phase2_XAI_Model_Training.ipynb`)
- CNN architecture design with PyTorch
- Transfer learning from ImageNet-pretrained backbone
- Training with Early Stopping + ReduceLROnPlateau scheduler
- Checkpoint saving for best validation accuracy

### Phase 3 — Explainability (`Phase3_XAI_Explainability.ipynb`)
- **Grad-CAM**: Gradient-weighted class activation mapping
- **SHAP**: DeepExplainer for pixel-level feature attribution
- **LIME**: LimeImageExplainer with superpixel segmentation
- Side-by-side visualization: original scan vs. explanation overlay

---

## 📊 Results

| Task | Model | Accuracy | 
|---|---|---|
| Brain Tumor Detection | CNN (Transfer Learning) | ≥ 92% |
| Bone Fracture Detection | CNN (Transfer Learning) | ≥ 95% |

---

## 🛠️ Setup & Installation

### Prerequisites
- Python 3.10+
- CUDA-capable GPU (recommended)
- Medical imaging datasets (brain MRI, X-ray)

### Option A: Run Locally

```bash
# 1. Clone the repository
git clone https://github.com/maazjadoon/explainable-ai-medical-.git
cd explainable-ai-medical-

# 2. Create a virtual environment
python -m venv venv
venv\Scripts\activate      # Windows
# source venv/bin/activate  # Linux/macOS

# 3. Install dependencies
pip install -r webapp/requirements.txt

# 4. Run the web app
cd webapp
python app.py
```

Open `http://localhost:5000` to upload a medical scan and view predictions + explanations.

### Option B: Run with Docker

```bash
docker compose up --build
```

### Running Notebooks

```bash
pip install jupyter
jupyter notebook
```
Open and run the notebooks in order: `Phase1` → `Phase2` → `Phase3`

---

## 📦 Project Structure

```
explainable-ai-medical/
├── Phase1_XAI_Medical_Preprocessing.ipynb  # Data prep & augmentation
├── Phase2_XAI_Model_Training.ipynb         # CNN training pipeline
├── Phase3_XAI_Explainability.ipynb         # Grad-CAM, SHAP, LIME
├── webapp/
│   ├── app.py                              # Flask prediction server
│   ├── requirements.txt
│   ├── static/
│   │   ├── app.js
│   │   └── style.css
│   └── templates/
│       └── index.html
├── demo_scan.jpg                           # Sample input scan
├── demo_scan_xai.jpg                       # Sample XAI output
├── Dockerfile
├── docker-compose.yml
└── 00_COMPLETE_BEGINNER_GUIDE.md           # Step-by-step guide
```

---

## 🔬 Explainability Examples

| Technique | What it shows |
|---|---|
| **Grad-CAM** | Heatmap of which regions the CNN focused on to make its decision |
| **SHAP** | Pixel-level attribution showing positive/negative contributions |
| **LIME** | Superpixel regions that most influenced the classification |

---

## ⚠️ Disclaimer

This tool is intended for **research and educational purposes only**. It is not a certified medical device and should not be used as a substitute for professional clinical diagnosis.

---

## 👤 Author

**Muhammad Maaz Jadoon**
- GitHub: [@maazjadoon](https://github.com/maazjadoon)
- Email: mohazjadoon@gmail.com
- University: PAF-IAST, B.S. Artificial Intelligence (2023–2027)

---

## 📄 License

This project is open source and available under the [MIT License](LICENSE).
