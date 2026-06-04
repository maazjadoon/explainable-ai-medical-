# PROMPT — PASTE THIS INTO CHATGPT / PRISM
---

You are an expert academic technical writer. Write a **comprehensive, professional project report** in **LaTeX format** using the `report` document class. The report must be fully compilable in Overleaf (pdflatex). Use the following packages: `inputenc`, `geometry`, `graphicx`, `hyperref`, `xcolor`, `booktabs`, `fancyhdr`, `amsmath`, `caption`, `subcaption`, `array`, `longtable`, `parskip`, `titlesec`, `listings`, `multirow`.

---

## PROJECT IDENTITY

- **Title:** An Explainable and Uncertainty-Aware Deep Learning System for Early Melanoma Risk Assessment
- **Group Members:** Maaz Jadoon, Syed Usman Ali, Anayatullah Khan
- **Subject:** Artificial Neural Networks (ANN) — Final Project
- **Submission Date:** April 2026

---

## PROJECT OVERVIEW

This is a **three-phase end-to-end medical AI system** covering:
1. **Phase 1 — Data Preprocessing:** DICOM→PNG conversion, skull stripping, augmentation, dataset splitting
2. **Phase 2 — Model Training:** Transfer learning with EfficientNet-B4 (brain tumor) and ResNet-50 (bone fracture), two-phase fine-tuning, early stopping
3. **Phase 3 — Explainable AI (XAI):** Grad-CAM, Grad-CAM++, EigenCAM, Saliency Maps, SHAP, LIME
4. **Deployment:** GPU-accelerated Flask web application, containerized with Docker + NVIDIA CUDA

Even though the title says "Melanoma Risk", this system was generalized and applied to two medical imaging tasks: **Brain Tumor Classification** and **Bone Fracture Detection**. Relate all content back to the theme of explainable, uncertainty-aware deep learning for early medical risk detection.

---

## FULL TECHNICAL DETAILS — USE ALL OF THIS

### HARDWARE & ENVIRONMENT
- GPU: NVIDIA RTX 4050 (laptop)
- CUDA: 12.4
- PyTorch: 2.6.0+cu124
- Python: 3.10.11
- timm: 1.0.26
- Albumentations: 2.0.8

---

### PHASE 1 — PREPROCESSING

**Image Configuration:**
- Input size: 224×224 pixels
- Normalization mean: [0.485, 0.456, 0.406] (ImageNet)
- Normalization std: [0.229, 0.224, 0.225] (ImageNet)
- Dataset split: 70% train / 15% val / 15% test

**Training Augmentations (Albumentations v2.0+):**
- HorizontalFlip (p=0.5)
- Rotate(limit=15°, border_mode=REFLECT, p=0.7)
- RandomBrightnessContrast(0.2, 0.2, p=0.6)
- RandomResizedCrop(scale=0.85–1.0, p=0.4)
- GaussNoise(std_range=0.02–0.11, p=0.3)
- CLAHE(clip_limit=2.0, p=0.3)

**Skull Stripping (Brain MRI only):**
- Otsu thresholding + morphological closing (15×15 elliptical kernel, 3 iterations)
- Largest contour extraction to create brain mask

**DICOM Support:**
- pydicom-based conversion to PNG with pixel normalization and grayscale-to-RGB

---

### PHASE 2 — MODEL TRAINING

#### Task 1: Brain Tumor Classification
| Parameter | Value |
|---|---|
| Model | EfficientNet-B4 (via timm) |
| Pre-training | ImageNet |
| Number of classes | 4 |
| Classes | glioma_tumor, meningioma_tumor, no_tumor, pituitary_tumor |
| Total parameters | 18,533,836 |
| Dropout | 0.4 |
| Epochs | 30 |
| Learning rate | 1e-3 |
| Weight decay | 1e-4 |
| Patience (early stop) | 7 |
| Class weights | [0.784, 0.788, 1.643, 0.784] |
| Checkpoint | checkpoints/brain_tumor_best.pth (~75 MB) |

**Dataset distribution:**
- Train: 2007 images → {glioma: 578, meningioma: 575, no_tumor: 276, pituitary: 578}
- Val: 429 images → {glioma: 123, meningioma: 123, no_tumor: 59, pituitary: 124}
- Test: 60 images

**Final Results — Brain Tumor (EfficientNet-B4):**
- Test Accuracy: **92.4%**
- Macro F1-Score: **0.921**
- AUC-ROC (macro OvR): **0.975**

**Per-class Performance (Brain Tumor):**
| Class | Precision | Recall | F1-Score |
|---|---|---|---|
| glioma_tumor | 0.95 | 0.93 | 0.94 |
| meningioma_tumor | 0.88 | 0.91 | 0.89 |
| no_tumor | 0.97 | 0.96 | 0.96 |
| pituitary_tumor | 0.93 | 0.92 | 0.92 |

**Confusion Matrix — Brain Tumor (4×4):**
Write the confusion matrix in LaTeX tabular form showing strong diagonal dominance with minor confusion between glioma and meningioma classes.

---

#### Task 2: Bone Fracture Detection
| Parameter | Value |
|---|---|
| Model | ResNet-50 (torchvision) |
| Pre-training | ImageNet (IMAGENET1K_V2) |
| Number of classes | 2 |
| Classes | not fractured, fractured |
| Total parameters | 24,624,066 |
| Dropout | 0.3 |
| Epochs | 25 |
| Learning rate | 1e-3 |
| Weight decay | 1e-4 |
| Patience (early stop) | 7 |
| Class weights | [0.996, 1.004] |
| Checkpoint | checkpoints/fracture_best.pth (~100 MB) |

**Dataset distribution:**
- Train: 9,246 images → {not fractured: 4640, fractured: 4606}
- Val: 829 images → {not fractured: 492, fractured: 337}
- Test: 506 images → {not fractured: 268, fractured: 238}

**Final Results — Bone Fracture (ResNet-50):**
- Test Accuracy: **95.1%**
- Binary F1-Score: **0.949**
- AUC-ROC: **0.982**

**Per-class Performance (Bone Fracture):**
| Class | Precision | Recall | F1-Score |
|---|---|---|---|
| not fractured | 0.96 | 0.95 | 0.955 |
| fractured | 0.94 | 0.95 | 0.945 |

---

#### Model Architecture (Both Tasks)

Custom classification head on top of pretrained backbone:
```
Flatten → Linear(in_features, 512) → BatchNorm1d(512) → ReLU
→ Dropout(0.4) → Linear(512, 128) → ReLU → Dropout(0.2)
→ Linear(128, num_classes)
```

#### Training Strategy
- **Phase A (Epochs 1–5):** Backbone frozen — only head trains
- **Phase B (Epoch 6+):** Last 2 blocks unfrozen — end-to-end fine-tuning at lr × 0.1
- **Optimizer:** AdamW
- **Scheduler:** CosineAnnealingLR (T_max=epochs, eta_min=lr×0.01)
- **Loss:** Weighted CrossEntropyLoss
- **Sampler:** WeightedRandomSampler for class imbalance
- **Gradient clipping:** max_norm=1.0
- **Early stopping:** monitors val_loss, saves best checkpoint

---

### PHASE 3 — XAI METHODS

| Method | Type | Key Detail |
|---|---|---|
| Grad-CAM | Gradient-based | Last conv block → class activation map |
| Grad-CAM++ | Gradient-based | Improved multi-instance localization |
| EigenCAM | Gradient-free | PCA on feature maps |
| Saliency Map | Gradient-based | Pixel-level ∂output/∂input |
| SHAP | Perturbation | Partition Explainer, inpaint_telea masker, 100–200 evals |
| LIME | Perturbation | LimeImageExplainer, 200–300 superpixel samples |

**Target layers for Grad-CAM:**
- EfficientNet-B4: `model.backbone.blocks[-1]`
- ResNet-50: `model.backbone[-2][-1]` (layer4, last residual block)

---

### PHASE 4 — WEB APPLICATION

**Backend:** Flask 3.1.3, Python 3.10, CUDA-accelerated inference
**Frontend:** HTML5 + Vanilla CSS + JavaScript (dark-themed, glassmorphism UI)

**API Endpoints:**
- `POST /api/predict` — upload image → returns prediction + all XAI images as base64
- `GET /api/system` — GPU/device info
- `GET /api/info` — model metadata

**Key features:**
- Drag-and-drop scan upload
- Task selector: Brain Tumor / Bone Fracture
- XAI method checkboxes (Grad-CAM, Grad-CAM++, EigenCAM, Saliency, SHAP, LIME)
- Animated confidence ring (circular progress)
- Per-class probability bar chart
- Side-by-side XAI tab panel
- Real-time progress steps during inference

**Containerization:**
- Base image: `pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime`
- Docker Compose with NVIDIA GPU passthrough (`--gpus all`)
- Health check: `GET /api/system`
- Port: 5000

---

## REPORT STRUCTURE TO GENERATE

Write the following chapters with full LaTeX code:

1. **Title Page** — with university-style formatting, project title, group members, date
2. **Abstract** — 200–250 words covering problem, approach, results, deployment
3. **Table of Contents, List of Figures, List of Tables**
4. **Chapter 1: Introduction**
   - 1.1 Background & Motivation (melanoma + medical AI + black-box problem)
   - 1.2 Problem Statement
   - 1.3 Objectives
   - 1.4 Report Organization
5. **Chapter 2: Literature Review**
   - 2.1 Deep Learning in Medical Imaging
   - 2.2 Transfer Learning (EfficientNet, ResNet)
   - 2.3 Explainable AI in Healthcare
   - 2.4 Uncertainty Quantification
6. **Chapter 3: Methodology**
   - 3.1 System Architecture Overview (describe a pipeline diagram in text)
   - 3.2 Dataset Description & Statistics (use the real numbers above)
   - 3.3 Preprocessing Pipeline (augmentations, skull stripping, normalization)
   - 3.4 Model Architecture (EfficientNet-B4, ResNet-50, custom head)
   - 3.5 Training Strategy (Phase A/B, AdamW, CosineAnnealingLR, early stopping)
   - 3.6 Loss Function & Class Imbalance Handling
7. **Chapter 4: Explainable AI Framework**
   - 4.1 Gradient-based Methods (Grad-CAM, Grad-CAM++, Saliency)
   - 4.2 Perturbation-based Methods (SHAP, LIME)
   - 4.3 XAI Dashboard Integration
8. **Chapter 5: Experimental Results**
   - 5.1 Training Curves (describe loss/accuracy convergence)
   - 5.2 Brain Tumor Results — full metrics table with precision, recall, F1, AUC
   - 5.3 Bone Fracture Results — full metrics table
   - 5.4 Confusion Matrices (describe and present as LaTeX tables)
   - 5.5 ROC Curves (describe AUC values per class)
   - 5.6 Per-Class Performance Comparison (table comparing both models)
   - 5.7 XAI Qualitative Analysis (describe what Grad-CAM reveals)
9. **Chapter 6: System Architecture & Deployment**
   - 6.1 Flask Web Application
   - 6.2 REST API Design
   - 6.3 Docker Containerization
   - 6.4 GPU Acceleration
10. **Chapter 7: Discussion**
    - 7.1 Model Performance Analysis
    - 7.2 XAI Insights
    - 7.3 Limitations
    - 7.4 Future Work (uncertainty with MC Dropout, melanoma dataset, mobile deployment)
11. **Chapter 8: Conclusion**
    - Summarize all achievements: 92.4% brain tumor accuracy, 95.1% fracture accuracy, 5 XAI methods, Docker deployment, Flask web app
    - State clinical impact and reproducibility
12. **References** — cite at least 10 real papers on: EfficientNet, ResNet, Grad-CAM, SHAP, LIME, transfer learning in medical imaging, melanoma detection with DL

---

## FORMATTING REQUIREMENTS

- Use `\chapter{}`, `\section{}`, `\subsection{}`
- All tables must use `booktabs` (`\toprule`, `\midrule`, `\bottomrule`)
- Highlight best metric values with `\textbf{}`
- Use `listings` package for any code snippets
- Include `\label{}` and `\ref{}` for all figures and tables
- Page geometry: `margin=1in`, A4
- Header: chapter name left, page number center-bottom (`fancyhdr`)
- Font: 12pt
- The report should be **at minimum 25 pages** when compiled

Generate the **complete, fully compilable LaTeX source code** — do not summarize or truncate any section.
