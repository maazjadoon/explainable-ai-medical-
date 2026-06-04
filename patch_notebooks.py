import json, re
from pathlib import Path

BASE = Path(r"d:\Labs\ANN\Explainable AI pythonnotebooks")

# ── helpers ────────────────────────────────────────────────────────────────────
def src(cell): return "".join(cell["source"])
def set_src(cell, text): cell["source"] = [l + "\n" for l in text.splitlines()]

def patch_source(code: str) -> str:
    # albumentations v2: RandomResizedCrop
    code = re.sub(
        r'A\.RandomResizedCrop\(height\s*=\s*(\w+),\s*width\s*=\s*(\w+),',
        r'A.RandomResizedCrop(size=(\1, \2),',
        code,
    )
    # albumentations v2: GaussNoise
    code = re.sub(
        r'A\.GaussNoise\(var_limit\s*=\s*\([^)]+\)',
        'A.GaussNoise(std_range=(0.02, 0.11)',
        code,
    )
    # albumentations v2: always_apply removal (set to p=1 if always_apply=True)
    code = re.sub(r',\s*always_apply\s*=\s*True', ', p=1', code)
    code = re.sub(r',\s*always_apply\s*=\s*False', '', code)
    # PyTorch 2.x: weights_only
    code = re.sub(
        r'torch\.load\(([^)]+)\)',
        lambda m: m.group(0).rstrip(')') + (', weights_only=False)' if 'weights_only' not in m.group(0) else ')'),
        code,
    )
    # pip installs: pin albumentations>=2.0
    code = code.replace(
        '!pip install torch torchvision opencv-python albumentations',
        '!pip install torch torchvision opencv-python "albumentations>=2.0"',
    )
    code = code.replace(
        '!pip install torch torchvision timm albumentations opencv-python',
        '!pip install torch torchvision timm "albumentations>=2.0" opencv-python',
    )
    return code

# ── patch Phase 1 & 2 ─────────────────────────────────────────────────────────
for fname in ["Phase1_XAI_Medical_Preprocessing.ipynb",
              "Phase2_XAI_Model_Training(1).ipynb"]:
    path = BASE / fname
    nb = json.loads(path.read_text(encoding="utf-8"))
    for cell in nb["cells"]:
        if cell["cell_type"] == "code":
            original = src(cell)
            patched  = patch_source(original)
            if patched != original:
                set_src(cell, patched)
                print(f"[{fname}] patched cell starting: {original[:60]!r}")
    path.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"[OK] Saved {fname}")

# ── rewrite Phase 3 from scratch ──────────────────────────────────────────────
phase3 = {
 "nbformat": 4,
 "nbformat_minor": 5,
 "metadata": {
  "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
  "language_info": {"name": "python", "version": "3.10.0"}
 },
 "cells": []
}

def md(text, cid):
    return {"cell_type":"markdown","id":cid,"metadata":{},"source":[text]}

def code(text, cid):
    lines = [l+"\n" for l in text.splitlines()]
    if lines: lines[-1] = lines[-1].rstrip("\n")
    return {"cell_type":"code","execution_count":None,"id":cid,"metadata":{},"outputs":[],"source":lines}

cells = []

cells.append(md("""# 🧠 Explainable AI — Phase 3: XAI Explainability

Covers:
1. Install dependencies
2. Reload trained models from Phase 2 checkpoints
3. **Grad-CAM** — class activation heatmaps
4. **Saliency Maps** — gradient-based pixel importance
5. **SHAP** — Shapley value explanations
6. **LIME** — superpixel-based local explanations
7. Side-by-side comparison dashboard
8. Batch explanation summary

> **Prerequisites:** Run Phase 1 & 2 first. Checkpoints must exist in `checkpoints/`.""", "a001"))

cells.append(code("""# Install / upgrade all XAI dependencies
!pip install torch torchvision timm "albumentations>=2.0" opencv-python \\
             grad-cam shap lime matplotlib numpy --quiet
print("✅ XAI dependencies ready")""", "a002"))

cells.append(md("## 2. Imports & Config", "a003"))

cells.append(code("""import os, warnings
from pathlib import Path

import cv2
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import torch
import torch.nn as nn
import torchvision.models as models
import timm
import albumentations as A
from albumentations.pytorch import ToTensorV2

# Grad-CAM
from pytorch_grad_cam import GradCAM, GradCAMPlusPlus, EigenCAM
from pytorch_grad_cam.utils.image import show_cam_on_image, preprocess_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

warnings.filterwarnings("ignore")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
IMG_SIZE = 224
MEAN = [0.485, 0.456, 0.406]
STD  = [0.229, 0.224, 0.225]

BRAIN_CLASSES    = ["glioma", "meningioma", "no_tumor", "pituitary"]
FRACTURE_CLASSES = ["no_fracture", "fracture"]

BRAIN_CKPT    = "checkpoints/brain_tumor_best.pth"
FRACTURE_CKPT = "checkpoints/fracture_best.pth"

print(f"Device : {DEVICE}")
print(f"PyTorch: {torch.__version__}")""", "a004"))

cells.append(md("## 3. Model Architecture & Loader", "a005"))

cells.append(code("""class MedicalClassifier(nn.Module):
    def __init__(self, backbone: str, num_classes: int, dropout: float = 0.4):
        super().__init__()
        self.backbone_name = backbone
        if backbone.startswith("efficientnet"):
            self.backbone = timm.create_model(backbone, pretrained=False, num_classes=0)
            in_features = self.backbone.num_features
        elif backbone == "resnet50":
            base = models.resnet50(weights=None)
            self.backbone = nn.Sequential(*list(base.children())[:-1])
            in_features = 2048
        else:
            raise ValueError(f"Unsupported backbone: {backbone}")

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_features, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(512, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout / 2),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.backbone(x))


def load_model(backbone, num_classes, ckpt_path, dropout=0.4):
    model = MedicalClassifier(backbone, num_classes, dropout).to(DEVICE)
    if Path(ckpt_path).exists():
        ckpt = torch.load(ckpt_path, map_location=DEVICE, weights_only=False)
        state = ckpt.get("model_state", ckpt)
        model.load_state_dict(state, strict=False)
        print(f"✅ Loaded checkpoint: {ckpt_path}")
    else:
        print(f"⚠️  No checkpoint at {ckpt_path} — using random weights (demo only)")
    model.eval()
    return model


brain_model = load_model("efficientnet_b4", 4, BRAIN_CKPT, dropout=0.4)
frac_model  = load_model("resnet50",        2, FRACTURE_CKPT, dropout=0.3)""", "a006"))

cells.append(md("## 4. Image Preprocessing Helpers", "a007"))

cells.append(code("""def get_val_tf():
    return A.Compose([
        A.Resize(IMG_SIZE, IMG_SIZE),
        A.Normalize(mean=MEAN, std=STD),
        ToTensorV2(),
    ])

VAL_TF = get_val_tf()


def load_rgb(path: str) -> np.ndarray:
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(f"Cannot load: {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def preprocess_tensor(img_rgb: np.ndarray) -> torch.Tensor:
    \"\"\"Return (1, 3, H, W) tensor on DEVICE.\"\"\"
    out = VAL_TF(image=img_rgb)["image"]
    return out.unsqueeze(0).to(DEVICE)


def denorm(tensor: torch.Tensor) -> np.ndarray:
    img = tensor.cpu().numpy().transpose(1, 2, 0)
    img = img * np.array(STD) + np.array(MEAN)
    return np.clip(img, 0, 1).astype(np.float32)


# ── Create a synthetic demo scan if no real data ──────────────────────────────
DEMO_PATH = "demo_scan_xai.jpg"
if not Path(DEMO_PATH).exists():
    demo = np.zeros((256, 256, 3), dtype=np.uint8)
    cv2.circle(demo, (128, 128), 90,  (60,  80,  100), -1)
    cv2.circle(demo, (128, 128), 70,  (130, 150, 170), -1)
    cv2.circle(demo, (95,  105), 22,  (220,  80,  80), -1)
    cv2.imwrite(DEMO_PATH, cv2.cvtColor(demo, cv2.COLOR_RGB2BGR))
    print(f"Demo scan created: {DEMO_PATH}")

print("Preprocessing helpers ready ✅")""", "a008"))

cells.append(md("## 5. Grad-CAM Heatmaps", "a009"))

cells.append(code("""def get_gradcam_target_layer(model: MedicalClassifier):
    \"\"\"Pick the last conv layer for Grad-CAM.\"\"\"
    if model.backbone_name.startswith("efficientnet"):
        # timm EfficientNet: last block of blocks
        return [model.backbone.blocks[-1]]
    else:
        # ResNet: last layer of the Sequential backbone
        return [model.backbone[-2][-1]]   # backbone[-2] = layer4, [-1] = last block


def run_gradcam(model, img_rgb: np.ndarray, class_idx: int = None,
                method="gradcam") -> tuple:
    \"\"\"
    Returns (grayscale_cam, overlay).
    method: 'gradcam' | 'gradcam++' | 'eigencam'
    \"\"\"
    target_layers = get_gradcam_target_layer(model)
    CAM_CLASS = {"gradcam": GradCAM, "gradcam++": GradCAMPlusPlus,
                 "eigencam": EigenCAM}[method]

    cam = CAM_CLASS(model=model, target_layers=target_layers)

    tensor = preprocess_tensor(img_rgb)
    targets = [ClassifierOutputTarget(class_idx)] if class_idx is not None else None

    grayscale = cam(input_tensor=tensor, targets=targets,
                    aug_smooth=True, eigen_smooth=False)[0]

    img_f32 = cv2.resize(img_rgb, (IMG_SIZE, IMG_SIZE)).astype(np.float32) / 255.0
    overlay = show_cam_on_image(img_f32, grayscale, use_rgb=True)
    return grayscale, overlay


def show_gradcam(image_path: str, model, classes: list,
                 method="gradcam", top_k=2):
    img = load_rgb(image_path)
    tensor = preprocess_tensor(img)

    with torch.no_grad():
        logits = model(tensor)
        probs  = torch.softmax(logits, 1).squeeze().cpu().numpy()

    top_idxs = probs.argsort()[::-1][:top_k]

    cols = top_k + 1
    fig, axes = plt.subplots(1, cols, figsize=(cols * 4, 4))
    fig.suptitle(f"Grad-CAM ({method.upper()}) — {Path(image_path).name}",
                 fontsize=13, fontweight="bold")

    resized = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    axes[0].imshow(resized)
    axes[0].set_title("Original", fontsize=11)
    axes[0].axis("off")

    for ax, idx in zip(axes[1:], top_idxs):
        _, overlay = run_gradcam(model, img, class_idx=int(idx), method=method)
        ax.imshow(overlay)
        ax.set_title(f"{classes[idx]}\\n{probs[idx]:.1%}", fontsize=10)
        ax.axis("off")

    plt.tight_layout()
    plt.show()


# ── Demo ──────────────────────────────────────────────────────────────────────
print("Grad-CAM — Brain Tumor model (demo scan):")
show_gradcam(DEMO_PATH, brain_model, BRAIN_CLASSES, method="gradcam")

print("\\nGrad-CAM++ — same image:")
show_gradcam(DEMO_PATH, brain_model, BRAIN_CLASSES, method="gradcam++")""", "a010"))

cells.append(md("## 6. Saliency Maps (Vanilla Gradients)", "a011"))

cells.append(code("""def saliency_map(model, img_rgb: np.ndarray, class_idx: int = None) -> np.ndarray:
    \"\"\"Vanilla gradient saliency — pixel-level importance.\"\"\"
    tensor = preprocess_tensor(img_rgb).requires_grad_(True)
    model.zero_grad()

    logits = model(tensor)
    if class_idx is None:
        class_idx = int(logits.argmax(dim=1).item())

    score = logits[0, class_idx]
    score.backward()

    sal = tensor.grad.data.abs().squeeze()          # (3, H, W)
    sal = sal.max(dim=0).values.cpu().numpy()       # max across channels
    sal = (sal - sal.min()) / (sal.max() - sal.min() + 1e-8)
    return sal


def show_saliency(image_path: str, model, classes: list):
    img = load_rgb(image_path)
    tensor = preprocess_tensor(img)
    with torch.no_grad():
        probs = torch.softmax(model(tensor), 1).squeeze().cpu().numpy()
    top_idx = int(probs.argmax())

    sal = saliency_map(model, img, class_idx=top_idx)
    resized = cv2.resize(img, (IMG_SIZE, IMG_SIZE))

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    fig.suptitle(f"Saliency Map — Predicted: {classes[top_idx]} ({probs[top_idx]:.1%})",
                 fontsize=13, fontweight="bold")

    axes[0].imshow(resized); axes[0].set_title("Original"); axes[0].axis("off")
    axes[1].imshow(sal, cmap="hot"); axes[1].set_title("Saliency Heatmap"); axes[1].axis("off")

    # Overlay
    sal_rgb = plt.cm.hot(sal)[:, :, :3].astype(np.float32)
    blend = 0.55 * resized.astype(np.float32) / 255 + 0.45 * sal_rgb
    blend = np.clip(blend, 0, 1)
    axes[2].imshow(blend); axes[2].set_title("Overlay"); axes[2].axis("off")

    plt.tight_layout()
    plt.show()


show_saliency(DEMO_PATH, brain_model, BRAIN_CLASSES)""", "a012"))

cells.append(md("## 7. SHAP Explanations", "a013"))

cells.append(code("""import shap

def show_shap(image_path: str, model, classes: list, n_evals: int = 200):
    \"\"\"SHAP DeepExplainer / PartitionExplainer on a single image.\"\"\"
    img    = load_rgb(image_path)
    resized = cv2.resize(img, (IMG_SIZE, IMG_SIZE)).astype(np.float32) / 255.0

    # Normalize manually to match model input
    mean_np = np.array(MEAN, dtype=np.float32)
    std_np  = np.array(STD,  dtype=np.float32)
    inp = (resized - mean_np) / std_np          # (H, W, 3)
    inp_tensor = torch.tensor(inp.transpose(2, 0, 1), dtype=torch.float32
                               ).unsqueeze(0).to(DEVICE)

    # Use GradientExplainer with the model
    def model_fn(x):
        x_t = torch.tensor(x, dtype=torch.float32).to(DEVICE)
        with torch.no_grad():
            out = model(x_t)
        return torch.softmax(out, dim=1).cpu().numpy()

    masker  = shap.maskers.Image("inpaint_telea", inp.shape)
    explainer = shap.Explainer(model_fn, masker, output_names=classes)
    shap_vals = explainer(inp[np.newaxis], max_evals=n_evals, batch_size=32)

    # Plot SHAP image plot
    fig = plt.figure(figsize=(14, 4))
    shap.image_plot(shap_vals, show=False)
    plt.suptitle(f"SHAP — {Path(image_path).name}", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.show()
    print("SHAP explanation complete ✅")


print("Running SHAP (may take ~30s on CPU)...")
show_shap(DEMO_PATH, brain_model, BRAIN_CLASSES, n_evals=100)""", "a014"))

cells.append(md("## 8. LIME Explanations", "a015"))

cells.append(code("""from lime import lime_image
from skimage.segmentation import mark_boundaries

def show_lime(image_path: str, model, classes: list,
              num_samples: int = 300, top_labels: int = 2):
    img = load_rgb(image_path)
    resized = cv2.resize(img, (IMG_SIZE, IMG_SIZE))

    def predict_fn(images):
        \"\"\"images: (N, H, W, 3) uint8\"\"\"
        batch = []
        for im in images:
            im_f = im.astype(np.float32) / 255.0
            im_n = (im_f - np.array(MEAN)) / np.array(STD)
            batch.append(im_n.transpose(2, 0, 1))
        t = torch.tensor(np.array(batch), dtype=torch.float32).to(DEVICE)
        with torch.no_grad():
            probs = torch.softmax(model(t), dim=1).cpu().numpy()
        return probs

    explainer = lime_image.LimeImageExplainer()
    explanation = explainer.explain_instance(
        resized, predict_fn,
        top_labels=top_labels,
        hide_color=0,
        num_samples=num_samples
    )

    fig, axes = plt.subplots(1, top_labels + 1, figsize=((top_labels + 1) * 4, 4))
    fig.suptitle(f"LIME — {Path(image_path).name}", fontsize=13, fontweight="bold")
    axes[0].imshow(resized); axes[0].set_title("Original"); axes[0].axis("off")

    for ax, label_idx in zip(axes[1:], explanation.top_labels[:top_labels]):
        temp, mask = explanation.get_image_and_mask(
            label_idx, positive_only=True,
            num_features=10, hide_rest=False
        )
        ax.imshow(mark_boundaries(temp / 255.0, mask))
        ax.set_title(f"LIME: {classes[label_idx]}", fontsize=10)
        ax.axis("off")

    plt.tight_layout()
    plt.show()
    print("LIME explanation complete ✅")


print("Running LIME (may take ~20s on CPU)...")
show_lime(DEMO_PATH, brain_model, BRAIN_CLASSES, num_samples=200)""", "a016"))

cells.append(md("## 9. Side-by-Side XAI Dashboard", "a017"))

cells.append(code("""def xai_dashboard(image_path: str, model, classes: list, title: str = ""):
    \"\"\"
    Show Original | Grad-CAM | Grad-CAM++ | Saliency in one figure.
    \"\"\"
    img = load_rgb(image_path)
    tensor = preprocess_tensor(img)

    with torch.no_grad():
        logits = model(tensor)
        probs  = torch.softmax(logits, 1).squeeze().cpu().numpy()

    top_idx   = int(probs.argmax())
    pred_label = classes[top_idx]
    confidence = probs[top_idx]

    # Generate explanations
    _, cam1 = run_gradcam(model, img, class_idx=top_idx, method="gradcam")
    _, cam2 = run_gradcam(model, img, class_idx=top_idx, method="gradcam++")
    sal     = saliency_map(model, img, class_idx=top_idx)
    sal_rgb = plt.cm.hot(sal)[:, :, :3]

    resized = cv2.resize(img, (IMG_SIZE, IMG_SIZE))

    fig = plt.figure(figsize=(18, 5))
    fig.suptitle(
        f"{title or 'XAI Dashboard'} — Pred: {pred_label} ({confidence:.1%})",
        fontsize=14, fontweight="bold"
    )

    panels = [
        (resized,                "Original",    None),
        (cam1,                   "Grad-CAM",    None),
        (cam2,                   "Grad-CAM++",  None),
        (sal,                    "Saliency",    "hot"),
        (sal_rgb,                "Sal Overlay", None),
    ]

    for i, (panel, ttl, cmap) in enumerate(panels, 1):
        ax = fig.add_subplot(1, 5, i)
        ax.imshow(panel, cmap=cmap)
        ax.set_title(ttl, fontsize=11, fontweight="bold")
        ax.axis("off")

    plt.tight_layout()
    plt.show()

    # Probability bar
    fig2, ax = plt.subplots(figsize=(7, 3))
    colors = ["#D85A30" if i == top_idx else "#B4B2A9" for i in range(len(classes))]
    ax.barh(classes, probs, color=colors, edgecolor="none")
    ax.set_xlim(0, 1)
    ax.set_xlabel("Probability", fontsize=11)
    ax.set_title("Class Probabilities", fontsize=12, fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)
    for j, p in enumerate(probs):
        ax.text(p + 0.01, j, f"{p:.3f}", va="center", fontsize=10)
    plt.tight_layout()
    plt.show()


xai_dashboard(DEMO_PATH, brain_model, BRAIN_CLASSES, title="Brain Tumor")""", "a018"))

cells.append(md("## 10. Batch Explanation Summary", "a019"))

cells.append(code("""def batch_gradcam_summary(image_paths: list, model, classes: list,
                          method="gradcam", cols=4):
    \"\"\"Run Grad-CAM on multiple images and show a grid.\"\"\"
    n    = len(image_paths)
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows * 2, cols, figsize=(cols * 3.5, rows * 7))
    axes = np.array(axes).reshape(rows * 2, cols)
    fig.suptitle(f"Batch Grad-CAM ({method}) — {n} images",
                 fontsize=14, fontweight="bold")

    for i, path in enumerate(image_paths):
        row_orig = (i // cols) * 2
        row_cam  = row_orig + 1
        col      = i % cols

        try:
            img = load_rgb(path)
            tensor = preprocess_tensor(img)
            with torch.no_grad():
                probs = torch.softmax(model(tensor), 1).squeeze().cpu().numpy()
            top_idx = int(probs.argmax())
            _, overlay = run_gradcam(model, img, class_idx=top_idx, method=method)

            axes[row_orig][col].imshow(cv2.resize(img, (IMG_SIZE, IMG_SIZE)))
            axes[row_orig][col].set_title(Path(path).name[:18], fontsize=8)
            axes[row_cam ][col].imshow(overlay)
            axes[row_cam ][col].set_title(f"{classes[top_idx]} {probs[top_idx]:.0%}", fontsize=8)
        except Exception as e:
            axes[row_orig][col].set_title(f"Error: {e}", fontsize=7)

        for r in [row_orig, row_cam]:
            axes[r][col].axis("off")

    # Hide unused
    for i in range(n, rows * cols):
        for r in range(2):
            axes[(i // cols) * 2 + r][i % cols].axis("off")

    plt.tight_layout()
    plt.show()


# Demo: repeat the same image 4 times to show the grid layout
batch_gradcam_summary([DEMO_PATH] * 4, brain_model, BRAIN_CLASSES)
print("Batch summary complete ✅")""", "a020"))

cells.append(md("## 11. Phase 3 Summary", "a021"))

cells.append(code("""print(\"\"\"
╔══════════════════════════════════════════════════════════╗
║           PHASE 3 — XAI EXPLAINABILITY COMPLETE         ║
╠══════════════════════════════════════════════════════════╣
║  ✅  Grad-CAM        — class-specific heatmaps           ║
║  ✅  Grad-CAM++      — improved localization             ║
║  ✅  EigenCAM        — gradient-free activation maps     ║
║  ✅  Saliency Maps   — pixel-level gradient importance   ║
║  ✅  SHAP            — Shapley value image explanations  ║
║  ✅  LIME            — superpixel local explanations     ║
║  ✅  XAI Dashboard   — side-by-side comparison           ║
║  ✅  Batch summary   — multi-image Grad-CAM grid         ║
╠══════════════════════════════════════════════════════════╣
║  NEXT → Phase 4: Web App (Streamlit / FastAPI)           ║
║    • Upload scan → get prediction + heatmap overlay      ║
║    • Download PDF report                                 ║
╚══════════════════════════════════════════════════════════╝
\"\"\")""", "a022"))

phase3["cells"] = cells
out_path = BASE / "Phase3_XAI_Explainability.ipynb"
out_path.write_text(json.dumps(phase3, indent=1, ensure_ascii=False), encoding="utf-8")
print("✅ Saved Phase3_XAI_Explainability.ipynb")
print("\n🎉 All 3 notebooks updated!")
