"""
Medical AI XAI Web App — Flask Backend
Serves prediction + Grad-CAM / Saliency / SHAP / LIME explanations
"""

import os, sys, io, base64, time, json, warnings, threading
from pathlib import Path
from collections import defaultdict

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")          # headless backend — must come before pyplot
import matplotlib.pyplot as plt
from PIL import Image

import torch
import torch.nn as nn
import torchvision.models as models
import timm
import albumentations as A
from albumentations.pytorch import ToTensorV2

from pytorch_grad_cam import GradCAM, GradCAMPlusPlus, EigenCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

from flask import (Flask, render_template, request, jsonify,
                   send_from_directory, url_for)
from flask_cors import CORS

warnings.filterwarnings("ignore")

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR   = Path(__file__).resolve().parent.parent   # project root
# CHECKPOINT_DIR overrides the location (the Docker image uses /app/checkpoints)
CKPT_DIR   = Path(os.environ.get("CHECKPOINT_DIR", BASE_DIR / "checkpoints"))
UPLOAD_DIR = Path(__file__).resolve().parent / "static" / "uploads"
RESULT_DIR = Path(__file__).resolve().parent / "static" / "results"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)

# ── Constants ─────────────────────────────────────────────────────────────────
IMG_SIZE = 224
MEAN     = [0.485, 0.456, 0.406]
STD      = [0.229, 0.224, 0.225]

BRAIN_CLASSES    = ["Glioma Tumor", "Meningioma Tumor", "No Tumor", "Pituitary Tumor"]
FRACTURE_CLASSES = ["No Fracture", "Fracture"]

BRAIN_CKPT    = str(CKPT_DIR / "brain_tumor_best.pth")
FRACTURE_CKPT = str(CKPT_DIR / "fracture_best.pth")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ── Model definition ──────────────────────────────────────────────────────────
class MedicalClassifier(nn.Module):
    def __init__(self, backbone: str, num_classes: int, dropout: float = 0.4):
        super().__init__()
        self.backbone_name = backbone
        if backbone.startswith("efficientnet"):
            self.backbone  = timm.create_model(backbone, pretrained=False, num_classes=0)
            in_features    = self.backbone.num_features
        elif backbone == "resnet50":
            base           = models.resnet50(weights=None)
            self.backbone  = nn.Sequential(*list(base.children())[:-1])
            in_features    = 2048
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
    p = Path(ckpt_path)
    if p.exists():
        ckpt  = torch.load(ckpt_path, map_location=DEVICE, weights_only=False)
        state = ckpt.get("model_state", ckpt)
        model.load_state_dict(state, strict=False)
        print(f"  [OK] Checkpoint loaded: {p.name}")
    else:
        print(f"  [!] No checkpoint at {ckpt_path} -- random weights")
    model.eval()
    return model


# ── Load models at startup ────────────────────────────────────────────────────
print(f"\n[*] Loading models on {DEVICE} ...")
brain_model = load_model("efficientnet_b4", 4, BRAIN_CKPT,    dropout=0.4)
frac_model  = load_model("resnet50",        2, FRACTURE_CKPT, dropout=0.3)
print("[OK] Models ready\n")

MODEL_MAP = {
    "brain_tumor":   (brain_model, BRAIN_CLASSES),
    "bone_fracture": (frac_model,  FRACTURE_CLASSES),
}

# ── Preprocessing helpers ─────────────────────────────────────────────────────
VAL_TF = A.Compose([
    A.Resize(IMG_SIZE, IMG_SIZE),
    A.Normalize(mean=MEAN, std=STD),
    ToTensorV2(),
])

def preprocess(img_rgb: np.ndarray) -> torch.Tensor:
    out = VAL_TF(image=img_rgb)["image"]
    return out.unsqueeze(0).to(DEVICE)

def fig_to_b64(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight",
                facecolor=fig.get_facecolor(), dpi=120)
    buf.seek(0)
    encoded = base64.b64encode(buf.read()).decode("utf-8")
    plt.close(fig)
    return encoded

def load_rgb(path: str) -> np.ndarray:
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(f"Cannot read: {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

# ── Grad-CAM ─────────────────────────────────────────────────────────────────
def get_target_layer(model: MedicalClassifier):
    if model.backbone_name.startswith("efficientnet"):
        return [model.backbone.blocks[-1]]
    else:
        return [model.backbone[-2][-1]]

def run_gradcam(model, img_rgb, class_idx, method="gradcam"):
    CAM = {"gradcam": GradCAM, "gradcam++": GradCAMPlusPlus, "eigencam": EigenCAM}[method]
    cam = CAM(model=model, target_layers=get_target_layer(model))
    tensor    = preprocess(img_rgb)
    targets   = [ClassifierOutputTarget(class_idx)]
    grayscale = cam(input_tensor=tensor, targets=targets,
                    aug_smooth=True, eigen_smooth=False)[0]
    img_f32   = cv2.resize(img_rgb, (IMG_SIZE, IMG_SIZE)).astype(np.float32) / 255.0
    overlay   = show_cam_on_image(img_f32, grayscale, use_rgb=True)
    return grayscale, overlay

def saliency_map(model, img_rgb, class_idx):
    tensor = preprocess(img_rgb).requires_grad_(True)
    model.zero_grad()
    logits = model(tensor)
    logits[0, class_idx].backward()
    sal = tensor.grad.data.abs().squeeze()
    sal = sal.max(dim=0).values.cpu().numpy()
    sal = (sal - sal.min()) / (sal.max() - sal.min() + 1e-8)
    return sal

# ── Flask app ─────────────────────────────────────────────────────────────────
app = Flask(__name__, template_folder="templates", static_folder="static")
CORS(app)
app.config["MAX_CONTENT_LENGTH"] = 32 * 1024 * 1024   # 32 MB

ALLOWED = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

def allowed(filename):
    return Path(filename).suffix.lower() in ALLOWED


# ── Routes ────────────────────────────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/info")
def api_info():
    return jsonify({
        "device": str(DEVICE),
        "pytorch": torch.__version__,
        "timm":    timm.__version__,
        "models": {
            "brain_tumor":   {"classes": BRAIN_CLASSES,    "backbone": "EfficientNet-B4"},
            "bone_fracture": {"classes": FRACTURE_CLASSES, "backbone": "ResNet-50"},
        },
    })


@app.route("/api/predict", methods=["POST"])
def predict():
    """Upload image → prediction + all XAI visualisations."""
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    file = request.files["file"]
    if not file.filename or not allowed(file.filename):
        return jsonify({"error": "Invalid file type"}), 400

    task = request.form.get("task", "brain_tumor")
    if task not in MODEL_MAP:
        return jsonify({"error": f"Unknown task: {task}"}), 400

    xai_methods = request.form.getlist("xai") or ["gradcam", "gradcam++", "saliency"]

    # Save upload
    ts       = int(time.time() * 1000)
    ext      = Path(file.filename).suffix.lower()
    filename = f"{ts}{ext}"
    filepath = str(UPLOAD_DIR / filename)
    file.save(filepath)

    try:
        img_rgb = load_rgb(filepath)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

    model, classes = MODEL_MAP[task]

    # ── Inference ──────────────────────────────────────────────────────────
    tensor = preprocess(img_rgb)
    with torch.no_grad():
        logits = model(tensor)
        probs  = torch.softmax(logits, 1).squeeze().cpu().numpy()

    top_idx    = int(probs.argmax())
    confidence = float(probs[top_idx])
    all_probs  = {c: float(p) for c, p in zip(classes, probs)}

    result = {
        "task":       task,
        "prediction": classes[top_idx],
        "confidence": confidence,
        "all_probs":  all_probs,
        "xai":        {},
    }

    # ── XAI ────────────────────────────────────────────────────────────────
    resized = cv2.resize(img_rgb, (IMG_SIZE, IMG_SIZE))

    # Original image b64
    fig0, ax0 = plt.subplots(1, 1, figsize=(4, 4), facecolor="#0d1117")
    ax0.imshow(resized)
    ax0.set_title("Input Image", color="white", fontsize=11, pad=8)
    ax0.axis("off")
    result["original_b64"] = fig_to_b64(fig0)

    # Probability bar chart
    fig_p, ax_p = plt.subplots(figsize=(6, 3), facecolor="#0d1117")
    ax_p.set_facecolor("#161b22")
    colors = ["#58a6ff" if i == top_idx else "#30363d" for i in range(len(classes))]
    bars = ax_p.barh(classes, probs, color=colors, edgecolor="none", height=0.55)
    for bar, p in zip(bars, probs):
        ax_p.text(min(p + 0.01, 0.95), bar.get_y() + bar.get_height() / 2,
                  f"{p:.1%}", va="center", ha="left", color="white", fontsize=9)
    ax_p.set_xlim(0, 1.05)
    ax_p.set_xlabel("Probability", color="#8b949e", fontsize=9)
    ax_p.tick_params(colors="#8b949e", labelsize=8)
    ax_p.spines[:].set_visible(False)
    ax_p.set_facecolor("#161b22")
    fig_p.patch.set_facecolor("#0d1117")
    result["prob_chart_b64"] = fig_to_b64(fig_p)

    # ── Grad-CAM variants ─────────────────────────────────────────────────
    for method in ["gradcam", "gradcam++", "eigencam"]:
        if method in xai_methods:
            try:
                gray, overlay = run_gradcam(model, img_rgb, top_idx, method)
                fig, axes = plt.subplots(1, 2, figsize=(8, 4), facecolor="#0d1117")
                for ax in axes: ax.set_facecolor("#0d1117")
                axes[0].imshow(resized); axes[0].set_title("Original", color="white", fontsize=10); axes[0].axis("off")
                axes[1].imshow(overlay); axes[1].set_title(method.upper(), color="white", fontsize=10); axes[1].axis("off")
                fig.suptitle(f"{method.upper()} — {classes[top_idx]} ({confidence:.1%})",
                             color="white", fontsize=12, y=1.01)
                plt.tight_layout()
                result["xai"][method] = fig_to_b64(fig)
            except Exception as e:
                result["xai"][method + "_error"] = str(e)

    # ── Saliency ──────────────────────────────────────────────────────────
    if "saliency" in xai_methods:
        try:
            sal = saliency_map(model, img_rgb, top_idx)
            sal_rgb = plt.cm.hot(sal)[:, :, :3].astype(np.float32)
            blend   = np.clip(0.55 * resized.astype(np.float32) / 255 + 0.45 * sal_rgb, 0, 1)

            fig, axes = plt.subplots(1, 3, figsize=(12, 4), facecolor="#0d1117")
            for ax in axes: ax.set_facecolor("#0d1117")
            axes[0].imshow(resized);   axes[0].set_title("Original",  color="white", fontsize=10); axes[0].axis("off")
            axes[1].imshow(sal, cmap="hot"); axes[1].set_title("Saliency", color="white", fontsize=10); axes[1].axis("off")
            axes[2].imshow(blend);     axes[2].set_title("Overlay",   color="white", fontsize=10); axes[2].axis("off")
            fig.suptitle(f"Saliency Map — {classes[top_idx]} ({confidence:.1%})",
                         color="white", fontsize=12, y=1.01)
            plt.tight_layout()
            result["xai"]["saliency"] = fig_to_b64(fig)
        except Exception as e:
            result["xai"]["saliency_error"] = str(e)

    # ── SHAP ──────────────────────────────────────────────────────────────
    if "shap" in xai_methods:
        try:
            import shap as shap_lib
            img_f  = cv2.resize(img_rgb, (IMG_SIZE, IMG_SIZE)).astype(np.float32) / 255.0
            mean_np = np.array(MEAN, dtype=np.float32)
            std_np  = np.array(STD,  dtype=np.float32)
            inp     = (img_f - mean_np) / std_np

            def model_fn(x):
                xt = torch.tensor(x, dtype=torch.float32).to(DEVICE)
                with torch.no_grad():
                    out = model(xt)
                return torch.softmax(out, dim=1).cpu().numpy()

            masker    = shap_lib.maskers.Image("inpaint_telea", inp.shape)
            explainer = shap_lib.Explainer(model_fn, masker, output_names=classes)
            shap_vals = explainer(inp[np.newaxis], max_evals=100, batch_size=16)

            fig = plt.figure(figsize=(14, 4), facecolor="#0d1117")
            shap_lib.image_plot(shap_vals, show=False)
            plt.gcf().patch.set_facecolor("#0d1117")
            result["xai"]["shap"] = fig_to_b64(plt.gcf())
            plt.close("all")
        except Exception as e:
            result["xai"]["shap_error"] = str(e)

    # ── LIME ──────────────────────────────────────────────────────────────
    if "lime" in xai_methods:
        try:
            from lime import lime_image
            from skimage.segmentation import mark_boundaries

            resized_u8 = cv2.resize(img_rgb, (IMG_SIZE, IMG_SIZE))

            def predict_fn(images):
                batch = []
                for im in images:
                    im_f = im.astype(np.float32) / 255.0
                    im_n = (im_f - np.array(MEAN)) / np.array(STD)
                    batch.append(im_n.transpose(2, 0, 1))
                t = torch.tensor(np.array(batch), dtype=torch.float32).to(DEVICE)
                with torch.no_grad():
                    return torch.softmax(model(t), dim=1).cpu().numpy()

            explainer   = lime_image.LimeImageExplainer()
            explanation = explainer.explain_instance(
                resized_u8, predict_fn, top_labels=2, hide_color=0, num_samples=200)

            n_labels = min(2, len(explanation.top_labels))
            fig, axes = plt.subplots(1, n_labels + 1, figsize=((n_labels + 1) * 4, 4),
                                     facecolor="#0d1117")
            if n_labels == 0:
                axes = [axes]
            axes[0].imshow(resized_u8); axes[0].set_title("Original", color="white", fontsize=10); axes[0].axis("off")
            for ax, li in zip(axes[1:], explanation.top_labels[:n_labels]):
                temp, mask = explanation.get_image_and_mask(
                    li, positive_only=True, num_features=10, hide_rest=False)
                ax.imshow(mark_boundaries(temp / 255.0, mask))
                ax.set_title(f"LIME: {classes[li]}", color="white", fontsize=10)
                ax.axis("off")
                ax.set_facecolor("#0d1117")
            fig.suptitle(f"LIME — {classes[top_idx]} ({confidence:.1%})",
                         color="white", fontsize=12, y=1.01)
            plt.tight_layout()
            result["xai"]["lime"] = fig_to_b64(fig)
        except Exception as e:
            result["xai"]["lime_error"] = str(e)

    return jsonify(result)


@app.route("/api/system")
def system_info():
    info = {
        "device": str(DEVICE),
        "pytorch": torch.__version__,
        "timm": timm.__version__,
        "cuda_available": torch.cuda.is_available(),
    }
    if torch.cuda.is_available():
        info["gpu_name"]   = torch.cuda.get_device_name(0)
        info["gpu_memory"] = f"{torch.cuda.get_device_properties(0).total_memory // 1024**2} MB"
    return jsonify(info)


if __name__ == "__main__":
    print("Starting Medical AI XAI Web App ...")
    print(f"  Device  : {DEVICE}")
    print(f"  PyTorch : {torch.__version__}")
    print("  Open http://127.0.0.1:5000 in your browser\n")
    app.run(debug=False, host="0.0.0.0", port=5000, threaded=True)
