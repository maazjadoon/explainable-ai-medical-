import sys
results = []

checks = [
    ("torch + CUDA",      "import torch; assert torch.cuda.is_available(), 'No CUDA'; v=torch.__version__+'+GPU'"),
    ("torchvision",       "import torchvision; v=torchvision.__version__"),
    ("timm",              "import timm; timm.create_model('efficientnet_b4',pretrained=False); v=timm.__version__"),
    ("albumentations v2", "import albumentations as A; A.RandomResizedCrop(size=(224,224)); A.GaussNoise(std_range=(0.02,0.11)); v=A.__version__"),
    ("opencv",            "import cv2; v=cv2.__version__"),
    ("grad-cam",          "from pytorch_grad_cam import GradCAM,GradCAMPlusPlus,EigenCAM; v='ok'"),
    ("shap",              "import shap; v=shap.__version__"),
    ("lime",              "import lime; v='ok'"),
    ("scikit-learn",      "import sklearn; v=sklearn.__version__"),
    ("pandas",            "import pandas; v=pandas.__version__"),
    ("matplotlib",        "import matplotlib; v=matplotlib.__version__"),
    ("seaborn",           "import seaborn; v=seaborn.__version__"),
    ("pydicom",           "import pydicom; v=pydicom.__version__"),
]

passed = failed = 0
for name, code in checks:
    try:
        loc = {}
        exec(code, {}, loc)
        ver = loc.get("v", "ok")
        print(f"  PASS  {name:<22} {ver}")
        passed += 1
    except Exception as e:
        print(f"  FAIL  {name:<22} {e}")
        failed += 1

print()
print(f"Result: {passed} passed, {failed} failed")
if failed == 0:
    print("All packages ready - open Phase1 notebook and run!")
