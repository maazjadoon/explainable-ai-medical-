import json
from pathlib import Path

BASE = Path(r"d:\Labs\ANN\Explainable AI pythonnotebooks")

# ── Actual layout on disk ─────────────────────────────────────────────────────
# data/brain_tumor/raw/           -> glioma_tumor, meningioma_tumor, no_tumor, pituitary_tumor
# data/brain_tumor/processed/     -> train/ val/ test/  (each has glioma_tumor etc.)
# data/brain_tumor/Training/      -> same classes (original Kaggle layout)
# data/brain_tumor/Testing/       -> same classes
#
# data/bone_fracture/processed/   -> fracture/, no_fracture/   (flat, not split!)
# data/bone_fracture/train/       -> fractured/, not fractured/
# data/bone_fracture/val/         -> fractured/, not fractured/
# data/bone_fracture/test/        -> fractured/, not fractured/

# ===========================================================================
# Phase 1 fixes
# ===========================================================================
p1 = BASE / "Phase1_XAI_Medical_Preprocessing.ipynb"
nb = json.loads(p1.read_text(encoding="utf-8"))

REPLACEMENTS_P1 = [
    # bone_fracture raw path was wrong
    ('"raw_dir":       "data/Bone_Fracture_Binary_Classification"',
     '"raw_dir":       "data/bone_fracture"'),
    ('"processed_dir": "data/Bone_Fracture_Binary_Classification"',
     '"processed_dir": "data/bone_fracture"'),
    # brain_tumor raw should point to /raw subfolder for splitting
    ('"raw_dir":       "data/brain_tumor"',
     '"raw_dir":       "data/brain_tumor/raw"'),
    ('"processed_dir": "data/brain_tumor"',
     '"processed_dir": "data/brain_tumor/processed"'),
    # bone fracture classes: match what is in processed/ dir
    ('"classes":       ["not fractured", "fractured"]',
     '"classes":       ["no_fracture", "fracture"]'),
    # bone fracture loader: data/bone_fracture/ has train/val/test directly
    # The fracture loader used "Training"/"Testing" which don't exist for fracture
    ('folder_name = "Training" if split == "train" else "Testing"\n        split_dir = str(Path(data_dir) / folder_name)\n        is_train  = (split == "train")\n        tf        = get_train_transforms() if is_train else get_val_transforms()\n        ds        = BoneFractureDataset(split_dir, transform=tf)',
     'folder_name = split  # bone_fracture has lowercase train/val/test dirs\n        split_dir = str(Path(data_dir) / folder_name)\n        is_train  = (split == "train")\n        tf        = get_train_transforms() if is_train else get_val_transforms()\n        ds        = BoneFractureDataset(split_dir, transform=tf)'),
]

for cell in nb["cells"]:
    if cell["cell_type"] != "code":
        continue
    src = "".join(cell["source"])
    changed = False
    for old, new in REPLACEMENTS_P1:
        if old in src:
            src = src.replace(old, new)
            changed = True
            print(f"  [Phase1] replaced: {old[:60]!r}")
    if changed:
        lines = [l + "\n" for l in src.splitlines()]
        if lines:
            lines[-1] = lines[-1].rstrip("\n")
        cell["source"] = lines

p1.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
print("[OK] Phase 1 saved")

# ===========================================================================
# Phase 2 fixes
# ===========================================================================
p2 = BASE / "Phase2_XAI_Model_Training(1).ipynb"
nb2 = json.loads(p2.read_text(encoding="utf-8"))

REPLACEMENTS_P2 = [
    # brain classes: processed/train uses _tumor suffix
    ('"classes"     : ["glioma", "meningioma", "no_tumor", "pituitary"]',
     '"classes"     : ["glioma_tumor", "meningioma_tumor", "no_tumor", "pituitary_tumor"]'),
    # bone fracture: use the already-split data/bone_fracture/train|val|test dirs
    ('"data_dir"    : "data/bone_fracture/processed"',
     '"data_dir"    : "data/bone_fracture"'),
    # bone fracture class names match train/val/test subfolders
    ('"classes"     : ["no_fracture", "fracture"]',
     '"classes"     : ["not fractured", "fractured"]'),
]

for cell in nb2["cells"]:
    if cell["cell_type"] != "code":
        continue
    src = "".join(cell["source"])
    changed = False
    for old, new in REPLACEMENTS_P2:
        if old in src:
            src = src.replace(old, new)
            changed = True
            print(f"  [Phase2] replaced: {old[:60]!r}")
    if changed:
        lines = [l + "\n" for l in src.splitlines()]
        if lines:
            lines[-1] = lines[-1].rstrip("\n")
        cell["source"] = lines

p2.write_text(json.dumps(nb2, indent=1, ensure_ascii=False), encoding="utf-8")
print("[OK] Phase 2 saved")
print("All path fixes done!")
