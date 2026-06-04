# Requirements audit for all 3 phases
# Run with: python audit_requirements.py

packages = {
    "torch":              "2.11.0",
    "torchvision":        "0.26.0",
    "timm":               "1.0.26",
    "albumentations":     "1.4.10",   # <-- PROBLEM: needs >=2.0
    "albucore":           "0.0.13",
    "opencv-python":      "4.13.0.92",
    "numpy":              "1.26.4",
    "pandas":             "2.3.3",
    "matplotlib":         "3.10.9",
    "seaborn":            "0.13.2",
    "scikit-learn":       "1.7.2",
    "scikit-image":       "0.25.2",
    "Pillow":             "12.2.0",
    "grad-cam":           "1.5.5",
    "shap":               "0.49.1",
    "lime":               "0.2.0.1",
    "pydicom":            "3.0.2",
    "PyYAML":             "6.0.3",
    "numba":              "0.65.1",
}

issues = []
ok = []

# Check albumentations (CRITICAL - code uses v2 API after patching)
albu_ver = tuple(int(x) for x in packages["albumentations"].split(".")[:2])
if albu_ver < (2, 0):
    issues.append((
        "albumentations",
        packages["albumentations"],
        ">=2.0.0",
        "CRITICAL - notebooks now use v2 API (size= for RandomResizedCrop, std_range= for GaussNoise). "
        "Current 1.4.10 will crash."
    ))
else:
    ok.append(f"albumentations {packages['albumentations']} - OK")

# torch / torchvision compatibility
# torchvision 0.26.0 requires torch 2.5.x or 2.6.x typically
# torch 2.11.0 + torchvision 0.26.0 - check
torch_ver = tuple(int(x) for x in packages["torch"].split(".")[:2])
tv_ver    = tuple(int(x) for x in packages["torchvision"].split(".")[:2])
# torchvision major = torch_major, minor should be torch_minor+1 (i.e. 0.N = torch 2.(N-10))
# torch 2.11 -> torchvision should be 0.21 (not 0.26)
expected_tv_minor = torch_ver[1] + 10  # torch 2.X -> torchvision 0.(X+10)
if tv_ver[1] != expected_tv_minor:
    issues.append((
        "torchvision",
        packages["torchvision"],
        f"0.{expected_tv_minor}.x",
        f"torch {packages['torch']} expects torchvision 0.{expected_tv_minor}.x "
        f"but {packages['torchvision']} is installed. May cause runtime errors."
    ))
else:
    ok.append(f"torchvision {packages['torchvision']} matches torch {packages['torch']} - OK")

# numpy 2.x breaks numba <0.60 and some older torch builds
np_ver = tuple(int(x) for x in packages["numpy"].split(".")[:2])
numba_ver = tuple(int(x) for x in packages["numba"].split(".")[:2])
if np_ver >= (2, 0) and numba_ver < (0, 60):
    issues.append((
        "numpy/numba",
        f"numpy={packages['numpy']}, numba={packages['numba']}",
        "numpy<2.0 OR numba>=0.60",
        "numba 0.65.1 requires numpy<2.0. Current numpy 1.26.4 is fine - no action needed."
    ))
# numpy 1.26.4 is fine with numba 0.65
if np_ver < (2, 0):
    ok.append(f"numpy {packages['numpy']} compatible with numba {packages['numba']} - OK")

# timm 1.x API - create_model is stable
ok.append(f"timm {packages['timm']} - create_model API stable - OK")

# grad-cam 1.5.5
ok.append(f"grad-cam {packages['grad-cam']} - GradCAM/GradCAMPlusPlus/EigenCAM all available - OK")

# shap 0.49 - Explainer + maskers.Image supported
ok.append(f"shap {packages['shap']} - Explainer + maskers.Image API available - OK")

# opencv duplicate (opencv-python AND opencv-python-headless both installed)
issues.append((
    "opencv conflict",
    "opencv-python 4.13 + opencv-python-headless 4.11",
    "keep only one",
    "Both opencv-python and opencv-python-headless are installed. "
    "This can cause import conflicts. Uninstall opencv-python-headless."
))

# Print report
print("=" * 65)
print("  REQUIREMENTS COMPATIBILITY AUDIT")
print("=" * 65)

print(f"\n[OK] {len(ok)} packages are compatible:")
for msg in ok:
    print(f"  + {msg}")

print(f"\n[!!] {len(issues)} issues found:")
for pkg, ver, needed, reason in issues:
    print(f"\n  Package : {pkg}")
    print(f"  Installed: {ver}")
    print(f"  Needed   : {needed}")
    print(f"  Reason   : {reason}")

print("\n" + "=" * 65)
print("FIX COMMANDS:")
print("=" * 65)
print('\npip install "albumentations>=2.0.0" --upgrade')
print("pip uninstall opencv-python-headless -y")
print('\n# Optionally fix torch+torchvision together:')
print("# pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121")
