"""Quick environment check for running this project on Windows / VS Code.

Run it from the project root (the folder that contains requirements.txt):

    python scripts/check_setup.py

It uses only the Python standard library, so it also works before ``pip install``.
Nothing here trains or downloads anything.
"""

from __future__ import annotations

import importlib.util
import platform
import sys
from pathlib import Path

# --- Project-root bootstrap: makes this file runnable from any folder --------
# The project root is derived from this file's own location, never from the
# current working directory, so all of these work:
#   python -m gui.app            (from the project root)
#   python gui\api_client.py     (from inside gui\, or from anywhere)
import sys as _sys
from pathlib import Path as _Path

_PROJECT_ROOT = _Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_PROJECT_ROOT))
# -----------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OK = "[ OK ]"
MISS = "[MISS]"
WARN = "[WARN]"

# (import name, pip package name, needed for)
REQUIRED_PACKAGES = [
    ("numpy", "numpy", "everything"),
    ("pandas", "pandas", "notebooks 00-06"),
    ("sklearn", "scikit-learn", "baseline + metrics"),
    ("joblib", "joblib", "baseline artifacts"),
    ("torch", "torch", "transformer notebooks, API, GUI"),
    ("transformers", "transformers", "transformer notebooks, API, GUI"),
    ("datasets", "datasets", "notebooks 00-06 (IMDB download)"),
    ("accelerate", "accelerate", "Trainer"),
    ("sentencepiece", "sentencepiece", "ALBERT / DeBERTa tokenizers"),
    ("google.protobuf", "protobuf", "sentencepiece conversion"),
    ("tiktoken", "tiktoken", "notebook imports"),
    ("lime", "lime", "LIME explainability"),
    ("matplotlib", "matplotlib", "figures"),
    ("seaborn", "seaborn", "figures"),
    ("gradio", "gradio", "GUI (gui/app.py, notebook 00)"),
    ("fastapi", "fastapi", "API (api/app.py)"),
    ("pydantic", "pydantic", "API schemas (v2 required)"),
    ("uvicorn", "uvicorn", "API server"),
    ("httpx", "httpx", "GUI client + tests"),
    ("ipykernel", "ipykernel", "VS Code notebook kernel"),
    ("nbformat", "nbformat", "notebooks"),
]

DATA_FILES = [
    "data/splits/train.csv",
    "data/splits/val.csv",
    "data/splits/test.csv",
    "data/splits/split_summary.json",
]

BASELINE_FILES = [
    "models/tfidf_logreg/tfidf_vectorizer.joblib",
    "models/tfidf_logreg/logreg_model.joblib",
]

TRANSFORMER_KEYS = ["distilbert", "bert", "roberta", "albert", "electra", "deberta"]


def has_module(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def check_python() -> bool:
    major, minor = sys.version_info[:2]
    good = (major, minor) in {(3, 11), (3, 12), (3, 13)}
    print(f"Python {major}.{minor} ({platform.system()} {platform.machine()})")
    print(f"  executable: {sys.executable}")
    if good:
        print(f"  {OK} supported version")
    else:
        print(f"  {WARN} this project was tested on Python 3.11 / 3.12")
    if not sys.executable.lower().replace("\\", "/").endswith(("/.venv/scripts/python.exe", "/.venv/bin/python")):
        print(f"  {WARN} this does not look like the project .venv interpreter")
        print("        activate it first:  .venv\\Scripts\\Activate.ps1")
    return good


def check_packages() -> list[str]:
    missing = []
    for module, package, used_for in REQUIRED_PACKAGES:
        if has_module(module):
            print(f"  {OK} {package:16s} ({used_for})")
        else:
            print(f"  {MISS} {package:16s} ({used_for})")
            missing.append(package)
    return missing


def check_files(label: str, relative_paths: list[str]) -> list[str]:
    missing = []
    for rel in relative_paths:
        path = PROJECT_ROOT / rel
        if path.is_file() and path.stat().st_size > 0:
            size_mb = path.stat().st_size / (1024 * 1024)
            print(f"  {OK} {rel} ({size_mb:.2f} MB)")
        else:
            print(f"  {MISS} {rel}")
            missing.append(rel)
    return missing


def main() -> int:
    print("=" * 74)
    print("English Sentiment Analysis - environment check")
    print(f"Project root: {PROJECT_ROOT}")
    print("=" * 74)

    print("\n[1] Python")
    check_python()

    print("\n[2] Python packages (pip install -r requirements.txt)")
    missing_packages = check_packages()

    print("\n[3] Data splits (created by notebooks/00_Data_Preprocessing_Baseline.ipynb)")
    missing_data = check_files("data", DATA_FILES)

    print("\n[4] Baseline model artifacts (created by notebooks/00)")
    missing_baseline = check_files("baseline", BASELINE_FILES)

    print("\n[5] Transformer checkpoints (created by notebooks/01-06)")
    any_transformer = False
    for key in TRANSFORMER_KEYS:
        model_dir = PROJECT_ROOT / "models" / key
        weights = [model_dir / name for name in ("model.safetensors", "pytorch_model.bin")]
        found = [w for w in weights if w.is_file() and w.stat().st_size > 0]
        if found:
            any_transformer = True
            print(f"  {OK} models/{key} has weights ({found[0].name})")
        elif model_dir.is_dir() and any(model_dir.iterdir()):
            print(f"  {WARN} models/{key} exists but has no weights (tokenizer/config only)")
        else:
            print(f"  {MISS} models/{key}")
    if not any_transformer:
        print("        no transformer weights yet: notebooks 01-06 were not run here (they need a GPU)")

    print("\n[6] Result JSONs (docs/results/*.json)")
    results = sorted((PROJECT_ROOT / "docs" / "results").glob("*.json"))
    if results:
        for path in results:
            print(f"  {OK} docs/results/{path.name}")
    else:
        print(f"  {MISS} docs/results/*.json (nothing evaluated yet)")

    print("\n" + "=" * 74)
    print("Summary")
    print("=" * 74)
    if missing_packages:
        print("Missing packages. Install them with:")
        print("  python -m pip install -r requirements.txt")
    else:
        print("All required packages are importable.")

    if missing_data or missing_baseline:
        print("Data splits and/or baseline artifacts are missing.")
        print("Open notebooks/00_Data_Preprocessing_Baseline.ipynb, select the .venv kernel,")
        print("and run all cells (it downloads IMDB once, builds the splits, and trains the baseline).")
        print("Without it the API starts with zero models and the GUI has nothing to predict.")
    else:
        print("Baseline artifacts are ready: the API and GUI can serve tfidf_logreg.")

    if not any_transformer:
        print("Transformer models are not available locally. That is expected: notebooks 01-06")
        print("need a CUDA GPU and internet, so run them on Colab if you need those numbers.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
