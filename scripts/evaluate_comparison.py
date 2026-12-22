"""Aggregate verified model results and generate comparison CSV and figures.

Only genuinely executed results in ``docs/results/*.json`` are included in metrics
and charts. Incomplete models are explicitly marked as pending without inventing
any numbers.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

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

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DOCS_DIR = PROJECT_ROOT / "docs"
RESULTS_DIR = DOCS_DIR / "results"
FIGURES_DIR = DOCS_DIR / "figures"
MODELS_DIR = PROJECT_ROOT / "models"

MODEL_ORDER: list[tuple[str, str, str]] = [
    ("tfidf_logreg", "TF-IDF + Logistic Regression (Baseline)", "TF-IDF (LR)"),
    ("distilbert", "DistilBERT (distilbert-base-uncased)", "DistilBERT"),
    ("bert", "BERT-base (bert-base-uncased)", "BERT-base"),
    ("roberta", "RoBERTa-base (roberta-base)", "RoBERTa"),
    ("albert", "ALBERT-base-v2 (albert-base-v2)", "ALBERT"),
    ("electra", "ELECTRA-small (google/electra-small-discriminator)", "ELECTRA"),
    ("deberta", "DeBERTa-v3-small (microsoft/deberta-v3-small)", "DeBERTa-v3"),
]

plt.rcParams.update(
    {
        "figure.facecolor": "#0b1221",
        "axes.facecolor": "#101a2e",
        "axes.edgecolor": "#1e3a5f",
        "axes.labelcolor": "#e2e8f0",
        "text.color": "#e2e8f0",
        "xtick.color": "#94a3b8",
        "ytick.color": "#94a3b8",
        "grid.color": "#1e293b",
        "font.size": 10,
    }
)


def _has_checkpoint(key: str) -> bool:
    mdir = MODELS_DIR / key
    if not mdir.is_dir():
        return False
    if key == "tfidf_logreg":
        return (mdir / "tfidf_vectorizer.joblib").is_file() and (mdir / "logreg_model.joblib").is_file()
    return (mdir / "config.json").is_file() and (
        (mdir / "model.safetensors").is_file() or (mdir / "pytorch_model.bin").is_file()
    )


def load_verified_results(results_dir: Optional[Path] = None) -> dict[str, dict[str, Any]]:
    rdir = Path(results_dir) if results_dir else RESULTS_DIR
    loaded: dict[str, dict[str, Any]] = {}
    for key, _, _ in MODEL_ORDER:
        p = rdir / f"{key}.json"
        if p.is_file():
            try:
                with p.open("r", encoding="utf-8") as f:
                    data = json.load(f)
                if isinstance(data, dict) and "test_metrics" in data:
                    loaded[key] = data
            except Exception:
                continue
    return loaded


def build_comparison_dataframe(
    results_dir: Optional[Path] = None,
    models_dir: Optional[Path] = None,
) -> pd.DataFrame:
    rdir = Path(results_dir) if results_dir else RESULTS_DIR
    mdir_root = Path(models_dir) if models_dir else MODELS_DIR
    all_results = load_verified_results(rdir)

    rows: list[dict[str, Any]] = []
    for key, full_name, short_name in MODEL_ORDER:
        if key in all_results:
            r = all_results[key]
            tm = r["test_metrics"]
            is_cpu_sub = bool(r.get("cpu_fallback_active", False))
            status_str = "Executed (CPU Subset)" if is_cpu_sub else "Executed"
            rows.append(
                {
                    "Model Key": key,
                    "Model": short_name,
                    "Full Name": r.get("display_name", full_name),
                    "Status": status_str,
                    "Device": r.get("device", "Unknown"),
                    "Accuracy": round(float(tm["accuracy"]), 4),
                    "Precision": round(float(tm["precision"]), 4),
                    "Recall": round(float(tm["recall"]), 4),
                    "F1-Score": round(float(tm["f1"]), 4),
                    "Train Time (s)": round(float(r["training_time_sec"]), 2),
                    "Inference (ms/sample)": round(float(r["inference_ms_per_sample"]), 4),
                    "Model Size (MB)": round(float(r["model_size_mb"]), 2),
                    "Parameters": int(r["total_params"]),
                }
            )
        else:
            ckpt_present = (
                (mdir_root / key / "model.safetensors").is_file()
                or (mdir_root / key / "pytorch_model.bin").is_file()
            )
            status_str = (
                "Experimental Checkpoint Only (Missing Eval JSON)"
                if ckpt_present
                else "Pending Colab GPU Run"
            )
            rows.append(
                {
                    "Model Key": key,
                    "Model": short_name,
                    "Full Name": full_name,
                    "Status": status_str,
                    "Device": None,
                    "Accuracy": None,
                    "Precision": None,
                    "Recall": None,
                    "F1-Score": None,
                    "Train Time (s)": None,
                    "Inference (ms/sample)": None,
                    "Model Size (MB)": None,
                    "Parameters": None,
                }
            )

    return pd.DataFrame(rows)


def _save_single_metric_bar(
    executed_df: pd.DataFrame,
    metric_col: str,
    title: str,
    out_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    if len(executed_df) == 0:
        ax.text(0.5, 0.5, "No fair-evaluated models available yet", ha="center", va="center", color="#94a3b8")
        ax.set_axis_off()
    else:
        colors = ["#6366f1" if k == "tfidf_logreg" else "#14f1d9" for k in executed_df["Model Key"]]
        bars = ax.bar(executed_df["Model"], executed_df[metric_col], color=colors, width=0.52)
        min_v = float(executed_df[metric_col].min())
        ax.set_ylim(max(0.0, min_v - 0.08), 1.03)
        ax.set_title(title, fontsize=12, fontweight="bold", color="#f8fafc")
        ax.set_ylabel(metric_col)
        ax.tick_params(axis="x", rotation=18)
        ax.grid(axis="y", alpha=0.3)
        for b in bars:
            h = b.get_height()
            ax.text(
                b.get_x() + b.get_width() / 2,
                h + 0.006,
                f"{h:.4f}",
                ha="center",
                va="bottom",
                color="#f8fafc",
                fontsize=9,
                fontweight="bold",
            )
    plt.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def generate_comparison_artifacts(
    docs_dir: Optional[Path] = None,
    models_dir: Optional[Path] = None,
) -> pd.DataFrame:
    ddir = Path(docs_dir) if docs_dir else DOCS_DIR
    rdir = ddir / "results"
    fdir = ddir / "figures"
    fdir.mkdir(parents=True, exist_ok=True)

    df = build_comparison_dataframe(results_dir=rdir, models_dir=models_dir)
    df.to_csv(ddir / "model_comparison.csv", index=False)

    executed_df = df[df["Status"] == "Executed"].copy()

    # Summary 2-panel figure
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    if len(executed_df) > 0:
        colors = ["#6366f1" if k == "tfidf_logreg" else "#14f1d9" for k in executed_df["Model Key"]]
        bars = axes[0].bar(executed_df["Model"], executed_df["F1-Score"], color=colors, width=0.55)
        axes[0].set_ylim(max(0.0, float(executed_df["F1-Score"].min()) - 0.10), 1.02)
        axes[0].set_title("Test F1-Score Comparison (Fair-Evaluated Models)", fontsize=11.5, fontweight="bold", color="#f8fafc")
        axes[0].set_ylabel("F1-Score")
        axes[0].tick_params(axis="x", rotation=18)
        axes[0].grid(axis="y", alpha=0.3)
        for b in bars:
            axes[0].text(
                b.get_x() + b.get_width() / 2,
                b.get_height() + 0.008,
                f"{b.get_height():.4f}",
                ha="center",
                va="bottom",
                color="#f8fafc",
                fontsize=9,
                fontweight="bold",
            )
    else:
        axes[0].text(0.5, 0.5, "No fair-evaluated models yet", ha="center", va="center", color="#94a3b8")
        axes[0].set_axis_off()

    if len(executed_df) > 1:
        axes[1].scatter(
            executed_df["Model Size (MB)"],
            executed_df["F1-Score"],
            s=executed_df["Inference (ms/sample)"].clip(lower=0.1) * 25 + 80,
            c=["#6366f1" if k == "tfidf_logreg" else "#14f1d9" for k in executed_df["Model Key"]],
            alpha=0.85,
            edgecolors="#f8fafc",
        )
        for _, rr in executed_df.iterrows():
            axes[1].annotate(
                rr["Model"],
                (rr["Model Size (MB)"], rr["F1-Score"]),
                textcoords="offset points",
                xytext=(6, 4),
                color="#e2e8f0",
                fontsize=8.5,
            )
        axes[1].set_title("F1-Score vs. Model Size Trade-off", fontsize=11.5, fontweight="bold", color="#f8fafc")
        axes[1].set_xlabel("Saved Model Size (MB)")
        axes[1].set_ylabel("Test F1-Score")
        axes[1].grid(alpha=0.3)
    else:
        axes[1].text(
            0.5,
            0.5,
            "Run notebooks 01–06 on Colab GPU\nto populate Transformer trade-off plot",
            ha="center",
            va="center",
            color="#94a3b8",
            fontsize=11,
        )
        axes[1].set_axis_off()

    plt.tight_layout()
    fig.savefig(fdir / "model_comparison_summary.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    _save_single_metric_bar(
        executed_df,
        "Accuracy",
        "Test Accuracy Comparison (Fair-Evaluated Models)",
        fdir / "model_accuracy_comparison.png",
    )
    _save_single_metric_bar(
        executed_df,
        "F1-Score",
        "Test F1-Score Comparison (Fair-Evaluated Models)",
        fdir / "model_f1_comparison.png",
    )
    return df


if __name__ == "__main__":
    comparison_df = generate_comparison_artifacts()
    print(comparison_df.to_string(index=False))
    executed = comparison_df[comparison_df["Status"] == "Executed"]
    if len(executed) > 0:
        best = executed.sort_values("F1-Score", ascending=False).iloc[0]
        print(
            f"\nBest Fair-Evaluated Model: {best['Full Name']} "
            f"(Accuracy={best['Accuracy']:.4f}, F1={best['F1-Score']:.4f})"
        )
