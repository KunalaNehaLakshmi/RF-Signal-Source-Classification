"""Reproducible ML evaluation extension for RF-Sense.

IMPORTANT:
    This script is a NEW reproducibility extension written against the recovered
    feature dataset (data/SDR_Source_Classification_Dataset.csv, 760 x 159).
    It is NOT recovered historical source code and does NOT reproduce the
    unrecovered historical 1,500 x 113 dataset or its reported 67% Random Forest
    presentation metric.

Evaluation design:
    - Uses ONLY the 156 numerical `amplitude_*` features as inputs.
    - Explicitly excludes `filename`, `segment_id`, and `label` from features.
    - Uses `filename` as the recording-level group vector.
    - Fits VarianceThreshold(0.0), StandardScaler, and optional PCA(0.95)
      strictly inside each training fold via `sklearn.pipeline.Pipeline`.
    - Evaluates with GroupKFold (5-fold) and StratifiedGroupKFold (5-fold).
    - Runs a separate naive random StratifiedKFold (5-fold) comparison solely
      to quantify recording-level data leakage risk.
    - Saves structured JSON, Markdown summary, and diagnostic plots.
"""

from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import VarianceThreshold
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold, StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

RANDOM_SEED = 42
EXPECTED_ROWS = 760
EXPECTED_COLS = 159
EXPECTED_FEATURES = 156
METADATA_COLS = ("filename", "segment_id", "label")
EXPECTED_CLASSES = ("audio", "noise", "random")
DEFAULT_DATASET = Path("data/SDR_Source_Classification_Dataset.csv")
DEFAULT_RESULTS_DIR = Path("results")


def load_and_validate_dataset(csv_path: Path) -> tuple[pd.DataFrame, list[str]]:
    """Load the recovered feature CSV and validate schema, shape, and quality."""
    if not csv_path.exists():
        raise FileNotFoundError(f"Dataset not found: {csv_path}")

    df = pd.read_csv(csv_path)

    if df.shape != (EXPECTED_ROWS, EXPECTED_COLS):
        raise ValueError(
            f"Unexpected dataset shape {df.shape}; expected ({EXPECTED_ROWS}, {EXPECTED_COLS})."
        )

    missing_meta = [c for c in METADATA_COLS if c not in df.columns]
    if missing_meta:
        raise ValueError(f"Missing required metadata/label columns: {missing_meta}")

    feature_cols = [c for c in df.columns if c not in METADATA_COLS]
    if len(feature_cols) != EXPECTED_FEATURES:
        raise ValueError(
            f"Expected {EXPECTED_FEATURES} feature columns, found {len(feature_cols)}."
        )

    # Confirm explicit exclusion and numeric feature types
    for col in METADATA_COLS:
        assert col not in feature_cols, f"Leakage error: {col} in feature_cols"

    non_numeric = [c for c in feature_cols if not pd.api.types.is_numeric_dtype(df[c])]
    if non_numeric:
        raise ValueError(f"Non-numeric feature columns detected: {non_numeric}")

    if not all(c.startswith("amplitude_") for c in feature_cols):
        raise ValueError("Expected all 156 feature columns to be prefixed with 'amplitude_'.")

    if df[feature_cols].isna().any().any():
        raise ValueError("Dataset contains NaN values in feature columns.")

    values = df[feature_cols].to_numpy(dtype=np.float64)
    if not np.all(np.isfinite(values)):
        raise ValueError("Dataset contains non-finite (+/-inf) feature values.")

    classes = tuple(sorted(df["label"].unique().tolist()))
    if classes != EXPECTED_CLASSES:
        raise ValueError(f"Unexpected classes {classes}; expected {EXPECTED_CLASSES}.")

    if df.duplicated().any():
        raise ValueError(f"Dataset contains {int(df.duplicated().sum())} duplicate rows.")

    return df, feature_cols


def build_models(seed: int = RANDOM_SEED) -> dict[str, dict[str, Any]]:
    """Construct scikit-learn Pipelines with in-fold preprocessing and fixed seeds."""
    def _base_steps(use_pca: bool) -> list[tuple[str, Any]]:
        steps: list[tuple[str, Any]] = [
            ("drop_constant", VarianceThreshold(threshold=0.0)),
            ("scaler", StandardScaler()),
        ]
        if use_pca:
            steps.append(("pca", PCA(n_components=0.95, random_state=seed)))
        return steps

    return {
        "Random Forest": {
            "description": "VarianceThreshold + StandardScaler + RandomForestClassifier(n_estimators=200, max_depth=None)",
            "use_pca": False,
            "factory": lambda: Pipeline(
                _base_steps(use_pca=False)
                + [("clf", RandomForestClassifier(n_estimators=200, random_state=seed))]
            ),
        },
        "XGBoost": {
            "description": "VarianceThreshold + StandardScaler + XGBClassifier(n_estimators=100, learning_rate=0.1, max_depth=4)",
            "use_pca": False,
            "factory": lambda: Pipeline(
                _base_steps(use_pca=False)
                + [
                    (
                        "clf",
                        XGBClassifier(
                            n_estimators=100,
                            learning_rate=0.1,
                            max_depth=4,
                            subsample=0.9,
                            colsample_bytree=0.8,
                            eval_metric="mlogloss",
                            random_state=seed,
                            n_jobs=1,
                        ),
                    )
                ]
            ),
        },
        "SVM (Poly, PCA 95%)": {
            "description": "VarianceThreshold + StandardScaler + PCA(0.95) + SVC(kernel='poly', degree=3, C=1.0)",
            "use_pca": True,
            "factory": lambda: Pipeline(
                _base_steps(use_pca=True)
                + [("clf", SVC(kernel="poly", degree=3, C=1.0, random_state=seed))]
            ),
        },
        "SVM (RBF C=100, PCA 95%)": {
            "description": "VarianceThreshold + StandardScaler + PCA(0.95) + SVC(kernel='rbf', C=100.0, gamma='scale')",
            "use_pca": True,
            "factory": lambda: Pipeline(
                _base_steps(use_pca=True)
                + [("clf", SVC(kernel="rbf", C=100.0, gamma="scale", random_state=seed))]
            ),
        },
        "SVM (RBF C=1, PCA 95%)": {
            "description": "VarianceThreshold + StandardScaler + PCA(0.95) + SVC(kernel='rbf', C=1.0, gamma='auto')",
            "use_pca": True,
            "factory": lambda: Pipeline(
                _base_steps(use_pca=True)
                + [("clf", SVC(kernel="rbf", C=1.0, gamma="auto", random_state=seed))]
            ),
        },
        "SVM (Linear, PCA 95%)": {
            "description": "VarianceThreshold + StandardScaler + PCA(0.95) + SVC(kernel='linear', C=1.0)",
            "use_pca": True,
            "factory": lambda: Pipeline(
                _base_steps(use_pca=True)
                + [("clf", SVC(kernel="linear", C=1.0, random_state=seed))]
            ),
        },
        "MLP (PCA 95%)": {
            "description": "VarianceThreshold + StandardScaler + PCA(0.95) + MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=600)",
            "use_pca": True,
            "factory": lambda: Pipeline(
                _base_steps(use_pca=True)
                + [
                    (
                        "clf",
                        MLPClassifier(
                            hidden_layer_sizes=(64, 32),
                            max_iter=600,
                            early_stopping=False,
                            random_state=seed,
                        ),
                    )
                ]
            ),
        },
    }


def describe_splits(
    splitter_name: str,
    splits: list[tuple[np.ndarray, np.ndarray]],
    y: np.ndarray,
    groups: np.ndarray,
    class_names: list[str],
    grouped: bool,
) -> list[dict[str, Any]]:
    """Summarize class balance, sample counts, and group disjointness per fold."""
    fold_info: list[dict[str, Any]] = []
    for idx, (tr, te) in enumerate(splits, start=1):
        tr_groups = sorted(np.unique(groups[tr]).tolist())
        te_groups = sorted(np.unique(groups[te]).tolist())
        overlap = sorted(set(tr_groups) & set(te_groups))
        if grouped and overlap:
            raise AssertionError(
                f"{splitter_name} fold {idx} leaked recording groups: {overlap}"
            )
        vals, cnts = np.unique(y[te], return_counts=True)
        dist = {cls: 0 for cls in class_names}
        for v, c in zip(vals, cnts):
            dist[class_names[int(v)]] = int(c)
        fold_info.append(
            {
                "fold": idx,
                "train_rows": int(len(tr)),
                "test_rows": int(len(te)),
                "train_recordings": len(tr_groups),
                "test_recordings": te_groups,
                "group_overlap_count": len(overlap),
                "test_class_distribution": dist,
            }
        )
    return fold_info


def evaluate_splitter(
    splitter_name: str,
    splits: list[tuple[np.ndarray, np.ndarray]],
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    class_names: list[str],
    models: dict[str, dict[str, Any]],
    grouped: bool,
) -> dict[str, Any]:
    """Run all models on precomputed CV splits and collect full metrics."""
    fold_metadata = describe_splits(splitter_name, splits, y, groups, class_names, grouped)
    model_results: dict[str, Any] = {}

    for model_name, spec in models.items():
        oof_pred = np.empty_like(y)
        fold_metrics: list[dict[str, Any]] = []
        pca_dims: list[int] = []
        dropped_counts: list[int] = []

        for fold_idx, (tr, te) in enumerate(splits, start=1):
            pipe = spec["factory"]()
            pipe.fit(X[tr], y[tr])
            preds = pipe.predict(X[te])
            oof_pred[te] = preds

            # Record in-fold preprocessing diagnostics
            vt = pipe.named_steps["drop_constant"]
            dropped_counts.append(int((~vt.get_support()).sum()))
            if "pca" in pipe.named_steps:
                pca_dims.append(int(pipe.named_steps["pca"].n_components_))

            acc = float(accuracy_score(y[te], preds))
            f1 = float(f1_score(y[te], preds, average="macro", zero_division=0))
            fold_metrics.append(
                {
                    "fold": fold_idx,
                    "test_rows": int(len(te)),
                    "accuracy": round(acc, 6),
                    "macro_f1": round(f1, 6),
                }
            )

        accs = [m["accuracy"] for m in fold_metrics]
        f1s = [m["macro_f1"] for m in fold_metrics]
        cm = confusion_matrix(y, oof_pred, labels=list(range(len(class_names))))
        cm_norm = cm.astype(np.float64) / np.maximum(cm.sum(axis=1, keepdims=True), 1)

        entry: dict[str, Any] = {
            "description": spec["description"],
            "mean_accuracy": round(float(np.mean(accs)), 6),
            "std_accuracy": round(float(np.std(accs)), 6),
            "oof_accuracy": round(float(accuracy_score(y, oof_pred)), 6),
            "mean_macro_f1": round(float(np.mean(f1s)), 6),
            "std_macro_f1": round(float(np.std(f1s)), 6),
            "oof_macro_f1": round(float(f1_score(y, oof_pred, average="macro", zero_division=0)), 6),
            "per_fold": fold_metrics,
            "dropped_constant_features_per_fold": dropped_counts,
            "pca_components_per_fold": pca_dims if pca_dims else None,
            "confusion_matrix_labels": class_names,
            "confusion_matrix_counts": cm.tolist(),
            "confusion_matrix_row_normalized": [[round(float(v), 4) for v in row] for row in cm_norm],
        }
        model_results[model_name] = entry

    return {
        "splitter": splitter_name,
        "grouped": grouped,
        "n_splits": len(splits),
        "folds": fold_metadata,
        "models": model_results,
    }


def render_markdown_summary(summary: dict[str, Any]) -> str:
    """Render a clean human-readable Markdown evaluation report."""
    ds = summary["dataset"]
    lines = [
        "# RF-Sense Reproducibility Extension — Evaluation Results",
        "",
        "> **Scope Notice:** Generated by `src/evaluate_models.py` (a **new reproducibility extension**,",
        "> not recovered historical source code) on the recovered `760 × 159` CSV",
        "> (`data/SDR_Source_Classification_Dataset.csv`). These results do **not** reproduce the",
        "> unrecovered historical `1,500 × 113` dataset or its reported 67% Random Forest slide metric.",
        "",
        "## Dataset & Preprocessing Summary",
        "",
        f"- **Rows:** {ds['rows']} | **Model features:** {ds['num_features']} (`amplitude_*` only; `filename`, `segment_id`, `label` excluded)",
        f"- **Recordings (`filename` groups):** {ds['num_recordings']} (40 segments per recording)",
        f"- **Class distribution:** {', '.join(f'`{k}`: {v}' for k, v in ds['class_distribution'].items())}",
        f"- **Zero-variance columns dropped in-fold:** `{', '.join(ds['constant_features'])}`",
        f"- **Random seed:** `{summary['random_seed']}`",
        "- **In-fold pipeline:** `VarianceThreshold(0.0)` → `StandardScaler()` → optional `PCA(0.95)` → Classifier",
        "",
    ]

    for key in ("group_kfold", "stratified_group_kfold", "stratified_kfold_leakage_check"):
        res = summary["evaluations"][key]
        lines.append(f"## {res['splitter']} (`n_splits={res['n_splits']}`, grouped=`{res['grouped']}`)")
        lines.append("")
        if key == "stratified_kfold_leakage_check":
            lines.append(
                "> **Leakage Warning:** Segments from the same `.dat` recording appear in both train and test folds. "
                "These inflated scores are shown **only** to demonstrate why recording-level grouping is mandatory."
            )
            lines.append("")
        lines.append("| Model | Mean Accuracy | OOF Accuracy | Mean Macro F1 | OOF Macro F1 | PCA Dims (folds) |")
        lines.append("|---|---:|---:|---:|---:|---|")
        for mname, m in res["models"].items():
            pca_str = str(m["pca_components_per_fold"]) if m["pca_components_per_fold"] else "—"
            lines.append(
                f"| {mname} | {m['mean_accuracy']*100:.2f}% ± {m['std_accuracy']*100:.2f}% "
                f"| {m['oof_accuracy']*100:.2f}% "
                f"| {m['mean_macro_f1']:.4f} ± {m['std_macro_f1']:.4f} "
                f"| {m['oof_macro_f1']:.4f} | `{pca_str}` |"
            )
        lines.append("")

        if key in ("group_kfold", "stratified_group_kfold"):
            lines.append("### Fold Class Distribution")
            lines.append("")
            lines.append("| Fold | Test Rows | Recordings | `audio` | `noise` | `random` | Group Overlap |")
            lines.append("|---:|---:|---|---:|---:|---:|---:|")
            for fi in res["folds"]:
                d = fi["test_class_distribution"]
                recs = ", ".join(fi["test_recordings"])
                lines.append(
                    f"| {fi['fold']} | {fi['test_rows']} | `{recs}` | {d['audio']} | {d['noise']} | {d['random']} | {fi['group_overlap_count']} |"
                )
            lines.append("")

    # Confusion matrices for StratifiedGroupKFold (most balanced recording-level split)
    sgkf = summary["evaluations"]["stratified_group_kfold"]
    lines.append("## Out-of-Fold Confusion Matrices (`StratifiedGroupKFold`, 5-Fold)")
    lines.append("")
    lines.append("Rows = true class, Columns = predicted class (`[audio, noise, random]`).")
    lines.append("")
    for mname, m in sgkf["models"].items():
        cm = m["confusion_matrix_counts"]
        lines.append(f"**{mname}** (OOF Accuracy: {m['oof_accuracy']*100:.2f}%, OOF Macro F1: {m['oof_macro_f1']:.4f})")
        lines.append("")
        lines.append("| True \\ Pred | `audio` | `noise` | `random` |")
        lines.append("|---|---:|---:|---:|")
        for lbl, row in zip(m["confusion_matrix_labels"], cm):
            lines.append(f"| `{lbl}` | {row[0]} | {row[1]} | {row[2]} |")
        lines.append("")

    lines.append("## Historical Reported Results (Separate, Unreproduced Reference)")
    lines.append("")
    lines.append(
        "The original project presentation reported the following accuracies on an **unrecovered 1,500 × 113 dataset** "
        "with unrecovered training code: Random Forest **67%**, SVM (Poly) **61.6%**, SVM (RBF, C=100) **56.7%**, "
        "SVM (RBF, C=1, gamma=auto) **56.3%**, MLP **55%**, Linear SVM **53.6%**, XGBoost **50%**."
    )
    lines.append("")
    return "\n".join(lines)


def save_plots(summary: dict[str, Any], results_dir: Path) -> None:
    """Generate clean, publication-grade comparison and confusion-matrix plots."""
    gkf_models = summary["evaluations"]["group_kfold"]["models"]
    sgkf_models = summary["evaluations"]["stratified_group_kfold"]["models"]
    leak_models = summary["evaluations"]["stratified_kfold_leakage_check"]["models"]

    names = list(gkf_models.keys())
    x = np.arange(len(names))
    w = 0.26

    # Plot 1: Grouped CV vs. Naive StratifiedKFold (leakage contrast)
    fig, ax = plt.subplots(figsize=(11.5, 5.4), dpi=160)
    gkf_acc = [gkf_models[n]["mean_accuracy"] * 100 for n in names]
    gkf_std = [gkf_models[n]["std_accuracy"] * 100 for n in names]
    sgkf_acc = [sgkf_models[n]["mean_accuracy"] * 100 for n in names]
    sgkf_std = [sgkf_models[n]["std_accuracy"] * 100 for n in names]
    leak_acc = [leak_models[n]["mean_accuracy"] * 100 for n in names]

    ax.bar(x - w, gkf_acc, width=w, yerr=gkf_std, capsize=3, color="#2C5282", label="GroupKFold (5-fold, recording-level)")
    ax.bar(x, sgkf_acc, width=w, yerr=sgkf_std, capsize=3, color="#319795", label="StratifiedGroupKFold (5-fold, recording-level)")
    ax.bar(x + w, leak_acc, width=w, color="#C53030", alpha=0.82, label="Random StratifiedKFold (LEAKAGE CHECK)")

    ax.axhline(33.33, color="#718096", linestyle="--", linewidth=1.0, label="3-class random chance (33.3%)")
    ax.set_ylabel("Accuracy (%)", fontsize=10.5)
    ax.set_title(
        "RF-Sense Reproducibility Extension (Recovered 760 × 156 CSV)\n"
        "Recording-Level CV vs. Naive Random Split (Leakage Contrast)",
        fontsize=11.5,
        fontweight="bold",
        pad=12,
    )
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=20, ha="right", fontsize=9)
    ax.set_ylim(0, 128)
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    ax.legend(loc="upper center", ncol=2, fontsize=8.5, frameon=True, facecolor="white")
    fig.tight_layout()
    fig.savefig(results_dir / "model_comparison.png", dpi=160)
    plt.close(fig)

    # Plot 2: Confusion matrices for StratifiedGroupKFold (all 7 models)
    fig, axes = plt.subplots(2, 4, figsize=(13.5, 6.6), dpi=160)
    flat_axes = axes.ravel()
    class_labels = list(EXPECTED_CLASSES)

    for ax_i, name in zip(flat_axes, names):
        m = sgkf_models[name]
        cm = np.array(m["confusion_matrix_counts"])
        cm_norm = np.array(m["confusion_matrix_row_normalized"])
        im = ax_i.imshow(cm_norm, vmin=0.0, vmax=1.0, cmap="Blues")
        ax_i.set_title(
            f"{name}\nAcc {m['oof_accuracy']*100:.1f}% | F1 {m['oof_macro_f1']:.3f}",
            fontsize=9.2,
            fontweight="bold",
        )
        ax_i.set_xticks(range(3))
        ax_i.set_yticks(range(3))
        ax_i.set_xticklabels(class_labels, fontsize=8)
        ax_i.set_yticklabels(class_labels, fontsize=8)
        ax_i.set_xlabel("Predicted", fontsize=8)
        ax_i.set_ylabel("True", fontsize=8)
        for r in range(3):
            for c in range(3):
                val_color = "white" if cm_norm[r, c] > 0.55 else "#1A202C"
                ax_i.text(
                    c, r, f"{cm[r, c]}\n({cm_norm[r, c]*100:.0f}%)",
                    ha="center", va="center", color=val_color, fontsize=7.5,
                )

    # Hide unused 8th subplot and add a clean note panel
    note_ax = flat_axes[-1]
    note_ax.axis("off")
    note_ax.text(
        0.05, 0.5,
        "Out-of-Fold Confusion Matrices\n"
        "StratifiedGroupKFold (5-fold)\n\n"
        "Dataset: 760 rows × 156 features\n"
        "Groups: 19 recordings (filename)\n"
        "Seed: 42\n\n"
        "Reproducibility extension only;\n"
        "not historical 1,500 × 113 results.",
        va="center",
        ha="left",
        fontsize=9,
        bbox={"boxstyle": "round,pad=0.6", "facecolor": "#F7FAFC", "edgecolor": "#CBD5E0"},
    )

    fig.suptitle(
        "RF-Sense Reproducibility Extension — StratifiedGroupKFold Confusion Matrices",
        fontsize=12.5,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(results_dir / "confusion_matrices.png", dpi=160)
    plt.close(fig)


def run_evaluation(dataset_path: Path, results_dir: Path, seed: int = RANDOM_SEED) -> dict[str, Any]:
    """Execute full evaluation pipeline and persist reproducible outputs."""
    df, feature_cols = load_and_validate_dataset(dataset_path)

    X = df[feature_cols].to_numpy(dtype=np.float64)
    le = LabelEncoder()
    y = le.fit_transform(df["label"].to_numpy())
    class_names = le.classes_.tolist()
    groups = df["filename"].to_numpy()

    constant_features = [c for c in feature_cols if df[c].nunique(dropna=False) <= 1]
    class_distribution = {cls: int((df["label"] == cls).sum()) for cls in class_names}

    models = build_models(seed=seed)

    gkf_splits = list(GroupKFold(n_splits=5).split(X, y, groups))
    sgkf_splits = list(
        StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed).split(X, y, groups)
    )
    skf_splits = list(
        StratifiedKFold(n_splits=5, shuffle=True, random_state=seed).split(X, y)
    )

    summary: dict[str, Any] = {
        "provenance": "NEW reproducibility extension (not recovered historical source code)",
        "random_seed": seed,
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "xgboost": xgboost.__version__,
            "matplotlib": matplotlib.__version__,
        },
        "dataset": {
            "path": str(dataset_path).replace("\\", "/"),
            "rows": int(df.shape[0]),
            "total_columns": int(df.shape[1]),
            "num_features": len(feature_cols),
            "excluded_columns": list(METADATA_COLS),
            "num_recordings": int(df["filename"].nunique()),
            "class_distribution": class_distribution,
            "constant_features": constant_features,
        },
        "evaluations": {
            "group_kfold": evaluate_splitter(
                "GroupKFold", gkf_splits, X, y, groups, class_names, models, grouped=True
            ),
            "stratified_group_kfold": evaluate_splitter(
                "StratifiedGroupKFold", sgkf_splits, X, y, groups, class_names, models, grouped=True
            ),
            "stratified_kfold_leakage_check": evaluate_splitter(
                "StratifiedKFold (Leakage Check)", skf_splits, X, y, groups, class_names, models, grouped=False
            ),
        },
    }

    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "evaluation_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8", newline="\n"
    )
    (results_dir / "evaluation_summary.md").write_text(
        render_markdown_summary(summary), encoding="utf-8", newline="\n"
    )
    save_plots(summary, results_dir)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run reproducible ML evaluation on the recovered RF-Sense 760x159 feature CSV."
    )
    parser.add_argument("--data", type=Path, default=DEFAULT_DATASET, help="Path to recovered CSV dataset")
    parser.add_argument("--out", type=Path, default=DEFAULT_RESULTS_DIR, help="Directory for evaluation outputs")
    parser.add_argument("--seed", type=int, default=RANDOM_SEED, help="Fixed random seed")
    args = parser.parse_args()

    summary = run_evaluation(args.data, args.out, seed=args.seed)
    print(f"Saved results to: {args.out}")
    for key, label in [
        ("group_kfold", "GroupKFold (5-fold)"),
        ("stratified_group_kfold", "StratifiedGroupKFold (5-fold)"),
        ("stratified_kfold_leakage_check", "StratifiedKFold (LEAKAGE CHECK)"),
    ]:
        print(f"\n=== {label} ===")
        for mname, m in summary["evaluations"][key]["models"].items():
            print(
                f"  {mname:26s} | acc={m['mean_accuracy']*100:6.2f}% ± {m['std_accuracy']*100:5.2f}% "
                f"| macro_f1={m['mean_macro_f1']:.4f}"
            )


if __name__ == "__main__":
    main()
