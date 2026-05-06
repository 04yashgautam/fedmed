"""
evaluate.py — Generate a proper evaluation report for saved FedMed global model checkpoints.

Produces: classification_report, confusion matrix, ROC curve, ROC-AUC score.
Results are saved to reports/ as JSON + PNG.

Usage
-----
    python evaluate.py --disease diabetes
    python evaluate.py --disease heart --round 10
    python evaluate.py --all                        # evaluate all three diseases
    python evaluate.py --all --save-report          # also save plots + JSON to reports/
"""

import os
import sys
import glob
import json
import pickle
import argparse
from typing import Any, Dict

import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
    average_precision_score,
)

SRC_DIR    = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR  = os.path.join(SRC_DIR, "models")
DATA_DIR   = os.path.join(SRC_DIR, "data")
REPORT_DIR = os.path.join(SRC_DIR, "reports")
os.makedirs(REPORT_DIR, exist_ok=True)

sys.path.insert(0, SRC_DIR)
from model import DiagnosticMLP, DISEASE_CONFIG

NUM_CLIENTS = 4

CLASS_LABELS = {
    "uti":      {0: "No UTI",           1: "UTI Detected"},
    "diabetes": {0: "No Diabetes",      1: "Diabetes Detected"},
    "heart":    {0: "No Heart Disease", 1: "Heart Disease Detected"},
}


# ── Helpers ────────────────────────────────────────────────────────────────────

def find_checkpoint(disease: str, round_num: int | None = None) -> str:
    pattern = os.path.join(MODEL_DIR, f"global_{disease}_round*.pt")
    matches = sorted(glob.glob(pattern))
    if not matches:
        raise FileNotFoundError(
            f"No checkpoints found for '{disease}' in {MODEL_DIR}.\n"
            "Run  python main.py  first to train and save models."
        )
    if round_num is not None:
        target = os.path.join(MODEL_DIR, f"global_{disease}_round{round_num:02d}.pt")
        if not os.path.exists(target):
            raise FileNotFoundError(f"Checkpoint not found: {target}")
        return target
    return matches[-1]


def load_checkpoint(disease: str, round_num: int | None = None):
    ckpt_path = find_checkpoint(disease, round_num)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = DiagnosticMLP(ckpt["input_dim"], ckpt["num_classes"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt, ckpt_path


def load_pooled_val_data(disease: str):
    """
    Pool validation data from all hospitals.
    Falls back to train CSV if no val CSV exists (with a warning).
    The CSVs from data_prep.py are already scaled — no scaler needed here.
    """
    all_X, all_y = [], []
    for cid in range(NUM_CLIENTS):
        val_path   = os.path.join(DATA_DIR, f"hospital_{cid}_{disease}_val.csv")
        train_path = os.path.join(DATA_DIR, f"hospital_{cid}_{disease}_train.csv")
        if os.path.exists(val_path):
            path = val_path
        elif os.path.exists(train_path):
            print(f"  [evaluate] WARNING: no val file for hospital {cid} {disease}, "
                  "using train data instead. Run data_prep.py to generate hold-out splits.")
            path = train_path
        else:
            print(f"  [evaluate] WARNING: no data found for hospital {cid} {disease}, skipping.")
            continue
        df = pd.read_csv(path)
        X  = df.drop("label", axis=1).values.astype(np.float32)
        y  = df["label"].values.astype(int)
        all_X.append(X)
        all_y.append(y)
    if not all_X:
        raise FileNotFoundError(
            f"No data files found for disease '{disease}'. Run data_prep.py first."
        )
    return np.concatenate(all_X), np.concatenate(all_y)


# ── Core evaluation ────────────────────────────────────────────────────────────

def evaluate_disease(
    disease:     str,
    round_num:   int | None = None,
    save_report: bool       = False,
    verbose:     bool       = True,
) -> dict:
    model, ckpt, ckpt_path = load_checkpoint(disease, round_num)
    X, y_true = load_pooled_val_data(disease)

    # The data CSVs are already scaled by data_prep.py — run inference directly.
    tensor = torch.tensor(X.astype(np.float32))
    with torch.no_grad():
        logits = model(tensor)
        probs  = torch.softmax(logits, dim=1).numpy()
        preds  = probs.argmax(axis=1)

    report_dict: Dict[str, Any] = classification_report(y_true, preds, output_dict=True, zero_division=0)  # type: ignore
    report_str  = classification_report(y_true, preds, zero_division=0,
                                        target_names=list(CLASS_LABELS[disease].values()))
    cm          = confusion_matrix(y_true, preds)

    try:
        auc = roc_auc_score(y_true, probs[:, 1])
    except ValueError:
        auc = float("nan")

    try:
        ap = average_precision_score(y_true, probs[:, 1])
    except ValueError:
        ap = float("nan")

    if verbose:
        bar = "═" * 58
        print(f"\n{bar}")
        print(f"  Disease    : {disease.upper()}")
        print(f"  Checkpoint : {os.path.basename(ckpt_path)}")
        print(f"  Eval split : {len(y_true)} pooled val samples  "
              f"(pos={y_true.sum()}  neg={(y_true == 0).sum()})")
        print(f"  ROC-AUC    : {auc:.4f}")
        print(f"  Avg Prec   : {ap:.4f}")
        print(f"\n{report_str}")
        print("  Confusion Matrix (rows=true, cols=predicted):")
        labels = list(CLASS_LABELS[disease].values())
        col_w  = max(len(l) for l in labels) + 2
        header = "  " + " " * 14 + "  ".join(f"{l:^{col_w}}" for l in labels)
        print(header)
        for i, row_label in enumerate(labels):
            row_str = "  ".join(f"{cm[i, j]:^{col_w}d}" for j in range(len(labels)))
            print(f"  {row_label:<14}{row_str}")
        print(bar)

    result = {
        "disease":              disease,
        "round":                ckpt["round"],
        "checkpoint":           os.path.basename(ckpt_path),
        "n_samples":            int(len(y_true)),
        "n_positive":           int(y_true.sum()),
        "n_negative":           int((y_true == 0).sum()),
        "accuracy":             float(report_dict["accuracy"]),
        "f1_weighted":          float(report_dict["weighted avg"]["f1-score"]),
        "precision_weighted":   float(report_dict["weighted avg"]["precision"]),
        "recall_weighted":      float(report_dict["weighted avg"]["recall"]),
        "roc_auc":              float(auc)  if not np.isnan(auc) else None,
        "average_precision":    float(ap)   if not np.isnan(ap)  else None,
        "confusion_matrix":     cm.tolist(),
        "classification_report": report_dict,
    }

    if save_report:
        _save_report(result, disease, y_true, probs, preds, ckpt["round"])

    return result


def _save_report(result, disease, y_true, probs, preds, round_num):
    """Save JSON + 2-panel plot (confusion matrix + ROC curve) to reports/."""
    # JSON
    report_path = os.path.join(REPORT_DIR, f"eval_{disease}_round{round_num:02d}.json")
    with open(report_path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"  Saved report → {report_path}")

    # Plot
    labels = list(CLASS_LABELS[disease].values())
    cm     = np.array(result["confusion_matrix"])
    auc    = result["roc_auc"]

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.patch.set_facecolor("#0a0f1a")

    # ── Panel 1: Confusion matrix ──────────────────────────────────────────
    ax = axes[0]
    ax.set_facecolor("#0f1929")
    im = ax.imshow(cm, cmap="Blues", vmin=0)
    ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, color="#94a3b8", fontsize=9)
    ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels, color="#94a3b8", fontsize=9, rotation=45)
    ax.set_xlabel("Predicted", color="#94a3b8")
    ax.set_ylabel("True Label", color="#94a3b8")
    ax.set_title(f"{disease.upper()} — Confusion Matrix", color="white", fontsize=12, pad=10)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]),
                    ha="center", va="center", color="white", fontsize=16, fontweight="bold")
    plt.colorbar(im, ax=ax, fraction=0.046)
    ax.tick_params(colors="#94a3b8")

    # ── Panel 2: ROC curve ─────────────────────────────────────────────────
    ax2 = axes[1]
    ax2.set_facecolor("#0f1929")
    try:
        fpr, tpr, _ = roc_curve(y_true, probs[:, 1])
        ax2.plot(fpr, tpr, color="#38bdf8", lw=2.5,
                 label=f"ROC (AUC = {auc:.3f})")
    except Exception:
        ax2.text(0.5, 0.5, "AUC unavailable", color="#94a3b8",
                 ha="center", transform=ax2.transAxes)
    ax2.plot([0, 1], [0, 1], "--", color="#475569", lw=1)
    ax2.set_xlim([-0.02, 1.02]); ax2.set_ylim([-0.02, 1.05])
    ax2.set_xlabel("False Positive Rate", color="#94a3b8")
    ax2.set_ylabel("True Positive Rate", color="#94a3b8")
    ax2.set_title(f"{disease.upper()} — ROC Curve", color="white", fontsize=12, pad=10)
    ax2.legend(facecolor="#0f1929", labelcolor="white", fontsize=10)
    ax2.tick_params(colors="#94a3b8")
    ax2.grid(True, color="#1e293b", alpha=0.5)
    for spine in ax2.spines.values(): spine.set_color("#1e293b")

    # ── Panel 3: Precision-Recall curve ───────────────────────────────────
    ax3 = axes[2]
    ax3.set_facecolor("#0f1929")
    try:
        prec, rec, _ = precision_recall_curve(y_true, probs[:, 1])
        ap_val = result["average_precision"]
        ax3.plot(rec, prec, color="#a78bfa", lw=2.5,
                 label=f"PR (AP = {ap_val:.3f})")
        # Baseline (random classifier)
        baseline = y_true.mean()
        ax3.axhline(baseline, color="#475569", lw=1, ls="--",
                    label=f"Baseline ({baseline:.2f})")
    except Exception:
        ax3.text(0.5, 0.5, "PR unavailable", color="#94a3b8",
                 ha="center", transform=ax3.transAxes)
    ax3.set_xlim([-0.02, 1.02]); ax3.set_ylim([-0.02, 1.05])
    ax3.set_xlabel("Recall", color="#94a3b8")
    ax3.set_ylabel("Precision", color="#94a3b8")
    ax3.set_title(f"{disease.upper()} — Precision-Recall", color="white", fontsize=12, pad=10)
    ax3.legend(facecolor="#0f1929", labelcolor="white", fontsize=10)
    ax3.tick_params(colors="#94a3b8")
    ax3.grid(True, color="#1e293b", alpha=0.5)
    for spine in ax3.spines.values(): spine.set_color("#1e293b")

    plt.suptitle(
        f"FedMed Evaluation — {disease.upper()}  (round {round_num})",
        color="white", fontsize=13, y=1.02,
    )
    plt.tight_layout()

    plot_path = os.path.join(REPORT_DIR, f"eval_{disease}_round{round_num:02d}.png")
    plt.savefig(plot_path, dpi=150, bbox_inches="tight", facecolor="#0a0f1a")
    plt.close()
    print(f"  Saved plot  → {plot_path}")


# ── Summary table ──────────────────────────────────────────────────────────────

def print_summary(results: list[dict]):
    bar = "═" * 65
    print(f"\n{bar}")
    print("  EVALUATION SUMMARY")
    print(f"  {'Disease':<12} {'Accuracy':>10} {'F1 (wtd)':>10} {'ROC-AUC':>10} {'Avg Prec':>10}")
    print("  " + "─" * 52)
    for r in results:
        auc_str = f"{r['roc_auc']:.4f}" if r["roc_auc"] is not None else "  N/A  "
        ap_str  = f"{r['average_precision']:.4f}" if r["average_precision"] is not None else "  N/A  "
        print(f"  {r['disease']:<12} {r['accuracy']:>10.4f} {r['f1_weighted']:>10.4f} "
              f"{auc_str:>10} {ap_str:>10}")
    print(bar)


# ── CLI ────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="FedMed — Evaluation Report Generator",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python evaluate.py --disease diabetes
  python evaluate.py --all --save-report
  python evaluate.py --disease heart --round 10 --save-report
        """,
    )
    parser.add_argument("--disease", choices=list(DISEASE_CONFIG.keys()), default=None,
                        help="Disease to evaluate.")
    parser.add_argument("--all", action="store_true",
                        help="Evaluate all diseases (uti, diabetes, heart).")
    parser.add_argument("--round", type=int, default=None,
                        help="Checkpoint round to load (default: latest).")
    parser.add_argument("--save-report", action="store_true",
                        help="Save JSON + plots to reports/.")
    args = parser.parse_args()

    if not args.all and not args.disease:
        parser.error("Specify --disease <name> or --all")

    diseases = list(DISEASE_CONFIG.keys()) if args.all else [args.disease]

    results = []
    for disease in diseases:
        try:
            r = evaluate_disease(disease, args.round, args.save_report)
            results.append(r)
        except FileNotFoundError as e:
            print(f"\n  SKIP {disease.upper()}: {e}")

    if len(results) > 1:
        print_summary(results)

    if args.save_report and results:
        summary_path = os.path.join(REPORT_DIR, "eval_summary.json")
        with open(summary_path, "w") as f:
            json.dump(results, f, indent=2)
        print(f"\n  Summary JSON saved → {summary_path}")


if __name__ == "__main__":
    main()