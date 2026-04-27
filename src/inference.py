"""
inference.py — Run inference on a saved FedMed global model checkpoint.

Usage examples
--------------
# Interactive mode (prompts for each feature):
    python inference.py --disease diabetes

# Pass features directly as a comma-separated list:
    python inference.py --disease diabetes --features 6,148,72,35,0,33.6,0.627,50

# Point to a specific round checkpoint (default: latest):
    python inference.py --disease heart --round 10

# Run on a whole CSV file and print predictions:
    python inference.py --disease uti --csv data/hospital_0_uti.csv --csv-scaled
"""

import os
import sys
import glob
import pickle
import argparse
import numpy as np
import torch
import torch.nn.functional as F

# ── Path setup: works whether you run from src/ or the project root ───────────
SRC_DIR   = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(SRC_DIR, "models")
DATA_DIR  = os.path.join(SRC_DIR, "data")

sys.path.insert(0, SRC_DIR)
from model import DiagnosticMLP, DISEASE_CONFIG


# ── Feature metadata (for interactive prompts) ────────────────────────────────
FEATURE_NAMES = {
    "uti": [
        "Temperature (°C, e.g. 37.5)",
        "Nausea (0=no, 1=yes)",
        "Lumbar pain (0=no, 1=yes)",
        "Urine pushing sensation (0=no, 1=yes)",
        "Micturition pains (0=no, 1=yes)",
        "Burning of urethra (0=no, 1=yes)",
    ],
    "diabetes": [
        "Pregnancies (count)",
        "Glucose (mg/dL)",
        "Blood Pressure (mmHg)",
        "Skin Thickness (mm)",
        "Insulin (μU/mL)",
        "BMI (kg/m²)",
        "Diabetes Pedigree Function",
        "Age (years)",
    ],
    "heart": [
        "Age (years)",
        "Sex (0=female, 1=male)",
        "Chest pain type (0-3)",
        "Resting blood pressure (mmHg)",
        "Serum cholesterol (mg/dL)",
        "Fasting blood sugar >120 mg/dL (0/1)",
        "Resting ECG result (0-2)",
        "Max heart rate achieved",
        "Exercise-induced angina (0/1)",
        "ST depression (oldpeak)",
        "Slope of peak exercise ST (0-2)",
        "Number of major vessels (0-3)",
        "Thalassemia (3=normal, 6=fixed defect, 7=reversible)",
    ],
}

CLASS_LABELS = {
    "uti":      {0: "No UTI", 1: "UTI Detected"},
    "diabetes": {0: "No Diabetes", 1: "Diabetes Detected"},
    "heart":    {0: "No Heart Disease", 1: "Heart Disease Detected"},
}


def find_checkpoint(disease: str, round_num: int | None = None) -> str:
    """Return path to the requested checkpoint, defaulting to the latest round."""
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
    return matches[-1]   # latest round


def load_model(ckpt_path: str) -> tuple[DiagnosticMLP, dict]:
    """Load a DiagnosticMLP from a checkpoint dict."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = DiagnosticMLP(ckpt["input_dim"], ckpt["num_classes"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt


def load_scaler(disease: str):
    """Load the StandardScaler saved by data_prep.py (if it exists)."""
    path = os.path.join(DATA_DIR, f"scaler_{disease}.pkl")
    if os.path.exists(path):
        with open(path, "rb") as f:
            return pickle.load(f)
    return None


def predict(model: DiagnosticMLP, X: np.ndarray, scaler=None) -> tuple[np.ndarray, np.ndarray]:
    """
    Run inference.
    X: shape (N, input_dim), raw (unscaled) feature values.
    Returns (predicted_classes, probabilities).
    """
    if scaler is not None:
        X = scaler.transform(X.astype(np.float32))
    tensor = torch.tensor(X.astype(np.float32))
    with torch.no_grad():
        logits = model(tensor)
        probs  = F.softmax(logits, dim=1).numpy()
        preds  = probs.argmax(axis=1)
    return preds, probs


def prompt_features(disease: str) -> np.ndarray:
    """Interactively prompt the user for each feature."""
    names = FEATURE_NAMES[disease]
    print(f"\nEnter patient features for {disease.upper()} ({len(names)} values):")
    values = []
    for i, name in enumerate(names, 1):
        while True:
            try:
                val = float(input(f"  [{i}/{len(names)}] {name}: ").strip())
                values.append(val)
                break
            except ValueError:
                print("    → Please enter a numeric value.")
    return np.array([values], dtype=np.float32)


def run_csv(model, scaler, disease: str, csv_path: str, csv_scaled: bool):
    """Run inference on a whole CSV file and print a summary."""
    import pandas as pd
    df = pd.read_csv(csv_path)
    has_labels = "label" in df.columns
    X = df.drop("label", axis=1).values if has_labels else df.values
    y_true = df["label"].values if has_labels else None

    if scaler is not None and not csv_scaled:
        preds, probs = predict(model, X, scaler)
    else:
        preds, probs = predict(model, X, scaler=None)
    labels = CLASS_LABELS[disease]

    print(f"\nResults for {csv_path}  ({len(X)} rows)\n")
    print(f"{'Row':<5} {'Prediction':<25} {'Prob(class 0)':<15} {'Prob(class 1)':<15}"
          + ("  True Label" if has_labels else ""))
    print("─" * (70 + (12 if has_labels else 0)))
    for i, (pred, prob) in enumerate(zip(preds, probs)):
        true_str = f"  {labels[int(y_true[i])]}" if has_labels else ""
        print(
            f"{i:<5} {labels[pred]:<25} {prob[0]:<15.4f} {prob[1]:<15.4f}{true_str}"
        )

    if has_labels:
        correct = (preds == y_true).sum()
        print(f"\nAccuracy: {correct}/{len(X)} = {correct/len(X):.1%}")


def print_single_result(pred: int, prob: np.ndarray, disease: str):
    label = CLASS_LABELS[disease]
    confidence = prob[pred] * 100
    print("\n" + "═" * 45)
    print(f"  Disease:    {disease.upper()}")
    print(f"  Prediction: {label[pred]}")
    print(f"  Confidence: {confidence:.1f}%")
    print(f"  P(class 0 — {label[0]}): {prob[0]:.4f}")
    print(f"  P(class 1 — {label[1]}): {prob[1]:.4f}")
    print("═" * 45)


def main():
    parser = argparse.ArgumentParser(
        description="FedMed Inference — run a saved global federated model."
    )
    parser.add_argument(
        "--disease", required=True, choices=list(DISEASE_CONFIG.keys()),
        help="Which disease model to load (uti / diabetes / heart)."
    )
    parser.add_argument(
        "--round", type=int, default=None,
        help="Which training round checkpoint to use (default: latest)."
    )
    parser.add_argument(
        "--features", type=str, default=None,
        help="Comma-separated raw feature values, e.g. --features 6,148,72,35,0,33.6,0.627,50"
    )
    parser.add_argument(
        "--csv", type=str, default=None,
        help="Path to a CSV file (same format as data/hospital_N_DISEASE.csv) for batch inference."
    )
    parser.add_argument(
        "--csv-scaled", action="store_true",
        help=(
            "Treat the CSV feature values as already scaled. "
            "Use this for CSV files generated by src/data_prep.py."
        ),
    )
    args = parser.parse_args()

    # ── Load model ────────────────────────────────────────────────────────────
    ckpt_path = find_checkpoint(args.disease, args.round)
    model, ckpt = load_model(ckpt_path)
    scaler = load_scaler(args.disease)

    print(f"\n✓ Loaded: {os.path.basename(ckpt_path)}")
    print(f"  Disease: {ckpt['disease'].upper()}  |  "
          f"Round: {ckpt['round']}  |  "
          f"Input dim: {ckpt['input_dim']}  |  "
          f"Scaler: {'yes' if scaler else 'not found (raw features will be used as-is)'}")

    # ── Batch CSV mode ────────────────────────────────────────────────────────
    if args.csv:
        run_csv(model, scaler, args.disease, args.csv, args.csv_scaled)
        return

    # ── Direct features mode ──────────────────────────────────────────────────
    if args.features:
        values = [float(v.strip()) for v in args.features.split(",")]
        expected = DISEASE_CONFIG[args.disease]["input_dim"]
        if len(values) != expected:
            print(f"ERROR: {args.disease} expects {expected} features, got {len(values)}.")
            sys.exit(1)
        X = np.array([values], dtype=np.float32)
        preds, probs = predict(model, X, scaler)
        print_single_result(preds[0], probs[0], args.disease)
        return

    # ── Interactive mode ──────────────────────────────────────────────────────
    while True:
        X = prompt_features(args.disease)
        preds, probs = predict(model, X, scaler)
        print_single_result(preds[0], probs[0], args.disease)
        again = input("\nRun another prediction? [y/N]: ").strip().lower()
        if again != "y":
            break


if __name__ == "__main__":
    main()