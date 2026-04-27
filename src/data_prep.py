import os
import pickle
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
os.makedirs(DATA_DIR, exist_ok=True)

NUM_CLIENTS = 4
ALPHA = 1.0          # BUG FIX: was 0.5 (too skewed). 1.0 = uniform Dirichlet = fairer splits.
                     # Lower → more heterogeneous. Raise to 2.0+ for nearly IID splits.
MIN_SAMPLES_PER_CLIENT = 10   # raised from 2 — at least 10 samples per client
VALIDATION_FRACTION = 0.2     # local hold-out set fraction for each hospital
SEED = 42


def load_uti_dataset():
    """UCI Acute Inflammations dataset (120 rows, 6 binary+continuous features)."""
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/acute/diagnosis.data"
    last_err = None
    for enc in ("utf-16", "utf-8-sig", "latin1"):
        try:
            df = pd.read_csv(url, sep="\t", header=None, encoding=enc)
            break
        except UnicodeDecodeError as e:
            last_err = e
    else:
        raise last_err

    df.columns = ["temp", "nausea", "lumbar", "urine", "micturition", "burning", "uti", "nephritis"]
    df = df[["temp", "nausea", "lumbar", "urine", "micturition", "burning", "uti"]]
    df["uti"] = (df["uti"].str.strip() == "yes").astype(int)
    df[["nausea", "lumbar", "urine", "micturition", "burning"]] = (
        df[["nausea", "lumbar", "urine", "micturition", "burning"]]
        .apply(lambda col: (col.str.strip() == "yes").astype(int))
    )
    df["temp"] = (
        df["temp"]
        .astype(str)
        .str.strip()
        .str.replace(",", ".", regex=False)
        .astype(float)
    )
    return df


def load_diabetes_dataset():
    """Pima Indians Diabetes dataset (768 rows, 8 features)."""
    url = "https://raw.githubusercontent.com/plotly/datasets/master/diabetes.csv"
    df = pd.read_csv(url)
    df.rename(columns={"Outcome": "label"}, inplace=True)
    return df


def load_heart_dataset():
    """UCI Heart Disease Cleveland dataset (303 rows, 13 features)."""
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data"
    df = pd.read_csv(url, header=None)
    df.columns = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
                  "thalach", "exang", "oldpeak", "slope", "ca", "thal", "label"]
    df.replace("?", np.nan, inplace=True)
    df.dropna(inplace=True)
    df["label"] = (df["label"].astype(int) > 0).astype(int)
    return df


def scale_and_split(df: pd.DataFrame, disease_name: str):
    """Scale features with StandardScaler, save scaler, then split via Dirichlet."""
    X = df.drop("label", axis=1).values.astype(np.float32)
    y = df["label"].values.astype(int)

    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    # ── Save scaler so inference.py can apply the same normalisation ──
    scaler_path = os.path.join(DATA_DIR, f"scaler_{disease_name}.pkl")
    with open(scaler_path, "wb") as f:
        pickle.dump(scaler, f)
    print(f"  Scaler saved → {scaler_path}")

    dirichlet_split(X, y, disease_name)


def dirichlet_split(X: np.ndarray, y: np.ndarray, disease_name: str):
    """
    Partition (X, y) into NUM_CLIENTS shards using a Dirichlet distribution
    over class memberships, then write each shard to a CSV.

    BUG FIXED: the original code had two dead lines at the very end of this
    function that re-initialised class_indices and client_indices AFTER all the
    allocation work was done, silently discarding the splits and writing empty
    (or near-empty) CSVs.  Those lines have been removed.
    """
    class_indices = {c: np.where(y == c)[0] for c in np.unique(y)}
    client_indices = [[] for _ in range(NUM_CLIENTS)]

    # 1) Class-wise Dirichlet allocation
    for cls, indices in class_indices.items():
        np.random.shuffle(indices)
        proportions = np.random.dirichlet([ALPHA] * NUM_CLIENTS)
        splits = (proportions * len(indices)).astype(int)
        splits[-1] = len(indices) - splits[:-1].sum()   # ensure totals match

        start = 0
        for cid, count in enumerate(splits):
            client_indices[cid].extend(indices[start:start + count].tolist())
            start += count

    # 2) Enforce minimum samples by borrowing from the largest donors
    for cid in range(NUM_CLIENTS):
        while len(client_indices[cid]) < MIN_SAMPLES_PER_CLIENT:
            donors = [
                d for d in range(NUM_CLIENTS)
                if d != cid and len(client_indices[d]) > MIN_SAMPLES_PER_CLIENT
            ]
            if not donors:
                break
            donor = max(donors, key=lambda d: len(client_indices[d]))
            client_indices[cid].append(client_indices[donor].pop())

    # ── THE BUG WAS HERE ──────────────────────────────────────────────────────
    # Original code had:
    #     class_indices = {c: np.where(y == c)[0] for c in np.unique(y)}
    #     client_indices = [[] for _ in range(NUM_CLIENTS)]
    # Those two lines wiped all the work above and left client_indices empty,
    # so every CSV was written with 0 rows.  Removed entirely.
    # ─────────────────────────────────────────────────────────────────────────

    # 3) Write CSVs
    feature_cols = [f"f{i}" for i in range(X.shape[1])]
    total_written = 0
    np.random.seed(SEED)

    for cid, indices in enumerate(client_indices):
        if not indices:
            print(f"  WARNING: client {cid} got 0 samples for {disease_name} — check ALPHA/dataset size")
            continue

        if len(indices) > 1:
            np.random.shuffle(indices)
            val_count = max(1, int(np.ceil(len(indices) * VALIDATION_FRACTION)))
            val_count = min(val_count, len(indices) - 1)
            train_idx = indices[val_count:]
            val_idx = indices[:val_count]
        else:
            train_idx = indices
            val_idx = []

        X_train, y_train = X[train_idx], y[train_idx]
        df_train = pd.DataFrame(X_train, columns=feature_cols)
        df_train["label"] = y_train
        train_path = os.path.join(DATA_DIR, f"hospital_{cid}_{disease_name}_train.csv")
        df_train.to_csv(train_path, index=False)

        # Keep the old compatibility file name for training data.
        compat_path = os.path.join(DATA_DIR, f"hospital_{cid}_{disease_name}.csv")
        df_train.to_csv(compat_path, index=False)

        total_written += len(train_idx)
        label_counts = dict(zip(*np.unique(y_train, return_counts=True)))
        print(f"  hospital_{cid}_{disease_name}_train.csv — {len(train_idx)} rows, labels: {label_counts}")

        if val_idx:
            X_val, y_val = X[val_idx], y[val_idx]
            df_val = pd.DataFrame(X_val, columns=feature_cols)
            df_val["label"] = y_val
            val_path = os.path.join(DATA_DIR, f"hospital_{cid}_{disease_name}_val.csv")
            df_val.to_csv(val_path, index=False)
            val_label_counts = dict(zip(*np.unique(y_val, return_counts=True)))
            print(f"  hospital_{cid}_{disease_name}_val.csv — {len(val_idx)} rows, labels: {val_label_counts}")
        else:
            print(f"  hospital_{cid}_{disease_name}_val.csv — 0 rows (too few samples for a separate hold-out split)")

    print(f"  Total training rows written for {disease_name}: {total_written} / {len(y)}")


if __name__ == "__main__":
    np.random.seed(42)

    print("\nLoading UTI dataset...")
    scale_and_split(load_uti_dataset().rename(columns={"uti": "label"}), "uti")

    print("\nLoading Diabetes dataset...")
    scale_and_split(load_diabetes_dataset(), "diabetes")

    print("\nLoading Heart Disease dataset...")
    scale_and_split(load_heart_dataset(), "heart")

    print("\nDone. Check src/data/ for 12 CSV files + 3 scaler .pkl files.")