import os
import json
import math
import torch
import numpy as np
import pandas as pd
from torch.utils.data import DataLoader, TensorDataset
from opacus import PrivacyEngine
from sklearn.metrics import f1_score
from datetime import datetime
import flwr as fl

from model import DiagnosticMLP, get_parameters, set_parameters, DISEASE_CONFIG

LOG_DIR = os.path.join(os.path.dirname(__file__), "logs")
os.makedirs(LOG_DIR, exist_ok=True)
LOG_PATH = os.path.join(LOG_DIR, "training_log.jsonl")
DATA_DIR = os.path.join(os.path.dirname(__file__), "data")

EPOCHS_PER_ROUND   = 1
BATCH_SIZE         = 16      # BUG FIX: was 2. Tiny batches cause Opacus to add excessive noise.
LR                 = 5e-4
TARGET_EPSILON     = 8.0
TARGET_DELTA       = 1e-5
MAX_GRAD_NORM      = 1.0
DEFAULT_NUM_ROUNDS = 10


def load_hospital_data(hospital_id: int, disease: str, split: str = "train"):
    if split not in {"train", "val"}:
        raise ValueError("split must be 'train' or 'val'")

    if split == "train":
        path = os.path.join(DATA_DIR, f"hospital_{hospital_id}_{disease}_train.csv")
        if not os.path.exists(path):
            path = os.path.join(DATA_DIR, f"hospital_{hospital_id}_{disease}.csv")
    else:
        path = os.path.join(DATA_DIR, f"hospital_{hospital_id}_{disease}_val.csv")
        if not os.path.exists(path):
            fallback = os.path.join(DATA_DIR, f"hospital_{hospital_id}_{disease}_train.csv")
            if os.path.exists(fallback):
                print(
                    f"WARNING: validation file not found for hospital_{hospital_id}_{disease}. "
                    "Falling back to training data for evaluation. Run data_prep.py to generate splits."
                )
                path = fallback
            else:
                path = os.path.join(DATA_DIR, f"hospital_{hospital_id}_{disease}.csv")

    df = pd.read_csv(path)
    X = df.drop("label", axis=1).values.astype(np.float32)
    y = df["label"].values.astype(np.int64)
    dataset = TensorDataset(torch.tensor(X), torch.tensor(y))
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, drop_last=False)
    return loader, len(dataset)


def log_round(hospital_id, disease, round_num, train_accuracy, train_f1,
              val_accuracy, val_f1, epsilon):
    entry = {
        "round":          round_num,
        "hospital_id":    hospital_id,
        "disease":        disease,
        "train_accuracy": round(train_accuracy, 4),
        "train_f1":       round(train_f1, 4),
        "val_accuracy":   round(val_accuracy, 4),
        "val_f1":         round(val_f1, 4),
        "epsilon":        round(epsilon, 4),
        "timestamp":      datetime.utcnow().isoformat(),
    }
    with open(LOG_PATH, "a") as f:
        f.write(json.dumps(entry) + "\n")


def evaluate_loader(model, loader, device):
    """Evaluate model on a DataLoader; returns (accuracy, weighted-F1)."""
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for X_batch, y_batch in loader:
            preds = model(X_batch.to(device)).argmax(dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(y_batch.numpy())
    acc = np.mean(np.array(all_preds) == np.array(all_labels))
    f1  = f1_score(all_labels, all_preds, average="weighted", zero_division=0)
    return acc, f1


def train_one_epoch(model, optimizer, loader, device):
    model.train()
    criterion = torch.nn.CrossEntropyLoss()
    for X_batch, y_batch in loader:
        X_batch, y_batch = X_batch.to(device), y_batch.to(device)
        optimizer.zero_grad()
        loss = criterion(model(X_batch), y_batch)
        loss.backward()
        optimizer.step()


# ── BUG FIX: removed the dead duplicate `evaluate` function that was
#    identical to evaluate_loader but never called. ──────────────────


class HospitalClient(fl.client.NumPyClient):
    def __init__(
        self,
        hospital_id:    int,
        disease:        str,
        num_rounds:     int   = DEFAULT_NUM_ROUNDS,
        target_epsilon: float = TARGET_EPSILON,   # ← new param for privacy sweep
    ):
        self.hospital_id    = hospital_id
        self.disease        = disease
        self.num_rounds     = num_rounds
        self.target_epsilon = target_epsilon
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        cfg = DISEASE_CONFIG[disease]
        self.model = DiagnosticMLP(cfg["input_dim"], cfg["num_classes"]).to(self.device)

        self.train_loader, self.n_train = load_hospital_data(hospital_id, disease, split="train")
        self.val_loader,   self.n_val   = load_hospital_data(hospital_id, disease, split="val")
        self.n_samples = self.n_train

        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=LR)

        if math.isinf(target_epsilon):
            # ε = ∞ → no differential privacy; plain training
            self.privacy_engine = None
        else:
            total_local_epochs = self.num_rounds * EPOCHS_PER_ROUND
            self.privacy_engine = PrivacyEngine(accountant="rdp", secure_mode=False)
            self.model, self.optimizer, self.train_loader = (
                self.privacy_engine.make_private_with_epsilon(
                    module=self.model,
                    optimizer=self.optimizer,
                    data_loader=self.train_loader,
                    target_epsilon=target_epsilon,
                    target_delta=TARGET_DELTA,
                    epochs=total_local_epochs,
                    max_grad_norm=MAX_GRAD_NORM,
                )
            )

        self.current_round = 0

    def get_parameters(self, config):
        return get_parameters(self.model)

    def fit(self, parameters, config):
        self.current_round = int(config.get("server_round", self.current_round + 1))
        set_parameters(self.model, parameters)

        train_one_epoch(self.model, self.optimizer, self.train_loader, self.device)

        if self.privacy_engine is not None:
            epsilon = self.privacy_engine.get_epsilon(delta=TARGET_DELTA)
        else:
            epsilon = float("inf")

        train_acc, train_f1 = evaluate_loader(self.model, self.train_loader, self.device)
        val_acc,   val_f1   = evaluate_loader(self.model, self.val_loader,   self.device)

        log_round(
            self.hospital_id, self.disease, self.current_round,
            train_acc, train_f1, val_acc, val_f1, epsilon,
        )
        eps_str = f"{epsilon:.3f}" if not math.isinf(epsilon) else "∞"
        print(
            f"  [Hospital {self.hospital_id} | {self.disease}] "
            f"Round {self.current_round} — "
            f"Train Acc: {train_acc:.3f}  Train F1: {train_f1:.3f}  "
            f"Val Acc: {val_acc:.3f}  Val F1: {val_f1:.3f}  ε: {eps_str}"
        )

        return get_parameters(self.model), self.n_samples, {
            "epsilon":        float(epsilon) if not math.isinf(epsilon) else 9999.0,
            "train_accuracy": float(train_acc),
            "train_f1":       float(train_f1),
            "val_accuracy":   float(val_acc),
            "val_f1":         float(val_f1),
        }

    def evaluate(self, parameters, config):
        set_parameters(self.model, parameters)
        acc, f1 = evaluate_loader(self.model, self.val_loader, self.device)
        return float(1 - acc), self.n_samples, {"accuracy": float(acc), "f1": float(f1)}