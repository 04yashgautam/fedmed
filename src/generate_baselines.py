import os
import json
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from torch.utils.data import DataLoader, TensorDataset
from model import DiagnosticMLP, DISEASE_CONFIG

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
REPORT_DIR = os.path.join(os.path.dirname(__file__), "reports")
os.makedirs(REPORT_DIR, exist_ok=True)

NUM_CLIENTS = 4
EPOCHS = 10
LR = 5e-4
BATCH_SIZE = 16

def load_data(paths, is_train=True):
    all_X, all_y = [], []
    for p in paths:
        if os.path.exists(p):
            df = pd.read_csv(p)
            all_X.append(df.drop("label", axis=1).values.astype(np.float32))
            all_y.append(df["label"].values.astype(np.int64))
    if not all_X: return None
    X, y = np.concatenate(all_X), np.concatenate(all_y)
    return DataLoader(TensorDataset(torch.tensor(X), torch.tensor(y)), batch_size=BATCH_SIZE, shuffle=is_train)

def train_and_eval(train_loader, val_loader, disease):
    if not train_loader or not val_loader: return 0.0
    cfg = DISEASE_CONFIG[disease]
    model = DiagnosticMLP(cfg["input_dim"], cfg["num_classes"])
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    criterion = nn.CrossEntropyLoss()
    
    for _ in range(EPOCHS):
        model.train()
        for X_batch, y_batch in train_loader:
            optimizer.zero_grad()
            criterion(model(X_batch), y_batch).backward()
            optimizer.step()
            
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for X_batch, y_batch in val_loader:
            preds = model(X_batch).argmax(dim=1)
            correct += (preds == y_batch).sum().item()
            total += len(y_batch)
    return float(correct / total) if total > 0 else 0.0

def run_all_baselines():
    print("\n[1/3] Generating Local & Centralized Baselines for Dashboard...")
    results = {}
    for disease in DISEASE_CONFIG.keys():
        results[disease] = {"local": {}, "centralized": 0.0}
        
        # Local Only
        for cid in range(NUM_CLIENTS):
            train_p = [os.path.join(DATA_DIR, f"hospital_{cid}_{disease}_train.csv")]
            val_p = [os.path.join(DATA_DIR, f"hospital_{cid}_{disease}_val.csv")]
            acc = train_and_eval(load_data(train_p, True), load_data(val_p, False), disease)
            results[disease]["local"][f"H{cid}"] = round(acc, 4)
            
        # Centralized Upper Bound
        all_train = [os.path.join(DATA_DIR, f"hospital_{i}_{disease}_train.csv") for i in range(NUM_CLIENTS)]
        all_val = [os.path.join(DATA_DIR, f"hospital_{i}_{disease}_val.csv") for i in range(NUM_CLIENTS)]
        results[disease]["centralized"] = round(train_and_eval(load_data(all_train, True), load_data(all_val, False), disease), 4)

    out_path = os.path.join(REPORT_DIR, "baselines.json")
    with open(out_path, "w") as f:
        json.dump(results, f, indent=4)
    print(f"✓ Baselines saved to {out_path}")