"""
centralized_baseline.py
Trains a standard MLP on pooled data (no federated learning, no differential privacy)
to establish the upper-bound baseline for performance.
"""

import os
import torch
import torch.nn as nn
import pandas as pd
import numpy as np
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import f1_score

from model import DiagnosticMLP, DISEASE_CONFIG

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
NUM_CLIENTS = 4
EPOCHS = 10
LR = 5e-4
BATCH_SIZE = 16

def load_pooled_data(disease: str, split: str):
    all_X, all_y = [], []
    for cid in range(NUM_CLIENTS):
        path = os.path.join(DATA_DIR, f"hospital_{cid}_{disease}_{split}.csv")
        if os.path.exists(path):
            df = pd.read_csv(path)
            all_X.append(df.drop("label", axis=1).values.astype(np.float32))
            all_y.append(df["label"].values.astype(np.int64))
    
    if not all_X:
        raise FileNotFoundError(f"No {split} data found for {disease}.")
        
    X = np.concatenate(all_X)
    y = np.concatenate(all_y)
    dataset = TensorDataset(torch.tensor(X), torch.tensor(y))
    return DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=(split=="train"))

def train_centralized(disease: str):
    print(f"\n--- Training Centralized Baseline: {disease.upper()} ---")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = DISEASE_CONFIG[disease]
    
    model = DiagnosticMLP(cfg["input_dim"], cfg["num_classes"]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    criterion = nn.CrossEntropyLoss()
    
    train_loader = load_pooled_data(disease, "train")
    val_loader = load_pooled_data(disease, "val")
    
    for epoch in range(1, EPOCHS + 1):
        model.train()
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            optimizer.zero_grad()
            loss = criterion(model(X_batch), y_batch)
            loss.backward()
            optimizer.step()
            
        # Evaluation
        model.eval()
        all_preds, all_labels = [], []
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                preds = model(X_batch.to(device)).argmax(dim=1).cpu().numpy()
                all_preds.extend(preds)
                all_labels.extend(y_batch.numpy())
                
        acc = np.mean(np.array(all_preds) == np.array(all_labels))
        f1 = f1_score(all_labels, all_preds, average="weighted", zero_division=0)
        
        print(f"Epoch {epoch:02d} | Val Acc: {acc:.4f} | Val F1: {f1:.4f}")
        
    print(f"✓ Baseline for {disease.upper()} -> FINAL ACC: {acc:.4f}")
    return acc, f1

if __name__ == "__main__":
    for d in DISEASE_CONFIG.keys():
        train_centralized(d)