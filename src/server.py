import os
import torch
import numpy as np
import flwr as fl
from flwr.common import parameters_to_ndarrays
from typing import List, Tuple, Optional, Union
from flwr.common import FitRes, Parameters, Scalar
from flwr.server.client_proxy import ClientProxy

from model import DiagnosticMLP, set_parameters, DISEASE_CONFIG

ANOMALY_NORM_THRESHOLD = 500.0   # tune based on your model size
MODEL_DIR = os.path.join(os.path.dirname(__file__), "models")
os.makedirs(MODEL_DIR, exist_ok=True)


class FedMedStrategy(fl.server.strategy.FedAvg):
    """
    FedAvg with two additions:
      1. Anomaly filtering — weight updates with suspiciously large L2 norm are
         dropped before aggregation (basic defence against model-poisoning).
      2. Global model checkpointing — after every successful aggregation the
         server saves the merged weights to  models/global_{disease}_round{N}.pt
         so you end up with real .pt files you can load for inference.
    """

    def __init__(self, disease: str, **kwargs):
        super().__init__(**kwargs)
        self.disease = disease

    def aggregate_fit(
        self,
        server_round: int,
        results: List[Tuple[ClientProxy, FitRes]],
        failures: List[Union[Tuple[ClientProxy, FitRes], BaseException]],
    ) -> Tuple[Optional[Parameters], dict]:

        # ── 1. Anomaly filtering ──────────────────────────────────────────────
        clean_results = []
        for client, fit_res in results:
            weights = parameters_to_ndarrays(fit_res.parameters)
            total_norm = sum(np.linalg.norm(w) for w in weights)
            if total_norm < ANOMALY_NORM_THRESHOLD:
                clean_results.append((client, fit_res))
            else:
                print(
                    f"  [Server | {self.disease}] Round {server_round}: "
                    f"anomalous update filtered (norm={total_norm:.1f})"
                )

        if not clean_results:
            print(
                f"  [Server | {self.disease}] Round {server_round}: "
                "all updates filtered, skipping aggregation."
            )
            return None, {}

        print(
            f"  [Server | {self.disease}] Round {server_round}: "
            f"aggregating {len(clean_results)}/{len(results)} updates"
        )

        # ── 2. FedAvg aggregation (from parent class) ─────────────────────────
        aggregated_params, metrics = super().aggregate_fit(
            server_round, clean_results, failures
        )

        # ── 3. Save global checkpoint ─────────────────────────────────────────
        if aggregated_params is not None:
            cfg   = DISEASE_CONFIG[self.disease]
            model = DiagnosticMLP(cfg["input_dim"], cfg["num_classes"])
            weights = parameters_to_ndarrays(aggregated_params)
            set_parameters(model, weights)

            ckpt_path = os.path.join(
                MODEL_DIR, f"global_{self.disease}_round{server_round:02d}.pt"
            )
            torch.save(
                {
                    "round":      server_round,
                    "disease":    self.disease,
                    "state_dict": model.state_dict(),
                    "input_dim":  cfg["input_dim"],
                    "num_classes": cfg["num_classes"],
                },
                ckpt_path,
            )
            print(f"  [Server | {self.disease}] Saved checkpoint → {ckpt_path}")

        return aggregated_params, metrics


def fit_config(server_round: int) -> dict:
    return {"server_round": server_round}


def get_strategy(num_clients: int = 4, disease: str = "uti") -> FedMedStrategy:
    return FedMedStrategy(
        disease=disease,
        fraction_fit=1.0,
        fraction_evaluate=1.0,
        min_fit_clients=num_clients,
        min_evaluate_clients=num_clients,
        min_available_clients=num_clients,
        on_fit_config_fn=fit_config,
    )