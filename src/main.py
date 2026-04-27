import os
import flwr as fl
from client import HospitalClient
from server import get_strategy

NUM_CLIENTS = 4
NUM_ROUNDS  = 10
DISEASES    = ["uti", "diabetes", "heart"]

LOG_DIR = os.path.join(os.path.dirname(__file__), "logs")
os.makedirs(LOG_DIR, exist_ok=True)


def make_client_fn(disease: str):
    def client_fn(cid: str):
        hospital_id = int(cid)
        return HospitalClient(hospital_id, disease, num_rounds=NUM_ROUNDS)
    return client_fn


if __name__ == "__main__":
    for disease in DISEASES:
        print(f"\n{'='*50}")
        print(f"  Running FL for: {disease.upper()}")
        print(f"{'='*50}")
        fl.simulation.start_simulation(
            client_fn=make_client_fn(disease),
            num_clients=NUM_CLIENTS,
            config=fl.server.ServerConfig(num_rounds=NUM_ROUNDS),
            strategy=get_strategy(num_clients=NUM_CLIENTS, disease=disease),  # ← disease passed here
            client_resources={"num_cpus": 1},
        )
    print("\n✓ Training complete. Global checkpoints saved to models/")
    print("  Run:  python inference.py --disease diabetes  to test inference.")