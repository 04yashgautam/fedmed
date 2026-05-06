import os
import sys
import flwr as fl

# Ensure Python can find local modules when running `uv run src/main.py`
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import generate_baselines
import evaluate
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

def run_federated_learning():
    print("\n[2/3] Starting Federated Learning Pipeline...")
    
    # Clear the old training log so the dashboard shows a fresh run
    log_path = os.path.join(LOG_DIR, "training_log.jsonl")
    if os.path.exists(log_path):
        os.remove(log_path)
        
    for disease in DISEASES:
        print(f"\n{'-'*40}\n  Training FL Model: {disease.upper()}\n{'-'*40}")
        fl.simulation.start_simulation(
            client_fn=make_client_fn(disease),
            num_clients=NUM_CLIENTS,
            config=fl.server.ServerConfig(num_rounds=NUM_ROUNDS),
            strategy=get_strategy(num_clients=NUM_CLIENTS, disease=disease),
            client_resources={"num_cpus": 1},
        )
    print("\n✓ FL Training complete. Global checkpoints saved to models/")

def run_final_evaluations():
    print("\n[3/3] Generating Final Evaluation Reports...")
    for disease in DISEASES:
        try:
            evaluate.evaluate_disease(disease, save_report=True, verbose=False)
        except Exception as e:
            print(f"Skipping evaluation for {disease}: {e}")
    print("✓ Full evaluation reports (JSON + PNG) saved to reports/")

if __name__ == "__main__":
    print("🚀 Initializing FedMed Orchestrator...\n")

    # Step 1: Baseline Generation
    generate_baselines.run_all_baselines()
    
    # Step 2: Federated Learning Loop
    run_federated_learning()
    
    # Step 3: Evaluation & Reporting
    run_final_evaluations()

    print("\n🎉 Pipeline Complete! Check your Streamlit Dashboard for results.")