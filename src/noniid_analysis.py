"""
noniid_analysis.py
Iterates through different Dirichlet ALPHA values to simulate data heterogeneity,
regenerates data, and checks how non-IID data degrades FL performance.
"""

import os
import subprocess
import data_prep

ALPHAS = [0.1, 0.5, 1.0, 5.0]
DISEASE = "heart"

def run_heterogeneity_sweep():
    for alpha in ALPHAS:
        print(f"\n\n{'#'*60}")
        print(f"### RUNNING NON-IID SWEEP: ALPHA = {alpha} ###")
        print(f"{'#'*60}\n")
        
        # 1. Temporarily hijack data_prep's ALPHA and regenerate data
        data_prep.ALPHA = alpha
        print(f"Regenerating data splits with Alpha={alpha}...")
        df = data_prep.load_heart_dataset()
        data_prep.scale_and_split(df, DISEASE)
        
        # 2. Run the federated learning simulation
        # Using subprocess to ensure clean memory/state between Flower runs
        print("\nStarting Federated Training...")
        env = os.environ.copy()
        
        # We run main.py but you might want to create a specific mini-main for this
        process = subprocess.run(
            ["python", "main.py"], 
            env=env,
            capture_output=True,
            text=True
        )
        
        print(f"Simulation for Alpha {alpha} complete. Log entries added.")
        
    print("\nSweep complete. Open the Dashboard -> Fairness Tab to see the variance.")

if __name__ == "__main__":
    run_heterogeneity_sweep()