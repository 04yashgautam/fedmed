# 🏥 FedMed: Federated Medical AI

FedMed is a privacy-preserving Federated Learning platform designed to train diagnostic AI models across multiple hospitals without ever sharing raw patient data.

It features **Differential Privacy (Opacus)**, **Anomaly Filtering**, and **Non-IID Data simulation**.

## 📊 Architecture

```mermaid
graph TD
    subgraph Hospital 1
        D1[(Local Data)] -->|Trains| C1[Local Model]
        C1 -.->|Noised Gradients + DP| S
    end
    subgraph Hospital 2
        D2[(Local Data)] -->|Trains| C2[Local Model]
        C2 -.->|Noised Gradients + DP| S
    end
    subgraph Hospital 3
        D3[(Local Data)] -->|Trains| C3[Local Model]
        C3 -.->|Noised Gradients + DP| S
    end
    
    S((Central Server\nFlower))
    
    S -->|Filters Anomalies| Agg[FedAvg Aggregation]
    Agg -->|Updates| GM[Global Model]
    GM -.->|Distributes new weights| C1
    GM -.->|Distributes new weights| C2
    GM -.->|Distributes new weights| C3
    
    GM -->|Saves Checkpoint| PT[.pt files]
    PT --> UI[Streamlit Dashboard & Inference]