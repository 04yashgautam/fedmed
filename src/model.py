import torch
import torch.nn as nn

class DiagnosticMLP(nn.Module):
    def __init__(self, input_dim, num_classes=2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, num_classes)
        )
    
    def forward(self, x):
        return self.net(x)

def get_parameters(model):
    """Extract model weights as a list of numpy arrays (Flower format)."""
    return [val.cpu().numpy() for _, val in model.state_dict().items()]

def set_parameters(model, parameters):
    """Load a list of numpy arrays back into the model."""
    params_dict = zip(model.state_dict().keys(), parameters)
    state_dict = {k: torch.tensor(v) for k, v in params_dict}
    model.load_state_dict(state_dict, strict=True)

# Input dims per disease (must match data_prep.py output)
DISEASE_CONFIG = {
    "uti":      {"input_dim": 6, "num_classes": 2},
    "diabetes": {"input_dim": 8, "num_classes": 2},
    "heart":    {"input_dim": 13, "num_classes": 2},
}