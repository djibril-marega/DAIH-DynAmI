import torch
import torch.nn as nn

class BasePreferenceModel(nn.Module):
    """
    User-defined interface for the preference function V(s_1).
    Takes the `layer_1` states ({group_name: Tensor}) as input and returns a single scalar.
    """
    def forward(self, layer_1_states: dict) -> torch.Tensor:
        raise NotImplementedError("Define your preference function V(layer_1) before inference.")

class ExampleTargetPreference(BasePreferenceModel):
    """Simple example: prefers `layer_1['group_1']` to be close to a target `target_mu`."""
    def __init__(self, target_mu: torch.Tensor, precision: float = 1.0):
        super().__init__()
        self.register_buffer("target_mu", target_mu)
        self.precision = precision

    def forward(self, layer_1_states: dict) -> torch.Tensor:
        mu = layer_1_states["group_1"]
        # V is maximized (therefore, negative squared error)
        return -0.5 * self.precision * torch.sum((mu - self.target_mu) ** 2)
