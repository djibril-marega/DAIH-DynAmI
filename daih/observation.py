import torch

class ObservationModality:
    """
    Static descriptor for an observation modality (Layer 0): defines only
    its size, nominal precision, default precision when unavailable,
    and motor status, without storing a time-varying value.
    """
    def __init__(
        self,
        shape: torch.Size,
        precision: torch.Tensor,
        is_motor: bool = False,
        unavailable_precision: float = 1e-6
    ):
        self.size = shape
        self.num_elements = 1 if len(shape) == 0 else shape[0]
        self.base_precision = precision
        self.unavailable_precision = unavailable_precision
        self.is_motor = is_motor
        
    def __repr__(self) -> str:
        return (
            f"ObservationModality(size={tuple(self.size)}, "
            f"is_motor={self.is_motor})"
        )
