import torch
from torch.distributions import Distribution, constraints

class GeneralizedMatrixNormal (Distribution):
    arg_constraints = {
        "mu": constraints.independent(constraints.real, 2),       # (..., N, D)
        "row_cov": constraints.positive_definite,                  # (..., N, N)
        "col_cov": constraints.positive_definite,                  # (..., N, D, D) -> 1 matrice state
    }
    support = constraints.real
    has_rsample = True

    def __init__(self, mu, row_cov, col_cov, validate_args=None):
        self.mu = mu
        self.row_cov = row_cov
        self.col_cov = col_cov

        super().__init__(batch_shape=mu.shape[:-2], event_shape=mu.shape[-2:], validate_args=validate_args)

        self.L_u = torch.linalg.cholesky(row_cov) # (..., N, N)
        self.L_v = torch.linalg.cholesky(col_cov) # (..., N, D, D)

    @property
    def mean(self):
        return self.mu

    @property
    def variance(self):
        # Diagonal of each (D, D) matrix -> shape (..., N, D)
        var_v = torch.diagonal(self.col_cov, dim1=-2, dim2=-1)
        # Exact mixing using squared Cholesky L_u weights -> shape (..., N, D)
        return (self.L_u ** 2) @ var_v

    def rsample(self, sample_shape=torch.Size()):
        shape = self._extended_shape(sample_shape) # (..., N, D)
        Z = torch.randn(shape, dtype=self.mu.dtype, device=self.mu.device)

        # 1. Apply each of the N states' own (D, D) dynamics via einsum (very fast)
        Z_dyn = torch.einsum("...nd,...dk->...nk", Z, self.L_v.transpose(-1, -2))

        # 2. Apply spatial coupling between the N states
        return self.mu + (self.L_u @ Z_dyn)