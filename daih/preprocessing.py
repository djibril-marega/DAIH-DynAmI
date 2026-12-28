import torch

def get_precision_from_dist(dist) -> torch.Tensor:
    """
    Computes element-wise precision `pi` (same shape as `dist.mu`).
    Utilise directement la variance marginale exacte de `GeneralizedMatrixNormal`
    si disponible : var = (L_u ** 2) @ diag(col_cov).
    """
    if hasattr(dist, "variance"):
        return 1.0 / (dist.variance + 1e-8)

    row_var = torch.diagonal(dist.row_cov)                        # [R]
    col_var = torch.diagonal(dist.col_cov, dim1=-2, dim2=-1)      # [R, C]
    elementwise_var = row_var.unsqueeze(-1) * col_var             # [R, C]
    return 1.0 / (elementwise_var + 1e-8)

def get_D_posterior(mu: torch.Tensor) -> torch.Tensor:
    """
    Produces the next generalized-coordinate matrix D*mu (same shape as `mu`).
    Shifts columns one position to the left and fills the last column with 0.
    Exemple : [mu_0, mu_1, mu_2] -> [mu_1, mu_2, 0]
    """
    D_mu = torch.zeros_like(mu)
    if mu.ndim >= 2 and mu.shape[-1] > 1:
        D_mu[..., :-1] = mu[..., 1:]
    return D_mu

def get_child_obs_and_precision(
    child_info: dict,
    observations_template: dict,
    states_template: dict,
    observations_data: dict
):
    """
    Retrieves the `obs` value and its `pi_obs` precision for a given child without mutating the template.
    Uniformly handles:
      - `None` (fully unavailable sensor) -> obs = 0.0, pi_obs = unavailable_precision
      - `NaN` dans un tenseur (partially masked elements) -> obs[nan] = 0.0, pi_obs[nan] = unavailable_precision
      - State subgroup (ex: layer_1 -> group_1) -> mu and exact precision
    """
    c_layer = child_info["layer_name"]
    c_group = child_info["group_name"]

    # Case 1: the child is an observation (Layer 0)
    if c_layer == "observation":
        obs_mod = observations_template[c_group]
        device = obs_mod.base_precision.device
        dtype = obs_mod.base_precision.dtype
        val = observations_data.get(c_group, None)

        if val is None:
            obs = torch.zeros(obs_mod.size, device=device, dtype=dtype)
            pi_obs = torch.full_like(obs_mod.base_precision, obs_mod.unavailable_precision)
        else:
            val_float = val.to(device=device, dtype=dtype)
            nan_mask = torch.isnan(val_float)

            # Replace NaNs with 0.0 and lower their local precision to unavailable_precision (1e-6)
            obs = torch.where(nan_mask, torch.zeros_like(val_float), val_float)
            pi_obs = torch.where(
                nan_mask,
                torch.full_like(obs_mod.base_precision, obs_mod.unavailable_precision),
                obs_mod.base_precision
            )
        return obs, pi_obs

    # Case 2: the child is a state subgroup (ex: layer_1 -> group_1)
    child_dist = states_template[c_layer]["groups"][c_group]["distribution"]
    obs = child_dist.mu
    pi_obs = get_precision_from_dist(child_dist)
    return obs, pi_obs
