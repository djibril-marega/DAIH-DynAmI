import torch

def _project_spd(matrix: torch.Tensor, min_eig: float = 1e-5) -> torch.Tensor:
    """
    Projette une matrice 2D ou un lot 3D sur l'ensemble des matrices
    symmetric positive-definite (SPD) matrices by bounding their eigenvalues.
    """
    sym_mat = 0.5 * (matrix + matrix.transpose(-1, -2))
    eigvals, eigvecs = torch.linalg.eigh(sym_mat)
    eigvals = torch.clamp(eigvals, min=min_eig)
    return eigvecs @ torch.diag_embed(eigvals) @ eigvecs.transpose(-1, -2)

def enable_belief_grads(states_template: dict, observations_template: dict) -> list:
    """
    Enables requires_grad=True on all beliefs to be updated
    (mu, row_cov, col_cov for states + observation base_precision).
    """
    params = []
    for layer_data in states_template.values():
        for group_data in layer_data['groups'].values():
            dist = group_data['distribution']
            for tensor in (dist.mu, dist.row_cov, dist.col_cov):
                tensor.requires_grad_(True)
                params.append(tensor)

    for obs_mod in observations_template.values():
        obs_mod.base_precision.requires_grad_(True)
        params.append(obs_mod.base_precision)

    return params

def disable_belief_grads(belief_params: list) -> None:
    """Disables requires_grad on beliefs after the Euler update."""
    for param in belief_params:
        param.requires_grad_(False)

def euler_update_states(states_template: dict, grads: dict, lr_mu: float) -> None:
    """Updates the means `mu` using Euler integration: mu_{t+1} = mu_t - lr_mu * (dF / d_mu)."""
    with torch.no_grad():
        for layer_data in states_template.values():
            for group_data in layer_data['groups'].values():
                mu = group_data['distribution'].mu
                if grads.get(mu) is not None:
                    mu.sub_(lr_mu * grads[mu])

def euler_update_state_covariances(states_template: dict, grads: dict, lr_cov: float, min_eig: float = 1e-5) -> None:
    """
    Updates `row_cov` and `col_cov` with Euler steps while preserving positive-definiteness
    and immediately synchronizes `dist.L_u` and `dist.L_v` for `variance` and `rsample()`.
    """
    with torch.no_grad():
        for layer_data in states_template.values():
            for group_data in layer_data['groups'].values():
                dist = group_data['distribution']

                if grads.get(dist.row_cov) is not None:
                    new_row = dist.row_cov - lr_cov * grads[dist.row_cov]
                    dist.row_cov.copy_(_project_spd(new_row, min_eig=min_eig))
                    if hasattr(dist, 'L_u'):
                        dist.L_u = torch.linalg.cholesky(dist.row_cov)

                if grads.get(dist.col_cov) is not None:
                    new_col = dist.col_cov - lr_cov * grads[dist.col_cov]
                    dist.col_cov.copy_(_project_spd(new_col, min_eig=min_eig))
                    if hasattr(dist, 'L_v'):
                        dist.L_v = torch.linalg.cholesky(dist.col_cov)

def euler_update_obs_precisions(observations_template: dict, grads: dict, lr_pi: float, min_pi: float = 1e-6, max_pi: float = 1e4) -> None:
    """Updates `base_precision` with Euler steps while keeping it positive and bounded."""
    with torch.no_grad():
        for obs_mod in observations_template.values():
            pi = obs_mod.base_precision
            if grads.get(pi) is not None:
                pi.sub_(lr_pi * grads[pi])
                pi.clamp_(min=min_pi, max=max_pi)
