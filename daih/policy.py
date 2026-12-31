import torch
import torch.nn as nn
from . import preprocessing

def compute_pool_size(dist, min_policies: int = 1, max_policies: int = 10, scale_factor: float = 1.0) -> int:
    """
    Dynamically determines the number of candidate policies for a group
    in proportion to its exact mean variance, bounded by [min_policies, max_policies].
    """
    # Use dist.variance directly when available (GeneralizedMatrixNormal)
    if hasattr(dist, "variance"):
        global_uncertainty = dist.variance.mean().item()
    else:
        row_trace = torch.trace(dist.row_cov).item()
        col_trace = torch.diagonal(dist.col_cov, dim1=-2, dim2=-1).sum().item()
        global_uncertainty = (row_trace * col_trace) / max(1, dist.mu.numel())

    num_policies = int(round(min_policies + scale_factor * global_uncertainty))
    return max(min_policies, min(max_policies, num_policies))

def clone_states_light(states_template: dict) -> dict:
    """
    Creates a lightweight copy of `states_template` for simulation:
    clones only the `mu` tensors (which change) and shares read-only
    covariances (which do not change during rollout), avoiding the cost of deepcopy on 601x601 tensors.
    """
    sim_states = {}
    for layer_name, layer_data in states_template.items():
        sim_groups = {}
        for group_name, group_data in layer_data['groups'].items():
            dist = group_data['distribution']
            # Lightweight object mimicking `distribution` for the forward pass
            sim_dist = type('SimDist', (), {
                'mu': dist.mu.clone(),
                'row_cov': dist.row_cov,
                'col_cov': dist.col_cov,
                'variance': dist.variance if hasattr(dist, 'variance') else None
            })()
            sim_groups[group_name] = {
                'distribution': sim_dist,
                'children': group_data['children']
            }
        sim_states[layer_name] = {'layer': layer_data['layer'], 'groups': sim_groups}
    return sim_states

def compute_group_step_G(
    layer_name: str,
    group_name: str,
    pred_futur: dict,
    sim_states: dict,
    preference_model: nn.Module
) -> float:
    """
    Computes the local G score for a specific group at one simulated step:
    G(pi) = 0.5*ln(2*pi*e) - 0.5*ln(Pi_prior) - 0.5*ln(2*pi*e*Sigma) - V(f(mu))
          = -0.5 * sum(ln(Pi_prior * Sigma)) - V(f(mu))
    """
    dist = sim_states[layer_name]['groups'][group_name]['distribution']
    pi_prior = preprocessing.get_precision_from_dist(dist)
    sigma_post = dist.variance if getattr(dist, 'variance', None) is not None else (1.0 / (pi_prior + 1e-8))

    entropic = -0.5 * torch.sum(torch.log(pi_prior * sigma_post + 1e-8)).item()
    v_score = preference_model(pred_futur["layer_1"]).item()
    return entropic - v_score

def check_stopping_conditions(
    pred_hier: dict,
    prev_pred_hier: dict,
    sim_states: dict,
    observations_template: dict,
    pref_obs_names: list
) -> bool:
    """
    Checks the two simulation stopping conditions:
    1. Target reached: sum_y ( (Dy)^2 * Pi_y ) < 1 (requires at least one previous step for Dy)
    2. Divergence d'incertitude : sum(Sigma_obs^pi) > sum(Sigma_obs)
    """
    # Condition 1 : Temporal derivative Dy = y_pred(t) - y_pred(t-1)
    if prev_pred_hier is not None:
        kinetic_energy = 0.0
        for obs_name, obs_mod in observations_template.items():
            if getattr(obs_mod, 'is_motor', False):
                continue
            obs_curr = pred_hier["observation"][obs_name]
            obs_prev = prev_pred_hier["observation"][obs_name]
            Dy = obs_curr - obs_prev
            kinetic_energy = kinetic_energy + torch.sum((Dy ** 2) * obs_mod.base_precision)

        if kinetic_energy.item() < 1.0:
            return True

    # Condition 2 : Generated global variance > variance of preference-bearing sensors
    if len(pref_obs_names) > 0:
        sigma_obs_ref = sum(
            torch.sum(1.0 / (observations_template[name].base_precision + 1e-8)).item()
            for name in pref_obs_names
        )
        sigma_obs_pi = 0.0
        for layer_data in sim_states.values():
            for group_data in layer_data['groups'].values():
                dist = group_data['distribution']
                var_s = dist.variance if getattr(dist, 'variance', None) is not None else (1.0 / (preprocessing.get_precision_from_dist(dist) + 1e-8))
                sigma_obs_pi += torch.sum(var_s).item()

        if sigma_obs_pi > sigma_obs_ref:
            return True

    return False
