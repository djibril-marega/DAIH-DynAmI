import torch
from torch.distributions import Distribution, constraints
from .state import GeneralizedMatrixNormal
from .observation import ObservationModality

def init_observations(observations_config: dict, default_precision: float = 1.0) -> dict:
    """
    Initializes observation modalities (Layer 0) as `ObservationModality` objects.
    """
    observations = {}

    for obs_name, obs_cfg in observations_config.items():
        if isinstance(obs_cfg, torch.Size):
            shape = obs_cfg
            prec = None
            is_motor = False
        elif isinstance(obs_cfg, dict):
            shape = obs_cfg["size"]
            if not isinstance(shape, torch.Size):
                raise TypeError(f"[{obs_name}] 'size' must be a torch.Size, got {type(shape)}")
            prec = obs_cfg.get("precision")
            is_motor = obs_cfg.get("is_motor", False)
        else:
            raise TypeError(f"[{obs_name}] Expected torch.Size or dict, got {type(obs_cfg)}")

        if len(shape) > 1:
            raise ValueError(f"[{obs_name}] Observation must be 0D (scalar) or 1D (vector), got {shape}")

        if prec is None:
            prec = torch.full(shape, float(default_precision))
        elif prec.shape != shape:
            raise ValueError(f"[{obs_name}] Precision shape {tuple(prec.shape)} must match size {shape}")

        observations[obs_name] = ObservationModality(
            shape=shape,
            precision=prec,
            is_motor=is_motor
        )

    return observations


def _validate_hierarchy(states: dict, observations: dict = None) -> None:
    """
    Validates the hierarchy across internal states (layers >= 1) and observations (layer 0).
    """
    observations = observations or {}

    for parent_layer_name, parent_layer_data in states.items():
        parent_rank = parent_layer_data["layer"]

        for parent_group_name, parent_group_data in parent_layer_data["groups"].items():
            obs_children_total_size = 0
            has_obs_children = False

            for child in parent_group_data["children"]:
                c_layer = child["layer_name"]
                c_group = child["group_name"]

                if c_layer == "observation":
                    if c_group not in observations:
                        raise ValueError(
                            f"[{parent_layer_name}.{parent_group_name}] Observation child '{c_group}' "
                            f"does not exist in `observations`."
                        )
                    if parent_rank != 1:
                        raise ValueError(
                            f"[{parent_layer_name}.{parent_group_name}] Only layer 1 groups can connect "
                            f"directly to observations (got layer={parent_rank})."
                        )
                    has_obs_children = True
                    obs_children_total_size += observations[c_group].num_elements

                else:
                    if c_layer not in states or c_group not in states[c_layer]["groups"]:
                        raise ValueError(
                            f"[{parent_layer_name}.{parent_group_name}] State child '{c_layer}.{c_group}' "
                            f"does not exist."
                        )
                    child_rank = states[c_layer]["layer"]
                    if child_rank >= parent_rank:
                        raise ValueError(
                            f"[{parent_layer_name}.{parent_group_name}] Child '{c_layer}.{c_group}' "
                            f"(layer={child_rank}) must be strictly lower than parent (layer={parent_rank})."
                        )

            if has_obs_children:
                parent_N = parent_group_data["distribution"].mu.shape[0]
                if parent_N != obs_children_total_size:
                    raise ValueError(
                        f"[{parent_layer_name}.{parent_group_name}] Topographic mismatch: group has "
                        f"N={parent_N} states, but its observation children sum to {obs_children_total_size}."
                    )


def init_world_states(
    world_states_config: dict,
    observations: dict = None,
    requires_grad: bool = True
) -> dict:
    """
    Initializes the hierarchical internal states of the World Model along with their
    parent-child topological links.
    """
    states = {}
    observations = observations or {}

    sorted_layers = sorted(
        world_states_config.items(),
        key=lambda item: item[1]["layer"]
    )

    for layer_name, layer_cfg in sorted_layers:
        states[layer_name] = {
            "layer": layer_cfg["layer"],
            "groups": {}
        }

        for group_name, group_cfg in layer_cfg["groups"].items():
            children = list(group_cfg.get("children", []))

            mu = group_cfg.get("state_value")
            if mu is not None:
                if mu.ndim != 2:
                    raise ValueError(
                        f"[{layer_name}.{group_name}] state_value must be 2D (N, D), got {tuple(mu.shape)}"
                    )
                N, D = mu.shape
            else:
                obs_children = [c for c in children if c["layer_name"] == "observation"]
                if obs_children and "state_size" not in group_cfg:
                    for c in obs_children:
                        if c["group_name"] not in observations:
                            raise ValueError(
                                f"[{layer_name}.{group_name}] Observation child '{c['group_name']}' "
                                f"does not exist in `observations`."
                            )
                    N = sum(observations[c["group_name"]].num_elements for c in obs_children)
                else:
                    N = group_cfg["state_size"]
                D = group_cfg["cgm_size"]
                mu = torch.randn((N, D))

            mu = mu.clone().detach().requires_grad_(requires_grad)

            row_cov = group_cfg.get("state_cov")
            if row_cov is None:
                row_cov = torch.eye(N)
            elif row_cov.shape != (N, N):
                raise ValueError(
                    f"[{layer_name}.{group_name}] state_cov must have shape {(N, N)}, got {tuple(row_cov.shape)}"
                )

            col_cov = group_cfg.get("cgm_cov")
            if col_cov is None:
                col_cov = torch.eye(D).unsqueeze(0).expand(N, D, D).clone()
            elif col_cov.shape != (N, D, D):
                raise ValueError(
                    f"[{layer_name}.{group_name}] cgm_cov must have shape {(N, D, D)}, got {tuple(col_cov.shape)}"
                )

            dist = GeneralizedMatrixNormal(
                mu=mu,
                row_cov=row_cov,
                col_cov=col_cov,
                validate_args=True
            )

            states[layer_name]["groups"][group_name] = {
                "distribution": dist,
                "children": children
            }

    _validate_hierarchy(states, observations)

    return states
