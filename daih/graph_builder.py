import math
import torch
import torch.nn as nn

def rebuild_graph_structure(gf: nn.Module, states_template: dict, observations_template: dict) -> None:
    """
    Synchronizes the complete graph topology `gf` (indexation, input/output adapters,
    edges and node counters pour init_hidden, GRU et GNN) after horizontal expansion
    (N -> 2N) or vertical expansion (new state layer), while preserving existing weights.
    """
    device = next(gf.parameters()).device
    dtype = next(gf.parameters()).dtype

    # Automatically detect output ModuleDicts (excluding in_adapters) and latent_dim
    out_module_dicts = [
        mod for mod in gf.children()
        if isinstance(mod, nn.ModuleDict) and mod is not gf.in_adapters
    ]
    sample_adapter = next(iter(gf.in_adapters.values()))
    latent_dim = [m for m in sample_adapter.modules() if isinstance(m, nn.Linear)][-1].out_features

    new_all_node_paths = []
    new_state_node_paths = []
    new_obs_node_paths = []
    new_node_shapes = {}
    new_key_to_idx = {}
    idx = 0

    # 1. Update state nodes and their input/output adapters
    for layer_name, layer_data in states_template.items():
        for group_name, group_data in layer_data["groups"].items():
            key = f"{layer_name}__{group_name}"
            shape = tuple(group_data["distribution"].mu.shape)
            flat_dim = math.prod(shape)

            new_all_node_paths.append((layer_name, group_name, key))
            new_state_node_paths.append((layer_name, group_name, key))
            new_node_shapes[key] = shape
            new_key_to_idx[key] = idx
            idx += 1

            # A. If the group already existed but doubled in size (horizontal expansion)
            if key in gf.in_adapters:
                old_in_seq = gf.in_adapters[key]
                lin_modules = [m for m in old_in_seq.modules() if isinstance(m, nn.Linear)]
                if lin_modules and lin_modules[0].in_features != flat_dim:
                    first_lin = lin_modules[0]
                    new_first = nn.Linear(flat_dim, first_lin.out_features, device=device, dtype=dtype)
                    nn.init.zeros_(new_first.weight)
                    with torch.no_grad():
                        copy_dim = min(first_lin.in_features, flat_dim)
                        new_first.weight[:, :copy_dim].copy_(first_lin.weight[:, :copy_dim])
                        if first_lin.bias is not None:
                            new_first.bias.copy_(first_lin.bias)

                    for parent_mod in old_in_seq.modules():
                        for child_name, child_mod in parent_mod.named_children():
                            if child_mod is first_lin:
                                setattr(parent_mod, child_name, new_first)
                                break

                # Recursively adjust the output dimension of all output ModuleDicts
                for mlp_dict in out_module_dicts:
                    if key in mlp_dict:
                        seq = mlp_dict[key]
                        out_lins = [m for m in seq.modules() if isinstance(m, nn.Linear)]
                        if out_lins and out_lins[-1].out_features != flat_dim:
                            last_lin = out_lins[-1]
                            new_last = nn.Linear(last_lin.in_features, flat_dim, device=device, dtype=dtype)
                            nn.init.zeros_(new_last.weight)
                            nn.init.zeros_(new_last.bias)
                            with torch.no_grad():
                                copy_dim = min(last_lin.out_features, flat_dim)
                                new_last.weight[:copy_dim, :].copy_(last_lin.weight[:copy_dim, :])
                                new_last.bias[:copy_dim].copy_(last_lin.bias[:copy_dim])

                            for parent_mod in seq.modules():
                                for child_name, child_mod in parent_mod.named_children():
                                    if child_mod is last_lin:
                                        setattr(parent_mod, child_name, new_last)
                                        break

            # B. If the group is entirely new (vertical expansion of a new layer)
            else:
                gf.in_adapters[key] = nn.Sequential(
                    nn.Flatten(start_dim=0),
                    nn.Linear(flat_dim, latent_dim, device=device, dtype=dtype),
                    nn.ReLU(),
                    nn.Linear(latent_dim, latent_dim, device=device, dtype=dtype),
                )
                for mlp_dict in out_module_dicts:
                    mlp_dict[key] = nn.Sequential(
                        nn.Linear(latent_dim, latent_dim, device=device, dtype=dtype),
                        nn.ReLU(),
                        nn.Linear(latent_dim, flat_dim, device=device, dtype=dtype),
                    )

    # Cleaning up group adapters that may have been deleted
    valid_state_keys = {key for _, _, key in new_state_node_paths}
    for stale_key in list(gf.in_adapters.keys()):
        if stale_key not in valid_state_keys:
            del gf.in_adapters[stale_key]
    for mlp_dict in out_module_dicts:
        for stale_key in list(mlp_dict.keys()):
            if stale_key.startswith("observation__"):
                continue
            if stale_key not in valid_state_keys:
                del mlp_dict[stale_key]


    # 2. Re-index observations (Layer 0)
    for obs_name, obs_mod in observations_template.items():
        key = f"observation__{obs_name}"
        shape = tuple(obs_mod.size)
        new_all_node_paths.append(("observation", obs_name, key))
        new_obs_node_paths.append(("observation", obs_name, key))
        new_node_shapes[key] = shape
        new_key_to_idx[key] = idx
        idx += 1

    # 3. Rebuild the GNN top-down edges
    edges = []
    for layer_name, layer_data in states_template.items():
        for group_name, group_data in layer_data["groups"].items():
            parent_idx = new_key_to_idx[f"{layer_name}__{group_name}"]
            for child in group_data["children"]:
                child_key = f"{child['layer_name']}__{child['group_name']}"
                if child_key in new_key_to_idx:
                    edges.append([parent_idx, new_key_to_idx[child_key]])

    # 4. Fully synchronize all topological attributes of `gf`
    gf.all_node_paths = new_all_node_paths
    gf.state_paths = new_state_node_paths
    gf.state_node_paths = new_state_node_paths
    gf.obs_paths = new_obs_node_paths
    gf.node_shapes = new_node_shapes
    gf.key_to_idx = new_key_to_idx

    gf.num_states = len(new_state_node_paths)
    gf.num_obs = len(new_obs_node_paths)
    gf.num_nodes = len(new_all_node_paths)
    gf.total_nodes = len(new_all_node_paths)
    gf.num_total_nodes = len(new_all_node_paths)

    if len(edges) > 0:
        gf.register_buffer(
            "edge_top_down",
            torch.tensor(edges, dtype=torch.long, device=device).t().contiguous(),
        )