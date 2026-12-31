from __future__ import annotations

from typing import Any
import torch
import torch.nn as nn

from .state import GeneralizedMatrixNormal
from .graph_builder import rebuild_graph_structure


class UnderfittingExpander:
    """
    Phase 2B (Underfitting): standalone structural expansion class.

    When the agent converges without overfitting, this class expands
    the model space to test whether additional latent capacity could be useful:
      1. Horizontal expansion:
         - Weights: duplication with slight perturbation (`horizontal_noise_std`), updating
           intermediate `LayerNorm` modules, and halving the weights of layers
           above the duplicated layer.
         - States (excluding layer 1): duplicate entities (`N -> 2N`) with means close
           to zero and covariance close to identity.
      2. Vertical expansion:
         - Weights: insert an identity layer of the same dimensionality at each MLP stage.
         - States: add a new top-level hierarchical layer with the same dimensionality
           as the layer below and low variance (`vertical_variance`).
      3. Synchronize the topology using `rebuild_graph_structure`.
    """

    def __init__(
        self,
        agent: Any,
        horizontal_noise_std: float = 1e-3,
        vertical_variance: float = 1e-2,
    ) -> None:
        if vertical_variance <= 0.0:
            raise ValueError("vertical_variance must be strictly positive.")
        if horizontal_noise_std < 0.0:
            raise ValueError("horizontal_noise_std cannot be negative.")

        self.agent = agent
        self.horizontal_noise_std = horizontal_noise_std
        self.vertical_variance = vertical_variance

    # ------------------------------------------------------------------
    # 1. Horizontal expansion (weights and states outside layer 1)
    # ------------------------------------------------------------------

    def expand_horizontally(self) -> None:
        """
        Double the hidden dimensions of Sequential blocks and duplicate state
        entities in upper layers (`layer > 1`) using neutral initial values.
        """
        print("[UnderfittingExpander] Horizontal expansion (weights, LayerNorm, and states outside layer 1)...")

        with torch.no_grad():
            # A. Sequential block weights (duplication + halving of upper-layer weights)
            for module in self.agent.gf.modules():
                if not isinstance(module, nn.Sequential):
                    continue

                linear_indices = [
                    i for i, child in enumerate(module) if isinstance(child, nn.Linear)
                ]
                if len(linear_indices) < 2:
                    continue

                for pos in range(len(linear_indices) - 1):
                    curr = module[linear_indices[pos]]
                    following = module[linear_indices[pos + 1]]

                    if curr.out_features != following.in_features:
                        raise RuntimeError(
                            f"Incompatible dimensions before expansion: {curr.out_features} != {following.in_features}"
                        )

                    dup_w = curr.weight.detach().clone() + torch.randn_like(curr.weight) * self.horizontal_noise_std
                    curr.weight = nn.Parameter(torch.cat([curr.weight.detach().clone(), dup_w], dim=0))
                    if curr.bias is not None:
                        curr.bias = nn.Parameter(
                            torch.cat([curr.bias.detach().clone(), curr.bias.detach().clone()], dim=0)
                        )
                    old_dim = curr.out_features
                    curr.out_features *= 2

                    # Synchronize intermediate LayerNorm modules
                    for b_idx in range(linear_indices[pos] + 1, linear_indices[pos + 1]):
                        b_mod = module[b_idx]
                        if isinstance(b_mod, nn.LayerNorm) and b_mod.normalized_shape == (old_dim,):
                            b_mod.normalized_shape = (curr.out_features,)
                            if b_mod.weight is not None:
                                b_mod.weight = nn.Parameter(
                                    torch.cat([b_mod.weight.detach().clone(), b_mod.weight.detach().clone()], dim=0)
                                )
                            if b_mod.bias is not None:
                                b_mod.bias = nn.Parameter(
                                    torch.cat([b_mod.bias.detach().clone(), b_mod.bias.detach().clone()], dim=0)
                                )

                    # Upper layer: duplicate the inputs AND halve the weights
                    half_w = following.weight.detach().clone() * 0.5
                    following.weight = nn.Parameter(torch.cat([half_w, half_w.clone()], dim=1))
                    following.in_features *= 2

            # B. Latent states (outside layer 1): duplicates near zero with variance near one
            for _, layer_data in self.agent.states_template.items():
                if layer_data.get("layer", 1) == 1:
                    continue

                for group_data in layer_data["groups"].values():
                    dist = group_data["distribution"]
                    n_rows, dim = dist.mu.shape
                    device, dtype = dist.mu.device, dist.mu.dtype

                    mu_dup = torch.randn((n_rows, dim), device=device, dtype=dtype) * 1e-3
                    new_mu = torch.cat([dist.mu.detach().clone(), mu_dup], dim=0)

                    new_row_cov = torch.eye(2 * n_rows, device=device, dtype=dtype)
                    new_row_cov[:n_rows, :n_rows] = dist.row_cov.detach()

                    neutral_col_cov = (
                        torch.eye(dim, device=device, dtype=dtype)
                        .unsqueeze(0)
                        .expand(n_rows, dim, dim)
                        .clone()
                    )
                    new_col_cov = torch.cat([dist.col_cov.detach().clone(), neutral_col_cov], dim=0)

                    group_data["distribution"] = GeneralizedMatrixNormal(new_mu, new_row_cov, new_col_cov)

    # ------------------------------------------------------------------
    # 2. Vertical expansion (identity layers and a new state layer)
    # ------------------------------------------------------------------

    def expand_vertically(self) -> None:
        """
        Insert an identity layer at each MLP stage and add a new state layer
        at the top of the hierarchy with low variance.
        """
        print("[UnderfittingExpander] Vertical expansion (identity layers and a new state layer)...")

        with torch.no_grad():
            # A. Insert an identity layer at the output of Sequential blocks in ModuleDict containers
            for _, module in self.agent.gf.named_children():
                if not isinstance(module, nn.ModuleDict):
                    continue

                for _, seq in module.items():
                    if not isinstance(seq, nn.Sequential):
                        continue

                    linear_layers = [m for m in seq if isinstance(m, nn.Linear)]
                    if not linear_layers:
                        continue

                    last_lin = linear_layers[-1]
                    dim = last_lin.out_features
                    identity = nn.Linear(
                        dim,
                        dim,
                        device=last_lin.weight.device,
                        dtype=last_lin.weight.dtype,
                    )
                    nn.init.eye_(identity.weight)
                    if identity.bias is not None:
                        nn.init.zeros_(identity.bias)

                    seq.add_module(f"identity_expand_{len(seq)}", identity)

            # B. Add a new top-level state layer with low variance
            ordered_layers = sorted(
                self.agent.states_template,
                key=lambda k: self.agent.states_template[k]["layer"],
            )
            top_layer_key = ordered_layers[-1]
            top_layer_num = self.agent.states_template[top_layer_key]["layer"]
            new_layer_num = top_layer_num + 1
            new_layer_key = f"layer_{new_layer_num}"

            new_groups = {}
            for g_name, g_data in self.agent.states_template[top_layer_key]["groups"].items():
                ref_dist = g_data["distribution"]
                n_rows, dim = ref_dist.mu.shape
                device, dtype = ref_dist.mu.device, ref_dist.mu.dtype

                new_mu = torch.zeros((n_rows, dim), device=device, dtype=dtype)
                new_row_cov = torch.eye(n_rows, device=device, dtype=dtype) * self.vertical_variance
                new_col_cov = (
                    (torch.eye(dim, device=device, dtype=dtype) * self.vertical_variance)
                    .unsqueeze(0)
                    .expand(n_rows, dim, dim)
                    .clone()
                )

                new_groups[g_name] = {
                    "distribution": GeneralizedMatrixNormal(new_mu, new_row_cov, new_col_cov),
                    "children": [{"layer_name": top_layer_key, "group_name": g_name}],
                }

            self.agent.states_template[new_layer_key] = {
                "layer": new_layer_num,
                "groups": new_groups,
            }

    # ------------------------------------------------------------------
    # 3. Main entry point: expansion and synchronization
    # ------------------------------------------------------------------

    def run(self) -> bool:
        """Run horizontal and vertical expansion, then synchronize the graph."""
        print("[UnderfittingExpander] Structural expansion (horizontal + vertical)...")
        self.expand_horizontally()
        self.expand_vertically()
        rebuild_graph_structure(
            self.agent.gf,
            self.agent.states_template,
            self.agent.observations_template,
        )
        self.agent.h_gru_list = None
        self.agent.selected_next_h = None
        return True
