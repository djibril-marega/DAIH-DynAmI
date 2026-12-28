"""
Apprentissage offline pour un agent utilisant HierarchicalGraphRSSM.

Interface assumptions:
- agent.gf(states_template, h_gru_list=...) retourne
  (pred_futur, pred_hier, z_t, next_h).
- agent._compute_total_free_energy(pred_futur, pred_hier, observation)
  retourne un scalaire torch.Tensor.
- agent.states_template et agent.observations_template sont les templates
  used by the model.
- graph_builder.rebuild_graph_structure(gf, states_template, observations_template)
  synchronizes topology and adapters after an expansion.
"""

from __future__ import annotations

from typing import Any, Sequence
import random

import torch
import torch.nn as nn
import torch.optim as optim

try:
    from torch.func import functional_call, vmap
except ImportError:  # Compatibility with older PyTorch versions.
    functional_call = None
    vmap = None

from state import GeneralizedMatrixNormal
from graph_builder import rebuild_graph_structure


class OfflineLearner:
    """
    Pilote les phases d'apprentissage offline :

    1. Temporal replay and minimization of Variational Free Energy F.
    2. Periodic diagnostics:
       - overfitting: pruning guided by Taylor scores;
       - underfitting: horizontal and vertical expansion, graph reconstruction,
         retraining, then pruning.
    """

    def __init__(
        self,
        agent: Any,
        lr: float = 1e-3,
        batch_size: int = 32,
        diag_steps: int = 20,
        f_min_target: float = 10.0,
        stagnation_tol: float = 0.05,
        overfit_ratio_threshold: float = 1.25,
        prune_tolerance: float = 0.05,
        prune_step_ratio: float = 0.10,
        horizontal_noise_std: float = 1e-3,
        vertical_variance: float = 1e-2,
        max_expansions: int = 1,
    ) -> None:
        if batch_size < 1:
            raise ValueError("batch_size must be greater than or equal to 1.")
        if diag_steps < 1:
            raise ValueError("diag_steps must be greater than or equal to 1.")
        if not 0.0 < prune_step_ratio < 1.0:
            raise ValueError("prune_step_ratio must be between 0 and 1.")
        if prune_tolerance < 0:
            raise ValueError("prune_tolerance cannot be negative.")
        if stagnation_tol < 0:
            raise ValueError("stagnation_tol cannot be negative.")

        self.agent = agent
        self.lr = lr
        self.batch_size = batch_size
        self.diag_steps = diag_steps
        self.f_min_target = f_min_target
        self.stagnation_tol = stagnation_tol
        self.overfit_ratio_threshold = overfit_ratio_threshold
        self.prune_tolerance = prune_tolerance
        self.prune_step_ratio = prune_step_ratio
        self.horizontal_noise_std = horizontal_noise_std
        self.vertical_variance = vertical_variance
        self.max_expansions = max_expansions
        self.expansion_count = 0

        self._rebuild_optimizer()

    # ------------------------------------------------------------------
    # Optimiseur et synchronisation structurelle
    # ------------------------------------------------------------------

    def _rebuild_optimizer(self) -> None:
        """Rebuilds Adam to include added/replaced parameters."""
        parameters = [p for p in self.agent.gf.parameters() if p.requires_grad]
        if not parameters:
            raise RuntimeError("The generative model contains no trainable parameters.")
        self.optimizer = optim.Adam(parameters, lr=self.lr)

    # ------------------------------------------------------------------
    # Mini-batches, temporal replay, and F evaluation
    # ------------------------------------------------------------------

    def _iterate_batches(
        self,
        sequences: Sequence[Sequence[Any]],
        shuffle: bool = True,
    ):
        """Splits sequences into mini-batches without changing their internal order."""
        indices = list(range(len(sequences)))
        if shuffle:
            random.shuffle(indices)

        for start in range(0, len(indices), self.batch_size):
            batch_indices = indices[start : start + self.batch_size]
            yield [sequences[index] for index in batch_indices]

    def _build_vmap_states(self, batched_mus: dict[str, dict[str, torch.Tensor]]):
        """Builds a lightweight template containing only state means."""
        states = {}
        for layer_name, layer_data in self.agent.states_template.items():
            groups = {}
            for group_name, group_data in layer_data["groups"].items():
                distribution = group_data["distribution"]
                # The model reads the mean through distribution.mu. The other
                # distribution metadata remain those of the template.
                proxy = type("_VmapDistribution", (), {})()
                proxy.mu = batched_mus[layer_name][group_name]
                groups[group_name] = {
                    "distribution": proxy,
                    "children": group_data["children"],
                }
            states[layer_name] = {
                "layer": layer_data["layer"],
                "groups": groups,
            }
        return states

    @staticmethod
    def _tree_index(tree: Any, index: int) -> Any:
        """Extracts one batch item from a nested PyTorch output."""
        if torch.is_tensor(tree):
            return tree[index]
        if isinstance(tree, dict):
            return {key: OfflineLearner._tree_index(value, index)
                    for key, value in tree.items()}
        if isinstance(tree, tuple):
            return tuple(OfflineLearner._tree_index(value, index)
                         for value in tree)
        if isinstance(tree, list):
            return [OfflineLearner._tree_index(value, index) for value in tree]
        return tree

    def _vmap_forward(
        self,
        batched_mus: dict[str, dict[str, torch.Tensor]],
        batched_h: list[torch.Tensor],
    ):
        """Runs gf on the batch with vmap, or sequentially if PyG prevents it."""
        states = self._build_vmap_states(batched_mus)

        if vmap is not None and functional_call is not None:
            params = dict(self.agent.gf.named_parameters())
            buffers = dict(self.agent.gf.named_buffers())

            def single_forward(parameters, module_buffers, single_mus, single_h):
                single_states = self._build_vmap_states(single_mus)
                return functional_call(
                    self.agent.gf,
                    (parameters, module_buffers),
                    (single_states,),
                    {"h_gru_list": single_h},
                )

            try:
                forward = vmap(
                    single_forward,
                    in_dims=(None, None, 0, 0),
                )
                return forward(params, buffers, batched_mus, batched_h)
            except (RuntimeError, NotImplementedError, TypeError) as exc:
                # Some PyG/SAGEConv versions use operations
                # scatter/index_put non prises en charge par vmap.
                print(
                    "[OfflineLearner] vmap indisponible pour ce graphe "
                    f"({type(exc).__name__}: {exc}). Falling back to sequential execution."
                )

        outputs = []
        batch_size = next(iter(batched_h)).shape[0]
        for index in range(batch_size):
            single_states = self._build_vmap_states({
                layer: {
                    group: value[index]
                    for group, value in groups.items()
                }
                for layer, groups in batched_mus.items()
            })
            outputs.append(
                self.agent.gf(
                    single_states,
                    h_gru_list=[hidden[index] for hidden in batched_h],
                )
            )

        # gf output structures are dictionaries, lists, or tensors.
        def stack_tree(items):
            first = items[0]
            if torch.is_tensor(first):
                return torch.stack(items, dim=0)
            if isinstance(first, dict):
                return {key: stack_tree([item[key] for item in items])
                        for key in first}
            if isinstance(first, tuple):
                return tuple(stack_tree([item[i] for item in items])
                             for i in range(len(first)))
            if isinstance(first, list):
                return [stack_tree([item[i] for item in items])
                        for i in range(len(first))]
            return first

        return stack_tree(outputs)

    def _replay_batch(
        self,
        batch_sequences: Sequence[Sequence[Any]],
        train: bool = True,
    ) -> float:
        """
        Replays mini-batch sequences in parallel when vmap is
        compatible avec le graphe. Le calcul de F reste celui de l'agent afin
        to preserve its exact free-energy definition.
        """
        if not batch_sequences:
            return 0.0

        self.agent.gf.train(train)
        valid_sequences = [seq for seq in batch_sequences if len(seq) > 0]
        if not valid_sequences:
            return 0.0

        if train:
            self.optimizer.zero_grad(set_to_none=True)

        batch_size = len(valid_sequences)
        device = next(self.agent.gf.parameters()).device

        # Each trajectory starts with the same state means, but an
        # independent GRU memory.
        batched_mus = {
            layer_name: {
                group_name: group_data["distribution"].mu.detach()
                    .unsqueeze(0).expand(batch_size, *group_data["distribution"].mu.shape)
                    .clone()
                for group_name, group_data in layer_data["groups"].items()
            }
            for layer_name, layer_data in self.agent.states_template.items()
        }

        initial_hidden = self.agent.gf.init_hidden(device=device)
        batched_h = [
            hidden.unsqueeze(0).expand(batch_size, *hidden.shape).clone()
            for hidden in initial_hidden
        ]

        sequence_losses = [None] * batch_size
        sequence_f_values = [0.0] * batch_size
        sequence_lengths = [len(sequence) for sequence in valid_sequences]
        max_length = max(sequence_lengths)

        with torch.set_grad_enabled(train):
            for time_index in range(max_length):
                active_indices = [
                    index for index, sequence in enumerate(valid_sequences)
                    if time_index < len(sequence)
                ]
                if not active_indices:
                    continue

                # Completed sequences are excluded from the current step. This
                # prevents them from artificially repeating their final step.
                active_mus = {
                    layer: {
                        group: values[active_indices]
                        for group, values in groups.items()
                    }
                    for layer, groups in batched_mus.items()
                }
                active_h = [hidden[active_indices] for hidden in batched_h]

                pred_futur, pred_hier, _, next_h = self._vmap_forward(
                    active_mus, active_h
                )

                # Writes the computed memories back into the active slots.
                # The indexed update preserves the autograd graph.
                updated_h = []
                for previous, following in zip(batched_h, next_h):
                    updated = previous.clone()
                    updated[active_indices] = following
                    updated_h.append(updated)
                batched_h = updated_h

                for local_index, batch_index in enumerate(active_indices):
                    observation = valid_sequences[batch_index][time_index]
                    loss_f = self.agent._compute_total_free_energy(
                        self._tree_index(pred_futur, local_index),
                        self._tree_index(pred_hier, local_index),
                        observation,
                    )

                    if not torch.is_tensor(loss_f) or loss_f.ndim != 0:
                        raise TypeError(
                            "_compute_total_free_energy doit retourner "
                            "un tenseur scalaire."
                        )

                    previous_loss = sequence_losses[batch_index]
                    sequence_losses[batch_index] = (
                        loss_f if previous_loss is None else previous_loss + loss_f
                    )
                    sequence_f_values[batch_index] += float(
                        loss_f.detach().item()
                    )

        # Same weighting as the previous implementation: temporal mean
        # per sequence, followed by the mean across sequences.
        normalized_losses = [
            loss / sequence_lengths[index]
            for index, loss in enumerate(sequence_losses)
            if loss is not None
        ]
        mean_loss = torch.stack(normalized_losses).mean()

        if train:
            mean_loss.backward()
            self.optimizer.step()

        return sum(
            sequence_f_values[index] / sequence_lengths[index]
            for index in range(batch_size)
        ) / batch_size

    def _replay_sequence(
        self,
        sequence: Sequence[Any],
        train: bool = True,
    ) -> float:
        """Compatibility: replays a sequence as a mini-batch of size 1."""
        return self._replay_batch([sequence], train=train)

    def evaluate_validation(
        self,
        val_sequences: Sequence[Sequence[Any]],
    ) -> float:
        """Computes F_val in mini-batches, without gradient calculation or updates."""
        if not val_sequences:
            raise ValueError("The validation set is empty.")

        total_val_f = 0.0
        total_sequences = 0

        with torch.no_grad():
            for batch in self._iterate_batches(val_sequences, shuffle=False):
                batch_f = self._replay_batch(batch, train=False)
                non_empty_count = sum(1 for sequence in batch if sequence)
                total_val_f += batch_f * non_empty_count
                total_sequences += non_empty_count

        if total_sequences == 0:
            raise ValueError("All validation sequences are empty.")

        return total_val_f / total_sequences

    def _evaluate_training(
        self,
        train_sequences: Sequence[Sequence[Any]],
    ) -> float:
        """Evaluates F_train without updating parameters."""
        if not train_sequences:
            raise ValueError("The training set is empty.")

        total_f = 0.0
        total_sequences = 0

        with torch.no_grad():
            for batch in self._iterate_batches(train_sequences, shuffle=False):
                batch_f = self._replay_batch(batch, train=False)
                non_empty_count = sum(1 for sequence in batch if sequence)
                total_f += batch_f * non_empty_count
                total_sequences += non_empty_count

        if total_sequences == 0:
            raise ValueError("All training sequences are empty.")

        return total_f / total_sequences

    # ------------------------------------------------------------------
    # Taylor scores and pruning
    # ------------------------------------------------------------------

    def compute_taylor_scores(
        self,
        val_sequences: Sequence[Sequence[Any]],
    ) -> dict[str, torch.Tensor]:
        """
        Taylor score per parameter: |w * dF/dw|.

        Sequences are processed in mini-batches. The loss is normalized
        by the total number of observation steps so that the score does not depend
        pas de la taille du jeu de validation.
        """
        if not val_sequences:
            raise ValueError("Cannot compute Taylor scores without validation data.")

        total_observations = sum(len(sequence) for sequence in val_sequences)
        if total_observations == 0:
            raise ValueError("All validation sequences are empty.")

        self.agent.gf.eval()
        self.optimizer.zero_grad(set_to_none=True)

        for batch in self._iterate_batches(val_sequences, shuffle=False):
            for sequence in batch:
                if not sequence:
                    continue

                self.agent.h_gru_list = None
                sequence_loss = None

                for observation in sequence:
                    pred_futur, pred_hier, _, next_h = self.agent.gf(
                        self.agent.states_template,
                        h_gru_list=self.agent.h_gru_list,
                    )
                    loss_f = self.agent._compute_total_free_energy(
                        pred_futur,
                        pred_hier,
                        observation,
                    )

                    if not torch.is_tensor(loss_f) or loss_f.ndim != 0:
                        raise TypeError(
                            "_compute_total_free_energy doit retourner "
                            "un tenseur scalaire."
                        )

                    sequence_loss = (
                        loss_f if sequence_loss is None
                        else sequence_loss + loss_f
                    )
                    self.agent.h_gru_list = next_h

                if sequence_loss is not None:
                    (sequence_loss / total_observations).backward()

                self.agent.h_gru_list = None

        scores: dict[str, torch.Tensor] = {}
        with torch.no_grad():
            for name, parameter in self.agent.gf.named_parameters():
                if parameter.requires_grad and parameter.grad is not None:
                    scores[name] = (
                        parameter.grad.detach() * parameter.detach()
                    ).abs()

        self.optimizer.zero_grad(set_to_none=True)
        return scores

    def prune_overfitting(
        self,
        val_sequences: Sequence[Sequence[Any]],
    ) -> None:
        """
        Progressive pruning based on Taylor-score quantiles.

        Each attempt starts from the last accepted model. The first attempt that
        exceeds F_val_initial * (1 + tolerance) is reverted.
        """
        f_val_initial = self.evaluate_validation(val_sequences)
        f_val_limit = f_val_initial + abs(f_val_initial) * self.prune_tolerance

        print(
            "[Pruning] F_val initial="
            f"{f_val_initial:.6g} | limite={f_val_limit:.6g}"
        )

        scores = self.compute_taylor_scores(val_sequences)
        if not scores:
            print("[Pruning] No usable gradients; no parameters were removed.")
            return

        named_parameters = dict(self.agent.gf.named_parameters())
        valid_scores = {
            name: score
            for name, score in scores.items()
            if name in named_parameters and score.numel() > 0
        }
        if not valid_scores:
            return

        all_scores = torch.cat([score.reshape(-1) for score in valid_scores.values()])
        # Masks are computed once from the Taylor scores.
        accepted_masks = {
            name: torch.ones_like(named_parameters[name], dtype=torch.bool)
            for name in valid_scores
        }
        original_values = {
            name: named_parameters[name].detach().clone()
            for name in valid_scores
        }

        fraction = self.prune_step_ratio
        while fraction < 1.0:
            threshold = torch.quantile(all_scores, fraction)
            candidate_masks = {
                name: (score > threshold)
                for name, score in valid_scores.items()
            }

            with torch.no_grad():
                for name, parameter in named_parameters.items():
                    if name in candidate_masks:
                        parameter.copy_(
                            original_values[name] * candidate_masks[name]
                        )

            f_val_candidate = self.evaluate_validation(val_sequences)
            print(
                f"  Quantile={fraction:.0%} | "
                f"F_val={f_val_candidate:.6g}"
            )

            if f_val_candidate <= f_val_limit:
                accepted_masks = {
                    name: mask.clone()
                    for name, mask in candidate_masks.items()
                }
                fraction += self.prune_step_ratio
            else:
                with torch.no_grad():
                    for name, parameter in named_parameters.items():
                        if name in accepted_masks:
                            parameter.copy_(
                                original_values[name] * accepted_masks[name]
                            )
                print("[Pruning] Tolerance limit reached; keeping the last valid state.")
                break
        else:
            # The last tested quantile was accepted.
            print("[Pruning] All planned pruning levels were accepted.")

    # ------------------------------------------------------------------
    # Horizontal expansion
    # ------------------------------------------------------------------

    def expand_horizontally(self) -> None:
        """
        Doubles the hidden dimensions of Sequential blocks containing at least
        two Linear layers: slightly perturbed output duplication, update
        of intermediate LayerNorm layers, then duplication of the next layer's inputs
        with weights divided by 2.

        State distributions (except layer 1) are also expanded along
        their first dimension, using near-zero means and a
        covariance neutre.
        """
        print("[Expansion] Horizontal: duplicate layers, LayerNorm modules, and states (except layer 1).")

        with torch.no_grad():
            for module in self.agent.gf.modules():
                if not isinstance(module, nn.Sequential):
                    continue

                linear_indices = [
                    index
                    for index, child in enumerate(module)
                    if isinstance(child, nn.Linear)
                ]
                if len(linear_indices) < 2:
                    continue

                for position in range(len(linear_indices) - 1):
                    current = module[linear_indices[position]]
                    following = module[linear_indices[position + 1]]

                    if current.out_features != following.in_features:
                        raise RuntimeError(
                            "Dimensions Linear incompatibles avant expansion : "
                            f"{current.out_features} != {following.in_features}."
                        )

                    duplicated_weight = (
                        current.weight.detach().clone()
                        + torch.randn_like(current.weight) * self.horizontal_noise_std
                    )
                    current.weight = nn.Parameter(
                        torch.cat(
                            [current.weight.detach().clone(), duplicated_weight],
                            dim=0,
                        )
                    )
                    if current.bias is not None:
                        current.bias = nn.Parameter(
                            torch.cat(
                                [
                                    current.bias.detach().clone(),
                                    current.bias.detach().clone(),
                                ],
                                dim=0,
                            )
                        )
                    old_dim = current.out_features
                    current.out_features *= 2

                    # Update LayerNorm modules between `current` and `following`
                    for between_idx in range(linear_indices[position] + 1, linear_indices[position + 1]):
                        between_mod = module[between_idx]
                        if isinstance(between_mod, nn.LayerNorm) and between_mod.normalized_shape == (old_dim,):
                            between_mod.normalized_shape = (current.out_features,)
                            if between_mod.weight is not None:
                                between_mod.weight = nn.Parameter(
                                    torch.cat([between_mod.weight.detach().clone(), between_mod.weight.detach().clone()], dim=0)
                                )
                            if between_mod.bias is not None:
                                between_mod.bias = nn.Parameter(
                                    torch.cat([between_mod.bias.detach().clone(), between_mod.bias.detach().clone()], dim=0)
                                )

                    half_weight = following.weight.detach().clone() * 0.5
                    following.weight = nn.Parameter(
                        torch.cat([half_weight, half_weight.clone()], dim=1)
                    )
                    following.in_features *= 2

            # Expand states: layer 1 is exempt to preserve links to observations and preferences
            for layer_name, layer_data in self.agent.states_template.items():
                if layer_data.get("layer") == 1:
                    continue

                for group_data in layer_data["groups"].values():
                    distribution = group_data["distribution"]
                    mu = distribution.mu
                    row_cov = distribution.row_cov
                    col_cov = distribution.col_cov

                    if mu.ndim != 2:
                        raise ValueError(
                            "L'expansion horizontale attend distribution.mu "
                            "de forme (N, D)."
                        )

                    n_rows, dim = mu.shape
                    device, dtype = mu.device, mu.dtype

                    mu_duplicate = (
                        torch.randn(
                            (n_rows, dim),
                            device=device,
                            dtype=dtype,
                        ) * 1e-3
                    )
                    new_mu = torch.cat([mu.detach().clone(), mu_duplicate], dim=0)

                    new_row_cov = torch.eye(
                        2 * n_rows,
                        device=device,
                        dtype=dtype,
                    )
                    new_row_cov[:n_rows, :n_rows] = row_cov.detach()

                    neutral_col_cov = (
                        torch.eye(dim, device=device, dtype=dtype)
                        .unsqueeze(0)
                        .expand(n_rows, dim, dim)
                        .clone()
                    )
                    new_col_cov = torch.cat(
                        [col_cov.detach().clone(), neutral_col_cov],
                        dim=0,
                    )

                    group_data["distribution"] = GeneralizedMatrixNormal(
                        new_mu,
                        new_row_cov,
                        new_col_cov,
                    )


    # ------------------------------------------------------------------
    # Vertical expansion
    # ------------------------------------------------------------------

    def expand_vertically(self) -> None:
        """
        Ajoute :
        - an identity transformation at the end of Sequential blocks contained in
          les ModuleDict de premier niveau ;
        - a new state layer above the hierarchical layer
          actuelle, avec une faible variance et un lien vers son enfant.
        """
        print("[Expansion] Vertical: add identity layers and states.")

        with torch.no_grad():
            for _, module in self.agent.gf.named_children():
                if not isinstance(module, nn.ModuleDict):
                    continue

                for _, sequential in module.items():
                    if not isinstance(sequential, nn.Sequential):
                        continue

                    linear_layers = [
                        child
                        for child in sequential
                        if isinstance(child, nn.Linear)
                    ]
                    if not linear_layers:
                        continue

                    last_linear = linear_layers[-1]
                    dimension = last_linear.out_features
                    identity = nn.Linear(
                        dimension,
                        dimension,
                        device=last_linear.weight.device,
                        dtype=last_linear.weight.dtype,
                    )
                    nn.init.eye_(identity.weight)
                    if identity.bias is not None:
                        nn.init.zeros_(identity.bias)

                    sequential.add_module(
                        f"identity_expand_{len(sequential)}",
                        identity,
                    )

            if not self.agent.states_template:
                raise RuntimeError("states_template is empty: cannot add a layer.")

            ordered_layers = sorted(
                self.agent.states_template,
                key=lambda key: self.agent.states_template[key]["layer"],
            )
            top_layer_key = ordered_layers[-1]
            top_layer_number = self.agent.states_template[top_layer_key]["layer"]
            new_layer_number = top_layer_number + 1
            new_layer_key = f"layer_{new_layer_number}"

            if new_layer_key in self.agent.states_template:
                raise RuntimeError(
                    f"Layer {new_layer_key!r} already exists; expansion cancelled."
                )

            new_groups = {}
            for group_name, group_data in self.agent.states_template[
                top_layer_key
            ]["groups"].items():
                reference = group_data["distribution"]
                mu = reference.mu
                if mu.ndim != 2:
                    raise ValueError(
                        "L'expansion verticale attend distribution.mu "
                        "de forme (N, D)."
                    )

                n_rows, dim = mu.shape
                device, dtype = mu.device, mu.dtype

                new_mu = torch.zeros((n_rows, dim), device=device, dtype=dtype)
                new_row_cov = (
                    torch.eye(n_rows, device=device, dtype=dtype)
                    * self.vertical_variance
                )
                new_col_cov = (
                    torch.eye(dim, device=device, dtype=dtype)
                    * self.vertical_variance
                ).unsqueeze(0).expand(n_rows, dim, dim).clone()

                new_groups[group_name] = {
                    "distribution": GeneralizedMatrixNormal(
                        new_mu,
                        new_row_cov,
                        new_col_cov,
                    ),
                    "children": [
                        {
                            "layer_name": top_layer_key,
                            "group_name": group_name,
                        }
                    ],
                }

            self.agent.states_template[new_layer_key] = {
                "layer": new_layer_number,
                "groups": new_groups,
            }

    # ------------------------------------------------------------------
    # Orchestration
    # ------------------------------------------------------------------

    def train_offline(
        self,
        train_sequences: Sequence[Sequence[Any]],
        val_sequences: Sequence[Sequence[Any]],
        max_epochs: int = 100,
        tol_conv: float = 1e-4,
        retrain_passes_after_expansion: int | None = None,
    ) -> dict[str, Any]:
        """
        Trains in mini-batches and runs diagnostics every `diag_steps`
        optimizer updates.

        Diagnostics preserve the existing structural rules:
        - overfitting: Taylor-guided pruning;
        - underfitting: horizontal and vertical expansion, graph reconstruction,
          du graphe, mini-batch retraining, then pruning.
        """
        if not train_sequences:
            raise ValueError("train_sequences is empty.")
        if not val_sequences:
            raise ValueError("val_sequences is empty.")
        if max_epochs < 1:
            raise ValueError("max_epochs must be greater than or equal to 1.")

        retrain_passes = (
            self.diag_steps
            if retrain_passes_after_expansion is None
            else retrain_passes_after_expansion
        )
        if retrain_passes < 0:
            raise ValueError(
                "retrain_passes_after_expansion cannot be negative."
            )

        history: list[dict[str, float | int | str]] = []
        step_counter = 0
        previous_epoch_f = float("inf")
        prev_diag_f_train = None
        epoch = 0

        for epoch in range(1, max_epochs + 1):
            epoch_f_total = 0.0
            epoch_sequence_count = 0
            diagnostic_f_total = 0.0
            diagnostic_sequence_count = 0

            for batch in self._iterate_batches(train_sequences, shuffle=True):
                batch_f = self._replay_batch(batch, train=True)
                non_empty_count = sum(1 for sequence in batch if sequence)

                if non_empty_count == 0:
                    continue

                epoch_f_total += batch_f * non_empty_count
                epoch_sequence_count += non_empty_count
                diagnostic_f_total += batch_f * non_empty_count
                diagnostic_sequence_count += non_empty_count
                step_counter += 1

                if step_counter % self.diag_steps != 0:
                    continue

                f_train = diagnostic_f_total / diagnostic_sequence_count
                diagnostic_f_total = 0.0
                diagnostic_sequence_count = 0
                f_val = self.evaluate_validation(val_sequences)

                print(
                    f"[Batch {step_counter} | bs={self.batch_size}] "
                    f"F_train={f_train:.6g} | F_val={f_val:.6g}"
                )

                overfit_limit = f_train + abs(f_train) * (self.overfit_ratio_threshold - 1.0)

                # Expand only if the target has not been reached and
                # if improvement between two diagnostics is insufficient.
                diagnosis = "training"
                is_stagnating = False
                improvement = None
                if prev_diag_f_train is not None:
                    improvement = (
                        (prev_diag_f_train - f_train)
                        / (abs(prev_diag_f_train) + 1e-8)
                    )
                    is_stagnating = improvement < self.stagnation_tol

                if f_val > overfit_limit:
                    print("[Diagnostic] Overfitting: Taylor pruning.")
                    self.prune_overfitting(val_sequences)
                    self._rebuild_optimizer()
                    diagnosis = "overfitting"
                    # Pruning changes the weights: a new reference is required.
                    prev_diag_f_train = None

                elif f_train > self.f_min_target and is_stagnating:
                    if self.expansion_count < self.max_expansions:
                        print(
                            f"[Diagnostic] Underfitting confirmed "
                            f"(stagnation at F_train={f_train:.4f} > "
                            f"{self.f_min_target}; improvement="
                            f"{improvement:.2%}): structural expansion."
                        )
                        self.expand_horizontally()
                        self.expand_vertically()

                        rebuild_graph_structure(
                            self.agent.gf,
                            self.agent.states_template,
                            self.agent.observations_template,
                        )
                        self.agent.h_gru_list = None
                        self._rebuild_optimizer()
                        self.expansion_count += 1

                        print(
                            "[Expansion] Retraining the expanded model "
                            "in mini-batches."
                        )
                        for _ in range(retrain_passes):
                            for retrain_batch in self._iterate_batches(
                                train_sequences,
                                shuffle=True,
                            ):
                                self._replay_batch(retrain_batch, train=True)

                        print("[Expansion] Pruning after retraining.")
                        self.prune_overfitting(val_sequences)
                        self._rebuild_optimizer()
                        diagnosis = "underfitting_expansion"
                        prev_diag_f_train = None

                    else:
                        print(
                            "[Diagnostic] Plateau confirmed above "
                            f"f_min_target, but the maximum number of "
                            f"of expansions has been reached ({self.max_expansions})."
                        )
                        diagnosis = "underfitting_limit"
                        prev_diag_f_train = f_train

                else:
                    if f_train > self.f_min_target:
                        if prev_diag_f_train is None:
                            print(
                                f"[Diagnostic] Progress reference initialized "
                                f"(F_train={f_train:.4f} > {self.f_min_target})."
                            )
                        else:
                            print(
                                f"[Diagnostic] Progressing "
                                f"(F_train={f_train:.4f}, improvement="
                                f"{improvement:.2%}) -> continue training."
                            )
                    else:
                        print(
                            f"[Diagnostic] Target reached "
                            f"(F_train={f_train:.4f} <= {self.f_min_target}) : "
                            "aucune expansion."
                        )
                    prev_diag_f_train = f_train

                history.append(
                    {
                        "epoch": epoch,
                        "batch": step_counter,
                        "F_train": f_train,
                        "F_val": f_val,
                        "diagnosis": diagnosis,
                    }
                )

            epoch_f_train = (
                epoch_f_total / epoch_sequence_count
                if epoch_sequence_count
                else float("inf")
            )
            print(
                f"[Epoch {epoch}/{max_epochs}] "
                f"Mean F_train={epoch_f_train:.6g}"
            )

            if (
                previous_epoch_f != float("inf")
                and abs(previous_epoch_f - epoch_f_train) <= tol_conv
            ):
                print(
                    f"[Convergence] F_train change is less than or equal to "
                    f"to {tol_conv:g} at epoch {epoch}."
                )
                break

            previous_epoch_f = epoch_f_train

        return {
            "history": history,
            "epochs_completed": epoch,
            "expansions": self.expansion_count,
            "batch_size": self.batch_size,
            "final_F_train": previous_epoch_f,
            "final_F_val": self.evaluate_validation(val_sequences),
        }
