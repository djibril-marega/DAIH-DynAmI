from __future__ import annotations

from typing import Any, Sequence
import torch
import torch.nn as nn

from .state import GeneralizedMatrixNormal
from .generative_model import HierarchicalGraphRSSM
from .model import init_world_states

# Shared architectural keys used to re-instantiate HierarchicalGraphRSSM
GF_ARCH_KEYS = (
    "latent_dim",
    "mlp_hidden_dim",
    "in_mlp_layers",
    "out_mlp_layers",
    "enc_gnn_layers",
    "pred_gnn_layers",
    "gru_layers",
    "predict_motor",
)


class OverfittingPruner:
    """
    Phase 2A (Overfitting): Standalone structural pruning and reconstruction class.

    Lightens the generative model (`gf`) and state hierarchy (`states_template`, excluding layer 1)
    by removing the least influential structural elements according to a Taylor expansion:
      - Weights (w): score = | (dF / dw) * w |
      - States (mu_n): score = | dF / d_mu_n |

    Key parameters:
        overfit_ratio_threshold (float, default 1.25):
            Maximum allowed gap factor between F_val and F_train to trigger pruning
            (e.g., 1.25 triggers if F_val exceeds F_train by more than 25%).
        prune_step_ratio (float, default 0.10):
            Quantile step size of the least influential elements removed at each progressive
            trial (e.g., 0.10 tests 10%, then 20%, 30%, etc.).
        prune_tolerance (float, default 0.05):
            Maximum accepted relative degradation margin on F_val compared to the initial F_val
            (e.g., 0.05 allows up to +5% on F_val before stopping and restoring the last valid state).
    """

    def __init__(
        self,
        agent: Any,
        prune_step_ratio: float = 0.10,
        prune_tolerance: float = 0.05,
        overfit_ratio_threshold: float = 1.25,
        quantile_initial_samples: int = 1_000,
        quantile_max_sample_fraction: float = 0.05,
        quantile_max_samples: int = 1_000_000,
        quantile_relative_tolerance: float = 1e-3,
        quantile_stable_checks: int = 2,
    ) -> None:
        if not 0.0 < prune_step_ratio < 1.0:
            raise ValueError("prune_step_ratio must be in (0, 1).")
        if prune_tolerance < 0.0:
            raise ValueError("prune_tolerance cannot be negative.")
        if quantile_initial_samples < 1:
            raise ValueError("quantile_initial_samples must be >= 1.")
        if not 0.0 < quantile_max_sample_fraction <= 1.0:
            raise ValueError("quantile_max_sample_fraction must be in (0, 1].")
        if quantile_max_samples < 1:
            raise ValueError("quantile_max_samples must be >= 1.")
        if quantile_relative_tolerance < 0.0:
            raise ValueError("quantile_relative_tolerance cannot be negative.")
        if quantile_stable_checks < 1:
            raise ValueError("quantile_stable_checks must be >= 1.")

        self.agent = agent
        self.prune_step_ratio = prune_step_ratio
        self.prune_tolerance = prune_tolerance
        self.overfit_ratio_threshold = overfit_ratio_threshold
        self.quantile_initial_samples = int(quantile_initial_samples)
        self.quantile_max_sample_fraction = float(quantile_max_sample_fraction)
        self.quantile_max_samples = int(quantile_max_samples)
        self.quantile_relative_tolerance = float(quantile_relative_tolerance)
        self.quantile_stable_checks = int(quantile_stable_checks)

    def _get_gf_kwargs(self) -> dict[str, Any]:
        """Automatically extracts architectural hyperparameters from `agent.gf` or `agent`."""
        return {
            key: getattr(self.agent.gf, key, getattr(self.agent, key))
            for key in GF_ARCH_KEYS
            if hasattr(self.agent.gf, key) or hasattr(self.agent, key)
        }

    def _evaluate_candidate(
        self,
        candidate_gf: nn.Module,
        candidate_states: dict,
        val_sequences: Sequence[Sequence[Any]],
    ) -> float:
        """Evaluates the average F_val of a candidate pair (gf, states_template) without modifying weights."""
        candidate_gf.eval()
        total_f = 0.0
        valid_count = 0

        # Temporarily back up agent references for `_compute_total_free_energy`
        prev_states = self.agent.states_template
        self.agent.states_template = candidate_states

        try:
            with torch.no_grad():
                for seq in val_sequences:
                    if not seq:
                        continue
                    h_gru = None
                    seq_f = 0.0
                    for obs_t in seq:
                        pred_futur, pred_hier, _, next_h = candidate_gf(
                            candidate_states, h_gru_list=h_gru
                        )
                        loss_f = self.agent._compute_total_free_energy(
                            pred_futur, pred_hier, obs_t
                        )
                        seq_f += float(loss_f.item())
                        h_gru = next_h

                    total_f += seq_f / len(seq)
                    valid_count += 1
        finally:
            self.agent.states_template = prev_states

        return total_f / max(1, valid_count)

    def compute_taylor_scores(
        self,
        gf: nn.Module,
        states_template: dict,
        val_sequences: Sequence[Sequence[Any]],
    ) -> tuple[dict[str, torch.Tensor], dict[tuple[str, str], torch.Tensor]]:
        """
        Computes Taylor influence scores:
          - Weights: | (dF / dw) * w |
          - States (excluding layer 1): | dF / d_mu_n |
        """
        gf.eval()
        gf.zero_grad(set_to_none=True)

        total_steps = sum(len(seq) for seq in val_sequences)
        if total_steps == 0:
            raise ValueError("Validation sequences are empty.")

        state_mus: dict[tuple[str, str], torch.Tensor] = {}
        state_grad_accum: dict[tuple[str, str], torch.Tensor] = {}
        for l_name, l_data in states_template.items():
            if l_data.get("layer", 1) == 1:
                continue
            for g_name, g_data in l_data["groups"].items():
                mu = g_data["distribution"].mu
                mu.requires_grad_(True)
                state_mus[(l_name, g_name)] = mu
                state_grad_accum[(l_name, g_name)] = torch.zeros_like(mu)

        for seq in val_sequences:
            if not seq:
                continue
            h_gru = None
            seq_loss = None

            for obs_t in seq:
                pred_futur, pred_hier, _, next_h = gf(states_template, h_gru_list=h_gru)
                loss_f = self.agent._compute_total_free_energy(pred_futur, pred_hier, obs_t)
                seq_loss = loss_f if seq_loss is None else seq_loss + loss_f
                h_gru = next_h

            if seq_loss is not None:
                (seq_loss / total_steps).backward()
                with torch.no_grad():
                    for key, mu in state_mus.items():
                        if mu.grad is not None:
                            state_grad_accum[key] += mu.grad.abs()
                            mu.grad.zero_()

        weight_scores: dict[str, torch.Tensor] = {}
        with torch.no_grad():
            for name, param in gf.named_parameters():
                if param.requires_grad and param.grad is not None:
                    weight_scores[name] = (param.grad.detach() * param.detach()).abs()

        state_scores: dict[tuple[str, str], torch.Tensor] = {
            key: grad_sum.sum(dim=-1) for key, grad_sum in state_grad_accum.items()
        }

        for mu in state_mus.values():
            mu.requires_grad_(False)
        gf.zero_grad(set_to_none=True)

        return weight_scores, state_scores

    @staticmethod
    def _extract_world_config(states_template: dict) -> dict:
        """Extracts a configuration compatible with `init_world_states`."""
        config = {}
        for l_name, l_data in states_template.items():
            groups_cfg = {}
            for g_name, g_data in l_data["groups"].items():
                mu = g_data["distribution"].mu
                g_cfg = {
                    "state_size": int(mu.shape[0]),
                    "cgm_size": int(mu.shape[1]),
                }
                if g_data.get("children"):
                    g_cfg["children"] = [dict(c) for c in g_data["children"]]
                groups_cfg[g_name] = g_cfg
            config[l_name] = {
                "layer": l_data["layer"],
                "groups": groups_cfg,
            }
        return config


    def _rebuild_pruned_architecture(
        self,
        old_gf: nn.Module,
        old_states: dict,
        observations_template: dict,
        weight_masks: dict[str, torch.Tensor],
        kept_state_indices: dict[tuple[str, str], torch.Tensor],
        gf_kwargs: dict,
    ) -> tuple[nn.Module, dict]:
        """Cleanly rebuilds `states_template` and `gf` while transferring retained values."""
        new_config = self._extract_world_config(old_states)

        sorted_layers = sorted(
            [k for k, v in new_config.items() if v.get("layer", 1) > 1],
            key=lambda k: new_config[k]["layer"],
            reverse=True,
        )

        for l_name in sorted_layers:
            groups_to_remove = []
            for g_name in list(new_config[l_name]["groups"].keys()):
                keep_idx = kept_state_indices.get((l_name, g_name))
                if keep_idx is None:
                    continue

                if len(keep_idx) == 0:
                    groups_to_remove.append(g_name)
                else:
                    new_config[l_name]["groups"][g_name]["state_size"] = int(len(keep_idx))

            for g_name in groups_to_remove:
                deleted_children = new_config[l_name]["groups"][g_name].get("children", [])
                for other_l in new_config.values():
                    for other_g in other_l["groups"].values():
                        relinked = []
                        for ch in other_g.get("children", []):
                            if ch["layer_name"] == l_name and ch["group_name"] == g_name:
                                relinked.extend(deleted_children)
                            else:
                                relinked.append(ch)
                        other_g["children"] = relinked
                del new_config[l_name]["groups"][g_name]

            if len(new_config[l_name]["groups"]) == 0:
                del new_config[l_name]

        new_states = init_world_states(new_config, observations=observations_template)

        with torch.no_grad():
            for l_name, l_data in new_states.items():
                for g_name, g_data in l_data["groups"].items():
                    old_dist = old_states[l_name]["groups"][g_name]["distribution"]
                    keep_idx = kept_state_indices.get((l_name, g_name))

                    if keep_idx is None or l_data.get("layer", 1) == 1:
                        g_data["distribution"] = GeneralizedMatrixNormal(
                            old_dist.mu.detach().clone(),
                            old_dist.row_cov.detach().clone(),
                            old_dist.col_cov.detach().clone(),
                        )
                    else:
                        g_data["distribution"] = GeneralizedMatrixNormal(
                            old_dist.mu[keep_idx].detach().clone(),
                            old_dist.row_cov[keep_idx][:, keep_idx].detach().clone(),
                            old_dist.col_cov[keep_idx].detach().clone(),
                        )

        new_gf = HierarchicalGraphRSSM(
            states_template=new_states,
            observations_template=observations_template,
            **gf_kwargs,
        )

        # Transfer learned parameters only. Structural buffers (especially
        # ``edge_top_down``) are rebuilt from ``new_states`` by the new
        # HierarchicalGraphRSSM constructor and MUST NOT be copied from the
        # old architecture: pruning can remove/reorder nodes, making the old
        # edge indices invalid for the candidate graph.
        old_parameters = dict(old_gf.named_parameters())

        with torch.no_grad():
            for name, new_param in new_gf.named_parameters():
                old_param = old_parameters.get(name)
                if old_param is None:
                    continue

                old_tensor = old_param.detach().clone()
                if name in weight_masks:
                    old_tensor = old_tensor * weight_masks[name].to(old_tensor.dtype)

                if old_tensor.shape == new_param.shape:
                    new_param.copy_(old_tensor)
                elif old_tensor.ndim == new_param.ndim:
                    slices = tuple(
                        slice(0, min(o, n))
                        for o, n in zip(old_tensor.shape, new_param.shape)
                    )
                    new_param[slices].copy_(old_tensor[slices])
        return new_gf, new_states

    @staticmethod
    def _physically_compact_gf(gf: nn.Module) -> None:
        """
        Physically compresses `nn.Sequential` blocks in `gf` at the end of pruning:
          1. Removes vertical expansion layers (`identity_expand_*`) that have become zeroed out.
          2. Physically slices all hidden neurons whose input or output weights
             are entirely 0.0 (genuinely reduces RAM usage and compute time).
        """
        with torch.no_grad():
            # 1. Remove 100% zeroed vertical identity layers
            for mod in gf.modules():
                if isinstance(mod, nn.ModuleDict):
                    for _, seq in mod.items():
                        if isinstance(seq, nn.Sequential):
                            dead_layers = [
                                name for name, child in seq.named_children()
                                if name.startswith("identity_expand_")
                                and isinstance(child, nn.Linear)
                                and child.weight.abs().sum().item() == 0.0
                            ]
                            for name in dead_layers:
                                delattr(seq, name)

            # 2. Physically slice 100% dead hidden neurons in each Sequential
            for module in gf.modules():
                if not isinstance(module, nn.Sequential):
                    continue

                lin_indices = [i for i, m in enumerate(module) if isinstance(m, nn.Linear)]
                for pos in range(len(lin_indices) - 1):
                    curr = module[lin_indices[pos]]
                    nxt = module[lin_indices[pos + 1]]
                    if curr.out_features != nxt.in_features:
                        continue

                    # A neuron is alive if it both receives AND emits at least one non-zero signal
                    alive_out = curr.weight.abs().sum(dim=1) > 0
                    alive_in = nxt.weight.abs().sum(dim=0) > 0
                    keep = torch.where(alive_out & alive_in)[0]

                    # Keep at least 1 neuron to preserve signal flow continuity
                    if 0 < len(keep) < curr.out_features:
                        curr.weight = nn.Parameter(curr.weight[keep].clone())
                        if curr.bias is not None:
                            curr.bias = nn.Parameter(curr.bias[keep].clone())
                        curr.out_features = len(keep)

                        # Synchronize LayerNorm layers located between `curr` and `nxt`
                        for b_idx in range(lin_indices[pos] + 1, lin_indices[pos + 1]):
                            b_mod = module[b_idx]
                            if isinstance(b_mod, nn.LayerNorm):
                                b_mod.normalized_shape = (len(keep),)
                                if b_mod.weight is not None:
                                    b_mod.weight = nn.Parameter(b_mod.weight[keep].clone())
                                if b_mod.bias is not None:
                                    b_mod.bias = nn.Parameter(b_mod.bias[keep].clone())

                        nxt.weight = nn.Parameter(nxt.weight[:, keep].clone())
                        nxt.in_features = len(keep)


    @staticmethod
    def _sample_global_scores(
        score_dicts: Sequence[dict[Any, torch.Tensor]],
        sample_size: int,
    ) -> tuple[torch.Tensor, int]:
        """
        Draws a global representative sample, allocating the budget in
        proportion to each score tensor's number of elements.

        Sampling is performed with replacement for large tensors. The full
        tensor is retained when its allocation covers all its elements.
        Returned sample is moved to CPU float32 for quantile calculation.
        """
        score_tensors = [
            score.detach().reshape(-1)
            for score_dict in score_dicts
            for score in score_dict.values()
            if score.numel() > 0
        ]
        if not score_tensors:
            return torch.empty(0, dtype=torch.float32), 0

        total_elements = sum(t.numel() for t in score_tensors)
        sample_size = min(max(1, int(sample_size)), total_elements)

        if sample_size == total_elements:
            parts = [t.to(device="cpu", dtype=torch.float32) for t in score_tensors]
        else:
            raw = [sample_size * t.numel() / total_elements for t in score_tensors]
            allocations = [int(x) for x in raw]
            # Largest-remainder allocation, while ensuring every non-empty
            # tensor contributes when the budget permits it.
            if sample_size >= len(score_tensors):
                allocations = [max(1, n) for n in allocations]
            allocated = sum(allocations)

            if allocated > sample_size:
                order = sorted(
                    range(len(allocations)),
                    key=lambda i: allocations[i] - raw[i],
                    reverse=True,
                )
                for i in order:
                    while allocated > sample_size and allocations[i] > 1:
                        allocations[i] -= 1
                        allocated -= 1
            elif allocated < sample_size:
                order = sorted(
                    range(len(allocations)),
                    key=lambda i: raw[i] - allocations[i],
                    reverse=True,
                )
                cursor = 0
                while allocated < sample_size:
                    i = order[cursor % len(order)]
                    if allocations[i] < score_tensors[i].numel():
                        allocations[i] += 1
                        allocated += 1
                    cursor += 1

            parts = []
            for tensor, count in zip(score_tensors, allocations):
                if count <= 0:
                    continue
                if count >= tensor.numel():
                    sampled = tensor
                else:
                    indices = torch.randint(
                        0, tensor.numel(), (count,), device=tensor.device
                    )
                    sampled = tensor.index_select(0, indices)
                parts.append(sampled.to(device="cpu", dtype=torch.float32))

        sample = torch.cat(parts)
        sample = sample[torch.isfinite(sample)]
        if sample.numel() == 0:
            raise ValueError(
                "Taylor scores contain no finite values for quantile estimation."
            )
        return sample, total_elements

    @staticmethod
    def _estimate_quantile_adaptively(
        weight_scores: dict[str, torch.Tensor],
        state_scores: dict[tuple[str, str], torch.Tensor],
        fraction: float,
        *,
        initial_samples: int = 1_000,
        max_sample_fraction: float = 0.05,
        max_samples: int = 1_000_000,
        relative_tolerance: float = 1e-3,
        stable_checks_required: int = 2,
    ) -> tuple[float, int, int, bool]:
        """
        Estimates a quantile by progressively doubling a representative
        sample. Stops after repeated relative stability or at the hard cap.

        The cap is 5% of the total score population by default. This is a
        resource guard, not a statistical guarantee; if stability is not
        reached, the last estimate is used and reported.
        """
        if not 0.0 < max_sample_fraction <= 1.0:
            raise ValueError("max_sample_fraction must be in (0, 1].")
        if not 0.0 < fraction < 1.0:
            raise ValueError("fraction must be in (0, 1).")

        score_tensors = [
            score for d in (weight_scores, state_scores)
            for score in d.values() if score.numel() > 0
        ]
        total = sum(score.numel() for score in score_tensors)
        if total == 0:
            raise ValueError("No Taylor scores available for quantile estimation.")

        # Strict percentage cap, except that a population smaller than 20
        # cannot provide even one sample while remaining under 5%.
        if max_samples < 1:
            raise ValueError("max_samples must be >= 1.")
        cap = min(
            total,
            max(1, int(total * max_sample_fraction)),
            int(max_samples),
        )
        current_size = min(cap, max(1, int(initial_samples)))
        previous_threshold = None
        stable_checks = 0
        last_threshold = None
        used_samples = 0

        while True:
            sample, _ = OverfittingPruner._sample_global_scores(
                (weight_scores, state_scores), current_size
            )
            threshold = float(torch.quantile(sample, fraction).item())
            used_samples = int(sample.numel())

            if previous_threshold is not None:
                scale = max(
                    abs(previous_threshold), abs(threshold), 1e-12
                )
                relative_change = abs(threshold - previous_threshold) / scale
                if relative_change <= relative_tolerance:
                    stable_checks += 1
                else:
                    stable_checks = 0

                if stable_checks >= stable_checks_required:
                    return threshold, used_samples, total, True

            last_threshold = threshold
            if current_size >= cap:
                return last_threshold, used_samples, total, False

            previous_threshold = threshold
            current_size = min(cap, current_size * 2)

    def run(
        self,
        val_sequences: Sequence[Sequence[Any]],
        f_train: float | None = None,
    ) -> bool:
        """
        Diagnoses and prunes `self.agent` directly if needed.
        Returns `True` if the model was pruned, `False` otherwise.
        """
        gf = self.agent.gf
        states_template = self.agent.states_template
        observations_template = self.agent.observations_template
        gf_kwargs = self._get_gf_kwargs()

        f_val_initial = self._evaluate_candidate(gf, states_template, val_sequences)

        if f_train is not None:
            overfit_limit = f_train + abs(f_train) * (self.overfit_ratio_threshold - 1.0)
            if f_val_initial <= overfit_limit:
                print(
                    f"[OverfittingPruner] No overfitting detected "
                    f"(F_val={f_val_initial:.4f} <= {overfit_limit:.4f})."
                )
                return False

        f_val_limit = f_val_initial + abs(f_val_initial) * self.prune_tolerance
        print(
            f"[OverfittingPruner] Starting pruning | "
            f"Initial F_val={f_val_initial:.4f} | Limit={f_val_limit:.4f}"
        )

        weight_scores, state_scores = self.compute_taylor_scores(
            gf, states_template, val_sequences
        )
        if not weight_scores and not state_scores:
            return False

        best_gf = gf
        best_states = states_template
        was_pruned = False

        fraction = self.prune_step_ratio
        while fraction < 1.0:
            threshold, sample_count, total_score_count, stable = (
                self._estimate_quantile_adaptively(
                    weight_scores,
                    state_scores,
                    fraction,
                    initial_samples=self.quantile_initial_samples,
                    max_sample_fraction=self.quantile_max_sample_fraction,
                    max_samples=self.quantile_max_samples,
                    relative_tolerance=self.quantile_relative_tolerance,
                    stable_checks_required=self.quantile_stable_checks,
                )
            )
            print(
                f"[OverfittingPruner] Quantile sample: "
                f"{sample_count:,}/{total_score_count:,} "
                f"({sample_count / total_score_count:.2%})"
            )

            candidate_w_masks = {
                name: (score > threshold) for name, score in weight_scores.items()
            }
            candidate_s_indices = {
                key: torch.where(score > threshold)[0]
                for key, score in state_scores.items()
            }

            candidate_gf, candidate_states = self._rebuild_pruned_architecture(
                old_gf=gf,
                old_states=states_template,
                observations_template=observations_template,
                weight_masks=candidate_w_masks,
                kept_state_indices=candidate_s_indices,
                gf_kwargs=gf_kwargs,
            )

            f_val_candidate = self._evaluate_candidate(
                candidate_gf, candidate_states, val_sequences
            )
            print(f"  Quantile={fraction:.0%} | F_val={f_val_candidate:.4f}")

            if f_val_candidate <= f_val_limit:
                best_gf = candidate_gf
                best_states = candidate_states
                was_pruned = True
                fraction += self.prune_step_ratio
            else:
                print(
                    "[OverfittingPruner] Tolerance threshold exceeded; "
                    "keeping last valid model."
                )
                break

        if was_pruned:
            self._physically_compact_gf(best_gf)
            self.agent.gf = best_gf
            self.agent.states_template = best_states

        return was_pruned
