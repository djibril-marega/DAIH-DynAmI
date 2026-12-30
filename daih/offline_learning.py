from __future__ import annotations

from typing import Any, Sequence
import random

import torch
import torch.optim as optim

try:
    from torch.func import functional_call, vmap
except ImportError:
    functional_call = None
    vmap = None


class OfflineLearner:
    """
    Phase 1 of offline learning:
    Replays observation sequences in mini-batches to minimize
    variational free energy (F) via gradient descent until convergence.
    """

    def __init__(
        self,
        agent: Any,
        lr: float = 1e-3,
        batch_size: int = 32,
    ) -> None:
        if batch_size < 1:
            raise ValueError("batch_size must be greater than or equal to 1.")

        self.agent = agent
        self.lr = lr
        self.batch_size = batch_size

        parameters = [p for p in self.agent.gf.parameters() if p.requires_grad]
        if not parameters:
            raise RuntimeError("The generative model contains no trainable parameters.")
        self.optimizer = optim.Adam(parameters, lr=self.lr)

    # ------------------------------------------------------------------
    # Mini-batch handling and parallel execution (vmap)
    # ------------------------------------------------------------------

    def _iterate_batches(self, sequences: Sequence[Sequence[Any]], shuffle: bool = True):
        """Splits sequences into mini-batches without altering their internal temporal order."""
        indices = list(range(len(sequences)))
        if shuffle:
            random.shuffle(indices)

        for start in range(0, len(indices), self.batch_size):
            batch_indices = indices[start : start + self.batch_size]
            yield [sequences[i] for i in batch_indices]

    def _build_vmap_states(self, batched_mus: dict[str, dict[str, torch.Tensor]]):
        """Builds a lightweight dictionary containing only the state means."""
        states = {}
        for layer_name, layer_data in self.agent.states_template.items():
            groups = {}
            for group_name, group_data in layer_data["groups"].items():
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
        """Extracts an element at `index` from a nested structure."""
        if torch.is_tensor(tree):
            return tree[index]
        if isinstance(tree, dict):
            return {k: OfflineLearner._tree_index(v, index) for k, v in tree.items()}
        if isinstance(tree, tuple):
            return tuple(OfflineLearner._tree_index(v, index) for v in tree)
        if isinstance(tree, list):
            return [OfflineLearner._tree_index(v, index) for v in tree]
        return tree

    def _forward_batch(
        self,
        batched_mus: dict[str, dict[str, torch.Tensor]],
        batched_h: list[torch.Tensor],
    ):
        """Runs the generative model on the batch (vectorized via vmap or sequential fallback)."""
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
                return vmap(single_forward, in_dims=(None, None, 0, 0))(
                    params, buffers, batched_mus, batched_h
                )
            except (RuntimeError, NotImplementedError, TypeError):
                pass

        # Sequential fallback if vmap is unsupported by an operation in the graph
        outputs = []
        batch_size = batched_h[0].shape[0]
        for index in range(batch_size):
            single_states = self._build_vmap_states({
                layer: {group: values[index] for group, values in groups.items()}
                for layer, groups in batched_mus.items()
            })
            outputs.append(
                self.agent.gf(
                    single_states,
                    h_gru_list=[hidden[index] for hidden in batched_h],
                )
            )

        def stack_tree(items):
            first = items[0]
            if torch.is_tensor(first):
                return torch.stack(items, dim=0)
            if isinstance(first, dict):
                return {k: stack_tree([item[k] for item in items]) for k in first}
            if isinstance(first, tuple):
                return tuple(stack_tree([item[i] for item in items]) for i in range(len(first)))
            if isinstance(first, list):
                return [stack_tree([item[i] for item in items]) for i in range(len(first))]
            return first

        return stack_tree(outputs)

    # ------------------------------------------------------------------
    # Temporal replay and minimization of F
    # ------------------------------------------------------------------

    def _replay_batch(
        self,
        batch_sequences: Sequence[Sequence[Any]],
        train: bool = True,
    ) -> float:
        """Replays a mini-batch of trajectories and updates weights if `train=True`."""
        valid_sequences = [seq for seq in batch_sequences if len(seq) > 0]
        if not valid_sequences:
            return 0.0

        self.agent.gf.train(train)
        if train:
            self.optimizer.zero_grad(set_to_none=True)

        batch_size = len(valid_sequences)
        device = next(self.agent.gf.parameters()).device

        # Neutral initial state for each trajectory in the batch
        batched_mus = {
            layer_name: {
                group_name: group_data["distribution"].mu.detach()
                .unsqueeze(0)
                .expand(batch_size, *group_data["distribution"].mu.shape)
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
        sequence_lengths = [len(seq) for seq in valid_sequences]
        max_length = max(sequence_lengths)

        with torch.set_grad_enabled(train):
            for time_index in range(max_length):
                active_indices = [
                    i for i, seq in enumerate(valid_sequences) if time_index < len(seq)
                ]
                if not active_indices:
                    continue

                active_mus = {
                    layer: {group: values[active_indices] for group, values in groups.items()}
                    for layer, groups in batched_mus.items()
                }
                active_h = [hidden[active_indices] for hidden in batched_h]

                pred_futur, pred_hier, _, next_h = self._forward_batch(active_mus, active_h)

                # Update GRU memory for still-active sequences
                updated_h = []
                for previous, following in zip(batched_h, next_h):
                    updated = previous.clone()
                    updated[active_indices] = following
                    updated_h.append(updated)
                batched_h = updated_h

                for local_idx, batch_idx in enumerate(active_indices):
                    observation = valid_sequences[batch_idx][time_index]
                    loss_f = self.agent._compute_total_free_energy(
                        self._tree_index(pred_futur, local_idx),
                        self._tree_index(pred_hier, local_idx),
                        observation,
                    )

                    prev_loss = sequence_losses[batch_idx]
                    sequence_losses[batch_idx] = (
                        loss_f if prev_loss is None else prev_loss + loss_f
                    )
                    sequence_f_values[batch_idx] += float(loss_f.detach().item())

        normalized_losses = [
            loss / sequence_lengths[i]
            for i, loss in enumerate(sequence_losses)
            if loss is not None
        ]
        mean_loss = torch.stack(normalized_losses).mean()

        if train:
            mean_loss.backward()
            self.optimizer.step()

        return sum(
            sequence_f_values[i] / sequence_lengths[i] for i in range(batch_size)
        ) / batch_size

    def evaluate(self, sequences: Sequence[Sequence[Any]]) -> float:
        """Evaluates the average free energy over a set of sequences without training."""
        if not sequences:
            return 0.0

        total_f = 0.0
        total_sequences = 0

        with torch.no_grad():
            for batch in self._iterate_batches(sequences, shuffle=False):
                batch_f = self._replay_batch(batch, train=False)
                count = sum(1 for seq in batch if seq)
                total_f += batch_f * count
                total_sequences += count

        return total_f / max(1, total_sequences)

    def train_until_convergence(
        self,
        train_sequences: Sequence[Sequence[Any]],
        val_sequences: Sequence[Sequence[Any]] | None = None,
        max_epochs: int = 100,
        tol_conv: float = 1e-4,
        patience: int = 5,
    ) -> dict[str, Any]:
        """
        Trains the generative model on sequences until stabilization
        (change < `tol_conv` for `patience` epochs). Automatically reduces
        `lr` when oscillating around a plateau.
        """
        if not train_sequences:
            raise ValueError("The training set is empty.")
        if patience < 1:
            raise ValueError("patience must be greater than or equal to 1.")

        # Automatically dampens oscillations if the best F_train stagnates
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode="min",
            factor=0.5,
            patience=max(2, patience // 2),
        )

        history: dict[str, Any] = {"train_f": [], "val_f": [], "converged": False}
        prev_f_train = float("inf")
        stagnant_epochs = 0

        for epoch in range(1, max_epochs + 1):
            epoch_f_total = 0.0
            total_sequences = 0

            for batch in self._iterate_batches(train_sequences, shuffle=True):
                batch_f = self._replay_batch(batch, train=True)
                count = sum(1 for seq in batch if seq)
                epoch_f_total += batch_f * count
                total_sequences += count

            f_train = epoch_f_total / max(1, total_sequences)
            history["train_f"].append(f_train)
            scheduler.step(f_train)

            if val_sequences:
                f_val = self.evaluate(val_sequences)
                history["val_f"].append(f_val)
                print(f"[Epoch {epoch}/{max_epochs}] F_train = {f_train:.6g} | F_val = {f_val:.6g}")
            else:
                print(f"[Epoch {epoch}/{max_epochs}] F_train = {f_train:.6g}")

            if abs(prev_f_train - f_train) < tol_conv:
                stagnant_epochs += 1
                if stagnant_epochs >= patience:
                    history["converged"] = True
                    print(
                        f"[Convergence] Reached at epoch {epoch} "
                        f"(change < {tol_conv} for {patience} epochs)."
                    )
                    break
            else:
                stagnant_epochs = 0

            prev_f_train = f_train
        else:
            print(f"[Warning] Limit of {max_epochs} epochs reached without strict convergence.")

        self.agent.h_gru_list = None
        return history
