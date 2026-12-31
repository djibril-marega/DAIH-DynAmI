import torch
import math
import copy

import torch.nn as nn
from generative_model import HierarchicalGraphRSSM
import preprocessing, belief as belief, policy

from .offline_learning import OfflineLearner
from .overfitting_pruner import OverfittingPruner
from .underfitting_expander import UnderfittingExpander
from .checkpoint_manager import AgentSnapshot

class Agent_DAIH(nn.Module):
    def __init__(
            self,
            states_template: dict,
            observations_template: dict,
            preference_model,
            latent_dim: int = 64,
            mlp_hidden_dim: int = 128,
            in_mlp_layers: int = 2,
            out_mlp_layers: int = 2,
            enc_gnn_layers: int = 1,
            pred_gnn_layers: int = 1,
            gru_layers: int = 1,
            predict_motor: bool = True,
            pref_obs_names: list = None,
            max_horizon: int = 10,
            min_policies: int = 1,
            max_policies: int = 8,
            pool_scale: float = 1.0
        ):
        super().__init__()
        self.states_template = states_template
        self.observations_template = observations_template

        self.preference_model = preference_model
        self.pref_obs_names = pref_obs_names or []
        self.max_horizon = max_horizon
        self.min_policies = min_policies
        self.max_policies = max_policies
        self.pool_scale = pool_scale

        self.latent_dim = latent_dim
        self.mlp_hidden_dim = mlp_hidden_dim
        self.in_mlp_layers = in_mlp_layers
        self.out_mlp_layers = out_mlp_layers
        self.enc_gnn_layers = enc_gnn_layers
        self.pred_gnn_layers = pred_gnn_layers
        self.gru_layers = gru_layers
        self.predict_motor = predict_motor

        self.h_gru_list = None          # Persistent GRU temporal memory
        self.selected_next_h = None     # GRU memory from the best policy

        self.gf = HierarchicalGraphRSSM(
            states_template=states_template,
            observations_template=observations_template,
            latent_dim=latent_dim,
            mlp_hidden_dim=mlp_hidden_dim,
            in_mlp_layers=in_mlp_layers,
            out_mlp_layers=out_mlp_layers,
            enc_gnn_layers=enc_gnn_layers,
            pred_gnn_layers=pred_gnn_layers,
            gru_layers=gru_layers,
            predict_motor=predict_motor
        )

    def free_energy(self, state_prior, state_posterior, D_poresterior, pi_prior, obs, pi_obs, obs_pred):
            def complexity(state_posterior, state_prior, pi_obs, pi_prior):
                return (
                    torch.sum(
                        0.5 * pi_prior
                        * ((state_posterior + D_poresterior - state_prior) ** 2)
                    )
                    - torch.sum(0.5 * pi_obs)
                    - torch.sum(0.5 * torch.log(pi_prior))
                )
    
            def accuracy(obs, pi_obs, obs_pred):
                return torch.sum(-0.5 * pi_obs * ((obs - obs_pred) ** 2))
    
            return complexity(state_posterior, state_prior, pi_obs, pi_prior) - accuracy(obs, pi_obs, obs_pred)


    def update_beliefs(self, grads_map: dict, lr_mu: float = 0.05, lr_cov: float = 0.01, lr_pi: float = 0.01):
            """
            Applies one Euler step to all beliefs using the gradients already computed.
            """
            belief.euler_update_states(self.states_template, grads_map, lr_mu=lr_mu)
            belief.euler_update_state_covariances(self.states_template, grads_map, lr_cov=lr_cov)
            belief.euler_update_obs_precisions(self.observations_template, grads_map, lr_pi=lr_pi)

    def expected_free_energy(self, pi_priors: torch.Tensor, covariances: torch.Tensor, transition_cost: torch.Tensor) -> torch.Tensor:
        """
        Computes G(pi) element-wise:
        Expected ambiguity: sum(0.5 * ln(2*pi*e) - 0.5 * ln(pi_priors))
        Risk + Preference: sum(0.5 * ln(2*pi*e * covariances)) - V(f(mu))
        """
        log_2pi_e = math.log(2.0 * math.pi * math.e)

        def expected_ambiguity(pi_p):
            return torch.sum(0.5 * log_2pi_e - 0.5 * torch.log(pi_p + 1e-8))

        def risk(covs, v_pref):
            # `covs` has shape [R, C] (marginal variances) -> sum of log-variances
            log_det = torch.sum(torch.log(2.0 * math.pi * math.e * covs + 1e-8))
            return 0.5 * log_det - v_pref

        return expected_ambiguity(pi_priors) + risk(covariances, transition_cost)

    def policy_selection(self) -> float:
        """
        Generates and evaluates an independent policy pool FOR EACH GROUP,
        then assembles `selected_next_h` row by row using each group's winning GRU memory.
        """
        with torch.no_grad():
            device = next(self.gf.parameters()).device
            base_h = self.h_gru_list if self.h_gru_list is not None else self.gf.init_hidden(device=device)
            assembled_next_h = [torch.zeros_like(h) for h in base_h]

            total_best_G = 0.0

            for layer_name, layer_data in self.states_template.items():
                for group_name, group_data in layer_data['groups'].items():
                    key = f"{layer_name}__{group_name}"
                    node_idx = self.gf.key_to_idx[key]
                    dist = group_data['distribution']

                    # 1. Pool size based on this group's uncertainty
                    pool_size = policy.compute_pool_size(
                        dist, self.min_policies, self.max_policies, self.pool_scale
                    )

                    best_group_G = float('inf')
                    best_group_h_row = None

                    # 2. Simulate each candidate policy
                    for k in range(pool_size):
                        sim_states = policy.clone_states_light(self.states_template)
                        
                        sample_mu = dist.rsample()
                        if sample_mu.shape != dist.mu.shape:
                            sample_mu = sample_mu[0]  # Restores the exact shape (N, D)
                            
                        sim_states[layer_name]['groups'][group_name]['distribution'].mu = sample_mu


                        sim_h = [h.clone() for h in base_h]
                        cumulative_G = 0.0
                        first_step_h_row = None
                        prev_pred_hier = None

                        for step in range(self.max_horizon):
                            pred_futur, pred_hier, z_t, sim_h = self.gf(sim_states, h_gru_list=sim_h)

                            if step == 0:
                                first_step_h_row = [h[node_idx].clone() for h in sim_h]

                            # Compute G using the `expected_free_energy`
                            sim_dist = sim_states[layer_name]['groups'][group_name]['distribution']
                            pi_p = preprocessing.get_precision_from_dist(sim_dist)
                            covs = sim_dist.variance if getattr(sim_dist, 'variance', None) is not None else (1.0 / (pi_p + 1e-8))
                            v_pref = self.preference_model(pred_futur["layer_1"])

                            cumulative_G += self.expected_free_energy(pi_p, covs, v_pref).item()

                            # Feed predicted states into the next simulated step
                            for l_name, groups in pred_futur.items():
                                for g_name, mu_pred in groups.items():
                                    sim_states[l_name]['groups'][g_name]['distribution'].mu = mu_pred

                            # Early stopping (temporal derivative Dy < 1 or variance divergence)
                            if policy.check_stopping_conditions(
                                pred_hier, prev_pred_hier, sim_states, self.observations_template, self.pref_obs_names
                            ):
                                break
                            prev_pred_hier = pred_hier

                        if cumulative_G < best_group_G:
                            best_group_G = cumulative_G
                            best_group_h_row = first_step_h_row

                    # 3. Assemble the winning row into `assembled_next_h`
                    for gru_layer_idx in range(len(assembled_next_h)):
                        assembled_next_h[gru_layer_idx][node_idx] = best_group_h_row[gru_layer_idx]

                    total_best_G += best_group_G

            self.selected_next_h = assembled_next_h
            return total_best_G

    def _compute_total_free_energy(self, pred_futur: dict, pred_hier: dict, observations: dict) -> torch.Tensor:
        """
        Computes and sums Variational Free Energy F across all groups and children.
        """
        total_F = 0.0
        for layer_name, layer_data in self.states_template.items():
            for group_name, group_data in layer_data['groups'].items():
                dist = group_data['distribution']
                state_prior = pred_futur[layer_name][group_name]
                state_posterior = dist.mu
                D_posterior = preprocessing.get_D_posterior(state_posterior)
                pi_prior = preprocessing.get_precision_from_dist(dist)

                children = group_data['children']
                if len(children) == 0:
                    zero_obs = torch.zeros(1, device=state_posterior.device)
                    unit_pi = torch.ones(1, device=state_posterior.device)
                    total_F = total_F + self.free_energy(
                        state_prior, state_posterior, D_posterior, pi_prior,
                        obs=zero_obs, pi_obs=unit_pi, obs_pred=zero_obs
                    )
                else:
                    for child in children:
                        c_layer = child['layer_name']
                        c_group = child['group_name']
                        obs, pi_obs = preprocessing.get_child_obs_and_precision(
                            child, self.observations_template, self.states_template, observations
                        )
                        obs_pred = pred_hier[c_layer][c_group]
                        total_F = total_F + self.free_energy(
                            state_prior, state_posterior, D_posterior, pi_prior,
                            obs, pi_obs, obs_pred
                        )
        return total_F

    def compute_motor_action(self, pred_futur: dict, pred_hier: dict, observations: dict, lr_action: float = 0.1) -> dict:
        """
        Prepares motor observations with gradient tracking and evaluates F after the update
        des croyances et extrait la force motrice : a = - lr_action * (dF / dy_m).
        """
        obs_with_motor_grads = dict(observations)
        motor_tensors = {}

        for obs_name, obs_mod in self.observations_template.items():
            if getattr(obs_mod, 'is_motor', False):
                device = obs_mod.base_precision.device
                dtype = obs_mod.base_precision.dtype
                val = observations.get(obs_name, None)

                if val is not None:
                    y_m = val.clone().detach().to(device=device, dtype=dtype).requires_grad_(True)
                else:
                    y_m = torch.zeros(obs_mod.size, device=device, dtype=dtype, requires_grad=True)

                obs_with_motor_grads[obs_name] = y_m
                motor_tensors[obs_name] = y_m

        actions = {}
        if not motor_tensors:
            return actions

        # Compute F using the freshly updated beliefs
        total_F_updated = self._compute_total_free_energy(pred_futur, pred_hier, obs_with_motor_grads)

        motor_names = list(motor_tensors.keys())
        motor_inputs = list(motor_tensors.values())
        grads = torch.autograd.grad(
            outputs=total_F_updated,
            inputs=motor_inputs,
            allow_unused=True
        )

        for name, grad_ym in zip(motor_names, grads):
            if grad_ym is not None:
                actions[name] = -lr_action * grad_ym.detach()
            else:
                actions[name] = torch.zeros_like(motor_tensors[name])

        return actions

    def inference(self, observations: dict, lr_action: float = 0.1):
        # 1. Select the policy BEFORE updating beliefs
        best_G = self.policy_selection()

        # 2. Enable gradients on the actual beliefs
        belief_params = belief.enable_belief_grads(
            states_template=self.states_template,
            observations_template=self.observations_template
        )

        # Prepare motor observations with gradient tracking
        obs_for_F = dict(observations)
        motor_names, motor_inputs = [], []
        for obs_name, obs_mod in self.observations_template.items():
            if getattr(obs_mod, 'is_motor', False):
                device = obs_mod.base_precision.device
                dtype = obs_mod.base_precision.dtype
                val = observations.get(obs_name, None)
                y_m = (
                    val.clone().detach().to(device=device, dtype=dtype)
                    if val is not None
                    else torch.zeros(obs_mod.size, device=device, dtype=dtype)
                ).requires_grad_(True)
                obs_for_F[obs_name] = y_m
                motor_names.append(obs_name)
                motor_inputs.append(y_m)

        # 3. SINGLE forward pass through the generative model
        pred_futur, pred_hier, z_t, next_h = self.gf(
            self.states_template,
            h_gru_list=self.selected_next_h
        )
        self.h_gru_list = [h.detach() for h in next_h]

        # 4. SINGLE global F calculation
        total_F = self._compute_total_free_energy(pred_futur, pred_hier, obs_for_F)

        # 5. SINGLE backpropagation: simultaneously computes dF/d(beliefs) AND dF/d(y_m)
        all_inputs = belief_params + motor_inputs
        all_grads = torch.autograd.grad(
            outputs=total_F,
            inputs=all_inputs,
            allow_unused=True
        )

        # Separate belief gradients from motor gradients
        belief_grads = all_grads[:len(belief_params)]
        motor_grads = all_grads[len(belief_params):]

        # 6. Update beliefs via `update_beliefs`, then clear gradients
        grads_map = {param: grad for param, grad in zip(belief_params, belief_grads)}
        self.update_beliefs(grads_map)
        belief.disable_belief_grads(belief_params)

        # 7. Immediately extract motor actions : a = - lr_action * (dF / dy_m)
        motor_actions = {
            name: (-lr_action * grad.detach() if grad is not None else torch.zeros_like(inp))
            for name, inp, grad in zip(motor_names, motor_inputs, motor_grads)
        }

        return total_F.item(), best_G, motor_actions

    
    def offline(
        self,
        train_sequences: list,
        val_sequences: list | None = None,
        lr: float = 1e-3,
        batch_size: int = 32,
        max_epochs: int = 100,
        tol_conv: float = 1e-4,
        patience: int = 5,
        max_expansions: int = 2,
        min_gain_ratio: float = 0.05,
        prune_step_ratio: float = 0.10,
        prune_tolerance: float = 0.05,
        overfit_ratio_threshold: float = 1.25,
    ) -> dict:
        """Orchestrates self-adaptive offline learning."""

        expander = UnderfittingExpander(agent=self)
        snapshot = AgentSnapshot(agent=self)
        full_history = {"cycles": []}
        best_f_val = None

        for cycle in range(max_expansions + 1):
            print(f"\n=== [Offline] Cycle {cycle + 1}/{max_expansions + 1} ===")

            # Save snapshot before modification
            snapshot.save()

            # 1. Phase 1: Train on the current architecture
            learner = OfflineLearner(agent=self, lr=lr, batch_size=batch_size)
            cycle_history = learner.train_until_convergence(
                train_sequences=train_sequences,
                val_sequences=val_sequences,
                max_epochs=max_epochs,
                tol_conv=tol_conv,
                patience=patience,
            )

            final_f_train = cycle_history["train_f"][-1]
            was_pruned = False

            # 2. Phase 2A: Pruning (forced after expansion to clean up excess capacity, or if overfitting)
            if val_sequences:
                pruner = OverfittingPruner(
                    agent=self,
                    prune_step_ratio=prune_step_ratio,
                    prune_tolerance=prune_tolerance,
                    overfit_ratio_threshold=overfit_ratio_threshold,
                )
                was_pruned = pruner.run(
                    val_sequences=val_sequences,
                    f_train=None if cycle > 0 else final_f_train,
                )
                cycle_history["was_pruned"] = was_pruned
                curr_f_val = learner.evaluate(val_sequences)
            else:
                curr_f_val = final_f_train

            # 3. Check performance gain after an expansion (cycles > 0)
            if cycle > 0 and best_f_val is not None:
                rel_gain = (best_f_val - curr_f_val) / (abs(best_f_val) + 1e-8)
                if rel_gain < min_gain_ratio:
                    print(
                        f"[Offline] Insufficient expansion gain ({rel_gain:.2%} < {min_gain_ratio:.2%}). "
                        "Restoring previous optimal architecture."
                    )
                    snapshot.restore()
                    break
                print(f"[Offline] Expansion validated ({rel_gain:.2%} gain on F_val).")

            best_f_val = curr_f_val
            full_history["cycles"].append(cycle_history)

            # 4. Stopping condition or Phase 2B (Expansion)
            if (cycle == 0 and was_pruned) or cycle >= max_expansions:
                print("[Offline] Structural balance reached (neither underfitting nor overfitting).")
                break

            expander.run()

        self.h_gru_list = None
        self.selected_next_h = None
        return full_history