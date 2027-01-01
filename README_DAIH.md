# DAIH v2 — Deep Active Inference Hybrid

**Hierarchical Deep Active Inference Agent with Dynamic Planning and Adaptive Architecture**

DAIH v2 is an experimental PyTorch implementation of a hierarchical active-inference agent. It combines a temporal and hierarchical generative model (`HierarchicalGraphRSSM`), generalized coordinates of motion, sampled policy evaluation, proprioceptive motor control, and an offline learning process that can adapt the model's structural capacity.

The architecture is organized around three objectives:

1. Integrate policy selection into online inference through the minimization of Expected Free Energy, $G$.
2. Define the world model declaratively through observation modalities, state layers, and groups.
3. Adapt model capacity during offline learning through Taylor-score pruning when overfitting is detected and horizontal/vertical expansion when the model is underfitting.

> **Project status:** experimental research implementation. Numerical stability, learning behavior, structural adaptation, and task performance must be evaluated in the target environment. The equations below document the mathematical formulation associated with this version; implementation details such as tensor reductions and shape handling remain defined by the source code.

## Table of Contents

- [Overview](#overview)
- [World Model](#world-model)
  - [Observations and motor modalities](#observations-and-motor-modalities)
  - [Generalized internal states](#generalized-internal-states)
  - [Generative mechanisms](#generative-mechanisms)
- [Part I — Online Inference](#part-i--online-inference)
  - [Handling unavailable observations](#handling-unavailable-observations)
  - [Variational Free Energy](#variational-free-energy)
  - [Policy Selection and Expected Free Energy](#policy-selection-and-expected-free-energy)
  - [Prediction-horizon stopping conditions](#prediction-horizon-stopping-conditions)
  - [Proprioceptive motor control](#proprioceptive-motor-control)
- [Part II — Adaptive Offline Learning](#part-ii--adaptive-offline-learning)
  - [Temporal replay and free-energy minimization](#temporal-replay-and-free-energy-minimization)
  - [Overfitting reduction: Taylor-score pruning](#overfitting-reduction-taylor-score-pruning)
  - [Underfitting reduction: structural expansion](#underfitting-reduction-structural-expansion)
  - [Expansion validation and rollback](#expansion-validation-and-rollback)
- [Example Usage](#example-usage)
- [Requirements and Installation](#requirements-and-installation)
- [Project Structure](#project-structure)
- [Limitations and Validation](#limitations-and-validation)
- [License and Citation](#license-and-citation)

## Overview

At each online time step, the agent performs a closed inference cycle:

$$
\text{Preprocessing} \rightarrow \text{Policy planning} \rightarrow \text{Perceptual inference} \rightarrow \text{Motor action}
$$

The first state layer has the same observation-facing topology as the observation modalities. It is the interface through which sensory evidence, preferences, and motor-related variables influence inference. Higher state layers provide hierarchical context and temporal predictions.

## World Model

The world model is built from three types of information elements.

### Observations and motor modalities

Observation modalities are represented by `ObservationModality`. A modality can be scalar or a fixed-size vector and is associated with an observation precision, denoted by $\Pi_y$.

A modality declared with `is_motor=True` represents a proprioceptive or motor-related observation. Motor commands are obtained from the free-energy gradient with respect to these proprioceptive observations.

### Generalized internal states

Internal states are represented by `GeneralizedMatrixNormal`. Each state group stores a generalized belief matrix:

$$
\tilde{\mu} \in \mathbb{R}^{N \times D}
$$

where:

- $N$ is the number of entities represented by the group;
- $D$ is the order of generalized coordinates, such as position, velocity, and acceleration;
- $\Sigma_{\mathrm{row}}$ represents covariance across entities;
- $\Sigma_{\mathrm{col}}$ represents covariance across generalized coordinates within an entity.

This matrix-normal representation allows the model to represent dependencies both between entities and across generalized coordinates.

### Generative mechanisms

Three mechanisms operate on the world-model elements:

1. **Hierarchical and temporal generative model — `HierarchicalGraphRSSM`:** predicts future state evolution through a GRU-based temporal component and generates top-down predictions toward lower state layers and observations through graph-neural-network operations.
2. **Policy generation — `policy.py`:** represents a candidate action policy as a trajectory connecting an initial state to a target through intermediate states, denoted by $\pi$.
3. **Preference model — `preference_model`:** a user-defined mathematical function that evaluates the desirability of layer-1 states through a value function $V(\cdot)$.

## Part I — Online Inference

Online inference is orchestrated by `Agent_DAIH.inference(...)`.

### Handling unavailable observations

An observation that is missing (`None`) or contains invalid values (`NaN`) is handled during preprocessing. Its precision is lowered to a value close to zero, for example:

$$
\Pi_y \approx 10^{-6}
$$

This reduces the influence of unavailable sensory information on inference gradients without interrupting the inference cycle. For vector observations, the handling can be applied element-wise so that valid elements retain their configured precision.

### Variational Free Energy

The agent updates its internal beliefs by minimizing Variational Free Energy, $\mathcal{F}$. The generalized state dynamics and observation predictions contribute to the objective.

The formulation documented for this version is:

$$
\begin{aligned}
\mathcal{F}(\tilde{\mu}) ={}&
\left[
\frac{1}{2}
\left(D\tilde{\mu} + f(\tilde{\mu}) - \tilde{\mu}_{\mathrm{prior}}\right)^2
\Pi_{\mathrm{prior}}
- \frac{1}{2}\ln\left|\Pi_y\right|
- \frac{1}{2}\ln\left|\Pi_{\mathrm{prior}}\right|
\right] \\
&- \left[
-\frac{1}{2}
\left(\tilde{y} - g(\tilde{\mu})\right)^2
\Pi_y
\right]
\end{aligned}
$$

where:

- $\tilde{\mu}$ is the generalized internal belief;
- $D\tilde{\mu}$ denotes its generalized temporal derivative;
- $f(\tilde{\mu})$ is the predicted state dynamics;
- $\tilde{\mu}_{\mathrm{prior}}$ is the prior state prediction;
- $\Pi_{\mathrm{prior}}$ is the prior precision;
- $\tilde{y}$ is the generalized observation;
- $g(\tilde{\mu})$ is the predicted observation;
- $\Pi_y$ is the observation precision.

Belief updates use gradient-based Euler integration to reduce the free-energy objective. The exact tensor operations, normalization, and aggregation are implemented by the agent's free-energy and belief-update routines.

### Policy Selection and Expected Free Energy

The agent samples alternative policies, $\pi$, from the Gaussian state distributions using reparameterized sampling (`rsample`). Each candidate trajectory is simulated in a closed loop and evaluated using Expected Free Energy, $G$:

$$
G(\pi) =
\frac{1}{2}\ln(2\pi e)
- \frac{1}{2}\ln(\Pi_{\mathrm{prior}})
- \frac{1}{2}\ln(2\pi e\,\Sigma)
- V(f(\mu))
$$

Here, $\Sigma$ denotes predicted uncertainty and $V(f(\mu))$ is the preference value assigned to the predicted state. Candidate trajectories are compared using their accumulated expected-free-energy scores; the selected policy is the one with the lowest score under this convention.

The expression documents the scoring convention used by this project. Its interpretation depends on the precision and covariance definitions, the preference model's output, and the tensor reduction dimensions used by the implementation.

### Prediction-horizon stopping conditions

A candidate rollout stops when one of the following conditions is met.

**1. Goal or resolution condition**

The precision-weighted squared generalized temporal derivatives of generated observations fall below the unit sensor-resolution threshold:

$$
\sum_y (D y)^2 \cdot \Pi_y < 1
$$

**2. Critical uncertainty condition**

The cumulative predicted variance for preference-bearing observations exceeds the corresponding observation variance:

$$
\sum \Sigma_{\mathrm{obs}}^{\pi}
>
\sum \Sigma_{\mathrm{obs}}
$$

**3. Maximum horizon condition**

The rollout reaches the configured maximum horizon, `max_horizon`.

These conditions bound policy simulation and prevent a candidate trajectory from being extended indefinitely.

### Proprioceptive motor control

The immediate next state specified by the best policy, $\pi^*$, determines the motor intention. The agent obtains the motor command from the gradient of Variational Free Energy with respect to the proprioceptive motor observation $y_m$:

$$
a = -\frac{\partial \mathcal{F}}{\partial y_m}
$$

The resulting gradient-based command is associated with the corresponding motor observation modality. Its scaling and physical interpretation depend on the target actuator and environment.

## Part II — Adaptive Offline Learning

Offline learning consolidates the generative model from sequences of experienced observations and adapts the network's structural capacity. The described process does not rely on a fixed target free-energy threshold $F_{\min}$; it uses training/validation behavior and configured convergence and adaptation criteria.

### Temporal replay and free-energy minimization

`OfflineLearner` replays observation sequences in mini-batches. Batch evaluation is vectorized with `torch.func.vmap`, allowing sequences in a batch to be processed in parallel.

The learner minimizes the free-energy objective through gradient-based optimization. The documented optimizer and learning-rate scheduler are:

- Adam;
- `ReduceLROnPlateau`.

Training proceeds until the configured convergence conditions are reached, subject to the maximum training duration and other offline settings.

### Overfitting reduction: Taylor-score pruning

When validation free energy, $F_{\mathrm{val}}$, diverges excessively from training free energy, $F_{\mathrm{train}}$, `OverfittingPruner` identifies structural elements with low estimated influence and removes them progressively.

#### Taylor influence scores

The pruner estimates the influence of each structural element using first-order Taylor scores.

**Weights** $\omega$:

$$
S_\omega =
\left|
\frac{\partial \mathcal{F}}{\partial \omega}\cdot\omega
\right|
$$

**Internal states** $\mu_n$, excluding layer 1:

$$
S_{\mu_n} =
\left|
\frac{\partial \mathcal{F}}{\partial \mu_n}
\right|
$$

A low score indicates that a small change or removal of the corresponding element is estimated to have a relatively small first-order effect on free energy. These scores are estimates of local influence, not guarantees that removing an element will leave model behavior unchanged. The validation evaluation after each pruning trial remains the final acceptance criterion.

#### Why quantile-based pruning uses sampling

The complete collection of Taylor scores can contain millions of values. Concatenating every score into one large tensor solely to calculate a quantile can consume substantial memory and may cause operations such as `torch.quantile` to fail on very large tensors.

Instead, the pruner estimates the global score quantile from a representative sample. The sample budget is distributed proportionally to the number of scores in each non-empty weight or state tensor. This preserves the relative contribution of large and small tensors to the global score distribution. Scores are sampled with replacement when a tensor is larger than its allocation; the sample is transferred to CPU in `float32` for quantile calculation. The resulting threshold is then applied to **all original Taylor scores**, not only to sampled values. Sampling therefore limits the cost of estimating the threshold; it does not limit which parameters or states can be pruned.

#### Statistical reference: Dvoretzky–Kiefer–Wolfowitz inequality

The sampling strategy is motivated by the Dvoretzky–Kiefer–Wolfowitz (DKW) inequality. For an independent sample of size $n$ drawn from a distribution with cumulative distribution function $F$, and its empirical cumulative distribution function $F_n$, the inequality states:

$$
\Pr\left(
\sup_x \left|F_n(x)-F(x)\right| > \varepsilon
\right)
\leq 2e^{-2n\varepsilon^2}
$$

For a desired confidence level $1-\delta$, it is sufficient to choose:

$$
\boxed{
n \geq
\frac{\ln(2/\delta)}{2\varepsilon^2}
}
$$

Here, $\varepsilon$ is the maximum tolerated absolute error between the empirical and true cumulative probabilities, and $\delta$ is the probability of exceeding that error. This is a uniform bound on the empirical CDF (and therefore on quantile rank/probability); it is **not** a direct bound on the numerical distance between two quantile values. Translating rank error into a numerical threshold error also depends on the density and shape of the score distribution near the target quantile.

For example, with $\varepsilon=0.01$ and $\delta=0.01$ (99% confidence), the bound gives:

$$
n \geq
\frac{\ln(200)}{2(0.01)^2}
\approx 26\,492
$$

This provides a statistical reference for choosing sample sizes. The implementation additionally uses an adaptive empirical stopping rule, described below. It does not claim that the stability test itself is a formal DKW confidence guarantee.

#### Adaptive quantile estimation

For each pruning step, the quantile estimator:

1. Starts with `quantile_initial_samples` scores (default: 1,000).
2. Rebuilds a representative global sample, with proportional allocation across score tensors, and computes the requested quantile.
3. Doubles the sample size and estimates the quantile again.
4. Compares successive threshold estimates using the relative change:

$$
r =
\frac{|T_{2n}-T_n|}
{\max(|T_{2n}|,|T_n|,10^{-12})}
$$

5. Considers an estimate stable when $r$ is no greater than `quantile_relative_tolerance` (default: $10^{-3}$, or 0.1%). It stops after `quantile_stable_checks` consecutive stable comparisons (default: 2).
6. If stability is not reached, stops at the configured sample cap and uses the last estimate. This avoids spending unbounded time or memory trying to resolve an unfavourable score distribution.

The sample cap is:

$$
\boxed{
n_{\max} =
\min\left(
N,\;
\left\lfloor p_{\max}N \right\rfloor,\;
n_{\mathrm{absolute}}
\right)
}
$$

where $N$ is the total number of Taylor scores, $p_{\max}$ is `quantile_max_sample_fraction` (default: 5%), and $n_{\mathrm{absolute}}$ is `quantile_max_samples` (default: 1,000,000). The initial sample size and all these limits can be configured when constructing `OverfittingPruner`.

The relative-stability test is a practical stopping heuristic: it checks whether additional sampling is still changing the estimated threshold materially. It is not, by itself, a proof that the threshold is within a specified numerical error. The DKW inequality gives the statistical context for sample-size selection, while the adaptive check can stop earlier when the observed threshold is already stable. If the cap is reached, the log reports the number and fraction of scores sampled.

#### Applying the threshold and validating each pruning step

For a requested quantile $q$, the estimated threshold $T_q$ is applied to every original score:

- Weight entries with $S_\omega \leq T_q$ are marked for removal.
- State entities with $S_{\mu_n} \leq T_q$ are marked for removal, except for layer 1.

The pruner then rebuilds a candidate architecture and evaluates it on the validation sequences. Quantile pruning proceeds in progressive steps controlled by `prune_step_ratio` (default: 0.10): for example, 10%, 20%, 30%, and so on. A candidate is retained only while its validation free energy remains within the configured relative degradation margin, `prune_tolerance` (default: 5%) compared with the initial validation free energy. If a candidate exceeds that limit, the last valid architecture is kept.

Finally, inactive neurons and states are physically compacted in the rebuilt architecture rather than being left as zero-valued structures. Thus, sampling is used only to estimate the global threshold efficiently; the complete score collection is still considered when creating each pruning candidate, and validation performance decides whether that candidate is accepted.

### Underfitting reduction: structural expansion

When the model has converged without excessive overfitting but still appears to have insufficient capacity, `UnderfittingExpander` increases model capacity in two directions.

#### Horizontal expansion

- **Weights:** hidden neurons are duplicated with a small random perturbation. Weights in subsequent layers are divided by two to preserve the scale of the duplicated contribution; the first layer is not divided.
- **States:** entities in state groups outside layer 1 are duplicated, changing the entity count from $N$ to $2N$. The new entities are initialized with means near zero and variances near one.

#### Vertical expansion

- **Weights:** an identity layer of the same dimensionality is inserted at the output of each MLP block.
- **States:** a new upper hierarchical state layer is inserted, with a dimensionality equivalent to the lower layer and a low initial variance.

### Expansion validation and rollback

After expansion, the model is trained and evaluated again. If the relative validation-free-energy gain is lower than `min_gain_ratio`, the expansion is rolled back through `AgentSnapshot`, and the previously retained architecture is restored.

This validation step prevents an increase in model size from being accepted solely because it is structurally possible; the expanded architecture must provide sufficient validation improvement.

## Example Usage

The following example illustrates the main setup and call sequence. The observation dimensions and values are illustrative and should be adapted to the target environment.

```python
import torch
import torch.nn as nn

from state import init_world_states
from observation import ObservationModality
from agent import Agent_DAIH


# 1. Define a user-specified preference function.
class TargetPreference(nn.Module):
    def __init__(self, target_mu: torch.Tensor, precision: float = 1.0):
        super().__init__()
        self.register_buffer("target_mu", target_mu)
        self.precision = precision

    def forward(self, layer_1_states: dict) -> torch.Tensor:
        diff = layer_1_states["group_1"] - self.target_mu
        return -0.5 * self.precision * torch.sum(diff ** 2)


# 2. Define observation and motor modalities.
observations_template = {
    "obs1": ObservationModality(
        shape=torch.Size([600]),
        precision=torch.ones(600) * 10.0,
        is_motor=False,
    ),
    "obs2": ObservationModality(
        shape=torch.Size([]),
        precision=torch.tensor(5.0),
        is_motor=False,
    ),
    "obs_motor": ObservationModality(
        shape=torch.Size([]),
        precision=torch.tensor(2.0),
        is_motor=True,
    ),
}


# 3. Declare the hierarchical state configuration.
world_states_config = {
    "layer_1": {
        "layer": 1,
        "groups": {
            "group_1": {"state_size": 2, "cgm_size": 3},
            "group_2": {
                "cgm_size": 2,
                "children": [
                    {"layer_name": "observation", "group_name": "obs1"},
                    {"layer_name": "observation", "group_name": "obs2"},
                    {"layer_name": "observation", "group_name": "obs_motor"},
                ],
            },
        },
    },
    "layer_2": {
        "layer": 2,
        "groups": {
            "group_1": {
                "state_size": 2,
                "cgm_size": 2,
                "children": [
                    {"layer_name": "layer_1", "group_name": "group_1"},
                    {"layer_name": "layer_1", "group_name": "group_2"},
                ],
            },
        },
    },
}

states = init_world_states(
    world_states_config,
    observations=observations_template,
)

preference_model = TargetPreference(
    target_mu=torch.ones((2, 3)),
    precision=1.0,
)


# 4. Instantiate the DAIH agent.
agent = Agent_DAIH(
    states_template=states,
    observations_template=observations_template,
    preference_model=preference_model,
    pref_obs_names=["obs1", "obs2"],
    max_horizon=10,
)


# 5. Run offline consolidation.
train_sequences = [
    [
        {
            "obs1": torch.randn(600),
            "obs2": torch.tensor(1.0),
            "obs_motor": torch.tensor(0.0),
        }
        for _ in range(10)
    ]
    for _ in range(32)
]

val_sequences = [
    [
        {
            "obs1": torch.randn(600),
            "obs2": torch.tensor(1.0),
            "obs_motor": torch.tensor(0.0),
        }
        for _ in range(10)
    ]
    for _ in range(8)
]

history = agent.offline(
    train_sequences=train_sequences,
    val_sequences=val_sequences,
    batch_size=32,
    max_epochs=200,
)


# 6. Run one online inference step.
observations_t = {
    "obs1": torch.randn(600),
    "obs2": torch.tensor(1.2),
    "obs_motor": torch.tensor(0.0),
}

total_F, best_G, motor_actions = agent.inference(
    observations_t,
    lr_action=0.1,
)

print(
    f"F = {total_F:.3f} | G = {best_G:.3f} | "
    f"Motor action = {motor_actions['obs_motor'].item():.4f}"
)
```

## Requirements and Installation

- Python $\geq 3.10$
- PyTorch $\geq 2.0$ (for `torch.func.vmap` and `functional_call`)
- PyTorch Geometric (`torch_geometric`)

Install compatible PyTorch and PyTorch Geometric builds for your operating system and hardware. For a basic installation, the package names are:

```bash
pip install torch torch-geometric
```

The exact installation command may need to be adapted to the CUDA version and the PyTorch build selected for the target machine. Run the project example from the directory containing the source modules:

```bash
python test.py
```

## Project Structure

The main modules described by this architecture are:

| Module | Responsibility |
|---|---|
| `agent.py` | `Agent_DAIH`, online inference, free-energy evaluation, policy selection, and motor-command extraction. |
| `generative_model.py` | `HierarchicalGraphRSSM`, temporal state prediction, and hierarchical generative predictions. |
| `state.py` | `GeneralizedMatrixNormal` and hierarchical state initialization. |
| `observation.py` | Observation-modality definitions, including precision and motor metadata. |
| `policy.py` | Candidate policy generation, rollout evaluation, and expected-free-energy scoring. |
| `preference_model.py` | User-defined preference function and state-value evaluation. |
| `preprocessing.py` | Observation preparation and unavailable-value handling. |
| `offline_learning.py` | Sequence replay, optimization, pruning, and structural expansion. |

The table summarizes the architectural responsibilities. Exact class and function names should be checked against the current source tree when integrating the README with a particular checkout.

## Limitations and Validation

DAIH v2 is an experimental architecture. Before relying on its behavior in a real task, validate at least the following:

- **Free-energy implementation:** confirm that the implemented tensor operations, signs, normalization constants, precision terms, and reductions match the intended mathematical formulation.
- **Preference semantics:** verify the shape and optimization direction of the preference-model output and its contribution to $G$.
- **Horizon stopping:** test the generalized-derivative and uncertainty criteria across observation modalities with different units and scales.
- **Motor control:** validate gradient scaling, actuator limits, units, latency, and closed-loop stability in a safe environment.
- **Offline learning:** check sequence integrity, `vmap` compatibility, training/validation separation, convergence, and reproducibility.
- **Structural adaptation:** verify that pruning, compaction, horizontal expansion, vertical expansion, and rollback preserve graph connectivity and state semantics.
- **Generalization:** evaluate the trained agent on held-out sequences and task conditions rather than relying only on training free energy.

The mathematical expressions in this document describe the project's stated formulation. They should not be interpreted as a proof of convergence, a guarantee of optimal behavior, or a claim that every alternative active-inference formulation is mathematically interchangeable with this implementation.

## License and Citation

### License

This project is distributed under the MIT License. See the
[`LICENSE`](LICENSE) file for the terms of use, modification, and
redistribution.

### Theoretical inspirations

The development of this project draws in particular on the following works on active inference, dynamic planning, and sophisticated inference:

- Parr, T., Pezzulo, G. & Friston, K. J. — **Active Inference: The Free Energy Principle in Mind, Brain, and Behavior.** [MIT Press](https://direct.mit.edu/books/oa-monograph/5299/Active-InferenceThe-Free-Energy-Principle-in-Mind)
- **Dynamic Planning in Active Inference.** [arXiv:2402.11658](https://arxiv.org/abs/2402.11658)
- **Sophisticated Inference.** [arXiv:2006.04120](https://arxiv.org/abs/2006.04120)

---

**DAIH-DynAmI**: an experimental hybrid active inference framework combining online inference, amortized policy generation, reflex motor control, and offline architectural learning.
