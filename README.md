# DAIH-DynAmI

**Deep Active Inference Hybrid Framework with Dynamic Planning Horizon
and Amortized Active Inference**

DAIH is an experimental PyTorch agent architecture for deep active inference. This version combines a hierarchical graph-based generative model, continuous belief inference, sampled policy evaluation over a bounded prediction horizon, gradient-based motor control, and a dedicated offline learning process. Its guiding principle is to find actions that are sufficiently consistent with the agent's generative model within a limited computational budget, rather than exhaustively exploring every possible policy.

> **Project status:** research prototype under testing and validation. The online inference pipeline and the offline learning architecture are implemented in the codebase. Numerical behavior, inference quality, learning stability, and the effects of automatic architectural changes must still be evaluated in the target environment.

## Table of Contents

- [Objectives](#objectives)
- [Model Principles](#model-principles)
  - [Generative model](#generative-model)
  - [World-model information elements](#world-model-information-elements)
  - [Hierarchical internal states](#hierarchical-internal-states)
  - [Generalized matrix-normal beliefs](#generalized-matrix-normal-beliefs)
  - [Preference model](#preference-model)
- [Software Architecture](#software-architecture)
- [Part I — Online Inference](#part-i--online-inference)
  - [Observation and State Initialization](#observation-and-state-initialization)
  - [Preprocessing and Missing Observations](#preprocessing-and-missing-observations)
  - [Inference and Belief Updating](#inference-and-belief-updating)
  - [Variational Free Energy](#variational-free-energy)
  - [Policy Selection](#policy-selection)
  - [Expected Free Energy](#expected-free-energy)
  - [Prediction Horizon and Stopping Conditions](#prediction-horizon-and-stopping-conditions)
  - [Reflex Motor Control](#reflex-motor-control)
  - [Running Online Inference](#running-online-inference)
- [Part II — Offline Learning](#part-ii--offline-learning)
  - [Purpose and Sequence Memories](#purpose-and-sequence-memories)
  - [Sequence Replay and Free-Energy Minimization](#sequence-replay-and-free-energy-minimization)
  - [Taylor-Score Pruning](#taylor-score-pruning)
  - [Structural Expansion](#structural-expansion)
  - [Graph Reconstruction After Expansion](#graph-reconstruction-after-expansion)
  - [Offline Configuration and Execution](#offline-configuration-and-execution)
- [Main Parameters](#main-parameters)
- [Main Implementation Modules](#main-implementation-modules)
- [Installation and Execution](#installation-and-execution)
- [Limitations and Items to Verify](#limitations-and-items-to-verify)
- [Theoretical Background and References](#theoretical-background-and-references)
- [License and Citation](#license-and-citation)

## Objectives

The project explores an agent architecture based on the following ideas:

1. **Continuous perceptual inference:** adjust beliefs to reduce discrepancies between observations and predictions from the generative model.
2. **Hierarchical internal states:** organize latent states through explicit dependencies and layer metadata, allowing higher levels to provide predictions to lower levels.
3. **Generalized state representations:** represent multiple generalized-motion coordinates in a structured state distribution.
4. **Amortized decision-making:** generate a bounded set of candidate policy continuations instead of systematically traversing the entire policy space.
5. **Predictive evaluation:** simulate the consequences of candidate continuations and evaluate them using expected free energy.
6. **Fast motor control:** derive motor commands from gradients of variational free energy with respect to motor/proprioceptive observations.
7. **Offline model learning:** replay sequences collected during interaction, optimize the generative model, prune parameters with low estimated influence, and expand model capacity when learning stagnates.

The central design hypothesis is that an agent operating in a dynamic environment must make decisions under time and computational constraints. A sufficiently good and internally consistent solution may be preferable to an expensive exhaustive search. The implementation therefore separates interaction-time inference from offline optimization.

## Model Principles

### Generative model

The model is described through latent states, observations, and functions associated with the graph:

- `f`: temporal prediction of internal states;
- `g`: hierarchical prediction of observations or child-level quantities from states;
- `p`: policy-related generation/evaluation components;
- `V`: preference/value contribution used by expected-free-energy evaluation;
- `parents` and child links: explicit hierarchical dependencies;
- `layer`: metadata identifying the level of a state group in the hierarchy.

The current implementation uses `HierarchicalGraphRSSM` in `generative_model.py`. It combines multilayer perceptron adapters, GraphSAGE graph operations, and GRU temporal memory. The model provides temporal predictions (`pred_futur`) and downward hierarchical predictions (`pred_hier`). The graph is built from observation and state templates; graph construction and neural computation are separate responsibilities.

The names above describe conceptual roles. They should not be interpreted as evidence that every mathematical formulation in the theoretical literature is reproduced identically by the implementation.

### World-model information elements

The current code distinguishes three main kinds of information:

1. **Observations:** sensory modalities represented as scalar or fixed-size one-dimensional tensors.
2. **Motor observations:** observation modalities marked with `is_motor=True`. They represent motor/proprioceptive feedback and are used as differentiable variables when extracting motor commands.
3. **Internal states:** grouped latent variables arranged in hierarchical layers. They encode the agent's internal representation of observations and their temporal dynamics.

An observation modality is described by `ObservationModality` in `observation.py`. It stores static modality metadata such as its shape, nominal precision, unavailable-sensor precision, and motor flag. It does not store a time-varying observation value.

### Hierarchical internal states

The world model is initialized with `init_observations(...)` and `init_world_states(...)` from `model.py`.

Each state layer contains named groups. A group specifies its state size, the number of generalized-motion coordinates (`cgm_size`), and optionally its child dependencies. A child can refer either to an observation group or to a group in a lower state layer. This makes the hierarchy explicit in the configuration rather than relying only on tensor ordering.

The first state layer (`layer_1`) is the sensory-level representation. The preference model receives predicted `layer_1` states. Motor observations are connected through the observation hierarchy like other observation modalities, while their `is_motor` flag enables the motor-command path.

The graph builder derives graph indices, node relationships, and the topology consumed by the generative model. When the architecture changes during offline learning, the graph must be rebuilt so that graph indices and neural adapters remain synchronized.

### Generalized matrix-normal beliefs

The implementation represents state beliefs with `GeneralizedMatrixNormal` in `state.py`. Its mean `mu` is matrix-valued and is accompanied by row and column covariance structures. The generalized-motion coordinate dimension is represented along the final dimension.

This distribution is used by the belief-update routines to represent uncertainty over state values. The covariance factors are not arbitrary unconstrained matrices: the update code projects covariance-related quantities back to symmetric positive-definite matrices and synchronizes their Cholesky factors. These constraints are important because subsequent sampling and uncertainty calculations depend on valid covariance structures.

The exact dimensions of a belief are determined by the state group's configured size and generalized-coordinate size. The initialization functions and graph/model adapters must agree on those dimensions.

### Preference model

The current implementation exposes a user-defined preference interface through `BasePreferenceModel` in `preference_model.py`. The included `ExampleTargetPreference` provides an example in which states closer to a target receive a higher preference score.

The agent's expected-free-energy calculation uses the preference-model output as the value term `V`. This interface means that preference semantics are supplied by the application or by a concrete preference-model implementation; they are not hard-coded as one universal objective. The returned value must have the shape and optimization direction expected by the scoring code.

## Software Architecture

The main entry point is the `Agent_DAIH` class in `agent.py`. It coordinates model initialization, online inference, policy selection, motor-command extraction, and access to offline learning. The implementation is divided into the following modules:

| Module / component | General responsibility |
|---|---|
| `Agent_DAIH` (`agent.py`) | Coordinates online inference, policy selection, free-energy evaluation, motor commands, and the offline-learning entry point. |
| `model.py` | Validates and initializes observation modalities and hierarchical state templates. |
| `observation.py` | Defines the static descriptor for an observation modality, including shape, precision, and motor metadata. |
| `state.py` | Defines the `GeneralizedMatrixNormal` state-belief distribution. |
| `generative_model.py` | Implements `HierarchicalGraphRSSM`, its MLP adapters, GraphSAGE graph operations, GRU temporal memory, and hierarchical/temporal predictions. |
| `graph_builder.py` | Builds and rebuilds graph topology, graph indices, adapters, and graph-related structures after architecture changes. |
| `preprocessing.py` | Prepares observations and state-related quantities, handles missing values, and computes quantities needed by inference. |
| `belief.py` | Provides gradient activation, Euler-style belief updates, covariance constraints, and precision updates. |
| `policy.py` | Handles policy candidate-pool sizing, simulation copies, expected-free-energy scoring, and rollout stopping conditions. |
| `preference_model.py` | Defines the preference-model interface and an example target preference. |
| `offline_learning.py` | Replays sequences, optimizes model parameters, validates performance, prunes parameters, and performs structural expansion. |
| `test.py` | Provides an end-to-end example of model construction, online inference, and offline learning. |

# Part I — Online Inference

Online inference is the interaction-time process. It receives observations, updates state beliefs, evaluates candidate policy continuations, derives motor commands where applicable, and returns quantities that the application can use to act. Experience can subsequently be collected into sequences for the separate offline-learning process described in Part II.

## Observation and State Initialization

The initialization process has two stages. First, observation modalities are declared. Second, hierarchical state groups are declared and linked to observations or lower-level state groups.

### Defining observation modalities

`init_observations(...)` receives a mapping from modality names to their tensor sizes or to dictionaries containing modality options. A basic modality can be declared with a `torch.Size`. A modality requiring additional configuration can specify a `size`, a precision, and the `is_motor` flag.

For example:

```python
import torch
from model import init_observations, init_world_states

observations_config = {
    "image": torch.Size([600]),
    "position": torch.Size([2]),
    "motor_feedback": {
        "size": torch.Size([2]),
        "precision": torch.tensor([5.0, 5.0]),
        "is_motor": True,
    },
}

observations_template = init_observations(observations_config)
```

The example declares one 600-element observation, one two-element position observation, and one two-element motor-feedback observation. The motor flag does not change the modality into a separate state type; it marks the observation for the motor-command extraction path.

### Defining hierarchical state groups

A state configuration is organized by layer and group. The following example creates a sensory group in the first layer and a context group in the second layer:

```python
world_states_config = {
    "layer_1": {
        "layer": 1,
        "groups": {
            "sensory": {
                "state_size": 2,
                "cgm_size": 3,
                "children": [
                    {"layer_name": "observation", "group_name": "image"},
                    {"layer_name": "observation", "group_name": "position"},
                    {"layer_name": "observation", "group_name": "motor_feedback"},
                ],
            }
        },
    },
    "layer_2": {
        "layer": 2,
        "groups": {
            "context": {
                "state_size": 2,
                "cgm_size": 2,
                "children": [
                    {"layer_name": "layer_1", "group_name": "sensory"}
                ],
            }
        },
    },
}

states_template = init_world_states(
    world_states_config,
    observations=observations_template,
)
```

A group can infer its row count from its children when the configuration permits it. The exact shape constraints are enforced by the initialization functions. In particular, the declared state dimensions, generalized-coordinate dimensions, child dimensions, and adapter dimensions must remain compatible.

## Preprocessing and Missing Observations

Preprocessing connects the application's observation dictionary and the initialized templates to the generative-model and inference interfaces. It prepares tensors and precision values in the forms expected by the model.

### Unavailable observations

An unavailable observation can be supplied as `None`. The preprocessing layer substitutes a zero-valued tensor and lowers its precision to the modality's `unavailable_precision`, so that the placeholder has little influence on inference.

For vector observations, `NaN` values are handled element-wise. Masked entries are replaced with zero and assigned the unavailable precision, while valid elements retain their configured precision. This permits partial vector observations without treating the entire modality as missing.

The replacement value is not intended to be interpreted as a real sensory measurement. Its reduced precision is what limits its contribution to the inference objective.

### Precision and observation influence

Observation precision controls the influence of prediction errors in the free-energy calculation. Higher precision gives a discrepancy greater weight; unavailable or masked values receive a reduced precision. Precision configuration therefore affects both belief inference and stopping logic that uses precision-weighted observation-prediction changes.

The application should ensure that precision tensors are compatible with the corresponding observation shapes and that configured bounds prevent invalid numerical values.

## Inference and Belief Updating

Online inference is performed by:

```python
Agent_DAIH.inference(observations, lr_action=...)
```

At a high level, an inference call performs the following operations:

1. Selects a candidate policy independently for each state group.
2. Enables gradient tracking on the current state beliefs and motor-observation values as required.
3. Runs the generative model to obtain temporal and hierarchical predictions.
4. Computes the total variational free energy.
5. Backpropagates to obtain gradients for state beliefs and motor observations.
6. Updates beliefs using Euler-style gradient steps.
7. Converts motor-observation gradients into motor commands.

The method returns three values:

```python
total_F, best_G, motor_actions = agent.inference(current_observations)
```

`total_F` is the evaluated total variational free energy, `best_G` contains the selected expected-free-energy score information, and `motor_actions` maps motor-observation names to command tensors. The exact values and structures are defined by the implementation in `agent.py` and `policy.py`.

### Variational Free Energy

The agent evaluates variational free energy from state-dynamics prediction errors and hierarchical observation-prediction errors. The calculation is performed by `Agent_DAIH.free_energy(...)` and aggregated by `_compute_total_free_energy(...)`.

The conceptual decomposition is:

$$
F = F_{\mathrm{complexity}} - F_{\mathrm{accuracy}}
$$

The complexity term penalizes deviations from dynamic priors, while the accuracy term rewards agreement between predicted and observed child values, weighted by their precisions. This decomposition is a conceptual description of the objective; the exact tensor operations, normalization, and aggregation are implemented in the code.

Belief means, covariance factors, and observation precisions are updated through the functions in `belief.py`. Covariance updates are projected back to symmetric positive-definite matrices and their Cholesky factors are synchronized. This is necessary to keep the distribution usable for subsequent calculations and sampling.

### Belief updates

Belief updates use gradients of the evaluated free-energy objective. At a conceptual level, an Euler-style update for a belief parameter can be written as:

$$
\mu_{t+\Delta t} = \mu_t - \eta_\mu \frac{\partial F}{\partial \mu_t}
$$

where `eta_mu` represents the effective update scale used by the implementation. This expression illustrates the gradient-descent component of the update; the concrete code also accounts for the generalized state representation and covariance-related quantities.

The update is performed on the current beliefs rather than by retraining the generative-model parameters during every interaction step. Parameter learning is handled by the offline learner.

## Policy Selection

`Agent_DAIH.policy_selection()` evaluates a candidate pool for each state group. Candidate-pool sizing depends on the group's uncertainty and is bounded by `min_policies` and `max_policies`, with `pool_scale` controlling the scaling.

Each candidate starts from a sampled state belief and is rolled forward through `HierarchicalGraphRSSM`. Predicted states are fed back into the simulated state templates for subsequent steps. This allows a candidate to be evaluated as a trajectory of predicted states rather than as a single isolated prediction.

The candidate with the lowest cumulative expected-free-energy score is selected. The selected candidate's first-step GRU state is retained and used by the next online generative-model pass.

### Expected Free Energy

The current implementation scores predicted trajectories using an expected-free-energy expression combining expected ambiguity, predictive uncertainty, and preference value:

$$
G = \underbrace{\frac{1}{2}\sum\left(\ln(2\pi e)-\ln \Pi_{\mathrm{prior}}\right)}_{\text{expected ambiguity}}
+ \underbrace{\frac{1}{2}\sum\ln(2\pi e\,\Sigma)-V(f(\mu))}_{\text{risk and preference}}
$$

Here, `Pi_prior` denotes prior precision terms, `Sigma` denotes predicted state uncertainty, and `V` is the value returned by the configured preference model. The summations follow the tensor structure used by the implementation.

The expression is included to document the implemented scoring convention. It should not be assumed to be interchangeable with every alternative expected-free-energy decomposition used in the active-inference literature. In particular, the semantics of `V`, the sign convention, and the reduction dimensions must be checked when implementing a custom preference model.

### Candidate evaluation

The policy module creates simulation copies so that candidate rollouts can be evaluated without overwriting the live state templates. Each candidate is propagated through the generative model over successive prediction steps. Predicted state values are inserted into the simulated templates and used as the starting point for the next step of that candidate's rollout.

The candidate pool is bounded rather than exhaustive. The lower and upper limits are controlled by `min_policies` and `max_policies`; `pool_scale` controls how uncertainty affects the requested pool size. This is intended to keep online computation bounded while still allowing uncertainty to influence the amount of candidate exploration.

## Prediction Horizon and Stopping Conditions

The rollout is bounded by `max_horizon`. It can stop earlier when either of the implemented stopping conditions is met. These conditions are computational criteria evaluated from model predictions; they are not guarantees that an external task objective has been achieved.

### Goal-resolution condition

The implementation evaluates the change between consecutive hierarchical observation predictions, weighted by observation precision. Motor modalities are excluded. The condition is:

$$
\sum_y (D y)^2 \Pi_y < 1
$$

where `D y` denotes the change between consecutive predictions and `Pi_y` denotes the corresponding observation precision. When the weighted prediction change falls below the threshold, the rollout can terminate early because the predicted hierarchical observations have sufficiently stabilized according to this criterion.

### Uncertainty condition

The implementation also compares the total predicted state variance with a reference variance derived from the configured preference-bearing observation modalities (`pref_obs_names`):

$$
\sum \Sigma_{\mathrm{predicted}} >
\sum_{y\in\mathcal{P}}\Sigma_y
$$

Here, `P` denotes the configured preference-bearing observation modalities. The rollout stops when the total predicted state variance exceeds the reference variance of those modalities. This condition is an implementation-specific uncertainty threshold and should be interpreted in the context of the model's tensor dimensions and configured modalities.

## Reflex Motor Control

Motor modalities are observation modalities with `is_motor=True`. Their values are treated as differentiable inputs when free energy is evaluated. The motor command is obtained from the free-energy gradient:

$$
a = -\eta_a \frac{\partial F}{\partial y_m}
$$

where `y_m` is the motor/proprioceptive observation and `eta_a` is `lr_action`. The returned dictionary maps motor observation names to command tensors.

This mechanism produces a gradient-based command signal. The application remains responsible for translating the tensor into actuator-specific controls, selecting physical units, applying limits, and handling latency and safety constraints. The mathematical command expression does not by itself provide actuator calibration or a safety controller.

## Running Online Inference

A minimal interaction loop must provide an observation dictionary whose keys correspond to the initialized observation modalities. A typical call is:

```python
current_observations = {
    "image": image_tensor,
    "position": position_tensor,
    "motor_feedback": motor_feedback_tensor,
}

total_F, best_G, motor_actions = agent.inference(
    current_observations,
    lr_action=1e-2,
)
```

The tensors must have the shapes and device expected by the initialized modalities and model. Missing modalities can be represented by `None`; individual missing vector elements can be represented by `NaN` where supported by preprocessing. The application should inspect and validate returned motor commands before passing them to a physical system.

# Part II — Offline Learning

Offline learning is exposed through `Agent_DAIH.offline(...)` and implemented by `OfflineLearner` in `offline_learning.py`. It is separate from the interaction-time belief updates and uses sequences of observations collected by the application.

## Purpose and Sequence Memories

The offline process has two complementary objectives: fit the generative dynamics to experienced sequences, then adapt model capacity to avoid unnecessary complexity or a structural capacity ceiling.

Each sequence is a time-ordered list of observation dictionaries. Training and validation sequences are supplied separately. Keeping temporal order within each sequence is important because the learner replays the observations through the temporal and hierarchical model.

The offline interface accepts the sequences directly; the application is responsible for collecting, organizing, and supplying the data. The implementation does not imply a particular external storage backend or a persistent sharded-memory service.

## Sequence Replay and Free-Energy Minimization

The learner replays training sequences through the generative model and minimizes accumulated variational free energy using gradient descent. Mini-batches contain multiple sequences, while temporal order within each sequence is preserved.

A typical call is:

```python
agent.offline(
    train_sequences=train_sequences,
    val_sequences=validation_sequences,
    lr=1e-3,
    batch_size=32,
    diag_steps=20,
    f_min_target=10.0,
)
```

Where supported by the installed PyTorch operations, the learner uses `torch.func.vmap` for batched execution. It falls back to sequential execution when graph operations do not support vectorization. Validation free energy (`F_val`) is evaluated without parameter updates and is used to assess whether a candidate optimization or pruning step should be retained.

Training and validation data should be kept separate. Reusing the same sequences for both roles weakens the ability of validation free energy to detect overfitting or harmful structural changes.

## Taylor-Score Pruning

The learner estimates parameter influence using a Taylor-style score:

$$
I(\omega) = \left|\omega \frac{\partial F}{\partial \omega}\right|
$$

where `omega` is a model parameter and `F` is the free-energy objective used by the learner. Parameters with lower influence scores are treated as less important candidates for pruning.

Pruning proceeds progressively in quantile-based steps. Each trial starts from the last accepted model. A trial is rolled back when validation free energy exceeds the configured tolerance relative to its initial value. This acceptance check is intended to limit damage from removing parameters that appear locally unimportant but are needed by the validation sequences.

The principal pruning controls include `prune_tolerance` and `prune_step_ratio`. The resulting architecture should still be evaluated on task-specific data: a Taylor score is a local sensitivity estimate, not a proof that a parameter is globally redundant.

## Structural Expansion

When training stagnates above the configured `f_min_target`, the learner can expand the model and retrain it. The current implementation supports horizontal and vertical expansion. The number of expansion operations is bounded by `max_expansions`.

### Horizontal expansion

Horizontal expansion increases capacity within eligible existing model blocks. The current implementation:

- doubles hidden dimensions in eligible sequential neural-network blocks;
- duplicates parameters with a small perturbation;
- adjusts intermediate normalization layers and downstream input dimensions;
- divides duplicated downstream weights by two to preserve the scale of the combined signal;
- expands state distributions, except for the first state layer, with additional near-neutral state dimensions.

This operation increases representational width while retaining the broad layer organization. The exact set of modules that can be expanded depends on their structure and on the expansion logic in `offline_learning.py`.

### Vertical expansion

Vertical expansion increases the depth of the model's hierarchy. The current implementation:

- adds identity transformations to eligible sequential model blocks;
- adds a new state layer above the existing hierarchy, initialized with a small variance.

The new layer is intended to add representational capacity while initially perturbing the existing computation as little as possible. Its usefulness must be assessed through subsequent training and validation.

### Retraining after expansion

After an expansion, the expanded model is retrained. It can then be pruned using the same Taylor-score procedure. Expansion and pruning are therefore complementary: expansion adds capacity when the current model appears insufficient, while pruning removes parameters that have low estimated influence subject to validation checks.

Structural adaptation is experimental. It should be validated against the application's state semantics, observation configuration, custom modules, and model interfaces.

## Graph Reconstruction After Expansion

After a structural change, `graph_builder.rebuild_graph_structure(...)` synchronizes graph indices, adapters, edges, and recurrent/GNN topology. Rebuilding is necessary because adding state dimensions or a state layer changes the graph consumed by the generative model.

A successful tensor-level expansion is not sufficient on its own: graph topology and neural adapters must also describe the expanded architecture. Any application code that assumes a fixed number of states, layers, or dimensions should be reviewed after expansion.

## Offline Configuration and Execution

The public entry point accepts training and validation sequences and optimization controls. The main example is:

```python
agent.offline(
    train_sequences=train_sequences,
    val_sequences=validation_sequences,
    lr=1e-3,
    batch_size=32,
    diag_steps=20,
    f_min_target=10.0,
)
```

The offline learner also exposes controls for stagnation detection, overfitting detection, pruning, expansion noise, vertical-layer initialization, and the maximum number of expansions. Their defaults are defined in `OfflineLearner.__init__` and `Agent_DAIH.offline(...)`; consult those definitions when changing the training process.

The application should monitor training free energy, validation free energy, accepted and rejected pruning trials, expansion events, and numerical failures. A reduction in training free energy alone does not establish improved generalization.

# Main Parameters

The `Agent_DAIH` constructor exposes the following principal parameters:

| Parameter | Default | Description |
|---|---:|---|
| `latent_dim` | `64` | Latent feature dimension used by the generative model. |
| `mlp_hidden_dim` | `128` | Hidden width of MLP components. |
| `in_mlp_layers` | `2` | Number of input-adapter MLP layers. |
| `out_mlp_layers` | `2` | Number of output-adapter MLP layers. |
| `enc_gnn_layers` | `1` | Number of graph-encoder layers. |
| `pred_gnn_layers` | `1` | Number of graph-prediction layers. |
| `gru_layers` | `1` | Number of GRU layers. |
| `predict_motor` | `True` | Enables motor prediction in the generative model. |
| `pref_obs_names` | `None` | Names of preference-bearing observation modalities used by the uncertainty stopping rule. |
| `max_horizon` | `10` | Maximum policy rollout horizon. |
| `min_policies` | `1` | Minimum candidate policies per state group. |
| `max_policies` | `8` | Maximum candidate policies per state group. |
| `pool_scale` | `1.0` | Scales the uncertainty-dependent candidate-pool size. |

The offline learner additionally exposes the following controls. Exact defaults are defined in the implementation and may be supplied through the offline entry point:

| Parameter | Role |
|---|---|
| `lr` | Learning rate for offline optimization. |
| `batch_size` | Number of sequences grouped into an optimization batch. |
| `diag_steps` | Diagnostic/training interval used by the offline process. |
| `f_min_target` | Target free-energy level used when assessing whether further capacity may be needed. |
| `stagnation_tol` | Tolerance used to detect a training plateau. |
| `overfit_ratio_threshold` | Threshold used by the overfitting diagnostic. |
| `prune_tolerance` | Permitted validation deterioration for pruning trials. |
| `prune_step_ratio` | Controls the size of progressive pruning steps. |
| `horizontal_noise_std` | Perturbation scale used when duplicating parameters during horizontal expansion. |
| `vertical_variance` | Initialization variance for a newly added vertical state layer. |
| `max_expansions` | Maximum number of structural expansion operations. |

# Main Implementation Modules

The following files form the current implementation:

| File | Main contents |
|---|---|
| `agent.py` | `Agent_DAIH`, online inference orchestration, free-energy evaluation, policy selection, and motor-command extraction. |
| `belief.py` | Belief-gradient handling, Euler updates, covariance constraints, and precision updates. |
| `generative_model.py` | `HierarchicalGraphRSSM`, MLP adapters, GraphSAGE operations, GRU memory, and temporal/hierarchical predictions. |
| `graph_builder.py` | Graph topology construction and reconstruction after structural changes. |
| `model.py` | Observation and hierarchical state initialization. |
| `observation.py` | Observation modality metadata. |
| `offline_learning.py` | Sequence replay, optimization, validation, Taylor pruning, and horizontal/vertical expansion. |
| `policy.py` | Candidate-pool sizing, rollout simulation, expected-free-energy scoring, and stopping conditions. |
| `preference_model.py` | Preference-model interface and example target preference. |
| `preprocessing.py` | Observation preprocessing, missing-value handling, and precision-related preparation. |
| `state.py` | `GeneralizedMatrixNormal` state distribution. |
| `test.py` | End-to-end usage example. |

# Installation and Execution

The project requires Python, PyTorch, and PyTorch Geometric. Install compatible builds for your platform:

```bash
pip install torch torch-geometric
```

No dependency lockfile or explicit minimum supported versions are included in the repository. Select PyTorch and PyTorch Geometric versions compatible with your hardware and with one another.

The current source files use local module imports (for example, `from generative_model import ...`). Run the example from the `daih` directory:

```bash
cd daih
python test.py
```

The example constructs observation modalities and state layers, creates a preference model, runs online inference, and demonstrates offline learning with sample sequences. It is an executable usage example, not a benchmark or a validation of performance on a particular environment.

# Limitations and Items to Verify

DAIH is an experimental implementation, not a validated general-purpose agent. Before drawing conclusions from experiments, evaluate at least the following points:

- **Preference semantics:** ensure that the preference model returns values with the intended shape and optimization direction, and verify how the value term enters expected-free-energy scoring.
- **Hierarchical consistency:** verify that state dimensions, generalized-coordinate dimensions, child relationships, graph indices, and model adapters remain aligned.
- **Policy selection:** assess candidate-pool size, rollout horizon, stopping conditions, stochastic sampling, and repeatability.
- **Motor control:** validate command scaling, stability, latency, units, and actuator-specific constraints in a safe environment.
- **Offline replay:** verify sequence ordering, hidden-state handling, training/validation separation, and convergence behavior.
- **Structural adaptation:** check that horizontal and vertical expansion, graph reconstruction, and pruning preserve intended state semantics and do not break application-specific assumptions.
- **Numerical stability:** monitor finite values, positive-definite covariance matrices, precision bounds, and gradient magnitudes.
- **Generalization:** evaluate the resulting agent on held-out sequences and task conditions rather than relying only on training free energy.

The offline learner's stopping and structural decisions are based on finite training/validation histories and configured thresholds. They do not prove global optimality, guarantee that a larger architecture will improve task performance, or establish that a pruned parameter is universally unnecessary.

# Theoretical Background and References

The design of DAIH draws on research in active inference, the free-energy principle, dynamic planning, and sophisticated inference. The following references are retained as theoretical context rather than claims that every cited method is reproduced exactly in the current code.

1. Parr, T., Pezzulo, G., & Friston, K. J. **Active Inference: The Free Energy Principle in Mind, Brain, and Behavior.** MIT Press.  
   https://direct.mit.edu/books/oa-monograph/5299/Active-InferenceThe-Free-Energy-Principle-in-Mind

2. **Dynamic Planning in Active Inference.** arXiv:2402.11658.  
   https://arxiv.org/abs/2402.11658

3. **Sophisticated Inference.** arXiv:2006.04120.  
   https://arxiv.org/abs/2006.04120

These works provide context for the project's use of variational free energy, expected free energy, and planning through predicted state trajectories. The graph-recurrent implementation, its candidate-pool strategy, and its offline structural adaptation are engineering choices specific to this codebase.

# License and Citation

DAIH-DynAmI is distributed under the MIT License. See the `LICENSE` file at the root of the repository for the full license text.

When describing or citing the project, identify it as an experimental implementation of a hierarchical graph-recurrent active-inference architecture with sampled policy evaluation and offline structural learning. Do not describe the cited theoretical works as direct implementations unless that correspondence has been established experimentally and mathematically.

---

**DAIH-DynAmI**  
An experimental framework combining hierarchical and temporal generative modeling, bounded policy evaluation, gradient-based motor control, and offline structural learning.
