import torch
from .model import init_world_states, init_observations
from .generative_model import HierarchicalGraphRSSM
from .agent import Agent_DAIH
from .preference_model import ExampleTargetPreference

# =====================================================================
# EXEMPLE D'UTILISATION
# =====================================================================
observations_config = {
    "obs1": torch.Size([600]),                  # 1D vector of 600 elements, default precision = 1.0
    "obs2": torch.Size([]),                     # 0D scalar, default precision = 1.0
    "obs_moteur": {                             # Scalar with custom precision and motor flag
        "size": torch.Size([]),
        "precision": torch.tensor(5.0),
        "is_motor": True
    }
}

observations_templates = init_observations(observations_config)

world_states_config = {
    "layer_1": {
        "layer": 1,
        "groups": {
            "group_1": {"state_size": 2, "cgm_size": 3},
            # N=601 is automatically inferred from obs1 (600) + obs2 (1)!
            "group_2": {
                "cgm_size": 2,
                "children": [
                    {"layer_name": "observation", "group_name": "obs1"},
                    {"layer_name": "observation", "group_name": "obs2"},
                    {"layer_name": "observation", "group_name": "obs_moteur"}
                ]
            }
        }
    },
    "layer_2": {
        "layer": 2,
        "groups": {
            "group_1": {
                "state_size": 2,
                "cgm_size": 2,
                "children": [
                    {"layer_name": "layer_1", "group_name": "group_1"},
                    {"layer_name": "layer_1", "group_name": "group_2"}
                ]
            }
        }
    }
}
# cgm = coordinates of the generalized motion
# Note 1: it's useful to use the groups if the states of a same state don't have the same cgm size 

states = init_world_states(world_states_config, observations=observations_templates)
#print("Layer 1 Group 2 shape:", states["layer_1"]["groups"]["group_2"]["distribution"].mu.shape) # (601, 2)
print('states : ', states)
print("observations: ", observations_templates)

"""
gen_model = HierarchicalGraphRSSM(states_template=states, observations_template=observations)

# 2. Direct one-line call!
pred_futur, pred_hier, z_t, next_h = gen_model(states)

print("pred_futur: ", pred_futur)
print("pred_hier: ", pred_hier)
print('z_t: ', z_t)
print('next_h: ', next_h)
"""
target_goal = torch.ones((2, 3))  # Example: target all values in group_1 to reach 1.0

# 2. Instantiate the preference model with this target
pref_model = ExampleTargetPreference(target_mu=target_goal, precision=1.0)

agent_test = Agent_DAIH(states_template=states, observations_template=observations_templates, preference_model=pref_model)

# Simple dictionary containing only values measured at time t
observations = {
    "obs1": torch.randn(600),      # Vector with shape (600,)
    "obs2": torch.tensor(1.5),     # Scalar with shape ()
    "obs_moteur": None             # None if the sensor is offline / no motor feedback
}

# Direct call to your method
output = agent_test.inference(observations)
print(output)

# Example: 2 training sequences and 1 validation sequence (each containing 5 time steps)
train_seqs = [
    [{"obs1": torch.randn(600), "obs2": torch.tensor(1.0), "obs_moteur": torch.tensor(0.0)} for _ in range(32)],
    [{"obs1": torch.randn(600), "obs2": torch.tensor(1.2), "obs_moteur": torch.tensor(0.1)} for _ in range(32)],
]
val_seqs = [
    [{"obs1": torch.randn(600), "obs2": torch.tensor(1.1), "obs_moteur": torch.tensor(0.05)} for _ in range(32)],
]

print("gf : ", agent_test.gf)
# Launch directly from the agent with your custom parameters
agent_test.offline(
    train_sequences=train_seqs,
    val_sequences=val_seqs,
    lr=1e-3,
    batch_size=32,
    max_epochs=500,
    tol_conv=0.0001,
    patience=5,
    overfit_ratio_threshold=1.25,  # <-- Valeur normale : pas de sur-apprentissage au Cycle 1
    max_expansions=1,              # <-- Déclenche l'expansion au Cycle 2
    min_gain_ratio=0.01,           # <-- Seuil de gain minimal (1%) pour valider l'expansion
    prune_step_ratio=0.10,
    prune_tolerance=0.05,
)


print("states_template final: ", agent_test.states_template)
print("gf final: ", agent_test.gf)
