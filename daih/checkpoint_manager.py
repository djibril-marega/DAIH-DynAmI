from __future__ import annotations

import copy
from typing import Any
from .state import GeneralizedMatrixNormal


class AgentSnapshot:
    """
    Manages in-memory snapshotting and atomic restoration
    of an agent's architecture and beliefs (gf + states_template).
    """

    def __init__(self, agent: Any) -> None:
        self.agent = agent
        self.gf_backup = None
        self.states_backup = None

    @staticmethod
    def clone_states_template(states_template: dict) -> dict:
        """Cleanly clones all distributions and relationships in a states_template."""
        return {
            l_name: {
                "layer": l_data["layer"],
                "groups": {
                    g_name: {
                        "distribution": GeneralizedMatrixNormal(
                            g_data["distribution"].mu.detach().clone(),
                            g_data["distribution"].row_cov.detach().clone(),
                            g_data["distribution"].col_cov.detach().clone(),
                        ),
                        "children": [dict(c) for c in g_data["children"]],
                    }
                    for g_name, g_data in l_data["groups"].items()
                },
            }
            for l_name, l_data in states_template.items()
        }

    def save(self) -> None:
        """Saves the current state of the agent's generative model and states."""
        self.gf_backup = copy.deepcopy(self.agent.gf)
        self.states_backup = self.clone_states_template(self.agent.states_template)

    def restore(self) -> None:
        """Restores the agent to its last saved state."""
        if self.gf_backup is None or self.states_backup is None:
            raise RuntimeError("No backup available to restore.")

        self.agent.gf = copy.deepcopy(self.gf_backup)
        self.agent.states_template = self.clone_states_template(self.states_backup)
        self.agent.h_gru_list = None
        self.agent.selected_next_h = None