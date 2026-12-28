import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv

def build_mlp(in_dim, hidden_dim, out_dim, num_layers, use_norm=True, final_activation=False):
    """
    Dynamically builds an MLP with configurable `num_layers` depth.
    """
    layers = []
    if num_layers == 1:
        layers.append(nn.Linear(in_dim, out_dim))
        if use_norm:
            layers.append(nn.LayerNorm(out_dim))
        if final_activation:
            layers.append(nn.ELU())
        return nn.Sequential(*layers)

    layers.append(nn.Linear(in_dim, hidden_dim))
    if use_norm:
        layers.append(nn.LayerNorm(hidden_dim))
    layers.append(nn.ELU())

    for _ in range(num_layers - 2):
        layers.append(nn.Linear(hidden_dim, hidden_dim))
        if use_norm:
            layers.append(nn.LayerNorm(hidden_dim))
        layers.append(nn.ELU())

    layers.append(nn.Linear(hidden_dim, out_dim))
    if final_activation:
        if use_norm:
            layers.append(nn.LayerNorm(out_dim))
        layers.append(nn.ELU())

    return nn.Sequential(*layers)

class HierarchicalGraphRSSM(nn.Module):
    """
    Hierarchical and Temporal Generative Model (Hierarchical Graph-RSSM).
    
    Pipeline :
        states -> (MLP_in -> GNN_enc) -> espace latent z_t -> (GRU, GNN_top_down) -> (MLP_temp, MLP_hier)
    
    Observations are integrated directly as the lowest ('observation') layer
    of the hierarchical prediction `pred_hier`.
    """
    def __init__(
        self,
        states_template: dict,
        observations_template: dict,
        latent_dim: int = 64,
        mlp_hidden_dim: int = 128,
        in_mlp_layers: int = 2,
        out_mlp_layers: int = 2,
        enc_gnn_layers: int = 1,
        pred_gnn_layers: int = 1,
        gru_layers: int = 1,
        predict_motor: bool = False,
    ):
        super().__init__()
        self.latent_dim = latent_dim
        self.gru_layers = gru_layers

        self.state_paths = []     # List of (layer_name, group_name, key) tuples for states
        self.all_node_paths = []  # List of (layer_name, group_name, key) tuples for states + observations
        self.node_shapes = {}
        self.key_to_idx = {}

        in_mlps, out_temp_mlps, out_hier_mlps = {}, {}, {}
        idx = 0

        # 1. Register hidden state nodes
        for layer_name, layer_data in states_template.items():
            for group_name, group_data in layer_data['groups'].items():
                key = f"{layer_name}__{group_name}"
                shape = tuple(group_data['distribution'].mu.shape)
                flat_dim = math.prod(shape)

                self.state_paths.append((layer_name, group_name, key))
                self.all_node_paths.append((layer_name, group_name, key))
                self.node_shapes[key] = shape
                self.key_to_idx[key] = idx
                idx += 1

                in_mlps[key] = nn.Sequential(
                    nn.Flatten(start_dim=0),
                    build_mlp(flat_dim, mlp_hidden_dim, latent_dim, in_mlp_layers, use_norm=True, final_activation=True)
                )
                out_temp_mlps[key] = build_mlp(latent_dim, mlp_hidden_dim, flat_dim, out_mlp_layers)
                out_hier_mlps[key] = build_mlp(latent_dim, mlp_hidden_dim, flat_dim, out_mlp_layers)

        # 2. Register observations directly in the hierarchy ('observation')
        for obs_name, obs_obj in observations_template.items():
            if not predict_motor and getattr(obs_obj, 'is_motor', False):
                continue

            key = f"observation__{obs_name}"
            if hasattr(obs_obj, 'size'):
                shape = tuple(obs_obj.size)
            elif hasattr(obs_obj, 'mu'):
                shape = tuple(obs_obj.mu.shape)
            else:
                shape = tuple(obs_obj.shape)

            flat_dim = math.prod(shape)

            self.all_node_paths.append(("observation", obs_name, key))
            self.node_shapes[key] = shape
            self.key_to_idx[key] = idx
            idx += 1

            # Only a downward hierarchical decoder (observations are not fed as inputs)
            out_hier_mlps[key] = build_mlp(latent_dim, mlp_hidden_dim, flat_dim, out_mlp_layers)

        self.num_states = len(self.state_paths)
        self.total_nodes = idx

        self.in_adapters = nn.ModuleDict(in_mlps)
        self.out_temp = nn.ModuleDict(out_temp_mlps)
        self.out_hier = nn.ModuleDict(out_hier_mlps)

        # 3. Extract ALL downward edges (states -> states and states -> observations)
        src_list, dst_list = [], []
        has_parent_mask = [False] * self.total_nodes

        for layer_name, layer_data in states_template.items():
            for group_name, group_data in layer_data['groups'].items():
                parent_idx = self.key_to_idx[f"{layer_name}__{group_name}"]
                for child in group_data['children']:
                    child_key = f"{child['layer_name']}__{child['group_name']}"
                    if child_key in self.key_to_idx:
                        child_idx = self.key_to_idx[child_key]
                        src_list.append(parent_idx)
                        dst_list.append(child_idx)
                        has_parent_mask[child_idx] = True

        self.register_buffer('edge_top_down', torch.tensor([src_list, dst_list], dtype=torch.long))
        self.has_parent_keys = [k for k, i in self.key_to_idx.items() if has_parent_mask[i]]

        # 4. GNN and GRU cores
        self.enc_gnns = nn.ModuleList([SAGEConv(latent_dim, latent_dim) for _ in range(enc_gnn_layers)])
        self.pred_grus = nn.ModuleList([nn.GRUCell(latent_dim, latent_dim) for _ in range(gru_layers)])
        self.pred_gnns = nn.ModuleList([SAGEConv((latent_dim, latent_dim), latent_dim) for _ in range(pred_gnn_layers)])

    def init_hidden(self, device=None):
        """
        Initializes GRU hidden states to zero (one tensor per GRU layer).
        """
        return [
            torch.zeros(self.num_states, self.latent_dim, device=device)
            for _ in range(self.gru_layers)
        ]
    
    
    def forward(self, states: dict, h_gru_list: list = None, edge_intra: torch.Tensor = None):
        """
        Forward pass for a time step t.
        
        Returns:
            pred_futur  : Dict {layer: {group: Tensor(R, C)}} predicted for t+1.
            pred_hier   : Dict {layer_ou_observation: {group_ou_obs: Tensor(*shape)}} predicted for n-1.
            z_t         : Espace latent commun [N_states, latent_dim].
            next_h_list : Updated GRU hidden states for t+1.
        """
        if h_gru_list is None:
            device = next(self.parameters()).device
            h_gru_list = self.init_hidden(device=device)

        # A. Encode states only
        x_list = [
            self.in_adapters[key](states[layer_name]['groups'][group_name]['distribution'].mu)
            for layer_name, group_name, key in self.state_paths
        ]
        z_t = torch.stack(x_list, dim=0)

        if edge_intra is not None and edge_intra.numel() > 0:
            for gnn in self.enc_gnns:
                z_t = F.elu(gnn(z_t, edge_intra))

        # B. Temporal branch (GRU over states)
        gru_input = z_t
        next_h_list = []
        for layer_idx, gru_cell in enumerate(self.pred_grus):
            h_next = gru_cell(gru_input, h_gru_list[layer_idx])
            next_h_list.append(h_next)
            gru_input = h_next
        z_temp_out = next_h_list[-1]

        # C. Unified hierarchical branch (strict downward pass to child states AND observations)
        num_obs = self.total_nodes - self.num_states
        z_src = torch.cat([z_t, torch.zeros(num_obs, self.latent_dim, device=z_t.device)], dim=0)
        z_hier_out = torch.zeros_like(z_src)

        if self.edge_top_down.numel() > 0:
            for gnn in self.pred_gnns:
                z_hier_out = F.elu(gnn((z_src, z_hier_out), self.edge_top_down))

        # D. Unified decoding
        pred_futur, pred_hier = {}, {}

        # 1. Temporal predictions (states only)
        for idx, (layer_name, group_name, key) in enumerate(self.state_paths):
            shape = self.node_shapes[key]
            pred_futur.setdefault(layer_name, {})[group_name] = self.out_temp[key](z_temp_out[idx]).view(shape)

        # 2. Hierarchical predictions (child states + grouped observations)
        for idx, (layer_name, group_name, key) in enumerate(self.all_node_paths):
            shape = self.node_shapes[key]
            pred_hier.setdefault(layer_name, {})[group_name] = self.out_hier[key](z_hier_out[idx]).view(shape)

        return pred_futur, pred_hier, z_t, next_h_list
