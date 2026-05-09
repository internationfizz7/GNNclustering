import torch
import torch.nn.functional as F
import pickle
from torch import nn
from torch_geometric.nn import GCNConv
from torch_geometric.data import Data
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from k_means_constrained import KMeansConstrained
import sys

class HyperGCNLayer(nn.Module): # sparse incidence version
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.linear = nn.Linear(in_channels, out_channels)
    def forward(self, x, incidence_sparse):
        H = incidence_sparse.coalesce()
        x = self.linear(x)

        # Get degrees
        node_deg = torch.sparse.sum(H, dim=1).to_dense()  # shape (num_nodes,)
        edge_deg = torch.sparse.sum(H, dim=0).to_dense()  # shape (num_edges,)

        # Avoid division by zero
        node_deg_inv_sqrt = torch.pow(node_deg + 1e-8, -0.5)
        edge_deg_inv = torch.pow(edge_deg + 1e-8, -1.0)

        # Construct D_v^{-1/2} H D_e^{-1}
        values = H.values()
        rows, cols = H.indices()

        norm_values = node_deg_inv_sqrt[rows] * values * edge_deg_inv[cols]
        H_normalized = torch.sparse_coo_tensor(
            indices=torch.stack([rows, cols]),
            values=norm_values,
            size=H.shape
        ).coalesce()

        # Final: D_v^{-1/2} H D_e^{-1} H^T D_v^{-1/2} x
        H_T = H_normalized.transpose(0, 1)
        out = torch.sparse.mm(H_T, x)              # (num_edges, out_dim)
        out = torch.sparse.mm(H_normalized, out)   # (num_nodes, out_dim)
        out = node_deg_inv_sqrt.unsqueeze(1) * out # element-wise scale

        return out
    
class HyperGCNEncoder(nn.Module):
    def __init__(self, in_channels, hidden_channels):
        super().__init__()
        self.conv1 = HyperGCNLayer(in_channels, hidden_channels)
        self.conv2 = HyperGCNLayer(hidden_channels, hidden_channels)
        self.args = (in_channels, hidden_channels)

    def forward(self, x, incidence):
        x = self.conv1(x, incidence)
        x = F.relu(x)
        x = self.conv2(x, incidence)
        return x