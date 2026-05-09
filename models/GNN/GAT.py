import torch
import torch.nn.functional as F
import pickle
from torch import nn
from torch_geometric.nn import GCNConv, GATConv
from torch_geometric.data import Data
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from k_means_constrained import KMeansConstrained
import sys


device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

class GAT(torch.nn.Module):
    def __init__(self, in_dim, out_dim, heads=2):
        super().__init__()
        self.gat1 = GATConv(in_dim, out_dim, heads=heads, concat=True)
        self.gat2 = GATConv(out_dim * heads, out_dim, heads=1, concat=False)
        self.args = (in_dim, out_dim)

    def forward(self, x, edge_index):
        x = F.elu(self.gat1(x, edge_index))
        x = self.gat2(x, edge_index)
        return x