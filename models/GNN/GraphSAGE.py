import torch
import torch.nn.functional as F
import pickle
from torch import nn
from torch_geometric.nn import GCNConv, SAGEConv
from torch_geometric.data import Data
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from k_means_constrained import KMeansConstrained
import sys


device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

class GraphSAGE(torch.nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.sage1 = SAGEConv(in_dim, out_dim)
        self.sage2 = SAGEConv(out_dim, out_dim)
        self.args = (in_dim, out_dim)

    def forward(self, x, edge_index):
        x = F.relu(self.sage1(x, edge_index))
        x = self.sage2(x, edge_index)
        return x