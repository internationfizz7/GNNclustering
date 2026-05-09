# GNN + BGRL minimal self-supervised training example (PyTorch Geometric) with
# sparse incidence
import torch
import torch.nn.functional as F
import pickle
from torch import nn
from torch_geometric.nn import GCNConv
from torch_geometric.data import Data, DataLoader
from models.GNN.HyperGCN import HyperGCNEncoder
from models.GNN.GraphSAGE import GraphSAGE
from models.GNN.GAT import GAT
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from k_means_constrained import KMeansConstrained
from sklearn.neighbors import NearestNeighbors
import sys
import gc
import os
import numpy as np

## 可調
    #可以將二維xy座標調成positional encoding
    #BGRL Loss可以換掉簡單的MSE (ex: NT-Xent, cosine)
    #BGRL的project
    #HyperGCN layer: 每一層GCN可以換為近似Laplacian或二階路徑方式

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


# BGRL loss (simple MSE)
def BGRL_loss(z1, z2):
    return F.mse_loss(z1, z2.detach())

def spatial_contrastive_loss(embeddings, pos, K = 10, M= 100, temperature = 0.1): # use knn (k-neighbor nodes) sampling contrastive loss
    """
    Spatial contrastive loss with memory efficiency by sampling negatives.
    embeddings: [N, D]
    pos: [N, 2]
    K: number of positive neighbors (via KNN)
    M: number of sampled negatives
    """
    device = embeddings.device
    N, D = embeddings.shape
    z = F.normalize(embeddings, dim=-1)

    # KNN positives
    pos_np = pos.detach().cpu().numpy()
    knn = NearestNeighbors(n_neighbors=K+1, algorithm='auto').fit(pos_np)
    _, knn_idx = knn.kneighbors(pos_np)
    knn_idx = knn_idx[:, 1:]  # remove self
    knn_idx = torch.tensor(knn_idx, device=device)

    # Pre-sample M negative indices for each node
    all_indices = torch.arange(N, device=device)
    neg_indices = torch.randperm(N, device=device)[:M]  # [M]
    neg_vecs = z[neg_indices]  # [M, D]

    # 3. Gather anchor and positive vectors
    anchor_vecs = z  # [N, D]
    pos_vecs = z[knn_idx]  # [N, K, D]

    # 4. 相似度計算
    sim_pos = torch.einsum('nd,nkd->nk', anchor_vecs, pos_vecs) / temperature  # [N, K]
    sim_pos = sim_pos.exp().sum(dim=1)  # [N]

    sim_neg = torch.matmul(anchor_vecs, neg_vecs.T) / temperature  # [N, M]
    sim_neg = sim_neg.exp().sum(dim=1)  # [N]

    # 5. 計算 contrastive loss（cross entropy with sampled negatives）
    loss = -torch.log(sim_pos / (sim_pos + sim_neg + 1e-8))  # [N]

    return loss.mean()

class LossNormalizer:
    def __init__(self, momentum=0.95):
        self.momentum = momentum
        self.mean = None
        self.std = None

    def update(self, loss_val):
        loss_val = loss_val.detach()
        if self.mean is None:
            self.mean = loss_val
            self.std = torch.zeros_like(loss_val)
        else:
            self.mean = self.momentum * self.mean + (1 - self.momentum) * loss_val
            self.std = self.momentum * self.std + (1 - self.momentum) * torch.abs(loss_val - self.mean)

    def normalize(self, loss_val):
        self.update(loss_val)
        # Map to [0, 1] using soft min-max assumption
        min_val = self.mean - 2 * self.std
        max_val = self.mean + 2 * self.std
        return (loss_val - min_val) / (max_val - min_val + 1e-8)
    
class BGRL_model(nn.Module):
    def __init__(self, encoder, projector):
        super().__init__()
        self.encoder = encoder
        self.target_encoder = encoder.__class__(*encoder.args)
        self.projector = projector
        self.target_projector = projector.__class__(*projector.args)
        self._update_target_encoder(0.0)

    def _update_target_encoder(self, momentum=0.99):
        for param, target_param in zip(self.encoder.parameters(), self.target_encoder.parameters()):
            target_param.data = momentum * target_param.data + (1 - momentum) * param.data
        for param, target_param in zip(self.projector.parameters(), self.target_projector.parameters()):
            target_param.data = momentum * target_param.data + (1 - momentum) * param.data

    def forward(self, x1, x2, incidence_sparse):
        h1 = self.encoder(x1, incidence_sparse)
        z1 = self.projector(h1)
        with torch.no_grad():
            h2 = self.target_encoder(x2, incidence_sparse)
            z2 = self.target_projector(h2)
        return z1, z2
    
def train(model, epochs, data_loader, num_nodes, edge, optimizer):
    best_loss = float("inf")
    patience = 2
    patience_counter = 0
    loss1_normalizer = LossNormalizer()
    loss2_normalizer = LossNormalizer()
    for epoch in range(1, epochs+1):
        total_loss = 0
        for batch in data_loader:
            x1 = batch.x.to(device)
            #x1 = torch.cat([sample.x.unsqueeze(0) for sample in batch], dim=0)  # Concatenate batch
            x2 = x1 + torch.randn_like(x1) * 0.01  # simple augment
            z1, z2 = model(x1, x2, edge)
            loss1 = BGRL_loss(z1, z2)
            loss2 = spatial_contrastive_loss(z1, pos=x1[:, :2], temperature=5.0)
            loss1_norm = loss1_normalizer.normalize(loss1)
            loss2_norm = loss2_normalizer.normalize(loss2)
            loss = loss1_norm + 1.5 *loss2_norm
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            model._update_target_encoder()

            total_loss += loss.item()
        print(f"Epoch {epoch}: Loss {total_loss:.4f}")
        if total_loss < best_loss:
            best_loss = total_loss
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"Loss no longer decreasing. Early stop at epoch {epoch}")
                break

def cluster_embeddings(embeddings, num_clusters=60, ignore_mask=None, macro_cluster = False):
    embeddings = embeddings

    if macro_cluster == False:
        ignore_mask = ignore_mask.cpu()
        to_cluster_idx = np.where(~ignore_mask)[0]
        to_cluster = embeddings[to_cluster_idx]

        N = len(to_cluster_idx)
        max_per_cluster = N // num_clusters + 1
        
        
        kmeans = KMeans(n_clusters=num_clusters, random_state=0, n_init='auto')
        initial_labels = kmeans.fit_predict(to_cluster)
        centers = kmeans.cluster_centers_

        # Step 2: Distance matrix
        dists = np.linalg.norm(to_cluster[:, None, :] - centers[None, :, :], axis=-1)

        # Step 3: Assign with balancing
        assigned = np.full(N, -1, dtype=int)
        counts = np.zeros(num_clusters, dtype=int)

        for idx in np.argsort(dists.min(axis=1)):  # prioritize closer points
            for c in np.argsort(dists[idx]):
                if counts[c] < max_per_cluster:
                    assigned[idx] = c
                    counts[c] += 1
                    break

        # Step 4: Combine result
        cluster_labels = -torch.ones(embeddings.shape[0], dtype=torch.long)
        cluster_labels[to_cluster_idx] = torch.tensor(assigned, dtype=torch.long)

    else:
        num_clusters = 1000

        # 分割索引
        ignore_np = ignore_mask.detach().cpu().numpy()
        macro_true_idx  = np.where(ignore_np == True)[0]
        macro_false_idx = np.where(ignore_np == False)[0]

        N  = embeddings.shape[0]
        N_t, N_f = len(macro_true_idx), len(macro_false_idx)

        # 1) 依比例分配總群數（並限制不超過該群點數）
        k_true  = max(1, round(num_clusters * N_t / N)) if N_t > 0 else 0
        k_false = max(1, num_clusters - k_true)         if N_f > 0 else 0
        if k_true > N_t:  k_true = N_t
        if k_false > N_f: k_false = N_f

        assigned = np.full(N, -1, dtype=int)
        offset = 0

        # 2) True 子集合：KMeans 取中心 → 容量平衡指派
        if N_t > 0 and k_true > 0:
            km_t = KMeans(n_clusters=k_true, random_state=0, n_init='auto')
            labels_t = km_t.fit_predict(embeddings[macro_true_idx])  # 先跑以取中心
            centers = km_t.cluster_centers_
            # 距離矩陣 + 容量上限貪婪分配
            dists = np.linalg.norm(
                embeddings[macro_true_idx][:, None, :] - centers[None, :, :],
                axis=-1
            )
            labels_t[:] = -1
            counts = np.zeros(k_true, dtype=int)
            cap = (N_t // k_true) + 1
            for ii in np.argsort(dists.min(axis=1)):
                for c in np.argsort(dists[ii]):
                    if counts[c] < cap:
                        labels_t[ii] = c
                        counts[c] += 1
                        break
            if np.any(labels_t < 0):  # 極端情況補齊
                free = np.where(labels_t < 0)[0]
                room = np.where(counts < cap)[0]
                if room.size == 0:
                    room = np.arange(k_true)
                for jj, ii in enumerate(free):
                    labels_t[ii] = room[jj % len(room)]
                    counts[labels_t[ii]] += 1

            assigned[macro_true_idx] = labels_t + offset
            offset += k_true

        # 3) False 子集合：KMeans 取中心 → 容量平衡指派（標籤做 offset）
        if N_f > 0 and k_false > 0:
            km_f = KMeans(n_clusters=k_false, random_state=0, n_init='auto')
            labels_f = km_f.fit_predict(embeddings[macro_false_idx])
            centers = km_f.cluster_centers_
            dists = np.linalg.norm(
                embeddings[macro_false_idx][:, None, :] - centers[None, :, :],
                axis=-1
            )
            labels_f[:] = -1
            counts = np.zeros(k_false, dtype=int)
            cap = (N_f // k_false) + 1
            for ii in np.argsort(dists.min(axis=1)):
                for c in np.argsort(dists[ii]):
                    if counts[c] < cap:
                        labels_f[ii] = c
                        counts[c] += 1
                        break
            if np.any(labels_f < 0):
                free = np.where(labels_f < 0)[0]
                room = np.where(counts < cap)[0]
                if room.size == 0:
                    room = np.arange(k_false)
                for jj, ii in enumerate(free):
                    labels_f[ii] = room[jj % len(room)]
                    counts[labels_f[ii]] += 1

            assigned[macro_false_idx] = labels_f + offset
            offset += k_false

        cluster_labels = torch.tensor(assigned).long()

    return cluster_labels


class BGRL():
    def __init__(self, placedb_raw, expert_data_path, clu_data_path, args):
        self.args = args
        self.clu_data_path = clu_data_path
        # load in node net ...
        self.incidence = placedb_raw.incidence.to(device)
        self.edge_index = placedb_raw.edge_index.to(device)
        self.edge_weight = placedb_raw.edge_weight
        self.macro_mask = torch.tensor(placedb_raw.cluster_ignore_mask, dtype=torch.bool)
        self.node2idx = placedb_raw.node2idx
        print('Load expert data...')
        self.data_list, self.pos_list = self.read_expert_data(expert_data_path)
        self.epoch = 50
        self.batch_size = 1 # currently cannot support for batch_size > 1
        self.encoder = GraphSAGE(2, 16)
        self.projector = nn.Sequential(nn.Linear(16, 16), nn.ReLU(), nn.Linear(16, 16))
        self.projector.args = ()
        self.model = BGRL_model(self.encoder, self.projector).to(device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=1e-3)
    
    def read_expert_data(self, expert_data_path):
        with open(expert_data_path, 'rb') as f:
            clustering_training_data = pickle.load(f)
            x_pos_list, y_pos_list = clustering_training_data['x_pos'], clustering_training_data['y_pos']
        pos_list = []
        for x_pos, y_pos in zip(x_pos_list, y_pos_list):
            pos = []
            for id in range(len(x_pos)):
                x, y = x_pos[id], y_pos[id]
                pos.append([x,y])
            pos_list.append(pos)
        pos_list = torch.tensor(pos_list, dtype=torch.float32)
        data_list = []
        data_num, node_nums, pos_dim = pos_list.shape[0], pos_list.shape[1], pos_list.shape[2]
        for d in range(data_num):
            x = pos_list[d].clone()
            data = Data(x=x)
            data_list.append(data)
        return data_list, pos_list.clone()

    def train_and_clustering(self, num_cluster):
        data_list = self.data_list[:50]
        loader = DataLoader(data_list, batch_size=self.batch_size, shuffle = True)
        edge = self.edge_index
        num_nodes, num_edges = self.incidence.size()
        print('Start training GNN model...')
        train(self.model, self.epoch, loader, num_nodes, edge, self.optimizer)
        print('Successfully train GNN model, start clustering...')
        self.model.eval()
        all_embeddings = []
        with torch.no_grad():
            for data in data_list:
                x = data.x.to(device)
                edge = edge.to(device)
                h = self.model.encoder(x, edge)
                all_embeddings.append(h.cpu())
        # 拼接所有圖的節點 embedding 成為一個大的矩陣
        all_embeddings = torch.stack(all_embeddings, dim=0)
        mean_node_embeddings = all_embeddings.mean(dim=0).cpu().numpy()
        if self.args.design == 'bigblue2' or self.args.design == 'bigblue4':
            macro_cluster = True
        else:
            macro_cluster = False
        cluster_labels = cluster_embeddings(mean_node_embeddings, num_clusters=num_cluster, ignore_mask=self.macro_mask, macro_cluster=macro_cluster)
        print('Dump cluster result...')
        with open(self.clu_data_path, 'wb') as f:
            pickle.dump(cluster_labels, f)
        if self.args.design != 'bigblue2' and self.args.design != 'bigblue4':
            self.plot_clustering(self.pos_list[0], cluster_labels, 'plot/temp.png')

    def plot_clustering(self, pos, cluster_labels, save_path, title="Clustering Visualization"):
        pos = pos.cpu().numpy()  # 轉為 numpy 格式
        cluster_labels = np.array(cluster_labels)

        num_clusters = cluster_labels.max() + 1
        colors = plt.cm.get_cmap('tab20', num_clusters)

        plt.figure(figsize=(10, 8))
        for i in range(num_clusters):
            idx = (cluster_labels == i)
            plt.scatter(pos[idx, 0], pos[idx, 1], s=10, label=f"Cluster {i}", color=colors(i))

        plt.title(title)
        plt.xlabel("X")
        plt.ylabel("Y")
        plt.legend(markerscale=2, fontsize='small', loc='best')
        plt.grid(True)
        plt.axis('equal')
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.close()