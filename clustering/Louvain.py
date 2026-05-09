
# sparse incidence
import torch
import torch.nn.functional as F
import pickle
from torch import nn
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from k_means_constrained import KMeansConstrained
from sknetwork.clustering import Louvain
from scipy import sparse
from torch_geometric.data import Data, DataLoader
from sklearn.neighbors import NearestNeighbors
import sys
import gc
import os
import numpy as np
from collections import defaultdict
import time
import random
import community as community_louvain
import networkx as nx

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

class Louvain_alg():
    def __init__(self, placedb_raw, expert_data_path, clu_data_path, args):
        self.args = args
        self.clu_data_path = clu_data_path
        # load in node net ...
        # graph of level 0 (initial)
        self.edge_index = placedb_raw.edge_index
        self.edge_weight = placedb_raw.edge_weight
        self.node2idx = placedb_raw.node2idx
        self.weighted_adj_list, self.two_m = self.build_weighted_adj_list()
        self.cluster_label, self.k, self.cluster_sum_tot = self.init_node_char()

        self.original_node_ids = list(self.node2idx.values())
        # global map {node_id: belonging group(initialized: itself)}
        self.community_map = {node_id: node_id for node_id in self.original_node_ids}
        self.macro_mask = placedb_raw.cluster_ignore_mask
        print('Load expert data...')
        self.data_list, self.pos_list = self.read_expert_data(expert_data_path)
        self.run_standard_louvain(self.edge_index, self.edge_weight)

    
    def aggragrate(self):
        print("--- Running Phase 2 (Community Aggregation) ---")
        communities = set(self.cluster_label.values())
        new_node_id = 0
        comm_to_new_node = {}
        for old_comm_id in communities:
            if old_comm_id in self.cluster_sum_tot:
                comm_to_new_node[old_comm_id] = new_node_id
                new_node_id += 1

        for org_node_id in self.original_node_ids:
            current_comm_id = self.community_map[org_node_id]
            
            if current_comm_id in self.cluster_label:
                new_comm_id = self.cluster_label[current_comm_id]
                
                if new_comm_id in comm_to_new_node:
                    self.community_map[org_node_id] = comm_to_new_node[new_comm_id]
        
        new_adj_list = defaultdict(dict)
        new_k = defaultdict(float)
        new_cluster_label = defaultdict(int)
        new_cluster_sum_tot = defaultdict(float)

        for u, neighbors in self.weighted_adj_list.items():
            for v, weight in neighbors.items():
                
                # 獲取 u 和 v 所屬的社群
                if u not in self.cluster_label or v not in self.cluster_label:
                    continue
                comm_u = self.cluster_label[u]
                comm_v = self.cluster_label[v]
                
                # 確保社群有效
                if comm_u not in comm_to_new_node or comm_v not in comm_to_new_node:
                    continue

                # 找到它們在新圖中對應的 "超級節點" ID
                new_u = comm_to_new_node[comm_u]
                new_v = comm_to_new_node[comm_v]
                
                # 在新圖中添加邊權重
                # *** 關鍵 ***
                # 如果 new_u == new_v，這會自動建立一個 self-loop
                # 這代表了社群內部的總權重
                new_adj_list[new_u][new_v] = new_adj_list[new_u].get(new_v, 0.0) + weight
        
        for node, neighbors in new_adj_list.items():
            for adj_node, weight in neighbors.items():
                neighbors[adj_node] /= 2
            # 將權重除二以 2 校正
        for new_node, neighbors in new_adj_list.items():
            if new_node in neighbors: # 檢查是否存在 self-loop
                # 將 self-loop 權重乘二以 2 校正 (self-loop不應該被前面除2)
                neighbors[new_node] *= 2
        
        new_two_m = 0.0
        for u, neighbors in new_adj_list.items():
            for v, weight in neighbors.items():
                # new_adj_list 仍然是對稱的 (new_adj[A][B] 和 new_adj[B][A] 都在)
                # 所以直接全部加總就是新圖的 2m
                new_two_m += weight
        #print(f'    New 2m: {new_two_m}')

        for new_node, neighbors in new_adj_list.items():
            new_node_k = 0.0
            for adj_node, weight in neighbors.items():
                # new_node_k (新節點的度數) 是所有邊權重的總和
                # (包含 self-loop 的權重)
                new_node_k += weight
            
            new_k[new_node] = new_node_k
            new_cluster_sum_tot[new_node] = new_node_k # 初始 \Sigma_tot = k_i
            new_cluster_label[new_node] = new_node # 初始社群是自己
        
        self.weighted_adj_list = new_adj_list
        self.k = new_k
        self.cluster_label = new_cluster_label
        self.cluster_sum_tot = new_cluster_sum_tot
        self.two_m = new_two_m

    def build_weighted_adj_list(self):
        s = time.time()
        adj_list = defaultdict(dict)
        two_m = 0
        edge_index = self.edge_index.t().cpu().numpy()
        edge_weight = self.edge_weight.cpu().numpy()
        for index, edge in enumerate(edge_index): # (num_edges, 2)
            if index%2 == 1:
                continue
            weight = edge_weight[index]
            two_m += weight
            u = edge[0]
            v = edge[1]
                
            adj_list[u][v] = adj_list[u].get(v, 0.0) + weight
            adj_list[v][u] = adj_list[v].get(u, 0.0) + weight
        e = time.time()
        print(f'Preprocessing time: {e-s} s')
        #print(f'    Original 2m: {two_m}')
        return adj_list, two_m
    
    
    def init_node_char(self): # return cluster_label, k, cluster_sum_tot
        cluster_label = defaultdict(int)
        k = defaultdict(float)
        cluster_sum_tot = defaultdict(float)
        for node_id, _ in self.weighted_adj_list.items():
            cluster_label[node_id] = node_id
            k[node_id] = 0
            cluster_sum_tot[node_id] = 0
            for adj_node_id in self.weighted_adj_list[node_id]:
                k[node_id] += self.weighted_adj_list[node_id][adj_node_id]
                cluster_sum_tot[node_id] += self.weighted_adj_list[node_id][adj_node_id]
        return cluster_label, k, cluster_sum_tot
    
    def iter(self):
        print(f"        Original number of nodes: {len(self.weighted_adj_list)}")
        level = 0
        while True:
            level += 1
            print(f'===============Level: {level}================')
            print("--- Running Phase 1 (Greedy move) ---")
            move = 0
            while True:
                has_moved = False
                node_list = list(self.weighted_adj_list.keys()) 
                random.shuffle(node_list) # 原地打亂順序
                for node_id, _ in self.weighted_adj_list.items():
                    delta_q_net_dict = self.node_evaluation(node_id)
                    if len(delta_q_net_dict) > 0:
                        max_value_cluster = max(delta_q_net_dict, key=delta_q_net_dict.get)
                        max_value = delta_q_net_dict[max_value_cluster]
                        if max_value > 0:
                            has_moved = True
                            move += 1
                            #print(max_value)
                            self.move_node_and_update(node_id, self.cluster_label[node_id], max_value_cluster)
                if has_moved == False:
                    break
            if move > 0:
                self.aggragrate()
                print(f"        Aggregated graph. New number of nodes: {len(self.weighted_adj_list)}")
            else:
                print(f"        Final number of nodes: {len(self.weighted_adj_list)}")
                break
    
    def node_evaluation(self, node_id):
        s = time.time()
        m = self.two_m / 2
        ki = self.k[node_id]
        current_cluster = self.cluster_label[node_id]

        # 移出收益
        k_i_in_old = 0
        for adj_node_id in self.weighted_adj_list[node_id]:
            if self.cluster_label[adj_node_id] == current_cluster:
                k_i_in_old += self.weighted_adj_list[node_id][adj_node_id]

        sum_tot_old = self.cluster_sum_tot[current_cluster] - ki

        delta_q_out = (k_i_in_old / m) - (sum_tot_old * ki / (2*m*m))

        # 移入收益
        k_i_in_new_dict = defaultdict(float)
        for adj_node_id in self.weighted_adj_list[node_id]:
            neighbor_cluster = self.cluster_label[adj_node_id]
            if current_cluster != neighbor_cluster:
                k_i_in_new_dict[neighbor_cluster] += self.weighted_adj_list[node_id][adj_node_id]
        delta_q_net_dict = {}
        for target_cluster, k_i_in_new in k_i_in_new_dict.items():
            sum_tot_new = self.cluster_sum_tot[target_cluster]
            delta_q_in = (k_i_in_new / m) - (sum_tot_new * ki / (2 * m * m))
            delta_q_net = delta_q_in - delta_q_out
            delta_q_net_dict[target_cluster] = delta_q_net
        e = time.time()
        #print(f'Evaluation time: {e-s} s')
        
        return delta_q_net_dict
    
    def move_node_and_update(self, node_id, old_cluster_id, new_cluster_id):
        if new_cluster_id == old_cluster_id:
            return
        ki = self.k[node_id]
        self.cluster_label[node_id] = new_cluster_id

        self.cluster_sum_tot[old_cluster_id] -= ki
        self.cluster_sum_tot[new_cluster_id] = self.cluster_sum_tot.get(new_cluster_id, 0.0) + ki

        if self.cluster_sum_tot[old_cluster_id] == 0:
            del self.cluster_sum_tot[old_cluster_id]
            

    def run_standard_louvain(self, edge_index, edge_weight):
        print("\n=================================================")
        print("=== 執行 Scikit-Network Louvain (CPU Optimized) ===")
        print("=================================================")
        s = time.time()

        # --- 1. 資料準備 (Tensor -> Numpy -> CSR Matrix) ---
        # 轉為 Numpy，這步很快
        print("Converting tensors to numpy...")
        row = edge_index[0].cpu().numpy()
        col = edge_index[1].cpu().numpy()
        data = edge_weight.cpu().numpy()

        # 模擬你原本的邏輯：只取偶數 index 的邊 (0, 2, 4...)
        # 相當於原本的 if index % 2 == 1: continue
        # 使用 slicing [::2] 取代 for loop，速度極快
        src = row[::2]
        dst = col[::2]
        weights = data[::2]

        # 決定節點總數
        # 優先使用 self.original_node_ids 的長度，確保包含孤立點
        if hasattr(self, 'original_node_ids') and self.original_node_ids is not None:
            num_nodes = len(self.original_node_ids)
        else:
            num_nodes = int(max(row.max(), col.max()) + 1)

        print(f"Building CSR Matrix for {num_nodes} nodes...")
        
        # 建立 Scipy CSR 矩陣 (scikit-network 需要的輸入格式)
        # 注意：我們會將其視為無向圖，雖然這裡只加了單向，但 scikit-network Louvain 預設會處理對稱性
        adjacency = sparse.csr_matrix((weights, (src, dst)), shape=(num_nodes, num_nodes))
        
        # 確保矩陣是對稱的 (無向圖)
        adjacency = adjacency + adjacency.T

        # --- 2. 執行 Louvain ---
        print("Running Louvain algorithm...")
        # resolution=1.0 是標準設定，shuffle=True 增加隨機性
        louvain = Louvain()
        labels = louvain.fit_predict(adjacency)
        
        e = time.time()
        print(f"Louvain finished.")
        print(f'Total clustering time: {e-s:.4f}s')

        # --- 3. 格式轉換 (為了接上後面的 code) ---
        # scikit-network 回傳的是一個 numpy array，index 是 node_id，value 是 cluster_id
        # 我們把它轉成原本的 dict 格式: {node_id: cluster_id}
        
        final_partition = {i: label for i, label in enumerate(labels)}

        print(f"Final partition dictionary created. Size: {len(final_partition)}")
        print("=================================================\n")

        # --- 以下是你原本的程式碼，完全不用動 ---

        original_cluster_labels = []
        macro = 0
        
        # 確保迴圈次數正確
        total_loop_count = len(self.original_node_ids) if hasattr(self, 'original_node_ids') else num_nodes

        for node in range(total_loop_count):
            if self.macro_mask[node]:
                macro += 1
            else:
                original_cluster_labels.append(final_partition.get(node, -1))
                
        unique_clusters = sorted(set(original_cluster_labels))
        cluster_id_map = {c: idx for idx, c in enumerate(unique_clusters)}
        cluster_labels = []
        for original_cluster_label in original_cluster_labels:
            new_cluster = cluster_id_map.get(original_cluster_label, -1)
            cluster_labels.append(new_cluster)
            
        print(f'Macro: {macro}')
        for _ in range(macro):
            cluster_labels.append(-1)
            
        with open(self.clu_data_path, 'wb') as f:
            pickle.dump(cluster_labels, f)
            
        if self.args.design != 'bigblue2' and self.args.design != 'bigblue4':
            if hasattr(self, 'pos_list') and len(self.pos_list) > 0:
                self.plot_clustering(self.pos_list[0], cluster_labels, 'plot/temp.png')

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