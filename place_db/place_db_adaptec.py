import numpy as np
import os
import random
from operator import itemgetter
from itertools import combinations
from collections import defaultdict
import sys
import pickle
import torch
import math
import time
# Macro dict (macro id -> name, x, y)qwe
# sdfsdf
# sdfsadasddsfdsadsad

"""
def read_node_file(fopen, benchmark): #wtf why can you ignore all non-macro whywhywhywhywhywhywhywhywhwy?????

    node_info = {}
    node_info_all = {}
    node_info_raw_id_name ={}
    node_cnt = 0
    height = 0
    for line in fopen.readlines():
        if not (line.startswith("\t") or line.startswith(" ")):
            continue
        line = line.strip().split()
        if line[-1] != "terminal" and height != 0:
            continue
        elif line[-1] != "terminal" and height == 0:
            height = int(line[2])
            continue
        node_name = line[0]
        x = int(line[1])
        y = int(line[2])
        node_info[node_name] = {"id": node_cnt, "x": x , "y": y }
        node_info_raw_id_name[node_cnt] = node_name
        node_cnt += 1
    print("len node_info", len(node_info))
    return node_info, node_info_raw_id_name, height
"""

def read_node_file(fopen, benchmark): #wtf why can you ignore all non-macro whywhywhywhywhywhywhywhywhwy?????

    node_info = {}
    node_info_blank = {} # this is the all-0 node informations for all cells and macros (which will then used to be filled up with placement data for clustering)
    cluster_ignore_mask = []
    #node_info_raw_id_name ={}
    all_node_cnt = 0
    node2idx = {}
    idx2node = {}
    node_cnt = 0
    height = 0
    a = 0
    for line in fopen.readlines():
        if not (line.startswith("\t") or line.startswith(" ")):
            continue

        line = line.strip().split()
        y = int(line[2])
        if y > 48:
            a += 1
        if line[-1] != "terminal":
            if height == 0:
                height = int(line[2])
            node_name = line[0]
            x = int(line[1])
            y = int(line[2])
            if y > 48:
                print(node_name)
            node_info_blank[node_name] = {"x": x, "y": y, "is_terminal": False}
            cluster_ignore_mask.append(False)
            node2idx[node_name] = all_node_cnt
            idx2node[all_node_cnt] = node_name
            all_node_cnt += 1
        else:
            node_name = line[0]
            x = int(line[1])
            y = int(line[2])
            node_info_blank[node_name] = {"x": x, "y": y, "is_terminal": True}
            cluster_ignore_mask.append(True)
            node_info[node_name] = {"id": node_cnt, "x": x, "y": y, "area": float(x * y), "is_terminal": True, "raw_x":0, "raw_y":0, "fixed": False}
            #node_info_raw_id_name[node_cnt] = node_name
            node_cnt += 1
            node2idx[node_name] = all_node_cnt
            idx2node[all_node_cnt] = node_name
            all_node_cnt += 1
    print("len node_info", len(node_info))
    return node_info, node_info_blank, height, cluster_ignore_mask, node2idx, idx2node



def read_net_file(fopen, node_info):
    net_info = {}
    net_name = None
    net_cnt = 0
    hyperedges = []
    current_net = None
    for line in fopen.readlines():
        if not (line.startswith("\t") or line.startswith(" ")) and not line.startswith("NetDegree"):
            continue
        line = line.strip().split()
        if line[0] == "NetDegree":
            net_name = line[-1]
            if current_net != None:
                hyperedges.append(current_net)
            current_net = []
        else:
            node_name = line[0]
            current_net.append(node_name)
            if node_name in node_info:
                if not net_name in net_info:
                    net_info[net_name] = {}
                    net_info[net_name]["nodes"] = {}
                    net_info[net_name]["ports"] = {}
                if not node_name in net_info[net_name]["nodes"]:
                    x_offset = float(line[-2])
                    y_offset = float(line[-1])
                    net_info[net_name]["nodes"][node_name] = {}
                    net_info[net_name]["nodes"][node_name] = {"x_offset": x_offset, "y_offset": y_offset}
    hyperedges.append(current_net)
    for net_name in list(net_info.keys()):
        if len(net_info[net_name]["nodes"]) <= 1:
            net_info.pop(net_name)
    for net_name in net_info:
        net_info[net_name]['id'] = net_cnt
        net_cnt += 1
    print("adjust net size = {}".format(len(net_info)))
    return net_info, hyperedges

def construct_incidence_data(hyperedges, node2idx): # its a sparse tensor (for HyperGCN)
    row_indices = []
    col_indices = []
    for e_idx, hyperedge in enumerate(hyperedges):
        for node in hyperedge:
            if node in node2idx:
                row_indices.append(node2idx[node])  # node idx
                col_indices.append(e_idx)           # edge idx

    indices = torch.tensor([row_indices, col_indices], dtype=torch.long)
    values = torch.ones(len(row_indices), dtype=torch.float32)

    num_nodes = len(node2idx)
    num_edges = len(hyperedges)
    incidence_sparse = torch.sparse_coo_tensor(indices, values, size=(num_nodes, num_edges))
    return incidence_sparse

def construct_edge_data(hyperedges, node2idx): # a sparse tensor (for GraphSAGE, GAT)
    edge_dict = defaultdict(float)

    for hyperedge in hyperedges:
        # 取得節點 index
        net_nodes = [node2idx[n] for n in hyperedge if n in node2idx]
        for u, v in combinations(net_nodes, 2):
            edge_dict[(u, v)] += 1.0  # 可以視情況加權重
            edge_dict[(v, u)] += 1.0  # 無向圖雙邊

    # 拆解 edge_dict 為 edge_index 與 edge_weight
    edges = list(edge_dict.keys())
    edge_weight = torch.tensor([edge_dict[e] for e in edges], dtype=torch.float)
    edge_index = torch.tensor(edges, dtype=torch.long) # (num_edges, 2)
    edge_index = edge_index.t().contiguous() # (2, num_edges)

    return edge_index, edge_weight

    edge_index = []
    for hyperedge in hyperedges:
        net_nodes = []
        for node in hyperedge:
            if node in node2idx:
                net_nodes.append(node2idx[node])
        for u, v in combinations(net_nodes, 2):
            edge_index.append([u, v])
            edge_index.append([v, u])
    return edge_index



def get_comp_hpwl_dict(node_info, net_info):
    comp_hpwl_dict = {}
    for net_name in net_info:
        max_idx = 0
        for node_name in net_info[net_name]["nodes"]:
            max_idx = max(max_idx, node_info[node_name]["id"])
        if not max_idx in comp_hpwl_dict:
            comp_hpwl_dict[max_idx] = []
        comp_hpwl_dict[max_idx].append(net_name)
    return comp_hpwl_dict


def get_node_to_net_dict(node_info, net_info):
    node_to_net_dict = {}
    for node_name in node_info:
        node_to_net_dict[node_name] = set()
    for net_name in net_info:
        for node_name in net_info[net_name]["nodes"]:
            node_to_net_dict[node_name].add(net_name)
    return node_to_net_dict


def get_port_to_net_dict(port_info, net_info):
    port_to_net_dict = {}
    for port_name in port_info:
        port_to_net_dict[port_name] = set()
    for net_name in net_info:
        for port_name in net_info[net_name]["ports"]:
            port_to_net_dict[port_name].add(net_name)
    return port_to_net_dict

def read_pl_file(fopen, node_info):
    max_height = 0
    max_width = 0
    for line in fopen.readlines():
        if not line.startswith('o'):
            continue
        line = line.strip().split()
        node_name = line[0]
        if not node_name in node_info:
            continue
        place_x = int(line[1])
        place_y = int(line[2])
        if line[5] == '/FIXED':
            node_info[node_name]["fixed"] = True
        else:
            node_info[node_name]["fixed"] = False

        max_height = max(max_height, node_info[node_name]["x"] + place_x)
        max_width = max(max_width, node_info[node_name]["y"] + place_y)
        node_info[node_name]["raw_x"] = place_x
        node_info[node_name]["raw_y"] = place_y
    return max(max_height, max_width), max(max_height, max_width)


def read_scl_file(fopen, expansion_ratio):
    numrows = 0
    sitespacing = 0
    height_per_row = 0
    suborigin_per_row = 99999999999999999999
    numsites_per_row = 0
    max_height = 0
    max_width = 0
    for line in fopen.readlines():
        if not (line.startswith("\t") or line.startswith(" ") or line.startswith("N")):
            continue
        line = line.strip().split()
        if line[0] == "NumRows":
            numrows = int(line[2])
        elif line[0] == "Height":
            if height_per_row == 0:
                height_per_row = float(line[2])
            elif int(line[2]) != height_per_row:
                print('error!! cannot deal with multi row height')
                sys.exit()
        elif line[0] == "Sitespacing":
            sitespacing = float(line[2])
        elif line[0] == "SubrowOrigin":
            if int(line[2]) < suborigin_per_row:
                suborigin_per_row = int(float(line[2]))
            if int(line[5]) > numsites_per_row:
                numsites_per_row = int(int(line[5]) * sitespacing)
        """
        elif line[0] == "SubrowOrigin":
            if suborigin_per_row == 0:
                suborigin_per_row = int(line[2])
            elif int(line[2]) != suborigin_per_row:
                print('error!! cannot deal with non rectangle die (SubrowOrigin mismatch)')
                sys.exit()
            if numsites_per_row == 0:
                numsites_per_row = int(line[5])
            elif int(line[5]) != numsites_per_row:
                print('error!! cannot deal with non rectangle die (numsites mismatch)')
                sys.exit()"
        """
    max_width = numsites_per_row
    max_height = int(height_per_row * numrows)
    return expansion_ratio*max_height, expansion_ratio*max_width



def get_node_id_to_name(node_info, node_to_net_dict):
    node_name_and_num = []
    for node_name in node_info:
        node_name_and_num.append((node_name, len(node_to_net_dict[node_name])))
    node_name_and_num = sorted(node_name_and_num, key=itemgetter(1), reverse = True)
    print("node_name_and_num", node_name_and_num)
    node_id_to_name = [node_name for node_name, _ in node_name_and_num]
    for i, node_name in enumerate(node_id_to_name):
        node_info[node_name]["id"] = i
    return node_id_to_name

def get_node_id_to_name_topology(node_info, node_to_net_dict, net_info, benchmark):
    full_adjacency = {}
    for net_name in net_info:
        for n1, n2 in combinations(net_info[net_name]['nodes'], 2):
            full_adjacency.setdefault(n1, set()).add(n2)
            full_adjacency.setdefault(n2, set()).add(n1)
    def _order_for_subset(nodes_subset):
        node_id_to_name = []
        visited_node = set()

        # 篩出子集合使用的度量
        node_net_num = {n: len(node_to_net_dict[n]) for n in nodes_subset}

        # 這兩個特徵在原本程式未被使用；保留計算但不影響排序
        node_net_num_max = max(node_net_num.values()) if node_net_num else 1
        # print("node_net_num_max", node_net_num_max)
        node_net_num_fea = {n: node_net_num[n]/node_net_num_max for n in nodes_subset}

        node_area = {n: node_info[n]['x'] * node_info[n]['y'] for n in nodes_subset}
        node_area_max = max(node_area.values()) if node_area else 1
        # print("node_area_max = {}".format(node_area_max))
        node_area_fea = {n: node_area[n]/node_area_max for n in nodes_subset}

        # 若 V 在子集合中，維持原本的優先處理（僅限該子集合）
        if "V" in nodes_subset:
            add_node = "V"
            visited_node.add(add_node)
            node_id_to_name.append((add_node, node_net_num[add_node]))
            node_net_num.pop(add_node)

        # 若子集合仍有節點，挑一個連接最多 nets 的開始
        if node_net_num:
            add_node = max(node_net_num, key=lambda v: node_net_num[v])
            visited_node.add(add_node)
            node_id_to_name.append((add_node, node_net_num[add_node]))
            node_net_num.pop(add_node)

        # 主循環（完全沿用你原本的候選人與權重邏輯）
        while len(node_id_to_name) < len(nodes_subset):
            candidates = {}
            for n in visited_node:
                # 僅考慮子集合內的鄰接
                for n2 in full_adjacency.get(n, ()):
                    if n2 in visited_node or n2 not in nodes_subset:
                        continue
                    candidates[n2] = candidates.get(n2, 0) + 1

            # 把還沒訪問、又沒有被鄰接到的子集合節點補進 candidates（同原程式）
            for n in nodes_subset:
                if n not in visited_node and n not in candidates:
                    candidates[n] = 0

            if candidates:
                if benchmark != 'ariane':
                    if benchmark == "bigblue3":
                        add_node = max(
                            candidates,
                            key=lambda v: candidates[v]*1
                                           + node_net_num[v]*100000
                                           + node_info[v]['x']*node_info[v]['y']*1
                                           + int(hash(v) % 10000) * 1e-6
                        )
                    else:
                        add_node = max(
                            candidates,
                            key=lambda v: candidates[v]*1
                                           + node_net_num[v]*1000
                                           + node_info[v]['x']*node_info[v]['y']*1
                                           + int(hash(v) % 10000) * 1e-6
                        )
                else:
                    add_node = max(
                        candidates,
                        key=lambda v: candidates[v]*30000
                                       + node_net_num[v]*1000
                                       + node_info[v]['x']*node_info[v]['y']*1
                                       + int(hash(v) % 10000) * 1e-6
                    )
            else:
                # 退化情況（同原程式）
                if benchmark != 'ariane':
                    if benchmark == "bigblue3":
                        add_node = max(
                            node_net_num,
                            key=lambda v: node_net_num[v]*100000
                                           + node_info[v]['x']*node_info[v]['y']*1
                        )
                    else:
                        add_node = max(
                            node_net_num,
                            key=lambda v: node_net_num[v]*1000
                                           + node_info[v]['x']*node_info[v]['y']*1
                        )
                else:
                    add_node = max(
                        node_net_num,
                        key=lambda v: node_net_num[v]*1000
                                       + node_info[v]['x']*node_info[v]['y']*1
                    )

            visited_node.add(add_node)
            node_id_to_name.append((add_node, node_net_num[add_node]))
            node_net_num.pop(add_node)

        return [x for x, _ in node_id_to_name]
    no_name_nodes = [n for n in node_info if 'name' not in node_info[n]]
    has_name_nodes = [n for n in node_info if 'name' in node_info[n]]

    # 兩段各自跑原本邏輯
    order_no_name = _order_for_subset(no_name_nodes) if no_name_nodes else []
    order_has_name = _order_for_subset(has_name_nodes) if has_name_nodes else []

    # 合併：無 name 絕對在前面
    node_id_to_name_res = order_no_name + order_has_name

    # 依最終順序回填 id
    for i, node_name in enumerate(node_id_to_name_res):
        node_info[node_name]["id"] = i

    return node_id_to_name_res


def get_node_id_to_name_topology_2(node_info):
    """
    根據節點面積 (x * y) 降序排列節點名稱。

    Args:
        node_info: 字典，鍵為節點名稱，值為包含 'x', 'y' 的字典。

    Returns:
        按面積降序排列的節點名稱列表。
    """
    # 計算每個節點的面積並創建 (節點名稱, 面積) 的元組列表
    node_areas = [(name, info['x'] * info['y']) for name, info in node_info.items()]

    # 根據面積進行降序排序
    node_areas.sort(key=lambda item: item[1], reverse=True)

    # 提取排序後的節點名稱
    node_id_to_name_res = [name for name, area in node_areas]

    # 按照新的順序更新 node_info 中每個節點的 id
    for i, node_name in enumerate(node_id_to_name_res):
        node_info[node_name]["id"] = i

    return node_id_to_name_res


"""
def get_node_id_to_name_topology(node_info, node_to_net_dict, net_info, benchmark):
    node_id_to_name = []
    adjacency = {}
    for net_name in net_info:
        for node_name_1, node_name_2 in list(combinations(net_info[net_name]['nodes'],2)):
            if node_name_1 not in adjacency:
                adjacency[node_name_1] = set()
            if node_name_2 not in adjacency:
                adjacency[node_name_2] = set()
            adjacency[node_name_1].add(node_name_2)
            adjacency[node_name_2].add(node_name_1)

    visited_node = set()

    node_net_num = {}
    for node_name in node_info:
        node_net_num[node_name] = len(node_to_net_dict[node_name])

    node_net_num_fea= {}
    node_net_num_max = max(node_net_num.values())
    print("node_net_num_max", node_net_num_max)
    for node_name in node_info:
        node_net_num_fea[node_name] = node_net_num[node_name]/node_net_num_max

    node_area_fea = {}
    node_area_max_node = max(node_info, key = lambda x : node_info[x]['x'] * node_info[x]['y'])
    node_area_max = node_info[node_area_max_node]['x'] * node_info[node_area_max_node]['y']
    print("node_area_max = {}".format(node_area_max))
    for node_name in node_info:
        node_area_fea[node_name] = node_info[node_name]['x'] * node_info[node_name]['y'] / node_area_max

    if "V" in node_info:
        add_node = "V"
        visited_node.add(add_node)
        node_id_to_name.append((add_node, node_net_num[add_node]))
        node_net_num.pop(add_node)

    add_node = max(node_net_num, key = lambda v: node_net_num[v])
    visited_node.add(add_node)
    node_id_to_name.append((add_node, node_net_num[add_node]))
    node_net_num.pop(add_node)

    while len(node_id_to_name) < len(node_info):
        candidates = {}
        for node_name in visited_node:
            if node_name not in adjacency:
                continue
            for node_name_2 in adjacency[node_name]:
                if node_name_2 in visited_node:
                    continue
                if node_name_2 not in candidates:
                    candidates[node_name_2] = 0
                candidates[node_name_2] += 1
        for node_name in node_info:
            if node_name not in candidates and node_name not in visited_node:
                candidates[node_name] = 0
        if len(candidates) > 0:
            if benchmark != 'ariane':
                if benchmark == "bigblue3":
                    add_node = max(candidates, key = lambda v: candidates[v]*1 + node_net_num[v]*100000 +\
                        node_info[v]['x']*node_info[v]['y'] * 1 +int(hash(v)%10000)*1e-6)
                else:
                    add_node = max(candidates, key = lambda v: candidates[v]*1 + node_net_num[v]*1000 +\
                        node_info[v]['x']*node_info[v]['y'] * 1 +int(hash(v)%10000)*1e-6)
            else:
                add_node = max(candidates, key = lambda v: candidates[v]*30000 + node_net_num[v]*1000 +\
                    node_info[v]['x']*node_info[v]['y']*1 +int(hash(v)%10000)*1e-6)
        else:
            if benchmark != 'ariane':
                if benchmark == "bigblue3":
                    add_node = max(node_net_num, key = lambda v: node_net_num[v]*100000 + node_info[v]['x']*node_info[v]['y']*1)
                else:
                    add_node = max(node_net_num, key = lambda v: node_net_num[v]*1000 + node_info[v]['x']*node_info[v]['y']*1)
            else:
                add_node = max(node_net_num, key = lambda v: node_net_num[v]*1000 + node_info[v]['x']*node_info[v]['y']*1)

        visited_node.add(add_node)
        node_id_to_name.append((add_node, node_net_num[add_node]))
        node_net_num.pop(add_node)
    for i, (node_name, _) in enumerate(node_id_to_name):
        node_info[node_name]["id"] = i
    # print("node_id_to_name")
    # print(node_id_to_name)
    node_id_to_name_res = [x for x, _ in node_id_to_name]
    return node_id_to_name_res
"""
def load_cluster_label(path):
    with open(path, 'rb') as f:
        cluster_label = pickle.load(f)
    return cluster_label



class PlaceDB_adaptec():

    def __init__(self, benchmark ,  args):
        self.benchmark = benchmark
        self.args=args
        if benchmark == "ariane" or benchmark == "sample_clustered":
            path = benchmark + '/netlist.pb.txt'
            pbtxt = get_netlist_info_dict(path)
            self.node_info, self.node_info_raw_id_name = get_node_info(pbtxt)
            self.node_cnt = len(self.node_info)
            self.net_info, self.port_info = get_net_info(pbtxt)
            self.net_cnt = len(self.net_info)
            self.max_height, self.max_width = 357, 357
            self.port_to_net_dict = get_port_to_net_dict(self.port_info, self.net_info)
        else:
            node_file = open(os.path.join(benchmark+".nodes"), "r")
            self.node_info, self.node_info_blank, self.row_height, self.cluster_ignore_mask, self.node2idx, self.idx2node = read_node_file(node_file, benchmark)  #read_node_file
            pl_file = open(os.path.join(benchmark+".pl"), "r")
            self.port_info = {}
            self.node_cnt = len(self.node_info)
            node_file.close()
            net_file = open(os.path.join(benchmark+".nets"), "r")
            self.net_info, self.hyperedges = read_net_file(net_file, self.node_info) #read_net_file
            #self.edge_index, self.edge_weight = construct_edge_data(self.hyperedges, self.node2idx)
            #self.incidence = construct_incidence_data(self.hyperedges, self.node2idx)
            self.net_cnt = len(self.net_info)
            net_file.close()
            pl_file = open(os.path.join(benchmark+".pl"), "r")
            self.max_height, self.max_width = read_pl_file(pl_file, self.node_info) #read_pl_file
            pl_file.close()
            scl_file = open(os.path.join(benchmark+".scl"), "r")
            self.max_height, self.max_width = read_scl_file(scl_file, args.expansion_ratio) #read_scl_file
            print("max_width = {}".format(self.max_width))
            print("max_height = {}".format(self.max_height))
            scl_file.close()
            self.port_to_net_dict = {}
            # Save the original net_info (macro-only, with real x/y offsets) and
            # node_to_net_dict (original macro names) BEFORE expansion() replaces
            # self.net_info / self.node_to_net_dict with the cluster-graph versions
            # (which hard-code all offsets to 0 and use cluster-node IDs).
            # Python name rebinding in merge_with_clustering_data means the objects
            # pointed to here remain intact after expansion.
            self.net_info_pre_expansion       = self.net_info   # {net_name: {"nodes": {macro_name: {"x_offset":..,"y_offset":..}}}}
            # node_to_net_dict_pre_expansion is assigned below after get_node_to_net_dict
        self.node_to_net_dict = get_node_to_net_dict(self.node_info, self.net_info)
        if not (benchmark == "ariane" or benchmark == "sample_clustered"):
            self.node_to_net_dict_pre_expansion = self.node_to_net_dict  # {orig_macro_name: set(net_names)}
        #self.node_id_to_name = get_node_id_to_name_topology(self.node_info, self.node_to_net_dict, self.net_info, self.benchmark)
        """print(f'node_info: {self.node_info}')
        print(f'node_cnt: {self.node_cnt}')
        print(f'net_info: {self.net_info}')
        print(f'net_cnt: {self.net_cnt}')
        print(f'node_to_net_dict: {self.node_to_net_dict}')
        print(f'node2idx: {self.node2idx}')
        print(f'idx2node: {self.idx2node}')
        sys.exit()"""

        #self.pure_edge_expansion()

        #self.print_info_after_reconstruction()
    def expansion(self, cluster_label_folder=None, use_cluster=True):
        """
        Load cluster label and merge with clustering data.

        Args:
            cluster_label_folder: path to cluster label file (required if use_cluster=True)
            use_cluster: if True, load cluster label and merge; if False, build graph without clustering
        """
        if use_cluster:
            assert cluster_label_folder is not None, "cluster_label_folder must be provided when use_cluster=True"
            with open(cluster_label_folder, 'rb') as f:
                cluster_label = pickle.load(f)
            if not isinstance(cluster_label, list):
                self.cluster_label = cluster_label.tolist()
            else:
                self.cluster_label = cluster_label

            macro_num = len(self.node_info)
            self.merge_with_clustering_data(self.cluster_label) #仔細看過
            self.args.num_cluster =  len(self.node_info) - macro_num
            print(f'Adjust cluster num: {self.args.num_cluster}')
        else:
            print('Building graph without clustering (using original hypergraph with clique expansion)...')
            self.build_graph_without_clustering()
            self.args.num_cluster = 0
            print(f'Cluster num: {self.args.num_cluster}')

        # Build reverse mapping: original macro name → new node_id string.
        # After expansion, macros have a 'name' key in node_info; cluster nodes don't.
        self.orig_macro_to_node_id = {
            info['name']: nid
            for nid, info in self.node_info.items()
            if 'name' in info
        }

        self.print_info_after_reconstruction()

    def print_info_after_reconstruction(self):
        print('=======================================================================')
        print('=======================================================================')
        print(f'node_cnt: {self.node_cnt}')
        print(f'net_cnt: {self. net_cnt}')
        print(f'net_cnt_clique_expansion: {self.net_cnt_clique_expansion}')
        print('=======================================================================')
        print('=======================================================================')

    def build_graph_without_clustering(self):
        """
        Build graph data structures without clustering.
        This creates the same data structure format as merge_with_clustering_data,
        but includes only terminal nodes.

        Creates:
        1. node_info - same format as after clustering
        2. net_info - hypergraph based on original hyperedges (only terminal connections)
        3. net_info_clique_expansion - pairwise graph from clique expansion
        4. node_to_net_dict - for hypergraph
        5. node_to_net_dict_clique_expansion - for pairwise graph
        6. node_id_to_name - ordering for node placement
        """
        start_time = time.time()

        ## Create new node_info - only terminal nodes
        node_info = {}
        node_cnt = 0

        # Add only terminal cells as individual nodes
        for node_name in self.node_info:
            node_info[str(node_cnt)] = {
                "id": int(node_cnt),
                "x": self.node_info[node_name]["x"],
                "y": self.node_info[node_name]["y"],
                "area": self.node_info[node_name]["area"],
                "name": node_name,
                "raw_x": self.node_info[node_name]["raw_x"],
                "raw_y": self.node_info[node_name]["raw_y"],
                "fixed": self.node_info[node_name].get("fixed", False)
            }
            node_cnt += 1


        end_time = time.time()
        print(f"create node_info: {end_time - start_time:.4f} s")

        ## Create node_name to node_id mapping for building hypergraph
        node_name_to_id = {}
        current_id = 0
        for node_name in self.node_info:
            node_name_to_id[node_name] = current_id
            current_id += 1

        ## Create hypergraph data (net_info)
        def construct_hypergraph():
            net_info = {}
            edge_dict = defaultdict(int)

            for net_name, net_data in self.net_info.items():
                node_set = set()
                for node_name in net_data["nodes"]:
                    node_id = str(node_name_to_id[node_name])
                    if not net_name in net_info:
                        net_info[net_name] = {}
                        net_info[net_name]["nodes"] = {}
                        net_info[net_name]["nodes"][node_id] = {}
                    else:
                        net_info[net_name]["nodes"][node_id] = {"x_offset": 0, "y_offset": 0}
                    node_set.add(node_name_to_id[node_name])

                nodes = list(node_set)
                if len(nodes) > 1:
                    p = len(nodes)
                    for u, v in combinations(nodes, 2):
                        edge_dict[tuple(sorted((u, v)))] += 1 / (p - 1)

            edge_index = list(edge_dict.keys())
            edge_weight = list(edge_dict.values())
            edge_index = [(str(a), str(b)) for (a, b) in edge_index]
            return edge_index, edge_weight, net_info

        start_time = time.time()
        edge_index, edge_weight, net_info = construct_hypergraph()
        net_cnt = len(net_info)
        end_time = time.time()
        print(f"create hypergraph data: {end_time - start_time:.4f} s")

        ## Create net_info_clique_expansion (pairwise graph)
        start_time = time.time()
        net_info_clique_expansion = {}
        for idx, (edge, weight) in enumerate(zip(edge_index, edge_weight)):
            net_info_clique_expansion[idx] = {"weights": weight, "nodes": list(edge)}
        net_cnt_clique_expansion = len(net_info_clique_expansion)
        end_time = time.time()

        ## Create node_to_net_dict (for hypergraph)
        start_time = time.time()
        node_to_net_dict = {}
        for node_name in node_info:
            node_to_net_dict[node_name] = set()
        for net_name, net_data in net_info.items():
            for node_name in net_data["nodes"]:
                node_to_net_dict[node_name].add(net_name)

        ## Create node_to_net_dict_clique_expansion (for pairwise graph)
        node_to_net_dict_clique_expansion = {}
        for node_name in node_info:
            node_to_net_dict_clique_expansion[node_name] = set()
        for net_idx, net_data in net_info_clique_expansion.items():
            for node_id in net_data["nodes"]:
                if node_id in node_to_net_dict_clique_expansion:
                    node_to_net_dict_clique_expansion[node_id].add(net_idx)
        end_time = time.time()

        ## Assign to self
        self.node_info = node_info
        self.node_cnt = node_cnt
        self.net_info = net_info
        self.net_cnt = net_cnt
        self.node_to_net_dict = node_to_net_dict
        self.edge_index = edge_index
        self.edge_weight = edge_weight
        self.net_info_clique_expansion = net_info_clique_expansion
        self.net_cnt_clique_expansion = net_cnt_clique_expansion
        self.node_to_net_dict_clique_expansion = node_to_net_dict_clique_expansion

        self.node_id_to_name = get_node_id_to_name_topology_2(self.node_info)
        ## Create node_id_to_name
        #node_id_to_name = [None] * (node_cnt)
        #for node_name in node_info:
        #    id = node_info[node_name]["id"]
        #    node_id_to_name[id] = node_name
        #self.node_id_to_name = node_id_to_name
        #sys.exit()
        print(f"build_graph_without_clustering completed in {time.time() - start_time:.4f} s")


    def merge_with_clustering_data(self, cluster_label, ):
        # This function revise original:
        # 1. node_info
        # 2. node_cnt
        # 3. net_info
        # 4. net_cnt
        # 5. node_to_net_dict
        # 6. node_id_to_name
        # 7. edge_index
        # 8. edge_weight
        # 9. net_info_clique_expansion
        # 10. net_cnt_clique_expansion
        # 11. node_to_net_dict_clique_expansion
        # to fit in the netlist after clustering

        ## =======TODO========= ##
        #  count the area of each clustering
        start_time = time.time()
        cluster_area_sum = defaultdict(float)
        for idx, cluster_idx in enumerate(cluster_label):
            if cluster_idx == -1:
                continue
            area = self.node_info_blank[self.idx2node[idx]]["x"] * self.node_info_blank[self.idx2node[idx]]["y"]
            cluster_area_sum[cluster_idx] += area
        end_time = time.time()

        ## =======TODO========= ##
        #  create new node_info
        start_time = time.time()
        node_info = {}
        node_cnt = 0
        for cluster_idx, total_area in cluster_area_sum.items():
            diameter = 2 * math.sqrt(total_area / math.pi)
            side_length = diameter / math.sqrt(2)
            square_area = 1.4 * (side_length ** 2)
            node_info[str(int(cluster_idx))] = {"id": int(cluster_idx), "x": side_length, "y": side_length, "area": square_area, "fixed": False}
            node_cnt += 1
        if self.args.design != 'bigblue2' and self.args.design != 'bigblue4':
            for id, node_name in enumerate(self.node_info):
                node_info[str(node_cnt)] = {"id": int(node_cnt),
                                        "x": self.node_info[node_name]["x"],
                                        "y": self.node_info[node_name]["y"],
                                        "area": self.node_info[node_name]["area"],
                                        "name": node_name,
                                        "raw_x": self.node_info[node_name]["raw_x"],
                                        "raw_y": self.node_info[node_name]["raw_y"],
                                        "fixed": self.node_info[node_name].get("fixed", False)
                                        }
                assert cluster_label[self.node2idx[node_name]] == -1
                #print(f'{cluster_label[self.node2idx[node_name]]}, {id}, {node_name}, {node_cnt}')
                cluster_label[self.node2idx[node_name]] = node_cnt
                node_cnt += 1
        end_time = time.time()
        print(f"create node_info: {end_time - start_time:.4f} s")
        ## =======TODO========= ##
        #  create hypergraph data
        def construct_cluster_graph(): # a sparse cluster nodes graph (usually few in nodes but huge in hyperedges)
            net_info = {}
            edge_dict = defaultdict(int)
            for hyperedge in self.hyperedges:
                cluster_set = set()
                net_name = 'N'+str(len(net_info))
                net_info[net_name] = {}
                net_info[net_name]["nodes"] = {}
                for node_name in hyperedge:
                    if node_name in self.node2idx:
                        node_idx = self.node2idx[node_name]
                        net_info[net_name]["nodes"][str(int(cluster_label[node_idx]))] = {"x_offset": 0, "y_offset": 0}
                        cluster_set.add(int(cluster_label[node_idx])) # set add: not repeated adding
                clusters = list(cluster_set)

                if len(clusters) > 1:
                    p = len(clusters)
                    for u,v in combinations(clusters, 2):
                        edge_dict[tuple(sorted((u,v)))] += 1/(p-1)
            edge_index = list(edge_dict.keys())
            edge_weight = list(edge_dict.values())
            edge_index = [(str(a), str(b)) for (a, b) in edge_index]
            return edge_index, edge_weight, net_info
        start_time = time.time()
        edge_index, edge_weight, net_info = construct_cluster_graph()
        # Log-compress weights to reduce heavy c2c dominance while preserving relative order
        # log(1+w): c2c ~50 → ~3.9, m2c ~0.5 → ~0.4, m2m ~0.1 → ~0.095
        edge_weight = [math.log(1 + w) for w in edge_weight]
        # net info: dict keys, net name. "nodes": dict with keys are nodes names
        net_cnt = len(net_info)
        end_time = time.time()
        print(f"create hypergraph data: {end_time - start_time:.4f} s")
        ## =======TODO========= ##
        #  create new net_info
        start_time = time.time()
        net_info_clique_expansion = {}
        for idx, (edge, weight) in enumerate(zip(edge_index, edge_weight)):
            net_info_clique_expansion[idx] = {"weights": weight, "nodes": list(edge)} # dict keys, idx. "nodes": list of id
        net_cnt_clique_expansion = len(net_info_clique_expansion)
        end_time = time.time()
        ## =======TODO========= ##
        #  create node_to_net_dict
        start_time = time.time()
        node_to_net_dict_clique_expansion = {}
        for node_name in node_info:
            node_to_net_dict_clique_expansion[node_name] = set()
        for net_idx, net_data in net_info_clique_expansion.items():
            for node_id in net_data["nodes"]:
                node_to_net_dict_clique_expansion[str(node_id)].add(net_idx) # node_to_net_dict_clique_expansion: get nets 'id'
        node_to_net_dict = {}
        for node_name in node_info:
            node_to_net_dict[node_name] = set()
        for net_name, net_data in net_info.items():
            for node_name in net_data["nodes"]:
                node_to_net_dict[node_name].add(net_name) # node_to_net_dict: get nets ''name'
        end_time = time.time()

        self.node_info = node_info
        self.node_cnt = node_cnt
        self.net_info = net_info
        self.net_cnt = net_cnt
        self.node_to_net_dict = node_to_net_dict
        self.edge_index = edge_index
        self.edge_weight = edge_weight
        self.net_info_clique_expansion = net_info_clique_expansion
        self.net_cnt_clique_expansion = net_cnt_clique_expansion
        self.node_to_net_dict_clique_expansion = node_to_net_dict_clique_expansion
        if self.args.design != 'bigblue2' and self.args.design != 'bigblue5' and self.args.design != 'bigblue4':
            self.node_id_to_name = get_node_id_to_name_topology(self.node_info, self.node_to_net_dict_clique_expansion, self.net_info_clique_expansion, self.benchmark)
        else:
            node_id_to_name = [None] * (node_cnt)
            for node_name in node_info:
                id = node_info[node_name]["id"]
                node_id_to_name[id] = node_name

            self.node_id_to_name = node_id_to_name
        #self.node_id_to_name = node_id_to_name
        """print(f'node_info: {self.node_info}')
        print(f'node_cnt: {self.node_cnt}')
        print(f'net_info: {self.net_info}')
        print(f'net_cnt: {self.net_cnt}')
        print(f'node_to_net_dict: {self.node_to_net_dict}')
        print(f'net_info_clique_expansion: {self.net_info_clique_expansion}')
        print(f'net_cnt_clique_expansion: {self.net_cnt_clique_expansion}')
        print(f'node_to_net_dict_clique_expansion: {self.node_to_net_dict_clique_expansion}')
        print(f'node_id_to_name: {self.node_id_to_name}')
        sys.exit()"""

    def debug_edge_weights(self, sample_n=100):
        """
        Print sampled edges from net_info_clique_expansion, split by type:
          1. macro  → macro
          2. macro  → cell-group
          3. cell-group → cell-group
        """
        import random

        node_info = self.node_info

        def is_macro(name):
            return 'name' in node_info.get(str(name), {})

        m2m, m2c, c2c = [], [], []
        for net in self.net_info_clique_expansion.values():
            n1, n2 = str(net['nodes'][0]), str(net['nodes'][1])
            w = net['weights']
            macro1, macro2 = is_macro(n1), is_macro(n2)
            entry = (n1, n2, w)
            if macro1 and macro2:
                m2m.append(entry)
            elif macro1 or macro2:
                m2c.append(entry)
            else:
                c2c.append(entry)

        def show(label, lst):
            print(f'\n── {label}  (total: {len(lst)}) ──')
            sample = random.sample(lst, min(sample_n, len(lst)))
            sample.sort(key=lambda x: -x[2])   # sort by weight desc
            for n1, n2, w in sample:
                print(f'  {n1:>12s} ↔ {n2:<12s}  w={w:.4f}')

        show('macro → macro',      m2m)
        show('macro → cell-group', m2c)
        show('cell-group → cell-group', c2c)

        print(f'\nSummary: m2m={len(m2m)}, m2c={len(m2c)}, c2c={len(c2c)}, '
              f'total={len(m2m)+len(m2c)+len(c2c)}')

    def debug_str(self):
        print("node_cnt = {}".format(len(self.node_info)))
        print("net_cnt = {}".format(len(self.net_info)))
        print("max_height = {}".format(self.max_height))
        print("max_width = {}".format(self.max_width))

    def print_node(self): ###only print first 10
        i = 0
        for n in self.node_info:
            if i>10:
                break
            print(f'{n}: {self.node_info[n]["id"]}, {self.node_info[n]["x"]}, {self.node_info[n]["y"]}')
            i += 1

    def dump_net_file(self, output_folder):
        print('Dump net file...')
        data_path = output_folder+'.edges'
        with open(data_path, 'wb') as f:
            pickle.dump({'edge_index': self.edge_index, 'edge_weight': self.edge_weight}, f)

    def dump_node_file(self, output_folder, placedb_dreamplace, x_pos_list, y_pos_list):
        print('Dump node file...')
        data_path = output_folder+'.nodes'
        pos_list = []
        for x_pos, y_pos in zip(x_pos_list, y_pos_list):
            pos = []
            for id in range(len(x_pos)):
                node_name = placedb_dreamplace.node_names[id]
                node_name = node_name.decode('utf-8')
                x, y = x_pos[id], y_pos[id]
                idx = self.node2idx[node_name]
                pos.append([x,y])
            pos_list.append(pos)
        pos_list = np.array(pos_list, dtype=np.float32)
        with open(data_path, 'wb') as f:
            pickle.dump(pos_list, f)

    def dump_info_file(self, output_folder):
        print('Dump info file...')
        data_path = output_folder+'.info'
        with open(data_path, 'wb') as f:
            pickle.dump((self.cluster_ignore_mask, self.node2idx), f)

    def dump_incidence_file(self, output_folder):
        print('Dump incidence file...')
        data_path = output_folder+'.incs'
        with open(data_path, 'wb') as f:
            pickle.dump(self.incidence, f)

    def dump_maskplace_clustering_data(self, output_folder):
        print('Dump nodes file...')
        data_path = output_folder+'.nodes'
        with open(data_path, "w", encoding="utf-8") as f:
            f.write('UCLA nodes 1.0\n')
            f.write('# Created	:	Jan  6 2005\n')
            f.write('# User   	:	Gi-Joon Nam & Mehmet Yildiz at IBM Austin Research({gnam, mcan}@us.ibm.com)\n')
            f.write('\n')
            line = 'NumNodes :  ' + str(len(self.node_info)) +'\n'
            f.write(line)
            line = 'NumTerminals :  ' + str(len(self.node_info))+'\n'
            f.write(line)
            for n in self.node_info:
                line = '    ' + n + '   ' + str(self.node_info[n]["x"]) + ' ' + str(self.node_info[n]["y"]) + ' terminal\n'
                f.write(line)
        print('Dump nets file...')
        data_path = output_folder + '.nets'
        with open(data_path, "w", encoding="utf-8") as f:
            f.write('UCLA nets 1.0\n')
            f.write('# Created	:	Jan  6 2005\n')
            f.write('# User   	:	Gi-Joon Nam & Mehmet Yildiz at IBM Austin Research({gnam, mcan}@us.ibm.com)\n')
            f.write('\n')
            line = 'NumNets :   ' + str(len(self.net_info))+'\n'
            f.write(line)
            f.write('NumPins    :   9999999999\n')
            f.write('')
            for n in self.net_info:
                line = 'NetDegree   :   ' + str(len(self.net_info[n]["nodes"])) + '   '+n+'\n'
                f.write(line)
                for node in self.net_info[n]["nodes"]:
                    line = '    '+node+'    I   :   0.000000    0.000000\n'
                    f.write(line)
        print('Dump pl file...')
        data_path = output_folder + '.pl'
        with open(data_path, "w", encoding="utf-8") as f:
            f.write('UCLA pl 1.0\n')
            f.write('# Created	:	Jan  6 2005\n')
            f.write('# User   	:	Gi-Joon Nam & Mehmet Yildiz at IBM Austin Research({gnam, mcan}@us.ibm.com)\n')
            f.write('\n')
            for n in self.node_info:
                line = n+'  0   0   :   N   /FIXED\n'
                f.write(line)



if __name__ == "__main__":
    placedb = PlaceDB("ariane")
    placedb.debug_str()
