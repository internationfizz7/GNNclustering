## containing HPWL calculator, ploter ...
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.patches as patches
import logging
import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
from io import BytesIO
import imageio
from typing import List, Union
import os
import pickle

class AverageMeter(object):
    """From https://github.com/pytorch/examples/blob/master/imagenet/main.py"""

    def __init__(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def __repr__(self):
        return f'{self.avg:.2e}'

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


class dotdict(dict):
    def __getattr__(self, name):
        return self[name]

def plt_re_iter(folder, filename, reward_list):
    plt.plot(reward_list)
    name = folder + filename
    name = name + '.png'
    plt.savefig(name, format = 'png')
    plt.cla()


def cal_hpwl(placedb, node_pos, ratio):
    hpwl = 0.0
    for net_name in placedb.net_info:
        max_x = 0.0
        min_x = placedb.max_height * 1.1
        max_y = 0.0
        min_y = placedb.max_height * 1.1
        for node_name in placedb.net_info[net_name]["nodes"]:
            if node_name not in node_pos:
                continue
            h = placedb.node_info[node_name]['x']
            w = placedb.node_info[node_name]['y']
            pin_x = node_pos[node_name][0] * ratio + h / 2.0 + (placedb.net_info[net_name]["nodes"][node_name]["x_offset"] if isinstance(placedb.net_info[net_name]["nodes"][node_name], dict) else 0)  #最左下+一半長寬+offset從中間算
            pin_y = node_pos[node_name][1] * ratio + w / 2.0 + (placedb.net_info[net_name]["nodes"][node_name]["y_offset"] if isinstance(placedb.net_info[net_name]["nodes"][node_name], dict) else 0)
            max_x = max(pin_x, max_x)
            min_x = min(pin_x, min_x)
            max_y = max(pin_y, max_y)
            min_y = min(pin_y, min_y)
        if "ports" in placedb.net_info[net_name]:
            for port_name in placedb.net_info[net_name]["ports"]:
                h = placedb.port_info[port_name]['x']
                w = placedb.port_info[port_name]['y']
                pin_x = h
                pin_y = w
                max_x = max(pin_x, max_x)
                min_x = min(pin_x, min_x)
                max_y = max(pin_y, max_y)
                min_y = min(pin_y, min_y)
        if min_x <= placedb.max_height:
            hpwl_tmp = (max_x - min_x) + (max_y - min_y)
        else:
            hpwl_tmp = 0
        if "weight" in placedb.net_info[net_name]:
            hpwl_tmp *= placedb.net_info[net_name]["weight"]
        hpwl += hpwl_tmp

    return hpwl


def setup_logger(name, log_file, level=logging.INFO):

    formatter = logging.Formatter('%(asctime)s %(levelname)s %(message)s')

    handler = logging.FileHandler(log_file,mode='w')
    handler.setFormatter(formatter)

    logger = logging.getLogger(name)
    logger.setLevel(level)
    if not logger.handlers:
        logger.addHandler(handler)

    return logger


def plot_macro(file_path, node_pos, node_info, grid, legend=True):
    color_cell = 'skyblue'
    color_macro = 'dodgerblue'
    edgecolor = 'cornflowerblue'
    fig1 = plt.figure()
    ax1 = fig1.add_subplot(111, aspect='equal')
    ax1.axes.xaxis.set_visible(False)
    ax1.axes.yaxis.set_visible(False)
    place_num = 0
    for node_name in node_pos:
        x, y, size_x, size_y = node_pos[node_name]
        if 'name' in node_info[node_name]:
            ax1.add_patch(
                patches.Rectangle(
                    (x/grid, y/grid),   # (x,y)
                    size_x/grid,          # width
                    size_y/grid, linewidth=1, edgecolor=edgecolor, facecolor=color_macro,
                )
            )
        else:
            ax1.add_patch(
                patches.Rectangle(
                    (x/grid, y/grid),   # (x,y)
                    size_x/grid,          # width
                    size_y/grid, linewidth=1, edgecolor=edgecolor, facecolor=color_cell,
                )
            )
        if legend:

            ax1.text(
                x / grid + size_x / (2 * grid),  # 中心 x 座標
                y / grid + size_y / (2 * grid),  # 中心 y 座標加上適當偏移
                #node_name[-4:],                      # macro 名稱
                str(place_num),
                fontsize=6,                     # 字體大小
                ha='center',                    # 水平對齊
                va='bottom',                    # 垂直對齊
                color='blue'                    # 字體顏色
            )
        place_num += 1
    fig1.savefig(file_path, dpi=90, bbox_inches='tight')
    plt.close()


def plot_macro_no_cell(file_path, node_pos, node_info, grid, legend=True):
    color_cell = 'skyblue'
    color_macro = 'dodgerblue'
    edgecolor = 'cornflowerblue'
    fig1 = plt.figure()
    ax1 = fig1.add_subplot(111, aspect='equal')
    ax1.axes.xaxis.set_visible(False)
    ax1.axes.yaxis.set_visible(False)
    place_num = 0
    for node_name in node_pos:
        x, y, size_x, size_y = node_pos[node_name]
        if 'name' in node_info[node_name]:
            ax1.add_patch(
                patches.Rectangle(
                    (x/grid, y/grid),   # (x,y)
                    size_x/grid,          # width
                    size_y/grid, linewidth=1, edgecolor=edgecolor, facecolor=color_macro,
                )
            )
        if legend:

            ax1.text(
                x / grid + size_x / (2 * grid),  # 中心 x 座標
                y / grid + size_y / (2 * grid),  # 中心 y 座標加上適當偏移
                #node_name[-4:],                      # macro 名稱
                str(place_num),
                fontsize=6,                     # 字體大小
                ha='center',                    # 水平對齊
                va='bottom',                    # 垂直對齊
                color='blue'                    # 字體顏色
            )
        place_num += 1
    fig1.savefig(file_path, dpi=90, bbox_inches='tight')
    plt.close()

def setup_logger(name, log_file, level=logging.INFO):
    formatter = logging.Formatter('%(asctime)s %(levelname)s %(message)s')

    handler = logging.FileHandler(log_file,mode='w')
    handler.setFormatter(formatter)

    logger = logging.getLogger(name)
    logger.setLevel(level)
    if not logger.handlers:
        logger.addHandler(handler)

    return logger

def plot_macro_gif(file_path, grid, store, frame, heatmap=None, wiremask_map=None, node_pos=None, search=False, legend=True):
    dpi=120
    # 固定 1x3 版面與固定大小，像素大小 = figsize * dpi
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), dpi=dpi)  # 固定尺寸
    ax_macro, ax_hm, ax_wm = axes

    # ---- 畫 macro（左）----
    ax_macro.set_aspect('equal')
    ax_macro.axis('off')
    if node_pos is not None:
        color = 'skyblue'
        edgecolor = 'cornflowerblue'
        for node_name, (x, y, size_x, size_y) in node_pos.items():
            ax_macro.add_patch(
                patches.Rectangle(
                    (x / grid, y / grid),
                    size_x / grid,
                    size_y / grid,
                    linewidth=1,
                    edgecolor=edgecolor,
                    facecolor=color,
                )
            )
            if legend:
                ax_macro.text(
                    x / grid + size_x / (2 * grid),
                    y / grid + size_y / (2 * grid),
                    node_name[-4:],
                    fontsize=6,
                    ha='center',
                    va='center',
                    color='black'
                )
    else:
        # 沒 macro 也保持空白軸
        ax_macro.set_title("")

    # ---- 畫 heatmap（中）----
    ax_hm.axis('off')
    if heatmap is not None and not search:
        hm_masked = np.ma.masked_where(heatmap <= -1e9, heatmap)
        cmap = plt.cm.hot
        cmap.set_bad(color='gray')
        im_left = ax_hm.imshow(hm_masked, cmap=cmap, interpolation='nearest')
        plt.colorbar(im_left, ax=ax_hm, fraction=0.046, pad=0.04)
        ax_hm.set_title(f"Q-map (max = {hm_masked.max():.2f})", fontsize=10)

    # ---- 畫 wiremask（右）----
    ax_wm.axis('off')
    if wiremask_map is not None and not search:
        wm_masked = np.ma.masked_where(wiremask_map <= -1e9, wiremask_map)
        cmap2 = plt.cm.hot
        cmap2.set_bad(color='gray')
        im_right = ax_wm.imshow(wm_masked, cmap=cmap2, interpolation='nearest')
        plt.colorbar(im_right, ax=ax_wm, fraction=0.046, pad=0.04)
        ax_wm.set_title(f"Wiremask (max = {wm_masked.max():.2f})", fontsize=10)

    # ---- 存成影像並塞進 frame（強制尺寸一致）----
    buf = BytesIO()
    plt.tight_layout()
    fig.savefig(buf, format='png', facecolor='white')  # 固定白底避免透明通道差異
    buf.seek(0)
    arr = imageio.v2.imread(buf)  # H x W x C
    plt.close(fig)

    # 若已有 frame，保險起見做尺寸對齊
    if len(frame) > 0 and arr.shape != frame[0].shape:
        H0, W0 = frame[0].shape[:2]
        arr_pil = Image.fromarray(arr)
        arr = np.array(arr_pil.resize((W0, H0), resample=Image.BICUBIC))

    if not search:
        frame.append(arr)

    if store:
        # 所有 frame 尺寸一致即可安全寫檔
        imageio.mimsave(file_path, frame, fps=1)

    return frame



def construct_input_for_graphormer(node_info, node_id_to_name, net_info_clique_expansion, unconnected_label, max_nodes_threshold=10000, max_hop=5):
    # its a input(spatial_pos, weight, degree) construct function for graphormer
    # two construction method (exactly, approximation) decided by threshold
    num_nodes = len(node_info)

    spatial_pos = np.full((num_nodes, num_nodes), unconnected_label, dtype=np.int32)
    edge_weight = np.zeros((num_nodes, num_nodes), dtype=np.float32)
    degree = np.zeros((num_nodes,), dtype=np.int32)
    node_ids = np.zeros((num_nodes,), dtype=np.int32)
    size = np.zeros((num_nodes, 2), dtype=np.float32)
    neighbors = {i: [] for i in range(num_nodes)}

    for node_id in range(len(node_ids)):
        node_ids[node_id] = node_id
        size[node_id] = np.array(list((node_info[node_id_to_name[node_id]]['x'], node_info[node_id_to_name[node_id]]['y'])))

    # 建立直接連線
    for net in net_info_clique_expansion.values():
        n1_name, n2_name = net['nodes'] # node name
        w = net['weights']

        n1_id = node_info[n1_name]['id']
        n2_id = node_info[n2_name]['id']

        spatial_pos[n1_id, n2_id] = 1
        spatial_pos[n2_id, n1_id] = 1

        edge_weight[n1_id, n2_id] = w
        edge_weight[n2_id, n1_id] = w

        degree[n1_id] += 1
        degree[n2_id] += 1

        neighbors[n1_id].append(n2_id)
        neighbors[n2_id].append(n1_id)

    # 自己到自己距離為 0
    np.fill_diagonal(spatial_pos, 0)

    if num_nodes <= max_nodes_threshold:
        # 使用 Floyd–Warshall 最短路演算法
        for k in range(num_nodes):
            np.minimum(spatial_pos, spatial_pos[:, k, np.newaxis] + spatial_pos[k, :], out=spatial_pos)
    else:
        # 使用 BFS 估計最短距離
        for start in range(num_nodes):
            visited = set([start])
            frontier = [start]
            for hop in range(1, max_hop + 1):
                next_frontier = []
                for u in frontier:
                    for v in neighbors[u]:
                        if v not in visited:
                            spatial_pos[start, v] = min(spatial_pos[start, v], hop)
                            visited.add(v)
                            next_frontier.append(v)
                frontier = next_frontier
                if not frontier:
                    break

    # append VNode in node_ids and size
    node_ids = np.concatenate([node_ids, [len(node_ids),]], axis=0)
    size = np.concatenate([size, [[-1, -1]]], axis=0)
    # append VNode in spatial_pos (the spatial pos between VNode and other is different)
    if spatial_pos is not None:
        N, _ = spatial_pos.shape
        #pad_val = spatial_pos.max() + 1
        pad_val = 1

        # 新增 row：B x 1 x N
        pad_row = np.full((1, N), pad_val, dtype=spatial_pos.dtype)
        spatial_pos = np.concatenate([spatial_pos, pad_row], axis=0)  # shape → (N+1, N)

        # 新增 col：B x (N+1) x 1
        pad_col = np.full((N + 1, 1), pad_val, dtype=spatial_pos.dtype)
        spatial_pos = np.concatenate([spatial_pos, pad_col], axis=1)  # shape → (N+1, N+1)

        spatial_pos[-1,-1] = 0

    # append VNode in edge_weight
    if edge_weight is not None:
        N, _ = edge_weight.shape
        edge_weight = np.pad(edge_weight, ((0, 1), (0, 1)), mode='constant', constant_values=0.0)

    # append VNode in degree
    if degree is not None:
        degree = np.pad(degree, ((0, 1)), mode='constant', constant_values=0)

    # 最後轉成 torch tensors 並加上 batch 維度
    spatial_pos = torch.from_numpy(spatial_pos).unsqueeze(0)          # shape: (1, N, N)
    edge_weight = torch.from_numpy(edge_weight).unsqueeze(0)          # shape: (1, N, N)
    degree = torch.from_numpy(degree).unsqueeze(0)                    # shape: (1, N)
    node_ids = torch.from_numpy(node_ids).unsqueeze(0)                # shape: (1, N)
    size = torch.from_numpy(size).float().squeeze(0)                  # shape: (1, N, 2)

    return spatial_pos, edge_weight, degree, node_ids, size


def generate_expert_data(args, params, placedb_dreamplace, NonLinearPlace):

    x_pos = []
    y_pos = []

    # clustering data: let DREAMPlace to place all of the macros and cells
    # use DREAMPlace_setup2
    #np.random.seed(params.random_seed)
    for i in range(50): # generate 1000 sampling data
        np.random.seed(i)
        ## Reset cells pos
        placedb_dreamplace.node_x[0:placedb_dreamplace.num_movable_nodes] = np.random.normal(
            loc=(placedb_dreamplace.xl * 1.0 + placedb_dreamplace.xh * 1.0) / 2,
            scale=(placedb_dreamplace.xh - placedb_dreamplace.xl) * 0.001,
            size=placedb_dreamplace.num_movable_nodes)
        placedb_dreamplace.node_y[0:placedb_dreamplace.num_movable_nodes] = np.random.normal(
            loc=(placedb_dreamplace.yl * 1.0 + placedb_dreamplace.yh * 1.0) / 2,
            scale=(placedb_dreamplace.yh - placedb_dreamplace.yl) * 0.001,
            size=placedb_dreamplace.num_movable_nodes)
        ## DREAMPlace
        placer = NonLinearPlace.NonLinearPlace(params, placedb_dreamplace, None)
        metrics = placer(params, placedb_dreamplace)
        x_pos.append(placedb_dreamplace.node_x.copy())
        y_pos.append(placedb_dreamplace.node_y.copy())
    # store data
    print('Store data...')
    data_path = args.expert_data_folder+'/'+args.design+'/expert_data.pkl' #儲存路徑
    if data_path != None:
        folder = os.path.dirname(data_path)
        if not os.path.exists(folder):
            os.makedirs(folder)
        with open(data_path, 'wb') as f:
            pickle.dump({'x_pos':x_pos, 'y_pos':y_pos}, f)
