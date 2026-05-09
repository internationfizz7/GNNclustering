import logging
import coloredlogs
import sys
import os
import numpy as np
import torch

from utils.util import dotdict, setup_logger
from place_db.placeDB import placeDB as placeDB

np.set_printoptions(threshold=np.inf)
log = logging.getLogger(__name__)
coloredlogs.install(level='INFO')

os.makedirs('plot', exist_ok=True)

# ── Config ────────────────────────────────────────────────────────────────────
design = 'adaptec1'
expansion_ratio = 1.2

args = dotdict({
    'data_path': './data/',
    'plt_path': './plot/',
    'design_folder': '../benchmark',
    'expert_data_folder': './expert_data/',
    'design': design,
    'expansion_ratio': expansion_ratio,
    'grid': None,
    'manual_placed_num': None,
    'batch_size': 64,
    'gamma': 0.95,
    'lr': 1e-4,
    'num_episodes': 500,
    'num_cluster': 20,
    # flags
    'clustering_approach': 'Louvain', # 'GNN' or 'Louvain'
    'cluster_gnn': 'GraphSAGE',
    'load_clustering_label': False,   # True: skip re-clustering, load existing .clu
    'ignore_fixed': False,
    'load_Allset_model_flag': False,
    'pretrain_on_wiremask': False,
    'algorithm': 'clustering_only',
    'hrl': {},
})


def _apply_cli_override():
    """Support --design <name> --approach <GNN|Louvain> --num_cluster <n> --load_label <bool>"""
    argv = sys.argv[1:]
    i = 0
    while i < len(argv):
        if argv[i] == '--design' and i + 1 < len(argv):
            args.design = argv[i + 1]
            print(f'[CLI] design = {args.design}')
            i += 2
        elif argv[i] == '--approach' and i + 1 < len(argv):
            args.clustering_approach = argv[i + 1]
            print(f'[CLI] clustering_approach = {args.clustering_approach}')
            i += 2
        elif argv[i] == '--num_cluster' and i + 1 < len(argv):
            args.num_cluster = int(argv[i + 1])
            print(f'[CLI] num_cluster = {args.num_cluster}')
            i += 2
        elif argv[i] == '--load_label' and i + 1 < len(argv):
            args.load_clustering_label = argv[i + 1].lower() in ('1', 'true', 'yes')
            print(f'[CLI] load_clustering_label = {args.load_clustering_label}')
            i += 2
        else:
            i += 1


def main():
    _apply_cli_override()

    # ── 1. Load placement database ────────────────────────────────────────────
    print(f'\n[Step 1] Loading placeDB for design: {args.design}')
    placedb_raw = placeDB(args)

    # ── 2. Paths ──────────────────────────────────────────────────────────────
    clu_data_path = args.design_folder + '/' + args.design + '/' + args.design + '.clu'
    expert_data_path = args.expert_data_folder + '/' + args.design + '/expert_data.pkl'

    # ── 3. Clustering ─────────────────────────────────────────────────────────
    if args.load_clustering_label:
        assert os.path.exists(clu_data_path), f'.clu file not found: {clu_data_path}'
        print(f'[Step 3] Loading existing clustering label from {clu_data_path}')
        placedb_raw.expansion(clu_data_path, use_cluster=True)

    else:
        assert os.path.exists(expert_data_path), (
            f'Expert data not found: {expert_data_path}\n'
            'Please copy expert_data.pkl into that folder first.'
        )

        if args.clustering_approach == 'GNN':
            from clustering.BGRL import BGRL as BGRL_trainer
            print('[Step 3] Running GNN (BGRL) clustering...')
            bgrl = BGRL_trainer(placedb_raw, expert_data_path, clu_data_path, args)
            bgrl.train_and_clustering(args.num_cluster)
            placedb_raw.expansion(clu_data_path, use_cluster=True)

        elif args.clustering_approach == 'Louvain':
            from clustering.Louvain import Louvain_alg
            print('[Step 3] Running Louvain clustering...')
            Louvain_alg(placedb_raw, expert_data_path, clu_data_path, args)
            # __init__ calls run_standard_louvain which dumps the .clu file
            placedb_raw.expansion(clu_data_path, use_cluster=True)

        else:
            raise ValueError(f'Unknown clustering_approach: {args.clustering_approach}')

    # ── 4. Done ───────────────────────────────────────────────────────────────
    print('\n[Done] Clustering finished.')
    print(f'  .clu file : {clu_data_path}')
    print(f'  Node count after expansion: {placedb_raw.node_cnt}')
    print(f'  Cluster visualization saved to plot/temp.png (if applicable)')


if __name__ == '__main__':
    main()
