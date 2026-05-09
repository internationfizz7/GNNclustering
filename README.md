# GNN Clustering for VLSI Macro Placement

Cell clustering module extracted from the RLP (Reinforcement Learning Placement) project.
Supports two clustering approaches: **Louvain** (community detection) and **BGRL** (self-supervised GNN).

---

## Directory Structure

```
GNNClustering/
├── clustering/
│   ├── BGRL.py          # Bootstrap GRL self-supervised GNN clustering
│   └── Louvain.py       # Louvain community detection clustering
├── models/GNN/
│   ├── GraphSAGE.py
│   ├── GAT.py
│   └── HyperGCN.py
├── place_db/
│   ├── placeDB.py           # Factory: routes to adaptec or IBM handler
│   ├── place_db_adaptec.py  # ADAPTEC / BigBlue benchmark parser
│   └── place_db_ibm.py      # IBM benchmark parser
├── utils/
│   └── util.py
├── expert_data/             # Put expert_data.pkl here (not tracked by git)
│   └── <design>/
│       └── expert_data.pkl
└── main_clustering.py
```

---

## Prerequisites

### Benchmark files

Place the benchmark files under `../benchmark/<design>/`:

```
../benchmark/adaptec1/
├── adaptec1.nodes
├── adaptec1.nets
├── adaptec1.pl
└── adaptec1.scl
```

Supported designs: `adaptec1`, `adaptec2`, `bigblue1`, `bigblue2`, `bigblue3`, `bigblue4`, `ibm01` … etc.

### Expert data

Place the expert placement data (50 DREAMPlace trajectories) at:

```
expert_data/<design>/expert_data.pkl
```

The pickle file should contain a dict with keys `x_pos` and `y_pos` (lists of node position arrays).

---

## Installation

Python 3.9+ recommended.

```bash
# Core
pip install torch torchvision
pip install torch_geometric

# Clustering
pip install scikit-learn scikit-network python-louvain networkx scipy

# k-means-constrained must be built from source to avoid numpy binary incompatibility
pip install cython
pip install --no-binary k-means-constrained k-means-constrained

# Utilities
pip install coloredlogs imageio matplotlib
```

> **Note on `k-means-constrained`:** installing the pre-built wheel may cause a
> `numpy.dtype size changed` error. Always install with `--no-binary` as shown above
> so it compiles against your local numpy.

---

## Usage

```bash
python3 main_clustering.py [options]
```

### Options

| Flag | Default | Description |
|------|---------|-------------|
| `--design <name>` | `adaptec1` | Benchmark design name |
| `--approach <GNN\|Louvain>` | `Louvain` | Clustering algorithm |
| `--num_cluster <n>` | `20` | Number of clusters (GNN mode only) |
| `--load_label <true\|false>` | `false` | Load existing `.clu` file instead of re-clustering |

### Examples

```bash
# Run Louvain clustering on adaptec1 (default)
python3 main_clustering.py

# Run GNN (BGRL) clustering with 30 clusters
python3 main_clustering.py --approach GNN --num_cluster 30

# Load previously computed clustering result
python3 main_clustering.py --load_label true

# Different design
python3 main_clustering.py --design bigblue1 --approach Louvain
```

### Output

- Cluster labels saved to `../benchmark/<design>/<design>.clu`
- Cluster visualization saved to `plot/temp.png`
- `placedb_raw.expansion()` is called at the end, coarsening the hypergraph into cluster-level nodes ready for RL placement
