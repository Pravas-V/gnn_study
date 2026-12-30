# gnn_study

GNN models and an autograd engine built using plain python and numpy (for vectorised operations), networkx is only imported for the dataset that comes with it.
The code is meant to mirror the PyTorch and PyTorch Geometric library (function signature, return types etc etc)

## Layout

```
nptorch/            # mirrors torch
  autograd.py       # Tensor with reverse-mode autograd
  optim.py          # AdamW
  nn/modules.py     # Parameter, Module, ModuleList, Linear
  nn/functional.py  # cross_entropy
npgeo/              # mirrors torch_geometric
  data.py           # Data
  datasets.py       # KarateClub (dataset)
  utils.py          # add_self_loops, degree, softmax
  nn/conv.py        # MessagePassing, GCNConv, SAGEConv, GATv2Conv
  nn/models.py      # MLP
train_karate.py     # training script on Karate Club
```

## Setup

```
python -m venv .venv
source .venv/bin/activate
pip install numpy networkx
```

## Run

Run scripts from the repo root:

```
python train_karate.py
```
(The latest version employs a three layer MLP and performs poorly as expected)
