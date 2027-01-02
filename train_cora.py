import time
import numpy as np
import nptorch.nn.functional as F
from nptorch.autograd import Tensor
from nptorch.nn.modules import Module
from nptorch.optim import AdamW
from npgeo.data import Data
from npgeo.datasets import Planetoid
from npgeo.transforms import RandomNodeSplit
from npgeo.nn.models import GCN, GraphSAGE, GAT, MLP

NUM_SEEDS = 5  # paper uses 25

dataset = Planetoid("data", "Cora")
d, C = dataset.num_features, dataset.num_classes

models = {
    "GCN":       lambda: GCN(d, 16, num_layers=2, out_channels=C),
    "GraphSAGE": lambda: GraphSAGE(d, 16, num_layers=2, out_channels=C),
    "GATv2":     lambda: GAT(d, 16, num_layers=2, out_channels=C),
    "MLP":       lambda: MLP([d, 128, 64, C]),  # paper: 128, 64 hidden
}


def forward(model: Module, data: Data) -> Tensor:
    if isinstance(model, MLP):
        return model(data.x)  # MLP ignores the graph
    return model(data.x, data.edge_index)


def run(make_model, train_frac: float, seed: int) -> float:
    np.random.seed(seed)
    rest = (1 - train_frac) / 2  # val and test split the rest evenly
    data = RandomNodeSplit(num_val=rest, num_test=rest)(dataset[0])
    model = make_model()
    optimizer = AdamW(model.parameters(), lr=0.1, weight_decay=5e-4)

    best_val, best_test = 0.0, 0.0
    for epoch in range(200):
        optimizer.zero_grad()
        out = forward(model, data)
        loss = F.cross_entropy(out[data.train_mask], data.y[data.train_mask])
        loss.backward()
        optimizer.step()

        pred = forward(model, data).argmax(dim=1)
        val_acc = float((pred[data.val_mask] == data.y[data.val_mask]).mean())
        test_acc = float((pred[data.test_mask] == data.y[data.test_mask]).mean())
        if val_acc > best_val:
            best_val, best_test = val_acc, test_acc
    return best_test


for train_frac in [0.8, 0.01]:
    for name, make_model in models.items():
        start = time.time()
        accs = np.array([run(make_model, train_frac, s) for s in range(NUM_SEEDS)])
        ci = 1.96 * accs.std() / np.sqrt(len(accs))  # 95% confidence interval
        print(f"{train_frac:>4}  {name:10s} {100 * accs.mean():.2f} ± {100 * ci:.2f}"
              f"   ({time.time() - start:.0f}s)")