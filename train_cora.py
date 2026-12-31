import numpy as np
import nptorch.nn.functional as F
from nptorch.optim import AdamW
from npgeo.datasets import Planetoid
from npgeo.transforms import RandomNodeSplit
from npgeo.nn.models import GCN

# to ensure the results are reproducible
np.random.seed(0)
dataset = Planetoid("data", "Cora")
data = RandomNodeSplit(num_val=0.1, num_test=0.1)(dataset[0])

model = GCN(dataset.num_features, 16, num_layers=2, out_channels=dataset.num_classes)
optimizer = AdamW(model.parameters(), lr=0.1, weight_decay=5e-4)

def train() -> float:
    optimizer.zero_grad()
    out = model(data.x, data.edge_index)  # model output, (N, C)
    loss = F.cross_entropy(out[data.train_mask], data.y[data.train_mask])
    loss.backward()
    optimizer.step()
    return loss.item()

def test() -> tuple[float, float]:
    pred = model(data.x, data.edge_index).argmax(dim=1)
    val_acc = float((pred[data.val_mask] == data.y[data.val_mask]).mean())
    test_acc = float((pred[data.test_mask] == data.y[data.test_mask]).mean())
    return val_acc, test_acc

out = model(data.x, data.edge_index)
loss0 = F.cross_entropy(out[data.train_mask], data.y[data.train_mask]).item()
val0, _ = test()
print(f"untrained model : loss {loss0:.4f}  val {val0:.2%}")

best_val, best_test = 0.0, 0.0
for epoch in range(1, 201):
    loss = train()
    val_acc, test_acc = test()
    if val_acc > best_val:
        best_val, best_test = val_acc, test_acc
        print(f"epoch {epoch:3d}  loss {loss:.4f}  val {val_acc:.2%}")

print(f"test accuracy at best val: {best_test:.2%}")
