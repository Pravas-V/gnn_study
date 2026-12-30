import numpy as np
import nptorch.nn.functional as F
from nptorch.autograd import Tensor
from nptorch.nn.modules import Module
from nptorch.optim import AdamW
from npgeo.datasets import KarateClub
from npgeo.nn.conv import GCNConv, SAGEConv, GATv2Conv
from npgeo.nn.models import MLP

# to get teh same result on reach run
np.random.seed(0)

dataset = KarateClub()
data = dataset[0]


class GCN(Module):

    def __init__(self, in_channels: int, hidden_channels: int, out_channels: int) -> None:
        super().__init__()
        self.conv1 = GATv2Conv(in_channels, hidden_channels)
        self.conv2 = GATv2Conv(hidden_channels, out_channels)

    def forward(self, x: Tensor, edge_index: np.ndarray) -> Tensor:
        x = self.conv1(x, edge_index).relu()
        return self.conv2(x, edge_index)


model = GCN(dataset.num_features, 16, dataset.num_classes)
model_2 = MLP([dataset.num_features, 128, 64, dataset.num_classes])
optimizer = AdamW(model_2.parameters(), lr=0.01, weight_decay=5e-4)


def train() -> float:
    optimizer.zero_grad()
    out = model_2(data.x)
    loss = F.cross_entropy(out[data.train_mask], data.y[data.train_mask])
    loss.backward()
    optimizer.step()
    return loss.item()


def test() -> float:
    pred = model_2(data.x).argmax(dim=1)
    mask = ~data.train_mask
    return float((pred[mask] == data.y[mask]).mean())


for epoch in range(1, 201):
    loss = train()
    if epoch % 20 == 0:
        print(f"epoch {epoch:3d}  loss {loss:.4f}")
print(f"test accuracy {test():.2%}")