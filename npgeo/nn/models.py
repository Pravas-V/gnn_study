import numpy as np
from nptorch.autograd import Tensor
from nptorch.nn.modules import Module, ModuleList, Linear
from npgeo.nn.conv import MessagePassing, GCNConv, SAGEConv, GATv2Conv


class MLP(Module):

    def __init__(self, channel_list: list[int]) -> None:
        super().__init__()
        self.lins = ModuleList([Linear(i, o) for i, o in zip(channel_list[:-1], channel_list[1:])])

    def forward(self, x: Tensor) -> Tensor:
        for i, lin in enumerate(self.lins):
            x = lin(x)
            if i != len(self.lins) - 1:
                x = x.relu()

        return x


class BasicGNN(Module):

    def __init__(self, in_channels: int, hidden_channels: int, num_layers: int, out_channels: int | None = None) -> None:
        super().__init__()
        out_channels = out_channels if out_channels is not None else hidden_channels
        dims = [in_channels] + [hidden_channels] * (num_layers - 1) + [out_channels]
        self.convs = ModuleList([self.init_conv(i, o) for i, o in zip(dims[:-1], dims[1:])])

    def init_conv(self, in_channels: int, out_channels: int) -> MessagePassing:
        raise NotImplementedError

    def forward(self, x: Tensor, edge_index: np.ndarray) -> Tensor:
        for i, conv in enumerate(self.convs):
            x = conv(x, edge_index)
            if i != len(self.convs) - 1:
                x = x.relu()

        return x


class GCN(BasicGNN):
    def init_conv(self, in_channels: int, out_channels: int) -> MessagePassing:
        return GCNConv(in_channels, out_channels)

class GraphSAGE(BasicGNN):
    def init_conv(self, in_channels: int, out_channels: int) -> MessagePassing:
        return SAGEConv(in_channels, out_channels)

class GAT(BasicGNN):
    def init_conv(self, in_channels: int, out_channels: int) -> MessagePassing:
        return GATv2Conv(in_channels, out_channels)



                