import inspect
import numpy as np
from nptorch.autograd import Tensor
from nptorch.nn.modules import Module, Linear, Parameter
from npgeo.utils import add_self_loops, degree, softmax


class MessagePassing(Module):

    def __init__(self, aggr: str = "add") -> None:
        super().__init__()
        self.aggr = aggr                                       

    def propagate(self, edge_index: np.ndarray, **kwargs) -> Tensor:
        src, dst = edge_index[0], edge_index[1]                            
        N = kwargs["x"].shape[0]                                   

        msg_kwargs = {}
        for p in inspect.signature(self.message).parameters:
            if p.endswith("_j"):
                msg_kwargs[p] = kwargs[p.removesuffix("_j")][src]  # kwargs[name without "_j"] at src
            elif p.endswith("_i"):
                msg_kwargs[p] = kwargs[p.removesuffix("_i")][dst]  # kwargs[name without "_i"] at dst
            else:
                msg_kwargs[p] = kwargs[p]               

        out = self.message(**msg_kwargs)  # (E, m)
        out = self.aggregate(out, dst, N)  # (N, m)                                 
        return self.update(out)                                

    def message(self, x_j: Tensor) -> Tensor:
        return x_j

    def aggregate(self, inputs: Tensor, index: np.ndarray, dim_size: int) -> Tensor:
        out = inputs.scatter_add(index, dim_size)
        if self.aggr == "add":
            return out
        if self.aggr == "mean":
            count = np.maximum(np.bincount(index, minlength=dim_size), 1).reshape(-1, 1)
            return out / count
        raise NotImplementedError(self.aggr)

    def update(self, inputs: Tensor) -> Tensor:
        return inputs



class GCNConv(MessagePassing):

    def __init__(self, in_channels: int, out_channels: int, bias: bool = True) -> None:
        super().__init__(aggr="add")
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.lin = Linear(in_channels, out_channels, bias=False)
        self.bias = Parameter.zeros(shape=(out_channels,)) if bias else None

    def forward(self, x: Tensor, edge_index: np.ndarray) -> Tensor:
        N = x.shape[0]
        edge_index, _ = add_self_loops(edge_index, num_nodes=N)
        src, dst = edge_index
        deg = degree(dst, N)
        t = 1 / (np.sqrt(deg[src]) * np.sqrt(deg[dst]))
        x = self.lin(x)
        x = self.propagate(edge_index, x=x, edge_weight=t)
        if self.bias is not None:
            x = x + self.bias
        return x

    def message(self, x_j: Tensor, edge_weight: np.ndarray) -> Tensor:
        # x_j: (E, out_channels)
        # edge_weight: (E, )
        edge_weight = edge_weight.reshape(-1, 1)
        return x_j * edge_weight


class SAGEConv(MessagePassing):

    def __init__(self, in_channels: int, out_channels: int, bias: bool = True) -> None:
        super().__init__(aggr="mean")
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.lin_l = Linear(in_channels, out_channels, bias=bias)
        self.lin_r = Linear(in_channels, out_channels, bias=False)  # a second bias would be a redundant parameter

    def forward(self, x: Tensor, edge_index: np.ndarray) -> Tensor:
        out = self.propagate(edge_index, x=x)
        return self.lin_r(x) + self.lin_l(out)


class GATv2Conv(MessagePassing):

    def __init__(self, in_channels: int, out_channels: int, negative_slope: float = 0.2, bias: bool = True) -> None:
        super().__init__(aggr="add")
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.negative_slope = negative_slope
        self.lin_l = Linear(in_channels, out_channels, bias=bias)
        self.lin_r = Linear(in_channels, out_channels, bias=bias)
        self.att = Parameter.randn((out_channels, ), std=(2/(out_channels + 1))**0.5)  # glorot std
        self.bias = Parameter.zeros((out_channels, )) if bias else None

    def forward(self, x: Tensor, edge_index: np.ndarray) -> Tensor:
        N = x.shape[0]
        edge_index, _ = add_self_loops(edge_index, num_nodes=N)
        src, dst = edge_index
        x_l = self.lin_l(x)
        x_r = self.lin_r(x)
        z = (x_l[src] + x_r[dst]).leaky_relu(self.negative_slope)
        e = (z * self.att).sum(axis = 1)
        alpha = softmax(e, dst, N)
        out = self.propagate(edge_index, x=x_l, alpha=alpha)
        if self.bias is not None:
            out = out + self.bias
        return out

    def message(self, x_j: Tensor, alpha: Tensor) -> Tensor:
        return x_j * alpha.reshape(-1, 1)
     


    
