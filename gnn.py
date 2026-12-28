import numpy as np
from auto_grad import Tensor

def add_self_loops(src: np.ndarray, dst: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    loop = np.arange(n)
    src_mod = np.concatenate([src, loop])
    dst_mod = np.concatenate([dst, loop])
    return src_mod, dst_mod

def edge_weights(src: np.ndarray, dst: np.ndarray, n: int) -> np.ndarray:
    d = {} # tracks how many edges arrive at each node
    for node in dst:
        d[node] = d.get(node, 0) + 1

    src_deg = np.array([d[node] for node in src])
    dst_deg = np.array([d[node] for node in dst])

    out = 1 / np.sqrt(src_deg * dst_deg)
    out = out.reshape(-1, 1)
    return out

def propagate(x: Tensor, src: np.ndarray, dst: np.ndarray, w: np.ndarray) -> Tensor:
    n, d = x.shape
    g = x.gather(src)
    s = g * w  # scaled
    m = s.scatter_add(dst, n)  # messaging step
    return m


class GCNLayer:

    def __init__(self, d_in: int, d_out: int) -> None:
        self.d_in = d_in
        self.d_out = d_out
        self.W = Tensor.randn(shape=(d_in, d_out), std=np.sqrt(2 / (d_in + d_out)))  # so values start at a sensible size
        self.b = Tensor.zeros(shape=(d_out, ))

    # computing inside call is a waste, COME BACK AND FIX THIS LATER
    def __call__(self, x : Tensor, src: np.ndarray, dst: np.ndarray) -> Tensor: 
        n, d = x.shape
        src, dst = add_self_loops(src, dst, n)
        w = edge_weights(src, dst, n)
        m = propagate(x, src, dst, w)
        out = m @ self.W + self.b
        return out

    def parameters(self) -> list[Tensor]:
        return [self.W, self.b]   


class GCN:

    def __init__(self, d_in: int, d_hidden: int, num_layers: int, d_out: int) -> None:
        self.d_in = d_in
        self.d_out = d_out
        self.d_hidden = d_hidden
        self.num_layers = num_layers
        self.layers = [GCNLayer(d_in, d_hidden)] + [GCNLayer(d_hidden, d_hidden) for _ in range(num_layers - 2)] + [GCNLayer(d_hidden, d_out)]  

    def __call__(self, x: Tensor, src: np.ndarray, dst: np.ndarray) -> Tensor:
        for layer in self.layers[:-1]:
            x = layer(x, src, dst)
            x = x.relu()

        x = self.layers[-1](x, src, dst)
        return x

    def parameters(self) -> list[Tensor]:
        params = []
        for layer in self.layers:
            params.extend(layer.parameters())
        return params

        
    