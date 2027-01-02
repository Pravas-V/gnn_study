import numpy as np
from nptorch.autograd import Tensor


def add_self_loops(edge_index: np.ndarray, edge_attr: np.ndarray | None = None,
                   num_nodes: int | None = None) -> tuple[np.ndarray, np.ndarray | None]:
    N = num_nodes if num_nodes else edge_index.max() + 1                    
    loop = np.arange(N)  # (N,) array 0..N-1
    loop_index = np.stack([loop, loop], axis=0)  # (2, N)
    edge_index = np.concatenate([edge_index, loop_index], axis=1)  # (2, E + N)
    return edge_index, edge_attr

def degree(index: np.ndarray, num_nodes: int | None = None) -> np.ndarray:
    N = num_nodes if num_nodes else index.max() + 1                   
    deg = np.bincount(index, minlength=N)  # (N,) 
    return deg.astype(np.float64)

def softmax(src: Tensor, index: np.ndarray, num_nodes: int | None = None) -> Tensor:
    N = num_nodes if num_nodes else index.max() + 1
    group_max = np.full(N, -np.inf)
    np.maximum.at(group_max, index, src.data)
    shifted = src - group_max[index]
    e = shifted.exp()
    denom = e.scatter_add(index, N)
    return e / denom[index]

def scatter(src: np.ndarray, index: np.ndarray, dim_size: int,
            reduce: str = "sum") -> np.ndarray:
    _, d = src.shape
    out = np.zeros((dim_size, d))  # (dim_size, d)
    np.add.at(out, index, src)                           
    if reduce == "mean":
        count = degree(index, dim_size).reshape(-1, 1)  # (dim_size, 1)
        out = out / np.maximum(count, 1)                 
    return out
