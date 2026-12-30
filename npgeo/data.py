import numpy as np
from nptorch.autograd import Tensor

class Data:

    def __init__(self, x: Tensor | None = None, edge_index: np.ndarray | None = None, y: np.ndarray | None = None, **kwargs) -> None:
        self.x = x  # (N, d)
        self.edge_index = edge_index  # (2, E)
        self.y = y  # (N, )
        for key, value in kwargs.items():
            setattr(self, key, value)

    @property
    def num_nodes(self) -> int:
        return len(self.x.shape[0])

    def __repr__(self) -> str:
        return f"Data(x={self.x.shape}, edge_index={self.edge_index.shape}, y={self.y.shape})"