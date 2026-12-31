import numpy as np
import networkx as nx
from nptorch.autograd import Tensor
from npgeo.data import Data

class KarateClub:

    def __init__(self) -> None:
        G = nx.karate_club_graph()
        n = len(G.nodes)                   

        edges = np.array(G.edges).T  # (2, 78) 
        src = np.concatenate([edges[0], edges[1]])  # (156,) 
        dst = np.concatenate([edges[1], edges[0]])  # (156,)
        edge_index = np.stack([src, dst])  # (2, 156) 

        # the labels come from another source
        y = np.array([1, 1, 1, 1, 3, 3, 3, 1, 0, 1, 3, 1, 1, 1, 0, 0, 3,
                      1, 0, 1, 0, 1, 0, 0, 2, 2, 0, 0, 2, 0, 0, 2, 0, 0])

        x = Tensor(np.eye(n))                      

        train_mask = np.zeros(n, dtype=np.bool)  # all false
        self.train_mask = train_mask             
        for c in range(y.max() + 1):
            first = np.flatnonzero(y==c)[0]             
            train_mask[first] = True

        self._data = Data(x=x, edge_index=edge_index, y=y, train_mask=train_mask)

    def __getitem__(self, idx: int) -> Data:
        return self._data  # the stored Data

    def __len__(self) -> int:
        return 1  # number of graphs

    @property
    def num_features(self) -> int:
        return self._data.x.shape[1]                   

    @property
    def num_classes(self) -> int:
        return len(set(list(self._data.y)))        


# this was the name used in the original paper
class Planetoid:

    def __init__(self, root: str, name: str) -> None:
        raw = f"{root}/{name}/raw"

        with open(f"{raw}/cora.content") as f:
            rows = np.array([line.split() for line in f])  # (N, 1 + d + 1)
        with open(f"{raw}/cora.cites") as f:
            cites = np.array([line.split() for line in f])  # (E, 2)

        # paper id -> row index
        idx = {pid: i for i, pid in enumerate(rows[:, 0])}

        x = rows[:, 1:-1].astype(np.float64)                # (N, d)
        _, y = np.unique(rows[:, -1], return_inverse=True)  # (N,) ints 0..C-1

        src = np.array([idx[p] for p in cites[:, 0]])
        dst = np.array([idx[p] for p in cites[:, 1]])
        edge_index = np.stack([np.concatenate([src, dst]),
                               np.concatenate([dst, src])])  # both directions
        edge_index = np.unique(edge_index, axis=1)           # drop duplicates

        self._data = Data(x=Tensor(x), edge_index=edge_index, y=y)

    def __getitem__(self, idx: int) -> Data:
        return self._data

    def __len__(self) -> int:
        return 1

    @property
    def num_features(self) -> int:
        return self._data.x.shape[1]

    @property
    def num_classes(self) -> int:
        return int(self._data.y.max()) + 1