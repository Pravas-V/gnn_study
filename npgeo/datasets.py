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

##################################################################################

# this was the name used in the original paper
class Planetoid:

    def __init__(self, root: str, name: str) -> None:
        raw = f"{root}/{name}/raw"

        if name == "PubMed":
            ids, x, labels, cites = self._read_pubmed(raw)
        else:
            ids, x, labels, cites = self._read_linqs(raw, name.lower())

        # paper id -> row index
        idx = {pid: i for i, pid in enumerate(ids)}
        cites = [(a, b) for a, b in cites if a in idx and b in idx]  # CiteSeer has dangling ids

        _, y = np.unique(labels, return_inverse=True)  # (N,) ints 0..C-1

        src = np.array([idx[a] for a, _ in cites])
        dst = np.array([idx[b] for _, b in cites])
        edge_index = np.stack([np.concatenate([src, dst]),
                               np.concatenate([dst, src])])  # both directions
        edge_index = np.unique(edge_index, axis=1)           # drop duplicates
        edge_index = edge_index[:, edge_index[0] != edge_index[1]]  # drop self-citations

        self._data = Data(x=Tensor(x), edge_index=edge_index, y=y)

    @staticmethod
    def _read_linqs(raw: str, n: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, list]:
        # Cora / CiteSeer: "<id> <d binary feats> <label>" and "<id> <id>"
        with open(f"{raw}/{n}.content") as f:
            rows = np.array([line.split() for line in f])  # (N, 1 + d + 1)
        with open(f"{raw}/{n}.cites") as f:
            cites = [line.split() for line in f]           # (E, 2)
        return rows[:, 0], rows[:, 1:-1].astype(np.float64), rows[:, -1], cites

    @staticmethod
    def _read_pubmed(raw: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, list]:
        # line 0: header, line 1: feature names "numeric:w-xxx:0.0", then
        # "<id>\tlabel=<c>\tw-xxx=<tfidf>\t...\tsummary=..."
        with open(f"{raw}/Pubmed-Diabetes.NODE.paper.tab") as f:
            lines = f.read().splitlines()
        words = [c.split(":")[1] for c in lines[1].split("\t") if c.startswith("numeric:")]
        col = {w: j for j, w in enumerate(words)}

        ids, labels = [], []
        x = np.zeros((len(lines) - 2, len(words)))  # (N, 500)
        for i, line in enumerate(lines[2:]):
            fields = line.split("\t")
            ids.append(fields[0])
            labels.append(fields[1].split("=")[1])
            for kv in fields[2:]:
                w, v = kv.split("=", 1)
                if w in col:                        # skips "summary"
                    x[i, col[w]] = float(v)

        # "<edge id>\tpaper:<id>\t|\tpaper:<id>" after 2 header lines
        with open(f"{raw}/Pubmed-Diabetes.DIRECTED.cites.tab") as f:
            parts = [line.split("\t") for line in f.read().splitlines()[2:]]
        cites = [(p[1].split(":")[1], p[3].split(":")[1]) for p in parts]
        return np.array(ids), x, np.array(labels), cites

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