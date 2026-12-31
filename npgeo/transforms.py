import numpy as np
from npgeo.data import Data

class RandomNodeSplit:

    def __init__(self, split: str = "train_rest", num_val: int | float = 500, num_test: int | float = 1000) -> None:
        self.split = split
        self.num_val = num_val
        self.num_test = num_test

    def __call__(self, data: Data) -> Data:
        n = data.num_nodes
        n_val = round(self.num_val * n) if isinstance(self.num_val, float) else self.num_val
        n_test = round(self.num_test * n) if isinstance(self.num_test, float) else self.num_test

        perm = np.random.permutation(n)
        val_idx = perm[:n_val]
        test_idx = perm[n_val: n_val + n_test]
        train_idx = perm[n_val + n_test:]

        data.train_mask = np.zeros((n, ), dtype=np.bool)
        data.train_mask[train_idx] = True
        data.val_mask = np.zeros((n, ), dtype=np.bool)
        data.val_mask[val_idx] = True
        data.test_mask = np.zeros((n, ), dtype=np.bool)
        data.test_mask[test_idx] = True
        return data