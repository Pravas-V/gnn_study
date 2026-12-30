import numpy as np
from nptorch.autograd import Tensor

def cross_entropy(input: Tensor, target: np.ndarray) -> Tensor:
    z = input - input.max(axis=1, keepdims=True)
    log_probs = z - z.exp().sum(axis=1, keepdims=True).log()
    onehot = np.eye(input.shape[1])[target]
    return -(log_probs * onehot).sum() / len(target)