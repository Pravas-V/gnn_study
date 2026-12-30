import numpy as np

def _unbroadcast(grad : np.ndarray, shape : tuple[int]):
    '''Sums grad over every axis that broadcasting stretched until it matches shape'''
    # drop extra leading axes
    while grad.ndim > len(shape):          # grad has more dims than shape
        grad = grad.sum(axis=0)      # sum axis 0

    # collapse axes that were size 1
    for i, size in enumerate(shape):
        if size == 1:         # size is 1, grad.shape[i] isn't
            grad = grad.sum(axis = i, keepdims=True)  # sum axis i, keepdims=True

    return grad

import numpy as np

class Tensor:

    def __init__(self, data, _children=()):
        self.data = np.asarray(data, dtype=np.float64)
        self.grad = np.zeros_like(self.data)
        self._backward = lambda grad: None
        self._prev = set(_children)

    def __add__(self, other):
        if not isinstance(other, Tensor):
            other = Tensor(other)
        out = Tensor(self.data + other.data, (self, other))

        def _backward(grad):
            self.grad += _unbroadcast(grad, self.data.shape)
            other.grad += _unbroadcast(grad, other.data.shape)
        out._backward = _backward
        return out

    def __radd__(self, other):
        return self + other

    def __mul__(self, other):
        if not isinstance(other, Tensor):
            other = Tensor(other)
        out = Tensor(self.data * other.data, (self, other))

        def _backward(grad):
            self.grad += _unbroadcast(other.data * grad, self.data.shape)
            other.grad += _unbroadcast(self.data * grad, other.data.shape)
        out._backward = _backward
        return out

    def __rmul__(self, other):
        return self * other

    def __sub__(self, other):
        return self + (-other)

    def __rsub__(self, other):
        return -self + other

    def __truediv__(self, other):
        if not isinstance(other, Tensor):
            other = Tensor(other)
        return self * (other ** -1)

    def __rtruediv__(self, other):
        return other * self ** -1

    def __pow__(self, p : float):
        out = Tensor(np.power(self.data, p), (self, ))

        def _backward(grad):
            self.grad += p * np.power(self.data, p - 1) * grad
        out._backward = _backward
        return out

    def __neg__(self):
        out = Tensor(-self.data, (self, ))

        def _backward(grad):
            self.grad += -grad
        out._backward = _backward
        return out

    def __matmul__(self, other : 'Tensor'):
        if self.data.ndim < 2 or other.data.ndim < 2:
            raise ValueError(f"matmul needs 2D+ operands, got {self.shape} @ {other.shape}")
        
        out = Tensor(self.data @ other.data, (self, other))

        def _backward(grad):
            self.grad += _unbroadcast(grad @ other.data.swapaxes(-1, -2), self.shape)
            other.grad += _unbroadcast(self.data.swapaxes(-1, -2) @ grad, other.shape)
        out._backward = _backward
        return out

    def relu(self):
        mask = self.data > 0
        out = Tensor(self.data * mask, (self, ))

        def _backward(grad):
            self.grad += grad * mask
        out._backward = _backward
        return out

    def leaky_relu(self, negative_slope: float = 0.01) -> 'Tensor':
        mask = self.data > 0
        slope = np.where(mask, 1.0, negative_slope)
        out = Tensor(slope * self.data, (self, ))

        def _backward(grad):
            self.grad += grad * slope
        out._backward = _backward
        return out

    def exp(self):
        out_data = np.exp(self.data)
        out = Tensor(out_data, (self, ))

        def _backward(grad):
            self.grad += out_data * grad      # local array, not out.data
        out._backward = _backward
        return out

    def log(self):
        out = Tensor(np.log(self.data), (self, ))

        def _backward(grad):
            self.grad += grad / self.data
        out._backward = _backward
        return out

    def sum(self, axis : int | None = None, keepdims : bool = False):
        out = Tensor(np.sum(self.data, axis=axis, keepdims=keepdims), (self, ))

        def _backward(grad):
            if axis is not None and not keepdims:
                grad = np.expand_dims(grad, axis=axis)
            self.grad += grad
        out._backward = _backward
        return out

    def max(self, axis=None, keepdims: bool = False):
        out = Tensor(np.max(self.data, axis=axis, keepdims=keepdims), (self, ))

        def _backward(grad):
            mask = (np.max(self.data, axis=axis, keepdims=True) == self.data)
            mask = mask / mask.sum(axis=axis, keepdims=True)
            if axis is not None and not keepdims:
                grad = np.expand_dims(grad, axis=axis)
            self.grad += mask * grad
        out._backward = _backward
        return out

    def reshape(self, *shape : int):
        out = Tensor(self.data.reshape(shape), (self, ))

        def _backward(grad):
            self.grad += grad.reshape(self.shape)
        out._backward = _backward
        return out

    def transpose(self, dim0 : int, dim1 : int):
        out = Tensor(self.data.swapaxes(dim0, dim1), (self, ))

        def _backward(grad):
            self.grad += grad.swapaxes(dim0, dim1)
        out._backward = _backward
        return out

    def gather(self, idx : np.ndarray):
        """Pick rows of self by index. Rows can repeat.

        self:    (n, ...)
        idx:     (m,) ints in [0, n)
        returns: (m, ...), where out[i] = self[idx[i]]

        Backward: each output row's gradient is added back to the
        row it came from. Repeated rows accumulate (np.add.at).
        """
        out = Tensor(self.data[idx], (self, ))

        def _backward(grad):
            np.add.at(self.grad, idx, grad)
        out._backward = _backward
        return out

    def scatter_add(self, idx : np.ndarray, dim_size : int):
        """Add each row of self into the output row given by idx.

        self:     (m, ...)
        idx:      (m,) ints in [0, dim_size)
        dim_size: number of output rows
        returns:  (dim_size, ...), where out[j] = sum of self[i]
                over all i with idx[i] == j. Rows nobody
                points to are 0.

        Backward: each input row gets the gradient of the output
        row it was added into, grad[idx].
        """
        out_data = np.zeros((dim_size, *self.data.shape[1:]))
        np.add.at(out_data, idx, self.data)
        out = Tensor(out_data, (self, ))

        def _backward(grad : np.ndarray):
            self.grad += grad[idx]
        out._backward = _backward
        return out

    def __getitem__(self, idx: np.ndarray) -> 'Tensor':
        if idx.dtype == bool:
            idx = np.flatnonzero(idx)
        return self.gather(idx)

    def argmax(self, dim: int) -> np.ndarray:
        return self.data.argmax(axis=dim)
    
    def item(self) -> float:
        return float(self.data)
    
    def backward(self):
        self.grad = np.ones_like(self.data)
        stack = [self]
        state = {}
        topo = []
        while stack:
            cur = stack.pop()
            if cur not in state:
                stack.append(cur)
                state[cur] = 1
                for node in cur._prev:
                    stack.append(node)
            elif state[cur] == 1:
                topo.append(cur)
                state[cur] = 2

        for node in reversed(topo):
            node._backward(node.grad)

    @property
    def shape(self):
        return self.data.shape

    @property
    def T(self) -> 'Tensor':
        return self.transpose(0, 1)

    @classmethod
    def randn(cls, shape, std=1.0):
        return cls(np.random.normal(size=shape, scale=std))

    @classmethod
    def zeros(cls, shape):
        return cls(np.zeros(shape))

    @classmethod
    def ones(cls, shape):
        return cls(np.ones(shape))