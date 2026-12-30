from typing import Any, Iterator
from nptorch.autograd import Tensor


class Parameter(Tensor):
    pass
        

class Module:

    def __call__(self, *args, **kwargs) -> Any:
        return self.forward(*args, **kwargs)                         

    def forward(self, *args, **kwargs) -> Any:
        raise NotImplementedError("forward not implemented")                          

    def parameters(self) -> Iterator[Parameter]:
        for value in vars(self).values():                  
            if isinstance(value, Parameter):                        
                yield value
            elif isinstance(value, Module):                      
                yield from value.parameters()   


class ModuleList(Module):

    def __init__(self, modules: list[Module]) -> None:
        super().__init__()    
        self._modules = list(modules)

    def __iter__(self):
        return iter(self._modules)

    def __len__(self) -> int:
        return len(self._modules)

    def __getitem__(self, idx: int) -> Module:
        return self._modules[idx]

    def parameters(self) -> Iterator[Parameter]:
        for m in self._modules:
            yield from m.parameters()
        

class Linear(Module):

    def __init__(self, in_features: int, out_features: int, bias: bool = True) -> None:
        super().__init__()
        std = (2 / (in_features + out_features))**0.5
        self.weight = Parameter.randn(shape=(out_features, in_features), std=std)
        self.bias = Parameter.zeros(shape=(out_features,)) if bias else None
        self.in_features = in_features
        self.out_features = out_features

    def forward(self, x: Tensor) -> Tensor:
        out = x @ self.weight.T 
        if self.bias is not None:
            out = out + self.bias
        return out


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



    