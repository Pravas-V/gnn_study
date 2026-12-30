from nptorch.autograd import Tensor
from nptorch.nn.modules import Module, ModuleList, Linear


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