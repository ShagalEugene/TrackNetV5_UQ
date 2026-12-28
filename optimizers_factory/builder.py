import torch
from torch.nn import Module

class Registry:
    def __init__(self, name):
        self._name = name
        self._module_dict = dict()

    def register_module(self, cls):
        self._module_dict[cls.__name__] = cls
        return cls

    def get(self, module_name):
        return self._module_dict.get(module_name)

OPTIMIZERS = Registry('optimizer')


def build_optimizer(model, cfg):
    optimizer_cfg = cfg.copy()
    optimizer_name = optimizer_cfg.pop('type')

    optimizer_cls = OPTIMIZERS.get(optimizer_name)

    if optimizer_cls is None:
        try:
            optimizer_cls = getattr(torch.optim, optimizer_name)
        except AttributeError:
            raise KeyError(
                f"Optimizer '{optimizer_name}' is not found in either the "
                f"custom OPTIMIZERS registry or in torch.optim."
            )

    return optimizer_cls(model.parameters(), **optimizer_cfg)
