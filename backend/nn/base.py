import torch


class ModuleDict(torch.nn.Module):
    def __init__(self, module_dict):
        super(ModuleDict, self).__init__()
        for name, module in module_dict.items():
            self.add_module(name, module)


class ObjectDict:
    def __init__(self, module_dict):
        for name, module in module_dict.items():
            setattr(self, name, module)
