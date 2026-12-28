from torchvision.transforms import Compose

class Registry:
    def __init__(self, name):
        self._name = name
        self._module_dict = dict()

    def register_module(self, cls):
        self._module_dict[cls.__name__] = cls
        return cls

    def get(self, module_name):
        ret = self._module_dict.get(module_name)
        if ret is None:
            raise KeyError(f"{module_name} is not registered in {self._name}")
        return ret

DATASETS = Registry('dataset')
TRANSFORMS = Registry('transform')

def build(cfg, registry):
    args = cfg.copy()
    module_name = args.pop('type')
    module_cls = registry.get(module_name)
    return module_cls(**args)

def build_dataset(cfg):
    return build(cfg, DATASETS)

def build_pipeline(cfg):
    pipeline = [build(c, TRANSFORMS) for c in cfg]
    return Compose(pipeline)
