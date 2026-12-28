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
            raise KeyError(f"'{module_name}' is not registered in the '{self._name}' registry.")
        return ret

METRICS = Registry('metric')

def build(cfg, registry):
    args = cfg.copy()
    module_name = args.pop('type')
    module_cls = registry.get(module_name)
    return module_cls(**args)

def build_metric(cfg):
    return build(cfg, METRICS)
