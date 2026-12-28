# engine/hooks/registry.py
class Registry:
    def __init__(self, name):
        self._name = name
        self._module_dict = dict()

    def register_module(self, cls):
        self._module_dict[cls.__name__] = cls
        return cls

    def get(self, module_name):
        return self._module_dict.get(module_name)

HOOKS = Registry('hook')
