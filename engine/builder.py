from .hooks import HOOKS

def build_hooks(cfg_list):
    hooks = []
    for cfg in cfg_list:
        hook_type = cfg.pop('type')
        hook_cls = HOOKS.get(hook_type)
        if hook_cls is None:
            raise KeyError(f"Hook '{hook_type}' is not registered in HOOKS.")
        hooks.append(hook_cls(**cfg))
    return hooks
