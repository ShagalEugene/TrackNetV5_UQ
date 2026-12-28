# models_factory package
# Import all submodules to register modules with their registries
from . import basic
from . import backbones
from . import necks
from . import heads
from . import models

from .builder import (
    BACKBONES, NECKS, HEADS, MODELS,
    build_backbone, build_neck, build_head, build_model
)

__all__ = [
    'BACKBONES', 'NECKS', 'HEADS', 'MODELS',
    'build_backbone', 'build_neck', 'build_head', 'build_model',
]
