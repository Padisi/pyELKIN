from abc import ABC, abstractmethod
from ..ParticleData import ParticleData
from ..ParticleGroup import ParticleGroup, AllParticlesGroup
from ..System import System
from ..Utils.pbc import pbc
from ..Utils.colors import complex_to_rgb
import cupy as cp
import numpy as np

class BoundaryCondition(ABC):

    def __init__(self, pg: ParticleGroup = AllParticlesGroup(), debug_mode=False):
        self.pg = pg
        self.idx = pg.get_indices()
        self.debug_mode = debug_mode

    @abstractmethod
    def apply(self, pd: ParticleData, system: System):
        pass

_BOUNDARY_REGISTRY = {}

def register_boundary(name):
    def decorator(cls):
        _BOUNDARY_REGISTRY[name] = cls
        return cls
    return decorator

@register_boundary("DumbBoundaryCondition")
class DumbBoundaryCondition(BoundaryCondition):

    def apply(self, pd: ParticleData, system: System):
        pass
