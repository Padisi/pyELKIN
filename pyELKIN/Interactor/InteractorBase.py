from abc import ABC, abstractmethod
from ..ParticleData import ParticleData
from ..ParticleGroup import ParticleGroup, AllParticlesGroup
from ..System import System

class Interactor(ABC):
    def __init__(self, pg: ParticleGroup = AllParticlesGroup()):
        self.pg = pg
        self.idx = pg.get_indices()

    @abstractmethod
    def sum(self, pd: ParticleData, system: System):
        pass

_INTERACTOR_REGISTRY = {}

def register_interactor(name):
    def decorator(cls):
        _INTERACTOR_REGISTRY[name] = cls
        return cls
    return decorator
