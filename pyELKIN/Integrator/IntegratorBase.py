from abc import ABC, abstractmethod
from ..ParticleData import ParticleData
from ..System import System
from ..ParticleGroup import ParticleGroup, AllParticlesGroup
from ..Interactor import Interactor
import libMobility as lm
from typing import List

class Integrator(ABC):
    def __init__(self, steps: int, time_step: float, pg: ParticleGroup = AllParticlesGroup()):
        self.steps = steps
        self.step = 0
        self.time = 0.0
        self.dt = time_step
        self.pg = pg

    def integrate(self, pd: ParticleData, system: System, interactor_list: List[Interactor]):
        for interactor in interactor_list:
            interactor.sum(pd, system)

        self._integrate(pd, system)
        self.step += 1
        self.time += self.dt

    @abstractmethod
    def _integrate(self, pd: ParticleData, system: System):
        pass

_INTEGRATOR_REGISTRY = {}

def register_integrator(name: str):
    def decorator(cls):
        _INTEGRATOR_REGISTRY[name] = cls
        return cls
    return decorator
