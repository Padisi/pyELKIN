from .ParticleData import ParticleData
from .System import System
from .Interactor.InteractorBase import Interactor
from .Integrator.IntegratorBase import Integrator
from .SimulationStep.SimulationStepBase import SimulationStep
from typing import List
from time import time

class Simulation():
    def __init__(self,
                 pd: ParticleData,
                 system: System,
                 integrator: Integrator,
                 force_field: List[Interactor] = [],
                 simulation_steps: List[SimulationStep] = []):

        self.system = system
        self.pd = pd
        self.integrator = integrator
        self.force_field = force_field
        self.simulation_steps = simulation_steps
        self.time = 0.0
        self.execution_time = 0.0

    def run(self):
        self.execution_time = time()
        for t in range(self.integrator.steps):
            self.pd.force *= 0.0
            self.integrator.integrate(self.pd, self.system, self.force_field)
            for step in self.simulation_steps:
                if t % step.interval == 0:
                    step.step(self.pd, self.system)

            self.system.time += self.integrator.dt

        for step in self.simulation_steps:
            step.finalize(self.pd, self.system)
