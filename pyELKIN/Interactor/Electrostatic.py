from .InteractorBase import Interactor, register_interactor
from ..ParticleGroup import ParticleGroup, AllParticlesGroup
from ..ParticleData import ParticleData
from ..System import System
import libPoisson as lp

@register_interactor("Electrostatic")
class Electrostatic(Interactor):
    def __init__(self, solver: lp.Solver, pg: ParticleGroup = AllParticlesGroup()):
        super().__init__(pg)
        self.poisson_solver = solver

    def sum(self, pd: ParticleData, system: System):
        """Compute the electrostatic energy of the system."""
        phi, E = self.poisson_solver.solve(source_pos=pd.pos, target_pos=pd.pos, charges=pd.charge)
        pd.force += E * pd.charge[:, None]
