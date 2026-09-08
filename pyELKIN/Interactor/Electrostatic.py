from .InteractorBase import Interactor, register_interactor
from ..ParticleGroup import ParticleGroup, AllParticlesGroup
from ..ParticleData import ParticleData
from ..System import System
import libPoisson as lp

@register_interactor("Electrostatic")
class Electrostatic(Interactor):
    def __init__(self, solver: lp.Solver, pg: ParticleGroup = AllParticlesGroup(), phasor=False):
        super().__init__(pg)
        self.poisson_solver = solver
        self.phasor = phasor

    def force(self, pd: ParticleData, system: System):
        """Compute the electrostatic force on the particles."""
        phi, E = self.poisson_solver.solve(source_pos=pd.pos, target_pos=pd.pos, charges=pd.charge)
        E += system.electric_field
        if self.phasor:
            return 0.5 * cp.real(E * pd.charge[:, None])
        else:
            return E * pd.charge[:, None]
