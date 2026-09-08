from ..InteractorBase import Interactor, register_interactor
from ...ParticleGroup import ParticleGroup, AllParticlesGroup
from ...ParticleData import ParticleData
from ...System import System
from typing import Sequence
import libPoisson as lp
import cupy as cp

@register_interactor("ConstantForce")
class ConstantForce(Interactor):
    """
    Potential energy:
        0 at the origin, and increases linearly with distance from the origin in the direction of the force.
    Force:
        Constant force applied to all particles in the group.
    """

    def __init__(
        self,
        constant_force: Sequence[float],
        pg: ParticleGroup = AllParticlesGroup(),
    ):
        super().__init__(pg)
        self.constant_force = cp.array(constant_force, dtype=cp.float32)
        self.unitary = self.constant_force / cp.linalg.norm(self.constant_force)

    def potential(self, pd: ParticleData, sys: System):
        """
        (0,0,0) is the origin of the potential, and the potential is defined as V = F * d, where d is the distance from the origin to the particle position projected onto the direction of the force.
        """
        dist = cp.dot(pd.pos[self.pg.get_indices()], self.unitary)
        return dist * cp.linalg.norm(self.constant_force)

    def force(self, pd: ParticleData, sys: System):
        return self.constant_force
