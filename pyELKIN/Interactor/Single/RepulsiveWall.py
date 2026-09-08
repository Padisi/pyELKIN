from ..InteractorBase import Interactor, register_interactor
from ...ParticleGroup import ParticleGroup, AllParticlesGroup
from ...ParticleData import ParticleData
from ...System import System
import libPoisson as lp
import cupy as cp

@register_interactor("RepulsiveWall")
class RepulsiveWall(Interactor):
    """
    External repulsive wall located at z = z0.

    Potential:
        V(z) = epsilon * (sigma / (z - z0))**n

    Force:
        Fz = epsilon * n * sigma**n / (z - z0)**(n+1)
    """

    def __init__(
        self,
        epsilon: float,
        sigma: float,
        n: int = 12,
        z0: float = 0.0,
        min_dist: float = 1e-12,
        pg: ParticleGroup = AllParticlesGroup(),
    ):
        super().__init__(pg)

        self.epsilon = epsilon
        self.sigma = sigma
        self.n = n
        self.z0 = z0
        self.min_dist = min_dist

    def potential(self, pd: ParticleData, sys: System):
        z = pd.pos[self.pg.get_indices(), 2]
        dz = cp.maximum(z - self.z0, self.min_dist)
        return self.epsilon * (self.sigma / dz) ** self.n

    def force(self, pd: ParticleData, sys: System):
        z = pd.pos[self.pg.get_indices(), 2]
        dz = cp.maximum(z - self.z0, self.min_dist)
        force = cp.zeros([len(z), 3], dtype=z.dtype)
        force[:, 2] = self.epsilon * self.n * self.sigma ** self.n / dz ** (self.n + 1)
        return force
