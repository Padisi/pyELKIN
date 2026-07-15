import libMobility as lm
from ..ParticleGroup import ParticleGroup, AllParticlesGroup
from .IntegratorBase import *

@register_integrator("bdhi")
class BDHI(Integrator):
    def __init__(self, steps: int, time_step: float, mobility_solver, pg: ParticleGroup = AllParticlesGroup()):
        super().__init__(steps, time_step, pg)
        self.mobility_solver = mobility_solver

    def _integrate(self, pd: ParticleData, system: System):
        idx = self.pg.get_indices()
        self.mobility_solver.setPositions(pd.pos[idx])
        pd.vel[idx], _ = self.mobility_solver.LangevinVelocities(forces=pd.force[idx], kbt=system.kbt, dt=self.dt)
        pd.pos[idx] += pd.vel[idx] * self.dt
        #pd.pos = pbc(pd.pos, cp.array(system.box))
