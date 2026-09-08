from ...ParticleData import ParticleData
from ...ParticleGroup import ParticleGroup
from ...System import System
from ...Utils.inverse_mdot import inverseMdot
from ..SimulationStepBase import SimulationStep, register_step
import libMobility as lm
import cupy as cp
from typing import Sequence

@register_step("slip_velocity")
class SlipVelocity(SimulationStep):

    def __init__(self, interval, solver, v_slip: cp.array, pg: ParticleGroup):
        super().__init__(interval, pg)
        self.solver = solver
        assert phi.ndim == 3, "phi must be a 1D array"
        self.v_slip = v_slip

    def mdot(self, pos, forces):
        self.solver.setPositions(pos)
        u, _ = self.solver.Mdot(forces)
        return u

    def step(self, pd: ParticleData, system: System):
        idx = self.pg.get_indices()
        assert len(pd.force[idx]) == len(self.v_slip), "v_slip must have the same length as the number of particles in the group"
        pd.force[idx] = inverseMdot(self.v_slip, lambda c: self.mdot(pd.pos[idx], c), x0=pd.force[idx])
