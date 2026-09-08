from ..ParticleData import ParticleData
from ..ParticleGroup import ParticleGroup
from ..System import System
from ..Utils.inverse_mdot import inverseMdot
from .BoundaryConditionBase import BoundaryCondition, register_boundary
import libPoisson as lp
import cupy as cp
from typing import Sequence

@register_boundary("Dirichlet_bounded_charge")
class DirichletBoundedCharge(BoundaryCondition):

    def __init__(self, solver: lp.Solver, phi: cp.array ,pg: ParticleGroup, total_charge: float = None, debug_mode=False):
        super().__init__(pg, debug_mode=debug_mode)
        self.solver = solver
        assert phi.ndim == 1, "phi must be a 1D array"
        self.phi = phi*1.0

    def mdot(self, pos, charges):
        phi, _ = self.solver(source_pos=pos, target_pos=pos, charges=charges)
        if self.debug_mode:
            print(f"mdot called with pos: {pos}, charges: {charges}, resulting phi: {phi}, error: {phi - self.phi}")
        return phi

    def apply(self, pd: ParticleData, system: System):
        idx = self.pg.get_indices()
        assert len(pd.charge[idx]) == len(self.phi), "Length of phi must match the number of particles in the group"
        solution = inverseMdot(self.phi, lambda c: self.mdot(pd.pos[idx], c))
        pd.charge[idx] = solution


@register_boundary("Robin_bounded_charge")
class RobinBoundedCharge(DirichletBoundedCharge):
    """
    dΦ/dn = (Φ - Φ_0) / λ
    """
    def __init__(self, solver: lp.Solver, phi: cp.array, constant: float, pg: ParticleGroup, normal_vector: Sequence, total_charge: float = None):
        super().__init__(solver, phi, pg, total_charge)
        self.constant = constant
        self.normal_vector = cp.array(normal_vector)
        self.normal_vector = self.normal_vector / cp.linalg.norm(self.normal_vector)
        assert self.normal_vector.ndim == 1, "normal_vector must be a 1D array"

    def mdot(self, pos, charges):
        phi, E = self.solver.solve(source_pos=pos, target_pos=pos, charges=charges,
                                   compute_potential=True, compute_field=True)
        result = phi - self.constant * cp.sum(E * self.normal_vector[None, :], axis=1)
        return result
