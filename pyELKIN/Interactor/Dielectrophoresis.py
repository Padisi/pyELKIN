from .InteractorBase import Interactor, register_interactor
from ..ParticleGroup import ParticleGroup, AllParticlesGroup
from ..ParticleData import ParticleData
from ..System import System
import libPoisson as lp
import cupy as cp
from abc import abstractmethod
from ..Utils.dipole import create_dipole, create_complex_dipole

class Dielectrophoresis(Interactor):
    def __init__(self, solver: lp.Solver, dep_group: ParticleGroup, source_group: ParticleGroup, dipole_h = 1e-2, phasor=False):
        super().__init__(dep_group)
        self.sg = source_group
        self.poisson_solver = solver
        self.dipole_h = dipole_h
        self.phasor = phasor

    @abstractmethod
    def DEP_impl(solver, source_pos, source_charge, target_pos, alpha, dipole_h=1e-2):
        pass


    def force(self, pd: ParticleData, system: System):
        """Take all the charges on the system (pd.charges) and
        compute the electric field on pg.pos. Then create explicit dipoles on those
        particles and recompute the forces on the particles due to the electric field.
        """
        source_idx = self.sg.get_indices()
        dep_idx = self.pg.get_indices()
        DEP_force = self.DEP_impl(self.poisson_solver,
                                  pd.pos[source_idx],
                                  pd.charge[source_idx],
                                  pd.pos[dep_idx],
                                  pd.polarizability[dep_idx])
        if self.phasor:
            DEP_force = 0.5 * cp.real(DEP_force).astype(cp.float32)
        return DEP_force

class UncoupledDEP(Dielectrophoresis):

    def DEP_impl(solver, source_pos, source_charge, target_pos, alpha, dipole_h=1e-2):
        """
        Take all the charges on the system (pd.charges) and
        compute the electric field on pg.pos. Then create explicit dipoles on those
        particles and recompute the forces on the particles due to the electric field.
        """
        extended_target_pos = cp.concatenate([target_pos, target_pos], axis=0) # To maintain n_particles in the solver, we need to extend the target positions
        _, E = solver(source_pos=source_pos, target_pos=extended_target_pos, charges=source_charge)
        dipole = alpha[:, None] * E[target_pos.shape[0]:, :]  # E at the target positions
        need_complex = dipole.dtype == cp.complex64 or dipole.dtype == cp.complex128
        if need_complex:
            dipole_pos, dipole_charge = create_complex_dipole(target_pos, dipole, dipole_h=dipole_h)
        else:
            dipole_pos, dipole_charge = create_dipole(target_pos, dipole, dipole_h=dipole_h)
        _, E_dipole = solver(source_pos=source_pos, target_pos=dipole_pos, charges=source_charge)
        if need_complex:
            force = dipole_charge[:, None] * cp.conj(E_dipole)
            DEP_force = force[:target_pos.shape[0], :] + force[target_pos.shape[0]:2*target_pos.shape[0], :] + force[2*target_pos.shape[0]:3*target_pos.shape[0], :] + force[3*target_pos.shape[0]:, :]

        else:
            force = dipole_charge[:, None] * E_dipole
            DEP_force = force[:target_pos.shape[0], :] + force[target_pos.shape[0]:, :]
        # DEP_energy = -0.5*alpha*cp.linalg.norm(E[target_pos.shape[0]:, :], axis=1)**2  # Energy of the dipole in the electric field
        return DEP_force

class OneWayCoupledDEP(Dielectrophoresis):

        def DEP_impl(solver, source_pos, source_charge, target_pos, alpha, dipole_h=1e-2):
            extended_target_pos = cp.concatenate([target_pos, target_pos], axis=0) # To maintain n_particles in the solver, we need to extend the target positions
            extended_source_pos = cp.concatenate([source_pos, extended_target_pos], axis=0) # To maintain n_particles in the solver, we need to extend the source positions
            extended_charges = cp.concatenate([source_charge, cp.zeros(extended_target_pos.shape[0])], axis=0) # To maintain n_particles in the solver, we need to extend the charges
            _, E = solver(source_pos=extended_source_pos, target_pos=extended_target_pos, charges=extended_charges)
            dipole = alpha[:, None] * E[target_pos.shape[0]:, :]  # E at the target positions
            need_complex = dipole.dtype == cp.complex64 or dipole.dtype == cp.complex128
            if need_complex:
                dipole_pos, dipole_charge = create_complex_dipole(target_pos, dipole, dipole_h=dipole_h)
            else:
                dipole_pos, dipole_charge = create_dipole(target_pos, dipole, dipole_h=dipole_h)
            extended_source_pos[source_pos.shape[0]:, :] = dipole_pos
            extended_charges[source_pos.shape[0]:] = dipole_charge
            _, E = solver(source_pos=extended_source_pos, target_pos=dipole_pos, charges=extended_charges)
            if need_complex:
                force = dipole_charge[:, None] * cp.conj(E)
                DEP_force = force[:target_pos.shape[0], :] + force[target_pos.shape[0]:2*target_pos.shape[0], :] + force[2*target_pos.shape[0]:3*target_pos.shape[0], :] + force[3*target_pos.shape[0]:, :]
            else:
                force = dipole_charge[:, None] * E
                DEP_force = force[:target_pos.shape[0], :] + force[target_pos.shape[0]:, :]
            #DEP_energy = -0.5*alpha*cp.linalg.norm(E[target_pos.shape[0]:, :], axis=1)**2  # Energy of the dipole in the electric field
            return DEP_force


