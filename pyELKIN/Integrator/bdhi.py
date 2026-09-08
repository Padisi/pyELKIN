import libMobility as lm
from ..ParticleGroup import ParticleGroup, AllParticlesGroup
from .IntegratorBase import *
import cupy as np

@register_integrator("bdhi")
class BDHI(Integrator):
    def __init__(self, steps: int, time_step: float, mobility_solver, pg: ParticleGroup = AllParticlesGroup()):
        super().__init__(steps, time_step, pg)
        self.mobility_solver = mobility_solver

    def _integrate(self, pd: ParticleData, system: System):
        idx = self.pg.get_indices()
        self.mobility_solver.setPositions(pd.pos[idx])
        pd.vel[idx], _ = self.mobility_solver.LangevinVelocities(forces=pd.force[idx], kbt=system.units.kbt, dt=self.dt)
        pd.pos[idx] += pd.vel[idx] * self.dt

@register_integrator("bdhi_boundary")
class BDHI_Boundary(BDHI):
    """
    Allows the user to put forces on particles that will not be integrated,
    but will be hydrodynamically coupled to the particles that are integrated.
    """
    def _integrate(self, pd: ParticleData, system: System):
        idx = self.pg.get_indices()
        self.mobility_solver.setPositions(pd.pos)
        pd.vel, _ = self.mobility_solver.LangevinVelocities(forces=pd.force, kbt=system.units.kbt, dt=self.dt)
        pd.pos[idx] += pd.vel[idx] * self.dt

from math import pi

class SelfMobilityWall:
    """
    Libmobility-inspired self-mobility for a particle near a wall. The mobility is given by the Faxen's law for a sphere near a wall.
    """
    def __init__(self, radius, viscosity, wall_z):
        self.a = radius
        self.eta = viscosity
        self.wall_z = wall_z

        self.mu0 = 1.0 / (6*pi*self.eta*self.a)

    def setPositions(self, pos):
        self.pos = pos

    def mobility(self, h):
        lam = self.a / h
        lam[h <= 0] = 0.0
        mu_parallel = self.mu0 * (1 - 9/16*lam + 1/8*lam**3 - 1/16*lam**5)
        mu_perp = self.mu0 * (1 - 9/8 * lam + 1/2 * lam**3 - 1/8 * lam**5)
        return mu_parallel, mu_perp

    def dmu_dz(self, h):
        lam = self.a / h
        lam[h <= 0] = 0.0
        lam_h = lam/h
        lam_h[h <= 0] = 0.0

        dmudz = self.mu0 * lam_h * (9/8 - 3/2 * lam**2 + 5/8 * lam**4)

        return dmudz

    def Mdot(self, forces):

        N = len(self.pos)

        Mdot = np.zeros((N,3))

        h = self.pos[:,2] - self.wall_z

        mu_parallel, mu_perp = self.mobility(h)

        Mdot[:,:2] = mu_parallel*forces[:, :2]
        Mdot[:,2] = mu_perp*forces[:,2]

        return Mdot

    def divM(self, prefactor=1):

        h = self.pos[:, 2] - self.wall_z
        dmu_dz = self.dmu_dz(h)

        drift = np.zeros_like(self.pos)
        drift[:, 2] = prefactor * dmu_dz

        return drift

    def sqrtMdotW(self, prefactor=1):
        N = len(self.pos)
        sqrtMdotW = np.zeros((N, 3))

        h = self.pos[:, 2] - self.wall_z

        mu_parallel, mu_perp = self.mobility(h)

        sqrtMdotW[:, :2] = np.sqrt(mu_parallel) * prefactor
        sqrtMdotW[:, 2] = np.sqrt(mu_perp) * prefactor

        return sqrtMdotW

    def LangevinVelocities(self, forces, kbt, dt):
        h = self.pos[:, 2] - self.wall_z
        M = np.zeros_like(self.pos)
        mu_par, mu_perp = self.mobility(h)
        M[:, :2] = mu_par[:, np.newaxis]
        M[:, 2] = mu_perp
        drift = np.zeros_like(self.pos)
        drift[:, 2] = kbt * self.dmu_dz(h)

        # Generate random noise
        N = len(self.pos)
        noise = np.random.normal(0.0, 1.0, (N, 3))
        noise *= np.sqrt(2 * kbt * M / dt)

        # Calculate velocities
        velocities = np.zeros_like(self.pos)
        velocities = M * forces + noise + drift

        return velocities, M
