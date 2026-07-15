import pyELKIN as ek
import libPoisson as lp
import libMobility as lm
import cupy as cp

N = 30 # Number of particles
a = 0.1
L = [1.0, 1.0, 1.0]  # Box dimensions

poisson_solver = lp.get_solver(("open", "open", "open"), device="cuda",
                               charge_radius=a, permittivity=1.0)
mobility_solver = lm.SelfMobility(periodicityX="open", periodicityY="open", periodicityZ="open")
mobility_solver.setParameters(parameter=0.0)
mobility_solver.initialize(viscosity=1.0, hydrodynamicRadius=a, includeAngular=False, tolerance=0.0001, seed=None)

sys = ek.System(box=L, kbt=0.001, eps_0=1.0, external_electric_field=None)
pd = ek.ParticleData(N)
pd.pos = (cp.random.rand(N, 3) - 0.5)* cp.array(L)
pd.pos[0] = cp.array([0.0, 0.0, 0.5])  # Place one particle at the center of the box
pd.charge = cp.ones(N)*0  # All particles have charge +1
pd.pos[-1] = cp.array([-0.2, -0.2, 0.0])  # Place one particle at the center of the box
pd.pos[-2] = cp.array([0.2, -0.2, 0.0])  # Place another particle at the center of the box
pd.pos[-3] = cp.array([-0.2, 0.2, 0.0])  # Place another particle at the center of the box
pd.pos[-4] = cp.array([0.2, 0.2, 0.0])  # Place another particle at the center of the box
pd.charge[-1] = -1.0
pd.charge[-2] = 1.0
pd.charge[-3] = 1.0
pd.charge[-4] = -1.0
dep_pg = ek.ContiguousParticleGroup(0, N-5)
elec_pg = ek.ContiguousParticleGroup(N-4, N-1)
pd.polarizability[dep_pg.get_indices()] += -0.1
interactors = []
interactors.append(ek.OneWayCoupledDEP(poisson_solver, dep_pg, elec_pg, dipole_h=1e-3))
#interactors.append(ek.UncoupledDEP(poisson_solver, dep_pg, elec_pg, dipole_h=1e-2))
integrator = ek.BDHI(steps=10000, time_step=0.001, mobility_solver=mobility_solver, pg=dep_pg)
steps = []
file = open("positions.sp", "w")
steps.append(ek.SaveSP(interval=100, file=file, radius=a))
sim = ek.Simulation(pd, sys, integrator, force_field=interactors, simulation_steps=steps)
sim.run()
