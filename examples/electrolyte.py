import pyELKIN as ek
import libPoisson as lp
import libMobility as lm
import cupy as cp

N = 10000  # Number of particles
a = 1.0
L = [100.0, 100.0, 100.0]  # Box dimensions

poisson_solver = lp.get_solver(("open", "open", "open"), device="cuda",
                               charge_radius=a, permittivity=1.0)
mobility_solver = lm.SelfMobility(periodicityX="open", periodicityY="open", periodicityZ="open")
mobility_solver.setParameters(parameter=0.0)
mobility_solver.initialize(viscosity=1.0, hydrodynamicRadius=a, includeAngular=False, tolerance=0.0001, seed=None)

sys = ek.System(box=L, kbt=1.0, eps_0=1.0, external_electric_field=None)
pd = ek.ParticleData(N)
pd.pos = cp.random.rand(N, 3) * cp.array(L)  # Random initial positions
pd.charge = cp.ones(N)  # All particles have charge +1
pd.charge[:N//2] = -1  # Half of the particles have charge -1
interactors = []
interactors.append(ek.Electrostatic(poisson_solver))
print(ek.Electrostatic(poisson_solver))
print(interactors)
integrator = ek.BDHI(steps=1000, time_step=0.01, mobility_solver=mobility_solver)
steps = []
file = open("positions.sp", "w")
steps.append(ek.SaveSP(interval=100, file=file, radius=a))
sim = ek.Simulation(pd, sys, integrator, force_field=interactors, simulation_steps=steps)
sim.run()
