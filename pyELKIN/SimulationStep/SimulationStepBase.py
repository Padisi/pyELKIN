from abc import ABC, abstractmethod
from ..ParticleData import ParticleData
from ..ParticleGroup import ParticleGroup, AllParticlesGroup
from ..System import System
from ..Utils.pbc import pbc
import cupy as cp
import numpy as np

class SimulationStep(ABC):

    def __init__(self, interval, pg: ParticleGroup = AllParticlesGroup()):
        self.interval = interval
        self.pg = pg
        self.idx = pg.get_indices()

    @abstractmethod
    def step(self, pd: ParticleData, system: System):
        pass

    def finalize(self, pd: ParticleData, system: System):
        """
        This method can be overridden to perform any final operations after the last step of the simulation.
        """
        pass

_STEP_REGISTRY = {}

def register_step(name):
    def decorator(cls):
        _STEP_REGISTRY[name] = cls
        return cls
    return decorator

@register_step("DumbStep")
class DumbStep(SimulationStep):
    def step(self, pd: ParticleData, system: System):
        print("Dumb step executed")

def cp_rgb_to_hex(rgb):
    r = rgb[:, 0]
    g = rgb[:, 1]
    b = rgb[:, 2]
    return r + g*256 + b*256*256

def normalize_charges(charges, max_charge=0.01):
    rgb = cp.zeros((charges.shape[0], 3), dtype=cp.uint64)
    mask = charges >= 0
    c = (charges[mask] / max_charge * 255).astype(cp.uint64)
    c[c > 255] = 255
    rgb[mask, 0] = 255
    rgb[mask, 1] = 255 - c
    rgb[mask, 2] = 255 - c
    c = (cp.abs(charges[~mask]) / max_charge * 255).astype(cp.uint64)
    c[c > 255] = 255
    rgb[~mask, 2] = 255
    rgb[~mask, 0] = 255 - c
    rgb[~mask, 1] = 255 - c
    return cp_rgb_to_hex(rgb)

def save_to_sp(pos, radius, charge, L, file):
    charge = normalize_charges(charge)
    save = cp.concatenate((pos, radius[:, cp.newaxis], charge[:, cp.newaxis]), axis=1)
    save_cpu = cp.asnumpy(save)
    file.write(f"#Lx={L[0]};Ly={L[1]};Lz={L[2]}\n")
    lines = "\n".join([f"{p[0]} {p[1]} {p[2]} {p[3]} {p[4]}" for p in save_cpu])
    file.write(lines)
    file.write("\n \n")

@register_step("SaveSP")
class SaveSP(SimulationStep):

    def __init__(self, interval, file, radius, pg: ParticleGroup = AllParticlesGroup()):
        super().__init__(interval, pg)
        self.file = file
        self.radius = radius

    def step(self, pd: ParticleData, system: System):
        save_to_sp(pd.pos[self.idx], pd.charge[self.idx]*0.0 + self.radius, pd.charge[self.idx], system.box, self.file)

@register_step("MeasurePolarization")
class MeasurePolarization(SimulationStep):

    def __init__(self, interval, file, rcut=None, pg: ParticleGroup = AllParticlesGroup()):
        super().__init__(interval, pg)
        self.file = file

        if rcut is not None:
            self.rcut = rcut

    @abstractmethod
    def step(self, pd: ParticleData, system: System):
        mask = cp.ones(pd.pos[self.idx].shape[0], dtype=bool)
        periodic_pos = pbc(pd.pos[self.idx], cp.array(system.box))
        if hasattr(self, 'rcut'):
            mask = cp.linalg.norm(periodic_pos, axis=1) < self.rcut
        polarization = cp.sum(pd.charge[self.idx][mask,None] * periodic_pos[mask,:], axis=0)
        time = system.time
        self.file.write(f"{time} {polarization[0]} {polarization[1]} {polarization[2]}\n")

@register_step("RadialDistributionFunction")
class RadialDistributionFunction(SimulationStep):

    def __init__(self, interval, file, rcut, nbins, pg: ParticleGroup = AllParticlesGroup()):
        super().__init__(interval, pg)
        self.file = file
        self.rcut = rcut
        self.nbins = nbins
        self.hist = np.zeros(nbins)
        self.bin_centers = (np.arange(nbins) + 0.5) * (rcut / nbins)
        self.norm = (4/3) * np.pi * ((self.bin_centers + (rcut / nbins) / 2)**3 - (self.bin_centers - (rcut / nbins) / 2)**3)
        self.count = 0
        self.squared_hist = np.zeros(nbins)
        self.deviation = np.zeros(nbins)

    def step(self, pd: ParticleData, system: System):
        pos = pbc(pd.pos[self.idx], cp.array(system.box))
        r = cp.linalg.norm(pos, axis=1)
        hist, edges = cp.histogram(r, bins=self.nbins, range=(0, self.rcut))
        g_r = hist.get() / self.norm
        M_n = self.hist + (g_r - self.hist) / (self.count + 1)
        self.squared_hist += (g_r - self.hist)*(g_r - M_n)
        self.hist = M_n
        self.deviation = np.sqrt(self.squared_hist / self.count) if self.count > 0 else np.zeros_like(self.hist)
        self.count += 1

    def finalize(self, pd: ParticleData, system: System):
        data = np.column_stack((self.bin_centers, self.hist, self.deviation))
        np.savetxt(self.file, data, header="r P(r) deviation", comments="")

@register_step("PolarDistributionFunction")
class PolarDistributionFunction(SimulationStep):

    def __init__(self, interval, file, rcut, nbins, theta_nbins, pg: ParticleGroup = AllParticlesGroup()):
        super().__init__(interval, pg)
        self.file = file
        self.rcut = rcut
        self.r_nbins = nbins
        self.theta_nbins = theta_nbins
        self.hist = np.zeros((nbins, theta_nbins))
        self.R_centers = (np.arange(nbins) + 0.5) * (rcut / nbins)
        self.theta_centers = (np.arange(theta_nbins) + 0.5) * (np.pi / theta_nbins)
        self.norm = np.zeros((nbins, theta_nbins))
        self.norm = -2/3 * np.pi * ((self.R_centers[:, None] + (rcut / nbins) / 2)**3 - (self.R_centers[:, None] - (rcut / nbins) / 2)**3) * (np.cos(self.theta_centers + (np.pi / theta_nbins) / 2) - np.cos(self.theta_centers - (np.pi / theta_nbins) / 2))
        self.count = 0
        self.squared_hist = np.zeros((nbins, theta_nbins))
        self.deviation = np.zeros((nbins, theta_nbins))

    @abstractmethod
    def step(self, pd: ParticleData, system: System):
        pos = pbc(pd.pos[self.idx], cp.array(system.box))
        r = cp.linalg.norm(pos, axis=1)
        theta = cp.arcsin(pos[:, 2] / r)
        hist, edges = cp.histogramdd((r, theta), bins=(self.r_nbins, self.theta_nbins), range=((0, self.rcut), (-np.pi/2, np.pi/2)))
        g_r_theta = hist.get() / self.norm
        M_n = self.hist + (g_r_theta - self.hist) / (self.count + 1)
        self.squared_hist += (g_r_theta - self.hist)*(g_r_theta - M_n)
        self.hist = M_n
        self.deviation = np.sqrt(self.squared_hist / self.count) if self.count > 0 else np.zeros_like(self.hist)
        self.count += 1

    def finalize(self, pd: ParticleData, system: System):
        data = np.column_stack((self.R_centers.repeat(self.theta_nbins), np.tile(self.theta_centers, self.r_nbins), self.hist.flatten(), self.deviation.flatten()))
        np.savetxt(self.file, data, header="r theta P(r,theta) deviation", comments="")
