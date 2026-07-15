import cupy as cp

class ParticleData:
    def __init__(self, num_particles):
        self.num_particles = num_particles
        self.pos = cp.zeros((num_particles, 3), dtype=cp.float32)
        self.vel = cp.zeros((num_particles, 3), dtype=cp.float32)
        self.force = cp.zeros((num_particles, 3), dtype=cp.float32)
        self.charge = cp.zeros(num_particles, dtype=cp.float32)
        self.polarizability = cp.zeros(num_particles, dtype=cp.float32)
