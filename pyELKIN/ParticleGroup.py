import cupy as cp
from abc import ABC, abstractmethod

class ParticleGroup(ABC):
    def __init__(self):
        super().__init__()

    @abstractmethod
    def get_indices(self):
        """
        Returns any object that can be used to index into a CuPy array, such as a slice or an array of indices.
        This method must be implemented by subclasses.
        """
        pass


class AllParticlesGroup(ParticleGroup):
    def __init__(self):
        super().__init__()

    def get_indices(self):
        return slice(None, None)  # This will select all particles in the array

class ContiguousParticleGroup(ParticleGroup):
    def __init__(self, start_index, end_index):
        super().__init__()
        self.start_index = start_index
        self.end_index = end_index
        self.indices = cp.arange(start_index, end_index + 1, dtype=cp.int32)
        self.N = end_index - start_index + 1

    def get_indices(self):
        return slice(self.start_index, self.end_index + 1)
