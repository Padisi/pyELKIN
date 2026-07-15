import cupy as cp

class System():
    def __init__(self, box, kbt, eps_0, external_electric_field=None):
        self.box = box
        self.kbt = kbt
        self.eps_0 = eps_0
        self.time = 0.0
        self.electric_field = external_electric_field
