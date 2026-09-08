from scipy.constants import epsilon_0, pi, Boltzmann
from abc import ABC
import cupy as cp
from math import sqrt

class UnitsSystem():
    def __init__(self, length_unit, time_unit, mass_unit, charge_unit, temperature):
        """
        Unit must be referenced to SI units. For example, if the length unit is 1 nm, then length_unit = 1e-9.
        so in your simulation any length means 1 nm, and if you want to convert it to SI units:
        length_in_SI = length_in_simulation_units * length_unit

        Parameters
        ----------
        length_unit : float
            The length unit in SI units (e.g., 1e-9 for 1 nm).
        time_unit : float
            The time unit in SI units (e.g., 1e-12 for 1 ps).
        mass_unit : float
            The mass unit in SI units (e.g., 1e-3 for 1 gram).
        charge_unit : float
            The charge unit in SI units (e.g., 1.602176634e-19 for 1 elementary charge).
        temperature : float
            The temperature in Kelvin for calculating kBT in simulation units.
        """
        # Principal units
        self.length = length_unit
        self.time = time_unit
        self.mass = mass_unit
        self.charge = charge_unit

        # Derived units
        self.energy = mass_unit * (length_unit / time_unit) ** 2
        self.force = mass_unit * length_unit / time_unit ** 2
        self.pressure = mass_unit / (length_unit * time_unit ** 2)
        self.velocity = length_unit / time_unit
        self.electric_field = self.force / charge_unit
        self.electric_potential = self.energy / charge_unit

        # Constants in simulation units
        self.kbt = Boltzmann / self.energy * temperature
        self.eps0 = epsilon_0 * self.mass * self.length ** 3 / (self.charge ** 2 * self.time ** 2)
        self.water_viscosity = 0.001 / self.pressure / self.time  # Water viscosity in simulation units (Pa.s to simulation units)
        self.water_density = 1000.0 / self.mass * self.length ** 3  # Water density in simulation units (kg/m^3 to simulation units)
        self.e = 1.602176634e-19 / self.charge

    def __str__(self):
        string = f"Units System:\n"+ f"Length unit: {self.length} m\n"+ f"Time unit: {self.time} s\n"+ f"Mass unit: {self.mass} kg\n"+ f"Charge unit: {self.charge} C\n"+ f"Energy unit: {self.energy} J\n"+ f"Force unit: {self.force} N\n"+ f"Pressure unit: {self.pressure} Pa\n"+ f"Velocity unit: {self.velocity} m/s\n"+ f"Electric field unit: {self.electric_field} V/m\n"+ f"Electric potential unit: {self.electric_potential} V\n"+ f"Boltzmann constant in simulation units: {self.kbt} \n"+ f"Permittivity of free space in simulation units: {self.eps0} \n"+ f"Water viscosity in simulation units: {self.water_viscosity} \n"+ f"Water density in simulation units: {self.water_density} \n"+ f"Elementary charge in simulation units: {self.e} \n"
        return string


class System():
    def __init__(self, box, external_electric_field=[0.0, 0.0, 0.0], length_unit=1.0, time_unit=1.0, mass_unit=1.0, charge_unit=sqrt(epsilon_0), temperature=1/Boltzmann):
        self.box = box
        self.time = 0.0
        self.electric_field = cp.array(external_electric_field)
        self.units = UnitsSystem(length_unit=length_unit, time_unit=time_unit, mass_unit=mass_unit, charge_unit=charge_unit, temperature=temperature)
