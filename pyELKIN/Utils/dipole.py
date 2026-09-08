import cupy as cp

def create_dipole(pos, dipole, dipole_h=1e-2):
    mag = cp.linalg.norm(dipole, axis=1) + 1e-12
    u = dipole / mag[:, None]

    pos_minus = pos - u * dipole_h
    pos_plus  = pos + u * dipole_h

    q = mag / (2*dipole_h)
    new_pos = cp.concatenate([pos_minus, pos_plus], axis=0)
    charge = cp.concatenate([-q, q], axis=0)

    return new_pos, charge


def create_complex_dipole(pos, dipole, dipole_h=1e-2):
    """
    idem but dipole is a phasor with complex values, so 4 charges are created, two for the real part and two for the imaginary part
    """
    real_dipole = cp.real(dipole).astype(cp.float32)
    imag_dipole = cp.imag(dipole).astype(cp.float32)
    real_pos, real_charge = create_dipole(pos, real_dipole, dipole_h)
    imag_pos, imag_charge = create_dipole(pos, imag_dipole, dipole_h)
    new_pos = cp.concatenate([real_pos, imag_pos], axis=0)
    charge = cp.concatenate([real_charge, imag_charge*1.0j], axis=0)

    return new_pos, charge
