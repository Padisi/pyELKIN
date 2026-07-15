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
