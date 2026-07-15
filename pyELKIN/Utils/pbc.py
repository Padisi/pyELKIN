import cupy as cp

def pbc(pos, L):
    """
    Return the position of a particle in the box, applying periodic boundary conditions. between L/2 and -L/2
    """
    return cp.mod(pos + L/2, L) - L/2

def pbc_dist(pos1, pos2, L):
    """
    Return the distance between two particles, applying periodic boundary conditions. between L/2 and -L/2
    """
    delta = pos1 - pos2
    delta = cp.mod(delta + L/2, L) - L/2
    return cp.linalg.norm(delta, axis=1)


def uniform_dist_out_ball(N, L, ball_radius):
    phi = cp.random.uniform(0, 2 * cp.pi, N, dtype=cp.float32)
    cos_theta = cp.random.uniform(-1, 1, N, dtype=cp.float32)
    theta = cp.arccos(cos_theta)
    L_min = min(L)
    r = cp.random.uniform(ball_radius**3, (L_min/2)**3, N, dtype=cp.float32)**(1/3)
    x = r * cp.sin(theta) * cp.cos(phi)
    y = r * cp.sin(theta) * cp.sin(phi)
    z = r * cp.cos(theta)
    return cp.stack((x, y, z), axis=-1)

