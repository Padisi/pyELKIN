WATER = (130/255, 220/255, 255/255)
SILICON = (150/255, 150/255, 150/255)
DARK_SILICON = (120/255, 120/255, 120/255)
GOLD = (255/255, 215/255, 0/255)
EMMERALD = (0/255, 208/255, 98/255)

import numpy as np
import cupy as cp
import matplotlib.colors as mcolors
from matplotlib.colors import LinearSegmentedColormap

# mapa cíclico
complex_cmap = LinearSegmentedColormap.from_list(
    "complex",
    [
        (0.00, (1, 0, 0)),  # +1 -> rojo
        (0.25, (1, 1, 0)),  # +i -> naranja
        (0.50, (0, 0, 1)),  # -1 -> azul
        (0.75, (1, 0, 1)),  # -i -> morado
        (1.00, (1, 0, 0)),  # cierre -> rojo
    ]
)

def complex_to_rgb(z, cmap=complex_cmap):
    z = cp.asnumpy(z)

    phase = np.angle(z)
    phase[phase<0] += 2 * np.pi
    phase %= 2 * np.pi
    phase /= 2 * np.pi  # normalizar a [0, 1]

    base = cmap(phase)[..., :3]   # color por fase

    mag = np.abs(z)
    p = np.percentile(mag, 99)
    if p > 0:
        mag /= p
    mag = np.clip(mag, 0, 1)

    white = np.ones_like(base)

    rgb = (1 - mag)[..., None] * white + mag[..., None] * base
    rgb = np.clip(rgb, 0, 1)

    return cp.array(rgb)

def truncate_colormap(cmap, minval=0.0, maxval=1.0, n=100):
    new_cmap = mcolors.LinearSegmentedColormap.from_list(
        f'trunc({cmap.name},{minval:.2f},{maxval:.2f})',
        cmap(np.linspace(minval, maxval, n)))
    return new_cmap

electric_field = LinearSegmentedColormap.from_list(
    "electric_field",
      [
        (1.0, 1.0, 0.3, 0.0),  # amarillo brillante, totalmente transparente (máximo)
        (1.0, 0.85, 0.0, 1.0), # amarillo fuerte, semitransparente
        (1.0, 0.0, 0.0, 1.0),  # naranja
    ]
)
