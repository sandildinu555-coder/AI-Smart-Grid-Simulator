"""Broken clouds drifting over the town, and where their shadows fall.

A cloud layer is a smooth random "density" map over the town (fractal value
noise, two layers so the clouds slowly change shape as they move). Where the
density is above a threshold, there is cloud. The threshold is picked so
that exactly the requested fraction of the sky is covered: 40 % cloud cover
means 40 % of the ground is in cloud shadow at any moment, on average.

The whole pattern drifts with the wind. A point under a cloud loses the
sun's direct beam (but keeps the light from the sky). This is what makes
solar output jump up and down on a partly cloudy day, which is exactly
the kind of fast change the grid brain will have to handle.

Coordinates are map tiles (col, row). Engine side: never imports Pygame.
"""

import numpy as np

_MASK32 = np.uint64(0xFFFFFFFF)


def _hash01(ix, iy, seed):
    """A repeatable pseudo-random number in [0, 1) for each integer grid point."""
    x = ix.astype(np.int64).view(np.uint64)
    y = iy.astype(np.int64).view(np.uint64)
    h = (x * np.uint64(0x9E3779B1)) ^ (y * np.uint64(0x85EBCA77)) ^ np.uint64((seed * 0xC2B2AE3D) & 0xFFFFFFFF)
    h &= _MASK32
    h ^= h >> np.uint64(15)
    h = (h * np.uint64(0x2C1B3C6D)) & _MASK32
    h ^= h >> np.uint64(12)
    h = (h * np.uint64(0x297A2D39)) & _MASK32
    h ^= h >> np.uint64(15)
    return h.astype(np.float64) / 4294967296.0


def value_noise(x, y, seed):
    """Smooth noise: random values on a grid, blended smoothly in between."""
    x0, y0 = np.floor(x), np.floor(y)
    fx, fy = x - x0, y - y0
    ix, iy = x0.astype(np.int64), y0.astype(np.int64)

    # Hash each grid corner once, then look the four corners up. Thousands of
    # screen samples share a few hundred corners, so this is ~5x faster than
    # hashing four corners per sample (same numbers either way). Scattered
    # points (a huge box) fall back to hashing directly.
    lo_x, lo_y = int(ix.min()), int(iy.min())
    width, height = int(ix.max()) - lo_x + 2, int(iy.max()) - lo_y + 2
    if width * height <= 4 * ix.size:
        gx, gy = np.meshgrid(np.arange(lo_x, lo_x + width), np.arange(lo_y, lo_y + height), indexing="ij")
        table = _hash01(gx, gy, seed)
        cx, cy = ix - lo_x, iy - lo_y
        v00, v10 = table[cx, cy], table[cx + 1, cy]
        v01, v11 = table[cx, cy + 1], table[cx + 1, cy + 1]
    else:
        v00 = _hash01(ix, iy, seed)
        v10 = _hash01(ix + 1, iy, seed)
        v01 = _hash01(ix, iy + 1, seed)
        v11 = _hash01(ix + 1, iy + 1, seed)

    ux = fx * fx * (3.0 - 2.0 * fx)
    uy = fy * fy * (3.0 - 2.0 * fy)
    return (v00 * (1 - ux) + v10 * ux) * (1 - uy) + (v01 * (1 - ux) + v11 * ux) * uy


def fractal_noise(x, y, seed, octaves=4):
    """Noise at several sizes added together: big puffy shapes with ragged edges."""
    total = np.zeros_like(x, dtype=float)
    amplitude, frequency, norm = 1.0, 1.0, 0.0
    for octave in range(octaves):
        total += amplitude * value_noise(x * frequency + octave * 17.31, y * frequency - octave * 9.13,
                                         seed + octave * 101)
        norm += amplitude
        amplitude *= 0.5
        frequency *= 2.03
    return total / norm


class CloudField:
    def __init__(self, feature_tiles=9.0, seed=2026, softness=0.035):
        self.scale = 1.0 / feature_tiles
        self.seed = seed
        self.softness = softness    # width of the soft shadow edge (penumbra)

        # The density's own distribution, so a cover fraction becomes a threshold.
        rng = np.random.default_rng(seed)
        cols = rng.uniform(-4000, 4000, 60000)
        rows = rng.uniform(-4000, 4000, 60000)
        self._sorted = np.sort(self.density(cols, rows, (0.0, 0.0)))

    def density(self, cols, rows, offset):
        """Cloud density (0..1) at map points, for a pattern shifted by `offset` tiles."""
        cols = np.asarray(cols, dtype=float)
        rows = np.asarray(rows, dtype=float)
        oc, orow = offset
        # Main layer moves with the wind; a second, smaller layer moves a bit
        # slower, so cloud shapes keep changing instead of sliding rigidly.
        main = fractal_noise((cols - oc) * self.scale, (rows - orow) * self.scale, self.seed)
        detail = fractal_noise((cols - 0.7 * oc) * self.scale * 1.8 + 41.7,
                               (rows - 0.7 * orow) * self.scale * 1.8 - 23.9, self.seed + 7)
        return 0.7 * main + 0.3 * detail

    def threshold(self, cover):
        """Density above which there is cloud, so that `cover` of the area is cloudy."""
        index = (1.0 - cover) * (len(self._sorted) - 1)
        return float(np.interp(index, np.arange(len(self._sorted)), self._sorted))

    def shade(self, cols, rows, offset, cover):
        """How much of the sun's beam is blocked at each point: 0 = sunny, 1 = in shadow."""
        cols = np.asarray(cols, dtype=float)
        if cover <= 0.001:
            return np.zeros_like(cols)
        if cover >= 0.999:
            return np.ones_like(cols)

        t = self.threshold(cover)
        d = self.density(cols, rows, offset)
        s = np.clip((d - (t - self.softness)) / (2 * self.softness), 0.0, 1.0)
        return s * s * (3.0 - 2.0 * s)
