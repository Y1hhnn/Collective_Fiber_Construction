"""Continuous, length-conserving material representation for the cylinder."""
from dataclasses import dataclass
import numpy as np
from .geometry import R
from .release import settle
from .task import K


@dataclass
class Material:
    xyz: np.ndarray       # (span, half-step vertex, xyz), bottom to top
    lengths: np.ndarray   # original deposited length of each half-step

    @classmethod
    def from_paths(cls, mold, released):
        if (mold.shape != released.shape or mold.ndim != 3 or not len(mold)
                or mold.shape[1:] != (K+1, 3) or not np.isfinite(mold).all()
                or not np.isfinite(released).all()):
            raise ValueError('Invalid span geometry')
        down = mold[:, 0, 2] > mold[:, -1, 2]
        xyz = released.copy()
        xyz[down] = xyz[down, ::-1]
        lengths = np.linalg.norm(np.diff(mold, axis=1), axis=2)
        lengths[down] = lengths[down, ::-1]
        if not np.allclose(xyz[:, :, 2]/R, np.linspace(-2.4, 2.4, K+1), atol=1e-9, rtol=0):
            raise ValueError('Unexpected release heights')
        if np.max(np.linalg.norm(xyz[:, :, :2], axis=2)) > R + 1e-10:
            raise ValueError('Outside cylinder')
        if not np.allclose(released[:, [0, -1]], mold[:, [0, -1]], rtol=0, atol=1e-10):
            raise ValueError('Ring constraint violated')
        if not np.allclose(lengths, lengths[0, 0], rtol=1e-10, atol=1e-12):
            raise ValueError('Equal-mass sections require equal deposited increments')
        return cls(xyz, lengths)

    def segments(self):
        """World-coordinate segments and conserved deposited lengths."""
        return self.xyz[:, :-1], self.xyz[:, 1:], self.lengths

    def sections(self, heights):
        """Interpolate at arbitrary normalized heights, returning (L, spans, 2) in R."""
        h = np.atleast_1d(np.asarray(heights, float))
        if h.ndim != 1 or not np.all(np.isfinite(h) & (h >= 0) & (h <= 1)):
            raise ValueError('Invalid heights')
        t = h * K
        i = np.minimum(t.astype(int), K-1)
        d = (t-i)[:, None, None]
        xy = self.xyz[:, :, :2].transpose(1, 0, 2)
        return ((1-d)*xy[i] + d*xy[i+1]) / R

    def quadrature(self, levels=K):
        if type(levels) is not int or levels < 1:
            raise ValueError('Need a positive number of heights')
        h = (np.arange(levels)+.5)/levels
        xy = self.sections(h)
        z = np.broadcast_to((4.8*R*(h-.5))[:, None], xy.shape[:2])
        xyz = np.dstack([xy*R, z])
        return xyz.reshape(-1, 3), np.full(z.size, self.lengths.sum()/z.size)


def release(h, mold, ids):
    out = settle(mold[:, [0, -1]], h.contacts, ids)
    return Material.from_paths(mold, out)
