"""2-D shallow-water (Saint-Venant) solver for liquid in an open square container.

Solved in the container frame: the container's horizontal acceleration and tilt enter as a body
force. Finite volume, MUSCL (minmod) reconstruction, Rusanov flux, reflective walls, SSP-RK2 time stepping with a
CFL-limited sub-step. Liquid that rises above the rim at a wall cell is removed and counted as spilled.

One-way coupling: the robot moves the liquid; the liquid does not push back on the robot.
Shallow-water theory assumes depth << width, which a cup does not satisfy, so the solver is run at an
*effective depth* h_eff = tanh(k h)/k (k = pi/L) that makes its first sloshing mode match the
finite-depth linear-theory frequency sqrt(g k tanh(k h)); free-surface height is scaled back by h/h_eff.
"""
from __future__ import annotations

import numpy as np

G = 9.81


def first_mode_period(L: float, h: float) -> float:
    """Linear potential-flow period of the first sloshing mode in a rectangular tank of length L, depth h."""
    k = np.pi / L
    return float(2 * np.pi / np.sqrt(G * k * np.tanh(k * h)))


class Slosh:
    def __init__(self, L: float = 0.12, fill: float = 0.05, rim: float = 0.08, n: int = 16, drag: float = 0.2):
        self.L, self.fill, self.rim, self.n = L, fill, rim, n
        self.dx = L / n
        k = np.pi / L
        self.h_eff = float(np.tanh(k * fill) / k)
        self.scale = fill / self.h_eff  # surface displacement in the real cup per unit in the model
        self.h = np.full((n, n), self.h_eff)
        self.hu = np.zeros((n, n))
        self.hv = np.zeros((n, n))
        self.drag = drag  # 1/s linear damping (viscous wall losses)
        self.vol0 = self.h.sum()
        self.spilled = 0.0  # fraction of the initial volume
        self.t = 0.0

    # surface height in the real cup, per cell
    def surface(self) -> np.ndarray:
        return self.fill + (self.h - self.h_eff) * self.scale

    def max_wall_height(self) -> float:
        s = self.surface()
        return float(max(s[0].max(), s[-1].max(), s[:, 0].max(), s[:, -1].max()))

    def _flux(self, hL, huL, hvL, hR, huR, hvR):
        """Rusanov flux in x for states left/right of faces."""
        uL, uR = huL / hL, huR / hR
        a = np.maximum(np.abs(uL) + np.sqrt(G * hL), np.abs(uR) + np.sqrt(G * hR))
        f1 = 0.5 * (huL + huR) - 0.5 * a * (hR - hL)
        f2 = 0.5 * (huL * uL + 0.5 * G * hL**2 + huR * uR + 0.5 * G * hR**2) - 0.5 * a * (huR - huL)
        f3 = 0.5 * (hvL * uL + hvR * uR) - 0.5 * a * (hvR - hvL)
        return f1, f2, f3

    def _sweep(self, h, hu, hv):
        """Flux differences along axis 0, reflective walls, minmod (MUSCL) reconstruction at faces."""
        def pad(a, sign):
            return np.concatenate([sign * a[1:2], sign * a[:1], a, sign * a[-1:], sign * a[-2:-1]])

        def faces(a):
            d = np.diff(a, axis=0)
            sl = np.where(d[:-1] * d[1:] > 0, np.sign(d[1:]) * np.minimum(np.abs(d[:-1]), np.abs(d[1:])), 0.0)
            c = a[1:-1]  # cells with a slope: one ghost + n + one ghost
            return (c + 0.5 * sl)[:-1], (c - 0.5 * sl)[1:]  # left / right state at the n+1 faces

        hL, hR = faces(pad(h, 1))
        huL, huR = faces(pad(hu, -1))
        hvL, hvR = faces(pad(hv, 1))
        f1, f2, f3 = self._flux(hL, huL, hvL, hR, huR, hvR)
        return (f1[1:] - f1[:-1]) / self.dx, (f2[1:] - f2[:-1]) / self.dx, (f3[1:] - f3[:-1]) / self.dx

    def step(self, dt: float, acc_xy=(0.0, 0.0), tilt_xy=(0.0, 0.0)) -> None:
        """Advance by dt. ``acc_xy``: container acceleration (m/s^2); ``tilt_xy``: x,y components of the
        container's up axis in the world (small-angle tilt) -- gravity then has an in-plane component."""
        bx = -acc_xy[0] - G * tilt_xy[0]
        by = -acc_xy[1] - G * tilt_xy[1]
        t_left = dt
        while t_left > 1e-12:
            c = np.sqrt(G * self.h.max()) + np.abs(self.hu / self.h).max() + np.abs(self.hv / self.h).max()
            sub = min(t_left, 0.4 * self.dx / c)
            def euler(h, hu, hv):
                d1x, d2x, d3x = self._sweep(h, hu, hv)
                d1y, d3y, d2y = (a.T for a in self._sweep(h.T, hv.T, hu.T))  # y sweep: swap momentum roles
                return (np.maximum(h - sub * (d1x + d1y), 1e-4),
                        (hu - sub * (d2x + d2y) + sub * h * bx) * (1 - self.drag * sub),
                        (hv - sub * (d3x + d3y) + sub * h * by) * (1 - self.drag * sub))

            s0 = (self.h, self.hu, self.hv)
            s2 = euler(*euler(*s0))  # SSP-RK2 (Heun): Euler with MUSCL alone is unstable
            self.h, self.hu, self.hv = (0.5 * (a + b) for a, b in zip(s0, s2))
            self.h = np.maximum(self.h, 1e-4)
            self._spill()
            t_left -= sub
        self.t += dt

    def _spill(self) -> None:
        cap = self.h_eff + (self.rim - self.fill) / self.scale  # model depth at which the real surface is at the rim
        m = np.zeros_like(self.h, bool)
        m[0], m[-1], m[:, 0], m[:, -1] = True, True, True, True
        over = np.where(m, np.maximum(self.h - cap, 0.0), 0.0)
        if over.any():
            self.spilled += over.sum() / self.vol0
            self.h -= over
