r"""Momentum (phase-space) resolution of the daughters, and the :math:`D^0` mass constraint (C23).

Each daughter's laboratory momentum is smeared:

- its magnitude by a Gaussian of relative width
  :math:`\sigma_p/p = s\,(a \oplus b\,p)`;
- its direction by two independent Gaussian angles, perpendicular to it, of width
  :math:`\sigma_\theta = s\,(\theta_a \oplus \theta_b/p)` (multiple scattering).

:math:`s` is the ``scale`` of a scenario (1: nominal). The draws
:math:`z \sim N(0, 1)`, of shape ``(N, 4, 3)`` (magnitude, two angles per daughter),
are given by the caller, so that every scenario of a toy sees the same ones.

With the **mass constraint** the smeared momenta are then fitted to the :math:`D^0`
mass by least squares with the per-track covariance
:math:`C_i = \sigma_p^2\,\hat{u}\hat{u}^T + p^2\sigma_\theta^2 (1 - \hat{u}\hat{u}^T)`
(one Lagrange multiplier, iterated to convergence), as DecayTreeFitter does. The
daughter masses and the :math:`D^0` mass are those of the true event, so the fitted
event lies exactly in the phase space of the model. Without it, the event keeps the
mass of the smeared daughters.

The reconstructed event is returned in its own rest frame, in the layout of the toys
(:math:`(N, 4, 4)`, ``(K+, K−, π+, π−)`` × ``(x, y, z, E)``). Its orientation differs
from the generated one, which the amplitudes do not depend on.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from d02hhhh_toys.acceptance import boost


@dataclass(frozen=True)
class MomentumResolution:
    """Per-track resolution; the defaults are the toy values of C23 (GeV, mrad)."""

    a: float = 0.005  # sigma_p / p, constant term
    b_per_gev: float = 5e-5  # sigma_p / p, term proportional to p
    theta_a_mrad: float = 0.1
    theta_b_mrad_gev: float = 1.0
    scale: float = 1.0
    mass_constraint: bool = True

    def __post_init__(self) -> None:
        if self.scale < 0:
            msg = f"scale must be >= 0, got {self.scale}"
            raise ValueError(msg)

    def sigma_p(self, p: np.ndarray) -> np.ndarray:
        """Absolute momentum resolution, GeV."""
        return self.scale * p * np.hypot(self.a, self.b_per_gev * p)

    def sigma_theta(self, p: np.ndarray) -> np.ndarray:
        """Angular resolution per projection, rad."""
        return (
            self.scale * 1e-3 * np.hypot(self.theta_a_mrad, self.theta_b_mrad_gev / p)
        )


def _masses(p4: np.ndarray) -> np.ndarray:
    m2 = p4[..., 3] ** 2 - np.sum(p4[..., :3] ** 2, axis=-1)
    return np.sqrt(np.clip(m2, 0, None))


def _perpendicular(u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Two unit vectors orthogonal to the unit vectors ``u`` and to each other."""
    # the axis least aligned with u, so that the cross product is never small
    axis = np.zeros_like(u)
    np.put_along_axis(axis, np.argmin(np.abs(u), axis=-1)[..., None], 1.0, axis=-1)
    e1 = np.cross(u, axis)
    e1 /= np.linalg.norm(e1, axis=-1, keepdims=True)
    return e1, np.cross(u, e1)


def smear_momenta(
    lab: np.ndarray, draws: np.ndarray, resolution: MomentumResolution
) -> np.ndarray:
    """Smeared laboratory three-momenta ``(N, 4, 3)`` of the four-momenta ``lab`` (N, 4, 4)."""
    p3 = lab[..., :3]
    p = np.linalg.norm(p3, axis=-1)
    u = p3 / p[..., None]
    e1, e2 = _perpendicular(u)
    theta = resolution.sigma_theta(p)[..., None]
    direction = u + theta * (draws[..., 1:2] * e1 + draws[..., 2:3] * e2)
    direction /= np.linalg.norm(direction, axis=-1, keepdims=True)
    magnitude = p + resolution.sigma_p(p) * draws[..., 0]
    return magnitude[..., None] * direction


def mass_constrain(
    p3: np.ndarray,
    masses: np.ndarray,
    mass: np.ndarray,
    covariance: np.ndarray,
    *,
    iterations: int = 20,
    tolerance: float = 1e-12,
) -> np.ndarray:
    r"""Three-momenta ``(N, 4, 3)`` closest to ``p3`` (in the metric :math:`C^{-1}`) whose four-vectors, with daughter ``masses`` (N, 4), have the invariant ``mass`` (N,).

    ``covariance`` is per track, ``(N, 4, 3, 3)``. Each iteration linearises
    :math:`g = M^2 - m^2` around the current point and solves for one Lagrange
    multiplier.
    """
    x0 = p3.reshape(len(p3), 12)
    x = x0.copy()
    target = np.asarray(mass) ** 2
    c = covariance
    for _ in range(iterations):
        q = x.reshape(-1, 4, 3)
        e = np.sqrt(np.sum(q**2, axis=-1) + masses**2)
        e_tot = e.sum(axis=1)
        p_tot = q.sum(axis=1)
        g = e_tot**2 - np.sum(p_tot**2, axis=-1) - target
        grad = 2 * (e_tot[:, None, None] * q / e[..., None] - p_tot[:, None, :])
        c_grad = np.einsum("nkij,nkj->nki", c, grad).reshape(-1, 12)
        grad = grad.reshape(-1, 12)
        lam = (g + np.sum(grad * (x0 - x), axis=1)) / np.sum(grad * c_grad, axis=1)
        x = x0 - lam[:, None] * c_grad
        if np.max(np.abs(g) / target) < tolerance:
            break
    return x.reshape(-1, 4, 3)


def reconstruct(
    lab: np.ndarray, draws: np.ndarray, resolution: MomentumResolution
) -> np.ndarray:
    """The reconstructed events ``(N, 4, 4)`` in their rest frame, from the true laboratory four-momenta ``lab`` and the draws ``z`` (module docstring)."""
    return rest_frame(reconstruct_lab(lab, draws, resolution))


def rest_frame(lab: np.ndarray) -> np.ndarray:
    """Events ``(N, 4, 4)`` boosted from the laboratory to the rest frame of their four daughters."""
    total = lab.sum(axis=1)
    return boost(lab, -total[:, :3] / total[:, 3:4])


def reconstruct_lab(
    lab: np.ndarray, draws: np.ndarray, resolution: MomentumResolution
) -> np.ndarray:
    """The reconstructed laboratory four-momenta ``(N, 4, 4)`` (:func:`reconstruct` before the boost to the rest frame)."""
    masses = _masses(lab)
    p3 = smear_momenta(lab, draws, resolution)
    if resolution.mass_constraint and resolution.scale > 0:
        p = np.linalg.norm(p3, axis=-1)
        u = p3 / p[..., None]
        outer = u[..., :, None] * u[..., None, :]
        sp = resolution.sigma_p(p)[..., None, None]
        st = (p * resolution.sigma_theta(p))[..., None, None]
        covariance = sp**2 * outer + st**2 * (np.eye(3) - outer)
        p3 = mass_constrain(p3, masses, _masses(lab.sum(axis=1)), covariance)
    return np.concatenate(
        [p3, np.sqrt(np.sum(p3**2, axis=-1) + masses**2)[..., None]], axis=-1
    )
