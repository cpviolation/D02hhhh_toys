r"""The supremum of the accept-reject weight :math:`w = |A_f|^2/r` over phase space (Phase 13).

:class:`.generate.AmplitudeSampler` accepts candidates with probability :math:`w/M`, so
its ceiling :math:`M` must be above every weight, or a toy fails with
:class:`.generate.MaximumExceededError`. A study evaluates about :math:`3\cdot10^9`
weights, more than a scan can probe, so the supremum is found by maximising :math:`w`
locally from the largest weights of a scan (:func:`maximise`).

:class:`FourBodyPhaseSpace` maps :math:`u \in [0, 1]^5` to an event in the :math:`D^0`
rest frame, with the daughters paired as :math:`(a, b)(c, d)`: the two pair masses, the
helicity angles of :math:`a` and :math:`c` in their pair frames, and the angle between
the decay planes. Every pairing covers the whole of phase space, so the maximum found
with different pairings is a check of the search. :meth:`FourBodyPhaseSpace.invert`
gives :math:`u` of an event (up to a rotation, which changes no amplitude).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from scipy.optimize import minimize

from d02hhhh_toys.model import to_sample

if TYPE_CHECKING:
    from collections.abc import Sequence

    from d02hhhh_toys.model import AmplitudeModel

#: pairings (a, b)(c, d) of (K+, K-, pi+, pi-)
PAIRINGS = (((0, 1), (2, 3)), ((0, 3), (1, 2)), ((0, 2), (1, 3)))


def _mass(p: np.ndarray) -> np.ndarray:
    return np.sqrt(np.maximum(p[..., 3] ** 2 - np.sum(p[..., :3] ** 2, -1), 0))


def _momentum(m: np.ndarray, m1: float, m2: float) -> np.ndarray:
    """Breakup momentum of m -> m1 m2."""
    q2 = (m**2 - (m1 + m2) ** 2) * (m**2 - (m1 - m2) ** 2) / (4 * m**2)
    return np.sqrt(np.maximum(q2, 0))


def _boost_z(p: np.ndarray, beta: np.ndarray) -> np.ndarray:
    gamma = 1 / np.sqrt(1 - beta**2)
    out = p.copy()
    out[..., 2] = gamma * (p[..., 2] + beta * p[..., 3])
    out[..., 3] = gamma * (p[..., 3] + beta * p[..., 2])
    return out


@dataclass(frozen=True)
class FourBodyPhaseSpace:
    """Events from :math:`u \\in [0, 1]^5` for a pairing ``((a, b), (c, d))``."""

    masses: Sequence[float]
    parent: float
    pairing: tuple[tuple[int, int], tuple[int, int]] = PAIRINGS[0]

    def _ranges(self) -> tuple[float, float, float]:
        m = np.asarray(self.masses)
        (a, b), (c, d) = self.pairing
        lo1, lo2 = m[a] + m[b], m[c] + m[d]
        return lo1, lo2, self.parent - lo1 - lo2

    def build(self, u: np.ndarray) -> np.ndarray:
        """Events ``(N, 4, 4)`` from ``u`` of shape ``(N, 5)``."""
        u = np.atleast_2d(u)
        m, big_m = np.asarray(self.masses), self.parent
        (a, b), (c, d) = self.pairing
        lo1, lo2, span = self._ranges()
        m12 = lo1 + u[:, 0] * span
        m34 = lo2 + u[:, 1] * (big_m - m12 - lo2)
        cos_a, cos_c, phi = 2 * u[:, 2] - 1, 2 * u[:, 3] - 1, 2 * np.pi * u[:, 4]
        sin_a, sin_c = np.sqrt(1 - cos_a**2), np.sqrt(1 - cos_c**2)
        qa, qc = _momentum(m12, m[a], m[b]), _momentum(m34, m[c], m[d])
        zero = np.zeros_like(qa)
        pa = np.stack([qa * sin_a, zero, qa * cos_a, np.hypot(qa, m[a])], -1)
        pb = np.stack([-pa[:, 0], zero, -pa[:, 2], np.hypot(qa, m[b])], -1)
        pc = np.stack(
            [
                qc * sin_c * np.cos(phi),
                qc * sin_c * np.sin(phi),
                qc * cos_c,
                np.hypot(qc, m[c]),
            ],
            -1,
        )
        pd = np.stack([-pc[:, 0], -pc[:, 1], -pc[:, 2], np.hypot(qc, m[d])], -1)
        q = _momentum(np.full_like(m12, big_m), m12, m34)
        beta12, beta34 = q / np.hypot(q, m12), -q / np.hypot(q, m34)
        events = np.zeros((len(u), 4, 4))
        events[:, a], events[:, b] = _boost_z(pa, beta12), _boost_z(pb, beta12)
        events[:, c], events[:, d] = _boost_z(pc, beta34), _boost_z(pd, beta34)
        return events

    def invert(self, events: np.ndarray) -> np.ndarray:
        """``u`` of shape ``(N, 5)`` of each event."""
        (a, b), (c, d) = self.pairing
        lo1, lo2, span = self._ranges()
        out = np.empty((len(events), 5))
        for k, event in enumerate(events):
            p12 = event[a, :3] + event[b, :3]
            z = p12 / np.linalg.norm(p12)
            t = event[a, :3] - z * np.dot(event[a, :3], z)
            x = t / np.linalg.norm(t)
            rotation = np.stack([x, np.cross(z, x), z])
            r = event.copy()
            r[:, :3] = event[:, :3] @ rotation.T
            pair12, pair34 = r[a] + r[b], r[c] + r[d]
            m12, m34 = _mass(pair12), _mass(pair34)
            pa = _boost_z(r[a], -pair12[2] / pair12[3])
            pc = _boost_z(r[c], -pair34[2] / pair34[3])
            out[k] = [
                (m12 - lo1) / span,
                (m34 - lo2) / (self.parent - m12 - lo2),
                (pa[2] / np.linalg.norm(pa[:3]) + 1) / 2,
                (pc[2] / np.linalg.norm(pc[:3]) + 1) / 2,
                (np.arctan2(pc[1], pc[0]) % (2 * np.pi)) / (2 * np.pi),
            ]
        return out


def weights(model: AmplitudeModel, domain, events: np.ndarray) -> np.ndarray:
    """:math:`|A_f|^2/r` of ``events`` for the proposal ``domain``."""
    amplitude = model.component_amplitudes(events) @ model.couplings
    return np.abs(amplitude) ** 2 / domain.density_ratio(to_sample(events))


def maximise(
    model: AmplitudeModel, domain, space: FourBodyPhaseSpace, u0: np.ndarray
) -> tuple[float, np.ndarray]:
    """Local maximum of :math:`|A_f|^2/r` from ``u0`` (Nelder-Mead in :math:`[0, 1]^5`)."""

    def negative(u: np.ndarray) -> float:
        return -weights(model, domain, space.build(np.clip(u, 0, 1)))[0]

    result = minimize(
        negative,
        u0,
        method="Nelder-Mead",
        bounds=[(0, 1)] * 5,
        options={"xatol": 1e-7, "fatol": 1e-9, "maxiter": 4000},
    )
    return -float(result.fun), np.clip(result.x, 0, 1)
