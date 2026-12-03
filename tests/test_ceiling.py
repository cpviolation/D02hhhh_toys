"""Phase 13: the four-body parametrisation and the supremum of |A|^2/r (C24)."""

import numpy as np
import pytest

from d02hhhh_toys.ceiling import PAIRINGS, FourBodyPhaseSpace, maximise, weights
from d02hhhh_toys.proposal import phase_space_proposal

MASSES = (0.493677, 0.493677, 0.13957018, 0.13957018)  # (K+, K-, pi+, pi-)
PARENT = 1.86484
#: C24: sampler_maximum for kstar_fraction 0.2 and the default couplings
CEILING = 3.5
#: supremum found by scripts/ceiling_search.py (4e8 candidates, 600 local searches)
SUPREMUM = 3.258474
#: where it is, pairing (K+K-)(pi+pi-): both helicity angles at the edge (collinear)
U_BEST = np.array([0.0785035136, 0.8003637122, 0.0, 1.0, 0.5])


def invariant_masses(events):
    out = []
    for i in range(4):
        for j in range(i + 1, 4):
            p = events[:, i] + events[:, j]
            out.append(np.sqrt(p[:, 3] ** 2 - np.sum(p[:, :3] ** 2, axis=1)))
    return np.stack(out, axis=1)


@pytest.mark.parametrize("pairing", PAIRINGS)
def test_build_gives_physical_events(pairing):
    """Built events are on shell, at rest, with energy M, and invert() returns u."""
    space = FourBodyPhaseSpace(MASSES, PARENT, pairing)
    u = np.random.default_rng(1).uniform(0.001, 0.999, size=(500, 5))
    events = space.build(u)
    mass = np.sqrt(events[..., 3] ** 2 - np.sum(events[..., :3] ** 2, axis=-1))
    np.testing.assert_allclose(mass, np.broadcast_to(MASSES, mass.shape), atol=1e-12)
    np.testing.assert_allclose(events.sum(axis=1)[:, :3], 0, atol=1e-12)
    np.testing.assert_allclose(events.sum(axis=1)[:, 3], PARENT, atol=1e-12)
    np.testing.assert_allclose(space.invert(events), u, atol=1e-9)


def test_pairings_agree_up_to_rotation():
    """An event re-expressed in another pairing has the same invariants and triple product."""
    events = FourBodyPhaseSpace(MASSES, PARENT).build(
        np.random.default_rng(2).uniform(0.001, 0.999, size=(200, 5))
    )
    for pairing in PAIRINGS[1:]:
        space = FourBodyPhaseSpace(MASSES, PARENT, pairing)
        again = space.build(space.invert(events))
        np.testing.assert_allclose(
            invariant_masses(again), invariant_masses(events), atol=1e-10
        )
        triple = [
            np.einsum("ni,ni->n", e[:, 0, :3], np.cross(e[:, 1, :3], e[:, 2, :3]))
            for e in (events, again)
        ]
        np.testing.assert_allclose(triple[0], triple[1], atol=1e-10)


@pytest.mark.slow
def test_supremum_is_below_the_ceiling(full_model):
    """The supremum of |A|^2/r is a local maximum, 3.2585, below the ceiling of C24."""
    domain = phase_space_proposal(full_model.model, 0.2)
    space = FourBodyPhaseSpace(MASSES, PARENT)
    w_best = weights(full_model, domain, space.build(U_BEST))[0]
    assert w_best == pytest.approx(SUPREMUM, rel=1e-5)
    assert w_best < CEILING
    # every nearby point is lower
    steps = np.random.default_rng(3).normal(scale=0.01, size=(200, 5))
    nearby = np.clip(U_BEST + steps, 0, 1)
    assert np.all(weights(full_model, domain, space.build(nearby)) <= w_best + 1e-9)
    # a local search from a nearby point comes back to it
    value, _ = maximise(full_model, domain, space, nearby[0])
    assert value == pytest.approx(SUPREMUM, rel=1e-6)
