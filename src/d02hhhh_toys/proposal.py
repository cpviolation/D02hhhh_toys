r"""Phase-space proposals for the accept-reject on :math:`|A_f|^2/r` and for the normalisation.

``aman_examples.d02kkpipi.peaked_phase_space_generator`` pairs the daughters as
:math:`(K^+K^-)(\pi^+\pi^-)`, with peaks at the :math:`\phi`, :math:`\rho` and
:math:`\omega`. It has no :math:`K\pi` mass to put a :math:`K^*(892)` peak on.

:class:`MixturePhaseSpaceGenerator` mixes it with a second
``aman_examples.phasespace.PairPhaseSpaceGenerator``, paired as
:math:`(K^+\pi^-)(K^-\pi^+)`, with peaks at the :math:`K^*(892)^0` and
:math:`\bar{K}^*(892)^0` (:func:`phase_space_proposal`). Each component is phase space
times a density ratio :math:`r_i` with phase-space average 1, so the mixture is phase
space times :math:`r = \sum_i f_i r_i`, also of average 1. This holds whichever
component an event came from, so the weights :math:`|A_f|^2/r` stay exact.

With ``kstar_fraction = 0`` :func:`phase_space_proposal` returns the aman-examples
generator itself, so that older studies are reproduced exactly.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from aman_examples import d02kkpipi
from aman_examples.phasespace import PairPhaseSpaceGenerator

if TYPE_CHECKING:
    from collections.abc import Sequence

    from aman_examples.d02kkpipi import AmpGenModel
    from tensorwaves.interface import DataSample, RealNumberGenerator

# daughter indices in (K+, K-, pi+, pi-): K*(892)0 -> K+ pi-, K*(892)bar0 -> K- pi+
KSTAR_PAIRS = ((0, 3), (1, 2))


class MixturePhaseSpaceGenerator:
    """Phase space times :math:`\\sum_i f_i r_i`, from generators with known density ratios.

    Args:
        generators: Generators with ``generate(size, rng)`` and ``density_ratio(sample)``,
            each normalised to a phase-space average of 1.

        fractions: Their fractions :math:`f_i`, which must sum to 1.
    """

    def __init__(self, generators: Sequence, fractions: Sequence[float]) -> None:
        if len(generators) != len(fractions):
            msg = "One fraction per generator is needed"
            raise ValueError(msg)
        fractions = np.asarray(fractions, dtype=float)
        if np.any(fractions < 0) or not np.isclose(fractions.sum(), 1):
            msg = (
                f"The fractions {fractions.tolist()} must be non-negative and sum to 1"
            )
            raise ValueError(msg)
        self.generators = list(generators)
        self.fractions = fractions

    def generate(self, size: int, rng: RealNumberGenerator) -> DataSample:
        """``size`` events, drawn from the components in random order."""
        choice = np.searchsorted(
            np.cumsum(self.fractions), rng(size=size), side="right"
        )
        choice = np.minimum(choice, len(self.generators) - 1)
        counts = np.bincount(choice, minlength=len(self.generators))
        parts = [
            g.generate(int(n), rng)
            for g, n in zip(self.generators, counts, strict=True)
            if n > 0
        ]
        sample = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
        # the components come out in blocks: shuffle, so that any leading subset of
        # the events is a fair sample of the mixture
        order = np.argsort(rng(size=size), kind="stable")
        return {k: v[order] for k, v in sample.items()}

    def density_ratio(self, sample: DataSample) -> np.ndarray:
        """:math:`r = \\sum_i f_i r_i` per event, with phase-space average 1."""
        return sum(
            f * g.density_ratio(sample)
            for f, g in zip(self.fractions, self.generators, strict=True)
            if f > 0
        )


def kstar_phase_space_generator(
    model: AmpGenModel, fractions: tuple[float, float] = (0.4, 0.4)
) -> PairPhaseSpaceGenerator:
    r"""Phase space paired as :math:`(K^+\pi^-)(K^-\pi^+)`, peaked at the :math:`K^*(892)^0`."""
    masses = tuple(model.table[name]["mass"] for name in model.final_state)
    peaks = []
    for name, fraction in zip(("K*(892)0", "K*(892)bar0"), fractions, strict=True):
        peaks.append(
            ((model.table[name]["mass"], model.table[name]["width"], fraction),)
        )
    return PairPhaseSpaceGenerator(
        masses,
        model.table[model.head]["mass"],
        pairs=KSTAR_PAIRS,
        peaks=tuple(peaks),
    )


def phase_space_proposal(
    model: AmpGenModel,
    kstar_fraction: float = 0.0,
    peak_fractions: tuple[float, float, float] = (0.2, 0.2, 0.1),
    kstar_peak_fractions: tuple[float, float] = (0.4, 0.4),
):
    r"""The peaked phase space, with a fraction ``kstar_fraction`` from the :math:`K^*` generator.

    ``kstar_fraction = 0`` returns ``peaked_phase_space_generator`` unchanged.
    """
    peaked = d02kkpipi.peaked_phase_space_generator(model, peak_fractions)
    if kstar_fraction == 0:
        return peaked
    kstar = kstar_phase_space_generator(model, kstar_peak_fractions)
    return MixturePhaseSpaceGenerator(
        [peaked, kstar], [1 - kstar_fraction, kstar_fraction]
    )
