r"""Toy generation of tagged :math:`D^0` and :math:`\bar{D}^0` decays with mixing.

Two steps:

1. :class:`AmplitudeSampler` draws events from :math:`|A_f(p)|^2` without mixing. The
   candidates come from :func:`.proposal.phase_space_proposal`, which is phase space
   times a known density ratio :math:`r(p)` peaked at the :math:`\phi`, :math:`\rho`,
   :math:`\omega` and, with ``kstar_fraction`` > 0, the :math:`K^*(892)^0`. They are accepted with probability
   :math:`|A_f|^2 / (r M)`, where the maximum :math:`M` is estimated once on a large
   sample and multiplied by a safety factor. An event above :math:`M` raises
   :class:`MaximumExceededError`; the maximum is never raised silently.

2. :class:`MixingGenerator` uses the proposal

   .. math::

       q(\tau, p) \propto \tfrac{1}{2}\left(|A_f(p)|^2 + |\bar{A}_f(p)|^2\right) e^{-\tau},
       \qquad \tau_\mathrm{min} \le \tau < \tau_\mathrm{max}.

   Half of the candidates are :math:`|A_f|^2` events. The other half are the CP
   conjugates of :math:`|A_f|^2` events, which are distributed as :math:`|\bar{A}_f|^2`
   because :math:`\bar{A}_f(p) = A_f(\bar{p})` and CP conjugation preserves phase space.
   Each candidate is accepted with probability :math:`|R_\mathrm{tag}|^2 / (c\,q)`.
   Cauchy-Schwarz gives the bound

   .. math::

       \frac{|R_\mathrm{tag}|^2}{\tfrac{1}{2}(|A_f|^2 + |\bar{A}_f|^2)}
       \le 2\left(|\cosh(w\tau/2)|^2 + |\sinh(w\tau/2)/w|^2 |z_{CP} \pm \Delta z|^2\right),

   so :math:`c` is the maximum of the right-hand side on :math:`[0, \tau_\mathrm{max})`.
   It is exact, not estimated, and close to 2, which makes the efficiency about 50%.

3. An optional acceptance (:class:`.acceptance.LHCbAcceptance`) is applied to each
   candidate after its kinematics, CP-conjugation choice and decay time are drawn, and
   before its amplitudes are evaluated. The accept-reject steps are independent factors
   of the target density, so their order does not matter, and this order needs about
   :math:`1/\varepsilon` times fewer amplitude evaluations.

:math:`D^0` and :math:`\bar{D}^0` samples are generated independently, each with its
own seed.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
from tensorwaves.data.rng import NumpyUniformRNG

from d02hhhh_toys.model import cp_conjugate, from_sample
from d02hhhh_toys.proposal import phase_space_proposal
from d02hhhh_toys.timeevolution import (
    D0,
    D0BAR,
    MixingParameters,
    rate,
    time_functions,
    truncated_exponential,
)

if TYPE_CHECKING:
    from d02hhhh_toys.acceptance import LHCbAcceptance
    from d02hhhh_toys.model import AmplitudeModel


class MaximumExceededError(RuntimeError):
    """An event's weight is above the accept-reject maximum."""


def _seeds(seed: int | np.random.SeedSequence, n: int) -> list[int]:
    """``n`` integer seeds derived from ``seed``, without changing its state.

    ``SeedSequence.spawn`` advances a counter, so spawning twice from the same object
    gives different children; the children are built here from the entropy and the
    spawn key instead, so that the same ``seed`` always gives the same numbers.
    """
    sequence = (
        seed
        if isinstance(seed, np.random.SeedSequence)
        else np.random.SeedSequence(seed)
    )
    children = [
        np.random.SeedSequence(
            sequence.entropy,
            spawn_key=(*sequence.spawn_key, i),
            pool_size=sequence.pool_size,
        )
        for i in range(n)
    ]
    return [int(s.generate_state(1)[0]) for s in children]


@dataclass
class AmplitudeSample:
    r"""Events with :math:`A_k(p)` and :math:`A_k(\bar{p})` of each event (``(N, K)`` each)."""

    events: np.ndarray
    components: np.ndarray
    conjugates: np.ndarray

    def __len__(self) -> int:
        return len(self.events)

    def conjugated(self) -> AmplitudeSample:
        r"""The CP-conjugate events, :math:`p \to \bar{p}`, whose components are swapped."""
        return AmplitudeSample(
            cp_conjugate(self.events), self.conjugates, self.components
        )

    def select(self, mask: np.ndarray) -> AmplitudeSample:
        return AmplitudeSample(
            self.events[mask], self.components[mask], self.conjugates[mask]
        )

    @staticmethod
    def concatenate(samples: list[AmplitudeSample]) -> AmplitudeSample:
        return AmplitudeSample(
            np.concatenate([s.events for s in samples]),
            np.concatenate([s.components for s in samples]),
            np.concatenate([s.conjugates for s in samples]),
        )


class AmplitudeSampler:
    r"""Unweighted events from :math:`|A_f|^2` (no mixing), with their component amplitudes.

    Args:
        model: The amplitude adapter.

        safety: Factor applied to the estimated maximum of :math:`|A_f|^2 / r`.

        estimate_size: Number of candidates used to estimate the maximum.

        maximum: A fixed maximum, used instead of ``safety`` times the estimate. Use it
            when the generation draws far more candidates than the estimate sample,
            so that its tail goes further.

        seed: Seed of the estimate.

        bunch_size: Number of candidates evaluated at a time.

        peak_fractions: Fractions of the :math:`\phi`, :math:`\rho`, :math:`\omega` peaks
            of the candidate generator.

        kstar_fraction: Fraction of the candidates from the :math:`K^*(892)^0`-peaked
            generator (:func:`.proposal.phase_space_proposal`). It does not change the
            efficiency at a given ``maximum`` (the mean of :math:`|A_f|^2/r` is the
            phase-space integral of :math:`|A_f|^2` for any :math:`r`), but it shortens
            the tail of the weights, so that a lower ``maximum`` is safe.
    """

    def __init__(
        self,
        model: AmplitudeModel,
        *,
        safety: float = 1.2,
        estimate_size: int = 500_000,
        seed: int = 12345,
        bunch_size: int = 200_000,
        peak_fractions: tuple[float, float, float] = (0.2, 0.2, 0.1),
        maximum: float | None = None,
        kstar_fraction: float = 0.0,
    ) -> None:
        self.model = model
        self.kstar_fraction = float(kstar_fraction)
        self.domain = phase_space_proposal(
            model.model, self.kstar_fraction, peak_fractions
        )
        self.bunch_size = int(bunch_size)
        self.safety = float(safety)
        _, weights, _ = self._candidates(estimate_size, NumpyUniformRNG(seed=seed))
        self.estimated_maximum = float(weights.max())
        if maximum is None:
            self.maximum = self.safety * self.estimated_maximum
        elif maximum < self.estimated_maximum:
            msg = f"The maximum {maximum} is below the estimated {self.estimated_maximum:.4g}"
            raise ValueError(msg)
        else:
            self.maximum = float(maximum)
        self.estimated_efficiency = float(weights.mean() / self.maximum)

    def _candidates(
        self, size: int, rng: NumpyUniformRNG
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Candidate events, their components and their weights :math:`|A_f|^2/r`."""
        sample = self.domain.generate(size, rng)
        events = from_sample(sample)
        components = self.model.component_amplitudes(events)
        amplitude = components @ self.model.couplings
        weights = np.abs(amplitude) ** 2 / self.domain.density_ratio(sample)
        return events, weights, components

    def check(self, weights: np.ndarray) -> None:
        """Raise :class:`MaximumExceededError` if a weight is above the maximum."""
        if len(weights) and weights.max() > self.maximum:
            msg = (
                f"|A|^2/r = {weights.max():.4g} exceeds the maximum {self.maximum:.4g}"
                f" (estimate {self.estimated_maximum:.4g}): increase the maximum, the"
                " safety factor or the estimate sample"
            )
            raise MaximumExceededError(msg)

    def generate(
        self, size: int, seed: int | np.random.SeedSequence
    ) -> AmplitudeSample:
        rng = NumpyUniformRNG(seed=_seeds(seed, 1)[0])
        accepted: list[AmplitudeSample] = []
        count = 0
        while count < size:
            events, weights, components = self._candidates(self.bunch_size, rng)
            self.check(weights)
            keep = rng(size=len(weights), max_value=self.maximum) < weights
            if keep.any():
                conjugates = self.model.conjugate_components(
                    events[keep], components[keep]
                )
                accepted.append(
                    AmplitudeSample(events[keep], components[keep], conjugates)
                )
                count += int(keep.sum())
        return AmplitudeSample.concatenate(accepted).select(slice(0, size))


@dataclass
class ToySample:
    r"""A tagged toy sample: events, decay times :math:`\tau = \Gamma t`, and amplitudes.

    ``amplitude`` and ``amplitude_bar`` are :math:`A_f(p)` and :math:`\bar{A}_f(p)` with
    the couplings of the generation. ``components`` (:math:`A_k(p)`, :math:`A_k(\bar{p})`)
    are kept only on request, because they take :math:`2K` complex numbers per event.
    """

    tag: int
    events: np.ndarray
    tau: np.ndarray
    amplitude: np.ndarray
    amplitude_bar: np.ndarray
    components: tuple[np.ndarray, np.ndarray] | None = field(default=None, repr=False)
    lab: np.ndarray | None = field(default=None, repr=False)  # (N, 4, 4) lab momenta
    #: with a measured-time window (secondaries, C28): ``tau`` is the decay time measured
    #: from the PV, ``tau_true`` the D0's own, which drives the mixing
    tau_true: np.ndarray | None = field(default=None, repr=False)
    d0_ipchi2: np.ndarray | None = field(default=None, repr=False)

    def __len__(self) -> int:
        return len(self.tau)


class MixingGenerator:
    r"""Tagged toys from the exact time-dependent rate, via the proposal of the module docstring.

    Args:
        sampler: The :math:`|A_f|^2` sampler.

        parameters: True mixing parameters.

        tau_max: Upper limit of the generated decay times, in units of the lifetime.

        tau_min: Lower limit of the generated decay times. Generating only inside the
            selection window is the same as generating everything and cutting, because
            the time dependence enters only through the accept-reject weights.

        keep_lab: Keep the laboratory four-momenta that the acceptance drew for each
            event (``ToySample.lab``), for the momentum resolution. The events are the
            same either way.

        measured_window: Cut ``[min, max)`` on the decay time measured from the primary
            vertex (:meth:`.LHCbAcceptance.accept` with ``details``), for secondary
            :math:`D^0` (C28). The true decay times are then generated in
            ``[tau_min, tau_max)``, and the samples carry both (``ToySample.tau`` is the
            measured one) and the :math:`D^0` IPχ².
        measured_weight: With a ``measured_window``, keep each event with this
            probability (a vectorised function of the measured decay time, in [0, 1]),
            which shapes the measured-time distribution.
    """

    def __init__(
        self,
        sampler: AmplitudeSampler,
        parameters: MixingParameters,
        *,
        tau_max: float = 20.0,
        tau_min: float = 0.0,
        keep_lab: bool = False,
        measured_window: tuple[float, float] | None = None,
        measured_weight: Callable[[np.ndarray], np.ndarray] | None = None,
    ) -> None:
        self.keep_lab = keep_lab
        self.measured_window = measured_window
        if measured_weight is not None and measured_window is None:
            msg = "measured_weight needs a measured_window"
            raise ValueError(msg)
        self.measured_weight = measured_weight
        self.sampler = sampler
        self.parameters = parameters
        self.tau_max = float(tau_max)
        self.tau_min = float(tau_min)
        self.bound = {tag: self._bound(tag) for tag in (D0, D0BAR)}

    def _bound(self, tag: int) -> float:
        z, dz = self.parameters.z_cp, self.parameters.delta_z
        grid = np.linspace(self.tau_min, self.tau_max, 2001)
        cosh, sinhc = time_functions(grid, z, dz)
        mixed = abs(z + dz) if tag == D0 else abs(z - dz)
        return float(np.max(2 * (np.abs(cosh) ** 2 + (np.abs(sinhc) * mixed) ** 2)))

    def _decay_times(self, size: int, rng: np.random.Generator) -> np.ndarray:
        """:math:`e^{-\\tau}` truncated to :math:`[\\tau_\\mathrm{min}, \\tau_\\mathrm{max})`."""
        return truncated_exponential(size, self.tau_min, self.tau_max, rng)

    def _propose(
        self,
        n: int,
        rng_domain: NumpyUniformRNG,
        rng: np.random.Generator,
        acceptance: LHCbAcceptance | None = None,
    ) -> tuple[AmplitudeSample, np.ndarray, np.ndarray | None, dict[str, np.ndarray]]:
        """Proposal events from ``n`` phase-space candidates (fewer are returned), with their decay times, lab momenta (``None`` unless ``keep_lab``) and, with a ``measured_window``, the measured decay times and D0 IPχ² (``extra``).

        Half of the candidates are CP-conjugated, all get a decay time from
        :math:`e^{-\\tau}`, the ``acceptance`` (if any) is applied to the final events,
        and only then are the amplitudes evaluated, for the accept-reject on
        :math:`|A_f(p)|^2/r(p)`. The accept-reject steps are independent factors of the
        target density, so their order does not matter; this one evaluates the
        amplitudes only for accepted events.
        """
        sampler = self.sampler
        sample = sampler.domain.generate(n, rng_domain)
        p = from_sample(sample)
        r = sampler.domain.density_ratio(sample)
        conjugate = rng.uniform(size=n) < 0.5
        tau = self._decay_times(n, rng)
        q = np.where(conjugate[:, None, None], cp_conjugate(p), p)
        lab = None
        extra: dict[str, np.ndarray] = {}
        if acceptance is not None and self.measured_window is not None:
            accepted = acceptance.accept(q, tau, rng, details=True)
            low, high = self.measured_window
            inside = (accepted.tau_measured >= low) & (accepted.tau_measured < high)
            if self.measured_weight is not None:
                weight = self.measured_weight(accepted.tau_measured)
                inside &= rng.uniform(size=len(inside)) < weight
            keep = np.flatnonzero(accepted.passed)[inside]
            if self.keep_lab:
                lab = accepted.lab[inside]
            extra["tau_measured"] = accepted.tau_measured[inside]
            if accepted.d0_ipchi2 is not None:
                extra["d0_ipchi2"] = accepted.d0_ipchi2[inside]
            p, r, conjugate, tau, q = (
                p[keep],
                r[keep],
                conjugate[keep],
                tau[keep],
                q[keep],
            )
        elif acceptance is not None:
            if self.keep_lab:
                keep, lab = acceptance.accept(q, tau, rng, return_lab=True)
            else:
                keep = acceptance.accept(q, tau, rng)
            p, r, conjugate, tau, q = (
                p[keep],
                r[keep],
                conjugate[keep],
                tau[keep],
                q[keep],
            )
        components = sampler.model.component_amplitudes(p)
        weights = np.abs(components @ sampler.model.couplings) ** 2 / r
        sampler.check(weights)
        keep = rng.uniform(size=len(weights)) * sampler.maximum < weights
        if lab is not None:
            lab = lab[keep]
        extra = {k: v[keep] for k, v in extra.items()}
        p, components, conjugate, tau, q = (
            p[keep],
            components[keep],
            conjugate[keep],
            tau[keep],
            q[keep],
        )
        conjugates = sampler.model.conjugate_components(p, components)
        # at q = pbar the roles of A_k(p) and A_k(pbar) are swapped
        flip = conjugate[:, None]
        return (
            AmplitudeSample(
                q,
                np.where(flip, conjugates, components),
                np.where(flip, components, conjugates),
            ),
            tau,
            lab,
            extra,
        )

    def _amplitudes(self, sample: AmplitudeSample) -> tuple[np.ndarray, np.ndarray]:
        couplings = self.sampler.model.couplings
        return sample.components @ couplings, sample.conjugates @ couplings

    def _toy(
        self,
        tag: int,
        sample: AmplitudeSample,
        tau: np.ndarray,
        keep_components: bool,
        lab: np.ndarray | None = None,
        extra: dict[str, np.ndarray] | None = None,
    ) -> ToySample:
        a, a_bar = self._amplitudes(sample)
        extra = extra or {}
        measured = extra.get("tau_measured")
        return ToySample(
            tag=tag,
            events=sample.events,
            tau=tau if measured is None else measured,
            tau_true=None if measured is None else tau,
            d0_ipchi2=extra.get("d0_ipchi2"),
            amplitude=a,
            amplitude_bar=a_bar,
            components=(sample.components, sample.conjugates)
            if keep_components
            else None,
            lab=lab,
        )

    def _rngs(
        self, seed: int | np.random.SeedSequence
    ) -> tuple[NumpyUniformRNG, np.random.Generator]:
        seed_domain, seed_rng = _seeds(seed, 2)
        return NumpyUniformRNG(seed=seed_domain), np.random.default_rng(seed_rng)

    def proposal(
        self,
        size: int,
        seed: int | np.random.SeedSequence,
        *,
        acceptance: LHCbAcceptance | None = None,
        keep_components: bool = False,
    ) -> ToySample:
        r"""``size`` events of the proposal :math:`q` (times the ``acceptance``), without the mixing accept-reject (``tag = 0``).

        With weights :math:`2/(|A_f|^2 + |\bar{A}_f|^2)` they are a normalisation sample of
        either tag (:func:`.normalisation.normalisation_sample`).
        """
        rng_domain, rng = self._rngs(seed)
        parts: list[tuple[AmplitudeSample, np.ndarray]] = []
        count = 0
        while count < size:
            sample, tau, _, _ = self._propose(
                self.sampler.bunch_size, rng_domain, rng, acceptance
            )
            parts.append((sample, tau))
            count += len(tau)
        sample = AmplitudeSample.concatenate([s for s, _ in parts]).select(
            slice(0, size)
        )
        tau = np.concatenate([t for _, t in parts])[:size]
        return self._toy(0, sample, tau, keep_components)

    def generate(
        self,
        tag: int,
        size: int,
        seed: int | np.random.SeedSequence,
        *,
        acceptance: LHCbAcceptance | None = None,
        keep_components: bool = False,
    ) -> ToySample:
        """``size`` events of initial flavour ``tag`` (``+1`` for D0, ``-1`` for D0bar), after the ``acceptance`` if given."""
        if tag not in (D0, D0BAR):
            msg = f"tag must be {D0} or {D0BAR}, got {tag}"
            raise ValueError(msg)
        rng_domain, rng = self._rngs(seed)
        bound = self.bound[tag]
        accepted: list[tuple[AmplitudeSample, np.ndarray, np.ndarray | None]] = []
        extras: list[dict[str, np.ndarray]] = []
        count = 0
        while count < size:
            candidates, tau, lab, extra = self._propose(
                self.sampler.bunch_size, rng_domain, rng, acceptance
            )
            a, a_bar = self._amplitudes(candidates)
            proposal = (np.abs(a) ** 2 + np.abs(a_bar) ** 2) / 2
            ratio = (
                rate(tau, a, a_bar, self.parameters, tag, relative_to_decay=True)
                / proposal
            )
            if len(ratio) and ratio.max() > bound * (1 + 1e-9):
                msg = f"Mixing weight {ratio.max():.6g} above its analytic bound {bound:.6g}"
                raise MaximumExceededError(msg)
            keep = rng.uniform(size=len(ratio)) * bound < ratio
            accepted.append(
                (candidates.select(keep), tau[keep], None if lab is None else lab[keep])
            )
            extras.append({k: v[keep] for k, v in extra.items()})
            count += int(keep.sum())
        sample = AmplitudeSample.concatenate([s for s, _, _ in accepted]).select(
            slice(0, size)
        )
        tau = np.concatenate([t for _, t, _ in accepted])[:size]
        lab = (
            np.concatenate([x for _, _, x in accepted])[:size]
            if accepted and accepted[0][2] is not None
            else None
        )
        extra = {k: np.concatenate([e[k] for e in extras])[:size] for k in extras[0]}
        return self._toy(tag, sample, tau, keep_components, lab, extra)
