r"""Normalisation samples for the likelihood of :mod:`.fit`.

A normalisation sample is distributed as :math:`g(p)\, e^{-\tau}\, \varepsilon(\tau, p)`
on :math:`\tau_\min \le \tau < \tau_\max`, where :math:`\varepsilon` is the analyst's model of
the acceptance, applied by accept-reject. Each event carries a weight
:math:`w \propto 1/g(p)`, so that :math:`\sum_j w_j |R(\tau_j, p_j)|^2 / \sum_j w_j`
estimates the normalisation integral up to a constant factor. Three densities are
available:

``"peaked"`` (default)
    The peaked phase space of :func:`.proposal.phase_space_proposal` (:math:`\phi`,
    :math:`\rho`, :math:`\omega`, and :math:`K^*(892)^0` with ``kstar_fraction`` > 0),
    :math:`g = r(p)`, with :math:`w = 1/r`. The acceptance is applied before any
    amplitude is evaluated.

``"flat"``
    Flat phase space, :math:`w = 1`, as in the original plan.

``"proposal"``
    The generation proposal :math:`\tfrac{1}{2}(|A_f|^2 + |\bar{A}_f|^2)`, with
    :math:`w = 2/(|A_f|^2 + |\bar{A}_f|^2)`. Its weights vary least, but each event costs
    an accept-reject on :math:`|A_f|^2/r`.

On the full model, the variance per event of the mixing-dependent terms of the
normalisation is about 0.5–0.7 (peaked), 0.9–2.3 (flat) and 0.2–0.3 (proposal), while
the proposal needs about 40 amplitude evaluations per event against 1 for the others
(``docs/notes/normalisation.md``).

The same sample serves both tags: neither the proposal nor the emulated acceptance
depends on the flavour, and the likelihood normalises each tag separately.

:func:`normalisation_moments` accumulates the decay-time moments of
:mod:`.moments` bunch by bunch, so that a large sample is never held in memory. It
sees the same events as :func:`normalisation_sample` with the same arguments.
:func:`shared_normalisation_moments` does the same for several acceptance models at
once: the candidates are generated once, and the amplitudes are evaluated once for the
union of the accepted events.

**Momentum resolution** (:mod:`.resolution`, C23): a model listed in ``smearing`` gets its
accepted events reconstructed, and its amplitudes evaluated at the reconstructed points;
the weight and the decay time stay those of the true point, as for fully simulated
events. The draws are shared by all smeared models of a bunch, and come from their own
seed, so the other models are unchanged.

**Decay-time resolution** (C27, B1): a model listed in ``time_smearing`` with a
resolution :math:`\sigma_t` is reconstructed in decay time like the data: the acceptance
acts on the true :math:`\tau`, the window and the moments on the measured decay time
:math:`\tau + \sigma_t z`, as the data term evaluates the rate there. The true decay
times are then drawn in the wider ``draw_window`` for all models of the bunch (the others
keep their true :math:`\tau` in the window), and the draws :math:`z` are shared by all
smeared models, so all models keep common random numbers. With ``clock_shift`` (C30)
their moments are taken at :math:`\tau + \sigma_t z - \sigma_t^2`, where the data term
then evaluates the mixing terms (:func:`.study.measured_data`): for
:math:`\tau \gg \sigma_t` the convolution turns each :math:`e^{-a\tau}` of the rate into
:math:`e^{-a\tau + a^2\sigma_t^2/2}`, i.e. the mixing terms at :math:`\tau - \sigma_t^2`
up to a constant factor. The window still cuts the measured decay time.
"""

from __future__ import annotations

import dataclasses
import functools
from typing import TYPE_CHECKING

import numpy as np
from aman_examples import d02kkpipi
from tensorwaves.data.rng import NumpyUniformRNG

from d02hhhh_toys.fit import RateSample
from d02hhhh_toys.generate import MixingGenerator, _seeds
from d02hhhh_toys.model import from_sample
from d02hhhh_toys.moments import ORDER, NormMoments
from d02hhhh_toys.proposal import phase_space_proposal
from d02hhhh_toys.timeevolution import truncated_exponential

if TYPE_CHECKING:
    from collections.abc import Hashable, Iterator, Mapping

    from d02hhhh_toys.acceptance import LHCbAcceptance
    from d02hhhh_toys.model import AmplitudeModel
    from d02hhhh_toys.resolution import MomentumResolution

METHODS = ("peaked", "flat", "proposal")


def normalisation_sample(
    model: AmplitudeModel,
    size: int,
    seed: int | np.random.SeedSequence,
    *,
    acceptance: LHCbAcceptance | None = None,
    method: str = "peaked",
    generator: MixingGenerator | None = None,
    tau_max: float = 20.0,
    tau_min: float = 0.0,
    kstar_fraction: float = 0.0,
    bunch_size: int = 200_000,
    keep_components: bool = False,
) -> RateSample:
    """``size`` weighted events for the normalisation, after the ``acceptance`` (if any).

    Args:
        model: The amplitude adapter; its couplings give :math:`A_f`, :math:`\\bar{A}_f`.

        size: Number of events after the acceptance.

        seed: Seed of the sample.

        acceptance: The analyst's model of the acceptance (None: no acceptance).

        method: ``"peaked"``, ``"flat"`` or ``"proposal"`` (module docstring).

        generator: For ``"proposal"``, the generator whose proposal is used (its
            ``tau_max`` is used instead of ``tau_max``).

        tau_max: Upper limit of the decay times; must match the generation.

        tau_min: Lower limit of the decay times; must match the generation.

        kstar_fraction: For ``"peaked"``, the fraction of candidates from the
            :math:`K^*(892)^0`-peaked generator.

        bunch_size: Phase-space candidates per iteration.

        keep_components: Also store :math:`A_k(p)`, :math:`A_k(\\bar{p})`, for fits with
            free couplings.
    """
    _check_method(method, generator)
    if method == "proposal":
        toy = generator.proposal(
            size, seed, acceptance=acceptance, keep_components=keep_components
        )
        return RateSample.from_toy(toy, proposal_weights=True)
    chunks = list(
        _peaked_or_flat_chunks(
            model,
            size,
            seed,
            acceptance,
            method,
            (tau_min, tau_max),
            kstar_fraction,
            bunch_size,
            keep_components,
        )
    )
    components = None
    if keep_components:
        components = tuple(
            np.concatenate([c.components[i] for c in chunks]) for i in (0, 1)
        )
    return RateSample(
        tau=np.concatenate([c.tau for c in chunks]),
        amplitude=np.concatenate([c.amplitude for c in chunks]),
        amplitude_bar=np.concatenate([c.amplitude_bar for c in chunks]),
        weight=np.concatenate([c.weight for c in chunks]),
        components=components,
    )


def _check_method(method: str, generator: MixingGenerator | None) -> None:
    if method not in METHODS:
        msg = f"Unknown normalisation method {method!r} (known: {METHODS})"
        raise ValueError(msg)
    if method == "proposal" and generator is None:
        msg = "The 'proposal' normalisation needs the MixingGenerator"
        raise ValueError(msg)


def _peaked_or_flat_chunks(
    model: AmplitudeModel,
    size: int,
    seed: int | np.random.SeedSequence,
    acceptance: LHCbAcceptance | None,
    method: str,
    window: tuple[float, float],
    kstar_fraction: float,
    bunch_size: int,
    keep_components: bool,
) -> Iterator[RateSample]:
    """The accepted events of each bunch, until ``size`` events (the last bunch is cut)."""
    for bunch in _shared_chunks(
        model,
        size,
        seed,
        {None: acceptance},
        method,
        window,
        kstar_fraction,
        bunch_size,
        keep_components,
        {},
    ):
        if None in bunch:
            yield bunch[None]


def _shared_chunks(
    model: AmplitudeModel,
    size: int,
    seed: int | np.random.SeedSequence,
    acceptances: Mapping[Hashable, LHCbAcceptance | None],
    method: str,
    window: tuple[float, float],
    kstar_fraction: float,
    bunch_size: int,
    keep_components: bool,
    smearing: Mapping[Hashable, MomentumResolution],
    time_smearing: Mapping[Hashable, float] | None = None,
    draw_window: tuple[float, float] | None = None,
) -> Iterator[dict[Hashable, RateSample]]:
    """Accepted events of each bunch for several acceptance models, until each has ``size`` events.

    All models see the same candidates, and the same random numbers in each bunch
    (common random numbers). The amplitudes are evaluated once per bunch, for the
    union of the events accepted by any model (models in ``smearing`` get their own
    amplitudes, at the reconstructed points). Models that are the same object share the
    acceptance decision. Models in ``time_smearing`` cut the measured decay time
    (module docstring); the true decay times are then drawn in ``draw_window``.
    """
    from d02hhhh_toys.resolution import reconstruct

    if method == "peaked":
        domain = phase_space_proposal(model.model, kstar_fraction)
    else:
        domain = d02kkpipi.phase_space_generator(model.model)
    seed_domain, seed_rng = _seeds(seed, 2)
    rng_domain, rng = NumpyUniformRNG(seed=seed_domain), np.random.default_rng(seed_rng)
    time_smearing = time_smearing or {}
    if time_smearing and draw_window is None:
        msg = "A decay-time resolution of the normalisation needs a draw_window"
        raise ValueError(msg)
    draw = draw_window if time_smearing else window
    counts = dict.fromkeys(acceptances, 0)
    while min(counts.values()) < size:
        sample = domain.generate(bunch_size, rng_domain)
        p = from_sample(sample)
        tau = truncated_exponential(bunch_size, *draw, rng)
        seed_acceptance = rng.integers(2**63)  # the same for every model
        windows = {}  # per model: events whose (measured) decay time is in the window
        measured_tau = {}  # per smeared model: the measured decay times
        if time_smearing:
            z = np.random.default_rng([seed_acceptance, 2]).standard_normal(bunch_size)
            for key in acceptances:
                measured = tau + time_smearing.get(key, 0.0) * z
                windows[key] = (measured >= window[0]) & (measured < window[1])
                if key in time_smearing:
                    measured_tau[key] = measured
        indices = {}
        labs = {}
        decisions: dict[int, tuple[np.ndarray, np.ndarray | None]] = {}
        for key, acceptance in acceptances.items():
            if counts[key] >= size:
                continue
            if acceptance is None:
                keep, lab = np.ones(bunch_size, dtype=bool), None
            else:
                if id(acceptance) not in decisions:
                    rng_acceptance = np.random.default_rng(seed_acceptance)
                    if smearing:
                        decisions[id(acceptance)] = acceptance.accept(
                            p, tau, rng_acceptance, return_lab=True
                        )
                    else:
                        decisions[id(acceptance)] = (
                            acceptance.accept(p, tau, rng_acceptance),
                            None,
                        )
                keep, lab = decisions[id(acceptance)]
            passed = keep
            if windows:
                keep = keep & windows[key]
            index = np.flatnonzero(keep)[: size - counts[key]]
            counts[key] += len(index)
            if len(index):
                indices[key] = index
                if key in smearing:
                    # lab holds the events that passed, in order
                    rows = np.searchsorted(np.flatnonzero(passed), index)
                    labs[key] = lab[rows]
        if not indices:
            continue
        w = (
            1 / domain.density_ratio(sample)
            if method == "peaked"
            else np.ones(bunch_size)
        )
        plain = [index for key, index in indices.items() if key not in smearing]
        if plain:
            union = functools.reduce(np.union1d, plain)
            components, conjugates = model.component_pair(p[union])
            amplitude = components @ model.couplings
            amplitude_bar = conjugates @ model.couplings
        if labs:
            draws = np.random.default_rng([seed_acceptance, 1]).standard_normal(
                (bunch_size, 4, 3)
            )
        bunch = {}
        for key, index in indices.items():
            if key in smearing:
                if labs[key] is None:
                    msg = "The momentum resolution needs an acceptance model"
                    raise ValueError(msg)
                events = reconstruct(labs[key], draws[index], smearing[key])
                comps, conjs = model.component_pair(events)
                bunch[key] = RateSample(
                    tau=measured_tau.get(key, tau)[index],
                    amplitude=comps @ model.couplings,
                    amplitude_bar=conjs @ model.couplings,
                    weight=w[index],
                    components=(comps, conjs) if keep_components else None,
                )
                continue
            at = np.searchsorted(union, index)
            bunch[key] = RateSample(
                tau=measured_tau.get(key, tau)[index],
                amplitude=amplitude[at],
                amplitude_bar=amplitude_bar[at],
                weight=w[index],
                components=(components[at], conjugates[at])
                if keep_components
                else None,
            )
        yield bunch


def shared_normalisation_moments(
    model: AmplitudeModel,
    size: int,
    seed: int | np.random.SeedSequence,
    acceptances: Mapping[Hashable, LHCbAcceptance | None],
    *,
    method: str = "peaked",
    tau_max: float = 20.0,
    tau_min: float = 0.0,
    kstar_fraction: float = 0.0,
    bunch_size: int = 200_000,
    order: int = ORDER,
    components: bool = False,
    smearing: Mapping[Hashable, MomentumResolution] | None = None,
    time_smearing: Mapping[Hashable, float] | None = None,
    draw_window: tuple[float, float] | None = None,
    clock_shift: bool = False,
) -> dict[Hashable, NormMoments]:
    r""":func:`normalisation_moments` for several acceptance models at once, sharing the candidates and the amplitudes.

    Each model gets exactly the moments of ``normalisation_moments(...,
    acceptance=acceptances[key])`` with the same arguments. The models in ``smearing``
    are reconstructed with that momentum resolution, those in ``time_smearing`` cut on
    the measured decay time, and with ``clock_shift`` have their moments at the
    measured decay time minus :math:`\sigma_t^2` (module docstring).
    """
    if method not in {"peaked", "flat"}:
        msg = f"Shared normalisation samples need 'peaked' or 'flat', not {method!r}"
        raise ValueError(msg)
    totals: dict[Hashable, NormMoments] = {}
    for bunch in _shared_chunks(
        model,
        size,
        seed,
        acceptances,
        method,
        (tau_min, tau_max),
        kstar_fraction,
        bunch_size,
        components,
        smearing or {},
        time_smearing,
        draw_window,
    ):
        for key, sample in bunch.items():
            if clock_shift and time_smearing and key in time_smearing:
                sample = dataclasses.replace(
                    sample, tau=sample.tau - time_smearing[key] ** 2
                )
            moments = NormMoments.from_sample(
                sample, order=order, components=components
            )
            totals[key] = totals[key] + moments if key in totals else moments
    return totals


def normalisation_moments(
    model: AmplitudeModel,
    size: int,
    seed: int | np.random.SeedSequence,
    *,
    acceptance: LHCbAcceptance | None = None,
    method: str = "peaked",
    generator: MixingGenerator | None = None,
    tau_max: float = 20.0,
    tau_min: float = 0.0,
    kstar_fraction: float = 0.0,
    bunch_size: int = 200_000,
    order: int = ORDER,
    components: bool = False,
) -> NormMoments:
    """The moments (:class:`.moments.NormMoments`) of :func:`normalisation_sample`, accumulated bunch by bunch.

    With ``components``, the moments of the component amplitudes, for free couplings.
    """
    _check_method(method, generator)
    if method == "proposal":
        sample = normalisation_sample(
            model,
            size,
            seed,
            acceptance=acceptance,
            method=method,
            generator=generator,
            keep_components=components,
        )
        return NormMoments.from_sample(sample, order=order, components=components)
    return shared_normalisation_moments(
        model,
        size,
        seed,
        {None: acceptance},
        method=method,
        tau_max=tau_max,
        tau_min=tau_min,
        kstar_fraction=kstar_fraction,
        bunch_size=bunch_size,
        order=order,
        components=components,
    )[None]
