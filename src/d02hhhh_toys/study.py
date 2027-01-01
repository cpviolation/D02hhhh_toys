r"""Toy-study driver: generate each toy once, fit it with every scenario, summarise.

A **scenario** is the analyst's description of the acceptance, used to build the
normalisation sample. The data are always generated with the true acceptance. A
scenario has:

- a ``mode``, the assumption on the acceptance (:data:`MODES`):

  ================  ==============================================================
  ``full``          correct :math:`\varepsilon(\tau, p)`
  ``factorised``    :math:`\varepsilon_\mathrm{PS}(p)\,\varepsilon_t(\tau)`: the decay
                    times are permuted among the accepted normalisation events
  ``ignore_time``   :math:`\varepsilon_\mathrm{PS}(p)` only: new decay times from
                    :math:`e^{-\tau}` for the accepted events
  ``ignore_ps``     :math:`\varepsilon_t(\tau)` only: the accepted decay times, with
                    phase-space points drawn without acceptance
  ``none``          no acceptance
  ================  ==============================================================

- ``overrides`` of the analyst's acceptance model with respect to the truth, which
  mimic data/simulation differences (:meth:`.AcceptanceConfig.with_overrides`).
- a ``time_resolution`` :math:`\sigma_t` (in lifetimes) of the *data*: the fitted decay
  time is :math:`\tau_\mathrm{true} + \sigma_t z`, and the window
  :math:`[\tau_\min, \tau_\max)` is a cut on it. The fit never models the resolution
  (C22): the normalisation is the same as without it, so the shift is the bias of
  ignoring it. The draws :math:`z \sim N(0, 1)` are fixed per toy and event, so the
  scenarios differ only by :math:`\sigma_t`. When a scenario has a resolution, the true
  decay times are generated in :meth:`StudyConfig.generation_window`, wider by
  ``resolution_margin`` times the largest :math:`\sigma_t`.

- a ``momentum_resolution`` scale :math:`s` of the per-track momentum resolution of the
  *data* (C23; 0: none, 1: the study's ``momentum_resolution_model``), with or without
  the :math:`D^0` ``mass_constraint`` (:mod:`.resolution`). The amplitudes of the data
  are evaluated at the reconstructed points, and the fit does not convolve them with the
  resolution. With ``norm_resolution`` (the default) the normalisation sample is
  reconstructed in the same way, as fully simulated events would be; without it, it
  keeps the true kinematics. The draws are fixed per toy, track and event, and need the
  laboratory momenta, which the toys then store. Only ``mode: full``.

- **corrections** of the resolutions in the fit (C27), with the resolutions assumed
  scaled by ``correction_scale`` with respect to the true ones:

  - ``time_correction`` (B1): the normalisation sample is smeared in decay time like
    the data: acceptance at the true decay time, window and moments at the measured one
    (:mod:`.normalisation`). The data term needs no change: for
    :math:`\tau \gg \sigma_t` a Gaussian resolution multiplies each exponential of the
    rate by :math:`e^{a^2\sigma_t^2/2}`, a shift of the mixing clock by
    :math:`\sigma_t^2`. What it changes is the distribution of the measured decay
    times, through the acceptance, which only the normalisation can follow.
  - ``momentum_correction`` (B2): the data term uses the bilinears
    :math:`|A_f|^2, |\bar{A}_f|^2, A_f^*\bar{A}_f` averaged over ``correction_copies``
    new smearings of each reconstructed event (:func:`convolved_bilinears`), and the
    normalisation keeps the true kinematics.

  Two refinements (C30), both off by default so that the C27 studies are reproduced:
  ``clock_shift`` evaluates the mixing terms of the time-corrected scenarios at the
  measured decay time minus :math:`\sigma_t^2`, in the data and in the normalisation
  moments (the window still cuts the measured one); ``correction_jackknife`` keeps the
  averages over the two halves of the copies, and the data term removes the :math:`1/K`
  bias of the log of an average (:func:`.fit._jackknife_log_rate`).

- **secondary** :math:`D^0` from b-hadron decays (C28): with a ``secondary`` block in the
  study, each toy also has ``round(n_per_tag f/(1 - f))`` secondary decays per tag,
  ``f = secondary_fraction``, generated with
  :class:`.acceptance.SecondaryProduction` and cut on the decay time measured from the
  primary vertex. A scenario with ``secondaries`` adds them to its data;
  ``d0_ipchi2_max`` tightens the IPχ²(D⁰) cut of the data and of its normalisation.
  With ``secondary_profile: {offset: a, quadratic: b}`` the secondary fraction instead
  rises with the measured decay time, f(τ) = a + b τ² (C31): the secondaries are thinned
  in proportion to f/(1 - f), and each tag has ``round(sum of f/(1 - f))`` of them, summed
  over its prompt decays.

The scenario named ``closure`` must be ``full`` without overrides, resolution,
correction or secondaries.

**Common random numbers.** Every scenario's normalisation sample uses the same seed,
so the scenarios differ only by their acceptance model. The emulator draws its random
numbers per event and per batch, whatever passes. Each base sample (one per distinct
acceptance model, and one without acceptance) is generated once per study, in chunks
of ``norm_chunk`` events with one seed per chunk. In each chunk all base samples
share the phase-space candidates and the amplitude evaluations, and the chunks run in
parallel. The scenarios are derived from the base samples as decay-time
moments (:class:`.moments.NormMoments`), stored in ``norm/<scenario>.npz``. The
couplings are fixed, so :math:`A_f` and :math:`\bar{A}_f` replace the :math:`A_k`.

**Outputs** in the study directory:

- ``toys.jsonl``: one line per toy, with each scenario's fitted values, errors and
  status. A study is resumed by skipping the toys already there.
- ``summary.json``: the closure pulls (mean and width per parameter), and for each
  scenario the paired shift :math:`(v_s - v_\mathrm{closure})/\sigma_\mathrm{closure}`
  (mean ± error, toy by toy).

**Finite normalisation sample.** All toys share the normalisation samples, so their
finite size gives an offset common to all toys, of order
:math:`\sigma_\mathrm{stat}\sqrt{v N_\mathrm{data}/N_\mathrm{norm}}`. The factor
:math:`v` depends on the model, the acceptance and the parameter, and can be well above
1 (a 0.8 :math:`\sigma` offset of :math:`y_{CP}` was seen with
:math:`N_\mathrm{norm}/N_\mathrm{data} = 20`). It is therefore measured: each toy is
also fitted with each of ``norm_check_parts`` = :math:`K` disjoint parts of the
``closure`` normalisation sample (chunk index modulo :math:`K`). The shift of part :math:`k`, averaged over the toys,
:math:`m_k`, is one draw of the offset of a sample :math:`K` times smaller, so the
summary reports :math:`\sigma_\mathrm{norm} = \mathrm{sd}_k(m_k)/\sqrt{K}`, in units
of :math:`\sigma_\mathrm{stat}`: the expected size of the common offset of the closure.
The spread over toys of a difference between parts does *not* measure it, because the
offset is the same for every toy.
The paired shifts are much less affected, because the common random numbers make the
offsets of the scenarios nearly the same.
"""

from __future__ import annotations

import dataclasses
import functools
import json
import math
import multiprocessing
import operator
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from d02hhhh_toys.acceptance import (
    AcceptanceConfig,
    LHCbAcceptance,
    SecondaryProduction,
)
from d02hhhh_toys.fit import PARAMETERS, SCALE, MixingNLL, RateSample, fit
from d02hhhh_toys.generate import AmplitudeSampler, MixingGenerator, ToySample
from d02hhhh_toys.model import AmplitudeModel
from d02hhhh_toys.moments import ANALYTIC_ORDER, NormMoments, decay_time_moments
from d02hhhh_toys.normalisation import (
    normalisation_moments,
    shared_normalisation_moments,
)
from d02hhhh_toys.resolution import (
    MomentumResolution,
    reconstruct,
    reconstruct_lab,
    rest_frame,
)
from d02hhhh_toys.timeevolution import D0, D0BAR, MixingParameters

MODES = ("full", "factorised", "ignore_time", "ignore_ps", "none")
CLOSURE = "closure"
#: data key (Scenario.data_key) of the closure: no resolution
CLOSURE_DATA = (0.0, 0.0, True, 0.0, False, 0.0)


@dataclass
class Scenario:
    name: str
    mode: str = "full"
    overrides: dict[str, Any] = field(default_factory=dict)
    time_resolution: float = 0.0  # sigma_t of the data, in lifetimes; not in the fit
    momentum_resolution: float = 0.0  # scale of the study's momentum resolution (C23)
    mass_constraint: bool = True  # D0 mass constraint after the momentum smearing
    norm_resolution: bool = True  # reconstruct the normalisation sample the same way
    time_correction: bool = False  # C27 B1: normalisation smeared like the data
    momentum_correction: bool = False  # C27 B2: data bilinears averaged over smearings
    correction_scale: float = 1.0  # assumed resolutions / true ones, in the corrections
    secondaries: bool = False  # C28: the data include the secondary D0
    d0_ipchi2_max: float | None = None  # C28: tighter IPchi2(D0) cut, data and norm

    def __post_init__(self) -> None:
        if self.mode not in MODES:
            msg = f"Scenario {self.name!r}: unknown mode {self.mode!r} (known: {MODES})"
            raise ValueError(msg)
        if self.time_resolution < 0:
            msg = f"Scenario {self.name!r}: time_resolution must be >= 0"
            raise ValueError(msg)
        if self.momentum_resolution < 0:
            msg = f"Scenario {self.name!r}: momentum_resolution must be >= 0"
            raise ValueError(msg)
        if self.momentum_resolution and self.mode != "full":
            msg = f"Scenario {self.name!r}: momentum_resolution needs mode 'full'"
            raise ValueError(msg)
        if self.time_correction and not self.time_resolution:
            msg = f"Scenario {self.name!r}: time_correction needs a time_resolution"
            raise ValueError(msg)
        if self.momentum_correction and not self.momentum_resolution:
            msg = f"Scenario {self.name!r}: momentum_correction needs a momentum_resolution"
            raise ValueError(msg)
        if self.correction_scale <= 0:
            msg = f"Scenario {self.name!r}: correction_scale must be > 0"
            raise ValueError(msg)

    @property
    def assumed_time_resolution(self) -> float:
        """The decay-time resolution of the normalisation (0: none)."""
        return (
            self.time_resolution * self.correction_scale
            if self.time_correction
            else 0.0
        )

    @property
    def assumed_momentum_resolution(self) -> float:
        """The momentum-resolution scale of the re-smearing of the data (0: none)."""
        if not self.momentum_correction:
            return 0.0
        return self.momentum_resolution * self.correction_scale

    @property
    def data_key(self) -> tuple[float, float, bool, float, bool, float]:
        """What determines the scenario's data: (time resolution, momentum resolution, mass constraint, scale of the re-smearing of :func:`convolved_bilinears`, secondaries, IPχ²(D⁰) cut or 0)."""
        extra = (self.secondaries, self.d0_ipchi2_max or 0.0)
        if not self.momentum_resolution:
            return (self.time_resolution, 0.0, True, 0.0, *extra)
        return (
            self.time_resolution,
            self.momentum_resolution,
            self.mass_constraint,
            self.assumed_momentum_resolution,
            *extra,
        )

    @property
    def analyst_overrides(self) -> dict[str, Any]:
        """The overrides of the normalisation's acceptance, with the scenario's IPχ²(D⁰) cut."""
        if self.d0_ipchi2_max is None:
            return self.overrides
        return {**self.overrides, "offline.d0_ipchi2_max": self.d0_ipchi2_max}


@dataclass
class StudyConfig:
    """A toy study. Paths are relative to the YAML file that defines them."""

    name: str
    truth: dict[str, float]  # x_cp_mix, y_cp_mix, dx_mix, dy_mix (plain numbers)
    n_per_tag: int
    n_norm: int
    n_toys: int
    seed: int
    acceptance: str  # YAML of the true acceptance
    scenarios: list[Scenario]
    chains: list[str] | None = None  # None: the full model
    backend: str = "numpy"
    norm_method: str = "peaked"
    tau_max: float = 20.0
    tau_min: float = 0.0  # decay-time window [tau_min, tau_max): the selection cut
    kstar_fraction: float = 0.0  # K*(892)-peaked share of the phase-space proposal
    sampler_safety: float = 1.2
    sampler_maximum: float | None = None  # fixed |A|^2/r maximum (None: estimate)
    norm_check_parts: int = 4  # K of the normalisation-offset check (0: none)
    norm_chunk: int = 250_000  # accepted normalisation events per chunk (parallel unit)
    resolution_margin: float = 5.0  # true-tau window: wider by this many sigma_t (C22)
    correction_copies: int = 20  # K re-smearings per event of momentum_correction (C27)
    correction_jackknife: bool = False  # C30: jackknife over two halves of the copies
    clock_shift: bool = False  # C30: time correction at the measured tau - sigma_t^2
    # per-track momentum resolution at scale 1 (C23): MomentumResolution fields
    momentum_resolution_model: dict[str, float] = field(default_factory=dict)
    # C28: SecondaryProduction fields (None: no secondaries), and their selected fraction
    secondary: dict[str, float] | None = None
    secondary_fraction: float = 0.03
    # C31: f(tau) = offset + quadratic tau^2, replacing secondary_fraction
    secondary_profile: dict[str, float] | None = None
    base_dir: str = "."

    def __post_init__(self) -> None:
        self.scenarios = [
            s if isinstance(s, Scenario) else Scenario(**s) for s in self.scenarios
        ]
        if not 0 <= self.tau_min < self.tau_max:
            msg = f"Need 0 <= tau_min < tau_max, got {self.tau_min}, {self.tau_max}"
            raise ValueError(msg)
        if not 0 <= self.kstar_fraction < 1:
            msg = f"kstar_fraction must be in [0, 1), got {self.kstar_fraction}"
            raise ValueError(msg)
        names = [s.name for s in self.scenarios]
        if len(set(names)) != len(names):
            msg = f"Duplicate scenario names: {names}"
            raise ValueError(msg)
        closure = [s for s in self.scenarios if s.name == CLOSURE]
        if (
            not closure
            or closure[0].mode != "full"
            or closure[0].overrides
            or closure[0].time_resolution
            or closure[0].momentum_resolution
            or closure[0].time_correction
            or closure[0].momentum_correction
            or closure[0].secondaries
            or closure[0].d0_ipchi2_max is not None
        ):
            msg = (
                f"The study needs a {CLOSURE!r} scenario with mode 'full',"
                " no overrides and no time resolution"
            )
            raise ValueError(msg)
        if any(s.secondaries for s in self.scenarios) and self.secondary is None:
            msg = "Scenarios with secondaries need a 'secondary' block in the study"
            raise ValueError(msg)
        if self.secondary is not None:
            SecondaryProduction(**self.secondary)  # validates the fields
            if self.max_time_resolution or self.uses_momentum_resolution:
                msg = "Secondaries cannot be combined with resolutions"
                raise ValueError(msg)
            if not 0 < self.secondary_fraction < 1:
                msg = f"secondary_fraction must be in (0, 1), got {self.secondary_fraction}"
                raise ValueError(msg)
        if self.secondary_profile is not None:
            if self.secondary is None:
                msg = "secondary_profile needs a 'secondary' block in the study"
                raise ValueError(msg)
            if set(self.secondary_profile) != {"offset", "quadratic"}:
                msg = "secondary_profile needs 'offset' and 'quadratic'"
                raise ValueError(msg)
            low, high = self.profile_fraction(np.array([self.tau_min, self.tau_max]))
            if min(self.secondary_profile.values()) < 0 or not 0 < low <= high < 1:
                msg = f"secondary_profile must rise from above 0 to below 1: {low}, {high}"
                raise ValueError(msg)
        if self.correction_copies < 1:
            msg = f"correction_copies must be >= 1, got {self.correction_copies}"
            raise ValueError(msg)
        if self.correction_jackknife and self.correction_copies % 2:
            msg = (
                "correction_jackknife needs an even correction_copies,"
                f" got {self.correction_copies}"
            )
            raise ValueError(msg)
        if self.max_time_resolution and self.norm_method == "proposal":
            # that normalisation reuses the toy generator, whose window is then wider
            msg = "norm_method 'proposal' cannot be used with a time resolution"
            raise ValueError(msg)
        unknown = set(self.truth) - set(PARAMETERS)
        if unknown:
            msg = f"Unknown truth parameters: {sorted(unknown)}"
            raise KeyError(msg)

    @classmethod
    def from_yaml(cls, path: str | Path) -> StudyConfig:
        path = Path(path)
        values = yaml.safe_load(path.read_text())
        values.setdefault("base_dir", str(path.parent))
        return cls(**values)

    @property
    def parameters(self) -> MixingParameters:
        return MixingParameters(**self.truth)

    @property
    def uses_momentum_resolution(self) -> bool:
        return any(s.momentum_resolution for s in self.scenarios)

    def momentum_resolution(
        self, scale: float, mass_constraint: bool
    ) -> MomentumResolution:
        return MomentumResolution(
            **self.momentum_resolution_model,
            scale=scale,
            mass_constraint=mass_constraint,
        )

    @property
    def max_time_resolution(self) -> float:
        return max(s.time_resolution for s in self.scenarios)

    def generation_window(self) -> tuple[float, float]:
        """Window of the true decay times: the selection window, wider by ``resolution_margin`` times the largest resolution."""
        margin = self.resolution_margin * self.max_time_resolution
        return max(self.tau_min - margin, 0.0), self.tau_max + margin

    @property
    def n_secondary_per_tag(self) -> int:
        """Secondary decays per tag and toy: a fraction ``secondary_fraction`` of the selected events."""
        if self.secondary is None:
            return 0
        f = self.secondary_fraction
        return round(self.n_per_tag * f / (1 - f))

    def profile_fraction(self, tau: np.ndarray) -> np.ndarray:
        """Secondary fraction at measured decay time ``tau`` (``secondary_profile``, C31)."""
        profile = self.secondary_profile
        return profile["offset"] + profile["quadratic"] * np.asarray(tau) ** 2

    def profile_odds(self, tau: np.ndarray) -> np.ndarray:
        """Secondary per prompt decay at measured decay time ``tau``, f/(1 - f)."""
        f = self.profile_fraction(tau)
        return f / (1 - f)

    def profile_weight(self, tau: np.ndarray) -> np.ndarray:
        """Probability of keeping a secondary: :meth:`profile_odds` over its maximum."""
        return self.profile_odds(tau) / self.profile_odds(self.tau_max)

    def secondary_generator(self, sampler: AmplitudeSampler) -> MixingGenerator:
        """Generator of the secondaries: true decay times in [0, tau_max + 0.5), cut on the measured decay time."""
        return MixingGenerator(
            sampler,
            self.parameters,
            tau_min=0.0,
            tau_max=self.tau_max + 0.5,
            measured_window=(self.tau_min, self.tau_max),
            measured_weight=None
            if self.secondary_profile is None
            else self.profile_weight,
        )

    def true_acceptance(self) -> AcceptanceConfig:
        return AcceptanceConfig.from_yaml(Path(self.base_dir) / self.acceptance)

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


# --- normalisation samples, as decay-time moments


#: key of the base sample without acceptance
NO_ACCEPTANCE = "none"


def acceptance_key(overrides: dict[str, Any]) -> str:
    """Key of the base sample after the acceptance with these overrides."""
    return json.dumps(overrides, sort_keys=True)


SMEARED = "smeared:"


def norm_key(scenario: Scenario) -> str:
    """Key of the base sample of a scenario with an acceptance: :func:`acceptance_key`, or with the prefix :data:`SMEARED` if its normalisation is reconstructed with a momentum resolution or smeared in decay time (C27)."""
    spec: dict[str, Any] = {}
    if (
        scenario.momentum_resolution
        and scenario.norm_resolution
        and not scenario.momentum_correction  # B2: the true kinematics
    ):
        spec |= {
            "scale": scenario.momentum_resolution,
            "mass_constraint": scenario.mass_constraint,
        }
    if scenario.time_correction:
        spec["time_resolution"] = scenario.assumed_time_resolution
    if spec:
        spec["overrides"] = scenario.analyst_overrides
        return SMEARED + json.dumps(spec, sort_keys=True)
    return acceptance_key(scenario.analyst_overrides)


def base_keys(scenario: Scenario) -> list[str]:
    """The base samples a scenario is derived from."""
    if scenario.mode == "none":
        return [NO_ACCEPTANCE]
    keys = [norm_key(scenario)]
    if scenario.mode == "ignore_ps":
        keys.append(NO_ACCEPTANCE)
    return keys


def norm_chunks(config: StudyConfig) -> list[int]:
    """Number of accepted events of each chunk of a base sample.

    The number of chunks is a multiple of the ``norm_check_parts``, so that each part
    is a set of whole chunks; the sizes add up to ``n_norm``.
    """
    k = max(config.norm_check_parts, 1)
    n = k * math.ceil(config.n_norm / (k * config.norm_chunk))
    size, extra = divmod(config.n_norm, n)
    return [size + (i < extra) for i in range(n)]


def base_chunks(
    model: AmplitudeModel,
    config: StudyConfig,
    keys: list[str],
    chunk: int,
    *,
    generator: MixingGenerator | None = None,
) -> dict[str, NormMoments]:
    """Moments of chunk ``chunk`` of the base samples ``keys``: without acceptance, or after the analyst's acceptance ``key``.

    A chunk has the same seed for every key (common random numbers). With the
    ``peaked`` and ``flat`` methods all keys share the candidates and the amplitude
    evaluations (:func:`.normalisation.shared_normalisation_moments`).
    """
    # entropy, not a SeedSequence object, so that every call sees the same numbers
    seed = [config.seed, 1, chunk]
    size = norm_chunks(config)[chunk]
    true = config.true_acceptance()
    models: dict[
        str, LHCbAcceptance
    ] = {}  # one object per acceptance: shared decisions
    acceptances: dict[str, LHCbAcceptance | None] = {}
    smearing: dict[str, MomentumResolution] = {}
    time_smearing: dict[str, float] = {}
    for key in keys:
        if key == NO_ACCEPTANCE:
            acceptances[key] = None
            continue
        if key.startswith(SMEARED):
            spec = json.loads(key.removeprefix(SMEARED))
            overrides = spec["overrides"]
            if "scale" in spec:
                smearing[key] = config.momentum_resolution(
                    spec["scale"], spec["mass_constraint"]
                )
            if "time_resolution" in spec:
                time_smearing[key] = spec["time_resolution"]
        else:
            overrides = json.loads(key)
        plain = acceptance_key(overrides)
        if plain not in models:
            models[plain] = LHCbAcceptance(true.with_overrides(overrides))
        acceptances[key] = models[plain]
    if (smearing or time_smearing) and config.norm_method == "proposal":
        msg = "norm_method 'proposal' cannot be used with a resolution"
        raise ValueError(msg)
    if config.norm_method == "proposal":
        return {
            key: normalisation_moments(
                model,
                size,
                seed,
                acceptance=acceptance,
                method="proposal",
                generator=generator,
                tau_max=config.tau_max,
                tau_min=config.tau_min,
            )
            for key, acceptance in acceptances.items()
        }
    return shared_normalisation_moments(
        model,
        size,
        seed,
        acceptances,
        method=config.norm_method,
        tau_max=config.tau_max,
        tau_min=config.tau_min,
        kstar_fraction=config.kstar_fraction,
        smearing=smearing,
        time_smearing=time_smearing,
        draw_window=config.generation_window() if time_smearing else None,
        clock_shift=config.clock_shift,
    )


def base_moments(
    chunks: dict[int, NormMoments], parts: int
) -> tuple[NormMoments, list[NormMoments]]:
    """The whole base sample, and its ``parts`` disjoint parts (chunk index modulo ``parts``)."""
    ordered = [chunks[i] for i in sorted(chunks)]
    total = functools.reduce(operator.add, ordered)
    split = [functools.reduce(operator.add, ordered[k::parts]) for k in range(parts)]
    return total, split


def derive_normalisation(
    config: StudyConfig, scenario: Scenario, bases: dict[str, NormMoments]
) -> NormMoments:
    r"""The normalisation moments of ``scenario`` from its base samples (:func:`base_keys`).

    Each new decay time is independent of its event, so a mode that replaces the decay
    times multiplies the zeroth moments by those of the new decay times
    (:meth:`.NormMoments.with_decay_time_moments`):

    - ``factorised``: the decay times of the accepted events;
    - ``ignore_time``: :math:`e^{-\tau}` on :math:`[\tau_\min, \tau_\max)`, to order
      ``ANALYTIC_ORDER`` (its fit ends far from the truth, where order 20 does not
      converge);
    - ``none``: the points without acceptance, with :math:`e^{-\tau}` on
      :math:`[\tau_\min, \tau_\max)` as for ``ignore_time`` (without acceptance the decay time
      is independent of the point, so this is the exact limit);
    - ``ignore_ps``: the points without acceptance, with the decay times of the accepted
      events.
    """
    if scenario.mode == "none":
        moments = decay_time_moments(config.tau_max, ANALYTIC_ORDER, config.tau_min)
        return bases[NO_ACCEPTANCE].with_decay_time_moments(moments, config.tau_max)
    sample = bases[norm_key(scenario)]
    if scenario.mode == "full":
        return sample
    if scenario.mode == "factorised":
        return sample.with_decay_time_moments(sample.mean_tau_powers, sample.tau_max)
    if scenario.mode == "ignore_time":
        moments = decay_time_moments(config.tau_max, ANALYTIC_ORDER, config.tau_min)
        return sample.with_decay_time_moments(moments, config.tau_max)
    flat = bases[NO_ACCEPTANCE]
    return flat.with_decay_time_moments(sample.mean_tau_powers, sample.tau_max)


def scenario_normalisation(
    model: AmplitudeModel,
    config: StudyConfig,
    scenario: Scenario,
    *,
    generator: MixingGenerator | None = None,
) -> NormMoments:
    """The normalisation moments of ``scenario`` (same seeds for every scenario)."""
    keys = base_keys(scenario)
    done = [
        base_chunks(model, config, keys, i, generator=generator)
        for i in range(len(norm_chunks(config)))
    ]
    bases = {
        key: functools.reduce(operator.add, (d[key] for d in done)) for key in keys
    }
    return derive_normalisation(config, scenario, bases)


def _base_worker(task: tuple[list[str], int]) -> tuple[int, dict[str, NormMoments]]:
    keys, chunk = task
    state = _STATE
    moments = base_chunks(
        state["model"], state["config"], keys, chunk, generator=state["generator"]
    )
    return chunk, moments


_MOMENT_FIELDS = ("aa", "bb", "ab", "tau_powers")


def save_moments(moments: NormMoments, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        **{name: getattr(moments, name) for name in _MOMENT_FIELDS},
        scalars=np.array([moments.weight_sum, moments.count, moments.tau_max]),
    )


def load_moments(path: Path) -> NormMoments:
    with np.load(path) as f:
        if "aa" not in f:
            msg = (
                f"{path} is a per-event normalisation sample from an earlier version;"
                " delete the norm/ directory to rebuild it as moments"
            )
            raise ValueError(msg)
        weight_sum, count, tau_max = f["scalars"]
        return NormMoments(
            **{name: f[name] for name in _MOMENT_FIELDS},
            weight_sum=float(weight_sum),
            count=int(count),
            tau_max=float(tau_max),
        )


# --- toys

_STATE: dict[str, Any] = {}


def _fit_record(result) -> dict[str, Any]:
    return {
        "values": result.values,
        "errors": result.errors,
        "valid": result.valid,
        "fval": result.fval,
        "nfcn": result.nfcn,
        "edm": float(result.minuit.fmin.edm),
    }


# --- stored toys

TOYS_DIR = "toys"


def generation_key(config: StudyConfig) -> dict[str, Any]:
    """Everything that determines the toys of ``config``: toys with equal keys are equal."""
    tau_min, tau_max = config.generation_window()
    return {
        "seed": config.seed,
        "n_per_tag": config.n_per_tag,
        "truth": dict(config.truth),
        "tau_max": tau_max,
        "chains": config.chains,
        "sampler_safety": config.sampler_safety,
        "sampler_maximum": config.sampler_maximum,
        "acceptance": config.true_acceptance().to_dict(),
        # only when set, so that toys stored before these options still match
        **({"tau_min": tau_min} if tau_min else {}),
        **({"kstar_fraction": config.kstar_fraction} if config.kstar_fraction else {}),
        # the same events, but stored with their laboratory momenta
        **({"lab": True} if config.uses_momentum_resolution else {}),
        **(
            {
                "secondary": config.secondary,
                "secondary_fraction": config.secondary_fraction,
                **(
                    {"secondary_profile": config.secondary_profile}
                    if config.secondary_profile is not None
                    else {}
                ),
            }
            if config.secondary is not None
            else {}
        ),
    }


def toy_path(directory: str | Path, index: int) -> Path:
    return Path(directory) / f"toy_{index:05d}.npz"


def save_toy(
    path: str | Path,
    index: int,
    key: dict[str, Any],
    toys: dict[int, ToySample],
    secondaries: dict[int, ToySample] | None = None,
) -> None:
    """Write the events, decay times and amplitudes of both tags of toy ``index`` (and of its secondaries)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {}
    samples = {_TAG_NAMES[tag]: toy for tag, toy in toys.items()}
    for tag, toy in (secondaries or {}).items():
        samples[_TAG_NAMES[tag] + SECONDARY_SUFFIX] = toy
    for name, toy in samples.items():
        arrays |= {
            f"{name}_events": toy.events,
            f"{name}_tau": toy.tau,
            f"{name}_amplitude": toy.amplitude,
            f"{name}_amplitude_bar": toy.amplitude_bar,
            **({f"{name}_lab": toy.lab} if toy.lab is not None else {}),
            **({f"{name}_tau_true": toy.tau_true} if toy.tau_true is not None else {}),
            **(
                {f"{name}_d0_ipchi2": toy.d0_ipchi2}
                if toy.d0_ipchi2 is not None
                else {}
            ),
        }
    meta = json.dumps({"toy": index, "generation": key})
    tmp = path.with_name(path.name + ".tmp.npz")  # atomic: never a half-written toy
    np.savez(tmp, meta=np.array(meta), **arrays)
    tmp.replace(path)


def load_toy(
    path: str | Path, index: int, key: dict[str, Any], *, secondaries: bool = False
) -> dict[int, ToySample]:
    """Read toy ``index`` (with ``secondaries``, its secondary decays); raise ``ValueError`` if it was generated with another key."""
    with np.load(path) as f:
        meta = json.loads(str(f["meta"]))
        # through JSON, so that tuples and lists compare equal
        if meta["toy"] != index or meta["generation"] != json.loads(json.dumps(key)):
            msg = (
                f"{path} was generated with other settings than this study"
                " (seed, size, truth, acceptance or sampler)"
            )
            raise ValueError(msg)
        suffix = SECONDARY_SUFFIX if secondaries else ""
        return {
            tag: ToySample(
                tag,
                f[f"{name}_events"],
                f[f"{name}_tau"],
                f[f"{name}_amplitude"],
                f[f"{name}_amplitude_bar"],
                lab=f.get(f"{name}_lab"),
                tau_true=f.get(f"{name}_tau_true"),
                d0_ipchi2=f.get(f"{name}_d0_ipchi2"),
            )
            for tag, base in _TAG_NAMES.items()
            for name in [base + suffix]
        }


_TAG_NAMES = {D0: "d0", D0BAR: "d0bar"}
SECONDARY_SUFFIX = "_sec"


def resolution_draws(
    config: StudyConfig, index: int, toys: dict[int, ToySample]
) -> dict[int, np.ndarray]:
    """The standard-normal draws :math:`z` of the decay-time resolution of toy ``index``, one per event and tag.

    They have their own seed, so the toys themselves do not change.
    """
    seeds = np.random.SeedSequence([config.seed, 2, index]).spawn(2)
    return {
        tag: np.random.default_rng(seed).standard_normal(len(toys[tag]))
        for tag, seed in zip((D0, D0BAR), seeds, strict=True)
    }


def momentum_draws(
    config: StudyConfig, index: int, toys: dict[int, ToySample]
) -> dict[int, np.ndarray]:
    """The standard-normal draws ``(N, 4, 3)`` of the momentum resolution of toy ``index`` (:mod:`.resolution`), with their own seed."""
    seeds = np.random.SeedSequence([config.seed, 3, index]).spawn(2)
    return {
        tag: np.random.default_rng(seed).standard_normal((len(toys[tag]), 4, 3))
        for tag, seed in zip((D0, D0BAR), seeds, strict=True)
    }


def convolved_bilinears(
    model: AmplitudeModel,
    lab: np.ndarray,
    resolution: MomentumResolution,
    copies: int,
    seed: np.random.SeedSequence | list[int],
    keep: np.ndarray | None = None,
    *,
    halves: bool = False,
) -> tuple[np.ndarray, ...]:
    r"""The bilinears :math:`|A_f|^2, |\bar{A}_f|^2, A_f^*\bar{A}_f` averaged over ``copies`` smearings of the reconstructed laboratory momenta ``lab`` (C27, B2).

    Each copy smears ``lab`` again with ``resolution`` (and its mass constraint), and
    evaluates the amplitudes there. This approximates the average over the true points
    given the reconstructed one: it neglects the variation of the phase-space density,
    the acceptance and the resolution over the width of the resolution.

    The draws of copy :math:`k` come from ``seed`` with one standard normal per track
    and component for every event of the toy; ``keep`` selects the events of ``lab``
    among them, so that scenarios with different decay-time cuts see the same draws for
    the same event.

    With ``halves`` (C30, ``copies`` even), the six averages over the first and the
    second half of the copies; their mean is the average over all of them.
    """
    if halves and copies % 2:
        msg = f"halves needs an even number of copies, got {copies}"
        raise ValueError(msg)
    rng = np.random.default_rng(seed)
    n = len(lab)
    parts = 2 if halves else 1
    sums = [
        [np.zeros(n), np.zeros(n), np.zeros(n, dtype=complex)] for _ in range(parts)
    ]
    for k in range(copies):
        draws = rng.standard_normal(((n if keep is None else len(keep)), 4, 3))
        if keep is not None:
            draws = draws[keep]
        a, a_bar = model.amplitudes(reconstruct(lab, draws, resolution))
        aa, bb, ab = sums[k * parts // copies]
        aa += np.abs(a) ** 2
        bb += np.abs(a_bar) ** 2
        ab += np.conj(a) * a_bar
    return tuple(b / (copies // parts) for part in sums for b in part)


def measured_data(
    config: StudyConfig,
    toys: dict[int, ToySample],
    sigma: float,
    draws: dict[int, np.ndarray] | None,
    *,
    resolution: MomentumResolution | None = None,
    momentum: dict[int, np.ndarray] | None = None,
    model: AmplitudeModel | None = None,
    correction: MomentumResolution | None = None,
    correction_seeds: dict[int, np.random.SeedSequence] | None = None,
    cache: dict | None = None,
) -> dict[int, RateSample]:
    r"""The data of a scenario with resolution ``sigma``: :math:`\tau = \tau_\mathrm{true} + \sigma z`, cut to :math:`[\tau_\min, \tau_\max)`.

    With a momentum ``resolution`` the events are reconstructed from their laboratory
    momenta with the ``momentum`` draws, and the ``model`` amplitudes are evaluated there.
    With a ``correction`` (C27, B2) the samples also carry the bilinears averaged over
    ``config.correction_copies`` smearings with it (:func:`convolved_bilinears`, seeds
    ``correction_seeds`` per tag). The reconstruction is done for all the events of the
    toy, and kept in ``cache`` (if given) for the other scenarios of the toy that differ
    only by the decay-time cut.
    Without any resolution and with the true decay times generated in the selection
    window, the toys are used as they are.
    """
    if (
        sigma == 0
        and resolution is None
        and config.generation_window() == (config.tau_min, config.tau_max)
    ):
        return {tag: RateSample.from_toy(toy) for tag, toy in toys.items()}
    data = {}
    for tag, toy in toys.items():
        tau = toy.tau + sigma * draws[tag] if sigma else toy.tau
        keep = (tau >= config.tau_min) & (tau < config.tau_max)
        bilinears = None
        if resolution is None:
            amplitude, amplitude_bar = toy.amplitude[keep], toy.amplitude_bar[keep]
        else:
            if toy.lab is None:
                msg = "The momentum resolution needs toys with their lab momenta"
                raise ValueError(msg)
            cache = {} if cache is None else cache
            key = (tag, resolution)
            if key not in cache:
                lab = reconstruct_lab(toy.lab, momentum[tag], resolution)
                cache[key] = (lab, *model.amplitudes(rest_frame(lab)))
            lab, amplitude, amplitude_bar = cache[key]
            amplitude, amplitude_bar = amplitude[keep], amplitude_bar[keep]
            if correction is not None:
                key = (tag, resolution, correction)
                if key not in cache:
                    cache[key] = convolved_bilinears(
                        model,
                        lab,
                        correction,
                        config.correction_copies,
                        correction_seeds[tag],
                        halves=config.correction_jackknife,
                    )
                bilinears = tuple(b[keep] for b in cache[key])
        data[tag] = RateSample(
            tau[keep],
            amplitude,
            amplitude_bar,
            bilinears=bilinears,
        )
    return data


def clock_shifted(data: dict[int, RateSample], sigma: float) -> dict[int, RateSample]:
    r"""The data with the mixing terms at :math:`\tau - \sigma^2` (C30): the convolution of each :math:`e^{-a\tau}` with a Gaussian resolution, for :math:`\tau \gg \sigma`, up to a constant factor."""
    return {
        tag: dataclasses.replace(d, tau=d.tau - sigma**2) for tag, d in data.items()
    }


def with_secondary_decays(
    data: dict[int, RateSample],
    toys: dict[int, ToySample],
    secondaries: dict[int, ToySample] | None,
    d0_ipchi2_max: float,
) -> dict[int, RateSample]:
    """The ``data`` of the prompt ``toys``, plus the ``secondaries`` (if given), both cut at IPχ²(D⁰) < ``d0_ipchi2_max`` (if > 0; C28).

    The data of the prompt toys must be the toys as they are (no resolution).
    """
    if secondaries is None and not d0_ipchi2_max:
        return data
    out = {}
    for tag, sample in data.items():
        parts = [toys[tag]] + ([secondaries[tag]] if secondaries is not None else [])
        if d0_ipchi2_max:
            if any(p.d0_ipchi2 is None for p in parts):
                msg = "An IPchi2(D0) cut needs toys generated with secondaries"
                raise ValueError(msg)
            parts = [_select(p, p.d0_ipchi2 < d0_ipchi2_max) for p in parts]
        if len(sample) != len(toys[tag]):
            msg = "Secondaries need the prompt toys without resolution"
            raise ValueError(msg)
        out[tag] = RateSample(
            np.concatenate([p.tau for p in parts]),
            np.concatenate([p.amplitude for p in parts]),
            np.concatenate([p.amplitude_bar for p in parts]),
        )
    return out


def _select(toy: ToySample, mask: np.ndarray) -> ToySample:
    return dataclasses.replace(
        toy,
        events=toy.events[mask],
        tau=toy.tau[mask],
        amplitude=toy.amplitude[mask],
        amplitude_bar=toy.amplitude_bar[mask],
        tau_true=None if toy.tau_true is None else toy.tau_true[mask],
        d0_ipchi2=toy.d0_ipchi2[mask],
        lab=None,
        components=None,
    )


def correction_seeds(
    config: StudyConfig, index: int
) -> dict[int, np.random.SeedSequence]:
    """Seeds of the re-smearing of :func:`convolved_bilinears` for toy ``index``, one per tag."""
    seeds = np.random.SeedSequence([config.seed, 4, index]).spawn(2)
    return dict(zip((D0, D0BAR), seeds, strict=True))


def run_toy(index: int) -> dict[str, Any]:
    """Generate (or read) toy ``index`` and fit it with every scenario (uses the state set by :func:`run_study`)."""
    config: StudyConfig = _STATE["config"]
    generator: MixingGenerator = _STATE["generator"]
    acceptance: LHCbAcceptance = _STATE["acceptance"]
    norms: dict[str, NormMoments] = _STATE["norms"]
    key = _STATE["generation_key"]
    start = time.time()
    source = None
    for directory in _STATE["toy_sources"]:
        if toy_path(directory, index).exists():
            source = toy_path(directory, index)
            break
    secondaries = None
    if source is not None:
        toys = load_toy(source, index, key)
        if config.secondary is not None:
            secondaries = load_toy(source, index, key, secondaries=True)
    else:
        seeds = np.random.SeedSequence([config.seed, 0, index]).spawn(2)
        toys = {
            tag: generator.generate(tag, config.n_per_tag, seed, acceptance=acceptance)
            for tag, seed in zip((D0, D0BAR), seeds, strict=True)
        }
        if config.secondary is not None:
            seeds = np.random.SeedSequence([config.seed, 5, index]).spawn(2)
            secondaries = {
                tag: _STATE["secondary_generator"].generate(
                    tag,
                    config.n_secondary_per_tag
                    if config.secondary_profile is None
                    else round(float(config.profile_odds(toys[tag].tau).sum())),
                    seed,
                    acceptance=_STATE["secondary_acceptance"],
                )
                for tag, seed in zip((D0, D0BAR), seeds, strict=True)
            }
    store = _STATE["store_toys"]
    if store is not None and (source is None or source.parent != store):
        save_toy(toy_path(store, index), index, key, toys, secondaries)
    draws = (
        resolution_draws(config, index, toys) if config.max_time_resolution else None
    )
    momentum = (
        momentum_draws(config, index, toys) if config.uses_momentum_resolution else None
    )
    datasets = {}
    cache: dict = {}  # reconstructed events, shared by scenarios with other time cuts
    for key in sorted({s.data_key for s in config.scenarios} | {CLOSURE_DATA}):
        sigma, scale, constraint, assumed, with_secondaries, d0_cut = key
        data = measured_data(
            config,
            toys,
            sigma,
            draws,
            resolution=config.momentum_resolution(scale, constraint) if scale else None,
            momentum=momentum,
            model=_STATE["model"],
            correction=(
                config.momentum_resolution(assumed, constraint) if assumed else None
            ),
            correction_seeds=correction_seeds(config, index) if assumed else None,
            cache=cache,
        )
        datasets[key] = with_secondary_decays(
            data, toys, secondaries if with_secondaries else None, d0_cut
        )
    generated = time.time()
    results = {}
    for scenario in config.scenarios:
        norm = norms[scenario.name]
        data = datasets[scenario.data_key]
        if config.clock_shift and scenario.time_correction:
            data = clock_shifted(data, scenario.assumed_time_resolution)
        nll = MixingNLL(data, {D0: norm, D0BAR: norm})
        results[scenario.name] = _fit_record(fit(nll, config.parameters))
        results[scenario.name]["n_data"] = [len(data[D0]), len(data[D0BAR])]
    data = datasets[CLOSURE_DATA]
    parts = []
    for norm in _STATE["closure_parts"]:
        nll = MixingNLL(data, {D0: norm, D0BAR: norm})
        parts.append(_fit_record(fit(nll, config.parameters)))
    return {
        "toy": index,
        "seed": [config.seed, 0, index],
        "n_per_tag": config.n_per_tag,
        "toy_source": "generated" if source is None else str(source),
        "time_generate": generated - start,
        "time_fit": time.time() - generated,
        "results": results,
        "closure_parts": parts,
    }


def _done(path: Path) -> set[int]:
    if not path.exists():
        return set()
    return {json.loads(line)["toy"] for line in path.read_text().splitlines() if line}


def run_study(
    config: StudyConfig,
    outdir: str | Path,
    *,
    workers: int = 1,
    store_toys: bool = False,
    toys_from: str | Path | None = None,
    log=print,
) -> dict[str, Any]:
    """Run (or resume) the study in ``outdir``; returns the summary.

    - ``store_toys``: write each toy (events, decay times, amplitudes of both tags,
      about 170 bytes per event) to ``outdir/toys/``.
    - ``toys_from``: read the toys from another study directory's ``toys/`` instead of
      generating them, e.g. to fit them with new scenarios. Its toys must have been
      generated with the same seed, size, truth, acceptance and sampler
      (:func:`generation_key`); missing toys are generated.

    A toy already in ``outdir/toys/`` is always read rather than generated.

    With ``workers > 1`` the toys run in forked processes that share the model and the
    normalisation samples. This needs the NumPy backend: JAX does not survive a fork.
    """
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    if workers > 1 and config.backend != "numpy":
        msg = "Parallel toys need backend 'numpy' (JAX cannot be forked); use workers=1"
        raise ValueError(msg)
    (outdir / "config.json").write_text(json.dumps(config.to_dict(), indent=2))
    log(f"Building the model ({config.backend})")
    model = AmplitudeModel(chains=config.chains, backend=config.backend)
    sampler = AmplitudeSampler(
        model,
        safety=config.sampler_safety,
        maximum=config.sampler_maximum,
        kstar_fraction=config.kstar_fraction,
    )
    tau_min, tau_max = config.generation_window()
    generator = MixingGenerator(
        sampler,
        config.parameters,
        tau_max=tau_max,
        tau_min=tau_min,
        keep_lab=config.uses_momentum_resolution,
        # with secondaries, the prompt toys carry their IPchi2(D0) too (same events)
        measured_window=(tau_min, tau_max) if config.secondary is not None else None,
    )
    if config.secondary is not None:
        _STATE.update(
            secondary_generator=config.secondary_generator(sampler),
            secondary_acceptance=LHCbAcceptance(
                config.true_acceptance(), SecondaryProduction(**config.secondary)
            ),
        )
    _STATE.update(
        model=model,
        config=config,
        generator=generator,
        acceptance=LHCbAcceptance(config.true_acceptance()),
        generation_key=generation_key(config),
        store_toys=outdir / TOYS_DIR if store_toys else None,
        toy_sources=[
            *([Path(toys_from) / TOYS_DIR] if toys_from is not None else []),
            outdir / TOYS_DIR,
        ],
    )
    norm_dir = outdir / "norm"
    k = config.norm_check_parts
    names = [s.name for s in config.scenarios]
    part_names = [f"{CLOSURE}.part{i}" for i in range(k if k > 1 else 0)]
    paths = {name: norm_dir / f"{name}.npz" for name in [*names, *part_names]}
    if all(path.exists() for path in paths.values()):
        log("Normalisation: reusing the moments in norm/")
        norms = {name: load_moments(paths[name]) for name in names}
        parts = [load_moments(paths[name]) for name in part_names]
    else:
        # every chunk of every distinct base sample, in parallel; the scenarios are
        # derived from the sums
        keys = sorted({key for s in config.scenarios for key in base_keys(s)})
        # one task per chunk, for all base samples: they share the candidates
        tasks = [(keys, i) for i in range(len(norm_chunks(config)))]
        log(
            f"Normalisation: {len(keys)} base samples of {config.n_norm} events"
            f" in {len(tasks)} shared chunks, for {len(names)} scenarios"
        )
        if workers > 1:
            context = multiprocessing.get_context("fork")
            with context.Pool(min(workers, len(tasks))) as pool:
                done = pool.map(_base_worker, tasks)
        else:
            done = list(map(_base_worker, tasks))
        chunks: dict[str, dict[int, NormMoments]] = {key: {} for key in keys}
        for i, moments in done:
            for key in keys:
                chunks[key][i] = moments[key]
        bases = {}
        for key in keys:
            bases[key], split = base_moments(chunks[key], max(k, 1))
            if key == acceptance_key({}):
                parts = split if k > 1 else []
        norms = {}
        for scenario in config.scenarios:
            norms[scenario.name] = derive_normalisation(config, scenario, bases)
            log(
                f"Normalisation: {scenario.name} ({scenario.mode},"
                f" {scenario.overrides or 'no overrides'}),"
                f" {norms[scenario.name].count} events"
            )
        for name, moments in [*norms.items(), *zip(part_names, parts, strict=True)]:
            save_moments(moments, paths[name])
    _STATE["norms"] = norms
    _STATE["closure_parts"] = parts
    toys_path = outdir / "toys.jsonl"
    todo = [i for i in range(config.n_toys) if i not in _done(toys_path)]
    log(f"{len(todo)} toys to run, {config.n_toys - len(todo)} already done")
    with toys_path.open("a") as out:
        if workers > 1:
            if threading.active_count() > 1:
                log(
                    "Warning: forking a multi-threaded process (was JAX imported?);"
                    " this can deadlock"
                )
            context = multiprocessing.get_context("fork")
            with context.Pool(workers) as pool:
                for record in pool.imap_unordered(run_toy, todo):
                    out.write(json.dumps(record) + "\n")
                    out.flush()
                    log(
                        f"toy {record['toy']} done ({record['time_generate']:.0f} s generation, {record['time_fit']:.0f} s fits)"
                    )
        else:
            for index in todo:
                record = run_toy(index)
                out.write(json.dumps(record) + "\n")
                out.flush()
                log(
                    f"toy {index} done ({record['time_generate']:.0f} s generation, {record['time_fit']:.0f} s fits)"
                )
    summary = summarise(outdir)
    log(f"Summary written to {outdir / 'summary.json'}")
    return summary


# --- summary


def _mean_and_error(x: np.ndarray) -> dict[str, float]:
    x = np.asarray(x, dtype=float)
    n = len(x)
    if n == 0:
        return {
            "mean": float("nan"),
            "error": float("nan"),
            "std": float("nan"),
            "n": 0,
        }
    std = float(x.std(ddof=1)) if n > 1 else float("nan")
    return {"mean": float(x.mean()), "error": std / np.sqrt(n), "std": std, "n": n}


def summarise_records(
    records: list[dict[str, Any]], truth: dict[str, float]
) -> dict[str, Any]:
    """Closure pulls and paired shifts from the toy records (see the module docstring)."""
    scenarios = list(records[0]["results"]) if records else []
    closure_ok = [r for r in records if r["results"][CLOSURE]["valid"]]
    summary: dict[str, Any] = {"n_toys": len(records), "closure_valid": len(closure_ok)}
    pulls = {}
    for name in PARAMETERS:
        true = truth.get(name, 0.0) / SCALE
        values = np.array([r["results"][CLOSURE]["values"][name] for r in closure_ok])
        errors = np.array([r["results"][CLOSURE]["errors"][name] for r in closure_ok])
        pull = (values - true) / errors
        pulls[name] = {
            **_mean_and_error(pull),
            "width_error": float(pull.std(ddof=1) / np.sqrt(2 * (len(pull) - 1)))
            if len(pull) > 1
            else float("nan"),
            "mean_error_1e3": float(np.mean(errors)) if len(errors) else float("nan"),
        }
    summary["closure_pulls"] = pulls
    summary["norm_offset_sigma"] = norm_offset(closure_ok)
    shifts = {}
    for scenario in scenarios:
        if scenario == CLOSURE:
            continue
        both = [r for r in closure_ok if r["results"][scenario]["valid"]]
        shifts[scenario] = {"valid": len(both)}
        for name in PARAMETERS:
            delta = np.array(
                [
                    (
                        r["results"][scenario]["values"][name]
                        - r["results"][CLOSURE]["values"][name]
                    )
                    / r["results"][CLOSURE]["errors"][name]
                    for r in both
                ]
            )
            absolute = np.array(
                [
                    r["results"][scenario]["values"][name]
                    - r["results"][CLOSURE]["values"][name]
                    for r in both
                ]
            )
            shifts[scenario][name] = {
                **_mean_and_error(delta),
                "mean_1e3": float(absolute.mean()) if len(absolute) else float("nan"),
            }
    summary["shifts"] = shifts
    return summary


def norm_offset(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Expected size of the common offset from the normalisation sample, in units of σ_stat (module docstring)."""
    usable = [
        r
        for r in records
        if r.get("closure_parts") and all(p["valid"] for p in r["closure_parts"])
    ]
    k = len(usable[0]["closure_parts"]) if usable else 0
    offset: dict[str, Any] = {"n_toys": len(usable), "parts": k}
    for name in PARAMETERS:
        if k < 2:
            offset[name] = float("nan")
            continue
        shifts = np.array(
            [
                [
                    (p["values"][name] - r["results"][CLOSURE]["values"][name])
                    / r["results"][CLOSURE]["errors"][name]
                    for p in r["closure_parts"]
                ]
                for r in usable
            ]
        )  # (toys, parts)
        means = shifts.mean(axis=0)
        offset[name] = float(means.std(ddof=1) / np.sqrt(k))
        offset[f"{name}_part_means"] = means.tolist()
    return offset


def read_records(outdir: str | Path) -> list[dict[str, Any]]:
    path = Path(outdir) / "toys.jsonl"
    return sorted(
        (json.loads(line) for line in path.read_text().splitlines() if line),
        key=lambda r: r["toy"],
    )


def summarise(outdir: str | Path, *, plots: bool = True) -> dict[str, Any]:
    """Write ``summary.json`` (and the plots) from ``toys.jsonl``."""
    outdir = Path(outdir)
    config = json.loads((outdir / "config.json").read_text())
    records = read_records(outdir)
    summary = summarise_records(records, config["truth"])
    summary["study"] = config["name"]
    (outdir / "summary.json").write_text(json.dumps(summary, indent=2))
    if plots and records:
        from d02hhhh_toys import plotting

        plotting.plot_shifts(summary, outdir / "shifts.png")
        plotting.plot_closure_pulls(
            records, config["truth"], outdir / "closure_pulls.png"
        )
    return summary
