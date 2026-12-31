r"""Time-dependent amplitude likelihood with an external normalisation sample.

.. math::

    -\ln L = -\sum_\mathrm{tags}\left[\sum_i \ln|R_\mathrm{tag}(\tau_i, p_i)|^2
        - N_\mathrm{tag} \ln \frac{\sum_j w_j |R_\mathrm{tag}(\tau_j, p_j)|^2}{\sum_j w_j}\right]

The rates are relative to :math:`e^{-\tau}` (:func:`.timeevolution.rate` with
``relative_to_decay=True``). The factor :math:`e^{-\tau_i}` of the data does not depend
on the parameters. The normalisation events must be distributed as
:math:`e^{-\tau} \times g(p) \times \varepsilon_\mathrm{model}(\tau, p)`, with weights
:math:`w_j \propto 1/g(p_j)` for any known phase-space density :math:`g`. The
normalisation is estimated up to a constant factor, which does not change the fit.

- **Default:** :math:`g = (|A_f|^2 + |\bar{A}_f|^2)/2`, the proposal of
  :meth:`.generate.MixingGenerator.proposal`, with :math:`w = 2/(|A_f|^2 +
  |\bar{A}_f|^2)` (``RateSample.from_toy(..., proposal_weights=True)``). It makes
  :math:`w|R|^2` nearly constant, so a much smaller sample gives the same precision.
- Cross-check: :math:`g = 1` (flat phase space, :math:`w = 1`).

Each tag has its own normalisation (the same sample may serve both). The mixing
parameters are fitted in units of :data:`SCALE` = 1e-3.

The normalisation sum is evaluated from the decay-time moments of the sample
(:class:`.moments.NormMoments`), computed once: the cost of a call then does not depend
on the size of the normalisation sample. A normalisation may be given as a
:class:`RateSample` (its moments are computed on construction) or directly as
:class:`.moments.NormMoments`. ``moments=False`` sums over the events instead, as a
cross-check.

- :class:`MixingNLL`: couplings fixed (the default), so only :math:`A_f` and
  :math:`\bar{A}_f` are needed per event, precomputed once per toy.
- :class:`CouplingMixingNLL`: some couplings :math:`c_k` free as well, from the
  precomputed component amplitudes :math:`A_k(p)` and :math:`A_k(\bar{p})`; each call
  costs :math:`N K` operations. At least one coupling must stay fixed, to set the scale
  and phase of the amplitude.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import iminuit
import numpy as np

from d02hhhh_toys.moments import TRUNCATION_TOLERANCE, NormMoments
from d02hhhh_toys.timeevolution import MixingParameters, rate, rate_from_bilinears

if TYPE_CHECKING:
    from collections.abc import Mapping

    from d02hhhh_toys.generate import ToySample

SCALE = 1e-3
PARAMETERS = ("x_cp_mix", "y_cp_mix", "dx_mix", "dy_mix")
#: length of RateSample.rate_inputs with averaged bilinears (τ and three bilinears)
BILINEAR_INPUTS = 4
#: the same with the bilinears of two halves of the copies (C30: jackknife)
JACKKNIFE_INPUTS = 7
#: value of -ln L where it is not finite
NON_FINITE_PENALTY = 1e30


@dataclass
class RateSample:
    r"""What the likelihood needs per event: :math:`\tau`, :math:`A_f`, :math:`\bar{A}_f`, an optional weight, and optionally :math:`A_k(p)`, :math:`A_k(\bar{p})` for free couplings."""

    tau: np.ndarray
    amplitude: np.ndarray
    amplitude_bar: np.ndarray
    weight: np.ndarray | None = None
    components: tuple[np.ndarray, np.ndarray] | None = field(default=None, repr=False)
    #: :math:`\langle|A_f|^2\rangle, \langle|\bar{A}_f|^2\rangle, \langle A_f^*\bar{A}_f\rangle`
    #: averaged over a resolution: if set, the data term uses them instead of the amplitudes.
    #: Six arrays are the averages over two halves of the copies (first half, then
    #: second): the data term is then the jackknife of :func:`_jackknife_log_rate` (C30).
    bilinears: tuple[np.ndarray, ...] | None = field(default=None, repr=False)

    @property
    def rate_inputs(self) -> tuple[np.ndarray, ...]:
        """What :func:`_tag_nll` needs: (τ, A_f, Ā_f), or (τ, ⟨|A_f|²⟩, ⟨|Ā_f|²⟩, ⟨A_f*Ā_f⟩) (and the same for the second half of the copies)."""
        if self.bilinears is None:
            return (self.tau, self.amplitude, self.amplitude_bar)
        return (self.tau, *self.bilinears)

    def __len__(self) -> int:
        return len(self.tau)

    @classmethod
    def from_toy(cls, toy: ToySample, *, proposal_weights: bool = False) -> RateSample:
        r"""From a toy sample; with ``proposal_weights``, :math:`w = 2/(|A_f|^2 + |\bar{A}_f|^2)`."""
        weight = None
        if proposal_weights:
            weight = 2 / (np.abs(toy.amplitude) ** 2 + np.abs(toy.amplitude_bar) ** 2)
        return cls(toy.tau, toy.amplitude, toy.amplitude_bar, weight, toy.components)


def _parameters(values: np.ndarray) -> MixingParameters:
    return MixingParameters(*(np.asarray(values[:4], dtype=float) * SCALE))


def _check_tags(
    data: Mapping[int, RateSample], normalisation: Mapping[int, RateSample]
) -> None:
    if set(data) != set(normalisation):
        msg = f"Tags of the data {set(data)} and normalisation {set(normalisation)} differ"
        raise ValueError(msg)


Normalisation = RateSample | NormMoments


def _as_moments(
    norm: Normalisation, *, moments: bool, components: bool = False
) -> Normalisation:
    if not moments:
        if isinstance(norm, NormMoments):
            msg = "moments=False needs the normalisation events, not their moments"
            raise TypeError(msg)
        return norm
    if isinstance(norm, NormMoments):
        if components and norm.n_components == 1:
            msg = "Free couplings need moments of the component amplitudes"
            raise ValueError(msg)
        return norm
    return NormMoments.from_sample(norm, components=components)


def _jackknife_log_rate(
    tau: np.ndarray, halves: tuple[np.ndarray, ...], p: MixingParameters, tag: int
) -> np.ndarray:
    r"""Per event, :math:`\ln R` from the averages over two halves of the copies, without the :math:`1/K` bias of the log of an average (C30).

    The rate is linear in the bilinears, so the rate of all the copies is
    :math:`R = (R_a + R_b)/2`. For a noisy average :math:`\ln R` is biased by
    :math:`-\mathrm{Var}/(2K R^2)`, and each half by twice that: the jackknife
    :math:`2\ln R - (\ln R_a + \ln R_b)/2` removes the :math:`1/K` term.
    """
    r_a = rate_from_bilinears(tau, *halves[:3], p, tag)
    r_b = rate_from_bilinears(tau, *halves[3:], p, tag)
    return 2 * np.log((r_a + r_b) / 2) - (np.log(r_a) + np.log(r_b)) / 2


def _tag_nll(
    p: MixingParameters,
    tag: int,
    data: tuple[np.ndarray, ...],
    norm: Normalisation,
    couplings: np.ndarray | None = None,
) -> float:
    # far from the minimum (e.g. a Migrad line search) cosh/sinh can overflow, or the
    # moment series no longer converges: return a large finite value instead, which
    # Migrad handles as a bad step
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        if len(data) == JACKKNIFE_INPUTS:
            log_data = np.sum(_jackknife_log_rate(data[0], data[1:], p, tag))
        elif len(data) == BILINEAR_INPUTS:
            log_data = np.sum(np.log(rate_from_bilinears(*data, p, tag)))
        else:
            log_data = np.sum(np.log(rate(*data, p, tag, relative_to_decay=True)))
        if isinstance(norm, NormMoments):
            if norm.truncation(p) > TRUNCATION_TOLERANCE:
                return NON_FINITE_PENALTY
            mean = norm.mean(p, tag, couplings)
        else:
            if couplings is None:
                a, abar = norm.amplitude, norm.amplitude_bar
            else:
                a, abar = norm.components[0] @ couplings, norm.components[1] @ couplings
            r_norm = rate(norm.tau, a, abar, p, tag, relative_to_decay=True)
            mean = np.average(r_norm, weights=norm.weight)
        value = -(log_data - len(data[0]) * np.log(mean))
    return float(value) if np.isfinite(value) else NON_FINITE_PENALTY


class MixingNLL:
    """:math:`-\\ln L` with fixed couplings, as a function of the mixing parameters in units of 1e-3.

    Args:
        data: Data sample of each tag (``+1``, ``-1``).

        normalisation: Normalisation sample of each tag, or its moments.

        moments: Evaluate the normalisation from moments (default) or by summing over
            the events.
    """

    names: tuple[str, ...] = PARAMETERS

    def __init__(
        self,
        data: Mapping[int, RateSample],
        normalisation: Mapping[int, Normalisation],
        *,
        moments: bool = True,
    ) -> None:
        _check_tags(data, normalisation)
        self.data = dict(data)
        # one set of moments per distinct sample (both tags usually share it)
        cache: dict[int, Normalisation] = {}
        self.normalisation = {
            tag: cache.setdefault(id(n), _as_moments(n, moments=moments))
            for tag, n in normalisation.items()
        }

    def initial(self, start: MixingParameters) -> list[float]:
        return [getattr(start, n) / SCALE for n in PARAMETERS]

    def __call__(self, values: np.ndarray) -> float:
        p = _parameters(values)
        total = 0.0
        for tag, d in self.data.items():
            n = self.normalisation[tag]
            total += _tag_nll(p, tag, d.rate_inputs, n)
        return float(total)


class CouplingMixingNLL:
    """:math:`-\\ln L` with the mixing parameters (units of 1e-3) and the real and imaginary parts of the ``free`` couplings.

    Args:
        data: Data sample of each tag, with ``components``.

        normalisation: Normalisation sample of each tag, with ``components``, or its
            moments of the component amplitudes.

        couplings: Values of all couplings (the fixed ones stay at these values).

        free: Indices of the free couplings.

        labels: Names of the couplings, for the parameter names (default ``c<k>``).

        moments: As for :class:`MixingNLL`.
    """

    def __init__(
        self,
        data: Mapping[int, RateSample],
        normalisation: Mapping[int, Normalisation],
        couplings: np.ndarray,
        free: list[int],
        labels: list[str] | None = None,
        *,
        moments: bool = True,
    ) -> None:
        _check_tags(data, normalisation)
        samples = [n for n in normalisation.values() if isinstance(n, RateSample)]
        for sample in [*data.values(), *samples]:
            if sample.components is None:
                msg = "Free couplings need the component amplitudes (keep_components=True)"
                raise ValueError(msg)
        self.couplings = np.asarray(couplings, dtype=complex).copy()
        self.free = list(free)
        fixed = np.setdiff1d(np.flatnonzero(self.couplings != 0), self.free)
        if len(fixed) == 0:
            msg = "At least one non-zero coupling must stay fixed (scale and phase)"
            raise ValueError(msg)
        labels = labels or [f"c{k}" for k in range(len(self.couplings))]
        self.names = (
            *PARAMETERS,
            *(f"{labels[k]}_{part}" for k in self.free for part in ("re", "im")),
        )
        self.data = dict(data)
        cache: dict[int, Normalisation] = {}
        self.normalisation = {
            tag: cache.setdefault(
                id(n), _as_moments(n, moments=moments, components=True)
            )
            for tag, n in normalisation.items()
        }

    def initial(self, start: MixingParameters) -> list[float]:
        values = [getattr(start, n) / SCALE for n in PARAMETERS]
        for k in self.free:
            values += [self.couplings[k].real, self.couplings[k].imag]
        return values

    def coupling_values(self, values: np.ndarray) -> np.ndarray:
        c = self.couplings.copy()
        pairs = np.asarray(values[4:], dtype=float).reshape(-1, 2)
        c[self.free] = pairs[:, 0] + 1j * pairs[:, 1]
        return c

    def __call__(self, values: np.ndarray) -> float:
        p = _parameters(values)
        c = self.coupling_values(values)
        total = 0.0
        for tag, d in self.data.items():
            n = self.normalisation[tag]
            total += _tag_nll(
                p, tag, (d.tau, d.components[0] @ c, d.components[1] @ c), n, c
            )
        return float(total)


@dataclass
class FitResult:
    """Fitted values and uncertainties (mixing parameters in units of 1e-3), and the covariance."""

    values: dict[str, float]
    errors: dict[str, float]
    covariance: np.ndarray
    fval: float
    valid: bool
    nfcn: int
    minuit: iminuit.Minuit | None = field(default=None, repr=False)


def fit(
    nll: MixingNLL | CouplingMixingNLL,
    start: MixingParameters | None = None,
    *,
    fixed: Mapping[str, float] | None = None,
) -> FitResult:
    """Minimise with Migrad and compute the Hesse errors.

    Args:
        nll: The negative log-likelihood.

        start: Starting values of the mixing parameters (default: no mixing); free
            couplings start at their values in ``nll``.

        fixed: Parameters to fix, with their values (mixing parameters in units of 1e-3).
    """
    start = start or MixingParameters()
    minuit = iminuit.Minuit(nll, nll.initial(start), name=nll.names)
    minuit.errordef = iminuit.Minuit.LIKELIHOOD
    minuit.strategy = 1
    for name, value in (fixed or {}).items():
        minuit.values[name] = value
        minuit.fixed[name] = True
    minuit.migrad()
    minuit.hesse()
    return FitResult(
        values=dict(zip(nll.names, minuit.values, strict=True)),
        errors=dict(zip(nll.names, minuit.errors, strict=True)),
        covariance=np.array(minuit.covariance),
        fval=float(minuit.fval),
        valid=bool(minuit.valid),
        nfcn=int(minuit.nfcn),
        minuit=minuit,
    )
