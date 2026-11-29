"""Phase 10: the K*(892)-peaked phase-space proposal and the decay-time window."""

import numpy as np
import pytest
from aman_examples import d02kkpipi
from tensorwaves.data.rng import NumpyUniformRNG

from d02hhhh_toys.generate import AmplitudeSampler, MixingGenerator
from d02hhhh_toys.model import from_sample
from d02hhhh_toys.moments import decay_time_moments
from d02hhhh_toys.proposal import (
    MixturePhaseSpaceGenerator,
    kstar_phase_space_generator,
    phase_space_proposal,
)
from d02hhhh_toys.timeevolution import D0, MixingParameters, truncated_exponential

REALISTIC = MixingParameters.from_mixing(x=0.004, y=0.006)


def m2(events, i, j):
    p = events[:, i] + events[:, j]
    return p[:, 3] ** 2 - np.sum(p[:, :3] ** 2, axis=1)


@pytest.fixture(scope="module")
def mixture(subset_model):
    return phase_space_proposal(subset_model.model, kstar_fraction=0.3)


def test_no_kstar_is_the_aman_generator(subset_model):
    """kstar_fraction = 0 gives the same events and weights as before."""
    old = d02kkpipi.peaked_phase_space_generator(subset_model.model)
    new = phase_space_proposal(subset_model.model, 0.0)
    a = old.generate(1000, NumpyUniformRNG(seed=5))
    b = new.generate(1000, NumpyUniformRNG(seed=5))
    for key in a:
        np.testing.assert_array_equal(a[key], b[key])
    np.testing.assert_array_equal(old.density_ratio(a), new.density_ratio(b))


def test_kstar_generator_peaks_in_kpi(subset_model):
    """The K* component puts its peak fraction near m(K+ pi-) = m(K- pi+) = 0.896."""
    generator = kstar_phase_space_generator(subset_model.model, (0.4, 0.4))
    events = from_sample(generator.generate(100_000, NumpyUniformRNG(seed=1)))
    for i, j in ((0, 3), (1, 2)):
        near = np.abs(np.sqrt(m2(events, i, j)) - 0.896) < 0.05
        assert near.mean() > 0.3


def test_mixture_reweights_to_phase_space(mixture, subset_model):
    """Weighted by 1/r, the mixture reproduces flat phase-space means and its average 1/r is 1."""
    sample = mixture.generate(400_000, NumpyUniformRNG(seed=2))
    events = from_sample(sample)
    w = 1 / mixture.density_ratio(sample)
    assert abs(w.mean() - 1) < 4 * w.std() / np.sqrt(len(w))
    flat = from_sample(subset_model.phase_space(400_000, seed=3))
    for i, j in ((0, 1), (2, 3), (0, 3), (1, 2)):
        x, ref = m2(events, i, j), m2(flat, i, j)
        mean = np.average(x, weights=w)
        err = np.sqrt(np.sum((w * (x - mean)) ** 2)) / w.sum()
        err = np.hypot(err, ref.std() / np.sqrt(len(ref)))
        assert abs(mean - ref.mean()) < 4 * err


def test_mixture_order_is_shuffled(subset_model):
    """The first events of a sample are a fair sample of the mixture (no component blocks)."""
    mixture = phase_space_proposal(subset_model.model, kstar_fraction=0.5)
    events = from_sample(mixture.generate(20_000, NumpyUniformRNG(seed=4)))
    near = np.abs(np.sqrt(m2(events, 0, 3)) - 0.896) < 0.05
    first, last = near[:10_000].mean(), near[10_000:].mean()
    assert abs(first - last) < 0.03


def test_mixture_checks_its_fractions(subset_model):
    g = kstar_phase_space_generator(subset_model.model)
    with pytest.raises(ValueError, match="sum to 1"):
        MixturePhaseSpaceGenerator([g, g], [0.5, 0.6])


def test_sampler_with_kstar_follows_intensity(subset_model):
    """The accept-reject on |A|^2/r gives the same distribution with the K* proposal."""
    sampler = AmplitudeSampler(
        subset_model, estimate_size=200_000, bunch_size=100_000, kstar_fraction=0.3
    )
    toy = sampler.generate(30_000, seed=1)
    flat = from_sample(subset_model.phase_space(300_000, seed=2))
    weight = (
        np.abs(subset_model.component_amplitudes(flat) @ subset_model.couplings) ** 2
    )
    for i, j in ((0, 1), (2, 3), (0, 3), (1, 2)):
        x, ref = m2(toy.events, i, j), m2(flat, i, j)
        mean_ref = np.average(ref, weights=weight)
        err_ref = np.sqrt(np.sum((weight * (ref - mean_ref)) ** 2)) / weight.sum()
        err = np.hypot(x.std() / np.sqrt(len(x)), err_ref)
        assert abs(x.mean() - mean_ref) < 4 * err


def test_truncated_exponential():
    """Without a lower limit, the old inverse transform bit for bit; with one, the right moments."""
    u = np.random.default_rng(7).uniform(size=1000)
    old = -np.log1p(-u * -np.expm1(-20.0))
    np.testing.assert_array_equal(
        truncated_exponential(1000, 0.0, 20.0, np.random.default_rng(7)), old
    )
    tau = truncated_exponential(1_000_000, 1.0, 10.0, np.random.default_rng(8))
    assert tau.min() >= 1.0
    assert tau.max() < 10.0
    expected = decay_time_moments(10.0, 2, tau_min=1.0)
    for n in (1, 2):
        mean = np.mean(tau**n)
        assert abs(mean - expected[n]) < 4 * np.std(tau**n) / np.sqrt(len(tau))
    with pytest.raises(ValueError, match="tau_min"):
        truncated_exponential(10, 2.0, 1.0, np.random.default_rng(0))


@pytest.mark.parametrize(("tau_min", "tau_max"), [(1.0, 10.0), (0.5, 3.0), (2.0, 40.0)])
def test_decay_time_moments_in_a_window(tau_min, tau_max):
    tau = np.linspace(tau_min, tau_max, 2_000_001)
    density = np.exp(-tau)
    expected = [
        np.trapezoid(tau**n * density, tau) / np.trapezoid(density, tau)
        for n in range(21)
    ]
    np.testing.assert_allclose(
        decay_time_moments(tau_max, 20, tau_min=tau_min), expected, rtol=1e-8
    )


def test_generated_decay_times_stay_in_the_window(subset_model):
    sampler = AmplitudeSampler(subset_model, estimate_size=50_000, bunch_size=50_000)
    generator = MixingGenerator(sampler, REALISTIC, tau_max=10.0, tau_min=1.0)
    toy = generator.generate(D0, 2000, seed=3)
    assert toy.tau.min() >= 1.0
    assert toy.tau.max() < 10.0
