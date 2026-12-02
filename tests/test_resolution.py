"""Phase 12: momentum resolution and the D0 mass constraint (C23)."""

from pathlib import Path

import numpy as np
import pytest
from aman_examples import d02kkpipi
from tensorwaves.data.rng import NumpyUniformRNG

from d02hhhh_toys.acceptance import AcceptanceConfig, LHCbAcceptance
from d02hhhh_toys.generate import AmplitudeSampler, MixingGenerator
from d02hhhh_toys.model import from_sample
from d02hhhh_toys.normalisation import shared_normalisation_moments
from d02hhhh_toys.resolution import (
    MomentumResolution,
    _masses,
    reconstruct,
    smear_momenta,
)
from d02hhhh_toys.timeevolution import D0, MixingParameters

CONFIGS = Path(__file__).parents[1] / "configs"


def invariant(events, i, j):
    return _masses(events[:, i] + events[:, j])


@pytest.fixture(scope="module")
def acceptance():
    return LHCbAcceptance(AcceptanceConfig.from_yaml(CONFIGS / "acceptance/base.yaml"))


@pytest.fixture(scope="module")
def lab_sample(subset_model, acceptance):
    """True D0-frame events and their laboratory four-momenta."""
    domain = d02kkpipi.phase_space_generator(subset_model.model)
    events = from_sample(domain.generate(5000, NumpyUniformRNG(seed=4)))
    tau = np.full(len(events), 2.0)
    lab = acceptance.lab_event(events, tau, np.random.default_rng(5)).momenta
    draws = np.random.default_rng(6).standard_normal((len(events), 4, 3))
    return events, lab, draws


def test_resolution_widths():
    res = MomentumResolution()
    # 0.5% at low momentum, 1.1% at 200 GeV; 0.1 mrad at high momentum
    np.testing.assert_allclose(res.sigma_p(np.array([1.0])) / 1.0, 0.005, rtol=1e-3)
    np.testing.assert_allclose(res.sigma_p(np.array([200.0])) / 200, 0.0112, rtol=0.01)
    np.testing.assert_allclose(res.sigma_theta(np.array([1e4])), 1e-4, rtol=1e-3)
    np.testing.assert_allclose(res.sigma_theta(np.array([1.0])), 1.005e-3, rtol=1e-3)
    assert MomentumResolution(scale=2).sigma_p(np.array([10.0])) == pytest.approx(
        2 * res.sigma_p(np.array([10.0]))[0]
    )
    with pytest.raises(ValueError, match="scale"):
        MomentumResolution(scale=-1)


def test_smearing_has_the_stated_widths(lab_sample):
    _, lab, draws = lab_sample
    res = MomentumResolution()
    p3 = smear_momenta(lab, draws, res)
    p_true = np.linalg.norm(lab[..., :3], axis=-1)
    p = np.linalg.norm(p3, axis=-1)
    pull = (p - p_true) / res.sigma_p(p_true)
    np.testing.assert_allclose(pull, draws[..., 0], atol=1e-9)
    # the tangent of the angle between the true and smeared directions is
    # sigma_theta times a 2D Gaussian radius (|a x b| / a.b: no cancellations)
    cross = np.linalg.norm(np.cross(p3, lab[..., :3]), axis=-1)
    dot = np.sum(p3 * lab[..., :3], axis=-1)
    angle = cross / dot / res.sigma_theta(p_true)
    np.testing.assert_allclose(angle, np.hypot(draws[..., 1], draws[..., 2]), rtol=1e-4)
    np.testing.assert_allclose(
        smear_momenta(lab, draws, MomentumResolution(scale=0)), lab[..., :3], rtol=1e-14
    )


def test_without_resolution_the_event_is_unchanged(lab_sample):
    events, lab, draws = lab_sample
    for constraint in (True, False):
        rec = reconstruct(
            lab, draws, MomentumResolution(scale=0, mass_constraint=constraint)
        )
        for i, j in [(0, 1), (2, 3), (0, 2), (1, 3), (0, 3)]:
            np.testing.assert_allclose(
                invariant(rec, i, j), invariant(events, i, j), atol=1e-9
            )


def test_mass_constraint(lab_sample):
    events, lab, draws = lab_sample
    mass = _masses(events.sum(axis=1))
    constrained = reconstruct(lab, draws, MomentumResolution())
    free = reconstruct(lab, draws, MomentumResolution(mass_constraint=False))
    for rec in (constrained, free):
        # rest frame, true daughter masses
        np.testing.assert_allclose(rec.sum(axis=1)[:, :3], 0, atol=1e-9)
        np.testing.assert_allclose(_masses(rec), _masses(events), atol=1e-9)
    np.testing.assert_allclose(_masses(constrained.sum(axis=1)), mass, atol=1e-8)
    spread = np.std(_masses(free.sum(axis=1)) - mass)
    assert 1e-3 < spread < 0.05  # a few MeV without the constraint
    # the constraint improves the two-body masses
    for i, j in [(0, 1), (2, 3)]:
        true = invariant(events, i, j)
        assert np.std(invariant(constrained, i, j) - true) < np.std(
            invariant(free, i, j) - true
        )


def test_generator_keeps_lab_momenta(subset_model, acceptance):
    sampler = AmplitudeSampler(subset_model, estimate_size=50_000, bunch_size=50_000)
    parameters = MixingParameters(0.03, 0.025, 0.005, -0.003)
    plain = MixingGenerator(sampler, parameters, tau_min=1.0, tau_max=10.0)
    with_lab = MixingGenerator(
        sampler, parameters, tau_min=1.0, tau_max=10.0, keep_lab=True
    )
    a = plain.generate(D0, 300, 9, acceptance=acceptance)
    b = with_lab.generate(D0, 300, 9, acceptance=acceptance)
    assert a.lab is None
    np.testing.assert_array_equal(a.events, b.events)
    np.testing.assert_array_equal(a.tau, b.tau)
    assert b.lab.shape == (300, 4, 4)
    rest = reconstruct(b.lab, np.zeros((300, 4, 3)), MomentumResolution(scale=0))
    for i, j in [(0, 1), (2, 3), (0, 3)]:
        np.testing.assert_allclose(
            invariant(rest, i, j), invariant(b.events, i, j), atol=1e-9
        )


def test_smeared_normalisation(subset_model, acceptance):
    other = LHCbAcceptance(
        acceptance.config.with_overrides({"ip_resolution.scale": 1.05})
    )
    kwargs = {"tau_min": 1.0, "tau_max": 10.0, "bunch_size": 20_000}
    plain = shared_normalisation_moments(
        subset_model, 3000, 11, {"a": acceptance, "b": other}, **kwargs
    )
    zero = MomentumResolution(scale=0)
    nominal = MomentumResolution()
    mixed = shared_normalisation_moments(
        subset_model,
        3000,
        11,
        {"a": acceptance, "b": other, "a0": acceptance, "a1": acceptance},
        smearing={"a0": zero, "a1": nominal},
        **kwargs,
    )
    # the other models are unchanged (common random numbers)
    for key in ("a", "b"):
        np.testing.assert_array_equal(mixed[key].aa, plain[key].aa)
        np.testing.assert_array_equal(mixed[key].tau_powers, plain[key].tau_powers)
    # without resolution the reconstruction changes nothing; with it, only the amplitudes
    np.testing.assert_allclose(mixed["a0"].aa, plain["a"].aa, rtol=1e-8)
    np.testing.assert_allclose(mixed["a0"].ab, plain["a"].ab, rtol=1e-8, atol=1e-12)
    np.testing.assert_array_equal(mixed["a1"].tau_powers, plain["a"].tau_powers)
    assert not np.allclose(mixed["a1"].aa, plain["a"].aa, rtol=1e-6)
    np.testing.assert_allclose(mixed["a1"].aa, plain["a"].aa, rtol=0.05)
