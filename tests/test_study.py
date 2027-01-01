"""Phase 7: scenarios and the study driver."""

import dataclasses
import functools
import json
import operator
from pathlib import Path

import numpy as np
import pytest

from conftest import SUBSET
from d02hhhh_toys.acceptance import LHCbAcceptance
from d02hhhh_toys.generate import ToySample
from d02hhhh_toys.moments import decay_time_moments
from d02hhhh_toys.normalisation import (
    normalisation_moments,
    normalisation_sample,
    shared_normalisation_moments,
)
from d02hhhh_toys.resolution import MomentumResolution, reconstruct
from d02hhhh_toys.study import (
    CLOSURE,
    SMEARED,
    Scenario,
    StudyConfig,
    acceptance_key,
    base_chunks,
    base_moments,
    convolved_bilinears,
    generation_key,
    load_moments,
    measured_data,
    norm_chunks,
    norm_key,
    norm_offset,
    read_records,
    resolution_draws,
    run_study,
    save_moments,
    scenario_normalisation,
    summarise_records,
)

CONFIGS = Path(__file__).parents[1] / "configs"
TRUTH = {"x_cp_mix": 0.03, "y_cp_mix": 0.025, "dx_mix": 0.005, "dy_mix": -0.003}


def make_config(**changes):
    values = {
        "name": "test",
        "truth": TRUTH,
        "n_per_tag": 500,
        "n_norm": 6000,
        "n_toys": 2,
        "seed": 3,
        "acceptance": str(CONFIGS / "acceptance" / "base.yaml"),
        "chains": SUBSET,
        "scenarios": [
            {"name": CLOSURE, "mode": "full"},
            {"name": "factorised", "mode": "factorised"},
            {"name": "ignore_time", "mode": "ignore_time"},
            {"name": "ignore_ps", "mode": "ignore_ps"},
            {"name": "none", "mode": "none"},
            {
                "name": "ip+5%",
                "mode": "full",
                "overrides": {"ip_resolution.scale": 1.05},
            },
        ],
        "norm_check_parts": 2,
        "norm_chunk": 2000,
    }
    values.update(changes)
    return StudyConfig(**values)


def test_config_validation():
    with pytest.raises(ValueError, match="closure"):
        make_config(scenarios=[{"name": "full", "mode": "full"}])
    with pytest.raises(ValueError, match="closure"):
        make_config(
            scenarios=[
                {
                    "name": CLOSURE,
                    "mode": "full",
                    "overrides": {"ip_resolution.scale": 2},
                }
            ]
        )
    with pytest.raises(ValueError, match="mode"):
        Scenario("x", "partial")
    with pytest.raises(ValueError, match="Duplicate"):
        make_config(scenarios=[{"name": CLOSURE}, {"name": CLOSURE}])
    with pytest.raises(KeyError):
        make_config(truth={"x": 0.01})
    with pytest.raises(ValueError, match="tau_min"):
        make_config(tau_min=12.0, tau_max=10.0)
    with pytest.raises(ValueError, match="kstar_fraction"):
        make_config(kstar_fraction=1.0)


def test_shipped_study_configs():
    for name in (
        "default",
        "default_extremes",
        "inflated",
        "inflated_no_cpv",
        "charge_asymmetry",
        "charge_asymmetry_inflated",
        "window_default",
        "window_inflated",
        "window_inflated_no_cpv",
        "resolution_default",
        "resolution_inflated",
        "resolution_default_refit",
        "resolution_inflated_refit",
        "ps_resolution_default",
        "ps_resolution_inflated",
        "smoke",
    ):
        config = StudyConfig.from_yaml(CONFIGS / "study" / f"{name}.yaml")
        truth = config.true_acceptance()
        for scenario in config.scenarios:
            truth.with_overrides(scenario.overrides)  # every override applies


RESOLUTION_SCENARIOS = [
    {"name": CLOSURE, "mode": "full"},
    {"name": "res", "mode": "full", "time_resolution": 0.05},
    {"name": "res_wide", "mode": "full", "time_resolution": 0.06},
]


def test_resolution_config():
    with pytest.raises(ValueError, match="closure"):
        make_config(
            scenarios=[{"name": CLOSURE, "mode": "full", "time_resolution": 0.05}]
        )
    with pytest.raises(ValueError, match="time_resolution"):
        Scenario("x", time_resolution=-0.1)
    with pytest.raises(ValueError, match="proposal"):
        make_config(scenarios=RESOLUTION_SCENARIOS, norm_method="proposal")
    plain = make_config(tau_min=1.0, tau_max=10.0)
    assert plain.generation_window() == (1.0, 10.0)
    config = make_config(tau_min=1.0, tau_max=10.0, scenarios=RESOLUTION_SCENARIOS)
    # 5 sigma_t of the largest resolution on each side (C22)
    np.testing.assert_allclose(config.generation_window(), (0.7, 10.3))
    assert make_config(scenarios=RESOLUTION_SCENARIOS).generation_window()[0] == 0.0
    # the toys of a study without resolution keep their key; a wider window changes it
    assert generation_key(plain)["tau_min"] == 1.0
    assert generation_key(config) != generation_key(plain)


def _fake_toys(n=10_000, seed=1):
    rng = np.random.default_rng(seed)
    return {
        tag: ToySample(
            tag,
            np.zeros((n, 4, 4)),
            rng.uniform(0.7, 10.3, n),
            rng.normal(size=n) + 0j,
            rng.normal(size=n) + 0j,
        )
        for tag in (1, -1)
    }


def test_measured_decay_times():
    config = make_config(tau_min=1.0, tau_max=10.0, scenarios=RESOLUTION_SCENARIOS)
    toys = _fake_toys()
    draws = resolution_draws(config, 4, toys)
    again = resolution_draws(config, 4, toys)
    for tag, toy in toys.items():
        np.testing.assert_array_equal(draws[tag], again[tag])
        assert len(draws[tag]) == len(toy)
        assert abs(draws[tag].std() - 1) < 0.03
    assert not np.array_equal(draws[1], resolution_draws(config, 5, toys)[1])
    ideal = measured_data(config, toys, 0.0, draws)
    smeared = measured_data(config, toys, 0.05, draws)
    for tag, toy in toys.items():
        inside = (toy.tau >= 1.0) & (toy.tau < 10.0)
        np.testing.assert_array_equal(ideal[tag].tau, toy.tau[inside])
        tau = toy.tau + 0.05 * draws[tag]
        keep = (tau >= 1.0) & (tau < 10.0)
        np.testing.assert_array_equal(smeared[tag].tau, tau[keep])
        np.testing.assert_array_equal(smeared[tag].amplitude, toy.amplitude[keep])
        np.testing.assert_array_equal(
            smeared[tag].amplitude_bar, toy.amplitude_bar[keep]
        )
    # without a resolution and a wider window, the toys are used as they are
    plain = make_config(tau_min=1.0, tau_max=10.0)
    (same,) = measured_data(plain, {1: toys[1]}, 0.0, None).values()
    assert same.tau is toys[1].tau


@pytest.fixture(scope="module")
def norms(subset_model):
    config = make_config()
    return {
        s.name: scenario_normalisation(subset_model, config, s)
        for s in config.scenarios
    }


def test_norm_chunks():
    config = make_config(n_norm=6001, norm_chunk=2000, norm_check_parts=2)
    sizes = norm_chunks(config)
    assert len(sizes) == 4  # a multiple of the parts
    assert sum(sizes) == 6001
    assert max(sizes) - min(sizes) <= 1
    assert len(norm_chunks(make_config(norm_check_parts=0))) == 3


def test_scenario_normalisation_modes(subset_model, norms):
    config = make_config()
    full, none = norms[CLOSURE], norms["none"]
    acceptance = LHCbAcceptance(config.true_acceptance())
    direct = functools.reduce(
        operator.add,
        (
            normalisation_moments(
                subset_model, size, [config.seed, 1, i], acceptance=acceptance
            )
            for i, size in enumerate(norm_chunks(config))
        ),
    )
    assert full.count == config.n_norm
    np.testing.assert_allclose(full.aa, direct.aa, rtol=1e-12)
    assert full.mean_tau_powers[1] > 1.5  # the acceptance removes short decay times
    # factorised: the accepted points, with the accepted decay times made independent
    f = norms["factorised"]
    np.testing.assert_array_equal(f.aa[0], full.aa[0])
    np.testing.assert_allclose(f.aa[3], full.aa[0] * full.mean_tau_powers[3])
    # ignore_time: the accepted points with decay times from e^-tau
    t = norms["ignore_time"]
    np.testing.assert_allclose(
        t.ab[2], full.ab[0] * decay_time_moments(config.tau_max, 2)[2]
    )
    # ignore_ps: the points without acceptance, with the accepted decay times
    p = norms["ignore_ps"]
    np.testing.assert_array_equal(p.bb[0], none.bb[0])
    np.testing.assert_allclose(p.mean_tau_powers, full.mean_tau_powers)
    assert abs(none.mean_tau_powers[1] - 1) < 4 / np.sqrt(none.count)


def test_common_random_numbers(subset_model):
    """An override changes few of the accepted events: most decay times are shared."""
    config = make_config()
    true = config.true_acceptance()
    taus = [
        normalisation_sample(
            subset_model,
            3000,
            [config.seed, 1, 0],
            acceptance=LHCbAcceptance(true.with_overrides(overrides)),
        ).tau
        for overrides in ({}, {"ip_resolution.scale": 1.05})
    ]
    assert np.isin(taus[1], taus[0]).mean() > 0.8


def test_parts_and_chunks(subset_model):
    config = make_config(n_norm=4000, norm_chunk=1000, norm_check_parts=2)
    chunks = {
        i: base_chunks(subset_model, config, ["{}"], i)["{}"]
        for i in range(len(norm_chunks(config)))
    }
    total, parts = base_moments(chunks, 2)
    assert [p.count for p in parts] == [2000, 2000]
    np.testing.assert_allclose((parts[0] + parts[1]).aa, total.aa)
    np.testing.assert_array_equal(parts[1].aa, (chunks[1] + chunks[3]).aa)


def test_shared_base_samples_equal_separate_ones(subset_model):
    """Sharing candidates and amplitudes between acceptance models changes no moment."""
    config = make_config(n_norm=3000, norm_chunk=3000, norm_check_parts=0)
    keys = ['{"ip_resolution.scale": 1.05}', "{}", "none"]
    shared = base_chunks(subset_model, config, keys, 0)
    for key in keys:
        alone = base_chunks(subset_model, config, [key], 0)[key]
        assert shared[key].count == 3000
        for name in ("aa", "bb", "ab", "tau_powers"):
            np.testing.assert_allclose(
                getattr(shared[key], name), getattr(alone, name), rtol=1e-12
            )


def test_moments_round_trip(norms, tmp_path):
    save_moments(norms[CLOSURE], tmp_path / "x.npz")
    back = load_moments(tmp_path / "x.npz")
    for name in ("aa", "bb", "ab", "tau_powers", "weight_sum", "count", "tau_max"):
        np.testing.assert_array_equal(
            getattr(back, name), getattr(norms[CLOSURE], name)
        )
    np.savez(tmp_path / "old.npz", tau=np.ones(3))
    with pytest.raises(ValueError, match="earlier version"):
        load_moments(tmp_path / "old.npz")


def _record(toy, closure, other, parts):
    def fit_result(values):
        return {
            "values": values,
            "errors": dict.fromkeys(values, 2.0),
            "valid": True,
            "fval": 0,
            "nfcn": 1,
        }

    return {
        "toy": toy,
        "results": {CLOSURE: fit_result(closure), "other": fit_result(other)},
        "closure_parts": [fit_result(p) for p in parts],
    }


def test_summary_statistics():
    truth = dict.fromkeys(TRUTH, 0.0)
    names = list(TRUTH)
    records = []
    for toy, c in enumerate((-1.0, 1.0, 3.0)):
        closure = dict.fromkeys(names, c)
        other = dict.fromkeys(names, c + 1.0)  # shift of 1e-3 = 0.5 sigma
        parts = [dict.fromkeys(names, c + 0.2), dict.fromkeys(names, c - 0.2)]
        records.append(_record(toy, closure, other, parts))
    summary = summarise_records(records, truth)
    pulls = summary["closure_pulls"]["x_cp_mix"]
    assert pulls["mean"] == pytest.approx(0.5)  # mean of (-1, 1, 3)/2
    assert pulls["std"] == pytest.approx(1.0)
    shift = summary["shifts"]["other"]["y_cp_mix"]
    assert shift["mean"] == pytest.approx(0.5)
    assert shift["mean_1e3"] == pytest.approx(1.0)
    assert shift["error"] == pytest.approx(0.0)
    # parts shifted by +-0.1 sigma: sd of the two part means 0.141, / sqrt(2) = 0.1
    offset = norm_offset(records)
    assert offset["parts"] == 2
    assert offset["dx_mix"] == pytest.approx(0.1)


@pytest.mark.slow
def test_run_study_and_resume(tmp_path):
    config = make_config()
    summary = run_study(config, tmp_path, workers=2, log=lambda m: None)
    for name in (
        "toys.jsonl",
        "summary.json",
        "config.json",
        "shifts.png",
        "closure_pulls.png",
    ):
        assert (tmp_path / name).exists()
    assert sorted(p.stem for p in (tmp_path / "norm").glob("*.npz")) == sorted(
        [s.name for s in config.scenarios] + [f"{CLOSURE}.part0", f"{CLOSURE}.part1"]
    )
    records = read_records(tmp_path)
    assert [r["toy"] for r in records] == [0, 1]
    assert set(records[0]["results"]) == {s.name for s in config.scenarios}
    assert len(records[0]["closure_parts"]) == 2
    assert summary["n_toys"] == 2
    assert set(summary["shifts"]) == {s.name for s in config.scenarios} - {CLOSURE}
    # resume: more toys, the first two are not redone
    config.n_toys = 3
    lines = []
    run_study(config, tmp_path, workers=1, log=lines.append)
    assert "1 toys to run, 2 already done" in lines
    assert [r["toy"] for r in read_records(tmp_path)] == [0, 1, 2]
    assert json.loads((tmp_path / "summary.json").read_text())["n_toys"] == 3


def test_run_study_in_a_window(tmp_path):
    """The decay-time window and the K* proposal reach the toys and the normalisation."""
    config = make_config(
        tau_min=1.0, tau_max=10.0, kstar_fraction=0.2, n_toys=1, norm_check_parts=0
    )
    run_study(config, tmp_path, store_toys=True, log=lambda m: None)
    toy = np.load(tmp_path / "toys" / "toy_00000.npz")
    for tag in ("d0", "d0bar"):
        assert toy[f"{tag}_tau"].min() >= 1.0
        assert toy[f"{tag}_tau"].max() < 10.0
    norm = load_moments(tmp_path / "norm" / f"{CLOSURE}.npz")
    assert norm.mean_tau_powers[1] > 1.0
    ignore_time = load_moments(tmp_path / "norm" / "ignore_time.npz")
    np.testing.assert_allclose(
        ignore_time.mean_tau_powers, decay_time_moments(10.0, 80, tau_min=1.0)
    )
    (record,) = read_records(tmp_path)
    assert record["results"][CLOSURE]["valid"]
    # toys stored without the window are not reused for it
    with pytest.raises(ValueError, match="other settings"):
        run_study(
            make_config(n_toys=1, norm_check_parts=0),
            tmp_path / "other",
            toys_from=tmp_path,
            log=lambda m: None,
        )


def test_run_study_with_resolution(tmp_path):
    """True decay times in the wider window; each scenario cuts on its own measured time."""
    config = make_config(
        tau_min=1.0,
        tau_max=10.0,
        n_toys=1,
        norm_check_parts=0,
        scenarios=RESOLUTION_SCENARIOS,
    )
    run_study(config, tmp_path, store_toys=True, log=lambda m: None)
    toy = np.load(tmp_path / "toys" / "toy_00000.npz")
    for tag in ("d0", "d0bar"):
        assert 0.7 <= toy[f"{tag}_tau"].min() < 1.0
        assert toy[f"{tag}_tau"].max() < 10.3
    # the normalisation ignores the resolution: the same as the closure's
    closure = load_moments(tmp_path / "norm" / f"{CLOSURE}.npz")
    res = load_moments(tmp_path / "norm" / "res.npz")
    np.testing.assert_array_equal(closure.tau_powers, res.tau_powers)
    (record,) = read_records(tmp_path)
    n_closure = record["results"][CLOSURE]["n_data"]
    assert all(n < config.n_per_tag for n in n_closure)
    assert n_closure == [
        int(((toy[f"{t}_tau"] >= 1.0) & (toy[f"{t}_tau"] < 10.0)).sum())
        for t in ("d0", "d0bar")
    ]
    assert record["results"]["res"]["n_data"] != n_closure
    assert all(r["valid"] for r in record["results"].values())


MOMENTUM_SCENARIOS = [
    {"name": CLOSURE, "mode": "full"},
    {"name": "momentum", "mode": "full", "momentum_resolution": 1.0},
    {"name": "momentum_x2", "mode": "full", "momentum_resolution": 2.0},
    {
        "name": "momentum_norm_unsmeared",
        "mode": "full",
        "momentum_resolution": 1.0,
        "norm_resolution": False,
    },
    {
        "name": "momentum_no_constraint",
        "mode": "full",
        "momentum_resolution": 1.0,
        "mass_constraint": False,
    },
]


def test_momentum_resolution_config():
    with pytest.raises(ValueError, match="closure"):
        make_config(
            scenarios=[{"name": CLOSURE, "mode": "full", "momentum_resolution": 1.0}]
        )
    with pytest.raises(ValueError, match="mode 'full'"):
        Scenario("x", mode="factorised", momentum_resolution=1.0)
    with pytest.raises(ValueError, match="momentum_resolution"):
        Scenario("x", momentum_resolution=-1.0)
    config = make_config(scenarios=MOMENTUM_SCENARIOS)
    assert config.uses_momentum_resolution
    assert generation_key(config) == {**generation_key(make_config()), "lab": True}
    keys = {s.name: norm_key(s) for s in config.scenarios}
    assert keys["momentum_norm_unsmeared"] == keys[CLOSURE]
    assert len(set(keys.values())) == 4
    res = config.momentum_resolution(2.0, False)
    assert (res.scale, res.mass_constraint, res.a) == (2.0, False, 0.005)


def test_run_study_with_momentum_resolution(tmp_path):
    """Toys keep their lab momenta; each scenario reconstructs its own data and normalisation."""
    config = make_config(
        tau_min=1.0,
        tau_max=10.0,
        n_toys=1,
        norm_check_parts=0,
        scenarios=MOMENTUM_SCENARIOS,
    )
    run_study(config, tmp_path, store_toys=True, log=lambda m: None)
    toy = np.load(tmp_path / "toys" / "toy_00000.npz")
    assert toy["d0_lab"].shape == (config.n_per_tag, 4, 4)
    closure = load_moments(tmp_path / "norm" / f"{CLOSURE}.npz")
    unsmeared = load_moments(tmp_path / "norm" / "momentum_norm_unsmeared.npz")
    smeared = load_moments(tmp_path / "norm" / "momentum.npz")
    np.testing.assert_array_equal(unsmeared.aa, closure.aa)
    np.testing.assert_array_equal(smeared.tau_powers, closure.tau_powers)
    assert not np.array_equal(smeared.aa, closure.aa)
    (record,) = read_records(tmp_path)
    assert all(r["valid"] for r in record["results"].values())
    assert all(
        r["n_data"] == [config.n_per_tag] * 2 for r in record["results"].values()
    )
    values = {name: r["values"]["y_cp_mix"] for name, r in record["results"].items()}
    # same data for the two normalisations, different fits; the closure is unaffected
    assert values["momentum"] != values["momentum_norm_unsmeared"]
    assert len(set(values.values())) == len(values)
    # a refit of the stored toys gives the same results
    run_study(config, tmp_path / "again", toys_from=tmp_path, log=lambda m: None)
    (again,) = read_records(tmp_path / "again")
    for name, r in record["results"].items():
        assert again["results"][name]["values"] == r["values"]


COMBINED_SCENARIOS = [
    {"name": CLOSURE, "mode": "full"},
    {"name": "time", "mode": "full", "time_resolution": 0.05},
    {"name": "momentum", "mode": "full", "momentum_resolution": 1.0},
    {
        "name": "both",
        "mode": "full",
        "time_resolution": 0.05,
        "momentum_resolution": 1.0,
    },
    {
        "name": "both_x2",
        "mode": "full",
        "time_resolution": 0.10,
        "momentum_resolution": 2.0,
    },
]


@pytest.mark.parametrize("truth", ["default", "inflated"])
def test_combined_resolution_configs(truth):
    """The Phase 14 configs (C25): ceiling 3.5, window [0.5, 10.5), both resolutions."""
    config = StudyConfig.from_yaml(
        CONFIGS / "study" / f"combined_resolution_{truth}.yaml"
    )
    assert config.sampler_maximum == 3.5
    assert config.kstar_fraction == 0.2
    np.testing.assert_allclose(config.generation_window(), (0.5, 10.5))
    both = {s.name: s.data_key for s in config.scenarios}
    assert both["both_nominal"] == (0.05, 1.0, True, 0.0, False, 0.0)
    assert both["both_x2"] == (0.10, 2.0, True, 0.0, False, 0.0)
    assert len(set(both.values())) == len(both)


def test_run_study_with_both_resolutions(tmp_path):
    """Time and momentum resolution in the same data: the time cut of the first, the points of the second."""
    config = make_config(
        tau_min=1.0,
        tau_max=10.0,
        n_toys=1,
        norm_check_parts=0,
        scenarios=COMBINED_SCENARIOS,
    )
    np.testing.assert_allclose(config.generation_window(), (0.5, 10.5))
    run_study(config, tmp_path, store_toys=True, log=lambda m: None)
    toy = np.load(tmp_path / "toys" / "toy_00000.npz")
    for tag in ("d0", "d0bar"):
        assert 0.5 <= toy[f"{tag}_tau"].min() < 0.7
        assert toy[f"{tag}_tau"].max() < 10.5
    # the time resolution leaves the normalisation alone; the momentum one sets it
    norm = {
        name: load_moments(tmp_path / "norm" / f"{name}.npz")
        for name in (CLOSURE, "time", "momentum", "both")
    }
    np.testing.assert_array_equal(norm["time"].aa, norm[CLOSURE].aa)
    np.testing.assert_array_equal(norm["both"].aa, norm["momentum"].aa)
    assert not np.array_equal(norm["both"].aa, norm[CLOSURE].aa)
    (record,) = read_records(tmp_path)
    results = record["results"]
    assert all(r["valid"] for r in results.values())
    # the momentum resolution does not move tau: the same events as the time one alone
    assert results["both"]["n_data"] == results["time"]["n_data"]
    assert results["time"]["n_data"] != results[CLOSURE]["n_data"]
    assert results["momentum"]["n_data"] == results[CLOSURE]["n_data"]
    values = {name: r["values"]["y_cp_mix"] for name, r in results.items()}
    assert len(set(values.values())) == len(values)
    # a refit of the stored toys gives the same results
    run_study(config, tmp_path / "again", toys_from=tmp_path, log=lambda m: None)
    (again,) = read_records(tmp_path / "again")
    for name, r in results.items():
        assert again["results"][name]["values"] == r["values"]


def test_stored_toys_are_refitted(tmp_path):
    first, second = tmp_path / "first", tmp_path / "second"
    config = make_config(scenarios=[{"name": CLOSURE, "mode": "full"}], n_toys=2)
    run_study(config, first, store_toys=True, log=lambda m: None)
    assert sorted(p.name for p in (first / "toys").iterdir()) == [
        "toy_00000.npz",
        "toy_00001.npz",
    ]
    # new scenarios on the same toys: identical closure fits, nothing generated
    more = make_config(
        scenarios=[
            {"name": CLOSURE, "mode": "full"},
            {"name": "factorised", "mode": "factorised"},
        ],
        n_toys=2,
    )
    run_study(more, second, toys_from=first, log=lambda m: None)
    a, b = read_records(first), read_records(second)
    for x, y in zip(a, b, strict=True):
        assert x["toy_source"] == "generated"
        assert y["toy_source"].endswith(f"toy_{y['toy']:05d}.npz")
        assert x["results"][CLOSURE]["values"] == y["results"][CLOSURE]["values"]
    assert not (second / "toys").exists()
    # toys of another truth are refused
    other = make_config(
        scenarios=[{"name": CLOSURE, "mode": "full"}],
        n_toys=1,
        truth={**TRUTH, "y_cp_mix": 2 * TRUTH["y_cp_mix"]},
    )
    with pytest.raises(ValueError, match="other settings"):
        run_study(other, tmp_path / "third", toys_from=first, log=lambda m: None)


def test_report_tables(tmp_path):
    from d02hhhh_toys.report import report

    config = make_config(n_toys=2, norm_check_parts=0)
    run_study(config, tmp_path / "a", log=lambda m: None)
    text = report([str(tmp_path / "a")], ["factorised"])
    assert "## Closure" in text
    assert "| factorised | a |" in text
    assert "ip+5%" not in text
    assert "10⁻³" in report([str(tmp_path / "a")], absolute=True)
    # a scenario missing from the first study keeps its name in the later ones
    summary = json.loads((tmp_path / "a" / "summary.json").read_text())
    summary["shifts"] = {"only_b": summary["shifts"]["factorised"]}
    (tmp_path / "b").mkdir()
    (tmp_path / "b" / "summary.json").write_text(json.dumps(summary))
    summary["shifts"] = {}
    (tmp_path / "c").mkdir()
    (tmp_path / "c" / "summary.json").write_text(json.dumps(summary))
    assert "| only_b | b |" in report([str(tmp_path / d) for d in "cb"])


# --- corrections of the resolutions (C27)


def test_correction_scenarios():
    with pytest.raises(ValueError, match="time_correction needs"):
        Scenario("x", time_correction=True)
    with pytest.raises(ValueError, match="momentum_correction needs"):
        Scenario("x", momentum_correction=True)
    with pytest.raises(ValueError, match="correction_scale"):
        Scenario("x", time_resolution=0.05, time_correction=True, correction_scale=0)
    with pytest.raises(ValueError, match="correction_copies"):
        make_config(correction_copies=0)
    with pytest.raises(ValueError, match="even correction_copies"):
        make_config(correction_copies=3, correction_jackknife=True)
    both = Scenario(
        "both",
        time_resolution=0.05,
        momentum_resolution=1.0,
        time_correction=True,
        momentum_correction=True,
        correction_scale=0.8,
    )
    assert both.data_key == (0.05, 1.0, True, 0.8, False, 0.0)
    np.testing.assert_allclose(both.assumed_time_resolution, 0.04)
    # B2 normalises with the true kinematics, B1 smears the decay times
    spec = json.loads(norm_key(both).removeprefix(SMEARED))
    assert spec == {"overrides": {}, "time_resolution": both.assumed_time_resolution}
    momentum = Scenario("m", momentum_resolution=1.0, momentum_correction=True)
    assert norm_key(momentum) == acceptance_key({})
    assert momentum.data_key == (0.0, 1.0, True, 1.0, False, 0.0)


def test_time_smeared_normalisation(subset_model):
    """A model without smearing cuts the true decay time; a smeared one cuts the measured time and has its moments there."""
    keys = {"plain": None, "zero": None, "smeared": None}
    kwargs = {"tau_min": 1.0, "tau_max": 10.0, "bunch_size": 3000}
    with pytest.raises(ValueError, match="draw_window"):
        shared_normalisation_moments(
            subset_model, 2000, 5, keys, time_smearing={"smeared": 0.1}, **kwargs
        )
    moments = shared_normalisation_moments(
        subset_model,
        2000,
        5,
        keys,
        time_smearing={"zero": 0.0, "smeared": 0.1},
        draw_window=(0.5, 10.5),
        **kwargs,
    )
    np.testing.assert_array_equal(moments["zero"].aa, moments["plain"].aa)
    assert not np.array_equal(moments["smeared"].aa, moments["plain"].aa)
    assert moments["smeared"].count == moments["plain"].count == 2000
    # a strongly smeared sample: measured decay times in the window, more of them high
    wide = shared_normalisation_moments(
        subset_model,
        2000,
        5,
        keys,
        time_smearing={"smeared": 1.0},
        draw_window=(0.0, 15.0),
        **kwargs,
    )
    assert wide["smeared"].tau_max < 10.0
    mean_tau = {k: m.mean_tau_powers[1] for k, m in wide.items()}
    assert mean_tau["plain"] > 1.9  # e^-tau on [1, 10): 2 - 9 e^-9 / (1 - e^-9)
    assert mean_tau["smeared"] > mean_tau["plain"] + 0.1
    # C30: the same events, with the moments at the measured decay time minus sigma_t^2
    shifted = shared_normalisation_moments(
        subset_model,
        2000,
        5,
        keys,
        time_smearing={"zero": 0.0, "smeared": 0.1},
        draw_window=(0.5, 10.5),
        clock_shift=True,
        **kwargs,
    )
    np.testing.assert_array_equal(shifted["plain"].aa, moments["plain"].aa)
    np.testing.assert_array_equal(shifted["zero"].aa, moments["zero"].aa)
    assert shifted["smeared"].count == 2000
    np.testing.assert_allclose(
        shifted["smeared"].mean_tau_powers[1],
        moments["smeared"].mean_tau_powers[1] - 0.01,
        rtol=1e-12,
    )


def test_convolved_bilinears(subset_model, tmp_path):
    """Without resolution the average is the bilinears of the point; the copies are reproducible."""
    config = make_config(
        n_toys=1,
        norm_check_parts=0,
        scenarios=[
            {"name": CLOSURE, "mode": "full"},
            {"name": "m", "mode": "full", "momentum_resolution": 1.0},
        ],
    )
    run_study(config, tmp_path, store_toys=True, log=lambda m: None)
    lab = np.load(tmp_path / "toys" / "toy_00000.npz")["d0_lab"][:300]
    point = MomentumResolution(scale=1e-9)
    a, a_bar = subset_model.amplitudes(reconstruct(lab, np.zeros((300, 4, 3)), point))
    aa, bb, ab = convolved_bilinears(subset_model, lab, point, 2, [1])
    np.testing.assert_allclose(aa, np.abs(a) ** 2, rtol=1e-6)
    np.testing.assert_allclose(bb, np.abs(a_bar) ** 2, rtol=1e-6)
    np.testing.assert_allclose(ab, np.conj(a) * a_bar, rtol=1e-6, atol=1e-12)
    nominal = MomentumResolution()
    first = convolved_bilinears(subset_model, lab, nominal, 3, [1])
    again = convolved_bilinears(subset_model, lab, nominal, 3, [1])
    for x, y in zip(first, again, strict=True):
        np.testing.assert_array_equal(x, y)
    assert not np.allclose(first[0], aa)
    # a subset of events sees the draws of those events
    keep = np.zeros(300, dtype=bool)
    keep[::3] = True
    part = convolved_bilinears(subset_model, lab[keep], nominal, 3, [1], keep)
    np.testing.assert_allclose(part[0], first[0][keep], rtol=1e-12)
    # C30: the two halves of the copies average to all of them
    with pytest.raises(ValueError, match="even number"):
        convolved_bilinears(subset_model, lab, nominal, 3, [1], halves=True)
    whole = convolved_bilinears(subset_model, lab, nominal, 4, [1])
    halves = convolved_bilinears(subset_model, lab, nominal, 4, [1], halves=True)
    assert len(halves) == 6
    for k in range(3):
        np.testing.assert_allclose(
            (halves[k] + halves[k + 3]) / 2, whole[k], rtol=1e-12, atol=1e-15
        )
    assert not np.allclose(halves[0], halves[3])


CORRECTED_SCENARIOS = [
    *COMBINED_SCENARIOS[:4],
    {
        "name": "time_corrected",
        "mode": "full",
        "time_resolution": 0.05,
        "time_correction": True,
    },
    {
        "name": "momentum_corrected",
        "mode": "full",
        "momentum_resolution": 1.0,
        "momentum_correction": True,
    },
    {
        "name": "both_corrected",
        "mode": "full",
        "time_resolution": 0.05,
        "momentum_resolution": 1.0,
        "time_correction": True,
        "momentum_correction": True,
    },
    {
        "name": "both_corrected_0.8",
        "mode": "full",
        "time_resolution": 0.05,
        "momentum_resolution": 1.0,
        "time_correction": True,
        "momentum_correction": True,
        "correction_scale": 0.8,
    },
]


def test_run_study_with_corrections(tmp_path):
    """B1 changes only the normalisation, B2 only the data term (C27)."""
    config = make_config(
        tau_min=1.0,
        tau_max=10.0,
        n_toys=1,
        norm_check_parts=0,
        correction_copies=3,
        scenarios=CORRECTED_SCENARIOS,
    )
    run_study(config, tmp_path, store_toys=True, log=lambda m: None)
    norm = {
        s["name"]: load_moments(tmp_path / "norm" / f"{s['name']}.npz")
        for s in CORRECTED_SCENARIOS
    }
    np.testing.assert_array_equal(norm["momentum_corrected"].aa, norm[CLOSURE].aa)
    np.testing.assert_array_equal(norm["both_corrected"].aa, norm["time_corrected"].aa)
    assert not np.array_equal(norm["time_corrected"].aa, norm[CLOSURE].aa)
    assert not np.array_equal(norm["both_corrected_0.8"].aa, norm["both_corrected"].aa)
    (record,) = read_records(tmp_path)
    results = record["results"]
    assert all(r["valid"] for r in results.values())
    n_data = {name: r["n_data"] for name, r in results.items()}
    assert n_data["time_corrected"] == n_data["time"]
    assert n_data["momentum_corrected"] == n_data[CLOSURE]
    assert n_data["both_corrected"] == n_data["both"]
    values = {name: r["values"]["y_cp_mix"] for name, r in results.items()}
    assert len(set(values.values())) == len(values)
    # a refit of the stored toys gives the same results
    run_study(config, tmp_path / "again", toys_from=tmp_path, log=lambda m: None)
    (again,) = read_records(tmp_path / "again")
    for name, r in results.items():
        assert again["results"][name]["values"] == r["values"]
    # C30 on the same toys: the clock shift moves only the time-corrected normalisation
    # and fits; the uncorrected scenarios are unchanged
    refined = dataclasses.replace(
        config, correction_copies=4, correction_jackknife=True, clock_shift=True
    )
    run_study(refined, tmp_path / "c30", toys_from=tmp_path, log=lambda m: None)
    shifted = {
        s["name"]: load_moments(tmp_path / "c30" / "norm" / f"{s['name']}.npz")
        for s in CORRECTED_SCENARIOS
    }
    np.testing.assert_array_equal(shifted[CLOSURE].aa, norm[CLOSURE].aa)
    np.testing.assert_allclose(
        shifted["time_corrected"].mean_tau_powers[1],
        norm["time_corrected"].mean_tau_powers[1] - 0.05**2,
        rtol=1e-12,
    )
    (c30,) = read_records(tmp_path / "c30")
    for name in (CLOSURE, "time", "momentum", "both"):
        assert c30["results"][name]["values"] == results[name]["values"]
    for name in ("time_corrected", "momentum_corrected", "both_corrected"):
        assert c30["results"][name]["valid"]
        assert c30["results"][name]["n_data"] == n_data[name]
        assert c30["results"][name]["values"] != results[name]["values"]


# --- secondary D0 (C28)

SECONDARY_SCENARIOS = [
    {"name": CLOSURE, "mode": "full"},
    {"name": "secondary_ignored", "mode": "full", "secondaries": True},
    {
        "name": "secondary_ignored_ipchi2_4",
        "mode": "full",
        "secondaries": True,
        "d0_ipchi2_max": 4.0,
    },
]


def secondary_config(**changes):
    values = {
        "acceptance": str(CONFIGS / "acceptance" / "d0_ipchi2.yaml"),
        "tau_min": 1.0,
        "tau_max": 10.0,
        "n_toys": 1,
        "norm_check_parts": 0,
        "secondary": {},
        "secondary_fraction": 0.1,
        "scenarios": SECONDARY_SCENARIOS,
    }
    return make_config(**{**values, **changes})


def test_secondary_config():
    with pytest.raises(ValueError, match="'secondary' block"):
        make_config(scenarios=SECONDARY_SCENARIOS)
    with pytest.raises(ValueError, match="secondary_fraction"):
        secondary_config(secondary_fraction=1.5)
    with pytest.raises(ValueError, match="resolutions"):
        secondary_config(
            scenarios=[
                *SECONDARY_SCENARIOS,
                {"name": "t", "mode": "full", "time_resolution": 0.05},
            ]
        )
    config = secondary_config()
    assert config.n_secondary_per_tag == round(500 * 0.1 / 0.9)
    tight = Scenario("t", secondaries=True, d0_ipchi2_max=4.0)
    assert norm_key(tight) == acceptance_key({"offline.d0_ipchi2_max": 4.0})
    assert generation_key(config)["secondary_fraction"] == 0.1


def test_run_study_with_secondaries(tmp_path):
    """Secondaries are added to the data of their scenarios; the closure is prompt only."""
    config = secondary_config()
    run_study(config, tmp_path, store_toys=True, log=lambda m: None)
    toy = np.load(tmp_path / "toys" / "toy_00000.npz")
    n_sec = config.n_secondary_per_tag
    for tag in ("d0", "d0bar"):
        assert len(toy[f"{tag}_sec_tau"]) == n_sec
        assert np.all(toy[f"{tag}_sec_d0_ipchi2"] < 9)
        assert np.all(toy[f"{tag}_d0_ipchi2"] < 9)
        assert toy[f"{tag}_sec_tau"].min() >= 1.0
        assert np.mean(toy[f"{tag}_sec_tau"] - toy[f"{tag}_sec_tau_true"]) > 0.1
        # prompt: measured and true decay times agree
        np.testing.assert_array_equal(toy[f"{tag}_tau_true"], toy[f"{tag}_tau"])
    (record,) = read_records(tmp_path)
    results = record["results"]
    assert all(r["valid"] for r in results.values())
    n_closure = results[CLOSURE]["n_data"]
    assert results["secondary_ignored"]["n_data"] == [n + n_sec for n in n_closure]
    tight = results["secondary_ignored_ipchi2_4"]["n_data"]
    loose = results["secondary_ignored"]["n_data"]
    assert all(t < n for t, n in zip(tight, loose, strict=True))
    # the tighter cut has its own normalisation
    norm = {
        name: load_moments(tmp_path / "norm" / f"{name}.npz")
        for name in (CLOSURE, "secondary_ignored", "secondary_ignored_ipchi2_4")
    }
    np.testing.assert_array_equal(norm["secondary_ignored"].aa, norm[CLOSURE].aa)
    assert norm["secondary_ignored_ipchi2_4"].count == norm[CLOSURE].count
    assert not np.array_equal(norm["secondary_ignored_ipchi2_4"].aa, norm[CLOSURE].aa)
    # refit of the stored toys
    run_study(config, tmp_path / "again", toys_from=tmp_path, log=lambda m: None)
    (again,) = read_records(tmp_path / "again")
    for name, r in results.items():
        assert again["results"][name]["values"] == r["values"]


def test_secondary_profile(tmp_path):
    """The secondary fraction follows f(tau) = offset + quadratic tau^2 (C31)."""
    profile = {"offset": 0.05, "quadratic": 0.005}
    with pytest.raises(ValueError, match="offset"):
        secondary_config(secondary_profile={"offset": 0.05})
    with pytest.raises(ValueError, match="below 1"):
        secondary_config(secondary_profile={"offset": 0.05, "quadratic": 0.1})
    config = secondary_config(secondary_profile=profile)
    assert generation_key(config)["secondary_profile"] == profile
    assert "secondary_profile" not in generation_key(secondary_config())
    np.testing.assert_allclose(config.profile_weight(np.array([10.0])), 1.0)
    run_study(config, tmp_path, store_toys=True, log=lambda m: None)
    toy = np.load(tmp_path / "toys" / "toy_00000.npz")
    for tag in ("d0", "d0bar"):
        expected = round(float(config.profile_odds(toy[f"{tag}_tau"]).sum()))
        assert len(toy[f"{tag}_sec_tau"]) == expected
        # the profile moves the secondaries to later times than the prompt decays
        assert toy[f"{tag}_sec_tau"].mean() > toy[f"{tag}_tau"].mean() + 0.3
