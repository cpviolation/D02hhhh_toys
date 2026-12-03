"""Phase 12 diagnostics: invariant-mass resolution of the momentum-resolution models (C23).

Generates D0 toys of the full model after the default acceptance, with their laboratory
momenta, reconstructs them with several resolution models, and writes
docs/notes/figures/ps_resolution_*.png. Prints the numbers quoted in
docs/notes/ps_resolution.md.

    .venv/bin/python scripts/resolution_diagnostics.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from d02hhhh_toys.acceptance import AcceptanceConfig, LHCbAcceptance
from d02hhhh_toys.generate import AmplitudeSampler, MixingGenerator
from d02hhhh_toys.model import AmplitudeModel
from d02hhhh_toys.plotting import CATEGORICAL, TEXT, style_axes
from d02hhhh_toys.resolution import MomentumResolution, _masses, reconstruct
from d02hhhh_toys.timeevolution import D0, MixingParameters

ROOT = Path(__file__).parents[1]
FIGURES = ROOT / "docs" / "notes" / "figures"
SIZE = 60_000
PHI = 1.019461
NOMINAL = {"a": 0.005, "b_per_gev": 5e-5, "theta_a_mrad": 0.1, "theta_b_mrad_gev": 1.0}
MODELS = {
    "momentum only": {**NOMINAL, "theta_a_mrad": 0.0, "theta_b_mrad_gev": 0.0},
    "nominal (C23)": NOMINAL,
    "nominal × 2": {**NOMINAL, "scale": 2.0},
    "θ_a = 0.3 mrad (first proposal)": {**NOMINAL, "theta_a_mrad": 0.3},
}
COLOURS = dict(zip(MODELS, CATEGORICAL, strict=False))


def pair(events: np.ndarray, i: int, j: int) -> np.ndarray:
    return _masses(events[:, i] + events[:, j])


def core_width(x: np.ndarray) -> float:
    """Width of the core: the interquartile range / 1.349 (σ for a Gaussian)."""
    q1, q3 = np.quantile(x, [0.25, 0.75])
    return (q3 - q1) / 1.349


def main() -> None:
    model = AmplitudeModel()
    sampler = AmplitudeSampler(model, maximum=5.0, kstar_fraction=0.2)
    generator = MixingGenerator(
        sampler,
        MixingParameters(0.004, 0.006, 0.0, 0.0),
        tau_min=1.0,
        tau_max=10.0,
        keep_lab=True,
    )
    acceptance = LHCbAcceptance(
        AcceptanceConfig.from_yaml(ROOT / "configs/acceptance/base.yaml")
    )
    toy = generator.generate(D0, SIZE, 20261203, acceptance=acceptance)
    draws = np.random.default_rng(1).standard_normal((SIZE, 4, 3))
    p = np.linalg.norm(toy.lab[..., :3], axis=-1)
    print(
        f"track momentum: median {np.median(p):.1f} GeV, 90% below {np.quantile(p, 0.9):.1f} GeV"
    )
    true = {
        "KK": pair(toy.events, 0, 1),
        "pipi": pair(toy.events, 2, 3),
        "Kpi": pair(toy.events, 0, 3),
    }
    near_phi = np.abs(true["KK"] - PHI) < 0.01
    reco = {}
    print(
        "model | constraint | σ m(KK) at φ | σ m(ππ) | σ m(K+π−) | σ m(D0)  [MeV; rms, core]"
    )
    for name, values in MODELS.items():
        for constraint in (True, False):
            res = MomentumResolution(**values, mass_constraint=constraint)
            events = reconstruct(toy.lab, draws, res)
            reco[name, constraint] = events
            d = {
                "KK": (pair(events, 0, 1) - true["KK"])[near_phi],
                "pipi": pair(events, 2, 3) - true["pipi"],
                "Kpi": pair(events, 0, 3) - true["Kpi"],
                "D": _masses(events.sum(axis=1)) - _masses(toy.events.sum(axis=1)),
            }
            cells = " | ".join(
                f"{1e3 * np.std(x):.2f}, {1e3 * core_width(x):.2f}" for x in d.values()
            )
            print(f"{name} | {constraint} | {cells}")

    # residuals
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), layout="constrained")
    panels = [
        (
            "m(K⁺K⁻) − true, |m(K⁺K⁻) − m_φ| < 10 MeV",
            lambda e: (pair(e, 0, 1) - true["KK"])[near_phi],
            True,
            12,
        ),
        ("m(π⁺π⁻) − true", lambda e: pair(e, 2, 3) - true["pipi"], True, 20),
        (
            "m(K⁺K⁻π⁺π⁻) − m_D, without the mass constraint",
            lambda e: _masses(e.sum(axis=1)) - _masses(toy.events.sum(axis=1)),
            False,
            40,
        ),
    ]
    for ax, (title, residual, constraint, limit) in zip(axes, panels, strict=True):
        edges = np.linspace(-limit, limit, 81)
        for name in MODELS:
            ax.hist(
                1e3 * residual(reco[name, constraint]),
                bins=edges,
                histtype="step",
                linewidth=1.6,
                color=COLOURS[name],
                label=name,
                density=True,
            )
        ax.set_xlabel(f"{title} [MeV]", color=TEXT, fontsize=9)
        ax.set_yticks([])
        style_axes(ax)
    axes[0].legend(frameon=False, fontsize=8)
    fig.savefig(FIGURES / "ps_resolution_residuals.png", dpi=150)

    # spectra around the narrow resonances
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), layout="constrained")
    spectra = [
        ("m(K⁺K⁻) [GeV]", lambda e: pair(e, 0, 1), (1.005, 1.035)),
        ("m(π⁺π⁻) [GeV], ρ–ω interference", lambda e: pair(e, 2, 3), (0.76, 0.80)),
        ("m(K⁺π⁻) [GeV]", lambda e: pair(e, 0, 3), (0.80, 1.00)),
    ]
    for ax, (label, mass, (lo, hi)) in zip(axes, spectra, strict=True):
        edges = np.linspace(lo, hi, 61)
        ax.hist(
            mass(toy.events),
            bins=edges,
            histtype="stepfilled",
            color="#d9d9d9",
            label="true",
        )
        for name in ("nominal (C23)", "nominal × 2", "θ_a = 0.3 mrad (first proposal)"):
            ax.hist(
                mass(reco[name, True]),
                bins=edges,
                histtype="step",
                linewidth=1.6,
                color=COLOURS[name],
                label=name,
            )
        ax.set_xlabel(label, color=TEXT)
        ax.set_ylabel("events / bin", color=TEXT)
        style_axes(ax)
    axes[0].legend(frameon=False, fontsize=8)
    fig.savefig(FIGURES / "ps_resolution_spectra.png", dpi=150)


if __name__ == "__main__":
    main()
