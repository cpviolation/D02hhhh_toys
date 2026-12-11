# Decisions

This page records every physics and design choice made in the project. The first part
lists the open questions, each with its options and their impact. The second part
lists the confirmed decisions.

- **Rule:** no physics value (cut, acceptance number, scenario size) is used for
  results until it appears here as confirmed (ground rule 3).
- **Answering:** reply with the decision ID and the option, e.g. *"P1: A"* or *"P2: B
  with 2·10⁴ per tag"*. The decision then moves to the confirmed list, with the date.

## Open decisions

### P29 — Removing the residuals of the resolution corrections (Phase 15)

With C27 and K = 20, the inflated truth (y_CP = 0.025) keeps a y_CP residual of
−0.05 ± 0.02σ (nominal resolutions, criterion 0.05σ) and −0.16 ± 0.03σ (doubled,
criterion 0.1σ). The diagnostics ([note](notes/resolution_correction.md#where-the-inflated-residual-comes-from))
split the doubled case into two parts that add up:

- **momentum, −0.11σ: the finite K.** The log of an average over K copies is biased by
  about −Var/(2K⟨B⟩²). Paired on 20 toys, K = 80 moves y_CP by +0.065 ± 0.010σ against
  K = 20; extrapolated in 1/K, the residual is −0.01σ.
- **time, −0.05σ: the mixing clock.** B1 keeps the mixing terms at the measured τ; the
  convolution puts them at τ − σ_t². The residual grows as σ_t² (−0.014σ → −0.052σ) and
  with y_CP (+0.003σ for the default truth).

| Option | What | Cost | Limits |
|---|---|---|---|
| **A** (recommended) | (1) Remove the 1/K bias by a jackknife over two halves of the copies: per event, ℓ = 2 log R(⟨B⟩_K) − ½[log R(⟨B⟩_{K/2,a}) + log R(⟨B⟩_{K/2,b})]. (2) With a time correction, evaluate the mixing terms of the data and of the normalisation moments at τ − σ_t² (the exact Gaussian convolution of each e^{−aτ} for τ ≫ σ_t). Test: refit the stored toys of both truths (100 each) with K = 20, plus `time_0.10_corrected`. | Two more sets of 3 bilinears per event (memory only; same amplitude evaluations); a few lines for the clock shift. One refit run, about 1 day. | The jackknife removes the 1/K term, not 1/K²; slightly larger per-toy variance. The clock shift needs the assumed σ_t, as B1 already does. |
| B | K = 80 and the clock shift. | Generation 2× longer per toy (1980 s against 940 s for more scenarios); memory 4×. | Leaves −0.03σ (momentum, ×2, 1/K) at 4× the memory. |
| C | Keep C27 as is and quote the residuals as a systematic (≤ 0.05σ at nominal resolutions). | none | The default truth already meets the criterion; the inflated one fails it at ×2. |

Recommendation: **A**. Both fixes are cheap and target causes measured with paired
toys. The unexplained x_CP shift of `time_0.10` (−0.04 ± 0.01σ, not removed by B1) would
be checked in the same run.

## Confirmed decisions

| ID | Date | Decision | Where |
|---|---|---|---|
| C1 | 2026-11-25 | Depend on `aman-examples` at tag `0.1.0` (superseded by C26). Reference `DtoKKpipi_v2.opt` (GPL-2.0-only) through the package, never copy it. | `pyproject.toml`, [inventory](notes/example_inventory.md) |
| C2 | 2026-11-25 | Reuse the AmpGen model, the peaked phase-space generator and the TensorWaves lambdification. Write our own component matrix, CP map, time evolution, likelihood, generator, acceptance emulator and driver. | [inventory](notes/example_inventory.md) |
| C3 | 2026-11-25 | Use our own \|A_f\|²/r accept-reject sampler with a fixed, pre-estimated maximum, not TensorWaves' default generator: that generator accepts each bunch against its own maximum, which biases the sample. | `generate.py`, [conventions](notes/conventions.md) |
| C4 | 2026-11-25 | Keep the model exactly as AmpGen's. Unpaired chains are evaluated explicitly at p̄: 3 chains have no mirror, and the a₁ and K₁ chains have spline knots that differ between the charges. | `model.py`, [conventions](notes/conventions.md) |
| C5 | 2026-11-25 | Use a weighted normalisation sample. | `fit.py`, [normalisation](notes/normalisation.md) |
| C6 | 2026-11-25 | Make the normalisation density the peaked phase space (w = 1/r) by default. `flat` and `proposal` remain as cross-checks. | `normalisation.py` |
| C7 | 2026-11-25 | Apply no baseline offline IPχ² cut (`offline.n_tracks = 0`). Displacement is required at the level of the HLT1 lines. | `configs/acceptance/base.yaml` |
| C8 | 2026-11-25 | Write our own HLT1 lines in the spirit of the inclusive hadron lines. Neither Allen code nor weights are used, so no citation is needed. Using Allen directly remains an option: see [acceptance](notes/acceptance.md#using-the-real-lhcb-hlt1-code-instead). | `acceptance.py` |
| C9 | 2026-11-25 | Use the two-track line by default. The one-track line, the mixture and the box lines are available as alternative configs. | `configs/acceptance/` |
| C10 | 2026-11-25 | Require the decay vertex to be inside the RF foil: ρ < 3.5 mm from the beam line. | `decay_vertex.rho_max_um` |
| C11 | 2026-11-26 | Keep the toy D0 production spectrum and the other toy acceptance values for now. They are to be tuned on Run 3 simulation later. | `configs/acceptance/base.yaml` |
| C12 | 2026-11-26 | Use one branch and one pull request per phase, from Phase 7 on. | [CLAUDE.md](https://github.com/cpviolation/D02hhhh_toys/blob/main/CLAUDE.md) |
| C13 | 2026-11-26 | Evaluate the normalisation from decay-time moments, generated in chunks (Phase 7b), then measure v. | `moments.py`, `variance.py`, [moments](notes/moments.md) |
| C14 | 2026-11-26 | Sizes of the data/simulation differences (was P1, option A): IP resolution scale 1.05 and 0.95; two-track `track_ipchi2_min` 4 → 4.5; `production.pt_scale` 2.5 → 2.3 GeV; `tracking.width` 1.5 → 2.0 GeV. Shifts are assumed linear and can be rescaled. | `configs/study/default.yaml`, `inflated*.yaml` |
| C15 | 2026-11-26 | Normalisation size (was P2, option A): 10⁵ events per tag, n = 4·10⁷, so σ_norm ≈ 0.10σ (y_CP), 0.09σ (Δx). | `n_norm` in `configs/study/*.yaml`, [moments](notes/moments.md) |
| C16 | 2026-11-26 | Inflated cross-check (was P3, option C): run both `inflated.yaml` (x_CP = 30e-3, y_CP = 25e-3, Δx = 5e-3, Δy = −3e-3) and `inflated_no_cpv.yaml` (same, with Δx = Δy = 0). | `configs/study/inflated*.yaml` |
| C17 | 2026-11-27 | Charge asymmetries to model (was P4, option B): kaon and pion detection asymmetries, as per-charge factors 1 ± A_h(p) on the tracking efficiency. No flavour-tag or production asymmetry for now. | `ChargeAsymmetry` in `acceptance.py` |
| C18 | 2026-11-27 | Form and size (was P5, option A): A_h(p) = (ε(h⁺) − ε(h⁻))/(ε(h⁺) + ε(h⁻)) = a_h + b_h/p, with a_K = +0.5%, b_K = +5% GeV, a_π = 0, b_π = +0.5% GeV. Toy values, to be tuned on Run 3 calibration samples. | `configs/acceptance/charge_asymmetric.yaml` |
| C19 | 2026-11-27 | Scenarios (was P6, option A): closure, `no_asymmetry`, `kaon_±20%` (b_K × 1.2, 0.8), `kaon_constant` (A_K = 1% constant, no pion asymmetry), `no_pion_asymmetry`; for the realistic truth and the inflated truth. | `configs/study/charge_asymmetry*.yaml` |
| C20 | 2026-11-29 | Decay-time selection window τ ∈ [1, 10) lifetimes, as the hard cut of an LHCb analysis at the turn-on of the acceptance. τ is generated only inside the window, which is exact without a decay-time resolution. τ_min = 1.0 is provisional: to be updated once the acceptance model changes. Phase 8 is re-run with it. | `configs/study/window_*.yaml` (`tau_min`, `tau_max`) |
| C21 | 2026-11-29 | Generation speed: K*(892)⁰ peaks in the phase-space proposal (`kstar_fraction: 0.2`, a (K⁺π⁻)(K⁻π⁺) generator mixed with the aman-examples one), and the \|A\|²/r ceiling lowered from 6 to 5. | `src/d02hhhh_toys/proposal.py`, `sampler_maximum` |
| C22 | 2026-12-02 | Decay-time resolution (was P7, recommended options): a Gaussian of constant σ_t = 0.05 lifetimes in the data (toy value, to be tuned on Run 3 simulation); the fit ignores it (the normalisation is unchanged); scenarios σ_t = 0.04, 0.05, 0.06 and the Phase 8 data/simulation differences with σ_t = 0.05, all against a closure without resolution on the same toys; the true τ is generated in [1 − 5σ_max, 10 + 5σ_max) = [0.7, 10.3) and the [1, 10) cut is applied to the measured τ. Modelling the resolution in the fit (option C) is left for later if the effect is visible. | `time_resolution` in `configs/study/resolution_*.yaml` |
| C23 | 2026-12-03 | Phase-space (momentum) resolution (was P8: a B, b A, c C, d as proposed; angular constant term amended the same day): per track in the laboratory, Gaussian σ_p/p = 0.5% ⊕ 0.005%·p/GeV and direction σ_θ = 0.1 mrad ⊕ 1 mrad·GeV/p (toy values, to be tuned on Run 3 simulation). The proposed 0.3 mrad gave m(K⁺K⁻) and m(ππ) resolutions about 3× those of LHCb, so it was lowered to 0.1 mrad ([phase-space resolution](notes/ps_resolution.md#the-resolution-model)). Then a D⁰-mass-constrained kinematic fit; the fit evaluates \|A\|² at the reconstructed points without convolution, with a normalisation smeared the same way (reference) or unsmeared (scenario); scenarios: closure without resolution, nominal, ×2, normalisation unsmeared, no mass constraint, on the same toys, realistic and inflated truth. | `resolution.py`, `configs/study/ps_resolution_*.yaml` |
| C24 | 2026-12-03 | \|A\|²/r ceiling lowered from 5 to 3.5 for future studies (`kstar_fraction: 0.2`, default couplings): the supremum over phase space is 3.2585 (local maximisation from 4·10⁸ candidates), and generation is 1.42× faster. Existing configs keep 5.0. Re-run the search if the couplings or the proposal change. | `sampler_maximum`, `scripts/ceiling_search.py`, [ceiling](notes/ceiling.md) |
| C25 | 2026-12-09 | Both resolutions in one study (was P25, as recommended): scenarios `time_0.05` (σ_t = 0.05), `momentum_nominal` (C23 model, scale 1), `both_nominal` (both) and `both_x2` (σ_t = 0.10 and momentum scale 2), all on the same toys against a closure without resolution; D⁰ mass constraint on and the normalisation reconstructed like the data; realistic and inflated truth; `sampler_maximum: 3.5` (C24), 100 toys, 4·10⁷ normalisation events, new seeds; true τ generated in [0.5, 10.5), with `n_per_tag` set so that about 10⁵ events per tag fall inside [1, 10). | `configs/study/combined_resolution_*.yaml` |
| C26 | 2026-12-11 | Depend on `aman-examples` at tag `0.3.0` (asked by the user): it adds the LHCb D⁰ → K∓π±π±π∓ and BESIII D⁰ → π⁺π⁻π⁺π⁻ models. The K⁺K⁻π⁺π⁻ amplitudes, couplings and CP map are bitwise identical to 0.1.0 (2000 phase-space events, all 55 chains), so existing results stand. Same `exclude-newer` cut-off. | `pyproject.toml`, [inventory](notes/example_inventory.md#update-release-030-3f00688) |
| C27 | 2026-12-11 | Correcting the resolution bias (was P26: B, as recommended). B1 (time): the normalisation sample smeared like the data: acceptance at the true τ, window cut **and moments** at the measured τ; the data term unchanged (for τ ≫ σ_t a Gaussian resolution only shifts the mixing clock by σ_t²). *Amended the same day:* P26 had the moments at the true τ; a test on 4 stored toys showed that this leaves the bias (−0.24σ against −0.23σ uncorrected on one toy), while moments at the measured τ remove it (σ_t = 0.05: −0.12 → +0.01σ; 0.10: −0.50 → −0.03σ). The data term evaluates the rate at the measured τ, so the normalisation must integrate it over the measured-τ distribution ([note](notes/resolution_correction.md#why-two-different-corrections)). B2 (momentum): the data term uses \|A_f\|², \|Ā_f\|², A_f*Ā_f averaged over K = 20 new smearings of each reconstructed event (same model and mass constraint), the normalisation the true kinematics. Tested by refitting the stored Phase 14 toys: uncorrected, B1, B2, both, both ×2, and both with the assumed resolutions scaled by 0.8 and 1.2; K = 80 on 20 toys. Success: \|Δy_CP\| ≤ 0.05σ (nominal), ≤ 0.1σ (×2). | `time_correction`, `momentum_correction`, `correction_scale`, `correction_copies`; `configs/study/resolution_correction_*.yaml`, [resolution correction](notes/resolution_correction.md) |
| C28 | 2026-12-11 | Secondary D⁰ from b-hadron decays, Phase 16 (was P27: A, as recommended). Kinematic model: b hadron with the emulator's production spectrum (p₀ × m_B/m_D), m = 5.28 GeV, cτ = 456 µm; b → D⁰X two-body with m_X uniform in [0.5, 3.0] GeV, isotropic; the D⁰ mixes from its own vertex; τ measured from the PV along the D⁰ momentum; IPχ²(D⁰) < 9 for all events (4 as a variation), σ_IP of the D⁰ from the IP resolution at its pT; the produced fraction tuned to 3% secondaries among the selected events in [1, 10). Scenarios: closure (prompt), ignored, ignored with IPχ² < 4, modelled mixture (f(τ) and Δ kernel from a large secondary sample), modelled with f × 0.8 and × 1.2. Toy values, to be tuned on Run 3 simulation. | Phase 16 |
| C29 | 2026-12-11 | Staged evaluation of the amplitudes everywhere (was P28: A, as recommended): NumPy backend, 4× faster, agrees with the full chains to 1.4·10⁻¹³ of max \|A\|; the JAX backend keeps the full chains. | `AmplitudeModel(staged=True)` |

## Corrections to the plan

These are places where the code deliberately departs from `TOY_STUDY_PLAN.md`.

- **The y_CP sign:** a CP-even state decays as e^{−(1+y_CP)τ} in this convention,
  not Γ(1 − y_CP) as the plan says. See [conventions](notes/conventions.md).
- **The normalisation density:** the plan has flat phase space. The default is the
  peaked phase space (C6).
- **The normalisation size:** the plan asks for N_norm ≫ N_data. The measured v ≈ 3.8
  for y_CP and 3.4 for Δx make it N_norm ≈ 400 N_data for a 0.1σ offset (C15).
- **The decay-time range:** the plan generates τ from 0. From Phase 10 the studies
  generate only inside the selection window [τ_min, τ_max) (C20).
- **The normalisation evaluation:** the normalisation is evaluated from decay-time
  moments, not from the events. This is exact up to a truncation below 1e-15
  ([moments](notes/moments.md)).
