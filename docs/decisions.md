# Decisions

This page records every physics and design choice made in the project. The first part
lists the open questions, each with its options and their impact. The second part
lists the confirmed decisions.

- **Rule:** no physics value (cut, acceptance number, scenario size) is used for
  results until it appears here as confirmed (ground rule 3).
- **Answering:** reply with the decision ID and the option, e.g. *"P1: A"* or *"P2: B
  with 2·10⁴ per tag"*. The decision then moves to the confirmed list, with the date.

## Open decisions

Phase 15 (correcting the resolution bias) needs P26; Phase 16 (secondary D⁰ from b-hadron
decays) needs P27. P28 is a speed-up that both would use.

### P26 — How to correct the resolution bias (Phase 15)

Phase 14 measured the bias of ignoring both resolutions: y_CP moves by −0.30σ_stat
(−0.38·10⁻³), the sum of −0.14σ (time) and −0.15σ (momentum), and by −1.2σ with both
doubled. The two parts have different origins, so they need different corrections.

**Time resolution: the bias should come from the normalisation, not from the data
term.** With τ ≥ 1 ≫ σ_t, a Gaussian resolution turns each term e^{−aτ} of the rate
(a = 1 ± y ± ix combinations) into e^{−aτ + a²σ_t²/2}, which shifts the mixing clock
by σ_t² = 0.0025 lifetimes. That is negligible: about 10⁻³ of the mixing terms. The
acceptance at the true τ multiplies each event by a factor that does not depend on the
mixing parameters, so it cancels in the data term. What does depend on the resolution
is the normalisation: the window [1, 10) cuts the measured τ in the data but the true τ
in the normalisation sample (C22, C25). The prediction is that a normalisation sample
smeared like the data, with the rate at its true τ and the window on its measured τ,
removes the time part. This needs about 20 lines of code.

**Momentum resolution: the data term must be convolved.** Phase 12 showed that this
bias comes from evaluating the amplitudes at the reconstructed points, where the φ
(Γ ≈ 4 MeV) is broader than in the model; the normalisation does not remove it. The
rate is linear in three bilinears of the amplitudes,
|A_f|², |Ā_f|² and A_f*Ā_f, with τ-dependent coefficients that carry the mixing
parameters. So at fixed couplings (as in all our fits) the convolved rate is the same
formula with each bilinear replaced by its average over the resolution:

    ⟨B⟩(p_reco) ≈ (1/K) Σ_k B(p_reco ⊕ δ_k),   B ∈ {|A_f|², |Ā_f|², A_f*Ā_f}

The δ_k are K new smearings of the reconstructed event with the same resolution model
and mass constraint. They are computed once per toy, so the fit is as fast as now. The
normalisation then has the rate at its true points, with the selection on the
reconstructed ones. Re-smearing around p_reco approximates the true kernel
P(p_true | p_reco): it neglects the variation of the phase-space density and of the
resolution over ~1 MeV, which is second order like the bias itself. The study measures
the residual.

| Option | What | Cost | Limits |
|---|---|---|---|
| **A** | Calibrate: subtract the shift measured on simulation (here, Phase 14) and assign a systematic for the resolution uncertainty. The shift scales as the square of each resolution, so a 10% uncertainty on a resolution gives 20% of its shift (±0.03σ for each part). | none | Needs the resolution known from simulation; the shift depends on the true mixing parameters and couplings only weakly (default and inflated agree). |
| **B** (recommended) | Correct in the fit: B1 (time) normalisation smeared like the data; B2 (momentum) re-smeared bilinears in the data term, normalisation at true points. | B1 small; B2 K extra amplitude evaluations per data event (with P28: about 2 min per toy for K = 20) | B2 at fixed couplings only. With free couplings the averages are needed for each pair of chains (55² per event): possible, but memory-heavy. |
| C | Effective lineshapes: widen the φ (and ω) in the fit model by the mass resolution (a Voigt profile). | small | Only the narrow resonances, and only approximately; specific to this model. Not recommended. |

- **Recommendation:** B, tested by refitting the stored Phase 14 toys
  (`--toys-from`, 2 × 100 toys, no new generation). A stays as the fallback and gives
  the systematic of B's assumptions.
- **Proposed scenarios** (paired with the closure, both truths):
  `both_nominal` uncorrected (reference), `time_0.05_corrected` (B1),
  `momentum_nominal_corrected` (B2), `both_nominal_corrected`, `both_x2_corrected`, and
  `both_nominal_corrected` with the resolution assumed in the correction scaled by 0.8
  and by 1.2 (mis-modelled resolution; the residual should be about ∓0.1σ, measurable).
  K = 20 re-smearings per event, checked with K = 80 on 20 toys.
- **Success criterion:** residual |Δy_CP| ≤ 0.05σ for `both_nominal_corrected` and
  ≤ 0.1σ for `both_x2_corrected`, with x_CP, Δx, Δy unchanged.

### P27 — Secondary D⁰ from b-hadron decays (Phase 16)

D*⁺ mesons from b-hadron decays give D⁰ that pass the selection with the correct flavour
tag, but whose decay time is measured from the primary vertex: τ_meas = τ_D + Δ, where Δ
is the projection of the b-hadron flight. The mixing evolves over τ_D only. LHCb removes
most of them with a cut on the D⁰ IPχ²; about 3% remained in the 2013 wrong-sign/right-sign
analysis, rising with decay time (PRL 110 (2013) 101802).

**Why this matters more here than in a ratio measurement:** our fit uses the decay-time
distribution itself, normalised jointly in (τ, p). The effective lifetime depends on y_CP
through 1 − y_CP(2F₊ − 1), with 2F₊ − 1 ≈ 0.46. Secondaries lengthen the apparent
lifetime: 3% of events that look about 0.5 lifetimes older would move it by about 1.5%,
which a fit that ignores them would read as a y_CP shift of order 10⁻² (tens of σ_stat).
This is a rough estimate. If it holds, the useful question is how well the secondaries
must be modelled, not only the bias of ignoring them.

**Proposed model** (toy values, to be tuned on Run 3 simulation, like C23):

| Item | Proposal |
|---|---|
| Production | Each secondary is a b hadron with the production spectrum of the acceptance emulator, p₀ scaled by m_B/m_D, mass 5.28 GeV, lifetime 1.52 ps (cτ = 456 µm). |
| Decay | b → D⁰ X as a two-body decay with m_X uniform in [0.5, 3.0] GeV, isotropic in the b rest frame, which gives p* ≈ 0.8–2.2 GeV. |
| D⁰ | Mixing and decay from its own production vertex (true τ_D). The acceptance emulator acts on its daughters with the displaced vertex, so the HLT1 lines see the extra displacement. |
| Measured τ | From the primary vertex along the D⁰ momentum: τ_meas = (m_D/p_D)(L⃗_tot·p̂_D)/cτ_D. |
| New cut | IPχ²(D⁰) < 9 for all events, with σ_IP of the D⁰ from the existing IP resolution at the D⁰ pT. The cut also removes a few prompt events. |
| Fraction | Choose the produced fraction so that 3% of the selected events in [1, 10) are secondaries (calibrated once, on a large sample). |

| Scenario (same toys) | Data | Fit |
|---|---|---|
| `closure` | prompt only | prompt model |
| `secondary_ignored` | prompt + secondaries | prompt model |
| `secondary_ignored_ipchi2_4` | as above, IPχ²(D⁰) < 4 | prompt model |
| `secondary_modelled` | prompt + secondaries | mixture: (1 − f(τ_meas)) prompt + f(τ_meas) × (rate convolved with the Δ distribution), with f and the Δ kernel from a large secondary sample |
| `secondary_fraction_±20%` | prompt + secondaries | mixture with f scaled by 0.8 or 1.2 |

- **Options:** **A** (recommended) the kinematic model above; B an effective model
  (Δ drawn from an exponential with a fixed mean, f(τ) parametrised directly), which is
  simpler but has no link between Δ, the IP cut and the trigger.
- **Shared code with P26:** the modelled secondaries need the rate convolved with a
  kernel in τ, like B1 and B2 of P26. Doing Phase 15 first provides that code.
- **To confirm:** the model table (option A), the 3% target, the IPχ² < 9 cut (and 4 as
  the variation), and the scenarios.

### P28 — Staged evaluation of the amplitudes

`AmpGenModel.staged()` (aman-examples 0.3.0, C26) evaluates the K⁺K⁻π⁺π⁻ amplitudes 4×
faster (2.7 s instead of 10.8 s for 10⁵ events) and builds the model in 7 s instead of
32 s. It agrees with the current evaluation to 1.4·10⁻¹³ of max |A|
([inventory](notes/example_inventory.md#update-release-030-3f00688)).

| Option | Meaning |
|---|---|
| **A** (recommended) | Use it everywhere in `AmplitudeModel`. Refits of stored toys are unchanged (the amplitudes are stored); a re-generated study differs at the 10⁻¹³ level. |
| B | Use it only in new code (the re-smearing of P26 B2 and the secondaries of P27). |
| C | Do not use it. |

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
