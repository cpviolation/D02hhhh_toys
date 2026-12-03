# Phase 12 — Phase-space (momentum) resolution

The amplitudes of the data are evaluated at the reconstructed four-momenta, which the
tracking resolution smears. The fit does not convolve the amplitudes with the
resolution. Decision [C23](../decisions.md#confirmed-decisions).

## What changed

- **`resolution.py`.** Each daughter's laboratory momentum is smeared in magnitude,
  σ_p/p = s (a ⊕ b p), and in direction, by two Gaussian angles perpendicular to it,
  σ_θ = s (θ_a ⊕ θ_b/p). The draws z ~ N(0, 1) are given per track: `(N, 4, 3)`.
- **D⁰ mass constraint.** The smeared momenta are fitted to the mass of the true event
  by least squares with the per-track covariance
  C = σ_p² ûûᵀ + p²σ_θ² (1 − ûûᵀ) (one Lagrange multiplier, iterated), as DecayTreeFitter
  does. The daughter masses are kept, so the fitted event lies in the phase space of the
  model. The event is then boosted to its rest frame. The amplitudes do not depend on its
  orientation.
- **Lab momenta in the toys.** With `keep_lab`, the generator keeps the laboratory
  four-momenta that the acceptance drew for each accepted event (`ToySample.lab`, stored
  as `d0_lab`, `d0bar_lab`, 128 bytes per event). The events and the random numbers are
  the same as without it. A study that uses the momentum resolution adds `"lab": true`
  to its toy key.
- **Scenarios.** `momentum_resolution` is the scale s of the study's
  `momentum_resolution_model` (0: none). `mass_constraint` (default true) and
  `norm_resolution` (default true: the normalisation sample is reconstructed like the
  data, as fully simulated events are) complete it. Only `mode: full`. The per-toy draws
  have their own seed (`[seed, 3, toy]`), so all scenarios of a toy share them and the
  shifts are paired.
- **Normalisation.** A smeared base sample shares the candidates and the acceptance
  decisions with the plain ones. Only its amplitudes are evaluated again, at the
  reconstructed points. The weight 1/r and the decay time stay those of the true point.
  Its draws come from a seed derived from the bunch, so the plain samples are unchanged.

## The resolution model

The confirmed values (C23) are

- σ_p/p = 0.5% ⊕ 0.005%·p/GeV: 0.5% at low momentum, 1.1% at 200 GeV;
- σ_θ = 0.1 mrad ⊕ 1 mrad·GeV/p per projection;

toy values, to be tuned on Run 3 simulation. The tracks of the accepted events have a
median momentum of 16.5 GeV, and 90% are below 51 GeV.

**The angular term was first proposed with θ_a = 0.3 mrad,** and lowered to 0.1 mrad
before any study was run. On accepted toys of the full model, the angles dominate the
two-body mass resolution: the momentum term alone gives only 0.5 MeV on m(K⁺K⁻) near the
φ, because the kaons of a φ decay are nearly collinear and their invariant mass depends
on their opening angle. With 0.3 mrad the m(K⁺K⁻) and m(ππ) resolutions were about three
times those of LHCb (about 1–1.5 MeV for φ → K⁺K⁻ and 6–8 MeV for a four-body D⁰ mass
before the constraint, from memory; to be checked on Run 3 simulation). With 0.1 mrad
they are in that range.

Resolution on 60 000 accepted D⁰ decays of the full model (`scripts/resolution_diagnostics.py`),
in MeV, as rms and core width (interquartile range/1.349); the tails come from
low-momentum tracks:

| Model | Mass constraint | m(K⁺K⁻) at the φ | m(π⁺π⁻) | m(K⁺π⁻) | m(D⁰) |
|---|---|---|---|---|---|
| momentum only | yes | 0.52, 0.41 | 0.82, 0.65 | 1.03, 0.95 | — |
| | no | 0.55, 0.43 | 1.81, 1.47 | 1.54, 1.34 | 2.75, 2.67 |
| **nominal (C23)** | yes | 1.20, 0.86 | 2.35, 1.68 | 2.23, 1.68 | — |
| | no | 1.25, 0.89 | 3.63, 2.73 | 3.00, 2.19 | 4.91, 4.02 |
| nominal × 2 | yes | 2.41, 1.72 | 4.70, 3.36 | 4.45, 3.35 | — |
| | no | 2.53, 1.78 | 7.25, 5.46 | 6.00, 4.38 | 9.82, 8.03 |
| θ_a = 0.3 mrad (first proposal) | yes | 3.18, 1.65 | 6.12, 3.33 | 5.53, 3.09 | — |
| | no | 3.41, 1.73 | 8.76, 4.96 | 7.40, 3.91 | 11.75, 7.07 |

![Mass residuals for the resolution models](figures/ps_resolution_residuals.png)

*Mass residuals. Left and middle: with the D⁰ mass constraint. Right: the four-body mass
without it.*

![Spectra around the narrow resonances](figures/ps_resolution_spectra.png)

*True and reconstructed (with the mass constraint) spectra around the φ(1020), the ρ–ω
interference and the K*(892)⁰.*

- **The mass constraint helps the ππ masses most** (rms 3.6 → 2.4 MeV), and hardly
  changes m(K⁺K⁻) near the φ: the φ kaons share most of the D⁰ momentum and their mass
  is set by their opening angle, which the constraint barely moves.
- **The φ peak (Γ = 4.2 MeV) is visibly broadened** (core resolution 0.9 MeV, rms 1.2 MeV
  with the nominal model). The K*(892)⁰ (Γ ≈ 47 MeV) is unaffected. The ρ–ω interference
  near 0.78 GeV is too small to see at this sample size.
- **The nominal × 2 model** (1.7 MeV core at the φ, 8 MeV on the four-body mass) is close
  to the first proposal and is a pessimistic case.

## Studies

`configs/study/ps_resolution_{default,inflated}.yaml`: the Phase 10 settings (window
[1, 10), 100 toys of 10⁵ events per tag, 4·10⁷ normalisation events, toys stored),
seeds 20261206–07. Scenarios, on the same toys:

| Scenario | Data | Normalisation |
|---|---|---|
| `closure` | true kinematics | true kinematics |
| `momentum_nominal` | nominal, mass constraint | reconstructed in the same way |
| `momentum_x2` | nominal × 2, mass constraint | reconstructed in the same way |
| `momentum_no_constraint` | nominal, no constraint | reconstructed in the same way |
| `momentum_norm_unsmeared` | nominal, mass constraint | true kinematics |

`default` and `inflated` are the two truths of the earlier phases (realistic and inflated
mixing parameters).

## Closure

All 200 closure fits converge, and all scenario fits too.

| Study | | x_CP | y_CP | Δx | Δy |
|---|---|---|---|---|---|
| default | pull mean | +0.07 ± 0.10 | +0.13 ± 0.09 | +0.04 ± 0.11 | −0.07 ± 0.10 |
| | pull width | 0.99 ± 0.07 | 0.86 ± 0.06 | 1.07 ± 0.08 | 1.04 ± 0.07 |
| inflated | pull mean | +0.06 ± 0.09 | −0.10 ± 0.10 | +0.14 ± 0.10 | −0.08 ± 0.10 |
| | pull width | 0.85 ± 0.06 | 0.96 ± 0.07 | 1.00 ± 0.07 | 0.96 ± 0.07 |

- **Unbiased.** Pull means are within 1.4σ of zero. Two widths are about 2.3σ below 1
  (y_CP default, x_CP inflated), in different places from those of Phases 10 and 11: read
  as fluctuations.
- **σ_stat as in Phase 10**: y_CP 1.28·10⁻³, x_CP 1.61·10⁻³ (default). σ_norm ≤ 0.11.

## Shifts of the scenarios

In units of σ_stat (in brackets: 10⁻³), paired with the closure fit of the same toy.

| Scenario | Truth | x_CP | y_CP | Δx | Δy |
|---|---|---|---|---|---|
| `momentum_nominal` | default | −0.08 ± 0.03 | **−0.17 ± 0.02** (−0.22) | +0.01 ± 0.03 | +0.01 ± 0.02 |
| | inflated | −0.07 ± 0.03 | **−0.15 ± 0.02** (−0.19) | −0.03 ± 0.03 | +0.00 ± 0.02 |
| `momentum_x2` | default | −0.12 ± 0.05 | **−0.63 ± 0.04** (−0.81) | −0.04 ± 0.05 | +0.07 ± 0.04 |
| | inflated | −0.04 ± 0.05 | **−0.63 ± 0.04** (−0.81) | −0.01 ± 0.05 | −0.01 ± 0.03 |
| `momentum_no_constraint` | default | −0.03 ± 0.03 | −0.24 ± 0.03 (−0.31) | +0.01 ± 0.03 | +0.03 ± 0.03 |
| | inflated | −0.01 ± 0.03 | −0.15 ± 0.02 (−0.20) | −0.07 ± 0.03 | +0.03 ± 0.02 |
| `momentum_norm_unsmeared` | default | −0.08 ± 0.03 | −0.14 ± 0.02 (−0.19) | +0.02 ± 0.03 | +0.01 ± 0.02 |
| | inflated | −0.07 ± 0.03 | −0.14 ± 0.02 (−0.19) | −0.04 ± 0.03 | −0.00 ± 0.02 |

- **y_CP is the parameter that moves:** −0.16σ (about −0.2·10⁻³) with the nominal
  resolution, the same for both truths. This is the size and sign of the decay-time
  resolution of Phase 11 (−0.13σ for σ_t = 0.05).
- **The shift grows as the square of the resolution:** doubling it gives −0.63σ, 3.9 times
  the nominal shift.
- **The normalisation does not matter.** Leaving its kinematics unsmeared changes y_CP by
  ≤ 0.03σ. The bias comes from evaluating the model at the smeared points of the data,
  where the narrow structures (the φ) are broader than the model. Reconstructing the
  normalisation sample like the data, as a full simulation does, does not remove it.
- **The mass constraint** reduces the shift in the default truth (−0.24σ without it,
  −0.17σ with it) and makes no difference in the inflated one (−0.15σ in both). The gain
  is small, consistent with its small effect on m(K⁺K⁻) near the φ.
- **x_CP** moves by −0.08σ (−0.07σ) with the nominal resolution, 2.5σ of the paired error
  in both truths, but not by 4 times that with the resolution doubled (−0.12σ, −0.04σ):
  marginal, and at most 0.1σ. Δx and Δy move by ≤ 0.07σ, with no consistent pattern.

## Conclusion

A momentum resolution of LHCb size (C23: about 1 MeV on m(K⁺K⁻) at the φ) that the fit
ignores biases y_CP by about −0.16σ_stat (−0.2·10⁻³) and leaves x_CP, Δx and Δy within
0.1σ. It is of the size of the decay-time resolution of Phase 11, and together they would
shift y_CP by about −0.3σ: small against the data/simulation differences of the
acceptance (0.2–1.8σ), but not negligible.

The shift scales as the square of the resolution, so it must be rescaled with the
resolution measured on Run 3 simulation; a resolution twice the nominal one gives −0.6σ.
Since the bias comes from the amplitudes at the reconstructed points and not from the
normalisation, a fully simulated normalisation sample does not correct it. It can be
corrected from a fit to simulated events with known mixing parameters, or removed by
convolving the amplitudes with the resolution in the fit.

The two studies took about 2.4 h each (generation about 2900 s per toy on one worker,
under a machine load of about 10).
