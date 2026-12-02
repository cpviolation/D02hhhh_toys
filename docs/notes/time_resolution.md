# Phase 11 — Decay-time resolution

The measured decay time is smeared by a resolution that the fit ignores. Decision
[C22](../decisions.md#confirmed-decisions).

## What changed

- **A `time_resolution` σ_t per scenario** (in lifetimes). The data of the scenario are
  τ = τ_true + σ_t z, and the window [1, 10) is a cut on this measured τ. The draws
  z ~ N(0, 1) have their own seed (`[seed, 2, toy]`), one per event, so the toys
  themselves do not change and all scenarios of a toy share them.
- **The fit ignores the resolution.** Every scenario uses the normalisation it would
  have without it (true τ in [1, 10)), so a shift is the bias of not modelling σ_t.
- **The true τ is generated in a wider window,** [1 − 5σ_max, 10 + 5σ_max) = [0.7, 10.3)
  for the largest σ_t of the study (`resolution_margin: 5`). The window is part of the
  toy key, so stored toys of other studies are not reused by mistake. A study without
  a resolution is unchanged.
- **The closure has σ_t = 0** and fits the same toys cut on the true τ, so every shift
  is paired toy by toy.
- `norm_method: proposal` cannot be combined with a resolution (it reuses the toy
  generator, whose window is then wider).
- Each fit record has `n_data`, the number of events of each tag after the cut.

Studies: `configs/study/resolution_{default,inflated}.yaml`, the Phase 10 studies with
the resolution scenarios (100 toys, 4·10⁷ normalisation events, seeds 20261204–05, toys
stored). 87% of the generated events fall in [1, 10), whatever σ_t, so `n_per_tag` is
115 000: about 10⁵ events per tag in the window, as in Phase 10.

## Closure

All 200 closure fits converge, and all scenario fits too.

| Study | | x_CP | y_CP | Δx | Δy |
|---|---|---|---|---|---|
| realistic | pull mean | +0.01 ± 0.09 | −0.00 ± 0.10 | +0.03 ± 0.09 | −0.12 ± 0.10 |
| | pull width | 0.91 ± 0.06 | 1.00 ± 0.07 | 0.93 ± 0.07 | 0.99 ± 0.07 |
| inflated | pull mean | −0.07 ± 0.09 | −0.01 ± 0.10 | −0.06 ± 0.10 | +0.13 ± 0.09 |
| | pull width | 0.87 ± 0.06 | 1.01 ± 0.07 | 1.02 ± 0.07 | 0.88 ± 0.06 |

- **Unbiased.** Pull means are within 1.3σ of zero. Three widths are about 2σ below 1;
  no width was low in the same place in Phase 10, so this is read as a fluctuation.
- **σ_stat as in Phase 10**: y_CP 1.28·10⁻³, x_CP 1.61·10⁻³ (realistic).
- **σ_norm** is ≤ 0.06 (realistic) and ≤ 0.14 (inflated, y_CP).

## Shifts of the scenarios

In units of σ_stat; paired errors are 0.01σ.

### Resolution alone

| σ_t | Truth | x_CP | y_CP | Δx | Δy |
|---|---|---|---|---|---|
| 0.04 | realistic | −0.01 | −0.08 | +0.01 | +0.01 |
| | inflated | −0.01 | −0.07 | −0.01 | +0.00 |
| 0.05 | realistic | −0.01 | −0.13 | +0.01 | +0.01 |
| | inflated | −0.01 | −0.11 | −0.01 | +0.00 |
| 0.06 | realistic | −0.01 | −0.19 | +0.01 | +0.01 |
| | inflated | −0.02 | −0.17 | −0.01 | −0.00 |

- **Only y_CP moves,** by −0.13σ (−0.11σ) for σ_t = 0.05, about 1.7·10⁻⁴ in absolute
  terms. The others move by ≤ 0.02σ.
- **The shift grows as σ_t²** (0.08 : 0.13 : 0.19 against 0.64 : 1 : 1.44), as expected
  for a smearing that is small against the time scale of the mixing.

### Data/simulation differences with σ_t = 0.05 (y_CP)

| Scenario | Truth | Phase 10 (no resolution) | Phase 10 + resolution alone | Phase 11 |
|---|---|---|---|---|
| `ip_resolution_+5%` | realistic | +1.15 | +1.02 | +0.98 |
| | inflated | +0.71 | +0.60 | +0.64 |
| `ip_resolution_-5%` | realistic | −1.09 | −1.22 | −1.25 |
| | inflated | −0.70 | −0.81 | −0.85 |
| `ipchi2_cut_+0.5` | realistic | +1.34 | +1.21 | +1.16 |
| | inflated | +0.75 | +0.64 | +0.67 |
| `softer_d0_pt` | realistic | +1.95 | +1.82 | +1.79 |
| | inflated | +1.69 | +1.58 | +1.57 |
| `slower_tracking_turn_on` | realistic | −0.25 | −0.38 | −0.36 |
| | inflated | −0.08 | −0.19 | −0.20 |

- **The effects add.** Each Phase 11 shift is the Phase 10 shift plus that of the
  resolution alone, to within 0.05σ: the resolution does not amplify a mis-modelled
  acceptance.
- **Δx** of the data/simulation differences is as in Phase 10 to within 0.1σ, but two
  differences exceed the paired errors: `softer_d0_pt` (realistic) +0.11 against +0.02,
  and `slower_tracking_turn_on` (inflated) −0.02 against +0.05. See the cross-check below.

### Cross-check: the same toys without resolution

The Phase 10 toys cannot be refitted with a resolution (they hold no events with a true τ
outside [1, 10)). Instead the Phase 11 toys were refitted with the data/simulation
differences and no resolution (`configs/study/resolution_{default,inflated}_refit.yaml`,
`--toys-from`): the toys and normalisation samples of Phase 11, the scenarios of Phase 10.

| Scenario (realistic) | y_CP refit | y_CP Phase 11 | y_CP Phase 10 | Δx refit | Δx Phase 11 | Δx Phase 10 |
|---|---|---|---|---|---|---|
| `ip_resolution_+5%` | +1.11 | +0.98 | +1.15 | +0.01 | +0.01 | −0.02 |
| `ip_resolution_-5%` | −1.12 | −1.25 | −1.09 | +0.01 | +0.02 | +0.02 |
| `ipchi2_cut_+0.5` | +1.29 | +1.16 | +1.34 | +0.00 | +0.01 | −0.03 |
| `softer_d0_pt` | +1.92 | +1.79 | +1.95 | +0.11 | +0.11 | +0.02 |
| `slower_tracking_turn_on` | −0.22 | −0.36 | −0.25 | +0.02 | +0.02 | −0.01 |

- **y_CP:** the refit is within 0.1σ of Phase 10 and about 0.13σ above Phase 11 in every
  row: the difference between Phase 11 and the others is the resolution alone. The inflated
  truth behaves the same way (differences of 0.09–0.12σ in y_CP).
- **Δx:** the refit reproduces Phase 11, not Phase 10 (`softer_d0_pt` +0.11 in both, against
  +0.02). The gap with Phase 10 therefore comes from the toys and the normalisation sample,
  not from the resolution. These Δx shifts of 0.1σ are within the sample-to-sample
  variation, as σ_norm ≈ 0.06 suggested, and the paired errors do not include it.

## Conclusion

A Gaussian resolution of 0.05 lifetimes (about 20 fs) that the fit ignores biases y_CP
by about −0.1σ_stat and leaves x_CP, Δx and Δy unchanged. It is small against the
data/simulation differences of the acceptance (0.2–1.8σ), and it adds to them. Modelling
the resolution in the fit (P7b option C) is not needed at this precision. σ_t = 0.05 is
a toy value: with a measured resolution, rescale the shift as σ_t².

Generation took 1900–2000 s per toy under a machine load of about 16 (not comparable
with the Phase 10 timings).
