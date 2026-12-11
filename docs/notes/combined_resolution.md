# Phase 14 — Both resolutions together

The decay-time resolution of Phase 11 and the momentum resolution of Phase 12, in the
same data, both ignored by the fit. Decision [C25](../decisions.md#confirmed-decisions).

## The question

Each resolution alone shifts y_CP: by −0.13σ_stat for σ_t = 0.05
([time resolution](time_resolution.md)) and by −0.16σ_stat for the nominal momentum
resolution ([phase-space resolution](ps_resolution.md)), each against its own closure.
If the two effects are independent, together they shift y_CP by about −0.3σ. This
phase checks that, on the same toys.

## Setup

- **No new code in the model.** A scenario can already have a `time_resolution` and a
  `momentum_resolution`: the measured τ = τ_true + σ_t z decides which events pass the
  [1, 10) cut, and the amplitudes of those events are evaluated at their reconstructed
  points (smeared laboratory momenta, then the D⁰ mass constraint). The two sets of
  draws have their own seeds, shared by all scenarios of a toy.
- **The normalisation** follows the momentum resolution (reconstructed like the data,
  as in Phase 12) and ignores the time resolution (as in Phase 11).
- **Scenarios**, all paired with the closure (no resolution) of the same toy:

    | Scenario | σ_t | momentum scale |
    |---|---|---|
    | `time_0.05` | 0.05 | — |
    | `momentum_nominal` | — | 1 |
    | `both_nominal` | 0.05 | 1 |
    | `both_x2` | 0.10 | 2 |

    The single resolutions are repeated on these toys, so the additivity test compares
    shifts of the same toys. Each shift grows as the square of its resolution, so
    `both_x2` should be about 4 times `both_nominal` (about −1.2σ if they add).
- **Generation:** the first studies with the C24 ceiling, `sampler_maximum: 3.5`. With
  σ_max = 0.10 the true τ is generated in [0.5, 10.5); 83% of the events fall in
  [1, 10) (measured on 4·10⁴ events per tag), so `n_per_tag` is 120 000: about 10⁵ per
  tag in the window, as in Phases 10–12.

Studies: `configs/study/combined_resolution_{default,inflated}.yaml` (100 toys, 4·10⁷
normalisation events, seeds 20261208–09, toys stored). Test:
`test_run_study_with_both_resolutions` in `tests/test_study.py`.

## Closure

All 200 closure fits converge, and all scenario fits too.

| Study | | x_CP | y_CP | Δx | Δy |
|---|---|---|---|---|---|
| default | pull mean | −0.07 ± 0.10 | +0.18 ± 0.10 | −0.12 ± 0.10 | −0.00 ± 0.11 |
| | pull width | 1.01 ± 0.07 | 0.99 ± 0.07 | 0.97 ± 0.07 | 1.05 ± 0.07 |
| inflated | pull mean | +0.00 ± 0.09 | +0.02 ± 0.11 | −0.02 ± 0.10 | −0.08 ± 0.10 |
| | pull width | 0.92 ± 0.07 | 1.06 ± 0.08 | 1.04 ± 0.07 | 1.00 ± 0.07 |

- **Unbiased.** Pull means are within 1.8σ of zero (y_CP default) and widths within
  1.1σ of 1.
- **σ_stat as in Phases 10–12**: y_CP 1.29·10⁻³, x_CP 1.61·10⁻³ (default). σ_norm ≤ 0.14.

## Shifts of the scenarios

In units of σ_stat (in brackets: 10⁻³), paired with the closure fit of the same toy.

| Scenario | Truth | x_CP | y_CP | Δx | Δy |
|---|---|---|---|---|---|
| `time_0.05` | default | +0.01 ± 0.01 | **−0.14 ± 0.01** (−0.18) | +0.02 ± 0.01 | +0.01 ± 0.01 |
| | inflated | −0.00 ± 0.01 | **−0.12 ± 0.01** (−0.15) | +0.00 ± 0.01 | −0.00 ± 0.01 |
| `momentum_nominal` | default | −0.09 ± 0.02 | **−0.15 ± 0.02** (−0.20) | +0.01 ± 0.02 | +0.03 ± 0.02 |
| | inflated | −0.05 ± 0.03 | **−0.16 ± 0.02** (−0.20) | +0.01 ± 0.03 | +0.03 ± 0.02 |
| `both_nominal` | default | −0.09 ± 0.03 | **−0.30 ± 0.02** (−0.38) | +0.02 ± 0.02 | +0.03 ± 0.02 |
| | inflated | −0.05 ± 0.03 | **−0.28 ± 0.02** (−0.36) | +0.01 ± 0.03 | +0.03 ± 0.02 |
| `both_x2` | default | −0.07 ± 0.06 | **−1.18 ± 0.04** (−1.52) | −0.06 ± 0.05 | +0.05 ± 0.04 |
| | inflated | −0.12 ± 0.05 | **−1.15 ± 0.04** (−1.48) | +0.03 ± 0.05 | +0.07 ± 0.04 |

- **The singles reproduce Phases 11 and 12** on new toys: −0.14σ and −0.12σ for the time
  resolution (Phase 11: −0.13σ, −0.11σ), −0.15σ and −0.16σ for the momentum resolution
  (Phase 12: −0.17σ, −0.15σ).
- **The two effects add.** The sum of the singles is −0.38·10⁻³ (default) and
  −0.35·10⁻³ (inflated); together they shift y_CP by −0.38·10⁻³ and −0.36·10⁻³. The
  difference is ≤ 0.01·10⁻³, below the paired errors.
- **Doubling both resolutions multiplies the shift by 4.0** (default) and **4.1**
  (inflated): −1.2σ, as expected from shifts that grow as the square of each resolution.
- **x_CP** moves only with the momentum resolution, by −0.09σ and −0.05σ, as in Phase 12,
  and again not 4 times more when doubled (−0.07σ, −0.12σ): at most 0.1σ. Δx and Δy move
  by ≤ 0.07σ.

## Conclusion

The decay-time resolution (σ_t = 0.05) and the momentum resolution of LHCb size (C23),
both ignored by the fit, shift y_CP by about −0.3σ_stat (−0.37·10⁻³): the sum of their
separate shifts, with no sign of an interplay at this precision. x_CP, Δx and Δy stay within 0.1σ. With both
resolutions doubled the shift is −1.2σ, 4 times larger, so each part can be rescaled
on its own (as σ_t² and as the square of the momentum resolution) once the Run 3
resolutions are measured, and the two corrections can be made separately.

The two studies took about 2.4 h each. Generation took about 3000 s per toy of
1.2·10⁵ events per tag while 40 toys ran at once, and about 1600 s for the last 20
toys, which ran 20 at once. Generation time therefore depends mostly on the machine
load, so the speed-up from the C24 ceiling cannot be measured from these runs
(Phase 12: about 2900 s for 10⁵ per tag).
