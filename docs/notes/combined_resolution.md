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

## Results

Running.
