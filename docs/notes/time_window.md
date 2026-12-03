# Phase 10 — Decay-time window and faster generation

Phase 8 is re-run with the hard decay-time cut of an LHCb selection, and with a faster
generator. Decisions [C20 and C21](../decisions.md#confirmed-decisions).

## What changed

- **The window τ ∈ [1, 10)** (C20). τ is generated only inside it, from e^{−τ}
  truncated to the window. This is exact: τ is drawn independently of the phase-space
  point, and the time dependence enters only through the accept-reject weights, so it is
  the same as generating everything and cutting. The normalisation and the analytic
  decay-time moments (`decay_time_moments(tau_max, order, tau_min)`) use the same window.
  τ_min = 1.0 is provisional: update it once the acceptance model changes. With a
  decay-time resolution, the *true* τ must be generated in a wider window and the cut
  applied to the measured τ.
- **A K*(892)⁰-peaked proposal** (C21, `proposal.py`). A generator paired as
  (K⁺π⁻)(K⁻π⁺), with K* peaks, is mixed with the aman-examples one
  (`kstar_fraction: 0.2`). The density ratio is r = Σ fᵢrᵢ, so the weights |A|²/r stay
  exact. With `kstar_fraction: 0` the old generator is returned unchanged.
- **The ceiling of |A|²/r is 5** (C21), from 6.

Studies: `configs/study/window_{default,inflated,inflated_no_cpv}.yaml`, the Phase 8
studies with the three changes (100 toys of 10⁵ events per tag, 4·10⁷ normalisation
events, seeds 20261201–03, toys stored).

## The proposal and the ceiling

The mean of |A|²/r is the same for any proposal (0.143), so the K* peaks do not change
the efficiency at a fixed ceiling. They shorten the tail of the weights. Largest weight
in 4·10⁶ candidates:

| `kstar_fraction` | 0 | 0.2 | 0.35 | 0.5 |
|---|---|---|---|---|
| largest \|A\|²/r | 4.37 | 3.05 | 3.36 | 3.98 |

A ceiling of 5 is therefore safe (the largest weight at 0.2 is 3.05, the Phase 8 maximum
was 4.42). A ceiling of about 4 would be safe too, for a further 1.25× in candidates; it
was not taken. Phase 13 found the supremum (3.2585) and lowered the ceiling of future
studies to 3.5: see [ceiling](ceiling.md).

## Speed

| | Phase 8 settings | Phase 10 settings |
|---|---|---|
| One core, per accepted event (full model) | 28.1 ms | 12.3 ms |
| A toy of 10⁵ events per tag, same machine load | 5578 s | 2760 s |

- **About 2×.** The window removes 19% (realistic truth) of the accepted events that
  would be cut, and with them their candidates and acceptance evaluations.
- **Profile of the old generation, one core:** amplitudes about 40%, acceptance about
  30% (much of it `numpy.linalg.inv`), phase-space candidates about 17%. The amplitudes
  are therefore not the whole cost, as assumed before, and a faster acceptance is the
  next saving.
- Toy generation times depend strongly on the machine load: compare only runs made under
  the same load.

## Closure

All 300 closure fits converge.

| Study | | x_CP | y_CP | Δx | Δy |
|---|---|---|---|---|---|
| realistic | pull mean | +0.10 ± 0.10 | +0.04 ± 0.11 | +0.08 ± 0.10 | −0.07 ± 0.10 |
| | pull width | 1.02 ± 0.07 | 1.06 ± 0.08 | 1.03 ± 0.07 | 1.01 ± 0.07 |
| inflated | pull mean | +0.06 ± 0.11 | −0.00 ± 0.10 | −0.02 ± 0.10 | −0.20 ± 0.10 |
| | pull width | 1.12 ± 0.08 | 1.04 ± 0.07 | 1.03 ± 0.07 | 1.04 ± 0.07 |
| inflated, no CPV | pull mean | +0.19 ± 0.11 | +0.23 ± 0.08 | −0.19 ± 0.10 | +0.17 ± 0.10 |
| | pull width | 1.10 ± 0.08 | 0.83 ± 0.06 | 1.03 ± 0.07 | 1.03 ± 0.07 |

- **The fit is unbiased, and its errors are right.** The largest deviations are the y_CP
  width of the no-CPV study (0.83 ± 0.06, 2.8σ) and its y_CP mean (+0.23 ± 0.08). With
  36 numbers, one deviation of this size is not surprising, and none is repeated in
  the other studies.
- **σ_norm is 0.05–0.09 for y_CP and Δx, as in Phase 8.**
- **σ_stat is 10% smaller** at the same number of events (y_CP 1.28·10⁻³ against
  1.39·10⁻³): the events below τ = 1 carry the least information on mixing.

## Shifts of the scenarios

In units of σ_stat; paired errors are below 0.01σ unless given. The Phase 8 numbers are
those of [results](results.md). In absolute terms, multiply by σ_stat (above).

### Data/simulation differences (y_CP)

| Scenario | Truth | Phase 8 | Phase 10 | Ratio |
|---|---|---|---|---|
| `ip_resolution_+5%` | realistic | +2.80 | +1.15 | 0.41 |
| | inflated | +2.22 | +0.71 | 0.32 |
| `ip_resolution_-5%` | realistic | −3.16 | −1.09 | 0.34 |
| | inflated | −2.48 | −0.70 | 0.28 |
| `ipchi2_cut_+0.5` | realistic | +4.86 | +1.34 | 0.28 |
| | inflated | +3.90 | +0.75 | 0.19 |
| `softer_d0_pt` | realistic | +3.04 | +1.95 | 0.64 |
| | inflated | +2.67 | +1.69 | 0.63 |
| `slower_tracking_turn_on` | realistic | −1.10 | −0.25 | 0.23 |
| | inflated | −0.85 | −0.08 | 0.09 |

- **The cut removes most of the y_CP bias.** Phase 8 attributed it to the speed of the
  rise of the acceptance with τ. Above τ = 1 that rise is mostly over, and the shifts
  fall to 20–40% of their Phase 8 value (more in absolute terms: for `ip_resolution_+5%`,
  +3.9·10⁻³ becomes +1.5·10⁻³).
- **`softer_d0_pt` keeps 64%.** It changes the correlation between decay time and phase
  space, and not only the turn-on, which the cut does not remove.
- **x_CP and Δy still do not move** (< 0.03σ), and Δx moves only with a non-zero true Δx
  (≤ 0.18σ), as in Phase 8.

### Simplified acceptance treatments

| Scenario | Truth | | x_CP | y_CP | Δx | Δy |
|---|---|---|---|---|---|---|
| `factorised` | realistic | Phase 8 | −0.04 | −8.84 | +0.01 | −0.00 |
| | | Phase 10 | −0.02 | **−7.11** | −0.03 | −0.00 |
| | inflated | Phase 8 | −0.05 | −8.37 | +0.18 | +0.00 |
| | | Phase 10 | −0.05 | **−6.70** | +0.16 | −0.01 |
| `ignore_time` | realistic | Phase 10 | −0.12 | **−36.9** | +0.02 | +0.03 |
| | inflated | Phase 8 | −1.83 | −316 | +27.5 | −1.58 |
| | | Phase 10 | −0.25 | **−31.7** | +2.39 | +0.03 |
| `none` | realistic | Phase 10 | −0.12 | **−29.0** | +0.19 | −0.03 |
| | inflated | Phase 8 | −1.85 | −311 | +35.8 | −1.03 |
| | | Phase 10 | −0.15 | **−23.4** | +2.58 | +0.06 |
| `ignore_ps` | realistic | Phase 8 | −0.00 | −0.14 | +0.15 | +0.04 |
| | | Phase 10 | −0.00 | −0.46 | +0.04 | −0.04 |
| | inflated | Phase 8 | +0.00 | +0.67 | +0.31 | +0.08 |
| | | Phase 10 | +0.00 | +0.13 | +0.28 | +0.01 |

- **Factorising is still not an option.** It keeps 80% of its shift (−7σ): above τ = 1
  the correlation between decay time and phase space is still there.
- **Ignoring the time acceptance is 10 times less bad, and still not an option.** The
  fit does not find the minimum at y_CP ≈ −0.43 any more, but y_CP is still 23–37σ off.
- **Ignoring the phase-space acceptance matters little**, as before (≤ 0.5σ on y_CP).
- The realistic-truth Phase 8 numbers for `ignore_time` and `none` come from the 25-toy
  `default_extremes` run (−312σ, −309σ).

## Costs

- A toy takes 2520–2640 s of generation on one core under the same load as the Phase 9
  runs, against 5580 s (about 2×). The normalisation takes about 20 min.
- Each study stores about 3 GB of toys.
