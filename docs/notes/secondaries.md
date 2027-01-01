# Phase 16 — Secondary D⁰ from b-hadron decays

A D⁰ from a b-hadron decay does not come from the primary vertex (PV). Its decay time
measured from the PV includes part of the b flight, while its mixing runs from its own
production vertex. Decision [C28](../decisions.md#confirmed-decisions). The numbers are
toy values, to be tuned on Run 3 simulation.

This note covers step 1: the fit **ignores** the secondaries. Step 2, a fit that models
them, is still to be done.

## Model

- The b hadron has the emulator's production spectrum, with p₀ scaled by m_B/m_D,
  m = 5.28 GeV and cτ = 456 µm.
- b → D⁰X is a two-body decay, isotropic, with m_X uniform in [0.5, 3.0] GeV.
- The D⁰ decays after its own time τ, which drives the mixing. The measured time is the
  flight from the PV, projected on the D⁰ momentum.
- IPχ²(D⁰) < 9 is applied to all events (prompt and secondary).
- Secondaries are 3% of the selected events with τ in [1, 10): 3093 per tag, added to
  1·10⁵ prompt decays.

| After the selection | IPχ² < 9 | IPχ² < 4 |
|---|---|---|
| Secondary fraction | 3.0% | 2.0% |
| Prompt decays kept, relative to IPχ² < 9 | 100% | 95.7% |
| Secondaries kept, relative to IPχ² < 9 | 100% | 64% |
| Mean of measured − true τ, secondaries | 0.57 | 0.46 |

## Studies

`configs/study/secondary_{default,inflated}.yaml`, 100 toys each. The closure fits the
prompt decays alone; the other two scenarios add the secondaries and fit them as if they
were prompt. The truths are the default one (x_CP = 0.004, y_CP = 0.006, Δx = Δy = 0)
and the inflated one (0.03, 0.025, 0.005, −0.003).

### Closure

Pull means over 100 toys (error 0.10); all fits are valid and the pull widths are
compatible with 1.

| Truth | x_CP | y_CP | Δx | Δy |
|---|---|---|---|---|
| default | +0.02 | +0.32 | −0.04 | +0.14 |
| inflated | −0.11 | −0.06 | −0.15 | +0.04 |

The y_CP mean of the default truth is 3 standard errors from zero. The expected offset
from the finite normalisation sample is σ_norm = 0.13σ for this parameter
([moments](moments.md)), which covers part of it. The shifts below are paired with the
closure on the same toys, so a common offset cancels in them.

### Shifts when the secondaries are ignored

In units of σ_stat (σ_stat = 1.6·10⁻³ for x_CP and Δx, 1.3·10⁻³ for y_CP and Δy):

| Scenario | Truth | x_CP | y_CP | Δx | Δy |
|---|---|---|---|---|---|
| IPχ² < 9 | default | +0.00 ± 0.02 | +0.01 ± 0.02 | −0.04 ± 0.02 | +0.03 ± 0.02 |
| IPχ² < 4 | default | +0.00 ± 0.03 | +0.00 ± 0.02 | −0.02 ± 0.02 | +0.03 ± 0.02 |
| IPχ² < 9 | inflated | −0.13 ± 0.02 | −0.11 ± 0.02 | −0.02 ± 0.02 | +0.01 ± 0.02 |
| IPχ² < 4 | inflated | −0.09 ± 0.02 | −0.04 ± 0.02 | +0.00 ± 0.03 | −0.01 ± 0.03 |

## Reading of the results

- For the **default truth** no parameter moves by more than 0.04σ.
- For the **inflated truth** x_CP moves by −0.13σ (−0.21·10⁻³) and y_CP by −0.11σ
  (−0.14·10⁻³): both towards zero, by less than 1% of their values.
- The size agrees with a simple **dilution** of the mixing: a fraction f = 3% of the
  events has its mixing at a time earlier than the measured one by 0.57, for a mean
  measured time of 2.16. The mixing parameters are then underestimated by about
  f × 0.57 / 2.16 ≈ 0.8%, or 0.24·10⁻³ for x_CP and 0.20·10⁻³ for y_CP. This is an
  order-of-magnitude argument, not a calculation of the bias.
- **IPχ² < 4** removes a third of the secondaries and 4% of the prompt decays. It
  reduces the x_CP shift to −0.09σ and the y_CP shift to −0.04σ.
