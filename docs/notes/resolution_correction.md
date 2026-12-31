# Phase 15 — Correcting the resolution bias

Phase 14 measured the bias of a fit that ignores both resolutions: y_CP moves by
−0.30σ_stat (−0.38·10⁻³), the sum of −0.14σ (time, σ_t = 0.05) and −0.15σ (momentum,
C23), and by −1.2σ with both doubled. This phase corrects it in the fit. Decision
[C27](../decisions.md#confirmed-decisions).

## Why two different corrections

The rate relative to e^{−τ} is linear in three bilinears of the amplitudes,

    |R_D⁰|² = |c|² |A_f|² + |s|²|ζ|² |Ā_f|² + 2 Re(c̄ s ζ A_f* Ā_f),

with c = cosh(wτ/2), s = sinh(wτ/2)/w and ζ = z_CP + Δz (for a D̄⁰: A_f ↔ Ā_f,
ζ = z_CP − Δz). Each term of c and s is an exponential e^{−aτ}, with a = 1 plus terms of
the size of the mixing parameters.

**Time resolution (B1): the normalisation.** A Gaussian resolution turns e^{−aτ} into
e^{−aτ + a²σ_t²/2} wherever τ is many σ_t above 0 (here τ ≥ 1 = 20σ_t). Relative to the
term with a = 1, that is a shift of the mixing clock by σ_t² = 0.0025 lifetimes, about
10⁻³ of the mixing terms: negligible. Any other per-event factor, such as the acceptance
at the true τ, does not depend on the mixing parameters and cancels in the data term,
which can keep the rate at the measured τ. What the resolution does change is the
*distribution* of the measured decay times: it is the true one, e^{−τ}ε(τ, p),
convolved with the resolution and then cut to the window. The fit learns y_CP partly
from the decay-time distribution (the effective lifetime), so a normalisation that
follows the true-τ distribution (Phases 11 and 14) leaves an additive bias. It is
nearly the same for both truths (−0.13σ and −0.11σ in Phase 11). B1 therefore
reconstructs the normalisation sample in decay time like the data: acceptance at the
true τ, window and moments at the measured τ.

The proposal (P26) had the moments at the true τ. A test on 4 stored toys showed that
version leaves the bias (−0.24σ against −0.23σ uncorrected, on one toy, with the same
data and almost the same normalisation events), and that moments at the measured τ
remove it:

| σ_t | Uncorrected | B1, moments at the true τ | B1, moments at the measured τ |
|---|---|---|---|
| 0.05 | −0.12 ± 0.05σ | (one toy: −0.24 vs −0.23 uncorrected) | +0.01 ± 0.05σ |
| 0.10 | −0.50 ± 0.08σ | — | −0.03 ± 0.08σ |

(4 toys of the default truth, 10⁶ normalisation events; C27 amended accordingly.)

**Momentum resolution (B2): the data term.** Phase 12 showed that this bias comes from
evaluating the amplitudes at the reconstructed points, where the narrow φ (Γ ≈ 4 MeV) is
broader than in the model; a normalisation reconstructed like the data does not remove
it. The likelihood of a reconstructed point is the rate averaged over the true points
that lead to it. Because the rate is linear in the bilinears, and the couplings are
fixed, it is enough to average the three bilinears per event:

    ⟨B⟩(p_reco) ≈ (1/K) Σ_k B(p_reco ⊕ δ_k),   B ∈ {|A_f|², |Ā_f|², A_f* Ā_f}

where each copy smears the reconstructed laboratory momenta again with the same
resolution model and mass constraint. The averages are computed once per toy, so the
fit is as fast as before. The normalisation then needs the rate at the true points,
which is the normalisation sample with its true kinematics.

The re-smearing around p_reco approximates the average over P(p_true | p_reco). The
rate itself, including the φ peak, is in the average; what is neglected is the
variation of the phase-space density, the acceptance and the resolution over about
1 MeV. That is second order, like the bias itself. The study measures what remains.

## Setup

- `Scenario.time_correction` (B1), `Scenario.momentum_correction` (B2), and
  `Scenario.correction_scale`: the resolutions the corrections assume, relative to the
  true ones (both parts). `StudyConfig.correction_copies` is K (20).
- **Normalisation (B1):** when a scenario has a time correction, the true τ of all the
  normalisation samples of the study are drawn in the generation window [0.5, 10.5).
  Each sample cuts its own window: the true τ in [1, 10) without a time correction,
  the measured τ with one (and its moments are then at the measured τ). The smearing draws are shared, so all scenarios keep common
  random numbers. A sample without smearing is then a different (equally distributed)
  draw from Phase 14's, so the uncorrected scenarios repeat Phase 14 only within the
  normalisation noise.
- **Data (B2):** `convolved_bilinears` makes K copies of each reconstructed event, with
  their own seed (`[seed, 4, toy]`). The reconstruction and the averages are done once per
  toy for all its events and shared by the scenarios that differ only by the τ cut.
  `RateSample.bilinears` carries them to the likelihood (`rate_from_bilinears`).
- **The staged evaluation of the amplitudes (C29)** makes the K copies affordable: 4× faster
  than the full chains on the NumPy backend.
- **Toys:** the stored toys of Phase 14, refitted (`--toys-from`); same seeds,
  generation settings and closure.

Studies: `configs/study/resolution_correction_{default,inflated}.yaml` (100 toys each),
and `resolution_correction_k80_{default,inflated}.yaml` (K = 80 on the first 20 toys;
the first 20 copies are those of K = 20, so the comparison is paired). A diagnostic,
`resolution_split_x2_inflated.yaml` (100 toys), corrects the doubled resolutions one at
a time. Scenarios, each paired with the closure:

| Scenario | Data | Correction |
|---|---|---|
| `time_0.05`, `momentum_nominal`, `both_nominal`, `both_x2` | as in Phase 14 | none |
| `time_0.05_corrected` | σ_t = 0.05 | B1 |
| `momentum_nominal_corrected` | momentum scale 1 | B2 |
| `both_nominal_corrected` | both | B1 + B2 |
| `both_x2_corrected` | σ_t = 0.10, momentum scale 2 | B1 + B2 |
| `both_nominal_corrected_0.8`, `_1.2` | both | B1 + B2 assuming 0.8× and 1.2× the resolutions |

**Success criterion (C27):** residual |Δy_CP| ≤ 0.05σ for `both_nominal_corrected` and
≤ 0.1σ for `both_x2_corrected`, with x_CP, Δx and Δy unchanged.

## Results

Shifts from the closure fit, in σ_stat, 100 toys, K = 20 (`d02hhhh-toys report`). All
fits are valid. σ_stat(y_CP) = 1.29·10⁻³ (default), 1.28·10⁻³ (inflated).

| Scenario | Truth | x_CP | y_CP | Δx | Δy |
|---|---|---|---|---|---|
| `both_nominal` (uncorrected) | default | −0.09 ± 0.03 | −0.28 ± 0.02 | +0.02 ± 0.02 | +0.03 ± 0.02 |
| | inflated | −0.05 ± 0.03 | −0.27 ± 0.02 | +0.00 ± 0.03 | +0.02 ± 0.02 |
| `both_x2` (uncorrected) | default | −0.07 ± 0.06 | −1.16 ± 0.04 | −0.06 ± 0.05 | +0.04 ± 0.04 |
| | inflated | −0.12 ± 0.05 | −1.14 ± 0.04 | +0.00 ± 0.05 | +0.07 ± 0.04 |
| `time_0.05_corrected` | default | +0.01 ± 0.01 | +0.00 ± 0.01 | +0.01 ± 0.01 | +0.01 ± 0.01 |
| | inflated | −0.00 ± 0.01 | −0.01 ± 0.01 | −0.01 ± 0.01 | −0.01 ± 0.01 |
| `momentum_nominal_corrected` | default | +0.00 ± 0.02 | −0.01 ± 0.01 | +0.01 ± 0.01 | +0.01 ± 0.01 |
| | inflated | −0.02 ± 0.02 | −0.04 ± 0.02 | −0.01 ± 0.02 | +0.00 ± 0.01 |
| `both_nominal_corrected` | default | +0.01 ± 0.02 | **−0.01 ± 0.01** | +0.02 ± 0.02 | +0.02 ± 0.01 |
| | inflated | −0.02 ± 0.02 | **−0.05 ± 0.02** | −0.02 ± 0.02 | −0.01 ± 0.02 |
| `both_x2_corrected` | default | −0.01 ± 0.03 | **−0.05 ± 0.03** | +0.03 ± 0.03 | +0.02 ± 0.02 |
| | inflated | −0.04 ± 0.03 | **−0.16 ± 0.03** | −0.01 ± 0.03 | +0.00 ± 0.02 |
| `both_nominal_corrected_0.8` | default | −0.00 ± 0.02 | −0.10 ± 0.01 | +0.02 ± 0.02 | +0.02 ± 0.01 |
| | inflated | −0.03 ± 0.02 | −0.13 ± 0.02 | −0.02 ± 0.02 | −0.00 ± 0.02 |
| `both_nominal_corrected_1.2` | default | +0.01 ± 0.02 | +0.10 ± 0.01 | +0.03 ± 0.02 | +0.02 ± 0.01 |
| | inflated | −0.01 ± 0.02 | +0.03 ± 0.02 | −0.02 ± 0.02 | −0.01 ± 0.02 |

- The corrections remove 95% of the bias: −0.28σ → −0.01σ (nominal) and −1.16σ → −0.05σ
  (×2) for the default truth, which meets the C27 criterion. x_CP, Δx and Δy stay
  within 0.03σ.
- **The inflated truth does not meet it at K = 20:** −0.05 ± 0.02σ (nominal, at the
  limit) and −0.16 ± 0.03σ (×2, limit 0.1σ).
- A wrong assumed resolution moves y_CP linearly: ±20% gives ∓0.10σ, about a third of
  the uncorrected bias (the bias goes as σ², so 1 − 0.8² = 36%). For the inflated truth
  the scan is centred near 1.15×, which is the residual above seen from the other side.

### Where the inflated residual comes from

The diagnostic corrects one doubled resolution at a time (100 toys, same stored toys):

| Scenario (inflated) | x_CP | y_CP | Δx | Δy |
|---|---|---|---|---|
| `time_0.10` | −0.04 ± 0.01 | −0.48 ± 0.01 | +0.02 ± 0.01 | +0.01 ± 0.01 |
| `time_0.10_corrected` | −0.04 ± 0.01 | −0.05 ± 0.01 | −0.02 ± 0.01 | −0.00 ± 0.01 |
| `momentum_x2` | −0.08 ± 0.05 | −0.63 ± 0.04 | −0.02 ± 0.05 | +0.04 ± 0.04 |
| `momentum_x2_corrected` | −0.00 ± 0.03 | −0.11 ± 0.02 | +0.01 ± 0.03 | +0.00 ± 0.02 |
| `both_x2_corrected` | −0.04 ± 0.03 | −0.16 ± 0.03 | −0.01 ± 0.03 | +0.00 ± 0.02 |

The two residuals add up (−0.05 − 0.11 = −0.16σ). They have different causes.

**Momentum: the finite number of copies.** The likelihood takes the log of a rate built
from averages over K copies. The log of a noisy average is biased by about
−Var(B)/(2K⟨B⟩²), and this bias depends on the mixing parameters through the weights
of the three bilinears. Paired on the same 20 toys (K = 80 shares its first 20 copies
with K = 20), y_CP moves as follows:

| Scenario | Truth | K = 20 | K = 80 | K80 − K20 (paired) | 1/K extrapolation to K → ∞ |
|---|---|---|---|---|---|
| `momentum_nominal_corrected` | inflated | −0.012 | +0.008 | +0.021 ± 0.005 | +0.015 |
| `both_nominal_corrected` | inflated | −0.014 | +0.007 | +0.020 ± 0.005 | +0.013 |
| `momentum_x2_corrected` | inflated | −0.092 | −0.028 | +0.065 ± 0.010 | −0.006 |
| `both_x2_corrected` | inflated | −0.126 | −0.061 | +0.065 ± 0.011 | −0.040 |
| `momentum_nominal_corrected` | default | +0.026 | +0.035 | +0.008 ± 0.006 | +0.037 |
| `both_nominal_corrected` | default | +0.019 | +0.027 | +0.009 ± 0.006 | +0.030 |
| `both_x2_corrected` | default | −0.043 | −0.016 | +0.028 ± 0.013 | −0.007 |

(The 20-toy means have a statistical error of about 0.03σ (nominal) and 0.05σ (×2); the
paired differences are much more precise.) The K dependence is 4 times larger at ×2
than at nominal, as expected from a variance that grows with the resolution, and about
twice as large for the inflated truth as for the default one. Extrapolated in 1/K, the
momentum residual at ×2 is −0.01σ: the re-smearing itself (hypothesis (b), the neglected
density gradient) leaves nothing visible at this precision.

**Time: the mixing clock.** The time residual is −0.014 ± 0.008σ at σ_t = 0.05 and
−0.052 ± 0.012σ at σ_t = 0.10: 4 times larger, as σ_t². It is +0.003 ± 0.008σ for the
default truth, whose y_CP is 4 times smaller. This is the shift of the mixing clock that
B1 neglects: the convolution turns each e^{−aτ} into e^{−aτ}e^{a²σ_t²/2}, so the mixing
terms are those at τ − σ_t². At σ_t = 0.10 that is 0.01 lifetimes, about 0.4% of the
lever arm in τ, i.e. ~4·10⁻³ of y_CP = 0.025, or ~0.08σ: the order and the sign of the
residual. "Negligible" in the section above holds for the default truth and the nominal
σ_t, not for both doubled. B1 also leaves the x_CP shift of `time_0.10` (−0.04 ± 0.01σ,
uncorrected and corrected alike; it is 0.00 at σ_t = 0.05); its cause is not known yet.

**Summary.** With K → ∞ and the clock shift, the inflated residual at ×2 would be
about −0.01σ (momentum) and ~0 (time), within the criterion. Both fixes are
decision [C30](../decisions.md#confirmed-decisions).

## Refinements (C30)

- **Jackknife over the copies** (`correction_jackknife`): the K copies are averaged in
  two halves, a and b. The rate is linear in the bilinears, so the rate of all the
  copies is R = (R_a + R_b)/2, and each event contributes
  2 ln R − (ln R_a + ln R_b)/2, which has no 1/K bias. The copies are those of C27 (the
  halves average to the C27 bilinears), so the comparison with C27 is paired.
- **Mixing clock** (`clock_shift`): with a time correction, the data and the
  normalisation moments are evaluated at the measured τ − σ_t² (σ_t as assumed by the
  correction); the window still cuts the measured τ.

Studies: `configs/study/resolution_correction_c30_{default,inflated}.yaml`, on the stored
toys of Phase 14 (100 each), with the corrected scenarios of C27 and
`time_0.10_corrected`, `momentum_x2_corrected`.

### Results

Shifts from the closure fit, in σ_stat, 100 toys, K = 20. All fits are valid. The closure
fits are identical to those of C27, so the last column is a paired difference, with a much
smaller error than the shifts themselves.

| Scenario | Truth | x_CP | y_CP | Δx | Δy | y_CP: C30 − C27 (paired) |
|---|---|---|---|---|---|---|
| `time_0.05_corrected` | default | +0.01 ± 0.01 | +0.01 ± 0.01 | +0.01 ± 0.01 | +0.01 ± 0.01 | +0.004 |
| | inflated | +0.02 ± 0.01 | +0.00 ± 0.01 | −0.01 ± 0.01 | −0.01 ± 0.01 | +0.017 |
| `time_0.10_corrected` | default | +0.02 ± 0.01 | +0.02 ± 0.01 | +0.02 ± 0.01 | −0.00 ± 0.01 | |
| | inflated | +0.03 ± 0.01 | +0.02 ± 0.01 | −0.01 ± 0.01 | −0.01 ± 0.01 | +0.067 |
| `momentum_nominal_corrected` | default | +0.00 ± 0.02 | +0.00 ± 0.01 | +0.01 ± 0.01 | +0.01 ± 0.01 | +0.017 ± 0.001 |
| | inflated | −0.01 ± 0.02 | −0.02 ± 0.02 | −0.01 ± 0.02 | +0.00 ± 0.01 | +0.015 ± 0.001 |
| `momentum_x2_corrected` | default | −0.02 ± 0.03 | +0.01 ± 0.02 | +0.01 ± 0.03 | +0.02 ± 0.02 | |
| | inflated | −0.01 ± 0.03 | −0.05 ± 0.02 | +0.01 ± 0.03 | +0.00 ± 0.02 | +0.055 ± 0.001 |
| `both_nominal_corrected` | default | +0.01 ± 0.02 | **+0.01 ± 0.01** | +0.02 ± 0.02 | +0.02 ± 0.01 | +0.021 ± 0.001 |
| | inflated | +0.00 ± 0.02 | **−0.02 ± 0.02** | −0.02 ± 0.02 | −0.01 ± 0.02 | +0.032 ± 0.001 |
| `both_x2_corrected` | default | −0.01 ± 0.03 | **+0.03 ± 0.03** | +0.02 ± 0.03 | +0.02 ± 0.02 | +0.075 ± 0.001 |
| | inflated | +0.02 ± 0.03 | **−0.04 ± 0.03** | +0.00 ± 0.03 | −0.01 ± 0.02 | +0.122 ± 0.002 |

(Paired errors below 0.0005 are not shown. The C27 values of the `inflated` ×2 scenarios
with one resolution are those of `resolution_split_x2_inflated`; there are none for the
default truth.)

- **The C27 criterion is now met for both truths:** y_CP moves by at most 0.02σ at the
  nominal resolutions (limit 0.05σ) and 0.04σ at ×2 (limit 0.1σ). x_CP, Δx and Δy stay
  within 0.03σ in every scenario.
- **The clock shift** moves y_CP by +0.017σ at σ_t = 0.05 and +0.067σ at σ_t = 0.10 for the
  inflated truth: 4 times larger, as σ_t². The time residual goes from −0.05σ to
  +0.02 ± 0.01σ.
- **The clock shift also acts on x_CP:** +0.071σ at σ_t = 0.10, which turns the −0.04 ± 0.01σ
  of C27 into +0.03 ± 0.01σ. The C27 shift is thus compatible in size with the neglected
  clock shift, but the small excess of opposite sign (2.3 standard errors) is not explained.
- **The jackknife** recovers +0.055σ at ×2 (inflated) and leaves −0.05 ± 0.02σ. On the 20 toys
  with K = 80 it agrees with K = 80 (−0.009 ± 0.011σ), but the 1/K extrapolation expected
  another +0.02σ. It therefore removes most of the finite-K bias, at K = 20 cost; a small
  higher-order remainder at ×2 cannot be excluded.
