module

public import FractalSharkProofs.ReferenceOrbit.GPU.Research.NewtonResume
public import FractalSharkProofs.ReferenceOrbit.FeatureEndpoint
public import FractalSharkProofs.ReferenceOrbit.LAv3ATGrid
import Mathlib.Analysis.SpecificLimits.Basic
import Mathlib.Tactic.GCongr
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

/-! The interactive fixed-period numerical solver in FeatureFinder.cpp.
The independent disk test in NewtonPublication has a stronger conclusion.
Here the endpoint routines are parameters. This separates what the scheduler
enforces from assumptions on MPIR and the cooperative device kernels. -/

@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.GPU.Research.InteractiveNewton

/-- The count is relative to the saved prefix. The caller excludes a terminal
chunk, which can be shorter than the other GPU chunks. -/
def due (bits units : ℕ) : Bool :=
  units != 0 && (units &&& (2^bits - 1)) == 0

theorem cadence (bits units : ℕ) :
    due bits units = true ↔ 0 < units ∧ units % 2^bits = 0 := by
  simp [due, Nat.pos_iff_ne_zero]

theorem gpu_cpu (chunks : ℕ) :
    due 9 chunks = due 19 (chunks * 1024) := by
  apply Bool.eq_iff_iff.mpr
  rw [cadence, cadence]
  change (0 < chunks ∧ chunks % 512 = 0) ↔
    (0 < chunks * 1024 ∧ chunks * 1024 % 524288 = 0)
  omega

/-- Number of interior periodic snapshots for a fresh or resumed pass.
Zero work never writes, and an exact last boundary is a terminal event. -/
def snapshots (remaining : ℕ) := (remaining - 1) / 524288

theorem periodic_prefix (remaining offset : ℕ) :
    (offset < remaining ∧ due 19 offset = true) ↔
      ∃ k, 0 < k ∧ k ≤ snapshots remaining ∧ offset = 524288 * k := by
  rw [cadence]
  unfold snapshots
  constructor
  · intro h
    refine ⟨offset / 524288, ?_⟩
    omega
  · rintro ⟨k, hk, hle, rfl⟩
    omega

/-- If enough work remains to reach a poll, the next CPU test occurs
within 16384 advances. Ending earlier returns to the caller's stop test. -/
theorem next_cpu_poll (i : ℕ) :
    ∃ j, i < j ∧ j ≤ i + 16384 ∧ j &&& (2^14 - 1) = 0 := by
  refine ⟨(i / 16384 + 1) * 16384, ?_⟩
  rw [Nat.and_two_pow_sub_one_eq_mod]
  omega

/-- A saved second derivative must refer to the same prefix as both other
values. This applies to the exact recurrence, independently of serialization. -/
theorem restored_jet (c : ℂ) {start n : ℕ} (pos : 0 < start) (le : start ≤ n)
    (saved : FeatureEndpoint.Jet)
    (z : saved.z = orbit c start) (d : saved.d = exactDerivative c start)
    (q : saved.q = FeatureEndpoint.exactSecond c start) :
    FeatureEndpoint.evaluate (fun _ => FeatureEndpoint.Jet.step c)
      FeatureEndpoint.Jet.zero saved start n = FeatureEndpoint.exactJet c n := by
  have hs : saved = FeatureEndpoint.exactJet c start := by
    cases saved
    simp_all [FeatureEndpoint.exactJet]
  rw [FeatureEndpoint.checkpoint_resume _ _ _ pos le, FeatureEndpoint.evaluate_exact]
  rw [hs, ← FeatureEndpoint.evaluate_exact c saved start, FeatureEndpoint.evaluate_fresh]

/-- `step` computes the whole proposed main step and the convergence test.
Failure and cancellation both produce none. The last pass has no restart
edge. An endpoint may not change the requested period or the working width. -/
structure Request (α : Type) where
  period : ℕ
  target : ℕ
  gpu : Bool
  inside : α → Bool
  step : ℕ → ℕ → α → Option (α × Bool)
  correct : ℕ → ℕ → α → Option α

def guardWidth {α : Type} (r : Request α) : ℕ :=
  if r.gpu then Control.finalWidth r.target else r.target + 128

structure Trace (α : Type) where
  main : ℕ
  final : ℕ
  result : Option α

variable {α : Type}

def finish (r : Request α) (c : α) : Trace α :=
  ⟨0, 1, (r.correct r.period (guardWidth r) c).filter r.inside⟩

def run (r : Request α) : ℕ → α → Trace α
  | 0, _ => ⟨0, 0, none⟩
  | n + 1, c =>
    match r.step r.period r.target c with
    | none => ⟨1, 0, none⟩
    | some (d, converged) =>
      if r.inside d then
        let t := if converged then finish r d else run r n d
        { t with main := t.main + 1 }
      else ⟨1, 0, none⟩

theorem single_pass (r : Request α) (n : ℕ) (c : α) :
    let t := run r n c
    t.main ≤ n ∧ t.final ≤ 1 ∧
      ∀ a, t.result = some a → t.final = 1 ∧ r.inside a = true ∧
        ∃ d, r.inside d = true ∧ r.correct r.period (guardWidth r) d = some a := by
  induction n generalizing c with
  | zero => simp [run]
  | succ n ih =>
    cases h : r.step r.period r.target c with
    | none => simp [run, h]
    | some p =>
      obtain ⟨d, done⟩ := p
      cases hd : r.inside d with
      | false => simp [run, h, hd]
      | true =>
        cases done with
        | false => simpa [run, h, hd] using ih d
        | true =>
          simp only [run, h, hd, ↓reduceIte, finish]
          refine ⟨by omega, by omega, ?_⟩
          intro a ok
          obtain ⟨e, inside⟩ := Option.filter_eq_some_iff.mp ok
          exact ⟨trivial, inside, d, hd, e⟩

theorem out_of_region (r : Request α) (n : ℕ) (c d : α) (done : Bool)
    (step : r.step r.period r.target c = some (d, done)) (bad : r.inside d = false) :
    run r (n + 1) c = ⟨1, 0, none⟩ := by simp [run, step, bad]

theorem stopped (r : Request α) (n : ℕ) (c : α)
    (stop : r.step r.period r.target c = none) :
    run r (n + 1) c = ⟨1, 0, none⟩ := by simp [run, stop]

/-- The check on a file marked complete uses the squared norm, avoiding
square roots and conversion to binary64 at very deep zooms. -/
theorem completed (f d : ℂ) (hd : d ≠ 0) (p : ℕ) :
    ‖f / d‖ ^ 2 * (2 : ℝ) ^ (2*p) ≤ 1 ↔ ‖f‖ ≤ ‖d‖ / 2^p := by
  have h : 0 < ‖d‖ := norm_pos_iff.mpr hd
  rw [norm_div, mul_comm 2 p, pow_mul, ← mul_pow,
    sq_le_one_iff_abs_le_one, abs_of_nonneg (by positivity), div_mul_eq_mul_div,
    div_le_iff₀ h, one_mul, le_div_iff₀ (by positivity)]

/-- Separate the error in the computed correction from the two MPIR
rounding stages. The constants are the caller's numerical obligations. -/
theorem subtraction {c actual step guarded stored : ℂ} {es eg ep : ℝ}
    (correction : ‖step - actual‖ ≤ es)
    (guard : ‖guarded - (c - step)‖ ≤ eg)
    (publication : ‖stored - guarded‖ ≤ ep) :
    ‖stored - (c - actual)‖ ≤ ep + eg + es := by
  calc
    _ = ‖(stored - guarded) + (guarded - (c - step)) + (actual - step)‖ := by
      congr 1
      ring
    _ ≤ ‖stored - guarded‖ + ‖guarded - (c - step)‖ + ‖actual - step‖ :=
      (norm_add_le _ _).trans (add_le_add_left (norm_add_le _ _) _)
    _ ≤ ep + eg + es := by
      rw [norm_sub_rev actual]
      exact add_le_add (add_le_add publication guard) correction

/-- An exact zero with a nonsingular slope may have a smaller period.
The numerical correction alone never proves least period. -/
theorem smaller_period :
    orbit (-1) 2 = 0 ∧ orbit (-1) 4 = 0 ∧ exactDerivative (-1) 4 = -1 := by
  norm_num [orbit, exactDerivative]

/-- A uniform bound on the critical orbit and its first two derivatives.
The radius 1/64 leaves room to bound the Halley denominator away from
zero independently of the requested return length. -/
theorem origin_jet {c : ℂ} (small : ‖c‖ ≤ 1/64) (n : ℕ) :
    ‖orbit c n‖ ≤ 2*‖c‖ ∧ ‖exactDerivative c n‖ ≤ 2 ∧
    ‖FeatureEndpoint.exactSecond c n‖ ≤ 16 := by
  induction n with
  | zero => simp [orbit, exactDerivative, FeatureEndpoint.exactSecond, norm_nonneg]
  | succ n ih =>
    obtain ⟨z,d,q⟩ := ih
    rw [orbit, exactDerivative, FeatureEndpoint.exactSecond, FeatureEndpoint.secondUpdate]
    refine ⟨(norm_add_le _ _).trans ?_, (norm_add_le _ _).trans ?_, ?_⟩
    · rw [norm_pow]
      calc
        _ ≤ (2*‖c‖)^2 + ‖c‖ := by gcongr
        _ ≤ _ := by nlinarith [norm_nonneg c]
    · simp only [norm_mul, norm_one, Complex.norm_ofNat]
      calc
        _ ≤ 2*(2*‖c‖)*2 + 1 := by gcongr
        _ ≤ _ := by linarith
    · rw [norm_mul, Complex.norm_ofNat]
      refine (mul_le_mul_of_nonneg_left (norm_add_le _ _) (by norm_num : (0:ℝ) ≤ 2)).trans ?_
      rw [norm_pow, norm_mul]
      calc
        _ ≤ 2*(2^2 + 2*‖c‖*16) := by gcongr
        _ ≤ _ := by linarith

/-- No higher-period center lies in the small disk, although zero is a
simple root of every positive return equation. -/
theorem origin_center {c : ℂ} (small : ‖c‖ ≤ 1/64) (n : ℕ) :
    (orbit c (n+1) = 0 ↔ c = 0) ∧ exactDerivative 0 (n+1) = 1 := by
  have zero (k : ℕ) : orbit 0 k = 0 := by
    induction k <;> simp_all [orbit]
  refine ⟨⟨fun h => ?_, fun h => h ▸ zero _⟩, ?_⟩
  · rw [orbit] at h
    have eq := congrArg norm (eq_neg_of_add_eq_zero_right h)
    rw [norm_neg, norm_pow] at eq
    have z := (origin_jet small n).1
    have bound := pow_le_pow_left₀ (norm_nonneg _) z 2
    exact norm_eq_zero.mp (by nlinarith [norm_nonneg c])
  · simp [exactDerivative, zero]

-- For f = z_n(c), the first remainder c*d-f is quadratic. In the
-- combination 2*(c*d-f)-c²*q its quadratic term cancels exactly.
private theorem newton_numerator {c : ℂ} (small : ‖c‖ ≤ 1/64) (n : ℕ) :
    ‖c * exactDerivative c n - orbit c n‖ ≤ 12 * ‖c‖^2 := by
  cases n with
  | zero => simp [orbit, exactDerivative]
  | succ n =>
    obtain ⟨z,d,_⟩ := origin_jet small n
    rw [orbit, exactDerivative, show ∀ x y : ℂ,
        c*(2*x*y+1)-(x^2+c) = 2*c*x*y-x^2 by intros; ring]
    refine (norm_sub_le _ _).trans ?_
    simp only [norm_mul, norm_pow, Complex.norm_ofNat]
    calc
      _ ≤ 2*‖c‖*(2*‖c‖)*2 + (2*‖c‖)^2 := by gcongr
      _ = _ := by ring

private theorem cubic_remainder {c : ℂ} (small : ‖c‖ ≤ 1/64) (n : ℕ) :
    ‖2*(c * exactDerivative c (n+1) - orbit c (n+1)) -
        c^2 * FeatureEndpoint.exactSecond c (n+1)‖ ≤ 72 * ‖c‖^3 := by
  obtain ⟨z,_,q⟩ := origin_jet small n
  have e := newton_numerator small n
  rw [orbit, exactDerivative, FeatureEndpoint.exactSecond, FeatureEndpoint.secondUpdate,
    show ∀ x y h : ℂ, 2*(c*(2*x*y+1)-(x^2+c))-c^2*(2*(y^2+x*h)) =
      -(2*(c*y-x)^2) - 2*x*c^2*h by intros; ring]
  refine (norm_sub_le _ _).trans ?_
  simp only [norm_neg, norm_mul, norm_pow, Complex.norm_ofNat]
  calc
    _ ≤ 2*(12*‖c‖^2)^2 + 2*(2*‖c‖)*‖c‖^2*16 := by gcongr
    _ ≤ _ := by
      have pos : 0 ≤ ‖c‖^3 := by positivity
      linarith only [mul_le_mul_of_nonneg_right small pos, pos]

/-- For every requested period p = n+1, exact Halley iteration in this
disk contracts toward the period-one center. The factor 512 costs only
nine bits against tripling. No floating-point trajectory is assumed. -/
theorem origin_halley {c : ℂ} (small : ‖c‖ ≤ 1/64) (n : ℕ) :
    let f := orbit c (n+1)
    let d := exactDerivative c (n+1)
    let q := FeatureEndpoint.exactSecond c (n+1)
    let den := 2*d^2 - f*q
    1 ≤ ‖den‖ ∧ ‖c - 2*f*d / den‖ ≤ 512*‖c‖^3 ∧ 512*‖c‖^3 ≤ ‖c‖/8 := by
  intro f d q den
  obtain ⟨z₀,d₀,_⟩ := origin_jet small n
  obtain ⟨z₁,d₁,q₁⟩ := origin_jet small (n+1)
  have close : ‖1 - d‖ ≤ 8*‖c‖ := by
    simp only [d, exactDerivative, show ∀ a : ℂ, 1-(a+1) = -a by
      intros; ring, norm_neg, norm_mul, Complex.norm_ofNat]
    calc
      _ ≤ 2 * (2*‖c‖) * 2 := by gcongr
      _ = _ := by ring
  have slope : 7/8 ≤ ‖d‖ := by
    have h := norm_sub_norm_le (1 : ℂ) d
    rw [norm_one] at h
    linarith
  have lower : 1 ≤ ‖den‖ := by
    apply le_trans _ (norm_sub_norm_le _ _)
    simp only [norm_mul, norm_pow, Complex.norm_ofNat]
    calc
      _ ≤ 2*(7/8:ℝ)^2 - 2*‖c‖*16 := by linarith
      _ ≤ _ := by gcongr
  have nz : den ≠ 0 := norm_pos_iff.mp (by linarith)
  refine ⟨lower, ?_, ?_⟩
  · rw [show c - 2*f*d / den = (c*den - 2*f*d) / den by
      rw [sub_div, mul_div_cancel_right₀ _ nz], norm_div]
    refine (div_le_self (norm_nonneg _) lower).trans ?_
    rw [show c*den - 2*f*d = d*(2*(c*d-f)-c^2*q) + c*q*(c*d-f) by unfold den; ring]
    refine (norm_add_le _ _).trans ?_
    simp only [norm_mul]
    have e := newton_numerator small (n+1)
    have h := cubic_remainder small n
    calc
      _ ≤ 2*(72*‖c‖^3) + ‖c‖*16*(12*‖c‖^2) := by gcongr
      _ ≤ _ := by linarith only [show 0 ≤ ‖c‖^3 by positivity]
  · have s := pow_le_pow_left₀ (norm_nonneg _) small 2
    linarith only [mul_le_mul_of_nonneg_right s (norm_nonneg c)]

/-- The ideal update for return length n+1. A real solver can round
the result or stop instead of generating an infinite sequence. -/
noncomputable def halleyNext (n : ℕ) (c : ℂ) : ℂ :=
  let f := orbit c (n+1)
  let d := exactDerivative c (n+1)
  c - 2*f*d / (2*d^2 - f*FeatureEndpoint.exactSecond c (n+1))

/-- Even an inexact Halley iteration can converge to the unintended
center. The hypothesis charges every source of numerical error in the
whole update. Exact Halley is the zero-error special case. -/
theorem origin_limit {n : ℕ} {a : ℕ → ℂ} (start : ‖a 0‖ ≤ 1/64)
    (accuracy : ∀ k, ‖a (k+1) - halleyNext n (a k)‖ ≤ ‖a k‖/8) :
    (∀ k, ‖a k‖ ≤ (1/4:ℝ)^k * ‖a 0‖) ∧ Filter.Tendsto a Filter.atTop (nhds 0) := by
  have bound (k : ℕ) : ‖a k‖ ≤ (1/4:ℝ)^k * ‖a 0‖ := by
    induction k with
    | zero => simp
    | succ k ih =>
      have small : ‖a k‖ ≤ 1/64 :=
        ih.trans ((mul_le_of_le_one_left (norm_nonneg _) (pow_le_one₀
          (by norm_num) (by norm_num : (1/4:ℝ) ≤ 1))).trans start)
      have step : ‖halleyNext n (a k)‖ ≤ ‖a k‖/8 :=
        (origin_halley small n).2.1.trans (origin_halley small n).2.2
      have err := (norm_sub_norm_le _ _).trans (accuracy k)
      rw [pow_succ]
      linarith only [err, step, ih]
  refine ⟨bound, squeeze_zero_norm bound ?_⟩
  have decay := tendsto_pow_atTop_nhds_zero_of_lt_one
    (r := (1/4:ℝ)) (by norm_num) (by norm_num)
  simpa only [zero_mul] using decay.mul_const ‖a 0‖

namespace SeedGrid
open FractalSharkProofs.DirectPrecision

/-- The least squared displacement of the parameter on a binary format.
Each component chooses its own exponent. The Word model ignores overflow,
so an exclusion also applies to any narrower finite exponent range. -/
def gap (f : Format) (x y : ℚ) := (f.round x - x)^2 + (f.round y - y)^2

theorem fits {f : Format} (pos : 1 ≤ f.mantissaBits) (x y s : ℚ) :
    gap f x y ≤ s ↔ ∃ u v : ℚ, ATGrid.Word f u ∧ ATGrid.Word f v ∧
      (u-x)^2 + (v-y)^2 ≤ s := by
  constructor
  · exact fun h => ⟨_,_,ATGrid.word f pos x, ATGrid.word f pos y,h⟩
  · rintro ⟨u,v,hu,hv,ok⟩
    exact le_trans (add_le_add (sq_le_sq.mpr (ATGrid.nearest pos hu))
      (sq_le_sq.mpr (ATGrid.nearest pos hv))) ok

/-- Increasing precision with fixed exponent range retains every word,
including signed numbers at binade boundaries. A failing width rules
out every smaller one, independently of the actual conversion rule. -/
theorem monotone {e a b : ℕ} (pos : 1 ≤ a) (more : a ≤ b) (x y : ℚ) :
    gap ⟨e,b⟩ x y ≤ gap ⟨e,a⟩ x y := by
  have widen (t : ℚ) : ATGrid.Word ⟨e,b⟩ ((Format.mk e a).round t) := by
    apply (ATGrid.word ⟨e,a⟩ pos t).finer
    simp only [ATGrid.index, ATGrid.bin, Format.emin, Format.emax]
    omega
  exact (fits (f := ⟨e,b⟩) (pos.trans more) x y _).mpr ⟨_,_,widen x,widen y,le_rfl⟩

/-- Adjacent witnesses certify the minimum without trusting the search
used to find it. Width zero is excluded from the format model. -/
theorem minimum {e p : ℕ} {x y s : ℚ} (pos : 1 ≤ p)
    (miss : p = 1 ∨ s < gap ⟨e,p-1⟩ x y) (hit : gap ⟨e,p⟩ x y ≤ s)
    (b : ℕ) (valid : 1 ≤ b) :
    (∃ u v : ℚ, ATGrid.Word ⟨e,b⟩ u ∧ ATGrid.Word ⟨e,b⟩ v ∧
      (u-x)^2 + (v-y)^2 ≤ s) ↔ p ≤ b := by
  rw [← fits (f := ⟨e,b⟩) valid]
  refine ⟨fun ok => ?_, fun h => (monotone pos h x y).trans hit⟩
  by_contra! bad
  rcases miss with first|lt
  · omega
  · exact (not_lt.mpr ((monotone valid (by omega : b ≤ p-1) x y).trans ok)) lt

end SeedGrid


/-! A parameter may round into the disk and still give a poor Newton step.
Use the state and derivative error budgets of the *whole* orbit and the
linear-solve residual. All the following bounds are absolute unless a
denominator explicitly converts a residual to parameter units. -/
namespace Correction

/-- A posteriori correction bound. The residual includes the roundoff
in the complex division. A lower bound on the true slope is essential
even if the computed step appears small. -/
theorem conditioned {z d f slope s : ℂ} {ez ed er : ℝ}
    (state : ‖z - f‖ ≤ ez) (deriv : ‖d - slope‖ ≤ ed)
    (linear : ‖s*d-z‖ ≤ er) (regular : ed < ‖d‖) :
    slope ≠ 0 ∧ ‖s - f/slope‖ ≤ (er + ez + ‖s‖ * ed) / (‖d‖ - ed) := by
  have gap : ‖d‖ - ed ≤ ‖slope‖ := by linarith [norm_sub_norm_le d slope]
  have nz : slope ≠ 0 := norm_pos_iff.mp (by linarith)
  refine ⟨nz, (le_div_iff₀ (sub_pos.mpr regular)).mpr ?_⟩
  calc
    _ ≤ ‖s - f/slope‖ * ‖slope‖ := by gcongr
    _ = ‖((s*d-z) + (z-f)) + s*(slope-d)‖ := by
      rw [← norm_mul, sub_mul, div_mul_cancel₀ _ nz]
      congr 1
      ring
    _ ≤ ‖s*d-z‖ + ‖z-f‖ + ‖s*(slope-d)‖ :=
      (norm_add_le _ _).trans (add_le_add_left (norm_add_le _ _) _)
    _ ≤ _ := by
      rw [norm_mul, norm_sub_rev slope]
      exact add_le_add (add_le_add linear state) (mul_le_mul_of_nonneg_left deriv (norm_nonneg _))

/-- The observed prefix may be at a rounded parameter. The prefix bound
charges that displacement at *every* iteration, as well as local orbit and
derivative rounding. A proposal formed at the rounded coordinate pays
the displacement once more before comparison with the exact Newton map. -/
theorem full_step {c rounded s guarded stored : ℂ} {n : ℕ}
    (observed : ℕ → FeatureEndpoint.Jet) (localError : ℕ → FeatureEndpoint.Budget)
    (zero : observed 0 = FeatureEndpoint.Jet.zero)
    (each : ∀ i, i < n → (localError i).Encloses (observed (i+1)) ((observed i).step rounded))
    {er eg ep : ℝ}
    (linear : ‖s*(observed n).d - (observed n).z‖ ≤ er)
    (guard : ‖guarded - (rounded - s)‖ ≤ eg)
    (store : ‖stored - guarded‖ ≤ ep) :
    let e := FeatureEndpoint.prefixBound observed localError rounded c n
    e.firstError < ‖(observed n).d‖ →
      exactDerivative c n ≠ 0 ∧
      ‖stored - (c - orbit c n / exactDerivative c n)‖ ≤
        ep + eg + (er + e.stateError + ‖s‖ * e.firstError) / (‖(observed n).d‖ - e.firstError) +
          ‖rounded - c‖ := by
  intro e regular
  obtain ⟨hz,hd,_⟩ := FeatureEndpoint.prefix_bound_le observed localError rounded c n zero each n le_rfl
  obtain ⟨nz,adj⟩ := conditioned ((Complex.norm_le_abs_re_add_abs_im _).trans hz)
    ((Complex.norm_le_abs_re_add_abs_im _).trans hd) linear regular
  refine ⟨nz, ?_⟩
  let a := orbit c n / exactDerivative c n
  calc
    _ ≤ ‖stored - (rounded-a)‖ + ‖(rounded-a) - (c-a)‖ := by
      simpa only [dist_eq_norm] using dist_triangle stored (rounded-a) (c-a)
    _ ≤ _ := by
      rw [sub_sub_sub_cancel_right]
      exact add_le_add (subtraction adj guard store) le_rfl

/-- The nonlinear remainder about the current parameter obeys an exact
recurrence. Unlike a second derivative at a single point, it includes all
higher terms. This yields a conditional bound on distance to an actual
root instead of just the distance to the Newton map. -/
noncomputable def remAt (c h : ℂ) (n : ℕ) :=
  orbit (c+h) n - orbit c n - exactDerivative c n * h

theorem rem_succ (c h : ℂ) (n : ℕ) :
    remAt c h (n+1) = 2 * orbit c n * remAt c h n + (orbit (c+h) n - orbit c n)^2 := by
  simp only [remAt, orbit, exactDerivative]
  ring

noncomputable def remainder (c : ℂ) (r : ℝ) : ℕ → ℝ
  | 0 => 0
  | n+1 => 2*‖orbit c n‖*remainder c r n + (‖exactDerivative c n‖*r + remainder c r n)^2

theorem encloses {c h : ℂ} {r : ℝ} (inside : ‖h‖ ≤ r) (n : ℕ) :
    ‖remAt c h n‖ ≤ remainder c r n := by
  induction n with
  | zero => simp [remAt, orbit, exactDerivative, remainder]
  | succ n ih =>
    have displaced : ‖orbit (c+h) n - orbit c n‖ ≤ ‖exactDerivative c n‖*r + remainder c r n := by
      rw [show orbit (c+h) n - orbit c n = exactDerivative c n*h + remAt c h n by
        unfold remAt; ring]
      apply (norm_add_le _ _).trans
      rw [norm_mul]
      exact add_le_add (mul_le_mul_of_nonneg_left inside (norm_nonneg _)) ih
    rw [rem_succ, remainder]
    apply (norm_add_le _ _).trans
    rw [norm_mul, norm_mul, Complex.norm_ofNat, norm_pow]
    gcongr

theorem accuracy {c h stored : ℂ} {r endpoint tol : ℝ} {n : ℕ}
    (inside : ‖h‖ ≤ r) (root : orbit (c+h) n = 0) (regular : exactDerivative c n ≠ 0)
    (numeric : ‖stored - (c - orbit c n / exactDerivative c n)‖ ≤ endpoint)
    (enough : endpoint + remainder c r n / ‖exactDerivative c n‖ ≤ tol) :
    ‖stored - (c+h)‖ ≤ tol := by
  have exact : (c - orbit c n / exactDerivative c n) - (c+h) =
      remAt c h n / exactDerivative c n := by
    rw [remAt, root, sub_div, zero_sub, neg_div, mul_div_cancel_left₀ _ regular]
    ring
  have triangle := dist_triangle stored (c - orbit c n / exactDerivative c n) (c+h)
  simp only [dist_eq_norm] at triangle
  apply triangle.trans
  rw [exact, norm_div]
  exact (add_le_add numeric (div_le_div_of_nonneg_right (encloses inside n) (norm_nonneg _))).trans enough

end Correction


namespace Probe

/-- A positive last step allows recovery of K from the two existing
checkpoint fields. Only the real identity is asserted. HDR rounding can
schedule another probe but cannot turn a forecast into an acceptance. -/
theorem predict {k normSq : ℝ} (pos : 0 < normSq) :
    let e := k * normSq^2
    (e / normSq^2) * e^2 = k * e^2 := by
  intro e
  have h : e / normSq^2 = k := mul_div_cancel_right₀ _ (by positivity)
  rw [h]

/-- This strict dimensionless gate is expressed in terms of the
normalized binary exponent of rho squared. The C++ gate includes -12
and therefore only implies a strict bound of 2^-11. -/
theorem local_gate {m t : ℝ} (mantissa : m < 2) (unit : 0 < t)
    (exponent : t ≤ 1 / 4096) : m*t < 1 / 2048 := by
  linarith only [mul_lt_mul_of_pos_right mantissa unit, exponent]

/-- For an ideal Newton step, the local estimate E is the squared
correction times the dimensionless square. No assertion about third
derivatives or root identity follows from the test alone. -/
theorem measured {z d q : ℂ} (nz : d ≠ 0) :
    ‖z/d‖^4 * ‖q‖^2 / ‖d‖^2 =
      ‖z/d‖^2 * (‖z‖^2 * ‖q‖^2 / (‖d‖^2)^2) := by
  rw [norm_div]
  have h := norm_ne_zero_iff.mpr nz
  field_simp

/-- The observation β contains the residual and both derivatives of
one complete orbit. A miss is consumed at the same coordinate using
that very observation. None encodes cancellation or numerical failure.
Both corrections must include the guarded and stored radius tests. -/
structure Policy (α β : Type) where
  target : ℕ
  period : ℕ
  inside : α → Bool
  evaluate : ℕ → ℕ → α → Option β
  measured : β → Bool
  main : α → β → Option (α × Bool × Bool)
  polish : α → β → Option α

variable {β : Type}

def width (p : Policy α β) (probe : Bool) := p.target + if probe then 128 else 0

def correct (p : Policy α β) (x : α) (b : β) :=
  (p.polish x b).filter p.inside

def last (p : Policy α β) (x : α) : Trace α :=
  ⟨0,1,(p.evaluate p.period (width p true) x).bind (correct p x)⟩

def solve (p : Policy α β) : ℕ → Bool → α → Trace α
  | 0, _, _ => ⟨0,0,none⟩
  | n+1, probe, x =>
    match p.evaluate p.period (width p probe) x with
    | none => ⟨1,0,none⟩
    | some b =>
      if probe && p.measured b then ⟨0,1,correct p x b⟩
      else
        match p.main x b with
        | none => ⟨1,0,none⟩
        | some (y, done, next) =>
          if p.inside y then
            let rest := if done then last p y else solve p n next y
            { rest with main := rest.main + 1 }
          else ⟨1,0,none⟩

/-- At most one terminal correction and no restart, even with arbitrary
predictions. Every published point comes from a measured full-period
endpoint at P+128, including a successful early probe. -/
theorem one_correction (p : Policy α β) (n : ℕ) (probe : Bool) (x : α)
    (inside : p.inside x = true) :
    let t := solve p n probe x
    t.main ≤ n ∧ t.final ≤ 1 ∧
      ∀ y, t.result = some y → t.final = 1 ∧ p.inside y = true ∧
        ∃ a b, p.inside a = true ∧ p.evaluate p.period (p.target+128) a = some b ∧
          p.polish a b = some y := by
  induction n generalizing x probe with
  | zero => simp [solve]
  | succ n ih =>
    rw [solve]
    split
    · simp
    next b he =>
      split
      next ok =>
        have hp := (Bool.and_eq_true _ _).mp ok |>.1
        subst probe
        simp only [width, ↓reduceIte] at he
        simp only [correct, Nat.zero_le, le_refl, true_and]
        intro y h
        obtain ⟨hb,hy⟩ := Option.filter_eq_some_iff.mp h
        exact ⟨hy,x,b,inside,he,hb⟩
      split
      · simp
      next y done next _ =>
        split
        next hy =>
          cases done
          · simpa only [Bool.false_eq_true, ↓reduceIte, Nat.succ_le_succ_iff] using ih next y hy
          · simp only [↓reduceIte, last, Nat.succ_le_succ_iff, Nat.zero_le, le_refl, true_and]
            intro z h
            obtain ⟨b,hb,hz⟩ := Option.bind_eq_some_iff.mp h
            obtain ⟨hp,hi⟩ := Option.filter_eq_some_iff.mp hz
            exact ⟨hi,y,b,hy,hb,hp⟩
        · simp

/-- A partial CPU main record at a derivative width above the target
must be a probe, even if checkpointed convergence estimates are stale.
Zero denotes a completed step and is never reused as an inner prefix. -/
def resume (target normal saved index : ℕ) (cpu : Bool) : Option Bool :=
  if !cpu || index == 0 then none
  else if saved == target+128 then some true
  else if saved == normal then some false
  else none

theorem compatible {p m s i : ℕ} {cpu probe : Bool} (base : m ≤ p) :
    resume p m s i cpu = some probe ↔
      cpu = true ∧ 0 < i ∧ s = (if probe then p+128 else m) := by
  cases cpu <;> cases probe <;> simp [resume]
  split_ifs <;> simp_all
  omega

/-- Compare equal remaining work. A hit replaces main+guard with one
guard, a miss replaces one main by a guard. Costs can be in any common
unit, and overhead includes the extra host-side checks. -/
theorem break_even (hits misses main guard common overhead : ℕ) :
    common + (hits + misses) * guard + overhead <
      common + (hits + misses) * main + hits * guard ↔
    misses * guard + overhead < (hits + misses) * main := by
  rw [add_mul hits misses guard]
  omega

theorem five_percent (normal main guard overhead : ℕ) :
    100 * (normal * main + guard + overhead) ≤ 95 * ((normal+1)*main + guard) ↔
      normal * main + guard + 20 * overhead ≤ 19 * main := by
  rw [Nat.add_mul, one_mul]
  omega

end Probe

end FractalSharkProofs.ReferenceOrbit.GPU.Research.InteractiveNewton
