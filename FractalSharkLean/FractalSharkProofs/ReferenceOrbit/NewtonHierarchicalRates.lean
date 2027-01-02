module

public import FractalSharkProofs.ReferenceOrbit.NewtonHierarchicalSolver
public import FractalSharkProofs.VariablePrecision.Schedule
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-! Applying the scalar rate tests to a hierarchical path. The same
Delivered witness supports two independent tests. The aggregate
test uses the full box cost at the exact jet. The component tests
instead charge the residual at the center and the three radii.
Neither test assumes a particular engine, working width or jump count. -/

@[expose] public section

namespace FractalSharkProofs.ReferenceOrbit.NewtonHierarchicalRates
noncomputable section

open FeatureEndpoint NewtonHybridSolve NewtonHybridShift NewtonHybridCorrection
open NewtonHierarchicalTransport NewtonHierarchicalPath NewtonHierarchicalCorrection
open FractalSharkProofs.VariablePrecision

variable {x : Jet} {e : Radii} {m : Method} {a b root : ℂ} {B : ℕ → ℝ}
  {p start d l n t k : ℕ} {R tol ρ z₀ d₀ q₀ j s : ℝ}

/-- A polynomial remainder at the actual root distance. The recurrence
used by the hybrid tail certificate replaces a Lipschitz estimate here. -/
theorem remainder (tail : Tail a R B p) (zeroAt : orbit root p = 0) (near : ‖a-root‖ ≤ R) :
    ‖model (exactJet a p) (a-root)‖ ≤ B p * ‖a-root‖^3 := by
  have rem := tail.residual near
  rw [sub_sub_cancel, zeroAt, zero_sub, norm_neg] at rem
  exact rem

theorem linear (tail : Tail a R B p) (zeroAt : orbit root p = 0) (near : ‖a-root‖ ≤ R) :
    ‖newtonDefect (exactJet a p) (a-root)‖ ≤
      (‖(exactJet a p).q‖/2 + B p*R)*‖a-root‖^2 := by
  have h := first_order le_rfl (remainder tail zeroAt near)
  unfold first at h
  apply h.trans
  have loss := mul_le_mul_of_nonneg_right
    (mul_le_mul_of_nonneg_left near (tail.nonnegative p le_rfl)) (sq_nonneg ‖a-root‖)
  linarith only [loss]

/-- Using the already paid tolerance needs no allocation hypothesis.
In particular this bound is meaningful even for an accepted step
whose tolerance does not decrease fast enough to certify its order. -/
theorem stored (path : Path a start p d l x e) (w : Delivered m a b x e tol)
    (tail : Tail a R B p) (zeroAt : orbit root p = 0) (near : ‖a-root‖ ≤ R) :
    ‖b-root‖ ≤ tol +
      m.allowance (exactJet a p) ‖a-root‖ (B p*‖a-root‖^3) / w.lower := by
  let y := exactJet a p
  have step : Trial a b (numerator y m) (m.divisor y) w.step w.residual ‖(a-b)-w.step‖ :=
    ⟨w.bounded y path.sound, le_rfl⟩
  have fit : ‖m.divisor y * (a-root) - numerator y m‖ ≤
      m.allowance y ‖a-root‖ (B p*‖a-root‖^3) := by
    have rem := remainder tail zeroAt near
    cases m with
    | newton => exact first_order le_rfl rem
    | halley =>
      have bound := second_order le_rfl rem
      unfold halleyDefect at bound
      rw [mul_right_comm (2 : ℂ) (exactJet a p).d] at bound
      exact bound
  apply (step.forward w.positive (w.separated y path.sound) fit).trans
  rw [add_div, ← add_assoc, add_right_comm]
  exact add_le_add w.rounded le_rfl

/-- For the separate tests only the central division residual is
charged to the solve. The center belongs to every nonempty input box. -/
theorem center (path : Path a start p d l x e) (w : Delivered m a b x e tol) :
    w.lower ≤ ‖m.divisor x‖ ∧
    Trial a b (numerator x m) (m.divisor x) w.step
      ‖numerator x m - m.divisor x * w.step‖ ‖(a-b)-w.step‖ := by
  obtain ⟨hz, hd, hq⟩ := path.sound
  have inside : e.Holds x x := (Radii.refl x).widen
    ⟨(norm_nonneg _).trans hz, (norm_nonneg _).trans hd, (norm_nonneg _).trans hq⟩
  exact ⟨w.separated x inside, le_rfl, le_rfl⟩

/-- The entrance-only model omits the mixed terms. Its slope reserve
must cover the difference between the next absolute target t and
the incoming displacement exponent n. The fixed floor is two MPIR
limbs. Both exponents are in bits, independently of the work grid. -/
def mixedBits (t n : ℕ) := max (2*64) (t-n)

theorem mixed_minimum (b t n : ℕ) :
    mixedBits t n ≤ b ↔ 128 ≤ b ∧ t ≤ n+b := by
  unfold mixedBits
  omega

/-- The weighted mixed remainder contributes M/r to the slope disk
and nothing to the value. This gives the slope premise shared by
newton and halley after addition of the other transported errors.
The product conclusion requires an actual displacement bound. A
forecast of that size is insufficient for accepting a correction. -/
theorem mixed_slope {r M D rest other step : ℝ}
    (radius : 0 < r) (nonneg : 0 ≤ M) (scale : 0 ≤ D)
    (fit : M ≤ D * r * dyadic (mixedBits t n))
    (prior : AtBits rest other (t-n)) (small : AtBits step ρ n) :
    let bill := rest + (NewtonHierarchicalAxes.derivatives r M).d
    AtBits bill (other+D) (t-n) ∧ AtBits (bill*step) ((other+D)*ρ) t := by
  have cost : AtBits (M/r) D (mixedBits t n) := by
    refine ⟨div_nonneg nonneg radius.le, scale, (div_le_iff₀ radius).mpr ?_⟩
    exact fit.trans_eq (mul_right_comm _ _ _)
  have combined := prior.plus (cost.weaken (le_max_right _ _))
  exact ⟨combined, (combined.times small).weaken (by omega)⟩

/-- The value and stored displacement use the outgoing precision.
For a full doubling, the derivative needs only the incoming precision. -/
theorem newton (path : Path a start p d l x e) (w : Delivered .newton a b x e tol)
    (tail : Tail a R B p) (zeroAt : orbit root p = 0)
    (hr : 0 ≤ ρ) (cover : ρ*dyadic n ≤ R) (order : t ≤ 2*n)
    (value : AtBits e.z z₀ t) (slope : AtBits e.d d₀ (t-n))
    (division : AtBits ‖x.z - x.d*w.step‖ j t) (storage : AtBits ‖(a-b)-w.step‖ s t)
    (scale : s + ((‖(exactJet a p).q‖/2 + B p*R)*ρ^2 + d₀*ρ + z₀ + j)/w.lower ≤ ρ) :
    Gain root a b ρ n t := by
  intro near
  have fits := near.trans cover
  have hR := (norm_nonneg _).trans fits
  have hB := tail.nonnegative p le_rfl
  have rem := linear tail zeroAt fits
  let L := 2*(‖(exactJet a p).q‖/2 + B p*R)
  have eq : L/2 = ‖(exactJet a p).q‖/2 + B p*R := by unfold L; ring
  obtain ⟨sep, trial⟩ := center path w
  obtain ⟨hz, hd, _⟩ := path.sound
  exact Gain.newton hr (show 0 ≤ L by unfold L; positivity) w.positive sep
    (by rw [eq]; exact rem) hz hd trial order value slope division storage
    (by rw [eq]; exact scale) near

/-- The exponent cap combines the cubic Taylor tail with k available
curvature bits. The observed slope and curvature set the scale test.
In particular a fixed curvature format needs an actual bound on e.q. -/
theorem halley (path : Path a start p d l x e) (w : Delivered .halley a b x e tol)
    (tail : Tail a R B p) (zeroAt : orbit root p = 0)
    (hr : 0 ≤ ρ) (cover : ρ*dyadic n ≤ R) (order : t ≤ curvatureTarget n k)
    (value : AtBits e.z z₀ t) (slope : AtBits e.d d₀ (t-n)) (curve : AtBits e.q q₀ k)
    (division : AtBits ‖2*x.z*x.d - denominator x*w.step‖ j t)
    (storage : AtBits ‖(a-b)-w.step‖ s t)
    (scale : Halley.bound ρ ‖x.d‖ ‖x.q‖ (z₀ + d₀*ρ + q₀*ρ^2/2 + B p*ρ^3) j s w.lower ≤ ρ) :
    Gain root a b ρ n t := by
  intro near
  have hB := tail.nonnegative p le_rfl
  have eq : 6*B p/6 = B p := by ring
  obtain ⟨sep, trial⟩ := center path w
  obtain ⟨hz, hd, hq⟩ := path.sound
  obtain ⟨cubic, paid⟩ := curvature_iff.mp order
  exact Gain.halley hr (show 0 ≤ 6*B p by positivity) w.positive sep
    (show ‖x.d‖ ≤ ‖x.d‖ from le_rfl) (show ‖x.q‖ ≤ ‖x.q‖ from le_rfl)
    (by rw [eq]; exact remainder tail zeroAt (near.trans cover)) hz hd hq trial
    cubic value slope (curve.weaken paid) division storage (by rw [eq]; exact scale) near

end
end FractalSharkProofs.ReferenceOrbit.NewtonHierarchicalRates
