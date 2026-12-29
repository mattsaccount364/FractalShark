module

public import FractalSharkProofs.ReferenceOrbit.NewtonHybridCorrection
import Mathlib.Analysis.Calculus.MeanValue
import Mathlib.Analysis.Calculus.Deriv.Add
import Mathlib.Analysis.Calculus.Deriv.Mul
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.GCongr
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-! A conditional root certificate using the accepted jet, a scalar
tail majorant, and proper-divisor exclusions. The interval of admissible
parameters is a disk, and all derivative bounds are uniform on it.
Existence and uniqueness follow from a contraction on the closed disk.
The implemented Feature Finder keeps its independent publication gate. -/

@[expose] public section

namespace FractalSharkProofs.ReferenceOrbit.NewtonHybridIsolation
noncomputable section

open FeatureEndpoint NewtonHybridJet NewtonHybridNorm NewtonHybridTrace NewtonHybridShift
open NewtonHybridCorrection

variable {a b : ℂ} {x : Jet} {R D r e V : ℝ} {B : ℕ → ℝ} {p s : ℕ}
  {book : List Mark} {start d l : ℕ}

/-- A disk of radius D fits inside the certified scale R with room
for a derivative test at scale r. Only the derivative at the *center*
would be insufficient for root isolation. -/
def spread (x : Jet) (D R r e tail : ℝ) : ℝ :=
  ‖x.q‖*D + (e + tail*R^3)/r

theorem slope_bound (w : Tail a R B p) (source : size R (x-exactJet a p) ≤ e)
    (hr : 0 < r) (room : D+r ≤ R) (inside : ‖b-a‖ ≤ D) :
    ‖exactDerivative b p - x.d‖ ≤ spread x D R r e (B p) := by
  have fit := (add_le_add_left inside r).trans room
  have h := w.transfer hr.le fit source (predict x (variableAt (b-a)))
  rw [sub_self,zero,zero_add] at h
  have slope := (components hr h).2.1
  rw [predicted,norm_sub_rev] at slope
  change ‖exactDerivative b p - (x.d+x.q*(b-a))‖ ≤ _ at slope
  have dec : exactDerivative b p - x.d =
      x.q*(b-a) + (exactDerivative b p - (x.d+x.q*(b-a))) := by ring
  rw [dec]
  refine (norm_add_le _ _).trans (add_le_add ?_ (slope.trans ?_))
  · rw [norm_mul]
    exact mul_le_mul_of_nonneg_left inside (norm_nonneg _)
  · exact div_le_div_of_nonneg_right (add_le_add_right (mul_le_mul_of_nonneg_left
      (pow_le_pow_left₀ (by positivity) fit 3) (w.nonnegative _ le_rfl)) _) hr.le

/-- Proper divisors can use loose enclosures. A lower bound that
survives both the observed error and all motion excludes that period. -/
theorem exclude (w : Tail a R B s) (source : size R (x-exactJet a s) ≤ e)
    (fit : D ≤ R) (away : e + B s*D^3 + ‖x.d‖*D + ‖x.q‖*D^2/2 < ‖x.z‖)
    (inside : ‖b-a‖ ≤ D) : orbit b s ≠ 0 := by
  intro bad
  have h' := w.transfer le_rfl (show ‖b-a‖+0 ≤ R by
    rw [add_zero];exact inside.trans fit) source (predict x (variableAt (b-a)))
  rw [sub_self,zero,zero_add] at h'
  have val := (value le_rfl _).trans h'
  rw [sub_value,predicted] at val
  change ‖x.z+x.d*(b-a)+x.q*(b-a)^2/2-orbit b s‖ ≤ _ at val
  rw [bad,sub_zero,add_zero] at val
  have res := val.trans (add_le_add_right (mul_le_mul_of_nonneg_left
    (pow_le_pow_left₀ (norm_nonneg _) inside 3) (w.nonnegative _ le_rfl)) _)
  have ident : x.z = x.z+x.d*(b-a)+x.q*(b-a)^2/2 - x.d*(b-a) - x.q*(b-a)^2/2 := by ring
  apply away.not_ge
  calc
    _ = ‖x.z+x.d*(b-a)+x.q*(b-a)^2/2 - x.d*(b-a) - x.q*(b-a)^2/2‖ := congrArg norm ident
    _ ≤ _ := by
      refine (norm_sub_le _ _).trans (add_le_add ((norm_sub_le _ _).trans
        (add_le_add res ?_)) ?_)
      · rw [norm_mul]
        exact mul_le_mul_of_nonneg_left inside (norm_nonneg _)
      · rw [norm_div,norm_mul,norm_pow,Complex.norm_ofNat]
        exact div_le_div_of_nonneg_right (mul_le_mul_of_nonneg_left
          (pow_le_pow_left₀ (norm_nonneg _) inside 2) (norm_nonneg _)) (by norm_num)

/-- A frozen inverse is only used for the mathematical certificate.
The numerical solver may use changing Newton or Halley proposals. -/
theorem contraction {m : ℂ} (hm : m ≠ 0)
    (uniform : ∀ z, ‖z-a‖ ≤ D → ‖exactDerivative z p - m‖ ≤ V)
    (u v : ℂ) (hu : u ∈ Metric.closedBall a D) (hv : v ∈ Metric.closedBall a D) :
    dist (GPU.Refinement.correctionMap p m⁻¹ u) (GPU.Refinement.correctionMap p m⁻¹ v)
      ≤ V / ‖m‖ * dist u v := by
  have deriv (z : ℂ) (_ : z ∈ Metric.closedBall a D) :
      HasDerivWithinAt (GPU.Refinement.correctionMap p m⁻¹)
        (1-m⁻¹*exactDerivative z p) (Metric.closedBall a D) z :=
    ((hasDerivAt_id' z).fun_sub
      (HasDerivAt.const_mul m⁻¹ (exact_derivatives z p).1)).hasDerivWithinAt
  have bound (z : ℂ) (inside : z ∈ Metric.closedBall a D) :
      ‖1-m⁻¹*exactDerivative z p‖ ≤ V / ‖m‖ := by
    rw [Metric.mem_closedBall,dist_eq_norm] at inside
    rw [show 1-m⁻¹*exactDerivative z p = -(exactDerivative z p-m)/m by field_simp; ring,
      norm_div,norm_neg]
    exact div_le_div_of_nonneg_right (uniform _ inside) (norm_nonneg _)
  rw [dist_eq_norm,dist_eq_norm]
  exact (convex_closedBall a D).norm_image_sub_le_of_norm_hasDerivWithin_le deriv bound hv hu

/-- A disk certificate shared by the jump-based Taylor proof and
the independent integer interval check. The derivative must be enclosed
over the entire disk. Checking just its value at a would be insufficient. -/
theorem isolate_disk {m : ℂ} (hp : 0 < p) (hd : 0 ≤ D)
    (uniform : ∀ z, ‖z-a‖ ≤ D → ‖exactDerivative z p - m‖ ≤ V)
    (safe : V < ‖m‖) (move : ‖orbit a p‖ ≤ (‖m‖-V)*D)
    (excludeDivisors : ∀ b, ‖b-a‖ ≤ D → ∀ j, 0 < j → j < p → j ∣ p → orbit b j ≠ 0) :
    ∃ root, ‖a-root‖ ≤ D ∧ GPU.Period.LeastPeriod root p ∧
      (∀ b, ‖b-a‖ ≤ D → orbit b p = 0 → b = root) := by
  have nn := (norm_nonneg _).trans (uniform a (by simpa using hd))
  have pos := nn.trans_lt safe
  have nz := norm_pos_iff.mp pos
  let f := GPU.Refinement.correctionMap p m⁻¹
  let disk := Metric.closedBall a D
  let q : NNReal := ⟨V/‖m‖, div_nonneg nn pos.le⟩
  have hq : (q:ℝ) < 1 := (div_lt_one pos).mpr safe
  have lip (u v : disk) : dist (f u) (f v) ≤ (q:ℝ)*dist (u:ℂ) (v:ℂ) :=
    contraction nz uniform _ _ u.property v.property
  have initial : dist a (f a) ≤ (1-(q:ℝ))*D := by
    rw [dist_eq_norm]
    dsimp only [f,GPU.Refinement.correctionMap]
    rw [sub_sub_cancel,norm_mul,norm_inv,inv_mul_eq_div,div_le_iff₀ pos]
    exact move.trans_eq
      (show (‖m‖-V)*D = (1-V/‖m‖)*D*‖m‖ by field_simp)
  have self : Set.MapsTo f disk disk := by
    intro z hz
    apply Metric.mem_closedBall.mpr
    refine (dist_triangle _ (f a) _).trans ?_
    rw [dist_comm (f a)]
    have inside : a ∈ disk := Metric.mem_closedBall_self hd
    have h := (contraction nz uniform z a hz inside).trans
      (mul_le_mul_of_nonneg_left (Metric.mem_closedBall.mp hz) q.coe_nonneg)
    change dist (f z) (f a) ≤ (q:ℝ)*D at h
    linarith only [h,initial]
  have contract : ContractingWith q (self.restrict _ _ _) :=
    ⟨by exact_mod_cast hq, LipschitzWith.of_dist_le_mul lip⟩
  obtain ⟨root,⟨inside,rooted⟩,unique⟩ :=
    GPU.Refinement.root_in_disk (inv_ne_zero nz) hd self contract
  rw [Metric.mem_closedBall,dist_eq_norm] at inside
  refine ⟨root,(norm_sub_rev _ _).le.trans inside,
    GPU.Period.of_proper_divisors hp rooted (excludeDivisors root inside),?_⟩
  intro b hb hz
  exact unique b ⟨by rwa [Metric.mem_closedBall,dist_eq_norm],hz⟩

/-- A uniform derivative disk and a small enough center residual suffice
to certify existence. A separate divisor check establishes minimality.
No zero of the orbit equation is assumed in this theorem. -/
theorem isolate (path : Walk R a start book p x e d l) (w : Tail a R B p)
    (hp : 0 < p) (hd : 0 ≤ D) (hr : 0 < r) (room : D+r ≤ R)
    (bound : spread x D R r e (B p) ≤ V)
    (safe : V < ‖x.d‖) (move : ‖x.z‖ + e ≤ (‖x.d‖-V)*D)
    (excludeDivisors : ∀ b, ‖b-a‖ ≤ D → ∀ j, 0 < j → j < p → j ∣ p → orbit b j ≠ 0) :
    ∃ root, ‖a-root‖ ≤ D ∧ GPU.Period.LeastPeriod root p ∧
      (∀ b, ‖b-a‖ ≤ D → orbit b p = 0 → b = root) := by
  have hR := (add_nonneg hd hr.le).trans room
  have source := (path.sound hR).2
  have center := (value hR _).trans source
  rw [sub_value] at center
  change ‖x.z-orbit a p‖ ≤ e at center
  have uniform (z : ℂ) (h : ‖z-a‖ ≤ D) :
      ‖exactDerivative z p - x.d‖ ≤ V :=
    (slope_bound w source hr room h).trans bound
  have up := norm_sub_le x.z (x.z-orbit a p)
  rw [sub_sub_cancel] at up
  exact isolate_disk hp hd uniform safe
    (up.trans ((add_le_add_right center _).trans move)) excludeDivisors

end
end FractalSharkProofs.ReferenceOrbit.NewtonHybridIsolation
