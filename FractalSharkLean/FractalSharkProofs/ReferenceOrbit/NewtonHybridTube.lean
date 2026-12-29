module

public import FractalSharkProofs.ReferenceOrbit.NewtonHybridInterpolation
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.GCongr
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-! A finite, reusable majorant for a future Feature Finder return.
All high-precision decisions are reduced to tests of inequalities on a
stored prefix. The same prefix can be tested at a new Newton parameter.
There is no assumption that the stored base solves the orbit equation. -/

@[expose] public section

namespace FractalSharkProofs.ReferenceOrbit.NewtonHybridTube
noncomputable section

open FeatureEndpoint NewtonHybridJet NewtonHybridNorm NewtonHybridInterpolation

/-- Positions j = 0,...,k mean offsets 1,...,k+1 into the block.
h can be a low-precision triple, a value-only base with frozen derivatives,
or the exact jet. The disk radius D is in parameter space, R in squared
state. M can contain upward rounding of every majorant update. -/
structure Tube (r R : ℝ) (c : ℂ) (D : ℝ) (h : ℕ → Jet) (M : ℕ → ℝ) (k : ℕ) : Prop where
  scale : 0 ≤ r
  radius : 0 ≤ R
  initial : R + (size r (variableAt c - h 0) + D) ≤ M 0
  step : ∀ i < k, (2*size r (h i) + M i)*M i +
    (size r ((h i)^2 + variableAt c - h (i+1)) + D) ≤ M (i+1)

variable {r R D E : ℝ} {c a b : ℂ} {k j : ℕ} {h : ℕ → Jet} {M : ℕ → ℝ}
  {t u : Jet}

theorem parameter_change (r : ℝ) (a b : ℂ) :
    size r (variableAt a - variableAt b) = ‖a-b‖ := by
  rw [sub_data]
  simp [size,plus,neg,variableAt,sub_eq_add_neg]

/-- The centered coefficient majorant on the entire product of disks.
The residual is evaluated at c, even if a different parameter a is used. -/
theorem Tube.weighted (w : Tube r R c D h M k) (ha : ‖a-c‖ ≤ D) (hj : j ≤ k) :
    Weighted r R (fun t => response a t j - h j) (M j) := by
  have shift : size r (variableAt a - variableAt c) ≤ D := by
    rwa [parameter_change]
  induction j with
  | zero =>
    have eq : (fun t => response a t 0 - h 0) =
        (fun t => t + (variableAt a - h 0)) := by
      funext t
      rw [response]
      ring
    rw [eq]
    refine .up (.add .input (.const _)) (le_trans (add_le_add_right ?_ _) w.initial)
    exact (via w.scale _ (variableAt c) _).trans (by linarith only [shift])
  | succ j ih =>
    have prev := ih (by omega)
    have eq : (fun t => response a t (j+1) - h (j+1)) = (fun t =>
        (h j + h j + (response a t j - h j)) * (response a t j - h j) +
          ((h j)^2 + variableAt a - h (j+1))) := by
      funext t
      rw [response]
      ring
    rw [eq]
    have res : size r ((h j)^2 + variableAt a - h (j+1)) ≤
        size r ((h j)^2 + variableAt c - h (j+1)) + D := by
      refine (via w.scale _ ((h j)^2+variableAt c) _).trans ?_
      rw [add_sub_add_left_eq_sub]
      linarith only [shift]
    refine .up (.add (.mul (.add (.add (.const _) (.const _)) prev) prev) (.const _)) ?_
    rw [← two_mul]
    exact (add_le_add_right res _).trans (w.step j hj)

theorem Tube.bounded (w : Tube r R c D h M k) (ha : ‖a-c‖ ≤ D)
    (ht : size r t ≤ R) (hj : j ≤ k) :
    size r (response a t j - h j) ≤ M j :=
  (w.weighted ha hj).at_point w.scale ht

theorem Tube.magnitude (w : Tube r R c D h M k) (ha : ‖a-c‖ ≤ D)
    (ht : size r t ≤ R) (hj : j ≤ k) :
    size r (response a t j) ≤ size r (h j) + M j :=
  (add_error w.scale _ _).trans (add_le_add_right (w.bounded ha ht hj) _)

/-- A mean-majorant for the two inputs. Each step pays for a parameter
change, while an incoming state discrepancy is paid only at entry. -/
def transport (r : ℝ) (h : ℕ → Jet) (M : ℕ → ℝ) (shift inlet : ℝ) : ℕ → ℝ
  | 0 => inlet + shift
  | i+1 => (2*(size r (h i) + M i))*transport r h M shift inlet i + shift

theorem Tube.move (w : Tube r R c D h M k) (ha : ‖a-c‖ ≤ D) (hb : ‖b-c‖ ≤ D)
    (ht : size r t ≤ R) (hu : size r u ≤ R) (entry : size r (t-u) ≤ E) (hj : j ≤ k) :
    size r (response a t j - response b u j) ≤ transport r h M ‖a-b‖ E j := by
  induction j with
  | zero =>
    rw [response,response,transport,add_sub_add_comm]
    refine (triangle w.scale _ _).trans ?_
    rw [parameter_change,add_comm]
    exact add_le_add_left entry _
  | succ j ih =>
    have hj' : j ≤ k := by omega
    have bigger := (triangle w.scale _ _).trans
      (add_le_add (w.magnitude ha ht hj') (w.magnitude hb hu hj'))
    rw [← two_mul] at bigger
    rw [response,response,transport,add_sub_add_comm,sq_sub_sq]
    refine (triangle w.scale _ _).trans ?_
    rw [parameter_change]
    exact add_le_add_left ((product w.scale _ _).trans
      (mul_le_mul bigger (ih hj') (nonneg w.scale _) ((nonneg w.scale _).trans bigger))) _

/-- A table entry is interpreted at its *stored* squared argument.
The true squared input may differ, even when the table came from the
current parameter. The stored slope and curvature have their own errors. -/
theorem Tube.observation (w : Tube r R c D h M k) (ha : ‖a-c‖ ≤ D) (hb : ‖b-c‖ ≤ D)
    {s : ℕ} {out : Jet} {e : ℝ} (ht : size r t + E ≤ R)
    (entry : size r (t-(exactJet a s)^2) ≤ E)
    (exit : size r (out-exactJet a (s+(k+1))) ≤ e) :
    size r (out-response b t k) ≤ e + transport r h M ‖a-b‖ E k := by
  have ht' : size r t ≤ R := (le_add_of_nonneg_right
    ((nonneg w.scale _).trans entry)).trans ht
  rw [symm r t] at entry
  have hu := (add_error w.scale _ t).trans ((add_le_add_right entry _).trans ht)
  rw [← response_exact] at exit
  exact (via w.scale _ _ _).trans (add_le_add exit (w.move ha hb hu ht' entry le_rfl))

/-- A conservative entrance budget, including the actual residual of
squaring at whichever precision the backend chose. -/
def inlet (r : ℝ) (x t : Jet) (e : ℝ) : ℝ :=
  size r (t-x^2) + (2*size r x+e)*e

theorem enter (hr : 0 ≤ r) {x y : Jet} (h : size r (x-y) ≤ E) (t : Jet) :
    size r (t-y^2) ≤ inlet r x t E :=
  (via hr t (x^2) (y^2)).trans (add_le_add_right (NewtonHybridNorm.square_error hr h) _)

/-- An optional primitive-period guard. A disk disjoint from zero
at earlier indices can be reused for any candidate root in the disk.
An inconclusive disk requires an independent period check. -/
theorem Tube.excludes (w : Tube r R c D h M k) (ha : ‖a-c‖ ≤ D)
    {s : ℕ} (ht : size r ((exactJet a s)^2) ≤ R) (hj : j ≤ k)
    (apart : M j < ‖(h j).z‖) : orbit a (s+(j+1)) ≠ 0 := by
  have up := (value w.scale _).trans (w.bounded ha ht hj)
  rw [response_exact,sub_value] at up
  change ‖orbit a (s+(j+1)) - (h j).z‖ ≤ M j at up
  intro bad
  rw [bad,zero_sub,norm_neg] at up
  exact apart.not_ge up

/-- A calibration with exact jets and no parameter change has no
defect floor. Its majorant starts at the squared-state radius. -/
def exactRadius (r R : ℝ) (c : ℂ) : ℕ → ℝ
  | 0 => R
  | j+1 => (2*size r (exactJet c (j+1)) + exactRadius r R c j)*exactRadius r R c j

theorem exact_tube (hr : 0 ≤ r) (hR : 0 ≤ R) (c : ℂ) (k : ℕ) :
    Tube r R c 0 (fun i => exactJet c (i+1)) (exactRadius r R c) k := by
  refine ⟨hr,hR,?_,?_⟩
  · have h₀ : exactJet c 1 = variableAt c := by
      rw [← response_zero c 0,response,add_zero]
    simp [h₀,exactRadius]
  · intro i _
    rw [exactJet_succ c (i+1),step_eq,exactRadius]
    simp

end
end FractalSharkProofs.ReferenceOrbit.NewtonHybridTube
