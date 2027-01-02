module

public import FractalSharkProofs.ReferenceOrbit.NewtonHierarchicalTransport
public import FractalSharkProofs.ReferenceOrbit.NewtonHybridInterpolation
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-! Independent radii through a moving-node divided-difference table.
The diagonal solves for value, slope and curvature in that order.
Only the constant term of the divisor needs to exclude zero. -/

@[expose] public section

namespace FractalSharkProofs.ReferenceOrbit.NewtonHierarchicalTable
noncomputable section

open FeatureEndpoint NewtonHybridJet NewtonHybridInterpolation NewtonHierarchicalTransport

variable {x y a b t w : Jet} {e f v : Radii}

theorem difference (h : e.Holds x a) (k : f.Holds y b) :
    (e.merge f).Holds (x-y) (a-b) := by
  simp only [Radii.Holds,Radii.merge,sub_data,plus,neg,← sub_eq_add_neg]
  rw [sub_sub_sub_comm,sub_sub_sub_comm x.d,sub_sub_sub_comm x.q]
  exact ⟨(norm_sub_le _ _).trans (add_le_add h.1 k.1),
         (norm_sub_le _ _).trans (add_le_add h.2.1 k.2.1),
         (norm_sub_le _ _).trans (add_le_add h.2.2 k.2.2)⟩

/-- Multiplication by the exact difference of two dyadic labels. -/
def left (x : Jet) (e : Radii) : Radii :=
  ⟨‖x.z‖*e.z, ‖x.d‖*e.z + ‖x.z‖*e.d,
   ‖x.q‖*e.z + 2*‖x.d‖*e.d + ‖x.z‖*e.q⟩

theorem fold (t : Jet) (h : e.Holds x a) (k : f.Holds y b) :
    (e.merge (left t f)).Holds (x+t*y) (a+t*b) := by
  simp only [Radii.Holds,Radii.merge,left,mul_data,times,add_data,plus]
  rw [add_sub_add_comm, add_sub_add_comm x.d, add_sub_add_comm x.q]
  refine ⟨(norm_add_le _ _).trans (add_le_add h.1 ?_),
          (norm_add_le _ _).trans (add_le_add h.2.1 ?_),
          (norm_add_le _ _).trans (add_le_add h.2.2 ?_)⟩
  · rw [← mul_sub,norm_mul]
    exact mul_le_mul_of_nonneg_left k.1 (norm_nonneg _)
  · rw [add_sub_add_comm,← mul_sub,← mul_sub]
    refine (norm_add_le _ _).trans (add_le_add ?_ ?_) <;> rw [norm_mul]
    · exact mul_le_mul_of_nonneg_left k.1 (norm_nonneg _)
    · exact mul_le_mul_of_nonneg_left k.2.1 (norm_nonneg _)
  · rw [add_sub_add_comm,add_sub_add_comm (t.q*y.z),← mul_sub,← mul_sub,← mul_sub]
    refine (norm_add_le _ _).trans (add_le_add ((norm_add_le _ _).trans (add_le_add ?_ ?_)) ?_)
    · rw [norm_mul]; exact mul_le_mul_of_nonneg_left k.1 (norm_nonneg _)
    · rw [norm_mul,norm_mul,Complex.norm_ofNat]
      exact mul_le_mul_of_nonneg_left k.2.1 (by positivity)
    · rw [norm_mul]; exact mul_le_mul_of_nonneg_left k.2.2 (norm_nonneg _)

/-- The residual of the computed quotient q can be checked against
the observed numerator n even for an ill-conditioned division. -/
structure Triangular (n b q : Jet) (e u : Radii) : Prop where
  separated : b.z ≠ 0
  value : ‖n.z-(b*q).z‖ + e.z ≤ u.z * ‖b.z‖
  slope : ‖n.d-(b*q).d‖ + e.d + ‖b.d‖*u.z ≤ u.d * ‖b.z‖
  curvature : ‖n.q-(b*q).q‖ + e.q + (‖b.q‖*u.z+2*‖b.d‖*u.d) ≤ u.q * ‖b.z‖

theorem channel {m r s d g : ℂ} {E U V : ℝ} (nz : d ≠ 0) (known : ‖m-r‖ ≤ E)
    (cross : ‖g‖ ≤ V) (check : ‖m-s‖ + E + V ≤ U*‖d‖)
    {u : ℂ} (identity : r-s = u*d + g) : ‖u‖ ≤ U := by
  refine (mul_le_mul_iff_left₀ (norm_pos_iff.mpr nz)).mp ?_
  rw [← norm_mul, eq_sub_of_add_eq identity.symm]
  apply le_trans _ check
  refine (norm_sub_le _ _).trans (add_le_add ?_ cross)
  rw [norm_sub_rev r]
  exact (norm_sub_le_norm_sub_add_norm_sub _ m _).trans
    (add_le_add (norm_sub_rev s m).le known)

theorem Triangular.solve (q : Triangular x b w e v) (h : e.Holds x y) :
    v.Holds w (y * reciprocal b) := by
  let u := y*reciprocal b
  have cancel : b*u = y := by
    rw [show b*u = y*(b*reciprocal b) by unfold u; ring,reciprocal_mul q.separated,mul_one]
  have defect : y-b*w = b*(u-w) := by rw [mul_sub,cancel]
  have z : ‖u.z-w.z‖ ≤ v.z := by
    apply channel q.separated h.1 (le_refl ‖(0:ℂ)‖) (by simpa using q.value) (s := (b*w).z)
    simpa [sub_value,mul_data,times,mul_comm] using congrArg Jet.z defect
  have d : ‖u.d-w.d‖ ≤ v.d := by
    have cross : ‖b.d*(u.z-w.z)‖ ≤ ‖b.d‖*v.z := by
      rw [norm_mul]; exact mul_le_mul_of_nonneg_left z (norm_nonneg _)
    apply channel q.separated h.2.1 cross q.slope
    have eq := congrArg Jet.d defect
    simp only [sub_data,plus,neg,mul_data,times,← sub_eq_add_neg] at eq ⊢
    rw [eq]; ring
  have second : ‖u.q-w.q‖ ≤ v.q := by
    have cross : ‖b.q*(u.z-w.z)+2*b.d*(u.d-w.d)‖ ≤ ‖b.q‖*v.z + 2*‖b.d‖*v.d := by
      refine (norm_add_le _ _).trans (add_le_add ?_ ?_)
      · rw [norm_mul]; exact mul_le_mul_of_nonneg_left z (norm_nonneg _)
      · rw [norm_mul,norm_mul,Complex.norm_ofNat]
        exact mul_le_mul_of_nonneg_left d (by positivity)
    apply channel q.separated h.2.2 cross q.curvature
    have eq := congrArg Jet.q defect
    simp only [sub_data,plus,neg,mul_data,times,← sub_eq_add_neg] at eq ⊢
    rw [eq]; ring
  change v.Holds w u
  rw [Radii.Holds,norm_sub_rev,norm_sub_rev w.d,norm_sub_rev w.q]
  exact ⟨z,d,second⟩

/-- Each diagonal cell consumes earlier observations. Storing the
diagonal and extending it one point at a time gives the same recurrence.
The fold residual includes rounding the live difference t-a. -/
inductive Diagonal (t : Jet) :
    List Jet → (Jet → Jet) → (Jet → Radii) → Jet → Radii → Prop where
  | empty (g : Jet → Jet) (e : Jet → Radii) : Diagonal t [] g e 0 Radii.zero
  | row {a : Jet} {ys : List Jet} {g q : Jet → Jet} {e u : Jet → Radii}
      {next out : Jet} {n m v : Radii}
      (divide : ∀ y ∈ ys, Triangular (g y-g a) (y-a) (q y) ((e y).merge (e a)) (u y))
      (tail : Diagonal t ys q u next n)
      (rounding : m.Holds out (g a+(t-a)*next))
      (charge : (m.merge ((e a).merge (left (t-a) n))).Dom v) :
      Diagonal t (a::ys) g e out v

variable {xs : List Jet} {g h : Jet → Jet} {errors : Jet → Radii}

/-- The stored part of a table. Quotient witnesses refer to fixed labels
and errors in physical component units. There is no query or derivative
weight in this relation. Only the diagonal is retained at run time. -/
inductive Prepared :
    List Jet → (Jet → Jet) → (Jet → Radii) → List (Jet × Radii) → Prop where
  | empty (g : Jet → Jet) (e : Jet → Radii) : Prepared [] g e []
  | row {a : Jet} {ys : List Jet} {g q : Jet → Jet} {e u : Jet → Radii} {tail : List (Jet × Radii)}
      (divide : ∀ y ∈ ys, Triangular (g y-g a) (y-a) (q y) ((e y).merge (e a)) (u y))
      (ready : Prepared ys q u tail) :
      Prepared (a::ys) g e ((g a,e a)::tail)

/-- Only a live multiply-add fold is needed at a second query. It must
include the current inlet and its rounding errors in every row. -/
inductive Evaluation (t : Jet) : List Jet → List (Jet × Radii) → Jet → Radii → Prop where
  | empty : Evaluation t [] [] 0 Radii.zero
  | row {a coef next out : Jet} {ys : List Jet} {tail : List (Jet × Radii)} {e n m v : Radii}
      (rest : Evaluation t ys tail next n)
      (rounding : m.Holds out (coef+(t-a)*next))
      (charge : (m.merge (e.merge (left (t-a) n))).Dom v) :
      Evaluation t (a::ys) ((coef,e)::tail) out v

theorem Diagonal.factor (d : Diagonal t xs g errors x v) :
    ∃ coeff, Prepared xs g errors coeff ∧ Evaluation t xs coeff x v := by
  induction d with
  | empty => exact ⟨[],.empty _ _,.empty⟩
  | row divide _ rounding charge ih =>
    obtain ⟨_,ready,live⟩ := ih
    exact ⟨_,.row divide ready,.row live rounding charge⟩

theorem Prepared.evaluate {coeff : List (Jet × Radii)} (ready : Prepared xs g errors coeff)
    (live : Evaluation t xs coeff x v) : Diagonal t xs g errors x v := by
  induction ready generalizing x v with
  | empty =>
    cases live
    exact .empty _ _
  | row divide _ ih =>
    cases live with
    | row rest rounding charge => exact .row divide (ih rest) rounding charge

theorem Diagonal.distinct (W : Diagonal t xs g errors x v) :
    xs.Pairwise (fun a b => a.z ≠ b.z) := by
  induction W with
  | empty => exact .nil
  | row divide _ _ _ ih =>
    refine List.pairwise_cons.mpr ⟨fun y hy => ?_,ih⟩
    have nz := (divide y hy).separated
    rw [sub_value] at nz
    exact (sub_ne_zero.mp nz).symm

theorem Diagonal.correct (W : Diagonal t xs g errors x v)
    (samples : ∀ z ∈ xs, (errors z).Holds (g z) (h z)) :
    v.Holds x (interpolate xs h t) := by
  induction W generalizing h with
  | empty => exact Radii.refl _
  | @row a ys g q e u next out n m v divide _ rounding charge ih =>
    have head := samples a List.mem_cons_self
    have tail := ih (h := divided h a) fun y hy =>
      (divide y hy).solve (difference (samples y (List.mem_cons_of_mem _ hy)) head)
    exact (rounding.transfer (fold _ head tail)).widen charge

end
end FractalSharkProofs.ReferenceOrbit.NewtonHierarchicalTable
