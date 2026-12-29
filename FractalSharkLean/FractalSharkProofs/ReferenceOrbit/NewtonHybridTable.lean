module

public import FractalSharkProofs.ReferenceOrbit.NewtonHybridTube
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.GCongr
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-! A posteriori checks for a future mixed-precision divided-difference
table. Node triples are exact labels (e.g. stored dyadics). Uncertainty in
their relationship to the orbit is transported into their ordinates.
Only measured arithmetic residuals and outward upper bounds on errors are
used by the checker. No claim about the accuracy of an unchecked division
or extrapolation is needed. -/

@[expose] public section

namespace FractalSharkProofs.ReferenceOrbit.NewtonHybridTable
noncomputable section

open FeatureEndpoint NewtonHybridJet NewtonHybridNorm NewtonHybridInterpolation NewtonHybridTube

/-- Arithmetic checker for one Newton interpolation table. A row is a
function restricted to the remaining list of nodes. It can be stored
in place. The recursion consumes one node at a time and checks the
multiply-add on the way back. A failed inequality invalidates the table. -/
inductive Table (r : ℝ) (t : Jet) :
    List Jet → (Jet → Jet) → (Jet → ℝ) → Jet → ℝ → Prop where
  | empty (g : Jet → Jet) (e : Jet → ℝ) : Table r t [] g e 0 0
  | row {a : Jet} {ys : List Jet} {g q : Jet → Jet} {e u b : Jet → ℝ}
      {next out : Jet} {n v : ℝ}
      (separate : ∀ y ∈ ys, Separator r (y-a) (b y))
      (divide : ∀ y ∈ ys,
        size r ((y-a)*q y - (g y-g a)) + (e y+e a) ≤ b y*u y)
      (tail : Table r t ys q u next n)
      (fold : size r (out - (g a+(t-a)*next)) + (e a + size r (t-a)*n) ≤ v) :
      Table r t (a::ys) g e out v

variable {r v : ℝ} {t out : Jet} {xs : List Jet}
  {g f : Jet → Jet} {e : Jet → ℝ}

theorem Table.pairwise (w : Table r t xs g e out v) :
    xs.Pairwise (fun x y => x.z ≠ y.z) := by
  induction w with
  | empty => exact .nil
  | @row a ys _ _ _ _ _ _ _ _ _ separate _ _ _ ih =>
    apply List.pairwise_cons.mpr
    refine ⟨fun y hy => ?_,ih⟩
    have nz := (separate y hy).regular
    rw [sub_value] at nz
    exact (sub_ne_zero.mp nz).symm

theorem Table.check (w : Table r t xs g e out v) (hr : 0 ≤ r)
    (observations : ∀ y ∈ xs, size r (g y - f y) ≤ e y) :
    size r (out-interpolate xs f t) ≤ v := by
  induction w generalizing f with
  | empty => simp [interpolate]
  | @row a ys g q e u b next out n v separate divide _ fold ih =>
    have head := observations a List.mem_cons_self
    have errors : ∀ y ∈ ys, size r (q y - divided f a y) ≤ u y := by
      intro y hy
      have h := observations y (List.mem_cons_of_mem _ hy)
      have sum : size r ((g y-g a) - (f y-f a)) ≤ e y + e a := by
        rw [sub_sub_sub_comm]
        exact (NewtonHybridNorm.sub hr _ _).trans (add_le_add h head)
      exact ((separate y hy).observed hr sum _).trans
        ((div_le_iff₀ (separate y hy).positive).mpr
          ((divide y hy).trans_eq (mul_comm _ _)))
    have solved := ih errors
    rw [interpolate]
    refine (via hr _ (g a+(t-a)*next) _).trans (le_trans ?_ fold)
    rw [add_sub_add_comm,← mul_sub]
    exact add_le_add_right ((triangle hr _ _).trans (add_le_add head
      ((product hr _ _).trans (mul_le_mul_of_nonneg_left solved (nonneg hr _))))) _

/-- The three distinct error sources are the arithmetic propagated
from measured table entries, the analytic remainder, and the error in
the live squared input. Interpreting the labels as exact incurs no
moving-node error outside these terms. -/
def cost (r R : ℝ) (h : ℕ → Jet) (M : ℕ → ℝ) (k : ℕ) (xs : List Jet)
    (t : Jet) (v E : ℝ) : ℝ :=
  v + M k * factor r R t xs + transport r h M 0 E k

variable {R D E : ℝ} {a c : ℂ} {h : ℕ → Jet} {M : ℕ → ℝ} {k s : ℕ}

theorem Table.endpoint (w : Table r t xs g e out v) (tube : Tube r R c D h M k)
    (ha : ‖a-c‖ ≤ D) (nodes : ∀ y ∈ xs, size r y < R) (present : xs ≠ [])
    (observations : ∀ y ∈ xs, size r (g y - response a y k) ≤ e y)
    (target : size r t + E ≤ R) (entry : size r (t-(exactJet a s)^2) ≤ E) :
    size r (out - exactJet a (s+(k+1))) ≤ cost r R h M k xs t v E := by
  have ht := (le_add_of_nonneg_right ((nonneg tube.scale _).trans entry)).trans target
  have within : size r ((exactJet a s)^2) ≤ R := by
    rw [NewtonHybridNorm.symm] at entry
    exact (add_error tube.scale _ t).trans ((add_le_add_right entry _).trans target)
  have approx := centered (f := fun y => response a y k) tube.scale ht nodes
    w.pairwise present (tube.weighted ha le_rfl)
  have observed := w.check (f := fun y => response a y k) tube.scale observations
  have moved := tube.move ha ha ht within entry le_rfl
  rw [sub_self,norm_zero,response_exact] at moved
  rw [NewtonHybridNorm.symm] at approx
  exact (via tube.scale _ (response a t k) _).trans
    (add_le_add ((via tube.scale _ _ _).trans (add_le_add observed approx)) moved)

/-- There is a zero-residual witness for any list of distinct
constant terms, irrespective of slope and curvature. The result
establishes existence over exact triples. -/
theorem exact_table (hr : 0 ≤ r)
    (distinct : xs.Pairwise (fun x y => x.z ≠ y.z)) (f : Jet → Jet) (t : Jet) :
    Table r t xs f (fun _ => 0) (interpolate xs f t) 0 := by
  classical
  induction xs generalizing f with
  | nil => exact .empty _ _
  | cons a ys ih =>
    obtain ⟨head,tail⟩ := List.pairwise_cons.mp distinct
    have sep : ∀ y, ∃ b, y ∈ ys → Separator r (y-a) b := by
      intro y
      by_cases m : y ∈ ys
      · obtain ⟨b,hb⟩ := (separation_iff hr y a).mpr (head y m).symm
        exact ⟨b, fun _ => hb⟩
      · exact ⟨0,fun h => False.elim (m h)⟩
    let b := fun y => (sep y).choose
    have valid : ∀ y ∈ ys, Separator r (y-a) (b y) := fun y => (sep y).choose_spec
    apply Table.row valid _ (ih tail (divided f a))
    · simp [interpolate]
    · intro y hy
      rw [divided,mul_left_comm,reciprocal_mul (valid y hy).regular]
      simp

/-- Uniform version of the per-row test for estimating working
precision. Both division *residuals* and final folds are bounded by δ.
The computed quotients themselves need not be accurate to δ. -/
inductive Uniform (r : ℝ) (t : Jet) (b U δ : ℝ) : List Jet → (Jet → Jet) → Jet → Prop where
  | empty (g : Jet → Jet) : Uniform r t b U δ [] g 0
  | row {a : Jet} {ys : List Jet} {g q : Jet → Jet} {next out : Jet}
      (separate : ∀ y ∈ ys, Separator r (y-a) b)
      (distance : size r (t-a) ≤ U)
      (divide : ∀ y ∈ ys, size r ((y-a)*q y - (g y-g a)) ≤ δ)
      (tail : Uniform r t b U δ ys q next)
      (fold : size r (out - (g a+(t-a)*next)) ≤ δ) :
      Uniform r t b U δ (a::ys) g out

/-- The factor 3 pays for one division residual and two input errors.
The factor 2 pays for the head value and the fold. -/
def growth (b U : ℝ) : ℕ → ℝ
  | 0 => 0
  | n+1 => 2 + U * max 1 (3/b) * growth b U n

variable {b₀ U δ η : ℝ}

theorem Uniform.budget (w : Uniform r t b₀ U δ xs g out)
    (hb : 0 < b₀) (hu : 0 ≤ U) (hd : 0 ≤ δ) (he : δ ≤ η) :
    Table r t xs g (fun _ => η) out (growth b₀ U xs.length * η) := by
  have ge : 0 ≤ η := hd.trans he
  induction w generalizing η with
  | empty =>
    rw [List.length_nil,growth,zero_mul]
    exact .empty _ _
  | @row a ys g q next out sep dist divs _ fold ih =>
    let K := max 1 (3/b₀)
    have wide : η ≤ K*η := le_mul_of_one_le_left ge (le_max_left _ _)
    have up : 3 ≤ b₀*K := by
      rw [mul_comm]
      exact (div_le_iff₀ hb).mp (le_max_right _ _)
    have budget := ih (he.trans wide) (ge.trans wide)
    refine .row (b := fun _ => b₀) sep ?_ budget ?_
    · intro y hy
      linarith only [divs y hy,he,mul_le_mul_of_nonneg_right up ge]
    · rw [List.length_cons,growth]
      have nn : 0 ≤ growth b₀ U ys.length := by
        induction ys.length with
        | zero => rw [growth]
        | succ n ih => rw [growth]; positivity
      have kn := ge.trans wide
      have total := mul_le_mul_of_nonneg_right dist (mul_nonneg nn kn)
      unfold K at total
      linarith only [total,fold,he]

/-- Enough bits for the *propagated arithmetic and data* part. Analytic
and live entrance allowances are still charged separately by cost. -/
theorem Uniform.bits (w : Uniform r t b₀ U δ xs g out)
    (hr : 0 ≤ r) (hb : 0 < b₀) (hu : 0 ≤ U) (hd : 0 ≤ δ)
    (p guard goal : ℕ) (localOk : δ ≤ (2:ℝ)⁻¹ ^ p)
    (inputs : ∀ y ∈ xs, size r (g y-f y) ≤ (2:ℝ)⁻¹ ^ p)
    (amp : growth b₀ U xs.length ≤ (2:ℝ)^guard) (bits : guard + goal ≤ p) :
    size r (out-interpolate xs f t) ≤ (2:ℝ)⁻¹ ^ goal := by
  refine ((w.budget hb hu hd localOk).check hr inputs).trans ?_
  have small := pow_le_pow_of_le_one (by norm_num : (0:ℝ) ≤ 2⁻¹) (by norm_num) bits
  refine (mul_le_mul_of_nonneg_right amp (by positivity : 0 ≤ (2:ℝ)⁻¹ ^ p)).trans
    ((mul_le_mul_of_nonneg_left small (by positivity)).trans ?_)
  rw [pow_add,← mul_assoc,← mul_pow]
  norm_num

end
end FractalSharkProofs.ReferenceOrbit.NewtonHybridTable
