module

public import FractalSharkProofs.ReferenceOrbit.NewtonHierarchicalWork
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-! From the three endpoint disks to a concrete stored correction.
The terminal test is independent of the quality of any discarded fit
or of how the next coordinate was proposed. -/

@[expose] public section

namespace FractalSharkProofs.ReferenceOrbit.NewtonHierarchicalSolver
noncomputable section

open FeatureEndpoint NewtonHybridSolve NewtonHybridCorrection
open NewtonHierarchicalTransport NewtonHierarchicalPath NewtonHierarchicalCorrection
open NewtonHierarchicalPublication NewtonHierarchicalWork

/-- On a fixed endpoint box the absolute sensitivities are computable
from the three central norms and the three error radii alone. -/
def top (x : Jet) (e : Radii) : Method → ℝ
  | .newton => e.z
  | .halley => 2*((‖x.z‖+e.z)*e.d + ‖x.d‖*e.z)

def bottom (x : Jet) (e : Radii) : Method → ℝ
  | .newton => e.d
  | .halley => 2*((2*‖x.d‖+e.d)*e.d) + ((‖x.z‖+e.z)*e.q + ‖x.q‖*e.z)

variable {x y : Jet} {e : Radii} {m : Method} {seed c b q : ℂ}
  {p start d l bits : ℕ} {tol radiusSq : ℝ} {g : Guard}

theorem top_ok (h : e.Holds x y) :
    ‖numerator x m - numerator y m‖ ≤ top x e m := by
  cases m with
  | newton => exact h.1
  | halley =>
    simp only [numerator,top,mul_assoc,← mul_sub,norm_mul,Complex.norm_ofNat]
    exact mul_le_mul_of_nonneg_left (pair le_rfl h.1 le_rfl h.2.1) (by norm_num)

theorem bottom_ok (h : e.Holds x y) :
    ‖m.divisor x - m.divisor y‖ ≤ bottom x e m := by
  cases m with
  | newton => exact h.2.1
  | halley =>
    simp only [Method.divisor,denominator,bottom]
    rw [show 2*x.d^2 - x.z*x.q - (2*y.d^2-y.z*y.q) =
          2*(x.d^2-y.d^2) - (x.z*x.q-y.z*y.q) by ring]
    refine (norm_sub_le _ _).trans (add_le_add ?_ (pair le_rfl h.1 le_rfl h.2.2))
    rw [norm_mul,Complex.norm_ofNat]
    exact mul_le_mul_of_nonneg_left (square_disk le_rfl h.2.1) (by norm_num)

def margin (m : Method) (x : Jet) (e : Radii) := ‖m.divisor x‖ - bottom x e m

def cost (m : Method) (x : Jet) (e : Radii) (q : ℂ) :=
  ‖numerator x m - m.divisor x * q‖ + (top x e m + bottom x e m * ‖q‖)

/-- The division result need not be correctly rounded. A bound on
the residual at the represented value q is sufficient. -/
def checked (separated : 0 < margin m x e)
    (paid : ‖(c-b)-q‖ + cost m x e q / margin m x e ≤ tol) :
    Delivered m c b x e tol where
  lower := margin m x e
  positive := separated
  step := q
  residual := cost m x e q
  separated y h := sub_le_comm.mp ((norm_sub_norm_le _ _).trans (bottom_ok h))
  bounded y h := by
    refine (norm_sub_le_norm_sub_add_norm_sub _
      (numerator x m - m.divisor x*q + m.divisor y*q) _).trans ?_
    rw [show numerator y m - (numerator x m - m.divisor x*q + m.divisor y*q) =
      (numerator y m-numerator x m) + (m.divisor x-m.divisor y)*q by ring,
      add_sub_cancel_right,add_comm]
    refine add_le_add le_rfl ((norm_add_le _ _).trans (add_le_add ?_ ?_))
    · rw [norm_sub_rev]
      exact top_ok h
    · rw [norm_mul]
      exact mul_le_mul_of_nonneg_right (bottom_ok h) (norm_nonneg _)
  rounded := paid

/-- The proposed precision, the number of maps and the choice of
ordinary engine do not enter this final quantitative test. -/
theorem update (path : Path c start p d l x e) (separated : 0 < margin m x e)
    (paid : ‖(c-b)-q‖ + cost m x e q / margin m x e ≤ tol) :
    m.divisor (exactJet c p) ≠ 0 ∧
    ‖(c-b)-numerator (exactJet c p) m/m.divisor (exactJet c p)‖ ≤ tol :=
  (checked separated paid).sound path

/-- A report records exactly the two stored coordinates of an accelerated
correction. A rejected trial does not contribute a report. -/
structure Report where
  method : Method
  before : ℂ
  after : ℂ
  tolerance : ℝ

def Reliable (p : ℕ) (r : Report) : Prop :=
  let z := exactJet r.before p
  r.method.divisor z ≠ 0 ∧
    ‖(r.before-r.after) - numerator z r.method / r.method.divisor z‖ ≤ r.tolerance

/-- A successful invocation read from the start. The ordinary route
makes no accuracy promise for trial coordinates. Reports contain only
accepted mapped corrections and are linked by the actual stored values.
At the last parameter the independent comparison must succeed again. -/
inductive Run (g : Guard) (seed : ℂ) (radiusSq : ℝ) (bits p : ℕ) :
    ℕ → Phase → ℂ → ℕ → List Report → ℂ → Prop where
  | accept {n : ℕ} {a : ℂ} (period : 0 < p) (within : g.distanceSq seed a ≤ radiusSq)
      (scan : Scan g a bits p) : Run g seed radiusSq bits p n .validation a 1 [] a
  | retry {n len : ℕ} {u v : Phase} {a result : ℂ} {rs : List Report}
      (edge : Edge n u n v)
      (rest : Run g seed radiusSq bits p n v a len rs result) :
      Run g seed radiusSq bits p n u a (len+1) rs result
  | ordinary {n len : ℕ} {u v : Phase} {a next result : ℂ} {rs : List Report}
      (plain : u = .ordinary ∨ u = .validation)
      (edge : Edge (n+1) u n v) (within : g.distanceSq seed next ≤ radiusSq)
      (rest : Run g seed radiusSq bits p n v next len rs result) :
      Run g seed radiusSq bits p (n+1) u a (len+1) rs result
  | hierarchical {n len start d l : ℕ} {u v : Phase} {a next result : ℂ} {rs : List Report}
      {x : Jet} {e : Radii} {m : Method} {tol : ℝ}
      (edge : Edge (n+1) u n v) (within : g.distanceSq seed next ≤ radiusSq)
      (path : Path a start p d l x e) (proposal : Delivered m a next x e tol)
      (rest : Run g seed radiusSq bits p n v next len rs result) :
      Run g seed radiusSq bits p (n+1) u a (len+1) (⟨m,a,next,tol⟩ :: rs) result

variable {n len : ℕ} {u : Phase} {rs : List Report} {result : ℂ}

/-- The terminal scan runs at the final coordinate even if the previous
scan corrected it. Retries consume phase budget and produce no evidence. -/
theorem Run.contract (run : Run g seed radiusSq bits p n u c len rs result) :
    Nonempty (Published g seed result radiusSq bits p) ∧
    (∀ r ∈ rs, Reliable p r ∧ g.distanceSq seed r.after ≤ radiusSq) ∧
    rs.length ≤ n ∧ len ≤ budget n u := by
  induction run with
  | accept positive inside scan =>
    exact ⟨⟨⟨positive,inside,scan⟩⟩, by simp, Nat.zero_le _, by simp [budget,Phase.fuel]⟩
  | retry edge _ ih =>
    have reduce := decreases edge
    exact ⟨ih.1,ih.2.1,ih.2.2.1,ih.2.2.2.trans_lt reduce⟩
  | ordinary _ edge _ _ ih =>
    have reduce := decreases edge
    exact ⟨ih.1,ih.2.1,Nat.le_succ_of_le ih.2.2.1,ih.2.2.2.trans_lt reduce⟩
  | hierarchical edge inside path proposal _ ih =>
    have reduce := decreases edge
    refine ⟨ih.1,?_,Nat.succ_le_succ ih.2.2.1,ih.2.2.2.trans_lt reduce⟩
    intro r member
    rcases List.mem_cons.mp member with h | h
    · subst r; exact ⟨proposal.sound path,inside⟩
    · exact ih.2.1 _ h

theorem end_to_end (run : Run g seed radiusSq bits p 32 .mapped seed len rs result) :
    g.distanceSq seed result ≤ radiusSq ∧ Final bits g.read (g.atIndex result p) ∧
    (∀ j, 0 < j → j < p → j ∣ p → ShortClear bits g.read (g.atIndex result j)) ∧
    (∀ r ∈ rs, Reliable p r ∧ g.distanceSq seed r.after ≤ radiusSq) ∧
    rs.length ≤ 32 ∧ len ≤ 198 := by
  obtain ⟨⟨w⟩,reported,steps,limit⟩ := run.contract
  obtain ⟨inside,small,short⟩ := w.numerical
  exact ⟨inside,small,short,reported,steps,limit⟩

end
end FractalSharkProofs.ReferenceOrbit.NewtonHierarchicalSolver
