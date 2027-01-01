module

public import FractalSharkProofs.ReferenceOrbit.NewtonHybridSolve
public import FractalSharkProofs.ReferenceOrbit.ReturnMapWork
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.GCongr
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-! Factoring table construction out of the hot path. A prepared
list of Newton coefficients is independent of the target. Only its
multiply-adds have to be recertified for the new input. The work
bounds count checker traffic, unsuccessful attempts and any independent
root-validation work explicitly. -/

@[expose] public section

namespace FractalSharkProofs.ReferenceOrbit.NewtonHybridWork
noncomputable section

open FeatureEndpoint NewtonHybridJet NewtonHybridNorm NewtonHybridTable NewtonHybridTrace
open Filter Asymptotics

structure Term where
  node : Jet
  coefficient : Jet
  error : ℝ

/-- Each archived row keeps its leading observed coefficient and
its propagated error. The remaining divisions are a proof obligation
at preparation time. -/
inductive Prepared (r : ℝ) :
    List Jet → (Jet → Jet) → (Jet → ℝ) → List Term → Prop where
  | empty (g : Jet → Jet) (e : Jet → ℝ) : Prepared r [] g e []
  | row {a : Jet} {ys : List Jet} {g q : Jet → Jet} {e u b : Jet → ℝ} {cs : List Term}
      (separate : ∀ y ∈ ys, Separator r (y-a) (b y))
      (divide : ∀ y ∈ ys,
        size r ((y-a)*q y - (g y-g a)) + (e y+e a) ≤ b y*u y)
      (tail : Prepared r ys q u cs) :
      Prepared r (a::ys) g e (⟨a,g a,e a⟩::cs)

inductive Fold (r : ℝ) (t : Jet) : List Term → Jet → ℝ → Prop where
  | empty : Fold r t [] 0 0
  | row {term : Term} {cs : List Term} {next out : Jet} {n v : ℝ}
      (tail : Fold r t cs next n)
      (check : size r (out - (term.coefficient + (t-term.node)*next)) +
        (term.error + size r (t-term.node)*n) ≤ v) : Fold r t (term::cs) out v

variable {r v : ℝ} {t z : Jet} {xs : List Jet} {cs : List Term}
  {g : Jet → Jet} {e : Jet → ℝ}

theorem Prepared.count (w : Prepared r xs g e cs) : cs.length = xs.length := by
  induction w with
  | empty => rfl
  | row _ _ _ ih => simp [ih]

theorem Prepared.evaluate (w : Prepared r xs g e cs) (use : Fold r t cs z v) :
    Table r t xs g e z v := by
  induction w generalizing z v with
  | empty => cases use; exact .empty _ _
  | row sep divs _ ih =>
    cases use with
    | row tail check => exact .row sep divs (ih tail) check

/-- Soundness in both directions. For repeated use each new target
still needs its own analytic remainder and entrance checks. -/
theorem cached_iff :
    Table r t xs g e z v ↔ ∃ terms, Prepared r xs g e terms ∧ Fold r t terms z v := by
  constructor
  · intro w
    induction w with
    | empty => exact ⟨_,.empty _ _,.empty⟩
    | row sep divs _ check ih =>
      obtain ⟨cs,prepared,fold⟩ := ih
      exact ⟨_,.row sep divs prepared,.row fold check⟩
  · rintro ⟨terms,prepared,fold⟩
    exact prepared.evaluate fold

/-- Each head divides the remaining m-1 entries. -/
def cells : ℕ → ℕ
  | 0 => 0
  | m+1 => cells m + m

theorem triangle_count (m : ℕ) : 2 * cells m + m = m^2 := by
  induction m with
  | zero => simp [cells]
  | succ m ih =>
    rw [cells]
    nlinarith only [ih]

/-- A pair requested at i is ready at i+p, and may only be used
in this pass at the same length p. The quotient test is exact as
a scheduling constraint. Geometry and precision may still rule out
all of these endpoints. -/
theorem visit_window {i p last : ℕ} (inside : i ≤ last) :
    (∃ s : ℕ, i + p ≤ s ∧ s + p ≤ last) ↔ p ≤ (last - i) / 2 := by
  constructor
  · rintro ⟨s, ready, finish⟩
    omega
  · intro room
    exact ⟨i+p, le_rfl, by omega⟩

/-- Extending a fixed diagonal by n distinct labels divides against
all m old nodes and against the growing suffix. Rechecking a complete
diagonal by evaluation alone needs no new quotient cells. -/
theorem extend_cells (m n : ℕ) : cells (m+n) = cells m + m*n + cells n := by
  induction n with
  | zero => simp [cells]
  | succ n ih =>
    change cells (m+n) + (m+n) = cells m + m*(n+1) + (cells n+n)
    rw [ih]
    ring

/-- Exact savings in checked divisions at fixed nodes and error
allowances. Recomputing gates for new parameters is still required. -/
theorem saved_cells (m n : ℕ) : cells m + n*cells m = (n+1)*cells m := by ring

/-- One calibrated block size. All prices are in one additive work
unit. Cost of a full step F, scalar scan S, division D and fold A
includes any required local checks at their actual working precisions.
X pays for transfers, retries, rejected tables and other validation.
The calibration passes count as ordinary steps. -/
structure Plan where
  ordinary : ℕ
  period : ℕ
  visits : ℕ
  nodes : ℕ
  F : ℕ
  S : ℕ
  D : ℕ
  A : ℕ
  X : ℕ

def Plan.total (w : Plan) : ℕ := w.ordinary + w.visits*w.period

def Plan.direct (w : Plan) : ℕ := w.total*w.F

def Plan.fixed (w : Plan) : ℕ := w.ordinary*w.F + cells w.nodes*w.D + w.X

def Plan.work (w : Plan) : ℕ := w.fixed + w.visits*(w.nodes*w.A+w.period*w.S)

theorem full_count {a : ℂ} {book : List Mark} {n : ℕ} {w : Plan}
    (path : Walk r a 0 book n z v w.ordinary (w.visits*w.period)) : n = w.total := by
  simpa [Plan.total] using path.count

theorem break_even (w : Plan) : w.work < w.direct ↔
    cells w.nodes*w.D + w.X + w.visits*(w.nodes*w.A + w.period*w.S) <
      w.visits*w.period*w.F := by
  unfold Plan.work Plan.fixed Plan.direct Plan.total
  rw [Nat.add_mul]
  omega

/-- k is a scale factor and K is fixed across a family of solves.
With enough reuse, the calibration and all retries cost only a bounded
number of length-p passes. The fold and scan consume at most 1/k
of the high-precision price each. -/
structure Saving (w : Plan) (k K : ℕ) : Prop where
  many : k ≤ w.visits
  setup : w.fixed ≤ K * (w.period*w.F)
  evaluation : k * (w.nodes*w.A) ≤ w.period*w.F
  scan : k*w.S ≤ w.F

theorem scaled {w : Plan} {k K : ℕ} (ok : Saving w k K) :
    k*w.work ≤ (K+2)*w.direct := by
  have fixed : k*w.fixed ≤ K*(w.visits*w.period*w.F) := by
    refine (Nat.mul_le_mul ok.many ok.setup).trans_eq ?_
    ring
  have scan : k*(w.period*w.S) ≤ w.period*w.F := by
    rw [Nat.mul_left_comm]
    exact Nat.mul_le_mul_left _ ok.scan
  have inner := Nat.mul_le_mul_left w.visits (Nat.add_le_add ok.evaluation scan)
  have total : w.visits*w.period*w.F ≤ w.direct :=
    Nat.mul_le_mul_right _ (Nat.le_add_left _ _)
  calc
    k*w.work = k*w.fixed + w.visits*(k*(w.nodes*w.A)+k*(w.period*w.S)) := by
      unfold Plan.work
      ring
    _ ≤ _ := Nat.add_le_add fixed inner
    _ = (K+2)*(w.visits*w.period*w.F) := by ring
    _ ≤ _ := Nat.mul_le_mul_left _ total

/-- Strictly smaller asymptotic work under the stated workload and
precision assumptions, using the reference work lemma for Nat costs. -/
theorem strict_order {w : ℕ → Plan} {k : ℕ → ℕ} {K : ℕ}
    (grow : Tendsto k atTop atTop) (ok : ∀ᶠ i in atTop, Saving (w i) (k i) K) :
    (fun i => ((w i).work : ℝ)) =o[atTop] (fun i => ((w i).direct : ℝ)) :=
  ReturnMapWork.Trace.little_of_scaled (C := K+2) grow (ok.mono fun _ h => scaled h)

/-- Paying for an extra independent full-price validation on every
solve precludes this kind of savings relative to one direct solve. -/
theorem validation_floor (w : Plan) (extra : w.direct ≤ w.X) : w.direct ≤ w.work := by
  unfold Plan.work Plan.fixed
  omega

/-- Concrete supply of valid parameters for the scaling theorem.
Two calibration passes, k visits, and a period big enough to amortize
a stencil of m terms. The scalar scan is charged as one unit and
jet operations cost k units. Validation costs an extra full block.
The price model alone makes no prediction about how often gates pass. -/
def examplePlan (k m : ℕ) : Plan :=
  let p := k*m + m^2
  ⟨2*p,p,k,m,k,1,k,k,p*k⟩

theorem example_saving (k m : ℕ) : Saving (examplePlan k m) k 4 := by
  have h : cells m ≤ m^2 := by have := triangle_count m; omega
  constructor
  · exact le_rfl
  · dsimp [Plan.fixed,examplePlan]
    have cell := Nat.mul_le_mul_right k (le_trans h (Nat.le_add_left (m^2) (k*m)))
    nlinarith only [cell]
  · dsimp [examplePlan]
    rw [← Nat.mul_assoc]
    exact Nat.mul_le_mul_right _ (Nat.le_add_right _ _)
  · simp [examplePlan]

theorem example_order (m : ℕ → ℕ) :
    (fun i => ((examplePlan i (m i)).work : ℝ)) =o[atTop]
      (fun i => ((examplePlan i (m i)).direct : ℝ)) :=
  strict_order (w := fun i => examplePlan i (m i)) (K := 4)
    tendsto_id (Eventually.of_forall fun i => example_saving i (m i))

end
end FractalSharkProofs.ReferenceOrbit.NewtonHybridWork
