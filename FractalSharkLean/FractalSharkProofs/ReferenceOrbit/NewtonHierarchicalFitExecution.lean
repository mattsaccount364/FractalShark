module

public import FractalSharkProofs.ReferenceOrbit.NewtonHierarchicalMajorant
public import FractalSharkProofs.ReferenceOrbit.NewtonHierarchicalPieces
public import FractalSharkProofs.ReferenceOrbit.NewtonHierarchicalReplay
public import FractalSharkProofs.ReferenceOrbit.NewtonHierarchicalOptions
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith

/-! From individual rounded CUDA diagonals to coefficient disks for
an entire piece. The host then performs an ordered Horner merge. The
algebra below permits the smaller intermediate cut used by Compose. -/
@[expose] public section

namespace FractalSharkProofs.ReferenceOrbit.NewtonHierarchical.FitExecution
noncomputable section

open FeatureEndpoint NewtonHybridJet NewtonHierarchicalPolynomial
open NewtonHierarchicalPieces NewtonHierarchicalPath NewtonHierarchicalTransport
open NewtonHierarchicalOptions NewtonHierarchicalReplay Majorant Polynomial

abbrev Table := ℕ → Diagonal
abbrev Bound := ℕ → ℝ

structure Enclosed (d : ℕ) (ideal stored : Table) (M E : Bound) : Prop where
  storedMass : ∀ k, 0 < k → k ≤ d → Paid (stored k) (M k)
  errorMass : ∀ k, 0 < k → k ≤ d → Paid (ideal k - stored k) (E k)

variable {d l n i : ℕ} {a : ℂ} {p q : Table} {M E : Bound}

/-- At input the entrance is t, or t+b at the first row of a mixed
critical block. Encode the power of t by X within each diagonal. -/
def initial (mixed : Bool) (k : ℕ) : Diagonal :=
  if k = 1 then X + (if mixed then 1 else 0) else 0

def initialMass (mixed : Bool) (k : ℕ) : ℝ :=
  if k = 1 then if mixed then 2 else 1 else 0

theorem start (d : ℕ) (mixed : Bool) :
    Enclosed d (initial mixed) (initial mixed) (initialMass mixed) (fun _ => 0) := by
  constructor
  · intro k _ _
    by_cases h : k = 1
    · have x : Paid X 1 := by simpa using Paid.slot 1 1
      have one : Paid 1 1 := by simpa using Paid.constant 1
      cases mixed
      · simpa [initial,initialMass,h] using x
      · simpa [initial,initialMass,h,one_add_one_eq_two] using x.add one
    · simpa [initial,initialMass,h] using Paid.zero
  · intro k _ _
    simpa using Paid.zero

/-- A PlanRow receipt for one device row. The ideal diagonal uses the
unrounded scalar orbit, whereas the update uses its uploaded digits.
The rounding field may be supplied by Majorant.folding together with
the carry-window theorem for each slot. All final inequalities allow
outward-rounded arithmetic for the host-side bounds. -/
structure Receipt (a : ℂ) (i d : ℕ) (p q nextP nextQ : Table)
    (M E nextM nextE : Bound) where
  scalar : ℂ
  packed : ℂ
  size : ℝ
  radius : ℝ
  clip : ℝ
  injection : Table
  source : Bound
  folded : Bound
  replay : ‖scalar - orbit a (i+1)‖ ≤ radius
  head : ‖scalar‖ ≤ size
  reduced : ‖packed‖ ≤ size
  discarded : ‖scalar-packed‖ ≤ clip
  unit : ∀ k, k < d → Paid (injection (k+1)) (source (k+1))
  ideal : ∀ k, k < d → nextP (k+1) = row k (orbit a (i+1)) p (injection (k+1))
  rounding : ∀ k, k < d → Paid (row k packed q (injection (k+1)) - nextQ (k+1)) (folded (k+1))
  mass : ∀ k, k < d →
    2*size*M (k+1) + source (k+1) + cost k M M + folded (k+1) ≤ nextM (k+1)
  error : ∀ k, k < d →
    2*(size+radius)*E (k+1) + 2*(radius+clip)*M (k+1) +
      cost k (fun j => 2*M j + E j) E + folded (k+1) ≤ nextE (k+1)

theorem advance {p' q' : Table} {M' E' : Bound}
    (old : Enclosed d p q M E) (r : Receipt a i d p q p' q' M E M' E') :
    Enclosed d p' q' M' E' := by
  have both (k : ℕ) (hk : k < d) :=
    row_paid k (fun j hj hl => old.storedMass j hj (hl.trans hk))
      (fun j hj hl => old.errorMass j hj (hl.trans hk))
      r.reduced (actual r.head r.replay)
      ((norm_sub_le_norm_sub_add_norm_sub _ r.scalar _).trans
        (add_le_add (show ‖orbit a (i+1)-r.scalar‖ ≤ r.radius by
          rw [norm_sub_rev]; exact r.replay) r.discarded))
      (r.unit k hk) (r.rounding k hk)
  constructor
  · rintro (_|k) pos le
    · omega
    exact (both k le).1.widen (r.mass k le)
  · rintro (_|k) pos le
    · omega
    rw [r.ideal k le]
    exact (both k le).2.widen (r.error k le)

/-- The exact output need never be materialized in memory. A complete
history of local checks suffices for every requested intermediate prefix. -/
theorem piece (s : ℕ) (P Q : ℕ → Table) (m e : ℕ → Bound)
    (inputs : Enclosed d (P 0) (Q 0) (m 0) (e 0))
    (rows : ∀ j < n, Nonempty (Receipt a (s+j) d (P j) (Q j) (P (j+1)) (Q (j+1))
      (m j) (e j) (m (j+1)) (e (j+1)))) (valid : l ≤ n) (pos : 0 < i) (slot : i ≤ d)
    (h : ℕ) : ‖(P l i).coeff h - (Q l i).coeff h‖ ≤ e l i := by
  have all : Enclosed d (P l) (Q l) (m l) (e l) := by
    induction l with
    | zero => exact inputs
    | succ j ih => exact advance (ih (by omega)) (rows j valid).some
  simpa using (all.errorMass i pos slot).cell h

/-- Horner's intermediate has only d-j useful degrees after
processing the coefficient of entrance power j. Every later
multiplication by the left map restores one degree of congruence. -/
theorem raises {x y z : Series} (h : Agree d x y) (divides : X ∣ z) :
    Agree (d+1) (z*x) (z*y) := by
  unfold Agree at *
  rw [← mul_sub, pow_succ']
  exact mul_dvd_mul divides h

def coeffAt (b : Series) (p : List Term) (i : ℕ) : Series :=
  (p.map fun m => if m.i = i then item 1 b m else 0).sum

def horner (x b : Series) (p : List Term) (i : ℕ) : ℕ → Series
  | 0 => coeffAt b p i
  | k+1 => coeffAt b p i + x * horner x b p (i+1) k

inductive Stages (x b : Series) (p : List Term) : ℕ → ℕ → Series → Prop where
  | first {i : ℕ} {out : Series} (cut : Agree 0 out (coeffAt b p i)) : Stages x b p i 0 out
  | step {i k : ℕ} {prior out : Series} (before : Stages x b p (i+1) k prior)
      (cut : Agree (k+1) out (coeffAt b p i + x*prior)) : Stages x b p i (k+1) out

theorem Stages.valid {x b out : Series} {terms : List Term}
    (stages : Stages x b terms i d out) (t : X ∣ x) : Agree d out (horner x b terms i d) := by
  induction stages with
  | first cut => exact cut
  | step prev cut ih => exact cut.trans ((Agree.refl _).add (raises ih t))

theorem horner_empty (x b : Series) (i n : ℕ) :
    horner x b [] i n = 0 := by
  induction n generalizing i with
  | zero => simp [horner,coeffAt]
  | succ n ih => simp [horner,coeffAt,ih]

theorem horner_cons (x b : Series) (p : List Term) (m : Term) (i n : ℕ) :
    horner x b (m::p) i n =
      (if i ≤ m.i ∧ m.i ≤ i+n then item 1 b m * x^(m.i-i) else 0) + horner x b p i n := by
  have expanded (j : ℕ) :
      coeffAt b (m::p) j = (if m.i = j then item 1 b m else 0) + coeffAt b p j := by
    simp only [coeffAt,List.map_cons,List.sum_cons]
  induction n generalizing i with
  | zero =>
    rw [horner,horner,expanded]
    by_cases h : m.i = i
    · simp [h]
    · simp [h,show ¬(i ≤ m.i ∧ m.i ≤ i) by omega]
  | succ n ih =>
    rw [horner,horner,expanded,ih]
    by_cases h : m.i = i
    · simp [h,add_assoc]
    by_cases g : i ≤ m.i ∧ m.i ≤ i+(n+1)
    · have a : i+1 ≤ m.i ∧ m.i ≤ i+1+n := by omega
      rw [ite_eq_left g,ite_eq_left a,ite_eq_right h]
      rw [show m.i-i = m.i-(i+1)+1 by omega,pow_succ]
      ring
    · have a : ¬ (i+1 ≤ m.i ∧ m.i ≤ i+1+n) := by omega
      rw [ite_eq_right g,ite_eq_right a,ite_eq_right h,zero_add,zero_add,zero_add]

theorem horner_read (x b : Series) (p : List Term) (d : ℕ) (ok : X ∣ x) :
    Agree d (horner x b p 0 d) (read x b p) := by
  induction p with
  | nil => simp [horner_empty, NewtonHierarchicalPieces.read, Agree]
  | cons m p ih =>
    rw [horner_cons, read_cons]
    refine Agree.add ?_ ih
    by_cases h : m.i ≤ d
    · simp only [Nat.zero_le,Nat.zero_add, h, and_self,↓reduceIte,Nat.sub_zero,item,one_pow]
      convert Agree.refl _ using 1
      ring
    · simp only [Nat.zero_le,Nat.zero_add,h,and_false,↓reduceIte,Agree,zero_sub,dvd_neg,item]
      have hv : X^(d+1) ∣ x^m.i :=
        dvd_trans (pow_dvd_pow_of_dvd ok _) (pow_dvd_pow x (by omega))
      exact dvd_mul_of_dvd_left (dvd_mul_of_dvd_right hv _) _

/-- The exact polynomial computed by a staged (decreasing exponent)
Horner merge agrees with iterating the two adjacent workers. This
relates the shrinking intermediate grids in the host program to the
general ordered composition theorem, at every retained degree. -/
theorem horner_join {j k s : ℕ} {left right : List Term} {x b out : Series}
    (lhs : Model a d s j left) (rhs : Model a d (s+j) k right)
    (stages : Stages (read x b left) b right 0 d out) (hx : X ∣ x) (hb : X ∣ b) :
    Agree d out (NewtonHierarchicalPieces.run a s x b (j+k)) := by
  have l := lhs x b hx hb
  have t := l.zero (run_zero _ _ _ hx hb)
  rw [run_add]
  exact (stages.valid t).trans ((horner_read _ _ _ _ t).trans
    ((rhs _ _ t hb).trans (run_agree _ _ _ l _)))

/-- Checked motion at a new parameter may use the expanded journal.
The jump creates no fictitious hardware receipt. It increases the logical
index by the entire length, including its endpoint. -/
theorem translated {choice : HierarchicalEngines.Choice} {bits s j l k : ℕ}
    {c : ℂ} {terms : List Term} {r R ρ : ℝ} {U : Bound} {engines : List HierarchicalEngines.Engine}
    {x y : Jet} {e arith f : Radii}
    (prior : Trail choice bits c s j engines l x e)
    (ws : Pieces a d 0 n terms) (retained : k ≤ d)
    (history : Journal a U n) (scale : 0 < r) (radius : 0 < R)
    (nonnegative : 0 ≤ ρ) (small : ρ ≤ 1)
    (fits : ∀ t : Jet, e.Holds x t → NewtonHybridNorm.size r (t^2) ≤ R*ρ)
    (shift : NewtonHybridNorm.size r (variableAt c - scalar a) ≤ R*ρ)
    (arithmetic : ∀ t : Jet, e.Holds x t → arith.Holds y
      (scalar (orbit a (n+1)) + val (t^2) (variableAt c - scalar a) (cut k (critical d terms))))
    (charged : (arith.merge (NewtonHierarchicalTransport.split r (magnitude R U n * ρ^(k+1)))).Dom f) :
    Trail choice bits c s (j+(n+1)) engines (l+(n+1)) y f ∧
      f.Holds y (exactJet c (j+(n+1))) := by
  have shiftR := shift.trans (mul_le_of_le_one_right radius.le small)
  have jump := trained ws retained (history.domain scale radius shiftR) nonnegative small
    fits shift arithmetic charged
  have t := prior.trained jump
  exact ⟨t,t.path.sound⟩

end
end FractalSharkProofs.ReferenceOrbit.NewtonHierarchical.FitExecution
