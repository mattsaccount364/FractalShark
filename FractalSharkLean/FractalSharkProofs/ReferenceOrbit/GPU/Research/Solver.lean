module

public import FractalSharkProofs.ReferenceOrbit.GPU.Research.Halley
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.FieldSimp

@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.GPU.Research.Solver

/-! Local accuracies below are absolute bits in normalized coordinates.
Loss includes the inverse slope, sensitivity, all Taylor constants and
the error-summation guard. Supplying a loss is a hypothesis, never a
certificate for a particular approximate orbit. -/
def unit (b : ℕ) : ℚ := 1/2^b

theorem weighted (b k precision loss goal : ℕ)
    (budget : goal+loss ≤ precision+k*b) :
    (2:ℚ)^loss*unit precision*unit b^k ≤ unit goal := by
  unfold unit
  rw [div_pow,one_pow,← pow_mul, Nat.mul_comm b k, ← mul_div_assoc,mul_one,
      ← mul_div_assoc,mul_one,div_div,← pow_add]
  rw [div_le_div_iff₀ (by positivity) (by positivity),one_mul,← pow_add,add_comm loss]
  exact pow_le_pow_right₀ (by norm_num) budget

/-- k=0,1,2 for function, slope and curvature errors respectively.
The cubic term itself needs 3*b >= goal+loss. -/
def demand (goal loss b k : ℕ) := goal+loss-k*b

theorem minimal (goal loss b k p : ℕ) :
    demand goal loss b k ≤ p ↔ goal+loss ≤ p+k*b := by
  unfold demand; omega

def halleyBits (b f d h loss : ℕ) :=
  min (3*b) (min f (min (b+d) (2*b+h))) - loss

theorem allocation {b f d h loss goal : ℕ} (pos : 0 < goal) :
    goal ≤ halleyBits b f d h loss ↔
    goal+loss ≤ 3*b ∧ demand goal loss b 0 ≤ f ∧
    demand goal loss b 1 ≤ d ∧ demand goal loss b 2 ≤ h := by
  simp only [halleyBits,minimal,zero_mul,one_mul]
  omega

theorem third_precision (b : ℕ) :
    halleyBits b (3*b) (2*b) b 0 = 3*b ∧
    demand (3*b) 0 b 2 = b ∧ demand (3*b) 0 b 1 = 2*b := by
  unfold halleyBits demand
  omega

-- Sum of n costs measured backwards from the final pass. For a pass
-- scaling as P^α, q is order^(-α). A flat pass price uses q=1.
def series (q : ℚ) : ℕ → ℚ
  | 0 => 0
  | n+1 => 1+q*series q n

theorem finite (q : ℚ) (n : ℕ) : (1-q)*series q n = 1-q^n := by
  induction n with
  | zero => simp [series]
  | succ n ih =>
    rw [series,pow_succ]
    linear_combination q*ih

theorem flat (n : ℕ) : series 1 n = n := by
  induction n <;> simp [series, *]
  ring

/-- Infinite-tail price is an upper bound with an exact residual.
This also covers ideal order four and five. -/
theorem tail (q k : ℚ) (n : ℕ) (hq : q < 1) :
    k/(1-q) - k*series q n = k*q^n/(1-q) := by
  have h := finite q n
  field_simp
  linear_combination -k*h

theorem threshold (qN qH kN kH : ℚ) (hn : qN < 1) (hh : qH < 1) :
    kH/(1-qH) < kN/(1-qN) ↔ kH*(1-qN) < kN*(1-qH) :=
  div_lt_div_iff₀ (by linarith) (by linarith)

theorem discrete (qN qH kN kH extra : ℚ) (n m : ℕ) (hn : qN < 1) (hh : qH < 1) :
    kH*series qH m + extra < kN*series qN n ↔
    kH*(1-qH^m)*(1-qN)+extra*(1-qN)*(1-qH) < kN*(1-qN^n)*(1-qH) := by
  rw [← finite,← finite]
  have pos : 0 < (1-qN)*(1-qH) := mul_pos (by linarith) (by linarith)
  rw [← mul_lt_mul_iff_left₀ pos]
  constructor <;> intro h <;> linarith only [h]

/-- Transitions are approved lower accuracy guarantees. Different
schedules can end at unrelated points prior to the common disk check. -/
structure Edge where
  src : ℕ
  dst : ℕ
  fee : ℕ
  deriving DecidableEq, Repr, Inhabited

inductive Path (allowed : Edge → Prop) : ℕ → ℕ → ℕ → Prop
  | stop (i : ℕ) : Path allowed i i 0
  | step {e : Edge} {j c : ℕ} (ok : allowed e) (rest : Path allowed e.dst j c) :
      Path allowed e.src j (e.fee+c)

/-- Bellman lower-bound certificate. The jump table can omit unreachable
states. Every admitted edge must satisfy its potential inequality. -/
theorem bound {ok : Edge → Prop} {x y cost : ℕ} (p : Path ok x y cost)
    (v : ℕ → ℕ) (feasible : ∀ e, ok e → v e.src ≤ e.fee+v e.dst) :
    v x ≤ cost + v y := by
  induction p with
  | stop => simp
  | step h _ ih => have := feasible _ h; omega

theorem optimal {ok : Edge → Prop} {x y best cost : ℕ}
    (selected : Path ok x y best) (other : Path ok x y cost)
    (v : ℕ → ℕ) (feasible : ∀ e, ok e → v e.src ≤ e.fee+v e.dst)
    (tight : best + v y = v x) : Path ok x y best ∧ best ≤ cost := by
  have := bound other v feasible
  exact ⟨selected,by omega⟩

/-- A checked finite search certificate, including the selected path.
Only well-formed edges may be taken. Index the potentials by the public
state identifiers, so gaps in representable precisions are harmless. -/
def valid (edges : List Edge) (v : ℕ → ℕ) :=
  edges.all fun e => decide (v e.src ≤ e.fee + v e.dst)

def audit (edges : List Edge) (finish : ℕ) : ℕ → List Edge → Bool
  | i, [] => i == finish
  | i, e::es => i == e.src && decide (e ∈ edges) && audit edges finish e.dst es

theorem path_of_audit {edges es : List Edge} {i j : ℕ}
    (h : audit edges j i es = true) : Path (· ∈ edges) i j (es.map Edge.fee).sum := by
  induction es generalizing i with
  | nil =>
    simp [audit] at h
    subst i; exact .stop j
  | cons e es ih =>
    simp only [audit,Bool.and_eq_true,beq_iff_eq,decide_eq_true_eq] at h
    rw [h.1.1]
    exact .step h.1.2 (ih h.2)

theorem certificate {edges es : List Edge} {i j : ℕ} {v : ℕ → ℕ}
    (ok : valid edges v = true) (p : audit edges j i es = true)
    (tight : (es.map Edge.fee).sum + v j = v i) {cost : ℕ}
    (alt : Path (· ∈ edges) i j cost) : (es.map Edge.fee).sum ≤ cost := by
  simp only [valid,List.all_eq_true,decide_eq_true_eq] at ok
  exact (optimal (path_of_audit p) alt v ok tight).2

/-- Same setup, correction and verification as the competitor may be
cancelled only for break-even. Retain them in a percentage comparison. -/
def margin (baseline candidate percent : ℕ) :=
  (100-percent)*baseline/100 - candidate

theorem margin_spec {a b p x : ℕ} (fit : 100*b ≤ (100-p)*a) :
    x ≤ margin a b p ↔ 100*(b+x) ≤ (100-p)*a := by
  unfold margin
  omega

-- Archived View 5 rate card. Units are milliseconds. The upper-envelope
-- comparisons use the lower incumbent and upper candidate with the same
-- fixed checker. These are budgets, not measurements of a new solver.
theorem budgets :
    margin (5*672+675+1041+14390) (3*672+675+1041+14390) 5 = 370 ∧
    margin (5*668+674+1033+14390) (3*741+680+1046+14390) 5 = 126 ∧
    margin (2*672+3552) (672+3552) 5 = 427 ∧
    margin (2*668+3552) (741+3552) 5 = 350 := by decide +kernel

end FractalSharkProofs.ReferenceOrbit.GPU.Research.Solver
