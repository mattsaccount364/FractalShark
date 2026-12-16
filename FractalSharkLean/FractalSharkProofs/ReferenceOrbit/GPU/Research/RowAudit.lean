module
public import FractalSharkProofs.ReferenceOrbit.EscapeWindow
public import FractalSharkProofs.ReferenceOrbit.GPU.Research.RowResidual
public import FractalSharkProofs.ReferenceOrbit.GPU.Research.Qualification
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Positivity

/-! Semantic table validation and independent escape evidence.
Indices are physical zero-based offsets. A child cursor points at a
live row. It cannot point at the sentinel following the last row. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.GPU.Research.RowAudit
open LAv3

structure Entry where
  length : ℕ
  child : ℕ
  deriving BEq, Repr

-- Stage zero's child address is the raw orbit offset. Higher stages
-- look up a child row's physical starting index.
def valid (child : ℕ → Option ℕ) (last : ℕ) : ℕ → List Entry → Bool
  | i,[] => i == last
  | i,row::xs => 0 < row.length && row.length ≤ last-i &&
      child row.child == some i && valid child last (i+row.length) xs

def span (xs : List Entry) := (xs.map Entry.length).sum

theorem partition {child : ℕ → Option ℕ} {last i : ℕ} {xs : List Entry}
    (ok : valid child last i xs = true) :
    i+span xs = last ∧ xs.length ≤ span xs := by
  induction xs generalizing i with
  | nil => simp [span,valid] at *; assumption
  | cons x xs ih =>
    simp only [valid,Bool.and_eq_true,decide_eq_true_eq] at ok
    obtain ⟨h,k⟩ := ih ok.2
    rw [show span (x::xs) = x.length+span xs by simp [span],List.length_cons]
    omega

theorem fallback {child : ℕ → Option ℕ} {last i : ℕ} (before after : List Entry)
    (r : Entry) (ok : valid child last i (before++r::after) = true) :
    child r.child = some (i+span before) ∧ 0 < r.length ∧ i+span before+r.length ≤ last := by
  induction before generalizing i with
  | nil =>
    simp only [List.nil_append,valid,Bool.and_eq_true,decide_eq_true_eq,beq_iff_eq] at ok
    have tail := (partition ok.2).1
    simp only [span,List.map_nil,List.sum_nil,Nat.add_zero]
    exact ⟨ok.1.2,ok.1.1.1,by omega⟩
  | cons x xs ih =>
    simp only [List.cons_append,valid,Bool.and_eq_true] at ok
    rw [show span (x::xs) = x.length+span xs by simp [span],← Nat.add_assoc]
    exact ih ok.2

-- Generate a parent for every nonempty consecutive child group. The
-- detector may run separately, but it must supply this exact partition.
def emit (j : ℕ) : List (List Entry) → List Entry
  | [] => []
  | g::gs => ⟨span g,j⟩::emit (j+g.length) gs

theorem generate {last : ℕ} (child : ℕ → Option ℕ) (gs : List (List Entry)) (i j : ℕ)
    (fit : i+span gs.flatten = last)
    (positive : ∀ g ∈ gs, 0 < span g)
    (offsets : ∀ pre g post, gs = pre++g::post →
      child (j+pre.flatten.length) = some (i+span pre.flatten)) :
    valid child last i (emit j gs) = true := by
  induction gs generalizing i j with
  | nil => simpa [valid,emit,span] using fit
  | cons g gs ih =>
    have head := offsets [] g gs rfl
    simp [span] at head
    have addSpan (a b : List Entry) : span (a++b) = span a+span b := by simp [span]
    rw [List.flatten_cons,addSpan] at fit
    have hp := positive g (by simp)
    simp only [emit,valid,Bool.and_eq_true,decide_eq_true_eq,beq_iff_eq]
    refine ⟨⟨⟨hp,by omega⟩,head⟩,ih _ _ (by omega) (fun x hx => positive x (by simp [hx])) ?_⟩
    intro pre r post split
    have h := offsets (g::pre) r post (by simp [split])
    rw [List.flatten_cons,List.length_append,addSpan,← Nat.add_assoc,← Nat.add_assoc] at h
    exact h

-- Equivalence holds with no machine sum or product in the predicate.
theorem safeCuts (i p n step : ℕ) (within : i ≤ n) :
    (i+p ≤ n ↔ p ≤ n-i) ∧ (step*64 < n ↔ step ≤ (n-1)/64 ∧ 0 < n) := by omega

theorem counterExamples :
    (67108864*64:ℕ) % 2^32 = 0 ∧ (4294967290+12:ℕ) % 2^32 = 6 ∧
    valid (fun i => [0,4][i]?) 8 0 [⟨4,0⟩,⟨4,1⟩] = true ∧
    valid (fun i => [0,4][i]?) 8 0 [⟨4,0⟩,⟨4,0⟩] = false ∧
    valid some 8 0 [⟨0,0⟩,⟨8,0⟩] = false := by decide +kernel

-- Stage termination needs strict progress, not a log message after
-- writing a descriptor. Handle a partially filled final group as well.
theorem depth {n next fuel : ℕ} (smaller : 2*next ≤ n+1)
    (bounded : n ≤ 2^(fuel+1)) : next ≤ 2^fuel := by
  rw [pow_succ] at bounded
  omega

-- A return polynomial q + a*u²/h + b*dc/h is prepared once. The
-- model uses the recurrence of ReturnMap.Phase, rescaled for deep h.
theorem scaledStep (q a b v w c : ℂ) :
    (q+a*v+b*w)^2+c = (q^2+c)+2*q*a*v+2*q*b*w+(a*v+b*w)^2 := by ring

theorem remainder {z q h η : ℂ} {e b r : ℝ}
    (he : ‖z-(q+h)‖ ≤ e) (hb : ‖h‖ ≤ b) (hr : ‖η‖ ≤ r) :
    ‖z^2-(q^2+2*q*h)+η‖ ≤ 2*‖q‖*e+(b+e)^2+r := by
  have ht : ‖z-q‖ ≤ b+e := by
    rw [show z-q = h+(z-(q+h)) by ring]
    exact (norm_add_le ..).trans (add_le_add hb he)
  rw [show z^2-(q^2+2*q*h) = 2*q*(z-(q+h))+(z-q)^2 by ring]
  apply (norm_add_le ..).trans
  apply add_le_add _ hr
  apply (norm_add_le ..).trans
  rw [norm_mul,norm_mul,Complex.norm_ofNat,norm_pow]
  exact add_le_add (mul_le_mul_of_nonneg_left he (by positivity))
    (pow_le_pow_left₀ (norm_nonneg _) ht 2)

theorem restart {z x a : ℂ} {e : ℝ} (h : ‖z-x‖ ≤ e) :
    ‖a*(z^2-x^2)‖ ≤ ‖a‖*(2*‖x‖+e)*e := by
  have u : ‖z+x‖ ≤ 2*‖x‖+e := by
    linarith [norm_add_le z x,norm_sub_norm_le z x]
  rw [show z^2-x^2 = (z+x)*(z-x) by ring,norm_mul,norm_mul,mul_assoc]
  exact mul_le_mul_of_nonneg_left (mul_le_mul u h (norm_nonneg _) ((norm_nonneg _).trans u))
    (norm_nonneg _)

-- The safe endpoint can be far from the preceding witness. Only the
-- last rejected step needs to be adjacent to identify the exact count.
theorem sparse {c x y : ℂ} {i cap : ℕ} {e f : ℝ}
    (inCap : i+1 ≤ cap)
    (hx : ‖x-orbit c i‖ ≤ e) (hy : ‖y-orbit c (i+1)‖ ≤ f)
    (safe : ‖x‖+e ≤ 16) (escaped : 16+f < ‖y‖) :
    outcome c cap = (i,true) := by
  obtain ⟨lo,hi,k⟩ := Window.bracket inCap (Nat.lt_succ_self i)
    (Window.inside hx safe) (Window.escaped hy escaped)
  exact Prod.ext (by change (outcome c cap).1 = i; omega) k

end FractalSharkProofs.ReferenceOrbit.GPU.Research.RowAudit
