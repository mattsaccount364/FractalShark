module
public import FractalSharkProofs.ReferenceOrbit.GPU.ParallelCarry
import Mathlib.Tactic.Ring

/-! Exact carry alternatives. Words are little endian. In particular an all-zero
word vector with negative sign extension represents minus one times the next
power of the word radix. Its magnitude needs a new leading word. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.GPU.Research.Carry
open FusedCarry

theorem monotone (s : Transfer) {x y : ℤ} (h : x ≤ y) : s.apply x ≤ s.apply y := by
  cases s <;> simp only [Transfer.apply] <;> omega

/-- The halo has no dependence on older blocks exactly when its two extreme
incoming carries collapse. Otherwise retain ordered look-back. -/
def resolve (halo : List ℤ) : Option ℤ :=
  let s := summarize (halo.map limbTransfer)
  if s.apply (-8) = s.apply 7 then some (s.apply 7) else none

theorem local_or_repair (older halo : List ℤ)
    (ho : ParallelCarry.Safe older) (hh : ParallelCarry.Safe halo) :
    (resolve halo).getD (carryAll 0 (older ++ halo)).2 = (carryAll 0 (older ++ halo)).2 := by
  rw [ParallelCarry.carry_append]
  have hc := ParallelCarry.closed older ho 0 (by decide)
  rw [← summary_matches_serial halo _ hh hc]
  unfold resolve
  dsimp only
  split
  · rename_i eq
    apply le_antisymm
    · change (summarize _).apply 7 ≤ _
      rw [← eq]
      exact monotone _ hc.1
    · exact monotone _ hc.2
  · rfl

/-- An arbitrarily long zero run still distinguishes a borrow from zero. -/
theorem borrow (n : ℕ) :
    (carryAll (-1) (List.replicate n 0)).2 = -1 ∧ (carryAll 0 (List.replicate n 0)).2 = 0 := by
  induction n with
  | zero => exact ⟨rfl,rfl⟩
  | succ n ih => rw [List.replicate_succ]; exact ih

def low : List ℤ → ℕ
  | [] => 0
  | a :: xs => if a = 0 then low xs + 1 else 0

/-- One past the highest position different from the sign-extension word. -/
def high (fill : ℤ) : List ℤ → ℕ
  | [] => 0
  | a :: xs => if high fill xs = 0 ∧ a = fill then 0 else high fill xs + 1

theorem low_append (xs ys : List ℤ) :
    low (xs ++ ys) = if low xs = xs.length then xs.length + low ys else low xs := by
  induction xs with
  | nil => simp [low]
  | cons a xs ih =>
    by_cases h : a = 0
    · simp only [List.cons_append,low,h,ite_true,ih,List.length_cons,Nat.add_right_cancel_iff]
      split <;> omega
    · simp [low,h]

theorem high_append (f : ℤ) (xs ys : List ℤ) :
    high f (xs ++ ys) = if high f ys = 0 then high f xs else xs.length + high f ys := by
  induction xs with
  | nil => simp [high]
  | cons a xs ih =>
    simp only [List.cons_append, high, ih, List.length_cons]
    split_ifs <;> omega

def invert (xs : List ℤ) := xs.map (fun a => base - 1 - a)

def magnitude : List ℤ → List ℤ
  | [] => [1]
  | a :: xs => if a = 0 then 0 :: magnitude xs else (base-a) :: invert xs

theorem invert_value (xs : List ℤ) :
    value (invert xs) = base ^ xs.length - 1 - value xs := by
  induction xs with
  | nil => simp [invert,value]
  | cons a xs ih =>
    change value ((base-1-a) :: invert xs) = _
    rw [value,ih,List.length_cons,pow_succ,value]
    ring

theorem negative_value (xs : List ℤ) :
    value (magnitude xs) = base ^ xs.length - value xs := by
  induction xs with
  | nil => simp [magnitude,value]
  | cons a xs ih =>
    rw [magnitude,List.length_cons,pow_succ,value]
    split
    · subst a; rw [value,ih]; ring
    · rw [value,invert_value]; ring

theorem invert_high (xs : List ℤ) : high 0 (invert xs) = high (base-1) xs := by
  induction xs with
  | nil => rfl
  | cons a xs ih =>
    change high 0 ((base-1-a) :: invert xs) = _
    rw [high,ih,high]
    split_ifs <;> omega

/-- After carry emission, the three tile summaries low, high 0 and high
(base-1) suffice for both signs. Complementing above the low pivot requires
no additional cross-block scan. -/
theorem fused_high (xs : List ℤ) (fit : ∀ a ∈ xs, 0 ≤ a ∧ a < base) :
    high 0 (magnitude xs) = max (low xs + 1) (high (base - 1) xs) := by
  induction xs with
  | nil => rfl
  | cons a xs ih =>
    have ha := fit a (by simp)
    specialize ih (fun b hb => fit b (by simp [hb]))
    rw [magnitude,low,high]
    split
    · rw [high,ih]; split_ifs <;> omega
    · rw [high,invert_high]; split_ifs <;> omega

/-- Each lane receives the quotient of just its immediate lower neighbor.
Retaining the last carry is essential even for an exactly zero suffix. -/
def quotient (a : ℤ) := (a+32768)/65536
def balance (incoming : ℤ) : List ℤ → List ℤ
  | [] => [incoming]
  | a :: xs => (a-65536*quotient a+incoming) :: balance (quotient a) xs

theorem balance_value (xs : List ℤ) (q : ℤ) :
    polynomial (balance q xs) = polynomial xs + q := by
  induction xs generalizing q with
  | nil => simp [balance,polynomial]
  | cons a xs ih => rw [balance,polynomial,ih,polynomial]; ring

def bound (a : ℕ) := 32768 + (a+32768)/65536

theorem balance_bound {xs : List ℤ} {a : ℕ} (h : Spectral.Bounded xs a)
    (q : ℤ) (hq : q.natAbs ≤ (a+32768)/65536) :
    Spectral.Bounded (balance q xs) (bound a) := by
  induction xs generalizing q with
  | nil => simp only [balance,Spectral.Bounded,List.mem_singleton,bound]; intro x hx; omega
  | cons x xs ih =>
    have hx := h x (by simp)
    intro y hy
    rw [balance,List.mem_cons] at hy
    rcases hy with rfl | hy
    · unfold bound quotient; omega
    · exact ih (fun z hz => h z (by simp [hz])) _ (by unfold quotient; omega) _ hy

def stencil (xs : List ℤ) := balance 0 (balance 0 (balance 0 xs))
def ceiling := 12 * 2^25 * 65536^2 + 65536

theorem three_passes {xs : List ℤ} (h : Spectral.Bounded xs ceiling) :
    polynomial (stencil xs) = polynomial xs ∧ Spectral.Bounded (stencil xs) 38913 := by
  constructor
  · simp [stencil,balance_value]
  · exact balance_bound (balance_bound (balance_bound h 0 (Nat.zero_le _)) 0
      (Nat.zero_le _)) 0 (Nat.zero_le _)

/-- A leading window can certify a truncation cell using absolute tail
bounds. Otherwise the full suffix must be recovered, especially near zero. -/
def cell (head radius unit : ℤ) : Option ℤ :=
  if (head-radius)/unit = (head+radius)/unit then some ((head+radius)/unit) else none

theorem cell_sound {p r u x k : ℤ} (hu : 0 < u) (hx : p-r ≤ x ∧ x ≤ p+r)
    (h : cell p r u = some k) : x/u = k := by
  have hl := Int.ediv_le_ediv hu hx.1
  have hh := Int.ediv_le_ediv hu hx.2
  unfold cell at h
  split at h
  · simp only [Option.some.injEq] at h
    omega
  · contradiction

end FractalSharkProofs.ReferenceOrbit.GPU.Research.Carry
