module

public import FractalSharkProofs.ReferenceOrbit.GPU.Research.ColumnScan
public import FractalSharkProofs.ReferenceOrbit.GPU.Research.ServiceCost
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith

/-! Common-origin alternatives for the direct Newton convolution.
The pairing is chosen once per captured snapshot. The difference signs
are per digit. A separate-origin step still uses its original streams. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.GPU.Research.ColumnOptions
open FusedCarry (base)
open WideCarry (safe limit)

structure Signs where
  x : Bool
  y : Bool
  u : Bool
  v : Bool

structure Term where
  x : ℤ
  y : ℤ
  u : ℤ
  v : ℤ

def word (x : ℤ) := 0 ≤ x ∧ x < base
def Term.valid (a : Term) := word a.x ∧ word a.y ∧ word a.u ∧ word a.v

def attach (neg : Bool) (x : ℤ) := if neg then -x else x

def four (s : Signs) (a : Term) : ℤ × ℤ :=
  (attach (s.x != s.u) (a.x*a.u) - attach (s.y != s.v) (a.y*a.v),
   attach (s.x != s.v) (a.x*a.v) + attach (s.y != s.u) (a.y*a.u))

-- With equal cross signs the two diagonals are subtracted. With
-- opposite signs, interchange u and v so the other channel is a sum.
-- Never form a potentially 33-bit magnitude sum before the multiply.
def swap (s : Signs) := (s.x != s.v) != (s.y != s.u)

def difference (x y u v : ℤ) :=
  attach (decide (x < y) != decide (u < v)) (|x-y| * |u-v|)

def three (s : Signs) (a : Term) : ℤ × ℤ :=
  let u := if swap s then a.v else a.u
  let v := if swap s then a.u else a.v
  let p := a.x*u
  let q := a.y*v
  let t := p+q-difference a.x a.y u v
  (attach (s.x != s.u) (if swap s then t else p-q),
   attach (s.x != s.v) (if swap s then p-q else t))

theorem delta (x y u v : ℤ) :
    difference x y u v = (x-y)*(u-v) := by
  have sign (p q : ℤ) : |p-q| = if p < q then -(p-q) else p-q := by
    split
    · apply abs_of_neg; omega
    · apply abs_of_nonneg; omega
  by_cases a : x < y <;> by_cases b : u < v <;>
    simp [difference,attach,sign,a,b] <;> ring

theorem recombine (s : Signs) (a : Term) : three s a = four s a := by
  obtain ⟨x,y,u,v⟩ := s
  cases x <;> cases y <;> cases u <;> cases v <;>
    simp [three,four,swap,attach,delta] <;> try constructor
  all_goals ring

theorem operand {x y : ℤ} (hx : word x) (hy : word y) : word |x-y| := by
  unfold word at *
  rw [abs_lt]
  exact ⟨abs_nonneg _,by omega,by omega⟩

theorem product {x y u v : ℤ} (hx : word x) (hy : word y) (hu : word u) (hv : word v) :
    |difference x y u v| < 2^64 := by
  rw [delta,abs_mul]
  apply lt_of_le_of_lt (mul_le_mul_of_nonneg_right (operand hx hy).2.le (abs_nonneg (u-v)))
  exact mul_lt_mul_of_pos_left (operand hu hv).2 (by unfold base; decide)

-- Addition is performed only after grouping by the same retained
-- (i,j) pairs. This permits guard tiles and noncontiguous lane subsets.
def reduce (op : Term → ℤ × ℤ) (xs : List Term) : ℤ × ℤ :=
  ((xs.map (fun x => (op x).1)).sum, (xs.map (fun x => (op x).2)).sum)

theorem masked (s : Signs) (xs : List Term) (keep : Term → Bool) :
    reduce (three s) (xs.filter keep) = reduce (four s) (xs.filter keep) := by
  rw [show three s = four s from funext (recombine s)]

theorem stream {α : Type} (s : Signs) (xs : List (List Term))
    (finish : List (ℤ × ℤ) → α) :
    finish (xs.map (reduce (three s))) = finish (xs.map (reduce (four s))) := by
  rw [show three s = four s from funext (recombine s)]

-- Three partial dot products, including the signed difference, may be
-- accumulated separately. Applies also to a shorter prefix of a warp.
theorem accumulator {m : ℕ} {xs : List (ℤ × ℤ)}
    (bound : m ≤ 4104) (size : xs.length ≤ m)
    (words : ∀ a ∈ xs, |a.1| < base ∧ |a.2| < base) :
    |WideCarry.dot xs| < 2^77 := by
  have h := WideCarry.partial_sum xs words
  unfold base at h
  omega

theorem assemble {m : ℕ} {p q t affine bias : ℤ}
    (a : |p| ≤ m*(base-1)^2) (b : |q| ≤ m*(base-1)^2) (c : |t| ≤ m*(base-1)^2)
    (coef : |affine| < base) (debit : |bias| ≤ 6*(m:ℤ)) :
    safe m (2*(p+q-t)+affine+bias) ∧ safe m (2*(p-q)+affine+bias) := by
  unfold safe limit
  rw [abs_le] at a b c debit
  rw [abs_lt] at coef
  rw [abs_le,abs_le]
  constructor <;> constructor <;> linarith

-- The third stream can be negative *within* the warp. Combine a signed
-- high sum with the four unsigned half-word sums. Each of 32 lanes has
-- at most ceil(4104/32)=129 products, so its high part is in [-129,128].
theorem signedHigh (a b c d : ℕ) (h : ℤ)
    (lo : a ≤ 32*65535) (m : b ≤ 32*65535) (n : c ≤ 32*65535)
    (hi : d ≤ 32*65535) (s : |h| ≤ 32*129) :
    let u := b+a/65536
    let v := c+u/65536
    let w := d+v/65536
    let k := h+(w/65536:ℕ)
    |k| < 2^31 ∧
    (a%65536:ℕ) + 65536*((u%65536:ℕ) + 65536*((v%65536:ℕ) +
      65536*((w%65536:ℕ) + 65536*k))) =
      (a:ℤ)+65536*((b:ℤ)+65536*((c:ℤ)+65536*((d:ℤ)+65536*h))) := by
  dsimp only
  rw [abs_le] at s
  rw [abs_lt]
  omega

-- The conservative guard rejects even an exactly zero component. A
-- negative debit does not rescue it whenever the interval includes 0.
theorem zeroRepair {limitBits bits z : ℕ} {x : ℤ}
    (lo : x ≤ 0) (hi : 0 ≤ x+2^z) : GuardWindow.clear limitBits bits z x = false := by
  by_contra bad
  have yes : GuardWindow.clear limitBits bits z x = true := by simpa using bad
  simp only [GuardWindow.clear,Bool.and_eq_true,decide_eq_true_eq,bne_iff_ne] at yes
  obtain ⟨⟨⟨_,nz⟩,space⟩,_⟩ := yes
  have size : x.natAbs ≤ 2^z := by
    have hp : (2:ℤ)^z = (↑((2:ℕ)^z) : ℤ) := by norm_cast
    rw [hp] at hi
    omega
  have bound := (Nat.le_log2 (Int.natAbs_pos.mpr nz).ne').mp (le_refl x.natAbs.log2)
  have small : x.natAbs.log2 ≤ z :=
    (Nat.pow_le_pow_iff_right (by decide : 1 < (2:ℕ))).mp (bound.trans size)
  omega
-- A test for zero must use the current normalized active words and
-- must be repeated on resume. A complex parameter enters after the
-- square, so testing only the first point would be insufficient.
structure State where
  x : ℤ
  y : ℤ
  u : ℤ
  v : ℤ

def State.axis (s : State) := s.y = 0 ∧ s.v = 0
def advance (round : ℤ → ℤ) (cr ci one : ℤ) (s : State) : State :=
  ⟨round (s.x*s.x-s.y*s.y+cr),round (2*s.x*s.y+ci),
   round (2*(s.x*s.u-s.y*s.v)+one),round (2*(s.x*s.v+s.y*s.u))⟩
def realStep (round : ℤ → ℤ) (cr one : ℤ) (s : State) : State :=
  ⟨round (s.x*s.x+cr),0,round (2*s.x*s.u+one),0⟩

theorem axis (round : ℤ → ℤ) (zero : round 0 = 0)
    (cr one : ℤ) (s : State) (h : s.axis) :
    advance round cr 0 one s = realStep round cr one s := by
  simp [advance,realStep,h.1,h.2,zero,mul_assoc]

-- Allow different precisions and aligned constants at every step.
theorem trajectory (ops : List ((ℤ → ℤ) × ℤ × ℤ))
    (zeros : ∀ p ∈ ops, p.1 0 = 0) (s : State) (h : s.axis) :
    ops.foldl (fun x p => advance p.1 p.2.1 0 p.2.2 x) s =
    ops.foldl (fun x p => realStep p.1 p.2.1 p.2.2 x) s := by
  induction ops generalizing s with
  | nil => rfl
  | cons p ps ih =>
    obtain ⟨z,r⟩ := List.forall_mem_cons.mp zeros
    simp only [List.foldl_cons,axis _ z _ _ s h]
    exact ih r _ ⟨rfl,rfl⟩

end FractalSharkProofs.ReferenceOrbit.GPU.Research.ColumnOptions
