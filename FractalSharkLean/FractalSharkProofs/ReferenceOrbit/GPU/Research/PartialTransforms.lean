module
public import FractalSharkProofs.ReferenceOrbit.GPU.Research.RadixWindow
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith

/-! Algebra and work for truncated transforms and block products. A
frequency prefix is only invertible given the specified time-domain tail.
Every scale below is an exact field element or a positional integer. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.GPU.Research.PartialTransforms
open Products FusedCarry ParallelCarry Spectral

section
variable {R : Type} [CommRing R]

-- One transform row with known input suffix. Having recovered all sums
-- from the first half, an omitted difference at j is determined by the
-- sum and known upper input. The weight must include the twiddle.
def complete (sum upper weight raw : ℕ → R) (k j : ℕ) :=
  if j < k then raw j else weight j * (sum j-2*upper j)

theorem suffix (x y z w p : ℕ → R) (k : ℕ)
    (known : ∀ j, k ≤ j → z j = y j)
    (live : ∀ j, j < k → p j = w j*(x j-y j)) :
    complete (fun i => x i+y i) z w p k = fun i => w i*(x i-y i) := by
  funext j
  unfold complete
  split
  · exact live _ (by assumption)
  · rw [known j (by omega)]; ring

theorem invert (x y w inv half : R) (unit : inv*w = 1) (two : half*2 = 1) :
    let s := x+y
    let t := w*(x-y)
    (half*(s+inv*t),half*(s-inv*t)) = (x,y) := by
  dsimp only
  rw [← mul_assoc inv w,unit,one_mul,show x+y+(x-y) = 2*x by ring,
    show x+y-(x-y) = 2*y by ring,← mul_assoc,← mul_assoc,two,one_mul,one_mul]

-- A child inverse that consumes a known suffix can be used after
-- subtracting its contribution to the retained spectrum.
theorem truncated {A : Type} [AddCommGroup A] (encode : A →+ A)
    (decode : A → A) (front tail : A) (live : decode (encode front) = front) :
    decode (encode (front+tail)-encode tail)+tail = front+tail := by
  rw [map_add,add_sub_cancel_right,live]

-- Omitting a zero butterfly input saves a multiplication. Pruning a
-- nonzero input is never justified by discarding one output alone.
theorem prune (a w : R) : (a+w*0,a-w*0) = (a,a) := by simp

-- The cyclic head plus its recursively recovered wrap. The size of
-- a child may differ from its parent and each has its own twiddle.
theorem nested (a b c w t : R) :
    a+w*b-w*(b+t*c-t*c) = a := by ring

-- Unequal blocks are embedded at the same power of the limb radix.
-- A short operand with no high part needs only two products.
theorem overlapAdd (x y u v b : R) :
    (x+b*y)*(u+b*v) = x*u+b*(x*v+y*u)+b^2*(y*v) := by ring

theorem rectangular (x y u b : R) :
    (x+b*y)*u = x*u+b*(y*u) := by ring

end

-- Compute a contiguous coefficient interval independently of the
-- other output columns. Coverage of its incoming carry is separate.
theorem middle (a b : List ℤ) (first length : ℕ) :
    (List.range length).map (fun i => diagonal a b (i+first)) =
      (List.range length).map (fun i => word (convolution a b) (i+first)) := by
  simp only [diagonal_eq]

-- The omitted low block x*u is nonnegative and less than B². The two
-- cross products are retained. At most one high word needs repairing.
theorem highBlock (x y u v b : ℕ) (hx : x < b) (hu : u < b) :
    let kept := x*v+y*u+b*(y*v)
    kept/b ≤ (x+b*y)*(u+b*v)/(b*b) ∧
    (x+b*y)*(u+b*v)/(b*b) ≤ kept/b+1 := by
  intro kept
  have zero : 0 < b := by omega
  have pos := Nat.mul_pos zero zero
  have e : (x+b*y)*(u+b*v) = x*u+b*kept := by unfold kept; ring
  have low : x*u < b*b := Nat.mul_lt_mul_of_lt_of_lt hx hu
  have small := Nat.div_mul_le_self kept b
  have big := (Nat.div_lt_iff_lt_mul zero).mp (Nat.lt_succ_self (kept/b))
  rw [e,Nat.le_div_iff_mul_le pos]
  constructor
  · nlinarith [Nat.mul_le_mul_right b small]
  · rw [← Nat.lt_succ_iff,Nat.div_lt_iff_lt_mul pos]
    have upper := Nat.mul_lt_mul_of_pos_right big zero
    simp only [Nat.succ_eq_add_one] at upper ⊢
    nlinarith

-- A two-modulus hybrid assembles an exact coefficient whenever the
-- verified product covers its interval. No primality assumption.
theorem hybrid (x a b p q inv lo hi : ℤ) (hp : 0 < p) (hq : 0 < q)
    (coprime : (p*inv)%q = 1%q) (ha : a = x%p) (hb : b = x%q)
    (range : lo ≤ x ∧ x ≤ hi) (room : hi-lo < p*q) :
    RadixWindow.unwrap (p*q) lo (Alternatives.extend a p b q inv) = x := by
  rw [ha,hb,ResidueTree.merge x p q inv hp hq coprime]
  exact RadixWindow.asymmetric _ _ _ _ range room

-- Count live butterflies for a prefix of the DIF spectrum. Both
-- branches share the top butterfly. At a complete subtree use pairs
-- directly, avoiding exponential work in the executable counter.
def live : ℕ → ℕ → ℕ
  | 0,_ => 0
  | s+1,k => if k = 0 then 0 else if 2^(s+1) ≤ k then Schedule.pairs (s+1)
    else 2^s + live s (min k (2^s)) + live s (k-2^s)

theorem full (s : ℕ) : live s (2^s) = Schedule.pairs s := by
  cases s with
  | zero => rfl
  | succ s => rw [live,ite_eq_right (by positivity),ite_eq_left le_rfl]

theorem bounded (s k : ℕ) : live s k ≤ Schedule.pairs s := by
  induction s generalizing k with
  | zero => exact le_rfl
  | succ s ih =>
    rw [live]
    split
    · omega
    split
    · exact le_rfl
    have a := ih (min k (2^s))
    have b := ih (k-2^s)
    rw [Schedule.pairs]
    omega

-- A split into t equal blocks incurs one triangular set of skipped
-- products when retaining the upper half (including the boundary).
theorem kept (t : ℕ) : 2*(t*t-Portfolio.triangular (t-1)) = t*(t+1) := by
  cases t with
  | zero => rfl
  | succ t =>
    simp only [Nat.succ_sub_one,Opportunities.exact_triangle]
    have h := triangle_cost t
    have fit : triangle t ≤ (t+1)*(t+1) := by nlinarith
    rw [Nat.mul_sub,h]
    rw [Nat.sub_eq_iff_eq_add (by omega)]
    ring

end FractalSharkProofs.ReferenceOrbit.GPU.Research.PartialTransforms
