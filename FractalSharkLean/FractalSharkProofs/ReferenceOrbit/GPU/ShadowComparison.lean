module

public import FractalSharkProofs.ReferenceOrbit.GPU.Trace
import Mathlib.Algebra.Order.Field.Power
public import Mathlib.Data.Int.Log
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Linarith

/-! Decoded value and stored ordering are distinct even with exact mantissas.
The witness only uses normal, exactly representable dyadic numbers. -/

@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.GPU.ShadowComparison

structure Word where
  mant : ℚ
  exp : ℤ
  deriving DecidableEq, Repr

def Word.value (a : Word) := a.mant * 2^a.exp
def Word.canonical (a : Word) : Prop := 1 ≤ a.mant ∧ a.mant < 2
def gt (a b : Word) := decide (b.exp < a.exp ∨ (a.exp = b.exp ∧ b.mant < a.mant))

/-- Positive nonzero inputs to the exponent-first comparator. A zero
operand in a squared norm is handled by the zero-sentinel rule. -/
theorem ordered {a b : Word} (ha : a.canonical) (hb : b.canonical) :
    gt a b = true ↔ b.value < a.value := by
  have gap (x y : Word) (hx : x.canonical) (hy : y.canonical) (h : x.exp < y.exp) :
      x.value < y.value := by
    calc
      x.value < 2 * (2:ℚ)^x.exp := mul_lt_mul_of_pos_right hx.2 (by positivity)
      _ = (2:ℚ)^(x.exp+1) := by rw [zpow_add₀ (by norm_num : (2:ℚ) ≠ 0), zpow_one, mul_comm]
      _ ≤ (2:ℚ)^y.exp := zpow_le_zpow_right₀ (by norm_num) (by omega)
      _ ≤ y.value := le_mul_of_one_le_left (by positivity) hy.1
  rw [gt, decide_eq_true_iff]
  rcases lt_trichotomy a.exp b.exp with h | h | h
  · exact iff_of_false (by omega) (not_lt_of_ge (gap a b ha hb h).le)
  · simp only [Word.value, h, lt_self_iff_false, true_and, false_or,
      mul_lt_mul_iff_left₀ (by positivity : (0:ℚ) < 2^b.exp)]
  · exact iff_of_true (.inl h) (gap b a hb ha h)

/-- Normalization moves bits between the exponent and mantissa. -/
def shift (a : Word) (k : ℤ) : Word := ⟨a.mant / 2^k, a.exp+k⟩

theorem shift_preserves (a : Word) (k : ℤ) : (shift a k).value = a.value := by
  simp only [shift, Word.value, zpow_add₀ (by norm_num : (2:ℚ) ≠ 0)]
  rw [mul_comm ((2:ℚ)^a.exp), ← mul_assoc, div_mul_cancel₀ _ (by positivity)]

theorem reduced_gt (a b : Word) (k : ℤ) (ha : (shift a k).canonical) (hb : b.canonical) :
    gt (shift a k) b = true ↔ b.value < a.value := by
  rw [ordered ha hb, shift_preserves]

/-- Real-axis specialization of add_mutable and multiply_mutable.
The alignment gaps here are at most three. Adding the imaginary zero
does not change the real square's stored exponent. -/
def add (a b : Word) : Word :=
  let e := max a.exp b.exp
  ⟨a.mant * 2^(a.exp-e) + b.mant * 2^(b.exp-e), e⟩

def sq (a : Word) : Word := ⟨a.mant * a.mant, a.exp + a.exp⟩
def param : Word := ⟨3/2, 0⟩
def limit : Word := ⟨1, 8⟩
def z2 : Word := ⟨15/8, 1⟩
def z3 : Word := ⟨249/128, 3⟩
def z4 : Word := ⟨62385/32768, 7⟩
def size (z : Word) := sq (add z param)

def check (z : Word) (d : ℚ) (normalizeBy : ℤ) :=
  Trace.decideStep (decide (z.value < 2 * (1/16) * d))
    (gt (shift (size z) normalizeBy) limit) true

/-- Radius 1/16 prevents the near-return branch from masking the witness.
The derivative values are propagated from d₁ = 1. -/
theorem missed_escape :
    z2.value = param.value^2 + param.value ∧ z3.value = z2.value^2 + param.value ∧
    (4:ℚ) = 2 * param.value * 1 + 1 ∧ (31:ℚ) = 2 * z2.value * 4 + 1 ∧
    check param 1 0 = .advance ∧ check z2 4 0 = .advance ∧
    (size z3).exp = 6 ∧ (size z3).value = 74529/256 ∧
    limit.value < (size z3).value ∧ gt (size z3) limit = false ∧
    check z3 31 0 = .advance ∧ check z3 31 2 = .escape := by
  decide +kernel

theorem missed_prefix :
    let checks := fun k n => if n = 1 then check param 1 0 else
      if n = 2 then check z2 4 0 else check z3 31 k
    Trace.runFrom (checks 0) 3 1 = ⟨3,3,.limit⟩ ∧
    Trace.runFrom (checks 2) 3 1 = ⟨2,3,.escape⟩ := by
  decide +kernel

/-- The first unequal publication length occurs on the fourth attempt.
The earlier three samples are identical. -/
theorem extra_sample :
    let checks := fun k n => if n = 1 then check param 1 0 else
      if n = 2 then check z2 4 0 else if n = 3 then check z3 31 k else check z4 (7727/8) 0
    z4.value = z3.value^2 + param.value ∧ (7727/8:ℚ) = 2 * z3.value * 31 + 1 ∧
    Trace.runFrom (checks 0) 4 1 = ⟨3,4,.escape⟩ ∧
    Trace.runFrom (checks 2) 4 1 = ⟨2,3,.escape⟩ ∧
    gt limit limit = false := by decide +kernel

/-- The bit rebias of a positive normal mantissa removes its binade.
Zero in the squared sum is represented with the HDR zero sentinel. -/
def normalize (w : Word) : Word :=
  if w.mant = 0 then ⟨0,-268435456⟩ else shift w (Int.log 2 w.mant)

theorem normalize_positive (w : Word) (h : 0 < w.mant) :
    (normalize w).canonical ∧ (normalize w).value = w.value := by
  rw [normalize, ite_eq_right h.ne']
  refine ⟨?_, shift_preserves ..⟩
  have lo := Int.zpow_log_le_self (by decide : 1 < 2) h
  have hi := Int.lt_zpow_succ_log_self (by decide : 1 < 2) w.mant
  norm_num only [Nat.cast_ofNat] at lo hi
  rw [zpow_add₀ (by norm_num : (2:ℚ) ≠ 0), zpow_one, mul_comm] at hi
  exact ⟨(one_le_div (by positivity)).2 lo, (div_lt_iff₀ (by positivity)).2 hi⟩

/-- Strict comparison of the completed, possibly rounded shadow norm.
The zero case uses the sentinel and equality remains a continuation. -/
theorem escape_iff (w : Word) (h : 0 ≤ w.mant) :
    gt (normalize w) limit = true ↔ 256 < w.value := by
  rcases h.eq_or_lt with z | pos
  · simp [normalize, ← z, gt, limit, Word.value]
  obtain ⟨hc,hv⟩ := normalize_positive w pos
  rw [ordered hc (show limit.canonical by norm_num [limit,Word.canonical]), hv]
  norm_num [Word.value,limit]

def corrected (z : Word) (d : ℚ) :=
  Trace.decideStep (decide (z.value < 2 * (1/16) * d))
    (gt (normalize (size z)) limit) true

theorem first_escape :
    let checks := fun n => if n = 1 then corrected param 1 else
      if n = 2 then corrected z2 4 else corrected z3 31
    Trace.runFrom checks 4 1 = ⟨2,3,.escape⟩ ∧
    gt (normalize ⟨4,6⟩) limit = false ∧ gt (normalize ⟨0,0⟩) limit = false := by
  decide +kernel

/-- Exact dyadic shadow instructions for the short fixture. Zero bypasses
alignment so that the sentinel exponent never becomes a shift count.
The nonzero addends used by this fixture are inside the HDR cutoff. -/
def negative (a : Word) : Word := ⟨-a.mant,a.exp⟩

def reduce (a : Word) : Word :=
  if a.mant < 0 then negative (normalize (negative a)) else normalize a

def sum (a b : Word) : Word :=
  if a.mant = 0 then b else if b.mant = 0 then a else add a b

def product (a b : Word) : Word := ⟨a.mant*b.mant,a.exp+b.exp⟩

def machine : Trace.ShadowArithmetic Word :=
  ⟨sum, fun a b => sum a (negative b), product, fun w => ⟨|w.mant|,w.exp⟩,
    reduce, fun x y => if gt x y then x else y, fun x y => gt y x, gt,
    ⟨1,0⟩,⟨1,1⟩,limit⟩

theorem machine_escape (z c : Word × Word) :
    let x := sum (reduce z.1) c.1
    let y := sum (reduce z.2) c.2
    Trace.escapeCheck machine z c = true ↔ 256 < (sum (sq x) (sq y)).value := by
  intro x y
  have h : 0 ≤ (sum (sq x) (sq y)).mant := by
    have a : 0 ≤ (sq x).mant := mul_self_nonneg _
    have b : 0 ≤ (sq y).mant := mul_self_nonneg _
    unfold sum
    split
    · exact b
    split
    · exact a
    unfold add
    dsimp
    positivity
  change gt (reduce (sum (sq x) (sq y))) limit = true ↔ _
  rw [reduce,ite_eq_right (not_lt.mpr h),escape_iff _ h]

def realPair (x : Word) : Word × Word := (x,⟨0,-268435456⟩)

def stage (z : Word) (d : Word × Word) :=
  Trace.shadowStep machine ⟨1,-4⟩ (realPair z) d (realPair param) true

/-- Check the complete shadow decisions, passing the actual derivative
state across the two updates and the chunk boundary. -/
theorem split_escape :
    let a := stage param (realPair ⟨1,0⟩)
    let b := stage z2 a.2
    let c := stage z3 b.2
    let checks := fun i => if i = 1 then a.1 else if i = 2 then b.1 else c.1
    Trace.runFrom checks 2 1 = ⟨2,2,.limit⟩ ∧
    Trace.runFrom checks 4 3 = ⟨0,1,.escape⟩ ∧
    Trace.runFrom checks 4 1 = ⟨2,3,.escape⟩ ∧
    (reduce a.2.1).value = 4 ∧ (reduce b.2.1).value = 31 ∧ (reduce c.2.1).value = 7727/8 := by
  decide +kernel

end FractalSharkProofs.ReferenceOrbit.GPU.ShadowComparison
