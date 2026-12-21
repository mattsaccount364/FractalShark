module
public import FractalSharkProofs.ReferenceOrbit.GPU.Research.DoubleFloat
public import FractalSharkProofs.ReferenceOrbit.CycleEvidence
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

/-! Finite binary32 pairs in the HDR scalar tail. The outer exponent is
not a binary32 field. The raw AT key below deliberately keeps the signs
of zero, even though a rational replay cannot distinguish those signs. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.LAv3.PairArithmetic
open GPU.Research.DoubleFloat FractalSharkProofs.DirectPrecision

/-- Word-level checks used by LAAccuracy_HostPairOperations. For opposite
low words the low-low term is rounded out before the last FMA. With
single-word inputs the product residual survives. These are different
rounding histories even though the two real products are close to one. -/
theorem replay_products (f : Bool) :
    sub f ⟨1,1/2^25⟩ ⟨1,-1/2^25⟩ = some ⟨1/2^24,0⟩ ∧
    mul f ⟨1,1/2^25⟩ ⟨1,-1/2^25⟩ = some ⟨1,0⟩ ∧
    mul f ⟨1+1/2^23,0⟩ ⟨1-1/2^23,0⟩ = some ⟨1,-1/2^46⟩ := by
  cases f <;> decide +kernel

def fraction : ℕ := 2^23
def sign : ℕ := 2^31

/-- Decode the unsigned significand including the subnormal case. -/
def magnitude (u : ℕ) : ℚ :=
  let f := u / fraction
  let r : ℚ := (u % fraction : ℕ)
  if f = 0 then r * pow2 (-149)
  else (1 + r/fraction) * pow2 (f-127 : ℤ)

def decode (bits : ℕ) : Option ℚ := do
  let u := bits % sign
  unless bits < 2*sign && u / fraction < 255 do failure
  return if bits < sign then magnitude u else -magnitude u

/-- CUDA emits the subnormal 2^(-127) itself for the largest head.
The multiply in ScaleTail has no FTZ modifier, even under fast math. -/
def scaleBits (field : ℕ) :=
  if field = 254 then 2^22 else (254-field)*fraction

theorem scale (field : ℕ) (lo : 1 ≤ field) (hi : field ≤ 254) :
    scaleBits field < 255*fraction ∧ magnitude (scaleBits field) = pow2 (127-(field:ℤ)) := by
  have fp : 0 < fraction := by decide
  by_cases top : field = 254
  · subst field
    norm_num [scaleBits,magnitude,fraction,pow2]
  · have h : 254-field ≠ 0 := by omega
    simp only [scaleBits,ite_eq_right top,magnitude,Nat.mul_div_cancel _ fp,Nat.mul_mod_left,
      ite_eq_right h,Nat.cast_zero,zero_div,add_zero,one_mul]
    exact ⟨Nat.mul_lt_mul_of_pos_right (by omega) fp,congrArg pow2 (by omega)⟩

/-- A sign bit passes unchanged through multiplication by a positive
factor, including when round-to-nearest returns a zero significand. -/
def scaledZero (negative : Bool) (field : ℕ) : ℕ :=
  (if negative != decide (sign ≤ scaleBits field) then sign else 0)

theorem zero_sign (b : Bool) (f : ℕ) (lo : 1 ≤ f) (hi : f ≤ 254) :
    scaledZero b f = if b then sign else 0 := by
  have small : scaleBits f < sign := (scale f lo hi).1.trans (by decide)
  simp [scaledZero,not_le.mpr small]

set_option maxHeartbeats 1000000 in
/-- Replacing the biased field of a zero tail with 120 would add
2^(-7) to the normalized mantissa of a head of size 2^(-120). -/
theorem zero_witness :
    magnitude (7*fraction) = pow2 (-120) ∧
    magnitude (120*fraction) = 1/128 ∧
    single.checked (0*magnitude (scaleBits 7)) = some 0 := by decide +kernel

theorem rescale_error (x : Pair) (head tail : ℚ) (e k : ℤ)
    (headOk : head = x.hi*pow2 (-k))
    (tailOk : single.checked (x.lo*pow2 (-k)) = some tail) :
    |(head+tail)*pow2 (e+k) - value x * pow2 e| ≤
      single.error |x.lo*pow2 (-k)| * pow2 (e+k) := by
  have eq : pow2 (-k) * pow2 (e+k) = pow2 e := by
    rw [← pow2_add,show -k+(e+k) = e by omega]
  have err : |tail - x.lo*pow2 (-k)| ≤ single.error |x.lo*pow2 (-k)| := by
    simp only [Format.checked] at tailOk
    split at tailOk
    · cases tailOk
      exact single.round_error le_rfl
    · contradiction
  have diff : (head+tail)*pow2 (e+k) - value x * pow2 e =
      (tail - x.lo*pow2 (-k))*pow2 (e+k) := by
    rw [headOk, value, ← eq]
    ring
  rw [diff,abs_mul,abs_of_pos (pow2_pos _)]
  exact mul_le_mul_of_nonneg_right err (pow2_pos _).le

/-- Model results as values after copy normalization. Subnormal inputs to
ordinary arithmetic use the flag chosen by the caller. Exceptional results
fail the replay. Neither absolute exponent nor zoom enters a huge power. -/
structure Scalar where
  e : ℤ
  m : Pair
  deriving Inhabited, BEq, DecidableEq, Repr

def floorExp : ℤ := -(2^28)

def reduce (x : Scalar) : Option Scalar := do
  if x.m.hi = 0 then return x
  let k := Int.log 2 |x.m.hi|
  if k < -126 || k > 127 then return x
  return ⟨x.e+k,x.m.hi*pow2 (-k),← single.checked (x.m.lo*pow2 (-k))⟩

def product (f : Bool) (x y : Scalar) : Option Scalar := do
  return ⟨max floorExp (x.e+y.e),← mul f x.m y.m⟩

/-- HDRFloat::square uses an ordinary product of mantissas. Its outer
exponent is doubled without the clamp in the mutable product. -/
def squared (f : Bool) (x : Scalar) : Option Scalar := do
  return ⟨2*x.e,← mul f x.m x.m⟩

def align (f : Bool) (x : Pair) (k : ℤ) := mul f x ⟨pow2 k,0⟩

def combine (f : Bool) (x y : Scalar) : Option Scalar := do
  let k := x.e-y.e
  if 120 ≤ k then return x
  let m ← if 0 ≤ k then do
      let rhs ← align f y.m (-k)
      add f x.m rhs
    else if -120 < k then do
      let lhs ← align f x.m k
      add f lhs y.m
    else some y.m
  return ⟨if m = ⟨0,0⟩ then floorExp else max x.e y.e,m⟩

def diff (f : Bool) (x y : Scalar) := combine f x ⟨y.e,negate y.m⟩

def norm (f : Bool) (x y : Scalar) : Option Scalar := do
  reduce (← combine f (← squared f x) (← squared f y))

def before (x y : Scalar) : Bool := x.e < y.e || (x.e == y.e && less x.m y.m)

def within (n : Scalar) : Bool :=
  n.m == ⟨0,0⟩ || !before ⟨8,1,0⟩ n

structure Snapshot where
  sx : Scalar
  sy : Scalar
  nx : Scalar
  ny : Scalar
  tx : Scalar
  ty : Scalar
  total : Scalar
  delta : Scalar
  accepted : Bool
  reset : Bool
  deriving BEq, Repr

/-- `zx,zy` are the two coordinates at the cursor. `ux,uy` are the
successor loaded only after the two products in custom_perturb3. -/
def step (f terminal : Bool) (a b ox oy zx zy ux uy : Scalar) : Option Snapshot := do
  let two : Scalar := ⟨1,1,0⟩
  let sx ← combine f (← product f zx two) a
  let sy ← combine f (← product f zy two) b
  let nx ← reduce (← combine f (← diff f (← product f a sx) (← product f b sy)) ox)
  let ny ← reduce (← combine f (← combine f (← product f a sy) (← product f b sx)) oy)
  let tx ← combine f ux nx
  let ty ← combine f uy ny
  let m ← norm f tx ty
  let n ← norm f nx ny
  return ⟨sx,sy,nx,ny,tx,ty,m,n,within m,within m && (terminal || before m n)⟩

set_option maxHeartbeats 600000 in
/-- The exact equality at the bailout radius is accepted. Lexicographic
equality of the two norms does not cause an early reset. -/
theorem boundary :
    within ⟨8,1,0⟩ ∧ !within ⟨8,1,1/2^30⟩ ∧
    !before ⟨8,1,0⟩ ⟨8,1,0⟩ ∧ within ⟨9,0,0⟩ := by decide +kernel

theorem ignored (f : Bool) (x y : Scalar) (h : 120 ≤ x.e-y.e) :
    combine f x y = some x := by simp [combine,h]

theorem aligned (f : Bool) (x y : Scalar) (h : x.e-y.e ≤ -120) (hy : y.m ≠ ⟨0,0⟩) :
    combine f x y = some y := by
  have hx : x.e ≤ y.e := by omega
  simp [combine,show ¬ 120 ≤ x.e-y.e by omega,show ¬ y.e ≤ x.e by omega,
    not_lt.mpr h,hy,max_eq_right hx]

/-- Shared-exponent HDRFloatComplex after an AT return. The checkpoint
uses raw assignments for all four words. It must not pass through a
normalizing copy constructor or an HDR-to-scalar conversion. -/
structure Key where
  e : ℤ
  xh : BitVec 32
  xl : BitVec 32
  yh : BitVec 32
  yl : BitVec 32
  deriving DecidableEq

def matchesKey (x y : Key) : Bool :=
  decide (x = y) && CycleEvidence.finite (.fp32 x.xh) && CycleEvidence.finite (.fp32 x.xl) &&
  CycleEvidence.finite (.fp32 x.yh) && CycleEvidence.finite (.fp32 x.yl)

theorem sound (x y : Key) (h : matchesKey x y = true) : x = y := by
  simp only [matchesKey,Bool.and_eq_true,decide_eq_true_eq] at h
  exact h.1.1.1.1

theorem exclusions :
    let z : Key := ⟨0,0,0,0,0⟩
    let bad : Key := {z with yl := 0x7f800000}
    matchesKey z z ∧ !matchesKey z {z with e := 1} ∧
    !matchesKey z {z with xl := 1} ∧ !matchesKey z {z with yl := 0x80000000} ∧
    !matchesKey bad bad := by decide +kernel

/-- The entire resumed LA evaluation is arbitrary and may use raw words.
There is no contraction, convergence or exact-orbit premise. -/
theorem repeated {α : Type} (attempt : Key → Option Key) (initial : Key)
    (cap length : ℕ) (render : ℕ → Key → α) :
    let old := Online.plain attempt (cap/length) initial
    let new := Online.online attempt matchesKey (cap/length) 0 0 initial initial
    render (new.1*length) new.2 = render (old.1*length) old.2 :=
  Online.downstream attempt matchesKey sound cap length initial render

end FractalSharkProofs.ReferenceOrbit.LAv3.PairArithmetic
