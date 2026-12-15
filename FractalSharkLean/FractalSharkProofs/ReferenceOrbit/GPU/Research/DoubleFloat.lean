module
public import FractalSharkProofs.DirectPrecision.Format
public import FractalSharkProofs.ReferenceOrbit.GPU.Research.Attribution
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.NormNum

@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.GPU.Research.DoubleFloat

open FractalSharkProofs.DirectPrecision

/-! Finite rational trace semantics.  All literal arithmetic inside a round
    is exact. An FMA has one result rounding. Invalid intermediates return
    none. The reciprocal in division is an explicit input to accommodate
    fast-math hardware implementations. Signed zeros belong to the raw LA
    key, and are never compared via this value semantics. -/
def single : Format := ⟨8,24⟩
def double : Format := ⟨11,53⟩

structure Pair where
  hi : ℚ
  lo : ℚ
  deriving Inhabited, BEq, DecidableEq, Repr

def value (a : Pair) := a.hi + a.lo
def flush (ftz : Bool) (x : ℚ) := if ftz && decide (|x| < 1/2^126) then 0 else x
def rn (ftz : Bool) (x : ℚ) := (single.checked x).map (flush ftz)
def plus (f : Bool) (a b : ℚ) := rn f (flush f a + flush f b)
def times (f : Bool) (a b : ℚ) := rn f (flush f a * flush f b)
def fma (f : Bool) (a b c : ℚ) := rn f (flush f a * flush f b + flush f c)

def renorm (f : Bool) (a b : ℚ) : Option Pair := do
  let e ← plus f a b
  return ⟨e,← plus f (← plus f a (-e)) b⟩

def sum2 (f : Bool) (a b : ℚ) : Option Pair := do
  let h ← plus f a b
  let d ← plus f h (-a)
  let v ← plus f h (-d)
  let u ← plus f b (-d)
  let w ← plus f a (-v)
  return ⟨h,← plus f u w⟩

def convert (x : ℚ) : Option Pair := do
  let d ← double.checked x
  let a ← single.checked d
  let b ← single.checked (← double.checked (d-a))
  sum2 false a b

def negate (x : Pair) : Pair := ⟨-x.hi,-x.lo⟩

def add (f : Bool) (a b : Pair) : Option Pair := do
  let t ← sum2 f a.hi b.hi
  let u ← sum2 f a.lo b.lo
  let v ← renorm f t.hi (← plus f t.lo u.hi)
  renorm f v.hi (← plus f v.lo u.lo)

def sub (f : Bool) (a b : Pair) := add f a (negate b)

def mul (f : Bool) (a b : Pair) : Option Pair := do
  let h ← times f a.hi b.hi
  let t ← fma f a.hi b.hi (-h)
  let t ← fma f a.lo b.lo t
  let t ← fma f a.hi b.lo t
  renorm f h (← fma f a.lo b.hi t)

/-- The square routine rounds the single cross product before doubling. -/
def square (f : Bool) (a : Pair) : Option Pair := do
  let h ← times f a.hi a.hi
  let t ← fma f a.hi a.hi (-h)
  let t ← fma f a.lo a.lo t
  renorm f h (← fma f 2 (← times f a.hi a.lo) t)

def quotient (f : Bool) (a b : Pair) (r : ℚ) : Option Pair := do
  guard (flush f b.hi != 0)
  let t ← times f a.hi r
  let h ← fma f r (← fma f b.hi (-t) a.hi) t
  let t ← plus f a.lo (← fma f b.hi (-h) a.hi)
  let t ← fma f b.lo (-h) t
  let e ← times f r t
  renorm f h (← fma f r (← fma f b.hi (-e) t) e)

/-- Error in converting a common binary64 anchor to the two-word format.
    The second round only sees the first residual. The bound assumes exact subtraction
    of the rounded head and exact renormalization. -/
theorem convert_bound (x d a b : ℚ) (p : Pair)
    (hd : double.checked x = some d) (ha : single.checked d = some a)
    (hb : single.checked (d-a) = some b) (exactSum : value p = a+b) :
    |value p - x| ≤ double.error |x| + single.error (single.error |d|) := by
  have bound (f : Format) (y z cap : ℚ) (h : f.checked y = some z) (u : |y| ≤ cap) :
      |z-y| ≤ f.error cap := by
    simp only [Format.checked] at h
    split at h
    · cases h
      exact f.round_error u
    · contradiction
  have first := bound double x d _ hd le_rfl
  have cut := bound single d a _ ha le_rfl
  rw [abs_sub_comm] at cut
  have last := bound single (d-a) b _ hb cut
  rw [exactSum,show a+b-x = d-x + (b-(d-a)) by ring]
  exact (abs_add_le ..).trans (add_le_add first last)

def less (a b : Pair) : Bool :=
  decide (a.hi < b.hi ∨ (a.hi = b.hi ∧ a.lo < b.lo))
def le (a b : Pair) := less a b || decide (a.hi = b.hi ∧ a.lo = b.lo)

theorem le_iff (a b : Pair) : le a b = true ↔
    a.hi < b.hi ∨ (a.hi = b.hi ∧ a.lo ≤ b.lo) := by
  simp only [le,less,Bool.or_eq_true,decide_eq_true_eq]
  rw [le_iff_lt_or_eq]
  tauto

/-- For separated heads this is exactly the comparison of the decoded
    values. Adjacent overlapping intervals require an explicit tie test. -/
theorem separated (a b : Pair) (h : a.hi = b.hi ∨ |a.lo|+|b.lo| < |a.hi-b.hi|) :
    le a b = true ↔ value a ≤ value b := by
  rw [le_iff]
  unfold value
  rcases h with e|h
  · simp [e]
  have u := le_abs_self a.lo
  have v := le_abs_self b.lo
  have w := neg_le_abs a.lo
  have t := neg_le_abs b.lo
  rcases le_total a.hi b.hi with m|m
  · rw [abs_of_nonpos (sub_nonpos.mpr m)] at h
    exact iff_of_true (Or.inl (by linarith)) (by linarith)
  · rw [abs_of_nonneg (sub_nonneg.mpr m)] at h
    exact iff_of_false (by rintro (l|⟨l,_⟩) <;> linarith) (by linarith)

theorem bailout :
    let a : Pair := ⟨1,0⟩
    let b : Pair := ⟨256,0⟩
    less a b = true ∧ (!less a b) = false ∧ le a b = true ∧ le b b = true ∧
    le ⟨256,1/2^20⟩ b = false ∧ le ⟨256,-1/2^20⟩ b = true := by decide +kernel

-- The exact signed error of every rounded multiply is the sum of the
-- residual FMA errors and the final renormalization error. No assumption
-- of 48 or 53 available result bits is made.
theorem product_error (a b out : Pair) (h t u v w : ℚ) :
    value out - value a * value b =
      (t-(a.hi*b.hi-h)) + (u-(a.lo*b.lo+t)) + (v-(a.hi*b.lo+u)) +
      (w-(a.lo*b.hi+v)) + (value out-(h+w)) := by unfold value; ring

theorem correction (a b q : Pair) (hb : value b ≠ 0) :
    |value q - value a / value b| =
      |value q*value b - value a| / |value b| := by
  rw [← abs_div]; field_simp

theorem exponent_rescale (m x : ℚ) (e : ℤ) (δ : ℚ) (h : |m-x| ≤ δ) :
    |m*pow2 e-x*pow2 e| ≤ δ*pow2 e := by
  rw [← sub_mul,abs_mul,abs_of_pos (pow2_pos _)]
  exact mul_le_mul_of_nonneg_right h (pow2_pos _).le

-- 1 + 2^-25 + 2^-50 is a double. The low part of its 2x32
-- conversion drops a quarter of a binary32 spacing at 2^-25.
set_option maxHeartbeats 3000000 in
def edge : ℚ := 1+1/2^25+1/2^50
set_option maxHeartbeats 3000000 in
theorem edge_loss :
    double.checked edge = some edge ∧ single.checked edge = some 1 ∧
    convert edge = some ⟨1,1/2^25⟩ ∧
    |value ⟨1,1/2^25⟩-edge| = 1/2^50 := by decide +kernel

end FractalSharkProofs.ReferenceOrbit.GPU.Research.DoubleFloat
