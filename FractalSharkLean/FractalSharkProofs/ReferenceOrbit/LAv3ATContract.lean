module

public import FractalSharkProofs.ReferenceOrbit.LAv3ATSplit
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-! End-to-end value contract for finite binary64 source mantissas.
Overflow is an explicit failure. HDR multiplication by a common power
of two preserves the best-pair comparison and rescales its bound. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.ATGrid
open DirectPrecision GPU.Research.DoubleFloat

def head (x : ℚ) := single.round x
def tail (x : ℚ) := single.round (x-head x)
def pair (x : ℚ) := normalized (head x) (tail x)
def Fits (x : ℚ) : Prop :=
  |head x| ≤ single.largest ∧ |(pair x).hi| ≤ single.largest

theorem value_pair (x : ℚ) : value (pair x) = head x + tail x := normalized_value ..

theorem hdr_fits {x : ℚ} (h : |x| ≤ 2) : Fits x := by
  have ap : |head x| ≤ 3 :=
    (single.round_abs_le h).trans (by decide +kernel)
  have sep : 4*|tail x| ≤ |head x| := separated x
  have ag : |head x+tail x| ≤ 15/4 := by linarith [abs_add_le (head x) (tail x)]
  exact ⟨ap.trans (by decide +kernel),(single.round_abs_le ag).trans (by decide +kernel)⟩

theorem total {x : ℚ} (hx : Word double x) (dx : |x| ≤ double.largest)
    (fit : Fits x) :
    convert x = some (pair x) ∧
    sum2 false (pair x).hi (pair x).lo = some (pair x) := by
  have h := checked_fixed hx dx
  have a : single.checked x = some (head x) := by
    unfold head
    simp [Format.checked,show |single.round x| ≤ single.largest from fit.1]
  have d : double.checked (x-head x) = some (x-head x) := by
    apply checked_fixed (subtraction hx)
    rw [abs_sub_comm]; exact (zero_bound single x).trans dx
  have sep : 4*|tail x| ≤ |head x| := separated x
  have b : single.checked (x-head x) = some (tail x) := by
    have hb : |single.round (x-head x)| ≤ single.largest := by
      change |tail x| ≤ _
      linarith [fit.1,abs_nonneg (tail x)]
    simp [Format.checked,hb,tail]
  have eq := renormalize (a := head x) (b := tail x) (word _ (by decide) _)
    (word _ (by decide) _) sep fit.1 fit.2
  refine ⟨?_,eq.2⟩
  simp only [convert,h,a,d,b,bind,Option.bind,eq.1]
  rfl

theorem best {x u v : ℚ} (wu : Word single u) (wv : Word single v) (e : ℤ) :
    |value (pair x)*pow2 e-x*pow2 e| ≤ |(u+v)*pow2 e-x*pow2 e| := by
  rw [← sub_mul,← sub_mul,abs_mul,abs_mul,value_pair]
  exact mul_le_mul_of_nonneg_right (optimal (by decide) wu wv) (abs_nonneg _)

theorem bound (x : ℚ) (e : ℤ) :
    |value (pair x)*pow2 e-x*pow2 e| ≤ radius x * pow2 e := by
  apply exponent_rescale
  rw [value_pair]
  exact sharp x

theorem rejected {x : ℚ} (hx : Word double x) (dx : |x| ≤ double.largest)
    (no : ¬ Fits x) : convert x = none := by
  have h := checked_fixed hx dx
  by_cases ha : |head x| ≤ single.largest
  · have a : single.checked x = some (head x) := by simp [Format.checked,head] at ha ⊢; exact ha
    have d : double.checked (x-head x) = some (x-head x) := by
      apply checked_fixed (subtraction hx)
      rw [abs_sub_comm]; exact (zero_bound single x).trans dx
    have bad : ¬ |single.round (head x + tail x)| ≤ single.largest :=
      fun hf => no ⟨ha,hf⟩
    have e : plus false (head x) (tail x) = none := by
      simp [plus,rn,flush,Format.checked,bad]
    by_cases hb : |single.round (x-head x)| ≤ single.largest
    · have b : single.checked (x-head x) = some (tail x) := by simp [Format.checked,hb,tail]
      simp only [convert,h,a,d,b,bind,Option.bind,sum2,e]
    · have b : single.checked (x-head x) = none := by simp [Format.checked,hb]
      simp only [convert,h,a,d,b,bind,Option.bind]
  · have a : single.checked x = none := by
      unfold head at ha
      simp [Format.checked,ha]
    simp only [convert,h,a,bind,Option.bind]

-- The input is a finite binary64, already rounded by its producer.
-- From the actual checked trace alone obtain the decoded value, a
-- repeatable copy, the bound and the comparison against any two words.
theorem constructor_result {x : ℚ} {p : Pair} (input : double.checked x = some x)
    (out : convert x = some p) (e : ℤ) :
    value p = head x + tail x ∧ sum2 false p.hi p.lo = some p ∧
    |value p*pow2 e-x*pow2 e| ≤ radius x*pow2 e ∧
    ∀ u v, Word single u → Word single v →
      |value p*pow2 e-x*pow2 e| ≤ |(u+v)*pow2 e-x*pow2 e| := by
  unfold Format.checked at input
  dsimp only at input
  split at input
  · next h =>
    have eq := Option.some.inj input
    rw [eq] at h
    have w : Word double x := eq ▸ word double (by decide) x
    by_cases fit : Fits x
    · obtain ⟨got,again⟩ := total w h fit
      rw [got] at out
      cases out
      exact ⟨value_pair x,again,bound x e,fun _ _ a b => best a b e⟩
    · rw [rejected w h fit] at out
      contradiction
  · contradiction

theorem small_radius {x : ℚ} (h : |x| < 2) : radius x ≤ pow2 (-49) := by
  have e : Int.log 2 |x| < 1 := by
    by_cases nz : x = 0
    · simp [nz]
    apply (Int.lt_zpow_iff_log_lt (by decide : 1 < 2) (abs_pos.mpr nz)).mp
    simpa using h
  apply zpow_le_zpow_right₀ (by norm_num : (1:ℚ) ≤ 2)
  unfold bin
  rw [show single.emin = -126 from rfl]
  omega

-- The smaller component of an HDR complex mantissa can be subnormal.
-- Use the leading component as denominator instead of asserting an
-- eight-double-ulp guarantee on the small coordinate in isolation.
theorem shared {x y : ℚ} (lo : 1 ≤ max |x| |y|) (hi : max |x| |y| < 2) (e : ℤ) :
    max |value (pair x)*pow2 e-x*pow2 e| |value (pair y)*pow2 e-y*pow2 e| ≤
      pow2 (-49) * max |x| |y| * pow2 e := by
  have top := le_mul_of_one_le_right (pow2_pos (-49)).le lo
  apply max_le
  · exact (bound x e).trans (mul_le_mul_of_nonneg_right
      ((small_radius (max_lt_iff.mp hi).1).trans top) (pow2_pos _).le)
  · exact (bound y e).trans (mul_le_mul_of_nonneg_right
      ((small_radius (max_lt_iff.mp hi).2).trans top) (pow2_pos _).le)

-- Rounding the *original* target to a double first is a different
-- question. At most one target binary64 spacing is added to the
-- distance of any direct pair when that first rounding is nearest.
theorem through_double {x u v : ℚ} (wu : Word single u) (wv : Word single v) :
    |value (pair (double.round x))-x| ≤ |u+v-x| + double.spacing x := by
  let d := double.round x
  have h : |value (pair d)-d| ≤ |u+v-d| := by
    rw [value_pair]
    exact optimal (by decide) wu wv
  have s : |d-x| ≤ double.spacing x / 2 := half double x
  have t := abs_sub_le (u+v) x d
  rw [abs_sub_comm x d] at t
  exact (abs_sub_le (value (pair d)) d x).trans (by linarith)

-- A rounded input lands on a tail midpoint. The direct route chooses
-- the other neighboring word. The one-spacing loss is attainable.
set_option maxHeartbeats 3000000 in
theorem double_midpoint :
    let x : ℚ := 1+1/2^25+1/2^49+1/2^53
    convert x = some ⟨1,1/2^25⟩ ∧ pair x = ⟨1,1/2^25+1/2^48⟩ ∧
    |value (pair (double.round x))-x| = |value (pair x)-x|+double.spacing x := by
  decide +kernel

-- Tie in the tail. The input is an exact binary64 and the 8-ulp
-- bound is attained, so a tighter universal bound would be false.
set_option maxHeartbeats 3000000 in
theorem tight :
    let x : ℚ := 1+1/2^25+1/2^49
    double.checked x = some x ∧ convert x = some ⟨1,1/2^25⟩ ∧
    |value (pair x)-x| = 8*double.spacing x := by decide +kernel

-- Rounding the tail lands exactly between adjacent heads. The even
-- head wins the second rounding and the correction changes sign.
set_option maxHeartbeats 3000000 in
theorem carry :
    let x : ℚ := 1+1/2^24+1/2^52
    head x = 1+1/2^23 ∧ tail x = -1/2^24 ∧
    convert x = some ⟨1,1/2^24⟩ := by decide +kernel

set_option maxHeartbeats 3000000 in
theorem extremes :
    convert 0 = some ⟨0,0⟩ ∧ convert (pow2 (-150)) = some ⟨0,0⟩ ∧
    8 * double.spacing (pow2 (-150)) < pow2 (-150) ∧
    convert (pow2 (-149)) = some ⟨pow2 (-149),0⟩ ∧
    sum2 true (pow2 (-149)) 0 = some ⟨0,0⟩ ∧
    convert (pow2 128) = none := by decide +kernel

end FractalSharkProofs.ReferenceOrbit.ATGrid
