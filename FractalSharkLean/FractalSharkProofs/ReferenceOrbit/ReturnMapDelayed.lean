module

public import FractalSharkProofs.ReferenceOrbit.ReturnMapHorizon
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.GCongr
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-! A matching window of *any* finite length does not certify continuation.

For c = -2 the critical orbit reaches 2 after two steps. Compare it with
a candidate continuation from just above 2. Both use the exact same map.
The first differing HDR binary64 publication can be prescribed in advance.
This is a counterexample to accepting a checkpoint by observed agreement.
It is not a claim that a certified trajectory passes the same gates. -/

@[expose] public section

namespace FractalSharkProofs.ReferenceOrbit.ReturnMapDelayed
noncomputable section

open SampleConversion

/-- Spacing just above 2 and a target error three quarters of that
spacing. The target avoids the nearest-even midpoint on both sides. -/
def spacing : ℝ := 1 / 2^51
def target : ℝ := 3 * spacing / 4

theorem critical (i : ℕ) : orbit (-2) (2+i) = 2 := by
  induction i with
  | zero => norm_num [orbit]
  | succ i ih =>
    rw [← Nat.add_assoc,orbit,ih]
    norm_num

/-- The larger state obeys (2+e)^2 - 2 = 2+(4+e)e. -/
def delta (seed : ℝ) : ℕ → ℝ
  | 0 => seed
  | i+1 => (4+delta seed i) * delta seed i

theorem same_map (seed : ℝ) (i : ℕ) :
    2 + delta seed (i+1) = (2+delta seed i)^2 - 2 := by
  rw [delta]
  ring

/-- The rational majorant remains sharp as the prescribed delay grows.
Using a bound of 5 instead of 4 on the factor would lose (5/4)^i. -/
theorem bracket {seed : ℝ} (pos : 0 ≤ seed) (i : ℕ)
    (small : 4^i*seed < 1) :
    4^i*seed ≤ delta seed i ∧ delta seed i ≤ (4^i*seed)/(1-4^i*seed) := by
  induction i with
  | zero =>
    simp only [pow_zero,one_mul,delta] at *
    exact ⟨le_rfl,(le_div_iff₀ (by linarith)).mpr (by nlinarith [sq_nonneg seed])⟩
  | succ i ih =>
    have expand : (4:ℝ)^(i+1)*seed = 4*(4^i*seed) := by ring
    rw [expand] at small ⊢
    have a : 0 ≤ 4^i*seed := by positivity
    obtain ⟨lo,hi⟩ := ih (by linarith)
    have b : 0 ≤ delta seed i := a.trans lo
    have d : 0 < 1-4^i*seed := by linarith
    have e : 0 < 1-4*(4^i*seed) := by linarith
    rw [delta]
    refine ⟨by nlinarith [sq_nonneg (delta seed i)],?_⟩
    refine (mul_le_mul (add_le_add_right hi 4) hi b (by positivity)).trans ?_
    generalize 4^i*seed = t at *
    field_simp
    nlinarith [sq_nonneg t, mul_nonneg a (sq_nonneg t)]

/-- The leading integer is 2^52 throughout the first spacing above 2.
The next encoded value is selected only above the midpoint. -/
theorem upper_cell {d : ℝ} (lo : 0 ≤ d) (hi : d < spacing) :
    convert .hdr64 (2+d) = some (if d ≤ spacing/2 then 2 else 2+spacing) := by
  have pos : 0 < 2+d := by linarith
  have mag : |2+d| = 2+d := abs_of_pos pos
  have power : exponent (2+d) = 2 := by
    apply exponent_of_bin <;> rw [mag] <;> norm_num [spacing] at * <;> linarith
  have unit : Format.extractionUnit .hdr64 2 = spacing := by
    norm_num [Format.extractionUnit,Format.extractionShift,Format.isHdr,spacing]
  have cell : ⌊(2+d)/spacing⌋ = (4503599627370496:ℤ) := by
    rw [Int.floor_eq_iff]
    norm_num [spacing] at *
    constructor <;> linarith
  rw [convert,ite_eq_right pos.ne',power,extract,unit]
  simp only [Format.narrows,Bool.false_eq_true,↓reduceIte,finish]
  norm_num [rounded,not_lt.mpr pos.le,mag]
  unfold nearestEven
  rw [cell]
  split_ifs <;> norm_num [spacing] at * <;> grind

def perturb (n : ℕ) : ℝ := target / 4^n

theorem terminal_scale (n : ℕ) : (4:ℝ)^n * perturb n = target := by
  unfold perturb
  field_simp

theorem identical_before {i n : ℕ} (lt : i < n) :
    convert .hdr64 (2+delta (perturb n) i) = some 2 := by
  have h : 0 ≤ perturb n := by unfold perturb target spacing; positivity
  have a := mul_le_mul_of_nonneg_right
    (pow_le_pow_right₀ (by norm_num : (1:ℝ) ≤ 4) (Nat.succ_le_of_lt lt)) h
  rw [terminal_scale,pow_succ] at a
  have small : 4^i * perturb n ≤ target / 4 := by linarith
  have one : 4^i * perturb n < 1 := small.trans_lt (by norm_num [target,spacing])
  obtain ⟨lo,hi⟩ := bracket h i one
  have pos : 0 ≤ delta (perturb n) i := le_trans (by positivity) lo
  have half : delta (perturb n) i < spacing/2 := by
    refine hi.trans_lt ((div_lt_iff₀ (by linarith)).mpr ?_)
    norm_num [target,spacing] at small ⊢
    linarith only [small]
  rw [upper_cell pos (by linarith),ite_eq_left half.le]

theorem different_at (n : ℕ) :
    convert .hdr64 (2+delta (perturb n) n) = some (2+spacing) := by
  have pos : 0 ≤ perturb n := by unfold perturb target spacing; positivity
  obtain ⟨lo,hi⟩ := bracket pos n (by rw [terminal_scale]; norm_num [target,spacing])
  rw [terminal_scale] at lo hi
  have half : spacing/2 < delta (perturb n) n :=
    lt_of_lt_of_le (by norm_num [target,spacing]) lo
  rw [upper_cell (le_trans (by norm_num [target,spacing]) lo)
    (hi.trans_lt (by norm_num [target,spacing])),ite_eq_right half.not_ge]

/-- A genuine Mandelbrot parameter, an exact suffix of its critical
orbit and a slightly mistaken seed for the same recurrence. -/
theorem arbitrary_delay (n : ℕ) :
    ∃ y : ℕ → ℝ, y 0 = 2 + target / 4^n ∧
      (∀ i, y (i+1) = y i^2 - 2) ∧
      (∀ i < n, convert .hdr64 (y i) = convert .hdr64 (orbit (-2) (2+i)).re) ∧
      convert .hdr64 (y n) ≠ convert .hdr64 (orbit (-2) (2+n)).re := by
  have fixed : convert .hdr64 2 = some 2 := by
    have h := upper_cell (d := 0) le_rfl (by norm_num [spacing])
    norm_num [spacing] at h
    exact h
  refine ⟨fun i => 2 + delta (perturb n) i,rfl,same_map _,?_,?_⟩
  · intro i lt
    rw [identical_before lt,critical]
    norm_num [fixed]
  · rw [different_at,critical]
    norm_num [fixed,spacing]

end
end FractalSharkProofs.ReferenceOrbit.ReturnMapDelayed
