module

public import FractalSharkProofs.ReferenceOrbit.HierarchicalDeviceColumns
import Mathlib.Tactic.IntervalCases
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.LinearCombination
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

/-! The derivative fitter uses the same signed column reducer as the
reference fitter. Its mixed partials require a different radix, an
extra parameter term, and a loop of possibly many tiles per warp. -/
@[expose] public section

namespace FractalSharkProofs.ReferenceOrbit.NewtonHierarchical.Device
open HierarchicalReference.DeviceFit
noncomputable section

set_option linter.concreteInstances false

/-- The rectangle of pairs of exponents contains the zero and the whole
monomial. Exclude both. Doubling a symmetric off-diagonal counts *both*
ordered products here. The linear 2H part contributes four real products. -/
def decompositions (k i : ℕ) := (i+1)*(k-i+1)-2

theorem budget {k i : ℕ} (pos : 0 < k) (deg : k ≤ 7) (slot : i ≤ k) :
    decompositions k i ≤ 18 ∧ 4 + 2*decompositions k i + 2 ≤ @productBudget .derivative := by
  have rect : (i+1)*(k-i+1) ≤ 20 := by
    have hi := slot.trans deg
    interval_cases i <;> omega
  change decompositions k i ≤ 18 ∧ 4 + 2*decompositions k i + 2 ≤ 42
  unfold decompositions
  omega

/-- Arithmetic of the triangular index used by both host and device.
The scalar base occupies a separate slot before these coefficients. -/
def start (k : ℕ) := k*(k+1)/2 - 1

theorem triangle {k i : ℕ} (pos : 0 < k) (slot : i ≤ k) (deg : k ≤ 7) :
    start k + i < start (k+1) ∧ start k + i < 35 := by
  interval_cases k <;> simp [start] <;> omega

/-- A term split into (a,j) and (k-a,i-j) has a unique symmetry
representative: lower total degree first, then lower t exponent. -/
def representative (k i a j : ℕ) : Prop :=
  2*a ≤ k ∧ i-(k-a) ≤ j ∧ j ≤ a ∧ j ≤ i ∧ (2*a = k → 2*j ≤ i)

theorem representative_exact {k i a j : ℕ} (aPos : 0 < a) (proper : a < k)
    (h : j ≤ a) (h' : j ≤ i) (h'' : i-j ≤ k-a) :
    (representative k i a j ∨ representative k i (k-a) (i-j)) ∧
    (representative k i a j ∧ representative k i (k-a) (i-j) ↔ a = k-a ∧ j = i-j) := by
  unfold representative
  omega

/-- The pure entrance series has k-1 ordered nonlinear products.
There is no parameter injection in this algebra. The same bound
covers the extra constant product in the Horner reduction. -/
theorem entrance_budget {k : ℕ} (pos : 0 < k) (deg : k ≤ 7) :
    4 + 2*decompositions k k ≤ @productBudget .entrance := by
  change 4 + 2*decompositions k k ≤ 16
  simp [decompositions]
  omega

section Grids
variable [cfg : Layout]

def Shape (k i : ℕ) : Prop :=
  cfg = .derivative ∨ (cfg = .entrance ∧ i = k)

theorem shape_budget {k i : ℕ} (pos : 0 < k) (deg : k ≤ 7) (slot : i ≤ k)
    (mode : Shape k i) : 4 + 2*decompositions k i ≤ productBudget := by
  rcases mode with rfl | ⟨rfl, rfl⟩
  · exact le_trans (Nat.le_add_right _ 2) (budget pos deg slot).2
  · exact entrance_budget pos deg

/-- Adding one to the real column at exponent zero is a product of
two one-digit real units. Make the zero imaginary part explicit, to
let the ordinary complex-column carry theorem handle the injection. -/
def impulse (v : ℤ) (h : |v| ≤ 1) : Digits where
  low := 0
  count := 1
  valueAt := fun _ => v
  length := by cases cfg <;> decide
  size := fun _ _ _ => h.trans (by cases cfg <;> decide)

theorem impulse_value (v : ℤ) (h : |v| ≤ 1) : (impulse v h).value = (v:ℝ) := by
  simp [Digits.value, impulse, show Finset.Ico (0:ℤ) 1 = {0} by ext; simp; omega]

theorem impulse_column (x y : ℤ) (hx : |x| ≤ 1) (hy : |y| ≤ 1) (p : ℤ) :
    column (impulse x hx) (impulse y hy) p = if p = 0 then x*y else 0 := by
  by_cases h : p = 0
  · subst p
    norm_num [column, overlap, impulse, show Finset.Ico (0:ℤ) 1 = {0} by ext; simp; omega]
  · have empty : overlap (impulse x hx) (impulse y hy) p = ∅ := by
      ext a
      simp [overlap, impulse]
      omega
    simp [column, show (impulse x hx).low = 0 from rfl, show (impulse y hy).low = 0 from rfl, empty, h]

def linearUnit : Columns := ⟨fun p => if p = 0 then 1 else 0,fun _ => 0⟩

theorem unit_exact : linearUnit.exact 2 1 := by
  let one : Pair := ⟨impulse 1 (by decide),impulse 0 (by decide)⟩
  have v : one.value = 1 := by apply Complex.ext <;> simp [one, Pair.value, impulse_value]
  have h : one.product one = linearUnit := by
    unfold Pair.product linearUnit
    congr 1 <;> funext p <;> simp [one, impulse_column]
  simpa only [h,v,mul_one] using one.exact one

/-- Ordered products after expansion of a doubled symmetric pair. -/
def accumulate (a : Columns) : List (Pair × Pair) → Columns
  | [] => a
  | (x,y)::xs => (accumulate a xs).add (x.product y)

def accumulated (z : ℂ) : List (Pair × Pair) → ℂ
  | [] => z
  | (x,y)::xs => accumulated z xs + x.value*y.value

theorem accumulate_exact {a : Columns} {n : ℕ} {z : ℂ} (exact : a.exact n z)
    (xs : List (Pair × Pair)) :
    (accumulate a xs).exact (n + 2*xs.length) (accumulated z xs) := by
  induction xs with
  | nil => simpa [accumulate, accumulated]
  | cons p xs ih =>
    rcases p with ⟨x,y⟩
    simp only [accumulate, accumulated, List.length_cons]
    rw [show n+2*(xs.length+1) = n+2*xs.length+2 by omega]
    exact Columns.sum ih (x.exact y)

def updated (h t : Pair) (xs : List (Pair × Pair)) (inject : Bool) :=
  let c := accumulate (h.product t).twice xs
  if inject then c.add linearUnit else c

def target (h t : Pair) (xs : List (Pair × Pair)) (inject : Bool) :=
  accumulated (2*(h.value*t.value)) xs + if inject then 1 else 0

/-- Includes the optional +b, all cross products, signed-column
overflow safety, the two discarded guard columns, and the top digit. -/
theorem row {k i : ℕ} (pos : 0 < k) (deg : k ≤ 7) (slot : i ≤ k)
    (mode : Shape k i) (h t : Pair) (xs : List (Pair × Pair)) (cost : xs.length ≤ decompositions k i)
    (inject : Bool) (mixed : inject = true → cfg = .derivative) (e : ℤ) (n : ℕ)
    (size : ‖target h t xs inject‖ ≤ (2:ℝ)^(e+1)) :
    let c := updated h t xs inject
    let off := top e - (↑(n+1):ℤ)
    (∀ p, |c.re p| < limit ∧ |c.im p| < limit) ∧
    ‖target h t xs inject - c.digits off n‖ ≤ 8*base^off := by
  have h₁ := accumulate_exact (Columns.double (h.exact t)) xs
  have h₂ := shape_budget pos deg slot mode
  have h₃ : ∃ l, l ≤ productBudget ∧ (updated h t xs inject).exact l (target h t xs inject) := by
    cases inject
    · exact ⟨4 + 2*xs.length,by omega,by simpa [updated, target] using h₁⟩
    · have price : 4 + 2*decompositions k i + 2 ≤ @productBudget cfg := by
        rw [mixed rfl]
        exact (budget pos deg slot).2
      exact ⟨4 + 2*xs.length + 2,by omega,by simpa [updated, target] using Columns.sum h₁ unit_exact⟩
  obtain ⟨l,le,cert⟩ := h₃
  exact ⟨fun p => ⟨cert.1.safe le p,cert.2.safe le p⟩,(Columns.fold cert le e n size).some.bound⟩

end Grids

/-- CUDA computes the quotient without a floating reciprocal. The
ceil reciprocal in the launch arguments is exact for all valid work
indices, including a partially occupied final group of warps. -/
theorem quotient {w t : ℕ} (ht : 0 < t) (shape : (t ≤ 19 ∧ w < 35*t) ∨ (t ≤ 122 ∧ w < 7*t)) :
    w * ((131072+t-1)/t) / 131072 = w/t := by
  let r := (131072+t-1)/t
  have below : r*t ≤ 131072+t-1 := Nat.div_mul_le_self _ _
  have above : 131072+t-1 < (r+1)*t := by
    apply (Nat.div_lt_iff_lt_mul ht).mp
    exact Nat.lt_succ_self r
  have lower : 131072 ≤ r*t := by rw [add_mul,one_mul] at above; omega
  have excess : w*t < 131072 := by
    rcases shape with ⟨tiles,small⟩|⟨tiles,small⟩
    · have h := Nat.mul_le_mul (show w ≤ 664 by omega) tiles
      omega
    · have h := Nat.mul_le_mul (show w ≤ 853 by omega) tiles
      omega
  have head : w < (w/t+1)*t := (Nat.div_lt_iff_lt_mul ht).mp (Nat.lt_succ_self _)
  have h₁ : w/t ≤ w*r/131072 := by
    apply (Nat.le_div_iff_mul_le (by decide : 0 < 131072)).mpr
    calc
      _ ≤ w/t*(r*t) := Nat.mul_le_mul_left _ lower
      _ = w/t*t*r := by ring
      _ ≤ w*r := Nat.mul_le_mul_right _ (Nat.div_mul_le_self w t)
  have h₂ : w*r/131072 < w/t+1 := by
    apply (Nat.div_lt_iff_lt_mul (by decide : 0 < 131072)).mpr
    apply lt_of_mul_lt_mul_right _ (Nat.zero_le t)
    calc
      w*r*t = w*(r*t) := by ring
      _ ≤ w*(131072+t) := Nat.mul_le_mul_left _ (by omega)
      _ < (w+1)*131072 := by rw [mul_add,add_mul,one_mul]; omega
      _ ≤ (w/t+1)*t*131072 := Nat.mul_le_mul_right _ head
      _ = (w/t+1)*131072*t := by ring
  change w*r/131072 = w/t
  omega

/-- The launch accepts at most 79,872 entrance bits. Even when the
final digit and warp tile are partial, every quotient fits the proved
shape. The pure series has no parameter injection. -/
theorem entrance_launch {bits degree w : ℕ} (positive : 0 < bits)
    (width : bits ≤ 79872) (deg : degree ≤ 7)
    (work : w < degree * (((bits+21)/22+29)/30)) :
    (bits+21)/22 ≤ @capacityDigits .entrance ∧
      9 * @productBudget .entrance * @capacityDigits .entrance < 2^19 ∧
      (let tiles := ((bits+21)/22+29)/30
       w * ((131072+tiles-1)/tiles) / 131072 = w/tiles) := by
  refine ⟨?_, by decide, ?_⟩
  · change (bits+21)/22 ≤ 3631
    omega
  · let t := ((bits+21)/22+29)/30
    have pos : 0 < t := by unfold t; omega
    have upper : t ≤ 122 := by unfold t; omega
    exact quotient pos (.inr ⟨upper, work.trans_le (Nat.mul_le_mul_right t deg)⟩)

/-- Even the product before the shift fits the signed work-index type.
Use the largest triangle with the widest scalar tile count as an envelope. -/
theorem reciprocal_fits {w t : ℕ} (ht : 0 < t) (tiles : t ≤ 122) (work : w < 35*t) :
    w * ((131072+t-1)/t) < 2^31 := by
  have small : (131072+t-1)/t ≤ 131072 := by
    apply Nat.le_of_lt_succ
    rw [Nat.div_lt_iff_lt_mul ht]
    omega
  have maxWork : w ≤ 35*122 := by omega
  exact lt_of_le_of_lt (Nat.mul_le_mul maxWork small) (by decide)

theorem writer {stride width i : ℕ} (digit : i < width) (fits : width ≤ stride)
    (cap : stride ≤ 3631) :
    i/30 < (stride+29)/30 ∧ (stride+29)/30 ≤ 122 ∧ (stride ≤ 559 → (stride+29)/30 ≤ 19) ∧
    ∀ t lane : ℕ, 2 ≤ lane → lane < 32 → 30*t+lane = i+2 →
      t = i/30 ∧ lane = i%30+2 := by
  refine ⟨by omega,by omega,by omega,?_⟩
  intro t lane a b h
  omega

/-- Base slot 0 is followed by the coefficients, alternating between two
banks in shared or global storage. Barriers implement row publication. -/
def address (stride terms row slot d : ℕ) :=
  ((row%2)*(terms+1)+slot)*stride+d

theorem disjoint {stride terms row slot d row' slot' d' : ℕ}
    (x : slot ≤ terms) (y : slot' ≤ terms) (u : d < stride) (v : d' < stride)
    (same : address stride terms row slot d = address stride terms row' slot' d') :
    row%2 = row'%2 ∧ slot = slot' ∧ d = d' := by
  unfold address at same
  have sep : row%2*(terms+1)+slot = row'%2*(terms+1)+slot' := by
    have cancel {p q : ℕ} (h : p*stride+d = q*stride+d') : p = q := by
      rcases lt_trichotomy p q with a|a|a
      · have t := Nat.mul_le_mul_right stride (show p+1 ≤ q from a)
        rw [add_mul, one_mul] at t
        omega
      · exact a
      · have t := Nat.mul_le_mul_right stride (show q+1 ≤ p from a)
        rw [add_mul, one_mul] at t
        omega
    exact cancel same
  have last : d = d' := by rw [sep] at same; omega
  have casesL : row%2 = 0 ∨ row%2 = 1 := by omega
  have casesR : row'%2 = 0 ∨ row'%2 = 1 := by omega
  rcases casesL with a|a <;> rcases casesR with b|b <;>
    simp [a,b] at sep ⊢ <;> omega

variable [cfg : Layout]

/-- UnpackFeatureFit carries once from low to high. A negative total
is unpacked a second time, negating the source digits. A host limb
packs the normalized low bits, without shifting any older limbs. -/
def carry (x : ℕ → ℤ) (sign : ℤ) : ℕ → ℤ
  | 0 => 0
  | i+1 => (sign * x i + carry x sign i) / radix

def digit (x : ℕ → ℤ) (sign : ℤ) (i : ℕ) :=
  (sign * x i + carry x sign i) % radix

theorem normalize (x : ℕ → ℤ) (sign : ℤ) (n : ℕ) :
    sign * words x n = words (digit x sign) n + radix^n * carry x sign n ∧
    0 ≤ words (digit x sign) n ∧ words (digit x sign) n < radix^n := by
  induction n with
  | zero => simp [words,carry]
  | succ n ih =>
    have h : digit x sign n + radix * carry x sign (n+1) =
        sign * x n + carry x sign n := Int.emod_add_mul_ediv _ _
    have hi : digit x sign n < radix := Int.emod_lt_of_pos _ radix_pos
    have lo : 0 ≤ digit x sign n := Int.emod_nonneg _ (ne_of_gt radix_pos)
    have pos := pow_pos radix_pos n
    rw [words_step,words_step,pow_succ]
    refine ⟨?_, add_nonneg ih.2.1 (mul_nonneg pos.le lo), ?_⟩
    · rw [mul_add,ih.1]
      linear_combination -radix^n * h
    · have last := mul_le_mul_of_nonneg_left (Int.add_one_le_of_lt hi) pos.le
      rw [mul_add, mul_one] at last
      omega

def unpack (x : ℕ → ℤ) (n : ℕ) :=
  if carry x 1 n = 0 then words (digit x 1) n else -words (digit x (-1)) n

theorem sign_magnitude (x : ℕ → ℤ) (n : ℕ) (fits : |words x n| < radix^n) :
    unpack x n = words x n ∧
    (carry x 1 n = 0 ∨ (carry x 1 n = -1 ∧ carry x (-1) n = 0)) := by
  have a := normalize x 1 n
  have b := normalize x (-1) n
  have pos := pow_pos radix_pos n
  have bound := abs_lt.mp fits
  simp only [one_mul,neg_one_mul] at a b
  have high (v : ℤ) (h : 0 < v) : radix^n ≤ radix^n*v :=
    (mul_one _).symm.le.trans (mul_le_mul_of_nonneg_left h pos.le)
  have low (v : ℤ) (h : v < 0) : radix^n*v ≤ -(radix^n) := by
    simpa using mul_le_mul_of_nonneg_left (show v ≤ -1 by omega) pos.le
  unfold unpack
  split
  next eq =>
    rw [eq, mul_zero, add_zero] at a
    exact ⟨a.1.symm, Or.inl eq⟩
  next ne =>
    have neg : carry x 1 n < 0 := by
      by_contra! h
      have := high (carry x 1 n) (by omega)
      omega
    have below := low _ neg
    have head : carry x 1 n = -1 := by
      by_contra h
      have bad := low (carry x 1 n + 1) (by omega)
      rw [mul_add, mul_one] at bad
      omega
    have ok : carry x (-1) n = 0 := by
      rcases lt_trichotomy (carry x (-1) n) 0 with h | h | h
      · have := low _ h
        omega
      · exact h
      · have := high _ h
        omega
    rw [ok, mul_zero, add_zero] at b
    exact ⟨by omega, Or.inr ⟨head,ok⟩⟩

def centered (c : ℕ → ℤ) (n i : ℕ) :=
  if i = n then center (fold c i) else fold c i

theorem unpack_folds {c : ℕ → ℤ} (safe : ∀ i, |c i| < limit) (n : ℕ) :
    unpack (centered c n) (n+1) = represented c n := by
  have before (i : ℕ) (hi : i ≤ n) : words (centered c n) i = words (fold c) i := by
    induction i with
    | zero => rfl
    | succ i ih =>
      rw [words_step, words_step,ih (by omega)]
      simp [centered, show i ≠ n by omega]
  have eq : words (centered c n) (n+1) = represented c n := by
    rw [words_step,before n le_rfl]
    simp only [centered,↓reduceIte,represented]
  rw [← eq]
  apply (sign_magnitude _ _ ?_).1
  rw [eq]
  have := represented_small safe n
  have pos := pow_pos radix_pos (n+1)
  omega

theorem unpack_error {x : ℝ} (w : Window x) :
    |x - (unpack (centered w.c w.n) (w.n+1) : ℝ)| ≤ 3 := by
  rw [unpack_folds w.safe]
  exact w.error

end
end FractalSharkProofs.ReferenceOrbit.NewtonHierarchical.Device
