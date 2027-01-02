module

public import FractalSharkProofs.ReferenceOrbit.HierarchicalReferenceRounding
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

/-! Integer columns for parallel polynomial fitting. A coefficient
component is measured in units of its lowest retained radix digit.
Column zero here is the device's lower guard column at power -2.
The low tail is finite but can be arbitrarily long. -/
@[expose] public section

namespace FractalSharkProofs.ReferenceOrbit.HierarchicalReference.DeviceFit
noncomputable section

/-- The common carry primitive has three concrete layouts. Keep the radix,
width and column budget coupled, so a derivative grid cannot be justified
by a bound for the smaller reference triangle. The extra pair of real
products in the derivative budget also covers the unit source term. -/
class inductive Layout where
  | orbit
  | derivative
  | entrance

abbrev limit : ℤ := 9223372036854775808
-- No global instance is correct. The two consumers instantiate these
-- same definitions at different concrete layouts in their own sections.
set_option linter.concreteInstances false
variable [cfg : Layout]

abbrev radix : ℤ := match cfg with | .orbit => 16777216 | .derivative | .entrance => 4194304
abbrev half : ℤ := match cfg with | .orbit => 8388608 | .derivative | .entrance => 2097152
abbrev digitBits : ℤ := match cfg with | .orbit => 24 | .derivative | .entrance => 22
abbrev capacityDigits : ℕ := match cfg with | .orbit => 240 | .derivative => 559 | .entrance => 3631
abbrev productBudget : ℕ := match cfg with | .orbit => 10 | .derivative => 42 | .entrance => 16

theorem radix_pos : 0 < radix := by cases cfg <;> decide

def lo (x : ℤ) := x % radix
def mid (x : ℤ) := (x / radix) % radix
def hi (x : ℤ) := x / radix / radix

def fold (c : ℕ → ℤ) (i : ℕ) :=
  lo (c (i+2)) + mid (c (i+1)) + hi (c i)

def center (x : ℤ) := (x+half)%radix-half

/-- Each real column respects its layout's product and length limits.
This bound also applies to every partial sum, regardless of signs. -/
theorem column_limit {k : ℕ} (h : k ≤ productBudget*capacityDigits) (x y : ℕ → ℤ)
    (hx : ∀ i < k, |x i| ≤ 3*radix) (hy : ∀ i < k, |y i| ≤ 3*radix) :
    |∑ i ∈ Finset.range k, x i*y i| < limit := by
  refine (Finset.abs_sum_le_sum_abs _ _).trans_lt ?_
  have b : (∑ i ∈ Finset.range k, |x i*y i|) ≤
      ∑ _i ∈ Finset.range k, (3*radix)*(3*radix) := by
    refine Finset.sum_le_sum fun i hmem => ?_
    have less := Finset.mem_range.mp hmem
    rw [abs_mul]
    exact mul_le_mul (hx i less) (hy i less) (abs_nonneg _) (by cases cfg <;> decide)
  apply b.trans_lt
  simp only [Finset.sum_const, Finset.card_range, nsmul_eq_mul]
  cases cfg <;> norm_num [limit,radix,productBudget,capacityDigits] at h ⊢ <;> omega

theorem fold_bound {c : ℕ → ℤ} (safe : ∀ i, |c i| < limit) (j : ℕ) :
    |fold c j| < 3*radix := by
  have bound := abs_lt.mp (safe j)
  unfold fold lo mid hi
  unfold limit at bound
  rw [abs_lt]
  cases cfg <;> norm_num [radix] <;> omega

def words (c : ℕ → ℤ) : ℕ → ℤ
  | 0 => 0
  | n+1 => words c n + radix^n*c n

theorem words_step (c : ℕ → ℤ) (n : ℕ) :
    words c (n+1) = words c n + radix^n*c n := by rw [words]

def lowLoss (c : ℕ → ℤ) := lo (c 0)+radix*(mid (c 0)+lo (c 1))
def highPart (c : ℕ → ℤ) (n : ℕ) := hi (c n)+mid (c (n+1))+radix*hi (c (n+1))

/-- All high-column carries are exact modulo the output width. Only
the two guard residues are lost. Negative columns use floor division. -/
theorem fold_identity (c : ℕ → ℤ) (n : ℕ) :
    words c (n+2) = lowLoss c + radix^2*words (fold c) n + radix^(n+2)*highPart c n := by
  have split (x : ℤ) : x = lo x + radix * (mid x + radix * hi x) := by
    unfold lo mid hi
    cases cfg <;> norm_num [radix,half] <;> omega
  induction n with
  | zero =>
    simp only [words,lowLoss,highPart,pow_zero,pow_one,zero_add]
    unfold lo mid hi
    cases cfg <;> norm_num [radix,half] <;> omega
  | succ n ih =>
    rw [show n.succ+2=n+2+1 by omega, words, ih, words_step (fold c) n]
    simp only [highPart,fold,pow_succ]
    conv => lhs; rhs; rhs; rw [split (c (n+2))]
    ring

def represented (c : ℕ → ℤ) (n : ℕ) :=
  words (fold c) n + radix^n * center (fold c n)

theorem encoded (c : ℕ → ℤ) (n : ℕ) :
    ∃ k : ℤ, words c (n+1+2) = lowLoss c +
        radix^2 * (represented c n + radix^(n+1)*k) := by
  refine ⟨highPart c (n+1) + (fold c n + half)/radix, ?_⟩
  have eq : fold c n = center (fold c n) + radix*((fold c n+half)/radix) := by
    unfold center half
    cases cfg <;> norm_num [radix,half] <;> omega
  rw [fold_identity, words_step (fold c) n]
  unfold represented
  conv => lhs; rw [eq]
  ring

theorem represented_small {c : ℕ → ℤ} (safe : ∀ i, |c i| < limit) (n : ℕ) :
    5 * |represented c n| ≤ 3 * radix^(n+1) := by
  have pos : 0 < radix^n := pow_pos radix_pos _
  have body (k : ℕ) : |words (fold c) k| ≤ 4*radix^k := by
    induction k with
    | zero => simp [words]
    | succ k ih =>
      have step := abs_lt.mp (fold_bound safe k)
      have upper := mul_le_mul_of_nonneg_left step.2.le (pow_pos radix_pos k).le
      have lower := mul_le_mul_of_nonneg_left step.1.le (pow_pos radix_pos k).le
      rw [words,pow_succ,abs_le]
      have old := abs_le.mp ih
      cases cfg <;> simp only [radix] at old upper lower ⊢ <;> omega
  have signed : -half ≤ center (fold c n) ∧ center (fold c n) ≤ half := by
    unfold center half
    cases cfg <;> norm_num [radix,half] <;> omega
  have bottom := abs_le.mp (body n)
  have upper := mul_le_mul_of_nonneg_left signed.2 pos.le
  have lower := mul_le_mul_of_nonneg_left signed.1 pos.le
  rw [represented, pow_succ]
  rw [show (5:ℤ)*|words (fold c) n + radix^n * center (fold c n)| =
      |5*(words (fold c) n + radix^n * center (fold c n))| by rw [abs_mul]; norm_num,abs_le]
  cases cfg <;> simp only [half,radix] at * <;> omega

/-- The discarded columns are ordered from power -3 down. Scaling
by B² puts their sum in the units of the second guard column. -/
def tail : List ℤ → ℝ
  | [] => 0
  | x::xs => (x + tail xs) / (radix : ℝ)

theorem tail_small (xs : List ℤ) (safe : ∀ x ∈ xs, |x| < limit) :
    |tail xs| < (radix : ℝ)^2 := by
  induction xs with
  | nil => cases cfg <;> norm_num [tail,radix]
  | cons x xs ih =>
    have hx : |(x : ℝ)| < (limit : ℝ) := by exact_mod_cast safe x (by simp)
    have hs := ih (fun i hi => safe i (List.mem_cons_of_mem _ hi))
    rw [tail,abs_lt]
    cases cfg <;> norm_num [limit,radix] at hx hs ⊢ <;>
      constructor <;> linarith only [abs_lt.mp hx,abs_lt.mp hs]

/-- The exact signed component in output units consists of integer
high columns, a window starting at exponent -2, and the discarded
lower part. This is the input contract for the device carry operation. -/
structure Window (x : ℝ) where
  n : ℕ
  c : ℕ → ℤ
  lower : List ℤ
  upper : ℤ
  safe : ∀ i, |c i| < limit
  small : ∀ a ∈ lower, |a| < limit
  decomposition : x = ((words c (n+1+2) : ℝ)+tail lower)/(radix : ℝ)^2 +
    (radix : ℝ)^(n+1)*upper
  fits : |x| ≤ (radix : ℝ)^(n+1)/4

theorem Window.error {x : ℝ} (w : Window x) :
    |x-(represented w.c w.n : ℝ)| ≤ 3 := by
  let B : ℝ := (radix : ℝ)
  let width : ℝ := B^(w.n+1)
  have source : |x| ≤ width/4 := w.fits
  have minWidth : 100 ≤ width := by
    have h : (1:ℝ) ≤ B^w.n := one_le_pow₀ (by cases cfg <;> norm_num [B,radix])
    dsimp [width]
    rw [pow_succ]
    cases cfg <;> norm_num [B,radix] at h ⊢ <;> linarith
  have encodedBound : 5*|(represented w.c w.n : ℝ)| ≤ 3*width := by
    dsimp [width,B]
    exact_mod_cast represented_small w.safe w.n
  obtain ⟨k,eq⟩ := encoded w.c w.n
  have eq' : (words w.c (w.n+1+2) : ℝ) = (lowLoss w.c : ℝ)+
      B^2*((represented w.c w.n : ℝ)+width*(k:ℝ)) := by
    dsimp [B,width]
    exact_mod_cast eq
  have lossZ : 0 ≤ lowLoss w.c ∧ lowLoss w.c < 2*radix^2 := by
    unfold lowLoss lo mid
    cases cfg <;> norm_num [radix,half] <;> omega
  have loss : 0 ≤ (lowLoss w.c : ℝ) ∧ (lowLoss w.c : ℝ) < 2*B^2 := by
    dsimp [B]
    exact_mod_cast lossZ
  have low : |tail w.lower| < B^2 := tail_small _ w.small
  have bound : |x-(represented w.c w.n : ℝ)-width*((k+w.upper : ℤ) : ℝ)| ≤ 3 := by
    conv => lhs; arg 1; lhs; lhs; rw [w.decomposition]
    rw [eq',Int.cast_add]
    change |((lowLoss w.c : ℝ) + B^2*((represented w.c w.n : ℝ)+width*(k:ℝ))+
      tail w.lower)/B^2 + width*w.upper - _ - _| ≤ _
    rw [abs_le]
    have pos : 0 ≤ (lowLoss w.c : ℝ) := by exact_mod_cast lossZ.1
    cases cfg <;> norm_num [B,radix] at loss low ⊢ <;>
      constructor <;> linarith only [pos,loss.2,abs_lt.mp low]
  have zero : k+w.upper = 0 := by
    by_contra bad
    have large : (1:ℝ) ≤ |((k+w.upper : ℤ) : ℝ)| := by
      have h := abs_pos.mpr bad
      exact_mod_cast (show 1 ≤ |k+w.upper| by omega)
    have far := mul_le_mul_of_nonneg_left large (show 0 ≤ width by linarith)
    rw [← abs_of_nonneg (show 0 ≤ width by linarith),← abs_mul, abs_of_nonneg
      (show 0 ≤ width by linarith)] at far
    have near := abs_sub (x-(represented w.c w.n : ℝ))
      (x-(represented w.c w.n : ℝ)-width*((k+w.upper : ℤ) : ℝ))
    rw [sub_sub_cancel] at near
    linarith only [far,near,abs_sub x (represented w.c w.n : ℝ),bound,
      encodedBound,minWidth,source]
  simpa [zero] using bound

/-- ChooseFitGrid uses upward division for either sign, including
negative bit positions where C++ division truncates toward zero. -/
def top (e : ℤ) : ℤ :=
  if 0 < e+3 then (e+3+digitBits-1)/digitBits else -((-(e+3))/digitBits)

theorem top_range (e : ℤ) : e+3 ≤ digitBits*top e ∧ digitBits*top e < e+3+digitBits := by
  unfold top
  cases cfg <;> simp only [digitBits] <;> split <;> omega

/-- A binary exponent e bounds a nonzero magnitude by 2^(e+1).
The chosen digit scale leaves the factor of four required to
disambiguate the signed leading digit in Window.error. -/
theorem grid_fits (e : ℤ) (n : ℕ) {x : ℝ} (upper : |x| ≤ (2:ℝ)^(e+1)) :
    |x / (2:ℝ)^(digitBits*(top e-(n:ℤ)))| ≤ (radix:ℝ)^n / 4 := by
  have topBound := (top_range e).1
  have pos : 0 < (2:ℝ)^(digitBits*(top e-(n:ℤ))) := by positivity
  have b : (radix:ℝ)^n = (2:ℝ)^(digitBits*(n:ℤ)) := by
    rw [zpow_mul, zpow_natCast]
    cases cfg <;> norm_num [radix,digitBits]
  rw [abs_div,abs_of_pos pos,b,div_le_div_iff₀ pos (by norm_num : (0:ℝ)<4)]
  calc
    _ ≤ (2:ℝ)^(e+1)*4 := mul_le_mul_of_nonneg_right upper (by norm_num)
    _ = (2:ℝ)^(e+3) := by
      rw [show (4:ℝ) = (2:ℝ)^(2:ℤ) by norm_num,← zpow_add₀ (by norm_num : (2:ℝ) ≠ 0)]
      congr 1
      omega
    _ ≤ (2:ℝ)^(digitBits*top e) := zpow_le_zpow_right₀ (by norm_num) topBound
    _ = _ := by rw [← zpow_add₀ (by norm_num : (2:ℝ) ≠ 0)]; congr 1; ring

omit [Layout] in
/-- A tile contains two overlapping guards followed by 30 result lanes.
The shuffle distances from each writer stay within its warp and address
exactly the two preceding columns, including across a tile boundary. -/
theorem tile (k : ℕ) :
    let lane := k%30+2
    2 ≤ lane ∧ lane < 32 ∧ 30*(k/30)+lane = k+2 ∧
      30*(k/30)+(lane-1) = k+1 ∧ 30*(k/30)+(lane-2) = k := by
  dsimp
  omega

omit [Layout] in
/-- The read and write banks are disjoint within each row. The next
block barrier publishes this write bank as the new read bank. -/
theorem bank (j : ℕ) : j%2 ≠ (j+1)%2 ∧ (j+2)%2 = j%2 := by omega

/-- A zero grid is possible only for an identically zero result. In
all other cases the host provides an absolute unit and two windows
for the signed convolution. Error bounds are in complex units again. -/
inductive Folded : ℂ → ℂ → ℝ → Prop where
  | zero : Folded 0 0 0
  | pair {a v : ℂ} {r i unit : ℝ} (pos : 0 < unit)
      (re : Window r) (im : Window i)
      (x : a.re = r*unit) (y : a.im = i*unit)
      (xr : v.re = (represented re.c re.n : ℝ)*unit)
      (yi : v.im = (represented im.c im.n : ℝ)*unit) : Folded a v unit

theorem Folded.bound {a v : ℂ} {unit : ℝ} (h : Folded a v unit) :
    ‖a-v‖ ≤ 8*unit := by
  cases h with
  | zero => simp
  | pair pos re im x y xr yi =>
    apply (Complex.norm_le_abs_re_add_abs_im _).trans
    rw [Complex.sub_re, Complex.sub_im,x,xr,y,yi,← sub_mul,← sub_mul,
      abs_mul,abs_mul,abs_of_pos pos]
    linarith only [pos,mul_le_mul_of_nonneg_right re.error pos.le,
      mul_le_mul_of_nonneg_right im.error pos.le]

/-- The CPU uses a single clipping unit for the two components of H.
The linear part is the only term that reads H. The other products are
formed directly from the previous folded coefficients. -/
structure Update (ideal value : ℂ) (baseUnit termSize unit : ℝ) where
  H : ℂ
  packed : ℂ
  incoming : ℂ
  clipped : ℂ
  x : |(H-packed).re| ≤ baseUnit
  y : |(H-packed).im| ≤ baseUnit
  size : ‖incoming‖ ≤ termSize
  change : ideal-clipped = 2*(H-packed)*incoming
  columns : Folded clipped value unit

theorem Update.error {a v : ℂ} {baseUnit termSize unit : ℝ}
    (h : Update a v baseUnit termSize unit) :
    ‖a-v‖ ≤ 8*unit+(4*baseUnit)*termSize := by
  have delta : ‖h.H-h.packed‖ ≤ 2*baseUnit :=
    (Complex.norm_le_abs_re_add_abs_im _).trans (by linarith only [h.x,h.y])
  have clip : ‖a-h.clipped‖ ≤ 4*baseUnit*termSize := by
    rw [h.change,norm_mul,norm_mul]
    apply mul_le_mul _ h.size (norm_nonneg _) _
    · norm_num
      linarith only [delta]
    · linarith only [norm_nonneg (h.H-h.packed),delta]
  rw [show a-v = (h.clipped-v)+(a-h.clipped) by ring]
  exact (norm_add_le _ _).trans (add_le_add h.columns.bound clip)

/-- Magnitude-only scheduling needs no intermediate coefficient
download, provided the grid for the exact packed sum is valid. -/
theorem Folded.next {a v : ℂ} {unit M : ℝ} (h : Folded a v unit) (size : ‖a‖ ≤ M) :
    ‖v‖ ≤ M + 8*unit := by
  have err := h.bound
  rw [norm_sub_rev] at err
  simpa using (norm_add_le a (v-a)).trans (add_le_add size err)


end
end FractalSharkProofs.ReferenceOrbit.HierarchicalReference.DeviceFit
