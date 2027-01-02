module

public import FractalSharkProofs.ReferenceOrbit.InterpolatedReturnMap
import Mathlib.Data.Nat.Size
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.GCongr
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-! # Accuracy of mixed-width reference generation

There are two different questions. How much can the width proposal cost while the
linear model holds? What follows from an accepted row even when that model is poor?
The second question is independent of the first. All error terms are absolute unless
explicitly normalized. A word is its real value after projection. -/

@[expose] public section

namespace FractalSharkProofs.ReferenceOrbit.ReturnMapAccuracy
noncomputable section

open HierarchicalReturnMap HierarchicalReturnMap.Predictor InterpolatedReturnMap

/-! ## Bit widths and the exact dyadic budget -/

/-- The unrounded guard and the 54-bit conversion floor are both necessary and
sufficient for a *whole-limb* reduction to cover the proposal. Choosing fewer
bits can still work if a subsequent enclosure proves it. -/
theorem covers_iff {p j b q : ℕ} (limb : 64 ∣ q) :
    proposedBits p j b ≤ q ↔ p ≤ q ∨ (54 ≤ q ∧ p + 2 * j.size ≤ q + b) := by
  unfold proposedBits
  omega

/-- The factor in StepNoise depends on the coarser of the two grids.
Widening above the ST precision cannot erase the ST contribution. -/
def noise (p q : ℕ) : ℝ := 2 ^ (12 - (min p q : ℕ) : ℤ)

theorem noise_factor (p q : ℕ) :
    noise p q = (2:ℝ)^(12 - (p:ℤ)) * 2^(p-q) := by
  unfold noise
  rw [← zpow_natCast, ← zpow_add₀ (by norm_num : (2:ℝ) ≠ 0)]
  congr 1
  omega

/-- Exact inverse of the local noise allowance. The exponent k may be
negative. An allowance below the full-grid floor cannot be met by any q. -/
theorem noise_iff (p q : ℕ) (k : ℤ) :
    noise p q ≤ (2:ℝ)^(-k) ↔ k + 12 ≤ (p:ℤ) ∧ k + 12 ≤ (q:ℤ) := by
  unfold noise
  rw [zpow_le_zpow_iff_right₀ (by norm_num : (1:ℝ) < 2)]
  omega

/-- For a power-of-two residual budget use a strict inequality. The
extra bit in this version matters when the estimate lands on the boundary. -/
theorem noise_lt_iff (p q : ℕ) (k : ℤ) :
    noise p q < (2:ℝ)^(-k) ↔ k + 13 ≤ (p:ℤ) ∧ k + 13 ≤ (q:ℤ) := by
  unfold noise
  rw [zpow_lt_zpow_iff_right₀ (by norm_num : (1:ℝ) < 2)]
  omega

/-- Exact price envelope 4^(-bit_width j) used for one narrowed step. -/
def charge (j : ℕ) : ℝ := 1 / ((2:ℝ)^j.size)^2

theorem narrow_charge {p j b q : ℕ} {G : ℝ} (gain : (2:ℝ)^b ≤ G)
    (wide : proposedBits p j b ≤ q) (narrow : q < p) :
    (2:ℝ)^(p-q) ≤ charge j * G := by
  have room : p - q + 2 * j.size ≤ b := by unfold proposedBits at wide; omega
  unfold charge
  rw [div_mul_eq_mul_div, one_mul, le_div_iff₀ (by positivity)]
  rw [← pow_mul, mul_comm j.size 2, ← pow_add]
  exact (pow_le_pow_right₀ (by norm_num) room).trans gain

/-- Exact remaining sum after j steps, including the unspent part of the
current binary length class. At j = 2^k - 1 it equals 2^(-k-1). -/
def unspent (j : ℕ) : ℝ :=
  (3/2 * (2:ℝ)^j.size - (j+1)) / ((2:ℝ)^j.size)^2

theorem unspent_positive (j : ℕ) : 0 < unspent j := by
  have lo : (j:ℝ) + 1 ≤ (2:ℝ)^j.size := by
    exact_mod_cast Nat.succ_le_of_lt (Nat.lt_size_self j)
  unfold unspent
  exact div_pos (by linarith [show 0 < (2:ℝ)^j.size by positivity]) (by positivity)

private theorem next_size (j : ℕ) :
    (j+1).size = j.size ∨ (j+1 = 2^j.size ∧ (j+1).size = j.size + 1) := by
  by_cases fits : j+1 < 2^j.size
  · left
    have first := Nat.size_le.mpr fits
    have second := Nat.size_le.mpr (show j < 2^(j+1).size from
      lt_trans (Nat.lt_succ_self _) (Nat.lt_size_self _))
    omega
  right
  have eq : j+1 = 2^j.size := by have := Nat.lt_size_self j; omega
  have lower : ¬ (j+1).size ≤ j.size := fun h => fits (Nat.size_le.mp h)
  have upper : (j+1).size ≤ j.size+1 := by
    apply Nat.size_le.mpr
    rw [pow_succ]
    omega
  exact ⟨eq, by omega⟩

theorem spend (j : ℕ) : unspent j = charge (j+1) + unspent (j+1) := by
  unfold unspent charge
  push_cast
  rcases next_size j with same | ⟨edge, wider⟩
  · rw [same]
    ring
  have atEdge : (j:ℝ)+1 = (2:ℝ)^j.size := by exact_mod_cast edge
  rw [wider, pow_succ, atEdge]
  field_simp
  ring

/-- The exact finite sum avoids an integral estimate. The price over any
later stretch starts at its own (possibly very small) unspent balance. -/
theorem charge_sum (s n : ℕ) :
    ∑ i ∈ Finset.range n, charge (s+i+1) = unspent s - unspent (s+n) := by
  induction n with
  | zero => simp
  | succ n ih =>
    rw [Finset.sum_range_succ, ih, ← Nat.add_assoc]
    linarith only [spend (s+n)]

theorem half_budget (n : ℕ) :
    ∑ i ∈ Finset.range n, charge (i+1) < 1/2 := by
  have h := charge_sum 0 n
  have start : unspent 0 = 1/2 := by norm_num [unspent]
  simp only [Nat.zero_add, start] at h
  linarith only [h, unspent_positive n]

/-- No choice of batch endpoints affects this bound after the first s
steps. At a binary class boundary the bound is exactly half a class width
in reciprocal units. -/
theorem tail_budget (s n k : ℕ) (cut : s+1 = 2^k) :
    ∑ i ∈ Finset.range n, charge (s+i+1) < 1 / (2 * (2:ℝ)^k) := by
  have size : s.size = k := by
    apply le_antisymm (Nat.size_le.mpr (by omega))
    have h : 2^k ≤ 2^s.size := cut ▸ Nat.succ_le_of_lt (Nat.lt_size_self s)
    exact (pow_le_pow_iff_right₀ (by decide : 1 < (2:ℕ))).mp h
  have edge : (s:ℝ)+1 = (2:ℝ)^k := by exact_mod_cast cut
  have balance : unspent s = 1 / (2 * (2:ℝ)^k) := by
    unfold unspent
    rw [size, edge]
    field_simp
    ring
  rw [charge_sum, balance]
  exact sub_lt_self _ (unspent_positive _)

/-- Normalized extra price of a proposed width. A stale, narrower batch
pays its excess in the reserve instead, so full-width steps spend zero. -/
def debit (p j b q : ℕ) (G : ℝ) : ℝ :=
  ((2:ℝ)^(p - max (proposedBits p j b) q) - 1) / G

theorem debit_bounds {p j b q : ℕ} {G : ℝ} (gain : (2:ℝ)^b ≤ G) :
    0 ≤ debit p j b q G ∧ debit p j b q G ≤ charge j := by
  have pos : 0 < G := lt_of_lt_of_le (by positivity) gain
  unfold debit
  refine ⟨div_nonneg (sub_nonneg.mpr (one_le_pow₀ (by norm_num))) pos.le, ?_⟩
  by_cases narrow : max (proposedBits p j b) q < p
  · exact (div_le_iff₀ pos).mpr ((sub_le_self _ (by norm_num)).trans
      (narrow_charge gain (le_max_left _ _) narrow))
  rw [Nat.sub_eq_zero_of_le (by omega), pow_zero, sub_self, zero_div]
  unfold charge
  positivity

theorem debit_full {p j b q : ℕ} (G : ℝ) (full : p ≤ q) :
    debit p j b q G = 0 := by
  unfold debit
  rw [Nat.sub_eq_zero_of_le (by omega), pow_zero, sub_self, zero_div]

/-- The finite horizon starts at an arbitrary absolute step s. Hence a
reduction late in a long orbit is much cheaper than one near the beginning.
E₀ may include an interpolated endpoint, a precision transfer or a restored
checkpoint. R propagates all charges beyond the linear width model. -/
theorem interval_bill {s n p : ℕ} {u : ℝ} {a G E R other : ℕ → ℝ} {b q : ℕ → ℕ}
    (unit : 0 ≤ u) (seed : E 0 ≤ G 0 * u + R 0)
    (gain : ∀ i < n, (2:ℝ)^(b i) ≤ G (i+1))
    (grow : ∀ i < n, 0 ≤ a i ∧ 1 + a i * G i ≤ G (i+1))
    (step : ∀ i < n, E (i+1) ≤ a i * E i + u * 2^(p-q i) + other i)
    (reserve : ∀ i < n, a i * R i + other i +
      u * excess p (s+i+1) (b i) (q i) ≤ R (i+1)) :
    let cost := ∑ i ∈ Finset.range n, debit p (s+i+1) (b i) (q i) (G (i+1))
    E n ≤ (1+cost) * G n * u + R n ∧ cost ≤ unspent s - unspent (s+n) := by
  let bill (i : ℕ) := debit p (s+i+1) (b i) (q i) (G (i+1))
  have costs (i : ℕ) (hi : i < n) : 0 ≤ bill i ∧ bill i ≤ charge (s+i+1) :=
    debit_bounds (gain i hi)
  refine ⟨?_, (Finset.sum_le_sum (fun i hi => (costs i (Finset.mem_range.mp hi)).2)).trans
    (charge_sum s n).le⟩
  suffices paid : ∀ i ≤ n, E i ≤ (1 + ∑ j ∈ Finset.range i, bill j) * G i * u + R i
    from paid n le_rfl
  intro i
  induction i with
  | zero => simpa using fun _ : 0 ≤ n => seed
  | succ i ih =>
    intro hi
    obtain ⟨positive,growth⟩ := grow i hi
    have pos : 0 < G (i+1) := lt_of_lt_of_le (by positivity) (gain i hi)
    have old : 0 ≤ ∑ j ∈ Finset.range i, bill j := Finset.sum_nonneg fun j hj =>
      (costs j (lt_trans (Finset.mem_range.mp hj) hi)).1
    have price : bill i * G (i+1) + 1 + excess p (s+i+1) (b i) (q i) = 2^(p-q i) := by
      unfold bill debit excess
      rw [div_mul_cancel₀ _ pos.ne']
      ring
    have propagated := mul_le_mul_of_nonneg_right
      (mul_le_mul_of_nonneg_left growth (add_nonneg (zero_le_one : (0:ℝ) ≤ 1) old)) unit
    rw [Finset.sum_range_succ]
    linarith only [step i hi, mul_le_mul_of_nonneg_left (ih (by omega)) positive,
      reserve i hi, congrArg (fun z => u*z) price, propagated, mul_nonneg old unit]

/-- Strictly below 3/2 on every finite run, including a mixed run. For
a later start replace 1/2 by unspent s. The bound makes no smallness
assumption about the nonlinear and transfer reserve. -/
theorem interval_budget {s n p : ℕ} {u : ℝ} {a G E R other : ℕ → ℝ} {b q : ℕ → ℕ}
    (unit : 0 < u) (seed : E 0 ≤ G 0 * u + R 0)
    (initial : 0 < G 0) (gain : ∀ i < n, (2:ℝ)^(b i) ≤ G (i+1))
    (grow : ∀ i < n, 0 ≤ a i ∧ 1 + a i * G i ≤ G (i+1))
    (step : ∀ i < n, E (i+1) ≤ a i * E i + u * 2^(p-q i) + other i)
    (reserve : ∀ i < n, a i * R i + other i +
      u * excess p (s+i+1) (b i) (q i) ≤ R (i+1)) :
    E n < (1 + unspent s) * G n * u + R n ∧ E n < 3/2 * G n * u + R n := by
  obtain ⟨paid,budget⟩ := interval_bill unit.le seed gain grow step reserve
  have last : 0 < G n := by
    cases n with
    | zero => exact initial
    | succ i => exact (lt_of_lt_of_le (by positivity) (gain i (Nat.lt_succ_self _)))
  have first : E n < (1+unspent s) * G n * u + R n := by
    refine paid.trans_lt (add_lt_add_left (mul_lt_mul_of_pos_right
      (mul_lt_mul_of_pos_right (add_lt_add_right ?_ _) last) unit) _)
    exact budget.trans_lt (sub_lt_self _ (unspent_positive _))
  have amount : unspent s ≤ 1/2 := by
    have start : unspent 0 = 1/2 := by norm_num [unspent]
    have h := charge_sum 0 s
    have nonneg : 0 ≤ ∑ i ∈ Finset.range s, charge (0+i+1) :=
      Finset.sum_nonneg fun _ _ => by unfold charge; positivity
    rw [h, start, Nat.zero_add] at nonneg
    linarith
  exact ⟨first, first.trans_le (add_le_add_left (mul_le_mul_of_nonneg_right
    (mul_le_mul_of_nonneg_right (by linarith only [amount] : 1 + unspent s ≤ 3/2)
      last.le) unit.le) _)⟩

/-! ## Consequences of publication, independent of the forecast

A witness exponent is stronger than a native ULP bound at a subnormal.
It implies a relative guarantee even there. The gate is allowed to reject
a native underflow. At zero only the exact branch can be accepted. -/

variable {fmt : SampleConversion.Format} {g x y w E m : ℝ}

/-- k is a fraction of an *unbounded-exponent* ULP. -/
def Component (fmt : SampleConversion.Format) (k y w : ℝ) : Prop :=
  (y = 0 ∧ w = 0) ∨ ∃ e : ℤ, (2:ℝ)^(e-1) ≤ |y| ∧ |w-y| < k * 2^(e-digits fmt)

theorem Component.weaken {k l : ℝ} (ok : Component fmt k y w) (relax : k ≤ l) :
    Component fmt l y w := by
  rcases ok with hz | ⟨e,lo,hi⟩
  · exact .inl hz
  exact .inr ⟨e,lo,hi.trans_le (mul_le_mul_of_nonneg_right relax (by positivity))⟩

/-- Track the actual smaller binade, even when the interval touches its edge. -/
theorem checked_component (gate : Bounded fmt g E w) (disk : |g-y| ≤ E) :
    Component fmt 1 y w := by
  cases gate with
  | zero hg he hw =>
    subst g E
    exact .inl ⟨by simpa using disk,hw⟩
  | finite check =>
    have pos : 0 < |y| := by
      have shift := abs_add_le (g-y) y
      rw [sub_add_cancel] at shift
      have two : 2 ≤ digits fmt := by unfold digits; split <;> norm_num
      have step : (2:ℝ)^(check.safeExponent-digits fmt) ≤ 2^(check.exponent-1) :=
        zpow_le_zpow_right₀ (by norm_num) (by have := check.small; omega)
      linarith only [shift, step, check.lower, check.distance, disk, abs_nonneg (w-g)]
    have lo : (2:ℝ)^(SampleConversion.exponent y-1) ≤ |y| := by
      simpa [SampleConversion.exponent] using Int.zpow_log_le_self (by decide : (1:ℕ) < 2) pos
    refine .inr ⟨_, lo, ?_⟩
    have tri := (abs_add_le (w-g) (g-y)).trans (add_le_add le_rfl disk)
    rw [sub_add_sub_cancel] at tri
    rw [one_mul]
    exact (tri.trans_lt check.distance).trans_le (zpow_le_zpow_right₀ (by norm_num)
      (sub_le_sub_right (binade_floor check disk) _))

/-- A reused leading window still has a strict 21/32-ULP guarantee after
the full interior displacement. With no displacement it costs only 5/8.
The bound is for the word at its new index, not just for the prefix. -/
theorem window_shift {k : ℝ} (check : PrefixWindow fmt g E w) (disk : |g-x| ≤ E)
    (move : |x-y| ≤ m) (allowance : m ≤ k * (2:ℝ)^(check.e-digits fmt))
    (small : k ≤ 3/8) : Component fmt (5/8+k) y w := by
  have tri := (abs_add_le (w-g) (g-x)).trans (add_le_add (prefix_distance check) disk)
  rw [sub_add_sub_cancel] at tri
  have shifted := (abs_add_le (w-x) (x-y)).trans (add_le_add tri (move.trans allowance))
  rw [sub_add_sub_cancel] at shifted
  have close : |w-y| < (5/8+k) * 2^(check.e-digits fmt) := by
    linarith only [shifted, check.small]
  refine .inr ⟨check.e, ?_,close⟩
  have h := abs_add_le (w-y) y
  rw [sub_add_cancel] at h
  linarith only [check.interior, h, close, mul_le_mul_of_nonneg_right small
    (by positivity : 0 ≤ (2:ℝ)^(check.e-digits fmt))]

theorem matched (check : PrefixWindow fmt g E w) (disk : |g-y| ≤ E) :
    Component fmt (5/8) y w := by
  simpa using window_shift (y := y) (m := 0) (k := 0) check disk
    (by simp) (by simp) (by norm_num)

theorem shifted (check : PrefixWindow fmt g E w) (disk : |g-x| ≤ E)
    (move : |x-y| ≤ m) (allowance : m ≤ (2:ℝ)^(check.e-digits fmt) / 32) :
    Component fmt (21/32) y w := by
  have h := window_shift (k := 1/32) check disk move (by linarith) (by norm_num)
  norm_num at h ⊢
  exact h

theorem reserved_component (ready : Reserved fmt x m w) (moved : |x-y| ≤ m) :
    Component fmt 1 y w := by
  cases ready with
  | @general g E current gate =>
    have d := (abs_add_le (g-x) (x-y)).trans (add_le_add current moved)
    rw [sub_add_sub_cancel] at d
    exact checked_component gate d
  | @window _ _ origin current gate margin =>
    have tri := abs_add_le (origin-x) (x-y)
    rw [sub_add_sub_cancel] at tri
    exact (shifted gate current (tri.trans (add_le_add le_rfl moved)) margin).weaken (by norm_num)

/-- Relative accuracy is meaningful at a normal component and at exact
zero. A native subnormal only has the absolute least-spacing guarantee.
HDR components have no fixed underflow quantum. -/
def InRange (fmt : SampleConversion.Format) (x : ℝ) : Prop :=
  fmt.isHdr = true ∨ x = 0 ∨ nativeUnit fmt ≤ 2^(SampleConversion.exponent x - digits fmt)

def Normal (fmt : SampleConversion.Format) (z : ℂ) : Prop :=
  InRange fmt z.re ∧ InRange fmt z.im

theorem normal_zero (f : SampleConversion.Format) : Normal f 0 :=
  ⟨.inr (.inl rfl),.inr (.inl rfl)⟩

theorem renderer_component (gate : RendererGate fmt g E w) (disk : |g-y| ≤ E)
    (ok : InRange fmt y) : Component fmt 1 y w := by
  cases gate with
  | general h => exact checked_component h disk
  | interior h => exact (matched h disk).weaken (by norm_num)
  | native fixed grid distance =>
    have close := (abs_add_le (w-g) (g-y)).trans_lt ((add_le_add le_rfl disk).trans_lt distance)
    rw [sub_add_sub_cancel] at close
    by_cases hy : y = 0
    · rw [hy,sub_zero] at close
      exact .inl ⟨hy,grid.resolve_right (not_le.mpr close)⟩
    have lo : (2:ℝ)^(SampleConversion.exponent y-1) ≤ |y| := by
      simpa [SampleConversion.exponent] using
        Int.zpow_log_le_self (by decide : (1:ℕ) < 2) (abs_pos.mpr hy)
    refine .inr ⟨_,lo,?_⟩
    rw [one_mul]
    exact close.trans_le ((ok.resolve_left (by simp [fixed])).resolve_left hy)

/-- Uniform across all supported sample projections and all the ordinary,
polynomial, tail, endpoint and interior routes to an accepted row. -/
theorem components {st : ℕ → ℂ} {i : ℕ} {word : ℂ} (row : Published fmt st i word)
    (normal : Normal fmt (st i)) :
    Component fmt 1 (st i).re word.re ∧ Component fmt 1 (st i).im word.im := by
  cases row with
  | checked sample =>
    cases sample with
    | ordinary h x y => exact ⟨checked_component x h.bounds.1, checked_component y h.bounds.2⟩
    | mixed h x y =>
      exact ⟨renderer_component x h.bounds.1 normal.1,renderer_component y h.bounds.2 normal.2⟩
    | @matched stage x y =>
      have a := (Complex.abs_re_le_norm _).trans (stage.trans (min_le_left _ _))
      have b := (Complex.abs_im_le_norm _).trans (stage.trans (min_le_right _ _))
      exact ⟨(matched x (by simpa using a)).weaken (by norm_num),
        (matched y (by simpa using b)).weaken (by norm_num)⟩
  | interior _ disk spare real imag =>
    have d := disk.interior.trans spare
    rw [norm_sub_rev] at d
    exact ⟨reserved_component real (by simpa using (Complex.abs_re_le_norm _).trans d),
      reserved_component imag (by simpa using (Complex.abs_im_le_norm _).trans d)⟩

/-- Relative unit 2^-23 or 2^-52. -/
def unit (fmt : SampleConversion.Format) : ℝ := 2 ^ (1 - digits fmt)

theorem unit_range (fmt : SampleConversion.Format) : 0 < unit fmt ∧ unit fmt < 1 := by
  unfold unit
  refine ⟨by positivity, ?_⟩
  conv => rhs; rw [← zpow_zero (2:ℝ)]
  exact (zpow_lt_zpow_iff_right₀ (by norm_num : (1:ℝ) < 2)).mpr (by
    unfold digits
    split <;> norm_num)

theorem Component.relative {k : ℝ} (ok : Component fmt k y w) (nonneg : 0 ≤ k) :
    (y = 0 ∧ w = 0) ∨ |w-y| < k * unit fmt * |y| := by
  rcases ok with hz | ⟨e,lo,hi⟩
  · exact .inl hz
  right
  refine hi.trans_le ?_
  rw [mul_assoc]
  apply mul_le_mul_of_nonneg_left _ nonneg
  refine le_trans ?_ (mul_le_mul_of_nonneg_left lo (unit_range fmt).1.le)
  unfold unit
  rw [← zpow_add₀ (by norm_num : (2:ℝ) ≠ 0), show 1-digits fmt+(e-1) = e-digits fmt by omega]

/-- A successful gate cannot zero, invent or flip a nonzero component.
This is a statement about real values, without a signed-zero convention. -/
theorem Component.sign (ok : Component fmt 1 y w) :
    (w = 0 ↔ y = 0) ∧ (0 < w ↔ 0 < y) ∧ (w < 0 ↔ y < 0) := by
  rcases ok.relative (by norm_num) with ⟨rfl,rfl⟩ | close
  · simp
  rw [one_mul] at close
  have small := close.trans_le (mul_le_of_le_one_left (abs_nonneg y) (unit_range fmt).2.le)
  rw [abs_lt] at small
  rcases le_total 0 y with h|h
  · rw [abs_of_nonneg h] at small
    have hw : 0 < w := by linarith
    have hy : 0 < y := by linarith
    simp [hw,hy,hw.ne',hy.ne',not_lt.mpr hw.le,not_lt.mpr hy.le]
  · rw [abs_of_nonpos h] at small
    have hw : w < 0 := by linarith
    have hy : y < 0 := by linarith
    simp [hw,hy,hw.ne,hy.ne,not_lt.mpr hw.le,not_lt.mpr hy.le]

/-- The same relative factor applies to the complex norm, with no √2
loss. The two coordinate exponents and their binades may be unrelated. -/
theorem pair_relative {k : ℝ} {z v : ℂ} (pos : 0 < k)
    (x : Component fmt k v.re z.re) (y : Component fmt k v.im z.im) :
    (v = 0 ∧ z = 0) ∨ ‖z-v‖ < k * unit fmt * ‖v‖ := by
  have square {a b : ℝ} (h : |a-b| < k * unit fmt * |b|) :
      (a-b)*(a-b) < (k * unit fmt)^2 * (b*b) := by
    have sq := pow_lt_pow_left₀ h (abs_nonneg _) (by decide : 2 ≠ 0)
    rw [sq_abs, mul_pow, sq_abs, pow_two (a-b), pow_two b] at sq
    exact sq
  have combine
      (hx : (z.re-v.re)*(z.re-v.re) ≤ (k * unit fmt)^2 * (v.re*v.re))
      (hy : (z.im-v.im)*(z.im-v.im) ≤ (k * unit fmt)^2 * (v.im*v.im))
      (strict : (z.re-v.re)*(z.re-v.re) < (k * unit fmt)^2 * (v.re*v.re) ∨
        (z.im-v.im)*(z.im-v.im) < (k * unit fmt)^2 * (v.im*v.im)) :
      ‖z-v‖ < k * unit fmt * ‖v‖ := by
    apply (sq_lt_sq₀ (norm_nonneg _)
      (mul_nonneg (mul_nonneg pos.le (unit_range fmt).1.le) (norm_nonneg _))).mp
    rw [mul_pow, Complex.sq_norm, Complex.sq_norm, Complex.normSq_apply, Complex.normSq_apply,
      Complex.sub_re, Complex.sub_im, mul_add]
    exact strict.elim (fun h => add_lt_add_of_lt_of_le h hy) (fun h => add_lt_add_of_le_of_lt hx h)
  rcases x.relative pos.le with ⟨hx,hx'⟩ | hx <;> rcases y.relative pos.le with ⟨hy,hy'⟩ | hy
  · exact .inl ⟨Complex.ext hx hy, Complex.ext hx' hy'⟩
  · exact .inr (combine (by simp [hx,hx']) (square hy).le (.inr (square hy)))
  · exact .inr (combine (square hx).le (by simp [hy,hy']) (.inl (square hx)))
  · exact .inr (combine (square hx).le (square hy).le (.inl (square hx)))

theorem published_relative {st : ℕ → ℂ} {i : ℕ} {word : ℂ} (row : Published fmt st i word)
    (normal : Normal fmt (st i)) :
    (st i = 0 ∧ word = 0) ∨ ‖word-st i‖ < unit fmt * ‖st i‖ := by
  simpa using pair_relative (by norm_num : (0:ℝ) < 1) (components row normal).1 (components row normal).2

/-- Sufficient separation for a strict comparison with a nonnegative
norm threshold. The test uses only the published word. A threshold inside
the band still needs a separate check, as does a computed derivative. -/
theorem comparison {st : ℕ → ℂ} {i : ℕ} {word : ℂ} {T : ℝ}
    (row : Published fmt st i word) (normal : Normal fmt (st i)) (pos : 0 ≤ T)
    (clear : ‖word‖ < (1 - unit fmt) * T ∨ (1 + unit fmt) * T < ‖word‖) :
    (‖word‖ < T ↔ ‖st i‖ < T) ∧ (T < ‖word‖ ↔ T < ‖st i‖) := by
  rcases published_relative row normal with ⟨hz,hw⟩ | close
  · simp [hz,hw]
  have up := norm_sub_norm_le word (st i)
  have down := norm_sub_norm_le (st i) word
  rw [norm_sub_rev] at down
  have fact := mul_nonneg (unit_range fmt).1.le pos
  rcases clear with low | high
  · have lo : (1-unit fmt)*‖st i‖ < (1-unit fmt)*T := by linarith only [close,down,low]
    have pass := lt_of_mul_lt_mul_left lo (sub_nonneg.mpr (unit_range fmt).2.le)
    have small : ‖word‖ < T := by linarith only [low,fact]
    exact ⟨iff_of_true small pass, iff_of_false (not_lt.mpr small.le) (not_lt.mpr pass.le)⟩
  · have hi : (1+unit fmt)*T < (1+unit fmt)*‖st i‖ := by linarith only [close,up,high]
    have pass := lt_of_mul_lt_mul_left hi (add_nonneg zero_le_one (unit_range fmt).1.le)
    have large : T < ‖word‖ := by linarith only [high,fact]
    exact ⟨iff_of_false (not_lt.mpr large.le) (not_lt.mpr pass.le), iff_of_true large pass⟩

/-- A constructive precision check for the next finite word. Any budget
left after transport, component clipping and projection can be inverted to
a number of bits. The binade check is separate from the distance test. -/
theorem next_word {p q : ℕ} {k e : ℤ} {transport clip : ℝ}
    (base : (2:ℝ)^(e-1) ≤ |y|)
    (disk : |g-y| ≤ transport + noise p q + clip)
    (budget : |w-g| + transport + clip + (2:ℝ)^(-k) ≤ 2^(e-digits fmt))
    (full : k+13 ≤ (p:ℤ)) (reduced : k+13 ≤ (q:ℤ)) :
    Component fmt 1 y w := by
  have h := (abs_add_le (w-g) (g-y)).trans (add_le_add le_rfl disk)
  rw [sub_add_sub_cancel] at h
  exact .inr ⟨e,base,by linarith only [h, budget, (noise_lt_iff p q k).mpr ⟨full,reduced⟩]⟩

end
end FractalSharkProofs.ReferenceOrbit.ReturnMapAccuracy
