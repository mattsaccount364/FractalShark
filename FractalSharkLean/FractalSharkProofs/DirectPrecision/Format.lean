module

public import FractalSharkProofs.DirectPrecision.Dynamics
public import FractalSharkProofs.ReferenceOrbit.PrecisionEstimate.Enclosure
public import FractalSharkProofs.ReferenceOrbit.SampleConversion
import Mathlib.Tactic.Positivity

/-! Exact rational emulation of an IEEE-style binary format. The program
    uses the scalar bounds to certify direct iteration without emulating any
    pixel's sequence of updates. -/

@[expose] public section

namespace FractalSharkProofs.DirectPrecision

open ReferenceOrbit PrecisionEstimate

structure Format where
  exponentBits : ℕ
  mantissaBits : ℕ

def pow2 (e : ℤ) : ℚ := (2 : ℚ) ^ e

theorem pow2_pos (e : ℤ) : 0 < pow2 e := zpow_pos (by norm_num) _

theorem pow2_add (e f : ℤ) : pow2 (e + f) = pow2 e * pow2 f :=
  zpow_add₀ (by norm_num) _ _

def Format.emax (f : Format) : ℤ := (2 ^ (f.exponentBits - 1) : ℕ) - 1
def Format.emin (f : Format) : ℤ := 1 - f.emax
def Format.unit (f : Format) : ℚ := pow2 (-(f.mantissaBits : ℤ))
def Format.largest (f : Format) : ℚ := (2 - 2 * f.unit) * pow2 f.emax
def Format.spacing (f : Format) (x : ℚ) : ℚ :=
  pow2 (max f.emin (Int.log 2 |x|) - f.mantissaBits + 1)

/-- The signed floor and even lattice index cover both signs and the tie at zero. -/
def nearestGrid (x spacing : ℚ) : ℚ :=
  let t := x / spacing
  let k := ⌊t⌋
  if t < (k : ℚ) + 1 / 2 ∨ (t = (k : ℚ) + 1 / 2 ∧ k % 2 = 0) then
    (k : ℚ) * spacing
  else ((k : ℚ) + 1) * spacing

theorem nearestGrid_cast (x spacing : ℚ) :
    (nearestGrid x spacing : ℝ) = SampleConversion.nearestEven x spacing := by
  unfold nearestGrid SampleConversion.nearestEven
  dsimp only
  rw [← Rat.cast_div, Rat.floor_cast]
  let k := ⌊x / spacing⌋
  have hm : (((k : ℚ) + 1 / 2 : ℚ) : ℝ) = (k : ℝ) + 1 / 2 := by push_cast; norm_num
  have hP : (x / spacing < (k : ℚ) + 1 / 2 ∨
      x / spacing = (k : ℚ) + 1 / 2 ∧ k % 2 = 0) ↔
      (((x / spacing : ℚ) : ℝ) < (k : ℝ) + 1 / 2 ∨
       ((x / spacing : ℚ) : ℝ) = (k : ℝ) + 1 / 2 ∧ k % 2 = 0) := by
    rw [← hm, Rat.cast_lt, Rat.cast_inj]
  change (↑(if x / spacing < (k : ℚ) + 1 / 2 ∨ x / spacing = (k : ℚ) + 1 / 2 ∧ k % 2 = 0
    then (k : ℚ) * spacing else ((k : ℚ) + 1) * spacing) : ℝ) = _
  by_cases h : x / spacing < (k : ℚ) + 1 / 2 ∨ x / spacing = (k : ℚ) + 1 / 2 ∧ k % 2 = 0
  · rw [ite_eq_left h, ite_eq_left (hP.mp h)]
    push_cast
    rfl
  · rw [ite_eq_right h, ite_eq_right (fun h' => h (hP.mpr h'))]
    push_cast
    rfl

theorem nearestGrid_error (x : ℚ) {spacing : ℚ} (hs : 0 < spacing) :
    |nearestGrid x spacing - x| ≤ spacing / 2 := by
  have h := SampleConversion.nearestEven_error (x : ℝ) (show (0 : ℝ) < spacing by exact_mod_cast hs)
  rw [← nearestGrid_cast] at h
  exact_mod_cast h

theorem nearestGrid_near {x spacing : ℚ} (k : ℤ) (hs : 0 < spacing)
    (h : |x - (k : ℚ) * spacing| < spacing / 2) : nearestGrid x spacing = k * spacing := by
  have hlow : (k : ℚ) - 1 / 2 < x / spacing := by
    apply (lt_div_iff₀ hs).mpr
    linarith only [(abs_lt.mp h).1]
  have hhigh : x / spacing < (k : ℚ) + 1 / 2 := by
    apply (div_lt_iff₀ hs).mpr
    linarith only [(abs_lt.mp h).2]
  by_cases above : (k : ℚ) ≤ x / spacing
  · have hk : ⌊x / spacing⌋ = k := Int.floor_eq_iff.mpr ⟨above, by linarith⟩
    unfold nearestGrid
    dsimp only
    rw [hk, ite_eq_left (Or.inl hhigh)]
  · have hk : ⌊x / spacing⌋ = k - 1 := Int.floor_eq_iff.mpr (by push_cast; constructor <;> linarith)
    have hcmp : ((k - 1 : ℤ) : ℚ) + 1 / 2 < x / spacing := by push_cast; linarith
    unfold nearestGrid
    dsimp only
    rw [hk, ite_eq_right (by exact fun h => h.elim hcmp.not_gt (fun h => hcmp.ne h.1.symm))]
    push_cast
    ring

def Format.round (f : Format) (x : ℚ) : ℚ :=
  if x = 0 then 0 else nearestGrid x (f.spacing x)

def Format.checked (f : Format) (x : ℚ) : Option ℚ :=
  let value := f.round x
  if |value| ≤ f.largest then some value else none

/-- `cap` bounds the unrounded magnitude. The second term in the sum
    supplies half a subnormal unit, including when the true input is zero. -/
def Format.error (f : Format) (cap : ℚ) : ℚ := (cap + pow2 f.emin) * f.unit

theorem Format.error_nonneg (f : Format) {cap : ℚ} (hc : 0 ≤ cap) : 0 ≤ f.error cap :=
  mul_nonneg (add_nonneg hc (pow2_pos _).le) (pow2_pos _).le

theorem Format.round_error (f : Format) {x cap : ℚ} (hx : |x| ≤ cap) :
    |f.round x - x| ≤ f.error cap := by
  by_cases hz : x = 0
  · simpa [hz, Format.round] using f.error_nonneg ((abs_nonneg x).trans hx)
  have hlog : pow2 (Int.log 2 |x|) ≤ |x| :=
    Int.zpow_log_le_self (by decide) (abs_pos.mpr hz)
  have hmax : pow2 (max f.emin (Int.log 2 |x|)) ≤ cap + pow2 f.emin := by
    cases max_cases f.emin (Int.log 2 |x|) with
    | inl hl => rw [hl.1]; linarith only [hx, abs_nonneg x]
    | inr hr => rw [hr.1]; linarith only [hx, hlog, pow2_pos f.emin]
  have hshift : f.spacing x / 2 = pow2 (max f.emin (Int.log 2 |x|)) * f.unit := by
    rw [spacing, sub_eq_add_neg, pow2_add, pow2_add]
    norm_num [pow2, Format.unit]
  rw [Format.round, ite_eq_right hz]
  exact (nearestGrid_error _ (pow2_pos _)).trans (hshift ▸ mul_le_mul_of_nonneg_right hmax (pow2_pos _).le)

theorem Format.round_abs_le (f : Format) {x cap : ℚ} (hx : |x| ≤ cap) :
    |f.round x| ≤ cap + f.error cap := by
  have h := (abs_sub_abs_le_abs_sub (f.round x) x).trans (f.round_error hx)
  linarith

theorem Format.checked_of_bound (f : Format) {x cap : ℚ} (hx : |x| ≤ cap)
    (fits : cap + f.error cap ≤ f.largest) : f.checked x = some (f.round x) := by
  simp [Format.checked, (f.round_abs_le hx).trans fits]

theorem Format.round_near_zero (f : Format) {x : ℚ} (hx : |x| < pow2 f.emin * f.unit) :
    f.round x = 0 := by
  by_cases hz : x = 0
  · simp [Format.round, hz]
  have hmono : pow2 f.emin ≤ pow2 (max f.emin (Int.log 2 |x|)) :=
    zpow_le_zpow_right₀ (by norm_num) (le_max_left _ _)
  have hstep : pow2 f.emin * f.unit ≤ f.spacing x / 2 := by
    rw [spacing, sub_eq_add_neg, pow2_add, pow2_add]
    norm_num [pow2, Format.unit]
  rw [Format.round, ite_eq_right hz]
  have hnear : |x - (0 : ℤ) * f.spacing x| < f.spacing x / 2 := by
    simpa only [Int.cast_zero, zero_mul, sub_zero] using hx.trans_le hstep
  have hs : 0 < f.spacing x := pow2_pos _
  simpa only [Int.cast_zero, zero_mul] using nearestGrid_near 0 hs hnear

theorem Format.round_near_neg_two (f : Format) (he : f.emin ≤ 0) (hp : 3 ≤ f.mantissaBits)
    {x : ℚ} (hx : |x + 2| < f.unit) : f.round x = -2 := by
  have hu : f.unit ≤ 1 / 8 := by
    have := zpow_le_zpow_right₀ (show (1 : ℚ) ≤ 2 by norm_num)
      (show -(f.mantissaBits : ℤ) ≤ -3 by omega)
    norm_num [Format.unit, pow2] at this ⊢
    exact this
  have hxneg : x < 0 := by linarith only [(abs_lt.mp hx).2, hu]
  have hl : (1 : ℚ) ≤ |x| := by rw [abs_of_neg hxneg]; linarith only [(abs_lt.mp hx).2, hu]
  have hh : |x| < (4 : ℚ) := by rw [abs_of_neg hxneg]; linarith only [(abs_lt.mp hx).1, hu]
  have hl' : 0 ≤ Int.log 2 |x| := (Int.zpow_le_iff_le_log (by decide) (by linarith)).mp (by simpa using hl)
  have hh' : Int.log 2 |x| < 2 := (Int.lt_zpow_iff_log_lt (by decide) (by linarith [hl])).mp
    (by norm_num; exact hh)
  have hk : f.spacing x = pow2 (Int.log 2 |x| - f.mantissaBits + 1) := by
    unfold spacing
    rw [max_eq_right (he.trans hl')]
  let n := (f.mantissaBits : ℤ) - Int.log 2 |x|
  have hn : 0 ≤ n := by dsimp [n]; omega
  let k : ℤ := -(2 ^ n.toNat)
  have hkval : (k : ℚ) * f.spacing x = -2 := by
    rw [hk]
    simp only [k, Int.cast_neg, Int.cast_pow, Int.cast_ofNat]
    change -(2 ^ n.toNat : ℚ) * pow2 _ = _
    rw [← zpow_natCast, Int.toNat_of_nonneg hn, neg_mul]
    change -(pow2 n * pow2 _) = _
    rw [← pow2_add]
    dsimp [n]
    rw [show (f.mantissaBits : ℤ) - Int.log 2 |x| +
      (Int.log 2 |x| - f.mantissaBits + 1) = 1 by ring]
    norm_num [pow2]
  have hstep : f.unit ≤ f.spacing x / 2 := by
    have hs : f.spacing x / 2 = pow2 (Int.log 2 |x|) * f.unit := by
      rw [hk, sub_eq_add_neg, pow2_add, pow2_add]
      norm_num [pow2, Format.unit]
    rw [hs]
    exact le_mul_of_one_le_left (pow2_pos _).le (one_le_zpow₀ (by norm_num : (1 : ℚ) ≤ 2) hl')
  rw [Format.round, ite_eq_right hxneg.ne, ← hkval]
  exact nearestGrid_near k (pow2_pos _) (by rw [hkval, sub_neg_eq_add]; exact hx.trans_le hstep)

theorem Format.round_power (f : Format) {e : ℤ} (he : f.emin ≤ e) (hp : 1 ≤ f.mantissaBits) :
    f.round (pow2 e) = pow2 e ∧ f.round (-pow2 e) = -pow2 e := by
  let k : ℤ := 2 ^ (f.mantissaBits - 1)
  have hmag : ∀ q : ℚ, |q| = pow2 e → f.spacing q = pow2 (e - f.mantissaBits + 1) := by
    intro q hq
    have hlog : Int.log 2 (pow2 e) = e := Int.log_zpow (by decide) e
    rw [spacing, hq, hlog, max_eq_right he]
  have hk : (k : ℚ) * pow2 (e - f.mantissaBits + 1) = pow2 e := by
    simp only [k, Int.cast_pow, Int.cast_ofNat]
    change (2 ^ (f.mantissaBits - 1) : ℚ) * _ = _
    rw [← zpow_natCast, Nat.cast_sub hp]
    change pow2 _ * pow2 _ = _
    rw [← pow2_add]
    congr 1
    norm_num
  have hpos := pow2_pos e
  constructor
  · rw [Format.round, ite_eq_right hpos.ne']
    have hs := hmag (pow2 e) (abs_of_pos hpos)
    rw [hs]
    refine (nearestGrid_near k (pow2_pos _) ?_).trans hk
    rw [hk, sub_self, abs_zero]
    exact div_pos (pow2_pos _) (by norm_num)
  · rw [Format.round, ite_eq_right (neg_ne_zero.mpr hpos.ne'), hmag _ (by simp [abs_of_pos hpos])]
    have hneg : ((-k : ℤ) : ℚ) * pow2 (e - f.mantissaBits + 1) = -pow2 e := by rw [Int.cast_neg, neg_mul, hk]
    refine (nearestGrid_near (-k) (pow2_pos _) ?_).trans hneg
    rw [hneg, sub_self, abs_zero]
    exact div_pos (pow2_pos _) (by norm_num)

def Format.parameter (f : Format) (c : Parameter) : Option Parameter := do
  return ⟨← f.checked c.x, ← f.checked c.y⟩

/-- Exact squared magnitude is used for the bailout. Each scalar operation
    in the update is rounded separately, using the two old coordinates. -/
def Format.step (f : Format) (c z : Parameter) : Option Parameter := do
  let xx ← f.checked (z.x * z.x)
  let yy ← f.checked (z.y * z.y)
  let delta ← f.checked (xx - yy)
  let real ← f.checked (delta + c.x)
  let xy ← f.checked (z.x * z.y)
  let twice ← f.checked (2 * xy)
  let imag ← f.checked (twice + c.y)
  return ⟨real, imag⟩

/-- An intentionally loose cap fits every intermediate when the old point
    is within the bailout disk and the parameter magnitude is at most `cap`. -/
def operandCap (cap : ℚ) : ℚ := 1024 + 2 * cap

def Format.stepError (f : Format) (cap : ℚ) : ℚ := 8 * f.error (operandCap cap)

def Format.stepFits (f : Format) (cap : ℚ) : Prop :=
  f.error (operandCap cap) ≤ operandCap cap / 8 ∧
  operandCap cap + f.error (operandCap cap) ≤ f.largest

instance Format.stepFitsDecidable (f : Format) (cap : ℚ) : Decidable (f.stepFits cap) :=
  inferInstanceAs (Decidable (_ ∧ _))

theorem Format.step_certificate (f : Format) (c z : Parameter) {cap : ℚ}
    (hc : c.magnitude ≤ cap) (hz : ‖z.value‖ ≤ radius) (hfit : f.stepFits cap) :
    ∃ next, f.step c z = some next ∧
      norm1 (next.value - (z.value ^ 2 + c.value)) ≤ (f.stepError cap : ℝ) := by
  let m := operandCap cap
  let e := f.error m
  have hca : 0 ≤ cap := (add_nonneg (abs_nonneg _) (abs_nonneg _) : 0 ≤ c.magnitude).trans hc
  have hm : m = 1024 + 2 * cap := rfl
  have hsmall : e ≤ m / 8 := hfit.1
  have he : 0 ≤ e := f.error_nonneg (by linarith)
  have hx : |z.x| ≤ 16 := by
    have h : |(z.x : ℝ)| ≤ 16 := (Complex.abs_re_le_norm z.value).trans (hz.trans (by norm_num [radius]))
    exact_mod_cast h
  have hy : |z.y| ≤ 16 := by
    have h : |(z.y : ℝ)| ≤ 16 := (Complex.abs_im_le_norm z.value).trans (hz.trans (by norm_num [radius]))
    exact_mod_cast h
  have hprod : ∀ {u v : ℚ}, |u| ≤ 16 → |v| ≤ 16 → |u * v| ≤ 256 := by
    intro u v hu hv
    rw [abs_mul]
    exact (mul_le_mul hu hv (abs_nonneg _) (by norm_num)).trans (by norm_num)
  have check (x : ℚ) (h : |x| ≤ m) : f.checked x = some (f.round x) :=
    f.checked_of_bound h hfit.2
  have error (x : ℚ) (h : |x| ≤ m) := f.round_error h
  have habs (x : ℚ) (h : |x| ≤ m) : |f.round x| ≤ |x| + e := by
    linarith only [abs_sub_abs_le_abs_sub (f.round x) x, error x h]
  let a := z.x * z.x
  let b := z.y * z.y
  let t := z.x * z.y
  have ha : |a| ≤ 256 := hprod hx hx
  have hb : |b| ≤ 256 := hprod hy hy
  have ht : |t| ≤ 256 := hprod hx hy
  have ham : |a| ≤ m := by linarith
  have hbm : |b| ≤ m := by linarith
  have htm : |t| ≤ m := by linarith
  let r := f.round a - f.round b
  let i := 2 * f.round t
  have hr : |r| ≤ 512 + 2 * e := by linarith only [abs_sub (f.round a) (f.round b), habs a ham, habs b hbm, ha, hb]
  have hi : |i| ≤ 512 + 2 * e := by
    rw [show i = 2 * f.round t from rfl, abs_mul, abs_of_pos (by norm_num : (0 : ℚ) < 2)]
    linarith only [habs t htm, ht]
  have hrm : |r| ≤ m := by linarith
  have him : |i| ≤ m := by linarith
  let u := f.round r + c.x
  let v := f.round i + c.y
  have hcx : |c.x| ≤ cap := (le_add_of_nonneg_right (abs_nonneg c.y)).trans hc
  have hcy : |c.y| ≤ cap := (le_add_of_nonneg_left (abs_nonneg c.x)).trans hc
  have hu : |u| ≤ m := by linarith only [abs_add_le (f.round r) c.x, habs r hrm, hr, hcx, hm, hsmall, hca]
  have hv : |v| ≤ m := by linarith only [abs_add_le (f.round i) c.y, habs i him, hi, hcy, hm, hsmall, hca]
  refine ⟨⟨f.round u, f.round v⟩, ?_, ?_⟩
  · have ca := check a ham
    have cb := check b hbm
    have ct := check t htm
    have cr := check r hrm
    have ci := check i him
    have cu := check u hu
    have cv := check v hv
    dsimp only [a, b, t, r, i, u, v] at ca cb ct cr ci cu cv ⊢
    simp [Format.step, ca, cb, ct, cr, ci, cu, cv]
  · have hre : |f.round u - (a - b + c.x)| ≤ 4 * e := by
      have hu' := abs_le.mp (error u hu)
      have hr' := abs_le.mp (error r hrm)
      have ha' := abs_le.mp (error a ham)
      have hb' := abs_le.mp (error b hbm)
      dsimp [u, r] at hu' hr'
      exact abs_le.mpr ⟨by linarith, by linarith⟩
    have him' : |f.round v - (2 * t + c.y)| ≤ 4 * e := by
      have hv' := abs_le.mp (error v hv)
      have hi' := abs_le.mp (error i him)
      have ht' := abs_le.mp (error t htm)
      dsimp [v, i] at hv' hi'
      exact abs_le.mpr ⟨by linarith, by linarith⟩
    simp only [norm1, Parameter.value, Complex.sub_re, Complex.sub_im, Complex.add_re,
      Complex.add_im, pow_two, Complex.mul_re, Complex.mul_im, Format.stepError]
    rw [show (z.x : ℝ) * z.y + (z.y : ℝ) * z.x = 2 * ((z.x : ℝ) * z.y) by ring]
    have H : |f.round u - (a - b + c.x)| + |f.round v - (2 * t + c.y)| ≤ 8 * e := by linarith
    exact_mod_cast H

def roundedStates (f : Format) (c : Parameter) : ℕ → Option Parameter
  | 0 => some ⟨0, 0⟩
  | 1 => f.parameter c
  | j + 2 => do
    let parameter ← f.parameter c
    let current ← roundedStates f c (j + 1)
    f.step parameter current

def rounded (f : Format) (c : Parameter) (n : ℕ) : Option ℂ :=
  (roundedStates f c n).map Parameter.value

end FractalSharkProofs.DirectPrecision
