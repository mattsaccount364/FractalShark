module

public import FractalSharkProofs.ReferenceOrbit.MT9.Certificate
public import FractalSharkProofs.ReferenceOrbit.ScalarRebase
public import Mathlib.Data.Int.Log
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-! Absolute error of the four CPU reference sample conversions. The model
uses the IEEE MPIR extraction and nearest-even narrowing contracts. -/

@[expose] public section

namespace FractalSharkProofs.ReferenceOrbit.SampleConversion

inductive Format where
  | hdr32 | hdr64 | float32 | float64
  deriving DecidableEq

def Format.isHdr : Format → Bool
  | .hdr32 | .hdr64 => true
  | _ => false

def Format.narrows : Format → Bool
  | .hdr32 | .float32 => true
  | _ => false

/-- MPIR returns the exponent of a mantissa with magnitude in [1/2, 1). -/
noncomputable def exponent (x : ℝ) : ℤ := Int.log 2 |x| + 1

theorem exponent_of_bin {x : ℝ} {e : ℤ}
    (hlo : (2 : ℝ) ^ (e - 1) ≤ |x|) (hhi : |x| < (2 : ℝ) ^ e) : exponent x = e := by
  have hp : 0 < |x| := (zpow_pos (by norm_num) _).trans_le hlo
  have hlogLo : e - 1 ≤ Int.log 2 |x| :=
    (Int.zpow_le_iff_le_log (by decide : (1 : ℕ) < 2) hp).mp hlo
  have hlogHi : ¬ e ≤ Int.log 2 |x| :=
    fun h => (not_le_of_gt hhi) ((Int.zpow_le_iff_le_log (by decide : (1 : ℕ) < 2) hp).mpr h)
  unfold exponent
  omega

def Format.extractionShift (f : Format) (e : ℤ) : ℤ :=
  if f.isHdr then e - 53 else max (e - 53) (-1074)

def Format.narrowingShift (f : Format) (e : ℤ) : ℤ :=
  if f.isHdr then e - 24 else max (e - 24) (-149)

noncomputable def Format.extractionUnit (f : Format) (e : ℤ) : ℝ :=
  (2 : ℝ) ^ f.extractionShift e

noncomputable def Format.narrowingUnit (f : Format) (e : ℤ) : ℝ :=
  (2 : ℝ) ^ f.narrowingShift e

theorem Format.extractionUnit_pos (f : Format) (e : ℤ) : 0 < f.extractionUnit e :=
  zpow_pos (by norm_num) _

theorem Format.narrowingUnit_pos (f : Format) (e : ℤ) : 0 < f.narrowingUnit e :=
  zpow_pos (by norm_num) _

/-- Nearest-even on a fixed binary grid. The signed floor handles both
signs, including ties on the zero/subnormal boundary. -/
noncomputable def nearestEven (x unit : ℝ) : ℝ :=
  let k : ℤ := ⌊x / unit⌋
  let mid : ℝ := (k : ℝ) + 1 / 2
  if x / unit < mid ∨ (x / unit = mid ∧ k % 2 = 0) then (k : ℝ) * unit
  else ((k : ℝ) + 1) * unit

theorem nearestEven_error (x : ℝ) {unit : ℝ} (hu : 0 < unit) :
    |nearestEven x unit - x| ≤ unit / 2 := by
  let k : ℤ := ⌊x / unit⌋
  have hlo : (k : ℝ) * unit ≤ x := (le_div_iff₀ hu).mp (Int.floor_le _)
  have hhi : x < ((k : ℝ) + 1) * unit := (div_lt_iff₀ hu).mp (Int.lt_floor_add_one _)
  unfold nearestEven
  dsimp only
  split
  · rename_i h
    have hm : x ≤ ((k : ℝ) + 1 / 2) * unit :=
      (div_le_iff₀ hu).mp (h.elim le_of_lt (fun he => he.1.le))
    have hm' : x ≤ (k : ℝ) * unit + unit / 2 := by
      convert hm using 1
      ring
    exact abs_le.mpr ⟨by linarith only [hm'], by linarith only [hlo, hu]⟩
  · rename_i h
    have hm : ((k : ℝ) + 1 / 2) * unit ≤ x :=
      (le_div_iff₀ hu).mp (le_of_not_gt (fun ht => h (Or.inl ht)))
    have hm' : (k : ℝ) * unit + unit / 2 ≤ x := by
      convert hm using 1
      ring
    rw [add_mul, one_mul] at hhi ⊢
    exact abs_le.mpr ⟨by linarith only [hhi, hu], by linarith only [hm']⟩

theorem truncate_scale (x unit scale : ℝ) (hs : 0 < scale) :
    MPIR.truncate (x * scale) (unit * scale) = MPIR.truncate x unit * scale := by
  unfold MPIR.truncate
  rw [abs_mul, abs_of_pos hs, mul_div_mul_right _ _ hs.ne']
  by_cases h : x < 0
  · rw [ite_eq_left h, ite_eq_left (mul_neg_of_neg_of_pos h hs), ← mul_assoc, neg_mul]
  · rw [ite_eq_right h, ite_eq_right (not_lt_of_ge (mul_nonneg (le_of_not_gt h) hs.le)),
      mul_assoc]

theorem nearestEven_scale (x unit scale : ℝ) (hs : 0 < scale) :
    nearestEven (x * scale) (unit * scale) = nearestEven x unit * scale := by
  simp only [nearestEven, mul_div_mul_right _ _ hs.ne']
  split <;> ring

/-- Scaling a rounded mantissa by its power of two gives the same absolute
grid as scaling the unit first. Keeping the grid in sample units also
accounts for a rounded HDRx32 mantissa of magnitude one. -/
noncomputable def extract (f : Format) (e : ℤ) (x : ℝ) : ℝ :=
  MPIR.truncate x (f.extractionUnit e)

noncomputable def finish (f : Format) (e : ℤ) (intermediate : ℝ) : Option ℝ :=
  match f with
  | .hdr32 | .hdr64 =>
      if -268435454 ≤ e ∧ e ≤ 2147483646 then
        some (if f.narrows then nearestEven intermediate (f.narrowingUnit e) else intermediate)
      else none
  | .float32 =>
      let narrowed := nearestEven intermediate (f.narrowingUnit e)
      if e ≤ 1024 ∧ |narrowed| ≤ (2 : ℝ) ^ (128 : ℕ) - 2 ^ (104 : ℕ) then some narrowed else none
  | .float64 => if e ≤ 1024 then some intermediate else none

/-- Unsupported exponent/magnitude combinations cannot supply an error
certificate. Zero denotes the numerical zero, independent of its encoding. -/
noncomputable def convert (f : Format) (x : ℝ) : Option ℝ :=
  if x = 0 then some 0 else finish f (exponent x) (extract f (exponent x) x)

noncomputable def allowance (f : Format) (x : ℝ) : ℝ :=
  if x = 0 then 0
  else f.extractionUnit (exponent x) +
    if f.narrows then f.narrowingUnit (exponent x) / 2 else 0

theorem convert_zero (f : Format) : convert f 0 = some 0 := by simp [convert]

theorem finish_error {f : Format} {e : ℤ} {intermediate output : ℝ}
    (h : finish f e intermediate = some output) :
    |output - intermediate| ≤ (if f.narrows then f.narrowingUnit e / 2 else 0) := by
  cases f <;> unfold finish at h <;> split at h <;> simp_all [Format.narrows] <;>
    rw [← h.2] <;> exact nearestEven_error _ (Format.narrowingUnit_pos _ _)

theorem convert_error {f : Format} {x y : ℝ} (h : convert f x = some y) :
    |y - x| ≤ allowance f x := by
  by_cases hz : x = 0
  · subst x
    rw [convert_zero] at h
    have hy := Option.some.inj h
    subst y
    simp [allowance]
  · rw [convert, ite_eq_right hz] at h
    rw [allowance, ite_eq_right hz]
    have hh := finish_error h
    have he := (MPIR.truncate_bounds x (f.extractionUnit_pos (exponent x))).2
    have hs := abs_sub_le y (extract f (exponent x) x) x
    unfold extract at hh hs
    linarith only [hs, he, hh]

noncomputable def complexAllowance (f : Format) (z : ℂ) : ℝ :=
  allowance f z.re + allowance f z.im

theorem pair_error {f : Format} {z w : ℂ}
    (hr : convert f z.re = some w.re) (hi : convert f z.im = some w.im) :
    norm1 (w - z) ≤ complexAllowance f z := by
  exact add_le_add (convert_error hr) (convert_error hi)

theorem stored_residual_le (f : Format) (p : ScalarRebase.Prefix)
    (anchor before after : ℂ) (r : Fin p.last) (localError : ℝ)
    (hbeforeR : convert f before.re = some (p.sample r.castSucc).re)
    (hbeforeI : convert f before.im = some (p.sample r.castSucc).im)
    (hafterR : convert f after.re = some (p.sample r.succ).re)
    (hafterI : convert f after.im = some (p.sample r.succ).im)
    (hstep : norm1 (after - (before ^ 2 + anchor)) ≤ localError) :
    norm1 (p.residual anchor r) ≤
      (2 * norm1 before + complexAllowance f before) * complexAllowance f before +
        localError + complexAllowance f after := by
  apply p.residual_le_of_conversion anchor before after r
  · simpa only [norm1, Complex.sub_re, Complex.sub_im, abs_sub_comm] using
      pair_error hbeforeR hbeforeI
  · exact pair_error hafterR hafterI
  · exact hstep


/-- The IEEE extraction only merges bins when the native binary64 unit
becomes coarser in the subnormal range. It never splits an MPIR bin. -/
theorem bin_constant (f : Format) (bin : MT9.ConversionBin) {x y : ℝ}
    (normalized : bin.normalized) (hx : bin.contains x) (hy : bin.contains y)
    (sign : x < 0 ↔ y < 0) : convert f x = convert f y := by
  obtain ⟨s, e, hslo, hshi, hlo, hhi⟩ := normalized
  let q : ℝ := (2 : ℝ) ^ (e - 53)
  have hq : 0 < q := zpow_pos (by norm_num) _
  have hlo' : (2 : ℝ) ^ (e - 1) = 2 ^ (52 : ℕ) * q := by
    change (2 : ℝ) ^ (e - 1) = 2 ^ (52 : ℕ) * 2 ^ (e - 53)
    rw [← zpow_natCast (2 : ℝ) 52, ← zpow_add₀ (by norm_num : (2 : ℝ) ≠ 0)]
    congr 1
    omega
  have hhi' : (2 : ℝ) ^ e = 2 ^ (53 : ℕ) * q := by
    change (2 : ℝ) ^ e = 2 ^ (53 : ℕ) * 2 ^ (e - 53)
    rw [← zpow_natCast (2 : ℝ) 53, ← zpow_add₀ (by norm_num : (2 : ℝ) ≠ 0)]
    congr 1
    omega
  have band (z : ℝ) (hz : bin.contains z) : exponent z = e := by
    apply exponent_of_bin
    · rw [hlo']
      exact (mul_le_mul_of_nonneg_right (by exact_mod_cast hslo) hq.le).trans (hlo ▸ hz.1)
    · rw [hhi']
      exact hz.2.trans_le (hhi ▸ mul_le_mul_of_nonneg_right
        (by exact_mod_cast (Nat.succ_le_of_lt hshi)) hq.le)
  have floorBase (z : ℝ) (hz : bin.contains z) : ⌊|z| / q⌋ = (s : ℤ) := by
    apply Int.floor_eq_iff.mpr
    push_cast
    exact ⟨(le_div_iff₀ hq).mpr (hlo ▸ hz.1), (div_lt_iff₀ hq).mpr (hhi ▸ hz.2)⟩
  have hshift : e - 53 ≤ f.extractionShift e := by
    unfold Format.extractionShift
    split <;> omega
  let extra := (f.extractionShift e - (e - 53)).toNat
  let factor : ℕ := 2 ^ extra
  have hu : f.extractionUnit e = q * factor := by
    unfold Format.extractionUnit q factor
    rw [Nat.cast_pow, Nat.cast_ofNat, ← zpow_natCast (2 : ℝ), ← zpow_add₀ (by norm_num : (2 : ℝ) ≠ 0)]
    congr 1
    dsimp [extra]
    omega
  have floorExtract (z : ℝ) (hz : bin.contains z) :
      ⌊|z| / f.extractionUnit e⌋ = (s : ℤ) / (factor : ℤ) := by
    rw [hu, ← div_div, Int.floor_div_natCast, floorBase z hz]
  have nz (z : ℝ) (hz : bin.contains z) : z ≠ 0 := by
    intro he
    have h := bin.lower_pos.trans_le hz.1
    simp [he] at h
  rw [convert, convert, ite_eq_right (nz x hx), ite_eq_right (nz y hy), band x hx, band y hy]
  congr 1
  unfold extract MPIR.truncate
  rw [floorExtract x hx, floorExtract y hy]
  by_cases hneg : x < 0
  · rw [ite_eq_left hneg, ite_eq_left (sign.mp hneg)]
  · rw [ite_eq_right hneg, ite_eq_right (fun h => hneg (sign.mpr h))]

/-- Instantiate the existing diagnostic equality proof with the four casts. -/
theorem accepted_sample_eq (f : Format) {dynamic fixed : ℂ} {radius : ℝ}
    (hx : MT9.AcceptedComponent dynamic.re fixed.re radius)
    (hy : MT9.AcceptedComponent dynamic.im fixed.im radius) :
    (convert f dynamic.re, convert f dynamic.im) = (convert f fixed.re, convert f fixed.im) :=
  MT9.sample_equivalence (convert f) (bin_constant f) hx hy

theorem accepted_prefix_eq (f : Format) (exit : LoopExit) (dynamic fixed : ℕ → ℂ)
    (bound : ℕ → ℝ) (hzero : dynamic 0 = fixed 0)
    (haccepted : ∀ n ∈ exit.samples .mt9, n ∈ MT9.checkedStates exit →
      MT9.AcceptedComponent (dynamic n).re (fixed n).re (bound n) ∧
      MT9.AcceptedComponent (dynamic n).im (fixed n).im (bound n)) :
    ∀ n ∈ exit.samples .mt9,
      (convert f (dynamic n).re, convert f (dynamic n).im) =
        (convert f (fixed n).re, convert f (fixed n).im) :=
  MT9.accepted_prefix_equivalence (convert f) (bin_constant f) exit dynamic fixed bound hzero
    haccepted

end FractalSharkProofs.ReferenceOrbit.SampleConversion
