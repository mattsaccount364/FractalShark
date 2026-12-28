module

public import FractalSharkProofs.ReferenceOrbit.MT9.Certificate
public import FractalSharkProofs.ReferenceOrbit.ScalarRebase
public import Mathlib.Data.Int.Log
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-! Absolute error of the four CPU reference sample conversions. The model
keeps control extraction separate from stored nearest-even samples. -/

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

/-- The CPU restores the sign after rounding the magnitude. At a binary64
underflow the extraction unit is the final subnormal grid, so this is one
rounding even when fewer than 53 bits survive. -/
noncomputable def rounded (x unit : ℝ) : ℝ :=
  if x < 0 then -nearestEven |x| unit else nearestEven |x| unit

theorem rounded_error (x : ℝ) {unit : ℝ} (hu : 0 < unit) :
    |rounded x unit - x| ≤ unit/2 := by
  have h := nearestEven_error |x| hu
  unfold rounded
  split
  · rename_i s
    rw [abs_of_neg s] at h ⊢
    rw [show -nearestEven (-x) unit - x = -(nearestEven (-x) unit - -x) by ring, abs_neg]
    exact h
  · rename_i s
    rw [abs_of_nonneg (not_lt.mp s)] at h ⊢
    exact h

/-- The 32-bit paths retain their historical MPIR truncation followed by
nearest-even narrowing. Double and HDR double round the occupied limbs. -/
noncomputable def extract (f : Format) (e : ℤ) (x : ℝ) : ℝ :=
  if f.narrows then MPIR.truncate x (f.extractionUnit e)
  else rounded x (f.extractionUnit e)

noncomputable def finish (f : Format) (e : ℤ) (intermediate : ℝ) : Option ℝ :=
  match f with
  | .hdr32 | .hdr64 =>
      if -268435454 ≤ e ∧ e ≤ 2147483646 then
        some (if f.narrows then nearestEven intermediate (f.narrowingUnit e) else intermediate)
      else none
  | .float32 =>
      let narrowed := nearestEven intermediate (f.narrowingUnit e)
      if e ≤ 1024 ∧ |narrowed| ≤ (2 : ℝ) ^ (128 : ℕ) - 2 ^ (104 : ℕ) then some narrowed else none
  | .float64 =>
      if e ≤ 1024 ∧ |intermediate| < (2:ℝ)^(1024:ℕ) then some intermediate else none

/-- Unsupported exponent/magnitude combinations cannot supply an error
certificate. Zero denotes the numerical zero, independent of its encoding. -/
noncomputable def convert (f : Format) (x : ℝ) : Option ℝ :=
  if x = 0 then some 0 else finish f (exponent x) (extract f (exponent x) x)

noncomputable def allowance (f : Format) (x : ℝ) : ℝ :=
  if x = 0 then 0
  else if f.narrows then f.extractionUnit (exponent x) + f.narrowingUnit (exponent x) / 2
  else f.extractionUnit (exponent x) / 2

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
    have hs := abs_sub_le y (extract f (exponent x) x) x
    split
    · rename_i hn
      have he := (MPIR.truncate_bounds x (f.extractionUnit_pos (exponent x))).2
      simp only [extract,hn,ite_true] at hh hs
      linarith only [hs,he,hh]
    · rename_i hn
      have he := rounded_error x (f.extractionUnit_pos (exponent x))
      simp only [extract,hn,Bool.false_eq_true,ite_false] at hh hs
      linarith only [hs,he,hh]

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


/-- Raw control and stored publication are separate observables. The
derivative, return and escape checks see only the first projection. -/
noncomputable def control (f : Format) (x : ℝ) : Option ℝ :=
  if x = 0 then some 0 else
    finish f (exponent x) (MPIR.truncate x (f.extractionUnit (exponent x)))

noncomputable def project (f : Format) (x : ℝ) := (control f x, convert f x)

theorem narrow_unchanged {f : Format} (h : f.narrows = true) (x : ℝ) :
    convert f x = control f x := by simp only [convert,control,extract,h,ite_true]

/-- On native normal and HDR double bins the stored magnitude is the
nearer endpoint. Only an exact state may rely on endpoint tie parity. -/
private theorem rounded_on_side {x y q : ℝ} {s : ℕ}
    (hq : 0 < q) (hx : ⌊|x| / q⌋ = (s : ℤ)) (hy : ⌊|y| / q⌋ = (s : ℤ))
    (sign : x < 0 ↔ y < 0)
    (side : (|x| < (s + 1/2)*q ∧ |y| < (s + 1/2)*q) ∨
      ((s + 1/2)*q < |x| ∧ (s + 1/2)*q < |y|)) :
    rounded x q = rounded y q := by
  have h : nearestEven |x| q = nearestEven |y| q := by
    simp only [nearestEven,hx,hy,Int.cast_natCast]
    rcases side with ⟨a,b⟩ | ⟨a,b⟩
    · simp only [(div_lt_iff₀ hq).mpr a,(div_lt_iff₀ hq).mpr b,true_or,ite_true]
    · have a' := (lt_div_iff₀ hq).mpr a
      have b' := (lt_div_iff₀ hq).mpr b
      simp only [a'.not_gt,b'.not_gt,a'.ne',b'.ne',false_and,false_or,ite_false]
  simp only [rounded,h,sign]

/-- Inputs to the word encoder. Numeric equality alone would discard the
sign of underflow and the exponent of an unreduced HDR mantissa. Retain
the MPIR zero branch, sign, original binade, leading 53 bits and the two
projections. Encoding and HDR normalization can be performed afterwards. -/
abbrev ProjectionKey := Bool × Option (ℤ × ℤ) × Option ℝ × Option ℝ

noncomputable def key (f : Format) (x : ℝ) : ProjectionKey :=
  (decide (x < 0), if x = 0 then none else
    some (exponent x, ⌊|x| / (2 : ℝ) ^ (exponent x - 53)⌋), project f x)

/-- The unsplit bin suffices for the control, including any coarser
extraction grid. The double publication additionally needs the common
side of its midpoint and the normal-grid check from SupportsConversion. -/
theorem bin_key_constant (f : Format) (bin : MT9.ConversionBin) {x y : ℝ}
    (normalized : bin.normalized) (hx : bin.contains x) (hy : bin.contains y)
    (sign : x < 0 ↔ y < 0)
    (guard : f.narrows = false →
      f.extractionShift (exponent x) = exponent x - 53 ∧
      ((|x| < bin.midpoint ∧ |y| < bin.midpoint) ∨
        (bin.midpoint < |x| ∧ bin.midpoint < |y|))) :
    key f x = key f y := by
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
  have controlEq : MPIR.truncate x (f.extractionUnit e) =
      MPIR.truncate y (f.extractionUnit e) := by
    unfold MPIR.truncate
    rw [floorExtract x hx, floorExtract y hy]
    simp only [sign]
  have storedEq : extract f e x = extract f e y := by
    cases h : f.narrows
    · obtain ⟨scale,side⟩ := guard h
      rw [band x hx] at scale
      have hm : bin.midpoint = (s + 1/2)*q := by
        unfold MT9.ConversionBin.midpoint q
        rw [hlo,hhi]
        ring
      rw [hm] at side
      simp only [extract,h,Bool.false_eq_true,ite_false,Format.extractionUnit,scale]
      exact rounded_on_side hq (floorBase x hx) (floorBase y hy) sign side
    · simpa only [extract,h,ite_true] using controlEq
  have leading : ⌊|x| / (2 : ℝ) ^ (e - 53)⌋ = ⌊|y| / (2 : ℝ) ^ (e - 53)⌋ :=
    (floorBase x hx).trans (floorBase y hy).symm
  simp only [key, project, control, convert, ite_eq_right (nz x hx), ite_eq_right (nz y hy),
    band x hx, band y hy, leading, controlEq, storedEq, sign]

theorem bin_constant (f : Format) (bin : MT9.ConversionBin) {x y : ℝ}
    (normalized : bin.normalized) (hx : bin.contains x) (hy : bin.contains y)
    (sign : x < 0 ↔ y < 0)
    (guard : f.narrows = false →
      f.extractionShift (exponent x) = exponent x - 53 ∧
      ((|x| < bin.midpoint ∧ |y| < bin.midpoint) ∨
        (bin.midpoint < |x| ∧ bin.midpoint < |y|))) :
    project f x = project f y := by
  exact congrArg (fun k : ProjectionKey => k.2.2)
    (bin_key_constant f bin normalized hx hy sign guard)

/-- The certificate observes a normalized control bin. For a 64-bit
sample its two tested gaps are those of the selected half-bin. -/
inductive Certified (f : Format) (x y E : ℝ) : Prop where
  | exact (zero : E = 0) (bound : |x - y| ≤ E)
  | axis (hx : x = 0) (hy : y = 0)
  | bracket (bin : MT9.ConversionBin) (upper : Bool) (norm : bin.normalized)
      (bound : |x - y| ≤ E)
      (scale : f.narrows = false → f.extractionShift (exponent x) = exponent x - 53)
      (low : E < |x| - (if f.narrows then bin else bin.half upper).lower)
      (high : E < (if f.narrows then bin else bin.half upper).upper - |x|)

theorem accepted_key_eq {f : Format} {x y E : ℝ} (h : Certified f x y E) :
    key f x = key f y := by
  cases h with
  | exact hz hb =>
    have he := abs_le.mp hb
    exact congrArg (key f) (by linarith only [hz,he.1,he.2])
  | axis hx hy => rw [hx,hy]
  | bracket bin upper norm bound scale lo hi =>
    cases hn : f.narrows
    · simp only [hn,Bool.false_eq_true,ite_false] at lo hi
      obtain ⟨hx,hy,hs,side⟩ := MT9.half_bin_stable bound lo hi
      exact bin_key_constant f bin norm hx hy hs (fun h => ⟨scale h,side⟩)
    · simp only [hn,ite_true] at lo hi
      obtain ⟨hx,hy,hs⟩ := MT9.conversion_bin_stable bound lo hi
      exact bin_key_constant f bin norm hx hy hs (by simp [hn])

theorem accepted_component_eq {f : Format} {x y E : ℝ} (h : Certified f x y E) :
    project f x = project f y :=
  congrArg (fun k : ProjectionKey => k.2.2) (accepted_key_eq h)

/-- Equality covers both observables on both coordinates, even when a
rounded value carries to a new binade. -/
theorem accepted_sample_eq (f : Format) {dynamic fixed : ℂ} {radius : ℝ}
    (hx : Certified f dynamic.re fixed.re radius)
    (hy : Certified f dynamic.im fixed.im radius) :
    (project f dynamic.re, project f dynamic.im) = (project f fixed.re, project f fixed.im) :=
  Prod.ext (accepted_component_eq hx) (accepted_component_eq hy)

theorem accepted_prefix_eq (f : Format) (exit : LoopExit) (dynamic fixed : ℕ → ℂ)
    (bound : ℕ → ℝ) (hzero : dynamic 0 = fixed 0)
    (haccepted : ∀ n ∈ exit.samples .mt9, n ∈ MT9.checkedStates exit →
      Certified f (dynamic n).re (fixed n).re (bound n) ∧
      Certified f (dynamic n).im (fixed n).im (bound n)) :
    ∀ n ∈ exit.samples .mt9,
      (project f (dynamic n).re, project f (dynamic n).im) =
        (project f (fixed n).re, project f (fixed n).im) := by
  intro n hn
  cases n with
  | zero => rw [hzero]
  | succ n =>
    obtain ⟨hx,hy⟩ := haccepted _ hn (MT9.checked_before_publication exit (Nat.succ_pos n) hn)
    exact accepted_sample_eq f hx hy

end FractalSharkProofs.ReferenceOrbit.SampleConversion
