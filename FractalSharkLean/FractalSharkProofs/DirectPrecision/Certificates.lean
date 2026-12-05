module

public import FractalSharkProofs.DirectPrecision.Format
import Mathlib.Tactic.Positivity

/-! Executable tests for whole rectangles. Each successful test supplies an
    analytic certificate for every parameter in the rectangle. -/

@[expose] public section

namespace FractalSharkProofs.DirectPrecision

open ReferenceOrbit PrecisionEstimate

structure Region where
  x : Interval
  y : Interval

def Region.Contains (b : Region) (c : Parameter) : Prop :=
  b.x.Contains c.value.re ∧ b.y.Contains c.value.im

def Region.magnitude (b : Region) : ℚ := b.x.magnitude + b.y.magnitude
def Region.cuspDistance (b : Region) : ℚ := (b.x.sub (.point (1 / 4))).magnitude + b.y.magnitude
def Region.tipDistance (b : Region) : ℚ := (b.x.sub (.point (-2))).magnitude

theorem Region.magnitude_le {b : Region} {c : Parameter} (h : b.Contains c) :
    c.magnitude ≤ b.magnitude := by
  have hx := Interval.abs_le_magnitude h.1
  have hy := Interval.abs_le_magnitude h.2
  have hs : |(c.x : ℝ)| + |(c.y : ℝ)| ≤ (b.magnitude : ℝ) := by
    simpa [Region.magnitude, Parameter.value] using add_le_add hx hy
  exact_mod_cast hs

theorem Region.cuspDistance_le {b : Region} {c : Parameter} (h : b.Contains c) :
    norm1 (c.value - cusp) ≤ (b.cuspDistance : ℝ) := by
  have hx := Interval.abs_le_magnitude (Interval.sub_contains h.1 (Interval.point_contains (1 / 4)))
  have hy := Interval.abs_le_magnitude h.2
  simpa [cusp, norm1, Region.cuspDistance, Complex.div_re, Complex.div_im] using add_le_add hx hy

/-- Use `(r² - 4)/(r + 2) = r - 2` to get a rational lower bound above two.
    A rectangle supplies a lower bound on the numerator and an upper bound
    on the denominator, avoiding a rounded square root. -/
def Region.exteriorRadius (b : Region) : ℚ :=
  let squared := b.x.square.lo + b.y.square.lo
  if 4 < squared then 2 + (squared - 4) / (b.magnitude + 2) else 0

theorem Region.exteriorRadius_le {b : Region} {c : Parameter} (h : b.Contains c) :
    (b.exteriorRadius : ℝ) ≤ ‖c.value‖ := by
  unfold Region.exteriorRadius
  dsimp only
  split
  · rename_i hp
    have hd : 0 < ((b.x.square.lo + b.y.square.lo - 4 : ℚ) : ℝ) := by exact_mod_cast sub_pos.mpr hp
    have hs := add_le_add (Interval.square_contains h.1).1 (Interval.square_contains h.2).1
    have he : (↑b.x.square.lo : ℝ) + ↑b.y.square.lo ≤ ‖c.value‖ ^ 2 := by
      rw [← Complex.normSq_eq_norm_sq, Complex.normSq_apply]
      simpa [pow_two] using hs
    have hr : 2 < ‖c.value‖ := by push_cast at hd; nlinarith only [he, hd, norm_nonneg c.value]
    have hm : ‖c.value‖ ≤ b.magnitude := by
      apply (Complex.norm_le_abs_re_add_abs_im _).trans
      change |(c.x : ℝ)| + |(c.y : ℝ)| ≤ (b.magnitude : ℝ)
      exact_mod_cast b.magnitude_le h
    have hden : 0 < (b.magnitude : ℝ) + 2 := by linarith
    push_cast
    apply (le_sub_iff_add_le').mp
    apply (div_le_iff₀ hden).mpr
    nlinarith only [he, mul_nonneg (sub_nonneg.mpr hm) (sub_nonneg.mpr hr.le)]
  · exact_mod_cast norm_nonneg c.value

/-- The real and imaginary components are bounded separately when reasoning
    about coordinate rounding. -/
private theorem Region.components_le {b : Region} {c : Parameter} (h : b.Contains c) :
    |c.x| ≤ b.magnitude ∧ |c.y| ≤ b.magnitude := by
  have hmag := b.magnitude_le h
  exact ⟨le_trans (le_add_of_nonneg_right (abs_nonneg c.y)) hmag,
    le_trans (le_add_of_nonneg_left (abs_nonneg c.x)) hmag⟩

private theorem parameter_certificate {f : Format} {b : Region} {c : Parameter}
    (h : b.Contains c) (fit : b.magnitude + f.error b.magnitude ≤ f.largest) :
    ∃ cf, f.parameter c = some cf ∧
      norm1 (cf.value - c.value) ≤ ((2 * f.error b.magnitude : ℚ) : ℝ) := by
  have hxy := b.components_le h
  refine ⟨⟨f.round c.x, f.round c.y⟩, ?_, ?_⟩
  · simp [Format.parameter, f.checked_of_bound hxy.1 fit, f.checked_of_bound hxy.2 fit]
  · change |(f.round c.x : ℝ) - (c.x : ℝ)| + |(f.round c.y : ℝ) - (c.y : ℝ)| ≤ _
    exact_mod_cast (show |f.round c.x - c.x| + |f.round c.y - c.y| ≤ 2 * f.error b.magnitude by
      linarith only [f.round_error hxy.1, f.round_error hxy.2])

private theorem rounded_zero (f : Format) (c : Parameter) : rounded f c 0 = some 0 := by
  simp [rounded, roundedStates, Parameter.value]
  apply Complex.ext <;> simp

private theorem rounded_first {f : Format} {c cf : Parameter} (h : f.parameter c = some cf) :
    rounded f c 1 = some cf.value := by simp [rounded, roundedStates, h]

private theorem rounded_next {f : Format} {c cf : Parameter} {j : ℕ} {w : ℂ} {cap : ℚ}
    (h : f.parameter c = some cf) (hj : 1 ≤ j) (hw : rounded f c j = some w)
    (hf : cf.magnitude ≤ cap) (hwr : ‖w‖ ≤ radius) (fit : f.stepFits cap) :
    ∃ v, rounded f c (j + 1) = some v ∧
      norm1 (v - (w ^ 2 + cf.value)) ≤ (f.stepError cap : ℝ) := by
  cases hs : roundedStates f c j with
  | none => simp [rounded, hs] at hw
  | some p =>
    have hwp : p.value = w := by simpa [rounded, hs] using hw
    rw [← hwp] at hwr ⊢
    obtain ⟨q, hq, he⟩ := f.step_certificate cf p hf hwr fit
    refine ⟨q.value, ?_, he⟩
    cases j with
    | zero => omega
    | succ j => simp [rounded, roundedStates, h, hs, hq]

private theorem center_error {w target actual : ℂ} {e d : ℝ}
    (h : norm1 (w - target) ≤ e) (hp : norm1 (target - actual) ≤ d) :
    norm1 (w - actual) ≤ e + d :=
  (norm1_sub_triangle _ _ _).trans (add_le_add h hp)

theorem exact_at_cusp (c : Parameter) (cap : ℕ) {d : ℝ}
    (hd : norm1 (c.value - cusp) ≤ d) (hcap : 4 * (cap : ℝ) ^ 2 * d ≤ 1) :
    outcome (fun j => some (orbit c.value j)) cap = some cap := by
  apply cusp_certificate _ cap ((norm1_nonneg _).trans hd) hcap rfl
  intro j w hw _
  have hw' : orbit c.value j = w := Option.some.inj hw
  refine ⟨orbit c.value (j + 1), rfl, ?_⟩
  rw [orbit, hw', add_sub_add_left_eq_sub]
  exact hd

theorem rounded_at_cusp {f : Format} {c cf : Parameter} {cap : ℚ} (limit : ℕ)
    (hcf : f.parameter c = some cf) (hm : cf.magnitude ≤ cap) (fit : f.stepFits cap)
    {d : ℝ} (hparam : norm1 (cf.value - cusp) ≤ d)
    (hd : 4 * (limit : ℝ) ^ 2 * ((f.stepError cap : ℝ) + d) ≤ 1) :
    outcome (rounded f c) limit = some limit := by
  have he : (0 : ℝ) ≤ f.stepError cap := by
    have h := (add_nonneg (abs_nonneg _) (abs_nonneg _) : 0 ≤ cf.magnitude).trans hm
    exact_mod_cast mul_nonneg (show (0 : ℚ) ≤ 8 by norm_num)
      (f.error_nonneg (show 0 ≤ operandCap cap by unfold operandCap; positivity))
  apply cusp_certificate _ limit (add_nonneg he ((norm1_nonneg _).trans hparam)) hd (rounded_zero f c)
  intro j w hw hsize
  cases j with
  | zero =>
    have hzero := Option.some.inj ((rounded_zero f c).symm.trans hw)
    refine ⟨cf.value, rounded_first hcf, ?_⟩
    simp [← hzero]
    linarith
  | succ j =>
    obtain ⟨v, hv, hvE⟩ := rounded_next hcf (by omega) hw hm
      ((Complex.norm_le_abs_re_add_abs_im _).trans (hsize.trans (by norm_num [radius]))) fit
    refine ⟨v, hv, center_error hvE ?_⟩
    simpa only [add_sub_add_left_eq_sub] using hparam

private theorem deadline_sound {a : ℚ} (ha : 0 < a) :
    (16 : ℝ) < (a : ℝ) * 4 ^ (Int.log 4 (16 / a) + 1).toNat := by
  have h := Int.lt_zpow_succ_log_self (by decide : 1 < (4 : ℕ)) (16 / a)
  norm_num at h
  have h' := h.trans_le (zpow_le_zpow_right₀ (by norm_num : (1 : ℚ) ≤ 4)
    (Int.self_le_toNat _))
  rw [zpow_natCast] at h'
  have hq := (div_lt_iff₀ ha).mp h'
  rw [mul_comm] at hq
  exact_mod_cast hq

def exteriorDeadline (a : ℚ) : ℕ := (Int.log 4 (16 / a) + 1).toNat + 1

private theorem exterior_count {z : ℕ → Option ℂ} {c : ℂ} {r eta a : ℚ} {cap count : ℕ}
    (hr : 2 ≤ r) (hcr : (r : ℝ) ≤ ‖c‖) (ha : 0 < a) (hs : a + eta ≤ r * (r - 2))
    (first : z 1 = some c)
    (step : ∀ j w v, 1 ≤ j → z j = some w → ‖w‖ ≤ radius → z (j + 1) = some v →
      ‖v - (w ^ 2 + c)‖ ≤ (eta : ℝ)) (ho : outcome z cap = some count) :
    count ≤ min cap (exteriorDeadline a) := by
  have hs' : (a : ℝ) + eta ≤ ‖c‖ * (‖c‖ - 2) := by
    have h₁ : (a : ℝ) + eta ≤ (r : ℝ) * ((r : ℝ) - 2) := by exact_mod_cast hs
    have hr' : (2 : ℝ) ≤ r := by exact_mod_cast hr
    exact h₁.trans (mul_le_mul hcr (by linarith) (by linarith) (norm_nonneg _))
  have hrad : (2 : ℝ) ≤ ‖c‖ := le_trans (by exact_mod_cast hr) hcr
  obtain ⟨j, hj, hb⟩ := exterior_event z c (Int.log 4 (16 / a) + 1).toNat
    (by exact_mod_cast ha) hrad hs' first step (deadline_sound ha)
  have hc := count_le_cap ho
  refine le_min hc ?_
  by_cases h : j < cap
  · exact (count_le_of_bad h hb ho).trans (by unfold exteriorDeadline; omega)
  · unfold exteriorDeadline
    omega

inductive Reason where
  | cusp | trap | tip | immediate | exterior | mixed | range
  | periodicTrap | safePrefix | checkedEscape | searchBudget | referenceMargin
  deriving DecidableEq, Repr

structure CountRange where
  lo : ℕ
  hi : ℕ
  reason : Reason
  deriving DecidableEq, Repr

/-- The sentinel `cap + 1` represents arithmetic overflow. -/
def CountRange.Covers (bounds : CountRange) (cap : ℕ) (observed : Option ℕ) : Prop :=
  bounds.lo ≤ observed.getD (cap + 1) ∧ observed.getD (cap + 1) ≤ bounds.hi

def exactBounds (b : Region) (cap : ℕ) : CountRange :=
  let r := b.exteriorRadius
  if 16 < r then ⟨0, 0, .immediate⟩
  else if 2 < r then ⟨0, min cap (exteriorDeadline (r * (r - 2))), .exterior⟩
  else if b.magnitude ≤ 1 / 4 then ⟨cap, cap, .trap⟩
  else if 4 * (cap : ℚ) ^ 2 * b.cuspDistance ≤ 1 then ⟨cap, cap, .cusp⟩
  else ⟨0, cap, .mixed⟩

theorem exactBounds_sound (b : Region) {c : Parameter} (hc : b.Contains c) (cap : ℕ) :
    (exactBounds b cap).Covers cap (outcome (fun j => some (orbit c.value j)) cap) := by
  have hsome := no_overflow (fun j => some (orbit c.value j)) cap
    ⟨0, rfl, by norm_num [radius]⟩ (by simp)
  obtain ⟨count, hcount⟩ := Option.isSome_iff_exists.mp hsome
  rw [hcount]
  have hcap := count_le_cap hcount
  unfold exactBounds CountRange.Covers
  simp only [Option.getD_some]
  have hr := b.exteriorRadius_le hc
  split
  · rename_i h
    have hb : ¬ Good (some (orbit c.value 1)) := by
      have h' : (16 : ℝ) < b.exteriorRadius := by exact_mod_cast h
      simpa [Good, orbit, radius] using (h'.trans_le hr).not_ge
    exact ⟨Nat.zero_le _, if hp : 0 < cap then count_le_of_bad hp hb hcount else by omega⟩
  · split
    · rename_i h
      have hs : 0 < b.exteriorRadius * (b.exteriorRadius - 2) := by positivity
      refine ⟨Nat.zero_le _, exterior_count (eta := 0) h.le hr hs (by simp)
        (show some (orbit c.value 1) = some c.value by simp [orbit]) ?_ hcount⟩
      intro j w v _ hw _ hv
      cases hw
      cases hv
      simp [orbit]
    · split
      · rename_i h
        have hc' : norm1 c.value ≤ 1 / 4 := by
          rw [← Parameter.magnitude_eq]
          have H : (c.magnitude : ℝ) ≤ ((1 / 4 : ℚ) : ℝ) := by exact_mod_cast (b.magnitude_le hc).trans h
          simpa using H
        have safe : ∀ j, norm1 (orbit c.value j) ≤ 1 / 2 := by
          intro j
          induction j with
          | zero => simp [orbit]
          | succ j ih =>
            rw [orbit, pow_two]
            exact (norm1_add_le _ _).trans (by
              have H := (norm1_mul_le (orbit c.value j) (orbit c.value j)).trans
                (mul_le_mul ih ih (norm1_nonneg _) (by norm_num))
              linarith)
        have he := outcome_of_good (fun j => some (orbit c.value j)) cap
          (fun j _ => ⟨_, rfl, (Complex.norm_le_abs_re_add_abs_im _).trans
            ((safe _).trans (by norm_num [radius]))⟩)
        rw [hcount] at he
        simp [Option.some.inj he]
      · split
        · rename_i h
          have he := exact_at_cusp c cap (b.cuspDistance_le hc) (by exact_mod_cast h)
          rw [hcount] at he
          simp [Option.some.inj he]
        · exact ⟨Nat.zero_le _, hcap⟩

def roundedBounds (f : Format) (b : Region) (cap : ℕ) : CountRange :=
  let m := b.magnitude
  let parameterError := 2 * f.error m
  let actualCap := m + parameterError
  let a := b.exteriorRadius - parameterError
  let localError := f.stepError actualCap
  if f.emin ≤ 0 ∧ 3 ≤ f.mantissaBits ∧ 4 ≤ f.largest ∧
      b.tipDistance < f.unit ∧ b.y.magnitude < pow2 f.emin * f.unit then
    ⟨cap, cap, .tip⟩
  else if m + f.error m ≤ f.largest then
    if 16 < a then ⟨0, 0, .immediate⟩
    else if f.stepFits actualCap then
      if 4 * (cap : ℚ) ^ 2 * (localError + b.cuspDistance + parameterError) ≤ 1 then
        ⟨cap, cap, .cusp⟩
      else if 2 < a ∧ 0 < a * (a - 2) - localError then
        ⟨0, min cap (exteriorDeadline (a * (a - 2) - localError)), .exterior⟩
      else ⟨0, cap, .mixed⟩
    else ⟨0, cap + 1, .range⟩
  else ⟨0, cap + 1, .range⟩

private theorem fallback_sound (z : ℕ → Option ℂ) (cap : ℕ) :
    (⟨0, cap + 1, .range⟩ : CountRange).Covers cap (outcome z cap) := by
  cases h : outcome z cap with
  | none => simp [CountRange.Covers]
  | some count => exact ⟨Nat.zero_le _, (count_le_cap h).trans (Nat.le_succ _)⟩

/-- Once both components land in the bin for `-2 + 0i`, the represented
    states are in `{0, -2, 2}`. These constants and their products fit the
    format, so the recurrence preserves the set indefinitely. -/
private theorem rounded_tip {f : Format} {b : Region} {c : Parameter} (hc : b.Contains c) (cap : ℕ)
    (he : f.emin ≤ 0) (hp : 3 ≤ f.mantissaBits) (hmax : 4 ≤ f.largest)
    (hx : b.tipDistance < f.unit) (hy : b.y.magnitude < pow2 f.emin * f.unit) :
    outcome (rounded f c) cap = some cap := by
  let left : Parameter := ⟨-2, 0⟩
  let right : Parameter := ⟨2, 0⟩
  have hd := Interval.abs_le_magnitude (Interval.sub_contains hc.1 (Interval.point_contains (-2)))
  have hcast : f.parameter c = some left := by
    have hr := f.round_near_neg_two he hp (show |c.x + 2| < f.unit by
      have H : |c.x - (-2 : ℚ)| ≤ b.tipDistance := by
        have H' : |(c.x : ℝ) - (-2 : ℝ)| ≤ (b.tipDistance : ℝ) := by
          simpa [Region.tipDistance, Parameter.value] using hd
        exact_mod_cast H'
      simpa only [sub_neg_eq_add] using H.trans_lt hx)
    have hi := f.round_near_zero ((show |c.y| ≤ b.y.magnitude by
      have H : |(c.y : ℝ)| ≤ (b.y.magnitude : ℝ) := Interval.abs_le_magnitude hc.2
      exact_mod_cast H).trans_lt hy)
    simp [Format.parameter, Format.checked, hr, hi, left, show (2 : ℚ) ≤ f.largest by linarith,
      show (0 : ℚ) ≤ f.largest by linarith]
  have hpow1 := f.round_power (e := 1) (by omega) (by omega)
  have hpow2 := f.round_power (e := 2) (by omega) (by omega)
  have r0 : f.checked 0 = some 0 := by simp [Format.checked, Format.round, show (0 : ℚ) ≤ f.largest by linarith]
  have r2 : f.checked 2 = some 2 := by
    have h : f.round 2 = 2 := by simpa [pow2] using hpow1.1
    simp [Format.checked, h, show (2 : ℚ) ≤ f.largest by linarith]
  have r4 : f.checked 4 = some 4 := by
    have h : f.round 4 = 4 := by norm_num [pow2] at hpow2; exact hpow2.1
    simp [Format.checked, h, hmax]
  have hsLeft : f.step left left = some right := by norm_num [Format.step, left, right, r4, r0, r2]
  have hsRight : f.step left right = some right := by norm_num [Format.step, left, right, r4, r0, r2]
  have hstate : ∀ j, roundedStates f c (j + 1) = some left ∨ roundedStates f c (j + 1) = some right := by
    intro j
    induction j with
    | zero => exact Or.inl hcast
    | succ j ih =>
      rcases ih with ih | ih
      · exact Or.inr (by simp [roundedStates, hcast, ih, hsLeft])
      · exact Or.inr (by simp [roundedStates, hcast, ih, hsRight])
  apply outcome_of_good
  intro j _
  rcases hstate j with hl | hr
  · exact ⟨left.value, by simp [rounded, hl], (Complex.norm_le_abs_re_add_abs_im _).trans
      (by norm_num [left, Parameter.value, radius])⟩
  · exact ⟨right.value, by simp [rounded, hr], (Complex.norm_le_abs_re_add_abs_im _).trans
      (by norm_num [right, Parameter.value, radius])⟩

theorem roundedBounds_sound (f : Format) (b : Region) {c : Parameter} (hc : b.Contains c) (cap : ℕ) :
    (roundedBounds f b cap).Covers cap (outcome (rounded f c) cap) := by
  unfold roundedBounds
  dsimp only
  split
  · rename_i h
    rw [rounded_tip hc cap h.1 h.2.1 h.2.2.1 h.2.2.2.1 h.2.2.2.2]
    exact ⟨le_rfl, le_rfl⟩
  · split
    · rename_i fit
      obtain ⟨cf, hf, herr⟩ := parameter_certificate hc fit
      let pe : ℚ := 2 * f.error b.magnitude
      let m := b.magnitude + pe
      have hd := (Complex.norm_le_abs_re_add_abs_im _).trans herr
      have ht := abs_norm_sub_norm_le cf.value c.value
      have hR : ((b.exteriorRadius - pe : ℚ) : ℝ) ≤ ‖cf.value‖ := by
        push_cast
        linarith only [(abs_le.mp (ht.trans hd)).1, b.exteriorRadius_le hc]
      have hcf : cf.magnitude ≤ m := by
        have H := norm1_sub_triangle cf.value c.value 0
        rw [sub_zero, sub_zero] at H
        have h := H.trans (add_le_add herr (show norm1 c.value ≤ b.magnitude by
          rw [← Parameter.magnitude_eq]; exact_mod_cast b.magnitude_le hc))
        exact_mod_cast (by simpa [m, pe, Parameter.magnitude_eq, add_comm] using h :
          (cf.magnitude : ℝ) ≤ m)
      split
      · rename_i h
        by_cases hp : cap = 0
        · subst cap; simp [outcome, CountRange.Covers]
        · have hb : ¬ Good (rounded f c 1) := by
            rw [rounded_first hf]
            have h' : (16 : ℝ) < (b.exteriorRadius - pe : ℚ) := by exact_mod_cast h
            simpa [Good, radius] using (h'.trans_le hR).not_ge
          have hex : ∃ j < cap, ¬ Good (rounded f c (j + 1)) := ⟨0, Nat.pos_of_ne_zero hp, hb⟩
          classical
          have hmin : Nat.find hex = 0 := Nat.eq_zero_of_le_zero
            (Nat.find_min' hex ⟨Nat.pos_of_ne_zero hp, hb⟩)
          simp [outcome, dite_eq_left hex, hmin, rounded_first hf, CountRange.Covers]
      · split
        · rename_i stepFit
          have next j (h : Good (rounded f c j)) : (rounded f c (j + 1)).isSome := by
            cases j with
            | zero => simp [rounded_first hf]
            | succ j =>
              obtain ⟨w, hw, hwr⟩ := h
              obtain ⟨v, hv, _⟩ := rounded_next hf (by omega) hw hcf hwr stepFit
              simp [hv]
          have hsome := no_overflow (rounded f c) cap ⟨0, rounded_zero f c, by norm_num [radius]⟩ next
          obtain ⟨count, hcount⟩ := Option.isSome_iff_exists.mp hsome
          rw [hcount]
          split
          · rename_i h
            have hparam : norm1 (cf.value - cusp) ≤ ((b.cuspDistance + pe : ℚ) : ℝ) := by
              push_cast
              linarith only [norm1_sub_triangle cf.value c.value cusp, herr, b.cuspDistance_le hc]
            have hcert := rounded_at_cusp cap hf hcf stepFit hparam (by
              have H : 4 * (cap : ℝ) ^ 2 * ((f.stepError m : ℝ) + (b.cuspDistance : ℝ) + pe) ≤ 1 := by
                exact_mod_cast h
              push_cast
              linarith only [H])
            rw [hcount] at hcert
            simp [CountRange.Covers, Option.some.inj hcert]
          · split
            · rename_i h
              refine ⟨Nat.zero_le _, exterior_count (eta := f.stepError m) h.1.le hR h.2 (by dsimp [m, pe]; linarith)
                (rounded_first hf) ?_ hcount⟩
              intro j w v hj hw hwR hv
              obtain ⟨z, hz, hzerr⟩ := rounded_next hf hj hw hcf hwR stepFit
              have heq := Option.some.inj (hz.symm.trans hv)
              exact (Complex.norm_le_abs_re_add_abs_im _).trans (heq ▸ hzerr)
            · exact ⟨Nat.zero_le _, count_le_cap hcount⟩
        · exact fallback_sound _ _
    · exact fallback_sound _ _

/-- Uniform residual against the exact parameter, including its initial cast.
    Absence of a value means the finite range of the scalar update was not proved. -/
def roundedResidual (f : Format) (b : Region) : Option ℚ :=
  let pe := 2 * f.error b.magnitude
  let m := b.magnitude + pe
  if b.magnitude + f.error b.magnitude ≤ f.largest ∧ f.stepFits m then
    some (pe + f.stepError m)
  else none

theorem roundedResidual_sound (f : Format) (b : Region) {c : Parameter} (hc : b.Contains c)
    {eta : ℚ} (h : roundedResidual f b = some eta) :
    rounded f c 0 = some 0 ∧ ∀ j w, rounded f c j = some w → ‖w‖ ≤ radius →
      ∃ v, rounded f c (j + 1) = some v ∧ ‖v - (w ^ 2 + c.value)‖ ≤ (eta : ℝ) := by
  unfold roundedResidual at h
  dsimp only at h
  split at h
  · rename_i fits
    cases h
    obtain ⟨cf, hf, herr⟩ := parameter_certificate hc fits.1
    have hcf : cf.magnitude ≤ b.magnitude + 2 * f.error b.magnitude := by
      have htri := norm1_sub_triangle cf.value c.value 0
      rw [sub_zero, sub_zero, ← Parameter.magnitude_eq, ← Parameter.magnitude_eq] at htri
      have hc' : (c.magnitude : ℝ) ≤ b.magnitude := by exact_mod_cast b.magnitude_le hc
      exact_mod_cast (show (cf.magnitude : ℝ) ≤ (b.magnitude : ℝ) + (2 * f.error b.magnitude : ℚ) by
        linarith only [htri, hc', herr])
    refine ⟨rounded_zero f c, ?_⟩
    intro j w hw hwr
    cases j with
    | zero =>
      have he : w = 0 := Option.some.inj (hw.symm.trans (rounded_zero f c))
      subst w
      have hm : 0 ≤ b.magnitude + 2 * f.error b.magnitude :=
        (add_nonneg (abs_nonneg _) (abs_nonneg _) : 0 ≤ cf.magnitude).trans hcf
      have he' : (0 : ℝ) ≤ f.stepError (b.magnitude + 2 * f.error b.magnitude) := by
        exact_mod_cast mul_nonneg (by norm_num : (0 : ℚ) ≤ 8)
          (f.error_nonneg (show 0 ≤ operandCap _ by unfold operandCap; positivity))
      refine ⟨cf.value, rounded_first hf, ?_⟩
      push_cast at herr ⊢
      simp only [zero_pow (by decide : (2 : ℕ) ≠ 0), zero_add]
      linarith only [(Complex.norm_le_abs_re_add_abs_im _).trans herr, he']
    | succ j =>
      obtain ⟨v, hv, he⟩ := rounded_next hf (by omega) hw hcf hwr fits.2
      refine ⟨v, hv, ?_⟩
      apply (Complex.norm_le_abs_re_add_abs_im _).trans
      have hparam : norm1 (w ^ 2 + cf.value - (w ^ 2 + c.value)) ≤ ((2 * f.error b.magnitude : ℚ) : ℝ) := by
        rw [add_sub_add_left_eq_sub]
        exact herr
      have ht := center_error he hparam
      change norm1 (v - (w ^ 2 + c.value)) ≤ _
      push_cast at ht ⊢
      linarith only [ht]
  · contradiction

end FractalSharkProofs.DirectPrecision
