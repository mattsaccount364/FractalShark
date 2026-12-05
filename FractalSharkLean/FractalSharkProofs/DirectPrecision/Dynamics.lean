module

public import FractalSharkProofs.ReferenceOrbit.ArithmeticEnclosure
public import Mathlib.Analysis.Complex.Norm
import Mathlib.Tactic.Positivity

/-! Direct escape counts and analytic certificates. The sequence is a proof
    model. The executable only evaluates the hypotheses of the certificates. -/

@[expose] public section

namespace FractalSharkProofs.DirectPrecision

open ReferenceOrbit

def radius : ℝ := 16

def Good (z : Option ℂ) : Prop := ∃ w, z = some w ∧ ‖w‖ ≤ radius

/-- The first attempted update that overflows or leaves the closed bailout
    disk preempts the count increment. A missing count denotes overflow. -/
noncomputable def outcome (z : ℕ → Option ℂ) (cap : ℕ) : Option ℕ := by
  classical
  exact if h : ∃ j, j < cap ∧ ¬ Good (z (j + 1)) then
    (z (Nat.find h + 1)).map fun _ => Nat.find h
  else some cap

theorem outcome_of_good (z : ℕ → Option ℂ) (cap : ℕ)
    (h : ∀ j < cap, Good (z (j + 1))) : outcome z cap = some cap := by
  unfold outcome
  split
  · rename_i hex
    obtain ⟨j, hj, hn⟩ := hex
    exact (hn (h j hj)).elim
  · rfl

theorem count_le_cap {z : ℕ → Option ℂ} {cap count : ℕ}
    (h : outcome z cap = some count) : count ≤ cap := by
  classical
  unfold outcome at h
  split at h
  · rename_i hex
    have hidx := (Nat.find_spec hex).1
    cases hs : z (Nat.find hex + 1) with
    | none => simp [hs] at h
    | some _ => simp_all; omega
  · simpa using (Option.some.inj h).ge

theorem no_overflow (z : ℕ → Option ℂ) (cap : ℕ) (initial : Good (z 0))
    (next : ∀ j, Good (z j) → (z (j + 1)).isSome) : (outcome z cap).isSome := by
  classical
  unfold outcome
  split
  · rename_i hex
    have hgood : Good (z (Nat.find hex)) := by
      cases hj : Nat.find hex with
      | zero => simpa [hj] using initial
      | succ j =>
        have hcap := (Nat.find_spec hex).1
        rw [hj] at hcap
        by_contra hn
        have hmin := Nat.find_min' hex ⟨Nat.lt_of_succ_lt hcap, hn⟩
        omega
    simpa using next (Nat.find hex) hgood
  · rfl

theorem count_le_of_bad {z : ℕ → Option ℂ} {cap j count : ℕ}
    (hj : j < cap) (hbad : ¬ Good (z (j + 1))) (h : outcome z cap = some count) :
    count ≤ j := by
  classical
  have hex : ∃ i, i < cap ∧ ¬ Good (z (i + 1)) := ⟨j, hj, hbad⟩
  have hmin := Nat.find_min' hex ⟨hj, hbad⟩
  unfold outcome at h
  rw [dite_eq_left hex] at h
  cases hs : z (Nat.find hex + 1) <;> simp_all

noncomputable abbrev cusp : ℂ := 1 / 4

theorem cusp_safe (n : ℕ) : norm1 (orbit cusp n) ≤ 1 / 2 := by
  induction n with
  | zero => simp [orbit]
  | succ n ih =>
    rw [orbit]
    have h := norm1_add_le (orbit cusp n ^ 2) cusp
    have hs : norm1 (orbit cusp n ^ 2) ≤ (1 / 2 : ℝ) ^ 2 := by
      rw [pow_two, pow_two]
      exact (norm1_mul_le _ _).trans (mul_le_mul ih ih (norm1_nonneg _) (by norm_num))
    have hc : norm1 cusp = 1 / 4 := by norm_num [cusp, norm1, Complex.div_re, Complex.div_im]
    linarith

theorem cusp_step (z w : ℂ) {n : ℕ} {d : ℝ}
    (h : norm1 (w - (z ^ 2 + cusp)) ≤ d) :
    norm1 (w - orbit cusp (n + 1)) ≤
      (1 + norm1 (z - orbit cusp n)) * norm1 (z - orbit cusp n) + d := by
  have hs := sq_error (orbit cusp n) z
  have hrev := norm1_sub_reverse (orbit cusp n) z
  rw [hrev, norm1_sub_reverse (orbit cusp n ^ 2) (z ^ 2)] at hs
  have ht := norm1_sub_triangle w (z ^ 2 + cusp) (orbit cusp (n + 1))
  rw [orbit, add_sub_add_right_eq_sub] at ht
  have hm := mul_le_mul_of_nonneg_right
    (show 2 * norm1 (orbit cusp n) + norm1 (z - orbit cusp n) ≤
      1 + norm1 (z - orbit cusp n) by linarith [cusp_safe n])
    (norm1_nonneg (z - orbit cusp n))
  rw [orbit]
  linarith only [ht, h, hs, hm]

/-- A comparison against the cusp's invariant radius yields a finite-time
    certificate on both sides of the edge. The bound uses the cap in one
    inequality, even when it is much larger than the screen dimensions. -/
theorem cusp_certificate (z : ℕ → Option ℂ) (cap : ℕ) {d : ℝ}
    (hd : 0 ≤ d) (hcap : 4 * (cap : ℝ) ^ 2 * d ≤ 1) (hzero : z 0 = some 0)
    (hstep : ∀ j w, z j = some w → norm1 w ≤ 1 →
      ∃ v, z (j + 1) = some v ∧ norm1 (v - (w ^ 2 + cusp)) ≤ d) :
    outcome z cap = some cap := by
  have distance : ∀ j ≤ cap, ∃ w, z j = some w ∧
      norm1 (w - orbit cusp j) ≤ 2 * (j : ℝ) * d ∧ norm1 w ≤ 1 := by
    intro j
    induction j with
    | zero => exact fun _ => ⟨0, hzero, by simp [orbit], by simp⟩
    | succ j ih =>
      intro hj
      obtain ⟨w, hw, hdist, hwsize⟩ := ih (by omega)
      obtain ⟨v, hv, hvstep⟩ := hstep j w hw hwsize
      have hnon := norm1_nonneg (w - orbit cusp j)
      have hj' : (j : ℝ) ≤ cap := by exact_mod_cast (show j ≤ cap by omega)
      have hnext' : (j : ℝ) + 1 ≤ cap := by exact_mod_cast hj
      have hsquare := mul_le_mul_of_nonneg_right
        (pow_le_pow_left₀ (show 0 ≤ (j : ℝ) by positivity) hj' 2) (show 0 ≤ 4 * d by positivity)
      have hs : (2 * (j : ℝ) * d) ^ 2 ≤ d := by
        have h := mul_le_mul_of_nonneg_right (show 4 * (j : ℝ) ^ 2 * d ≤ 1 by linarith) hd
        nlinarith only [h]
      have hvdist : norm1 (v - orbit cusp (j + 1)) ≤ 2 * ((j : ℝ) + 1) * d := by
        have hsq := pow_le_pow_left₀ hnon hdist 2
        nlinarith only [cusp_step w v (n := j) hvstep, hdist, hsq, hs]
      have hcapPos : (1 : ℝ) ≤ cap := by exact_mod_cast (show 1 ≤ cap by omega)
      have hl : 4 * ((j : ℝ) + 1) * d ≤ 1 := by
        apply le_trans (mul_le_mul_of_nonneg_right _ hd) hcap
        nlinarith only [hnext', hcapPos, mul_nonneg (show 0 ≤ (cap : ℝ) by positivity)
          (sub_nonneg.mpr hcapPos)]
      have hnorm := norm1_sub_triangle v (orbit cusp (j + 1)) 0
      rw [sub_zero, sub_zero] at hnorm
      exact ⟨v, hv, by simpa using hvdist, by linarith [cusp_safe (j + 1)]⟩
  apply outcome_of_good
  intro j hj
  obtain ⟨w, hw, _, hsize⟩ := distance (j + 1) (by omega)
  exact ⟨w, hw, (Complex.norm_le_abs_re_add_abs_im w).trans (hsize.trans (by norm_num [radius]))⟩

/-- Past radius two, a positive radial surplus grows by at least four
    per step. `a` already deducts the local rounding residual. -/
theorem exterior_event (z : ℕ → Option ℂ) (c : ℂ) {a eta : ℝ} (k : ℕ)
    (ha : 0 < a) (hr : 2 ≤ ‖c‖) (hs : a + eta ≤ ‖c‖ * (‖c‖ - 2))
    (hfirst : z 1 = some c)
    (hstep : ∀ j w v, 1 ≤ j → z j = some w → ‖w‖ ≤ radius →
      z (j + 1) = some v → ‖v - (w ^ 2 + c)‖ ≤ eta)
    (hdeadline : radius < a * 4 ^ k) : ∃ j < k + 2, ¬ Good (z (j + 1)) := by
  by_contra hn
  push Not at hn
  have grow : ∀ i ≤ k, ∃ w, z (i + 2) = some w ∧ ‖w‖ ≤ radius ∧
      ‖c‖ + a * 4 ^ i ≤ ‖w‖ := by
    have step {j : ℕ} {w v : ℂ} (hj : 1 ≤ j) (hw : z j = some w) (hwr : ‖w‖ ≤ radius)
        (hv : z (j + 1) = some v) (hcr : ‖c‖ ≤ ‖w‖) :
        4 * (‖w‖ - ‖c‖) + a ≤ ‖v‖ - ‖c‖ := by
      have hlocal := hstep j w v hj hw hwr hv
      have ht := norm_sub_le (w ^ 2 + c) c
      rw [add_sub_cancel_right, Complex.norm_pow] at ht
      have hu := norm_add_le v ((w ^ 2 + c) - v)
      rw [show v + (w ^ 2 + c - v) = w ^ 2 + c by ring, norm_sub_rev] at hu
      have hprod := mul_nonneg (sub_nonneg.mpr hcr) (show 0 ≤ ‖w‖ + ‖c‖ - 4 by linarith)
      nlinarith only [hlocal, ht, hu, hprod, hs]
    intro i
    induction i with
    | zero =>
      intro _
      obtain ⟨w, hw, hwr⟩ := hn 0 (by omega)
      obtain ⟨v, hv, hvr⟩ := hn 1 (by omega)
      have h : w = c := Option.some.inj (hw.symm.trans hfirst)
      subst w
      refine ⟨v, hv, hvr, ?_⟩
      have hb := step (by decide : 1 ≤ 1) hfirst hwr hv le_rfl
      simpa only [pow_zero, mul_one] using (show ‖c‖ + a ≤ ‖v‖ by linarith)
    | succ i ih =>
      intro hi
      obtain ⟨w, hw, hwr, hl⟩ := ih (by omega)
      obtain ⟨v, hv, hvr⟩ := hn (i + 2) (by omega)
      have hcr : ‖c‖ ≤ ‖w‖ := by linarith [show 0 ≤ a * 4 ^ i by positivity]
      have hb := step (by omega : 1 ≤ i + 2) hw hwr hv hcr
      refine ⟨v, hv, hvr, ?_⟩
      rw [pow_succ]
      nlinarith only [hb, hl, show 0 < a from ha]
  obtain ⟨w, _, hwr, hl⟩ := grow k le_rfl
  linarith [norm_nonneg c]

end FractalSharkProofs.DirectPrecision
