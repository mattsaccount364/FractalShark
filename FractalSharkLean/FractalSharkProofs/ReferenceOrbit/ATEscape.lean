module

public import FractalSharkProofs.ReferenceOrbit.Escape
public import FractalSharkProofs.ReferenceOrbit.LAv2AT
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum

/-! Escape certification for the original iterates covered by AT returns. -/

@[expose] public section

namespace FractalSharkProofs.ReferenceOrbit.ATEscape

open LAv2AT ScalarRebase

noncomputable def intermediate {m : Model} (w : ℂ) (incoming : ℝ) (k : ℕ) : ℝ :=
  let z := m.unscale w
  LAv2Handoff.blockBound m.sample m.anchor z m.offset m.target m.referenceBudget
    (norm1 (LAv2Handoff.prepare (m.sample 0) z)) (norm1 m.offset) incoming k

def ReturnMargins {m : Model} (w : ℂ) (incoming : ℝ) : Prop :=
  ∀ k, 0 < k → k ≤ m.length →
    ‖LAv2Handoff.idealValue m.sample (m.unscale w) m.offset k‖ +
      intermediate (m := m) w incoming k ≤ 16

theorem return_safe {m : Model} (w : ℂ) (start : ℕ) {incoming : ℝ}
    (hin : norm1 (m.unscale w - orbit m.target start) ≤ incoming)
    (margins : ReturnMargins (m := m) w incoming) :
    ∀ k, 0 < k → k ≤ m.length → Complex.normSq (orbit m.target (start + k)) ≤ 256 := by
  intro k hpos hk
  let model := LAv2Handoff.idealValue m.sample (m.unscale w) m.offset k
  have h := LAv2Handoff.blockBound_le m.sample m.anchor (m.unscale w) m.offset m.target
    m.referenceBudget start k (fun j hj => m.reference_le j (hj.trans_le hk)) (le_refl _) (le_refl _)
    (by simpa [LAv2Handoff.idealValue, m.origin] using hin)
  have hdist : ‖model - orbit m.target (start + k)‖ ≤ intermediate (m := m) w incoming k :=
    (Complex.norm_le_abs_re_add_abs_im _).trans h
  have ht := norm_sub_norm_le (orbit m.target (start + k)) model
  rw [norm_sub_rev] at ht
  have hb : ‖orbit m.target (start + k)‖ ≤ 16 := by
    have hm : ‖model‖ + intermediate (m := m) w incoming k ≤ 16 := margins k hpos hk
    linarith only [hdist, ht, hm]
  rw [Complex.normSq_eq_norm_sq, show (256 : ℝ) = 16 ^ 2 by norm_num]
  exact pow_le_pow_left₀ (Complex.norm_nonneg _) hb 2

/-- Check only transformed updates that the native loop actually completes.
    Its domain rejection ends the prefix and leaves the current state for LA. -/
def RunMargins {m : Model} (a : LAv2AT.Arithmetic m) (radius : ℝ) : ℕ → ℂ → ℝ → Prop
  | 0, _, _ => True
  | fuel + 1, w, incoming =>
    if radius < a.measure w then True else
      ReturnMargins (m := m) w incoming ∧ RunMargins a radius fuel (a.step w) (a.returnBound w incoming)

theorem run_safe {m : Model} (a : LAv2AT.Arithmetic m) (radius : ℝ) (fuel start : ℕ)
    (w : ℂ) (incoming : ℝ) (hin : norm1 (m.unscale w - orbit m.target start) ≤ incoming)
    (margins : RunMargins a radius fuel w incoming) :
    ∀ k, 0 < k → k ≤ (LAv2AT.run a.step a.measure radius fuel w).1 * m.length →
      Complex.normSq (orbit m.target (start + k)) ≤ 256 := by
  induction fuel generalizing start w incoming with
  | zero =>
    intro k hpos hk
    simp only [LAv2AT.run, Nat.zero_mul] at hk
    omega
  | succ fuel ih =>
    intro k hpos hk
    simp only [LAv2AT.run, RunMargins] at hk margins
    by_cases hstop : radius < a.measure w
    · simp only [ite_eq_left hstop, Nat.zero_mul] at hk
      omega
    · simp only [ite_eq_right hstop] at hk margins
      by_cases hfirst : k ≤ m.length
      · exact return_safe w start hin margins.1 k hpos hfirst
      · have hnext := a.returnBound_le w start hin
        rw [Nat.add_mul, Nat.one_mul] at hk
        have hlast : k - m.length ≤ (LAv2AT.run a.step a.measure radius fuel (a.step w)).1 * m.length :=
          by omega
        have hout := ih (start + m.length) (a.step w) _ hnext margins.2 (k - m.length)
          (by omega) hlast
        simpa only [show start + m.length + (k - m.length) = start + k by omega] using hout

def InitialMargins {m : Model} (a : LAv2AT.Arithmetic m) (enabled : Bool) (limit : ℕ)
    (threshold radius : ℝ) : Prop :=
  if eligible enabled m.length m.offset threshold then RunMargins a radius (limit / m.length) 0 0
  else True

theorem initial_safe {m : Model} (a : LAv2AT.Arithmetic m) (enabled : Bool) (limit : ℕ)
    (fallback : ℂ) (threshold radius : ℝ) (margins : InitialMargins a enabled limit threshold radius) :
    let out := initializePixel a.step a.measure a.decode enabled m.length limit m.offset fallback threshold radius
    ∀ k, 0 < k → k ≤ out.iterations → Complex.normSq (orbit m.target k) ≤ 256 := by
  dsimp only
  by_cases h : eligible enabled m.length m.offset threshold
  · simp only [InitialMargins, ite_eq_left h] at margins
    simp only [initializePixel, ite_eq_left h]
    simpa only [Nat.zero_add] using run_safe a radius (limit / m.length) 0 0 0
      (by simp [Model.unscale, orbit]) margins
  · simp only [initializePixel, ite_eq_right h]
    intro k hpositive hzero
    omega

theorem count_agrees {p : Prefix} {table : LAv2Handoff.Table p} {arith : ScalarRebase.Arithmetic}
    {anchor offset c : ℂ} {limit : ℕ} {s t : LAv2Handoff.Location table}
    {trace : LAv2Handoff.Trace table anchor offset limit s t}
    (hat : ∀ k, 0 < k → k ≤ s.state.iteration → Complex.normSq (orbit c k) ≤ 256)
    (hremaining : t.state.iteration ≤ limit) (hla : Escape.TraceSafe c trace)
    (htail : Escape.Tail arith offset c (limit - t.state.iteration) t.state) :
    let result := ScalarRebase.run arith offset (limit - t.state.iteration) t.state
    (result.observed.1, result.observed.2.isSome) =
      ((direct c limit 0).1, (direct c limit 0).2.isSome) := by
  have hp := Escape.direct_after_safe_prefix c t.state.iteration (limit - t.state.iteration) 0
    (fun k hk hlast => by
      rw [Nat.zero_add]
      by_cases h : k ≤ s.state.iteration
      · exact hat k hk h
      · exact hla.prefix k (by omega) hlast)
  rw [Nat.add_sub_of_le hremaining, Nat.zero_add] at hp
  simpa only [hp] using htail.count_agrees

end FractalSharkProofs.ReferenceOrbit.ATEscape
