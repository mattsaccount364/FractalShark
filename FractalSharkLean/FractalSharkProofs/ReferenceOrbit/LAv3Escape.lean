module

public import FractalSharkProofs.ReferenceOrbit.LAv3Comparison
public import FractalSharkProofs.ReferenceOrbit.ATEscape
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

@[expose] public section

namespace FractalSharkProofs.ReferenceOrbit.LAv3
open LAv2Handoff
noncomputable section

open ScalarRebase
variable {p : Prefix} {a : Arithmetic} {anchor offset target : ℂ}

/-- All decisions use the computed candidate and a local measurement
allowance. Neither constructor consults the exact escape iteration. -/
def Guards (b : ErrorBudget (p := p) a anchor offset) (c : ℂ) :
    ℕ → ScalarRebase.State p → ℝ → Prop
  | 0, _, _ => True
  | fuel+1, s, e =>
    let z := evaluated a offset s
    ∃ mu : ℝ, |a.normSq z - Complex.normSq z| ≤ mu ∧
      let u := Escape.uncertainty z (b.beforeReconstruct c s e + b.reconstruct s) mu
      256 < a.normSq z - u ∨ (a.normSq z + u ≤ 256 ∧
        Guards b c fuel (commit a offset s) (b.carried c s e))

theorem guards_tail {b : ErrorBudget (p := p) a anchor offset} {n : ℕ} {s : ScalarRebase.State p} {e : ℝ}
    (g : Guards b target n s e) (hin : norm1 (s.value-orbit target s.iteration) ≤ e) :
    Escape.Tail a offset target n s := by
  induction n generalizing s e with
  | zero => exact .done _
  | succ n ih =>
    rw [Guards] at g
    obtain ⟨mu,hm,branch⟩ := g
    · have hu := Escape.attempted_uncertainty_le b s hin hm
      rcases branch with stop | ⟨go,rest⟩
      · exact .escaped _ hu stop
      · exact .continued _ hu go (ih rest (b.commit_le s hin))

def outcome (c : ℂ) (cap : ℕ) :=
  ((direct c cap 0).1, (direct c cap 0).2.isSome)

/-- Initialization can be the empty prefix or any certified sequence
of AT returns. An accepted row may resume at any aligned origin. -/
theorem count_agrees {i cap : ℕ} {start : ℂ} {budget x e : ℝ} {s : ScalarRebase.State p}
    (early : ∀ k, 1 ≤ k → k ≤ i → Complex.normSq (orbit target k) ≤ 256)
    (hin : ‖start-orbit target i‖ ≤ x)
    (w : Walk target budget i start x s.iteration s.value e)
    (within : s.iteration ≤ cap)
    {b : ErrorBudget (p := p) a anchor offset}
    (g : Guards b target (cap-s.iteration) s (2*e)) :
    let r := ScalarRebase.run a offset (cap-s.iteration) s
    (r.observed.1,r.observed.2.isSome) = outcome target cap := by
  obtain ⟨he,hs⟩ := walk_sound w hin
  have h := Escape.direct_after_safe_prefix target s.iteration (cap-s.iteration) 0 (by
    intro k hk hlast
    rw [Nat.zero_add]
    by_cases hki : k ≤ i
    · exact early k hk hki
    · rw [Complex.normSq_eq_norm_sq,show (256:ℝ) = 16^2 by norm_num]
      exact pow_le_pow_left₀ (norm_nonneg _) (hs k (by omega) hlast) 2)
  rw [Nat.add_sub_of_le within,Nat.zero_add] at h
  have h1 : norm1 (s.value-orbit target s.iteration) ≤ 2*e := by
    unfold norm1
    linarith [Complex.abs_re_le_norm (s.value-orbit target s.iteration),
      Complex.abs_im_le_norm (s.value-orbit target s.iteration)]
  unfold outcome
  rw [h]
  exact (guards_tail g h1).count_agrees

/-- The existing AT initializer supplies both the incoming error and
the prefix obligations, including when AT is disabled. -/
theorem at_count_agrees {m : LAv2AT.Model} (atArith : LAv2AT.Arithmetic m)
    (enabled : Bool) (cap : ℕ) (fallback : ℂ) (threshold radius : ℝ)
    (margins : ATEscape.InitialMargins atArith enabled cap threshold radius)
    {budget e : ℝ} {s : ScalarRebase.State p}
    (w : let init := LAv2AT.initializePixel atArith.step atArith.measure atArith.decode
          enabled m.length cap m.offset fallback threshold radius
         Walk m.target budget init.iterations init.delta
           (atArith.initialBound enabled cap fallback threshold radius) s.iteration s.value e)
    (within : s.iteration ≤ cap)
    {b : ErrorBudget (p := p) a m.anchor m.offset}
    (g : Guards b m.target (cap-s.iteration) s (2*e)) :
    let r := ScalarRebase.run a m.offset (cap-s.iteration) s
    (r.observed.1,r.observed.2.isSome) = outcome m.target cap :=
  count_agrees (ATEscape.initial_safe atArith enabled cap fallback threshold radius margins)
    ((Complex.norm_le_abs_re_add_abs_im _).trans
      (atArith.initialBound_le enabled cap fallback threshold radius)) w within g

/-- A failed attempt descends a level. A committed positive-length
return can restart at any level up to top. -/
theorem retry_progress {left level nextLeft nextLevel top : ℕ}
    (h : (nextLeft = left ∧ nextLevel < level) ∨ (nextLeft < left ∧ nextLevel ≤ top)) :
    nextLeft*(top+1)+nextLevel < left*(top+1)+level := by
  rcases h with ⟨rfl,hl⟩ | ⟨hl,ht⟩
  · omega
  have hmul := Nat.mul_le_mul_right (top+1) hl
  rw [Nat.succ_mul] at hmul
  omega

/-- Compare on a common suffix, charging even unsuccessful tests.
All costs use the same unit. -/
theorem profitable {skipped step jumps jump checks test common : ℕ} :
    common + jumps*jump + checks*test < common + skipped*step ↔
    jumps*jump + checks*test < skipped*step := by omega

/-- For a fixed aligned interval suppose every baseline traversal
needs at least m lower rows. Charge a test even when it rejects. -/
theorem aligned_savings {m wins rows checks test row common : ℕ}
    (coverage : wins*m ≤ rows) (positive : 1 ≤ m)
    (cheap : checks*test < wins*(m-1)*row) :
    common + wins*row + checks*test < common + rows*row := by
  apply profitable.mpr
  have cost := Nat.mul_le_mul_right row coverage
  have split : wins*m*row = wins*row + wins*(m-1)*row := by
    conv => lhs; rw [show m = 1+(m-1) by omega]
    rw [Nat.mul_add, Nat.mul_one, Nat.add_mul]
  omega

/-- Replay from a validated checkpoint. Discard the uncertain suffix,
including its count. The new tail may use a different arithmetic. -/
theorem recover {s : ScalarRebase.State p} {cap : ℕ} {e : ℝ}
    (safe : ∀ k, 1 ≤ k → k ≤ s.iteration → Complex.normSq (orbit target k) ≤ 256)
    (hin : ‖s.value-orbit target s.iteration‖ ≤ e)
    (within : s.iteration ≤ cap) {b : ErrorBudget (p := p) a anchor offset}
    (g : Guards b target (cap-s.iteration) s (2*e)) :
    let r := ScalarRebase.run a offset (cap-s.iteration) s
    (r.observed.1,r.observed.2.isSome) = outcome target cap :=
  count_agrees (budget := e) safe hin (.start _ _ _) within g

end
end FractalSharkProofs.ReferenceOrbit.LAv3
