module
public import FractalSharkProofs.ReferenceOrbit.GPU.EndToEnd
public import FractalSharkProofs.ReferenceOrbit.QuadraticDynamics
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.LinearCombination

@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.FullIteration.Examples
open ScalarRebase LAv3 GPU
noncomputable section
variable {anchor : ℂ} (d : Dispatch.Device anchor) (n : ℕ) (live : 0 < (Dispatch.delivered d n).last)

/-- One prefix may render any pixel. An exact rebase changes coordinates
without changing the physical orbit, including in neutral dynamics. -/
theorem bounded (target : ℂ) (cap : ℕ) (small : ∀ k, ‖orbit target k‖ < 2) :
    Frame.pixel d n live target cap = (cap,false) := by
  have safe := Escape.direct_after_safe_prefix target cap 0 0 (by
    intro k _ _
    rw [Nat.zero_add,Complex.normSq_eq_norm_sq,show (4 : ℝ) = 2^2 by norm_num]
    exact (pow_lt_pow_left₀ (small k) (norm_nonneg _) (by decide : (2:ℕ) ≠ 0)))
  rw [Nat.add_zero,Nat.zero_add] at safe
  rw [(Frame.pixel_certified _ _ _ _ _).correct,outcome,safe]; rfl

theorem parabolic (cap : ℕ) : Frame.pixel d n live (1/4) cap = (cap,false) := by
  apply bounded
  intro k
  suffices ‖orbit (1/4) k‖ ≤ 1/2 by linarith
  induction k with
  | zero => norm_num [orbit]
  | succ k ih =>
    rw [orbit]
    apply (norm_add_le _ _).trans
    rw [norm_pow]
    exact (add_le_add (pow_le_pow_left₀ (norm_nonneg _) ih 2) le_rfl).trans (by norm_num)

theorem misiurewicz (cap : ℕ) : Frame.pixel d n live Complex.I cap = (cap,false) := by
  apply bounded
  intro k
  have repeat2 (m : ℕ) : orbit Complex.I (m+4) = orbit Complex.I (m+2) := by
    induction m with
    | zero => exact QA.misiurewicz.2.2.1
    | succ m ih =>
      rw [Nat.succ_add,Nat.succ_add]
      exact congrArg (fun x : ℂ => x^2+Complex.I) ih
  induction k using Nat.strong_induction_on with
  | ind k ih =>
    rcases k with _|_|_|_|k
    · norm_num [orbit]
    · norm_num [orbit]
    · rw [QA.misiurewicz.1]
      norm_num [Complex.norm_def,Complex.normSq_apply,Real.sqrt_lt]
    · rw [QA.misiurewicz.2.1]; norm_num
    · rw [repeat2]; exact ih _ (by omega)

theorem minibrot (c : ℂ) (center : c^3+2*c^2+c+1=0) (cap : ℕ) :
    Frame.pixel d n live c cap = (cap,false) := by
  have hc : ‖c‖ < 2 := by
    by_contra! large
    have h : c*(c+1)^2 = -1 := by linear_combination center
    have h1 : 1 ≤ ‖c+1‖ := by
      have near := norm_sub_norm_le c (-1)
      rw [norm_neg,norm_one,sub_neg_eq_add] at near
      linarith
    have size := congrArg norm h
    rw [norm_mul,norm_pow,norm_neg,norm_one] at size
    nlinarith [mul_le_mul_of_nonneg_left (one_le_pow₀ h1 (n := 2)) (norm_nonneg c)]
  apply bounded
  intro k
  have repeat3 (m : ℕ) : orbit c (m+3) = orbit c m := by
    induction m with
    | zero => exact (QA.minibrot c center).1
    | succ m ih => rw [Nat.succ_add]; exact congrArg (fun x : ℂ => x^2+c) ih
  induction k using Nat.strong_induction_on with
  | ind k ih =>
    rcases k with _|_|_|k
    · norm_num [orbit]
    · simpa [orbit] using hc
    · have h : orbit c 2 ^ 2 = -c := by
        have h3 := (QA.minibrot c center).1
        rw [orbit] at h3
        exact eq_neg_of_add_eq_zero_left h3
      have hs := congrArg norm h
      rw [norm_pow,norm_neg] at hs
      nlinarith
    · rw [repeat3]; exact ih _ (by omega)

theorem equality_stops :
    Frame.pixel d n live (-2) 1 = (0,true) ∧ Frame.pixel d n live 1 2 = (1,true) := by
  rw [(Frame.pixel_certified _ _ _ _ _).correct,(Frame.pixel_certified _ _ _ _ _).correct]
  norm_num [outcome,direct,orbit,Complex.normSq_apply]

/-- A nonzero delivered residual. The first attempted value changes,
yet the strict guard still proves a count of zero at every positive cap. -/
def correction (p : Prefix) := fun i : Fin (p.last+1) => if i.val = 1 then (1/1024:ℂ) else 0

def adjustment :=
  (Residual.exact Basin.device 2).corrected (correction (Dispatch.delivered Basin.device 2))
    (by simp [correction])
    (fun i => norm1 (correction (Dispatch.delivered Basin.device 2) i)) (fun _ => le_rfl)

def changed : Prefix :=
  ⟨(Dispatch.delivered Basin.device 2).last, fun i =>
    (Dispatch.delivered Basin.device 2).sample i + correction (Dispatch.delivered Basin.device 2) i,
    by simp [correction,Prefix.origin]⟩

def corrected : Residual changed (-1) := adjustment

def initial : ScalarRebase.State changed :=
  ⟨0,⟨0,by change 0 < (Dispatch.delivered Basin.device 2).last; rw [Basin.size]; decide⟩,0⟩

theorem corrected_escape (extra : ℕ) :
    changed.residual (-1) initial.cursor = 1/1024 ∧
    Certified (p := changed) corrected initial.cursor.isLt 17 (extra+1) (0,true) := by
  have here : changed.sample initial.cursor.castSucc = 0 := changed.origin
  have there : changed.sample initial.cursor.succ = -1 + 1/1024 := by
    simp [initial,changed,Dispatch.delivered_eq,correction,orbit]
  have eq : evaluated exact 18 initial = -1+1/1024+18 := by
    change changed.sample initial.cursor.succ +
      deltaStep (changed.sample initial.cursor.castSucc) 0 18 = _
    rw [here,there]; simp [deltaStep]
  have stop : 4 ≤ exact.normSq (evaluated exact 18 initial) := by
    rw [eq]; norm_num [exact,Complex.normSq_apply]
  constructor
  · rw [Prefix.residual,here,there]; ring
  · have g : Guards (p := changed) (scalarBudget corrected exact 18) 17 (extra+1) initial 0 := by
      rw [Guards]
      refine ⟨0,by simp [exact],.inl ?_⟩
      have budget : (scalarBudget (p := changed) corrected exact 18).reference initial.cursor =
          1/1024 := by
        simp [scalarBudget,corrected,adjustment,Residual.corrected,Residual.exact,initial,correction,norm1]
      rw [ErrorBudget.beforeReconstruct,budget]
      simp only [scalarBudget,nextDelta,evaluated,unrounded,exact,sub_self,norm1_zero,mul_zero,
        add_zero,zero_add]
      change 4 ≤ Complex.normSq (evaluated exact 18 initial) -
        Escape.uncertainty (evaluated exact 18 initial) _ _
      rw [eq]
      norm_num [Escape.uncertainty,Complex.normSq_apply,norm1]
    have cert : Certified (p := changed) corrected initial.cursor.isLt 17 (extra+1)
        (FullIteration.observe (ScalarRebase.run exact 18 (extra+1) initial)) :=
      .scalar exact 18 g
    rw [ScalarRebase.run,ite_eq_left stop] at cert
    exact cert

end
end FractalSharkProofs.ReferenceOrbit.FullIteration.Examples
