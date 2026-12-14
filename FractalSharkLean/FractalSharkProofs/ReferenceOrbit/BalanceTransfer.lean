module
public import FractalSharkProofs.ReferenceOrbit.ScaleStudy
public import FractalSharkProofs.ReferenceOrbit.LAv3ReturnMap
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Positivity

/-! A displacement ledger, with a virtual state at every skipped update.
A single stored sample error is paid at the endpoint, or when folded into
a reset. It is not added as an unscaled error at every perturbation step. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.LAv3.Transfer
open LAv2Handoff ScalarRebase FullIteration
noncomputable section

structure Replay where
  target : ℂ
  base : ℕ → ℂ
  sample : ℕ → ℂ
  delta : ℕ → ℂ
  linear : ℕ → Bool

namespace Replay
variable (r : Replay)

def shadow (i : ℕ) := r.base i + r.delta i
def eta (i : ℕ) := r.sample i - r.base i
def omitted (i : ℕ) := if r.linear i then (r.delta i)^2 else 0
def fee (i : ℕ) :=
  r.shadow (i+1) - (r.base i^2 + r.target + prepare (r.sample i) (r.delta i) - r.omitted i)

-- On a straight segment this is exactly the delivered update error.
-- A change of anchor or cursor is included via base (i+1).
theorem localFee (i : ℕ) (anchor : ℂ)
    (follows : r.base (i+1) = r.base i^2 + anchor) :
    r.fee i = r.delta (i+1) - (prepare (r.sample i) (r.delta i) +
      (r.target-anchor) - r.omitted i) := by
  unfold fee shadow
  rw [follows]
  ring

theorem resetFee (i : ℕ) (anchor out : ℂ) (zero : r.base (i+1) = 0) :
    r.fee i =
      (r.delta (i+1) - (r.base i^2 + anchor + out)) +
      (out - (prepare (r.sample i) (r.delta i) + (r.target-anchor) - r.omitted i)) := by
  unfold fee shadow
  rw [zero]
  ring

def reference (i : ℕ) := 2*‖r.eta i‖*‖r.delta i‖
def error (i : ℕ) := ‖r.shadow i - orbit r.target i‖

theorem step (i : ℕ) :
    r.error (i+1) ≤ (2*‖r.shadow i‖ + r.error i)*r.error i +
      r.reference i + ‖r.omitted i‖ + ‖r.fee i‖ := by
  let e := r.shadow i - orbit r.target i
  have eq : r.shadow (i+1) - orbit r.target (i+1) =
      ((2*r.shadow i-e)*e + 2*r.eta i*r.delta i) - r.omitted i + r.fee i := by
    rw [orbit]
    unfold fee eta e shadow prepare
    ring
  unfold error reference
  rw [eq]
  refine (norm_add_le _ _).trans (add_le_add ((norm_sub_le _ _).trans
    (add_le_add ((norm_add_le _ _).trans ?_) le_rfl)) le_rfl)
  simp only [norm_mul,Complex.norm_ofNat]
  have h := norm_sub_le (2*r.shadow i) e
  rw [norm_mul,Complex.norm_ofNat] at h
  exact add_le_add (mul_le_mul_of_nonneg_right h (norm_nonneg _)) le_rfl

-- All components use a common upper gain, including the current nonlinear
-- error. Keeping the columns separate lets one price a particular change.
def column (gain source : ℕ → ℝ) (initial : ℝ) : ℕ → ℝ
  | 0 => initial
  | i+1 => gain i * column gain source initial i + source i

def total (g : ℕ → ℝ) (i : ℕ) :=
  column g (fun _ => 0) (r.error 0) i + column g r.reference 0 i +
  column g (fun n => ‖r.omitted n‖) 0 i + column g (fun n => ‖r.fee n‖) 0 i

def Valid (g : ℕ → ℝ) (n : ℕ) :=
  ∀ i < n, 2*‖r.shadow i‖ + r.total g i ≤ g i

theorem bound {g : ℕ → ℝ} {n : ℕ} (ok : r.Valid g n) : r.error n ≤ r.total g n := by
  induction n with
  | zero => simp [total,column]
  | succ n ih =>
    have prev := ih fun i h => ok i (by omega)
    have ge := (add_le_add le_rfl prev).trans (ok n (by omega))
    have nn : 0 ≤ r.error n := norm_nonneg _
    have gn : 0 ≤ g n := le_trans (by positivity) ge
    have hh := mul_le_mul ge prev nn gn
    apply (r.step n).trans
    simp only [total,column] at hh ⊢
    linarith only [hh]

variable {p : Prefix} (s : ScalarRebase.State p) (g : ℕ → ℝ)

def endpoint (n : ℕ) := r.total g n + ‖r.eta n‖

theorem delivered (ok : r.Valid g s.iteration)
    (out : s.value = r.sample s.iteration + r.delta s.iteration) :
    ‖s.value - orbit r.target s.iteration‖ ≤ r.endpoint g s.iteration := by
  rw [out,show ∀ i, r.sample i + r.delta i - orbit r.target i =
    (r.shadow i-orbit r.target i) + r.eta i by intro i; unfold shadow eta; ring]
  exact (norm_add_le _ _).trans (add_le_add (r.bound ok) le_rfl)

def checkpoint {cap : ℕ} (fit : s.iteration ≤ cap) (ok : r.Valid g s.iteration)
    (out : s.value = r.sample s.iteration + r.delta s.iteration)
    (safe : ‖s.value‖ + r.endpoint g s.iteration ≤ 16) : Checkpoint p r.target cap := by
  have d := r.delivered s g ok out
  refine ⟨s,2*r.endpoint g s.iteration,fit,?_,fun i _ hi => Window.safePrefix
    (Window.inside d safe) i hi⟩
  exact (norm1_le_twice_chebyshev _).trans (mul_le_mul_of_nonneg_left
    ((max_le (Complex.abs_re_le_norm _) (Complex.abs_im_le_norm _)).trans d) (by norm_num))

theorem render {cap : ℕ} {a : Arithmetic} {dc anchor : ℂ} (ref : GPU.Residual p anchor)
    (screen : ScalarScreen.Inputs p a dc) (fit : s.iteration ≤ cap) (ok : r.Valid g s.iteration)
    (out : s.value = r.sample s.iteration + r.delta s.iteration)
    (safe : ‖s.value‖ + r.endpoint g s.iteration ≤ 16)
    (tail : checked (scalarBudget ref a dc) (r.checkpoint s g fit ok out safe)) :
    observe (FastTail.loop (ScalarScreen.policy screen) (cap-s.iteration) s) = outcome r.target cap := by
  rw [ScalarScreen.same_tail]
  exact (finish _ _ tail).1

end Replay
end
end FractalSharkProofs.ReferenceOrbit.LAv3.Transfer
