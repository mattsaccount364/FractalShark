module

public import FractalSharkProofs.VariablePrecision.QuadraticStep
public import FractalSharkProofs.VariablePrecision.Radii
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity

/-! Exact robust convergence radius for the original quadratic.
The positive result covers every sequence inside the error disks.
At equality a single alternating sequence produces finite, valid
steps forever and does not converge to the specified root. -/

@[expose] public section

namespace FractalSharkProofs.VariablePrecision.Quadratic
noncomputable section
open scoped Topology

def path (α β w : ℂ) (ε : ℕ → ℂ) (k : ℕ) := point α β (orbit w ε k)

/-- The root ratio remains meaningful, and every displacement is the
unique solution of a nonsingular Halley equation. -/
def Valid (c α β w : ℂ) (ε : ℕ → ℂ) : Prop :=
  ∀ k, path α β w ε k ≠ β ∧ coord α β (path α β w ε k) = orbit w ε k ∧
    Step c α β (path α β w ε k) (path α β w ε (k+1)) (ε k)

variable {c α β w : ℂ} {ε : ℕ → ℂ} {η : ℕ → ℝ} {r E : ℝ}

theorem valid (lead : c ≠ 0) (roots : α ≠ β)
    (finite : ∀ k, orbit w ε k ≠ 1) (margin : ∀ k, ‖orbit w ε k‖*‖ε k‖ < 1) :
    Valid c α β w ε := by
  intro k
  exact ⟨point_ne roots (finite k), coord_point roots (finite k),
    step lead roots (finite k)
      (norm_pos_iff.mp ((sub_pos.mpr (margin k)).trans_le (denominator le_rfl le_rfl)))
      (finite (k+1))⟩

theorem Envelope.valid (env : Envelope r E η) (lead : c ≠ 0) (roots : α ≠ β)
    (hw : ‖w‖ ≤ r) (errors : ∀ k, ‖ε k‖ ≤ η k) : Valid c α β w ε := by
  have bound := env.comparison hw errors
  apply Quadratic.valid lead roots
  · intro k eq
    have h := (bound k).trans_lt ((env.invariant k).2.trans_lt (env.safe.small env.initial env.cap))
    rw [eq, norm_one] at h
    exact lt_irrefl _ h
  · exact fun k => (mul_le_mul (bound k) (errors k) (norm_nonneg _) (env.invariant k).1).trans_lt
      (env.margin k)

theorem Envelope.path_converges (env : Envelope r E η) (α β : ℂ)
    (hw : ‖w‖ ≤ r) (errors : ∀ k, ‖ε k‖ ≤ η k) :
    Filter.Tendsto (path α β w ε) Filter.atTop (𝓝 α) := by
  have vanish := env.converges hw errors
  have num := (tendsto_const_nhds (x := α)).sub (vanish.mul_const β)
  have den := (tendsto_const_nhds (x := (1 : ℂ))).sub vanish
  unfold path point
  simpa [Pi.div_def] using num.div den (by simp)

/-- At equality the points have ratios +ir and -ir. Neither is the
pole w=1, including for the exact case E=0 and r=1. -/
theorem boundary_cycle (lead : c ≠ 0) (roots : α ≠ β) (hr : 0 < r) (he : 0 ≤ E)
    (eq : r^2 + 2*r*E = 1) :
    let errors := alternating (fun _ => E)
    Valid c α β (axis r) errors ∧
    ¬Filter.Tendsto (path α β (axis r) errors) Filter.atTop (𝓝 α) := by
  let errors := alternating (fun _ => E)
  have mag (k : ℕ) : ‖orbit (axis r) errors k‖ = r := by
    rw [boundary eq, alternating_norm hr.le]
  have ok : Valid c α β (axis r) errors := by
    apply valid lead roots
    · intro k
      rw [boundary eq]
      unfold alternating
      split
      · exact axis_ne_one r
      · intro h
        have t := congrArg Complex.re h
        simp [axis] at t
    · intro k
      rw [mag, alternating_norm he]
      linarith [sq_nonneg r]
  refine ⟨ok, ?_⟩
  intro lim
  have num := lim.sub_const α
  have den := lim.sub_const β
  have limit : Filter.Tendsto (fun k => coord α β (path α β (axis r) errors k))
      Filter.atTop (𝓝 0) := by
    simpa [coord, Pi.div_def, errors] using num.div den (sub_ne_zero.mpr roots)
  have same : (fun k => ‖coord α β (path α β (axis r) errors k)‖) = fun _ => r :=
    funext fun k => (congrArg norm (ok k).2.1).trans (mag k)
  have h := limit.norm
  rw [same, norm_zero] at h
  exact hr.ne (tendsto_nhds_unique h tendsto_const_nhds)

/-- Quantification over initial conditions omits w=1, which would
represent the point at infinity. Inputs on the boundary witness
failure for every larger closed disk as well. -/
def Guaranteed (c α β : ℂ) (r E : ℝ) : Prop :=
  ∀ w : ℂ, w ≠ 1 → ‖w‖ ≤ r → ∀ ε : ℕ → ℂ, (∀ k, ‖ε k‖ ≤ E) →
    Valid c α β w ε ∧ Filter.Tendsto (path α β w ε) Filter.atTop (𝓝 α)

theorem guaranteed_iff (lead : c ≠ 0) (roots : α ≠ β) (hr : 0 ≤ r) (he : 0 ≤ E) :
    Guaranteed c α β r E ↔ r < Real.sqrt (1+E^2) - E := by
  constructor
  · intro all
    by_contra! large
    let s := Real.sqrt (1+E^2) - E
    have hs : 0 < s := (radius_iff le_rfl he).mp (by norm_num [Safe])
    have edge : s^2 + 2*s*E = 1 := by
      unfold s
      linarith only [Real.sq_sqrt (show 0 ≤ 1+E^2 by positivity)]
    have h := all (axis s) (axis_ne_one s) ((norm_axis hs.le).le.trans large)
      (alternating (fun _ => E)) (fun _ => (alternating_norm he).le)
    exact (boundary_cycle lead roots hs he edge).2 h.2
  · intro small w _ hw ε errors
    have env : Envelope r E (fun _ => E) :=
      ⟨hr, he, (radius_iff hr he).mpr small, fun _ => ⟨he, le_rfl⟩⟩
    exact ⟨env.valid lead roots hw errors, env.path_converges α β hw errors⟩

end
end FractalSharkProofs.VariablePrecision.Quadratic
