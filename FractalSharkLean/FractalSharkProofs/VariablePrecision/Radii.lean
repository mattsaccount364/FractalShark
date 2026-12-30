module

public import FractalSharkProofs.VariablePrecision.Quadratic
import Mathlib.Analysis.SpecificLimits.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-! Comparison and exact attainment for a complete sequence of
independent curvature budgets. The same initial point and the same
perturbation sequence are extremal at every prefix. -/

@[expose] public section

namespace FractalSharkProofs.VariablePrecision.Quadratic
noncomputable section
open scoped Topology

def orbit (w : ℂ) (ε : ℕ → ℂ) : ℕ → ℂ
  | 0 => w
  | k+1 => advance (orbit w ε k) (ε k)

def radii (r : ℝ) (η : ℕ → ℝ) : ℕ → ℝ
  | 0 => r
  | k+1 => phi (radii r η k) (η k)

def alternating (η : ℕ → ℝ) (k : ℕ) : ℂ :=
  if k % 2 = 0 then axis (η k) else -axis (η k)

variable {r E : ℝ} {w : ℂ} {η : ℕ → ℝ} {ε : ℕ → ℂ}

/-- A common upper bound controls the denominator independently
of the input phase and of any dependence on preceding iterates. -/
structure Envelope (r E : ℝ) (η : ℕ → ℝ) : Prop where
  initial : 0 ≤ r
  cap : 0 ≤ E
  safe : Safe r E
  allowed : ∀ k, 0 ≤ η k ∧ η k ≤ E

namespace Envelope

variable (env : Envelope r E η)
include env

theorem invariant (k : ℕ) : 0 ≤ radii r η k ∧ radii r η k ≤ r := by
  induction k with
  | zero => exact ⟨env.initial, le_rfl⟩
  | succ k prev =>
    obtain ⟨a, b⟩ := env.allowed k
    rw [radii]
    exact ⟨phi_nonneg prev.1 a ((mul_le_mul prev.2 b a env.initial).trans_lt env.safe.margin),
      (phi_contract prev.1 a prev.2 b env.safe.margin).trans
        ((mul_le_of_le_one_left prev.1 (factor_lt env.safe).le).trans prev.2)⟩

theorem margin (k : ℕ) : radii r η k * η k < 1 :=
  (mul_le_mul (env.invariant k).2 (env.allowed k).2 (env.allowed k).1 env.initial).trans_lt
    env.safe.margin

theorem comparison (hw : ‖w‖ ≤ r) (errors : ∀ k, ‖ε k‖ ≤ η k) (k : ℕ) :
    ‖orbit w ε k‖ ≤ radii r η k := by
  induction k with
  | zero => exact hw
  | succ k prev => exact advance_bound prev (errors k) (env.margin k)

theorem geometric (k : ℕ) : radii r η k ≤ factor r E ^ k * r := by
  induction k with
  | zero => simp [radii]
  | succ k prev =>
    obtain ⟨a, b⟩ := env.allowed k
    obtain ⟨p, q⟩ := env.invariant k
    rw [radii, pow_succ', mul_assoc]
    exact (phi_contract p a q b env.safe.margin).trans
      (mul_le_mul_of_nonneg_left prev (factor_nonneg env.initial env.cap env.safe.margin))

theorem converges (hw : ‖w‖ ≤ r) (errors : ∀ k, ‖ε k‖ ≤ η k) :
    Filter.Tendsto (orbit w ε) Filter.atTop (𝓝 0) := by
  have vanish := tendsto_pow_atTop_nhds_zero_of_lt_one
    (factor_nonneg env.initial env.cap env.safe.margin) (factor_lt env.safe)
  rw [tendsto_iff_norm_sub_tendsto_zero]
  simp only [sub_zero]
  exact squeeze_zero (fun _ => norm_nonneg _)
    (fun k => (env.comparison hw errors k).trans (env.geometric k))
    (by simpa using vanish.mul_const r)

end Envelope

theorem alternating_norm {k : ℕ} (h : 0 ≤ η k) : ‖alternating η k‖ = η k := by
  unfold alternating
  split
  · exact norm_axis h
  · rw [norm_neg, norm_axis h]

theorem alternating_orbit (r : ℝ) (η : ℕ → ℝ) (k : ℕ) :
    orbit (axis r) (alternating η) k = alternating (radii r η) k := by
  induction k with
  | zero => simp [orbit, alternating, radii]
  | succ k prev =>
    rw [orbit, prev]
    unfold alternating
    rw [radii]
    by_cases even : k % 2 = 0
    · rw [ite_eq_left even, ite_eq_left even, ite_eq_right (by omega), axis_step]
    · rw [ite_eq_right even, ite_eq_right even, ite_eq_left (by omega),
        advance_neg, axis_step, neg_neg]

theorem Envelope.attained (env : Envelope r E η) :
    (∀ k, ‖alternating η k‖ = η k) ∧
    (∀ k, ‖orbit (axis r) (alternating η) k‖ = radii r η k) := by
  refine ⟨fun k => alternating_norm (env.allowed k).1, fun k => ?_⟩
  rw [alternating_orbit, alternating_norm (env.invariant k).1]

/-- Equality in the contraction test gives an exact two-cycle. -/
theorem boundary {e : ℝ} (eq : r^2 + 2*r*e = 1) (k : ℕ) :
    orbit (axis r) (alternating (fun _ => e)) k = alternating (fun _ => r) k := by
  have margin : r*e < 1 := by linarith [sq_nonneg r]
  have fixed : phi r e = r := by
    rw [phi, div_eq_iff (sub_pos.mpr margin).ne']
    linarith only [congrArg (fun t : ℝ => t*r) eq]
  have all : radii r (fun _ => e) = fun _ => r := by
    funext n
    induction n with
    | zero => rfl
    | succ n prev => rw [radii, prev, fixed]
  rw [alternating_orbit, all]

end
end FractalSharkProofs.VariablePrecision.Quadratic
