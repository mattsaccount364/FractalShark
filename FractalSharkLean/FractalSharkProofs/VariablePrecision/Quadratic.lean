module

public import Mathlib.Analysis.Complex.Basic
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.GCongr
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-! Sharp tail bounds for the normalized quadratic Halley map.
Here ε is the signed relative *deficit* in the second derivative.
The other data, division and storage are exact in this model. The
connection to the actual update is proved in QuadraticStep. -/

@[expose] public section

namespace FractalSharkProofs.VariablePrecision.Quadratic
noncomputable section

def advance (w ε : ℂ) : ℂ := w^2*(w+ε)/(1+ε*w)

def phi (r η : ℝ) : ℝ := r^2*(r+η)/(1-r*η)

def factor (r η : ℝ) : ℝ := r*(r+η)/(1-r*η)

/-- Open disk of guaranteed contraction against arbitrary phases. -/
def Safe (r η : ℝ) : Prop := r^2 + 2*r*η < 1

variable {w ε : ℂ} {r η R E T : ℝ}

theorem radius_iff (hr : 0 ≤ r) (he : 0 ≤ η) :
    Safe r η ↔ r < Real.sqrt (1+η^2) - η := by
  rw [lt_sub_iff_add_lt, Real.lt_sqrt (add_nonneg hr he), Safe]
  constructor <;> intro h <;> linarith

theorem Safe.margin (safe : Safe r η) : r*η < 1 := by
  unfold Safe at safe
  linarith [sq_nonneg r]

theorem Safe.small (safe : Safe r η) (hr : 0 ≤ r) (he : 0 ≤ η) : r < 1 := by
  unfold Safe at safe
  nlinarith [mul_nonneg hr he]

theorem denominator (hw : ‖w‖ ≤ r) (hε : ‖ε‖ ≤ η) : 1-r*η ≤ ‖1+ε*w‖ := by
  have h := norm_sub_norm_le (1 : ℂ) (-(ε*w))
  rw [norm_one, norm_neg, norm_mul, sub_neg_eq_add, mul_comm ‖ε‖] at h
  exact (sub_le_sub_left (mul_le_mul hw hε (norm_nonneg _) ((norm_nonneg _).trans hw)) 1).trans h

theorem advance_bound (hw : ‖w‖ ≤ r) (hε : ‖ε‖ ≤ η) (margin : r*η < 1) :
    ‖advance w ε‖ ≤ phi r η := by
  have hr := (norm_nonneg _).trans hw
  have he := (norm_nonneg _).trans hε
  rw [advance, norm_div, norm_mul, norm_pow, phi]
  exact div_le_div₀ (by positivity)
    (mul_le_mul (pow_le_pow_left₀ (norm_nonneg _) hw 2)
      ((norm_add_le w ε).trans (add_le_add hw hε)) (norm_nonneg _) (sq_nonneg _))
    (sub_pos.mpr margin) (denominator hw hε)

theorem phi_nonneg (hr : 0 ≤ r) (he : 0 ≤ η) (margin : r*η < 1) : 0 ≤ phi r η :=
  div_nonneg (by positivity) (sub_nonneg.mpr margin.le)

/-- Invert the worst case in the region where the denominator is
separated. A target below the exact cubic term is infeasible. -/
theorem target_iff (hr : 0 < r) (ht : 0 ≤ T) (margin : r*η < 1) :
    phi r η ≤ T ↔ η ≤ (T-r^3)/(r^2+T*r) := by
  rw [phi, div_le_iff₀ (sub_pos.mpr margin), le_div_iff₀ (by positivity)]
  constructor <;> intro h <;> linarith

theorem factor_nonneg (hr : 0 ≤ r) (he : 0 ≤ η) (margin : r*η < 1) :
    0 ≤ factor r η :=
  div_nonneg (by positivity) (sub_nonneg.mpr margin.le)

theorem factor_lt (safe : Safe r η) : factor r η < 1 := by
  rw [factor, div_lt_iff₀ (sub_pos.mpr safe.margin)]
  unfold Safe at safe
  linarith

theorem phi_eq (r η : ℝ) : phi r η = factor r η * r := by
  unfold phi factor
  ring

/-- A common linear contraction factor suffices for all smaller
disks and all smaller error allowances, even if they change at every step. -/
theorem phi_contract (hr : 0 ≤ r) (he : 0 ≤ η) (rr : r ≤ R) (ee : η ≤ E)
    (margin : R*E < 1) : phi r η ≤ factor R E * r := by
  have hR := hr.trans rr
  have hE := he.trans ee
  rw [phi_eq]
  refine mul_le_mul_of_nonneg_right ?_ hr
  exact div_le_div₀ (by positivity)
    (mul_le_mul rr (add_le_add rr ee) (add_nonneg hr he) hR)
    (sub_pos.mpr margin) (sub_le_sub_left (mul_le_mul rr ee he hR) 1)

def axis (r : ℝ) : ℂ := (r : ℂ)*Complex.I

theorem norm_axis (hr : 0 ≤ r) : ‖axis r‖ = r := by
  rw [axis, norm_mul, Complex.norm_I, mul_one, Complex.norm_real, Real.norm_eq_abs, abs_of_nonneg hr]

theorem axis_ne_one (r : ℝ) : axis r ≠ 1 := by
  intro h
  have t := congrArg Complex.re h
  simp [axis] at t

theorem advance_neg (w ε : ℂ) : advance (-w) (-ε) = -advance w ε := by
  rw [advance, neg_mul_neg, neg_sq, ← neg_add, mul_neg, neg_div, advance]

/-- The two triangle inequalities are simultaneously exact on the
imaginary axis. Each extremal step switches the sign of the phase. -/
theorem axis_step (r η : ℝ) : advance (axis r) (axis η) = -axis (phi r η) := by
  have h : (↑η * Complex.I) * (↑r * Complex.I) = -(↑r * ↑η : ℂ) := by
    rw [mul_mul_mul_comm, Complex.I_mul_I]
    ring
  rw [advance, axis, axis, h, mul_pow, Complex.I_sq, axis, phi]
  push_cast
  rw [← sub_eq_add_neg]
  ring

/-- A sharp one-step robust specification, quantified over both
the input disk and the independent closed disk of curvature errors. -/
theorem robust_iff (hr : 0 < r) (he : 0 ≤ η) (ht : 0 ≤ T) (margin : r*η < 1) :
    (∀ w ε : ℂ, ‖w‖ ≤ r → ‖ε‖ ≤ η → ‖advance w ε‖ ≤ T) ↔
    η ≤ (T-r^3)/(r^2+T*r) := by
  rw [← target_iff hr ht margin]
  constructor
  · intro all
    have h := all _ _ (norm_axis hr.le).le (norm_axis he).le
    rwa [axis_step, norm_neg, norm_axis (phi_nonneg hr.le he margin)] at h
  · exact fun h _ _ hw hε => (advance_bound hw hε margin).trans h

end
end FractalSharkProofs.VariablePrecision.Quadratic
