module
public import FractalSharkProofs.ReferenceOrbit.QuadraticDynamics
public import FractalSharkProofs.ReferenceOrbit.EndpointDisk
import Mathlib.Tactic.Ring

@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.QA
open LAv2Acceptance LAv2Handoff LAv2Omission EndpointDisk
noncomputable section

theorem orbit_delta (c q : ℂ) (n : ℕ) :
    orbit c n + exactDelta (orbit c) 0 q n = orbit (c+q) n := by
  induction n with
  | zero => simp [orbit,exactDelta]
  | succ n ih =>
    simp only [orbit,exactDelta,← ih]
    ring

def approximation (c q : ℂ) (n : ℕ) :=
  orbit c (n+1) + (build (orbit c) n).eval 0 q

/-- One application from the critical point. The same shift controls
all prefixes. A separate allowance includes evaluation and storage. -/
theorem endpoint (c q out : ℂ) (n : ℕ) {C eps fee : ℝ} (hc : 0 ≤ C) (he : 0 < eps)
    (accept : norm1 q ≤ (1/2 : ℝ)^shift (prefixMaximum (envelope (orbit c) 0 C) n) eps*C)
    (stored : ‖out-approximation c q n‖ ≤ fee) :
    ‖out-orbit (c+q) (n+1)‖ ≤ fee+eps := by
  have h := all_prefixes (orbit c) 0 q le_rfl hc he n
  have hp : prepare (orbit c 0) 0=0 := by simp [prepare]
  have hb := h.2 (by simp [hp]) accept n le_rfl
  have eq : orbit (c+q) (n+1)-approximation c q n = error (orbit c) 0 q n := by
    rw [← orbit_delta,approximation,error,hp]
    ring
  apply (norm_sub_le_norm_sub_add_norm_sub out (approximation c q n) _).trans
  rw [norm_sub_rev (approximation c q n),eq]
  exact add_le_add stored ((Complex.norm_le_abs_re_add_abs_im _).trans hb)

/-- A box in pixel coordinates containing a parameter matching the stored
endpoint. All margins are evaluated at the pixel parameter c+q. -/
theorem matching_pixel (c q out : ℂ) (n : ℕ) {C eps fee r dx dy : ℝ}
    (hc : 0 ≤ C) (he : 0 < eps)
    (accept : norm1 q ≤ (1/2 : ℝ)^shift (prefixMaximum (envelope (orbit c) 0 C) n) eps*C)
    (stored : ‖out-approximation c q n‖ ≤ fee)
    (hr : 0 ≤ r) (hx : 0 < dx) (hy : 0 < dy)
    (small : lip (c+q) r (n+1) < ‖exactDerivative (c+q) (n+1)‖)
    (fits : fee+eps+lip (c+q) r (n+1)*r ≤ r*‖exactDerivative (c+q) (n+1)‖) :
    ∃ x : ℂ, orbit (c+q+x) (n+1) = out ∧
      |(LAv2Displacement.screenShift dx dy x).1| ≤ r/dx ∧
      |(LAv2Displacement.screenShift dx dy x).2| ≤ r/dy :=
  pixels _ _ _ hr hx hy small (endpoint c q out n hc he accept stored) fits

end
end FractalSharkProofs.ReferenceOrbit.QA
