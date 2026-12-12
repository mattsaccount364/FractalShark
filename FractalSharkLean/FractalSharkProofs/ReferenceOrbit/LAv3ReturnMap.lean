module

public import FractalSharkProofs.ReferenceOrbit.LAv3Comparison
public import FractalSharkProofs.ReferenceOrbit.LAv2Displacement
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

@[expose] public section

namespace FractalSharkProofs.ReferenceOrbit.LAv3
open LAv2Handoff
noncomputable section

open ScalarRebase

/-- The sample conversion error eta is multiplied by the native delta.
tau is the remaining local residual, including offset delivery. -/
theorem displacement_error (z d eta e tau : ℂ) :
    ‖prepare (z+eta) (d+e) + tau - prepare z d‖ ≤
      (2*‖z+d‖+‖e‖)*‖e‖ + 2*‖eta‖*‖d+e‖ + ‖tau‖ := by
  rw [show prepare (z+eta) (d+e) + tau - prepare z d =
    (2*(z+d)+e)*e + 2*eta*(d+e) + tau by unfold prepare; ring]
  apply (norm_add_le _ _).trans
  apply add_le_add _ le_rfl
  apply (norm_add_le _ _).trans
  simp only [Complex.norm_mul, Complex.norm_ofNat]
  have h := norm_add_le (2*(z+d)) e
  rw [Complex.norm_mul, Complex.norm_ofNat] at h
  exact add_le_add (mul_le_mul_of_nonneg_right h (norm_nonneg _)) le_rfl

theorem scalar_row (z d c : ℂ) :
    linearDelta (fun _ => z) d c 0 = deltaStep z d c := by
  simp [linearDelta,coefficients,Coefficients.evaluate,deltaStep,prepare]

/-- Use the omission certificate at the true entry, with a cap inflated
by gamma. The affine gain acts on prepared error only. -/
theorem prepared_transfer (a stored : Coefficients) (p t q out exactZ : ℂ)
    {gamma omission arithmetic : ℝ} (hp : ‖t-p‖ ≤ gamma)
    (ho : ‖a.evaluate p q-exactZ‖ ≤ omission)
    (he : ‖out-stored.evaluate t q‖ ≤ arithmetic) :
    ‖p‖ ≤ ‖t‖ + gamma ∧
    ‖out-exactZ‖ ≤ arithmetic + ‖t‖*‖stored.zCoeff-a.zCoeff‖ +
      ‖q‖*‖stored.cCoeff-a.cCoeff‖ + gamma*‖a.zCoeff‖ + omission := by
  constructor
  · have h := norm_sub_norm_le p t
    rw [norm_sub_rev] at h
    linarith
  rw [show out-exactZ = out-stored.evaluate t q + t*(stored.zCoeff-a.zCoeff) +
    q*(stored.cCoeff-a.cCoeff) + (t-p)*a.zCoeff + (a.evaluate p q-exactZ) by
      unfold Coefficients.evaluate; ring]
  apply (norm_add_le _ _).trans
  apply add_le_add _ ho
  apply (norm_add_le _ _).trans
  apply add_le_add
  · apply (norm_add_le _ _).trans
    rw [Complex.norm_mul q]
    apply add_le_add _ le_rfl
    apply (norm_add_le _ _).trans
    rw [Complex.norm_mul]
    exact add_le_add he le_rfl
  · rw [Complex.norm_mul]
    exact mul_le_mul_of_nonneg_right hp (norm_nonneg _)

theorem origin_return (a : Coefficients) (endpoint d q : ℂ) :
    endpoint + a.evaluate (prepare 0 d) q = LAv2AT.returnMap a endpoint q d := by
  unfold Coefficients.evaluate prepare LAv2AT.returnMap
  ring

/-- Division-free radius check on the transformed squared magnitude.
Includes equality and zero omission weight. -/
theorem transformed_gate (w : Form) (a z : ℂ) (x q budget : ℝ) (ha : a ≠ 0) :
    w.eval x ‖prepare 0 (z/a)‖ q ≤ budget ↔
    w.u * Complex.normSq z ^ 2 ≤ (budget-w.f-w.g*x-w.v*q^2)*Complex.normSq a ^ 2 := by
  have h : ‖prepare 0 (z/a)‖ = Complex.normSq z / Complex.normSq a := by
    rw [← Complex.normSq_div]
    rw [show prepare 0 (z/a) = z/a * (z/a) by simp [prepare],Complex.norm_mul,
      Complex.norm_mul_self_eq_normSq]
  rw [Form.eval,h,div_pow,← mul_div_assoc]
  rw [← div_le_iff₀ (pow_pos (Complex.normSq_pos.mpr ha) 2)]
  constructor <;> intro t <;> linarith

/-- Shadow decoding divides by the stored A exactly. Charge the actual
rounded reciprocal only at the exit of the transformed loop. -/
theorem transformed_step (a : Coefficients) (endpoint q w next : ℂ)
    {err : ℝ} (ha : a.zCoeff ≠ 0)
    (h : ‖next-(w^2+LAv2AT.transformedParameter a endpoint q)‖ ≤ err) :
    ‖next/a.zCoeff-LAv2AT.returnMap a endpoint q (w/a.zCoeff)‖ ≤ err/‖a.zCoeff‖ := by
  rw [← LAv2AT.unscale_step _ _ _ _ ha,← sub_div,Complex.norm_div]
  exact div_le_div_of_nonneg_right h (norm_nonneg _)

/-- A full-period transformed update is an ordinary Walk.jump contract.
The stored scale need not equal the exact prefix coefficient. The step
residual includes transformed parameter delivery and multiply/add errors. -/
theorem transformed_contract (z : ℕ → ℂ) (n : ℕ) (stored : Coefficients)
    (q target w next : ℂ) (r : ℕ → ℝ) {P C R entry err : ℝ}
    (hz : z 0 = 0) (ha : stored.zCoeff ≠ 0)
    (hP : 0 < P) (hC : 0 < C) (hR : 0 < R)
    (he : ‖w/stored.zCoeff‖ ≤ entry)
    (hr : ∀ k < n+1, ‖referenceResidual z (target-q) k‖ ≤ r k)
    (hs : ‖next-(w^2+LAv2AT.transformedParameter stored (z (n+1)) q)‖ ≤ err) :
    let d := w/stored.zCoeff
    let t := prepare 0 d
    let a := coefficients z n
    let charge := err/‖stored.zCoeff‖ + ‖t‖*‖stored.zCoeff-a.zCoeff‖ +
      ‖q‖*‖stored.cCoeff-a.cCoeff‖
    RowData.Contract ⟨affineStep z r entry,P,C,R,n+1,charge⟩
      (idealValue z d q) target (next/stored.zCoeff) ‖t‖ ‖q‖ := by
  intro d t a charge
  apply affine_contract _ _ _ _ _ _ _ hP hC hR (by rw [hz])
    le_rfl (by rw [hz,zero_add]; exact he) hr
  have h := transformed_step stored (z (n+1)) q w next ha hs
  rw [← origin_return] at h
  have h' : ‖next/stored.zCoeff-z (n+1)-stored.evaluate t q‖ ≤ err/‖stored.zCoeff‖ := by
    rw [sub_sub]
    exact h
  have bound := (prepared_transfer a stored t t q _ (a.evaluate t q)
    (gamma := 0) (omission := 0) (by simp) (by simp) h').2
  rw [idealValue,linearDelta,hz,← sub_sub]
  simpa only [zero_mul,add_zero] using bound

theorem invariant (T : ℝ → ℝ) (e : ℕ → ℝ) {X : ℝ} (start : e 0 ≤ X)
    (mono : MonotoneOn T (Set.Icc 0 X)) (pos : ∀ n, 0 ≤ e n)
    (step : ∀ n, e n ≤ X → e (n+1) ≤ T (e n)) (cap : T X ≤ X) (n : ℕ) :
    e n ≤ X := by
  induction n with
  | zero => exact start
  | succ n ih => exact (step n ih).trans ((mono ⟨pos n,ih⟩ ⟨(pos 0).trans start,le_rfl⟩ ih).trans cap)

/-- Rationalized smaller root also works for B=0, including C=0. -/
theorem fixed_point {A B C : ℝ} (ha : A < 1) (hc : 0 ≤ C)
    (hd : 0 ≤ (1-A)^2-4*B*C) :
    let X := 2*C/(1-A+Real.sqrt ((1-A)^2-4*B*C))
    0 ≤ X ∧ C+A*X+B*X^2 = X := by
  have hp := sub_pos.mpr ha
  have h := Real.sq_sqrt hd
  dsimp
  constructor
  · positivity
  · have hn := Real.sqrt_nonneg ((1-A)^2-4*B*C)
    generalize Real.sqrt ((1-A)^2-4*B*C) = s at hn h ⊢
    have hs : 0 < 1-A+s := by linarith
    field_simp
    linarith only [congrArg (fun t : ℝ => C*t) h]

end
end FractalSharkProofs.ReferenceOrbit.LAv3
