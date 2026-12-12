module

public import FractalSharkProofs.ReferenceOrbit.LAv3Traversal
public import FractalSharkProofs.ReferenceOrbit.LAv3Encoding
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

@[expose] public section

namespace FractalSharkProofs.ReferenceOrbit.LAv3
open LAv2Handoff
noncomputable section

open LAv2Acceptance

theorem rectangle {u v w : ℝ} (hu : u ≤ w/2) (hv : v ≤ w/2) : u+v ≤ w := by
  linarith

theorem strict_region {v w : ℝ} (hv : 0 < v) (hw : 0 < w) :
    ∃ q : ℝ, w/2 < v*q^2 ∧ v*q^2 ≤ w := by
  refine ⟨Real.sqrt (w/v), ?_⟩
  rw [Real.sq_sqrt (by positivity), mul_div_cancel₀ _ hv.ne']
  constructor <;> linarith

theorem incoming_limit (w : Form) (p q x budget : ℝ) (hg : 0 < w.g) :
    w.eval x p q ≤ budget ↔ x ≤ (budget-w.f-w.u*p^2-w.v*q^2)/w.g := by
  rw [le_div_iff₀ hg]
  unfold Form.eval
  constructor <;> intro h <;> linarith

/-- Both native restrictions include the same junction term before
transporting the right child's prepared threshold. -/
theorem critical_return (left right : Thresholds) (a : Coefficients)
    (z off prep : ℂ) (stage scale : ℝ) (h : chebyshev a.cCoeff ≠ 0)
    (small : chebyshev z / chebyshev a.cCoeff * scale ≤ chebyshev off)
    (w : Form) (x p q budget : ℝ) (ok : w.eval x p q ≤ budget) :
    ¬ Accepts (left.step a z scale scale) stage prep off ∧
    ¬ Accepts (left.composite right a z scale scale) stage prep off ∧
    w.eval x p q ≤ budget := by
  have step : (left.step a z scale scale).offset ≤ chebyshev off := by
    simp only [Thresholds.step,restrict,h,ite_false]
    exact (min_le_right _ _).trans small
  have comp : (left.composite right a z scale scale).offset ≤ chebyshev off := by
    unfold Thresholds.composite
    simp only [restrict]
    split
    · exact step
    · exact (min_le_left _ _).trans step
  exact ⟨fun t => (not_lt_of_ge ((min_le_right _ _).trans step)) t.2,
    fun t => (not_lt_of_ge ((min_le_right _ _).trans comp)) t.2,ok⟩

/-- For every positive slack, even an exact zero reference permits a
nonzero input whenever the new offset weight is positive. -/
theorem positive_radius (w : Form) {budget : ℝ} (hv : 0 < w.v) (hf : w.f < budget) :
    ∃ q : ℝ, 0 < q ∧ w.eval 0 0 q ≤ budget := by
  refine ⟨Real.sqrt ((budget-w.f)/w.v), Real.sqrt_pos.2 (div_pos (sub_pos.mpr hf) hv), ?_⟩
  simp only [Form.eval, Real.sq_sqrt (div_pos (sub_pos.mpr hf) hv).le,
    mul_div_cancel₀ _ hv.ne']
  linarith


/-- A shared prefix contract for directly built and composed affine maps.
Use the exact coefficients of each represented prefix. Discrepancies of
the stored final map are charged only when committing. -/
def affineStep (z : ℕ → ℂ) (r : ℕ → ℝ) (entry : ℝ) : ℕ → Update
  | 0 => ⟨entry,0,0,r 0⟩
  | k+1 =>
    let a := coefficients z k
    ⟨‖z (k+1)‖,‖a.zCoeff‖,‖a.cCoeff‖,r (k+1)⟩

theorem affine_contract (z : ℕ → ℂ) (d c target output : ℂ) (r : ℕ → ℝ)
    (length : ℕ) {entry P C R p q charge : ℝ}
    (hP : 0 < P) (hC : 0 < C) (hR : 0 < R)
    (hd : ‖prepare (z 0) d‖ ≤ p) (hc : ‖c‖ ≤ q) (he : ‖z 0+d‖ ≤ entry)
    (hr : ∀ k < length, ‖referenceResidual z (target-c) k‖ ≤ r k)
    (hout : ‖output-idealValue z d c length‖ ≤ charge) :
    RowData.Contract ⟨affineStep z r entry,P,C,R,length,charge⟩
      (idealValue z d c) target output p q := by
  refine ⟨hP,hC,hR,?_,?_,hout⟩
  · intro hp hq k _
    cases k with
    | zero => simpa [idealValue, affineStep] using he
    | succ k =>
      simp only [idealValue,affineStep,linearDelta]
      apply (norm_add_le _ _).trans
      rw [add_assoc]
      exact add_le_add le_rfl (prefix_le _ _ _ (hd.trans hp) (hc.trans hq))
  · intro k hk
    cases k with
    | zero =>
      rw [prepare_defect]
      simpa [affineStep] using hr 0 hk
    | succ k =>
      rw [affine_defect]
      apply (norm_sub_le _ _).trans
      rw [Complex.norm_pow]
      exact add_le_add (hr _ hk) (pow_le_pow_left₀ (norm_nonneg _)
        (prefix_le (coefficients z k) _ _ hd hc) 2)

open ScalarRebase

theorem scalar_handoff {p : Prefix} {a : Arithmetic} {anchor offset target y : ℂ}
    (b : ErrorBudget (p := p) a anchor offset) (fuel : ℕ) (s : State p)
    {budget x e : ℝ} {i : ℕ} (w : Walk target budget i y x s.iteration s.value e)
    (hin : ‖y-orbit target i‖ ≤ x) :
    (run a offset fuel s).error target ≤ b.runBound target fuel s (2*e) := by
  apply b.run_le
  have h := (walk_sound w hin).1
  let z := s.value-orbit target s.iteration
  change norm1 z ≤ 2*e
  unfold norm1
  linarith [Complex.abs_re_le_norm z, Complex.abs_im_le_norm z, show ‖z‖ ≤ e from h]

theorem packed_sound (d : RowData) {w : Fin 4 → Word} (hc : Codes d.maximum w)
    {y : ℕ → ℂ} {target output : ℂ} {p q x budget : ℝ} {i : ℕ}
    (h : d.Contract y target output p q) (hin : ‖y 0-orbit target i‖ ≤ x)
    {t : Form} (ht : unpack w = some t) (ok : t.eval x p q ≤ budget) (hr : budget ≤ d.R) :
    (∀ k ≤ d.length, ‖y k-orbit target (i+k)‖ ≤ budget) ∧
    ‖output-orbit target (i+d.length)‖ ≤ d.endpoint.eval x p q ∧
    d.endpoint.eval x p q ≤ budget := by
  obtain ⟨s,hs,le⟩ := encoded_le ((norm_nonneg _).trans hin) p q hc
  rw [ht] at hs
  cases hs
  exact d.sound h hin (le.trans ok) hr


/-- The finite scan rounds each affine recurrence. Charge its local residual
once, instead of assuming its coefficients are exact orbit derivatives. -/
theorem rounded_defect (z next target c d : ℂ) (a b : Coefficients)
    {p q r : ℝ} (hp : ‖d‖ ≤ p) (hq : ‖c‖ ≤ q)
    (hr : ‖next-(z^2+(target-c))‖ + p*‖b.zCoeff-2*z*a.zCoeff‖ +
      q*‖b.cCoeff-(2*z*a.cCoeff+1)‖ ≤ r) :
    ‖next+b.evaluate d c-((z+a.evaluate d c)^2+target)‖ ≤
      r+(‖a.zCoeff‖*p+‖a.cCoeff‖*q)^2 := by
  rw [show next+b.evaluate d c-((z+a.evaluate d c)^2+target) =
    next-(z^2+(target-c)) + d*(b.zCoeff-2*z*a.zCoeff) +
    c*(b.cCoeff-(2*z*a.cCoeff+1)) - a.evaluate d c ^ 2 by
      unfold Coefficients.evaluate; ring]
  apply (norm_sub_le _ _).trans
  rw [Complex.norm_pow]
  refine add_le_add ?_ (pow_le_pow_left₀ (norm_nonneg _) (prefix_le _ _ _ hp hq) 2)
  apply (norm_add_le _ _).trans
  apply le_trans (add_le_add (norm_add_le _ _) le_rfl)
  rw [Complex.norm_mul,Complex.norm_mul]
  exact le_trans (add_le_add (add_le_add le_rfl (mul_le_mul_of_nonneg_right hp
    (norm_nonneg _))) (mul_le_mul_of_nonneg_right hq (norm_nonneg _))) hr

/-- A zero junction eliminates the v2 composite's entire offset domain.
A positive v3 slack permits a strictly positive offset on the same row. -/
theorem zero_junction (left right : Thresholds) (a : Coefficients)
    (stage scale : ℝ) (ha : chebyshev a.cCoeff ≠ 0)
    (w : Form) {budget : ℝ} (hv : 0 < w.v) (hf : w.f < budget) :
    ∃ q : ℝ, 0 < q ∧ ¬Accepts (left.composite right a 0 scale scale) stage 0 (q : ℂ) ∧
      w.eval 0 0 q ≤ budget := by
  obtain ⟨q,hq,h⟩ := positive_radius w hv hf
  have small : chebyshev 0 / chebyshev a.cCoeff * scale ≤ chebyshev (q : ℂ) := by
    simp [chebyshev]
  exact ⟨q,hq,(critical_return left right a 0 q 0 stage scale ha small w 0 0 q budget h).2⟩

theorem scaled_inputs (w : Form) (x p q t : ℝ) :
    w.eval x (t*p) (t*q) = w.f + w.g*x + t^2*(w.u*p^2+w.v*q^2) := by
  unfold Form.eval
  ring

theorem smaller_inputs (w : Form) (hw : w.Valid) {x p q X P C : ℝ}
    (hx : x ≤ X) (hp : p ≤ P) (hq : q ≤ C) (p0 : 0 ≤ p) (q0 : 0 ≤ q) :
    w.eval x p q ≤ w.eval X P C := by
  obtain ⟨_,hg,hu,hv⟩ := hw
  unfold Form.eval
  gcongr

end
end FractalSharkProofs.ReferenceOrbit.LAv3
