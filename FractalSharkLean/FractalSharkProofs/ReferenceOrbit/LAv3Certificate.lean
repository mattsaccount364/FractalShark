module

public import FractalSharkProofs.ReferenceOrbit.LAv2ErrorTransfer
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

@[expose] public section

namespace FractalSharkProofs.ReferenceOrbit.LAv3
open LAv2Handoff
noncomputable section

/-- Weights of 1, incoming error, squared Prepare and squared offset. -/
structure Form where
  f : ℝ
  g : ℝ
  u : ℝ
  v : ℝ

def Form.eval (w : Form) (x p q : ℝ) := w.f + w.g*x + w.u*p^2 + w.v*q^2
def Form.Valid (w : Form) := 0 ≤ w.f ∧ 0 ≤ w.g ∧ 0 ≤ w.u ∧ 0 ≤ w.v
def Form.join (w t : Form) : Form :=
  ⟨max w.f t.f, max w.g t.g, max w.u t.u, max w.v t.v⟩

theorem join_bounds (w t : Form) {x p q : ℝ} (hx : 0 ≤ x) :
    w.eval x p q ≤ (w.join t).eval x p q ∧ t.eval x p q ≤ (w.join t).eval x p q := by
  unfold Form.eval Form.join
  constructor
  · gcongr <;> exact le_max_left _ _
  · gcongr <;> exact le_max_right _ _

/-- At entry use a=b=0 and a bound on the full starting magnitude.
For linear updates z bounds the reference modulus and r includes both residuals. -/
structure Update where
  z : ℝ
  a : ℝ
  b : ℝ
  r : ℝ

def Update.factor (s : Update) (P C R : ℝ) := 2*(s.z+s.a*P+s.b*C)+R
def advance (s : Update) (P C R : ℝ) (w : Form) : Form :=
  let h := s.factor P C R
  ⟨h*w.f+s.r,h*w.g,h*w.u+2*s.a^2,h*w.v+2*s.b^2⟩

theorem prefix_le (a : Coefficients) (d c : ℂ) {p q : ℝ} (hp : ‖d‖ ≤ p) (hq : ‖c‖ ≤ q) :
    ‖a.evaluate d c‖ ≤ ‖a.zCoeff‖*p + ‖a.cCoeff‖*q := by
  unfold Coefficients.evaluate
  apply (norm_add_le _ _).trans
  simp only [Complex.norm_mul]
  nlinarith [mul_le_mul_of_nonneg_left hp (norm_nonneg a.zCoeff),
    mul_le_mul_of_nonneg_left hq (norm_nonneg a.cCoeff)]

theorem separated (a b p q : ℝ) :
    (a*p+b*q)^2 ≤ 2*a^2*p^2+2*b^2*q^2 := by
  nlinarith only [sq_nonneg (a*p-b*q)]

/-- Local defect of the actual affine prefix, including the reference residual. -/
theorem affine_defect (z : ℕ → ℂ) (d c target : ℂ) (k : ℕ) :
    idealValue z d c (k+2) - (idealValue z d c (k+1)^2 + target) =
      referenceResidual z (target-c) (k+1) - linearDelta z d c k ^ 2 := by
  simp only [idealValue, linearDelta_succ, referenceResidual]
  ring

theorem prepare_defect (z : ℕ → ℂ) (d c target : ℂ) :
    idealValue z d c 1 - (idealValue z d c 0 ^ 2 + target) =
      referenceResidual z (target-c) 0 := by
  simp [idealValue, linearDelta, coefficients, Coefficients.evaluate, prepare, referenceResidual]
  ring

theorem advance_sound (s : Update) (w : Form) (y exact target out : ℂ)
    {P C R x p q : ℝ}
    (hm : ‖y‖ ≤ s.z+s.a*P+s.b*C)
    (hd : ‖out-(y^2+target)‖ ≤ s.r+(s.a*p+s.b*q)^2)
    (he : ‖y-exact‖ ≤ w.eval x p q) (hr : w.eval x p q ≤ R) :
    ‖out-(exact^2+target)‖ ≤ (advance s P C R w).eval x p q := by
  have ht : ‖y+exact‖ ≤ s.factor P C R := by
    rw [show y+exact = (y+y) - (y-exact) by ring]
    apply (norm_sub_le _ _).trans
    unfold Update.factor
    linarith [norm_add_le y y]
  have h := mul_le_mul he ht (norm_nonneg _) ((norm_nonneg _).trans he)
  rw [show out-(exact^2+target) = out-(y^2+target)+(y-exact)*(y+exact) by ring]
  apply (norm_add_le _ _).trans
  rw [Complex.norm_mul]
  simp only [advance, Form.eval] at h ⊢
  linarith only [hd,h,separated s.a s.b p q]

/-- Include these weights in the peak only. -/
def guard (P C R : ℝ) : Form := ⟨0,1,R/P^2,R/C^2⟩

theorem domain {P C R x p q : ℝ} (hP : 0 < P) (hC : 0 < C) (hR : 0 < R)
    (hx : 0 ≤ x) (ok : (guard P C R).eval x p q ≤ R) :
    x ≤ R ∧ p ≤ P ∧ q ≤ C := by
  simp only [guard,Form.eval,zero_add,one_mul] at ok
  have hu : 0 ≤ R/P^2*p^2 := by positivity
  have hv : 0 ≤ R/C^2*q^2 := by positivity
  refine ⟨by linarith, ?_, ?_⟩
  · have h : R*p^2/P^2 ≤ R := by rw [mul_div_right_comm]; linarith
    have := (div_le_iff₀ (by positivity : 0 < P^2)).mp h
    nlinarith [le_of_mul_le_mul_left this hR]
  · have h : R*q^2/C^2 ≤ R := by rw [mul_div_right_comm]; linarith
    have := (div_le_iff₀ (by positivity : 0 < C^2)).mp h
    nlinarith [le_of_mul_le_mul_left this hR]

end
end FractalSharkProofs.ReferenceOrbit.LAv3
