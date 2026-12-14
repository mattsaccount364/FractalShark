module

public import FractalSharkProofs.ReferenceOrbit.LAv3Adaptive
public import FractalSharkProofs.ReferenceOrbit.LAv2Acceptance
public import FractalSharkProofs.ReferenceOrbit.GPU.WholeOrbit
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-! Nonzero offsets, repeated two-update skips, and a global error
budget on a contracting return. No step-count factor in the bound. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.LAv3.PeriodTwo
open LAv2Handoff LAv2Acceptance
noncomputable section

def Q : ℝ := 1/2^26
def R : ℝ := 1/2^25
def E : ℝ := 1/2^48
def B : ℝ := 1/2^49
def ref := orbit (-1)
def gates := stage0Thresholds ref defaultScale defaultScale 1

theorem thresholds : gates = ⟨defaultScale, defaultScale⟩ := by
  norm_num [gates,stage0Thresholds,Thresholds.step,Thresholds.seed,ref,orbit,
    coefficients,restrict,chebyshev,defaultScale]

def jump (x q : ℂ) := linearDelta ref x q 1

theorem expand (x q : ℂ) : jump x q = -(2*x^2+q) := by
  unfold jump
  rw [linearDelta_succ]
  simp only [ref,orbit,linearDelta,coefficients,Coefficients.evaluate,prepare]
  ring

theorem returned (q : ℂ) (i : ℕ) :
    let z := orbit (-1+q) i
    orbit (-1+q) (i+2) = jump z q + (z^2+q)^2 := by
  dsimp only
  rw [orbit,orbit,expand]
  ring

theorem admitted {x q : ℂ} (hx : ‖x‖ ≤ R) (hq : ‖q‖ ≤ Q) :
    Accepts gates gates.offset (prepare (ref 0) x) q := by
  have hc (v : ℂ) : chebyshev v ≤ ‖v‖ :=
    max_le (Complex.abs_re_le_norm _) (Complex.abs_im_le_norm _)
  rw [thresholds, Accepts]
  simp only [min_self,ref,orbit,prepare,mul_zero,zero_add]
  constructor
  · apply (hc _).trans_lt
    rw [Complex.norm_mul]
    exact (mul_self_le_mul_self (norm_nonneg _) hx).trans_lt (by norm_num [R,defaultScale])
  · exact ((hc q).trans hq).trans_lt (by norm_num [Q,defaultScale])

theorem stays {x q e : ℂ} (hx : ‖x‖ ≤ R) (hq : ‖q‖ ≤ Q) (he : ‖e‖ ≤ B) :
    ‖jump x q + e‖ ≤ R := by
  rw [expand]
  refine (norm_add_le _ _).trans ?_
  rw [norm_neg]
  refine (add_le_add ((norm_add_le _ _).trans (add_le_add ?_ hq)) he).trans
    (show 2*R^2+Q+B ≤ R by norm_num [R,Q,B])
  rw [Complex.norm_mul,Complex.norm_ofNat,Complex.norm_pow]
  exact mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (norm_nonneg _) hx 2) (by norm_num)

theorem discarded {y q : ℂ} (hy : ‖y‖ ≤ R) (hq : ‖q‖ ≤ Q) :
    ‖(y^2+q)^2‖ ≤ 1/2^50 := by
  rw [Complex.norm_pow]
  have h : ‖y^2+q‖ ≤ R^2+Q := by
    refine (norm_add_le _ _).trans (add_le_add ?_ hq)
    rw [Complex.norm_pow]
    exact pow_le_pow_left₀ (norm_nonneg _) hy 2
  exact (pow_le_pow_left₀ (norm_nonneg _) h 2).trans (by norm_num [Q,R])

theorem contract {x y : ℂ} (q : ℂ) (hx : ‖x‖ ≤ R) (hy : ‖y‖ ≤ R)
    (near : ‖x-y‖ ≤ E) : ‖jump x q-jump y q‖ ≤ 2*E*(R+R) := by
  rw [show jump x q-jump y q = -(2*(x-y)*(x+y)) by rw [expand,expand]; ring,
    norm_neg,Complex.norm_mul,Complex.norm_mul,Complex.norm_ofNat]
  exact mul_le_mul (mul_le_mul_of_nonneg_left near (by norm_num))
    ((norm_add_le _ _).trans (add_le_add hx hy)) (norm_nonneg _) (by unfold E; positivity)

def iterate (q : ℂ) (err : ℕ → ℂ) : ℕ → ℂ
  | 0 => 0
  | n+1 => jump (iterate q err n) q + err n

theorem global {q : ℂ} {err : ℕ → ℂ} (hq : ‖q‖ ≤ Q) (budget : ∀ n, ‖err n‖ ≤ B)
    (n : ℕ) :
    let x := iterate q err n
    let y := orbit (-1+q) (2*n)
    ‖x‖ ≤ R ∧ ‖y‖ ≤ R ∧ ‖x-y‖ ≤ E := by
  induction n with
  | zero => norm_num [iterate,orbit,R,E]
  | succ n ih =>
    obtain ⟨hx,hy,hxy⟩ := ih
    have omission := discarded hy hq
    dsimp only
    rw [iterate, Nat.mul_succ, returned]
    refine ⟨stays hx hq (budget n), stays hy hq (omission.trans (by norm_num [B])),?_⟩
    rw [add_sub_add_comm]
    exact (norm_add_le _ _).trans ((add_le_add (contract q hx hy hxy)
      ((norm_sub_le _ _).trans (add_le_add (budget n) omission))).trans (by norm_num [R,E,B]))

/-- The ideal intermediate is the nonlinear preparation plus offset.
The additive delivery allowance applies only to the completed row. -/
theorem all_updates {q : ℂ} {err : ℕ → ℂ} (hq : ‖q‖ ≤ Q) (budget : ∀ n, ‖err n‖ ≤ B)
    (n limit : ℕ) :
    let x := iterate q err n
    Accepts gates gates.offset (prepare (ref 0) x) q ∧
    ‖x-orbit (-1+q) (2*n)‖ ≤ E ∧
    ‖(-1+x^2+q)-orbit (-1+q) (2*n+1)‖ ≤ E ∧
    outcome (-1+q) limit = (limit,false) := by
  obtain ⟨hx,hy,hxy⟩ := global hq budget n
  refine ⟨admitted hx hq,hxy,?_,period_two_fresh _ _ ?_⟩
  · rw [orbit,show ∀ x y : ℂ, -1+x^2+q-(y^2+(-1+q)) = (x-y)*(x+y) by intros; ring,
      Complex.norm_mul]
    exact (mul_le_mul hxy ((norm_add_le _ _).trans (add_le_add hx hy))
      (norm_nonneg _) (by unfold E; positivity)).trans (by norm_num [R,E])
  · rw [show -1+q+1 = q by ring]
    exact hq.trans (by norm_num [Q])

open GPU.Dispatch

/-- The constructor needs only the first three readable samples,
even if the reference was advanced farther than the period. -/
def stored (d : Device (-1)) (fuel k : ℕ) :=
  (0 :: (render d fuel).entries)[k]?.getD 0

theorem published_pair (d : Device (-1)) (fuel : ℕ) (live : 2 ≤ (render d fuel).exit.published)
    (x q : ℂ) :
    let sample := stored d fuel
    sample 2 = 0 ∧ stage0Thresholds sample defaultScale defaultScale 1 = gates ∧
      linearDelta sample x q 1 = jump x q := by
  have h (i : ℕ) (hi : i ≤ 2) : stored d fuel i = ref i := by
    rw [stored,published_at d fuel i (hi.trans live)]
    rfl
  dsimp only
  rw [h 2 le_rfl]
  refine ⟨by norm_num [ref,orbit], ?_, ?_⟩
  · rw [stage0Thresholds,stage0Thresholds,coefficients,h 1 (by decide)]
    rfl
  · rw [linearDelta,coefficients,coefficients,h 0 (by decide),h 1 (by decide)]
    rfl

/- The return-row invariant for a general reference period. After
rewinding, the next input is the full endpoint rather than a displacement
from a fictitious zero endpoint. -/
namespace ReturnRow

def apply (a : Coefficients) (endpoint q x : ℂ) :=
  endpoint + a.evaluate (prepare 0 x) q

structure Certificate (a : Coefficients) (endpoint q : ℂ) (row : Thresholds)
    (stage r localError omission budget : ℝ) : Prop where
  radius : 0 ≤ r
  error : 0 ≤ budget
  prepared : r^2 < row.prepared
  offset : ‖q‖ < min stage row.offset
  closed : ‖endpoint + q * a.cCoeff‖ + r^2 * ‖a.zCoeff‖ + max localError omission ≤ r
  transfer : budget * (r+r) * ‖a.zCoeff‖ + (localError + omission) ≤ budget

variable {a : Coefficients} {endpoint q : ℂ} {row : Thresholds}
  {stage r localError omission budget : ℝ}
  (cert : Certificate a endpoint q row stage r localError omission budget)
include cert

theorem accepts {x : ℂ} (hx : ‖x‖ ≤ r) : Accepts row stage (prepare 0 x) q := by
  have hc (z : ℂ) : chebyshev z ≤ ‖z‖ :=
    max_le (Complex.abs_re_le_norm _) (Complex.abs_im_le_norm _)
  refine ⟨(hc _).trans_lt ?_,(hc q).trans_lt cert.offset⟩
  simp only [prepare,mul_zero,zero_add,Complex.norm_mul]
  exact (mul_self_le_mul_self (norm_nonneg _) hx).trans_lt (by rw [← sq]; exact cert.prepared)

theorem stays {x e : ℂ} (hx : ‖x‖ ≤ r) (he : ‖e‖ ≤ max localError omission) :
    ‖apply a endpoint q x + e‖ ≤ r := by
  rw [show apply a endpoint q x = (endpoint + q*a.cCoeff) + x^2*a.zCoeff by
    unfold apply Coefficients.evaluate prepare; ring]
  refine (norm_add_le _ _).trans ((add_le_add ((norm_add_le _ _).trans
    (add_le_add le_rfl ?_)) he).trans cert.closed)
  rw [Complex.norm_mul,Complex.norm_pow]
  exact mul_le_mul_of_nonneg_right (pow_le_pow_left₀ (norm_nonneg _) hx 2) (norm_nonneg _)

/-- The bound is uniform over any number of returns. The two residuals
are independent and may depend on the step, including accumulated
reference and rounding errors. No assumption about intermediate escape
can be inferred from a return-only certificate. -/
theorem repeated (x y : ℕ → ℂ) (start : ‖x 0‖ ≤ r) (target : ‖y 0‖ ≤ r)
    (near : ‖x 0 - y 0‖ ≤ budget)
    (delivery : ∀ i, ‖x (i+1) - apply a endpoint q (x i)‖ ≤ localError)
    (exact : ∀ i, ‖y (i+1) - apply a endpoint q (y i)‖ ≤ omission) (n : ℕ) :
    Accepts row stage (prepare 0 (x n)) q ∧ ‖x n‖ ≤ r ∧ ‖y n‖ ≤ r ∧ ‖x n-y n‖ ≤ budget := by
  induction n with
  | zero => exact ⟨accepts cert start,start,target,near⟩
  | succ n ih =>
    obtain ⟨_,hx,hy,hxy⟩ := ih
    let f := apply a endpoint q
    have nx := stays cert hx ((delivery n).trans (le_max_left _ _))
    have ny := stays cert hy ((exact n).trans (le_max_right _ _))
    rw [add_sub_cancel] at nx ny
    refine ⟨accepts cert nx,nx,ny,?_⟩
    have hd : ‖f (x n)-f (y n)‖ ≤ budget * (r+r) * ‖a.zCoeff‖ := by
      rw [show f (x n)-f (y n) = (x n-y n)*(x n+y n)*a.zCoeff by
        unfold f apply Coefficients.evaluate prepare; ring,Complex.norm_mul,Complex.norm_mul]
      exact mul_le_mul_of_nonneg_right
        (mul_le_mul hxy ((norm_add_le _ _).trans (add_le_add hx hy)) (norm_nonneg _) cert.error)
        (norm_nonneg _)
    rw [show x (n+1)-y (n+1) = f (x n)-f (y n) +
      ((x (n+1)-f (x n))-(y (n+1)-f (y n))) by ring]
    exact (norm_add_le _ _).trans ((add_le_add hd
      ((norm_sub_le _ _).trans (add_le_add (delivery n) (exact n)))).trans cert.transfer)

omit cert in
theorem period_two {q : ℂ} (hq : ‖q‖ ≤ Q) :
    Certificate ⟨-2,-1⟩ 0 q gates gates.offset R B (1/2^50) E := by
  rw [thresholds]
  constructor <;> norm_num [R,B,E,defaultScale] <;> unfold Q at hq <;> linarith

end ReturnRow

end
end FractalSharkProofs.ReferenceOrbit.LAv3.PeriodTwo
