module
public import FractalSharkProofs.ReferenceOrbit.EscapeWindow
public import FractalSharkProofs.ReferenceOrbit.LAv3PeriodTwo
public import FractalSharkProofs.ReferenceOrbit.LAv2Omission
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Positivity

/-! What the two construction scales alone buy. The comparison uses the
unrounded Stage 0 generator and includes all nonlinear propagation. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.LAv3.ScaleStudy
open LAv2Acceptance LAv2Handoff LAv2Omission
noncomputable section

theorem box (a : ℂ) : ‖a‖^2 ≤ 2 * chebyshev a ^ 2 := by
  rw [← Complex.normSq_eq_norm_sq]
  exact (FastTail.square a).2

theorem product (a b : ℂ) : ‖a*b‖ ≤ 2 * chebyshev a * chebyshev b := by
  have h := mul_le_mul (box a) (box b) (sq_nonneg _) (by positivity)
  have p : 0 ≤ chebyshev a := (abs_nonneg _).trans (le_max_left _ _)
  have q : 0 ≤ chebyshev b := (abs_nonneg _).trans (le_max_left _ _)
  rw [norm_mul]
  exact le_of_sq_le_sq (by nlinarith only [h]) (by positivity)

-- Independent prepared and offset exponents need not coincide.
theorem prefixBound {z : ℕ → ℂ} {p q R stage : ℝ} {k n : ℕ} {x dc : ℂ}
    (hp : 0 ≤ p) (hq : 0 ≤ q) (hk : k < n) (hz : ‖z (k+1)‖ ≤ R)
    (ok : Accepts (stage0Thresholds z p q n) stage (prepare (z 0) x) dc) :
    ‖linearDelta z x dc k‖ ≤ 2 * R * (p+q) := by
  have hh := stage0_prefix_restrictions z hp hq hk
  have cap : chebyshev (z (k+1)) ≤ R :=
    (max_le (Complex.abs_re_le_norm _) (Complex.abs_im_le_norm _)).trans hz
  have nn (w : ℂ) : 0 ≤ chebyshev w := (abs_nonneg _).trans (le_max_left _ _)
  have a := mul_le_mul_of_nonneg_left ok.1.le (nn (coefficients z k).zCoeff)
  have b := mul_le_mul_of_nonneg_left (ok.2.le.trans (min_le_right _ _))
    (nn (coefficients z k).cCoeff)
  unfold linearDelta Coefficients.evaluate
  apply (norm_add_le _ _).trans
  apply (add_le_add (product _ _) (product _ _)).trans
  nlinarith only [a,b,hh.1,hh.2,mul_le_mul_of_nonneg_right cap hp,mul_le_mul_of_nonneg_right cap hq]

def cost (D : ℝ) (n : ℕ) : ℝ := D^2 * (5^n-1)/4

theorem grow (D : ℝ) (k : ℕ) : cost D (k+1) = 5 * cost D k + D^2 := by
  unfold cost
  rw [pow_succ]
  ring

theorem omission {z : ℕ → ℂ} {p q R stage ε : ℝ} {n : ℕ} {x dc : ℂ}
    (hp : 0 ≤ p) (hq : 0 ≤ q) (hz : ∀ k < n, ‖z (k+1)‖ ≤ R)
    (ok : Accepts (stage0Thresholds z p q n) stage (prepare (z 0) x) dc)
    (gain : 2*R + 2*(2*R*(p+q)) + ε ≤ 5) (fits : cost (2*R*(p+q)) n ≤ ε)
    (k : ℕ) (hk : k ≤ n) : ‖difference z x dc (k+1)‖ ≤ ε := by
  let D := 2*R*(p+q)
  have cap (i : ℕ) (hi : i ≤ n) : cost D i ≤ ε := by
    apply le_trans _ fits
    unfold cost
    exact div_le_div_of_nonneg_right (mul_le_mul_of_nonneg_left
      (sub_le_sub (pow_le_pow_right₀ (by norm_num : (1:ℝ) ≤ 5) hi) le_rfl) (sq_nonneg D)) (by norm_num)
  suffices ‖difference z x dc (k+1)‖ ≤ cost D k from this.trans (cap k hk)
  induction k with
  | zero => simp [cost]
  | succ k ih =>
    have de := ih (by omega)
    have da := prefixBound hp hq hk (hz k hk) ok
    rw [difference_succ, grow]
    apply (norm_add_le _ _).trans
    rw [norm_mul,norm_pow]
    refine add_le_add (mul_le_mul ?_ de (norm_nonneg _) (by norm_num))
      (pow_le_pow_left₀ (norm_nonneg _) da 2)
    apply (norm_add_le _ _).trans
    apply (add_le_add (norm_add_le _ _) (de.trans (cap k (by omega)))).trans
    rw [norm_mul,norm_mul,Complex.norm_ofNat]
    linarith only [da,hz k hk,gain]

def fitsBits (j b k : ℕ) := 16 * (5^k - 1) * 2^b ≤ 2^(2*j)
instance (j b k : ℕ) : Decidable (fitsBits j b k) := by unfold fitsBits; infer_instance

theorem dyadic (j b k : ℕ) :
    cost (2*2*(1/2^j+1/2^j)) k ≤ 1/2^b ↔ fitsBits j b k := by
  unfold fitsBits cost
  have h : 1 ≤ (5:ℕ)^k := Nat.one_le_pow k 5 (by decide)
  rw [← Nat.cast_le (α := ℝ)]
  push_cast [Nat.cast_sub h]
  rw [mul_comm 2 j, pow_mul]
  field_simp
  constructor <;> intro e <;> linarith only [e]

-- Direct application to a physical prefix. The exponent bound also
-- discharges the nonlinear gain condition for all three tolerances.
theorem dial {z : ℕ → ℂ} {stage : ℝ} {n j b : ℕ} {x dc : ℂ}
    (scale : 12 ≤ j) (accuracy : 24 ≤ b) (fits : fitsBits j b n)
    (hz : ∀ k < n, ‖z (k+1)‖ ≤ 2)
    (ok : Accepts (stage0Thresholds z (1/2^j) (1/2^j) n) stage (prepare (z 0) x) dc)
    (k : ℕ) (hk : k ≤ n) : ‖difference z x dc (k+1)‖ ≤ 1/2^b := by
  have cap (m n : ℕ) (h : m ≤ n) : (1:ℝ)/2^n ≤ 1/2^m :=
    one_div_le_one_div_of_le (by positivity) (pow_le_pow_right₀ (by norm_num) h)
  refine omission (by positivity) (by positivity) hz ok ?_ ((dyadic j b n).mpr fits) k hk
  linarith only [cap 12 j scale,cap 24 b accuracy]

def frontier (b : ℕ) (lengths : List ℕ) :=
  lengths.zipIdx.all fun (L,i) =>
    decide (fitsBits (28-i) b (L-1)) && !decide (fitsBits (28-i) b L)

-- Physical lengths, including Prepare. Failure at L+1 is only failure of
-- this sufficient test. It is not a lower bound on actual omission error.
theorem sweep :
    frontier 24 [13,12,11,10,9,8,7,7,6,5,4,3,2,2,1,1,1] = true ∧
    frontier 48 (2::2::List.replicate 15 1) = true ∧
    frontier 80 (List.replicate 17 1) = true := by decide +kernel

open PeriodTwo ScalarRebase

def gatesAt (j : ℕ) := stage0Thresholds ref (1/2^j) (1/2^j) 1
def corner : ℂ := ⟨7/2^15,7/2^15⟩

-- The next looser dyadic setting already fails at the first return
-- even though both the reference and this parameter stay inside forever.
theorem failure (cap : ℕ) :
    Accepts (gatesAt 12) (1/2^12) (prepare (ref 0) 0) corner ∧
    1/2^24 < ‖orbit (-1+corner) 2 - jump 0 corner‖ ∧
    outcome (-1+corner) cap = (cap,false) := by
  have sq : ‖corner‖ ^ 2 = 98/2^30 := by
    rw [← Complex.normSq_eq_norm_sq,Complex.normSq_apply]
    norm_num [corner]
  refine ⟨?_,?_,period_two_fresh _ _ ?_⟩
  · norm_num [Accepts,gatesAt,stage0Thresholds,Thresholds.step,Thresholds.seed,
      prepare,ref,orbit,coefficients,restrict,chebyshev,corner]
  · rw [returned corner 0]
    simp only [orbit,zero_pow (by decide : (2:ℕ) ≠ 0),zero_add,add_sub_cancel_left,norm_pow]
    linarith only [sq]
  · rw [show -1+corner+1 = corner by ring]
    nlinarith only [sq]

theorem returns {q : ℂ} {err : ℕ → ℂ} (hq : chebyshev q < 1/2^13)
    (delivery : ∀ n, ‖err n‖ ≤ 1/2^27) (n cap : ℕ) :
    let x := iterate q err n
    Accepts (gatesAt 13) (1/2^13) (prepare (ref 0) x) q ∧
    ‖x-orbit (-1+q) (2*n)‖ ≤ 1/2^24 ∧
    ‖(-1+x^2+q)-orbit (-1+q) (2*n+1)‖ ≤ 1/2^24 ∧
    outcome (-1+q) cap = (cap,false) := by
  have mag : ‖q‖ ≤ 3/2^14 := by
    have nn : 0 ≤ chebyshev q := (abs_nonneg _).trans (le_max_left _ _)
    nlinarith only [box q,pow_le_pow_left₀ nn hq.le 2]
  -- The auxiliary disk uses a modulus gate. The actual Chebyshev gate
  -- is checked separately below, so no corner of its square is lost.
  have cert : ReturnRow.Certificate ⟨-2,-1⟩ 0 q ⟨1/2^13,1/2^12⟩
      (1/2^12) (1/2^12) (1/2^27) (3/2^26) (1/2^24) := by
    constructor <;> norm_num <;> linarith only [mag]
  have f (x : ℂ) : ReturnRow.apply ⟨-2,-1⟩ 0 q x = jump x q := by
    rw [expand]
    unfold ReturnRow.apply Coefficients.evaluate prepare
    ring
  have discard {y : ℂ} (hy : ‖y‖ ≤ 1/2^12) : ‖(y^2+q)^2‖ ≤ 3/2^26 := by
    rw [norm_pow]
    have h := norm_add_le (y^2) q
    rw [norm_pow] at h
    exact (pow_le_pow_left₀ (norm_nonneg _) (h.trans
      (add_le_add (pow_le_pow_left₀ (norm_nonneg _) hy 2) mag)) 2).trans (by norm_num)
  have stay (k : ℕ) : ‖orbit (-1+q) (2*k)‖ ≤ 1/2^12 := by
    induction k with
    | zero => norm_num [orbit]
    | succ k ih =>
      rw [Nat.mul_succ,returned,← f]
      exact ReturnRow.stays cert ih ((discard ih).trans (le_max_right _ _))
  obtain ⟨adm,hx,hy,hxy⟩ := ReturnRow.repeated cert (iterate q err)
    (fun k => orbit (-1+q) (2*k)) (by norm_num [iterate]) (stay 0)
    (by norm_num [iterate,orbit]) (by intro k; rw [iterate,f,add_sub_cancel_left]; exact delivery k)
    (by intro k; rw [Nat.mul_succ,returned,f,add_sub_cancel_left]; exact discard (stay k)) n
  refine ⟨?_,hxy,?_,period_two_fresh _ _ ?_⟩
  · have gates : gatesAt 13 = ⟨1/2^13,1/2^13⟩ := by
      norm_num [gatesAt,stage0Thresholds,Thresholds.step,Thresholds.seed,ref,orbit,
        coefficients,restrict,chebyshev]
    rw [gates]
    exact ⟨adm.1,lt_min hq hq⟩
  · rw [orbit,show ∀ x y : ℂ, -1+x^2+q-(y^2+(-1+q)) = (x-y)*(x+y) by intros; ring,norm_mul]
    exact (mul_le_mul hxy ((norm_add_le _ _).trans (add_le_add hx hy))
      (norm_nonneg _) (by norm_num)).trans (by norm_num)
  · rw [show -1+q+1 = q by ring]
    exact mag.trans (by norm_num)

end
end FractalSharkProofs.ReferenceOrbit.LAv3.ScaleStudy
