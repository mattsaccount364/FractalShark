module

public import FractalSharkProofs.ReferenceOrbit.NewtonHybridReplay
public import FractalSharkProofs.ReferenceOrbit.NewtonHybridNorm
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.GCongr
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-! Certify a cubic endpoint from the training passage alone. The
remainder charge uses one nonnegative scalar recurrence alongside
the old orbit. Its value at a trial radius works for every smaller
squared entrance, including the parameter derivatives. -/

@[expose] public section

namespace FractalSharkProofs.ReferenceOrbit.NewtonHybridMajorant
noncomputable section

open FeatureEndpoint NewtonHybridJet NewtonHybridNorm ReturnMapSeries

variable {r R a b M U : ℝ} {x y t : Jet}

private theorem sumBound (hr : 0 ≤ r) (hx : size r x ≤ a) (hy : size r y ≤ b) :
    size r (x+y) ≤ a+b := (triangle hr x y).trans (add_le_add hx hy)

private theorem mulBound (hr : 0 ≤ r) (hx : size r x ≤ a) (hy : size r y ≤ b) :
    size r (x*y) ≤ a*b :=
  (product hr x y).trans (mul_le_mul hx hy (nonneg hr _) ((nonneg hr _).trans hx))

private theorem powerBound (hr : 0 ≤ r) (hx : size r x ≤ a) (n : ℕ) :
    size r (x^n) ≤ a^n := by
  induction n with
  | zero => simp
  | succ n ih => rw [pow_succ,pow_succ]; exact mulBound hr ih hx

private theorem twiceBound (hr : 0 ≤ r) (hx : size r x ≤ a) :
    size r (2*x) ≤ 2*a := by
  rw [two_mul,two_mul]
  exact sumBound hr hx hx

/-- The fourth coefficient stands for *all* remaining orders at the
actual input. Keeping it factored avoids division at a zero return. -/
def mass (r R : ℝ) (s : Series Jet) (d : Jet) : ℝ :=
  size r s.linear*R + size r s.quad*R^2 + size r s.cubic*R^3 + size r d*R^4

theorem mass_nonneg (hr : 0 ≤ r) (hR : 0 ≤ R) (s : Series Jet) (d : Jet) :
    0 ≤ mass r R s d := by
  have h := nonneg hr
  unfold mass
  exact add_nonneg (add_nonneg (add_nonneg (mul_nonneg (h _) hR)
    (mul_nonneg (h _) (by positivity))) (mul_nonneg (h _) (by positivity)))
    (mul_nonneg (h _) (by positivity))

private theorem bounded_tail (hr : 0 ≤ r) (ht : size r t ≤ R) (p : Jet) (k : ℕ) :
    let s := coeff p k
    let A := size r s.linear
    let B := size r s.quad
    let H := size r s.cubic
    let D := size r (tail p t k)
    let F := size r s.base+A*R+B*R^2+H*R^3
    size r (tail p t (k+1)) ≤ (2*F+R^4*D)*D+(B^2+2*A*H)+2*B*H*R+H^2*R^2 := by
  let s := coeff p k
  have a : size r s.linear ≤ size r s.linear := le_rfl
  have b : size r s.quad ≤ size r s.quad := le_rfl
  have h : size r s.cubic ≤ size r s.cubic := le_rfl
  have d : size r (tail p t k) ≤ size r (tail p t k) := le_rfl
  have f := sumBound hr (sumBound hr (sumBound hr
    (le_refl (size r s.base)) (mulBound hr a ht))
    (mulBound hr b (powerBound hr ht 2))) (mulBound hr h (powerBound hr ht 3))
  have inner := mulBound hr (sumBound hr (twiceBound hr f)
    (mulBound hr (powerBound hr ht 4) d)) d
  have fourth := sumBound hr (powerBound hr b 2) (mulBound hr (twiceBound hr a) h)
  have fifth := mulBound hr (mulBound hr (twiceBound hr b) h) ht
  have sixth := mulBound hr (powerBound hr h 2) (powerBound hr ht 2)
  exact sumBound hr (sumBound hr (sumBound hr inner fourth) fifth) sixth

/-- One scalar square-and-add bound pays for all the coefficients.
The polynomial identity after applying the triangle inequalities is
exact, including the six products of distinct nonconstant terms. -/
theorem mass_step (hr : 0 ≤ r) (ht : size r t ≤ R) (p : Jet) (k : ℕ) :
    let s := coeff p k
    let m := mass r R s (tail p t k)
    mass r R (coeff p (k+1)) (tail p t (k+1)) ≤ (2*size r s.base+m)*m := by
  have hR := (nonneg hr t).trans ht
  let s := coeff p k
  have w := twiceBound hr (le_refl (size r s.base))
  have a := le_refl (size r s.linear)
  have b := le_refl (size r s.quad)
  have h := le_refl (size r s.cubic)
  have lin := mul_le_mul_of_nonneg_right (mulBound hr w a) hR
  have quad := mul_le_mul_of_nonneg_right
    (sumBound hr (mulBound hr w b) (powerBound hr a 2)) (pow_nonneg hR 2)
  have cube := mul_le_mul_of_nonneg_right
    (sumBound hr (mulBound hr w h) (mulBound hr (twiceBound hr a) b)) (pow_nonneg hR 3)
  have rest := mul_le_mul_of_nonneg_right (bounded_tail hr ht p k) (pow_nonneg hR 4)
  refine (add_le_add (add_le_add (add_le_add lin quad) cube) rest).trans_eq ?_
  unfold mass
  dsimp only [s]
  ring

theorem advance (hr : 0 ≤ r) (ht : size r t ≤ R) {p : Jet} {k : ℕ}
    (base : size r (coeff p k).base ≤ U) (prev : mass r R (coeff p k) (tail p t k) ≤ M) :
    mass r R (coeff p (k+1)) (tail p t (k+1)) ≤ (2*U+M)*M := by
  have hp := mass_nonneg hr ((nonneg hr _).trans ht) (coeff p k) (tail p t k)
  have hm := hp.trans prev
  have hu := (nonneg hr _).trans base
  exact (mass_step hr ht p k).trans
    (mul_le_mul (add_le_add (by gcongr) prev) prev hp (by positivity))

theorem initial (p t : Jet) (r R : ℝ) :
    mass r R (coeff p 0) (tail p t 0) = R := by
  simp [mass,coeff,tail]

/-- The scale ratio is supplied as a bound so a dyadic implementation
can use a single shift by four times the certified bit gap. -/
theorem fourth_power (hr : 0 ≤ r) (hR : 0 ≤ R) (ht : size r t ≤ R*a)
    {p : Jet} {k : ℕ} (total : mass r R (coeff p k) (tail p t k) ≤ M) :
    size r (follow p (p+t) k - (partials (coeff p k) t).cubic) ≤ M*a^4 := by
  rw [expansion,add_sub_cancel_left]
  have part : size r (tail p t k)*R^4 ≤ M :=
    (le_add_of_nonneg_left (add_nonneg (add_nonneg (mul_nonneg (nonneg hr _) hR)
      (mul_nonneg (nonneg hr _) (pow_nonneg hR 2)))
      (mul_nonneg (nonneg hr _) (pow_nonneg hR 3)))).trans total
  refine (mulBound hr (le_refl (size r (tail p t k))) (powerBound hr ht 4)).trans ?_
  rw [mul_pow,← mul_assoc]
  exact mul_le_mul_of_nonneg_right part (by positivity)

theorem skip (hr : 0 ≤ r) (hR : 0 ≤ R) {c : ℂ} {i k : ℕ}
    (ht : size r ((exactJet c i)^2) ≤ R*a)
    (total : mass r R (coeff (variableAt c) k)
      (tail (variableAt c) ((exactJet c i)^2) k) ≤ M) :
    size r (exactJet c (i+(k+1)) -
      (partials (coeff (variableAt c) k) ((exactJet c i)^2)).cubic) ≤ M*a^4 := by
  have e := fourth_power hr hR ht total
  rw [add_comm (variableAt c), ← step_eq, ← exactJet_succ,
    NewtonHybridReplay.follow_exact, Nat.add_assoc, Nat.add_comm 1] at e
  exact e

end
end FractalSharkProofs.ReferenceOrbit.NewtonHybridMajorant
