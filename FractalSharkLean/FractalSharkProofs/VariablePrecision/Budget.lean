module

public import FractalSharkProofs.VariablePrecision.Halley
import Mathlib.Tactic.GCongr
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-! Absolute error exponents for a single outer iteration. A budget
of t bits is expressed relative to a fixed scale, independently of
the number of mantissa bits needed to deliver it. -/

@[expose] public section

namespace FractalSharkProofs.VariablePrecision
noncomputable section

def dyadic (n : ℕ) : ℝ := ((2 : ℝ)⁻¹)^n

theorem dyadic_pos (n : ℕ) : 0 < dyadic n := by unfold dyadic; positivity

theorem dyadic_anti : Antitone dyadic :=
  fun _ _ h => pow_le_pow_of_le_one (by norm_num) (by norm_num) h

theorem dyadic_add (m n : ℕ) : dyadic (m+n) = dyadic m * dyadic n :=
  pow_add _ _ _

/-- A nonnegative charge measured against its own dimensional scale.
For example a slope error has different units from an update error. -/
structure AtBits (amount scale : ℝ) (bits : ℕ) : Prop where
  nonneg : 0 ≤ amount
  valid : 0 ≤ scale
  le : amount ≤ scale * dyadic bits

namespace AtBits

variable {a b c d : ℝ} {m n t : ℕ}

theorem radius (ha : 0 ≤ a) (n : ℕ) : AtBits (a*dyadic n) a n :=
  ⟨mul_nonneg ha (dyadic_pos n).le, ha, le_rfl⟩

theorem weaken (u : AtBits a b n) (count : t ≤ n) : AtBits a b t :=
  ⟨u.nonneg, u.valid, u.le.trans (mul_le_mul_of_nonneg_left (dyadic_anti count) u.valid)⟩

theorem plus (u : AtBits a b n) (v : AtBits c d n) : AtBits (a+c) (b+d) n :=
  ⟨add_nonneg u.nonneg v.nonneg, add_nonneg u.valid v.valid,
    (add_le_add u.le v.le).trans_eq (add_mul _ _ _).symm⟩

theorem times (u : AtBits a b n) (v : AtBits c d m) : AtBits (a*c) (b*d) (n+m) := by
  refine ⟨mul_nonneg u.nonneg v.nonneg, mul_nonneg u.valid v.valid,
    (mul_le_mul u.le v.le v.nonneg (u.nonneg.trans u.le)).trans_eq ?_⟩
  rw [dyadic_add]
  ring

theorem power (u : AtBits a b n) (k : ℕ) : AtBits (a^k) (b^k) (k*n) := by
  refine ⟨pow_nonneg u.nonneg _, pow_nonneg u.valid _,
    (pow_le_pow_left₀ u.nonneg u.le k).trans_eq ?_⟩
  rw [mul_pow, Nat.mul_comm k n, dyadic, dyadic, pow_mul]

theorem weight (u : AtBits a b n) (hc : 0 ≤ c) (upper : c ≤ d) :
    AtBits (c*a) (d*b) n :=
  ⟨mul_nonneg hc u.nonneg, mul_nonneg (hc.trans upper) u.valid,
    (mul_le_mul upper u.le u.nonneg (hc.trans upper)).trans_eq (mul_assoc _ _ _).symm⟩

theorem divide (u : AtBits a b n) (hc : 0 < c) : AtBits (a/c) (b/c) n :=
  ⟨div_nonneg u.nonneg hc.le, div_nonneg u.valid hc.le,
    (div_le_div_of_nonneg_right u.le hc.le).trans_eq (div_mul_eq_mul_div _ _ _).symm⟩

theorem fits (u : AtBits a b n) (scale : b ≤ c) : a ≤ c * dyadic n :=
  u.le.trans (mul_le_mul_of_nonneg_right scale (dyadic_pos n).le)

end AtBits

variable {n t : ℕ} {ρ L M h D Q A B C J S a b c j s : ℝ}

/-- The next exponent may be clipped to the final target. The
coefficient inequality pays for conditioning once, in the chosen units.
A positive h can be the measured slope or the uniform margin m-B. -/
theorem newton_budget (hr : 0 ≤ ρ) (hl : 0 ≤ L) (pos : 0 < h) (order : t ≤ 2*n)
    (value : AtBits A a t) (slope : AtBits B b (t-n))
    (division : AtBits J j t) (storage : AtBits S s t)
    (scale : s + (L/2*ρ^2 + b*ρ + a + j)/h ≤ ρ) :
    S + (L/2*(ρ*dyadic n)^2 + B*(ρ*dyadic n) + A + J)/h ≤ ρ*dyadic t := by
  have r := AtBits.radius hr n
  have tail := ((r.power 2).weaken order).weight
    (show 0 ≤ L/2 by positivity) le_rfl
  have loss := (slope.times r).weaken (show t ≤ t-n+n by omega)
  exact (storage.plus ((((tail.plus loss).plus value).plus division).divide pos)).fits scale

/-- Allocate the three Taylor coefficients independently. Natural
subtraction gives a zero-bit request if t ≤ 2n, still subject to the
absolute curvature scale c. The two divisor margins have different units. -/
theorem halley_budget (hr : 0 ≤ ρ) (hm : 0 ≤ M) (pos : 0 < h)
    (hd : 0 ≤ D) (hq : 0 ≤ Q) (order : t ≤ 3*n)
    (value : AtBits A a t) (slope : AtBits B b (t-n)) (curve : AtBits C c (t-2*n))
    (division : AtBits J j t) (storage : AtBits S s t)
    (scale : Halley.bound ρ D Q (a + b*ρ + c*ρ^2/2 + M/6*ρ^3) j s h ≤ ρ) :
    let R := ρ*dyadic n
    Halley.bound R D Q (A + B*R + C*R^2/2 + M/6*R^3) J S h ≤ ρ*dyadic t := by
  have r := AtBits.radius hr n
  have r₃ := (r.power 3).weaken order
  have loss := (slope.times r).weaken (show t ≤ t-n+n by omega)
  have bend := ((curve.times (r.power 2)).weaken
    (show t ≤ t-2*n+2*n by omega)).divide (show (0 : ℝ) < 2 by norm_num)
  have tail := r₃.weight (show 0 ≤ M/6 by positivity) le_rfl
  have model := ((value.plus loss).plus bend).plus tail
  have small : ρ*dyadic n ≤ ρ := by
    simpa [dyadic] using (r.weaken (Nat.zero_le n)).le
  have msg := model.weight (show 0 ≤ 2*D + Q*(ρ*dyadic n) from
    add_nonneg (by positivity) (mul_nonneg hq r.nonneg))
    (add_le_add le_rfl (mul_le_mul_of_nonneg_left small hq))
  have cubic := (r₃.weight (sq_nonneg Q) le_rfl).divide (show (0 : ℝ) < 2 by norm_num)
  exact (storage.plus (((cubic.plus msg).plus division).divide pos)).fits scale

/-- When b bits of normalized curvature accuracy are available, both
the cubic tail and curvature term fit this exponent. It remains to pay
the other channels, the divisor and the scale test above. -/
def curvatureTarget (n b : ℕ) := 2*n + min n b

theorem curvature_iff {b : ℕ} : t ≤ curvatureTarget n b ↔ t ≤ 3*n ∧ t-2*n ≤ b := by
  unfold curvatureTarget
  omega

end
end FractalSharkProofs.VariablePrecision
