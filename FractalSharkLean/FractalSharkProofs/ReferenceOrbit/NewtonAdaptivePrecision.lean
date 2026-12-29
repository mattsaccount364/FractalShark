module

public import FractalSharkProofs.ReferenceOrbit.NewtonAdaptivePath
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-! Scalar interiors of a skipped block, and the price of rounding
at each position in an ordinary continuation. These are sufficient
checks on witnessed bounds, independent of a width heuristic. -/

@[expose] public section

namespace FractalSharkProofs.ReferenceOrbit.NewtonAdaptivePrecision
noncomputable section

open FeatureEndpoint NewtonHybridJet NewtonAdaptiveTransport NewtonAdaptivePolynomial NewtonAdaptivePath

/-- Scalar variation of an interior from the first passage. -/
def variation (U : ℕ → ℝ) (t : ℝ) : ℕ → ℝ
  | 0 => t
  | j+1 => (2*U (j+1) + variation U t j)*variation U t j

variable {k s : ℕ} {a c : ℂ} {U : ℕ → ℝ} {r R t : ℝ}

theorem difference (initial : ‖orbit c s‖^2 ≤ t)
    (known : ∀ j, 1 ≤ j → j ≤ k → ‖orbit c j‖ ≤ U j) :
    ‖orbit c (k+1)-orbit c (s+(k+1))‖ ≤ variation U t k := by
  induction k with
  | zero =>
    rw [Nat.zero_add,Nat.add_one,orbit,orbit,orbit]
    simpa [variation,norm_pow] using initial
  | succ k ih =>
    have earlier := ih fun j h l => known j h (by omega)
    have step (j : ℕ) : orbit c (j+1) = orbit c j ^ 2 + c := rfl
    rw [variation,Nat.add_succ s,step (k+1),step (s+(k+1)),add_sub_add_right_eq_sub]
    exact square_disk (known _ (by omega) le_rfl) earlier

/-- A scalar envelope derived from a retained endpoint can supply
the upper magnitudes for discovery of a longer return. -/
theorem extend {x : Jet} {e : Radii} {start d l : ℕ}
    (path : Path c start s d l x e) (squared : (‖x.z‖+e.z)^2 ≤ t)
    (known : ∀ j, 1 ≤ j → j ≤ k+1 → ‖orbit c j‖ ≤ U j) :
    ‖orbit c (s+(k+1))‖ ≤ U (k+1) + variation U t k := by
  have base : ‖orbit c s‖ ≤ ‖x.z‖ + e.z := actual le_rfl path.sound.1
  have init := (pow_le_pow_left₀ (norm_nonneg _) base 2).trans squared
  exact actual (known _ (by omega) le_rfl) (difference init fun j h l => known j h (by omega))

def envelopeGain (U M : ℕ → ℝ) : ℕ → ℝ
  | 0 => 1
  | j+1 => 2*(U (j+1) + M j) * envelopeGain U M j

theorem envelope_ge (w : Domain a c k r R U) {i : ℕ} (step : i ≤ k) :
    0 ≤ gain a (magnitude R U) i ∧
    gain a (magnitude R U) i ≤ envelopeGain U (magnitude R U) i := by
  induction i with
  | zero => simp [gain,envelopeGain]
  | succ i ih =>
    obtain ⟨pos,le⟩ := ih (by omega)
    have m := magnitude_pos w (j := i) (by omega)
    have high := w.reference _ (by omega) step
    have un := (norm_nonneg _).trans high
    rw [gain,envelopeGain]
    exact ⟨by positivity, mul_le_mul (by linarith) le pos (by positivity)⟩

theorem observation (w : Domain a c k r R U) {E b : ℝ} {x z : Jet}
    (entry : NewtonHybridNorm.size r (z-(exactJet c s)^2) ≤ E)
    (inside : NewtonHybridNorm.size r z+E ≤ R)
    (endpoint : NewtonHybridNorm.size r (x-exactJet c (s+(k+1))) ≤ b) :
    NewtonHybridNorm.size r (x-NewtonHybridJet.response c z k) ≤
      b + envelopeGain U (magnitude R U) k * E :=
  (label w entry inside endpoint).trans
    (add_le_add_right (mul_le_mul_of_nonneg_right (envelope_ge w le_rfl).2
      ((NewtonHybridNorm.nonneg w.pos.le _).trans entry)) _)

/-- A price is a nonnegative linear functional on the three radii.
For example (1,0,0) tests only the final value. -/
def dot (v e : Radii) := v.z*e.z + v.d*e.d + v.q*e.q

def Nonneg (v : Radii) : Prop := 0 ≤ v.z ∧ 0 ≤ v.d ∧ 0 ≤ v.q

/-- Transpose of the actual propagation matrix. Quadratic terms use
the old error, so reversing the order does not linearize them away. -/
def pull (u e v : Radii) : Radii :=
  ⟨(2*u.z+e.z)*v.z + 2*u.d*v.d + 2*u.q*v.q,
   2*(u.z+e.z)*v.d + 2*(2*u.d+e.d)*v.q, 2*(u.z+e.z)*v.q⟩

theorem price (u e noise v : Radii) :
    dot v (propagate u e noise) = dot (pull u e v) e + dot v noise := by
  unfold dot propagate pull
  ring

theorem positive {u e v : Radii} (hu : Nonneg u) (he : Nonneg e) (hv : Nonneg v) :
    Nonneg (pull u e v) := by
  rcases hu with ⟨a,b,c⟩
  rcases he with ⟨d,f,h⟩
  rcases hv with ⟨l,m,n⟩
  unfold Nonneg pull
  exact ⟨by positivity,by positivity,by positivity⟩

/-- A witnessed ordinary stretch, priced from right to left. The
radius equality uses real numbers. A charge may include any excess
caused by upward rounding in the radius calculation itself. -/
inductive Stretch (c : ℂ) (allowance : ℝ) :
    ℕ → Jet → Radii → Radii → Jet → Radii → Radii → Prop where
  | stop {x : Jet} {e v : Radii} (pos : Nonneg v) : Stretch c allowance 0 x e v x e v
  | step {n : ℕ} {x y z : Jet} {u e noise v f w : Radii}
      (norm : u.Above x) (valid : Nonneg e) (localStep : noise.Holds y (x.step c))
      (paid : dot v noise ≤ allowance)
      (rest : Stretch c allowance n y (propagate u e noise) v z f w) :
      Stretch c allowance (n+1) x e (pull u e v) z f w

variable {x y : Jet} {e v f w : Radii} {α : ℝ} {n : ℕ}

theorem Stretch.input (trail : Stretch c α n x e v y f w) :
    Nonneg v ∧ dot w f ≤ dot v e + n*α := by
  induction trail with
  | stop pos => exact ⟨pos,by simp⟩
  | @step n x y z u e noise v f w bounds _ _ paid _ ih =>
    rcases bounds with ⟨hz,hd,hq⟩
    have hu : Nonneg u :=
      ⟨(norm_nonneg _).trans hz,(norm_nonneg _).trans hd,(norm_nonneg _).trans hq⟩
    refine ⟨positive hu (by assumption) ih.1,ih.2.trans ?_⟩
    rw [price,Nat.cast_succ]
    linarith only [paid]

theorem Stretch.attach {start d l : ℕ} (trail : Stretch c α n x e v y f w)
    (prefixPath : Path c start s d l x e) :
    Path c start (s+n) (d+n) l y f := by
  induction trail generalizing s d with
  | stop => exact prefixPath
  | step norm _ localStep _ _ ih =>
    have next := ih (.step prefixPath norm localStep ⟨le_rfl,le_rfl,le_rfl⟩)
    simpa only [Nat.add_assoc,Nat.add_comm 1] using next

/-- If channel prices at the output of a step are bounded by a
binary gain, a width paying for that gain covers its share of a
target. Curvature has its own width and gain. -/
theorem sufficient_width {gain noise : ℝ} {g a b width k : ℤ}
    (priceBound : gain ≤ (2:ℝ)^g) (pos : 0 ≤ gain)
    (roundoff : noise ≤ (2:ℝ)^(a-width)) (enough : b+k+g+a ≤ width) :
    gain*noise ≤ (2:ℝ)^(-b-k) := by
  refine (mul_le_mul_of_nonneg_left roundoff pos).trans ?_
  refine (mul_le_mul_of_nonneg_right priceBound (by positivity : 0 ≤ (2:ℝ)^(a-width))).trans ?_
  rw [← zpow_add₀ (by norm_num)]
  exact zpow_le_zpow_right₀ (by norm_num) (by omega)

def errorAt (c : ℂ) (j : ℕ) (x : Jet) : Radii :=
  ⟨‖x.z-(exactJet c j).z‖,‖x.d-(exactJet c j).d‖,‖x.q-(exactJet c j).q‖⟩

/-- Any nonnegative final weights, including selecting one channel.
The reserve for a skipped prefix must cover its error after the
remaining amplification, not just its error at the jump. -/
theorem continuation {start d l : ℕ} {k : ℕ} {target : ℝ}
    (trail : Stretch c α n x e v y f w)
    (prefixPath : Path c start s d l x e)
    (out : Nonneg w) (nonneg : 0 ≤ α) (slots : (n:ℝ) ≤ 2^k)
    (reserve : dot v e + 2^k * α ≤ target) :
    dot w (errorAt c (s+n) y) ≤ target := by
  have bound := (trail.attach prefixPath).sound
  obtain ⟨hz,hd,hq⟩ := out
  have final : dot w (errorAt c (s+n) y) ≤ dot w f :=
    add_le_add (add_le_add (mul_le_mul_of_nonneg_left bound.1 hz)
      (mul_le_mul_of_nonneg_left bound.2.1 hd)) (mul_le_mul_of_nonneg_left bound.2.2 hq)
  exact (final.trans trail.input.2).trans
    ((add_le_add le_rfl (mul_le_mul_of_nonneg_right slots nonneg)).trans reserve)

/-- Separate the cost of wide arithmetic from the reduced curvature
channel. The two gains already include the effect of future steps. -/
def wideGain (u v : Radii) := v.z + (1+u.d)*v.d
def curveGain (u v : Radii) := (u.z*u.q+u.d^2)*v.q

def nominal (u : Radii) (width h : ℤ) : Radii :=
  ⟨(2:ℝ)^(12-width), (2:ℝ)^(12-width)*(1+u.d),
    (2:ℝ)^(8-h)*(u.z*u.q+u.d^2)⟩

theorem rates {u : Radii} {width h g j b k : ℤ}
    (wide : 0 ≤ wideGain u v ∧ wideGain u v ≤ (2:ℝ)^g)
    (curve : 0 ≤ curveGain u v ∧ curveGain u v ≤ (2:ℝ)^j)
    (enough : b+k+g+13 ≤ width) (hdr : b+k+j+9 ≤ h) :
    dot v (nominal u width h) ≤ (2:ℝ)^(-b-k) := by
  have a := sufficient_width (width := width) (a := 12) (k := k) (b := b+1)
    wide.2 wide.1 le_rfl (by omega)
  have d := sufficient_width (width := h) (a := 8) (k := k) (b := b+1)
    curve.2 curve.1 le_rfl (by omega)
  rw [show dot v (nominal u width h) =
    wideGain u v * 2^(12-width) + curveGain u v * 2^(8-h) by
      unfold dot nominal wideGain curveGain; ring]
  refine (add_le_add a d).trans_eq ?_
  rw [← two_mul, show -b-k = 1+ (-(b+1)-k) by omega,zpow_add₀ (by norm_num), zpow_one]

/-- Curvature cannot pollute an estimate of the value or first
derivative during an ordinary stretch. -/
theorem no_curvature (u e v : Radii) (h : v.q = 0) :
    curveGain u v = 0 ∧ (pull u e v).q = 0 := by
  simp [pull,curveGain,h]

/-- A dyadic sufficient degree rule. This covers only the analytic
tail. Rounding the polynomial and downstream growth still count. -/
theorem degree {M ρ : ℝ} {A h b : ℤ} {d : ℕ} (bound : M ≤ (2:ℝ)^A)
    (ratio : 0 ≤ ρ ∧ ρ ≤ (2:ℝ)^(-h)) (enough : A+b ≤ h*(↑d+1)) :
    M * ρ^(d+1) ≤ (2:ℝ)^(-b) := by
  refine (mul_le_mul bound (pow_le_pow_left₀ ratio.1 ratio.2 (d+1))
    (pow_nonneg ratio.1 _) (by positivity)).trans ?_
  rw [← zpow_natCast, ← zpow_mul, ← zpow_add₀ (by norm_num)]
  apply zpow_le_zpow_right₀ (by norm_num)
  push_cast
  linarith only [enough]

end
end FractalSharkProofs.ReferenceOrbit.NewtonAdaptivePrecision
