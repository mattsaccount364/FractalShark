module

public import FractalSharkProofs.ReferenceOrbit.NewtonHybridTrace
public import FractalSharkProofs.ReferenceOrbit.GPU.Research.Halley
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.GCongr
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-! Second-order transport of old Feature Finder checkpoints across a
parameter change. The omitted cubic tail is derived from the exact
recurrence. The same bound covers scalar Taylor residuals at a root and
the derivatives of a predicted checkpoint at the next parameter. -/

@[expose] public section

namespace FractalSharkProofs.ReferenceOrbit.NewtonHybridShift
noncomputable section

open FeatureEndpoint NewtonHybridJet NewtonHybridNorm NewtonHybridTrace

/-- Second-order Taylor prediction in the jet ring. Substituting
t = (δ,1,0) gives the displaced value, slope, and curvature together. -/
def predict (x t : Jet) : Jet :=
  scalar x.z + scalar x.d*t + scalar (x.q/2)*t^2

variable {a b : ℂ} {x y t : Jet} {r R e : ℝ} {s : ℕ}

theorem predicted (x : Jet) (δ : ℂ) :
    predict x (variableAt δ) =
      (⟨x.z+x.d*δ+x.q*δ^2/2,x.d+x.q*δ,x.q⟩ : Jet) := by
  rw [predict,square_data,mul_data,mul_data,add_data,add_data]
  apply same <;> dsimp [plus,times,scalar,variableAt] <;> ring

theorem translate_error (x y t : Jet) :
    predict x t - predict y t = predict (x-y) t := by
  unfold predict
  have lin : ∀ u v : ℂ, scalar (u-v) = scalar u - scalar v := by
    intro u v
    rw [sub_data]
    simp [scalar,plus,neg,sub_eq_add_neg]
  have hd : (x-y).d = x.d-y.d := by rw [sub_data,sub_eq_add_neg]; rfl
  have hq : (x-y).q = x.q-y.q := by rw [sub_data,sub_eq_add_neg]; rfl
  rw [hd,hq,sub_value,sub_div,lin,lin,lin]
  ring

theorem predict_size (hr : 0 ≤ r) (x : Jet) (ht : size r t ≤ R) :
    size r (predict x t) ≤ size R x := by
  have ht' := nonneg hr t
  refine (triangle hr _ _).trans ((add_le_add (triangle hr _ _) le_rfl).trans ?_)
  rw [on_scalar,scaling,scaling,norm_div,Complex.norm_ofNat]
  have sq := (square hr t).trans (pow_le_pow_left₀ ht' ht 2)
  unfold size at *
  linarith only [mul_le_mul_of_nonneg_left ht (norm_nonneg x.d),
    mul_le_mul_of_nonneg_left sq (norm_nonneg x.q)]

/-- Exact residual of a quadratic polynomial passed through one
Mandelbrot step. It has a cube as a factor even when t moves. -/
theorem defect (a : ℂ) (x t : Jet) :
    (predict x t)^2 + (scalar a+t) - predict (x.step a) t =
      (scalar (x.d*x.q) + scalar ((x.q/2)^2)*t)*t^3 := by
  have ca : ∀ u v : ℂ, scalar (u+v) = scalar u + scalar v := by
    intro u v
    rw [add_data]
    simp [plus,scalar]
  have cm : ∀ u v : ℂ, scalar (u*v) = scalar u * scalar v := by
    intro u v
    rw [mul_data]
    simp [times,scalar]
  have cp : ∀ u : ℂ, scalar (u^2) = (scalar u)^2 := by
    intro u
    rw [pow_two,cm,pow_two]
  have halves : (x.step a).q/2 = x.d^2 + x.z*x.q := by
    dsimp [Jet.step,secondUpdate]
    ring
  have slope : (x.step a).d = x.z*x.d + x.z*x.d + 1 := by
    dsimp [Jet.step,firstUpdate]
    ring
  have split : scalar x.q = scalar (x.q/2)+scalar (x.q/2) := by
    rw [← ca,add_halves]
  unfold predict
  rw [halves,slope,show (x.step a).z = x.z^2+a from rfl]
  simp only [ca,cp,cm,show scalar 1 = (1:Jet) from rfl]
  rw [split]
  ring

theorem cube (hr : 0 ≤ r) (t : Jet) : size r (t^3) ≤ size r t ^ 3 := by
  rw [pow_succ, pow_succ (size r t)]
  exact (product hr _ _).trans (mul_le_mul_of_nonneg_right (square hr _) (nonneg hr _))

def spill (x : Jet) (R : ℝ) : ℝ :=
  ‖x.d‖*‖x.q‖ + (‖x.q‖/2)^2*R

theorem defect_bound (hr : 0 ≤ r) (a : ℂ) (x : Jet) (ht : size r t ≤ R) :
    size r ((predict x t)^2 + (scalar a+t) - predict (x.step a) t) ≤
      spill x R * size r t ^ 3 := by
  rw [defect]
  have hR := (nonneg hr t).trans ht
  refine (product hr _ _).trans (mul_le_mul ?_ (cube hr t) (nonneg hr _) (by
    unfold spill
    positivity))
  refine (triangle hr _ _).trans ?_
  rw [on_scalar,scaling,norm_mul,norm_pow,norm_div,Complex.norm_ofNat]
  exact add_le_add_right (mul_le_mul_of_nonneg_left ht (sq_nonneg _)) _

/-- Scalar recurrence for the cubic tail coefficient. The inequalities
allow inflated bounds on all three components of the old state, for
example those recovered from prior checked CPU or GPU observations. -/
structure Tail (a : ℂ) (R : ℝ) (B : ℕ → ℝ) (s : ℕ) : Prop where
  nonnegative : ∀ i ≤ s, 0 ≤ B i
  step : ∀ i < s, (2*size R (exactJet a i) + B i*R^3)*B i +
    spill (exactJet a i) R ≤ B (i+1)

variable {B : ℕ → ℝ} {i : ℕ}

/-- The scalar majorant controls all terms omitted when predicting
the triple at a new point. The cubed factor uses the *actual* shift. -/
theorem Tail.error (w : Tail a R B s) (hr : 0 ≤ r)
    (ht : size r (variableAt (b-a)) ≤ R) (hi : i ≤ s) :
    size r (predict (exactJet a i) (variableAt (b-a)) - exactJet b i) ≤
      B i * (size r (variableAt (b-a)))^3 := by
  let t := variableAt (b-a)
  have ht₀ := nonneg hr t
  have shift : scalar a+t = variableAt b := by
    rw [add_data]
    simp [scalar,t,variableAt,plus]
  have hR := ht₀.trans ht
  induction i with
  | zero =>
    have ini : predict (exactJet a 0) t = exactJet b 0 := by
      rw [show t = variableAt (b-a) from rfl,predicted]
      simp [exactJet,orbit,exactDerivative,exactSecond]
    rw [ini,sub_self,zero]
    exact mul_nonneg (w.nonnegative _ hi) (pow_nonneg ht₀ _)
  | succ i ih =>
    have hi' : i ≤ s := by omega
    have hn := w.nonnegative i hi'
    have gain := add_le_add (mul_le_mul_of_nonneg_left (predict_size hr (exactJet a i) ht)
      (show (0:ℝ) ≤ 2 by norm_num))
      (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ ht₀ ht 3) hn)
    have lifted := (NewtonHybridNorm.square_error hr (ih hi')).trans
      (mul_le_mul_of_nonneg_right gain (mul_nonneg hn (pow_nonneg ht₀ 3)))
    have left := defect_bound hr a (exactJet a i) ht
    rw [shift] at left
    rw [exactJet_succ,exactJet_succ,step_eq b]
    refine (via hr _ ((predict (exactJet a i) t)^2+variableAt b) _).trans ?_
    rw [add_sub_add_right_eq_sub, NewtonHybridNorm.symm r (predict _ _) _]
    refine (add_le_add left lifted).trans ?_
    have result := mul_le_mul_of_nonneg_right (w.step i hi) (pow_nonneg ht₀ 3)
    dsimp only [t] at result
    linarith only [result]

/-- Machine-ready version. The first term includes evaluating the
prediction and delivering the stored checkpoint in the new precision.
Only the old scale has to cover the shift plus the new scale. -/
theorem Tail.transfer (w : Tail a R B s) (hr : 0 ≤ r) (ht : ‖b-a‖ + r ≤ R)
    (source : size R (x-exactJet a s) ≤ e) (y : Jet) :
    size r (y-exactJet b s) ≤ size r (y-predict x (variableAt (b-a))) +
      e + B s * (‖b-a‖+r)^3 := by
  have fit : size r (variableAt (b-a)) ≤ R := by rwa [parameter]
  have tail := w.error hr fit le_rfl
  rw [parameter] at tail
  have old := (predict_size hr (x-exactJet a s) fit).trans source
  rw [← translate_error] at old
  exact (via hr _ _ _).trans
    (add_le_add ((via hr _ _ _).trans (add_le_add_right old _)) tail)

/-- A check for substituting predicted records for direct generation.
The retained history may come from a prior parameter's *jump*. -/
theorem Tail.save (w : Tail a R B s) {old fresh : List Mark}
    (archive : Good R old) (source : (⟨a,s,x,e⟩ : Mark) ∈ old)
    (current : Good r fresh) (hr : 0 ≤ r) (ht : ‖b-a‖ + r ≤ R)
    {v : ℝ} (enough : size r (y-predict x (variableAt (b-a))) +
      e + B s * (‖b-a‖+r)^3 ≤ v) : Good r (⟨b,s,y,v⟩::fresh) :=
  current.save ((w.transfer hr ht (archive _ source) y).trans enough)

/-- Evaluating at scale zero extracts the scalar Taylor theorem,
with the sign convention used by the Feature Finder correction. -/
theorem Tail.residual (w : Tail a R B s) {u : ℂ} (fit : ‖u‖ ≤ R) :
    ‖orbit (a-u) s - GPU.Research.Halley.model (orbit a s)
      (exactDerivative a s) (exactSecond a s) u‖ ≤ B s * ‖u‖^3 := by
  have inRange : size 0 (variableAt (a-u-a)) ≤ R := by simpa using fit
  have result := w.error (b := a-u) le_rfl inRange le_rfl
  have h := (value le_rfl _).trans result
  rw [sub_value,predicted,parameter] at h
  simp only [exactJet,sub_right_comm a u a, sub_self,zero_sub,norm_neg,add_zero] at h
  rw [norm_sub_rev] at h
  simpa [GPU.Research.Halley.model,sub_eq_add_neg] using h

/-- Charge the within-disk error of an observed triple against the
quadratic coefficient first. With coefficient masses u = R|d| and
v = R²|q|/2, the overflow is (u+v)²-u². Under u+v uncertainty the
worst allocation adds to v. Keeping the negative square avoids a false
cubic tail on an exact linear input. -/
def high (R : ℝ) (x : Jet) : ℝ := R * ‖x.d‖ + R^2/2 * ‖x.q‖

theorem spill_bound (hR : 0 ≤ R) (data : size R (y-x) ≤ e) :
    spill x R * R^3 ≤ spill y R * R^3 + 2 * high R y * e + e^2 := by
  have hd : ‖x.d‖ ≤ ‖y.d‖ + ‖y.d-x.d‖ := by
    linarith only [norm_sub_norm_le x.d y.d,norm_sub_rev y.d x.d]
  have hq : ‖x.q‖ ≤ ‖y.q‖ + ‖y.q-x.q‖ := by
    linarith only [norm_sub_norm_le x.q y.q,norm_sub_rev y.q x.q]
  let u := R*‖y.d-x.d‖
  let v := R^2/2*‖y.q-x.q‖
  have hu : 0 ≤ u := by unfold u; positivity
  have hv : 0 ≤ v := by unfold v; positivity
  have sum : u+v ≤ e := by
    have price : 0 ≤ ‖y.z-x.z‖ := norm_nonneg _
    rw [sub_data] at data
    dsimp [size,plus,neg] at data
    simp only [← sub_eq_add_neg] at data
    unfold u v
    linarith only [data,price]
  calc
    _ ≤ ((‖y.d‖+‖y.d-x.d‖)*(‖y.q‖+‖y.q-x.q‖) +
        ((‖y.q‖+‖y.q-x.q‖)/2)^2*R)*R^3 := by unfold spill; gcongr
    _ ≤ spill y R * R^3 + 2 * high R y * (u+v) + (u+v)^2 := by
      have gap : 0 ≤ 2 * (R*‖y.d‖) * u + u^2 := by positivity
      unfold u v spill high
      unfold u at gap
      linarith only [gap]
    _ ≤ _ := by
      have hn : 0 ≤ high R y := by unfold high; positivity
      gcongr

/-- Sufficient scalar-only tests on an observed base. Its radii can
be supplied by stored marks or by a Tube at skipped interior indices.
The update is scaled by R³ so all terms are in ordinate units. -/
theorem of_observations (hR : 0 < R) (base : ℕ → Jet) (error : ℕ → ℝ)
    (covered : ∀ i < s, size R (base i-exactJet a i) ≤ error i)
    (nn : ∀ i ≤ s, 0 ≤ B i)
    (check : ∀ i < s, (2*(size R (base i)+error i) + B i*R^3)*(B i*R^3) +
      (spill (base i) R * R^3 + 2 * high R (base i) * error i + (error i)^2) ≤
        B (i+1)*R^3) : Tail a R B s := by
  refine ⟨nn,fun i hi => ?_⟩
  have hs := covered i hi
  have sp := spill_bound hR.le hs
  rw [NewtonHybridNorm.symm] at hs
  have bound := (add_error hR.le _ _).trans (add_le_add_right hs _)
  apply le_of_mul_le_mul_right _ (pow_pos hR 3)
  rw [add_mul,mul_assoc]
  have now := nn i (by omega)
  refine le_trans (add_le_add ?_ sp) (check i hi)
  gcongr

end
end FractalSharkProofs.ReferenceOrbit.NewtonHybridShift
