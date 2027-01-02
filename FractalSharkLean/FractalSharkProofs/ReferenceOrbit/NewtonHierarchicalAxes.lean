module

public import FractalSharkProofs.ReferenceOrbit.NewtonHierarchicalPolynomial
public import FractalSharkProofs.ReferenceOrbit.NewtonHybridShift
import Mathlib.Tactic.GCongr
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-! Two cheaper specializations of the bivariate training triangle.
One reuses a jet at the same c and fits only pure entrance powers.
The other uses a stored jet to shift the zero-entrance prefix. -/

@[expose] public section

namespace FractalSharkProofs.ReferenceOrbit.NewtonHierarchicalAxes
noncomputable section

open FeatureEndpoint NewtonHybridJet NewtonHybridNorm NewtonHybridShift
open NewtonHierarchicalTransport NewtonHierarchicalPolynomial

variable {r R ρ σ M : ℝ} {t b : Jet} {a c : ℂ} {k s : ℕ}

theorem mixed_term (hr : 0 ≤ r) (hR : 0 ≤ R)
    (hρ : 0 ≤ ρ) (hσ : 0 ≤ σ) (small : ρ ≤ 1) (other : σ ≤ 1)
    (ht : size r t ≤ R*ρ) (hb : size r b ≤ R*σ) (u : Term)
    (i : u.i ≠ 0) (j : u.j ≠ 0) :
    size r (u.eval t b) ≤ u.mass R * ρ * σ := by
  have first := (power hr t u.i).trans (pow_le_pow_left₀ (nonneg hr t) ht u.i)
  have second := (power hr b u.j).trans (pow_le_pow_left₀ (nonneg hr b) hb u.j)
  have bound := (product hr (scalar u.a*t^u.i) (b^u.j)).trans
    (mul_le_mul ((product hr _ _).trans
      (mul_le_mul_of_nonneg_left first (nonneg hr _))) second (nonneg hr _)
        (mul_nonneg (nonneg hr _) (by positivity)))
  rw [on_scalar,mul_pow,mul_pow] at bound
  have one := pow_le_pow_of_le_one hρ small (show 1 ≤ u.i by omega)
  have two := pow_le_pow_of_le_one hσ other (show 1 ≤ u.j by omega)
  rw [pow_one] at one two
  refine bound.trans ?_
  rw [Term.mass,Term.degree,pow_add]
  calc
    _ ≤ ‖u.a‖ * (R^u.i * ρ) * (R^u.j * σ) := by gcongr
    _ = _ := by ring

/-- All mixed terms vanish on both axes. Their joint mass therefore
pays a product of normalized displacements, including derivative terms
even at a parameter displacement with zero constant part. -/
theorem mixed (hr : 0 ≤ r) (hR : 0 ≤ R)
    (hρ : 0 ≤ ρ) (hσ : 0 ≤ σ) (small : ρ ≤ 1) (other : σ ≤ 1)
    (ht : size r t ≤ R*ρ) (hb : size r b ≤ R*σ) (p : List Term) :
    size r (val t b p-val 0 b p-val t 0 p+val 0 0 p) ≤ mass R p * ρ * σ := by
  induction p with
  | nil => simp [val,mass]
  | cons u p ih =>
    have single : size r (u.eval t b-u.eval 0 b-u.eval t 0+u.eval 0 0) ≤ u.mass R * ρ * σ := by
      by_cases i : u.i = 0
      · simp [Term.eval,i]; exact mul_nonneg (mul_nonneg (u.mass_pos hR) hρ) hσ
      by_cases j : u.j = 0
      · simp [Term.eval,j]; exact mul_nonneg (mul_nonneg (u.mass_pos hR) hρ) hσ
      simpa [Term.eval,i,j] using mixed_term hr hR hρ hσ small other ht hb u i j
    have splitVal (x y : Jet) : val x y (u::p) = u.eval x y + val x y p := by simp [val]
    rw [splitVal,splitVal,splitVal,splitVal,
        show mass R (u::p) = u.mass R + mass R p by simp [mass],add_mul,add_mul,
        add_sub_add_comm,add_sub_add_comm,add_add_add_comm]
    exact (triangle hr _ _).trans (add_le_add single ih)

theorem no_constant (a : ℂ) (k : ℕ) : val 0 0 (terms a k) = 0 := by
  induction k with
  | zero => simp [terms,val,Term.eval]
  | succ k ih =>
    rw [terms,show ∀ u v, val 0 0 (u++v) = val 0 0 u + val 0 0 v from by
      intros; simp [val],val_cross,ih]
    simp [val,Term.eval]

/-- The derivative part of the displacement is nonzero even though the
stored parameter has not changed. Splitting just the ordinary univariate
tail would miss the mixed contribution. -/
theorem entrance (hr : 0 ≤ r) (hR : 0 ≤ R)
    (hρ : 0 ≤ ρ) (hσ : 0 ≤ σ) (small : ρ ≤ 1) (other : σ ≤ 1)
    (ht : size r t ≤ R*ρ) (hb : size r (variableAt c-scalar c) ≤ R*σ)
    (total : mass R (terms c k) ≤ M) (degree : ℕ) :
    size r (exactJet c (k+1)+val t 0 (train c degree k)-response c t k)
      ≤ M * ρ^(degree+1) + M * ρ * σ := by
  have h := mixed hr hR hρ hσ small other ht hb (terms c k)
  rw [no_constant,add_zero] at h
  have rest := truncation hr hR hρ small ht
    (show size r 0 ≤ R*ρ from by simpa using mul_nonneg hR hρ) degree (terms c k)
  rw [train_eq,← response_zero,← identity c c 0,← identity c c t]
  rw [NewtonHybridNorm.symm]
  have decompose (u v w x y : Jet) : u+v-(u+w+x) = (y-x)+(v-w-y) := by ring
  rw [decompose _ _ _ _ (val t 0 (terms c k))]
  exact (triangle hr _ _).trans (add_le_add
    (rest.trans (mul_le_mul_of_nonneg_right total (by positivity)))
    (h.trans (mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_right total hρ) hσ)))

theorem predict_add (x y t : Jet) : predict (x+y) t = predict x t + predict y t := by
  rw [add_data]
  simp only [predict,plus,add_div,scalar_add]
  ring

theorem constant (z : ℂ) (t : Jet) : predict (scalar z) t = scalar z := by
  have sz : scalar 0 = 0 := rfl
  simp only [predict,scalar,zero_div]
  change scalar z + scalar 0 * t + scalar 0 * t^2 = scalar z
  rw [sz,zero_mul,zero_mul,add_zero,add_zero]

theorem origin (a : ℂ) : variableAt a - scalar a = variableAt 0 := by
  rw [sub_data]
  simp [variableAt,scalar,plus,neg]

theorem predict_term (u : Term) (b : Jet) :
    predict (u.eval 0 (variableAt 0)) b = if u.degree ≤ 2 then u.eval 0 b else 0 := by
  obtain ⟨i,j,a⟩ := u
  have pz : predict 0 b = 0 := constant 0 b
  by_cases hi : i = 0
  · subst i
    simp only [Term.eval,Term.degree,pow_zero,mul_one,zero_add]
    match j with
    | 0 => simpa using constant a b
    | 1 =>
      simp only [pow_one,le_of_lt one_lt_two,ite_true]
      rw [mul_data,predict]
      simp [variableAt,scalar,times,show (⟨0,0,0⟩ : Jet) = 0 from rfl]
    | 2 =>
      rw [ite_eq_left le_rfl,square_data,mul_data,predict]
      simp [variableAt,scalar,times,show (⟨0,0,0⟩ : Jet) = 0 from rfl]
    | j+3 =>
      have cube : (variableAt 0)^3 = 0 := nilpotent rfl
      rw [ite_eq_right (by omega),pow_add,cube,mul_zero,mul_zero,pz]
  · simp [Term.eval,hi,pz]

theorem predict_triangle (p : List Term) (b : Jet) :
    predict (val 0 (variableAt 0) p) b = val 0 b (cut 2 p) := by
  induction p with
  | nil => exact constant 0 b
  | cons u p ih =>
    rw [show val 0 (variableAt 0) (u::p) =
      u.eval 0 (variableAt 0)+val 0 (variableAt 0) p by simp [val],
      predict_add,ih,predict_term]
    by_cases h : u.degree ≤ 2 <;> simp [cut,h,val]

/-- The shift of the original wide jet at index L agrees with the
mixed table evaluated at t=0 after cutting to degree two. -/
theorem shift (a c : ℂ) (k : ℕ) :
    predict (exactJet a (k+1)) (variableAt c-scalar a) =
      scalar (orbit a (k+1)) + val 0 (variableAt c-scalar a) (train a 2 k) := by
  rw [← response_zero,← identity a a,origin,predict_add,constant,predict_triangle,train_eq]

theorem power_z (x : Jet) (n : ℕ) : (x^n).z = x.z^n := by
  induction n with
  | zero => rw [pow_zero,pow_zero]; rfl
  | succ n ih => rw [pow_succ,pow_succ,mul_data]; exact congrArg (· * x.z) ih

theorem axis_z (p : List Term) (t : Jet) (h : b.z = 0) :
    (val t b p).z = (val t 0 p).z := by
  induction p with
  | nil => simp [val]
  | cons u p ih =>
    have cons (b : Jet) : val t b (u::p) = u.eval t b + val t b p := by simp [val]
    rw [cons,cons,add_data,add_data]
    simp only [plus,ih,Term.eval,mul_data,times,power_z,h,show (0:Jet).z = 0 from rfl]

def derivatives (r E : ℝ) : Radii := ⟨0,E/r,2*E/r^2⟩

/-- With the same c, the mixed remainder affects D and Q but exactly
zero of it reaches Z. This avoids charging a curvature-sized error
against the accuracy of a long, strongly amplifying ordinary suffix. -/
theorem separate (hr : 0 < r) (hR : 0 ≤ R)
    (hρ : 0 ≤ ρ) (hσ : 0 ≤ σ) (small : ρ ≤ 1) (other : σ ≤ 1)
    (ht : size r t ≤ R*ρ) (hb : size r (variableAt c-scalar c) ≤ R*σ)
    (total : mass R (terms c k) ≤ M) (degree : ℕ) :
    ((split r (M*ρ^(degree+1))).merge (derivatives r (M*ρ*σ))).Holds
      (exactJet c (k+1)+val t 0 (train c degree k)) (response c t k) := by
  have all := unweight hr (entrance hr.le hR hρ hσ small other ht hb total degree)
  have pure := (truncation hr.le hR hρ small ht
    (show size r 0 ≤ R*ρ from by simpa using mul_nonneg hR hρ) degree (terms c k)).trans
      (mul_le_mul_of_nonneg_right total (by positivity))
  have z := (value hr.le _).trans pure
  simp only [Radii.Holds,Radii.merge,split,derivatives,add_zero] at all ⊢
  refine ⟨?_,all.2.1.trans_eq (by ring),all.2.2.trans_eq (by ring)⟩
  rw [← identity c c t,← response_zero,← identity c c 0,train_eq,
      add_data,add_data,add_data]
  simp only [plus,axis_z _ _ (show (variableAt c-scalar c).z = 0 by rw [origin]; rfl),
             no_constant,show (0:Jet).z = 0 from rfl,add_zero,add_sub_add_left_eq_sub]
  rw [sub_value,norm_sub_rev] at z
  exact z

end
end FractalSharkProofs.ReferenceOrbit.NewtonHierarchicalAxes
