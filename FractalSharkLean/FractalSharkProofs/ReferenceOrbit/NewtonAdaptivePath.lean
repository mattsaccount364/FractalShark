module

public import FractalSharkProofs.ReferenceOrbit.NewtonAdaptiveAxes
public import FractalSharkProofs.ReferenceOrbit.NewtonAdaptiveTable
public import FractalSharkProofs.ReferenceOrbit.NewtonHybridTube
import Mathlib.Tactic.GCongr
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-! Composing the two checked kinds of jump with ordinary work,
including a change of derivative scale or arithmetic between blocks. -/

@[expose] public section

namespace FractalSharkProofs.ReferenceOrbit.NewtonAdaptivePath
noncomputable section

open FeatureEndpoint NewtonHybridJet NewtonHybridNorm NewtonHybridTube
open NewtonHybridInterpolation NewtonAdaptiveTransport
open NewtonAdaptivePolynomial

/-- A return of k+1 steps. Every old-orbit upper bound can include
errors from earlier skipped interiors. The two scale parameters are
independent and local to this block. -/
structure Domain (a c : ℂ) (k : ℕ) (r R : ℝ) (U : ℕ → ℝ) : Prop where
  pos : 0 < r
  radius : 0 < R
  reference : ∀ j, 1 ≤ j → j ≤ k → ‖orbit a j‖ ≤ U j
  shift : size r (variableAt c - scalar a) ≤ R

def base (a : ℂ) (i : ℕ) := scalar (orbit a (i+1))

variable {a c : ℂ} {k s index start d l : ℕ} {r R ρ E : ℝ} {U : ℕ → ℝ}
  {x y : Jet} {e f : Radii}

theorem magnitude_pos (D : Domain a c k r R U) {j : ℕ} (len : j ≤ k) :
    0 ≤ magnitude R U j :=
  (mass_pos D.radius.le _).trans
    (mass_bound D.radius.le j fun i p q => D.reference i p (q.trans len))

theorem tube (D : Domain a c k r R U) :
    Tube r R c 0 (base a) (magnitude R U) k := by
  refine ⟨D.pos.le,D.radius.le,?_,?_⟩
  · simp only [base,orbit,pow_two,zero_mul,zero_add,add_zero,magnitude]
    linarith only [D.shift]
  · intro j hj
    have residual : (base a j)^2 + variableAt c - base a (j+1) =
        variableAt c - scalar a := by
      unfold base
      conv_lhs => rhs; arg 1; rw [orbit]
      rw [scalar_add,pow_two,← scalar_mul,← pow_two]
      ring
    rw [residual,add_zero,magnitude]
    have nonnegative := magnitude_pos D (Nat.le_of_lt hj)
    have bound : size r (base a j) ≤ U (j+1) := by
      rw [base,on_scalar]
      exact D.reference (j+1) (by omega) hj
    exact add_le_add (mul_le_mul_of_nonneg_right
      (add_le_add_left (mul_le_mul_of_nonneg_left bound (by norm_num : (0:ℝ) ≤ 2)) _) nonnegative) D.shift

/-- A single scalar multiplier transports each uncertain archived
squared label to its exact stored label. Its cost is independent of
how many derivatives the table is asked to return. -/
def gain (a : ℂ) (M : ℕ → ℝ) : ℕ → ℝ
  | 0 => 1
  | j+1 => 2*(‖orbit a (j+1)‖ + M j) * gain a M j

theorem gain_eq (a : ℂ) (M : ℕ → ℝ) (E r : ℝ) (k : ℕ) :
    transport r (base a) M 0 E k = gain a M k * E := by
  induction k with
  | zero => simp [transport,gain]
  | succ j h => rw [transport,gain,h,base,on_scalar,add_zero]; ring

theorem label (D : Domain a c k r R U) {t : Jet} {b : ℝ}
    (entry : size r (t-(exactJet c s)^2) ≤ E) (inside : size r t+E ≤ R)
    (endpoint : size r (x-exactJet c (s+(k+1))) ≤ b) :
    size r (x-response c t k) ≤ b + gain a (magnitude R U) k * E := by
  have fixed : ‖c-c‖ ≤ 0 := by simp
  have h := (tube D).observation fixed fixed inside entry endpoint
  rwa [sub_self,norm_zero,gain_eq] at h

def inletError (r : ℝ) (x : Jet) (e : Radii) :=
  (2*size r x + e.weight r)*e.weight r

theorem entrance (h : e.Holds x y) (hr : 0 < r) :
    size r (y^2 - x^2) ≤ inletError r x e := by
  rw [NewtonHybridNorm.symm]
  exact NewtonHybridNorm.square_error hr.le (h.weighted hr.le)

/-- A parameter-shifted polynomial consumes an entrance disk and
charges the analytic tail separately. Arithmetic errors have distinct
radii, so a cheap curvature estimate need not contaminate the value. -/
structure Trained (c : ℂ) (x : Jet) (e : Radii) (k : ℕ) (out : Jet) (f : Radii) where
  a : ℂ
  r : ℝ
  R : ℝ
  U : ℕ → ℝ
  ρ : ℝ
  degree : ℕ
  arithmetic : Radii
  domain : Domain a c k r R U
  nonnegative : 0 ≤ ρ
  small : ρ ≤ 1
  fits : ∀ t : Jet, e.Holds x t → size r (t^2) ≤ R*ρ
  motion : size r (variableAt c-scalar a) ≤ R*ρ
  rounding : ∀ t : Jet, e.Holds x t → arithmetic.Holds out
    (scalar (orbit a (k+1)) + val (t^2) (variableAt c-scalar a) (train a degree k))
  charged : (arithmetic.merge (split r (magnitude R U k * ρ^(degree+1)))).Dom f

theorem Trained.sound (w : Trained c x e k y f)
    (state : e.Holds x (exactJet c s)) : f.Holds y (exactJet c (s+(k+1))) := by
  have tail := skipped w.domain.pos w.domain.radius.le w.nonnegative w.small
    (w.fits _ state) w.motion (mass_bound w.domain.radius.le k w.domain.reference)
    (d := w.degree) (x := scalar (orbit w.a (k+1)) +
      val ((exactJet c s)^2) (variableAt c-scalar w.a) (train w.a w.degree k))
    (E := 0) (by simp)
  rw [zero_add] at tail
  exact ((w.rounding _ state).transfer tail).widen w.charged


/-- A zero entrance reuses the wide jet at the old parameter.
Only the rounding of the three-term shift is a premise. -/
def shifted {v : Radii} (D : Domain a c k r R U) (nonnegative : 0 ≤ ρ)
    (small : ρ ≤ 1) (motion : size r (variableAt c-scalar a) ≤ R*ρ)
    (observed : v.Holds y (NewtonHybridShift.predict (exactJet a (k+1))
       (variableAt c-scalar a)))
    (charged : (v.merge (split r (magnitude R U k * ρ^3))).Dom f) :
    Trained c Jet.zero Radii.zero k y f := by
  have unique (t : Jet) (h : Radii.zero.Holds Jet.zero t) : t = (0:Jet) := by
    simp [Radii.Holds,Jet.zero,Radii.zero] at h
    exact same h.1 h.2.1 h.2.2
  refine ⟨a,r,R,U,ρ,2,v,D,nonnegative,small,?_,motion,?_,charged⟩
  · intro t ht
    rw [unique t ht]
    simpa using mul_nonneg D.radius.le nonnegative
  · intro t ht
    rw [unique t ht,zero_pow (by decide : 2 ≠ 0),← NewtonAdaptiveAxes.shift]
    exact observed

structure EntranceFit (c : ℂ) (x : Jet) (e : Radii) (k : ℕ) (out : Jet) (f : Radii) where
  r : ℝ
  R : ℝ
  U : ℕ → ℝ
  ρ : ℝ
  σ : ℝ
  degree : ℕ
  arithmetic : Radii
  domain : Domain c c k r R U
  nonnegative : 0 ≤ ρ
  small : ρ ≤ 1
  parameter : 0 ≤ σ
  tiny : σ ≤ 1
  fits : ∀ t : Jet, e.Holds x t → size r (t^2) ≤ R*ρ
  motion : size r (variableAt c-scalar c) ≤ R*σ
  rounding : ∀ t : Jet, e.Holds x t → arithmetic.Holds out
    (exactJet c (k+1) + val (t^2) 0 (train c degree k))
  charged : (arithmetic.merge ((split r (magnitude R U k * ρ^(degree+1))).merge
    (NewtonAdaptiveAxes.derivatives r (magnitude R U k * ρ * σ)))).Dom f

theorem EntranceFit.sound (w : EntranceFit c x e k y f)
    (state : e.Holds x (exactJet c s)) : f.Holds y (exactJet c (s+(k+1))) := by
  have rest := NewtonAdaptiveAxes.separate w.domain.pos w.domain.radius.le
    w.nonnegative w.parameter w.small w.tiny (w.fits _ state) w.motion
    (mass_bound w.domain.radius.le k w.domain.reference) w.degree
  rw [response_exact] at rest
  exact ((w.rounding _ state).transfer rest).widen w.charged

/-- The implementation pays 2/R per factor because each stored
node lies in the half-radius disk. -/
def halfProduct (r R : ℝ) (t : Jet) : List Jet → ℝ
  | [] => 1
  | h::tail => (size r (t-h)*2/R)*halfProduct r R t tail

theorem half_bound (hr : 0 ≤ r) (hR : 0 < R) (t : Jet) {xs : List Jet}
    (nodes : ∀ z ∈ xs, size r z ≤ R/2) : factor r R t xs ≤ halfProduct r R t xs := by
  induction xs with
  | nil => exact le_rfl
  | cons z xs ih =>
    have hz := nodes z List.mem_cons_self
    have tail : ∀ y ∈ xs, size r y ≤ R/2 := fun y hy => nodes y (List.mem_cons_of_mem _ hy)
    have inside : ∀ y ∈ xs, size r y < R := fun y hy => (tail y hy).trans_lt (half_lt_self hR)
    rw [factor,halfProduct]
    have pos := nonneg hr (t-z)
    refine mul_le_mul ?_ (ih tail) (factor_nonneg hr t inside) (by positivity)
    rw [div_le_div_iff₀ (by linarith only [hz,hR]) hR]
    linarith only [mul_le_mul_of_nonneg_left hz pos]


/-- Each archived ordinate may have been produced by a different path.
The only dependency on the visits is a checked bound at the *fixed*
dyadic labels. The remainder product is checked for the live inlet. -/
structure Interpolated (c : ℂ) (x : Jet) (e : Radii) (k : ℕ) (out : Jet) (f : Radii) where
  a : ℂ
  r : ℝ
  R : ℝ
  U : ℕ → ℝ
  xs : List Jet
  samples : Jet → Jet
  errors : Jet → Radii
  arithmetic : Radii
  remainder : ℝ
  domain : Domain a c k r R U
  present : 2 ≤ xs.length
  half : ∀ z ∈ xs, size r z ≤ R/2
  observed : ∀ z ∈ xs, (errors z).Holds (samples z) (response c z k)
  fits : ∀ t : Jet, e.Holds x t → size r (t^2) ≤ R
  table : ∀ t : Jet, e.Holds x t →
    NewtonAdaptiveTable.Diagonal (t^2) xs samples errors out arithmetic
  product : ∀ t : Jet, e.Holds x t → magnitude R U k * halfProduct r R (t^2) xs ≤ remainder
  charged : (arithmetic.merge (split r remainder)).Dom f

theorem Interpolated.sound (w : Interpolated c x e k y f)
    (state : e.Holds x (exactJet c s)) : f.Holds y (exactJet c (s+(k+1))) := by
  have tab := w.table _ state
  have hr := w.domain.pos.le
  have hR := w.domain.radius
  have ne : w.xs ≠ [] := by
    intro h
    simpa [h] using w.present
  have inside : ∀ z ∈ w.xs, size w.r z < w.R :=
    fun z hz => (w.half z hz).trans_lt (half_lt_self hR)
  have analytic := centered (f := fun t => response c t k) hr (w.fits _ state)
    inside tab.distinct ne ((tube w.domain).weighted (a := c) (by simp) le_rfl)
  have rem := analytic.trans ((mul_le_mul_of_nonneg_left (half_bound hr hR _ w.half)
    (magnitude_pos w.domain le_rfl)).trans (w.product _ state))
  rw [NewtonHybridNorm.symm,response_exact] at rem
  exact ((tab.correct w.observed).transfer (unweight w.domain.pos rem)).widen w.charged

/-- A retained trajectory. Replacing a discarded suffix starts with
the previous retained path, never with a failed endpoint. The two work
counters are logical ordinary steps and committed skipped steps. -/
inductive Path (c : ℂ) (start : ℕ) : ℕ → ℕ → ℕ → Jet → Radii → Prop where
  | init {x : Jet} {e : Radii} (valid : e.Holds x (exactJet c start)) :
      Path c start start 0 0 x e
  | convert {s d l : ℕ} {x y : Jet} {e enc f : Radii}
      (old : Path c start s d l x e) (encoding : enc.Holds y x)
      (charged : (enc.merge e).Dom f) : Path c start s d l y f
  | step {s d l : ℕ} {x y : Jet} {e u noise f : Radii}
      (old : Path c start s d l x e) (upper : u.Above x)
      (localError : noise.Holds y (x.step c)) (charged : (propagate u e noise).Dom f) :
      Path c start (s+1) (d+1) l y f
  | trainJump {s d l k : ℕ} {x y : Jet} {e f : Radii}
      (old : Path c start s d l x e) (model : Trained c x e k y f) :
      Path c start (s+(k+1)) d (l+(k+1)) y f
  | entranceJump {s d l k : ℕ} {x y : Jet} {e f : Radii}
      (old : Path c start s d l x e) (model : EntranceFit c x e k y f) :
      Path c start (s+(k+1)) d (l+(k+1)) y f
  | tableJump {s d l k : ℕ} {x y : Jet} {e f : Radii}
      (old : Path c start s d l x e) (model : Interpolated c x e k y f) :
      Path c start (s+(k+1)) d (l+(k+1)) y f

theorem fresh (c : ℂ) : Path c 0 0 0 0 Jet.zero Radii.zero := .init (Radii.refl _)

/-- A shared two-variable snapshot from parameter a can extend the path
at a new parameter c. Keep the enclosing pass's length and order out of
the logical step count, the local error budget and the downstream path. -/
theorem Path.sharedJump {used computed last : ℕ} {p : List Term} {arithmetic : Radii}
    (old : Path c start s d l x e) (domain : Domain a c k r R U)
    (order : used ≤ computed) (hit : k ≤ last)
    (saved : (stream a computed k last).2 = some p)
    (nonnegative : 0 ≤ ρ) (small : ρ ≤ 1)
    (inlet : ∀ t : Jet, e.Holds x t → size r (t^2) ≤ R*ρ)
    (move : size r (variableAt c-scalar a) ≤ R*ρ)
    (rounded : ∀ t : Jet, e.Holds x t → arithmetic.Holds y
      (scalar (orbit a (k+1)) + val (t^2) (variableAt c-scalar a) (cut used p)))
    (charged : (arithmetic.merge (split r (magnitude R U k * ρ^(used+1)))).Dom f) :
    Path c start (s+(k+1)) d (l+(k+1)) y f := by
  have same := shared_prefix a order hit
  rw [saved,Option.map_some,Option.some.injEq] at same
  rw [same] at rounded
  exact .trainJump old
    ⟨a,r,R,U,ρ,used,arithmetic,domain,nonnegative,small,inlet,move,rounded,charged⟩

theorem Path.sound (p : Path c start s d l x e) : e.Holds x (exactJet c s) := by
  induction p with
  | init valid => exact valid
  | convert _ encoding charged ih => exact resume ih encoding charged
  | step _ upper localError charged ih =>
    rw [exactJet_succ]
    exact (ordinary ih upper localError).widen charged
  | trainJump _ model ih => exact model.sound ih
  | entranceJump _ model ih => exact model.sound ih
  | tableJump _ model ih => exact model.sound ih

theorem Path.account (p : Path c start s d l x e) : start+d+l = s := by
  induction p <;> omega

/-- The recovered disk has exactly the saved prefix as its origin.
No claim about the error of the discarded attempt enters this proof. -/
theorem Path.restart {u : Radii} (p : Path c start s d l x e) (enc : u.Holds y x)
    (charged : (u.merge e).Dom f) : Path c s s 0 0 y f :=
  .init (resume p.sound enc charged)

end
end FractalSharkProofs.ReferenceOrbit.NewtonAdaptivePath
