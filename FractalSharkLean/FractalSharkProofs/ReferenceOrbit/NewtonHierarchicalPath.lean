module

public import FractalSharkProofs.ReferenceOrbit.NewtonHierarchicalAxes
public import FractalSharkProofs.ReferenceOrbit.NewtonHierarchicalTable
public import FractalSharkProofs.ReferenceOrbit.NewtonHybridTube
import Mathlib.Tactic.GCongr
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-! Composing the two checked kinds of jump with ordinary work,
including a change of derivative scale or arithmetic between blocks. -/

@[expose] public section

namespace FractalSharkProofs.ReferenceOrbit.NewtonHierarchicalPath
noncomputable section

open FeatureEndpoint NewtonHybridJet NewtonHybridNorm NewtonHybridTube
open NewtonHybridInterpolation NewtonHierarchicalTransport
open NewtonHierarchicalPolynomial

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
    rw [unique t ht,zero_pow (by decide : 2 ≠ 0),← NewtonHierarchicalAxes.shift]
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
    (NewtonHierarchicalAxes.derivatives r (magnitude R U k * ρ * σ)))).Dom f

theorem EntranceFit.sound (w : EntranceFit c x e k y f)
    (state : e.Holds x (exactJet c s)) : f.Holds y (exactJet c (s+(k+1))) := by
  have rest := NewtonHierarchicalAxes.separate w.domain.pos w.domain.radius.le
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


/-- Norms of the jet modulo h, h², and h³. The domain remains the
whole weighted disk. Only the numerators in the error calculation shrink. -/
inductive JetPart
  | value
  | slope
  | all

def JetPart.measure (p : JetPart) (r : ℝ) (x : Jet) : ℝ :=
  match p with
  | .value => ‖x.z‖
  | .slope => ‖x.z‖ + r * ‖x.d‖
  | .all => size r x

def JetPart.radius (p : JetPart) (r : ℝ) (e : Radii) : ℝ :=
  match p with
  | .value => e.z
  | .slope => e.z + r * e.d
  | .all => e.weight r

theorem JetPart.bounds (p : JetPart) (hr : 0 ≤ r) (x : Jet) :
    0 ≤ p.measure r x ∧ p.measure r x ≤ size r x := by
  cases p with
  | value => exact ⟨norm_nonneg _, NewtonHybridNorm.value hr _⟩
  | slope =>
    simp only [measure, size]
    exact ⟨by positivity, le_add_of_nonneg_right (by positivity)⟩
  | all => exact ⟨nonneg hr x, le_rfl⟩

theorem JetPart.observed (p : JetPart) (hr : 0 ≤ r) (h : e.Holds x y) :
    p.measure r (x-y) ≤ p.radius r e := by
  cases p with
  | value => simpa [measure,radius,sub_value] using h.1
  | slope =>
    rw [sub_data]
    simp only [measure,plus,neg,← sub_eq_add_neg,radius]
    exact add_le_add h.1 (mul_le_mul_of_nonneg_left h.2.1 hr)
  | all => exact h.weighted hr

theorem JetPart.reverse (p : JetPart) (r : ℝ) (z w : Jet) :
    p.measure r (z-w) = p.measure r (w-z) := by
  cases p <;> simp only [measure, sub_data, plus, neg, size, ← sub_eq_add_neg,
    norm_sub_rev z.z w.z, norm_sub_rev z.d w.d, norm_sub_rev z.q w.q]

theorem JetPart.product (p : JetPart) (hr : 0 ≤ r) (x y : Jet) :
    p.measure r (x*y) ≤ p.measure r x * p.measure r y := by
  cases p with
  | value => simp [measure, mul_data, times]
  | slope =>
    have d := norm_add_le (x.d*y.z) (x.z*y.d)
    simp only [norm_mul] at d
    rw [mul_data]
    simp only [measure, times, norm_mul]
    have extra : 0 ≤ r^2 * ‖x.d‖ * ‖y.d‖ := by positivity
    linarith only [extra, mul_le_mul_of_nonneg_left d hr]
  | all => exact NewtonHybridNorm.product hr x y

/-- Convert three bounds in value units back to true derivative units.
The factor two belongs to the second derivative alone. -/
def unscaleParts (r : ℝ) (b : JetPart → ℝ) : Radii :=
  ⟨b .value, b .slope / r, 2 * b .all / r^2⟩

theorem part_components (hr : 0 < r) {b : JetPart → ℝ}
    (bound : ∀ p : JetPart, p.measure r (x-y) ≤ b p) :
    (unscaleParts r b).Holds x y := by
  have z := bound .value
  have d := bound .slope
  have q := (unweight hr (bound .all)).2.2
  rw [sub_data] at z d
  simp only [JetPart.measure,plus,neg,← sub_eq_add_neg] at z d
  refine ⟨z,?_,q⟩
  change ‖x.d-y.d‖ ≤ b .slope/r
  rw [le_div_iff₀ hr, mul_comm]
  exact (le_add_of_nonneg_left (norm_nonneg _)).trans d

/-- A common sensitivity multiplier transports each prefix at a fixed
parameter. The two operands are bounded on the original full disk. -/
theorem part_move (D : Domain a c k r R U) (p : JetPart)
    (hx : size r x ≤ R) (hy : size r y ≤ R)
    (entry : p.measure r (x-y) ≤ E) {j : ℕ} (hj : j ≤ k) :
    p.measure r (response c x j - response c y j) ≤ gain a (magnitude R U) j * E := by
  induction j with
  | zero =>
    rw [response,response,gain,one_mul,add_sub_add_left_eq_sub]
    exact entry
  | succ j ih =>
    have h : j ≤ k := by omega
    have b := (triangle D.pos.le _ _).trans
      (add_le_add ((tube D).magnitude (a := c) (by simp) hx h)
                  ((tube D).magnitude (a := c) (by simp) hy h))
    rw [← two_mul,base,on_scalar] at b
    rw [response,response,add_sub_add_right_eq_sub,sq_sub_sq,gain,mul_assoc]
    exact (p.product D.pos.le _ _).trans
      (mul_le_mul ((p.bounds D.pos.le _).2.trans b) (ih h) (p.bounds D.pos.le _).1
        ((nonneg D.pos.le _).trans b))

theorem part_label (D : Domain a c k r R U) {t : Jet}
    (entry : e.Holds t ((exactJet c s)^2)) (inside : size r t + e.weight r ≤ R)
    (endpoint : f.Holds x (exactJet c (s+(k+1)))) :
    (f.merge (unscaleParts r (fun p => gain a (magnitude R U) k * p.radius r e))).Holds
      x (response c t k) := by
  have h := entry.weighted D.pos.le
  have left : size r t ≤ R := (le_add_of_nonneg_right ((nonneg D.pos.le _).trans h)).trans inside
  have right : size r ((exactJet c s)^2) ≤ R := by
    refine (add_error D.pos.le _ t).trans ?_
    rw [NewtonHybridNorm.symm]
    exact (add_le_add le_rfl h).trans inside
  refine endpoint.transfer (part_components D.pos fun p => ?_)
  have same : p.measure r (t - (exactJet c s)^2) ≤ p.radius r e := p.observed D.pos.le entry
  have m := part_move D p left right same le_rfl
  rw [response_exact] at m
  rw [JetPart.reverse]
  exact m

/-- The old weight is used only for label transfer. Once converted to
physical errors, the three bounds hold at any new nonnegative weight.
Using the polynomial at that weight still needs a new domain proof. -/
theorem reweight_label (D : Domain a c k r R U) {t : Jet} {r' : ℝ} (newScale : 0 ≤ r')
    (entry : e.Holds t ((exactJet c s)^2)) (inside : size r t + e.weight r ≤ R)
    (endpoint : f.Holds x (exactJet c (s+(k+1)))) :
    size r' (x - response c t k) ≤
      (f.merge (unscaleParts r (fun p => gain a (magnitude R U) k * p.radius r e))).weight r' :=
  (part_label D entry inside endpoint).weighted newScale

def partProduct (p : JetPart) (r R : ℝ) (t : Jet) : List Jet → ℝ
  | [] => 1
  | h::tail => (p.measure r (t-h)*2/R)*partProduct p r R t tail

theorem partProduct_append (p : JetPart) (r R : ℝ) (t : Jet) (xs ys : List Jet) :
    partProduct p r R t (xs ++ ys) =
      partProduct p r R t xs * partProduct p r R t ys := by
  induction xs with
  | nil => simp [partProduct]
  | cons a xs ih => simp only [List.cons_append, partProduct, ih, mul_assoc]

/-- A sufficient gain from newly admitted visits, for one derivative
prefix and the *current* inlet and scale. A bound on the value factors
alone cannot justify the slope or curvature gains. -/
theorem extension_gain (p : JetPart) {t : Jet} {xs ys : List Jet} {M B : ℝ}
    (hr : 0 ≤ r) (hR : 0 < R) (hb : 0 ≤ B) (rate : 0 ≤ ρ)
    (initial : M * partProduct p r R t xs ≤ B)
    (close : ∀ z ∈ ys, p.measure r (t-z)*2/R ≤ ρ) :
    M * partProduct p r R t (xs ++ ys) ≤ B * ρ^ys.length := by
  have tail : 0 ≤ partProduct p r R t ys ∧ partProduct p r R t ys ≤ ρ^ys.length := by
    induction ys with
    | nil => simp [partProduct]
    | cons z zs ih =>
      have steps := ih fun a h => close a (List.mem_cons_of_mem _ h)
      have pos := div_nonneg (mul_nonneg (p.bounds hr (t-z)).1 (show (0:ℝ) ≤ 2 by norm_num)) hR.le
      rw [partProduct, List.length_cons, pow_succ']
      exact ⟨mul_nonneg pos steps.1, mul_le_mul (close z List.mem_cons_self) steps.2 steps.1 rate⟩
  rw [partProduct_append, ← mul_assoc]
  exact mul_le_mul initial tail.2 tail.1 hb

/-- A matching constant label kills the analytic value error,
even when the live derivative and the stored derivative differ.
This statement is about the remainder, not ordinate or arithmetic
error. No cancellation is claimed for the other components. -/
theorem part_collision {xs : List Jet} {t z : Jet} (same : t.z = z.z) (seen : z ∈ xs) :
    partProduct .value r R t xs = 0 := by
  induction xs with
  | nil => simp at seen
  | cons x xs ih =>
    rw [partProduct]
    rcases List.mem_cons.mp seen with eq | tail
    · subst x
      simp [JetPart.measure, sub_data, plus, neg, same]
    · rw [ih tail, mul_zero]

/-- Synthetic division uses the full mass and the full denominator.
Submultiplicativity lets each numerator keep just the required prefix. -/
theorem part_remainder (p : JetPart) (hr : 0 ≤ r) (hR : 0 < R)
    {xs : List Jet} {t : Jet} {g : Jet → Jet} {M : ℝ} (target : size r t ≤ R)
    (half : ∀ y ∈ xs, size r y ≤ R/2) (distinct : xs.Pairwise (fun x y => x.z ≠ y.z))
    (model : Weighted r R g M) :
    p.measure r (g t - interpolate xs g t) ≤ M * partProduct p r R t xs := by
  induction xs generalizing g M with
  | nil =>
    simpa [interpolate,partProduct] using (p.bounds hr _).2.trans (model.at_point hr target)
  | cons z ys ih =>
    obtain ⟨head,tail⟩ := List.pairwise_cons.mp distinct
    have hz := half z List.mem_cons_self
    obtain ⟨q,Q,hq,eq,bq⟩ := model.divide hr (hz.trans (half_lt_self hR).le)
    have positive := (nonneg hr _).trans (hq.at_point hr target)
    have bound : Q ≤ M*2/R := by
      rw [le_div_iff₀ hR]
      linarith only [bq, nonneg hr (g z), mul_le_mul_of_nonneg_right hz positive]
    have rem := ih (fun y hy => half y (List.mem_cons_of_mem _ hy)) tail hq
    have pos : 0 ≤ partProduct p r R t ys := by
      clear rem ih tail head half distinct
      induction ys with
      | nil => simp [partProduct]
      | cons a l rec =>
        rw [partProduct]
        exact mul_nonneg (div_nonneg (mul_nonneg (p.bounds hr _).1 (by norm_num)) hR.le) rec
    rw [peel t head eq,eq t,add_sub_add_left_eq_sub,← mul_sub,partProduct]
    refine (p.product hr _ _).trans ((mul_le_mul_of_nonneg_left (rem.trans
      (mul_le_mul_of_nonneg_right bound pos)) (p.bounds hr _).1).trans ?_)
    exact le_of_eq (by ring)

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
  remainder : JetPart → ℝ
  domain : Domain a c k r R U
  present : 2 ≤ xs.length
  half : ∀ z ∈ xs, size r z ≤ R/2
  observed : ∀ z ∈ xs, (errors z).Holds (samples z) (response c z k)
  fits : ∀ t : Jet, e.Holds x t → size r (t^2) ≤ R
  table : ∀ t : Jet, e.Holds x t →
    NewtonHierarchicalTable.Diagonal (t^2) xs samples errors out arithmetic
  product : ∀ t : Jet, e.Holds x t → ∀ p : JetPart,
    magnitude R U k * partProduct p r R (t^2) xs ≤ remainder p
  charged : (arithmetic.merge (unscaleParts r remainder)).Dom f

theorem Interpolated.sound (w : Interpolated c x e k y f)
    (state : e.Holds x (exactJet c s)) : f.Holds y (exactJet c (s+(k+1))) := by
  have tab := w.table _ state
  have hr := w.domain.pos.le
  have hR := w.domain.radius
  have ne : w.xs ≠ [] := by
    intro h
    simpa [h] using w.present
  refine ((tab.correct w.observed).transfer (part_components w.domain.pos
    (b := w.remainder) ?_)).widen w.charged
  intro p
  have analytic := part_remainder p hr hR (w.fits _ state)
    w.half tab.distinct ((tube w.domain).weighted (a := c) (by simp) le_rfl)
  rw [translate ne (fun t => response c t k), sub_sub_sub_cancel_right, response_exact] at analytic
  rw [JetPart.reverse]
  exact analytic.trans (w.product _ state p)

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

/-- Reuse only the coefficient part of the fixed-parameter table. The
label errors may come from another derivative weight via part_label.
The fold, inlet test, all half-disk checks and each analytic remainder
belong to the new request. The old query need not even have succeeded. -/
theorem Path.reweightedJump {xs : List Jet} {samples : Jet → Jet} {errors : Jet → Radii}
    {coeff : List (Jet × Radii)} {arithmetic : Radii} {remainder : JetPart → ℝ}
    (old : Path c start s d l x e) (domain : Domain a c k r R U)
    (present : 2 ≤ xs.length)
    (half : ∀ z ∈ xs, size r z ≤ R/2)
    (observed : ∀ z ∈ xs, (errors z).Holds (samples z) (response c z k))
    (ready : NewtonHierarchicalTable.Prepared xs samples errors coeff)
    (fits : ∀ t : Jet, e.Holds x t → size r (t^2) ≤ R)
    (live : ∀ t : Jet, e.Holds x t →
      NewtonHierarchicalTable.Evaluation (t^2) xs coeff y arithmetic)
    (product : ∀ t : Jet, e.Holds x t → ∀ p : JetPart,
      magnitude R U k * partProduct p r R (t^2) xs ≤ remainder p)
    (charged : (arithmetic.merge (unscaleParts r remainder)).Dom f) :
    Path c start (s+(k+1)) d (l+(k+1)) y f :=
  .tableJump old ⟨a,r,R,U,xs,samples,errors,arithmetic,remainder,domain,present,
    half,observed,fits,fun t h => ready.evaluate (live t h),product,charged⟩

/-- Extending a table changes its rounded diagonal. Check that diagonal
over all retained visits, including the old ones, and charge the three
extended remainders separately. Neither an earlier successful jump nor a
particular capacity tier is needed. The resulting path charges exactly
one block, even if several smaller tables were considered. -/
theorem Path.extendedTableJump {xs ys : List Jet} {samples : Jet → Jet} {errors : Jet → Radii}
    {arithmetic : Radii} {B rate : JetPart → ℝ}
    (old : Path c start s d l x e) (domain : Domain a c k r R U)
    (present : 2 ≤ (xs ++ ys).length)
    (half : ∀ z ∈ xs ++ ys, size r z ≤ R/2)
    (observed : ∀ z ∈ xs ++ ys, (errors z).Holds (samples z) (response c z k))
    (fits : ∀ t : Jet, e.Holds x t → size r (t^2) ≤ R)
    (table : ∀ t : Jet, e.Holds x t →
      NewtonHierarchicalTable.Diagonal (t^2) (xs ++ ys) samples errors y arithmetic)
    (pos : ∀ p, 0 ≤ B p ∧ 0 ≤ rate p)
    (initial : ∀ t : Jet, e.Holds x t → ∀ p : JetPart,
      magnitude R U k * partProduct p r R (t^2) xs ≤ B p)
    (close : ∀ t : Jet, e.Holds x t → ∀ p : JetPart, ∀ z ∈ ys,
      p.measure r (t^2-z)*2/R ≤ rate p)
    (charged : (arithmetic.merge
      (unscaleParts r (fun p => B p * rate p ^ ys.length))).Dom f) :
    Path c start (s+(k+1)) d (l+(k+1)) y f := by
  refine .tableJump old ⟨a, r, R, U, xs ++ ys, samples, errors, arithmetic,
    fun p => B p * rate p ^ ys.length, domain, present, half, observed, fits, table, ?_, charged⟩
  exact fun t h p => extension_gain p domain.pos.le domain.radius (pos p).1 (pos p).2
    (initial t h p) (close t h p)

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
end FractalSharkProofs.ReferenceOrbit.NewtonHierarchicalPath
