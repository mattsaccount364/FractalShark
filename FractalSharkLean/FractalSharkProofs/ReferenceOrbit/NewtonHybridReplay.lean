module

public import FractalSharkProofs.ReferenceOrbit.NewtonHybridJet
public import FractalSharkProofs.ReferenceOrbit.ReturnMapMagnitude
import Mathlib.Analysis.Calculus.Deriv.Add
import Mathlib.Analysis.Calculus.Deriv.Mul
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.GCongr
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-! A numerical experiment for prospective Feature Finder jumps. Differentiate
all four coefficients and the moving input before following the remaining
orbit. All operations enclose the exact complex polynomial, independently
of a particular finite-precision backend. The opt-in StudyReturnMap driver
specializes the indices to a short prefix of View 32. -/

@[expose] public section

namespace FractalSharkProofs.ReferenceOrbit.NewtonHybridReplay
section

open FeatureEndpoint NewtonHybridJet ReturnMapBall ReturnMapSeries
open GPU.Research.IntegerScan (G)

/-- Three independent absolute disks. The last entry is the full second
derivative, including the factor of two from the product rule. -/
structure Box where
  z : Ball
  d : Ball
  q : Ball

def Box.contains (u : Box) (g : G) (x : Jet) : Prop :=
  u.z.contains g x.z ∧ u.d.contains g x.d ∧ u.q.contains g x.q

def Box.plus (u v : Box) : Box :=
  ⟨u.z.plus v.z, u.d.plus v.d, u.q.plus v.q⟩

def Box.times (u : Box) (g : G) (v : Box) : Box :=
  let dz := (u.d.times g v.z).plus (u.z.times g v.d)
  let dd := u.d.times g v.d
  ⟨u.z.times g v.z, dz, ((u.q.times g v.z).plus (dd.plus dd)).plus (u.z.times g v.q)⟩

def Box.sq (u : Box) (g : G) : Box :=
  let d := u.z.times g u.d
  let q := (u.d.sq g).plus (u.z.times g u.q)
  ⟨u.z.sq g, d.plus d, q.plus q⟩

def parameter (g : G) (z : Ball) : Box := ⟨z,identity g,origin⟩

variable {g : G} {c : ℂ} {u v : Box} {x y : Jet}

theorem add_ok (hu : u.contains g x) (hv : v.contains g y) :
    (u.plus v).contains g (x+y) := by
  exact ⟨plus_ok hu.1 hv.1,plus_ok hu.2.1 hv.2.1,plus_ok hu.2.2 hv.2.2⟩

theorem mul_ok (hu : u.contains g x) (hv : v.contains g y) :
    (u.times g v).contains g (x*y) := by
  have dd := times_ok hu.2.1 hv.2.1
  have dd' := plus_ok dd dd
  rw [← two_mul,← mul_assoc] at dd'
  exact ⟨times_ok hu.1 hv.1,plus_ok (times_ok hu.2.1 hv.1) (times_ok hu.1 hv.2.1),
    plus_ok (plus_ok (times_ok hu.2.2 hv.1) dd') (times_ok hu.1 hv.2.2)⟩

theorem pow_ok (hu : u.contains g x) : (u.sq g).contains g (x^2) := by
  have d := times_ok hu.1 hu.2.1
  have q := plus_ok (sq_ok hu.2.1) (times_ok hu.1 hu.2.2)
  have d' := plus_ok d d
  have q' := plus_ok q q
  rw [← two_mul,← mul_assoc] at d'
  rw [← two_mul] at q'
  rw [square_data]
  exact ⟨sq_ok hu.1,d',q'⟩

def covers (g : G) (q : Series Box) (s : Series Jet) : Prop :=
  q.base.contains g s.base ∧ q.linear.contains g s.linear ∧
    q.quad.contains g s.quad ∧ q.cubic.contains g s.cubic

def advance (g : G) (p : Box) (a : Series Box) : Series Box :=
  let w := a.base.plus a.base
  ⟨(a.base.sq g).plus p, w.times g a.linear, (w.times g a.quad).plus (a.linear.sq g),
    (w.times g a.cubic).plus ((a.linear.plus a.linear).times g a.quad)⟩

def fit (g : G) (p : Box) (k : ℕ) : Series Box :=
  let zero : Box := ⟨origin,origin,origin⟩
  (advance g p)^[k] ⟨p,⟨identity g,origin,origin⟩,zero,zero⟩

theorem fit_ok (hu : u.contains g x) (k : ℕ) : covers g (fit g u k) (coeff x k) := by
  induction k with
  | zero =>
    have h := origin_ok g
    exact ⟨hu,⟨identity_ok g,h,h⟩,⟨h,h,h⟩,⟨h,h,h⟩⟩
  | succ k ih =>
    rw [fit,Function.iterate_succ_apply']
    obtain ⟨h₀,h₁,h₂,h₃⟩ := ih
    have w := add_ok h₀ h₀
    have a := add_ok h₁ h₁
    rw [← two_mul] at w a
    exact ⟨add_ok (pow_ok h₀) hu,mul_ok w h₁,add_ok (mul_ok w h₂) (pow_ok h₁),
      add_ok (mul_ok w h₃) (mul_ok a h₂)⟩

def estimate (g : G) (a : Series Box) (t : Box) : Series Box :=
  let linear := a.base.plus (a.linear.times g t)
  let quad := linear.plus (a.quad.times g (t.sq g))
  ⟨a.base,linear,quad,quad.plus (a.cubic.times g ((t.sq g).times g t))⟩

theorem estimate_ok {a : Series Box} {s : Series Jet} (ha : covers g a s)
    (hu : u.contains g x) : covers g (estimate g a u) (partials s x) := by
  obtain ⟨h₀,h₁,h₂,h₃⟩ := ha
  have first := add_ok h₀ (mul_ok h₁ hu)
  have second := add_ok first (mul_ok h₂ (pow_ok hu))
  have third := mul_ok (pow_ok hu) hu
  rw [← pow_succ] at third
  exact ⟨h₀,first,second,add_ok second (mul_ok h₃ third)⟩

def next (g : G) (p w : Box) : Box := (w.sq g).plus p

theorem continue_ok (hu : u.contains g x) (hv : v.contains g y) (n : ℕ) :
    ((next g u)^[n] v).contains g (follow x y n) := by
  induction n with
  | zero => exact hv
  | succ n ih =>
    rw [Function.iterate_succ_apply',follow]
    exact add_ok (pow_ok ih) hu

theorem follow_exact (c : ℂ) (i n : ℕ) :
    follow (variableAt c) (exactJet c i) n = exactJet c (i+n) := by
  induction n with
  | zero => rfl
  | succ n ih => rw [follow,ih,Nat.add_succ,exactJet_succ c (i+n),step_eq]

theorem base_exact (c : ℂ) (k : ℕ) :
    (coeff (variableAt c) k).base = exactJet c (k+1) := by
  induction k with
  | zero => simpa [coeff,response] using response_zero c 0
  | succ k ih =>
    rw [coeff,exactJet_succ c (k+1),step_eq]
    dsimp only
    rw [ih]

/-- The first row is the independent direct evaluation. All remaining
rows are forecasts through the same final index. -/
def sample (g : G) (z : Ball) (k gap n : ℕ) : Series Box :=
  let p := parameter g z
  let a := fit g p k
  let t := (next g p)^[gap] a.base
  let h := estimate g a (t.sq g)
  let more := (next g p)^[n]
  ⟨(next g p)^[k+1+n] t,more h.linear,more h.quad,more h.cubic⟩

noncomputable def forecast (c : ℂ) (k i n : ℕ) : Series Jet :=
  let p := variableAt c
  let h := partials (coeff p k) ((exactJet c i)^2)
  ⟨exactJet c (i+(k+1+n)),follow p h.linear n,follow p h.quad n,follow p h.cubic n⟩

theorem sample_ok {z : Ball} (hz : z.contains g c) (k gap n : ℕ) :
    covers g (sample g z k gap n) (forecast c k (k+1+gap) n) := by
  have hp : (parameter g z).contains g (variableAt c) :=
    ⟨hz,identity_ok g,origin_ok g⟩
  have ha := fit_ok hp k
  have ht := continue_ok hp ha.1 gap
  rw [base_exact,follow_exact] at ht
  have hw := estimate_ok ha (pow_ok ht)
  have hd := continue_ok hp ht (k+1+n)
  rw [follow_exact] at hd
  exact ⟨hd,continue_ok hp hw.2.1 n,continue_ok hp hw.2.2.1 n,continue_ok hp hw.2.2.2 n⟩

open ReturnMapMagnitude

/-- A correction is compared by cross multiplication. Separately
bracket the direct step to check its denominator. The second bracket
checks both the direct numerator and the trial denominator. -/
structure Fraction (α : Type) where
  num : α
  den : α

def Fraction.encloses (a : Fraction Ball) (g : G) (b : Fraction ℂ) : Prop :=
  a.num.contains g b.num ∧ a.den.contains g b.den

def newton (u : Box) : Fraction Ball := ⟨u.z,u.d⟩

def halley (g : G) (u : Box) : Fraction Ball :=
  let zd := u.z.times g u.d
  let dd := u.d.sq g
  ⟨zd.plus zd, ReturnMapMagnitude.difference (dd.plus dd) (u.z.times g u.q)⟩

theorem newton_ok (hu : u.contains g x) :
    (newton u).encloses g ⟨x.z,x.d⟩ := ⟨hu.1,hu.2.1⟩

theorem halley_ok (hu : u.contains g x) :
    (halley g u).encloses g ⟨2*x.z*x.d,2*x.d^2-x.z*x.q⟩ := by
  have zd := times_ok hu.1 hu.2.1
  have dd := sq_ok hu.2.1
  have h₁ := plus_ok zd zd
  have h₂ := plus_ok dd dd
  rw [← two_mul,← mul_assoc] at h₁
  rw [← two_mul] at h₂
  exact ⟨h₁,difference_ok h₂ (times_ok hu.1 hu.2.2)⟩

def compareStep (g : G) (a b : Fraction Ball) : Option (ℤ × ℤ) := do
  let first ← locate a.num a.den
  let other := a.num.times g b.den
  let err ← locate (ReturnMapMagnitude.difference (b.num.times g a.den) other) other
  return (first,err)

theorem cross_ok {a b s t : ℂ} {k : ℤ} (hb : b ≠ 0)
    (hi : Bin (s*b-a*t) (a*t) k) :
    t ≠ 0 ∧ Bin (s/t-a/b) (a/b) k := by
  obtain ⟨p,lo,up⟩ := hi
  obtain ⟨ha,ht⟩ := mul_ne_zero_iff.mp (norm_pos_iff.mp p)
  have he : ‖s/t-a/b‖ / ‖a/b‖ = ‖s*b-a*t‖ / ‖a*t‖ := by
    rw [div_sub_div _ _ ht hb,norm_div,norm_div,norm_mul,norm_mul]
    field_simp [norm_ne_zero_iff.mpr ha,norm_ne_zero_iff.mpr hb,norm_ne_zero_iff.mpr ht]
  rw [← he] at lo up
  exact ⟨ht,norm_pos_iff.mpr (div_ne_zero ha hb),lo,up⟩

theorem comparison_ok {a b : Fraction Ball} {s t : Fraction ℂ} {j k : ℤ}
    (ha : a.encloses g s) (hb : b.encloses g t) (pass : compareStep g a b = some (j,k)) :
    s.den ≠ 0 ∧ Bin s.num s.den j ∧ t.den ≠ 0 ∧
      Bin (t.num/t.den-s.num/s.den) (s.num/s.den) k := by
  simp only [compareStep,Option.bind_eq_bind,Option.bind_eq_some_iff,Option.pure_def,Option.some.injEq,
    Prod.mk.injEq] at pass
  obtain ⟨_,first,_,second,rfl,rfl⟩ := pass
  have h := locate_ok ha.1 ha.2 first
  have hs := norm_pos_iff.mp h.1
  have hprod := times_ok ha.1 hb.2
  exact ⟨hs,h,cross_ok hs (locate_ok (difference_ok (times_ok hb.1 ha.2) hprod) hprod second)⟩

/-- A family has both of the derivatives claimed by its jets. Differentiation
of a forecast must include the dependence of the fitted coefficients and
of the squared return on the parameter. -/
def Faithful (f : ℂ → Jet) : Prop := ∀ a : ℂ,
  HasDerivAt (fun b => (f b).z) (f a).d a ∧ HasDerivAt (fun b => (f b).d) (f a).q a

variable {f h : ℂ → Jet}

theorem Faithful.add (hf : Faithful f) (hh : Faithful h) :
    Faithful (fun a => f a+h a) := fun a =>
  ⟨(hf a).1.fun_add (hh a).1,(hf a).2.fun_add (hh a).2⟩

theorem Faithful.mul (hf : Faithful f) (hh : Faithful h) :
    Faithful (fun a => f a*h a) := by
  intro a
  obtain ⟨f₁,f₂⟩ := hf a
  obtain ⟨h₁,h₂⟩ := hh a
  have hd := (f₂.fun_mul h₁).fun_add (f₁.fun_mul h₂)
  have id : (f a).q*(h a).z+(f a).d*(h a).d+((f a).d*(h a).d+(f a).z*(h a).q) =
      (f a).q*(h a).z+2*(f a).d*(h a).d+(f a).z*(h a).q := by ring
  rw [id] at hd
  exact ⟨f₁.fun_mul h₁,hd⟩

theorem Faithful.sq (hf : Faithful f) : Faithful (fun a => (f a)^2) := by
  simp only [pow_two]
  exact hf.mul hf

theorem Faithful.twice (hf : Faithful f) : Faithful (fun a => 2*f a) := by
  simp only [two_mul]
  exact hf.add hf

theorem moving : Faithful variableAt := fun a =>
  ⟨hasDerivAt_id' a,hasDerivAt_const a 1⟩

theorem Faithful.more (hf : Faithful f) (n : ℕ) :
    Faithful (fun a => follow (variableAt a) (f a) n) := by
  induction n with
  | zero => exact hf
  | succ n ih => exact ih.sq.add moving

def Complete (s : ℂ → Series Jet) : Prop :=
  Faithful (fun a => (s a).base) ∧ Faithful (fun a => (s a).linear) ∧
    Faithful (fun a => (s a).quad) ∧ Faithful (fun a => (s a).cubic)

theorem coefficients (k : ℕ) : Complete (fun a => coeff (variableAt a) k) := by
  induction k with
  | zero =>
    have fixed (w : ℂ) : Faithful (fun _ => scalar w) := fun a =>
      ⟨hasDerivAt_const a w,hasDerivAt_const a 0⟩
    exact ⟨moving,fixed 1,fixed 0,fixed 0⟩
  | succ k ih =>
    obtain ⟨a,b,d,e⟩ := ih
    exact ⟨a.sq.add moving,a.twice.mul b,(a.twice.mul d).add b.sq,
      (a.twice.mul e).add (b.twice.mul d)⟩

theorem forecast_derivatives (k i n : ℕ) :
    Complete (fun a => forecast a k i n) := by
  have actual (j : ℕ) : Faithful (fun a => exactJet a j) := fun a => exact_derivatives a j
  have t := (actual i).sq
  obtain ⟨a,b,d,e⟩ := coefficients k
  have l := a.add (b.mul t)
  have s := l.add (d.mul t.sq)
  have h := t.sq.mul t
  simp only [← pow_succ] at h
  exact ⟨actual _,l.more n,s.more n,(s.add (e.mul h)).more n⟩

end
end FractalSharkProofs.ReferenceOrbit.NewtonHybridReplay
