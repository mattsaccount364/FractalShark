module

public import FractalSharkProofs.ReferenceOrbit.ReturnMapBall
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.GCongr
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-! The View 32 adversarial construction, for any center and block
length. The argument is the square of the returning state. A polynomial
of degree three in that argument has degree six in the state. No orbit
samples after the old prefix enter the coefficient recurrence. -/

@[expose] public section

namespace FractalSharkProofs.ReferenceOrbit.ReturnMapSeries
section

open GPU.Research.IntegerScan ReturnMapBall

structure Series (α : Type) where
  base : α
  linear : α
  quad : α
  cubic : α

-- The same algebra computes the scalar replay and its derivatives.
-- The latter instantiates α with the second-jet ring.
variable {α : Type} [CommRing α]

/-- k is the number of transitions following the initial c+t. -/
noncomputable def coeff (c : α) : ℕ → Series α
  | 0 => ⟨c,1,0,0⟩
  | k+1 =>
    let q := coeff c k
    ⟨q.base^2+c, 2*q.base*q.linear, 2*q.base*q.quad+q.linear^2,
      2*q.base*q.cubic+2*q.linear*q.quad⟩

noncomputable def partials (q : Series α) (t : α) : Series α :=
  let a := q.base+q.linear*t
  let b := a+q.quad*t^2
  ⟨q.base,a,b,b+q.cubic*t^3⟩

noncomputable def follow (c x : α) : ℕ → α
  | 0 => x
  | i+1 => (follow c x i)^2+c

theorem follow_orbit (c : ℂ) (s i : ℕ) : follow c (orbit c s) i = orbit c (s+i) := by
  induction i with
  | zero => rfl
  | succ i ih => rw [follow,ih,Nat.add_succ,orbit]

theorem shift (c : ℂ) (p k : ℕ) :
    follow c (c+(orbit c p)^2) k = orbit c (p+(k+1)) := by
  rw [add_comm,← orbit,follow_orbit]
  congr 1
  omega

theorem base (c : ℂ) (k : ℕ) : (coeff c k).base = orbit c (k+1) := by
  induction k with
  | zero => simp [coeff,orbit]
  | succ k ih =>
    change (coeff c k).base^2+c = orbit c (k+1)^2+c
    rw [ih]

/-- An identity for the full fourth-order remainder. It locates the
first omitted terms even at the critical point t = 0. -/
noncomputable def tail (c t : α) : ℕ → α
  | 0 => 0
  | k+1 =>
    let q := coeff c k
    let f := (partials q t).cubic
    let r := tail c t k
    (2*f+t^4*r)*r + (q.quad^2+2*q.linear*q.cubic) +
      2*q.quad*q.cubic*t + q.cubic^2*t^2

theorem expansion (c t : α) (k : ℕ) :
    follow c (c+t) k = (partials (coeff c k) t).cubic + tail c t k * t^4 := by
  induction k with
  | zero => simp [follow,coeff,partials,tail]
  | succ k ih =>
    rw [follow,ih,tail,coeff]
    dsimp [partials]
    ring

/-- Coefficient construction on the common grid. The order of the
updates preserves the previous row's coefficients. -/
def Series.step (q : Series Ball) (g : G) (c : Ball) : Series Ball :=
  let w := q.base.plus q.base
  ⟨(q.base.sq g).plus c, w.times g q.linear, (w.times g q.quad).plus (q.linear.sq g),
    (w.times g q.cubic).plus ((q.linear.plus q.linear).times g q.quad)⟩

def Series.eval (q : Series Ball) (g : G) (t : Ball) : Series Ball :=
  let a := q.base.plus (q.linear.times g t)
  let b := a.plus (q.quad.times g (t.sq g))
  ⟨q.base,a,b,b.plus (q.cubic.times g ((t.sq g).times g t))⟩

def Series.covers (q : Series Ball) (g : G) (u : Series ℂ) : Prop :=
  q.base.contains g u.base ∧ q.linear.contains g u.linear ∧
    q.quad.contains g u.quad ∧ q.cubic.contains g u.cubic

variable {g : G} {c t : ℂ} {z v : Ball} {u : Series ℂ} {q : Series Ball}

theorem coefficient_step (hc : z.contains g c) {k : ℕ} (hq : q.covers g (coeff c k)) :
    (q.step g z).covers g (coeff c (k+1)) := by
  obtain ⟨h₀,h₁,h₂,h₃⟩ := hq
  have w := plus_ok h₀ h₀
  have a := plus_ok h₁ h₁
  rw [← two_mul] at w a
  exact ⟨plus_ok (sq_ok h₀) hc,times_ok w h₁,plus_ok (times_ok w h₂) (sq_ok h₁),
    plus_ok (times_ok w h₃) (times_ok a h₂)⟩

theorem evaluate (hq : q.covers g u) (ht : v.contains g t) :
    (q.eval g v).covers g (partials u t) := by
  obtain ⟨h₀,h₁,h₂,h₃⟩ := hq
  have a := plus_ok h₀ (times_ok h₁ ht)
  have b := plus_ok a (times_ok h₂ (sq_ok ht))
  have cube := times_ok (sq_ok ht) ht
  rw [← pow_succ] at cube
  exact ⟨h₀,a,b,plus_ok b (times_ok h₃ cube)⟩

/-- These iterations use the tail-recursive definition in Nat.iterate.
The checker retains only the current row. -/
def train (g : G) (z : Ball) (k : ℕ) : Series Ball :=
  (fun w : Series Ball => w.step g z)^[k] ⟨z,identity g,origin,origin⟩

theorem trained (hc : z.contains g c) (k : ℕ) :
    (train g z k).covers g (coeff c k) := by
  induction k with
  | zero => exact ⟨hc,identity_ok g,origin_ok g,origin_ok g⟩
  | succ k ih =>
    rw [train, Function.iterate_succ_apply']
    exact coefficient_step hc ih

def update (g : G) (z x : Ball) : Ball := (x.sq g).plus z

theorem step_ok (hc : z.contains g c) (hx : v.contains g t) :
    (update g z v).contains g (t^2+c) := plus_ok (sq_ok hx) hc

theorem continued (hc : z.contains g c) (hx : v.contains g t) (n : ℕ) :
    ((update g z)^[n] v).contains g (follow c t n) := by
  induction n with
  | zero => exact hx
  | succ n ih =>
    rw [Function.iterate_succ_apply',follow]
    exact step_ok hc ih

end
end FractalSharkProofs.ReferenceOrbit.ReturnMapSeries
