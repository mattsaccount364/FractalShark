module

public import FractalSharkProofs.ReferenceOrbit.GPU.Research.OutputGuard
public import FractalSharkProofs.ReferenceOrbit.GPU.Research.GuardWindow
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith

/-! Compute a lower column sum and a small nonnegative multiplier of
the uncertainty unit. The multiplier needs no second wide carry stream.
Subtraction consumes the subtrahend's upper endpoint by injecting one
signed digit. The upper endpoint is used only in the specification. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.GPU.Research.EndpointSpan
open AlignedHigh OutputGuard
open HeadTiles (band block head)
open ShortProduct (Interval)
open NativeWord (Word pack)

structure Span where
  low : ℤ
  units : ℕ
  deriving Repr

def box (c : Cut) (s : Span) : Interval :=
  ⟨s.low,s.low+s.units*block c.tile c.skip⟩

def mul (c : Cut) (x y : ℤ) : Span :=
  let u := block c.tile c.skip
  if x%u = 0 then ⟨x/u*y*u,0⟩
  else if y%u = 0 then ⟨y/u*x*u,0⟩
  else
    let h := head c.tile c.skip |x| |y|
    if x < 0 ↔ y < 0 then ⟨h,c.skip⟩ else ⟨-(h+c.skip*u),c.skip⟩

def plus (a b : Span) : Span := ⟨a.low+b.low,a.units+b.units⟩
def minus (c : Cut) (a b : Span) : Span :=
  ⟨a.low-b.low-b.units*block c.tile c.skip,a.units+b.units⟩
def twice (a : Span) : Span := ⟨2*a.low,2*a.units⟩

theorem product (c : Cut) (x y : ℤ) :
    box c (mul c x y) = band c.tile c.skip x y ∧ (mul c x y).units ≤ c.skip := by
  simp only [box,mul,band]
  split_ifs <;> simp

theorem add (c : Cut) (a b : Span) :
    box c (plus a b) = ShortProduct.plus (box c a) (box c b) := by
  simp [box,plus,ShortProduct.plus]
  ring

theorem sub (c : Cut) (a b : Span) :
    box c (minus c a b) = ShortProduct.minus (box c a) (box c b) := by
  simp only [box,minus,ShortProduct.minus,Nat.cast_add,Interval.mk.injEq]
  constructor <;> ring

theorem double (c : Cut) (a : Span) :
    box c (twice a) = ShortProduct.twice (box c a) := by
  simp [box,twice,ShortProduct.twice]
  ring

structure Two where
  re : Span
  im : Span

def image (c : Cut) (x : Two) : ReducedProduct.Window := ⟨box c x.re,box c x.im⟩

def z (c : Cut) (v : View.Point) : Two :=
  let m := mul c
  let real := match c.formula with
    | .ordinary => minus c (m v.x v.x) (m v.y v.y)
    | .reduced => m (v.x+v.y) (v.x-v.y)
  ⟨real,twice (m v.x v.y)⟩

def d (c : Cut) (v w : View.Point) : Two :=
  let m := mul c
  let p := m v.x w.x
  let q := m v.y w.y
  let cross := match c.formula with
    | .ordinary => plus (m v.x w.y) (m v.y w.x)
    | .reduced => minus c (minus c (m (v.x+v.y) (w.x+w.y)) p) q
  ⟨twice (minus c p q),if axis v w then ⟨0,0⟩ else twice cross⟩

theorem square_eq (c : Cut) (v : View.Point) : image c (z c v) = squareBox c v := by
  have h := fun x y => (product c x y).1
  cases e : c.formula <;> simp [image,z,squareBox,e,sub,double,h]

theorem slope_eq (c : Cut) (v w : View.Point) : image c (d c v w) = slopeBox c v w := by
  have h := fun x y => (product c x y).1
  cases e : c.formula <;> cases f : axis v w <;>
    simp [image,d,slopeBox,rawSlope,e,f,sub,add,double,h]
  all_goals simp [box]

-- The largest uncertainty coefficient comes from the doubled sum of
-- three terms in the reduced complex product.
theorem budget (c : Cut) (v w : View.Point) :
    (z c v).re.units ≤ 2*c.skip ∧ (z c v).im.units ≤ 2*c.skip ∧
    (d c v w).re.units ≤ 4*c.skip ∧ (d c v w).im.units ≤ 6*c.skip := by
  have h := fun x y => (product c x y).2
  have := h v.x v.x
  have := h v.y v.y
  have := h v.x v.y
  have := h (v.x+v.y) (v.x-v.y)
  have := h v.x w.x
  have := h v.y w.y
  have := h v.x w.y
  have := h v.y w.x
  have := h (v.x+v.y) (w.x+w.y)
  cases e : c.formula <;> cases f : axis v w <;>
    simp [z,d,e,f,plus,minus,twice] <;> omega

def exponent (c : Cut) (l : Line) (s : Span) :=
  s.units.log2+1+(c.tile*(c.skip+1)+l.shift)

theorem enclosure {c : Cut} {s : Span} {x : ℤ} (l : Line) (h : (box c s).has x) :
    join l s.low ≤ join l x ∧ join l x ≤ join l s.low + 2^exponent c l s := by
  obtain ⟨lo,hi⟩ := lift l h
  refine ⟨lo,hi.trans ?_⟩
  have scale : (s.units:ℤ) ≤ 2^(s.units.log2+1) := by exact_mod_cast Nat.lt_log2_self.le
  simp only [affine,box,join,block,exponent,pow_add]
  rw [pow_add] at scale
  linarith [mul_le_mul_of_nonneg_right scale
    (show (0:ℤ) ≤ 2^(c.tile*(c.skip+1))*2^l.shift by positivity)]

def check (limit bits : ℕ) (c : Cut) (l : Line) (s : Span) : Option Word :=
  let lo := join l s.low
  if s.units == 0 || GuardWindow.clear limit bits (exponent c l s) lo then
    some (pack bits l.e lo)
  else none

theorem correct {limit bits : ℕ} {c : Cut} {l : Line} {s : Span} {x : ℤ} {out : Word}
    (inBox : (box c s).has x) (hit : check limit bits c l s = some out) :
    out = pack bits l.e (join l x) := by
  unfold check at hit
  dsimp only at hit
  split at hit
  · rename_i ok
    cases hit
    rcases Bool.or_eq_true_iff.mp ok with zero | pass
    · simp only [beq_iff_eq] at zero
      simp [box,Interval.has,zero] at inBox
      rw [show s.low = x by omega]
    · exact GuardWindow.accepts _ pass (enclosure l inBox).1 (enclosure l inBox).2
  · contradiction

def pair (limit bits : ℕ) (c : Cut) (a b : Line) (s : Two) : Option Pair := do
  let x ← check limit bits c a s.re
  let y ← check limit bits c b s.im
  return ⟨x,y⟩

theorem emits {limit bits : ℕ} {c : Cut} {a b : Line} {s : Two} {v : View.Point} {p : Pair}
    (h : inside (image c s) v) (ok : pair limit bits c a b s = some p) :
    p = emit bits a b v := by
  simp only [pair,Option.bind_eq_bind,Option.bind_eq_some_iff,Option.pure_def,Option.some.injEq] at ok
  obtain ⟨_,x,_,y,rfl⟩ := ok
  rw [correct h.1 x,correct h.2 y]
  rfl

def once (limit : ℕ) (nr : Bool) (bits : ℕ) (c : Cut) (t : Task) : Option Values := do
  let out ← pair limit bits c t.re t.im (z c t.z)
  if nr then
    let slope ← pair limit bits c t.slopeRe t.slopeIm (d c t.z t.d)
    return (out,slope)
  else return (out,empty)

theorem repair (limit : ℕ) (nr : Bool) (bits : ℕ) (c : Cut) (t : Task) :
    (once limit nr bits c t).getD (full nr bits t) = full nr bits t := by
  have hz : inside (image c (z c t.z)) (square t.z) := by rw [square_eq]; exact z_bounds ..
  have hd : inside (image c (d c t.z t.d)) (slope t.z t.d) := by rw [slope_eq]; exact d_bounds ..
  cases nr <;> unfold once <;>
    cases x : pair limit bits c t.re t.im (z c t.z)
  · rfl
  · rw [emits hz x]; rfl
  · rfl
  · rw [emits hz x]
    cases y : pair limit bits c t.slopeRe t.slopeIm (d c t.z t.d)
    · rfl
    · rw [emits hd y]; rfl

end FractalSharkProofs.ReferenceOrbit.GPU.Research.EndpointSpan
