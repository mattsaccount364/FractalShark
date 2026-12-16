module

public import FractalSharkProofs.ReferenceOrbit.GPU.Research.ShortProduct
public import FractalSharkProofs.ReferenceOrbit.GPU.Research.StripedProduct
public import FractalSharkProofs.ReferenceOrbit.GPU.Research.FermatButterfly
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-! A two-product reference square and a three-product complex derivative.
Apply the same algebra to a shift ring after the forward transform, or
to signed short products before the endpoint decision. In the latter case
form input sums with an extra bit and allow for correlated errors. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.GPU.Research.ReducedProduct
open ShortProduct View

structure Window where
  re : Interval
  im : Interval

def squareBand (leaf k : ℕ) (z : Point) : Window :=
  ⟨band leaf k (z.x+z.y) (z.x-z.y),twice (band leaf k z.x z.y)⟩

def slopeBand (leaf k : ℕ) (z d : Point) : Window :=
  let p := band leaf k z.x d.x
  let q := band leaf k z.y d.y
  let s := band leaf k (z.x+z.y) (d.x+d.y)
  ⟨twice (minus p q),twice (minus (minus s p) q)⟩

theorem square_bound (leaf k : ℕ) (z : Point) :
    (squareBand leaf k z).re.has (z.x*z.x-z.y*z.y) ∧
    (squareBand leaf k z).im.has (2*z.x*z.y) := by
  rw [show z.x*z.x-z.y*z.y = (z.x+z.y)*(z.x-z.y) by ring,mul_assoc]
  exact ⟨fits ..,twice_ok (fits ..)⟩

theorem slope_bound (leaf k : ℕ) (z d : Point) :
    (slopeBand leaf k z d).re.has (2*(z.x*d.x-z.y*d.y)) ∧
    (slopeBand leaf k z d).im.has (2*(z.x*d.y+z.y*d.x)) := by
  rw [show z.x*d.y+z.y*d.x = (z.x+z.y)*(d.x+d.y)-z.x*d.x-z.y*d.y by ring]
  exact ⟨twice_ok (sub_ok (fits ..) (fits ..)),
    twice_ok (sub_ok (sub_ok (fits ..) (fits ..)) (fits ..))⟩

def decidePoint (bits : ℕ) (w : Window) (inc : Point) : Option Point := do
  let x ← decideHigh bits w.re
  let y ← decideHigh bits w.im
  return ⟨x+inc.x,y+inc.y⟩

theorem read_ok {bits : ℕ} {w : Window} {inc t : Point} {x y : ℤ}
    (cover : w.re.has x ∧ w.im.has y) (hit : decidePoint bits w inc = some t) :
    t = ⟨(x >>> bits)+inc.x,(y >>> bits)+inc.y⟩ := by
  simp only [decidePoint,Option.bind_eq_bind,Option.bind_eq_some_iff,
    Option.pure_def,Option.some.injEq] at hit
  obtain ⟨_,hx,_,hy,rfl⟩ := hit
  rw [high_ok cover.1 hx,high_ok cover.2 hy]

def attempt (bits leaf k : ℕ) (c : Point) (s : Point × Point) : Option (Point × Point) := do
  let z ← decidePoint bits (squareBand leaf k s.1) c
  let d ← decidePoint bits (slopeBand leaf k s.1 s.2) ⟨scale bits,0⟩
  return (z,d)

def complete (bits leaf k : ℕ) (c : Point) (s : Point × Point) :=
  match attempt bits leaf k c s with
  | some v => v
  | none => ShortProduct.exact bits c s

theorem same_step (bits leaf k : ℕ) (c : Point) (s : Point × Point) :
    complete bits leaf k c s = ShortProduct.exact bits c s := by
  unfold complete
  split
  · rename_i v h
    simp only [attempt,Option.bind_eq_bind,Option.bind_eq_some_iff,
      Option.pure_def,Option.some.injEq] at h
    obtain ⟨_,hz,_,hd,rfl⟩ := h
    rw [read_ok (square_bound ..) hz,read_ok (slope_bound ..) hd]
    simp [ShortProduct.exact,View.update,View.deriv]
  · rfl

theorem trajectory (bits leaf k n : ℕ) (c : Point) (s : Point × Point) :
    (complete bits leaf k c)^[n] s = (ShortProduct.exact bits c)^[n] s := by
  rw [show complete bits leaf k c = ShortProduct.exact bits c from funext (same_step bits leaf k c)]

-- Must include one extra magnitude bit before normalizing the signed
-- temporary words. The doubled subtraction in the imaginary derivative
-- has six signed products per diagonal position, including multiplicity.
theorem growth {bits : ℕ} {x y : ℤ} (a : |x| < 2^bits) (b : |y| < 2^bits) :
    |x+y| < 2^(bits+1) ∧ |x-y| < 2^(bits+1) := by
  rw [abs_lt] at a b
  rw [abs_lt,abs_lt,pow_succ]
  omega

open StripedProduct in
theorem headroom {m : ℕ} {dot carry affine : ℤ} (limbs : m ≤ 2^20)
    (d : |dot| ≤ 6*(m:ℤ)*(radix-1)^2)
    (c : |carry| ≤ 6*(m:ℤ)*(radix-1)) (a : |affine| ≤ radix) :
    |dot+carry+affine| < 2^95 := by
  refine (abs_add_le _ _).trans_lt ?_
  refine (add_le_add ((abs_add_le _ _).trans (add_le_add d c)) a).trans_lt ?_
  norm_num [radix] at *
  omega

-- Only additions in the shift ring are needed for the two reductions.
-- Normalize every sum before the next point product. An ordinary
-- signed product needs one extra magnitude bit; a modular one does not.
theorem saving (nr : Bool) (terms : ℕ) :
    Schedule.products nr*terms + (if nr then 2 else 1)*terms =
      RedesignCost.school nr*terms := by
  cases nr <;> simp [Schedule.products,RedesignCost.school] <;> omega

theorem wins (classic reduced guard additions extraJoins repairs full : ℕ) :
    reduced+guard+additions+extraJoins+repairs*full < classic ↔
      reduced < classic ∧ guard+additions+extraJoins+repairs*full < classic-reduced := by omega

end FractalSharkProofs.ReferenceOrbit.GPU.Research.ReducedProduct
