module

public import FractalSharkProofs.ReferenceOrbit.GPU.Research.View
public import FractalSharkProofs.ReferenceOrbit.GPU.Research.Dispatch
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-! NTT-free recursive short multiplication. At every split keep the
high square of the multiplication table, recurse on both cross rectangles,
and omit the low square. The error is *one-sided* even for signed inputs,
because division by a positive radix rounds down. No normality or smooth
trajectory assumption is needed. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.GPU.Research.ShortProduct

def unit (leaf depth : ℕ) : ℤ := 2^(leaf*2^depth)

theorem square (b k : ℕ) : unit b (k+1) = unit b k * unit b k := by
  rw [unit,pow_succ,Nat.mul_two,Nat.mul_add,pow_add,unit]

theorem positive (b k : ℕ) : 0 < unit b k := by unfold unit; positivity

def head (leaf : ℕ) : ℕ → ℤ → ℤ → ℤ
  | 0, x, y => x*y
  | k+1, x, y =>
    let u := unit leaf k
    let a := x/u
    let b := y/u
    let c := x%u
    let d := y%u
    (a*b*u + head leaf k a d + head leaf k c b)*u

def error (leaf k : ℕ) : ℤ := (2^k - 1)*unit leaf k

theorem recurrence (leaf k : ℕ) :
    error leaf (k+1) = 2*error leaf k*unit leaf k + unit leaf k*unit leaf k := by
  rw [error,error,square,pow_succ]
  ring

theorem enclosure (leaf k : ℕ) (x y : ℤ) :
    0 ≤ x*y-head leaf k x y ∧ x*y-head leaf k x y ≤ error leaf k := by
  induction k generalizing x y with
  | zero => simp [head,error]
  | succ k ih =>
    let u := unit leaf k
    have hu : 0 < u := positive _ _
    have xp := Int.emod_nonneg x hu.ne'
    have yp := Int.emod_nonneg y hu.ne'
    have low := mul_le_mul (Int.emod_lt_of_pos x hu).le
      (Int.emod_lt_of_pos y hu).le yp hu.le
    have a := ih (x/u) (y%u)
    have b := ih (x%u) (y/u)
    have eq : x*y - head leaf (k+1) x y =
        ((x/u)*(y%u)-head leaf k (x/u) (y%u) +
         ((x%u)*(y/u)-head leaf k (x%u) (y/u)))*u + (x%u)*(y%u) := by
      rw [head]
      have dec : x*y = (x%u+u*(x/u))*(y%u+u*(y/u)) := by
        rw [Int.emod_add_mul_ediv,Int.emod_add_mul_ediv]
      dsimp only [u] at *
      rw [dec]
      ring
    rw [eq,recurrence,two_mul]
    exact ⟨add_nonneg (mul_nonneg (add_nonneg a.1 b.1) hu.le) (mul_nonneg xp yp),
      add_le_add (mul_le_mul_of_nonneg_right (add_le_add a.2 b.2) hu.le) low⟩

structure Interval where
  lo : ℤ
  hi : ℤ
  deriving Repr, Inhabited

def Interval.has (a : Interval) (x : ℤ) := a.lo ≤ x ∧ x ≤ a.hi

-- A divisible input (including the initial zero or a derivative of
-- exactly one) only needs the product of the remaining high words.
-- Detect this by an OR of the discarded limbs before taking a bound.
def band (leaf k : ℕ) (x y : ℤ) : Interval :=
  let u := unit leaf k
  if x%u = 0 then
    let a := (x/u*y)*u
    ⟨a,a⟩
  else if y%u = 0 then
    let a := (y/u*x)*u
    ⟨a,a⟩
  else
    let a := head leaf k x y
    ⟨a,a+error leaf k⟩

theorem aligned {x u : ℤ} (h : x%u = 0) (y : ℤ) : (x/u*y)*u = x*y := by
  have e := Int.emod_add_mul_ediv x u
  rw [h,zero_add] at e
  calc
    _ = u*(x/u)*y := by ring
    _ = x*y := by rw [e]

theorem fits (b k : ℕ) (x y : ℤ) : (band b k x y).has (x*y) := by
  simp only [band]
  split
  · rename_i h; simp [Interval.has, aligned h]
  split
  · rename_i h; simp [Interval.has, aligned h,mul_comm x y]
  have := enclosure b k x y
  simp only [Interval.has]
  omega

def plus (a b : Interval) : Interval := ⟨a.lo+b.lo,a.hi+b.hi⟩
def minus (a b : Interval) : Interval := ⟨a.lo-b.hi,a.hi-b.lo⟩
def twice (a : Interval) : Interval := ⟨2*a.lo,2*a.hi⟩

theorem add_ok {a b : Interval} {x y : ℤ} (hx : a.has x) (hy : b.has y) :
    (plus a b).has (x+y) := ⟨add_le_add hx.1 hy.1,add_le_add hx.2 hy.2⟩

theorem sub_ok {a b : Interval} {x y : ℤ} (hx : a.has x) (hy : b.has y) :
    (minus a b).has (x-y) := ⟨sub_le_sub hx.1 hy.2,sub_le_sub hx.2 hy.1⟩

theorem twice_ok {a : Interval} {x : ℤ} (hx : a.has x) :
    (twice a).has (2*x) := by
  simp only [Interval.has,twice] at *
  omega

-- A failed endpoint check requests exact repair. Keep the fallback lazy
-- so the executable fast path never evaluates the omitted product terms.
def decideHigh (bits : ℕ) (a : Interval) : Option ℤ :=
  let l := a.lo >>> bits
  if l = a.hi >>> bits then some l else none

theorem high_ok {bits : ℕ} {a : Interval} {x t : ℤ}
    (inside : a.has x) (pass : decideHigh bits a = some t) : t = x >>> bits := by
  simp only [decideHigh,Int.shiftRight_eq_div_pow] at pass ⊢
  have hp : 0 < (2:ℤ)^bits := by positivity
  split at pass
  · rename_i h
    cases pass
    exact le_antisymm (Int.ediv_le_ediv hp inside.1) ((Int.ediv_le_ediv hp inside.2).trans h.ge)
  · contradiction

-- Sign/magnitude normalization must also respect the exponent bin. A
-- fixed-grid decision alone does not suffice for this interface.
def mantissa (u h : ℕ) (a : Interval) :=
  Dispatch.cell u h a.lo (a.hi-a.lo)

theorem mantissa_ok {u h : ℕ} {a : Interval} {x y : ℤ}
    (hu : 0 < u) (hh : 0 < h) (inside : a.has x) (pass : mantissa u h a = some y) :
    y = Dispatch.chop x u := by
  have hErr : |x-a.lo| ≤ a.hi-a.lo := by
    rw [abs_le]
    unfold Interval.has at inside
    omega
  have ok := Dispatch.normalized hu hh hErr
  unfold mantissa at pass
  rw [pass] at ok
  exact ok

-- The old z must feed both the square and its derivative. The joint
-- decision allows a single cooperative fallback for any of four misses.
open View (Point)
def orbit (bits b k : ℕ) (c z : Point) : Option Point := do
  let x ← decideHigh bits (minus (band b k z.x z.x) (band b k z.y z.y))
  let y ← decideHigh bits (twice (band b k z.x z.y))
  return ⟨x+c.x,y+c.y⟩

def slope (bits b k : ℕ) (z d : Point) : Option Point := do
  let x ← decideHigh bits (twice (minus (band b k z.x d.x) (band b k z.y d.y)))
  let y ← decideHigh bits (twice (plus (band b k z.x d.y) (band b k z.y d.x)))
  return ⟨x+View.scale bits,y⟩

theorem orbit_ok {bits b k : ℕ} {c z w : Point} (ok : orbit bits b k c z = some w) :
    w = View.update bits c z := by
  simp only [orbit,Option.bind_eq_bind,Option.bind_eq_some_iff,Option.pure_def,Option.some.injEq] at ok
  obtain ⟨x,hx,y,hy,rfl⟩ := ok
  rw [high_ok (sub_ok (fits ..) (fits ..)) hx,high_ok (twice_ok (fits ..)) hy]
  simp [View.update,mul_assoc]

theorem slope_ok {bits b k : ℕ} {z d w : Point} (ok : slope bits b k z d = some w) :
    w = View.deriv bits z d := by
  simp only [slope,Option.bind_eq_bind,Option.bind_eq_some_iff,Option.pure_def,Option.some.injEq] at ok
  obtain ⟨x,hx,y,hy,rfl⟩ := ok
  rw [high_ok (twice_ok (sub_ok (fits ..) (fits ..))) hx,
    high_ok (twice_ok (add_ok (fits ..) (fits ..))) hy]
  rfl

def tryStep (bits b k : ℕ) (c : Point) (s : Point × Point) : Option (Point × Point) := do
  return (← orbit bits b k c s.1, ← slope bits b k s.1 s.2)

def exact (bits : ℕ) (c : Point) (s : Point × Point) :=
  (View.update bits c s.1, View.deriv bits s.1 s.2)

def repaired (bits b k : ℕ) (c : Point) (s : Point × Point) :=
  match tryStep bits b k c s with
  | some value => value
  | none => exact bits c s

theorem repair (bits b k : ℕ) (c : Point) (s : Point × Point) :
    repaired bits b k c s = exact bits c s := by
  unfold repaired
  split
  · rename_i value ok
    simp only [tryStep,Option.bind_eq_bind,Option.bind_eq_some_iff,Option.pure_def,Option.some.injEq] at ok
    obtain ⟨z,hz,d,hd,rfl⟩ := ok
    exact Prod.ext (orbit_ok hz) (slope_ok hd)
  · rfl

theorem all_steps (bits b k n : ℕ) (c : Point) (s : Point × Point) :
    (repaired bits b k c)^[n] s = (exact bits c)^[n] s := by
  rw [show repaired bits b k c = exact bits c from funext (repair bits b k c)]

end FractalSharkProofs.ReferenceOrbit.GPU.Research.ShortProduct
