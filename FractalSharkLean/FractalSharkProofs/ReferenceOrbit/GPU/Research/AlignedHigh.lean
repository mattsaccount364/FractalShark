module

public import FractalSharkProofs.ReferenceOrbit.GPU.Research.HeadTiles
import Mathlib.Tactic.Ring

/-! Short products inside the aligned, fused floating-point recurrence.
Exponents are signed bit positions. The exponent planner never aligns
against the sentinel of an absent component. A and D are prepared once
from the same pre-update state, including the full active slope. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.GPU.Research.AlignedHigh
open NativeWord (Word pack top)
open ShortProduct (Interval plus minus twice add_ok sub_ok twice_ok)
open HeadTiles (band fits)

structure Pair where
  x : Word
  y : Word
  deriving DecidableEq, Repr

def readTop (drop : ℕ) (v : Pair) : Pair := ⟨top drop v.x,top drop v.y⟩

def base (a b : Word) :=
  if a.mag = 0 then (if b.mag = 0 then 0 else b.exp)
  else if b.mag = 0 then a.exp else min a.exp b.exp

def atExp (a : Word) (e : ℤ) := a.signed * 2^(a.exp-e).toNat

def align (p : Pair) : View.Point :=
  let e := base p.x p.y
  ⟨atExp p.x e,atExp p.y e⟩

-- Values below the common exponent are impossible for a nonzero input.
theorem base_le (p : Pair) :
    (p.x.mag ≠ 0 → base p.x p.y ≤ p.x.exp) ∧ (p.y.mag ≠ 0 → base p.x p.y ≤ p.y.exp) := by
  simp only [base]; split_ifs <;> omega

theorem aligned (a : Word) (e : ℤ) (h : a.mag ≠ 0 → e ≤ a.exp) :
    (atExp a e : ℚ)*2^e = (a.signed : ℚ)*2^a.exp := by
  by_cases zero : a.mag = 0
  · simp [atExp,Word.signed,zero]
  have fit := h zero
  simp only [atExp,Int.cast_mul,Int.cast_pow,Int.cast_ofNat,mul_assoc]
  rw [← zpow_natCast,← zpow_add₀ (by norm_num : (2:ℚ) ≠ 0),
    Int.toNat_of_nonneg (by omega),sub_add_cancel]

-- The linear term is exact, including Newton's real +1. No chop is
-- allowed between the product and this addition.
structure Line where
  e : ℤ
  shift : ℕ
  addend : ℤ
  deriving Repr

def line (e : ℤ) (a : Word) : Line :=
  let f := if a.mag = 0 then e else min e a.exp
  ⟨f,(e-f).toNat,atExp a f⟩

def join (l : Line) (x : ℤ) := x*2^l.shift+l.addend

theorem value (e x : ℤ) (a : Word) :
    (join (line e a) x : ℚ)*2^(line e a).e =
      (x:ℚ)*2^e + (a.signed:ℚ)*2^a.exp := by
  let f := (line e a).e
  have h : f ≤ e := by simp only [f,line]; split <;> omega
  have ha : a.mag ≠ 0 → f ≤ a.exp := by simp only [f,line]; split <;> omega
  change ((↑(x*2^(e-f).toNat+atExp a f) : ℚ)*2^f) = _
  rw [Int.cast_add,add_mul,aligned a f ha,Int.cast_mul,Int.cast_pow,Int.cast_ofNat,mul_assoc,
    ← zpow_natCast,← zpow_add₀ (by norm_num : (2:ℚ) ≠ 0),Int.toNat_of_nonneg (by omega),
    sub_add_cancel]

def affine (l : Line) (a : Interval) : Interval := ⟨join l a.lo,join l a.hi⟩

theorem lift (l : Line) {a : Interval} {x : ℤ} (h : a.has x) : (affine l a).has (join l x) :=
  ⟨add_le_add_left (mul_le_mul_of_nonneg_right h.1 (by positivity)) _,
   add_le_add_left (mul_le_mul_of_nonneg_right h.2 (by positivity)) _⟩

inductive Formula | ordinary | reduced
  deriving Repr, DecidableEq

structure Cut where
  tile : ℕ
  skip : ℕ
  formula : Formula
  deriving Repr

structure Task where
  z : View.Point
  d : View.Point
  re : Line
  im : Line
  slopeRe : Line
  slopeIm : Line

def prepare (z d c : Pair) (one : Word) : Task :=
  let ez := base z.x z.y
  let ed := base d.x d.y
  ⟨align z,align d,line (ez+ez) c.x,line (ez+ez) c.y,line (ez+ed) one,
    line (ez+ed) NativeWord.zero⟩

def square (z : View.Point) : View.Point :=
  ⟨z.x*z.x-z.y*z.y,2*z.x*z.y⟩

def slope (z d : View.Point) : View.Point :=
  ⟨2*(z.x*d.x-z.y*d.y),2*(z.x*d.y+z.y*d.x)⟩

def squareBox (c : Cut) (z : View.Point) : ReducedProduct.Window :=
  let mul := band c.tile c.skip
  let x := match c.formula with
    | .ordinary => minus (mul z.x z.x) (mul z.y z.y)
    | .reduced => mul (z.x+z.y) (z.x-z.y)
  ⟨x,twice (mul z.x z.y)⟩

def rawSlope (c : Cut) (z d : View.Point) : ReducedProduct.Window :=
  let mul := band c.tile c.skip
  let p := mul z.x d.x
  let q := mul z.y d.y
  let y := match c.formula with
    | .ordinary => plus (mul z.x d.y) (mul z.y d.x)
    | .reduced => minus (minus (mul (z.x+z.y) (d.x+d.y)) p) q
  ⟨twice (minus p q),twice y⟩

-- When both cross products vanish structurally, the Gauss identity
-- subtracts dependent quantities. Replacing a repeated product by two
-- independent intervals can make exact zero uncertifiable at any width.
def axis (z d : View.Point) :=
  (z.x == 0 || d.y == 0) && (z.y == 0 || d.x == 0)

def slopeBox (c : Cut) (z d : View.Point) : ReducedProduct.Window :=
  let p := rawSlope c z d
  ⟨p.re, if axis z d then ⟨0,0⟩ else p.im⟩

theorem structural (z d : View.Point) (h : axis z d = true) : (slope z d).y = 0 := by
  simp only [axis,Bool.and_eq_true,Bool.or_eq_true,beq_iff_eq] at h
  simp [slope,mul_eq_zero.mpr h.1,mul_eq_zero.mpr h.2]

theorem dependence (a : Interval) (wide : a.lo < a.hi) :
    (twice (minus a a)).lo < 0 ∧ 0 < (twice (minus a a)).hi := by
  simp only [twice,minus]
  omega

def inside (a : ReducedProduct.Window) (v : View.Point) := a.re.has v.x ∧ a.im.has v.y

theorem z_bounds (c : Cut) (z : View.Point) : inside (squareBox c z) (square z) := by
  simp only [inside,squareBox,square]
  constructor
  · cases c.formula with
    | ordinary => exact sub_ok (fits ..) (fits ..)
    | reduced =>
      rw [show z.x*z.x-z.y*z.y = (z.x+z.y)*(z.x-z.y) by ring]
      exact fits ..
  · rw [mul_assoc]; exact twice_ok (fits ..)

theorem gauss_bounds (c : Cut) (z d : View.Point) : inside (rawSlope c z d) (slope z d) := by
  simp only [inside,rawSlope,slope]
  refine ⟨twice_ok (sub_ok (fits ..) (fits ..)),?_⟩
  cases c.formula with
  | ordinary => exact twice_ok (add_ok (fits ..) (fits ..))
  | reduced =>
    rw [show z.x*d.y+z.y*d.x = (z.x+z.y)*(d.x+d.y)-z.x*d.x-z.y*d.y by ring]
    exact twice_ok (sub_ok (sub_ok (fits ..) (fits ..)) (fits ..))

theorem d_bounds (c : Cut) (z d : View.Point) : inside (slopeBox c z d) (slope z d) := by
  have h := gauss_bounds c z d
  refine ⟨h.1,?_⟩
  simp only [slopeBox]
  split
  · simp [Interval.has,structural z d ‹_›]
  · exact h.2

end FractalSharkProofs.ReferenceOrbit.GPU.Research.AlignedHigh
