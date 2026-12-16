module

public import FractalSharkProofs.ReferenceOrbit.GPU.Research.CorrectingScan
import Mathlib.Data.Rat.Floor
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring

/-! The independent final update uses signed floor division on the entire
numerator. A subsequent copy into MPIR storage truncates magnitude. The two
operations have different behavior on a negative nonintegral quotient. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.GPU.Research.DivisionGrid
open PrecisionEstimate FractalSharkProofs.DirectPrecision.ReturnMap
open IntegerScan (G Pair read pair)

def denominator (d : Pair) := d.x*d.x + d.y*d.y
def dot (z d : Pair) := z.x*d.x + z.y*d.y
def cross (z d : Pair) := z.y*d.x - z.x*d.y

-- Integer units are 2^(-g.fractionBits). Dividing the step before
-- subtracting it loses a unit except when the division is exact.
def component (g : G) (a n : ℤ) (D : ℕ) : ℤ :=
  (a*D - n*IntegerScan.unit g) / D

theorem component_eq (g : G) (a n : ℤ) (D : ℕ) (hd : 0 < D) :
    read g (component g a n D) = g.down (read g a - (n:ℚ)/D) := by
  have h := g.scale_pos.ne'
  have den : (D:ℚ) ≠ 0 := by positivity
  have eq : (read g a - (n:ℚ)/D)*g.scale =
      ((↑(a*D - n*IntegerScan.unit g) : ℚ)/D) := by
    push_cast
    rw [IntegerScan.scale, IntegerScan.read]
    field_simp
  rw [Grid.down, eq, Rat.floor_intCast_div_natCast]
  rfl

def correct (g : G) (a z d : Pair) : Option Pair :=
  let D := (denominator d).toNat
  if 0 < D then some ⟨component g a.x (dot z d) D, component g a.y (cross z d) D⟩
  else none

theorem scale (g : G) (d : Pair) :
    normSq (pair g d) = ((denominator d).toNat : ℚ) / g.scale^2 := by
  have hd : 0 ≤ denominator d := add_nonneg (mul_self_nonneg _) (mul_self_nonneg _)
  rw [← Int.cast_natCast, Int.toNat_of_nonneg hd]
  simp only [normSq,pair,IntegerScan.read,denominator,Int.cast_add,Int.cast_mul]
  ring

theorem signed (g : G) (a z d : Pair) :
    (correct g a z d).map (pair g) =
      CorrectingScan.proposal g (pair g a) (pair g z) (pair g d) := by
  have h := g.scale_pos.ne'
  let D := (denominator d).toNat
  simp only [correct, CorrectingScan.proposal, scale]
  by_cases pos : 0 < D
  · have dn : (D:ℚ) ≠ 0 := by positivity
    have nz : (D:ℚ)/g.scale^2 ≠ 0 := div_ne_zero dn (pow_ne_zero 2 h)
    have quot : CorrectingScan.ratio (pair g z) (pair g d) =
        (⟨(dot z d : ℚ)/D, (cross z d : ℚ)/D⟩ : Parameter) := by
      unfold CorrectingScan.ratio
      rw [scale]
      simp only [dot,cross,pair,IntegerScan.read,Int.cast_add,Int.cast_mul,Int.cast_sub]
      change (⟨_ / ((D:ℚ)/g.scale^2), _ / ((D:ℚ)/g.scale^2)⟩ : Parameter) = _
      congr 1 <;> field_simp
    rw [ite_eq_left pos, ite_eq_right nz, quot, Option.map_some]
    simp only [pair,Grid.quantize,sub,component_eq _ _ _ _ pos,D]
  · have zero : (denominator d).toNat = 0 := Nat.eq_zero_of_not_pos pos
    simp [zero]

-- drop is a count of low bits, computed separately for each component.
-- Pass zero if the copy was exact. An actual readback is checked below
-- independently of any assumptions about the number of spare MPIR words.
def trim (x : ℤ) (drop : ℕ) : ℤ :=
  let u : ℤ := 2^drop
  if x < 0 then -((-x)/u*u) else x/u*u

theorem loss (x : ℤ) (drop : ℕ) : |x - trim x drop| < 2^drop := by
  have p : (0:ℤ) < 2^drop := by positivity
  have bound (n : ℤ) : |n-n/2^drop*2^drop| < 2^drop := by
    rw [mul_comm (n / _), ← Int.emod_def, abs_of_nonneg (Int.emod_nonneg _ p.ne')]
    exact Int.emod_lt_of_pos _ p
  unfold trim
  dsimp only
  split
  · rw [← abs_neg,neg_sub,neg_sub_comm]
    exact bound (-x)
  · exact bound x

theorem stable (x : ℤ) (drop : ℕ) : trim (trim x drop) drop = trim x drop := by
  have p : (0:ℤ) < 2^drop := by positivity
  have h (v : ℤ) : trim (v*2^drop) drop = v*2^drop := by
    simp only [trim, ← neg_mul, Int.mul_ediv_cancel _ p.ne', neg_neg, ite_self]
  have rep : ∃ v, trim x drop = v*2^drop := by
    unfold trim
    dsimp only
    split
    · exact ⟨_, (neg_mul _ _).symm⟩
    · exact ⟨_, rfl⟩
  obtain ⟨v,rep⟩ := rep
  rw [rep,h]

-- Choose the last whole word that the endpoint copy can retain.
-- g must be limb aligned for this particular storage simulation.
def discard (x : ℤ) (limb retained : ℕ) : ℕ :=
  ((x.natAbs.log2 / limb + 1) - retained)*limb

def store (x : Pair) (limb retained : ℕ) : Pair :=
  ⟨trim x.x (discard x.x limb retained), trim x.y (discard x.y limb retained)⟩

end FractalSharkProofs.ReferenceOrbit.GPU.Research.DivisionGrid
