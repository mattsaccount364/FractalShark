module

public import FractalSharkProofs.ReferenceOrbit.GPU.Streams
public import FractalSharkProofs.ReferenceOrbit.GPU.Refinement
import Mathlib.Tactic.Ring
import Mathlib.Tactic.NormNum

/-! Decode the aligned components AFTER the inverse transform and final carry.
The parameter is a linear term, not a digit stream in the spectral center. -/

@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.GPU.Iteration
open FusedCarry Spectral
open FeatureEndpoint (Jet)
noncomputable section

structure Linear where
  limbs : List ℤ
  exponent : ℤ

def Linear.real (a : Linear) : ℝ := value a.limbs * (2:ℝ)^a.exponent

def zero : Linear := ⟨[], 0⟩
def one : Linear := ⟨[1], 0⟩

/-- Bit placement of a multi-limb signed linear addend. -/
def align (offset : ℕ) : List ℤ → List ℤ
  | [] => []
  | x :: xs => addLimbs (place offset x) (align (offset+32) xs)

theorem align_value (offset : ℕ) (xs : List ℤ) :
    value (align offset xs) = value xs * 2^offset := by
  induction xs generalizing offset with
  | nil => simp [align, value]
  | cons x xs ih =>
    rw [align, value_add, place_value, ih, value, pow_add]
    unfold base
    ring

/-- The product and the addend may have quite different binary points. -/
def gather {s u : ℕ} (out : Output s u) (p : ℤ) (a : Linear) : ℝ :=
  let e := min p a.exponent
  let v := finish s out.words.length out.bins (p-e).toNat (align (a.exponent-e).toNat a.limbs)
  (v:ℝ) * 2^e

theorem shift_cancel {p e : ℤ} (h : e ≤ p) :
    (2:ℝ)^(p-e).toNat * 2^e = 2^p := by
  rw [← zpow_natCast, ← zpow_add₀ (by norm_num : (2:ℝ) ≠ 0),
    Int.toNat_of_nonneg (sub_nonneg.mpr h), sub_add_cancel]

theorem gather_eq {s u : ℕ} (out : Output s u) (p : ℤ) (a : Linear)
    (lo : 1 ≤ s) (hi : s ≤ 25) (hu : u ≤ 12*2^s*65535^2) :
    gather out p a = (polynomial out.words : ℝ) * 2^p + a.real := by
  unfold gather
  dsimp only
  rw [finish_exact _ lo hi hu, align_value, Int.cast_add, Int.cast_mul, Int.cast_mul,
    Int.cast_pow, Int.cast_pow, Int.cast_ofNat, add_mul, mul_assoc, mul_assoc,
    shift_cancel (min_le_left _ _), shift_cancel (min_le_right _ _)]
  rfl

/-- Aligned inputs for a single job. Inputs in each complex pair have
the same radix point. State and derivative can have different widths. -/
structure Frame (s m n : ℕ) where
  x : Input s m
  y : Input s m
  dx : Input s n
  dy : Input s n
  e : ℤ
  de : ℤ
  q : ℂ
  cx : Linear
  cy : Linear
  lo : 1 ≤ s
  hi : s ≤ 25
  zz : m + (m-1) ≤ 2^s
  zd : m + (n-1) ≤ 2^s

variable {s m n : ℕ} (f : Frame s m n)

def Frame.c : ℂ := ⟨f.cx.real, f.cy.real⟩
def Frame.before : Jet :=
  ⟨⟨polynomial f.x.words * (2:ℝ)^f.e, polynomial f.y.words * (2:ℝ)^f.e⟩,
   ⟨polynomial f.dx.words * (2:ℝ)^f.de, polynomial f.dy.words * (2:ℝ)^f.de⟩, f.q⟩

/-- The sum and difference are pointwise sums of the already transformed
inputs. The XY product is doubled in the field before the inverse. -/
def Frame.twoWay : ℂ :=
  let re := (f.x.add f.y).mul (f.x.add f.y.neg) f.zz
  let im := (f.x.mul f.y f.zz).twice
  ⟨gather re (f.e + f.e) f.cx, gather im (f.e + f.e) f.cy⟩

def Frame.derivative : ℂ :=
  let p := f.x.mul f.dx f.zd
  let q := f.y.mul f.dy f.zd
  let r := (f.x.add f.y).mul (f.dx.add f.dy) f.zd
  ⟨gather (p.add q.neg).twice (f.e + f.de) one,
   gather ((r.add p.neg).add q.neg).twice (f.e + f.de) zero⟩

def Frame.fourWay : Jet :=
  ⟨f.twoWay, f.derivative, Refinement.secondComponents (· + ·) (· - ·) (· * ·) id f.before⟩

theorem two_way : f.twoWay = fusedOrbit f.c f.before.z := by
  apply Complex.ext
  · dsimp only [Frame.twoWay, fusedOrbit, Frame.c, Frame.before]
    rw [gather_eq _ _ _ f.lo f.hi (by omega), zpow_add₀ (by norm_num : (2:ℝ) ≠ 0)]
    simp only [Stream.mul, Stream.add, Stream.neg, convolution_value, polynomial_add,
      polynomial_scale, Int.cast_add, Int.cast_mul, Int.cast_neg, Int.cast_one]
    ring
  · dsimp only [Frame.twoWay, fusedOrbit, Frame.c, Frame.before]
    rw [gather_eq _ _ _ f.lo f.hi (by omega), zpow_add₀ (by norm_num : (2:ℝ) ≠ 0)]
    simp only [Stream.twice, Stream.mul, Stream.add, polynomial_add, convolution_value,
      Int.cast_add, Int.cast_mul]
    ring

set_option maxHeartbeats 800000 in
theorem three_products : f.derivative = fusedDerivative f.before.z f.before.d := by
  apply Complex.ext <;>
    dsimp only [Frame.derivative, fusedDerivative, Frame.before] <;>
    rw [gather_eq _ _ _ f.lo f.hi (by omega), zpow_add₀ (by norm_num : (2:ℝ) ≠ 0)] <;>
    simp only [Stream.twice, Stream.mul, Stream.add, Stream.neg, polynomial_add, convolution_value,
      polynomial_scale, Int.cast_add, Int.cast_mul, Int.cast_neg, Int.cast_one, Linear.real, one,
      zero, value, Int.cast_zero, mul_zero, add_zero, zpow_zero] <;> ring

/-- Full iteration with exact final stores. No product, carry result or
next orbit value appears among the premises. -/
theorem four_way : f.fourWay = f.before.step f.c := by
  unfold Frame.fourWay
  rw [two_way, three_products, fusedOrbit_eq, fusedDerivative_eq, Refinement.second_components_exact]
  rfl

end
end FractalSharkProofs.ReferenceOrbit.GPU.Iteration
