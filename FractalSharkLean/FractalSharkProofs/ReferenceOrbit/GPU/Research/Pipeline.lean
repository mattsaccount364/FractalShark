module
public import FractalSharkProofs.ReferenceOrbit.GPU.Research.Witness
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-! Solver-specific exact arithmetic. A candidate must account for *all*
four outputs, including the 2zd products and the signed low remainder. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.GPU.Research.Pipeline
open Alternatives ResidueTree FusedCarry ParallelCarry Spectral Products

def fits (t : Bank) (z : Pair) := 2*|z.x| < capacity t ∧ 2*|z.y| < capacity t
def reducePair (s : ℤ) (z : Pair) := Pair.mk (z.x.tdiv s) (z.y.tdiv s)

def decodePair (t : Bank) (s : ℤ) (f : ℤ → Pair) :=
  let lift := fun g => signed (capacity t) (reconstruct g t)
  reducePair s ⟨lift (fun p => (f p).x),lift (fun p => (f p).y)⟩

def step (t : Bank) (s : ℤ) (c z d : Pair) :=
  (decodePair t s (fun p => residue p (raw (s%p) (residue p c) (residue p z))),
   decodePair t s (fun p => residue p (tangent (s%p) (residue p z) (residue p d))))

theorem decode (t : Bank) (s : ℤ) (v : Pair) (ok : valid t) (h : fits t v) :
    decodePair t s (fun p => residue p v) = reducePair s v := by
  unfold decodePair
  dsimp only [residue]
  rw [(correct t v.x _ (fun _ => rfl) ok).2,(correct t v.y _ (fun _ => rfl) ok).2,
    sign _ _ h.1,sign _ _ h.2]

theorem both (t : Bank) (s : ℤ) (c z d : Pair) (ok : valid t)
    (o : fits t (raw s c z)) (a : fits t (tangent s z d)) :
    step t s c z d = (reducePair s (raw s c z),reducePair s (tangent s z d)) := by
  simp only [step,residue_orbit,residue_derivative,decode t s _ ok o,decode t s _ ok a]

-- An odd bank cannot in general be shifted in place. Charge evaluation
-- of the signed remainder at every step even when the z path is shared.
theorem derivativeRange (t : Bank) (s : ℤ) (z d : Pair)
    (room : 2*(z.x^2+z.y^2+d.x^2+d.y^2+s^2) < capacity t) : fits t (tangent s z d) := by
  have r : |2*(z.x*d.x-z.y*d.y)+s*s| ≤ z.x^2+z.y^2+d.x^2+d.y^2+s^2 := by
    rw [abs_le]
    constructor <;> nlinarith [sq_nonneg (z.x-d.x),sq_nonneg (z.x+d.x),
      sq_nonneg (z.y-d.y),sq_nonneg (z.y+d.y),sq_nonneg s]
  have i : |2*(z.x*d.y+z.y*d.x)| ≤ z.x^2+z.y^2+d.x^2+d.y^2+s^2 := by
    rw [abs_le]
    constructor <;> nlinarith [sq_nonneg (z.x-d.y),sq_nonneg (z.x+d.y),
      sq_nonneg (z.y-d.x),sq_nonneg (z.y+d.x),sq_nonneg s]
  simp only [fits,tangent]
  omega

-- Twice the sum/difference of two real products. The derivative's
-- constant 1 is injected linearly after inverse scaling.
def slope (a b c d : List ℤ) (sgn : ℤ) :=
  (addLimbs (convolution a c) ((convolution b d).map (sgn*·))).map ((2:ℤ)*·)

theorem slopeBound {a b c d : List ℤ} {u n : ℕ} {sgn : ℤ}
    (ha : Bounded a u) (hb : Bounded b u) (hc : Bounded c u) (hd : Bounded d u)
    (la : a.length ≤ n) (lb : b.length ≤ n) (one : sgn.natAbs = 1) :
    Bounded (slope a b c d sgn) (4*n*u^2) := by
  have x := Nat.mul_le_mul_right (u*u) la
  have y := Nat.mul_le_mul_right (u*u) lb
  refine (((ha.product hc).add ((hb.product hd).scale sgn)).scale 2).weaken ?_
  rw [one,sq,Nat.mul_assoc 4]
  norm_num
  omega

-- The signed lift and carry proofs take a product envelope. Double its
-- storage argument for derivative streams. The transform still has 2n
-- slots and each of its two operands is padded independently to n.
theorem envelope (n w : ℕ) : Production.bound (2*n) w = 4*n*(2^w-1)^2 := by
  unfold Production.bound
  ring

theorem bands :
    Production.candidate (2*16384) = some 23 ∧ Production.span 23 11776 0 = 16384 ∧
    Production.span 23 11776 1 = 16385 ∧ Production.candidate (2*524288) = some 21 := by
  decide +kernel

-- Integer images of the high half may be reconstructed by a modular
-- check even when many possible integers round to the same estimate.
-- The distance bound also covers intervals crossing zero.
theorem rescue (x y lo hi m : ℤ) (hx : lo ≤ x ∧ x ≤ hi) (hy : lo ≤ y ∧ y ≤ hi)
    (span : hi-lo < m) (same : x%m = y%m) : x = y := by
  apply Recovery.modular _ _ _ same
  rw [abs_lt]
  omega

-- If the high-product path returns an exact normalized value or replays
-- the original operands, convergence and escape tests see the same states.
def repair {α : Type} (full : α → α) (head : α → Option α) (x : α) :=
  (head x).getD (full x)

theorem iterate {α : Type} (full : α → α) (head : α → Option α)
    (ok : ∀ x y, head x = some y → y = full x) (seed : α) (n : ℕ) :
    (repair full head)^[n] seed = full^[n] seed := by
  have same : repair full head = full := by
    funext x
    unfold repair
    cases h : head x with
    | none => rfl
    | some y => exact ok x y h
  rw [same]

-- A non-overlapping fallback consumes the full baseline plus another
-- publication. Failure rates may be arbitrarily clustered.
theorem robust (steps attempts head check full retry : ℕ)
    (ok : steps*(head+check)+attempts*(full+retry) < steps*full) :
    attempts < steps ∧ head+check < full := by
  have h := (Control.retry steps full (head+check) attempts (full+retry)).mp ok
  refine ⟨?_,h.1⟩
  by_contra! bad
  have := Nat.mul_le_mul bad (show full-(head+check) ≤ full+retry by omega)
  omega

end FractalSharkProofs.ReferenceOrbit.GPU.Research.Pipeline
