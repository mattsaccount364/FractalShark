module
public import FractalSharkProofs.ReferenceOrbit.GPU.Research.Renderer
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Positivity

/-! Replay a direct escape witness independently of table choice. The
old and current predicates disagree both in threshold and in strictness.
Absolute distances are in fixed-grid units unless explicitly decoded. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.GPU.Research.PixelWitness

theorem squareRaster (lo hi width i : ℚ) :
    lo-(width-(hi-lo))/2 + width/256*i =
      (lo+hi)/2+(i/256-1/2)*width ∧
    hi+(width-(hi-lo))/2 - width/256*i =
      (lo+hi)/2-(i/256-1/2)*width := by constructor <;> ring

-- A truncation per component contributes less than two units in norm,
-- with a third unit from rounding down the square root.
theorem normBounds (x y u v k : ℝ) (hx : 0 ≤ u) (hy : 0 ≤ v)
    (xu : u ≤ x) (yv : v ≤ y) (ex : x ≤ u+1) (ey : y ≤ v+1)
    (hk : 0 ≤ k) (lo : k^2 ≤ u^2+v^2) (hi : u^2+v^2 ≤ (k+1)^2) :
    k^2 ≤ x^2+y^2 ∧ x^2+y^2 ≤ (k+3)^2 := by
  have h₁ : u ≤ k+1 := by nlinarith [sq_nonneg v]
  have h₂ : v ≤ k+1 := by nlinarith [sq_nonneg u]
  constructor <;> nlinarith

theorem gridStep (z copy c k next : ℂ) (r upper : ℝ) (err : ‖z-copy‖ ≤ r)
    (top : ‖copy‖ ≤ upper) (input : ‖c-k‖ ≤ 2)
    (localErr : ‖copy^2+k-next‖ ≤ 2) :
    ‖z^2+c-next‖ ≤ (2*upper+r)*r+4 := by
  have hp : ‖z+copy‖ ≤ 2*upper+r := by
    rw [show z+copy = z-copy+(copy+copy) by ring]
    linarith [norm_add_le (z-copy) (copy+copy),norm_add_le copy copy]
  have m := mul_le_mul hp err (norm_nonneg _) ((norm_nonneg _).trans hp)
  rw [show z^2+c-next = (z+copy)*(z-copy)+(c-k)+(copy^2+k-next) by ring]
  refine (norm_add_le _ _).trans ?_
  have n := norm_add_le ((z+copy)*(z-copy)) (c-k)
  rw [norm_mul] at n
  linarith

-- In grid units the nonlinear term has a denominator equal to the
-- grid scale. Rounding down then adding five covers that and four
-- units of local error.
theorem inflate (u r scale : ℕ) (pos : 0 < scale) :
    (2*u+r)*r + 4*scale ≤ ((2*u+r)*r/scale+5)*scale := by
  have h := Nat.mod_add_div ((2*u+r)*r) scale
  have hm := Nat.mod_lt ((2*u+r)*r) pos
  rw [add_mul (_ / _) 5 scale,mul_comm (_ / _)]
  omega

theorem boundary (z copy : ℂ) (e t : ℝ) (err : ‖z-copy‖ ≤ e) :
    (‖copy‖ + e < t → ‖z‖ < t) ∧ (t+e ≤ ‖copy‖ → t ≤ ‖z‖) := by
  have h := norm_sub_norm_le z copy
  have j := norm_sub_norm_le copy z
  rw [norm_sub_rev] at j
  constructor <;> intro <;> linarith

-- Equality belongs to the first rejected candidate, including at index zero.
theorem earliest (z copy : ℕ → ℂ) (e : ℕ → ℝ) (k : ℕ) (t : ℝ)
    (err : ∀ i ≤ k, ‖z i-copy i‖ ≤ e i)
    (before : ∀ i < k, ‖copy i‖ + e i < t) (after : t+e k ≤ ‖copy k‖) :
    (∀ i < k, ‖z i‖ < t) ∧ t ≤ ‖z k‖ :=
  ⟨fun i h => (boundary _ _ _ t (err i h.le)).1 (before i h),
    (boundary _ _ _ t (err k le_rfl)).2 after⟩

-- An identical pixel across traversal variants may still be wrong.
-- A shared error survives every downstream equivalence proof.
theorem commonError {A : Type} (reference a b : A) (identical : a = b)
    (wrong : reference ≠ a) : reference ≠ b := identical ▸ wrong

theorem rebase (z δ z' δ' c x : ℂ) :
    (z'+δ')^2+c-x = (z+δ)^2+c-x +
      ((z'+δ')-(z+δ))*((z'+δ')+(z+δ)) := by ring

end FractalSharkProofs.ReferenceOrbit.GPU.Research.PixelWitness
