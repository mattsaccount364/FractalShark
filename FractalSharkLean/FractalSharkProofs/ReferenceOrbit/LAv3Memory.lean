module

public import FractalSharkProofs.ReferenceOrbit.LAv3Adaptive
public import FractalSharkProofs.ReferenceOrbit.LAv2Displacement
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

@[expose] public section

namespace FractalSharkProofs.ReferenceOrbit.LAv3
open LAv2Handoff
noncomputable section

namespace Memory

/-- A fused row drops exactly one junction square relative to two
ideal commits. The right coefficient transports it to the endpoint. -/
theorem junction (l r : Coefficients) (z t q : ℂ) :
    r.evaluate (prepare z (l.evaluate t q)) q -
      (l.composite z r).evaluate t q = (l.evaluate t q)^2*r.zCoeff := by
  unfold Coefficients.evaluate Coefficients.composite prepare
  ring

/-- Transfer a sequential endpoint guarantee to a rounded fused
commit. The two residuals must include all coefficient and delivery
errors relative to the ideal formulas at this same input. -/
theorem fusion (l r : Coefficients) (z t q seq fused target : ℂ) (a b e : ℝ)
    (left : ‖seq-r.evaluate (prepare z (l.evaluate t q)) q‖ ≤ a)
    (right : ‖fused-(l.composite z r).evaluate t q‖ ≤ b)
    (entry : ‖seq-target‖ ≤ e) :
    ‖fused-target‖ ≤ e+a+‖l.evaluate t q‖^2*‖r.zCoeff‖+b := by
  have mid := congrArg Norm.norm (junction l r z t q)
  rw [Complex.norm_mul,Complex.norm_pow] at mid
  rw [norm_sub_rev] at left mid
  have tri (x y z : ℂ) : ‖x-z‖ ≤ ‖x-y‖+‖y-z‖ := by
    simpa using norm_add_le (x-y) (y-z)
  have h := tri fused ((l.composite z r).evaluate t q) target
  have k := tri ((l.composite z r).evaluate t q)
    (r.evaluate (prepare z (l.evaluate t q)) q) target
  have j := tri (r.evaluate (prepare z (l.evaluate t q)) q) seq target
  linarith only [h,k,j,entry,left,right,mid]

/-- Shared integer prices, measured per warp. Count a nonempty access
even for a single byte. Extra sectors exclude the first per group. -/
def cost (localWork groups sectors deps : ℕ) : ℕ :=
  localWork + 16*groups + 4*(sectors-groups) + 8*deps

theorem extra_lookup (a g s d : ℕ) :
    cost a (g+1) (s+1) d = cost a g s d + 16 := by
  unfold cost
  omega

/-- If all four counters grow, no nonnegative choice of prices can
rescue the second traversal. The sector price here is incremental. -/
theorem dominance {a g s d a' g' s' d' : ℕ}
    (ha : a ≤ a') (hg : g ≤ g') (hs : s-g ≤ s'-g') (hd : d ≤ d')
    (localPrice groupPrice sectorPrice depPrice : ℕ) :
    localPrice*a + groupPrice*g + sectorPrice*(s-g) + depPrice*d ≤
      localPrice*a' + groupPrice*g' + sectorPrice*(s'-g') + depPrice*d' :=
  Nat.add_le_add (Nat.add_le_add
    (Nat.add_le_add (Nat.mul_le_mul_left _ ha) (Nat.mul_le_mul_left _ hg))
    (Nat.mul_le_mul_left _ hs)) (Nat.mul_le_mul_left _ hd)

/-- Exact break-even condition including the scalar recovery path.
Integer differences allow unfavorable successes or favorable failures. -/
theorem break_even (hits rejects separate merged fallback : ℤ) :
    hits*merged + rejects*fallback < (hits+rejects)*separate ↔
      rejects*(fallback-separate) < hits*(separate-merged) := by
  constructor <;> intro h <;> linarith

/-- Minimize a fixed additive per-cut predictor within one parent.
A choice of width w ends at cut n. Singles always remain available. -/
def best (price : ℕ → ℕ → ℕ) : ℕ → ℕ
  | 0 => 0
  | 1 => price 1 1
  | 2 => min (price 2 1 + best price 1) (price 2 2)
  | 3 => min (price 3 1 + best price 2) (price 3 2 + best price 1)
  | n+4 => min (price (n+4) 1 + best price (n+3))
      (min (price (n+4) 2 + best price (n+2)) (price (n+4) 4 + best price n))

inductive Plan (p : ℕ → ℕ → ℕ) : ℕ → ℕ → Prop
  | empty : Plan p 0 0
  | add {n c w} : Plan p n c → (w = 1 ∨ w = 2 ∨ w = 4) →
      Plan p (n+w) (p (n+w) w + c)

theorem optimal {p : ℕ → ℕ → ℕ} {n c : ℕ} (h : Plan p n c) : best p n ≤ c := by
  induction h with
  | empty => simp [best]
  | @add n c w _ hw ih =>
    rcases hw with rfl | rfl | rfl
    · match n with
      | 0 => simp [best] at *
      | 1 => rw [best]; exact min_le_of_left_le (Nat.add_le_add_left ih _)
      | 2 => rw [best]; exact min_le_of_left_le (Nat.add_le_add_left ih _)
      | k+3 => rw [best]; exact min_le_of_left_le (Nat.add_le_add_left ih _)
    · match n with
      | 0 => rw [best]; exact min_le_of_right_le (Nat.le_add_right _ _)
      | 1 => rw [best]; exact min_le_of_right_le (Nat.add_le_add_left ih _)
      | k+2 => rw [best]; exact min_le_of_right_le (min_le_of_left_le (Nat.add_le_add_left ih _))
    · rw [best]
      exact min_le_of_right_le (min_le_of_right_le (Nat.add_le_add_left ih _))

private theorem cheaper {p : ℕ → ℕ → ℕ} {n a b : ℕ} (ha : Plan p n a)
    (hb : Plan p n b) : Plan p n (min a b) := by
  rcases le_total a b with h | h
  · rwa [min_eq_left h]
  · rwa [min_eq_right h]

theorem attained (p : ℕ → ℕ → ℕ) : ∀ n, Plan p n (best p n)
  | 0 => Plan.empty
  | 1 => by simpa [best] using (Plan.empty (p := p)).add (w := 1) (by decide)
  | 2 => by
    rw [best]
    exact cheaper ((attained p 1).add (w := 1) (by decide))
      (by simpa using (Plan.empty (p := p)).add (w := 2) (by decide))
  | 3 => by
    rw [best]
    exact cheaper ((attained p 2).add (w := 1) (by decide))
      ((attained p 1).add (w := 2) (by decide))
  | n+4 => by
    rw [best]
    exact cheaper ((attained p (n+3)).add (w := 1) (by decide))
      (cheaper ((attained p (n+2)).add (w := 2) (by decide))
        ((attained p n).add (w := 4) (by decide)))

end Memory

end
end FractalSharkProofs.ReferenceOrbit.LAv3
