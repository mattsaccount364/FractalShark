module

public import FractalSharkProofs.ReferenceOrbit.NewtonHierarchicalPath
public import FractalSharkProofs.ReferenceOrbit.NewtonHybridSolve
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-! From a path with independent derivative errors to a rounded Newton
or Halley proposal. The guarded publication scan remains independent. -/

@[expose] public section

namespace FractalSharkProofs.ReferenceOrbit.NewtonHierarchicalCorrection
noncomputable section

open FeatureEndpoint NewtonHybridJet NewtonHybridNorm NewtonHybridTrace
open NewtonHybridCorrection NewtonHybridShift NewtonHybridSolve
open NewtonHierarchicalTransport NewtonHierarchicalPath

variable {a c b root : ℂ} {R margin deficit : ℝ} {m : Method}
  {x : Jet} {e : Radii} {p start d l : ℕ}

/-- The mantissa of a nonzero lower component is at least one.
Spending half its leading power leaves at least that half. -/
theorem divisor (head : 2*margin ≤ ‖a‖) (err : ‖a-b‖ < margin) :
    margin < ‖b‖ := by
  have t := norm_sub_norm_le a b
  linarith

/-- Even if the proposal uses a poor curvature approximation, the
small-ratio gate leaves a quantitative denominator margin. -/
theorem halley_margin (slope : margin ≤ ‖x.d‖) (pos : 0 ≤ margin)
    (gate : ‖x.z‖*‖x.q‖ < margin^2/64) :
    127/64*margin^2 < ‖denominator x‖ := by
  have power := pow_le_pow_left₀ pos slope 2
  exact lt_of_lt_of_le (by linarith only [gate,power]) (lower x)

def numerator (x : Jet) : Method → ℂ
  | .newton => x.z
  | .halley => 2*x.z*x.d

/-- An a posteriori certificate for the update actually stored, including
the final rounding against c. The native disk operations supply bounds
for every jet in the incoming box. -/
structure Delivered (m : Method) (c b : ℂ) (x : Jet) (e : Radii) (tolerance : ℝ) where
  lower : ℝ
  positive : 0 < lower
  step : ℂ
  residual : ℝ
  separated : ∀ y, e.Holds x y → lower ≤ ‖m.divisor y‖
  bounded : ∀ y, e.Holds x y → ‖numerator y m - m.divisor y * step‖ ≤ residual
  rounded : ‖(c-b)-step‖ + residual/lower ≤ tolerance

theorem Delivered.sound (proposal : Delivered m c b x e deficit)
    (path : Path c start p d l x e) :
    m.divisor (exactJet c p) ≠ 0 ∧
    ‖(c-b)-numerator (exactJet c p) m/m.divisor (exactJet c p)‖ ≤ deficit := by
  have sep := proposal.separated _ path.sound
  have loss := proposal.bounded _ path.sound
  exact ⟨(quotient proposal.positive sep loss).1,stored proposal.positive sep loss proposal.rounded⟩

/-- The implementation may use the absolute target or a smaller power
than the observed step. The second case retains sixteen relative bits. -/
theorem allowance {unit relative tolerance : ℝ} (w : Delivered m c b x e tolerance)
    (path : Path c start p d l x e) (size : relative ≤ ‖w.step‖)
    (bound : tolerance ≤ max unit (relative/65536)) :
    ‖(c-b)-numerator (exactJet c p) m/m.divisor (exactJet c p)‖ ≤
      max unit (‖w.step‖/65536) :=
  (w.sound path).2.trans (bound.trans (max_le_max le_rfl (by gcongr)))

/-- At any later scale, a hierarchical endpoint can act as the initial
mark of the existing derivative-aware convergence and isolation proofs.
This does not charge a second traversal of the prefix. -/
theorem bridge (w : Path c start p d l x e) (pos : 0 < p) (hr : 0 ≤ R) :
    Walk R c p [⟨c,p,x,e.weight R⟩] p x (e.weight R) 0 0 := by
  refine .beginAt ?_ (.inr ⟨pos, List.mem_cons_self⟩)
  intro mark member
  obtain rfl := List.mem_singleton.mp member
  exact w.sound.weighted hr

/-- Sufficient extra conditions for the previous convergence theorem.
A step allowed by the runtime forecast alone does not provide a root
in the search disk. -/
def refinement (w : Path c start p d l x e) (pos : 0 < p) (hr : 0 ≤ R)
    {B : ℕ → ℝ} (tail : Tail c R B p) (positive : 0 < margin)
    (sep : margin ≤ ‖m.divisor x‖)
    (ok : ‖m.defect x (c-b)‖ + m.allowance x R (e.weight R + B p*R^3) ≤ deficit * margin) :
    Step p m c b R deficit where
  book := [⟨c,p,x,e.weight R⟩]
  start := p
  direct := 0
  skipped := 0
  x := x
  error := e.weight R
  path := bridge w pos hr
  B := B
  tail := tail
  margin := margin
  positive := positive
  safe := sep
  check := ok

theorem advance (w : Path c start p d l x e) (pos : 0 < p)
    {B : ℕ → ℝ} (tail : Tail c R B p) (positive : 0 < margin)
    (sep : margin ≤ ‖m.divisor x‖)
    (ok : ‖m.defect x (c-b)‖ + m.allowance x R (e.weight R + B p*R^3) ≤ deficit * margin)
    (zeroAt : orbit root p = 0) (inside : ‖c-root‖ ≤ R) : ‖b-root‖ ≤ deficit :=
  (refinement w pos ((norm_nonneg _).trans inside) tail positive sep ok).advance zeroAt inside

end
end FractalSharkProofs.ReferenceOrbit.NewtonHierarchicalCorrection
