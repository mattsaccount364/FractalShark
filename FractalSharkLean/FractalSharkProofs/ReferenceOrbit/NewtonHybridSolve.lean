module

public import FractalSharkProofs.ReferenceOrbit.NewtonHybridIsolation
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.GCongr
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-! Chaining checked corrections without assuming a convergence
order for a proposed solver. The mode, endpoint schedule and precision may
change on every attempt. Only the residual actually delivered at the next
stored coordinate counts. All estimates refer to one and the same root. -/

@[expose] public section

namespace FractalSharkProofs.ReferenceOrbit.NewtonHybridSolve
noncomputable section

open FeatureEndpoint NewtonHybridJet NewtonHybridNorm NewtonHybridTrace NewtonHybridShift
open NewtonHybridCorrection NewtonHybridIsolation

inductive Method where
  | newton
  | halley

def Method.order : Method → ℕ
  | .newton => 2
  | .halley => 3

def Method.divisor (x : Jet) : Method → ℂ
  | .newton => x.d
  | .halley => denominator x

def Method.defect (x : Jet) (u : ℂ) : Method → ℂ
  | .newton => newtonDefect x u
  | .halley => halleyDefect x u

def Method.allowance (x : Jet) (R δ : ℝ) : Method → ℝ
  | .newton => first x R δ
  | .halley => second x R δ

/-- The endpoint estimate has to be checked against the specific
trial parameter. A small residual at a different parameter is useless. -/
structure Step (p : ℕ) (method : Method) (a b : ℂ) (R G : ℝ) where
  book : List Mark
  start : ℕ
  direct : ℕ
  skipped : ℕ
  x : Jet
  error : ℝ
  path : Walk R a start book p x error direct skipped
  B : ℕ → ℝ
  tail : Tail a R B p
  margin : ℝ
  positive : 0 < margin
  safe : margin ≤ ‖method.divisor x‖
  check : ‖method.defect x (a-b)‖ + method.allowance x R (error + B p*R^3) ≤ G*margin

variable {p n : ℕ} {a b root : ℂ} {m : Method} {ms : List Method} {R G ρ : ℝ}

theorem Step.advance (step : Step p m a b R G) (zeroAt : orbit root p = 0)
    (inside : ‖a-root‖ ≤ R) : ‖b-root‖ ≤ G := by
  have cost := (div_le_iff₀ step.positive).mpr step.check
  cases m with
  | newton =>
    exact (NewtonHybridCorrection.newton step.path step.tail zeroAt inside
      step.positive step.safe b).trans cost
  | halley =>
    exact (NewtonHybridCorrection.halley step.path step.tail zeroAt inside
      step.positive step.safe b).trans cost

/-- Below a fixed scale ρ, n bits of accuracy mean absolute error
bounded by ρ times 2^(-n). The gain is conditional on passing the
delivered correction test. A method name guarantees no bits by itself. -/
def radius (ρ : ℝ) (n : ℕ) : ℝ := ρ * ((2:ℝ)⁻¹)^n

def gain (ms : List Method) : ℕ := (ms.map Method.order).prod

/-- Once the contraction scale absorbs the local constant, the
quadratic or cubic bound meets the next bit target. -/
theorem sufficient {C : ℝ} (hρ : 0 ≤ ρ) (m : Method)
    (absorb : C*ρ^(m.order-1) ≤ 1) (n : ℕ) :
    C * radius ρ n ^ m.order ≤ radius ρ (n*m.order) := by
  unfold radius
  rw [mul_pow,pow_mul,← mul_assoc]
  refine mul_le_mul_of_nonneg_right ?_ (by positivity)
  cases m <;> norm_num [Method.order] at absorb ⊢ <;>
    linarith only [mul_le_mul_of_nonneg_right absorb hρ]

/-- Only accepted steps advance the requested accuracy. A fallback
from Halley to Newton appends one Newton step. -/
inductive Run (p : ℕ) (ρ : ℝ) : ℂ → ℕ → List Method → ℂ → Prop where
  | done (a : ℂ) (n : ℕ) : Run p ρ a n [] a
  | accept {a b c : ℂ} {n : ℕ} {m : Method} {ms : List Method} :
      Step p m a b (radius ρ n) (radius ρ (n*m.order)) →
      Run p ρ b (n*m.order) ms c → Run p ρ a n (m::ms) c

theorem Run.accuracy (run : Run p ρ a n ms b) (zeroAt : orbit root p = 0)
    (inside : ‖a-root‖ ≤ radius ρ n) :
    ‖b-root‖ ≤ radius ρ (n*gain ms) := by
  induction run with
  | done => simpa [gain] using inside
  | accept step _ ih =>
    have up := ih (step.advance zeroAt inside)
    simpa only [gain,List.map_cons,List.prod_cons,Nat.mul_assoc] using up

/-- End to end. The first validated disk establishes the root and
its least period. Subsequent contractions keep targeting that root
even when the arithmetic engine and solver change between steps. -/
theorem verified {book : List Mark} {start d l : ℕ} {x : Jet} {e r V : ℝ}
    {B : ℕ → ℝ} (path : Walk R a start book p x e d l) (tail : Tail a R B p)
    (hp : 0 < p) (hρ : 0 ≤ ρ) (hr : 0 < r) (room : radius ρ n+r ≤ R)
    (bound : spread x (radius ρ n) R r e (B p) ≤ V)
    (safe : V < ‖x.d‖) (move : ‖x.z‖+e ≤ (‖x.d‖-V)*radius ρ n)
    (divisors : ∀ y, ‖y-a‖ ≤ radius ρ n → ∀ j, 0 < j → j < p → j ∣ p → orbit y j ≠ 0)
    (run : Run p ρ a n ms b) :
    ∃ root, GPU.Period.LeastPeriod root p ∧ ‖a-root‖ ≤ radius ρ n ∧
      (∀ y, ‖y-a‖ ≤ radius ρ n → orbit y p = 0 → y = root) ∧
      ‖b-root‖ ≤ radius ρ (n*gain ms) := by
  have hd : 0 ≤ radius ρ n := by unfold radius; positivity
  obtain ⟨z,inside,least,unique⟩ := isolate path tail hp hd hr room bound safe move divisors
  exact ⟨z,least,inside,unique,run.accuracy least.2.1 inside⟩

end
end FractalSharkProofs.ReferenceOrbit.NewtonHybridSolve
