module
public import FractalSharkProofs.ReferenceOrbit.GPU.Research.PackedState
public import FractalSharkProofs.ReferenceOrbit.GPU.Research.Correction
import Mathlib.Tactic.Ring

/-! Join the individual checks at the interfaces used by a caller. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.GPU.Research.FrontierBridge
open PackedState OperandPlan

-- x and y are the raw magnitudes before exponent alignment. An absent
-- component must have zero magnitude. The offset and c terms are given
-- in the common integer output grid used by the publication theorem.
theorem fromTrial (a : OperandPlan.Frame) {s w k : ℕ} {signed : Bool}
    (present : a.x.isSome || a.y.isSome) (ok : trial a w signed = .ok s k)
    (hw : 0 < w) (width : w = 16 ∨ Packing.Gather w) (lo : 1 ≤ s) (max : a.maxStage ≤ 25)
    (x y shift bits : ℕ) (negX negY : Bool) (cx cy : ℤ)
    (ix : x < 2^(32*a.limbs)) (iy : y < 2^(32*a.limbs)) :
    let X := (if negX then -(x:ℤ) else x)*2^(offset a.x (common a.x a.y))
    let Y := (if negY then -(y:ℤ) else y)*2^(offset a.y (common a.x a.y))
    ∃ frame : Published.Frame w s (slots a w + signed.toNat) (Qualification.digitLimit signed w),
      ∀ q, store bits (frame.execute q) =
        store bits ((X*X-Y*Y)*2^shift+cx,2*X*Y*2^shift+cy) := by
  obtain ⟨support,room,stage,_,_,_⟩ := resources present ok
  have hx := fits (m := slots a w) (gap := offset a.x (common a.x a.y)) hw ix (le_max_left _ _)
  have hy := fits (m := slots a w) (gap := offset a.y (common a.x a.y)) hw iy (le_max_right _ _)
  refine ⟨aligned s w _ _ _ shift negX negY signed cx cy hw width hx hy lo
    (stage.trans max) support room,?_⟩
  intro q
  rw [result]
  cases negX <;> cases negY <;> simp

open PrecisionEstimate FractalSharkProofs.DirectPrecision.ReturnMap Disk
open IntegerScan

-- One successful integer execution with the actual guards, starting
-- from the critical point. Positivity, seed fit and both final corrections
-- are checked independently of every intermediate Newton proposal.
theorem fromScan {g : G} {keep : ℕ} {c : IntegerScan.Pair} {radius : ℤ} {out : IntegerScan.State}
    {r : FinalAcceptance.Request} {cancel : ℕ → Bool}
    (period : 0 < r.period) (accuracy : 0 < r.bits)
    (seed : g.normUp (sub (pair g c) r.seed) + r.ε ≤ r.radius)
    (done : IntegerScan.scan g keep c radius r.period cancel r.period 0
      ⟨⟨0,0⟩,⟨0,0⟩,0,0,0⟩ = some out)
    (pass : acceptPair g (pair g c) (box g out) (read g radius) r.ε (pair g c) r.incumbent) :
    FinalAcceptance.Valid r (pair g c) (read g radius) (box g out) := by
  have run := refinement _ _ _ _ _ _ _ _ _ _ done
  have fresh : box g ⟨⟨0,0⟩,⟨0,0⟩,0,0,0⟩ = initial := by simp [box,pair,IntegerScan.read,initial]
  rw [fresh] at run
  apply FinalAcceptance.sound (g := g)
    (a := ⟨pair g c,read g radius,FinalAcceptance.scaled g keep,true⟩)
  simp [FinalAcceptance.check,period,accuracy,seed,run,pass]

-- Quadratic transfer in the prepared delta and dc. A row consists of
-- two linear and three quadratic coefficients. Composition deliberately
-- drops all monomials of degree three and above, bounded separately.
structure Row where
  a : ℂ
  b : ℂ
  xx : ℂ
  xy : ℂ
  yy : ℂ

noncomputable def lin (r : Row) (x y : ℂ) := r.a*x+r.b*y
noncomputable def quad (r : Row) (x y : ℂ) := r.xx*x^2+r.xy*x*y+r.yy*y^2

noncomputable def compose (r t : Row) : Row :=
  ⟨t.a*r.a,t.a*r.b+t.b,t.a*r.xx+t.xx*r.a^2,
    t.a*r.xy+2*t.xx*r.a*r.b+t.xy*r.a,t.a*r.yy+t.xx*r.b^2+t.xy*r.b+t.yy⟩

theorem coefficients (r t : Row) (x y : ℂ) :
    lin (compose r t) x y = lin t (lin r x y) y ∧
    quad (compose r t) x y = t.a*quad r x y+quad t (lin r x y) y := by
  simp only [lin,quad,compose]
  constructor <;> ring

theorem associative (r t z : Row) : compose (compose r t) z = compose r (compose t z) := by
  simp only [compose,Row.mk.injEq]
  repeat' constructor
  all_goals ring

theorem omitted (r t : Row) (x y : ℂ) :
    let u := lin r x y
    let q := quad r x y
    lin t (u+q) y+quad t (u+q) y - (lin (compose r t) x y+quad (compose r t) x y) =
      q*(2*t.xx*u+t.xx*q+t.xy*y) := by
  rw [(coefficients r t x y).1,(coefficients r t x y).2]
  dsimp only [lin,quad]
  ring

end FractalSharkProofs.ReferenceOrbit.GPU.Research.FrontierBridge
