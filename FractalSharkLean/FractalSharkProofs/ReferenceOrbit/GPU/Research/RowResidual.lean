module
public import FractalSharkProofs.ReferenceOrbit.GPU.Research.ReplayMargin
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith

/-! Disentangle the first transformed return, approximation of a row,
storage of its coefficients, and finite evaluation. All errors below
are signed until the final comparison. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.GPU.Research.RowResidual
open PrecisionEstimate

-- In exact arithmetic the transform scaling cancels on the first
-- return. Neither inversion nor coefficient storage is assumed exact
-- in the decomposition of an observed candidate.
theorem initial (z d dc scale : ℂ) (h : scale ≠ 0) :
    (dc*(scale*d)+z*scale)*scale⁻¹ = z+d*dc := by
  rw [show dc*(scale*d)+z*scale = (z+d*dc)*scale by ring,mul_assoc,mul_inv_cancel₀ h,mul_one]

theorem firstError (actual exact ref derivative storedRef storedDerivative dc offset : ℂ) :
    actual-exact =
      (actual-(storedRef+storedDerivative*offset)) +
      ((storedRef-ref)+(storedDerivative-derivative)*offset) +
      derivative*(offset-dc) + (ref+derivative*dc-exact) := by ring

-- Each entry is the decoded reference before a physical step. For
-- a prepared input, the row tail omits the square at every step.
def integrate (dc : ℂ) (keep : Bool) : List ℂ → ℂ → ℂ
  | [], d => d
  | r::rs, d => integrate dc keep rs (2*r*d+dc+if keep then d^2 else 0)

def remainder (dc : ℂ) : List ℂ → ℂ → ℂ → ℂ
  | [], _, e => e
  | r::rs, d, e => remainder dc rs (2*r*d+dc+d^2) (2*r*e+d^2)

theorem omitted (dc : ℂ) (rs : List ℂ) (d a : ℂ) :
    integrate dc true rs d - integrate dc false rs a = remainder dc rs d (d-a) := by
  induction rs generalizing d a with
  | nil => rfl
  | cons r rs ih =>
    simp only [integrate,ite_true,Bool.false_eq_true,ite_false,remainder,ih]
    congr 1
    ring

def prepare (ref dc d : ℂ) := d*(2*ref+d)+dc

theorem row (ref dc d evaluated stored : ℂ) (rs : List ℂ) :
    let p := prepare ref dc d
    evaluated-integrate dc true rs p =
      (evaluated-stored)+(stored-integrate dc false rs p)-remainder dc rs p 0 := by
  intro p
  have e := omitted dc rs p p
  rw [sub_self] at e
  rw [← e]
  ring

-- A completely exact evaluation of stored coefficients can still
-- change an escape decision. An arbitrarily small positive input
-- square can turn an inside estimate into a boundary hit.
theorem crossing (d : ℝ) (nonzero : d ≠ 0) (small : |d| ≤ 1) :
    (2-d^2)^2 < 4 ∧ 4 ≤ (2-d^2+d^2)^2 := by
  have h := pow_le_pow_left₀ (abs_nonneg _) small 2
  rw [sq_abs] at h
  exact ⟨by nlinarith [sq_pos_of_ne_zero nonzero], by ring_nf; norm_num⟩

-- Two displaced states follow the same c. Error amplification across
-- the remaining scalar suffix is a product of secants, not 2^length.
def resume (c : ℂ) : ℕ → ℂ → ℂ
  | 0,x => x
  | n+1,x => resume c n (x^2+c)

def gain (c : ℂ) : ℕ → ℂ → ℂ → ℂ
  | 0,_,_ => 1
  | n+1,x,y => (x+y)*gain c n (x^2+c) (y^2+c)

theorem continuation (c x y : ℂ) (n : ℕ) :
    resume c n x - resume c n y = (x-y)*gain c n x y := by
  induction n generalizing x y with
  | zero => simp [resume,gain]
  | succ n ih => rw [resume,resume,gain,ih]; ring

-- This reference fallback is a mathematical specification. It makes
-- no claim about the cost of actually recovering an uncertain pixel.
noncomputable def resolve (g : DirectPrecision.ReturnMap.Grid) (c : Parameter)
    (ss : List ReplayMargin.Sample) (cap : ℕ) : ℕ × Bool :=
  (ReplayMargin.replay g .perturb c ss cap 0 ⟨0,0⟩ 0).getD (LAv3.outcome c.value cap)

theorem recovery (g : DirectPrecision.ReturnMap.Grid) (c : Parameter)
    (ss : List ReplayMargin.Sample) (cap : ℕ) :
    resolve g c ss cap = LAv3.outcome c.value cap := by
  unfold resolve
  cases h : ReplayMargin.replay g .perturb c ss cap 0 ⟨0,0⟩ 0 with
  | none => rfl
  | some x => exact ReplayMargin.pixel h

end FractalSharkProofs.ReferenceOrbit.GPU.Research.RowResidual
