module

public import FractalSharkProofs.ReferenceOrbit.LAv3Memory
public import FractalSharkProofs.ReferenceOrbit.LAv2Displacement
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

@[expose] public section

namespace FractalSharkProofs.ReferenceOrbit.LAv3
open LAv2Handoff
noncomputable section

namespace Locality

/-- Instruction issue is paid once. A sensitivity penalty applies to
exposed waits only, with independent prices for misses and control. -/
def score (instructions misses decisions missPrice controlPrice : ℕ) :=
  instructions + misses*missPrice + decisions*controlPrice

/-- A candidate saves work exactly when its instruction savings cover
all additional exposed costs. Signed differences permit either order. -/
theorem sensitivity (i j m n d e x y : ℤ) :
    j+n*x+e*y < i+m*x+d*y ↔ (n-m)*x+(e-d)*y < i-j := by
  constructor <;> intro h <;> linarith

/-- h accepted jumps eliminate k iterations each. Every attempt pays
the test and probe. Rejections still pay the entire original PT span. -/
theorem promotion (h r k pt probe delivery test : ℕ) :
    (h+r)*(probe+test)+h*delivery+r*k*pt < (h+r)*k*pt ↔
      (h+r)*(probe+test)+h*delivery < h*k*pt := by
  rw [Nat.add_mul h r k, Nat.add_mul _ _ pt, Nat.add_lt_add_iff_right]

theorem threshold (pt work k : ℕ) (pos : 0 < pt) :
    work < k*pt ↔ work/pt+1 ≤ k := (Nat.div_lt_iff_lt_mul pos).symm

/-- A carrier is valid for exactly one slot of an immutable stage.
The key denotes the stage and slot, including the terminal boundary. -/
def readRef {α : Type} (table : ℕ × ℕ → α) (saved : Option ((ℕ × ℕ) × α))
    (key : ℕ × ℕ) : α :=
  match saved with
  | some (k,v) => if key = k then v else table key
  | none => table key

theorem carry {α β : Type} (table : ℕ × ℕ → α) (previous key : ℕ × ℕ)
    (resume : α → β) :
    resume (readRef table (some (previous,table previous)) key) = resume (table key) := by
  by_cases h : key = previous <;> simp [readRef,h]

/-- Bits are copied as words, with no numerical conversion. An HDR32
entry occupies one block and an HDR64 entry two consecutive blocks. -/
def block (mem : ℕ → UInt32) (base : ℕ) : Fin 4 → UInt32 :=
  fun j => mem (base+j.val)

theorem packed (mem : ℕ → UInt32) (base i : ℕ) :
    block mem (base+4*(i/4)) ⟨i%4,by omega⟩ = mem (base+i) := by
  unfold block
  congr 1
  change base+4*(i/4)+i%4 = base+i
  omega

/-- For 16-byte aligned HDR32 entries (addresses in words), each
scalar component touches exactly the sector of the packed entry. -/
theorem sector (i : ℕ) (j : Fin 4) : (4*i+j.val)/8 = (4*i)/8 := by omega

theorem layout (w n : ℕ) :
    n*(3*w)+n*(6*w)+n*(4*w+8) = n*(13*w+8) := by ring

theorem mapping {α β : Type} (pixel : α → β) (order : Equiv.Perm α) (i : α) :
    (pixel ∘ order) (order.symm i) = pixel i := by simp

end Locality

end
end FractalSharkProofs.ReferenceOrbit.LAv3
