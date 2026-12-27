module
public import FractalSharkProofs.ReferenceOrbit.LosslessWords

/-! Runtime control shared by the renderer model and the native trace checker. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.OrbitStorage
open Lossless

inductive Mode where
  | uncompressed | lossyRC | lossless (method : Method)
  deriving DecidableEq, Repr, Inhabited

def methods : List Mode :=
  [.uncompressed, .lossyRC, .lossless .fma, .lossless .fmaBitmap, .lossless .fixedBitmap]

theorem covered (m : Mode) : m ∈ methods := by
  cases m with
  | lossless p => cases p <;> decide
  | _ => decide

def effective (supported : Bool) (request : Mode) :=
  if supported then request else .uncompressed

/-- An unsupported interactive transition consumes the old preference.
A movie resolves its original request independently at each frame. -/
theorem transitions (m : Mode) (prior : List Bool) :
    effective true (effective false m) = .uncompressed ∧
    ((prior ++ [true]).map (fun b => effective b m)).getLast? = some m := by
  simp [effective]

def savedPrecision (request : Mode) (file : Method) : Mode :=
  match request with
  | .lossyRC => .lossless file
  | other => other

theorem saved_is_exact (m : Mode) (file : Method) :
    savedPrecision m file ≠ .lossyRC ∧
    (m ≠ .lossyRC → savedPrecision m file = m) := by
  cases m <;> simp [savedPrecision]

end FractalSharkProofs.ReferenceOrbit.OrbitStorage
