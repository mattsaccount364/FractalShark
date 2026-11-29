module

import FractalSharkProofs.ReferenceOrbit.Reuse
import FractalSharkProofs.ReferenceOrbit.CpuArithmetic
import FractalSharkProofs.ReferenceOrbit.ATEscape
import FractalSharkProofs.ReferenceOrbit.BLAv1
import FractalSharkProofs.ReferenceOrbit.ImaginaReplay
import FractalSharkProofs.ReferenceOrbit.RenderTrace
import FractalSharkProofs.MPIRDivision
import Mathlib.Tactic.NormNum

namespace FractalSharkProofs.ReferenceOrbit

open RenderTrace

example : (match check ⟨16, 0⟩ 1 [⟨⟨16, 0⟩, some 256, false⟩] with
  | .ok out => out.count == 1 && !out.escaped && out.stateError == 0
  | .error _ => false) = true := by decide +kernel

example : (match check ⟨17, 0⟩ 1 [⟨⟨17, 0⟩, some 289, true⟩] with
  | .ok out => out.count == 0 && out.escaped
  | .error _ => false) = true := by decide +kernel

-- A skipped iterate before the end of a jump can already have escaped.
example : (match check ⟨17, 0⟩ 2 [⟨⟨17, 0⟩, none, false⟩, ⟨Point.zero, none, false⟩] with
  | .error (.inconclusive 0) => true
  | _ => false) = true := by decide +kernel

example : (match check ⟨16, 0⟩ 1 [⟨⟨16, 0⟩, some 256, true⟩] with
  | .error (.invalid 0) => true
  | _ => false) = true := by decide

example : CpuArithmetic.alignment 120 = .dropRight ∧ CpuArithmetic.alignment 119 = .shiftRight ∧
    CpuArithmetic.alignment (-119) = .shiftLeft ∧ CpuArithmetic.alignment (-120) = .dropLeft := by decide

example : CpuArithmetic.roundedAt .binary64 1 2147483648 = none := by
  norm_num [CpuArithmetic.roundedAt]

example : CpuArithmetic.Mantissa.binary32.round 0 = some 0 := by
  simp [CpuArithmetic.Mantissa.round]

example : ImaginaReplay.correction 1 (ImaginaReplay.sensitivity (fun _ => 0) 0 2) = none := by
  simp [ImaginaReplay.correction, ImaginaReplay.sensitivity]

example : Reuse.readIndex .reset 430 = 0 ∧ Reuse.readIndex .next 430 = 431 := by decide

#print axioms Reuse.read_matches
#print axioms Reuse.copied_reuse_error_le
#print axioms Reuse.segment_error_le
#print axioms Reuse.skipped_reuse_error_le
#print axioms Reuse.Regeneration.bound_le
#print axioms Reuse.stored_residual_le
#print axioms MPIR.div_error
#print axioms CpuArithmetic.aligned_error
#print axioms CpuArithmetic.multiply_error
#print axioms CpuArithmetic.divide_error
#print axioms CpuArithmetic.sqrt_error
#print axioms ATEscape.initial_safe
#print axioms ATEscape.count_agrees
#print axioms BLAv1.bound_le
#print axioms BLAv1.no_escape
#print axioms BLAv1.observed_endpoint_le
#print axioms ImaginaReplay.Cursor.advance_residual
#print axioms ImaginaReplay.corrected_residual_le
#print axioms RenderTrace.check_correct
#print axioms RenderTrace.checkFrom_state_le

end FractalSharkProofs.ReferenceOrbit
