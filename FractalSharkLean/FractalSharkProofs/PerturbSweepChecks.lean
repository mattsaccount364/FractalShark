module

import FractalSharkProofs.PerturbSweep
import FractalSharkProofs.DirectPrecision.Cli
meta import FractalSharkProofs.PerturbSweep
meta import FractalSharkProofs.DirectPrecision.Cli

namespace FractalSharkProofs.PerturbPrecision

open DirectPrecision ReferenceOrbit.PrecisionEstimate

private def point (x y : Rat) : Region := ⟨.point x,.point y⟩
private def view : Screen := ⟨⟨-1,0⟩,1024,1,1⟩
private def short := generate view ⟨8,24⟩ 8 8 true
private def workFormat : Format := ⟨8,24⟩
private def runShort (rebase : Bool) (cap : Nat) :=
  checkPerturb workFormat (short.deliver workFormat) rebase (point 0 0) cap 8

-- z=0,-1,0,-1,... reuses a two-update reference. The cap can land exactly
-- on its last entry even when rebasing is disabled.
#guard short.stop == "near_return" && short.samples.size == 3
#guard runShort true 8 == .count 8
#guard runShort false 2 == .count 2
#guard runShort false 8 == .stopped "prefix_exhausted" 2
#guard (generate view workFormat 8 2 false).stop == "work_limit"
#guard checkTile (.exact 64) directProgram (point 2 0) 8 8 == .count 2
#guard checkTile (.exact 64) directProgram (point 16 0) 8 8 == .count 1
#guard checkTile (.exact 64) directProgram (point 0 0) 8 2 == .stopped "work_limit" 2

-- Every tested pixel follows its own escape path, with the same stored samples.
private def escapeAt (x : Rat) := checkPerturb workFormat (short.deliver workFormat) true (point (x+1) 0) 8 8
#guard escapeAt 2 == .count 2
#guard escapeAt 16 == .count 1
#guard escapeAt 17 == .count 0

#guard (Cli.sweepBits "p" "16..24/4,20,25" 3 64).toOption == some [16,20,24,25]
#guard (Cli.sweepBits "p" "24..16" 3 64).toOption.isNone
#guard (Cli.sweepBits "p" "16..24/0" 3 64).toOption.isNone
#guard (Cli.sweepBits "p" "16..9999999999999" 3 64).toOption.isNone

-- Centered offsets on the reported 1920×1200 scene. The center cancels
-- exactly, so the regression needs only the displayed zoom and dimensions.
private def deepOffsets : Screen := ⟨⟨0,0⟩,498201309068883908096 * 10^24,1920,1200⟩
private def offsetCount (e : Nat) :=
  Resolution.measure (Resolution.entries ⟨e,24⟩ (Resolution.columns deepOffsets))
    (Resolution.entries ⟨e,24⟩ (Resolution.rows deepOffsets)) (deepOffsets.pitch/4)
#guard offsetCount 8 == ⟨2304000,77,8⟩
#guard offsetCount 16 == ⟨2304000,2304000,2304000⟩

#print axioms direct_attempt
#print axioms delivery_error
#print axioms tile_counts

end FractalSharkProofs.PerturbPrecision
