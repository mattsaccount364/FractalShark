module

import FractalSharkProofs.ReferenceOrbit.LosslessWire
import FractalSharkProofs.ReferenceOrbit.LosslessImagina
import FractalSharkProofs.ReferenceOrbit.OrbitStorage
meta import FractalSharkProofs.ReferenceOrbit.LosslessWire

/-! Independent word fixtures. They include examples where two separate
roundings give a different answer from FMA, and input corruption which a
count-only comparison need not detect. -/
namespace FractalSharkProofs.ReferenceOrbit.Lossless.Native

example : fused (0x3f800001 : BitVec 32) 0x3f7ffffe 0xbf800000 = 0xa8800000 := by decide +kernel
example : fused (0x3ff0000000000001 : BitVec 64) 0x3feffffffffffffe
    0xbff0000000000000 = 0xb970000000000000 := by decide +kernel

example : addFloat (0x80000000 : BitVec 32) 0x80000000 = 0x80000000 ∧
          addFloat (0x80000000 : BitVec 32) 0 = 0 ∧
          addFloat (0x00000001 : BitVec 32) 1 = 2 := by decide +kernel

example : split.split 0x3ff0000000000001 = 0x258000003f800000 := by decide +kernel

example : project 32 0xe000000000000000 = 0xbf800000 ∧
          quantize (0x3ff0000000000000 : BitVec 64) = 0x2000000000000000 := by decide +kernel

-- Both masked formats omit the first pair and nudge the second x by one
-- word. The unmasked predictor needs an additional explicit zero byte.
private def fixture (m : Method) : Wire :=
  let data := if m.masked then #[0,0,2,1] else #[0,0,256]
  ⟨m,false,32,3,0x3ff0000000000000,0,0x2000000000000000,0,data,#[0,data.size],#[]⟩

private def expected : Array Point :=
  #[⟨0,0,0⟩,⟨0x3ff0000000000000,0,0⟩,⟨0x4000000000000001,0,0⟩]

#guard ((fixture .fma).verify 64 false false expected).isOk
#guard ((fixture .fmaBitmap).verify 64 false false expected).isOk
#guard ((fixture .fixedBitmap).verify 64 false false expected).isOk
#guard ({fixture .fixedBitmap with words := #[0,0,2,0]}.verify 64 false false expected).isOk == false
#guard ({fixture .fmaBitmap with words := #[0,0,6,1]}.verify 64 false false expected).isOk == false

end FractalSharkProofs.ReferenceOrbit.Lossless.Native

namespace FractalSharkProofs.ReferenceOrbit.Lossless

-- Audit both endpoints as well as the bit-level lemmas used separately
-- to relate native masks, arithmetic and row partitions to the model.
#print axioms range32
#print axioms range64
#print axioms correction_exact
#print axioms hdr32
#print axioms hdr64
#print axioms header_fields
#print axioms pair_lanes
#print axioms product_halves
#print axioms mask_count
#print axioms partition_fits
#print axioms stagePhysical_exact
#print axioms readOrbit_exact
#print axioms construction_exact
#print axioms waypoint_rows_exact
#print axioms rendered_words_exact
#print axioms Native.rendered32
#print axioms Native.rendered64
#print axioms Interchange.counted_preview
#print axioms Interchange.recover_assemble
#print axioms Interchange.digest_rejected
#print axioms Interchange.file_to_pixels
#print axioms Interchange.recovered_input

end FractalSharkProofs.ReferenceOrbit.Lossless

namespace FractalSharkProofs.ReferenceOrbit.OrbitStorage

#print axioms covered
#print axioms transitions
#print axioms saved_is_exact
#print axioms serial_valid
#print axioms seek_eq_sequential
#print axioms samples
#print axioms waypoint
#print axioms seek_gap
#print axioms seek_eq_list_iff
#print axioms rc_reads_iff
#print axioms rc_pixels_of_gaps
#print axioms pixels
#print axioms exact_modes
#print axioms row_storage

end FractalSharkProofs.ReferenceOrbit.OrbitStorage
