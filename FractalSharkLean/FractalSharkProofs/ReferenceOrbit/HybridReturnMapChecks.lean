module

import FractalSharkProofs.ReferenceOrbit.HybridReturnMap
import Mathlib.Tactic.NormNum

/-! The first GPU block owns z1 through zp, including the first endpoint.
A final partial block contains no newly evaluated endpoint. -/

namespace FractalSharkProofs.ReferenceOrbit.HybridReturnMap

example : 116694 + 15*(116694-1) + 15 + 35898 = 1903002 := by decide
example : 16045 + 3*(16045-1) + 3 + 37 = 4*16045 + 37 := by decide
-- The handoff includes the captured endpoint. The failed probe follows
-- the 51,887 previously accepted tail samples, even after a rebase.
example : (57+1)*8571 + 51887 + 1 = 549006 := by decide
example : 8571 + 57*(8571-1) + 57 + 102882 = 600000 := by decide
example (w : ℕ) : 2*w*32 = 64*w := by omega

-- The scaled residual alone vanishes at the critical point. The independent
-- noise term cannot be dropped there.
example {η : ℂ} (hη : 0 < ‖η‖) (B : ℝ) : ¬ Fits η 1 0 0 B 0 := by
  simpa [Fits] using hη

-- For any supported window width, a seed less than one clip unit
-- below one can fail the strict certificate without changing either word.
example (v : ℝ) (bits : ℤ) (wide : 53 ≤ bits) (hv : 0 < v) (hs : v < (2 : ℝ) ^ (-bits)) :
    SampleConversion.key .hdr32 (1 - 2 ^ (-bits)) = SampleConversion.key .hdr32 (1-v) ∧
    ¬ (2 : ℝ) ^ (-bits) < 1 - |1 - (2 : ℝ) ^ (-bits)| :=
  clipped_seed hv hs.le (zpow_le_zpow_right₀ (by norm_num) (by omega)) le_rfl

#print axioms SampleConversion.bin_key_constant
#print axioms SampleConversion.accepted_key_eq
#print axioms clipped_seed
#print axioms certified_commit
#print axioms discard_low
#print axioms signed_window
#print axioms complex_window
#print axioms gpu_noise
#print axioms relative_norm
#print axioms wide_store
#print axioms parameter_load
#print axioms fused_grid_noise
#print axioms entry_disk
#print axioms st_noise
#print axioms direct_step
#print axioms direct_prefix
#print axioms initial
#print axioms shape
#print axioms interior_disk
#print axioms remainder_product
#print axioms fit_step
#print axioms quadratic_rest
#print axioms quartic_rest
#print axioms displacement_noise
#print axioms trained_fit
#print axioms horner
#print axioms uncertain_square
#print axioms endpoint
#print axioms octic_terms
#print axioms octic_size
#print axioms octic_omitted
#print axioms octic_round
#print axioms octic_step
#print axioms octic_refit
#print axioms octic_stage
#print axioms octic_horner
#print axioms octic_endpoint
#print axioms tail_step
#print axioms tail_output
#print axioms gate_certified
#print axioms rebuilt_disk
#print axioms rebuilt_step
#print axioms retry_probe
#print axioms window_radii
#print axioms touches_upper
#print axioms same_stream
#print axioms private_prefix
#print axioms whole_restart
#print axioms whole_commit

end FractalSharkProofs.ReferenceOrbit.HybridReturnMap
