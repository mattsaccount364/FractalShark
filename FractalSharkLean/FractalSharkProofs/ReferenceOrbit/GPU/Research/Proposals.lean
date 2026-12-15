module
public import FractalSharkProofs.ReferenceOrbit.GPU.Research.Frontier
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.NormNum

@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.GPU.Research.Proposals
open PrecisionEstimate (Parameter)

structure Trial where
  point : Parameter
  passes : List (Nat × Bool)

-- Start from View 5. If a correction has k useful absolute bits, try to
-- buy roughly twice that precision on the next pass. Retain headroom
-- for the observed sensitivity. This heuristic has no acceptance power.
inductive Strategy | full | gradual | bucket | early
  deriving BEq, Repr

def ladder (goal refresh : Nat) (policy : Strategy) : Option Trial := Id.run do
  let mut c := View.center
  let mut derivative := View.zero
  let mut dp := 0
  -- The smallest GPU plan costs 129 words even before the parameter
  -- has this many useful bits. Reserve four words for integer headroom.
  let floorBits := 129*32-128
  let cap := goal+192
  let mut bits := min cap (match policy with
    | .full => cap
    | .gradual => 384
    | _ => floorBits)
  let mut passes := []
  for i in [:20] do
    let x := View.encode bits c
    let fresh := i%refresh == 0
    let (z,d) := View.endpoint bits bits x fresh
    if fresh then derivative := d; dp := bits
    if derivative == View.zero then return none
    let δ := View.correction dp z derivative
    c := View.decode bits ⟨x.x-δ.x,x.y-δ.y⟩
    passes := (bits,fresh)::passes
    let good := bits-(View.size δ).log2
    -- The early trial is accepted only by the same enclosure as every
    -- other result. A failed prediction consumes the trial and a retry.
    let early := policy == .early && fresh && 2*good > goal+160
    if bits == cap && (good > goal+8 || early) then return some ⟨c,passes.reverse⟩
    bits := match policy with
      | .full => cap
      | .gradual => min cap (max (bits+64) (2*good+128))
      | _ => min cap (max bits (4*good+32))
  return none

-- The small-update rule is only a launch prediction. A Newton step
-- need not be computed exactly. Isolate the error of solving D*delta=f(x)
-- from the curvature remainder before paying for a certificate.
theorem predictor (f : ℂ → ℂ) (x delta d : ℂ) (c e : ℝ)
    (model : ‖f (x-delta) - (f x-d*delta)‖ ≤ c*‖delta‖^2)
    (solve : ‖d*delta-f x‖ ≤ e) :
    ‖f (x-delta)‖ ≤ c*‖delta‖^2+e := by
  have h := norm_add_le (f (x-delta) - (f x-d*delta)) (f x-d*delta)
  rw [sub_add_cancel] at h
  rw [norm_sub_rev] at solve
  exact h.trans (add_le_add model solve)

-- If the factor absorbs component scaling, rounding, sensitivity and
-- the local inverse estimate, the proposed early test leaves at least
-- one additional bit. The experiment still checks the final disk.
theorem early_budget (goal good : ℕ) (h : goal+160 < 2*good) :
    (2:ℚ)^160 * (1/2^good)^2 ≤ 1/2^(goal+1) := by
  rw [div_pow,one_pow,← pow_mul,← mul_div_assoc,mul_one]
  rw [div_le_div_iff₀ (by positivity) (by positivity),one_mul,← pow_add]
  exact pow_le_pow_right₀ (by norm_num) (by omega)

theorem bound_cost (k paid retry verify full : ℕ) :
    paid + verify + k*retry < full + verify ↔ paid + k*retry < full := by omega

end FractalSharkProofs.ReferenceOrbit.GPU.Research.Proposals
