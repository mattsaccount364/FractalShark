module

public import FractalSharkProofs.ReferenceOrbit.GPU.Research.CorrectingScan
public import FractalSharkProofs.ReferenceOrbit.FeatureEndpoint
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-! The frozen inverse in the isolation proof suffices for a root
distance bound. The very same enclosure also bounds the actual Newton
correction, using the derivative at the stored destination. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.GPU.Research.ExactCorrection
open PrecisionEstimate FractalSharkProofs.DirectPrecision.ReturnMap
open IntegerScan (G Pair)
open FinalAcceptance (Request)

theorem diagonal (c : ℂ) (n : ℕ) : Disk.secant c c n = exactDerivative c n := by
  induction n with
  | zero => rfl
  | succ n ih =>
    rw [Disk.secant,exactDerivative,ih]
    ring

def Verified (p : ℕ) (ε : ℚ) (y : Parameter) : Prop :=
  HasDerivAt (fun t => orbit t p) (exactDerivative y.value p) y.value ∧
  exactDerivative y.value p ≠ 0 ∧ ‖orbit y.value p / exactDerivative y.value p‖ ≤ (ε:ℝ)

theorem actual {g : G} {c y : Parameter} {ρ ε : ℚ} {p : ℕ} {b : Disk.Box}
    (v : Disk.Valid c ρ p b) (safe : Disk.selfTest g b ρ = true)
    (yes : Disk.accepts g c b ρ ε y = true) : Verified p ε y := by
  simp only [Disk.selfTest,decide_eq_true_eq] at safe
  have hc : c.value ∈ Disk.ball c ρ := by
    rw [Disk.ball,Metric.mem_closedBall,dist_self]
    exact_mod_cast safe.1
  obtain ⟨mem,eps,err⟩ := Disk.residual v hc yes
  have slope := v.slope _ mem _ mem
  rw [diagonal,norm_sub_rev] at slope
  have tri := norm_sub_norm_le b.d.value (exactDerivative y.value p)
  have lower : (b.t:ℝ) < ‖b.d.value‖ :=
    lt_of_lt_of_le (by exact_mod_cast safe.2.1) (Disk.lower_bound b.d)
  have bound : ‖b.d.value‖-(b.t:ℝ) ≤ ‖exactDerivative y.value p‖ := by linarith only [slope,tri]
  have positive : 0 < ‖exactDerivative y.value p‖ := lt_of_lt_of_le (sub_pos.mpr lower) bound
  refine ⟨(FeatureEndpoint.exact_derivatives ..).1,norm_pos_iff.mp positive,?_⟩
  rw [norm_div,div_le_iff₀ positive,mul_comm (ε:ℝ)]
  exact err.trans (mul_le_mul_of_nonneg_right bound eps)

-- Extract both pointwise checks from a single pass through the integer
-- scanner. The compressed scanner refines exactly this acceptance test.
theorem pair {q : Request} {g : G} {keep : ℕ} {a : Pair} {r : ℤ}
    {stop : ℕ → Bool} {x : Parameter}
    (ok : CorrectingScan.run q g keep a r stop = some x) :
    Verified q.period q.ε x ∧ Verified q.period q.ε q.incumbent := by
  simp only [CorrectingScan.run,Option.bind_eq_bind,Option.bind_eq_some_iff] at ok
  obtain ⟨s,run,yes⟩ := ok
  have scan := IntegerScan.refinement g keep a r q.period stop q.period 0 default s
    ((CorrectingScan.scan_eq g keep a r q.period stop q.period 0 default).symm.trans run)
  have init : IntegerScan.box g default = Disk.initial := by
    change IntegerScan.box g ⟨⟨0,0⟩,⟨0,0⟩,0,0,0⟩ = Disk.initial
    simp [IntegerScan.box,IntegerScan.pair,IntegerScan.read,Disk.initial]
  rw [init] at scan
  simp only [CorrectingScan.finish,Option.bind_eq_bind,Option.bind_eq_some_iff] at yes
  obtain ⟨y,_,test⟩ := yes
  split at test
  · rename_i guards
    cases test
    simp only [Bool.and_eq_true] at guards
    obtain ⟨b,scan',_,passed⟩ := FinalAcceptance.reduce scan guards.2
    have valid := (Disk.scan_sound (Disk.start _ _) (by omega) scan').1
    simp only [Disk.acceptPair,Bool.and_eq_true] at passed
    exact ⟨actual valid passed.1.1 passed.1.2,actual valid passed.1.1 passed.2⟩
  · contradiction

end FractalSharkProofs.ReferenceOrbit.GPU.Research.ExactCorrection
