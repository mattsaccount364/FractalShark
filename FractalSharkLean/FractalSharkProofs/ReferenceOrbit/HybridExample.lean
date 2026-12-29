module

public import FractalSharkProofs.ReferenceOrbit.HybridPipeline
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.GCongr
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-! Two genuine projection gates at neighboring binary32 words. A one-step
reference supports an arbitrary-length exact perturbation render when
the offset uses the delivered center. At a fixed mismatched offset one
ULP can reverse the very first escape decision. -/

@[expose] public section

namespace FractalSharkProofs.ReferenceOrbit.HybridExample
noncomputable section

open HybridPublication
open PixelRoutes.RoundedExample (host source narrow)
open ScalarRebase
open LAv3 (outcome)

-- The observer deliberately stops after its first nonzero sample.
-- The two words therefore see precisely the same observation schedule.
def driver : Driver :=
  ⟨.float32,.enabled,1,fun _ => false,fun _ _ => true,fun _ z => z,fun _ => false⟩

def word (x : ℝ) (i : ℕ) : ℂ := if i = 0 then 0 else (x:ℂ)
def low : ℝ := 1/2
def high : ℝ := 1/2+1/2^24

theorem high_word : SampleConversion.convert .float32 high = some high := by
  have expo : SampleConversion.exponent high = 0 :=
    SampleConversion.exponent_of_bin (by norm_num [high]) (by norm_num [high])
  rw [SampleConversion.convert,ite_eq_right (by norm_num [high] : high ≠ 0),expo]
  norm_num [SampleConversion.extract,SampleConversion.finish,SampleConversion.Format.narrows,
    SampleConversion.Format.extractionUnit,SampleConversion.Format.extractionShift,
    SampleConversion.Format.narrowingUnit,SampleConversion.Format.narrowingShift,
    SampleConversion.Format.isHdr,MPIR.truncate,SampleConversion.nearestEven,high]

theorem strict : Strict driver host.state host.state (fun _ => 0) (fun _ => 0) := by
  intro i _
  exact ⟨.mapped (.record (by simp)),.direct rfl,.direct rfl⟩

theorem converted : ∀ i, Converts driver.format (host.state i) (word low i) := by
  intro i
  by_cases h : i = 0
  · subst i
    simp [host.zero,Converts,word,SampleConversion.convert_zero]
  · simp [driver,host,word,h,low,Converts,narrow,SampleConversion.convert_zero]

def certified : Publication where
  driver := driver
  method := .certified
  stop := driver.strict host.state
  precision := ⟨2,by decide⟩
  coefficient := 32
  serial := host
  word := word low
  accepted := .certified strict (fun i _ => converted i)
  commit := by decide

theorem upper : AdaptiveReturnMap.Bounded .float32 high (7/2^27) high := by
  exact .finite ⟨0,0,high_word,by norm_num [high],le_rfl,.inr ⟨rfl,by norm_num [high]⟩,
    by norm_num [AdaptiveReturnMap.digits,SampleConversion.Format.narrows]⟩

theorem raised (i : ℕ) : InterpolatedReturnMap.Published driver.format host.state i (word high i) := by
  by_cases h : i = 0
  · subst i
    exact .checked (.ordinary (.mapped (.record (h := 0) (E := 0) (by simp [host.zero])))
      (.zero rfl rfl rfl) (.zero rfl rfl rfl))
  · have hx : |(high:ℂ).re-(host.state i).re| ≤ 7/2^27 := by
      norm_num [high,host,h,source]
    have hy : |(high:ℂ).im-(host.state i).im| ≤ 0 := by simp [host,h]
    have sample : AdaptiveReturnMap.Evidence host.state i (high:ℂ) (0+7/2^27) (0+0) :=
      .capture (g := host.state i) (by simp) hx hy
    simp only [zero_add] at sample
    rw [word,ite_eq_right h]
    exact .checked (.ordinary sample upper (.zero rfl rfl rfl))

def adaptive : Publication where
  driver := driver
  method := .adaptive
  stop := driver.bounded (word high)
  precision := ⟨2,by decide⟩
  coefficient := 32
  serial := host
  word := word high
  accepted := .adaptive (fun i _ => raised i)
  commit := by decide

theorem adjacent :
    certified.stop.reason = .nearReturn ∧ adaptive.stop.reason = .nearReturn ∧
    adaptive.word 1 - certified.word 1 = (1:ℂ)/2^24 ∧
    |(adaptive.word 1).re-(host.state 1).re| <
      AdaptiveReturnMap.spacing .float32 (host.state 1).re := by
  refine ⟨rfl,rfl,?_,(raised 1).bound.1⟩
  change (high:ℂ) - (low:ℂ) = _
  norm_num [high,low]

def pixel (r : Publication) (live : 0 < r.stop.entered) (offset : ℂ) (cap : ℕ) :=
  FullIteration.observe (ScalarRebase.run exact offset cap
    (⟨0,⟨0,live⟩,0⟩ : ScalarRebase.State r.numeric.data))

/-- At every reset a length-one reference starts again at zero.
Measuring the offset from its delivered word makes that edge exact. -/
theorem centered (r : Publication) (one : r.stop.entered = 1) (c : ℂ) (cap : ℕ) :
    pixel r (by omega) (c-r.word 1) cap = outcome c cap := by
  have exactEdge (i : Fin r.numeric.data.last) : r.numeric.data.residual (r.word 1) i = 0 := by
    have left : i.val = 0 := by
      have n : i.val < r.stop.entered := i.isLt
      omega
    change r.word (i.val+1)-(r.word i.val^2+r.word 1) = 0
    simp [left,r.accepted.origin r.serial.zero]
  have start : (⟨0,⟨0,by change 0 < r.stop.entered; omega⟩,0⟩ :
      ScalarRebase.State r.numeric.data).value = orbit c 0 := by
    change r.word 0+0 = 0
    rw [r.accepted.origin r.serial.zero,add_zero]
  unfold pixel FullIteration.observe outcome
  rw [ScalarRebase.run_exact (r.word 1) c exactEdge cap _ start]

theorem same_count (c : ℂ) (cap : ℕ) :
    pixel certified (by decide) (c-certified.word 1) cap =
    pixel adaptive (by decide) (c-adaptive.word 1) cap :=
  (centered certified rfl c cap).trans (centered adaptive rfl c cap).symm

/-- A point just below the escape circle. Hold the offset from the
original MPIR parameter fixed across both projections. All arithmetic
after the projection is exact in this example. -/
def target : ℂ := 2-1/2^25

theorem opposite_decisions :
    let dc := target-(source:ℂ)
    outcome target 1 = (1,false) ∧
    pixel certified (by decide) dc 1 = (1,false) ∧
    pixel adaptive (by decide) dc 1 = (0,true) := by
  intro dc
  have strict : dc+certified.word 1 = 2-5/2^27 := by
    change target-(source:ℂ)+(low:ℂ) = _
    norm_num [target,source,low]
  have high' : dc+adaptive.word 1 = 2+3/2^27 := by
    change target-(source:ℂ)+(high:ℂ) = _
    norm_num [target,source,high]
  have test (r : Publication) (one : r.stop.entered = 1) :
      pixel r (by omega) dc 1 = outcome (dc+r.word 1) 1 := by
    simpa only [add_sub_cancel_right] using centered r one (dc+r.word 1) 1
  rw [test certified rfl,test adaptive rfl,strict,high']
  norm_num [outcome,direct,orbit,target,Complex.normSq_apply]

/-- The two delivered prefixes also feed a complete sampled raster.
Only calculation-grid addresses are constrained, so padding is free. -/
theorem raster (r : Publication) (one : r.stop.entered = 1) (v : Viewport)
    (cap stride bits : ℕ) (wide : v.columns ≤ stride) (fit : cap < 2^bits)
    (buffer : ℕ → ℕ)
    (write : ∀ (x : Fin v.columns) (y : Fin v.rows), buffer (GPU.Raster.index stride y x) =
      (pixel r (by omega) (CpuPixelOffset.screenSample v x y-r.word 1) cap).1 % 2^bits) :
    (∀ (x : Fin v.columns) (y : Fin v.rows), buffer (GPU.Raster.index stride y x) =
      (outcome (CpuPixelOffset.screenSample v x y) cap).1) ∧
    Function.Injective (fun xy : Fin v.columns × Fin v.rows =>
      GPU.Raster.index stride xy.2 xy.1) := by
  constructor
  · intro x y
    rw [write,centered r one]
    apply Nat.mod_eq_of_lt
    exact ((FullIteration.direct_fits (CpuPixelOffset.screenSample v x y) cap 0).1.trans
      (Nat.zero_add cap).le).trans_lt fit
  · intro x y h
    have ij := GPU.Raster.index_injective (x.1.isLt.trans_le wide) (y.1.isLt.trans_le wide) h
    exact Prod.ext (Fin.ext ij.1) (Fin.ext ij.2)

end
end FractalSharkProofs.ReferenceOrbit.HybridExample
