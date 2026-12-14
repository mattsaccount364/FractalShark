module
public import FractalSharkProofs.ReferenceOrbit.IterationBuffer
public import FractalSharkProofs.ReferenceOrbit.GPU.ReplayOrbit
import Mathlib.Tactic.NormNum

/-! An ideal full-frame specialization and the shadow/worker interfaces.
Shadow comparisons need not agree with exact-real comparisons. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.GPU
open FeatureEndpoint Dispatch WholeOrbit ScalarRebase LAv3 FullIteration
noncomputable section
variable {c : ℂ} {p : Prefix}

/-- Post-replay waypoint corrections are not reference-free. Both
neighbors contribute to the residual used by the pixel proof. -/
def Residual.corrected (r : Residual p c) (delta : Fin (p.last+1) → ℂ)
    (zero : delta 0 = 0) (e : Fin (p.last+1) → ℝ) (le : ∀ i, norm1 (delta i) ≤ e i) :
    Residual ⟨p.last,fun i => p.sample i + delta i,by simp [p.origin,zero]⟩ c :=
  ⟨fun i => r.bound i+(e i.succ+(2*norm1 (p.sample i.castSucc)+e i.castSucc)*e i.castSucc),
   fun i => ImaginaReplay.corrected_residual_le _ _ _ _ _ (r.valid i) (le i.castSucc) (le i.succ)⟩

namespace Worker
open Protocol

/-- Identify the worker's data by its packed tag within one prepared
sweep. The load must actually observe this publication. -/
theorem identity {limbs block i j a b state tag : ℕ} (capacity : tokensFit limbs block)
    (hi : i < parts limbs block) (ha : a < batches limbs block)
    (hb : b < batches limbs block) (hs : state < 4) (ht : tag < 4)
    (read : packedStatus (token i a (batches limbs block)) state % 2^32 =
      packedStatus (token j b (batches limbs block)) tag) :
    i = j ∧ a = b ∧ state = tag := by
  rw [Nat.mod_eq_of_lt (packed_fits (token_fits capacity hi ha) hs)] at read
  exact same_publication ha hb hs ht read

end Worker

namespace Shadow
variable {α : Type} (ops : Trace.ShadowArithmetic α) (radius : α)
    (project : ℂ → α × α) (initial : α × α)

/-- Index one is the first published sample. Only the derivative of a
continuing branch is consumed by the next comparison. -/
def derivative (param : ℂ) : ℕ → α × α
  | 0 => initial
  | 1 => initial
  | i+2 => Trace.advanceShadow ops (project (orbit param (i+1))) (derivative param (i+1))

def control (base : Device c) : Device c where
  issue := base.issue
  copies := base.copies
  near i x := Trace.nearReturnCheck ops radius (project x.z) (derivative ops project initial c i)
  escaped _ x := Trace.escapeCheck ops (project x.z) (project c)

def compare (base : Device c) (i : ℕ) :=
  Trace.shadowStep ops radius (project (orbit c i)) (derivative ops project initial c i)
    (project c) (base.issue i (exactJet c i)).isSome

theorem decisions (base : Device c) (i : ℕ) :
    decision (control ops radius project initial base) i =
      (compare ops radius project initial base i).1 := by
  simp only [decision,control,compare,Trace.shadowStep,Trace.decideStep,exactJet]
  split <;> simp_all
  rfl

/-- Produce the same prefix and jet using the actual shadow decision
sequence, without postulating which branch wins at any index. -/
theorem scheduled (base : Device c) (schedule : ℕ → ParallelOrbit.Schedule) (n : ℕ) :
    ParallelOrbit.loop (control ops radius project initial base) schedule n 1 ⟨c,1,0⟩ =
      specification (c := c) 1
        (Trace.runFrom (fun i => (compare ops radius project initial base i).1) n 1) := by
  rw [ParallelOrbit.published_orbit]
  exact congrArg (specification (c := c) 1) (Trace.run_congr _ _ n 1 (fun _ _ => decisions _ _ _ _ _ _))
end Shadow

namespace Frame
variable (d : Device c) (n : ℕ)

theorem exact_guards (target : ℂ) (fuel : ℕ) (s : ScalarRebase.State (delivered d n)) :
    Guards (scalarBudget (Residual.exact d n) exact (target-c)) target fuel s 0 := by
  induction fuel generalizing s with
  | zero => trivial
  | succ k ih =>
    rw [Guards]
    refine ⟨0,by simp [exact],?_⟩
    simp only [ErrorBudget.carried,ErrorBudget.beforeReconstruct,scalarBudget,Residual.exact,
      nextDelta,evaluated,unrounded,exact,sub_self,norm1_zero,add_sub_cancel,
      ite_self,Escape.uncertainty,mul_zero,add_zero,sub_zero] at ih ⊢
    exact (lt_or_ge 256 _).imp_right (fun h => ⟨h,ih _⟩)

def pixel (live : 0 < (delivered d n).last) (target : ℂ) (cap : ℕ) :=
  FullIteration.observe (ScalarRebase.run exact (target-c) cap
    (⟨0,⟨0,live⟩,0⟩ : ScalarRebase.State (delivered d n)))

theorem pixel_certified (live : 0 < (delivered d n).last) (target : ℂ) (cap : ℕ) :
    Certified (Residual.exact d n) live target cap (pixel d n live target cap) :=
  .scalar exact (target-c) (exact_guards d n target cap _)

/-- A full buffer view without any hypotheses about individual counts,
prior safety, or margins. Each sample is generated from the same list. -/
theorem all_samples (live : 0 < (delivered d n).last) (v : Viewport)
    (stride cap bits : ℕ) (wide : v.columns ≤ stride) (fit : cap < 2^bits)
    (buffer : ℕ → ℕ) (writes : ∀ (x : Fin v.columns) (y : Fin v.rows),
      buffer (Raster.index stride y x) =
        (pixel d n live (CpuPixelOffset.screenSample v x y) cap).1 % 2^bits) :
    (∀ (x : Fin v.columns) (y : Fin v.rows), buffer (Raster.index stride y x) =
      (direct (CpuPixelOffset.screenSample v x y) cap 0).1) ∧
    Function.Injective (fun xy : Fin v.columns × Fin v.rows => Raster.index stride xy.2 xy.1) :=
  viewport_buffer_correct v stride bits wide fit _ (fun x y =>
    pixel_certified d n live (CpuPixelOffset.screenSample v x y) cap) buffer writes

def tiny : Viewport := ⟨0,2,-1,0,2,1,1,by norm_num,by norm_num,by norm_num,by norm_num,by norm_num⟩

theorem two_pixels (live : 0 < (delivered d n).last) :
    pixel d n live (CpuPixelOffset.screenSample tiny 0 0) 4 = (4,false) ∧
    pixel d n live (CpuPixelOffset.screenSample tiny 1 0) 4 = (3,true) := by
  rw [(pixel_certified _ _ _ _ _).correct,(pixel_certified _ _ _ _ _).correct]
  have a : CpuPixelOffset.screenSample tiny 0 0 = 0 := by
    apply Complex.ext <;> norm_num [CpuPixelOffset.screenSample,tiny]
  have b : CpuPixelOffset.screenSample tiny 1 0 = 1 := by
    apply Complex.ext <;> norm_num [CpuPixelOffset.screenSample,tiny,Viewport.pitchX,
      Viewport.spanX,Viewport.columns]
  rw [a,b]
  norm_num [outcome,direct,orbit,Complex.normSq_apply]

end Frame
end
end FractalSharkProofs.ReferenceOrbit.GPU
