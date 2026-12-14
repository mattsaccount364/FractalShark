module
public import FractalSharkProofs.ReferenceOrbit.Selection
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum

/-! The producer and consumers share an indexed stream. A separate
constructed, padded raster on a nonzero area discharges the sample premises. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.GPU
open FeatureEndpoint ScalarRebase FullIteration LAv3
noncomputable section
namespace Rounded
variable {c : ℂ} {α : Type}

/-- Reference publication and pixel correctness for the very same rounded
execution, including its actual shadow exit. The count is never an input. -/
theorem assembled_frame (d : Dispatch.Device c) (s : ℕ → ParallelOrbit.Schedule)
    (g : ℕ → OutputGrid) (rd : ℕ → Jet → ℂ × ℂ)
    (ops : Trace.ShadowArithmetic α) (radius : α) (project : ℂ → α × α)
    (initial : α × α) (anchor : ℂ) (n : ℕ)
    (v : Viewport) (stride bits cap : ℕ) (wide : v.columns ≤ stride) (fit : cap < 2^bits) :
    let device := shadow d g rd ops radius project initial
    let ref := certified device s g rd anchor n
    ∀ (live : 0 < (stream device s g rd n).last)
      (jobs : ∀ (x : Fin v.columns) (y : Fin v.rows),
        Accelerated ref live (CpuPixelOffset.screenSample v x y) cap),
      (∀ x y, (jobs x y).Evidence) →
      ∀ buffer : ℕ → ℕ, (∀ (x : Fin v.columns) (y : Fin v.rows),
        buffer (Raster.index stride y x) = (jobs x y).result.1 % 2^bits) →
      output device s g rd n =
        result g rd c 1 (Trace.runFrom (fun i => (compare d g rd ops radius project initial i).1) n 1) ∧
      (∀ (x : Fin v.columns) (y : Fin v.rows),
        (jobs x y).result = outcome (CpuPixelOffset.screenSample v x y) cap ∧
        buffer (Raster.index stride y x) =
          (direct (CpuPixelOffset.screenSample v x y) cap 0).1) ∧
      Function.Injective (fun xy : Fin v.columns × Fin v.rows => Raster.index stride xy.2 xy.1) := by
  intro device ref live jobs evidence buffer writes
  obtain ⟨read,unique⟩ := accelerated_buffer v stride bits wide fit jobs evidence buffer writes
  exact ⟨publication _ _ _ _ _ _ _ _ _,fun x y =>
    ⟨((jobs x y).certified (evidence x y)).correct,read x y⟩,unique⟩

end Rounded

namespace BasinFrame
open FullIteration.Basin

def view (w h aa : ℕ) : Viewport :=
  ⟨-1,-1+1/2^28,-1/2^28,0,w+1,h+1,aa+1,by norm_num,by norm_num,
   Nat.succ_pos _,Nat.succ_pos _,Nat.succ_pos _⟩

theorem inside {w h aa : ℕ} {z : ℂ} (ok : (view w h aa).Contains z) :
    ‖z+1‖ ≤ PeriodTwo.Q := by
  obtain ⟨a,b,c,d⟩ := ok
  dsimp only [view] at a b c d
  apply (Complex.norm_le_abs_re_add_abs_im _).trans
  rw [Complex.add_re,Complex.add_im,Complex.one_re,Complex.one_im,add_zero,
    abs_of_nonneg (show 0 ≤ z.re + 1 by linarith),abs_of_nonpos d]
  unfold PeriodTwo.Q
  linarith

def sample (v : Viewport) (cap x y : ℕ) :=
  let q := CpuPixelOffset.screenSample v x y + 1
  let z := (output size q cap).1.state
  FullIteration.observe (ScalarRebase.run exact q (cap-z.iteration) z)

/-- Decode addresses by quotient and remainder. Padding and rows outside
the calculation grid preserve the previously allocated storage. -/
def buffer (v : Viewport) (cap bits stride : ℕ) (old : ℕ → ℕ) (index : ℕ) :=
  let x := index % stride
  let y := index / stride
  if x < v.columns ∧ y < v.rows then (sample v cap x y).1 % 2^bits else old index

theorem raster (w h aa cap bits stride : ℕ) (old : ℕ → ℕ) (fit : cap < 2^bits)
    (wide : (view w h aa).columns ≤ stride) :
    let v := view w h aa
    (∀ x y, x < v.columns → y < v.rows →
      sample v cap x y = outcome (CpuPixelOffset.screenSample v x y) cap ∧
      buffer v cap bits stride old (Raster.index stride y x) = cap) ∧
    (∀ i, v.columns ≤ i%stride ∨ v.rows ≤ i/stride → buffer v cap bits stride old i = old i) := by
  intro v
  constructor
  · intro x y hx hy
    have pixel := packed_pixel (inside (CpuPixelOffset.screenSample_contains v hx hy)) cap
    rw [show -1+(CpuPixelOffset.screenSample v x y + 1) = CpuPixelOffset.screenSample v x y by ring] at pixel
    have decoded : sample v cap x y = outcome (CpuPixelOffset.screenSample v x y) cap :=
      pixel.2.2.2.1
    have small := hx.trans_le wide
    have pos := Nat.zero_lt_of_lt small
    have col : Raster.index stride y x % stride = x := by
      simp [Raster.index,Nat.add_mod,Nat.mod_eq_of_lt small]
    have row : Raster.index stride y x / stride = y := by
      rw [Raster.index,Nat.add_comm,Nat.add_mul_div_right _ _ pos,Nat.div_eq_of_lt small,Nat.zero_add]
    refine ⟨decoded,?_⟩
    simp only [buffer,col,row,ite_eq_left (And.intro hx hy),decoded,pixel.2.2.2.2,Nat.mod_eq_of_lt fit]
  · intro i bad
    simp only [buffer]
    exact ite_eq_right (by omega)

end BasinFrame
end
end FractalSharkProofs.ReferenceOrbit.GPU
