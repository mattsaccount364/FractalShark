module
public import FractalSharkProofs.ReferenceOrbit.GPU.Research.FrontierCosts
public import FractalSharkProofs.ReferenceOrbit.GPU.Research.BuilderAccuracy
public import FractalSharkProofs.ReferenceOrbit.GPU.Research.RowPlan
public import FractalSharkProofs.ReferenceOrbit.GPU.Research.RowResidual
import Mathlib.Tactic.Ring

/-! Exact LA v2 reuse, quadratic residuals and the cost of completing a
certified batch. Timings are inputs. These tests do not infer margins
from agreement between two builders. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.GPU.Research.RepairCosts

-- Rows update len times but read len+1 samples including the endpoint.
-- A compiler may fold this check into the immutable page range check.
def reusable (key : Bool) (dirty start len : ℕ) :=
  RowPlan.stable key dirty start (len+1)

theorem boundary (key : Bool) (dirty start len : ℕ) :
    reusable key dirty start len = true ↔ key = true ∧ start+len < dirty := by
  simp only [reusable,RowPlan.stable,Bool.and_eq_true,decide_eq_true_eq]
  rw [← Nat.add_assoc]
  rfl

theorem lastRead : RowPlan.stable true 256 252 4 = true ∧
    reusable true 256 252 4 = false ∧ reusable true 257 252 4 = true := by decide

noncomputable section
open LAv2Handoff

private theorem same (a b : ℕ → ℂ) (tail : ℕ) (eq : ∀ i ≤ tail, a i = b i) :
    coefficients a tail = coefficients b tail := by
  induction tail with
  | zero => rfl
  | succ t ih =>
    rw [coefficients,coefficients,ih (fun i h => eq i (by omega)),eq (t+1) le_rfl]

-- For finite arithmetic, preserve the same ordered tree and rounding.
-- The exact row theorem alone cannot replace detector state validation.
theorem reuse (a b : ℕ → ℂ) (key : Bool) (dirty start tail : ℕ)
    (valid : reusable key dirty start (tail+1) = true) (clean : ∀ i < dirty, a i = b i)
    (delta dc : ℂ) :
    key = true ∧
    linearDelta (fun i => a (start+i)) delta dc tail =
      linearDelta (fun i => b (start+i)) delta dc tail ∧
    a (start+(tail+1)) = b (start+(tail+1)) := by
  obtain ⟨identity,h⟩ := (boundary ..).mp valid
  refine ⟨identity,?_,clean _ h⟩
  unfold linearDelta
  rw [same _ (fun i => b (start+i)) tail (fun i hi => clean _ (by omega))]
  simp only [clean (start+0) (by omega)]

-- An entire *ordered* tail of an LA row. l is the linear delta after
-- Prepare and q is its first correction. e is the exact residual from
-- the incoming state, finite operations and all previous omissions.
def second (dc : ℂ) : List ℂ → ℂ → ℂ → ℂ
  | [], l, q => l+q
  | z::zs, l, q => second dc zs (2*z*l+dc) (2*z*q+l^2)

def loss (dc : ℂ) : List ℂ → ℂ → ℂ → ℂ → ℂ
  | [], _, _, e => e
  | z::zs, l, q, e => loss dc zs (2*z*l+dc) (2*z*q+l^2)
      (2*z*e+(q+e)*(2*l+q+e))

theorem residual (dc : ℂ) (zs : List ℂ) (l q e : ℂ) :
    RowResidual.integrate dc true zs (l+q+e) - second dc zs l q = loss dc zs l q e := by
  induction zs generalizing l q e with
  | nil => simp [RowResidual.integrate,second,loss]
  | cons z zs ih =>
    rw [RowResidual.integrate,second,loss,← ih]
    simp only [ite_true]
    congr 2
    ring

-- A finite implementation need only bound its deviation from the ideal
-- second-order row. The input error is already present in loss.
theorem repair (dc : ℂ) (zs : List ℂ) (l e out : ℂ) (fee : ℝ)
    (localBound : ‖out-second dc zs l 0‖ ≤ fee) :
    ‖out-RowResidual.integrate dc true zs (l+e)‖ ≤ fee + ‖loss dc zs l 0 e‖ := by
  rw [← residual,add_zero,norm_sub_rev _ (second ..)]
  simpa only [dist_eq_norm] using (dist_triangle out (second dc zs l 0)
    (RowResidual.integrate dc true zs (l+e))).trans
      (add_le_add_left (by simpa only [dist_eq_norm] using localBound) _)

end

-- Exclusive costs for a batch, in a single time unit. Warps and retries
-- count issued groups over the batch, not the number of failing lanes.
structure Batch where
  common : ℕ
  hits : ℕ
  misses : ℕ
  table : ℕ
  lookup : ℕ
  frame : ℕ
  warps : ℕ
  retries : ℕ
  deriving Repr

def Batch.known (b : Batch) :=
  b.common + b.misses*b.table + (b.hits+b.misses)*(b.lookup+b.frame)

def Batch.time (b : Batch) (check replay : ℕ) :=
  b.known + b.warps*check + b.retries*replay

def ceiling (total : ℕ) (b : Batch) (replay : ℕ) :=
  DecisionCosts.cap total (b.known+b.retries*replay) b.warps

theorem profit (total : ℕ) (b : Batch) (check replay : ℕ) (issued : 0 < b.warps) :
    (ceiling total b replay).any (check ≤ ·) = true ↔
    100 * b.time check replay ≤ 95 * total := by
  rw [ceiling,DecisionCosts.priced _ _ _ _ issued,Batch.time,add_right_comm]

-- A failed certificate retains all fast path charges. A cold miss can
-- include a parallel construction, invalidation and a fresh upload.
def retryLimit (total : ℕ) (b : Batch) (check replay : ℕ) :=
  DecisionCosts.cap total (b.known+b.warps*check) replay

theorem retries (total : ℕ) (b : Batch) (check replay : ℕ) (paid : 0 < replay) :
    (retryLimit total b check replay).any (b.retries ≤ ·) = true ↔
      100 * b.time check replay ≤ 95 * total := by
  rw [retryLimit,DecisionCosts.priced _ _ _ _ paid,Batch.time,mul_comm replay]

-- The merge time is part of stage zero. Only the non-merge detector
-- slice and composition can be split in this optimistic work bound.
def parallel (stage merge compose other upload workers : ℕ) :=
  merge + (stage-merge+workers-1)/workers + (compose+workers-1)/workers + other + upload

theorem serial (s m c t u : ℕ) (valid : m ≤ s) :
    parallel s m c t u 1 = s+c+t+u := by
  simp [parallel]
  omega

-- Impossible even with free construction and free verification if the
-- unchanged shared work plus the per-frame floor consumes the budget.
theorem floor (total : ℕ) (b : Batch) (check replay : ℕ)
    (heavy : 95*total < 100*(b.common+(b.hits+b.misses)*b.frame)) :
    95*total < 100*b.time check replay := by
  unfold Batch.time Batch.known
  rw [Nat.mul_add _ b.lookup b.frame]
  omega

end FractalSharkProofs.ReferenceOrbit.GPU.Research.RepairCosts
