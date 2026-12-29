module

public import FractalSharkProofs.ReferenceOrbit.AdaptiveEngines
public import FractalSharkProofs.ReferenceOrbit.ReturnMapChain
public import FractalSharkProofs.ReferenceOrbit.MT3.Precision
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

/-! The serial oracle uses the original full width throughout. The actual
CPU input, destination and parameter may have three different widths. The
two CUDA products implement the same fused grid operation. -/
@[expose] public section

namespace FractalSharkProofs.ReferenceOrbit.AdaptiveReference

noncomputable section
open AdaptiveEngines HybridReturnMap AdaptiveReturnMap ReturnMapChain

variable {p q r : MPIR.Precision} {c x y : State p} {g : State r} {out : State q}

/-- The workers read the same immutable input and store into distinct slots.
Unlike ordinary MT3, no copy into smaller job buffers precedes the squares.
All truncation here occurs at the destination grid of each operation. -/
structure TeamStep (c : State p) (g : State r) (out : State q) : Prop where
  joined : ∃ xx yy xy twice difference : Slot q,
    MPIR.Mul q g.x.val g.x.val xx.val ∧ MPIR.Mul q g.y.val g.y.val yy.val ∧
    MPIR.Mul q g.x.val g.y.val xy.val ∧ MPIR.MulUiTwo q xy.val twice.val ∧
    MPIR.Add q twice.val c.y.val out.y.val ∧ MPIR.Sub q xx.val yy.val difference.val ∧
    MPIR.Add q difference.val c.x.val out.x.val

theorem team_error (h : TeamStep c g out) :
    norm1 (out.value - (g.value^2+c.value)) ≤
      q.errorUnit * (9*norm1 g.value^2 + 2*norm1 c.value) := by
  obtain ⟨_,_,_,_,_,xx,yy,xy,dbl,im,diff,re⟩ := h.joined
  simpa only [show (3:ℝ)+6 = 9 by norm_num] using
    expanded_step_error (old := g) (next := out) (c := c) 3
      (MPIR.mul_bounds xx) (MPIR.mul_bounds yy) (MPIR.mul_bounds xy) dbl im diff re

/-- An MT3 step costs at most 304 destination units at radius four.
The serial formula needs 1040. Neither estimate assumes monotonic width. -/
theorem host_error {factor : ℝ}
    (raw : norm1 (out.value - (g.value^2+c.value)) ≤
      q.errorUnit * (factor*norm1 g.value^2 + 2*norm1 c.value))
    (positive : 0 ≤ factor) (hc : norm1 c.value ≤ 8) (hg : ‖g.value‖ ≤ 4) :
    ‖out.value-(g.value^2+c.value)‖ ≤ (32*factor + 16)*q.errorUnit := by
  have square : norm1 g.value ^ 2 ≤ 2*‖g.value‖^2 := by
    rw [← Complex.normSq_eq_norm_sq, Complex.normSq_apply, norm1]
    nlinarith [sq_nonneg (|g.value.re| - |g.value.im|),sq_abs g.value.re,sq_abs g.value.im]
  have bound : norm1 g.value ^ 2 ≤ 32 := by
    linarith only [square,pow_le_pow_left₀ (norm_nonneg _) hg 2]
  rw [mul_comm _ q.errorUnit]
  refine (Complex.norm_le_abs_re_add_abs_im _).trans
    (raw.trans (mul_le_mul_of_nonneg_left ?_ q.errorUnit_pos.le))
  linarith only [mul_le_mul_of_nonneg_left bound positive,hc]

theorem coarser {bits : ℕ} (h : bits ≤ p.bits) : p.errorUnit ≤ unitAt bits := by
  rw [MPIR.Precision.errorUnit_eq, unitAt]
  exact zpow_le_zpow_right₀ (by norm_num) (by omega)

/-- Both host formulas read the original parameter without a new load.
The discrepancy is against the finite ST recurrence, including its own
rounding, at two potentially different centers. -/
theorem host_noise {factor : ℝ} (full : SingleThreaded.Step c x y)
    (raw : norm1 (out.value - (g.value^2+c.value)) ≤
      q.errorUnit * (factor*norm1 g.value^2 + 2*norm1 c.value))
    (positive : 0 ≤ factor) (hc : norm1 c.value ≤ 8) (hx : ‖x.value‖ ≤ 4)
    (hg : ‖g.value‖ ≤ 4) (width : q.bits ≤ p.bits) :
    ‖(out.value-g.value^2)-(y.value-x.value^2)‖ ≤ (1056+32*factor)*q.errorUnit := by
  have whole := CertifiedReturnMap.step_noise full hx
  have small := host_error raw positive hc hg
  have coarse := coarser width
  rw [unitAt_host] at coarse
  rw [show (out.value-g.value^2)-(y.value-x.value^2) =
    (out.value-(g.value^2+c.value))-(y.value-(x.value^2+c.value)) by ring]
  exact (sub_ball small whole).trans (by
    linarith only [coarse,mul_le_mul_of_nonneg_left hc p.errorUnit_pos.le])

theorem st_noise (full : SingleThreaded.Step c x y) (body : SingleThreaded.Step c g out)
    (hc : norm1 c.value ≤ 8) (hx : ‖x.value‖ ≤ 4)
    (hg : ‖g.value‖ ≤ 4) (width : q.bits ≤ p.bits) :
    ‖(out.value-g.value^2)-(y.value-x.value^2)‖ ≤ 2080*q.errorUnit := by
  simpa only [show (1056:ℝ)+32*32 = 2080 by norm_num] using
    host_noise full (SingleThreaded.step_error body) (by norm_num) hc hx hg width

theorem mt3_noise (full : SingleThreaded.Step c x y) (body : TeamStep c g out)
    (hc : norm1 c.value ≤ 8) (hx : ‖x.value‖ ≤ 4)
    (hg : ‖g.value‖ ≤ 4) (width : q.bits ≤ p.bits) :
    ‖(out.value-g.value^2)-(y.value-x.value^2)‖ ≤ 1344*q.errorUnit := by
  simpa only [show (1056:ℝ)+32*9 = 1344 by norm_num] using
    host_noise full (team_error body) (by norm_num) hc hx hg width

/-- A resident capture can retain more active words than requested.
Charge the smaller of the actual device width and the full host width,
including the 129-word minimum on the smallest GPU family. -/
def deviceWidth (p : MPIR.Precision) (activeWords : ℕ) := min (32*activeWords) p.bits

theorem device_cover {bits activeWords : ℕ} (within : bits ≤ p.bits)
    (covers : words bits ≤ activeWords) :
    bits ≤ deviceWidth p activeWords ∧ deviceWidth p activeWords ≤ p.bits := by
  unfold words at covers
  unfold deviceWidth
  omega

/-- The engine is an index, never a label attached after checking a
residual. Both CUDA options must discharge the bucket, active parameter
and fused result obligations at the charged precision. -/
inductive Product (c : State p) : ℕ → Engine → ℂ → ℂ → Prop where
  | serial {r q : MPIR.Precision} {g : State r} {out : State q}
      (body : SingleThreaded.Step c g out) : Product c q.bits .st g.value out.value
  | parallel {r q : MPIR.Precision} {g : State r} {out : State q}
      (body : TeamStep c g out) : Product c q.bits .team g.value out.value
  | gpu {e : Engine} {g : ℂ} {bucket active result : GPU.OutputGrid}
      (n : ℕ) (hardware : e = .gpuDirect ∨ e = .ntt)
      (hb : Wide (deviceWidth p n) bucket c.value)
      (ha : Wide (deviceWidth p n) active (bucket.store c.value))
      (ho : Wide (deviceWidth p n) result (GPU.fusedOrbit (active.store (bucket.store c.value)) g)) :
      Product c (deviceWidth p n) e g
        (result.store (GPU.fusedOrbit (active.store (bucket.store c.value)) g))

theorem Product.noise {bits : ℕ} {e : Engine} {a b : ℂ} (prod : Product c bits e a b)
    (full : SingleThreaded.Step c x y) (hc : ‖c.value‖ ≤ 4) (hx : ‖x.value‖ ≤ 4)
    (ha : ‖a‖ ≤ 4) (width : bits ≤ p.bits) :
    ‖(b-a^2)-(y.value-x.value^2)‖ ≤ 2^12*unitAt bits := by
  have hc' : norm1 c.value ≤ 8 := by
    unfold norm1
    linarith only [(Complex.abs_re_le_norm _).trans hc,(Complex.abs_im_le_norm _).trans hc]
  cases prod with
  | @serial _ dest _ _ h =>
    rw [unitAt_host]
    exact (st_noise full h hc' hx ha width).trans
      (mul_le_mul_of_nonneg_right (by norm_num) dest.errorUnit_pos.le)
  | @parallel _ dest _ _ h =>
    rw [unitAt_host]
    exact (mt3_noise full h hc' hx ha width).trans
      (mul_le_mul_of_nonneg_right (by norm_num) dest.errorUnit_pos.le)
  | gpu _ _ hb active ho => exact gpu_stage full hc hx ha (coarser width) hb active ho

/-- The scheduler sees the original request before host limb rounding.
The actual grid may cover the proposed width strictly, and determines
the outward charge together with the inherited uncertainty. -/
structure Transition (choice : Choice) (c : State p) (e : Engine) (a b : Point) where
  stage : ReferenceStage
  selected : stage.run choice = some e
  full : p = MPIR.Precision.ofRequestedBits stage.full
  bits : ℕ
  covers : stage.bits ≤ bits
  range : bits ≤ p.bits
  product : Product c bits e a.value b.value
  index : b.index = a.index+1
  inside : ‖a.value‖+a.error ≤ 4
  charge : (2*(‖a.value‖+a.error)+a.error)*a.error + 2^12*unitAt bits ≤ b.error

variable {a b : Point} {choice : Choice} {e : Engine}

theorem Transition.manual {expected : Engine}
    (h : Transition (.pin expected) c e a b) : e = expected :=
  Attempt.manual (a := .reference h.stage) h.selected

theorem from_center {z : ℕ → ℂ} (prev : a.valid z) :
    ‖z a.index‖ ≤ ‖a.value‖ + a.error := by
  simpa using (sub_ball (le_refl ‖a.value‖) prev)

def Transition.ordinary (h : Transition choice c e a b) {s : ℕ → State p}
    (full : SingleThreaded.Step c (s a.index) (s b.index)) (hc : ‖c.value‖ ≤ 4)
    (prev : a.valid (fun i => (s i).value)) : Ordinary (fun i => (s i).value) a b where
  next := h.index
  magnitude := ‖a.value‖ + a.error
  noise := 2^12*unitAt h.bits
  bound := from_center prev
  residual := h.product.noise full hc ((from_center prev).trans h.inside)
    ((le_add_of_nonneg_right ((norm_nonneg _).trans prev)).trans h.inside) h.range
  cover := h.charge

end
end FractalSharkProofs.ReferenceOrbit.AdaptiveReference
