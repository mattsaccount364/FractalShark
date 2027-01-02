module

public import FractalSharkProofs.ReferenceOrbit.HierarchicalEngines
public import FractalSharkProofs.ReferenceOrbit.GPU.Plan
public import FractalSharkProofs.ReferenceOrbit.ReturnMapChain
public import FractalSharkProofs.ReferenceOrbit.MT3.Precision
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

/-! The starting engine uses the original full width throughout. The actual
CPU input, destination and parameter may have three different widths. The
two CUDA products implement the same fused grid operation. -/
@[expose] public section

namespace FractalSharkProofs.ReferenceOrbit.HierarchicalReference

noncomputable section
open HierarchicalEngines HybridReturnMap HierarchicalReturnMap ReturnMapChain

variable {p q r : MPIR.Precision} {c x y : State p} {g : State r} {out : State q}

/-- One worker receives 2x before the real part can overwrite the old x.
The caller joins it before publishing either coordinate. Both jobs use the
same immutable input, parameter and destination width. -/
structure TwoStep (c : State p) (g : State r) (out : State q) : Prop where
  imaginary : ∃ doubled cross : Slot q,
    MPIR.Scale q 1 g.x.val doubled.val ∧ MPIR.Mul q doubled.val g.y.val cross.val ∧
    MPIR.Add q cross.val c.y.val out.y.val
  real : ∃ sum diff product : Slot q,
    MPIR.Add q g.x.val g.y.val sum.val ∧ MPIR.Sub q g.x.val g.y.val diff.val ∧
    MPIR.Mul q sum.val diff.val product.val ∧ MPIR.Add q product.val c.x.val out.x.val

theorem TwoStep.serial (h : TwoStep c g out) : SingleThreaded.Step c g out := by
  obtain ⟨_,_,dbl,mul,im⟩ := h.imaginary
  obtain ⟨_,_,_,plus,minus,prod,re⟩ := h.real
  exact ⟨_,_,_,_,_,dbl,mul,im,plus,minus,prod,re⟩

/-- Two square workers receive explicit MPIR copies. When narrowing, their
copies can clip an input. The caller forms xy and doubles *after* the product. -/
structure TeamStep (c : State p) (g : State r) (out : State q) : Prop where
  joined : ∃ a b xx yy xy twice difference : Slot q,
    MPIR.Set q g.x.val a.val ∧ MPIR.Set q g.y.val b.val ∧
    MPIR.Mul q a.val a.val xx.val ∧ MPIR.Mul q b.val b.val yy.val ∧
    MPIR.Mul q g.x.val g.y.val xy.val ∧ MPIR.MulUiTwo q xy.val twice.val ∧
    MPIR.Add q twice.val c.y.val out.y.val ∧ MPIR.Sub q xx.val yy.val difference.val ∧
    MPIR.Add q difference.val c.x.val out.x.val

theorem copied_square {x t z : MPIR.Limbs} (copy : MPIR.Set q x t) (mul : MPIR.Mul q t t z) :
    |z.value| ≤ |x.value * x.value| ∧
    |z.value-x.value*x.value| ≤ 5*q.errorUnit*|x.value*x.value| := by
  have cut : |t.value| ≤ |x.value| := by rw [copy]; exact MPIR.keep_abs_le _ _
  have smaller : |t.value*t.value| ≤ |x.value*x.value| := by
    simpa only [abs_mul] using mul_self_le_mul_self (abs_nonneg _) cut
  obtain ⟨size,rounding⟩ := MPIR.mul_bounds mul
  refine ⟨size.trans smaller, (abs_sub_le _ (t.value*t.value) _).trans ?_⟩
  have prod := mul_le_mul (MPIR.set_error copy)
    ((abs_add_le t.value x.value).trans (add_le_add cut le_rfl))
    (abs_nonneg _) (mul_nonneg q.errorUnit_pos.le (abs_nonneg _))
  rw [← abs_mul,show (t.value-x.value)*(t.value+x.value) = t.value*t.value-x.value*x.value by ring] at prod
  have e := rounding.trans (mul_le_mul_of_nonneg_left smaller
    (mul_nonneg (by norm_num) q.errorUnit_pos.le))
  rw [abs_mul] at e ⊢
  linarith only [e,prod]

/-- A possibly narrowed MT3 step includes the two job copies. At full
width the ordinary MT3 proof can use the sharper factor 9 directly. -/
theorem team_error (h : TeamStep c g out) :
    norm1 (out.value - (g.value^2+c.value)) ≤
      q.errorUnit * (11*norm1 g.value^2 + 2*norm1 c.value) := by
  obtain ⟨_,_,_,_,_,_,_,cx,cy,xx,yy,xy,dbl,im,diff,re⟩ := h.joined
  obtain ⟨bound,err⟩ := MPIR.mul_bounds xy
  simpa only [show (5:ℝ)+6 = 11 by norm_num] using
    expanded_step_error (old := g) (next := out) (c := c) 5
      (copied_square cx xx) (copied_square cy yy) ⟨bound,err.trans
        (mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_right (by norm_num)
          q.errorUnit_pos.le) (abs_nonneg _))⟩ dbl im diff re

/-- An MT3 step costs at most 368 destination units at radius four.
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

theorem mt2_noise (full : SingleThreaded.Step c x y) (body : TwoStep c g out)
    (hc : norm1 c.value ≤ 8) (hx : ‖x.value‖ ≤ 4)
    (hg : ‖g.value‖ ≤ 4) (width : q.bits ≤ p.bits) :
    ‖(out.value-g.value^2)-(y.value-x.value^2)‖ ≤ 2080*q.errorUnit :=
  st_noise full body.serial hc hx hg width

theorem mt3_against_st (full : SingleThreaded.Step c x y) (body : TeamStep c g out)
    (hc : norm1 c.value ≤ 8) (hx : ‖x.value‖ ≤ 4)
    (hg : ‖g.value‖ ≤ 4) (width : q.bits ≤ p.bits) :
    ‖(out.value-g.value^2)-(y.value-x.value^2)‖ ≤ 1408*q.errorUnit := by
  simpa only [show (1056:ℝ)+32*11 = 1408 by norm_num] using
    host_noise full (team_error body) (by norm_num) hc hx hg width

/-- MT3 as its own full-width target pays two copied-square
allowances. A smaller bound does not rank the actual errors at any
particular return. The runtime uses the common allowance across routes. -/
theorem mt3_noise (full : TeamStep c x y) (body : TeamStep c g out)
    (hc : norm1 c.value ≤ 8) (hx : ‖x.value‖ ≤ 4)
    (hg : ‖g.value‖ ≤ 4) (width : q.bits ≤ p.bits) :
    ‖(out.value-g.value^2)-(y.value-x.value^2)‖ ≤ 736*q.errorUnit := by
  have e := host_error (team_error full) (by norm_num) hc hx
  have f := host_error (team_error body) (by norm_num) hc hg
  have coarse := coarser width
  rw [unitAt_host] at coarse
  rw [show (out.value-g.value^2)-(y.value-x.value^2) =
    (out.value-(g.value^2+c.value))-(y.value-(x.value^2+c.value)) by ring]
  exact (sub_ball f e).trans (by linarith only [coarse])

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

/-- Width in 32-bit limbs. The caller first rejects oversized requests.
The power-of-two storage is a workspace. Only the active window determines
the precision of the next product. The smallest bucket enforces 129 words. -/
def storageWords (bits : ℕ) : ℕ := 2 ^ GPU.Plan.stages 8 (words bits)

def activeWindow (bits : ℕ) : ℕ :=
  min (storageWords bits) (max (storageWords bits / 2 + 1) (words bits))

theorem window_cover {bits : ℕ} (fits : bits ≤ 524288*32) (within : bits ≤ p.bits) :
    256 ≤ storageWords bits ∧ storageWords bits ≤ 524288 ∧
    storageWords bits / 2 < activeWindow bits ∧ activeWindow bits ≤ storageWords bits ∧
    bits ≤ deviceWidth p (activeWindow bits) ∧ deviceWidth p (activeWindow bits) ≤ p.bits := by
  have base := (GPU.Plan.minimal 8 (words bits) _).mp le_rfl
  have ceil : GPU.Plan.stages 8 (words bits) ≤ 19 :=
    (GPU.Plan.minimal ..).mpr ⟨by decide, by unfold words; norm_num; omega⟩
  have low : 256 ≤ storageWords bits :=
    Nat.pow_le_pow_right (by decide : 0 < 2) base.1
  have high : storageWords bits ≤ 524288 :=
    Nat.pow_le_pow_right (by decide : 0 < 2) ceil
  have ws : words bits ≤ storageWords bits := base.2
  have ok : words bits ≤ activeWindow bits := by unfold activeWindow; omega
  exact ⟨low,high,by unfold activeWindow; omega, min_le_left _ _,device_cover within ok⟩

/-- A full-width batch is charged at the host precision even if the
minimum hardware window forces extra digits. Padding never licenses
claiming extra accuracy for a partially active operand. -/
theorem full_window (fits : p.bits ≤ 524288*32) :
    deviceWidth p (activeWindow p.bits) = p.bits := by
  obtain ⟨_,_,_,_,lo,hi⟩ := window_cover fits le_rfl
  exact le_antisymm hi lo

/-- The engine is an index, never a label attached after checking a
residual. Both CUDA options must discharge the bucket, active parameter
and fused result obligations at the charged precision. -/
inductive Product (c : State p) : ℕ → Engine → ℂ → ℂ → Prop where
  | serial {r q : MPIR.Precision} {g : State r} {out : State q}
      (body : SingleThreaded.Step c g out) : Product c q.bits .st g.value out.value
  | pair {r q : MPIR.Precision} {g : State r} {out : State q}
      (body : TwoStep c g out) : Product c q.bits .mt2 g.value out.value
  | parallel {r q : MPIR.Precision} {g : State r} {out : State q}
      (body : TeamStep c g out) : Product c q.bits .team g.value out.value
  | gpu {e : Engine} {g : ℂ} {bucket active result : GPU.OutputGrid}
      (n : ℕ) (hardware : e = .gpuDirect ∨ e = .ntt)
      (hb : Wide (deviceWidth p n) bucket c.value)
      (ha : Wide (deviceWidth p n) active (bucket.store c.value))
      (ho : Wide (deviceWidth p n) result (GPU.fusedOrbit (active.store (bucket.store c.value)) g)) :
      Product c (deviceWidth p n) e g
        (result.store (GPU.fusedOrbit (active.store (bucket.store c.value)) g))

/-- A destination may use a different precision and formula from its
source. In the ordinary escape tail the bound grows quadratically with
the input magnitude. The factor 24 includes both GPU parameter loads. -/
theorem Product.error {bits : ℕ} {e : Engine} {a b : ℂ} (prod : Product c bits e a b)
    (hc : ‖c.value‖ ≤ 4) :
    ‖b-(a^2+c.value)‖ ≤ (64*‖a‖^2 + 24)*unitAt bits := by
  have hc' : norm1 c.value ≤ 8 := by
    unfold norm1
    linarith only [(Complex.abs_re_le_norm _).trans hc,(Complex.abs_im_le_norm _).trans hc]
  have cpu {r q : MPIR.Precision} {g : State r} {out : State q} {factor : ℝ}
      (body : norm1 (out.value - (g.value^2+c.value)) ≤
        q.errorUnit * (factor*norm1 g.value^2 + 2*norm1 c.value))
      (cost : factor ≤ 32) :
      ‖out.value-(g.value^2+c.value)‖ ≤ (64*‖g.value‖^2 + 24)*unitAt q.bits := by
    have h : norm1 g.value ^ 2 ≤ 2*‖g.value‖^2 := by
      rw [← Complex.normSq_eq_norm_sq, Complex.normSq_apply, norm1]
      nlinarith [sq_nonneg (|g.value.re| - |g.value.im|),sq_abs g.value.re,sq_abs g.value.im]
    rw [unitAt_host,mul_comm _ q.errorUnit]
    refine (Complex.norm_le_abs_re_add_abs_im _).trans
      (body.trans (mul_le_mul_of_nonneg_left ?_ q.errorUnit_pos.le))
    linarith only [hc',h,mul_le_mul_of_nonneg_right cost (sq_nonneg (norm1 g.value))]
  cases prod with
  | serial h => exact cpu (SingleThreaded.step_error h) le_rfl
  | pair h => exact cpu (SingleThreaded.step_error h.serial) le_rfl
  | parallel h => exact cpu (team_error h) (by norm_num)
  | @gpu e g bucket active result n _ hb ha ho =>
    obtain ⟨cg,load⟩ := parameter_load hc hb ha
    have h := (wide_store ho).2
    rw [GPU.fusedOrbit_eq] at h ⊢
    let v := active.store (bucket.store c.value)
    have size : ‖a^2 + v‖ ≤ ‖a‖^2 + 4 := by
      apply (norm_add_le _ _).trans
      rw [norm_pow]
      exact add_le_add le_rfl cg
    rw [show result.store (a^2+v)-(a^2+c.value) =
      result.store (a^2+v)-(a^2+v)+(v-c.value) by ring]
    refine ((norm_add_le _ _).trans (add_le_add h load)).trans ?_
    have pos := (unitAt_pos (deviceWidth p n)).le
    linarith only [mul_le_mul_of_nonneg_left size (mul_nonneg (by norm_num : (0:ℝ) ≤ 2) pos),
      mul_nonneg (sq_nonneg ‖a‖) pos]

/-- Either engine can be the original full-width comparison, whichever
is actually selected at the start. The common 4096 allowance covers both
sides even across a switch. The scale is one in the map domain. -/
theorem Product.scaled {bits : ℕ} {e target : Engine} {a b u v : ℂ} {scale : ℝ}
    (prod : Product c bits e a b) (full : Product c p.bits target u v)
    (hc : ‖c.value‖ ≤ 4) (hs : 1 ≤ scale) (hx : ‖u‖ ≤ 4*scale) (ha : ‖a‖ ≤ 4*scale)
    (width : bits ≤ p.bits) :
    ‖(b-a^2)-(v-u^2)‖ ≤ 2^12*unitAt bits*scale^2 := by
  have side {x y : ℂ} {n : ℕ} {engine : Engine}
      (h : Product c n engine x y) (small : ‖x‖ ≤ 4*scale) (hn : unitAt n ≤ unitAt bits) :
      ‖y-(x^2+c.value)‖ ≤ 2048*unitAt bits*scale^2 := by
    have upper : 64*‖x‖^2 + 24 ≤ 2048*scale^2 := by
      linarith only [pow_le_pow_left₀ (norm_nonneg _) small 2, pow_le_pow_left₀ zero_le_one hs 2]
    refine (h.error hc).trans ?_
    rw [mul_right_comm (2048:ℝ)]
    exact mul_le_mul upper hn (unitAt_pos _).le (by positivity)
  have coarse := coarser width
  rw [← unitAt_host] at coarse
  rw [show (b-a^2)-(v-u^2) = (b-(a^2+c.value))-(v-(u^2+c.value)) by ring]
  exact (sub_ball (side prod ha le_rfl) (side full hx coarse)).trans (by apply le_of_eq; ring)

theorem Product.noise {bits : ℕ} {e target : Engine} {a b u v : ℂ} (prod : Product c bits e a b)
    (full : Product c p.bits target u v) (hc : ‖c.value‖ ≤ 4) (hx : ‖u‖ ≤ 4)
    (ha : ‖a‖ ≤ 4) (width : bits ≤ p.bits) :
    ‖(b-a^2)-(v-u^2)‖ ≤ 2^12*unitAt bits := by
  simpa using prod.scaled full hc (le_refl 1) (by simpa) (by simpa) width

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
  scale : ℝ
  unit : 1 ≤ scale
  inside : ‖a.value‖+a.error ≤ 4*scale

variable {a b : Point} {choice : Choice} {e : Engine}

theorem Transition.manual {expected : Engine}
    (h : Transition (.pin expected) c e a b) : e = expected :=
  Attempt.manual (a := .reference h.stage) h.selected

theorem from_center {z : ℕ → ℂ} (prev : a.valid z) :
    ‖z a.index‖ ≤ ‖a.value‖ + a.error := by
  simpa using (sub_ball (le_refl ‖a.value‖) prev)

def Transition.ordinary (h : Transition choice c e a b) {s : ℕ → ℂ} {target : Engine}
    (full : Product c p.bits target (s a.index) (s b.index)) (hc : ‖c.value‖ ≤ 4)
    (prev : a.valid s)
    (charge : (2*(‖a.value‖+a.error)+a.error)*a.error + 2^12*unitAt h.bits*h.scale^2 ≤ b.error) :
    Ordinary s a b where
  next := h.index
  magnitude := ‖a.value‖ + a.error
  noise := 2^12*unitAt h.bits*h.scale^2
  bound := from_center prev
  residual := h.product.scaled full hc h.unit ((from_center prev).trans h.inside)
    ((le_add_of_nonneg_right ((norm_nonneg _).trans prev)).trans h.inside) h.range
  cover := charge

end
end FractalSharkProofs.ReferenceOrbit.HierarchicalReference
