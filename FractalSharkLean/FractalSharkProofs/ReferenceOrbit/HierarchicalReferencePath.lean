module

public import FractalSharkProofs.ReferenceOrbit.HierarchicalReferenceSegments
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

/-! Route one successful Hierarchical attempt from the selected finite reference
to the checked samples. Only ordinary recurrences consume engine decisions.
Projection, block evaluation, replay and precision transfer are separate.
The proof covers a stopped prefix of a longer proposed block. -/
@[expose] public section

namespace FractalSharkProofs.ReferenceOrbit.HierarchicalReference

noncomputable section
open HierarchicalEngines HierarchicalReturnMap ReturnMapChain ReturnMapGeometry
open InterpolatedReturnMap (Published)

/-- The host copies both parameters. The GPU loads through its storage
bucket and the actual active prefix. The seed is already a finite value. -/
inductive Seed {p : MPIR.Precision} (c : State p) : Engine → ℂ → Prop where
  | host {e : Engine} {s : State p} (cpu : e = .st ∨ e = .mt2 ∨ e = .team)
      (x : MPIR.Set p c.x.val s.x.val) (y : MPIR.Set p c.y.val s.y.val) :
      Seed c e s.value
  | device {e : Engine} {bucket active : GPU.OutputGrid}
      (hardware : e = .gpuDirect ∨ e = .ntt)
      (hb : HybridReturnMap.Wide p.bits bucket c.value)
      (ha : HybridReturnMap.Wide p.bits active (bucket.store c.value)) :
      Seed c e (active.store (bucket.store c.value))

theorem Seed.error {p : MPIR.Precision} {c : State p} {e : Engine} {v : ℂ}
    (seed : Seed c e v) (small : ‖c.value‖ ≤ 4) : ‖v-c.value‖ ≤ 16*p.errorUnit := by
  cases seed with
  | host _ x y =>
    rw [firstState_eq x y,sub_self,norm_zero]
    exact mul_nonneg (by norm_num) p.errorUnit_pos.le
  | device _ hb ha =>
    simpa only [HybridReturnMap.unitAt_host] using (HybridReturnMap.parameter_load small hb ha).2

/-- The actual first engine fixes the comparison, even when the live
trajectory changes engines. MT2 preserves ST operations. MT3 uses its
own copied squares. Both GPU engines use the same fused grid relation. -/
structure FullReference where
  p : MPIR.Precision
  last : ℕ
  inputX : MPIR.Limbs
  inputY : MPIR.Limbs
  c : State p
  copyX : MPIR.Set p inputX c.x.val
  copyY : MPIR.Set p inputY c.y.val
  size : ‖c.value‖ ≤ 4
  engine : Engine
  z : ℕ → ℂ
  zero : z 0 = 0
  first : Seed c engine (z 1)
  steps : ∀ i, 1 ≤ i → i < last → Product c p.bits engine (z i) (z (i+1))

def FullReference.noise (t : FullReference) : ℝ := 2^12*t.p.errorUnit

/-- Reserve half of the uniform allowance for each of the two visits
used in a difference. One visit can be the parameter load at zero. -/
theorem FullReference.stepBound (t : FullReference) {i : ℕ} (hi : i < t.last)
    (small : ‖t.z i‖ ≤ 4) :
    ‖t.z i*t.z i+t.c.value-t.z (i+1)‖ ≤ t.noise / 2 := by
  rw [← sq,norm_sub_rev,noise,mul_div_right_comm]
  rcases Nat.eq_zero_or_pos i with rfl | pos
  · simp only [t.zero,zero_pow (by decide : (2:ℕ) ≠ 0),zero_add]
    exact (t.first.error t.size).trans (mul_le_mul_of_nonneg_right (by norm_num) t.p.errorUnit_pos.le)
  have bound := (t.steps i pos hi).error t.size
  rw [HybridReturnMap.unitAt_host] at bound
  refine bound.trans (mul_le_mul_of_nonneg_right ?_ t.p.errorUnit_pos.le)
  linarith only [pow_le_pow_left₀ (norm_nonneg _) small 2]

theorem FullReference.source (t : FullReference) : Source t.c.value t.z t.noise t.last := by
  have h : 0 ≤ t.noise := mul_nonneg (by norm_num) t.p.errorUnit_pos.le
  exact ⟨t.zero,h,fun _ hi small => (t.stepBound hi small).trans (half_le_self h)⟩

/-- Both passages use the same finite parameter and the same full-width
target. Subtracting their two rounded recurrences cancels the parameter,
but the two rounding residuals are charged independently. -/
theorem FullReference.difference (t : FullReference) {a b : ℕ} (ha : a < t.last)
    (hb : b < t.last) (sa : ‖t.z a‖ ≤ 4) (sb : ‖t.z b‖ ≤ 4) :
    ‖t.z (b+1)-t.z (a+1)-(2*t.z a+(t.z b-t.z a))*(t.z b-t.z a)‖ ≤ t.noise := by
  rw [show t.z (b+1)-t.z (a+1)-(2*t.z a+(t.z b-t.z a))*(t.z b-t.z a) =
    (t.z a*t.z a+t.c.value-t.z (a+1))-(t.z b*t.z b+t.c.value-t.z (b+1)) by ring]
  exact (norm_sub_le _ _).trans
    ((add_le_add (t.stepBound ha sa) (t.stepBound hb sb)).trans (add_halves _).le)

/-- The same tape can serve a new visit at any offset b. The runtime's
interior size test closes the induction: it establishes the finite step
premise for the next row without having to observe the skipped orbit.
Only the inputs to the recurrence have to lie inside radius four. -/
theorem FullReference.visit (t : FullReference) {domain : ℝ} (fit : Training domain)
    (a b : ℕ) (old : a+fit.rows ≤ t.last) (new : b+fit.rows ≤ t.last)
    (base : ∀ i < fit.rows, fit.s i = t.z (a+i))
    (u : ℂ) (inside : ‖u‖ ≤ domain)
    (initial : ‖t.z b-t.z a-fit.atInput u 0‖ ≤ fit.scaled 0*‖u‖+fit.floor 0)
    (room : ∀ i < fit.rows, fit.z i + ((fit.slope i+fit.scaled i)*domain + fit.floor i) ≤ 4)
    (budget : ∀ i < fit.rows, t.noise ≤ fit.σ i) :
    (∀ i < fit.rows, ‖t.z (b+i)-t.z (a+i)‖ ≤ (fit.slope i+fit.scaled i)*domain + fit.floor i) ∧
    ‖t.z (b+fit.rows)-t.z (a+fit.rows)-fit.atInput u fit.rows‖ ≤
      fit.scaled fit.rows*‖u‖+fit.floor fit.rows := by
  let d := fun i => t.z (b+i)-t.z (a+i)
  have advance (i : ℕ) (hi : i < fit.rows)
      (h : ‖d i-fit.atInput u i‖ ≤ fit.scaled i*‖u‖+fit.floor i) :
      ‖d (i+1)-(2*fit.s i+d i)*d i‖ ≤ fit.σ i := by
    have size := fit.size i hi
    rw [base i hi] at size ⊢
    obtain ⟨pos,value⟩ := (fit.row i hi).norm inside
    have radius := variation inside pos (fit.positive _ hi.le) value h
    have sum := (add_le_add size radius).trans (room i hi)
    have sa := (le_add_of_nonneg_right (norm_nonneg (d i))).trans sum
    have sb : ‖t.z (b+i)‖ ≤ 4 := by
      rw [show t.z (b+i) = t.z (a+i)+d i by unfold d; ring]
      exact (norm_add_le _ _).trans sum
    simpa only [d,← Nat.add_assoc] using
      (t.difference (by omega) (by omega) sa sb).trans (budget i hi)
  apply fit.reuse u d inside initial
  intro i hi
  apply advance i hi
  induction i with
  | zero => exact initial
  | succ i ih =>
    have lt : i < fit.rows := Nat.lt_of_succ_lt hi
    obtain ⟨pos,value⟩ := (fit.row i lt).norm inside
    exact (fit_step (fit.size i lt) inside pos (fit.positive _ lt.le) (fit.base i lt)
      value (ih lt) (advance i lt (ih lt)) ((fit.row i lt).residual inside)).trans
      (add_le_add (mul_le_mul_of_nonneg_right (fit.scaledUp i lt) (norm_nonneg _)) (fit.floorUp i lt))

/-- A finite target outside the fitting disk cannot return to it.
The weakest MPIR precision already gives an error unit below 1/256,
including for either fused device formula. -/
theorem FullReference.escape (t : FullReference) {i : ℕ} (hi : i < t.last)
    (out : 4 < ‖t.z i‖) : 4 < ‖t.z (i+1)‖ := by
  have pos : 1 ≤ i := Nat.one_le_iff_ne_zero.mpr (by
    rintro rfl
    norm_num [t.zero] at out)
  have small : t.p.errorUnit ≤ 1/256 := by
    have minLimbs := t.p.min_limbs
    calc
      t.p.errorUnit ≤ MPIR.grid (-1) := MPIR.grid_mono (by omega)
      _ ≤ 1/256 := by norm_num [MPIR.grid,MPIR.radix]
  have err := (t.steps i pos hi).error t.size
  rw [HybridReturnMap.unitAt_host] at err
  have bound := err.trans (mul_le_mul_of_nonneg_left small (by positivity))
  have dist : ‖t.z i‖^2 ≤ ‖t.z (i+1)‖ + ‖t.c.value‖ + ‖t.z (i+1)-((t.z i)^2+t.c.value)‖ := by
    have diff := norm_sub_le (t.z (i+1) - t.c.value) (t.z (i+1) - ((t.z i)^2+t.c.value))
    rw [show t.z (i+1) - t.c.value - (t.z (i+1)-((t.z i)^2+t.c.value)) = (t.z i)^2 by ring,
      norm_pow] at diff
    exact diff.trans (add_le_add (norm_sub_le _ _) le_rfl)
  linarith only [bound,dist,t.size,pow_le_pow_left₀ (by norm_num) out.le 2]

/-- An observed input disk at a proposed interpolation start suffices
to recover the bounded target prefix. Ordinary final escape rows may
lie outside that disk and still have valid scaled projection evidence. -/
theorem FullReference.before (t : FullReference) {n : ℕ} (last : n ≤ t.last)
    (inside : ‖t.z n‖ ≤ 4) : Trace t.c.value t.z t.noise n := by
  induction n with
  | zero => exact ⟨t.zero,t.source.nonneg,fun i hi => by omega⟩
  | succ n ih =>
    have prev : ‖t.z n‖ ≤ 4 :=
      le_of_not_gt fun out => inside.not_gt (t.escape last out)
    exact t.source.advance (ih (by omega) prev) last prev

variable {t : FullReference} {fmt : SampleConversion.Format} {w : ℕ → ℂ} {a b : Point}
  {choice : Choice} {e : Engine} {engines : List Engine}

/-- Full-width equality is a property of the arithmetic schedule.
An MT2 worker can replace the imaginary product of ST. An MT3 square
cannot. Direct and NTT implement the same active GPU arithmetic. -/
def formula : Engine → Engine
  | .mt2 => .st
  | .ntt => .gpuDirect
  | other => other

/-- In addition to the general discrepancy charge, a full-width step
may be deterministic on the exact input or rejoin via the two cells.
The two equations for run are the backend determinism obligation. -/
inductive StepGuard (t : FullReference) {choice : Choice} {e : Engine} {a b : Point}
    (op : Transition choice t.c e a b) : Prop where
  | transport (charge : (2*(‖a.value‖+a.error)+a.error)*a.error +
      2^12*HybridReturnMap.unitAt op.bits*op.scale^2 ≤ b.error)
  | same (schedule : formula e = formula t.engine) (width : op.bits = t.p.bits)
      (exact : a.error = 0) (run : ℂ → ℂ) (live : b.value = run a.value)
      (target : t.z b.index = run (t.z a.index)) (nonneg : 0 ≤ b.error)
  | relock (schedule : formula e = formula t.engine) (width : op.bits = t.p.bits)
      (both : Rejoin b.value (t.z b.index)) (nonneg : 0 ≤ b.error)

theorem StepGuard.valid {op : Transition choice t.c e a b} (guard : StepGuard t op)
    (full : Product t.c t.p.bits t.engine (t.z a.index) (t.z b.index))
    (prev : a.valid t.z) : b.valid t.z := by
  cases guard with
  | transport charge => exact (op.ordinary full t.size prev charge).valid prev
  | same _ _ exact run live target nonneg =>
    have start : a.value = t.z a.index := by
      apply sub_eq_zero.mp
      exact norm_eq_zero.mp (le_antisymm (prev.trans exact.le) (norm_nonneg _))
    simpa only [Point.valid,live,target,start,sub_self,norm_zero] using nonneg
  | relock _ _ both nonneg =>
    show ‖b.value - t.z b.index‖ ≤ _
    rw [both.equal,sub_self,norm_zero]
    exact nonneg

/-- Every reused interior row has its own enlarged disk. The norm test
also licenses extension of the target trace up to the next block endpoint. -/
structure Protected (fmt : SampleConversion.Format) (z : ℕ → ℂ) (i : ℕ) (word : ℂ) where
  center : ℂ
  radius : ℝ
  earlier : ℕ
  past : earlier < i
  inherited : ℝ
  row : History z earlier center inherited
  displacement : ℝ
  changed : ‖z i-z earlier‖ ≤ displacement
  up : inherited+displacement ≤ radius
  safe : ‖center‖+radius ≤ 4
  real : RendererGate fmt center.re radius word.re
  imag : RendererGate fmt center.im radius word.im

theorem Protected.sound {i : ℕ} {z : ℕ → ℂ} {word : ℂ}
    (h : Protected fmt z i word) : ‖z i‖ ≤ 4 ∧ Published fmt z i word := by
  have row := History.repeatRow h.past h.row h.changed h.up
  have dist := nested_disk row
  exact ⟨(by simpa using (HybridReturnMap.sub_ball (le_refl ‖h.center‖) dist).trans h.safe),
    .checked (.mixed (.mapped row) h.real h.imag)⟩

/-- Evidence attached to a copied interior in a *particular* traversal.
The arrays and scalar bounds are those of the original fit. Only the
entry displacement changes between traversals. Neither the value of
the later sample nor a bound on its displacement is a field. -/
structure TrainedCopy (t : FullReference) (fmt : SampleConversion.Format) (w : ℕ → ℂ)
    (i : ℕ) where
  domain : ℝ
  fit : Training domain
  source : ℕ
  start : ℕ
  offset : ℕ
  past : source < start
  atRow : start + offset = i
  within : offset < fit.rows
  last : start + fit.rows ≤ t.last
  base : ∀ j < fit.rows, fit.s j = t.z (source+j)
  input : ℂ
  inside : ‖input‖ ≤ domain
  initial : ‖t.z start-t.z source-fit.atInput input 0‖ ≤ fit.scaled 0*‖input‖+fit.floor 0
  room : ∀ j < fit.rows, fit.z j + ((fit.slope j+fit.scaled j)*domain + fit.floor j) ≤ 4
  budget : ∀ j < fit.rows, t.noise ≤ fit.σ j
  radius : ℝ
  up : fit.ε offset + ((fit.slope offset+fit.scaled offset)*domain+fit.floor offset) ≤ radius
  safe : ‖fit.h offset‖ + radius ≤ 4
  real : RendererGate fmt (fit.h offset).re radius (w i).re
  imag : RendererGate fmt (fit.h offset).im radius (w i).im

/-- Derive the displacement required by the trajectory API from the
coefficient scan. In particular the caller need not run the skipped
reference and compare the new and old samples to supply that bound. -/
def TrainedCopy.protect {i : ℕ} (c : TrainedCopy t fmt w i) : Protected fmt t.z i (w i) where
  center := c.fit.h c.offset
  radius := c.radius
  earlier := c.source + c.offset
  past := lt_of_lt_of_eq (Nat.add_lt_add_right c.past c.offset) c.atRow
  inherited := c.fit.ε c.offset
  row := .record (by
    rw [norm_sub_rev, ← c.base c.offset c.within]
    exact c.fit.base c.offset c.within)
  displacement := (c.fit.slope c.offset+c.fit.scaled c.offset)*c.domain + c.fit.floor c.offset
  changed := by
    have old := (Nat.add_le_add_right c.past.le c.fit.rows).trans c.last
    have bound := (t.visit c.fit c.source c.start old c.last c.base c.input c.inside
      c.initial c.room c.budget).1 c.offset c.within
    rw [c.atRow] at bound
    exact bound
  up := c.up
  safe := c.safe
  real := c.real
  imag := c.imag

/-- A perturbation tail represents an absolute state by a difference
from a prefix plus an independently bounded sum. This includes a rebase
at zero and a rebuilt tail following a retry. -/
structure Tail (z : ℕ → ℂ) (a b : Point) where
  next : b.index = a.index+1
  source : ℕ
  past : source ≤ a.index
  base : ℂ
  radius : ℝ
  stored : History z source base radius
  delta : ℂ
  error : ℝ
  transport : a.valid z → ‖(z b.index-z source)-delta‖ ≤ error
  rounding : ℝ
  rounded : ‖base+delta-b.value‖ ≤ rounding
  up : error+radius+rounding ≤ b.error

theorem Tail.sound {z : ℕ → ℂ} (h : Tail z a b) (prev : a.valid z) : b.valid z := by
  have bound := nested_disk h.stored
  rw [norm_sub_rev] at bound
  unfold Point.valid
  rw [norm_sub_rev]
  exact (HybridReturnMap.tail_output (h.transport prev) bound h.rounded).1.trans h.up

/-- Each constructor charges exactly the positions it owns. A clipped
copy, an uncertainty restore, and a precision handoff occupy no new row. -/
inductive Path (choice : Choice) (t : FullReference) (fmt : SampleConversion.Format) (w : ℕ → ℂ) :
    Point → List Engine → ℕ → Prop where
  | seed {b : Point} (stage : ReferenceStage)
      (selected : stage.run choice = some t.engine) (one : b.index = 1)
      (load : ‖b.value-t.z 1‖ ≤ b.error) (issued : Output fmt b (w b.index)) :
      Path choice t fmt w b [t.engine] 0
  | transfer {a b : Point} {es : List Engine} {k : ℕ}
      (prev : Path choice t fmt w a es k) (h : Transfer a b) :
      Path choice t fmt w b es k
  | replay {a b : Point} {es : List Engine} {k : ℕ}
      (prev : Path choice t fmt w a es k) (same : b.index = a.index)
      (fresh : History t.z b.index b.value b.error) : Path choice t fmt w b es k
  | ordinary {a b : Point} {es : List Engine} {k : ℕ} {e : Engine}
      (prev : Path choice t fmt w a es k) (op : Transition choice t.c e a b) (guard : StepGuard t op)
      (issued : Output fmt b (w b.index)) : Path choice t fmt w b (e :: es) k
  | polynomial {a b : Point} {es : List Engine} {k : ℕ} (prev : Path choice t fmt w a es k)
      (fit : Fit t.z a b) (safe : ‖a.value‖+a.error ≤ 4)
      (rows : ∀ i, a.index < i → i < b.index → Protected fmt t.z i (w i))
      (issued : Output fmt b (w b.index)) : Path choice t fmt w b es (k+fit.length)
  | interpolation {a b : Point} {es : List Engine} {k n : ℕ}
      (prev : Path choice t fmt w a es k) (block : Jump fmt t.c.value t.z w t.noise a b n)
      (safe : block.inBounds) : Path choice t fmt w b es (k+n)
  | tail {a b : Point} {es : List Engine} {k : ℕ}
      (prev : Path choice t fmt w a es k) (h : Tail t.z a b)
      (safe : ‖a.value‖+a.error ≤ 4) (issued : Output fmt b (w b.index)) :
      Path choice t fmt w b es (k+1)

variable {k : ℕ}

theorem Path.manual {expect : Engine} (path : Path (.pin expect) t fmt w a engines k) :
    ∀ e ∈ engines, e = expect := by
  induction path with
  | seed s selected _ _ _ =>
    simpa using (Attempt.manual (a := .reference s) selected)
  | ordinary _ op _ _ ih =>
    intro e h
    rcases List.mem_cons.mp h with rfl | old
    · exact op.manual
    · exact ih _ old
  | transfer _ _ ih | replay _ _ _ ih | polynomial _ _ _ _ _ ih => exact ih
  | interpolation _ _ _ ih | tail _ _ _ _ ih => exact ih

/-- Prepending later stages cannot retroactively choose a different
comparison. The last entry in this reverse trace is the first engine. -/
theorem Path.target (path : Path choice t fmt w a engines k) :
    engines.getLast? = some t.engine := by
  induction path with
  | seed => rfl
  | ordinary _ _ _ _ ih =>
    cases ‹List Engine› <;> simp_all only [List.getLast?_nil,List.getLast?_cons_cons,
      reduceCtorEq]
  | transfer _ _ ih | replay _ _ _ ih | polynomial _ _ _ _ _ ih => exact ih
  | interpolation _ _ _ ih | tail _ _ _ _ ih => exact ih

/-- k counts positions produced by maps or a tail instead of ordinary
recurrence. The list excludes discarded batches and lookahead. -/
theorem Path.counts (path : Path choice t fmt w a engines k) :
    0 < a.index ∧ a.index = engines.length + k := by
  induction path with
  | seed _ _ one _ _ => simp [one]
  | transfer _ h ih => rw [h.same]; exact ih
  | replay _ h _ ih => rw [h]; exact ih
  | ordinary _ op _ _ ih => rw [op.index,List.length_cons]; omega
  | polynomial _ fit _ _ _ ih => rw [fit.next]; omega
  | interpolation _ block _ ih => rw [block.next]; omega
  | tail _ h _ _ ih => rw [h.next]; omega

/-- A strict saving in physical ordinary work requires enough committed
map rows to cover any extra hardware work. No timing follows from the count. -/
theorem Path.saving (path : Path choice t fmt w a engines k) {actual extra : ℕ}
    (work : actual ≤ engines.length + extra) (gain : extra < k) : actual < a.index := by
  have := path.counts
  omega

/-- The intermediate invariant carries the *state* disk as well as the
word checks. The next step therefore cannot resume from a rounded sample. -/
structure Valid (t : FullReference) (fmt : SampleConversion.Format) (w : ℕ → ℂ) (a : Point) : Prop where
  center : a.valid t.z
  checked : ∀ i, 0 < i → i ≤ a.index → Published fmt t.z i (w i)

theorem Valid.extend (prev : Valid t fmt w a)
    (center : b.valid t.z)
    (more : ∀ i, a.index < i → i ≤ b.index → Published fmt t.z i (w i)) :
    Valid t fmt w b := by
  refine ⟨center,?_⟩
  intro i hi last
  rcases le_or_gt i a.index with earlier | current
  · exact prev.checked _ hi earlier
  · exact more _ current last

theorem Valid.succ (prev : Valid t fmt w a) (index : b.index = a.index+1)
    (center : b.valid t.z) (out : Output fmt b (w b.index)) : Valid t fmt w b := by
  refine prev.extend center ?_
  intro i hi up
  rw [show i = b.index by omega]
  exact out.publish center

theorem Valid.fit (prev : Valid t fmt w a) (fit : Fit t.z a b)
    (rows : ∀ i, a.index < i → i < b.index → Protected fmt t.z i (w i))
    (out : Output fmt b (w b.index)) : Valid t fmt w b := by
  have center := fit.sound prev.center
  refine prev.extend center ?_
  · intro i hi up
    rcases up.eq_or_lt with rfl | interior
    · exact out.publish center
    · exact (rows i hi interior).sound.2

/-- A renderer can stop inside a block. Each returned interior word
still requires its own guard. No endpoint state for continuation is
inferred from a partial traversal. -/
theorem Valid.truncate (prev : Valid t fmt w a) {last : ℕ}
    (rows : ∀ i, a.index < i → i ≤ last → Protected fmt t.z i (w i)) :
    ∀ i, 0 < i → i ≤ last → Published fmt t.z i (w i) := by
  intro i hi top
  rcases le_or_gt i a.index with earlier | current
  · exact prev.checked i hi earlier
  · exact (rows i current top).sound.2

theorem Path.valid (path : Path choice t fmt w a engines k) (last : a.index ≤ t.last) :
    Valid t fmt w a := by
  induction path with
  | @seed b _ _ one load out =>
    have center : b.valid t.z := by rwa [Point.valid,one]
    refine ⟨center,?_⟩
    · intro i hi top
      rw [show i = b.index by omega]
      exact out.publish center
  | transfer _ h ih =>
    have prior := ih (h.same ▸ last)
    exact ⟨h.valid prior.center,
      fun i lo hi => prior.checked i lo (hi.trans h.same.le)⟩
  | replay _ same fresh ih =>
    have prior := ih (same ▸ last)
    exact ⟨nested_disk fresh,
      fun i lo hi => prior.checked i lo (hi.trans same.le)⟩
  | @ordinary a b es k e priorPath op guard out ih =>
    have eq := op.index
    have prior := ih (by omega)
    have full : Product t.c t.p.bits t.engine (t.z a.index) (t.z b.index) := by
      rw [eq]; exact t.steps _ priorPath.counts.1 (by omega)
    exact prior.succ eq (guard.valid full prior.center) out
  | polynomial _ f _ rows out ih =>
    have := f.next
    exact (ih (by omega)).fit f rows out
  | interpolation _ block safe ih =>
    have := block.next
    have prior := ih (by omega)
    have before := t.before (by omega) ((from_center prior.center).trans safe.1)
    have run := block.extend safe t.source before last prior.center
    obtain ⟨center,pub,_⟩ := block.certify run le_rfl prior.center
    exact prior.extend center pub
  | tail _ h _ out ih =>
    have := h.next
    have prior := ih (by omega)
    exact prior.succ h.next (h.sound prior.center) out

/-- A complete polynomial block can enter the same path used by the
renderer with only the gates and trained piece witnesses for its
interiors. Which piece supplies a row is independent of which worker
computed it and whether an earlier fit supplied that piece. -/
theorem Path.trained (prev : Path choice t fmt w a engines k) (fit : Fit t.z a b)
    (safe : ‖a.value‖+a.error ≤ 4)
    (rows : ∀ i, a.index < i → i < b.index → TrainedCopy t fmt w i)
    (issued : Output fmt b (w b.index)) : Path choice t fmt w b engines (k+fit.length) :=
  .polynomial prev fit safe (fun i lo hi => (rows i lo hi).protect) issued

/-- A stop in the final piece requires only the observed interiors.
No endpoint evaluation or stopping decision beyond 'last' is needed. -/
theorem Path.trainedPrefix (prev : Path choice t fmt w a engines k) (through : a.index ≤ t.last)
    {last : ℕ} (rows : ∀ i, a.index < i → i ≤ last → TrainedCopy t fmt w i) :
    ∀ i, 0 < i → i ≤ last → Published fmt t.z i (w i) :=
  (prev.valid through).truncate (fun i lo hi => (rows i lo hi).protect)

/-- A checkpoint is either a complete state or a saved seed whose
first fused update is exact. In the latter case the proof begins with
that successor. The pre-update seed need not equal the target. -/
inductive Checkpoint (z : ℕ → ℂ) : ℕ → ℂ → Prop where
  | state {i : ℕ} {u : ℂ} (live : 1 < i) (saved : u = z i) : Checkpoint z i u
  | successor {i : ℕ} {u : ℂ} (live : 1 < i) (fused : ℂ → ℂ)
      (cell : Rejoin (fused u) (z (i+1))) : Checkpoint z (i+1) (fused u)

theorem Checkpoint.start {z : ℕ → ℂ} {i : ℕ} {u : ℂ} (anchor : Checkpoint z i u) :
    1 < i ∧ u = z i := by
  cases anchor with
  | state pos saved => exact ⟨pos,saved⟩
  | successor pos _ cell => exact ⟨by omega,cell.equal⟩

/-- The private suffix is a sequence of deterministic updates on the
original grid. No projection or stopping rule consumes those rows twice. -/
def replayFrom (run : ℕ → ℂ → ℂ) (i : ℕ) (u : ℂ) : ℕ → ℂ
  | 0 => u
  | n+1 => run (i+n) (replayFrom run i u n)

theorem Checkpoint.replay {z : ℕ → ℂ} {i : ℕ} {u : ℂ} (anchor : Checkpoint z i u)
    (run : ℕ → ℂ → ℂ) (n : ℕ)
    (full : ∀ j < n, run (i+j) (z (i+j)) = z (i+j+1)) :
    replayFrom run i u n = z (i+n) := by
  induction n with
  | zero => exact anchor.start.2
  | succ n ih =>
    rw [replayFrom,ih (fun j hj => full j (by omega)),full n (by omega),Nat.add_assoc]

/-- Repair of a live path returns to the same logical position with
zero state uncertainty. Neither its published stream nor either count
changes. The suffix is strictly shorter than replay from the parameter. -/
theorem Path.repair {i : ℕ} {u : ℂ} (path : Path choice t fmt w a engines k)
    (anchor : Checkpoint t.z i u) (run : ℕ → ℂ → ℂ) (n : ℕ) (endAt : a.index = i+n)
    (full : ∀ j < n, run (i+j) (t.z (i+j)) = t.z (i+j+1)) :
    n < a.index-1 ∧
    Path choice t fmt w ⟨a.index,replayFrom run i u n,0⟩ engines k := by
  refine ⟨by have := anchor.start.1; omega,.replay path rfl (.record ?_)⟩
  simp [anchor.replay run n full,endAt]

/-- With failure enabled the worker publishes no rejected attempt. The
model retains the prior image and has no invocation of an ordinary
replacement. Actual exception delivery and GUI state are tested in C++. -/
theorem strict_rejection {Word Storage Stop Frame : Type} (push : Storage → Word → Storage)
    (draw : Storage × Stop → Frame) (stop : Stop) (prior : List Word)
    (suffix : List (HybridReturnMap.Event Word)) (s : Storage) (old : Frame) :
    let result := HybridReturnMap.finish push (fun _ => none) .cpu stop
      (prior.map HybridReturnMap.Event.append ++ .reject :: suffix) s
    result = none ∧ (result.map draw).getD old = old := by
  dsimp only
  rw [(HybridReturnMap.whole_restart _ _ _ _ _ _ _).1]
  exact ⟨rfl,rfl⟩

/-- Failure can return an ordinary result on the pinned product, or no
result. It cannot attach that result to a prefix or its stopping decision. -/
theorem restart {Word Storage Stop : Type} (push : Storage → Word → Storage)
    (ordinary : Engine → Option (Storage × Stop)) (expected : Engine)
    (device : Device) (bits : ℕ) (automatic : Engine) (stop : Stop) (prior : List Word)
    (suffix : List (HybridReturnMap.Event Word)) (s : Storage) :
    let selected := choose device bits automatic (.pin expected)
    let recover := fun _ : HybridReturnMap.Producer => selected.bind ordinary
    HybridReturnMap.finish push recover .cpu stop
        (prior.map HybridReturnMap.Event.append ++ .reject :: suffix) s =
      (if selected.isSome then ordinary expected else none) ∧
    HybridReturnMap.finish push recover .cpu stop
        (prior.map HybridReturnMap.Event.append ++ .cancel :: suffix) s = none := by
  dsimp only
  rw [(HybridReturnMap.whole_restart _ _ _ _ _ _ _).1, (HybridReturnMap.whole_restart _ _ _ _ _ _ _).2]
  cases h : choose device bits automatic (.pin expected) with
  | none => simp
  | some picked => simp [pinned (picked := automatic) h]

end
end FractalSharkProofs.ReferenceOrbit.HierarchicalReference
