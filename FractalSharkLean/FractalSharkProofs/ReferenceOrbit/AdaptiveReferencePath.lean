module

public import FractalSharkProofs.ReferenceOrbit.AdaptiveReferenceArithmetic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

/-! Route one successful Adaptive attempt from the finite CPU reference
to the checked samples. Only ordinary recurrences consume engine decisions.
Projection, block evaluation, replay and precision transfer are separate.
The proof covers a stopped prefix of a longer proposed block. -/
@[expose] public section

namespace FractalSharkProofs.ReferenceOrbit.AdaptiveReference

noncomputable section
open AdaptiveEngines AdaptiveReturnMap ReturnMapChain ReturnMapGeometry
open InterpolatedReturnMap (Published)

/-- Full working precision and input copies belong to the comparison
trajectory. In particular Z₁ is a copy, without a fictitious first multiply. -/
structure Serial where
  p : MPIR.Precision
  last : ℕ
  inputX : MPIR.Limbs
  inputY : MPIR.Limbs
  c : State p
  copyX : MPIR.Set p inputX c.x.val
  copyY : MPIR.Set p inputY c.y.val
  size : ‖c.value‖ ≤ 4
  s : ℕ → State p
  zero : (s 0).value = 0
  firstX : MPIR.Set p c.x.val (s 1).x.val
  firstY : MPIR.Set p c.y.val (s 1).y.val
  steps : ∀ i, 1 ≤ i → i < last → SingleThreaded.Step c (s i) (s (i+1))

def Serial.z (t : Serial) (i : ℕ) := (t.s i).value
def Serial.noise (t : Serial) : ℝ := 2^12*t.p.errorUnit

theorem Serial.source (t : Serial) : Source t.c.value t.z t.noise t.last := by
  refine ⟨t.zero,mul_nonneg (by norm_num) t.p.errorUnit_pos.le,?_⟩
  intro i hi small
  rcases Nat.eq_zero_or_pos i with rfl | pos
  · have one : t.z 1 = t.c.value := firstState_eq t.firstX t.firstY
    have zero : t.z 0 = 0 := t.zero
    simpa [one,zero,noise] using (mul_nonneg (by norm_num : (0:ℝ) ≤ 2^12) t.p.errorUnit_pos.le)
  have hc : norm1 t.c.value ≤ 8 := by
    unfold norm1
    linarith only [(Complex.abs_re_le_norm _).trans t.size,(Complex.abs_im_le_norm _).trans t.size]
  rw [← sq,norm_sub_rev]
  exact (CertifiedReturnMap.step_noise (t.steps i pos hi) small).trans
    (by unfold noise; linarith only [mul_le_mul_of_nonneg_left hc t.p.errorUnit_pos.le,
      t.p.errorUnit_pos])

variable {t : Serial} {fmt : SampleConversion.Format} {w : ℕ → ℂ} {a b : Point}
  {choice : Choice} {e : Engine} {engines : List Engine}

/-- Input to a polynomial fit can itself be a copied or replayed point.
The coefficients supply a bound on the displacement from the old prefix.
The result of the endpoint computation and its error are *derived*. -/
structure Fit (z : ℕ → ℂ) (a b : Point) where
  length : ℕ
  positive : 0 < length
  past : length ≤ a.index
  next : b.index = a.index+length
  base : ℂ
  radius : ℝ
  stored : History z length base radius
  domain : ℝ
  inside : ‖a.value‖ + a.error < domain
  approx : ℂ
  scaled : ℝ
  floor : ℝ
  trained : ‖(z a.index)^2‖ ≤ domain^2 →
    ‖(z b.index - z length)-approx‖ ≤ scaled*‖(z a.index)^2‖ + floor
  rounding : ℝ
  evaluated : ‖base+approx-b.value‖ ≤ rounding
  charged : radius + (rounding + (scaled*‖(z a.index)^2‖+floor)) ≤ b.error

theorem Fit.sound {z : ℕ → ℂ} (fit : Fit z a b) (prev : a.valid z) : b.valid z := by
  have h : ‖z a.index-a.value‖ ≤ a.error := by rw [norm_sub_rev]; exact prev
  have ok := HybridReturnMap.entry_disk h fit.inside
  have cover := (AdaptiveReturnMap.endpoint (nested_disk fit.stored)
    (fit.trained ok) fit.evaluated).trans fit.charged
  simpa [Point.valid] using cover

/-- Every reused interior row has its own enlarged disk. The norm test
also licenses extension of the ST trace up to the next block endpoint. -/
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
  real : Bounded fmt center.re radius word.re
  imag : Bounded fmt center.im radius word.im

theorem Protected.sound {i : ℕ} {z : ℕ → ℂ} {word : ℂ}
    (h : Protected fmt z i word) : ‖z i‖ ≤ 4 ∧ Published fmt z i word := by
  have row := History.repeatRow h.past h.row h.changed h.up
  have dist := nested_disk row
  exact ⟨(by simpa using (HybridReturnMap.sub_ball (le_refl ‖h.center‖) dist).trans h.safe),
    .checked (.ordinary (.mapped row) h.real h.imag)⟩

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
inductive Path (choice : Choice) (t : Serial) (fmt : SampleConversion.Format) (w : ℕ → ℂ) :
    Point → List Engine → ℕ → Prop where
  | seed {b : Point} {e : Engine} (stage : ReferenceStage)
      (selected : stage.run choice = some e) (one : b.index = 1)
      (load : ‖b.value-t.c.value‖ ≤ b.error) (issued : Output fmt b (w b.index)) :
      Path choice t fmt w b [e] 0
  | transfer {a b : Point} {es : List Engine} {k : ℕ}
      (prev : Path choice t fmt w a es k) (h : Transfer a b) :
      Path choice t fmt w b es k
  | replay {a b : Point} {es : List Engine} {k : ℕ}
      (prev : Path choice t fmt w a es k) (same : b.index = a.index)
      (fresh : History t.z b.index b.value b.error) : Path choice t fmt w b es k
  | ordinary {a b : Point} {es : List Engine} {k : ℕ} {e : Engine}
      (prev : Path choice t fmt w a es k) (op : Transition choice t.c e a b)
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
  | ordinary _ op _ ih =>
    intro e h
    rcases List.mem_cons.mp h with rfl | old
    · exact op.manual
    · exact ih _ old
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
  | ordinary _ op _ ih => rw [op.index,List.length_cons]; omega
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
structure Valid (t : Serial) (fmt : SampleConversion.Format) (w : ℕ → ℂ) (a : Point) : Prop where
  trace : Trace t.c.value t.z t.noise a.index
  center : a.valid t.z
  checked : ∀ i, 0 < i → i ≤ a.index → Published fmt t.z i (w i)

theorem Valid.extend (prev : Valid t fmt w a)
    (trace : Trace t.c.value t.z t.noise b.index) (center : b.valid t.z)
    (more : ∀ i, a.index < i → i ≤ b.index → Published fmt t.z i (w i)) :
    Valid t fmt w b := by
  refine ⟨trace,center,?_⟩
  intro i hi last
  rcases le_or_gt i a.index with earlier | current
  · exact prev.checked _ hi earlier
  · exact more _ current last

theorem Valid.succ (prev : Valid t fmt w a) (index : b.index = a.index+1)
    (safe : ‖a.value‖+a.error ≤ 4) (last : b.index ≤ t.last)
    (center : b.valid t.z) (out : Output fmt b (w b.index)) : Valid t fmt w b := by
  have run := t.source.advance prev.trace (by omega) ((from_center prev.center).trans safe)
  refine prev.extend (index.symm ▸ run) center ?_
  intro i hi up
  rw [show i = b.index by omega]
  exact out.publish center

theorem Valid.fit (prev : Valid t fmt w a) (fit : Fit t.z a b) (safe : ‖a.value‖+a.error ≤ 4)
    (rows : ∀ i, a.index < i → i < b.index → Protected fmt t.z i (w i))
    (out : Output fmt b (w b.index)) (last : b.index ≤ t.last) : Valid t fmt w b := by
  have center := fit.sound prev.center
  refine prev.extend ⟨t.zero,t.source.nonneg,?_⟩ center ?_
  · intro i hi
    rcases lt_trichotomy i a.index with old | rfl | interior
    · exact prev.trace.step i old
    · exact t.source.whenInside _ (hi.trans_le last) ((from_center prev.center).trans safe)
    · exact t.source.whenInside _ (hi.trans_le last) (rows i interior hi).sound.1
  · intro i hi up
    rcases up.eq_or_lt with rfl | interior
    · exact out.publish center
    · exact (rows i hi interior).sound.2

theorem Path.valid (path : Path choice t fmt w a engines k) (last : a.index ≤ t.last) :
    Valid t fmt w a := by
  induction path with
  | @seed b e _ _ one load out =>
    have z1 : t.z 1 = t.c.value := firstState_eq t.firstX t.firstY
    have center : b.valid t.z := by rwa [Point.valid,one,z1]
    refine ⟨⟨t.zero,t.source.nonneg,?_⟩,center,?_⟩
    · intro i hi
      apply t.source.whenInside i (hi.trans_le last)
      rw [show i = 0 by omega,t.source.start]; norm_num
    · intro i hi top
      rw [show i = b.index by omega]
      exact out.publish center
  | transfer _ h ih =>
    have prior := ih (h.same ▸ last)
    exact ⟨h.same.symm ▸ prior.trace,h.valid prior.center,
      fun i lo hi => prior.checked i lo (hi.trans h.same.le)⟩
  | replay _ same fresh ih =>
    have prior := ih (same ▸ last)
    exact ⟨same.symm ▸ prior.trace,nested_disk fresh,
      fun i lo hi => prior.checked i lo (hi.trans same.le)⟩
  | @ordinary a b es k e priorPath op out ih =>
    have eq := op.index
    have prior := ih (by omega)
    have full : SingleThreaded.Step t.c (t.s a.index) (t.s b.index) := by
      rw [eq]; exact t.steps _ priorPath.counts.1 (by omega)
    have step := op.ordinary full t.size prior.center
    exact prior.succ eq op.inside last (step.valid prior.center) out
  | polynomial _ f safe rows out ih =>
    have := f.next
    exact (ih (by omega)).fit f safe rows out last
  | interpolation _ block safe ih =>
    have := block.next
    have prior := ih (by omega)
    have run := block.extend safe t.source prior.trace last prior.center
    obtain ⟨center,pub,_⟩ := block.certify run le_rfl prior.center
    exact prior.extend run center pub
  | tail _ h safe out ih =>
    have := h.next
    have prior := ih (by omega)
    exact prior.succ h.next safe last (h.sound prior.center) out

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
end FractalSharkProofs.ReferenceOrbit.AdaptiveReference
