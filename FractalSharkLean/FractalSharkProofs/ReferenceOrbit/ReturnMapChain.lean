module

public import FractalSharkProofs.ReferenceOrbit.ReturnMapNodes
public import FractalSharkProofs.ReferenceOrbit.ReturnMapRadius
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.GCongr
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-! # End-to-end composition for hierarchical interpolation

The scheduler can interleave ordinary work, transfers and jumps of unrelated
lengths. The state that flows between them is a high-precision center and
its inherited uncertainty. The renderer sees an ordered prefix of projected
rows and can stop inside a jump. A replay must not overwrite an earlier row. -/

@[expose] public section

namespace FractalSharkProofs.ReferenceOrbit.ReturnMapChain
noncomputable section

open HierarchicalReturnMap InterpolatedReturnMap ReturnMapGeometry
open scoped Classical

structure Point where
  index : ℕ
  value : ℂ
  error : ℝ

def Point.valid (x : Point) (z : ℕ → ℂ) : Prop :=
  ‖x.value-z x.index‖ ≤ x.error

/-- The logical input is either a normal finite point or an accepted
endpoint. A transfer can introduce error before an ordinary recurrence. -/
structure Transfer (x y : Point) : Prop where
  same : y.index = x.index
  cover : x.error + ‖y.value-x.value‖ ≤ y.error

variable {z w : ℕ → ℂ} {c : ℂ} {ν : ℝ} {x y : Point} {fmt : SampleConversion.Format}
    {n p : ℕ}

theorem Transfer.valid (copy : Transfer x y) (prev : x.valid z) : y.valid z := by
  unfold Point.valid at *
  rw [copy.same, show y.value-z x.index = x.value-z x.index + (y.value-x.value) by ring]
  exact (norm_add_le _ _).trans ((add_le_add prev le_rfl).trans copy.cover)

/-- The residual is the local difference between the two recurrences,
as established by cpu_stage or gpu_stage. A projection error does not
appear in the state recurrence. -/
structure Ordinary (z : ℕ → ℂ) (x y : Point) where
  next : y.index = x.index + 1
  magnitude : ℝ
  noise : ℝ
  bound : ‖z x.index‖ ≤ magnitude
  residual : ‖(y.value-x.value^2)-(z y.index-(z x.index)^2)‖ ≤ noise
  cover : (2*magnitude+x.error)*x.error+noise ≤ y.error

theorem Ordinary.valid (step : Ordinary z x y) (prev : x.valid z) : y.valid z :=
  (HybridReturnMap.direct_step prev step.bound (le_refl ‖x.value-x.value‖)
    step.residual).2.trans step.cover

/-- Distinct proofs for the ordinary conversion, a clipped capture, and
the integer fast path. The index always belongs to the current state. -/
inductive Output (fmt : SampleConversion.Format) (x : Point) (word : ℂ) : Prop where
  | capture (h : ℂ) (a b : ℝ) (cx : |h.re-x.value.re| ≤ a) (cy : |h.im-x.value.im| ≤ b)
      (real : Bounded fmt h.re (x.error+a) word.re)
      (imag : Bounded fmt h.im (x.error+b) word.im)
  | components (h : ℂ) (a b : ℝ) (cx : |h.re-x.value.re| ≤ a) (cy : |h.im-x.value.im| ≤ b)
      (real : RendererGate fmt h.re (x.error+a) word.re)
      (imag : RendererGate fmt h.im (x.error+b) word.im)
  | fast (real : PrefixWindow fmt x.value.re x.error word.re)
      (imag : PrefixWindow fmt x.value.im x.error word.im)
  | project (real : Bounded fmt x.value.re x.error word.re)
      (imag : Bounded fmt x.value.im x.error word.im)

theorem Output.publish {word : ℂ} (out : Output fmt x word) (state : x.valid z) :
    Published fmt z x.index word := by
  cases out with
  | capture h a b cx cy real imag =>
    exact .checked (.ordinary (.capture state cx cy) real imag)
  | components h a b cx cy real imag =>
    exact .checked (.mixed (.capture state cx cy) real imag)
  | fast real imag => exact .checked (.matched (by rw [min_self]; exact state) real imag)
  | project real imag => exact .checked (.ordinary (.mapped (.record state)) real imag)

/-- Local obligations for one completed SparseReturns jump. They can be
checked before changing the cursor. The analytic expression and the true
input disk are derived in certify rather than assumed. The continuation
budget concerns newly introduced error only. -/
structure Jump (fmt : SampleConversion.Format) (c : ℂ) (z w : ℕ → ℂ) (ν : ℝ)
    (x y : Point) (p : ℕ) where
  next : y.index = x.index+p
  past : p ≤ x.index
  profile : Profile
  R : ℝ
  positive : 0 < R
  scan : Scanned profile z R ν p
  margin : ℕ → ℝ
  room : ∀ j, 1 ≤ j → j < p → profile.variation j ≤ margin j
  reserved : ∀ j, 1 ≤ j → j < p →
    Reserved fmt (z j).re (margin j) (w (x.index+j)).re ∧
    Reserved fmt (z j).im (margin j) (w (x.index+j)).im
  t : ℂ
  round : ℝ
  square : ‖t-x.value*x.value‖ ≤ round
  small : ‖t‖ + (round + (2*‖x.value‖+x.error)*x.error) < R/2
  nodes : Finset ℂ
  zero : 0 ∈ nodes
  inside : ∀ i ∈ nodes, ‖i‖ ≤ R/2
  arithmetic : ℝ
  data : Accumulate (fun u => block c u p) nodes t (nodes.erase 0) y.value arithmetic
  added : ℝ
  analytic : ReturnMapRadius.Allowance profile p R nodes t arithmetic added
  budget : ℝ
  preserve : added < budget
  total : added + (profile.slope p * (round + (2*‖x.value‖+x.error)*x.error) +
    profile.floor p) ≤ y.error
  real : Bounded fmt y.value.re y.error (w y.index).re
  imag : Bounded fmt y.value.im y.error (w y.index).im

/-- No true state of the skipped segment or bound on its endpoint is
assumed. The proof constructs all of them from the incoming checkpoint,
a single prefix scan, local trace residuals and measured arithmetic. -/
theorem Jump.certify (jump : Jump fmt c z w ν x y p) (run : Trace c z ν n)
    (last : y.index ≤ n) (prev : x.valid z) :
    y.valid z ∧ (∀ i, x.index < i → i ≤ y.index → Published fmt z i (w i)) ∧
    ‖y.value-z y.index‖ < jump.budget +
      (jump.profile.slope p * (jump.round + (2*‖x.value‖+x.error)*x.error) +
        jump.profile.floor p) := by
  have done : x.index+p ≤ n := jump.next ▸ last
  obtain ⟨inside,half,err⟩ := observed_square prev jump.square jump.small
  have target : ‖jump.t‖ ≤ jump.R := half.trans (by linarith [jump.positive])
  have disks := jump.scan.disks run done inside target err
  have full := disks p jump.scan.positive le_rfl
  rw [← jump.next] at full
  have estimate := jump.analytic.enclosed run (by omega) jump.scan jump.positive jump.zero
    target jump.inside full.expression jump.data
  have estimate' := full.resume estimate
  have state := estimate'.trans jump.total
  have pub : Published fmt z y.index (w y.index) :=
    .checked (.ordinary (.mapped (.record state)) jump.real jump.imag)
  refine ⟨state,?_,estimate'.trans_lt (add_lt_add_left jump.preserve _)⟩
  intro i hi old
  rcases old.eq_or_lt with rfl | earlier
  · exact pub
  let j := i - x.index
  have pos : 1 ≤ j := by unfold j; omega
  have past := jump.past
  have len := jump.next
  have lt : j < p := by unfold j; omega
  obtain ⟨real,imag⟩ := jump.reserved j pos lt
  rw [show i = x.index+j by unfold j; omega]
  exact .interior (by omega) (disks j pos lt.le) (jump.room j pos lt) real imag

/-! ## Discharging the finite trace premise

A skipped ST state is unavailable at run time. Assuming *all* those states
are bounded in advance would beg the question. Instead, quantify over
the true ST recurrence with a local radius-four implication and extend
that implication one row at a time from the already proved prefix. -/

structure Source (c : ℂ) (z : ℕ → ℂ) (ν : ℝ) (n : ℕ) : Prop where
  start : z 0 = 0
  nonneg : 0 ≤ ν
  whenInside : ∀ i < n, ‖z i‖ ≤ 4 → ‖z i*z i+c-z (i+1)‖ ≤ ν

/-- The local premise follows from the actual single-threaded reference
model. A single ST residual requires only 1040 units under these bounds. -/
theorem st_source {q : MPIR.Precision} {param : State q} {s : ℕ → State q}
    (zero : (s 0).value = 0) (size : norm1 param.value ≤ 8)
    (step : ∀ i < n, SingleThreaded.Step param (s i) (s (i+1)))
    (noise : 1040*q.errorUnit ≤ ν) :
    Source param.value (fun i => (s i).value) ν n := by
  refine ⟨zero,(mul_nonneg (by norm_num) q.errorUnit_pos.le).trans noise,?_⟩
  intro i hi inside
  have e := CertifiedReturnMap.step_noise (step i hi) inside
  simp only [← sq, norm_sub_rev ((s i).value ^ 2 + param.value)]
  exact e.trans ((by linarith only [mul_le_mul_of_nonneg_left size q.errorUnit_pos.le] :
    q.errorUnit * (64*4^2+2*norm1 param.value) ≤ 1040*q.errorUnit).trans noise)

theorem Source.advance {i : ℕ} (src : Source c z ν n) (prefixRun : Trace c z ν i)
    (room : i < n) (inside : ‖z i‖ ≤ 4) : Trace c z ν (i+1) := by
  refine ⟨src.start,src.nonneg,?_⟩
  intro j hj
  rcases Nat.lt_or_eq_of_le (Nat.le_of_lt_succ hj) with past | rfl
  · exact prefixRun.step _ past
  · exact src.whenInside _ room inside

theorem shorten {P : Profile} {R : ℝ} {j : ℕ} (scan : Scanned P z R ν p)
    (pos : 1 ≤ j) (last : j ≤ p) : Scanned P z R ν j :=
  ⟨pos, scan.first, scan.slopeOne, scan.floorOne,
    fun k lo hi => scan.upper k lo (hi.trans_le last),
    fun k lo hi => scan.variation k lo (hi.trans_le last),
    fun k lo hi => scan.slope k lo (hi.trans_le last),
    fun k lo hi => scan.floor k lo (hi.trans_le last)⟩

/-- The radius-four guard uses the high-precision entry and protected
prefix, never an observation of an interior state that is to be skipped. -/
def Jump.inBounds (jump : Jump fmt c z w ν x y p) : Prop :=
  ‖x.value‖ + x.error ≤ 4 ∧
  ∀ j, 1 ≤ j → j < p → jump.profile.upper j + jump.profile.variation j ≤ 4

theorem Jump.extend (jump : Jump fmt c z w ν x y p) (safe : jump.inBounds)
    (src : Source c z ν n) (prior : Trace c z ν x.index)
    (last : y.index ≤ n) (prev : x.valid z) : Trace c z ν y.index := by
  obtain ⟨inside,half,err⟩ := observed_square prev jump.square jump.small
  have target : ‖jump.t‖ ≤ jump.R := half.trans (by linarith [jump.positive])
  have done : x.index+p ≤ n := jump.next ▸ last
  rw [jump.next]
  suffices scan : ∀ j ≤ p, Trace c z ν (x.index+j) from scan p le_rfl
  intro j
  induction j with
  | zero => exact fun _ => prior
  | succ j ih =>
    intro room
    have before := ih (by omega)
    rw [← Nat.add_assoc]
    apply src.advance before (by omega)
    by_cases zero : j = 0
    · subst j
      have h := norm_sub_le x.value (x.value-z x.index)
      rw [sub_sub_cancel] at h
      exact h.trans ((add_le_add le_rfl prev).trans safe.1)
    have pos : 1 ≤ j := by omega
    have short := shorten jump.scan pos (by omega)
    have gap := (short.disks before le_rfl inside target err j pos le_rfl).interior
    have tri := norm_add_le (z j) (z (x.index+j)-z j)
    rw [add_sub_cancel] at tri
    exact tri.trans ((add_le_add (jump.scan.upper j pos room) gap).trans (safe.2 j pos room))

/-- A replay uses a separately proved disk at the *same* logical position.
A precision change is charged as a transfer, possibly to a different
producer. Neither operation appends a sample. Only completed jumps earn
skipped-row credit. -/
inductive Walk (fmt : SampleConversion.Format) (c : ℂ) (z w : ℕ → ℂ)
    (ν : ℝ) (batch : ℕ) : Point → ℕ → ℕ → ℕ → Prop where
  | beginOrbit : Walk fmt c z w ν batch ⟨0,0,0⟩ 0 0 0
  | transfer {x y : Point} {o k d : ℕ} (prior : Walk fmt c z w ν batch x o k d)
      (copy : Transfer x y) : Walk fmt c z w ν batch y o k d
  | replay {x y : Point} {o k d : ℕ} (prior : Walk fmt c z w ν batch x o k d)
      (same : y.index = x.index) (fresh : History z y.index y.value y.error) :
      Walk fmt c z w ν batch y o k d
  | step {x y : Point} {o k d : ℕ} (prior : Walk fmt c z w ν batch x o k d)
      (ordinary : Ordinary z x y) (safe : ordinary.magnitude ≤ 4)
      (out : Output fmt y (w y.index)) : Walk fmt c z w ν batch y (o+1) k d
  | skip {x y : Point} {o k d p cut : ℕ} (prior : Walk fmt c z w ν batch x o k d)
      (jump : Jump fmt c z w ν x y p) (safe : jump.inBounds)
      (long : 16*batch ≤ p) (charge : cut ≤ 2*batch) :
      Walk fmt c z w ν batch y o (k+p) (d+cut)

variable {batch ordinary skipped cuts : ℕ}

/-- Induction across mixed jumps, transfers, successful replays and
ordinary CPU, Direct or transform work. No disjointness, equal-period
or monotone-precision assumption on successive jumps is required. -/
theorem Walk.certified (walk : Walk fmt c z w ν batch x ordinary skipped cuts)
    (src : Source c z ν n) (last : x.index ≤ n) :
    Trace c z ν x.index ∧ x.valid z ∧
    ∀ i, 0 < i → i ≤ x.index → Published fmt z i (w i) := by
  induction walk with
  | beginOrbit =>
    exact ⟨⟨src.start,src.nonneg,fun _ hi => by simp at hi⟩,
      by simp [Point.valid,src.start], fun i hi le => by simp at le; omega⟩
  | transfer _ copy ih =>
    obtain ⟨run,valid,rows⟩ := ih (copy.same ▸ last)
    exact ⟨copy.same.symm ▸ run,copy.valid valid,fun i h le => rows i h (le.trans copy.same.le)⟩
  | replay _ same fresh ih =>
    obtain ⟨run,_,rows⟩ := ih (same ▸ last)
    exact ⟨same.symm ▸ run,nested_disk fresh,fun i h le => rows i h (le.trans same.le)⟩
  | step _ next inside out ih =>
    have idx := next.next
    obtain ⟨run,valid,rows⟩ := ih (by omega)
    have extended := src.advance run (by omega) (next.bound.trans inside)
    have good := next.valid valid
    refine ⟨idx.symm ▸ extended,good,?_⟩
    intro i hi endAt
    rcases endAt.eq_or_lt with rfl | past
    · exact out.publish good
    exact rows i hi (by omega)
  | @skip a b o k d p cut _ jump safe _ _ ih =>
    have idx := jump.next
    obtain ⟨run,valid,rows⟩ := ih (by omega)
    have ext := jump.extend safe src run last valid
    obtain ⟨good,pub,_⟩ := jump.certify ext le_rfl valid
    refine ⟨ext,good,?_⟩
    intro i hi endAt
    rcases le_or_gt i a.index with past | current
    · exact rows _ hi past
    exact pub i current endAt

theorem Walk.counts (walk : Walk fmt c z w ν batch x ordinary skipped cuts) :
    x.index = ordinary + skipped ∧ 8 * cuts ≤ skipped := by
  induction walk with
  | beginOrbit => simp
  | transfer _ copy ih => exact ⟨copy.same.trans ih.1,ih.2⟩
  | replay _ same _ ih => exact ⟨same.trans ih.1,ih.2⟩
  | step _ next _ _ ih => have := next.next; omega
  | skip _ jump _ long charge ih => have := jump.next; omega

/-- A bound on the number of generated ordinary GPU samples, with a
separate account for rollback, speculative right tails and other costs.
It does not estimate wall time or the cost of output and interpolation. -/
theorem Walk.strict_saving {extra gpu : ℕ}
    (walk : Walk fmt c z w ν batch x ordinary skipped cuts)
    (account : gpu ≤ ordinary + cuts + extra) (small : 8*extra < 7*skipped) :
    gpu < x.index := by
  rw [walk.counts.1]
  exact gpu_saving account walk.counts.2 small

open HybridReturnMap

/-- An actual hierarchical driver run, not a freely selected set of indices.
A completed mathematical jump may contain the final logical probe. Only
the prefix through that probe reaches the storage fold. On cancellation
even that private fold is discarded. -/
theorem Walk.stopped {Storage : Type} (walk : Walk fmt c z w ν batch x ordinary skipped cuts)
    (src : Source c z ν n) (last : x.index ≤ n) (seed : w 0 = 0)
    (mode : PeriodicityMode) (limit : ℕ) (abort : ℕ → Bool)
    (near : ((Option ℝ × Option ℝ) × (Option ℝ × Option ℝ)) → ℂ → Bool)
    (deriv : ((Option ℝ × Option ℝ) × (Option ℝ × Option ℝ)) → ℂ → ℂ)
    (bail : ((Option ℝ × Option ℝ) × (Option ℝ × Option ℝ)) → Bool)
    (push : Storage → ℂ → Storage) (initial : Storage)
    (fallback : Producer → Option (Storage × LoopExit)) (selected : Producer)
    (covered : (run .singleThreaded mode
      (MT9.shadowChecksFromSamples (roundedPair w) abort near deriv bail) limit).entered ≤ x.index) :
    let stop := run .singleThreaded mode
      (MT9.shadowChecksFromSamples (roundedPair w) abort near deriv bail) limit
    let indices := stop.samples .singleThreaded
    let words := indices.map w
    let terminal : List (Event ℂ) := if stop.reason = .cancelled then [Event.cancel] else []
    finish push fallback selected stop (words.map Event.append ++ terminal) initial =
      (if stop.reason = .cancelled then none else some (words.foldl push initial, stop)) ∧
    (∀ i ∈ indices, |(w i).re-(z i).re| < spacing fmt (z i).re ∧
      |(w i).im-(z i).im| < spacing fmt (z i).im ∧
      (ReturnMapAccuracy.Normal fmt (z i) →
        (z i = 0 ∧ w i = 0) ∨ ‖w i-z i‖ < ReturnMapAccuracy.unit fmt * ‖z i‖)) := by
  intro stop indices words terminal
  constructor
  · unfold terminal
    split
    · rw [private_prefix]
      rfl
    · rw [List.append_nil]
      exact whole_commit ..
  intro i hi
  have row : Published fmt z i (w i) := by
    by_cases zero : i = 0
    · subst i
      rw [seed]
      exact .checked (.ordinary (.mapped (.record (h := 0) (E := 0) (by simp [src.start])))
        (.zero rfl rfl rfl) (.zero rfl rfl rfl))
    unfold indices at hi
    rw [serial_samples, List.mem_range] at hi
    exact (walk.certified src last).2.2 i (by omega) ((Nat.le_of_lt_succ hi).trans covered)
  exact ⟨row.bound.1,row.bound.2,ReturnMapAccuracy.published_relative row⟩

/-- Ordinary batches that were silently recomputed can resume the walk
at their new center. No proof of equality between the two centers is
needed. The successful output words still come from the original pass. -/
theorem Walk.after_replay {k base : ℕ} {g updated : ℕ → ℂ} {E Z σ transfer : ℕ → ℝ}
    (walk : Walk fmt c z w ν batch x ordinary skipped cuts)
    (same : x.index = base+k) (anchor : ‖g 0 - z base‖ ≤ E 0)
    (disk : ∀ j < k, ‖z (base+j)‖ ≤ Z j)
    (noise : ∀ j < k, ‖(updated j-(g j)^2)-(z (base+(j+1))-(z (base+j))^2)‖ ≤ σ j)
    (copy : ∀ j < k, ‖g (j+1)-updated j‖ ≤ transfer j)
    (up : ∀ j < k, (2*Z j+E j)*E j+σ j+transfer j ≤ E (j+1)) :
    Walk fmt c z w ν batch ⟨base+k,g k,E k⟩ ordinary skipped cuts := by
  have disks := staged_prefix (s := fun j => z (base+j)) (h := g)
    (clipX := fun _ => 0) (clipY := fun _ => 0)
    anchor disk (fun _ _ => by simp) (fun _ _ => by simp) noise copy up
  exact .replay walk same.symm (.record (disks k le_rfl).1)

/-- The certified instantiation can also interleave nested rows and
ordinary captures. The admission proof uses the separate coordinate
errors or the proved history at that exact index, and yields ST keys
and the ST stop, including a possible cancelled exit. -/
theorem certified_mixed {Storage : Type} (f : SampleConversion.Format) (mode : PeriodicityMode)
    (limit : ℕ) (fast st : ℕ → ℂ) (rx ry : ℕ → ℝ) (abort : ℕ → Bool)
    (near : ((Option ℝ × Option ℝ) × (Option ℝ × Option ℝ)) → ℂ → Bool)
    (deriv : ((Option ℝ × Option ℝ) × (Option ℝ × Option ℝ)) → ℂ → ℂ)
    (bail : ((Option ℝ × Option ℝ) × (Option ℝ × Option ℝ)) → Bool)
    (push : Storage → WordPair → Storage) (initial : Storage)
    (ordinary : Producer → Option (Storage × LoopExit)) (selected : Producer)
    (ok : ∀ i ∈ (run .singleThreaded mode
      (MT9.shadowChecksFromSamples (CertifiedReturnMap.samples f fast) abort near deriv bail)
        limit).samples .singleThreaded,
      Evidence st i (fast i) (rx i) (ry i) ∧ Gate f (fast i).re (rx i) ∧
        Gate f (fast i).im (ry i)) :
    let execute := fun s => run .singleThreaded mode
      (MT9.shadowChecksFromSamples (CertifiedReturnMap.samples f s) abort near deriv bail) limit
    let words := fun s => ((execute s).samples .singleThreaded).map (keys f s)
    let terminal : List (Event WordPair) := if (execute fast).reason = .cancelled then [Event.cancel] else []
    finish push ordinary selected (execute fast) ((words fast).map Event.append ++ terminal) initial =
      if (execute st).reason = .cancelled then none
      else some ((words st).foldl push initial, execute st) := by
  apply certified_commit f mode limit fast st rx ry abort near deriv bail push initial ordinary selected
  intro i hi
  obtain ⟨evidence,gates⟩ := ok i hi
  exact ⟨evidence.bounds.1,evidence.bounds.2,gates⟩

end
end FractalSharkProofs.ReferenceOrbit.ReturnMapChain


