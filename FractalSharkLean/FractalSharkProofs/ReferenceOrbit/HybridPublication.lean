module

public import FractalSharkProofs.ReferenceOrbit.ReturnMapChain
public import FractalSharkProofs.ReferenceOrbit.PixelProducers
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.GCongr
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-! Feed an actual stopped hybrid stream into the common pixel proofs.
Certified preserves the control and conversion keys of the serial MPIR
prefix. Hierarchical uses its own exit and its own delivered words.
Neither argument borrows the period or the row count of a different run. -/

@[expose] public section

namespace FractalSharkProofs.ReferenceOrbit.HybridPublication
noncomputable section

open HybridReturnMap (Gate WordPair keys)
open HierarchicalReturnMap (spacing roundedPair)
open InterpolatedReturnMap (Published)
open scoped Classical

abbrev Pair := (Option ℝ × Option ℝ) × (Option ℝ × Option ℝ)

/-- All decisions are made by the same observer. The source of its two
inputs (control and published sample) depends on the selected method. -/
structure Driver where
  format : SampleConversion.Format
  mode : PeriodicityMode
  limit : ℕ
  abort : ℕ → Bool
  near : Pair → ℂ → Bool
  deriv : Pair → ℂ → ℂ
  bail : Pair → Bool

def Driver.observe (d : Driver) (row : ℕ → Pair) : LoopExit :=
  run .singleThreaded d.mode (MT9.shadowChecksFromSamples row d.abort d.near d.deriv d.bail) d.limit

def Driver.strict (d : Driver) (z : ℕ → ℂ) := d.observe (CertifiedReturnMap.samples d.format z)
def Driver.bounded (d : Driver) (w : ℕ → ℂ) := d.observe (roundedPair w)

def Indices (e : LoopExit) := e.samples .singleThreaded

theorem member {e : LoopExit} {i : ℕ} : i ∈ Indices e ↔ i ≤ e.entered := by
  rw [Indices,serial_samples,List.mem_range,Nat.lt_succ_iff]

def Converts (f : SampleConversion.Format) (z w : ℂ) : Prop :=
  SampleConversion.convert f z.re = some w.re ∧ SampleConversion.convert f z.im = some w.im

/-- Both the clipped captures and the mapped interiors supply independent
real and imaginary enclosures. The gates protect the native encoder. -/
def Strict (d : Driver) (z fast : ℕ → ℂ) (rx ry : ℕ → ℝ) : Prop :=
  ∀ i ∈ Indices (d.strict fast), HierarchicalReturnMap.Evidence z i (fast i) (rx i) (ry i) ∧
    Gate d.format (fast i).re (rx i) ∧ Gate d.format (fast i).im (ry i)

variable {d : Driver} {z w fast : ℕ → ℂ} {rx ry : ℕ → ℝ} {e : LoopExit}

theorem Strict.agree (h : Strict d z fast rx ry) :
    d.strict fast = d.strict z ∧ ∀ i ∈ Indices (d.strict fast),
      keys d.format fast i = keys d.format z i := by
  have checked (i : ℕ) (hi : i ∈ Indices (d.strict fast)) :
      SampleConversion.Certified d.format (fast i).re (z i).re (rx i) ∧
      SampleConversion.Certified d.format (fast i).im (z i).im (ry i) := by
    obtain ⟨disk,r,s⟩ := h i hi
    exact ⟨HybridReturnMap.gate_certified r disk.bounds.1,
      HybridReturnMap.gate_certified s disk.bounds.2⟩
  refine ⟨CertifiedReturnMap.same_exit d.format d.mode d.limit fast z rx ry d.abort
    d.near d.deriv d.bail checked,fun i hi => ?_⟩
  exact Prod.ext (SampleConversion.accepted_key_eq (checked i hi).1)
    (SampleConversion.accepted_key_eq (checked i hi).2)

theorem Strict.converted (h : Strict d z fast rx ry) {i : ℕ}
    (hi : i ∈ Indices (d.strict fast)) (store : Converts d.format (fast i) (w i)) :
    Converts d.format (z i) (w i) := by
  have key := h.agree.2 i hi
  exact ⟨(congrArg (fun p => p.1.2.2.2) key).symm.trans store.1,
    (congrArg (fun p => p.2.2.2.2) key).symm.trans store.2⟩

inductive Method where
  | certified | hierarchical
  deriving DecidableEq

/-- The stop, the emitted list, and every error charge below refer to
this single attempt. The two constructors require local evidence only. -/
inductive Accepted (d : Driver) (z w : ℕ → ℂ) : Method → LoopExit → Prop
  | certified {fast : ℕ → ℂ} {rx ry : ℕ → ℝ} (h : Strict d z fast rx ry)
      (store : ∀ i ∈ Indices (d.strict fast), Converts d.format (fast i) (w i)) :
      Accepted d z w .certified (d.strict fast)
  | hierarchical (checked : ∀ i ∈ Indices (d.bounded w), Published d.format z i (w i)) :
      Accepted d z w .hierarchical (d.bounded w)

variable {method : Method}

/-- Fits, replayed tails and captured samples can be supplied directly. -/
theorem issued {center : ℕ → ℂ} (h : ∀ i ∈ Indices (d.bounded w),
    HierarchicalReturnMap.Issued d.format z i (center i) (w i) (rx i) (ry i)) :
    Accepted d z w .hierarchical (d.bounded w) := .hierarchical fun i hi => .checked (h i hi)

/-- A stopped sparse walk can end inside the final certified jump. The
generated suffix beyond that stop need never be supplied to a reader. -/
theorem walked {c : ℂ} {ν : ℝ} {batch ordinary skipped cuts n : ℕ}
    {x : ReturnMapChain.Point}
    (walk : ReturnMapChain.Walk d.format c z w ν batch x ordinary skipped cuts)
    (source : ReturnMapChain.Source c z ν n) (last : x.index ≤ n)
    (initial : w 0 = 0) (endAt : (d.bounded w).entered ≤ x.index) :
    Accepted d z w .hierarchical (d.bounded w) := by
  apply Accepted.hierarchical
  intro i hi
  rcases Nat.eq_zero_or_pos i with rfl | pos
  · rw [initial]
    exact .checked (.ordinary (.mapped (.record (h := 0) (E := 0) (by simp [source.start])))
      (.zero rfl rfl rfl) (.zero rfl rfl rfl))
  exact (walk.certified source last).2.2 i pos ((member.mp hi).trans endAt)

open scoped Classical in
def allowance (f : SampleConversion.Format) (m : Method) (x : ℂ) : ℝ :=
  match m with
  | .certified => SampleConversion.complexAllowance f x
  | .hierarchical =>
    let absolute := spacing f x.re + spacing f x.im
    if ReturnMapAccuracy.Normal f x then min absolute (ReturnMapAccuracy.unit f * norm1 x)
    else absolute

theorem hierarchical_charge {f : SampleConversion.Format} {i : ℕ} {a : ℂ}
    (h : Published f z i a) :
    norm1 (a-z i) ≤ allowance f .hierarchical (z i) := by
  have cost {v y : ℝ} (s : ReturnMapAccuracy.Component f 1 y v) :
      |v-y| ≤ ReturnMapAccuracy.unit f * |y| := by
    rcases s.relative (by norm_num) with ⟨rfl',rfl''⟩ | rel
    · simp [rfl',rfl'']
    · simpa using rel.le
  have absolute := add_le_add h.bound.1.le h.bound.2.le
  simp only [allowance,norm1,Complex.sub_re,Complex.sub_im,mul_add]
  split
  · rename_i normal
    have c := ReturnMapAccuracy.components h normal
    exact le_min absolute (add_le_add (cost c.1) (cost c.2))
  · exact absolute

theorem Accepted.cost (h : Accepted d z w method e) {i : ℕ} (hi : i ≤ e.entered) :
    norm1 (w i-z i) ≤ allowance d.format method (z i) := by
  cases h with
  | certified h store =>
    have ok := h.converted (member.mpr hi) (store _ (member.mpr hi))
    exact SampleConversion.pair_error ok.1 ok.2
  | hierarchical rows => exact hierarchical_charge (rows _ (member.mpr hi))

theorem Accepted.origin (h : Accepted d z w method e) (seed : z 0 = 0) : w 0 = 0 := by
  cases h with
  | certified h store =>
    have zero := h.converted (member.mpr (Nat.zero_le _)) (store _ (member.mpr (Nat.zero_le _)))
    simpa [Converts,seed,SampleConversion.convert_zero,Complex.ext_iff,eq_comm] using zero
  | hierarchical rows =>
    have zero := ReturnMapAccuracy.published_relative (rows 0 (member.mpr (Nat.zero_le _)))
      (by rw [seed]; exact ReturnMapAccuracy.normal_zero _)
    simpa [seed,not_lt_of_ge (norm_nonneg (w 0))] using zero

def Driver.terminal (d : Driver) (z w : ℕ → ℂ) : Method → LoopExit
  | .certified => d.strict z
  | .hierarchical => d.bounded w

theorem Accepted.exit (h : Accepted d z w method e) :
    e = d.terminal z w method := by
  cases h with
  | certified h _ => exact h.agree.1
  | hierarchical _ => rfl

/-- The ordinary comparison is the first engine at full precision.
Keep its per-step residual against the original coordinate. The MPIR
constructor preserves the existing serial bound for certified traces. -/
structure Reference (last : ℕ) where
  anchor : ℂ
  state : ℕ → ℂ
  zero : state 0 = 0
  errors : GPU.Residual ⟨last,fun i => state i.val,zero⟩ anchor

def Reference.mpir {p : MPIR.Precision} {k : ℝ} {n : ℕ}
    (x : MPIRViewportPrefix p k n) : Reference n :=
  ⟨x.anchor,x.state,x.zero,PixelRoutes.cpu x⟩

/-- Compare through the observed index, even when a separate driver
would have stopped earlier. Only an uncancelled result is published. -/
structure Publication where
  driver : Driver
  method : Method
  stop : LoopExit
  reference : Reference stop.entered
  word : ℕ → ℂ
  accepted : Accepted driver reference.state word method stop
  commit : stop.reason ≠ .cancelled

def Publication.numeric (r : Publication) : PixelRoutes.Publication :=
  (⟨r.reference.anchor,_,r.reference.errors⟩ : PixelRoutes.Publication).replay (fun i => r.word i.val)
    (r.accepted.origin r.reference.zero)
    (fun i => allowance r.driver.format r.method (r.reference.state i.val))
    (fun i => r.accepted.cost (Nat.le_of_lt_succ i.isLt))

theorem Publication.read (r : Publication) (i : Fin (r.stop.entered+1)) :
    r.numeric.data.sample i = r.word i.val := rfl

/-- Source for either method from the input limbs, finite-precision
parameter copy, first sample and ordinary serial recurrence. There is
no equality assumption between a hierarchical exit and the serial exit. -/
def fromSteps {p : MPIR.Precision} (inputX inputY : MPIR.Limbs) (working : State p)
    (states : ℕ → State p) (copyX : MPIR.Set p inputX working.x.val)
    (copyY : MPIR.Set p inputY working.y.val) (zero : (states 0).value = 0)
    (hx : MPIR.Set p working.x.val (states 1).x.val)
    (hy : MPIR.Set p working.y.val (states 1).y.val)
    (steps : ∀ i, 1 ≤ i → i < e.entered →
      SingleThreaded.Step working (states i) (states (i+1)))
    (h : Accepted d (fun i => (states i).value) w method e)
    (success : e.reason ≠ .cancelled) : Publication where
  driver := d
  method := method
  stop := e
  reference := .mpir (MPIRViewportPrefix.fromStates (coefficient := 32)
    inputX inputY working states (by norm_num) copyX copyY zero hx hy
    (fun i lo hi => SingleThreaded.step_error (steps i lo hi)))
  word := w
  accepted := h
  commit := success

/-- Any deterministic encoding of the sign, binade, extracted bits
and projections receives the identical ordered input, including zero.
It need not factor through decoded complex values. -/
theorem Strict.packed {α : Type} (h : Strict d z fast rx ry) (pack : WordPair → α) :
    (Indices (d.strict fast)).map (fun i => pack (keys d.format fast i)) =
      (Indices (d.strict z)).map (fun i => pack (keys d.format z i)) := by
  rw [← h.agree.1]
  exact List.map_congr_left fun i hi => congrArg pack (h.agree.2 i hi)

open HybridReturnMap (Event Producer finish)

/-- This is the private builder boundary, including cancellation. Only a
successful fold may be decoded as a publication. -/
def commit {α β : Type} (e : LoopExit) (rows : List α) (push : β → α → β)
    (initial : β) (ordinary : Producer → Option (β × LoopExit)) (choice : Producer) :=
  let suffix := if e.reason = .cancelled then [Event.cancel] else []
  finish push ordinary choice e (rows.map Event.append ++ suffix) initial

theorem commit_eq {α β : Type} (e : LoopExit) (rows : List α) (push : β → α → β)
    (initial : β) (ordinary : Producer → Option (β × LoopExit)) (choice : Producer) :
    commit e rows push initial ordinary choice =
      if e.reason = .cancelled then none else some (rows.foldl push initial,e) := by
  unfold commit
  dsimp only
  split
  · rw [HybridReturnMap.private_prefix]
    rfl
  · rw [List.append_nil]
    exact HybridReturnMap.whole_commit ..

theorem Strict.builder {α β : Type} (h : Strict d z fast rx ry) (pack : WordPair → α)
    (push : β → α → β) (initial : β) (fallback : Producer → Option (β × LoopExit))
    (selected : Producer) :
    commit (d.strict fast) ((Indices (d.strict fast)).map fun i => pack (keys d.format fast i))
      push initial fallback selected =
    commit (d.strict z) ((Indices (d.strict z)).map fun i => pack (keys d.format z i))
      push initial fallback selected := by
  rw [h.packed pack,h.agree.1]

theorem Publication.complete {α β : Type} (r : Publication) (wire : ℕ → α)
    (push : β → α → β) (initial : β) (fallback : Producer → Option (β × LoopExit))
    (selected : Producer) :
    HybridPublication.commit r.stop ((Indices r.stop).map wire) push initial fallback selected =
      some (((List.range (r.stop.entered+1)).map wire).foldl push initial,r.stop) := by
  rw [commit_eq,ite_eq_right r.commit,Indices,serial_samples]

/-- Even with different physical exit counts the native period convention
depends only on the chosen observer. The additional row is the origin. -/
theorem Publication.period (r : Publication) : r.stop.maybePeriod .singleThreaded =
    if r.stop.reason = .nearReturn then some (r.numeric.data.last+1) else none := by
  rw [LoopExit.maybePeriod,serial_samples,List.length_range]
  rfl

end
end FractalSharkProofs.ReferenceOrbit.HybridPublication
