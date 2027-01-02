module

public import FractalSharkProofs.ReferenceOrbit.NewtonHierarchicalPrecision
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-! Sparse scalar replay, lazy magnitude bounds, and the forecast
used to request precision for the next correction. -/

@[expose] public section

namespace FractalSharkProofs.ReferenceOrbit.NewtonHierarchicalReplay
noncomputable section

open FeatureEndpoint NewtonHybridJet NewtonHierarchicalTransport NewtonHierarchicalPath
open NewtonHierarchicalPrecision

variable {a c : ℂ} {H : ℕ → ℂ} {U E : ℕ → ℝ} {x : Jet} {e : Radii}
  {s n start d l : ℕ}

/-- Copying a checkpoint to the training grid pays for both its
incoming disk and a new rounding error. No equality to a sequential
reconstruction of the same row is needed. -/
theorem anchor (path : Path a start s d l x e)
    (copy : ‖H s - x.z‖ + e.z ≤ E s) : ‖H s - orbit a s‖ ≤ E s :=
  (norm_sub_le_norm_sub_add_norm_sub _ x.z _).trans
    ((add_le_add le_rfl path.sound.1).trans copy)

/-- Replayed rows combine the uncertainty in the parameter, the
local arithmetic error and the scalar disk from the previous row. -/
theorem replay {b : ℂ} {input noise : ℝ} (prior : ‖H s - orbit a s‖ ≤ E s)
    (parameter : ‖b-a‖ ≤ input) (step : ‖H (s+1) - (H s ^ 2 + b)‖ ≤ noise)
    (paid : noise + ((2 * ‖H s‖ + E s) * E s + input) ≤ E (s+1)) :
    ‖H (s+1) - orbit a (s+1)‖ ≤ E (s+1) := by
  refine (norm_sub_le_norm_sub_add_norm_sub _ (H s ^ 2 + b) _).trans ?_
  refine (add_le_add step ?_).trans paid
  rw [orbit,add_sub_add_comm]
  exact (norm_add_le _ _).trans (add_le_add (square_disk le_rfl prior) parameter)

/-- Widen a positive radius before further squaring. Zero enclosures
remain exact. -/
theorem floor_safe {r minimum : ℝ} :
    r ≤ if r = 0 then 0 else max minimum r := by
  split
  · exact le_of_eq ‹r = 0›
  · exact le_max_right _ _

/-- A complete scalar tape may contain fresh anchors, reused rows
already valid at the same parameter, and dependent replayed rows.
Every job reads from its own anchor or from the old prefix. -/
inductive Row (a : ℂ) (H : ℕ → ℂ) (E : ℕ → ℝ) : ℕ → Prop where
  | saved {i : ℕ} (disk : ‖H i - orbit a i‖ ≤ E i) : Row a H E i
  | next {i : ℕ} {b : ℂ} {input noise : ℝ}
      (parameter : ‖b-a‖ ≤ input) (step : ‖H (i+1) - (H i ^ 2 + b)‖ ≤ noise)
      (paid : noise + ((2 * ‖H i‖ + E i) * E i + input) ≤ E (i+1)) : Row a H E (i+1)

/-- Begin at any accepted checkpoint, with no premise about discarded
rows. Each row can be an independent anchor or the next recurrence. -/
theorem suffix {first : ℕ} (head : ‖H first - orbit a first‖ ≤ E first)
    (rows : ∀ i, first < i → i ≤ n → Row a H E i) (pos : first ≤ n) :
    ‖H n - orbit a n‖ ≤ E n := by
  induction n with
  | zero => simpa [show first = 0 by omega] using head
  | succ n ih =>
    by_cases h : first = n + 1
    · exact h ▸ head
    cases rows (n+1) (by omega) le_rfl with
    | saved disk => exact disk
    | next param step paid =>
      exact replay (ih (fun i hi hj => rows i hi (by omega)) (by omega)) param step paid

theorem tape (first : ‖H 1 - a‖ ≤ E 1)
    (rows : ∀ i, 1 < i → i ≤ n → Row a H E i) (pos : 0 < n) :
    ‖H n - orbit a n‖ ≤ E n :=
  suffix (by simpa [orbit] using first) rows pos

/-- A sparse replay cut may replace an observed boundary even inside
an earlier jump. It is a saved row of the dense pass only after the
entire path from its independent anchor has been accounted for. -/
theorem cut_saved {first : ℕ} {H' : ℕ → ℂ} {E' : ℕ → ℝ}
    (head : ‖H first - orbit a first‖ ≤ E first)
    (rows : ∀ i, first < i → i ≤ s → Row a H E i) (live : first ≤ s)
    (center : H' s = H s) (radius : E s ≤ E' s) : Row a H' E' s :=
  .saved (by rw [center]; exact (suffix head rows live).trans radius)

/-- A long gap begins at an existing anchor. The sparse pass records
positive multiples of the stride up to and including the last complete
one. Every requested offset has a live predecessor and is less than
one worker stride from it. Offset zero uses the anchor itself. -/
theorem cut_index {stride gap i : ℕ} (pos : 0 < stride) (hi : i ≤ gap) :
    stride * (i / stride) ≤ i ∧ i < stride * (i / stride) + stride ∧
    i / stride ≤ gap / stride := by
  have h := Nat.mod_add_div i stride
  have r := Nat.mod_lt i pos
  exact ⟨by omega, by omega, Nat.div_le_div_right hi⟩

/-- With the same deterministic training arithmetic and lossless
storage of the center and radius, the two passes recover exactly
the original sequence, even when a cut falls on a batch boundary. -/
theorem cut_exact {α : Type} (step : α → α) (seed : α) (stride i : ℕ) :
    (step^[i % stride]) ((step^[stride * (i / stride)]) seed) = (step^[i]) seed := by
  rw [← Function.iterate_add_apply, Nat.mod_add_div]

/-- A gap of g ordinary rows has floor(g/stride) new checkpoints.
They replace as many dense updates. Sparse preparation adds at most
one traversal, strictly less than doubling work for a nonempty gap. -/
theorem cut_work {stride gap : ℕ} (nonempty : 0 < gap) :
    let count := gap / stride
    stride * count + (gap - count) < 2 * gap := by
  dsimp
  by_cases h : gap / stride = 0
  · rw [h, Nat.mul_zero]; omega
  · rw [two_mul]
    exact Nat.add_lt_add_of_le_of_lt (Nat.mul_div_le gap stride)
      (Nat.sub_lt nonempty (Nat.pos_of_ne_zero h))

/-- A gap of two or more worker strides can be cut inside a single
window. In the dense phase every offset, even at the far edge, has
strictly fewer than half the original updates left after its cut. -/
theorem cut_span {stride gap i : ℕ} (pos : 0 < stride) (split : 2 * stride ≤ gap) (hi : i ≤ gap) :
    ∃ j ≤ gap / stride, stride * j ≤ i ∧ 2 * (i - stride * j) < gap := by
  obtain ⟨le, lt, count⟩ := cut_index pos hi
  exact ⟨i / stride, count, le, by omega⟩

/-- Two independent preparations run together. For two serialized
dense windows, one per gap, even charging both worst-case tails leaves
a shorter arithmetic dependency chain than the two uncut gaps. This
counts recurrence depth only, without queueing or packing costs. -/
theorem cut_pair {stride g h : ℕ} (left : 2 * stride ≤ g) (right : 2 * stride ≤ h)
    (pos : 0 < stride) :
    max (stride * (g / stride)) (stride * (h / stride)) + 2 * (stride - 1) < g + h := by
  have first := Nat.mul_div_le g stride
  have second := Nat.mul_div_le h stride
  omega

/-- A batch beginning after s updates packs H_(s+1) through H_(s+m).
Its extra row H_(s+m+1) seeds a new mapping. Copying the center and
radius before recycling the old mapping preserves the entire suffix,
even when the new batch uses a different selection of anchors. -/
theorem window_handoff {m : ℕ} {H' : ℕ → ℂ} {E' : ℕ → ℝ}
    (head : ‖H (s+1) - orbit a (s+1)‖ ≤ E (s+1))
    (current : ∀ i, s+1 < i → i ≤ s+m+1 → Row a H E i)
    (center : H' (s+m+1) = H (s+m+1)) (radius : E' (s+m+1) = E (s+m+1))
    (following : ∀ i, s+m+1 < i → i ≤ n → Row a H' E' i) (stop : s+m+1 ≤ n) :
    ‖H' n - orbit a n‖ ≤ E' n := by
  apply suffix _ following stop
  rw [center, radius]
  exact suffix head current (by omega)

section
variable {α β : Type} (read : ℕ → α) (pack : α → β)

/-- The device receives a separate packed copy. A batch of m updates
has m device inputs, even though the CPU window contains m+1 rows. -/
def packedRows (s : ℕ) : ℕ → List β
  | 0 => []
  | m+1 => pack (read (s+1)) :: packedRows (s+1) m

theorem packed_join (s m n : ℕ) :
    packedRows read pack s m ++ packedRows read pack (s+m) n =
      packedRows read pack s (m+n) := by
  induction m generalizing s with
  | zero => simp [packedRows]
  | succ m ih =>
    rw [Nat.succ_add]
    simp only [packedRows, List.cons_append]
    rw [show s+m.succ = s+1+m by omega, ih]

def packedWindows (s : ℕ) : List ℕ → List β
  | [] => []
  | m::ms => packedRows read pack s m ++ packedWindows (s+m) ms

/-- Windowing preserves the device input sequence for the same tape.
Only evaluation order across disjoint storage can change. The statement
assumes completed packing and immutable packed buffers until the join. -/
theorem stream_order (s : ℕ) (lengths : List ℕ) :
    packedWindows read pack s lengths = packedRows read pack s lengths.sum := by
  induction lengths generalizing s with
  | nil => rfl
  | cons m ms ih => rw [packedWindows, ih, packed_join, List.sum_cons]

/-- The full batch, a short last batch and an extension use the same
one-row carry. Subtraction is safe before forming the next launch. -/
theorem window_size {first length cap : ℕ} (live : first < length-1) (positive : 0 < cap) :
    let count := min cap (length-1-first)
    let next := min cap (length-1-first-count)
    0 < count ∧ count+1 ≤ cap+1 ∧ first+count+1 ≤ length ∧
      first+count+next+1 ≤ length ∧ (next = 0 ↔ first+count+1 = length) := by
  dsimp
  omega

end

/-- A split at step m assigns the anchor itself to the right job.
In particular two adjacent anchors need no recurrence between them. -/
theorem split {first i m last : ℕ} (row : first ≤ i ∧ i < last) :
    (first ≤ i ∧ i < m ∧ ¬(m ≤ i ∧ i < last)) ∨
    (m ≤ i ∧ i < last ∧ ¬(first ≤ i ∧ i < m)) := by omega

/-- The lazy journal has a fixed base parameter. A jump contributes
one observed endpoint. Its other rows are reconstructed only when
a later request needs the prefix. An ordinary observation and a jump
of length one both have an empty interior. -/
inductive Journal (a : ℂ) (U : ℕ → ℝ) : ℕ → Prop where
  | nil : Journal a U 0
  | push {i k : ℕ} {t : ℝ} (prev : Journal a U i)
      (sources : k ≤ i) (entrance : ‖orbit a i‖^2 ≤ t)
      (interior : ∀ j, j < k → U (j+1) + variation U t j ≤ U (i+(j+1)))
      (endpoint : ‖orbit a (i+(k+1))‖ ≤ U (i+(k+1))) : Journal a U (i+(k+1))

theorem Journal.envelope (journal : Journal a U n) :
    ∀ j, 1 ≤ j → j ≤ n → ‖orbit a j‖ ≤ U j := by
  induction journal with
  | nil => omega
  | @push i k t prev sources entrance interior endpoint ih =>
    intro j pos lt
    by_cases old : j ≤ i
    · exact ih j pos old
    by_cases last : j = i+(k+1)
    · rwa [last]
    let p := j-i-1
    have index : j = i+(p+1) := by unfold p; omega
    have step : p < k := by unfold p; omega
    rw [index]
    exact (actual (ih (p+1) (by omega) (by omega))
      (difference entrance (fun r hr hr' => ih r hr (by omega)))).trans (interior p step)

/-- Source magnitudes can serve the next, longer return, including
when they themselves were obtained by nesting shorter returns. -/
theorem Journal.domain {r R : ℝ} (journal : Journal a U n)
    (scale : 0 < r) (radius : 0 < R)
    (shift : NewtonHybridNorm.size r (variableAt c - scalar a) ≤ R) :
    Domain a c n r R U := ⟨scale,radius,journal.envelope,shift⟩

/-- Conditional cost of the quadratic residual in the next pass.
The measured curvature is a predictor. A true bound on the future
correction and curvature is needed for the conclusion. -/
theorem forecast {u β : ℤ} {step curvature : ℝ} (pos : 0 ≤ step)
    (small : step ≤ (2:ℝ)^(-u)) (ratio : curvature ≤ (2:ℝ)^β) :
    curvature * step^2 ≤ (2:ℝ)^(-(2*u-β)) := by
  refine (mul_le_mul_of_nonneg_right ratio (sq_nonneg _)).trans ?_
  refine (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ pos small 2) (by positivity)).trans_eq ?_
  rw [pow_two, ← zpow_add₀ (by norm_num), ← zpow_add₀ (by norm_num)]
  congr 1
  ring

/-- First-pass bid from the search residual. Write s for the estimated
slope exponent and e for minus the squared residual exponent. The
significand can cost one bit. The premise about D and Q is conditional:
the search does not supply certified derivatives to the solver. -/
theorem first_bid {s e : ℤ} {step curvature : ℝ}
    (stepBound : step^2 ≤ (2:ℝ)^(1 - e) * ((2:ℝ)^(-s))^2)
    (ratio : curvature ≤ (2:ℝ)^s) :
    curvature * step^2 ≤ (2:ℝ)^(1 - (s+e)) := by
  refine (mul_le_mul_of_nonneg_right ratio (sq_nonneg _)).trans ?_
  refine (mul_le_mul_of_nonneg_left stepBound (by positivity)).trans_eq ?_
  rw [pow_two, ← zpow_add₀ (by norm_num), ← zpow_add₀ (by norm_num),
    ← zpow_add₀ (by norm_num)]
  congr 1
  ring

/-- The search observation may only cap the nominal first pass.
No residual or a zero scale estimate preserves the old bid. -/
def firstGoal (nominal scale : ℕ) (exponent : Option ℤ) :=
  match exponent with
  | none => nominal
  | some e => if scale = 0 then nominal
    else min nominal ((scale + 1) / 2 + (-e).toNat + 64)

theorem firstGoal_bounds {nominal scale : ℕ} (exponent : Option ℤ) :
    min nominal 64 ≤ firstGoal nominal scale exponent ∧
    firstGoal nominal scale exponent ≤ nominal := by
  cases exponent with
  | none => simp [firstGoal]
  | some e => simp only [firstGoal]; split <;> omega

/-- Intermediate widths train a reusable mixed model. Short operands can
fit more diagonals and wide orbits may lower the first recurrence width. -/
def trainingGoal (full nominal scale : ℕ) (exponent : Option ℤ) :=
  if 1024 < full ∧ full ≤ 12288 then nominal else firstGoal nominal scale exponent

theorem training_floor {full nominal scale : ℕ} (exponent : Option ℤ)
    (fits : 1024 < full ∧ full ≤ 12288) :
    trainingGoal full nominal scale exponent = nominal := by
  simp [trainingGoal, fits]

theorem training_bounds {full nominal scale : ℕ} (exponent : Option ℤ) :
    min nominal 64 ≤ trainingGoal full nominal scale exponent ∧
      trainingGoal full nominal scale exponent ≤ nominal := by
  unfold trainingGoal
  split
  · omega
  · exact firstGoal_bounds exponent

/-- A bare seed has zero stored residual, not a measured zero of the
orbit. On a wide seed with room for a prefix and one repeat, try zero
bits of residual gain. Other valid observations follow the usual bid.
Invalid or nonfinite measurements keep the nominal pass in C++. -/
def seedGoal (full nominal scale period : ℕ) (exponent : Option ℤ) :=
  let bid := if exponent.isNone ∧ 12288 < (scale + 1)/2 ∧ 2*32 ≤ period
    then some 0 else exponent
  trainingGoal full nominal scale bid

theorem seed_bounds {full nominal scale period : ℕ} (exponent : Option ℤ) :
    min nominal 64 ≤ seedGoal full nominal scale period exponent ∧
      seedGoal full nominal scale period exponent ≤ nominal :=
  training_bounds _

theorem bare_seed {full nominal scale period : ℕ}
    (wide : 12288 < full) (slope : 12288 < (scale+1)/2) (long : 64 ≤ period) :
    seedGoal full nominal scale period none = min nominal ((scale+1)/2 + 64) := by
  have pos : scale ≠ 0 := by omega
  simp [seedGoal, slope, long, trainingGoal, firstGoal, pos, not_le.mpr wide]


/-- A poor forecast cannot decrease an existing goal or request more
than the final budget. This alone says nothing about acceptance. -/
theorem capped {goal bits : ℕ} (legal : goal ≤ bits) (estimate : ℤ) (guard : ℕ) :
    let next := max goal (min bits (estimate.toNat + guard))
    goal ≤ next ∧ next ≤ bits :=
  ⟨le_max_left _ _,max_le legal (min_le_left _ _)⟩

/-- Before pricing a visit at any derivative scale, check the exponent
of the larger constant bound. The weighted terms are nonnegative.
Equality already fails the open half-domain test. This excludes no
proposal that would pass that test with the same disks. It says
nothing about a future pass with different disks. -/
theorem outside_half {t b : Radii} {input shift : Jet} {r rounded : ℝ} {domain exponent : ℤ}
    (ht : t.Above input) (hb : b.Above shift) (hr : 0 ≤ r)
    (leading : (2:ℝ)^exponent ≤ max t.z b.z) (outside : domain - 1 ≤ exponent)
    (outward : max (t.weight r) (b.weight r) ≤ rounded) :
    ¬rounded < (2:ℝ)^domain / 2 := by
  have constant {u : Radii} {v : Jet} (h : u.Above v) : u.z ≤ u.weight r := by
    have hd := (norm_nonneg _).trans h.2.1
    have hq := (norm_nonneg _).trans h.2.2
    exact le_trans (le_add_of_nonneg_right (mul_nonneg hr hd))
      (le_add_of_nonneg_right (mul_nonneg (div_nonneg (sq_nonneg r) (by norm_num : (0:ℝ) ≤ 2)) hq))
  have lower := zpow_le_zpow_right₀ (by norm_num : (1:ℝ) ≤ 2) outside
  rw [zpow_sub₀ (by norm_num : (2:ℝ) ≠ 0), zpow_one] at lower
  exact not_lt.mpr (lower.trans (leading.trans ((max_le_max (constant ht) (constant hb)).trans outward)))

/-- A single lower exponent for the input slope can separate all
weighted distances from zero before loading individual nodes. This
only screens the work estimate. It cannot justify division by a node
difference, which needs separation of the constant terms. -/
theorem node_factor {input label : Jet} {gap scale domain : ℤ} {charge : ℝ}
    (large : 2 * (2:ℝ)^gap ≤ ‖input.d‖) (small : ‖label.d‖ ≤ (2:ℝ)^gap)
    (paid : NewtonHybridNorm.size ((2:ℝ)^scale) (input-label) ≤ charge) :
    (2:ℝ)^(-max 0 (domain-1-gap-scale)) ≤ min 1 ((2:ℝ)^(1-domain)*charge) := by
  have pos : (0:ℝ) < 2 := by norm_num
  have distance : (2:ℝ)^gap ≤ ‖input.d-label.d‖ := by
    linarith [norm_le_norm_sub_add input.d label.d]
  have part := (NewtonHybridNorm.components (zpow_pos pos scale) paid).2.1
  have lower := (le_div_iff₀ (zpow_pos pos scale)).mp (distance.trans part)
  refine le_min ?_ ?_
  · rw [← zpow_zero (2:ℝ)]
    exact zpow_le_zpow_right₀ (by norm_num) (by omega)
  · refine le_trans ?_ (mul_le_mul_of_nonneg_left lower (by positivity))
    rw [← zpow_add₀ pos.ne', ← zpow_add₀ pos.ne']
    exact zpow_le_zpow_right₀ (by norm_num) (by omega)

/-- Even giving the clipped product every recorded node, including
ones the half-domain test may discard, cannot pay the exponent gap.
The native comparison divides the nonnegative gap by the positive
node count to avoid forming a potentially overflowing product. -/
theorem table_screen {count : ℕ} {saving massExp targetExp : ℤ}
    {mass target estimate : ℝ} (factors : List ℝ)
    (positive : 0 ≤ saving)
    (enough : saving * (count:ℤ) ≤ massExp-targetExp-1)
    (base : (2:ℝ)^massExp ≤ mass) (high : target < (2:ℝ)^(targetExp+1))
    (used : factors.length ≤ count) (bounds : ∀ f ∈ factors, (2:ℝ)^(-saving) ≤ f)
    (outward : mass*factors.prod ≤ estimate) : ¬estimate < target := by
  have pos : (0:ℝ) < 2 := by norm_num
  have unit : (2:ℝ)^(-saving) ≤ 1 := by
    rw [← zpow_zero (2:ℝ)]
    exact zpow_le_zpow_right₀ (by norm_num) (by omega)
  have product : ∀ xs : List ℝ, (∀ f ∈ xs, (2:ℝ)^(-saving) ≤ f) →
      ((2:ℝ)^(-saving))^xs.length ≤ xs.prod := by
    intro xs
    induction xs with
    | nil => simp
    | cons x xs ih =>
      intro h
      simp only [List.length_cons, List.prod_cons, pow_succ']
      exact mul_le_mul (h x (by simp)) (ih (fun y hy => h y (by simp [hy])))
        (by positivity) (le_trans (by positivity) (h x (by simp)))
  have all := (pow_le_pow_of_le_one (zpow_pos pos (-saving)).le unit used).trans
    (product factors bounds)
  refine not_lt.mpr (high.le.trans (le_trans ?_ ((mul_le_mul base all (by positivity)
    ((zpow_pos pos _).le.trans base)).trans outward)))
  rw [← zpow_natCast, ← zpow_mul, ← zpow_add₀ pos.ne', neg_mul]
  exact zpow_le_zpow_right₀ (by norm_num) (by omega)

/-- On the native scratch grid the value-only preflight repeats the
two center subtractions used by the full forecast. The charged distance
includes that center, its radius and both derivative terms. Even an
excluded node (factor 1) can be given this optimistic exponent. -/
theorem value_factor {gap domain : ℤ} {charge : ℝ} {center : ℂ}
    (component : (2:ℝ)^gap ≤ ‖center‖) (paid : ‖center‖ ≤ charge) :
    (2:ℝ)^(-max 0 (domain-1-gap)) ≤ min 1 ((2:ℝ)^(1-domain)*charge) := by
  refine le_min ?_ ?_
  · rw [← zpow_zero (2:ℝ)]
    exact zpow_le_zpow_right₀ (by norm_num) (by omega)
  · refine le_trans ?_ (mul_le_mul_of_nonneg_left (component.trans paid) (by positivity))
    rw [← zpow_add₀ (by norm_num : (2:ℝ) ≠ 0)]
    exact zpow_le_zpow_right₀ (by norm_num) (by omega)

/-- The value screen can discharge all factors with a single archived
maximum. Even an arbitrarily large derivative separation is irrelevant
here, because the constant coefficient is computed independently. -/
theorem value_node_factor {input label : Jet} {gap domain : ℤ} {charge : ℝ}
    (large : 2 * (2:ℝ)^gap ≤ ‖input.z‖) (small : ‖label.z‖ ≤ (2:ℝ)^gap)
    (paid : ‖input.z - label.z‖ ≤ charge) :
    (2:ℝ)^(-max 0 (domain-1-gap)) ≤ min 1 ((2:ℝ)^(1-domain)*charge) :=
  value_factor (by linarith [norm_le_norm_sub_add input.z label.z]) paid

/-- Each node has its own possible gain. A successful budget walk
subtracts all these gains from the initial exponent allowance. -/
theorem value_screen {massExp targetExp : ℤ} {mass target estimate : ℝ}
    (nodes : List (ℤ × ℝ))
    (bounds : ∀ f ∈ nodes, (2:ℝ)^(-f.1) ≤ f.2)
    (enough : (nodes.map Prod.fst).sum ≤ massExp-targetExp-1)
    (base : (2:ℝ)^massExp ≤ mass) (high : target < (2:ℝ)^(targetExp+1))
    (outward : mass*(nodes.map Prod.snd).prod ≤ estimate) : ¬estimate < target := by
  have product : ∀ xs : List (ℤ × ℝ), (∀ f ∈ xs, (2:ℝ)^(-f.1) ≤ f.2) →
      (2:ℝ)^(-(xs.map Prod.fst).sum) ≤ (xs.map Prod.snd).prod := by
    intro xs
    induction xs with
    | nil => simp
    | cons x xs ih =>
      intro h
      simp only [List.map_cons, List.sum_cons, List.prod_cons]
      rw [neg_add, zpow_add₀ (by norm_num : (2:ℝ) ≠ 0)]
      have hx := h x (by simp)
      exact mul_le_mul hx (ih (fun y hy => h y (by simp [hy]))) (by positivity)
        (le_trans (by positivity) hx)
  have lower := mul_le_mul base (product nodes bounds) (by positivity)
    (le_trans (by positivity) base)
  rw [← zpow_add₀ (by norm_num : (2:ℝ) ≠ 0)] at lower
  exact not_lt.mpr (high.le.trans ((zpow_le_zpow_right₀ (by norm_num) (by omega)).trans
    (lower.trans outward)))

/-- Differentiating a parameter power of degree k+1 on the half disk
costs at most its mass divided by the original radius. -/
theorem half_slope (k : ℕ) {r : ℝ} (hr : 0 ≤ r) (half : r ≤ 1/2) :
    ((k:ℝ)+1) * r^k ≤ 1 := by
  induction k with
  | zero => norm_num
  | succ k ih =>
    rw [Nat.cast_succ, pow_succ, ← mul_assoc, mul_right_comm]
    refine le_trans ?_ ih
    apply mul_le_mul_of_nonneg_right _ (pow_nonneg hr _)
    have : 0 ≤ (k:ℝ) := by positivity
    nlinarith

/-- If the derivative envelope is paid, any admissible new fit must
also pass the cheaper constant-term screen. Only the value radius is
needed. The factor two covers the 1/16 slope uncertainty. Declining
a proposal never constitutes a numerical acceptance. -/
theorem constant_screen {base err d exact budget unit : ℝ}
    (inherited : base ≤ err) (norm : d ≤ exact + max 1 d / 16)
    (envelope : exact ≤ budget) (hu : 0 ≤ unit)
    (ok : err < max 1 d * unit) :
    base < 2 * max 1 budget * unit := by
  apply lt_of_lt_of_le (lt_of_le_of_lt inherited ok)
  apply mul_le_mul_of_nonneg_right _ hu
  have lower := le_max_left (1:ℝ) budget
  have upper := le_max_right (1:ℝ) budget
  rcases le_total d 1 with hd | hd
  · rw [max_eq_left hd]; linarith
  · rw [max_eq_right hd] at norm ⊢; linarith

/-- Largest power of two strictly below the active precision. A supported
NTT session always has width at least two bits. -/
def smaller (width : ℕ) := if width < 2 then 0 else 2^(width-1).log2

theorem bucket {width : ℕ} (wide : 2 ≤ width) :
    smaller width < width ∧ width ≤ 2 * smaller width := by
  have lo := Nat.log2_self_le (show width-1 ≠ 0 by omega)
  have hi := Nat.lt_log2_self (n := width-1)
  rw [pow_succ] at hi
  simp only [smaller, ite_eq_right (not_lt.mpr wide)]
  omega

/-- Keep short tails and transient drops in their existing session.
When the bid still exceeds half the width, one eighth of a cheaper
bucket in reserve allows paying for a new transform. Filling this
bucket instead of taking the bid prevents immediate setup churn. -/
def sessionWidth (ntt : Bool) (width proposed left : ℕ) :=
  if proposed ≥ width then proposed
  else if ntt then
    if left ≤ 2048 then width
    else if proposed ≤ width / 2 then proposed
    else if 8192 ≤ smaller width ∧ proposed ≤ smaller width - smaller width / 8
      then smaller width else width
  else if max 64 (width / 8) < width - proposed then proposed else width

theorem no_underbid (ntt : Bool) {width proposed bits left : ℕ}
    (w : width ≤ bits) (r : proposed ≤ bits) :
    proposed ≤ sessionWidth ntt width proposed left ∧ sessionWidth ntt width proposed left ≤ bits := by
  have h : smaller width ≤ width := by
    by_cases big : 2 ≤ width
    · exact (bucket big).1.le
    simp only [smaller, ite_eq_left (lt_of_not_ge big), Nat.zero_le]
  unfold sessionWidth
  split_ifs <;> omega

/-- A decrease above the minimum supported transform either halves
the active width or explicitly crosses the next transform boundary.
Both cases fit the smaller storage class and leave two full batches. -/
theorem transform_drop {width proposed left : ℕ} (wide : 8192 < width)
    (drops : sessionWidth true width proposed left < width) :
    sessionWidth true width proposed left ≤ smaller width ∧ 2048 < left := by
  have h := (bucket (width := width) (by omega)).2
  simp only [sessionWidth, ↓reduceIte] at *
  split_ifs at * <;> omega


/-! The automatic CPU reader can see any monotone subsequence of the
publisher's immutable prefixes. A return or cancellation may occur in the
middle of a group. The caller joins before processing the remaining rows.
Use an arbitrary state (including a sticky failure flag) and arbitrary
transition so the result applies to the complete checking and map state. -/
section Reader

variable {RowType State : Type} {rows : List RowType} {step : State → RowType → State}
  {initial value : State} {i j : ℕ}

/-- Each acquire publishes exactly the rows between the two high-water
marks. No worker is required to observe every individual release. -/
inductive Received (step : State → RowType → State) (rows : List RowType)
    (initial : State) : ℕ → State → Prop where
  | start : Received step rows initial 0 initial
  | more {i j state} (previous : Received step rows initial i state)
      (monotone : i ≤ j) (written : j ≤ rows.length) :
      Received step rows initial j (((rows.take j).drop i).foldl step state)

theorem Received.prefix (observed : Received step rows initial i value) :
    value = (rows.take i).foldl step initial := by
  induction observed with
  | start => simp
  | @more i j state _ mono _ ih =>
    rw [ih]
    have h := List.take_append_drop i (rows.take j)
    rw [List.take_take, Nat.min_eq_left mono] at h
    exact (List.foldl_append ..).symm.trans (congrArg (List.foldl step initial) h)

/-- The suffix starts at the last *consumed* row, even if newer releases
were missed at shutdown. The result is exactly the serial fold, including
the terminal observation of a short batch. -/
theorem Received.drain (observed : Received step rows initial i value) :
    (rows.drop i).foldl step value = rows.foldl step initial := by
  rw [observed.prefix, ← List.foldl_append, List.take_append_drop]

/-- Discarding unprocessed observations after a failed bound cannot
resurrect the stage if the failure state is absorbing. -/
theorem Received.failed (observed : Received step rows initial i value)
    (stuck : ∀ row, step value row = value) :
    rows.foldl step initial = value := by
  rw [← observed.drain]
  generalize rows.drop i = tail
  induction tail with
  | nil => rfl
  | cons a as ih => rw [List.foldl_cons, stuck, ih]

end Reader

end
end FractalSharkProofs.ReferenceOrbit.NewtonHierarchicalReplay
