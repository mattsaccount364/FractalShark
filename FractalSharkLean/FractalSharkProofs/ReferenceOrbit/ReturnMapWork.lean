module

public import Mathlib.Analysis.Asymptotics.Defs
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring
import Mathlib.Tactic.NormNum

/-!
Work of the reference producer, up to and including delivery of each sample.
The numerical conditions permitting an endpoint are separate. In particular,
depth or period alone never authorizes reuse. Costs are units of arithmetic
and word traffic, not elapsed times. Failed probes, failed fits, readback,
reconstruction and the cost of repeated samples must all be accounted for.
-/
@[expose] public section

namespace FractalSharkProofs.ReferenceOrbit.ReturnMapWork

open Filter Asymptotics

/-- One product for the linear term of each coefficient and just the upper
triangle of the convolution, as in ReturnPolynomial::Advance. -/
def products : ℕ → ℕ
  | 0 => 0
  | d+1 => products d + 1 + (d+1)/2

theorem product_cap {d : ℕ} (h : d ≤ 4) : products d ≤ 8 := by
  have : d = 0 ∨ d = 1 ∨ d = 2 ∨ d = 3 ∨ d = 4 := by omega
  rcases this with rfl | rfl | rfl | rfl | rfl <;> decide

/-- The complex product in the training loop now uses three scalar
multiplications, or two for a square. At power d+1 there is one diagonal
pair precisely when the power is even. The remaining pairs are distinct. -/
def scalarProducts : ℕ → ℕ
  | 0 => 0
  | d+1 => scalarProducts d + 3 + 3*((d+1)/2) - (if (d+1)%2 = 0 then 1 else 0)

theorem coefficient_saving {d : ℕ} (pos : 0 < d) (cap : d ≤ 4) :
    scalarProducts d + d/2 = 3*products d ∧ scalarProducts d < 4*products d := by
  have : d = 1 ∨ d = 2 ∨ d = 3 ∨ d = 4 := by omega
  rcases this with rfl | rfl | rfl | rfl <;> decide

/-- Ordinary stretches can save work even if no usable return is found.
Lengths are actual executed steps, including any unused lookahead or retries.
The precision is the charged grid, including rounding to a supported bucket.
A monotone price can have plateaus (for example equal transform lengths). -/
structure Stage where
  count : ℕ
  bits : ℕ

namespace Stage

def steps (ss : List Stage) := (ss.map Stage.count).sum

def cost (ss : List Stage) (M : ℕ → ℕ) :=
  (ss.map fun s => s.count * M s.bits).sum

def saved (ss : List Stage) (M : ℕ → ℕ) (P : ℕ) :=
  (ss.map fun s => s.count * (M P - M s.bits)).sum

theorem account {ss : List Stage} {M : ℕ → ℕ} {P : ℕ}
    (mono : Monotone M) (widths : ∀ s ∈ ss, s.bits ≤ P) :
    cost ss M + saved ss M P = steps ss * M P := by
  induction ss with
  | nil => simp [cost, saved, steps]
  | cons s ss ih =>
    have h : M s.bits ≤ M P := mono (widths s (by simp))
    have tail := ih (fun u hu => widths u (by simp [hu]))
    have head : s.count * M s.bits + s.count * (M P - M s.bits) = s.count * M P := by
      rw [← Nat.mul_add, Nat.add_sub_of_le h]
    change s.count * M s.bits + cost ss M + (s.count * (M P - M s.bits) +
      saved ss M P) = (s.count + steps ss) * M P
    rw [Nat.add_mul]
    omega

/-- Exact break-even condition, including any fixed launch, verification,
and delivery surcharge B. Equal-width plateaus contribute no saving, even
if the planner requested many precision drops. -/
theorem faster_iff {ss : List Stage} {M : ℕ → ℕ} {P n extra : ℕ} (B : ℕ)
    (mono : Monotone M) (widths : ∀ s ∈ ss, s.bits ≤ P)
    (count : steps ss = n + extra) :
    cost ss M + B < n * M P ↔ B + extra * M P < saved ss M P := by
  have charges := account mono widths
  rw [count, Nat.add_mul] at charges
  omega

end Stage

/-- An active map is trained on the *logical* prefix. Its completed returns
advance the producer by whole periods, even when some source rows were
themselves repeats. A retry may reconstruct all these endpoints once. -/
structure Level where
  period : ℕ
  terms : ℕ
  positive : 0 < terms
  capacity : terms ≤ 4
  endpoints : ℕ
  retry : Bool

namespace Level

/-- Each scan advances p-1 coefficients. Reserve a square and up to four
Horner products for the rejected endpoint probe, and one failed tail probe.
On retry, charge the entire octic scan again at the upper price. -/
def training (l : Level) : ℕ :=
  products l.terms * (l.period - 1) + (l.terms + 1) +
    if l.retry then products 4 * (l.period - 1) + 1 else 0

/-- Evaluating each successful endpoint costs one square plus d Horner
products. The retry can reconstruct every endpoint at degree eight. -/
def evaluations (l : Level) : ℕ :=
  (l.terms + 1) * l.endpoints + if l.retry then 5 * l.endpoints else 0

theorem training_bound (l : Level) (pos : 0 < l.period) :
    l.training ≤ 16 * l.period := by
  have ht := l.capacity
  have hp := Nat.mul_le_mul_right (l.period - 1) (product_cap ht)
  unfold training
  rw [show products 4 = 8 by decide]
  split <;> omega

theorem evaluation_bound (l : Level) : l.evaluations ≤ 10 * l.endpoints := by
  have h := Nat.mul_le_mul_right l.endpoints (show l.terms+1 ≤ 5 from
    Nat.succ_le_succ l.capacity)
  unfold evaluations
  split <;> omega

end Level

/-- Largest level first. The next prefix includes the previous training
prefix and at least one complete return. Nonproductive fits can instead
be charged as extra scans. There is no divisibility assumption. -/
def Nested (small : ℕ) : ℕ → List Level → Prop
  | _, [] => True
  | top, l :: ls => small ≤ l.period ∧ l.period ≤ top ∧ Nested small (l.period/2) ls

/-- Horizon is the observed sample count for the outermost level, then
the next larger prefix length. Each productive level has at least one
completed return before that horizon. Gaps and non-divisor blocks are legal. -/
def Productive : ℕ → List Level → Prop
  | _, [] => True
  | horizon, l :: ls => 0 < l.endpoints ∧
      l.period + l.period*l.endpoints ≤ horizon ∧ Productive l.period ls

/-- Geometric separation is a consequence of completing a return before
constructing the next level. In particular, a trace of N samples with
minimum productive period p has at most log₂(N/p) productive levels.
Abandoned scans still need their own work charge. -/
theorem productive_depth {small horizon : ℕ} {ls : List Level}
    (base : small ≤ horizon) (low : ∀ l ∈ ls, small ≤ l.period)
    (fits : Productive horizon ls) :
    Nested small (horizon/2) ls ∧ 2^ls.length * small ≤ horizon := by
  induction ls generalizing horizon with
  | nil => simpa [Nested] using base
  | cons l ls ih =>
    obtain ⟨returns,room,rest⟩ := fits
    have lower := low l (by simp)
    have twice := Nat.mul_le_mul_left l.period (show 1 ≤ l.endpoints from returns)
    rw [Nat.mul_one] at twice
    obtain ⟨tower,depth⟩ := ih lower (fun u hu => low u (by simp [hu])) rest
    refine ⟨⟨lower,by omega,tower⟩,?_⟩
    rw [List.length_cons, pow_succ', Nat.mul_assoc]
    omega

def trained (ls : List Level) := (ls.map Level.training).sum
def evaluated (ls : List Level) := (ls.map Level.evaluations).sum
def covered (ls : List Level) := (ls.map fun l => l.period * l.endpoints).sum

/-- The sum of all training lengths is at most twice the largest period.
Each endpoint pays for at least the smallest period in new output rows.
The bounds count a repeated row only once, even deep in the hierarchy. -/
theorem nested_cost {small top : ℕ} {ls : List Level} (pos : 0 < small)
    (tower : Nested small top ls) :
    trained ls ≤ 32 * top ∧ small * evaluated ls ≤ 10 * covered ls := by
  induction ls generalizing top with
  | nil => simp [trained, evaluated, covered]
  | cons l ls ih =>
    obtain ⟨lower,upper,tail⟩ := tower
    obtain ⟨a,b⟩ := ih tail
    have fit := l.training_bound (by omega)
    have eval : small * l.evaluations ≤ 10 * (l.period * l.endpoints) := by
      calc
        _ ≤ l.period * (10 * l.endpoints) := Nat.mul_le_mul lower l.evaluation_bound
        _ = _ := by ring
    change l.training + trained ls ≤ _ ∧
      small * (l.evaluations + evaluated ls) ≤ 10 * (l.period*l.endpoints + covered ls)
    rw [Nat.mul_add, Nat.mul_add]
    constructor <;> omega

/-- Every earlier return is completely inside the next training prefix.
A row doesn't become a new ordinary step each time that prefix is promoted. -/
theorem productive_coverage {n : ℕ} {ls : List Level} (h : Productive n ls) :
    covered ls ≤ n := by
  induction ls generalizing n with
  | nil => simp [covered]
  | cons l ls ih =>
    obtain ⟨_,room,tail⟩ := h
    have inner := ih tail
    change l.period * l.endpoints + covered ls ≤ n
    omega

/-- A fixed small inner period need not control the whole rate. Charge all
inner evaluations to the top prefix: at most ten per row there, even if
we rebuild every level. Only the last map pays per outer endpoint. -/
theorem productive_cost {n : ℕ} {l : Level} {ls : List Level}
    (pos : ∀ a ∈ l :: ls, 0 < a.period) (h : Productive n (l :: ls)) :
    trained (l :: ls) + evaluated (l :: ls) ≤ 42 * l.period + 10 * l.endpoints := by
  obtain ⟨_,_,tail⟩ := h
  have one : 1 ≤ l.period := pos l (by simp)
  have inner := (productive_depth one (fun a ha => pos a (by simp [ha])) tail).1
  have tower : Nested 1 l.period (l :: ls) := ⟨one,le_rfl,inner⟩
  have fit := (nested_cost (by decide) tower).1
  have eval := (nested_cost (by decide) inner).2
  rw [Nat.one_mul] at eval
  have rows := productive_coverage tail
  have top := l.evaluation_bound
  change trained (l :: ls) + (l.evaluations + evaluated ls) ≤ _
  omega

/-- A trace of one successful private attempt. "plain" counts published
ordinary samples. "extra" covers speculative work, checkpoint reconstruction,
and setup in full-step units. "missed" includes every row of abandoned
training scans. Count the complete tail twice to cover a silent replay.
A partial final block only needs delivery of its already checked interiors. -/
structure Trace where
  plain : ℕ
  extra : ℕ
  missed : ℕ
  tail : ℕ
  partialRows : ℕ
  levels : List Level

namespace Trace

def samples (t : Trace) := t.plain + t.tail + t.partialRows + covered t.levels
def outside (t : Trace) := t.plain + t.extra + 8 * t.missed + 2 * t.tail

/-- W bounds constant-size control, word delivery and fixed-size mapped
metadata per row. F charges a full step, upper-bounding a training product,
a reduced step and precision-dependent row traffic up to common constants.
E bounds one endpoint product, including the widest allowed retry. -/
def work (t : Trace) (W F E : ℕ) :=
  t.samples * W + (t.outside + trained t.levels) * F + evaluated t.levels * E

def full (t : Trace) (F : ℕ) := t.samples * F

theorem output_floor (t : Trace) (W F E : ℕ) : t.samples * W ≤ t.work W F E := by
  unfold work
  omega

theorem restart_floor (t : Trace) (F discarded : ℕ) :
    t.full F ≤ discarded + t.full F := Nat.le_add_left _ _

/-- Finite bound. Multiplication by the smallest period avoids any rounding
or an off-by-one when the last block is incomplete. -/
theorem finite {t : Trace} {small top : ℕ} (W F E : ℕ)
    (pos : 0 < small) (tower : Nested small top t.levels) :
    small * t.work W F E ≤
      small * (t.samples * W + (t.outside + 32 * top) * F) + 10 * t.samples * E := by
  obtain ⟨a,b⟩ := nested_cost pos tower
  have h : covered t.levels ≤ t.samples := by unfold samples; omega
  unfold work
  rw [Nat.mul_add small (_ + _) _, ← Nat.mul_assoc small (evaluated _) E]
  exact Nat.add_le_add
    (Nat.mul_le_mul_left _ (Nat.add_le_add_left (Nat.mul_le_mul_right _ (Nat.add_le_add_left a _)) _))
    (Nat.mul_le_mul_right _ (b.trans (Nat.mul_le_mul_left _ h)))


/-- Sufficient conditions for an improvement by an unbounded scale k.
They constrain counts and the prices at the selected widths. In particular,
if the smallest period is fixed, the endpoint price must become negligible
for the conclusion to follow from this test. -/
structure Saving (t : Trace) (W F E k K small top : ℕ) : Prop where
  pos : 0 < small
  tower : Nested small top t.levels
  extraBound : t.outside ≤ K * top
  many : k * top ≤ t.samples
  delivery : k * W ≤ F
  cheaper : k * E ≤ small * F

/-- Division-free savings certificate. Failed fits must be counted in
outside. A replay to a checkpoint cannot silently make that work free. -/
theorem scaled {t : Trace} {W F E k K small top : ℕ}
    (h : t.Saving W F E k K small top) :
    k * t.work W F E ≤ (K + 43) * t.full F := by
  obtain ⟨fit,eval⟩ := nested_cost h.pos h.tower
  have write : k * (t.samples * W) ≤ t.samples * F := by
    rw [Nat.mul_left_comm]
    exact Nat.mul_le_mul_left _ h.delivery
  have head : k * ((t.outside + trained t.levels) * F) ≤ (K+32) * (t.samples * F) := by
    calc
      _ ≤ k * ((K*top + 32*top) * F) :=
        Nat.mul_le_mul_left k (Nat.mul_le_mul_right _ (Nat.add_le_add h.extraBound fit))
      _ = (K+32) * ((k * top) * F) := by ring
      _ ≤ _ := Nat.mul_le_mul_left _ (Nat.mul_le_mul_right _ h.many)
  have body : k * (evaluated t.levels * E) ≤ 10 * (t.samples * F) := by
    calc
      _ = evaluated t.levels * (k * E) := by ring
      _ ≤ evaluated t.levels * (small * F) := Nat.mul_le_mul_left _ h.cheaper
      _ = (small * evaluated t.levels) * F := by ring
      _ ≤ (10 * covered t.levels) * F := Nat.mul_le_mul_right _ eval
      _ ≤ (10 * t.samples) * F := Nat.mul_le_mul_right _ (Nat.mul_le_mul_left _ (by
        unfold samples; omega))
      _ = _ := by ring
  unfold work full
  rw [Nat.mul_add k (_ + _), Nat.mul_add k, Nat.add_mul K 43]
  rw [Nat.add_mul K 32] at head
  omega

theorem strict {t : Trace} {W F E k K small top : ℕ}
    (h : t.Saving W F E k K small top)
    (large : K + 43 < k) (nonempty : 0 < t.full F) :
    t.work W F E < t.full F := by
  apply (Nat.mul_lt_mul_left (show 0 < k by omega)).mp
  exact (scaled h).trans_lt (Nat.mul_lt_mul_of_pos_right large nonempty)

/-- From discrete scaling to little-o, without assuming any particular
multiplication algorithm, calculus approximation or empirical timing law. -/
theorem little_of_scaled {a b k : ℕ → ℕ} {C : ℕ}
    (grow : Tendsto k atTop atTop)
    (bound : ∀ᶠ n in atTop, k n * a n ≤ C * b n) :
    (fun n => (a n : ℝ)) =o[atTop] (fun n => (b n : ℝ)) := by
  rw [isLittleO_iff]
  intro c hc
  obtain ⟨m,hm⟩ := exists_nat_gt ((C : ℝ) / c)
  have hm' := (div_lt_iff₀ hc).mp hm
  filter_upwards [bound, grow.eventually (eventually_ge_atTop m)] with n h hn
  rw [Real.norm_of_nonneg (Nat.cast_nonneg _), Real.norm_of_nonneg (Nat.cast_nonneg _)]
  have pos : 0 < (m : ℝ) := lt_of_le_of_lt (by positivity) hm
  apply (mul_le_mul_iff_right₀ pos).mp
  calc
    _ ≤ (C : ℝ) * (b n : ℝ) := by exact_mod_cast (Nat.mul_le_mul_right (a n) hn).trans h
    _ ≤ ((m : ℝ) * c) * (b n : ℝ) := mul_le_mul_of_nonneg_right hm'.le (Nat.cast_nonneg _)
    _ = _ := by ring

theorem strict_order {t : ℕ → Trace} {W F E k small top : ℕ → ℕ} {K : ℕ}
    (grow : Tendsto k atTop atTop)
    (good : ∀ᶠ i in atTop, (t i).Saving (W i) (F i) (E i) (k i) K (small i) (top i)) :
    (fun i => ((t i).work (W i) (F i) (E i) : ℝ)) =o[atTop]
      (fun i => ((t i).full (F i) : ℝ)) :=
  little_of_scaled (C := K+43) grow (good.mono fun _ h => scaled h)
/-- k is bounded by the last period p and by N/p. All failed work,
including rescans, speculative batches and tails, is charged to outside.
There is no growing lower bound on the periods of the earlier levels. -/
def Promoted (t : Trace) (k K : ℕ) : Prop :=
  ∃ l ls, t.levels = l :: ls ∧ (∀ a ∈ t.levels, 0 < a.period) ∧
    Productive t.samples t.levels ∧ t.outside ≤ K * l.period ∧
    k ≤ l.period ∧ k * l.period ≤ t.samples

/-- Even charging every endpoint at full price, the normalized cost is
at most (K+53)/k. In particular, k can grow without bound when both p and
N/p grow and full steps increasingly dominate fixed-word delivery. -/
theorem promoted_scale {t : Trace} {W F k K : ℕ}
    (h : t.Promoted k K) (price : k * W ≤ F) :
    k * t.work W F F ≤ (K + 53) * t.full F := by
  obtain ⟨l,ls,eq,pos,success,extra,large,many⟩ := h
  rw [eq] at pos success
  have charges := productive_cost pos success
  have room := success.2.1
  have ends : k * l.endpoints ≤ t.samples :=
    (Nat.mul_le_mul_right _ large).trans (by omega)
  have count : k * (t.outside + trained t.levels + evaluated t.levels) ≤ (K + 52) * t.samples := by
    calc
      _ ≤ k * ((K+42) * l.period + 10 * l.endpoints) := by
        rw [eq, Nat.add_mul K 42]
        exact Nat.mul_le_mul_left k (by omega)
      _ = (K+42) * (k * l.period) + 10 * (k * l.endpoints) := by ring
      _ ≤ (K+42) * t.samples + 10 * t.samples :=
        Nat.add_le_add (Nat.mul_le_mul_left _ many) (Nat.mul_le_mul_left _ ends)
      _ = _ := by ring
  unfold work full
  calc
    _ = t.samples * (k * W) +
        (k * (t.outside + trained t.levels + evaluated t.levels)) * F := by ring
    _ ≤ t.samples * F + ((K+52) * t.samples) * F :=
      Nat.add_le_add (Nat.mul_le_mul_left _ price) (Nat.mul_le_mul_right _ count)
    _ = _ := by ring

theorem promoted_order {t : ℕ → Trace} {W F k : ℕ → ℕ} {K : ℕ}
    (grow : Tendsto k atTop atTop)
    (good : ∀ᶠ i in atTop, (t i).Promoted (k i) K ∧ k i * W i ≤ F i) :
    (fun i => ((t i).work (W i) (F i) (F i) : ℝ)) =o[atTop]
      (fun i => ((t i).full (F i) : ℝ)) :=
  little_of_scaled (C := K+53) grow (good.mono fun _ h => promoted_scale h.1 h.2)

/-- A cold bounded run may scan its first eligible prefix once more to
recover wide centers. In a productive hierarchy that prefix is at most
the largest trained block. Each interruption of an ordinary stretch can
also discard the unused part of one capture plus one prefetched batch.
Count these in full-step units, including partial batches. -/
def withCapture (t : Trace) (scan interruptions batch : ℕ) : Trace :=
  { t with extra := t.extra + scan + interruptions * (2 * batch) }

theorem capture_cost (t : Trace) (scan interruptions batch W F E : ℕ) :
    (t.withCapture scan interruptions batch).work W F E =
      t.work W F E + (scan + interruptions * (2 * batch)) * F := by
  simp only [work, samples, outside, withCapture]
  ring

/-- Extra prefetch and materialization preserve the strict-order bound
if discarded batches together span O(top) rows. A failed training prefix
that exceeds top must instead be charged explicitly as abandoned work. -/
theorem Saving.withCapture {t : Trace} {W F E k K small top : ℕ}
    (h : t.Saving W F E k K small top) {scan interruptions batch C : ℕ}
    (prefixBound : scan ≤ top) (waste : interruptions * batch ≤ C * top) :
    (t.withCapture scan interruptions batch).Saving W F E k (K + 1 + 2*C) small top := by
  refine ⟨h.pos, h.tower, ?_, h.many, h.delivery, h.cheaper⟩
  have base := h.extraBound
  simp only [outside, Trace.withCapture] at base ⊢
  rw [Nat.add_mul, Nat.add_mul, Nat.one_mul, Nat.mul_assoc, Nat.mul_left_comm interruptions 2]
  omega

theorem captured_order {t : ℕ → Trace} {W F E k small top scan interruptions : ℕ → ℕ}
    {K C batch : ℕ} (grow : Tendsto k atTop atTop)
    (good : ∀ᶠ i in atTop, (t i).Saving (W i) (F i) (E i) (k i) K (small i) (top i) ∧
      scan i ≤ top i ∧ interruptions i * batch ≤ C * top i) :
    (fun i => (((t i).withCapture (scan i) (interruptions i) batch).work
      (W i) (F i) (E i) : ℝ)) =o[atTop] (fun i => ((t i).full (F i) : ℝ)) := by
  exact strict_order (t := fun i => (t i).withCapture (scan i) (interruptions i) batch)
    (small := small) (top := top) (K := K + 1 + 2*C) grow
    (good.mono fun _ h => h.1.withCapture h.2.1 h.2.2)


/-- A family whose exponent goes from n to 2n, at one bit per unit of
binary zoom exponent (other linear conventions only change constants).
No speed advantage is needed from narrower evaluations: even at the full
price, increasing both the smallest useful period and the number of
outer repetitions suffices. Only a linear lower bound on M is used. -/
theorem doubled_depth {t : ℕ → Trace} {small top M : ℕ → ℕ} {K : ℕ}
    (linear : ∀ n, n ≤ M n)
    (geometry : ∀ᶠ n in atTop, 0 < small n ∧ Nested (small n) (top n) (t n).levels ∧
      (t n).outside ≤ K * top n ∧ n * top n ≤ (t n).samples ∧ n ≤ small n) :
    (fun n => ((t n).work 1 (M (2*n)) (M (2*n)) : ℝ)) =o[atTop]
      (fun n => ((t n).full (M (2*n)) : ℝ)) := by
  apply strict_order (k := id) (small := small) (top := top) (K := K) tendsto_id
  filter_upwards [geometry] with n h
  obtain ⟨pos,nest,extra,many,low⟩ := h
  exact ⟨pos,nest,extra,many,by simpa using (show n ≤ 2*n by omega).trans (linear (2*n)),
    Nat.mul_le_mul_right _ low⟩

/-- A fixed parent is different. It can still give little-o if the endpoint
arithmetic stays bounded while full precision and the repeat count grow.
The spare work includes retries at the *actual* price used for them. -/
theorem fixed_parent {t : ℕ → Trace} {F E top k : ℕ → ℕ} {K : ℕ}
    (grow : Tendsto k atTop atTop)
    (good : ∀ᶠ n in atTop, Nested 1 (top n) (t n).levels ∧
      (t n).outside ≤ K * top n ∧ k n * top n ≤ (t n).samples ∧
      k n * (E n + 1) ≤ F n) :
    (fun n => ((t n).work 1 (F n) (E n) : ℝ)) =o[atTop]
      (fun n => ((t n).full (F n) : ℝ)) := by
  apply strict_order (k := k) (small := fun _ => 1) (top := top) (K := K) grow
  filter_upwards [good] with n h
  obtain ⟨nest,extra,many,width⟩ := h
  rw [Nat.mul_add] at width
  exact ⟨by decide,nest,extra,many,by omega,by omega⟩

/-- One conditional two-level family: first train at n, then at n². Each
level completes n-1 returns. The second scan includes all the inner copies.
Use the expensive degree at both levels even in this upper-bound example. -/
def twoLevels (n : ℕ) : Trace :=
  { plain := n, extra := 0, missed := 0, tail := 0, partialRows := 0
    levels := [⟨n*n,4,by decide,by decide,n-1,false⟩, ⟨n,4,by decide,by decide,n-1,false⟩] }

theorem sample_count {n : ℕ} (hn : 2 ≤ n) : (twoLevels n).samples = n^3 := by
  simp only [samples, twoLevels, covered, List.map_cons, List.map_nil, List.sum_cons,
    List.sum_nil, add_zero]
  have h1 : n * (n-1) + n = n*n := by
    rw [Nat.mul_sub_one]; exact Nat.sub_add_cancel (by nlinarith)
  have h2 : n*n * (n-1) + n*n = n^3 := by
    have hl : n*n ≤ n*n*n := by
      simpa using Nat.mul_le_mul_left (n*n) (show 1 ≤ n by omega)
    rw [Nat.mul_sub_one, Nat.sub_add_cancel hl]
    ring
  omega

theorem two_level_saving {n F : ℕ} (hn : 2 ≤ n) (price : n ≤ F) :
    (twoLevels n).Saving 1 F F n 1 n (n*n) := by
  have step : 2*n ≤ n*n := Nat.mul_le_mul_right n hn
  refine ⟨by omega,?_,?_,?_,by simpa using price,le_rfl⟩
  · simp only [twoLevels, Nested]
    exact ⟨by omega,le_rfl,le_rfl,by omega,trivial⟩
  · simp only [outside, twoLevels, one_mul, mul_zero, add_zero]
    omega
  · rw [sample_count hn]
    exact le_of_eq (by ring)

/-- Concrete rates, not a timing prediction. If a step costs P² work at
precision P=2n, the ordinary model costs exactly 4n⁵ and the hierarchy
costs at most 176n⁴. A quasi-linear M still satisfies doubled_depth. -/
theorem quadratic_rates {n : ℕ} (hn : 2 ≤ n) :
    (twoLevels n).full ((2*n)^2) = 4*n^5 ∧
      (twoLevels n).work 1 ((2*n)^2) ((2*n)^2) ≤ 176*n^4 := by
  have base : (twoLevels n).full ((2*n)^2) = 4*n^5 := by
    unfold full
    rw [sample_count hn]
    ring
  refine ⟨base, ?_⟩
  have h := scaled (two_level_saving hn (show n ≤ (2*n)^2 by nlinarith))
  rw [base] at h
  apply (mul_le_mul_iff_right₀ (show 0 < n by omega)).mp
  exact h.trans (le_of_eq (by ring))

theorem quadratic_order :
    (fun n : ℕ => ((twoLevels n).work 1 ((2*n)^2) ((2*n)^2) : ℝ)) =O[atTop]
      (fun n : ℕ => (n : ℝ)^4) := by
  refine isBigO_iff.mpr ⟨176, ?_⟩
  filter_upwards [eventually_ge_atTop 2] with n hn
  rw [Real.norm_of_nonneg (Nat.cast_nonneg _), Real.norm_of_nonneg (by positivity)]
  exact_mod_cast (quadratic_rates hn).2

/-- Why the exponent and total length alone do not imply acceleration.
In a trace without reuse, charging all ordinary advances at full price
already reaches the ordinary cost before any delivery cost. -/
theorem no_reuse (n W F E : ℕ) :
    let t : Trace := ⟨n,0,0,0,0,[]⟩
    t.full F ≤ t.work W F E := by
  simp [full, work, samples, outside, covered, trained, evaluated]

end Trace
end FractalSharkProofs.ReferenceOrbit.ReturnMapWork
