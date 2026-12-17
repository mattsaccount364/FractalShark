module
public import FractalSharkProofs.ReferenceOrbit.LAv3PairScreen

/-! The simple-compression allocation has exactly one slot per waypoint.
The logical count is a different quantity. In particular, a lookup of
the next slot has to be conditional even if the next sample is in range. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.LAv3.TailStream

variable {α : Type}

/-- The reference sequence models the CPU decompressor, including its
rounding. Equality to the original, uncompressed MPIR orbit is not assumed. -/
structure Table (α : Type) where
  entries : ℕ
  stored : ℕ
  pos : Fin stored → ℕ
  value : Fin stored → α
  next : α → α
  sample : ℕ → α
  first : ∃ j, pos j = 0
  inside : ∀ j, pos j < entries
  sorted : StrictMono pos
  hit : ∀ j, sample (pos j) = value j
  miss : ∀ i, i+1 < entries → (∀ j, pos j ≠ i+1) → sample (i+1) = next (sample i)

structure Cursor (α : Type) where
  index : ℕ
  slot : ℕ
  z : α

variable (t : Table α)

/-- The unread suffix is a cut in the physical array. The cut itself
is allowed to equal the array length. -/
structure Valid (w : Cursor α) : Prop where
  live : w.index < t.entries
  bound : w.slot ≤ t.stored
  cut : ∀ j : Fin t.stored, j.val < w.slot ↔ t.pos j ≤ w.index
  equal : w.z = t.sample w.index

/-- Contract of BinarySearch, independent of the search implementation. -/
def Latest (i : ℕ) (j : Fin t.stored) :=
  t.pos j ≤ i ∧ ∀ k : Fin t.stored, t.pos k ≤ i → k ≤ j

theorem hasLatest {i : ℕ} : ∃ j, Latest t i j := by
  classical
  let s := Finset.univ.filter fun j => t.pos j ≤ i
  obtain ⟨k,hk⟩ := t.first
  have h : s.Nonempty := ⟨k, by simp [s,hk]⟩
  refine ⟨s.max' h,(Finset.mem_filter.mp (s.max'_mem h)).2,?_⟩
  exact fun j hj => Finset.le_max' s j (by simp [s,hj])

def seek (i : ℕ) (j : Fin t.stored) : Cursor α :=
  ⟨i,j.val+1,t.next^[i-t.pos j] (t.value j)⟩

/-- Initialization after LA and every subsequent rewind replay only
the arithmetic gap following the selected waypoint. -/
theorem initialized (i : ℕ) (j : Fin t.stored) (hi : i < t.entries) (h : Latest t i j) :
    Valid t (seek t i j) := by
  refine ⟨hi,j.isLt,?_,?_⟩
  · intro k
    change k.val < j.val+1 ↔ t.pos k ≤ i
    exact ⟨fun hk => (t.sorted.monotone (show k ≤ j from Nat.le_of_lt_succ hk)).trans h.1,
      fun hk => Nat.lt_succ_of_le (h.2 k hk)⟩
  · have gap : ∀ n, t.pos j+n ≤ i →
        t.next^[n] (t.value j) = t.sample (t.pos j+n) := by
      intro n
      induction n with
      | zero => intro _; simp [t.hit]
      | succ n ih =>
        intro le
        have noHit : ∀ k, t.pos k ≠ t.pos j+n+1 := by
          intro k hk
          have lt := t.sorted.monotone (h.2 k (by omega))
          omega
        rw [Function.iterate_succ_apply', ih (by omega),
          ← t.miss (t.pos j+n) (by omega) noHit]
        rfl
    change t.next^[i-t.pos j] (t.value j) = t.sample i
    have e := gap (i-t.pos j) (by have := h.1; omega)
    rwa [Nat.add_sub_of_le h.1] at e

/-- Only a proof that the slot exists permits forming its address.
Both the final gap and an ordinary gap take the arithmetic branch. -/
def read (w : Cursor α) : Cursor α :=
  if h : w.slot < t.stored then
    let j : Fin t.stored := ⟨w.slot,h⟩
    if t.pos j = w.index+1 then ⟨w.index+1,w.slot+1,t.value j⟩
    else ⟨w.index+1,w.slot,t.next w.z⟩
  else ⟨w.index+1,w.slot,t.next w.z⟩

variable {t} {w : Cursor α}

theorem nextSlot (v : Valid t w) {j : Fin t.stored} (same : t.pos j = w.index+1) :
    j.val = w.slot := by
  have cut := v.cut j
  by_contra ne
  have h : w.slot < j.val := by omega
  let k : Fin t.stored := ⟨w.slot,h.trans j.isLt⟩
  have le := t.sorted (show k < j from h)
  have gt : ¬ t.pos k ≤ w.index := fun e => (lt_irrefl w.slot) ((v.cut k).mpr e)
  omega

theorem gap (v : Valid t w) (live : w.index+1 < t.entries)
    (noneHere : ∀ j, t.pos j ≠ w.index+1) :
    Valid t ⟨w.index+1,w.slot,t.next w.z⟩ := by
  refine ⟨live,v.bound,?_,by rw [v.equal, t.miss _ live noneHere]⟩
  intro j
  change j.val < w.slot ↔ t.pos j ≤ w.index+1
  rw [v.cut]
  have := noneHere j
  omega

theorem advance (v : Valid t w) (live : w.index+1 < t.entries) :
    Valid t (read t w) := by
  unfold read
  split
  next h =>
    let j : Fin t.stored := ⟨w.slot,h⟩
    by_cases eq : t.pos j = w.index+1
    · simp only [show t.pos ⟨w.slot,h⟩ = w.index+1 from eq, ite_true]
      refine ⟨live,h,?_,?_⟩
      · intro k
        change k.val < w.slot+1 ↔ t.pos k ≤ w.index+1
        rw [← eq, t.sorted.le_iff_le]
        exact Nat.lt_succ_iff
      · change t.value j = t.sample (w.index+1)
        rw [← eq, t.hit]
    · simp only [show t.pos ⟨w.slot,h⟩ ≠ w.index+1 from eq, ite_false]
      apply gap v live
      intro k hit
      have same : k = j := Fin.ext (nextSlot v hit)
      exact eq (same ▸ hit)
  next missing =>
    apply gap v live
    intro j hit
    exact missing ((nextSlot v hit) ▸ j.isLt)

theorem readIndex (t : Table α) (w : Cursor α) : (read t w).index = w.index+1 := by
  unfold read
  split
  · simp only; split <;> rfl
  · rfl

theorem many (v : Valid t w) (n : ℕ) (live : w.index+n < t.entries) :
    Valid t ((read t)^[n] w) ∧ ((read t)^[n] w).index = w.index+n := by
  induction n with
  | zero => exact ⟨v,rfl⟩
  | succ n ih =>
    obtain ⟨good,eq⟩ := ih (by omega)
    rw [Function.iterate_succ_apply']
    exact ⟨advance good (by omega),by rw [readIndex,eq]; rfl⟩

/-- An unconditional lookahead works exactly when some later waypoint
is still present. Reaching a valid logical successor alone is insufficient. -/
theorem lookahead (v : Valid t w) :
    w.slot < t.stored ↔ ∃ j, w.index < t.pos j := by
  constructor
  · intro h
    exact ⟨⟨w.slot,h⟩, lt_of_not_ge fun le => (lt_irrefl w.slot) ((v.cut _).mpr le)⟩
  · rintro ⟨j,h⟩
    have := v.cut j
    omega

theorem uncovered (v : Valid t w) (j : Fin t.stored) (last : j.val+1 = t.stored) :
    w.slot = t.stored ↔ t.pos j ≤ w.index := by
  rw [← v.cut]
  have := v.bound
  omega

/-- The first unsafe index is the last stored position itself, since
the next sample is read before testing for a terminal reset. -/
theorem finalGap (j : Fin t.stored) (last : j.val+1 = t.stored)
    (live : t.pos j+1 < t.entries) :
    ∃ c : Cursor α, Valid t c ∧ c.index+1 < t.entries ∧ c.slot = t.stored ∧
      Valid t (read t c) ∧ (read t c).z = t.next c.z := by
  have latest : Latest t (t.pos j) j := ⟨le_rfl,fun k h => t.sorted.le_iff_le.mp h⟩
  have v := initialized t (t.pos j) j (t.inside j) latest
  exact ⟨_,v,live,last,advance v live,by simp [read,seek,last]⟩

/-- Half-open binary search. The C++ midpoint and the successor are
representable even when the physical length is the largest word. -/
theorem midpoint {lo hi maximum : ℕ} (live : lo < hi) (cap : hi ≤ maximum) :
    let mid := lo + (hi-lo)/2
    lo ≤ mid ∧ mid < hi ∧ mid+1 ≤ maximum ∧
      hi-(mid+1) < hi-lo ∧ mid-lo < hi-lo := by
  dsimp
  omega

/-- Executable upper_bound in the stored array. Each comparison is
indexed by a proof of physical occupancy, independently of the logical
length. A decreasing interval replaces a potentially wrapping fuel sum. -/
def upper (t : Table α) (i lo hi : ℕ) (cap : hi ≤ t.stored) : ℕ :=
  if live : lo < hi then
    let mid := lo + (hi-lo)/2
    have inside : mid < hi := (midpoint live cap).2.1
    if t.pos ⟨mid,inside.trans_le cap⟩ ≤ i then
      upper t i (mid+1) hi cap
    else
      upper t i lo mid (inside.le.trans cap)
  else lo
termination_by hi-lo
decreasing_by all_goals omega

/-- The closed interval of possible answers contains exactly the
insertion slot immediately following the last matching waypoint at exit. -/
theorem upper_correct (t : Table α) (i : ℕ) (j : Fin t.stored) (last : Latest t i j)
    (lo hi : ℕ) (cap : hi ≤ t.stored) (left : lo ≤ j.val+1) (right : j.val+1 ≤ hi) :
    upper t i lo hi cap = j.val+1 := by
  rw [upper]
  split
  · rename_i live
    dsimp only
    split
    · rename_i hit
      have le := Fin.le_def.mp (last.2 _ hit)
      simp only at le
      exact upper_correct t i j last _ hi cap (by omega) right
    · rename_i miss
      have gt : j.val < lo + (hi-lo)/2 := by
        by_contra! le
        exact miss ((t.sorted.monotone (show (⟨lo + (hi-lo)/2,by omega⟩ : Fin t.stored) ≤ j
          from le)).trans last.1)
      exact upper_correct t i j last lo _ (by omega) left gt
  · omega
termination_by hi-lo
decreasing_by all_goals omega

/-- End-to-end link from the concrete search through the rewind and
any live sequential span. In particular the slot may equal stored at
both ends without being dereferenced. -/
theorem searched_span (t : Table α) (i count : ℕ) (live : i+count < t.entries) :
    ∃ j : Fin t.stored,
      upper t i 1 t.stored le_rfl = j.val+1 ∧
      Valid t (seek t i j) ∧
      Valid t ((read t)^[count] (seek t i j)) ∧
      ((read t)^[count] (seek t i j)).z = t.sample (i+count) := by
  obtain ⟨j,last⟩ := hasLatest t (i := i)
  have v := initialized t i j (by omega) last
  obtain ⟨valid,eq⟩ := many v count live
  exact ⟨j,upper_correct t i j last 1 t.stored le_rfl (by omega) j.isLt,
    v,valid,valid.equal.trans (congrArg t.sample eq)⟩

end FractalSharkProofs.ReferenceOrbit.LAv3.TailStream
