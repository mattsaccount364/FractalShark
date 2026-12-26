module

public import FractalSharkProofs.ReferenceOrbit.LAv2Handoff

/-! Structural invariants of the CPU LA table and scalar handoff. Adaptive
boundary detection chooses cuts; these invariants depend on how the cuts
are emitted, not on the numerical heuristic that chose them. -/

@[expose] public section

namespace FractalSharkProofs.ReferenceOrbit.LAv2Table

variable {last : ℕ}

/-- There are count evaluable rows and a terminal boundary. Stage zero
partitions raw reference indices; coarser stages partition finer rows. -/
structure Partition (last : ℕ) where
  count : ℕ
  cut : ℕ → ℕ
  origin : cut 0 = 0
  terminal : cut count = last
  adjacent : ∀ j, j < count → cut j < cut (j + 1)

def Partition.raw (last : ℕ) : Partition last :=
  ⟨last, id, rfl, rfl, fun _ _ => Nat.lt_succ_self _⟩

theorem Partition.strict (p : Partition last) {i j : ℕ}
    (hij : i < j) (hj : j ≤ p.count) : p.cut i < p.cut j := by
  induction j with
  | zero => omega
  | succ j ih =>
    have step := p.adjacent j (by omega)
    by_cases h : i = j
    · simpa only [h] using step
    · exact (ih (by omega) (by omega)).trans step

theorem Partition.at_le_last (p : Partition last) {j : ℕ}
    (hj : j ≤ p.count) : p.cut j ≤ last := by
  by_cases heq : j = p.count
  · rw [heq, p.terminal]
  · exact (p.strict (by omega) le_rfl).le.trans (le_of_eq p.terminal)

theorem Partition.before_last (p : Partition last) {j : ℕ}
    (hj : j < p.count) : p.cut j < last := by
  exact (p.strict hj le_rfl).trans_le (le_of_eq p.terminal)

theorem Partition.length_pos (p : Partition last) {j : ℕ}
    (hj : j < p.count) : 0 < p.cut (j + 1) - p.cut j := by
  have h := p.adjacent j hj
  omega

/-- Stitch two consecutive worker chunks. The second worker's first
boundary is the first worker's terminal, so the joint occurs only once. -/
def Partition.append {first second : ℕ} (front : Partition first) (back : Partition second) :
    Partition (first + second) where
  count := front.count + back.count
  cut j := if j ≤ front.count then front.cut j else first + back.cut (j - front.count)
  origin := by rw [ite_eq_left (Nat.zero_le _), front.origin]
  terminal := by
    by_cases h : back.count = 0
    · have ht := back.terminal
      rw [h, back.origin] at ht
      simp [h, ← ht, front.terminal]
    · rw [ite_eq_right (by omega), Nat.add_sub_cancel_left, back.terminal]
  adjacent j hj := by
    by_cases h : j < front.count
    · rw [ite_eq_left h.le, ite_eq_left (show j + 1 ≤ front.count by omega)]
      exact front.adjacent j h
    · have htail : j - front.count < back.count := by omega
      have hnext : ¬ j + 1 ≤ front.count := by omega
      rw [ite_eq_right hnext, show j + 1 - front.count = (j - front.count) + 1 by omega]
      by_cases hseam : j = front.count
      · rw [hseam, ite_eq_left (le_refl _), front.terminal, Nat.sub_self]
        have hpos := back.adjacent 0 (by omega)
        rw [back.origin] at hpos
        omega
      · rw [ite_eq_right (by omega)]
        exact Nat.add_lt_add_left (back.adjacent _ htail) first

/-- A coarser row made from consecutive finer rows starts at the finer
fallback slot. The terminal sentinel is inherited from the finer stage. -/
def Partition.compose (fine : Partition last) (groups : Partition fine.count) :
    Partition last where
  count := groups.count
  cut j := fine.cut (groups.cut j)
  origin := by rw [groups.origin, fine.origin]
  terminal := by rw [groups.terminal, fine.terminal]
  adjacent j hj := fine.strict (groups.adjacent j hj) (groups.at_le_last (by omega))

theorem Partition.composed_fallback (fine : Partition last) (groups : Partition fine.count)
    (j : ℕ) (hj : j < groups.count) :
    groups.cut j < fine.count ∧ (fine.compose groups).cut j = fine.cut (groups.cut j) :=
  ⟨groups.before_last hj, rfl⟩

/-- Stage zero uses its cuts as raw indices. A worker can supply a chunk of
cuts, provided that its emitted spans are positive and start at the
previous chunk's endpoint. The adjacency invariant is exactly that check. -/
theorem Partition.complete_row (p : Partition last) {j : ℕ} (hj : j < p.count) :
    p.cut j < p.cut (j + 1) ∧ p.cut (j + 1) ≤ last :=
  ⟨p.adjacent j hj, p.at_le_last (by omega)⟩

/-- Composing the first entry of a stage takes minima with its left
child's threshold. An already-entered stage therefore cannot descend
into a threshold-rejected finer stage. -/
theorem valid_through_min {offset fine firstLimit junctionLimit : ℝ}
    (h : offset < min (min fine firstLimit) junctionLimit) : offset < fine :=
  (h.trans_le (min_le_left _ _)).trans_le (min_le_left _ _)

structure Generated {p : ScalarRebase.Prefix} (t : LAv2Handoff.Table p) where
  layout : ℕ → Partition p.last
  raw : layout 0 = Partition.raw p.last
  count : ∀ level, level ≤ t.levels → t.macroCount level = (layout level).count
  boundary : ∀ level slot, level ≤ t.levels → (h : slot < (layout level).count) →
    t.boundary level slot = some ⟨(layout level).cut slot, (layout level).before_last h⟩
  /-- Native construction emits row lengths and finer-stage slots
  from contiguous spans. Numerical coefficients are validated separately. -/
  rows : ∀ level slot, 0 < level → level ≤ t.levels → slot < (layout level).count →
    ∃ row, t.row level slot = some row ∧
      row.length = (layout level).cut (slot + 1) - (layout level).cut slot ∧
      row.nextStageIndex < (layout (level - 1)).count ∧
      (layout (level - 1)).cut row.nextStageIndex = (layout level).cut slot
  threshold : ∀ level, 1 < level → level ≤ t.levels →
    t.stageThreshold level ≤ t.stageThreshold (level - 1)

/-- The initial stage has an origin row whenever the reference has a
successor. Also covers an invalid/no-LA table represented by level zero. -/
theorem Generated.origin_boundary {p : ScalarRebase.Prefix} {t : LAv2Handoff.Table p}
    (g : Generated t) (hp : 0 < p.last) {level : ℕ} (hlevel : level ≤ t.levels) :
    t.boundary level 0 = some ⟨0, hp⟩ := by
  have hc : 0 < (g.layout level).count := by
    by_contra hn
    have haz : (g.layout level).count = 0 := by omega
    have hterm := (g.layout level).terminal
    rw [haz, (g.layout level).origin] at hterm
    omega
  simpa only [(g.layout level).origin] using g.boundary level 0 hlevel hc

theorem Generated.fallback_boundary {p : ScalarRebase.Prefix} {t : LAv2Handoff.Table p}
    (g : Generated t) {level slot : ℕ} {row : LAv2Handoff.Row}
    (hlevel : 0 < level) (hmax : level ≤ t.levels) (hslot : slot < (g.layout level).count)
    (hrow : t.row level slot = some row) :
    t.boundary (level - 1) row.nextStageIndex = t.boundary level slot := by
  obtain ⟨found, hf, _, hnext, hcut⟩ := g.rows level slot hlevel hmax hslot
  have he : found = row := Option.some.inj (hf.symm.trans hrow)
  subst found
  rw [g.boundary _ _ (by omega : level - 1 ≤ t.levels) hnext, g.boundary _ _ hmax hslot]
  exact congrArg some (Fin.ext hcut)

/-- Rejection by the row length, offset or preparation gate can move to the
finer row without changing either the raw cursor or the pixel state. -/
def Generated.fallback_step {p : ScalarRebase.Prefix} {t : LAv2Handoff.Table p}
    (g : Generated t) (s : LAv2Handoff.Location t) {anchor offset : ℂ} {limit : ℕ}
    {row : LAv2Handoff.Row} (hlevel : 0 < s.level) (hmax : s.level ≤ t.levels)
    (hslot : s.slot < t.macroCount s.level) (hrow : t.row s.level s.slot = some row)
    (hgate : LAv2Handoff.chebyshev offset < t.stageThreshold s.level)
    (hunusable : limit < s.state.iteration + row.length ∨
      row.offsetThreshold ≤ LAv2Handoff.chebyshev offset ∨
      row.preparedThreshold ≤ LAv2Handoff.chebyshev (t.prepared s.state) ∨
      ∃ trial : LAv2Handoff.Block s.state row anchor offset,
        trial.prepared = t.prepared s.state ∧ 4 ≤ Complex.normSq trial.reconstructed)
    (hremaining : s.state.iteration < limit) :
    Σ next, LAv2Handoff.Transition t anchor offset limit s next := by
  rw [g.count s.level hmax] at hslot
  let next : LAv2Handoff.Location t :=
    ⟨s.level - 1, row.nextStageIndex, s.state,
      (g.fallback_boundary hlevel hmax hslot hrow).trans s.aligned⟩
  exact ⟨next, .fallback row (by dsimp [next]; omega) hrow rfl hgate hunusable hremaining rfl⟩

/-- The scalar cursor starts below the last reference entry. Handoff
proofs can use this theorem after descending to the raw level. -/
theorem Generated.scalar_successor {p : ScalarRebase.Prefix} {t : LAv2Handoff.Table p}
    (g : Generated t) {slot : ℕ} (hslot : slot < (g.layout 0).count) :
    ∃ r : Fin p.last, t.boundary 0 slot = some r ∧ r.val = slot ∧ r.val + 1 ≤ p.last := by
  have h : slot < p.last := by simpa only [g.raw, Partition.raw] using hslot
  refine ⟨⟨slot, h⟩, ?_, rfl, by omega⟩
  have hb := g.boundary 0 slot (Nat.zero_le _) hslot
  simpa only [g.raw, Partition.raw, id_eq] using hb

theorem Generated.next_readable {p : ScalarRebase.Prefix} {t : LAv2Handoff.Table p}
    (g : Generated t) {level slot : ℕ} {row : LAv2Handoff.Row}
    (hlevel : 0 < level) (hmax : level ≤ t.levels) (hslot : slot + 1 < t.macroCount level)
    (hrow : t.row level slot = some row) :
    (g.layout level).cut slot + row.length < p.last := by
  rw [g.count level hmax] at hslot
  obtain ⟨found, hf, hlen, _, _⟩ := g.rows level slot hlevel hmax (by omega)
  have he : found = row := Option.some.inj (hf.symm.trans hrow)
  subst found
  have h := (g.layout level).adjacent slot (by omega)
  have hl := (g.layout level).before_last hslot
  omega

theorem Generated.finer_valid {p : ScalarRebase.Prefix} {t : LAv2Handoff.Table p}
    (g : Generated t) {level : ℕ} {offset : ℝ} (hlevel : 1 < level)
    (hmax : level ≤ t.levels) (hvalid : offset < t.stageThreshold level) :
    offset < t.stageThreshold (level - 1) :=
  hvalid.trans_le (g.threshold level hlevel hmax)

/-- A stage gate can reject at entry while the cursor is still zero. -/
def Generated.skip_origin {p : ScalarRebase.Prefix} {t : LAv2Handoff.Table p}
    (g : Generated t) (s : LAv2Handoff.Location t) {anchor offset : ℂ} {limit : ℕ}
    (hlevel : 0 < s.level) (hmax : s.level ≤ t.levels) (hslot : s.slot = 0)
    (hinvalid : t.stageThreshold s.level ≤ LAv2Handoff.chebyshev offset) :
    Σ next, LAv2Handoff.Transition t anchor offset limit s next := by
  have hp : 0 < p.last := Nat.zero_lt_of_lt s.state.cursor.isLt
  have halign : t.boundary (s.level - 1) s.slot = some s.state.cursor := by
    have aligned := s.aligned
    rw [hslot, g.origin_boundary hp hmax] at aligned
    rw [hslot, g.origin_boundary hp (by omega : s.level - 1 ≤ t.levels)]
    exact aligned
  exact ⟨⟨s.level - 1, s.slot, s.state, halign⟩,
    .skipStage (by dsimp; omega) rfl hinvalid rfl⟩

/-- At the CPU entry boundary, an exhausted budget needs no reads. A
positive budget requires a usable prefix, independently of LA validity. -/
def entryCursor (last remaining : ℕ) : Option (Fin last) :=
  if h : 0 < last ∧ 0 < remaining then some ⟨0, h.1⟩ else none

@[simp] theorem entryCursor_empty_budget (last : ℕ) : entryCursor last 0 = none := by
  simp [entryCursor]

@[simp] theorem entryCursor_single_entry (remaining : ℕ) : entryCursor 0 remaining = none := by
  simp [entryCursor]

end FractalSharkProofs.ReferenceOrbit.LAv2Table
