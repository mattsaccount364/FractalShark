module

public import FractalSharkProofs.ReferenceOrbit.GPU.WholeOrbit
public import FractalSharkProofs.ReferenceOrbit.LAv3Escape
public import FractalSharkProofs.ReferenceOrbit.LAv2Table

/-! An emitter for the nested table used by the two LA traversals.
A cut is a boundary, so the final cut is never an evaluable row. -/

@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.LAv3.Pipeline
open LAv2Handoff LAv2Table ScalarRebase
noncomputable section
variable {p : Prefix}

/-- Only the live prefix of stages needs to agree with the grouping.
Local limits for levels 1 and higher are the first-row gates. -/
structure Recipe (p : Prefix) where
  height : ℕ
  cuts : ℕ → Partition p.last
  raw : cuts 0 = Partition.raw p.last
  group : ∀ k, Partition (cuts k).count
  emit : ∀ k, k < height → cuts (k+1) = (cuts k).compose (group k)
  payload : ℕ → ℕ → Row
  prepare : ScalarRebase.State p → ℂ

namespace Recipe
variable (r : Recipe p)

def gate : ℕ → ℝ
  | 0 => 0
  | 1 => (r.payload 1 0).offsetThreshold
  | k+2 => min (gate (k+1)) (r.payload (k+2) 0).offsetThreshold

def read (k j : ℕ) : Option (Fin p.last) :=
  if h : j < (r.cuts k).count then
    some ⟨(r.cuts k).cut j, (r.cuts k).before_last h⟩ else none

def entry (k j : ℕ) : Row :=
  { r.payload k j with
    tail := (r.cuts k).cut (j+1) - (r.cuts k).cut j - 1
    nextStageIndex := (r.group (k-1)).cut j }

def table : Table p where
  levels := r.height
  boundary := r.read
  raw := by
    intro j i h
    unfold read at h
    split at h
    · rw [← Option.some.inj h]
      change j = (r.cuts 0).cut j
      rw [r.raw]; rfl
    · contradiction
  row k j := if 0 < k ∧ k ≤ r.height ∧ j < (r.cuts k).count then some (r.entry k j) else none
  stageThreshold := r.gate
  macroCount k := (r.cuts k).count
  prepared := r.prepare

def generated : Generated r.table where
  layout := r.cuts
  raw := r.raw
  count _ _ := rfl
  boundary k j _ h := by simp [table, read, h]
  rows := by
    rintro (_|k) j pos live hj
    · omega
    change k+1 ≤ r.height at live
    refine ⟨r.entry (k+1) j, by simp [table, live, hj], ?_, ?_⟩
    · exact Nat.sub_add_cancel ((r.cuts (k+1)).length_pos hj)
    · change (r.group k).cut j < (r.cuts k).count ∧
        (r.cuts k).cut ((r.group k).cut j) = (r.cuts (k+1)).cut j
      rw [r.emit k live] at hj ⊢
      exact (r.cuts k).composed_fallback (r.group k) j hj
  threshold := by
    rintro (_|_|k) h _ <;> try omega
    exact min_le_left _ _

/-- The stricter per-row check is still needed away from slot zero. -/
theorem domain {k j : ℕ} {x : ℝ} (h : x < min (r.table.stageThreshold k)
    (r.entry k j).offsetThreshold) :
    x < r.gate k ∧ x < (r.payload k j).offsetThreshold := lt_min_iff.mp h

def start (live : 0 < p.last) : Location r.table :=
  initial r.table live (r.generated.origin_boundary live le_rfl)
end Recipe

variable {tab : Table p} {z dc : ℂ} {cap : ℕ} {s t : Location tab}

def actions {t : Location tab} : LAv2Handoff.Trace tab z dc cap s t → ℕ
  | .nil _ => 0
  | .snoc prev _ => actions prev + 1

/-- Even a rewind to slot zero consumes the whole positive row length.
This bound is for descending traversal. A fresh promotion needs a
different rank (see retry_progress). -/
theorem progress (step : Transition tab z dc cap s t) (within : s.state.iteration ≤ cap) :
    t.state.iteration ≤ cap ∧
    (cap - t.state.iteration) + t.level < (cap - s.state.iteration) + s.level := by
  cases step with
  | skipStage down _ _ he | fallback _ down _ _ _ _ _ he => rw [he]; omega
  | accepted row b _ same _ ok _ _ _ reset _ _ _ he =>
    have hp : 0 < row.length := Nat.succ_pos _
    rw [he, Block.commit]
    split <;> dsimp <;> omega

theorem fuel (tr : LAv2Handoff.Trace tab z dc cap s t) (within : s.state.iteration ≤ cap) :
    t.state.iteration ≤ cap ∧
    actions tr + (cap - t.state.iteration) + t.level ≤ cap - s.state.iteration + s.level := by
  induction tr with
  | nil => simp [actions, within]
  | snoc prev step ih =>
    have h := progress step ih.1
    rw [actions]
    omega

open GPU.Dispatch

/-- The trace margins concern omitted intermediate updates. The scalar
guards separately cover the attempted escape and magnitude rounding.
Neither a reference residual allowance nor a bound on the number of
skipped iterations has to be supplied by the caller. -/
theorem gpu_count (d : Device z) (n : ℕ) (r : Recipe (delivered d n))
    (live : 0 < (delivered d n).last) (c : ℂ) {endPt : Location r.table}
    (tr : LAv2Handoff.Trace r.table z (c-z) cap (r.start live) endPt)
    (raw : endPt.level = 0)
    (margins : Escape.TraceMargins c (fun _ => 0) 0 tr)
    {a : Arithmetic} (b : ErrorBudget (p := delivered d n) a z (c-z))
    (guards : Guards b c (cap-endPt.state.iteration) endPt.state (tr.bound c (fun _ => 0) 0)) :
    let out := ScalarRebase.run a (c-z) (cap-endPt.state.iteration) endPt.state
    actions tr ≤ cap + r.height ∧ endPt.slot = endPt.state.cursor.val ∧
    (out.observed.1, out.observed.2.isSome) = outcome c cap := by
  have href : ∀ i, norm1 ((delivered d n).residual z i) ≤ 0 := by
    intro i
    rw [residual_zero, norm1_zero]
  have startOk : norm1 ((r.start live).state.value-orbit c (r.start live).state.iteration) ≤ 0 := by
    rw [Recipe.start, initial_exact _ _ _ c]
    exact le_of_eq (by simp [initial, norm1_zero])
  have h := fuel tr (Nat.zero_le _)
  refine ⟨?_, endPt.rawIndex raw, Escape.render_count_agrees (tr := tr) rfl h.1
    (Escape.TraceMargins.safe _ href startOk margins)
    (guards_tail guards (tr.bound_le _ href startOk))⟩
  change _ ∧ _ ≤ cap - 0 + r.height at h
  omega

end
end FractalSharkProofs.ReferenceOrbit.LAv3.Pipeline
