module

public import FractalSharkProofs.ReferenceOrbit.LAv3FastTail

/-! Construct a complete descending traversal from row data and local
evaluators. The shape, fuel, alignment, incoming AT error and reference
residual obligations are discharged by the construction. -/

@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.LAv3.Pipeline

open ScalarRebase LAv2Handoff
noncomputable section

variable {p : Prefix} (r : Recipe p) (anchor dc : ℂ) (cap : ℕ)

/-- The actual represented operations can replace the ideal evaluator.
Realized local errors are used for verification, not runtime tests. -/
structure Ops where
  evaluate : Row → ℂ → ℂ → ℂ
  add : ℂ → ℂ → ℂ

def ideal : Ops := ⟨fun row => row.stored.evaluate, (· + ·)⟩

variable (op : Ops)

def observe (s : ScalarRebase.State p) (row : Row) (fits : s.cursor.val + row.length ≤ p.last)
    (prepared : chebyshev (r.prepare s) < row.preparedThreshold) :
    Block s row anchor dc :=
  let a := coefficients (spanSample p s.cursor) row.tail
  let x := r.prepare s
  let out := op.evaluate row x dc
  let z := spanSample p s.cursor row.length
  let y := op.add z out
  ⟨fits,x,out,y,norm1 (x-exactPrepared s),norm1 (row.stored.zCoeff-a.zCoeff),
    norm1 (row.stored.cCoeff-a.cCoeff),norm1 (out-row.stored.evaluate x dc),
    norm1 (y-(z+out)),le_rfl,le_rfl,le_rfl,le_rfl,le_rfl,prepared⟩

def Active (s : Location r.table) :=
  s.level ≤ r.height ∧ s.state.iteration ≤ cap ∧
  (s.slot = 0 ∨ s.level = 0 ∨ chebyshev dc < r.gate s.level)

theorem source (s : Location r.table) :
    s.slot < (r.cuts s.level).count ∧ s.state.cursor.val = (r.cuts s.level).cut s.slot := by
  have h : r.read s.level s.slot = some s.state.cursor := s.aligned
  unfold Recipe.read at h
  split at h
  · exact ⟨by assumption, congrArg Fin.val (Option.some.inj h).symm⟩
  · contradiction

/-- A nonterminal accepted row leaves the cursor at the following
boundary. The sentinel and a cancellation both force a rewind. -/
def accept (op : Ops) (s : Location r.table) (row : Row) (pos : 0 < s.level) (live : s.level ≤ r.height)
    (lookup : r.table.row s.level s.slot = some row)
    (within : s.state.iteration+row.length ≤ cap)
    (stage : chebyshev dc < r.gate s.level) (off : chebyshev dc < row.offsetThreshold)
    (prep : chebyshev (r.prepare s.state) < row.preparedThreshold) :
    Σ t, Transition r.table anchor dc cap s t := by
  obtain ⟨slot,cursor⟩ := source r s
  have len : row.length = (r.cuts s.level).cut (s.slot+1) - (r.cuts s.level).cut s.slot := by
    obtain ⟨found,eq,len,_,_⟩ := r.generated.rows _ _ pos live slot
    have er : found = row := Option.some.inj (eq.symm.trans lookup)
    exact er ▸ len
  have hnext : s.state.cursor.val + row.length = (r.cuts s.level).cut (s.slot+1) := by
    rw [cursor,len,Nat.add_sub_of_le ((r.cuts s.level).adjacent _ slot).le]
  let b := observe r anchor dc op s.state row
    (hnext.le.trans ((r.cuts s.level).at_le_last slot)) prep
  let reset := decide (chebyshev b.reconstructed < chebyshev b.output ∨
    r.table.macroCount s.level ≤ s.slot+1)
  have whenReset : reset = true ↔ chebyshev b.reconstructed < chebyshev b.output ∨
      r.table.macroCount s.level ≤ s.slot+1 := decide_eq_true_iff
  have room (hn : reset = false) : s.slot+1 < (r.cuts s.level).count := by
    refine lt_of_not_ge fun h => ?_
    exact Bool.false_ne_true (hn.symm.trans (whenReset.mpr (.inr h)))
  have readable (hn : reset = false) : s.state.cursor.val + row.length < p.last :=
    hnext.trans_lt ((r.cuts s.level).before_last (room hn))
  have align : r.table.boundary s.level (if reset then 0 else s.slot+1) =
      some (b.commit reset readable).cursor := by
    rw [Block.commit]
    by_cases hn : reset = false
    · have hf : ¬reset = true := by simp [hn]
      rw [ite_eq_right hf, dite_eq_left hn, r.generated.boundary _ _ live (room hn)]
      exact congrArg some (Fin.ext hnext.symm)
    · rw [ite_eq_left (Bool.eq_true_of_not_eq_false hn), dite_eq_right hn]
      exact r.generated.origin_boundary _ live
  exact ⟨⟨_,_,_,align⟩,.accepted row b pos rfl lookup within stage off rfl
    reset whenReset rfl readable rfl⟩

def next (op : Ops) (s : Location r.table) (active : Active r dc cap s) (pos : 0 < s.level)
    (left : s.state.iteration < cap) : Σ t, Transition r.table anchor dc cap s t := by
  have live := active.1
  by_cases stage : chebyshev dc < r.gate s.level
  · have slot := (source r s).1
    let row := r.entry s.level s.slot
    have lookup : r.table.row s.level s.slot = some row := by
      simp [Recipe.table,slot,pos,live,row]
    by_cases gate : row.length ≤ cap - s.state.iteration ∧
        chebyshev dc < row.offsetThreshold ∧ chebyshev (r.prepare s.state) < row.preparedThreshold ∧
        Complex.normSq (op.add (spanSample p s.state.cursor row.length)
          (op.evaluate row (r.prepare s.state) dc)) < 4
    · exact accept r anchor dc cap op s row pos live lookup (by omega) stage gate.2.1 gate.2.2.1
    · refine r.generated.fallback_step s pos live slot lookup stage ?_ left
      by_cases h : row.length ≤ cap - s.state.iteration
      · right
        by_cases he : chebyshev dc < row.offsetThreshold
        · right
          by_cases hp : chebyshev (r.prepare s.state) < row.preparedThreshold
          · -- An out-of-disk trial is discarded at the original cursor, even at a stage end.
            have fits : s.state.cursor.val + row.length ≤ p.last := by
              obtain ⟨found,eq,len,_,_⟩ := r.generated.rows _ _ pos live slot
              have er : found = row := Option.some.inj (eq.symm.trans lookup)
              subst found
              change row.length = (r.cuts s.level).cut (s.slot+1) - (r.cuts s.level).cut s.slot at len
              rw [(source r s).2,len,Nat.add_sub_of_le ((r.cuts s.level).adjacent _ slot).le]
              exact (r.cuts s.level).at_le_last slot
            exact .inr ⟨observe r anchor dc op s.state row fits hp, rfl,
              le_of_not_gt fun ok => gate ⟨h,he,hp,ok⟩⟩
          · exact .inl (le_of_not_gt hp)
        · exact .inl (le_of_not_gt he)
      · left; omega
  · have origin : s.slot = 0 := active.2.2.resolve_right (not_or_intro pos.ne' stage)
    exact r.generated.skip_origin s pos live origin (le_of_not_gt stage)

theorem preserve {s t : Location r.table} (h : Active r dc cap s)
    (step : Transition r.table anchor dc cap s t) : Active r dc cap t := by
  obtain ⟨live,left,ok⟩ := h
  refine ⟨?_,(progress step left).1,?_⟩
  · cases step <;> omega
  · cases step with
    | skipStage down same bad _ =>
      change r.gate s.level ≤ _ at bad
      exact .inl (same.trans (ok.resolve_right (not_or_intro (by omega) (not_lt.mpr bad))))
    | fallback _ down _ _ stage _ _ _ =>
      by_cases ht : t.level = 0
      · exact .inr (.inl ht)
      have e : t.level = s.level - 1 := by omega
      rw [e]
      exact .inr (.inr (r.generated.finer_valid (by omega : 1 < s.level) live stage))
    | accepted _ _ _ same _ _ stage _ _ _ _ _ _ _ =>
      exact .inr (.inr (same.symm ▸ (show chebyshev dc < r.gate s.level from stage)))

/-- The recursion budget bounds actions, including all rejected rows.
There is no assumption that LA accepts any particular number of jumps. -/
def descend (op : Ops) (start : Location r.table) (started : start.state.iteration ≤ cap) : (n : ℕ) → (s : Location r.table) →
    LAv2Handoff.Trace r.table anchor dc cap start s → Active r dc cap s →
    cap - s.state.iteration + s.level ≤ n →
    Σ t, {tr : LAv2Handoff.Trace r.table anchor dc cap start t //
      (t.level = 0 ∨ t.state.iteration = cap) ∧ actions tr ≤ cap + start.level}
  | 0,s,tr,h,rank => ⟨s,tr,.inl (by omega),by
      have := fuel tr started
      omega⟩
  | n+1,s,tr,h,rank =>
    if done : s.level = 0 ∨ s.state.iteration = cap then
      ⟨s,tr,done,by
        have := fuel tr started
        omega⟩
    else
      let step := next r anchor dc cap op s h (by omega) (by have := h.2.1; omega)
      descend op start started n step.1 (.snoc tr step.2) (preserve r anchor dc cap h step.2)
        (by have := progress step.2 h.2.1; omega)

open GPU.Dispatch

/-- The actual AT seed has a count at most cap and is aligned at slot
zero. The generated traversal either exhausts fuel or gives a raw cursor. -/
def traverse (live : 0 < p.last) (op : Ops) (seed : LAv2AT.Result)
    (ok : seed.iterations ≤ cap) :=
  let s := LAv2AT.seed r.table live (r.generated.origin_boundary live le_rfl) seed
  descend r anchor dc cap op s ok (cap+r.height) s (.nil s)
    ⟨le_rfl,ok,.inl rfl⟩ (Nat.add_le_add_right (Nat.sub_le _ _) _)

theorem from_reference {m : LAv2AT.Model} (d : Device m.anchor) (n : ℕ)
    (recipe : Recipe (delivered d n)) (live : 0 < (delivered d n).last)
    (atOp : LAv2AT.Arithmetic m) (enabled : Bool) (limit : ℕ) (threshold radius : ℝ)
    (hat : ATEscape.InitialMargins atOp enabled limit threshold radius)
    {t : Location recipe.table}
    (trace : LAv2Handoff.Trace recipe.table m.anchor m.offset limit
      (LAv2AT.seed recipe.table live (recipe.generated.origin_boundary live le_rfl)
        (LAv2AT.initializePixel atOp.step atOp.measure atOp.decode enabled m.length limit
          m.offset 0 threshold radius)) t)
    (hla : Escape.TraceMargins m.target (fun _ => 0)
      (atOp.initialBound enabled limit 0 threshold radius) trace)
    {a : Arithmetic} (b : ErrorBudget (p := delivered d n) a m.anchor m.offset)
    (tail : Guards b m.target (limit-t.state.iteration) t.state
      (trace.bound m.target (fun _ => 0) (atOp.initialBound enabled limit 0 threshold radius)))
    (policy : FastTail.Policy (delivered d n) a m.offset)
    (memory : ℕ → ℕ) (stride row col : ℕ)
    (write : memory (GPU.Raster.index stride row col) =
      (FastTail.loop policy (limit-t.state.iteration) t.state).observed.1) :
    memory (GPU.Raster.index stride row col) = (direct m.target limit 0).1 := by
  have zero : ∀ i, norm1 ((delivered d n).residual m.anchor i) ≤ 0 := by
    intro i
    rw [residual_zero, norm1_zero]
  have h := LAv2AT.initialize_iterations_le atOp.step atOp.measure atOp.decode
    enabled m.length limit m.offset 0 threshold radius
  have state := LAv2AT.trace_after_initialize_le atOp recipe.table live
    (recipe.generated.origin_boundary live le_rfl) enabled limit 0 threshold radius rfl trace _ zero
  rw [FastTail.identical] at write
  exact GPU.Raster.stored_count_agrees atOp enabled limit 0 threshold radius live
    (recipe.generated.origin_boundary live le_rfl) trace _ zero hat hla (fuel trace h).1
    (guards_tail tail state) memory stride row col write

end
end FractalSharkProofs.ReferenceOrbit.LAv3.Pipeline
