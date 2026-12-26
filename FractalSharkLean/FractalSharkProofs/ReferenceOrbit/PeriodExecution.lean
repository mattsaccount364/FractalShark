module
public import FractalSharkProofs.ReferenceOrbit.IterationBuffer
public import FractalSharkProofs.ReferenceOrbit.LAv3PeriodTwo
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.FullIteration
open ScalarRebase LAv2Handoff LAv2Table LAv2Acceptance LAv3 LAv3.Pipeline
noncomputable section
variable {p : Prefix}

/-- Induction over the generated traversal. A relation over arbitrary
accepted blocks would allow an evaluator different from the given ops. -/
theorem invariant (r : Recipe p) (anchor dc : ℂ) (cap : ℕ) (op : Ops)
    (first : Location r.table) (within : first.state.iteration ≤ cap)
    (I : Location r.table → Prop)
    (keep : ∀ s h pos left, I s → I (Pipeline.next r anchor dc cap op s h pos left).1)
    (n : ℕ) (s : Location r.table) (tr : LAv2Handoff.Trace r.table anchor dc cap first s)
    (h : Active r dc cap s) (rank : cap - s.state.iteration + s.level ≤ n) (hs : I s) :
    I (descend r anchor dc cap op first within n s tr h rank).1 := by
  induction n generalizing s with
  | zero => exact hs
  | succ n ih =>
    rw [descend]
    split
    · exact hs
    · exact ih _ _ _ _ (keep s h _ _ hs)

/-- The small table consumes the two raw intervals in one row. -/
def pairCuts (two : p.last = 2) : Partition p.last :=
  ⟨1,fun i => 2*i,by simp,by omega,fun i _ => by omega⟩

def cuts (two : p.last = 2) : ℕ → Partition p.last
  | 0 => Partition.raw p.last
  | _+1 => pairCuts two

def groups (two : p.last = 2) : (k : ℕ) → Partition (cuts two k).count
  | 0 => pairCuts two
  | _+1 => Partition.raw _

def pair (two : p.last = 2) (row : Row) : Recipe p where
  height := 1
  cuts := cuts two
  raw := rfl
  group := groups two
  emit := by rintro (_|k) h; · rfl
             omega
  payload _ _ := row
  prepare := exactPrepared

namespace Basin
open PeriodTwo
def payload : Row := ⟨1,coefficients PeriodTwo.ref 1,gates.prepared,gates.offset,0⟩

variable (two : p.last = 2)
def inv (q : ℂ) (cap : ℕ) (s : Location (pair two payload).table) : Prop :=
  s.slot = 0 ∧ s.state.cursor.val = 0 ∧ ∃ n, s.state.iteration = 2*n ∧
    s.state.delta = iterate q (fun _ => 0) n ∧ (s.level = 0 → cap < 2*n+2)

theorem stable (last : p.sample ⟨2,by omega⟩ = 0) {q : ℂ} (hq : ‖q‖ ≤ Q) (cap : ℕ)
    (s : Location (pair two payload).table) (h : Active (pair two payload) q cap s)
    (pos : 0 < s.level) (left : s.state.iteration < cap) (hs : inv two q cap s) :
    inv two q cap (Pipeline.next (pair two payload) (-1) q cap ideal s h pos left).1 := by
  obtain ⟨slot,cursor,n,iter,delta,_⟩ := hs
  have lvl : s.level = 1 := le_antisymm h.1 pos
  have x := (PeriodTwo.global (err := fun _ => 0) hq (by intro; norm_num [B]) n).1
  rw [← delta] at x
  have passes := admitted x hq
  rw [Accepts,min_self] at passes
  have origin : p.sample s.state.cursor.castSucc = 0 := by
    rw [show s.state.cursor.castSucc = 0 from Fin.ext cursor,p.origin]
  have prep : exactPrepared s.state = prepare (PeriodTwo.ref 0) s.state.delta := by
    rw [exactPrepared,origin]; rfl
  let r := pair two payload
  have stage : chebyshev q < r.gate s.level := by rw [lvl]; exact passes.2
  have len : (r.entry s.level s.slot).length = 2 := by rw [lvl,slot]; rfl
  have off : chebyshev q < (r.entry s.level s.slot).offsetThreshold := passes.2
  have valid : chebyshev (r.prepare s.state) < (r.entry s.level s.slot).preparedThreshold := by
    change chebyshev (exactPrepared s.state) < gates.prepared
    rw [prep]; exact passes.1
  rw [Pipeline.next]
  split
  case isFalse bad => exact (bad stage).elim
  dsimp only
  split
  next allowed =>
    have whole : (pair two payload).table.macroCount s.level ≤ s.slot+1 := by rw [lvl,slot]; exact le_rfl
    have endpt : spanSample p s.state.cursor (r.entry s.level s.slot).length = 0 := by
      rw [len,spanSample,dite_eq_left (by omega)]
      exact (congrArg p.sample (Fin.ext (show s.state.cursor.val+2 = 2 by omega))).trans last
    simp only [Pipeline.accept,whole,or_true,decide_true,Block.commit,Bool.true_eq_false,
      dite_false,ite_true]
    refine ⟨rfl,rfl,n+1,?_,?_,fun h0 => (pos.ne' h0).elim⟩
    · change s.state.iteration + (r.entry s.level s.slot).length = _
      rw [iter,len,Nat.mul_succ]
    · change spanSample p s.state.cursor (r.entry s.level s.slot).length +
        payload.stored.evaluate (exactPrepared s.state) q = _
      rw [endpt,zero_add,prep,delta,iterate,add_zero]
      rfl
  next denied =>
    have bad : cap < 2*n+2 := by
      by_contra! enough
      apply denied
      refine ⟨by change (r.entry s.level s.slot).length ≤ _; omega,off,valid,?_⟩
      have endpt : spanSample p s.state.cursor (r.entry s.level s.slot).length = 0 := by
        rw [len,spanSample,dite_eq_left (by omega)]
        exact (congrArg p.sample (Fin.ext (show s.state.cursor.val+2 = 2 by omega))).trans last
      rw [endpt]
      change Complex.normSq (0 + payload.stored.evaluate (exactPrepared s.state) q) < 4
      rw [zero_add]
      rw [prep,delta,Complex.normSq_eq_norm_sq]
      have hnext := (PeriodTwo.global (err := fun _ => 0) hq (by intro; norm_num [B]) (n+1)).1
      rw [iterate,add_zero] at hnext
      exact (pow_le_pow_left₀ (norm_nonneg _) hnext 2).trans_lt (by norm_num [R])
    refine ⟨?_,?_,n,?_,?_,fun _ => bad⟩ <;>
      simp only [Generated.fallback_step] <;> first | exact cursor | exact iter | exact delta |
        change (r.entry s.level s.slot).nextStageIndex = 0; rw [lvl,slot]; rfl

def output (q : ℂ) (cap : ℕ) :=
  Pipeline.traverse (pair two payload) (-1) q cap (by omega) ideal ⟨0,0⟩ (Nat.zero_le _)

theorem exhausted (last : p.sample ⟨2,by omega⟩ = 0) {q : ℂ} (hq : ‖q‖ ≤ Q) (cap : ℕ) :
    let s := (output two q cap).1.state
    s.iteration = 2*(cap/2) ∧ s.cursor.val = 0 ∧
    s.delta = iterate q (fun _ => 0) (cap/2) := by
  let r := pair two payload
  let first := r.start (by omega)
  have init : inv two q cap first :=
    ⟨rfl,rfl,0,rfl,rfl,fun h => by change 1=0 at h; contradiction⟩
  let tr := output two q cap
  have hi : inv two q cap tr.1 := invariant r (-1) q cap ideal first (Nat.zero_le _)
    (inv two q cap) (stable two last hq cap) (cap+r.height) first (.nil first)
    ⟨le_rfl,Nat.zero_le _,.inl rfl⟩ (by change cap-0+1 ≤ cap+1; omega) init
  have lo : tr.1.state.iteration ≤ cap := (Pipeline.fuel tr.2.val (Nat.zero_le _)).1
  have done := tr.2.property.1
  obtain ⟨_,cursor,n,iter,delta,stop⟩ := hi
  have hn : n = cap/2 := by omega
  rw [hn] at iter delta
  exact ⟨iter,cursor,delta⟩

/-- The actual odd residual update advances the count even if the
comparison selects a rebase. It cannot be a bailout in this disk. -/
theorem tail {q : ℂ} (hq : ‖q‖ ≤ Q) (cap : ℕ) (s : ScalarRebase.State p)
    (first : p.sample s.cursor.succ = -1) (zero : p.sample s.cursor.castSucc = 0)
    (pos : s.iteration = 2*(cap/2)) (delta : ‖s.delta‖ ≤ R) :
    FullIteration.observe (ScalarRebase.run exact q (cap-s.iteration) s) = (cap,false) := by
  have size : ‖evaluated exact q s‖ < 2 := by
    change ‖p.sample s.cursor.succ + deltaStep (p.sample s.cursor.castSucc) s.delta q‖ < _
    rw [first,zero,deltaStep,mul_zero,zero_add]
    apply (norm_add_le _ _).trans_lt
    rw [norm_neg,norm_one]
    have h := norm_add_le (s.delta*s.delta) q
    rw [Complex.norm_mul] at h
    have h2 := mul_self_le_mul_self (norm_nonneg _) delta
    unfold R at h2
    unfold Q at hq
    linarith
  have safe : ¬4 ≤ exact.normSq (evaluated exact q s) := by
    change ¬4 ≤ Complex.normSq _
    rw [Complex.normSq_eq_norm_sq]
    exact not_le.mpr ((pow_lt_pow_left₀ size (norm_nonneg _) (by decide : (2:ℕ) ≠ 0)).trans_le (by norm_num))
  rcases show cap-s.iteration=0 ∨ cap-s.iteration=1 by omega with h|h
  · rw [h]
    exact Prod.ext (show s.iteration = cap by omega) rfl
  · rw [h,ScalarRebase.run,ite_eq_right safe]
    exact Prod.ext (show (commit exact q s).iteration = cap by rw [commit_iteration]; omega) rfl

open GPU GPU.Dispatch GPU.WholeOrbit
def device := machine (by decide : 0 < 1) (encoder (-1) 1) (fun _ _ => false) (fun _ _ => false)
theorem size : (delivered device 2).last = 2 :=
  congrArg GPU.Trace.Exit.published (period_two_full 2).2.2

/-- No assumptions on traversal decisions, scalar guards, or escape counts.
A nonzero complex offset is allowed, as are odd and zero limits. -/
theorem packed_pixel {q : ℂ} (hq : ‖q‖ ≤ Q) (cap : ℕ) :
    let s := (output size q cap).1.state
    s.iteration = 2*(cap/2) ∧ s.cursor.val = 0 ∧
    ‖s.value-orbit (-1+q) s.iteration‖ ≤ E ∧
    FullIteration.observe (ScalarRebase.run exact q (cap-s.iteration) s) = outcome (-1+q) cap ∧
    outcome (-1+q) cap = (cap,false) := by
  have last : (delivered device 2).sample ⟨2,by have := size; omega⟩ = 0 := by
    rw [delivered_eq]; norm_num [orbit]
  obtain ⟨pos,cursor,delta⟩ := exhausted size last hq cap
  let s := (output size q cap).1.state
  have h := PeriodTwo.global (err := fun _ => 0) hq (by intro; norm_num [B]) (cap/2)
  have direct := (all_updates (err := fun _ => 0) hq (by intro; norm_num [B]) (cap/2) cap).2.2.2
  have first : (delivered device 2).sample s.cursor.succ = -1 := by
    rw [delivered_eq,Fin.val_succ,show s.cursor.val=0 from cursor]; norm_num [orbit]
  have zero : (delivered device 2).sample s.cursor.castSucc = 0 := by
    rw [delivered_eq,Fin.val_castSucc,show s.cursor.val=0 from cursor]; rfl
  refine ⟨pos,cursor,?_,(tail hq cap s first zero pos (delta.symm ▸ h.1)).trans direct.symm,direct⟩
  change ‖(delivered device 2).sample s.cursor.castSucc+s.delta-orbit _ s.iteration‖ ≤ _
  rw [zero,zero_add,show s.delta = _ from delta,show s.iteration = _ from pos]
  exact h.2.2

end Basin
end
end FractalSharkProofs.ReferenceOrbit.FullIteration
