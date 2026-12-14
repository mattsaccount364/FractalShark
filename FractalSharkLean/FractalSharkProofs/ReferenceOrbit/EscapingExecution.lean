module
public import FractalSharkProofs.ReferenceOrbit.EscapeBand
public import FractalSharkProofs.ReferenceOrbit.PeriodExecution
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

/-! A packed external pixel. A real accepted row has nonzero omission,
the reset causes the next Prepare to reject, and the scalar tail escapes. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.FullIteration.EscapeBand
open ScalarRebase LAv2Handoff LAv2Acceptance LAv3 LAv3.Pipeline
open GPU GPU.Plan GPU.Dispatch GPU.WholeOrbit FeatureEndpoint
noncomputable section

def request (first : Bool) : Request 1 :=
  ⟨if first then ⟨-2,0,by decide⟩ else ⟨2,0,by decide⟩,unitDigit 0 (by decide),
    if first then unitDigit 1 (by decide) else ⟨-3,0,by decide⟩,unitDigit 0 (by decide),
    if first then 0 else 2, ⟨[-2],0⟩,Iteration.zero⟩

theorem packs (i : ℕ) (lo : 1 ≤ i) (hi : i ≤ 2) :
    Nonempty (Encoding (-2) (exactJet (-2) i) 1) := by
  rcases show i=1 ∨ i=2 by omega with rfl|rfl
  · refine ⟨request true,by decide +kernel,?_,?_⟩
    · norm_num [Request.jet,request,unitDigit,Component.real,exactJet,orbit,exactDerivative,
        exactSecond,secondUpdate]
      constructor <;> apply Complex.ext <;> norm_num
    · apply Complex.ext <;> norm_num [request,Iteration.Linear.real,Iteration.zero,FusedCarry.value]
  · refine ⟨request false,by decide +kernel,?_,?_⟩
    · norm_num [Request.jet,request,unitDigit,Component.real,exactJet,orbit,exactDerivative,
        exactSecond,secondUpdate]
      constructor <;> apply Complex.ext <;> norm_num
    · apply Complex.ext <;> norm_num [request,Iteration.Linear.real,Iteration.zero,FusedCarry.value]

def device := machine (by decide : 0 < 1) (encoder (-2) 1) (fun _ _ => false) (fun _ _ => false)
def sourcePrefix := delivered device 2
theorem size : sourcePrefix.last = 2 := by
  have h := packed_orbit (by decide : 0 < 1) (encoder (-2) 1) 2
    (by intro i lo hi; simp [encoder,packs i lo hi])
  exact congrArg GPU.Trace.Exit.published h.2.2

def gates := stage0Thresholds (orbit (-2)) defaultScale defaultScale 1
def row : Row := ⟨1,coefficients (orbit (-2)) 1,gates.prepared,gates.offset,0⟩

theorem fields : gates = ⟨1/2^23,1/2^23⟩ := by
  norm_num [gates,stage0Thresholds,Thresholds.step,Thresholds.seed,orbit,
    coefficients,restrict,chebyshev,defaultScale]

variable {p : Prefix} (two : p.last = 2)
def inv (s : Location (pair two row).table) :=
  s.slot=0 ∧ s.state.cursor.val=0 ∧
    ((s.state.iteration=0 ∧ s.state.delta=0 ∧ s.level=1) ∨
     (s.state.iteration=2 ∧ s.state.delta=2-3*(q:ℂ)))

theorem stable (last : p.sample ⟨2,by omega⟩ = 2) (extra : ℕ)
    (s : Location (pair two row).table) (h : Active (pair two row) q (18+extra) s)
    (pos : 0 < s.level) (left : s.state.iteration < 18+extra) (hs : inv two s) :
    inv two (Pipeline.next (pair two row) (-2) q (18+extra) ideal s h pos left).1 := by
  obtain ⟨slot,cursor,phase⟩ := hs
  have lvl : s.level = 1 := le_antisymm h.1 pos
  let r := pair two row
  have origin : p.sample s.state.cursor.castSucc = 0 := by
    rw [show s.state.cursor.castSucc = 0 from Fin.ext cursor,p.origin]
  have stage : chebyshev q < r.gate s.level := by
    rw [lvl]; change chebyshev q < gates.offset; norm_num [fields,q,chebyshev]
  have len : (r.entry s.level s.slot).length = 2 := by rw [lvl,slot]; rfl
  rw [Pipeline.next]
  split
  case isFalse bad => exact (bad stage).elim
  dsimp only
  split
  next allowed =>
    have whole : (pair two row).table.macroCount s.level ≤ s.slot+1 := by
      rw [lvl,slot]; exact le_rfl
    have endpt : spanSample p s.state.cursor (r.entry s.level s.slot).length = 2 := by
      rw [len,spanSample,dite_eq_left (by omega)]
      exact (congrArg p.sample (Fin.ext (show s.state.cursor.val+2 = 2 by omega))).trans last
    have first : s.state.iteration=0 ∧ s.state.delta=0 := by
      rcases phase with ⟨it,hz,_⟩ | ⟨_,hz⟩
      · exact ⟨it,hz⟩
      have small : chebyshev (exactPrepared s.state) < gates.prepared := allowed.2.2
      norm_num [exactPrepared,origin,prepare,hz,q,fields,chebyshev] at small
    simp only [Pipeline.accept,whole,or_true,decide_true,Block.commit,Bool.true_eq_false,
      dite_false,ite_true]
    refine ⟨rfl,rfl,.inr ⟨?_,?_⟩⟩
    · change s.state.iteration + (r.entry s.level s.slot).length = _
      rw [first.1,len]
    · change spanSample p s.state.cursor (r.entry s.level s.slot).length +
        row.stored.evaluate (exactPrepared s.state) q = _
      rw [endpt,exactPrepared,first.2]
      simp only [row,coefficients,orbit,Coefficients.evaluate,prepare]
      ring
  next denied =>
    simp only [LAv2Table.Generated.fallback_step]
    have idx : (r.entry s.level s.slot).nextStageIndex = 0 := by rw [lvl,slot]; rfl
    refine ⟨idx,cursor,?_⟩
    rcases phase with ⟨it,hz,_⟩ | done
    · exfalso
      apply denied
      refine ⟨by change (r.entry s.level s.slot).length ≤ _; omega,?_,?_⟩
      · change chebyshev q < gates.offset; norm_num [fields,q,chebyshev]
      · change chebyshev (exactPrepared s.state) < gates.prepared
        norm_num [exactPrepared,hz,prepare,fields,chebyshev]
    · exact .inr done

def traversal (extra : ℕ) :=
  Pipeline.traverse (pair size row) (-2) q (18+extra) (by rw [size]; decide)
    ideal ⟨0,0⟩ (Nat.zero_le _)

theorem handoff_state (extra : ℕ) :
    let t := (traversal extra).1
    t.level=0 ∧ t.state.cursor.val=0 ∧ t.state.iteration=2 ∧ t.state.delta=2-3*(q:ℂ) := by
  have last : sourcePrefix.sample ⟨2,by have := size; omega⟩ = 2 := by
    exact (delivered_eq device 2 ⟨2,by change 2 < sourcePrefix.last+1; rw [size]; decide⟩).trans
      (by norm_num [orbit])
  let r := pair size row
  let first := r.start (by rw [size]; decide)
  have init : inv size first := ⟨rfl,rfl,.inl ⟨rfl,rfl,rfl⟩⟩
  let tr := traversal extra
  have hi : inv size tr.1 := invariant r (-2) q (18+extra) ideal first (Nat.zero_le _)
    (inv size) (stable size last extra) (18+extra+r.height) first (.nil first)
    ⟨le_rfl,Nat.zero_le _,.inl rfl⟩ (by change 18+extra-0+1 ≤ 18+extra+1; omega) init
  have done := tr.2.property.1
  obtain ⟨_,cursor,⟨it,_,lvl⟩|⟨it,value⟩⟩ := hi
  · omega
  · exact ⟨by change tr.1.level = 0; omega,cursor,it,value⟩

theorem packed_escape (extra : ℕ) :
    let s := (traversal extra).1.state
    let result := FullIteration.observe (ScalarRebase.run exact (q:ℂ) (18+extra-s.iteration) s)
    s.value - orbit c 2 = -(1/2^60) ∧ result = outcome c (18+extra) ∧ result = (17,true) := by
  obtain ⟨_,cursor,it,delta⟩ := handoff_state extra
  let s := (traversal extra).1.state
  have value : s.value = ((2-3*(q:ℝ):ℝ):ℂ) := by
    rw [ScalarRebase.State.value,show s.cursor.castSucc = 0 from Fin.ext cursor,
      sourcePrefix.origin,zero_add,show s.delta = _ from delta]
    norm_num
  have hit : FullIteration.observe (ScalarRebase.run exact (q:ℂ) (18+extra-s.iteration) s) =
      (17,true) := by
    rw [scalar_eq (p := sourcePrefix) (anchor := -2) (residual_zero device 2),value,show s.iteration = _ from it,
      show 18+extra-2=16+extra by omega,show -2+(q:ℂ) = (c:ℂ) by norm_num [c]]
    exact band_escape extra le_rfl (le_add_of_nonneg_right (sq_nonneg _))
  refine ⟨?_,hit.trans (direct_count extra).symm,hit⟩
  change s.value - _ = _
  rw [value]
  norm_num [c,q,orbit]

end
end FractalSharkProofs.ReferenceOrbit.FullIteration.EscapeBand
