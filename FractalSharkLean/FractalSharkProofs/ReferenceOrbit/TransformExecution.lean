module
public import FractalSharkProofs.ReferenceOrbit.GPU.EndToEnd
import Mathlib.Tactic.Ring
import Mathlib.Tactic.NormNum

/-! Relate guarded raw execution to the decoded orbit while allowing several
encodings per value. Numerical correctness and skip equivalence are separate. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.LAv3
open FullIteration LAv2Handoff ScalarRebase
noncomputable section
namespace RawTransform
open CycleEvidence

structure Machine where
  step : Raw → Option Raw
  read : Raw → ℂ
  valid : Raw → Prop
  zero : Raw
  initial : valid zero
  origin : read zero = 0

variable (a : Machine) (f : ℂ → ℂ) (measure : ℂ → ℝ) (radius : ℝ)

/-- The guard, next value and closure need only hold on valid machine states. -/
def Implements : Prop :=
  ∀ x, a.valid x →
    (a.step x).map a.read = Online.guard f measure radius (a.read x) ∧
    ∀ y, a.step x = some y → a.valid y

theorem decoded (h : Implements a f measure radius) (n : ℕ) (x : Raw) (ok : a.valid x) :
    let r := Online.plain a.step n x
    (r.1,a.read r.2) = Online.plain (Online.guard f measure radius) n (a.read x) := by
  induction n generalizing x with
  | zero => rfl
  | succ n ih =>
    simp only [Online.plain,← (h x ok).1]
    cases hs : a.step x with
    | none => rfl
    | some y =>
      have eq := ih y ((h x ok).2 y hs)
      simp [← eq]

def start (decode : ℂ → ℂ) (len cap : ℕ) (dc : ℂ) (gate : ℝ) : LAv2AT.Result :=
  if LAv2AT.eligible true len dc gate then
    let r := Online.online a.step same (cap/len) 0 0 a.zero a.zero
    ⟨r.1*len,decode (a.read r.2)⟩
  else ⟨0,0⟩

theorem start_eq (h : Implements a f measure radius)
    (decode : ℂ → ℂ) (len cap : ℕ) (dc : ℂ) (gate : ℝ) :
    start a decode len cap dc gate =
      LAv2AT.initializePixel f measure decode true len cap dc 0 gate radius := by
  have ht := decoded a f measure radius h (cap/len) _ a.initial
  rw [a.origin,Online.plain_at] at ht
  unfold start LAv2AT.initializePixel
  split
  · rw [Online.online_eq _ same match_sound _ _ _ _ _ rfl,← ht]
  · rfl

def seed {m : LAv2AT.Model} (op : LAv2AT.Arithmetic m) (gate : ℝ) (cap : ℕ)
    (h : Implements a op.step op.measure radius)
    (margin : ATEscape.InitialMargins op true cap gate radius) : Seed m.target cap := by
  let base := plainSeed op true cap gate radius margin
  refine ⟨start a op.decode m.length cap m.offset gate,base.error,?_,?_,?_⟩
  · rw [start_eq _ _ _ _ h]; exact base.fuel
  · rw [start_eq _ _ _ _ h]; exact base.state
  · rw [start_eq _ _ _ _ h]; exact base.safe

def zero : Raw := ⟨0,.fp32 0,0,.fp32 0⟩

/-- At the first armed checkpoint a fixed point credits all remaining
returns. The term on the right evaluates zero further plain steps. -/
theorem fixed_hit (n : ℕ) :
    Online.checkpoint 256 = true ∧ same zero zero = true ∧
    Online.online (fun x => some x) same (n+1) 256 0 zero zero =
      (n+1,(Online.plain (fun x => some x) 0 zero).2) := by
  have hit : same zero zero = true := by decide +kernel
  refine ⟨by decide +kernel,hit,?_⟩
  simp [Online.online,hit,Online.plain,Nat.mod_one]

end RawTransform

namespace Stability
variable {m : LAv2AT.Model}

/-- An alternative association for the same transformed parameter. -/
structure Factored (m : LAv2AT.Model) where
  inside : RoundedProduct m.offset m.stored.cCoeff
  sum : RoundedSum inside.value m.endpoint
  final : RoundedProduct m.stored.zCoeff sum.value

def allowance (b : Factored m) :=
  b.final.bound (m.offset*m.stored.cCoeff+m.endpoint) 0 (b.sum.bound b.inside.localError 0)

theorem factored (b : Factored m) : norm1 (b.final.value-m.parameter) ≤ allowance b :=
  b.final.bound_le (zero_error _) (b.sum.bound_le b.inside.error_le (zero_error _))

def select (a : LAv2AT.ParameterBuild m) (b : Factored m) :=
  if allowance b < a.bound then b.final.value else a.sum.value

theorem better_bound (a : LAv2AT.ParameterBuild m) (b : Factored m) :
    norm1 (select a b-m.parameter) ≤ min a.bound (allowance b) := by
  unfold select
  split
  next h => rw [min_eq_right h.le]; exact factored b
  next h => rw [min_eq_left (le_of_not_gt h)]; exact a.bound_le

/-- A measured construction error is charged once on *every* transformed
update. This applies to either order at a fixed precision throughout. -/
theorem step (a : LAv2AT.ParameterBuild m) (b : Factored m) (x y : ℂ)
    {fee : ℝ} (op : norm1 (y-(x^2+select a b)) ≤ fee) :
    norm1 (y-(x^2+m.parameter)) ≤ fee + min a.bound (allowance b) := by
  apply (norm1_sub_triangle _ (x^2+select a b) _).trans
  rw [add_sub_add_left_eq_sub]
  exact add_le_add op (better_bound a b)

end Stability

namespace ActiveExample
open Pipeline

/-- A one-interval reference with a deliberately restricted preparation gate. -/
def ref : Prefix := ⟨1,fun i => if i.val = 0 then 0 else 1/2,rfl⟩
def table : Recipe ref where
  height := 1
  cuts _ := LAv2Table.Partition.raw 1
  raw := rfl
  group _ := LAv2Table.Partition.raw _
  emit := by intro k _; rfl
  payload _ _ := ⟨0,⟨1,1⟩,1/2,1,0⟩
  prepare := exactPrepared

def init (cap : ℕ) := Online.startPixel (fun x => x^2+1/2)
  (LAv2AT.trialMeasure (fun x => x^2+1/2) id Complex.normSq Complex.normSq (1/8)) id
  true 1 cap 0 0 1 (1/8) (fun _ _ => false)

theorem first (n : ℕ) : init (n+2) = ⟨1,1/2⟩ := by
  rw [init,Online.initialize_eq _ _ _ _ _ _ _ _ _ _ _ (by simp)]
  simp only [LAv2AT.initializePixel,Nat.div_one]
  have eligible : LAv2AT.eligible true 1 0 1 := by norm_num [LAv2AT.eligible,chebyshev]
  rw [ite_eq_left eligible,LAv2AT.trial_step]
  norm_num [LAv2AT.trial_step,Complex.normSq_apply]

def run (n : ℕ) := Pipeline.traverse table (1/2) 0 (n+3) (by decide) ideal (init (n+3))
  (by rw [first]; dsimp; omega)

def phase (s : Location table.table) :=
  s.slot = 0 ∧ ((s.state.iteration = 1 ∧ s.state.delta = 1/2 ∧ s.level = 1) ∨
    (s.state.iteration = 2 ∧ s.state.delta = 3/4))

theorem handoff (n : ℕ) :
    let u := (run n).1
    u.level = 0 ∧ u.state.iteration = 2 ∧ u.state.delta = 3/4 := by
  let beginAt := LAv2AT.seed table.table (by decide) (table.generated.origin_boundary _ le_rfl)
    (init (n+3))
  have enough : beginAt.state.iteration ≤ n+3 := by
    change (init _).iterations ≤ _
    rw [first]; dsimp; omega
  have seedOk : phase beginAt := by
    unfold beginAt; rw [first]; exact ⟨rfl,.inl ⟨rfl,rfl,rfl⟩⟩
  have keep : ∀ s h pos left, phase s →
      phase (Pipeline.next table (1/2) 0 (n+3) ideal s h pos left).1 := by
    intro s h pos left hs
    have level : s.level = 1 := le_antisymm h.1 pos
    have slot := hs.1
    have stage : chebyshev 0 < table.gate s.level := by rw [level]; norm_num [table,Recipe.gate,chebyshev]
    have len : (table.entry s.level s.slot).length = 1 := by rw [level,slot]; rfl
    have zero : ref.sample s.state.cursor.castSucc = 0 := by
      rw [show s.state.cursor.castSucc = 0 from Fin.ext (Nat.eq_zero_of_le_zero
        (Nat.le_of_lt_succ s.state.cursor.isLt)),ref.origin]
    rw [Pipeline.next]
    split
    case isFalse bad => exact (bad stage).elim
    dsimp only
    split
    next allowed =>
      have finish : table.table.macroCount s.level ≤ s.slot+1 := by rw [level,slot]; exact le_rfl
      have start : s.state.iteration = 1 ∧ s.state.delta = 1/2 := by
        rcases hs.2 with h' | h'
        · exact ⟨h'.1,h'.2.1⟩
        have small : chebyshev (exactPrepared s.state) < 1/2 := allowed.2.2.1
        norm_num [exactPrepared,prepare,zero,h'.2,chebyshev] at small
      simp only [Pipeline.accept,finish,or_true,decide_true,Block.commit,Bool.true_eq_false,
        dite_false,ite_true]
      refine ⟨rfl,.inr ⟨?_,?_⟩⟩
      · change s.state.iteration + (table.entry s.level s.slot).length = 2
        rw [start.1,len]
      · have z : s.state.cursor.val = 0 := Nat.eq_zero_of_le_zero (Nat.le_of_lt_succ s.state.cursor.isLt)
        have last : spanSample ref s.state.cursor (table.entry s.level s.slot).length = 1/2 := by
          rw [len,show s.state.cursor = ⟨0,by decide⟩ from Fin.ext z]; rfl
        change spanSample ref s.state.cursor (table.entry s.level s.slot).length +
          (table.entry s.level s.slot).stored.evaluate (exactPrepared s.state) 0 = _
        rw [last]
        change 1/2 + (exactPrepared s.state * 1 + 0 * 1) = (3/4:ℂ)
        rw [exactPrepared,zero,start.2,prepare]; ring
    next denied =>
      refine ⟨?_,.inr ?_⟩
      · change (table.entry s.level s.slot).nextStageIndex = 0
        rw [level,slot]; rfl
      rcases hs.2 with h' | h'
      · exfalso
        apply denied
        refine ⟨by rw [len,h'.1]; omega,?_,?_,?_⟩
        · change chebyshev 0 < 1; norm_num [chebyshev]
        · change chebyshev (exactPrepared s.state) < 1/2
          norm_num [exactPrepared,prepare,zero,h'.2.1,chebyshev]
        · have z : s.state.cursor.val = 0 := Nat.eq_zero_of_le_zero (Nat.le_of_lt_succ s.state.cursor.isLt)
          have last : spanSample ref s.state.cursor (table.entry s.level s.slot).length = 1/2 := by
            rw [len,show s.state.cursor = ⟨0,by decide⟩ from Fin.ext z]; rfl
          rw [last]
          change Complex.normSq (1/2 + (exactPrepared s.state * 1 + 0 * 1)) < 4
          norm_num [exactPrepared,prepare,zero,h'.2.1,Complex.normSq_apply]
      exact h'
  have final : phase (run n).1 := invariant table (1/2) 0 (n+3) ideal beginAt enough phase keep
    (n+3+table.height) beginAt (.nil beginAt) ⟨le_rfl,enough,.inl rfl⟩
    (Nat.add_le_add_right (Nat.sub_le _ _) _) seedOk
  have stop := (run n).2.property.1
  rcases final.2 with h | h
  · omega
  exact ⟨by omega,h⟩

theorem pixel (n : ℕ) :
    let s := (run n).1.state
    FullIteration.observe (ScalarRebase.run exact 0 (n+3-s.iteration) s) = outcome (1/2) (n+3) := by
  intro s
  have it : s.iteration = 2 := (handoff n).2.1
  have z : s.cursor.val = 0 := Nat.eq_zero_of_le_zero (Nat.le_of_lt_succ s.cursor.isLt)
  have value : s.value = orbit (1/2) s.iteration := by
    rw [ScalarRebase.State.value,it,show s.delta = 3/4 from (handoff n).2.2]
    rw [show s.cursor.castSucc = 0 from Fin.ext z,ref.origin]
    norm_num [orbit]
  have rr : ∀ j, ref.residual (1/2) j = 0 := by
    intro j
    have zero : j.val = 0 := Nat.eq_zero_of_le_zero (Nat.le_of_lt_succ j.isLt)
    rw [show j = ⟨0,by decide⟩ from Fin.ext zero]
    change (1/2:ℂ) - (0^2+1/2) = 0
    ring
  have eq := run_exact (1/2) (1/2) rr (n+3-s.iteration) s value
  rw [sub_self,it] at eq
  have prefixOk := Escape.direct_after_safe_prefix (1/2) 2 (n+3-2) 0 (by
    intro k lo hi
    rcases show k=1 ∨ k=2 by omega with rfl | rfl <;> norm_num [orbit,Complex.normSq_apply])
  rw [show 2+(n+3-2)=n+3 by omega,Nat.zero_add] at prefixOk
  rw [FullIteration.observe,outcome,it,eq,prefixOk]

end ActiveExample
end
end FractalSharkProofs.ReferenceOrbit.LAv3
