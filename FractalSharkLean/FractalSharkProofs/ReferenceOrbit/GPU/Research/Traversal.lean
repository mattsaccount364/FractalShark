module
public import FractalSharkProofs.ReferenceOrbit.GPU.Research.Renderer
public import FractalSharkProofs.ReferenceOrbit.GPU.Research.Evidence
public import FractalSharkProofs.ReferenceOrbit.LAv3Locality
public import FractalSharkProofs.ReferenceOrbit.ResetCycle
import Mathlib.Tactic.Ring

/-! The panel benchmark can retain a complete paired reference. The test
never grants compressed readers this shortcut. A traversal consumes raw
states, including both mantissa words, without comparing floating values. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.GPU.Research.Traversal
open LAv3 Locality

def panel (compressed paired hasAT : Bool) (p : Renderer.Policy) :=
  if !compressed && paired && p == .carry then Renderer.Policy.carry
  else Renderer.route compressed paired hasAT p

theorem paired (a : Bool) : panel false true a .carry = .carry := by rfl

theorem domain (c p a : Bool) (k : Renderer.Policy) :
    (panel c p a k = .reset ∨ panel c p a k = .both) →
    c = false ∧ p = false ∧ a = false := by
  cases c <;> cases p <;> cases a <;> cases k <;> simp [panel, Renderer.route]

-- Each row summarizes the exact rounded Prepare and Evaluate calls on
-- one input. Invalid stages descend without changing the current slot.
structure Row (D : Type) where
  usableStage : Bool
  length : ℕ
  child : ℕ
  limit : ℕ
  dc : Bool
  dz : Bool
  last : Bool
  separate : Bool
  norm : ℝ
  deltaNorm : ℝ
  exp : ℤ
  deltaExp : ℤ
  value : D
  delta : D
  safe : separate = true → 1 ≤ norm ∧ deltaNorm < 2 ∧ deltaExp < exp

variable {D R : Type}

noncomputable def action (fast : Bool) (s : Pixel D) (r : Row D) : Action D :=
  if r.limit ≤ s.count then .stop
  else if !r.usableStage then .descend s.slot
  else if r.length = 0 ∨ r.limit-s.count < r.length ∨ !r.dc ∨ !r.dz then .descend r.child
  else if r.last || (!(fast && r.separate) &&
      decide (r.norm*2^r.exp < r.deltaNorm*2^r.deltaExp)) then .reset r.length r.value
  else .advance r.length r.delta

theorem same (s : Pixel D) (r : Row D) : action true s r = action false s r := by
  simp only [action,Bool.true_and,Bool.false_and,Bool.not_false,
    Renderer.sentinel r.last r.separate r.norm r.deltaNorm r.exp r.deltaExp r.safe]

theorem admitted (fast : Bool) (s : Pixel D) (r : Row D) (k : ℕ) (d : D)
    (ok : action fast s r = .advance k d ∨ action fast s r = .reset k d) :
    r.dc ∧ r.dz ∧ 0 < k ∧ s.count+k ≤ r.limit := by
  unfold action at ok
  split at ok <;> simp at ok
  split at ok <;> try simp at ok
  split at ok <;> try simp at ok
  split at ok <;> simp at ok <;> grind

theorem pipeline {I O : Type} (init : I → Pixel D) (tail : Pixel D → O)
    (refs : ℕ → ℕ → R) (eval : Pixel D → R → R → Row D) (n : ℕ) (i : I) :
    tail (Locality.traverse refs (fun s a b => action true s (eval s a b)) true n (init i) none) =
    tail (Locality.traverse refs (fun s a b => action false s (eval s a b)) false n (init i) none) := by
  simp_rw [same]
  exact Locality.handoff init tail refs _ n i

-- A stage edge may itself run a sequence of carried rows. Equality
-- of the edge includes its entire weight and successor, including
-- reader and raw delta. Reset observations must still match exactly.
theorem reset {O : Type} (endPT : ℕ → ResetCycle.Key → O)
    (a b : List (ResetCycle.Stage ResetCycle.Key)) (sameEdges : a = b) :
    ResetCycle.traverse ResetCycle.matchesKey true endPT a =
    ResetCycle.traverse ResetCycle.matchesKey false endPT b := by
  subst b
  exact ResetCycle.traverse_eq _ (fun _ _ h => ResetCycle.represented h) _ _

-- Construction experiment: parallelize across independent parent rows.
-- Within each parent, evaluate the original ordered range, with its own
-- seed and every rounding point intact. Associativity is not assumed.
def parent {α β : Type} (f : β → α → β) (spec : β × List α) := spec.2.foldl f spec.1

theorem compose {α β : Type} (f : β → α → β) (chunks : List (List (β × List α))) :
    (chunks.map (List.map (parent f))).flatten = chunks.flatten.map (parent f) := by
  induction chunks with
  | nil => rfl
  | cons a as ih => simp only [List.map_cons,List.flatten_cons,List.map_append,ih]

-- Missing a per-row bound can turn a rejection into an accepted step
-- even when the stage-level threshold passes.
theorem dcExample :
    (3:ℚ) < 4 ∧ ¬ (3:ℚ) < 2 ∧
    (Evidence.screen 3 2 0 0 = some false) := by norm_num [Evidence.screen]

def build (zeroStage merge composition transform upload : ℕ) :=
  (zeroStage-merge)+merge+composition+transform+upload

theorem accounting (z m c t u : ℕ) (inside : m ≤ z) :
    build z m c t u = z+c+t+u := by unfold build; omega

theorem crossover (serial span dispatch allocation verify warm saved frames : ℕ) :
    span+dispatch+allocation+verify+frames*warm < serial+frames*saved ↔
    (span:ℤ)+dispatch+allocation+verify-serial < (frames:ℤ)*((saved:ℤ)-warm) := by
  rw [mul_sub]
  omega

-- Amdahl bound for a fixed build and pixel batch, with zero-cost merge
-- as the most optimistic case. Even that must repay the 5% minimum.
theorem ceiling (z m c t u frame : ℕ) (h : m ≤ z) :
    100*(z-m+c+t+u+frame) ≤ 95*(z+c+t+u+frame) ↔
    z+c+t+u+frame ≤ 20*m := by omega

end FractalSharkProofs.ReferenceOrbit.GPU.Research.Traversal
