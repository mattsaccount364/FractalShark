module

public import FractalSharkProofs.ReferenceOrbit.BalanceSkips
public import FractalSharkProofs.ReferenceOrbit.CycleEvidence
public import FractalSharkProofs.ReferenceOrbit.GPU.CompleteFrame
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith

/-! Physical time is a weight on an accepted edge, never part of its
machine identity. A descent starts a new detector. All arithmetic, row and
reader inputs that can affect the next edge belong in the key. -/
@[expose] public section

namespace FractalSharkProofs.ReferenceOrbit.LAv3.ResetCycle
open Balance CycleEvidence

structure Key where
  level : ℕ
  slot : ℕ
  delta : Raw
  reader : ℕ
  deriving DecidableEq

def matchesKey (x y : Key) :=
  x.level == y.level && x.slot == y.slot && x.reader == y.reader && same x.delta y.delta

theorem represented {x y : Key} (h : matchesKey x y = true) : x = y := by
  cases x; cases y
  simp only [matchesKey,Bool.and_eq_true,beq_iff_eq] at h
  obtain ⟨⟨⟨rfl,rfl⟩,rfl⟩,d⟩ := h
  rw [match_sound _ _ d]

theorem down {x y : Key} (h : y.level < x.level) : matchesKey x y = false := by
  simp [matchesKey,ne_of_gt h]

-- The comparison uses the OLD checkpoint even if this reset is a power
-- of two. The ordinal counts observed resets in just this stage.
structure Mark (α : Type) where
  state : α
  time : ℕ

variable {α β : Type} (step : α → Option (ℕ × α))
  (stop : ℕ → α → β) (sameState : α → α → Bool)
  (probe : ℕ → α → Bool) (save : ℕ → Bool)

def powers (n : ℕ) := n == 2^n.log2

def Valid (now : ℕ) (x : α) : Option (Mark α) → Prop
  | none => True
  | some m => m.time ≤ now ∧ Path step (now-m.time) m.state x

theorem extend {x y z : α} {a b : ℕ} (p : Path step a x y)
    (hb : 0 < b) (go : step y = some (b,z)) : Path step (a+b) x z := by
  induction p with
  | nil => simpa using Path.cons hb go (.nil z)
  | cons hd e _ ih => rw [Nat.add_assoc]; exact .cons hd e (ih go)

theorem progress {x y : α} {now d : ℕ} {m : Option (Mark α)}
    (v : Valid step now x m) (hd : 0 < d) (go : step x = some (d,y)) :
    Valid step (now+d) y m := by
  cases m with
  | none => trivial
  | some m =>
    obtain ⟨le,path⟩ := v
    exact ⟨by omega,by rw [show now+d-m.time = now-m.time+d by omega]; exact extend step path hd go⟩

def hit (eq : α → α → Bool) (m : Option (Mark α)) (y : α) :=
  m.any (fun a => eq a.state y)

def period (m : Option (Mark α)) (now : ℕ) := now - (m.map Mark.time).getD now

theorem detected (sound : ∀ a b, sameState a b = true → a = b)
    {x y : α} {now d : ℕ} {m : Option (Mark α)}
    (v : Valid step now x m) (hd : 0 < d) (go : step x = some (d,y))
    (found : hit sameState m y) :
    0 < period m (now+d) ∧ Path step (period m (now+d)) y y := by
  cases m with
  | none => contradiction
  | some a =>
    have eq : a.state = y := sound _ _ found
    have h := progress step v hd go
    have le := v.1
    refine ⟨show 0 < now+d-a.time by omega,?_⟩
    have p := h.2
    rw [eq] at p
    exact p

/-- Only the first confirmed repeat is taken. A miss, including a
deliberately disabled comparison, simply continues the online search. -/
def online (fuel now ordinal : ℕ) (m : Option (Mark α)) (x : α) : β :=
  match step x with
  | none => stop fuel x
  | some (d,y) =>
    if _h : 0 < d ∧ d ≤ fuel then
      if probe (now+d) y then
        if hit sameState m y then
          machine step stop ((fuel-d)%period m (now+d)) y
        else
          online (fuel-d) (now+d) (ordinal+1)
            (if save (ordinal+1) then some ⟨y,now+d⟩ else m) y
      else online (fuel-d) (now+d) ordinal m y
    else stop fuel x
termination_by fuel
decreasing_by all_goals omega

theorem online_eq (sound : ∀ a b, sameState a b = true → a = b)
    (fuel now ordinal : ℕ) (m : Option (Mark α)) (x : α) (v : Valid step now x m) :
    online step stop sameState probe save fuel now ordinal m x = machine step stop fuel x := by
  induction fuel using Nat.strong_induction_on generalizing now ordinal m x with
  | ind n ih =>
    rw [online, machine]
    cases go : step x with
    | none => rfl
    | some row =>
      obtain ⟨d,y⟩ := row
      dsimp only
      split
      next fits =>
        have u := progress step v fits.1 go
        split
        · split
          next found =>
            obtain ⟨live,p⟩ := detected step sameState sound v fits.1 go found
            exact (cycle (machineFit step stop) live p (n-d)).1.symm
          · apply ih _ (by omega)
            split
            · exact ⟨le_rfl,by rw [Nat.sub_self]; exact .nil y⟩
            exact u
        · exact ih _ (by omega) _ _ _ _ u
      · rfl

/-- Any short row or rejection can descend via stop. Lower stages have
independent checkpoints. The returned value includes the scalar cursor. -/
structure Stage (α : Type) where
  edge : α → Option (ℕ × α)
  fallback : ℕ → α → α
  reset : ℕ → α → Bool

def traverse (eq : α → α → Bool) (fast : Bool) (finish : ℕ → α → β) :
    List (Stage α) → ℕ → α → β
  | [] => finish
  | s::ss => fun fuel x =>
    let resume := fun f z => traverse eq fast finish ss f (s.fallback f z)
    if fast then online s.edge resume eq s.reset powers fuel 0 0 none x
    else machine s.edge resume fuel x

theorem traverse_eq (eq : α → α → Bool) (sound : ∀ a b, eq a b = true → a = b)
    (finish : ℕ → α → β) (ss : List (Stage α)) :
    traverse eq true finish ss = traverse eq false finish ss := by
  induction ss with
  | nil => rfl
  | cons s ss ih =>
    funext f x
    simp only [traverse,ih,ite_true,Bool.false_eq_true,ite_false]
    exact online_eq _ _ _ _ _ sound _ _ _ _ _ trivial

theorem counter {now cap k bits : ℕ} (ok : now ≤ cap) (fit : cap < 2^bits)
    (pos : 0 < k) :
    let jump := cap-now-(cap-now)%k
    jump = (cap-now)/k*k ∧ now+jump < 2^bits ∧
    cap-(now+jump) = (cap-now)%k ∧ (k ∣ cap-now → now+jump = cap) := by
  have := Nat.div_add_mod' (cap-now) k
  have := Nat.mod_lt (cap-now) pos
  dsimp only
  refine ⟨by omega,by omega,by omega,fun h => ?_⟩
  rw [Nat.mod_eq_zero_of_dvd h]; omega

theorem weighted {f h r g : ℝ} (cheaper : r < h) :
    f*r+(1-f)*h ≤ 1-g ↔ (h-1+g)/(h-r) ≤ f := by
  rw [div_le_iff₀ (sub_pos.mpr cheaper)]
  constructor <;> intro h <;> linarith

end FractalSharkProofs.ReferenceOrbit.LAv3.ResetCycle
