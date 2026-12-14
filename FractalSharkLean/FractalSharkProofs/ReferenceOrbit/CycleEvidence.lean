module
public import FractalSharkProofs.ReferenceOrbit.LAv3Online

/-! The checkpoint contains both represented coordinates, before decoding.
A delayed comparison may reuse a witnessed guarded period. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.LAv3.CycleEvidence
open Construction

inductive Word where
  | fp32 (bits : BitVec 32)
  | fp64 (bits : BitVec 64)
  deriving DecidableEq

def finite : Word → Bool
  | .fp32 b => b &&& 0x7f800000 != 0x7f800000
  | .fp64 b => b &&& 0x7ff0000000000000 != 0x7ff0000000000000

structure Raw where
  realExp : Int
  realBits : Word
  imagExp : Int
  imagBits : Word
  deriving DecidableEq

def same (x y : Raw) := decide (x=y) && finite x.realBits && finite x.imagBits

theorem match_sound (x y : Raw) (h : same x y = true) : x=y := by
  simp only [same,Bool.and_eq_true,decide_eq_true_iff] at h
  exact h.1.1

theorem exclusions :
    let z : Raw := ⟨0,.fp32 0,0,.fp32 0⟩
    let big : Raw := ⟨0,.fp64 0,0,.fp64 0x7ff0000000000000⟩
    let nan : Raw := {z with realBits := .fp32 0x7fc00001}
    same z z ∧ same z {z with realBits := .fp32 0x80000000} = false ∧
    same z {z with imagExp := 1} = false ∧ same big big = false ∧ same nan nan = false := by
  decide +kernel

/-- Includes the unscaled remainder, guard, and any downstream decoded
state or LA traversal. Determinism is required only for one fixed pixel. -/
theorem lav3_cycle_equivalent (step : Raw → Option Raw) (initial : Raw)
    (cap length : ℕ) {α : Type} (render : ℕ → Raw → α) :
    let old := Online.plain step (cap/length) initial
    let new := Online.online step same (cap/length) 0 0 initial initial
    render (new.1*length) new.2 = render (old.1*length) old.2 :=
  Online.downstream step same match_sound cap length initial render

variable {α : Type} (step : α → Option α)

/-- At any later checkpoint the same positive period is still a guarded
cycle. Minimality below justifies projecting the first hit for longer
power-of-two warmups when all compared words remain finite. -/
theorem rotate {z : α} {p : ℕ} (pos : 0 < p) (cycle : accepted step p z = some z) (k : ℕ) :
    ∃ y, accepted step k z = some y ∧ accepted step p y = some y := by
  obtain ⟨y,hy⟩ := (skip_cycle step z pos cycle k).2.2
  have eq := accepted_append step k p z
  rw [hy,Nat.add_comm,accepted_append,cycle] at eq
  exact ⟨y,hy,eq.symm.trans hy⟩

theorem first_again {z y : α} {p k : ℕ} (pos : 0 < p)
    (cycle : accepted step p z = some z) (atK : accepted step k z = some y)
    (first : ∀ j, 0 < j → j < p → accepted step j z ≠ some z) :
    ∀ j, 0 < j → j < p → accepted step j y ≠ some y := by
  intro j hj small loop
  let n := (k+p)/p*p
  have ge : k ≤ n := by
    have ht := Nat.mod_lt (k+p) pos
    have h := Nat.mod_add_div (k+p) p
    unfold n
    rw [Nat.mul_comm]
    omega
  have back : accepted step (n-k) y = some z := by
    have h := (skip_cycle step z pos cycle n).1
    rw [show n%p = 0 from Nat.mul_mod_left _ _,accepted] at h
    rw [← Nat.add_sub_of_le ge,accepted_append,atK] at h
    exact h
  apply first j hj small
  have h : accepted step (n-k+j) y = some z := by
    rw [Nat.add_comm,accepted_append,loop]; exact back
  rw [accepted_append,back] at h
  exact h

/-- Earliest legal delayed test for an observed first hit. Zero means
no repeat before the cap. Missing pre-256 comparisons are never imputed. -/
def laterHit (warm n i period : ℕ) :=
  if i = 0 then 0 else
  let t := max warm (i-period)+period
  if t ≤ n then t else 0

theorem laterHit_spec {warm n i p : ℕ} (pos : 0 < p) (saved : p ≤ i) (fit : i ≤ n) :
    laterHit warm n i p = 0 ∨
    (i ≤ laterHit warm n i p ∧ laterHit warm n i p ≤ n ∧
      laterHit warm n i p - p = max warm (i-p)) := by
  unfold laterHit
  split
  · omega
  dsimp only
  split <;> omega

def fee (s : CycleLedger) (warps probe : ℕ) :=
  2*warps + probe*s.comparisons + 8*s.checkpoints + 80*s.hitWarps

theorem cheaper (s : CycleLedger) (warps fixed rate probe : ℕ) :
    s.after warps fixed rate probe < s.before fixed rate ↔
    rate*s.retained + fee s warps probe < rate*s.original := by
  unfold CycleLedger.after CycleLedger.before fee
  omega

/-- If a table cannot execute 257 full returns, no successful comparison
is possible. Removing all probes preserves the complete represented result. -/
theorem no_opportunity {done length limit : ℕ} (pos : 0 < length)
    (small : limit < 257*length) (run : done ≤ limit/length) : done ≤ 256 := by
  have h := (Nat.div_lt_iff_lt_mul pos).mpr small
  omega

end FractalSharkProofs.ReferenceOrbit.LAv3.CycleEvidence
