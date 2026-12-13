module

public import FractalSharkProofs.ReferenceOrbit.LAv3Locality
public import FractalSharkProofs.ReferenceOrbit.LAv3Promotion
import Mathlib.Tactic.Linarith

@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.LAv3.Warp

/-- A vote can only suppress an optional transition. The caller still
checks the complete row gate before committing a speculative probe. -/
def approve (unanimous allLiveReady live ready : Bool) : Bool :=
  live && ready && (!unanimous || allLiveReady)

theorem individual {u all live ready : Bool} (h : approve u all live ready) :
    live = true ∧ ready = true := by
  simp [approve] at h
  exact h.1

def eligible (length fuel minimum level top depth : ℕ) : Bool :=
  decide (0 < length ∧ length ≤ fuel ∧ minimum ≤ length ∧
    0 < level ∧ level ≤ top ∧ top < level+depth)

theorem progress {k cap len minimum level top depth : ℕ}
    (ok : eligible len (cap-k) minimum level top depth) :
    k < k+len ∧ k+len ≤ cap ∧ minimum ≤ len ∧ level ≤ top ∧ top < level+depth := by
  simp [eligible] at ok
  omega

theorem reentry {last : ℕ} (p : LAv2Table.Partition last) : p.cut 0 = 0 := p.origin

/-- Rejection leaves the original route and its error budget intact.
The vote supplies no numerical evidence for a successful jump. -/
theorem route {p : ScalarRebase.Prefix} {f : Precision} {a q c : ℂ}
    {engine : Engine p f a q} {s t u : ScalarRebase.State p} {x y z : ℝ}
    (old : Route engine c s x t y) (vote : Bool)
    (accepted : vote = true → Route engine c s x u z) (start : Covered f c s x) :
    if vote then Covered f c u z else Covered f c t y := by
  split
  · exact (accepted ‹_›).sound start
  · exact old.sound start

-- A finite maximum over lanes. A list also models a partially populated
-- warp after removing completed lanes. Each pair is (work,saving).
def rounds (xs : List (ℕ × ℕ)) : ℕ :=
  xs.foldr (fun p n => max p.1 n) 0

def tailRounds (xs : List (ℕ × ℕ)) : ℕ :=
  xs.foldr (fun p n => max (p.1-p.2) n) 0

theorem tail_le (xs : List (ℕ × ℕ)) : tailRounds xs ≤ rounds xs := by
  induction xs with
  | nil => exact le_rfl
  | cons p xs ih => exact max_le_max (Nat.sub_le p.1 p.2) ih

theorem critical (xs : List (ℕ × ℕ)) (k : ℕ) (h : k ≤ rounds xs) :
    k ≤ rounds xs - tailRounds xs ↔ ∀ p ∈ xs, p.1-p.2 ≤ rounds xs-k := by
  have aux (ys : List (ℕ × ℕ)) (b : ℕ) :
      tailRounds ys ≤ b ↔ ∀ p ∈ ys, p.1-p.2 ≤ b := by
    induction ys with
    | nil => simp [tailRounds]
    | cons p ys ih =>
      change max (p.1-p.2) (tailRounds ys) ≤ b ↔ _
      simp [max_le_iff, ih]
  rw [← aux]
  have := tail_le xs
  omega

theorem uniform (n r s : ℕ) (h : s ≤ r) :
    let xs := List.replicate (n+1) (r,s)
    rounds xs - tailRounds xs = s := by
  have aux : rounds (List.replicate (n+1) (r,s)) = r ∧
      tailRounds (List.replicate (n+1) (r,s)) = r-s := by
    induction n with
    | zero => simp [rounds,tailRounds]
    | succ n ih =>
      rw [List.replicate_succ]
      change max r (rounds _) = r ∧ max (r-s) (tailRounds _) = r-s
      simp only [ih.1,ih.2,max_self,and_self]
  dsimp only
  rw [aux.1,aux.2]
  omega

theorem profitable (xs : List (ℕ × ℕ)) (pt screens probes votes delivery memory : ℕ) :
    pt*tailRounds xs + (screens+probes+votes+delivery+memory) < pt*rounds xs ↔
      screens+probes+votes+delivery+memory < pt*(rounds xs-tailRounds xs) := by
  rw [Nat.mul_sub]
  omega

end FractalSharkProofs.ReferenceOrbit.LAv3.Warp
