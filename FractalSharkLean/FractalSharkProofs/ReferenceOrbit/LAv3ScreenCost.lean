module

public import FractalSharkProofs.ReferenceOrbit.LAv3FastTail
public import FractalSharkProofs.ReferenceOrbit.LAv3SIMT
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith

/-! Instruction-equivalent prices in the existing exposure model.
All credits are per warp clock, including partially active warps. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.LAv3.FastTail

/-- A lane may veto a round for a small reference, a reset or an
uncertified displacement. Even if all vetoes are disjoint, summing the
lane counts is conservative. Inactive lanes supply the empty set. -/
theorem unanimous (rounds lanes : Finset ℕ) (veto : ℕ → Finset ℕ) :
    rounds.card - ∑ i ∈ lanes, (veto i).card ≤
      (rounds \ lanes.biUnion veto).card := by
  have h := Finset.card_biUnion_le (s := lanes) (t := veto)
  exact (Nat.sub_le_sub_left h _).trans (Finset.le_card_sdiff _ _)

/-- For a contiguous cursor run, prefix differences count precisely the
rejected reference indices. The end of the run is reserved separately. -/
theorem interval (bad : ℕ → ℕ) (start count : ℕ) :
    (∑ j ∈ Finset.range (start+count), bad j) - (∑ j ∈ Finset.range start, bad j) =
    ∑ i ∈ Finset.range count, bad (start+i) := by
  rw [Finset.sum_range_add,Nat.add_sub_cancel_left]

/-- The price outside PT, including the original successor transactions,
is unchanged. There is no memory discount for the screen. -/
def before (fixed passes per : ℕ) := fixed + 10000*passes*per
def after (fixed passes hits per fee gross : ℕ) :=
  before fixed passes per + 10000*passes*fee - 10000*hits*gross

theorem credit (fixed passes hits per fee gross : ℕ) (hh : hits ≤ passes) (hg : gross ≤ per) :
    after fixed passes hits per fee gross + 10000*hits*gross =
      before fixed passes per + 10000*passes*fee := by
  have h := Nat.mul_le_mul (Nat.mul_le_mul_left 10000 hh) hg
  unfold after before
  omega

theorem target_iff (fixed passes hits per fee gross pct : ℕ)
    (hh : hits ≤ passes) (hg : gross ≤ per) :
    100 * after fixed passes hits per fee gross + pct * before fixed passes per ≤
      100 * before fixed passes per ↔
    pct * before fixed passes per + 100*10000*passes*fee ≤ 100*10000*hits*gross := by
  have h := credit fixed passes hits per fee gross hh hg
  constructor <;> intro w <;> nlinarith only [h,w]

theorem cheaper_iff (fixed passes hits per fee gross : ℕ)
    (hh : hits ≤ passes) (hg : gross ≤ per) :
    after fixed passes hits per fee gross < before fixed passes per ↔
      saves passes hits fee gross := by
  have h := credit fixed passes hits per fee gross hh hg
  unfold saves
  rw [Nat.mul_assoc 10000, Nat.mul_assoc 10000] at h
  omega

/-- Splitting the same captured table into two disjoint tile sets.
Only aggregate nonnegative fixed costs for each policy are available.
A tighter bound would require a per-warp ledger. -/
theorem routed_price (body usedA unusedA usedB unusedB : ℕ) :
    body ≤ body+usedA+usedB ∧
      body+usedA+usedB ≤ body+(usedA+unusedA)+(usedB+unusedB) := by omega

/-- The router is invariant across the physical 16 by 2 tile. -/
def distance (x y : ℕ) : ℕ :=
  let d := fun k => max k 540 - min k 540
  max (d (x/16*16+8)) (d (y/2*2+1))

theorem uniform (i j lane : ℕ) (h : lane < 32) :
    distance (16*i+lane%16) (2*j+lane/16) = distance (16*i) (2*j) := by
  have hx : (16*i+lane%16)/16 = (16*i)/16 := by omega
  have hy : (2*j+lane/16)/2 = (2*j)/2 := by omega
  simp only [distance,hx,hy]

/-- A partly active warp can execute the fast commit as well as the full
comparison block. Keep that extra price separate from the common test. -/
def splitBill (fixed passes hits mixed per fee gross extra : ℕ) :=
  after fixed passes hits per fee gross + 10000*mixed*extra

theorem mixed_iff (fixed passes hits mixed per fee gross extra : ℕ)
    (hh : hits ≤ passes) (hg : gross ≤ per) :
    splitBill fixed passes hits mixed per fee gross extra < before fixed passes per ↔
    passes*fee + mixed*extra < hits*gross := by
  have h := credit fixed passes hits per fee gross hh hg
  simp only [Nat.mul_assoc] at h
  unfold splitBill
  rw [Nat.mul_assoc 10000]
  omega

/-- Smallest gross credit which covers the two fees on a fixed trace.
Zero unanimous passes cannot yield a strict saving. -/
theorem least_gross (fixed passes hits mixed per fee gross extra : ℕ)
    (hh : hits ≤ passes) (hg : gross ≤ per) (pos : 0 < hits) :
    splitBill fixed passes hits mixed per fee gross extra < before fixed passes per ↔
    (passes*fee + mixed*extra) / hits + 1 ≤ gross := by
  rw [mixed_iff _ _ _ _ _ _ _ _ hh hg, Nat.mul_comm hits gross, ← Nat.div_lt_iff_lt_mul pos]
  rfl

end FractalSharkProofs.ReferenceOrbit.LAv3.FastTail
