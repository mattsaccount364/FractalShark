module

public import FractalSharkProofs.ReferenceOrbit.LAv3SIMT
import Mathlib.Tactic.Linarith

@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.LAv3.SIMT

/-! A group contains the lanes issuing one dynamic instruction. The
fixed part of its key includes the warp, reset ordinal, visit, stage
and site. Only its zero-based scalar offset is coarsened. -/

def bucket (offset shift : ℕ) : ℕ := offset >>> shift

section
variable {E K : Type} [DecidableEq K]

/-- Histories can include distinct occurrences of the same site. For
example an event number paired with a lane identifies an occurrence. -/
theorem partition (s : Finset E) (key : E → K) :
    ∑ k ∈ s.image key, (s.filter fun e => key e = k).card = s.card := by
  exact (Finset.card_eq_sum_card_fiberwise
    (f := key) (s := s) (t := s.image key) (fun i hi => Finset.mem_image_of_mem key hi)).symm

/-- The mask assertion in the replay checks injectivity of the lane
projection inside each group. Thus summing mask populations is exact. -/
theorem masks (s : Finset E) (key : E → K) (lane : E → ℕ)
    (h : ∀ k ∈ s.image key, Set.InjOn lane ↑(s.filter fun e => key e = k)) :
    ∑ k ∈ s.image key, ((s.filter fun e => key e = k).image lane).card = s.card := by
  refine Eq.trans ?_ (partition s key)
  exact Finset.sum_congr rfl fun k hk => Finset.card_image_iff.mpr (h k hk)

/-- Immutable post-decision events can be recovered with their original
sequence numbers. No vote or shared acceptance decision is made here. -/
theorem regroup [DecidableEq E] (s : Finset E) (key : E → K) :
    (s.image key).biUnion (fun k => s.filter fun e => key e = k) = s := by
  ext i
  simp only [Finset.mem_biUnion,Finset.mem_filter]
  exact ⟨fun ⟨_,_,h,_⟩ => h, fun h => ⟨key i,Finset.mem_image_of_mem key h,h,rfl⟩⟩

def bins (s : Finset E) (key : E → K) (clock : E → ℕ) (shift : ℕ) :=
  s.image fun e => (key e,bucket (clock e) shift)

theorem coarsen (s : Finset E) (key : E → K) (clock : E → ℕ)
    (j k : ℕ) : (bins s key clock (j+k)).card ≤ (bins s key clock j).card := by
  have h : bins s key clock (j+k) =
      (bins s key clock j).image (fun p => (p.1,bucket p.2 k)) := by
    simp [bins,Finset.image_image,Function.comp_def,bucket,Nat.shiftRight_add]
  rw [h]
  exact Finset.card_image_le

theorem grouping_bounds (s : Finset E) (key : E → K) (clock : E → ℕ) (j : ℕ) :
    (s.image key).card ≤ (bins s key clock j).card ∧
    (bins s key clock j).card ≤ (bins s key clock 0).card := by
  constructor
  · have h : s.image key = (bins s key clock j).image Prod.fst := by
      simp [bins,Finset.image_image,Function.comp_def]
    rw [h]
    exact Finset.card_image_le
  · simpa using coarsen s key clock 0 j

end

/-- Common nonnegative scale (the replay uses 2^768 for squares).
The maximum includes all first rows in the allowed depth, even rows
later excluded by the fuel or parameter gate. Equality rejects. -/
theorem max_screen {s : Finset ℕ} {bound : ℕ → ℕ} {sq : ℕ}
    (eligible : ℕ → Prop) [DecidablePred eligible] :
    (if sq < s.sup bound then s.filter (fun i => eligible i ∧ sq < bound i) else ∅) =
      s.filter (fun i => eligible i ∧ sq < bound i) := by
  split
  · rfl
  · rename_i h
    ext i
    simp only [Finset.notMem_empty,Finset.mem_filter,false_iff]
    exact fun ⟨hi,_,hs⟩ => h (hs.trans_le (Finset.le_sup (f := bound) hi))

/-- A strict saving must pay for all four independent differences.
Signed terms permit an optimization to move work between phases. -/
theorem phase_margin (p q price a b la lb wa wb : ℤ) :
    price*q+b+lb+wb < price*p+a+la+wa ↔
    (b-a)+(lb-la)+(wb-wa) < price*(p-q) := by
  rw [mul_sub]
  omega

/-- Even zero-cost optional tests cannot beat a specified target if
the retained PT and mandatory work alone exhaust it. -/
theorem mandatory_floor {p price base kept extra target : ℕ}
    (h : target*base ≤ 10000*work price p kept) :
    target*base ≤ 10000*work price p (kept+extra) := by
  exact h.trans (Nat.mul_le_mul_left _ (Nat.add_le_add_left (Nat.le_add_right _ _) _))

/-- Sensitivity scenarios in ten-thousandths of an instruction.
The profile fraction is applied to sectors, separately from issue
counts. Wait and dependency prices represent exposed work only. -/
def exposed (inst sectors deps missBp waitPrice testPrice : ℕ) :=
  10000*(inst+testPrice*deps) + missBp*waitPrice*sectors

theorem screening_margin (before after cost saved per : ℕ) (h : after ≤ before) :
    per*after+cost < per*before+saved ↔ cost < saved+per*(before-after) := by
  exact recovery (price := per) (a := saved) (b := cost) h

end FractalSharkProofs.ReferenceOrbit.LAv3.SIMT
