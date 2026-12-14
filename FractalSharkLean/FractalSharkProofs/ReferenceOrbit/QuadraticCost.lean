module
public import FractalSharkProofs.ReferenceOrbit.LAv3Online
public import FractalSharkProofs.ReferenceOrbit.QuadraticDynamics
import Mathlib.Tactic.Linarith

/-! Counterfactuals for native CPU captures. No instruction count is
asserted of any compiled kernel. The grids and tile sets are distinct. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.LAv3.NativeCost
open Construction

theorem cycles_iff (t : CycleLedger) (warps fixed price probe : ℕ) :
    t.after warps fixed price probe < t.before fixed price ↔
    price*t.retained + 2*warps + probe*t.comparisons + 8*t.checkpoints + 80*t.hitWarps <
      price*t.original := by
  unfold CycleLedger.before CycleLedger.after
  omega

/-- AA1, 512 warps per grid. Even at a low return price and a high
probe price the four longer-running panels earn back the other fees. -/
theorem long_grids (price probe fixed : ℕ) (hp : 32 ≤ price) (ht : probe ≤ 24) :
    ∀ t ∈ ([⟨592427,72798,61151,67,32⟩,⟨593577,95923,82753,83,32⟩,
            ⟨2751297,259511,128861,446,25⟩,⟨2555399,1294047,1161517,537,23⟩] :
              List CycleLedger),
      t.after 512 fixed price probe < t.before fixed price := by
  intro t h
  rw [cycles_iff]
  simp only [List.mem_cons,List.not_mem_nil,or_false] at h
  rcases h with rfl|rfl|rfl|rfl <;> dsimp <;> omega

/-- AA1 View 5 has individual repeat hits but a different lane can
dominate the residual. Both grids lose for every nonnegative price. -/
theorem short_grids (price probe fixed : ℕ) :
    ∀ t ∈ ([⟨2467,2472,76,2,2⟩,⟨2676,2681,76,2,2⟩] : List CycleLedger),
      t.before fixed price < t.after 512 fixed price probe := by
  intro t h
  simp only [List.mem_cons,List.not_mem_nil,or_false] at h
  rcases h with rfl|rfl <;> unfold CycleLedger.before CycleLedger.after <;> dsimp <;> omega

/-- When the traversal and transform coincide, their prices cancel.
Keep the differing workspace and scalar rounds. The remaining charges
are explicit so the statement can also be used for unequal sector counts. -/
def paired (fixed pt ws deliveries ops other : ℕ) :=
  fixed + 10000*(SIMT.ptPrice*pt + 11*ws + deliveries*ops) + other

theorem paired_iff (fixed pt ws saved fewer deliveries ops oldFee newFee : ℕ) :
    paired fixed pt ws deliveries ops newFee <
      paired fixed (pt+saved) (ws+fewer) deliveries 0 oldFee ↔
    10000*deliveries*ops+newFee < 10000*(SIMT.ptPrice*saved+11*fewer)+oldFee := by
  unfold paired
  constructor <;> intro h <;> linarith

/-- At the widened gates on the HDR32 View 5 holdout both approaches
deliver 229 groups. With equal other charges, 193 is the largest integral
affordable correction price. The model's central full price is 240. -/
theorem view5_limit (fixed fee ops : ℕ) :
    paired fixed 11429 584 229 ops fee < paired fixed 11607 635 229 0 fee ↔ ops ≤ 193 := by
  unfold paired SIMT.ptPrice
  omega

/-- On the View 14 HDR32 primary panel, one saved scalar round and one
workspace do not pay for even one extra slot on each of 1264 deliveries. -/
theorem view14_limit (fixed oldFee newFee ops : ℕ) (h : oldFee ≤ newFee) (ho : 0 < ops) :
    paired fixed 789 383 1264 0 oldFee < paired fixed 788 382 1264 ops newFee := by
  unfold paired SIMT.ptPrice
  omega

end FractalSharkProofs.ReferenceOrbit.LAv3.NativeCost
