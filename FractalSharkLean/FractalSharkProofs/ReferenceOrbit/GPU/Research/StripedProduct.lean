module

public import FractalSharkProofs.ReferenceOrbit.GPU.Research.RedesignCost
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith

/-! A specific warp-striped realization for the direct alternative.
A team owns one diagonal of one product. It reduces signed accumulators
within a warp, then combines warp results in the same block. The quote
accounts for whole waves, the longest diagonal, and both reductions. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.GPU.Research.StripedProduct

def radix : ℤ := 2^32

structure Acc where
  lo : ℤ
  mid : ℤ
  high : ℤ
  deriving Inhabited

def Acc.value (a : Acc) := a.lo+radix*(a.mid+radix*a.high)

-- Euclidean carry for a negative addend propagates a borrow. A signed
-- high word together with two unsigned low words encodes a signed 96-bit sum.
def add (a : Acc) (x : ℤ) : Acc :=
  let lower := a.lo+x%radix
  let mid := a.mid+(x/radix)%radix+lower/radix
  ⟨lower%radix,mid%radix,a.high+(x/radix)/radix+mid/radix⟩

theorem add_eq (a : Acc) (x : ℤ) : (add a x).value = a.value + x := by
  let l := a.lo+x%radix
  let m := a.mid+(x/radix)%radix+l/radix
  have red (t : ℤ) : t%radix = t-radix*(t/radix) := by
    linarith only [Int.emod_add_mul_ediv t radix]
  change l%radix+radix*(m%radix+radix*(a.high+x/radix/radix+m/radix)) = a.value + x
  rw [red l,red m]
  unfold m l Acc.value
  rw [red x,red (x/radix)]
  ring

def valid (a : Acc) :=
  0 ≤ a.lo ∧ a.lo < radix ∧ 0 ≤ a.mid ∧ a.mid < radix ∧
  -(2^31) ≤ a.high ∧ a.high < 2^31

theorem safe {a : Acc} {x : ℤ} (fit : |a.value+x| < 2^95) : valid (add a x) := by
  rw [← add_eq,abs_lt] at fit
  have low : 0 ≤ (add a x).lo ∧ (add a x).lo < radix :=
    ⟨Int.emod_nonneg _ (by decide : radix ≠ 0),Int.emod_lt_of_pos _ (by decide : 0 < radix)⟩
  have mid : 0 ≤ (add a x).mid ∧ (add a x).mid < radix :=
    ⟨Int.emod_nonneg _ (by decide : radix ≠ 0),Int.emod_lt_of_pos _ (by decide : 0 < radix)⟩
  unfold Acc.value at fit
  unfold valid
  norm_num [radix] at low mid fit ⊢
  omega

-- At most four weighted products per term for the two derivative
-- channels. Include a carry and an affine term in the guard allowance.
-- The proof also applies to any subset accumulated by a lane or a subtree.
theorem headroom {m : ℕ} {dot carry affine : ℤ} (limbs : m ≤ 2^20)
    (d : |dot| ≤ 4*(m:ℤ)*(radix-1)^2)
    (c : |carry| ≤ 4*(m:ℤ)*(radix-1)) (a : |affine| ≤ radix) :
    |dot+carry+affine| < 2^95 := by
  refine (abs_add_le _ _).trans_lt ?_
  refine (add_le_add ((abs_add_le _ _).trans (add_le_add d c)) a).trans_lt ?_
  norm_num [radix] at *
  omega

-- Each term has one owner and one visit round, independently of the
-- padding or the length of the preceding diagonal.
theorem stripe {n w i : ℕ} (hw : 0 < w) (hi : i < n) :
    i%w < w ∧ i/w < rounds n w ∧ i%w+w*(i/w) = i ∧
    ∀ lane j, lane < w → lane+w*j = i → lane = i%w ∧ j = i/w := by
  have fit := (rounds_le hw).mp (le_refl (rounds n w))
  refine ⟨Nat.mod_lt i hw,(Nat.div_lt_iff_lt_mul hw).mpr (hi.trans_le fit),Nat.mod_add_div _ _,?_⟩
  intro lane j below h
  subst i
  rw [Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt below, Nat.add_mul_div_left _ _ hw,
    Nat.div_eq_of_lt below,zero_add]
  exact ⟨rfl,rfl⟩

-- Worst-case issue waves. A team handles 32*warps terms per round.
-- Teams are kept within a block. The global term bound includes idle
-- slots at both ends, and charges five shuffles per accumulator word.
def waves (blocks threads warps columns : ℕ) :=
  rounds columns (blocks*(threads/(32*warps)))

def striped (p : RedesignCost.Prices) (blocks threads warps columns n passes : ℕ) :=
  let wave := waves blocks threads warps columns
  let terms := rounds n (32*warps)
  let tree := 3*(5+warps.log2)
  wave*(terms*p.mul+(passes*terms+tree)*p.visit) + 4*p.join

theorem coverage {blocks threads warps columns n : ℕ}
    (team : 0 < warps) (grid : 0 < blocks*(threads/(32*warps))) :
    columns*n ≤ waves blocks threads warps columns * (blocks*(threads/(32*warps))) *
      (rounds n (32*warps) * (32*warps)) :=
  Nat.mul_le_mul ((rounds_le grid).mp le_rfl)
    ((rounds_le (by omega : 0 < 32*warps)).mp le_rfl)

-- Calibrate directly against the current implementation. If the new
-- non-join time is A/D times the *entire* measured non-join remainder,
-- this is the exact five-percent break-even inequality. No primitive
-- throughput or transition from stall samples to elapsed time is needed.
def transferable (paid oldJoins newJoins sync : ℕ) :=
  if oldJoins*sync < paid then
    CompletionCosts.ceiling (95*paid*10) (1000*newJoins*sync) (paid-oldJoins*sync)
  else none

theorem transfer {paid oldJoins newJoins sync top : ℕ}
    (h : transferable paid oldJoins newJoins sync = some top) (ratio : ℕ) :
    1000*newJoins*sync + (paid-oldJoins*sync)*ratio ≤ 950*paid ↔ ratio ≤ top := by
  unfold transferable at h
  split at h
  · rw [show 950*paid = 95*paid*10 by ring]
    exact CompletionCosts.quoted h ratio
  · contradiction

end FractalSharkProofs.ReferenceOrbit.GPU.Research.StripedProduct
