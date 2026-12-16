module

public import Mathlib.Data.ZMod.Basic
import Mathlib.Tactic.Linarith

/-! Combine a coarse enclosure with a residue. For a high product, the
desired output can be known even when the integer product is ambiguous.
The extremal representatives below decide exactly when that is possible
from this information. All shifts are signed arithmetic shifts. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.GPU.Research.BoundedLift

def first (lo residue q : ℤ) := lo + (residue-lo)%q
def last (hi residue q : ℤ) := -first (-hi) (-residue) q

theorem first_spec {lo r q x : ℤ} (pos : 0 < q) (h : lo ≤ x) (mod : x ≡ r [ZMOD q]) :
    lo ≤ first lo r q ∧ first lo r q ≤ x ∧ first lo r q ≡ r [ZMOD q] := by
  have bound := Int.emod_nonneg (r-lo) pos.ne'
  have small := Int.emod_lt_of_pos (r-lo) pos
  have same : first lo r q ≡ r [ZMOD q] := by
    simpa [first] using (Int.ModEq.refl lo (n := q)).add (Int.mod_modEq (r-lo) q)
  have limits : lo ≤ first lo r q ∧ first lo r q < lo+q := by unfold first; omega
  refine ⟨limits.1,?_,same⟩
  by_contra bad
  have d := Int.modEq_iff_dvd.mp (mod.trans same.symm)
  have upper := Int.le_of_dvd (by omega : 0 < first lo r q-x) d
  omega

def fits (lo hi r q x : ℤ) := lo ≤ x ∧ x ≤ hi ∧ x ≡ r [ZMOD q]

theorem extremes {lo hi r q x : ℤ} (pos : 0 < q) (data : fits lo hi r q x) :
    fits lo hi r q (first lo r q) ∧ fits lo hi r q (last hi r q) ∧
    first lo r q ≤ x ∧ x ≤ last hi r q := by
  obtain ⟨hl,hh,hm⟩ := data
  obtain ⟨a,b,c⟩ := first_spec pos hl hm
  obtain ⟨d,e,f⟩ := first_spec pos (neg_le_neg hh) hm.neg
  unfold last
  exact ⟨⟨a,b.trans hh,c⟩,⟨by omega,by omega,by simpa using f.neg⟩,b,by omega⟩

def recover (lo hi residue q unit : ℤ) : Option ℤ :=
  let a := first lo residue q
  let b := last hi residue q
  if 0 < q ∧ 0 < unit ∧ a ≤ b ∧ a/unit = b/unit then some (a/unit) else none

theorem exact_iff {lo hi r q x unit y : ℤ} (pos : 0 < q) (hu : 0 < unit)
    (data : fits lo hi r q x) :
    recover lo hi r q unit = some y ↔ ∀ t, fits lo hi r q t → t/unit = y := by
  obtain ⟨a,b,lt,gt⟩ := extremes pos data
  simp only [recover]
  constructor
  · intro h
    split at h
    · rename_i good
      cases h
      intro t ht
      obtain ⟨_,_,u,v⟩ := extremes pos ht
      exact le_antisymm ((Int.ediv_le_ediv hu v).trans good.2.2.2.ge)
        (Int.ediv_le_ediv hu u)
    · contradiction
  · intro h
    rw [ite_eq_left (show 0 < q ∧ 0 < unit ∧ first lo r q ≤ last hi r q ∧
          first lo r q/unit = last hi r q/unit from
          ⟨pos,hu,lt.trans gt,(h _ a).trans (h _ b).symm⟩), h _ a]

-- For full coefficients it suffices that the interval width be *strictly*
-- smaller than the modulus. Equality has counterexamples even around zero.
theorem unique {lo hi r q x : ℤ} (tight : hi-lo < q) (data : fits lo hi r q x) :
    first lo r q = x := by
  obtain ⟨hl,hh,mod⟩ := data
  have rem : (r-lo)%q = (x-lo)%q := mod.symm.sub (Int.ModEq.refl lo)
  rw [first,rem,Int.emod_eq_of_lt (by omega) (by omega)]
  omega

def centered {q : ℕ} (error : ℤ) (v : ZMod q) := first (-error) v.val q

theorem signed {q : ℕ} [NeZero q] {x error : ℤ} (hx : |x| ≤ error) (cap : 2*error < q) :
    centered error (↑x : ZMod q) = x := by
  obtain ⟨a,b⟩ := abs_le.mp hx
  refine unique (hi := error) (by omega) ⟨a,b,?_⟩
  rw [ZMod.val_intCast]
  exact (Int.mod_modEq x q).symm

theorem boundary : recover (-8) 8 8 16 1 = none ∧
    recover (-15) (-1) 1 4 16 = some (-1) ∧ recover (-15) 1 1 4 16 = none := by decide

end FractalSharkProofs.ReferenceOrbit.GPU.Research.BoundedLift
