module

public import FractalSharkProofs.ReferenceOrbit.LAv3ATGrid
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-! A nearest tail is optimal among arbitrary sums of two words. This
comparison allows overlap, cancellation, different signs and a different
leading word. The sharp bound uses the binade of the *source*, even
when rounding the head carries into the next one. -/

@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.ATGrid
open DirectPrecision GPU.Research.DoubleFloat

variable {f : Format} {x u v : ℚ}

theorem zero_bound (f : Format) (x : ℚ) : |f.round x-x| ≤ |x| := by
  simpa using nearest_lattice (f := f) (x := x) (grid_zero _)

theorem Word.on_grid (w : Word f u) (nz : x ≠ 0) (h : |x| ≤ |u|) :
    Grid (index f x) u := Grid.finer w (index_mono f nz h)

-- A smaller addend can do no better than taking that magnitude with
-- the sign of the residual. Both signs are available in the format.
theorem short (p : 1 ≤ f.mantissaBits) (w : Word f u) (h : |u| ≤ |x|) :
    |f.round x - x| ≤ |x|-|u| := by
  have wa : Word f |u| := by
    rcases le_total 0 u with h|h
    · rwa [abs_of_nonneg h]
    · rw [abs_of_nonpos h]; exact w.neg
  rcases le_total 0 x with pos|neg
  · rw [abs_of_nonneg pos] at h ⊢
    have e := nearest (x := x) p wa
    rwa [abs_of_nonpos (sub_nonpos.mpr h),neg_sub] at e
  · rw [abs_of_nonpos neg] at h ⊢
    have e := nearest (x := x) p wa.neg
    rw [abs_of_nonneg (by linarith : 0 ≤ -|u|-x)] at e
    linarith

theorem small_addend (p : 1 ≤ f.mantissaBits) (a : Word f u) (b : Word f v)
    (h : |u| ≤ |x-f.round x|) :
    |f.round (x-f.round x) - (x-f.round x)| ≤ |u+v-x| := by
  apply (short p a h).trans
  have e := nearest (x := x) p b
  have t := abs_add_le (u+v-x) (-u)
  rw [show u+v-x + -u = v-x by ring,abs_neg] at t
  rw [abs_sub_comm x (f.round x)]
  linarith

theorem optimal (p : 1 ≤ f.mantissaBits) (a : Word f u) (b : Word f v) :
    |f.round x + f.round (x-f.round x) - x| ≤ |u+v-x| := by
  rw [show f.round x + f.round (x-f.round x) - x =
    f.round (x-f.round x) - (x-f.round x) by ring]
  by_cases hu : |u| ≤ |x-f.round x|
  · exact small_addend p a b hu
  by_cases hv : |v| ≤ |x-f.round x|
  · rw [add_comm u v]; exact small_addend p b a hv
  by_cases nz : x-f.round x = 0
  · rw [nz]; simp [Format.round]
  have g := a.on_grid nz (le_of_not_ge hu)
  have j := b.on_grid nz (le_of_not_ge hv)
  have k := (lattice f x).finer (index_mono f nz (by
    rw [abs_sub_comm]; exact zero_bound f x))
  have e := nearest_lattice ((g.sub j.neg).sub k)
  rwa [show u - -v - f.round x - (x-f.round x) = u+v-x by ring] at e

theorem shift (i : ℤ) : pow2 i/2 = pow2 (i-1) := by
  rw [sub_eq_add_neg,pow2_add]
  norm_num [pow2,div_eq_mul_inv]

theorem single_index (x : ℚ) : index single x = bin single x - 23 := by
  unfold index
  rw [show (single.mantissaBits : ℤ) = 24 by rfl]
  omega

theorem single_half (x : ℚ) :
    |single.round x-x| ≤ pow2 (bin single x - 24) := by
  have h := half single x
  rwa [single_index,shift,show bin single x - 23 - 1 = bin single x - 24 by omega] at h

def radius (x : ℚ) := pow2 (max (-150) (bin single x - 49))

-- The residual can hit the upper endpoint exactly. Using half of
-- the spacing *at* that endpoint would lose one bit unnecessarily.
theorem sharp (x : ℚ) :
    |single.round x + single.round (x-single.round x) - x| ≤ radius x := by
  let r := x - single.round x
  let k := bin single x - 24
  rw [show single.round x + single.round (x-single.round x) - x =
    single.round r - r by unfold r; ring]
  have h : |r| ≤ pow2 k := by
    rw [show |r| = |single.round x-x| from abs_sub_comm ..]
    exact single_half x
  by_cases nz : r = 0
  · rw [nz,Format.round,ite_eq_left rfl,sub_zero,abs_zero]
    exact (pow2_pos _).le
  have lo : single.emin = -126 := by rfl
  by_cases edge : |r| = pow2 k ∧ -149 ≤ k
  · have low : index single r ≤ k := by
      rw [single_index,bin,lo,edge.1,pow2,
        show Int.log 2 ((2:ℚ)^k) = k from Int.log_zpow (R := ℚ) (by decide : 1 < 2) k]
      omega
    have w : Word single r := Grid.of_abs (by rw [edge.1]; exact grid_power low)
    rw [fixed w,sub_self,abs_zero]
    exact (pow2_pos _).le
  have upper : Int.log 2 |r| < max (-125) k := by
    have ht : |r| < pow2 (max (-125) k) := by
      rcases lt_or_ge k (-125) with hl|hl
      · rw [max_eq_left hl.le]
        exact h.trans_lt (zpow_lt_zpow_right₀ (by norm_num : (1:ℚ)<2) hl)
      · rw [max_eq_right hl]
        exact lt_of_le_of_ne h (fun e => edge ⟨e,by omega⟩)
    exact (Int.lt_zpow_iff_log_lt (by decide : 1 < 2) (abs_pos.mpr nz)).mp ht
  apply (single_half r).trans
  apply zpow_le_zpow_right₀ (by norm_num : (1:ℚ)≤2)
  rw [bin,lo]
  unfold k at upper
  omega

theorem eight (x : ℚ) (h : -101 ≤ Int.log 2 |x|) :
    radius x = 8 * double.spacing x := by
  have h1 : single.emin = -126 := by rfl
  have h2 : double.emin = -1022 := by rfl
  have h3 : (double.mantissaBits : ℤ) = 53 := by rfl
  unfold radius bin Format.spacing
  rw [h1,h2,h3,show max (-150) (max (-126) (Int.log 2 |x|)-49) =
    3+(max (-1022) (Int.log 2 |x|)-53+1) by omega,pow2_add]
  rw [show pow2 3 = 8 by decide +kernel]

end FractalSharkProofs.ReferenceOrbit.ATGrid
