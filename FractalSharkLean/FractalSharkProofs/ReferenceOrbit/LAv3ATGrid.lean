module

public import FractalSharkProofs.ReferenceOrbit.GPU.Research.DoubleFloat
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-! Lattices for the two roundings in MattDblflt(double). The power at x
is the spacing selected by DirectPrecision.Format before rounding. The
geometry also applies to the gradual-underflow grid. Range checks are
separate so the last rounding can explicitly reject a carry to infinity. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.ATGrid
open DirectPrecision

def bin (f : Format) (x : ℚ) := max f.emin (Int.log 2 |x|)
def index (f : Format) (x : ℚ) := bin f x - f.mantissaBits + 1
def Grid (i : ℤ) (x : ℚ) : Prop := ∃ k : ℤ, x = k * pow2 i
def Word (f : Format) (x : ℚ) : Prop := Grid (index f x) x

variable {f : Format} {x y : ℚ} {i j : ℤ}

theorem grid_zero (i : ℤ) : Grid i 0 := ⟨0,by simp⟩

theorem Grid.finer (g : Grid i x) (h : j ≤ i) : Grid j x := by
  obtain ⟨k,rfl⟩ := g
  refine ⟨k * 2^(i-j).toNat,?_⟩
  have e : (2:ℚ)^(i-j).toNat = pow2 (i-j) := by
    rw [pow2,← zpow_natCast,Int.toNat_of_nonneg (by omega)]
  push_cast
  rw [e,mul_assoc,← pow2_add,sub_add_cancel]

theorem Grid.neg (g : Grid i x) : Grid i (-x) := by
  obtain ⟨k,rfl⟩ := g
  exact ⟨-k,by simp⟩

theorem Grid.sub (a : Grid i x) (b : Grid i y) : Grid i (x-y) := by
  obtain ⟨k,rfl⟩ := a
  obtain ⟨l,rfl⟩ := b
  exact ⟨k-l,by push_cast; ring⟩

theorem Grid.of_abs (g : Grid i |x|) : Grid i x := by
  rcases le_total 0 x with h|h
  · rwa [abs_of_nonneg h] at g
  · rw [abs_of_nonpos h] at g
    simpa using g.neg

theorem index_mono (f : Format) (nz : x ≠ 0) (h : |x| ≤ |y|) : index f x ≤ index f y := by
  have order := Int.log_mono_right (b := 2) (abs_pos.mpr nz) h
  unfold index bin
  omega

theorem smaller (g : Grid (index f y) x) (h : |x| ≤ |y|) : Word f x := by
  by_cases zero : x = 0
  · subst x; exact grid_zero _
  exact g.finer (index_mono f zero h)

theorem Word.neg (h : Word f x) : Word f (-x) := by
  unfold Word
  rw [show index f (-x) = index f x by simp [index,bin]]
  exact Grid.neg h

theorem fixed (w : Word f x) : f.round x = x := by
  by_cases zero : x = 0
  · simp [Format.round,zero]
  obtain ⟨k,g⟩ := w
  rw [Format.round,ite_eq_right zero]
  have pos : 0 < f.spacing x := pow2_pos _
  exact (nearestGrid_near k pos (by
    change |x - k * pow2 (index f x)| < _
    rw [← g,sub_self,abs_zero]
    exact half_pos pos)).trans g.symm

theorem lattice (f : Format) (x : ℚ) : Grid (index f x) (f.round x) := by
  rw [Format.round]
  split
  · exact grid_zero _
  · unfold nearestGrid
    dsimp only
    split
    · exact ⟨_,rfl⟩
    · exact ⟨⌊x / f.spacing x⌋ + 1,by push_cast; rfl⟩

theorem half (f : Format) (x : ℚ) :
    |f.round x-x| ≤ pow2 (index f x)/2 := by
  by_cases zero : x = 0
  · rw [Format.round,ite_eq_left zero,zero,sub_zero,abs_zero]
    exact (half_pos (pow2_pos _)).le
  rw [Format.round,ite_eq_right zero]
  exact nearestGrid_error _ (pow2_pos _)

theorem nearest_lattice (g : Grid (index f x) y) : |f.round x-x| ≤ |y-x| := by
  by_cases zero : x = 0
  · simp [zero,Format.round]
  by_contra! closer
  obtain ⟨k,h⟩ := g
  have near := closer.trans_le (half f x)
  rw [h,abs_sub_comm] at near
  rw [Format.round,ite_eq_right zero,show f.spacing x = pow2 (index f x) from rfl,
    nearestGrid_near k (pow2_pos _) near,← h] at closer
  exact lt_irrefl _ closer

theorem grid_power (h : i ≤ j) : Grid i (pow2 j) :=
  Grid.finer (i := j) ⟨1,by simp⟩ h

-- A candidate across the lower binade boundary need not be on the
-- current lattice. The boundary itself is on that lattice and is closer.
theorem nearest (p : 1 ≤ f.mantissaBits) (w : Word f y) :
    |f.round x-x| ≤ |y-x| := by
  by_cases zero : y = 0
  · subst y; exact nearest_lattice (grid_zero _)
  by_cases le : index f x ≤ index f y
  · exact nearest_lattice (Grid.finer w le)
  by_cases xz : x = 0
  · simp [xz,Format.round]
  have lt : Int.log 2 |y| < bin f x := by unfold index bin at *; omega
  have floor : bin f x = Int.log 2 |x| := by unfold index bin at *; omega
  have upper := (Int.lt_zpow_iff_log_lt (by decide : 1 < 2) (abs_pos.mpr zero)).mpr lt
  have lower : pow2 (bin f x) ≤ |x| := by
    rw [floor]
    exact Int.zpow_log_le_self (by decide) (abs_pos.mpr xz)
  have edge : Grid (index f x) (pow2 (bin f x)) := grid_power (by unfold index; omega)
  change |y| < pow2 (bin f x) at upper
  have far := abs_sub_abs_le_abs_sub x y
  rw [abs_sub_comm x y] at far
  rcases le_total 0 x with hx|hx
  · apply (nearest_lattice edge).trans
    rw [abs_of_nonneg hx] at lower far
    rw [abs_of_nonpos (sub_nonpos.mpr lower)]
    linarith
  · apply (nearest_lattice edge.neg).trans
    rw [abs_of_nonpos hx] at lower far
    rw [abs_of_nonneg (by linarith : 0 ≤ -pow2 (bin f x) - x)]
    linarith

-- If rounding crosses into the next binade, its result is the exact
-- shared endpoint. The same proof covers the top of the subnormal grid.
theorem word (f : Format) (p : 1 ≤ f.mantissaBits) (x : ℚ) : Word f (f.round x) := by
  by_cases zero : f.round x = 0
  · rw [zero]; exact grid_zero _
  by_cases le : index f (f.round x) ≤ index f x
  · exact (lattice f x).finer le
  let e := bin f x + 1
  have high : e ≤ Int.log 2 |f.round x| := by unfold e index bin at *; omega
  have low : |x| < pow2 e := by
    have lt : Int.log 2 |x| < e := by unfold e bin; omega
    by_cases zx : x = 0
    · simpa [zx] using pow2_pos e
    exact (Int.lt_zpow_iff_log_lt (by decide) (abs_pos.mpr zx)).mpr lt
  have top : pow2 e ≤ |f.round x| :=
    (Int.zpow_le_iff_le_log (by decide) (abs_pos.mpr zero)).mpr high
  have edge : Grid (index f x) (pow2 e) := grid_power (by unfold e index; omega)
  have far := abs_sub_abs_le_abs_sub (f.round x) x
  have eq : |f.round x| = pow2 e := by
    rcases le_total 0 x with hx|hx
    · have h := nearest_lattice edge
      rw [abs_of_nonneg hx] at low far
      rw [abs_of_nonneg (sub_nonneg.mpr low.le)] at h
      linarith
    · have h := nearest_lattice edge.neg
      rw [abs_of_nonpos hx] at low far
      rw [abs_of_nonpos (by linarith : -pow2 e - x ≤ 0)] at h
      linarith
  have he : index f (f.round x) ≤ e := by
    unfold index bin
    rw [eq,pow2,show Int.log 2 ((2:ℚ)^e) = e from Int.log_zpow (R := ℚ) (by decide : 1 < 2) e]
    unfold e bin
    omega
  apply Grid.of_abs
  rw [eq]
  exact grid_power he

end FractalSharkProofs.ReferenceOrbit.ATGrid
