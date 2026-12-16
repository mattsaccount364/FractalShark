module

public import Mathlib.Data.Rat.Floor
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring

/-! A saved center and height can change the input to a renderer even
at the same zoom tier. These tests separate geometry, binary64 bin
selection and table decisions. They do not model the CUDA trajectory. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.LAv3.Viewport

structure Box where
  x : ℚ
  y : ℚ
  radius : ℚ
  deriving DecidableEq

-- The normalized raster coordinate t runs from -1 to just below 1 for
-- x and from 1 toward -1 for y, with t = 0 at the center pixel.
def axis (c r t : ℚ) := c + t*r

theorem movement (a b r s t : ℚ) (h : |t| ≤ 1) :
    |axis a r t - axis b s t| ≤ |a-b|+|r-s| := by
  rw [axis,axis,show a+t*r-(b+t*s) = a-b+t*(r-s) by ring]
  refine (abs_add_le _ _).trans (add_le_add (le_refl _) ?_)
  rw [abs_mul]
  exact (mul_le_mul_of_nonneg_right h (abs_nonneg _)).trans (by simp)

def location (box : Box) (u v : ℚ) :=
  (axis box.x box.radius u,axis box.y box.radius v)

theorem identity (a b : Box) :
    location a 0 0 = location b 0 0 ∧ location a (-1) 1 = location b (-1) 1 ↔ a = b := by
  constructor
  · intro h
    cases a
    cases b
    simp only [location,axis,Prod.mk.injEq] at h
    simp only [Box.mk.injEq]
    exact ⟨by linarith,by linarith,by linarith⟩
  · rintro rfl
    exact ⟨rfl,rfl⟩

-- In one positive binade MPIR truncation is a floor on multiples of
-- the last-bit quantum q. A prefix ending exactly on a grid boundary
-- has zero tolerance to a perturbation toward the previous bin.
def bin (q x : ℚ) := ⌊x/q⌋

theorem bin_iff {q : ℚ} (pos : 0 < q) (x : ℚ) (n : ℤ) :
    bin q x = n ↔ n*q ≤ x ∧ x < (n+1 : ℚ)*q := by
  rw [bin,Int.floor_eq_iff,le_div_iff₀ pos,div_lt_iff₀ pos]

theorem unstable {q e : ℚ} (pos : 0 < q) (small : 0 < e) (fit : e ≤ q) (n : ℤ) :
    bin q (n*q) = n ∧ bin q (n*q-e) = n-1 := by
  rw [bin_iff pos,bin_iff pos]
  push_cast
  exact ⟨⟨le_rfl,by linarith⟩,by linarith,by linarith⟩

theorem stable {q x r : ℚ} (pos : 0 < q) (err : 0 ≤ r) (n : ℤ) :
    (∀ y, |y-x| ≤ r → bin q y = n) ↔ n*q ≤ x-r ∧ x+r < (n+1 : ℚ)*q := by
  constructor
  · intro all
    have l := (bin_iff pos _ n).mp (all (x-r) (by rw [abs_le]; constructor <;> linarith))
    have h := (bin_iff pos _ n).mp (all (x+r) (by rw [abs_le]; constructor <;> linarith))
    exact ⟨l.1,h.2⟩
  · intro h y e
    rw [abs_le] at e
    rw [bin_iff pos]
    constructor <;> linarith

-- Exact rational zoom inversion alone leaves the saved radius intact.
theorem inversion {r : ℚ} (h : 0 < r) : 2 / (2 / r) = r := by
  field_simp

-- Parse the exact source decimals once for both the trajectory and
-- saved-file studies. No native rendering code is linked into the reader.
def preset (id : Nat) : IO (Array ℚ) := do
  let raw ← IO.FS.readFile "../HpSharkFloatLib/FractalViewPresets.cpp"
  let [_,a] := raw.splitOn s!"case {id}:" | throw (IO.userError "preset start")
  let [sectionText,_] := a.splitOn s!"case {id+1}:" | throw (IO.userError "preset end")
  let mut vals := #[]
  for part in (sectionText.splitOn "HighPrecision{").drop 1 do
    let value := ((part.splitOn "}").headD "").toList.filter
      (fun ch => !ch.isWhitespace && ch != '"')
    let [left,right] := (String.ofList value).splitOn "." | throw (IO.userError "decimal")
    let some n := (left ++ right).toInt? | throw (IO.userError "digits")
    vals := vals.push ((n:ℚ)/10^right.length)
  if vals.size != 4 || vals[0]! ≥ vals[2]! || vals[1]! ≥ vals[3]! then
    throw (IO.userError "preset layout")
  return vals

end FractalSharkProofs.ReferenceOrbit.LAv3.Viewport
