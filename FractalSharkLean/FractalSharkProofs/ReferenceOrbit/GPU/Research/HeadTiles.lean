module

public import FractalSharkProofs.ReferenceOrbit.GPU.Research.NativeWord
public import FractalSharkProofs.ReferenceOrbit.GPU.Research.ReducedProduct
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.LinearCombination

/-! Arbitrary numbers of low tile diagonals can be omitted. This avoids
rounding the truncation depth down to a power of two at storage transitions.
Each omitted row contributes less than a single unit at the guard position.
The retained rectangles operate on magnitudes, then restore the sign. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.GPU.Research.HeadTiles
open ShortProduct (Interval)

def block (b k : ℕ) : ℤ := 2^(b*(k+1))

def head (b : ℕ) : ℕ → ℤ → ℤ → ℤ
  | 0, x, y => x*y
  | k+1, x, y =>
    let u := block b k
    (x*(y/u))*u + head b k (x/2^b) (y%u)*2^b

theorem carry (b k : ℕ) (x y : ℤ) :
    0 ≤ x*y-head b k x y ∧ x*y-head b k x y ≤ k*block b k := by
  induction k generalizing x y with
  | zero => simp [head]
  | succ k ih =>
    let u := block b k
    have ub : (0:ℤ) < 2^b := by positivity
    have up : 0 < u := by unfold u block; positivity
    have xp := Int.emod_nonneg x ub.ne'
    have yp := Int.emod_nonneg y up.ne'
    have low := mul_le_mul (Int.emod_lt_of_pos x ub).le (Int.emod_lt_of_pos y up).le yp ub.le
    have tail := ih (x/2^b) (y%u)
    have step : x*y-head b (k+1) x y =
        (x/2^b*(y%u)-head b k (x/2^b) (y%u))*2^b+x%2^b*(y%u) := by
      rw [head]
      have dec : x*y = x*(y%u+u*(y/u)) := by rw [Int.emod_add_mul_ediv]
      have dx := Int.emod_add_mul_ediv x (2^b)
      dsimp only [u] at *
      rw [dec]
      linear_combination -(y%block b k)*dx
    rw [step]
    refine ⟨add_nonneg (mul_nonneg tail.1 ub.le) (mul_nonneg xp yp),
      (add_le_add (mul_le_mul_of_nonneg_right tail.2 ub.le) low).trans_eq ?_⟩
    rw [show block b (k+1) = u*2^b by unfold u block; rw [Nat.mul_succ b (k+1),pow_add]]
    push_cast
    unfold u
    ring

-- A zero low region on either input makes the product exact. The
-- eager check is an OR reduction of the low tiles in the device model.
def band (b k : ℕ) (x y : ℤ) : Interval :=
  let u := block b k
  if x%u = 0 then
    let p := x/u*y*u
    ⟨p,p⟩
  else if y%u = 0 then
    let p := y/u*x*u
    ⟨p,p⟩
  else
    let h := head b k |x| |y|
    let upper := h+k*u
    if x < 0 ↔ y < 0 then ⟨h,upper⟩ else ⟨-upper,-h⟩

theorem fits (b k : ℕ) (x y : ℤ) : (band b k x y).has (x*y) := by
  have pos : 0 < block b k := by unfold block; positivity
  have h := carry b k |x| |y|
  rw [← abs_mul] at h
  simp only [band,Interval.has]
  split
  · rename_i dx
    rw [ShortProduct.aligned dx]
    exact ⟨le_rfl,le_rfl⟩
  split
  · rename_i dy
    rw [ShortProduct.aligned dy,mul_comm]
    exact ⟨le_rfl,le_rfl⟩
  split
  · rename_i same
    have hn : 0 ≤ x*y := by
      by_cases hx : x < 0
      · exact mul_nonneg_of_nonpos_of_nonpos hx.le (le_of_lt (same.mp hx))
      · exact mul_nonneg (le_of_not_gt hx) (le_of_not_gt (mt same.mpr hx))
    rw [abs_of_nonneg hn] at h
    constructor <;> dsimp only <;> omega
  · rename_i diff
    have hn : x*y ≤ 0 := by
      by_cases hx : x < 0
      · exact mul_nonpos_of_nonpos_of_nonneg hx.le (le_of_not_gt (fun hy => diff (iff_of_true hx hy)))
      · exact mul_nonpos_of_nonneg_of_nonpos (le_of_not_gt hx) (le_of_lt (by
          by_contra hy
          exact diff (iff_of_false hx hy)))
    rw [abs_of_nonpos hn] at h
    constructor <;> dsimp only <;> omega

-- k low tile diagonals contain 1 + ... + k tiles. w is the width
-- of a tile in 32-bit words, not the width of an entire input.
def omitted (w : ℕ) : ℕ → ℕ
  | 0 => 0
  | k+1 => omitted w k + (k+1)*w*w

theorem triangle (w k : ℕ) : 2*omitted w k = k*(k+1)*w*w := by
  induction k with
  | zero => simp [omitted]
  | succ k ih =>
    rw [omitted,mul_add,ih]
    ring

def products (m n w k : ℕ) := m*n - k*(k+1)*w*w/2

theorem count (m n w k : ℕ) (a : k*w ≤ m) (b : k*w ≤ n) :
    products m n w k + omitted w k = m*n := by
  have lim : omitted w k ≤ m*n := by
    have h : k*(k+1)*w*w ≤ 2*(k*w*(k*w)) := by
      cases k with
      | zero => simp
      | succ k => nlinarith [Nat.zero_le (k*(k+1)*w*w)]
    have := Nat.mul_le_mul a b
    rw [← triangle] at h
    omega
  rw [products,← triangle,Nat.mul_div_cancel_left _ (by decide),Nat.sub_add_cancel lim]

-- The signed carry into the first included limb lies in a closed
-- interval even for subtraction. Both endpoints must agree at publication.
theorem incoming {a : Interval} {x : ℤ} (h : a.has x) (bits : ℕ) :
    a.lo >>> bits ≤ x >>> bits ∧ x >>> bits ≤ a.hi >>> bits := by
  simp only [Int.shiftRight_eq_div_pow]
  exact ⟨Int.ediv_le_ediv (by positivity) h.1,
    Int.ediv_le_ediv (by positivity) h.2⟩

end FractalSharkProofs.ReferenceOrbit.GPU.Research.HeadTiles
