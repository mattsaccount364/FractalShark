module
public import FractalSharkProofs.ReferenceOrbit.GPU.Research.Opportunities
public import FractalSharkProofs.ReferenceOrbit.GPU.Research.Attribution
import Mathlib.Tactic.GCongr
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-! Reconstruction kernels for alternatives to a complete linear NTT.
A certificate can select the cheap value only if the uncertainty fits
inside one signed cell. Replayed outputs must use the original operands. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.GPU.Research.Recovery
open Products FusedCarry Spectral ParallelCarry

-- Fold all coefficients above N, including more than one alias per bin.
-- The repair may be computed recursively or by direct tail diagonals.
def folded (sign : ℤ) : List ℤ → ℤ
  | [] => 0
  | x::xs => x + sign * folded sign xs

theorem repairMany (sign x : ℤ) (tail : List ℤ) :
    folded sign (x::tail) - sign*folded sign tail = x := by simp [folded]

-- Two length-N transforms separate the lower and upper halves. The
-- equations below avoid a division by two in a ring of even order.
theorem complementary (x y : ℤ) :
    ((x+y)+(x-y))/2 = x ∧ ((x+y)-(x-y))/2 = y := by omega

theorem wrapped (a b : List ℤ) (n k : ℕ) :
    let cyc := word (convolution a b) k + word (convolution a b) (k+n)
    cyc - upper a b (k+n) = word (convolution a b) k := by
  dsimp only
  rw [upper_eq,add_sub_cancel_right]

-- Tensor tiles gather the reversed column. Zero padding is represented
-- by word beyond the operand. The affine weight is fixed for each dot.
def dot (a b : List ℤ) (k : ℕ) := diagonal a b k

theorem tensor (a b : List ℤ) (n : ℕ) (fit : (convolution a b).length = n) :
    (List.range n).map (dot a b) = convolution a b := by
  apply List.ext_getElem
  · simp [fit]
  intro i _ hi
  simp [dot,diagonal_eq,word,List.getElem?_eq_getElem hi]

-- Unique matrix lane and residual within a 16x8x32 primitive. A row
-- and column identify the destination bin. Partial tiles are masked.
theorem tile (i j k : ℕ) :
    (i/16*16+i%16,j/8*8+j%8,k/32*32+k%32) = (i,j,k) ∧
    (i%16*8+j%8)*32+k%32 < 4096 := by
  constructor
  · apply Prod.ext
    · simp only; omega
    · apply Prod.ext <;> simp only <;> omega
  · omega

theorem signedDot (xs : List ℤ) (small : ∀ x ∈ xs, |x| ≤ 128*128)
    (count : xs.length ≤ 131071) : |xs.sum| < 2^31 := by
  have aux : |xs.sum| ≤ (xs.length : ℤ)*(128*128) := by
    clear count
    induction xs with
    | nil => simp
    | cons x xs ih =>
      have h := small x (by simp)
      have t := ih fun a ha => small a (by simp [ha])
      rw [List.sum_cons,List.length_cons,Int.natCast_succ]
      exact (abs_add_le _ _).trans (by omega)
  omega

-- Toom-3 evaluation/interpolation. No division of rounded numbers.
def eval3 (a b c t : ℤ) := a + b*t + c*t*t

theorem toom (a b c d e f : ℤ) :
    let p := fun t => eval3 a b c t * eval3 d e f t
    let h := c*f
    let even := (p 1+p (-1))/2-p 0-h
    let odd := (p 1-p (-1))/2
    let third := (p 2-p 0-4*even-16*h-2*odd)/6
    (odd-third, even, third) = (a*e+b*d, a*f+b*e+c*d, b*f+c*e) := by
  dsimp [eval3]
  rw [show (a+b*1+c*1*1)*(d+e*1+f*1*1) - (a+b*(-1)+c*(-1)*(-1))*(d+e*(-1)+f*(-1)*(-1)) =
      2*(a*e+b*d+b*f+c*e) by ring,
    show (a+b*1+c*1*1)*(d+e*1+f*1*1) + (a+b*(-1)+c*(-1)*(-1))*(d+e*(-1)+f*(-1)*(-1)) =
      2*(a*d+a*f+b*e+c*d+c*f) by ring]
  simp only [Int.mul_ediv_cancel_left _ (by decide : (2:ℤ) ≠ 0)]
  apply Prod.ext
  · simp only
    ring_nf
    omega
  · apply Prod.ext <;> simp only <;> ring_nf; omega

/-- A signed high product including both cross terms. An exact linear
term moves the cell without increasing its radius. -/
theorem head (a b r u v t : ℤ) (R : ℤ) (hr : 0 ≤ r)
    (hu : |u| ≤ R) (hv : |v| ≤ R) :
    |(a*r+u)*(b*r+v)+t-(a*b*r^2+t)| ≤ (|a|+|b|)*r*R+R^2 := by
  have pos := (abs_nonneg _).trans hu
  rw [show (a*r+u)*(b*r+v)+t-(a*b*r^2+t) = (a*r*v+b*r*u)+u*v by ring,
    show (|a|+|b|)*r*R+R^2 = |a| *r*R+|b| *r*R+R*R by ring]
  refine (abs_add_le _ _).trans (add_le_add ((abs_add_le _ _).trans ?_) ?_)
  · simp only [abs_mul,abs_of_nonneg hr]
    gcongr
  · rw [abs_mul]; gcongr

theorem complexRadius (x y a b c p q : ℤ)
    (hx : |x-a| ≤ p) (hy : |y-b| ≤ q) :
    |(x-y+c)-(a-b+c)| ≤ p+q ∧ |(2*(x+y)+c)-(2*(a+b)+c)| ≤ 2*(p+q) := by
  rw [abs_le] at hx hy
  simp only [abs_le]
  omega

-- Each newly computed diagonal shrinks both ends of the interval.
-- Stops at the first certified quotient, including signed truncation.
def stage (lo hi unit : ℤ) :=
  if lo.tdiv unit = hi.tdiv unit then some (lo.tdiv unit) else none

def progressive (unit exact : ℤ) : List (ℤ × ℤ) → ℤ
  | [] => exact.tdiv unit
  | (a,b)::rest =>
    match stage a b unit with
    | some x => x
    | none => progressive unit exact rest

theorem progressive_exact (unit x : ℤ) (hu : 0 < unit) (l : List (ℤ × ℤ))
    (ok : ∀ p ∈ l, p.1 ≤ x ∧ x ≤ p.2) :
    progressive unit x l = x.tdiv unit := by
  induction l with
  | nil => rfl
  | cons p rest ih =>
    obtain ⟨a,b⟩ := p
    have h := ok (a,b) (by simp)
    dsimp only at h
    rw [progressive,stage]
    by_cases same : a.tdiv unit = b.tdiv unit
    · rw [ite_eq_left same]
      have ha := Int.tdiv_le_tdiv hu h.1
      have hb := Int.tdiv_le_tdiv hu h.2
      change a.tdiv unit = _
      omega
    · rw [ite_eq_right same]
      exact ih (fun p hp => ok p (List.mem_cons_of_mem _ hp))

-- Butterfly bound with one combined implementation residual. This can
-- include two rounded products and a sum or an FMA-specific bound.
theorem butterfly (a b w A B W out : ℂ) (M E T R : ℝ)
    (size : ‖B‖ ≤ M) (unit : ‖W‖ ≤ 1)
    (ea : ‖a-A‖ ≤ E) (eb : ‖b-B‖ ≤ E) (tw : ‖w-W‖ ≤ T)
    (rnd : ‖out-(a+w*b)‖ ≤ R) :
    ‖out-(A+W*B)‖ ≤ (2+T)*E+T*M+R := by
  have h : ‖w‖ ≤ 1+T := by
    have k := norm_add_le (w-W) W
    rw [sub_add_cancel] at k
    linarith
  have t := (norm_nonneg _).trans tw
  have u : ‖w*(b-B)‖ ≤ (1+T)*E := by rw [norm_mul]; gcongr
  have v : ‖(w-W)*B‖ ≤ T*M := by rw [norm_mul]; gcongr
  rw [show out-(A+W*B) = out-(a+w*b)+(a-A)+(w*(b-B)+(w-W)*B) by ring]
  exact (norm_add_le _ _).trans (add_le_add
    ((norm_add_le _ _).trans (add_le_add rnd ea))
    ((norm_add_le _ _).trans (add_le_add u v)) |>.trans (by linarith))

theorem pointwise (a b A B out : ℂ) (M E R : ℝ)
    (x : ‖A‖ ≤ M) (y : ‖B‖ ≤ M) (ea : ‖a-A‖ ≤ E) (eb : ‖b-B‖ ≤ E)
    (rounding : ‖out-a*b‖ ≤ R) :
    ‖out-A*B‖ ≤ 2*M*E+E^2+R := by
  have hE := (norm_nonneg _).trans ea
  have hM := (norm_nonneg _).trans x
  have bnd : ‖a‖ ≤ M+E := by
    have h := norm_add_le (a-A) A
    rw [sub_add_cancel] at h
    linarith
  have h : ‖a*(b-B)‖ ≤ (M+E)*E := by rw [norm_mul]; gcongr
  have k : ‖(a-A)*B‖ ≤ E*M := by rw [norm_mul]; gcongr
  rw [show out-A*B = out-a*b+(a*(b-B)+(a-A)*B) by ring]
  exact (norm_add_le _ _).trans ((add_le_add rounding
    ((norm_add_le _ _).trans (add_le_add h k))).trans (by linarith))

-- A modulus can disambiguate a radius larger than half an integer.
-- An inconclusive interval must be replayed, never accepted statistically.
theorem modular (x y m : ℤ) (same : x%m = y%m) (near : |x-y| < m) : x=y := by
  have dvd : m ∣ x-y := Int.dvd_of_emod_eq_zero (by rw [Int.sub_emod,same,sub_self,Int.zero_emod])
  by_contra ne
  have d : m ∣ |x-y| := by
    rcases le_total 0 (x-y) with h|h
    · rwa [abs_of_nonneg h]
    · rw [abs_of_nonpos h]; exact dvd.neg_right
  exact (not_le.mpr near) (Int.le_of_dvd (abs_pos.mpr (sub_ne_zero.mpr ne)) d)

end FractalSharkProofs.ReferenceOrbit.GPU.Research.Recovery
