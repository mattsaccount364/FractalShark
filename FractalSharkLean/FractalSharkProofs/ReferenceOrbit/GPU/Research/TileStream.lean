module

public import FractalSharkProofs.ReferenceOrbit.GPU.Research.WideCarry
import Mathlib.Tactic.Ring
import Mathlib.Tactic.LinearCombination

/-! Realize a triangular high product as sums of 32-bit digit products.
Every retained rectangle contributes the same little-endian columns as
its long multiplication. The construction has no wide product in the
recursion that enumerates retained digit pairs. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.GPU.Research.TileStream
open FusedCarry HeadTiles

-- A row mask can skip a prefix of the right factor. Terms above the
-- mask height remain exact by distributivity and Euclidean division.
theorem high_add (b k : ℕ) (x y t : ℤ) :
    head b k x (y+t*block b k) = head b k x y + x*t*block b k := by
  cases k with
  | zero => simp only [head]; ring
  | succ k =>
    have step : block b (k+1) = 2^b*block b k := by
      unfold block
      rw [Nat.mul_succ b (k+1),pow_add,mul_comm]
    have nz : block b k ≠ 0 := by unfold block; positivity
    rw [head,head,step,← mul_assoc t,Int.add_mul_ediv_right _ _ nz,Int.add_mul_emod_self_right]
    ring

theorem strip (b k : ℕ) (x y : ℤ) :
    head b (k+1) x y =
      x%2^b*(y/block b k)*block b k + head b k (x/2^b) y*2^b := by
  have rem := high_add b k (x/2^b) (y%block b k) (y/block b k)
  rw [mul_comm (y/block b k),Int.emod_add_mul_ediv] at rem
  rw [head,rem]
  linear_combination -(y/block b k)*block b k*(Int.emod_add_mul_ediv x (2^b))

def digits : ℕ → ℤ → List ℤ
  | 0,_ => []
  | n+1,x => x%base :: digits n (x/base)

theorem expand {n : ℕ} {x : ℤ} (low : 0 ≤ x) (fit : x < base^n) : value (digits n x) = x := by
  induction n generalizing x with
  | zero => rw [pow_zero] at fit; simp [digits,value,show x = 0 by omega]
  | succ n ih =>
    rw [digits,value,ih (Int.ediv_nonneg low (by decide))
      ((Int.ediv_lt_iff_lt_mul (by decide : 0 < base)).mpr (by rwa [pow_succ] at fit)),
      Int.emod_add_mul_ediv]

def school : List ℤ → List ℤ → List ℤ
  | [],_ => []
  | x::xs,ys => addLimbs (ys.map (x*·)) (0 :: school xs ys)

theorem scale (x : ℤ) (ys : List ℤ) : value (ys.map (x*·)) = x*value ys := by
  induction ys with
  | nil => simp [value]
  | cons y ys ih => simp only [List.map_cons,value,ih]; ring

theorem rectangle (xs ys : List ℤ) : value (school xs ys) = value xs*value ys := by
  induction xs with
  | nil => simp [school,value]
  | cons x xs ih => rw [school,value_add,scale,value,value,ih]; ring

-- k is in tiles. m,n,w are word counts. The highest unmasked
-- rectangle is applied to the remaining left factor only once.
def columns (w n : ℕ) : ℕ → ℕ → ℤ → ℤ → List ℤ
  | 0,m,x,y => school (digits m x) (digits n y)
  | k+1,m,x,y =>
    let cut := (k+1)*w
    let row := school (digits w (x%base^w)) (digits (n-cut) (y/base^cut))
    addLimbs (List.replicate cut 0 ++ row)
      (List.replicate w 0 ++ columns w n k (m-w) (x/base^w) y)

theorem split {m w : ℕ} {x : ℤ} (a : w ≤ m) (fit : x < base^m) :
    x/base^w < base^(m-w) := by
  rw [Int.ediv_lt_iff_lt_mul (by apply Int.pow_pos; decide),← pow_add,Nat.sub_add_cancel a]
  exact fit

theorem realizes {m n k w : ℕ} {x y : ℤ} (a : k*w ≤ m) (b : k*w ≤ n)
    (xl : 0 ≤ x) (yl : 0 ≤ y) (xf : x < base^m) (yf : y < base^n) :
    value (columns w n k m x y) = head (32*w) k x y := by
  induction k generalizing m x with
  | zero => rw [columns,rectangle,expand xl xf,expand yl yf,head]
  | succ k ih =>
    have p : 0 < base^w := Int.pow_pos (by decide)
    have r : 0 < base^((k+1)*w) := Int.pow_pos (by decide)
    have cut : base^((k+1)*w) = block (32*w) k := by
      rw [show base = 2^32 by decide,← pow_mul,block,Nat.mul_comm (k+1),Nat.mul_assoc]
    have eq : base^w = 2^(32*w) := by rw [show base = 2^32 by decide,← pow_mul]
    have sm := a
    have sn := b
    rw [Nat.succ_mul] at sm sn
    have h := ih (m := m-w) (x := x/base^w) (by omega) (by omega)
      (Int.ediv_nonneg xl p.le) (split (by omega) xf)
    simp only [columns,value_add,value_shift,rectangle,
      expand (Int.emod_nonneg x p.ne') (Int.emod_lt_of_pos x p),
      expand (Int.ediv_nonneg yl r.le) (split b yf),h]
    rw [cut,eq,strip]
    ring

def terms (w n : ℕ) : ℕ → ℕ → ℕ
  | 0,m => m*n
  | k+1,m => w*(n-(k+1)*w) + terms w n k (m-w)

theorem tally {w m n k : ℕ} (a : k*w ≤ m) (b : k*w ≤ n) :
    terms w n k m = products m n w k := by
  have h : terms w n k m + omitted w k = m*n := by
    induction k generalizing m with
    | zero => simp [terms,omitted]
    | succ k ih =>
      have aa := a
      have bb := b
      rw [Nat.succ_mul] at aa bb
      have s := ih (m := m-w) (by omega) (by omega)
      have d := Nat.sub_add_cancel b
      have e := Nat.sub_add_cancel (show w ≤ m by omega)
      rw [terms,omitted]
      linear_combination (norm := ring) s + w*d + n*e
  exact Nat.add_right_cancel (h.trans (count m n w k a b).symm)

-- Per-column bounds also hold for every prefix of a schoolbook
-- rectangle. Omitting a rectangle replaces all its terms by zero.
def bounded (xs : List ℤ) (a : ℤ) := ∀ x ∈ xs, |x| ≤ a

theorem add {xs ys : List ℤ} {a b : ℤ}
    (pa : 0 ≤ a) (pb : 0 ≤ b) (left : bounded xs a) (right : bounded ys b) :
    bounded (addLimbs xs ys) (a+b) := by
  induction xs generalizing ys with
  | nil => exact fun y h => (right y h).trans (by omega)
  | cons x xs ih =>
    cases ys with
    | nil => exact fun y h => (left y h).trans (by omega)
    | cons y ys =>
      obtain ⟨hx,tx⟩ := List.forall_mem_cons.mp left
      obtain ⟨hy,ty⟩ := List.forall_mem_cons.mp right
      rw [addLimbs]
      exact List.forall_mem_cons.mpr ⟨(abs_add_le ..).trans (add_le_add hx hy),ih tx ty⟩

theorem pad {xs : List ℤ} {a : ℤ} (n : ℕ) (pa : 0 ≤ a) (ok : bounded xs a) :
    bounded (List.replicate n 0 ++ xs) a := by
  intro x h
  rcases List.mem_append.mp h with l | r
  · have eq := (List.mem_replicate.mp l).2
    simpa [eq] using pa
  · exact ok x r

theorem digit_bound (n : ℕ) (x : ℤ) : bounded (digits n x) (base-1) := by
  induction n generalizing x with
  | zero => simp [digits,bounded]
  | succ n ih =>
    rw [digits]
    refine List.forall_mem_cons.mpr ⟨?_,ih _⟩
    rw [abs_le]
    unfold base
    omega

theorem sum_bound {ys : List ℤ} (b : bounded ys (base-1)) (m : ℕ) (x : ℤ) :
    bounded (school (digits m x) ys) ((m:ℤ)*(base-1)^2) := by
  induction m generalizing x with
  | zero => simp [digits,school,bounded]
  | succ m ih =>
    have h := (List.forall_mem_cons.mp (show bounded (x%base::digits m (x/base)) (base-1) from
      digit_bound (m+1) x)).1
    simp only [digits,school,Nat.cast_add,Nat.cast_one,add_mul,one_mul]
    rw [add_comm (_ * _ : ℤ) ((base-1)^2)]
    refine add (by positivity) (by positivity) ?_ (pad 1 (by positivity) (ih _))
    intro y hy
    obtain ⟨z,hz,rfl⟩ := List.mem_map.mp hy
    rw [abs_mul,pow_two]
    exact mul_le_mul h (b _ hz) (abs_nonneg _) (by decide)

theorem peak {w k m : ℕ} (a : k*w ≤ m) (n : ℕ) (x y : ℤ) :
    bounded (columns w n k m x y) ((m:ℤ)*(base-1)^2) := by
  induction k generalizing m x with
  | zero => exact sum_bound (digit_bound n y) _ _
  | succ k ih =>
    rw [Nat.succ_mul] at a
    have tail := ih (m := m-w) (by omega) (x/base^w)
    have lim : (m:ℤ)*(base-1)^2 = (w:ℤ)*(base-1)^2+↑(m-w : ℕ)*(base-1)^2 := by
      rw [← add_mul,← Nat.cast_add,Nat.add_sub_of_le (by omega)]
    rw [columns,lim]
    refine add (by positivity) (by positivity)
      (pad _ (by positivity) (sum_bound (digit_bound _ _) _ _)) (pad _ (by positivity) tail)

-- The same retained rectangle stream is exact when either operand
-- has a zero low region, so the singleton branch needs no wider work.
theorem zero_right (b k : ℕ) (x : ℤ) : head b k x 0 = 0 := by
  induction k generalizing x with
  | zero => simp [head]
  | succ k ih => simp [head,ih]

theorem zero_tail (b k : ℕ) (x y : ℤ)
    (align : x%block b k = 0 ∨ y%block b k = 0) : head b k x y = x*y := by
  rcases align with l | r
  · induction k generalizing x with
    | zero => rfl
    | succ k ih =>
      have u : block b (k+1) = 2^b*block b k := by
        unfold block
        rw [Nat.mul_succ b (k+1),pow_add,mul_comm]
      have fit := Int.emod_add_mul_ediv x (block b (k+1))
      rw [l,zero_add,u, mul_assoc] at fit
      rw [← fit,strip,Int.mul_emod_right,Int.mul_ediv_cancel_left _ (by positivity),
          ih _ (Int.mul_emod_right ..)]
      ring
  · have h := high_add b k x 0 (y/block b k)
    have e : y/block b k*block b k = y := by
      rw [mul_comm]
      simpa only [r,zero_add] using Int.emod_add_mul_ediv y (block b k)
    rw [zero_add,e,zero_right,zero_add,mul_assoc,e] at h
    exact h

end FractalSharkProofs.ReferenceOrbit.GPU.Research.TileStream
