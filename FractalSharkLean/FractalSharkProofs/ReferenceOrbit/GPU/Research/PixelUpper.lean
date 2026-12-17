module
public import FractalSharkProofs.ReferenceOrbit.GPU.Research.PixelBlocks
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Positivity

/-! The CPU witness keeps its center in MPIR and its outward radius
in a 30-bit unsigned mantissa. Use exact integers to justify the
round-up, normalization, alignment, product and comparison operations. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.GPU.Research.PixelUpper

def up (n k : ℕ) :=
  if 64 ≤ k then if n = 0 then 0 else 1
  else n/2^k + if n%2^k = 0 then 0 else 1

/-- A sticky bit replaces an unrepresentable right shift. The result
is the least upper integer in units of the new exponent. -/
theorem upper {n : ℕ} (fit : n < 2^64) (k : ℕ) :
    n ≤ up n k * 2^k ∧ up n k * 2^k < n+2^k := by
  unfold up
  by_cases big : 64 ≤ k
  · have h : n < 2^k := fit.trans_le (Nat.pow_le_pow_right (by decide) big)
    rw [ite_eq_left big]
    split <;> simp only [zero_mul,one_mul] <;> omega
  · rw [ite_eq_right big]
    have h := Nat.div_add_mod n (2^k)
    rw [mul_comm] at h
    have r := Nat.mod_lt n (show 0 < 2^k by positivity)
    split <;> rw [add_mul] <;> simp only [zero_mul,one_mul] <;> omega

theorem least {n : ℕ} (fit : n < 2^64) (k q : ℕ) : up n k ≤ q ↔ n ≤ q * 2^k := by
  have e := upper fit k
  constructor
  · exact fun h => e.1.trans (Nat.mul_le_mul_right _ h)
  · intro h
    by_contra! hi
    have le := Nat.mul_le_mul_right (2^k) (show q+1 ≤ up n k from hi)
    rw [add_mul, one_mul] at le
    omega

structure U where
  h : ℕ
  e : ℤ

def val (a : U) : ℚ := a.h * 2^a.e
def valid (a : U) := a.h = 0 ∨ 2^29 ≤ a.h ∧ a.h < 2^30
def bump (n : ℕ) (e : ℤ) : U :=
  if n = 2^30 then ⟨2^29,e+1⟩ else ⟨n,e⟩

def pack (n : ℕ) (e : ℤ) : U :=
  if n = 0 then ⟨0,0⟩
  else if n.log2 < 30 then ⟨n*2^(29-n.log2),e-↑(29-n.log2)⟩
  else bump (up n (n.log2-29)) (e+↑(n.log2-29))

theorem carry (n : ℕ) (e : ℤ) (lo : 2^29 ≤ n) (hi : n ≤ 2^30) :
    valid (bump n e) ∧ val (bump n e) = n * (2:ℚ)^e := by
  unfold bump
  split
  · subst n
    norm_num [valid,val,zpow_add₀]
    ring
  · exact ⟨Or.inr ⟨lo,show n < 2^30 by omega⟩,rfl⟩

theorem shifted (n k : ℕ) (e : ℤ) :
    (n*2^k:ℕ) * (2:ℚ)^e = (n:ℚ)*2^(e+(k:ℤ)) := by
  rw [zpow_add₀ (by norm_num : (2:ℚ) ≠ 0),zpow_natCast]
  push_cast
  ring

theorem normalize {n : ℕ} (fit : n < 2^64) (e : ℤ) :
    valid (pack n e) ∧ (n:ℚ)*2^e ≤ val (pack n e) := by
  unfold pack
  split
  next zero => simp [val,valid,zero]
  next nz =>
    have lower := (Nat.le_log2 nz).mp (Nat.le_refl n.log2)
    have higher := (Nat.log2_lt nz).mp (Nat.lt_succ_self n.log2)
    split
    next small =>
      have l := Nat.mul_le_mul_right (2^(29-n.log2)) lower
      have h := Nat.mul_lt_mul_of_pos_right higher (show 0 < 2^(29-n.log2) by positivity)
      rw [← pow_add, show n.log2+(29-n.log2) = 29 by omega] at l
      rw [← pow_add, show n.log2+1+(29-n.log2) = 30 by omega] at h
      refine ⟨Or.inr ⟨l,h⟩,le_of_eq ?_⟩
      simp only [val,shifted,sub_add_cancel]
    next large =>
      let k := n.log2-29
      have eq : n.log2 = 29+k := by unfold k; omega
      have hn : n < 2^30*2^k := by
        rw [← pow_add,show 30+k = n.log2+1 by omega]
        exact higher
      have l : 2^29 ≤ up n k := by
        apply Nat.le_of_mul_le_mul_right _ (by positivity : 0 < 2^k)
        rw [← pow_add,← eq]
        exact lower.trans (upper fit k).1
      obtain ⟨ok,exactValue⟩ := carry (up n k) (e+k) l ((least fit _ _).mpr hn.le)
      refine ⟨ok,?_⟩
      change (n:ℚ)*2^e ≤ val (bump (up n k) (e+k))
      rw [exactValue,← shifted]
      exact mul_le_mul_of_nonneg_right (by exact_mod_cast (upper fit k).1) (by positivity)

theorem head {a : U} (ha : valid a) : a.h < 2^30 := by unfold valid at ha; omega

theorem multiply (a b : U) (ha : valid a) (hb : valid b) :
    let p := pack (a.h*b.h) (a.e+b.e)
    valid p ∧ val a * val b ≤ val p := by
  have fits : a.h*b.h < 2^64 := by
    have := Nat.mul_lt_mul_of_lt_of_lt (head ha) (head hb)
    omega
  have bound := normalize fits (a.e+b.e)
  refine ⟨bound.1, le_trans (le_of_eq ?_) bound.2⟩
  simp only [val,Nat.cast_mul,zpow_add₀ (by norm_num : (2:ℚ) ≠ 0)]
  ring

theorem add (a b : U) (ha : valid a) (hb : valid b) (order : b.e ≤ a.e) :
    let s := pack (a.h+up b.h (a.e-b.e).toNat) a.e
    valid s ∧ val a + val b ≤ val s := by
  let k := (a.e-b.e).toNat
  have fit : b.h < 2^64 := by have := head hb; omega
  have le : up b.h k ≤ b.h := (least fit k _).mpr (Nat.le_mul_of_pos_right _ (by positivity))
  have room : a.h+up b.h k < 2^64 := by have ax := head ha; have bx := head hb; omega
  have h : (b.h:ℚ)*2^b.e ≤ (up b.h k:ℚ)*2^a.e := by
    have eq : b.e+(k:ℤ) = a.e := by unfold k; omega
    have r := shifted (up b.h k) k b.e
    rw [eq] at r
    rw [← r]
    exact mul_le_mul_of_nonneg_right (by exact_mod_cast (upper fit k).1) (by positivity)
  have sum := normalize room a.e
  refine ⟨sum.1,le_trans ?_ sum.2⟩
  rw [Nat.cast_add,add_mul]
  exact add_le_add le_rfl h

theorem order {a b : U} (ha : valid a) (hb : valid b) (pos : b.h ≠ 0) (less : a.e < b.e) :
    val a < val b := by
  have lo : 2^29 ≤ b.h := (hb.resolve_left pos).1
  have hi : (a.h:ℚ) < b.h * 2 := by
    have l : a.h < b.h*2 := by have := head ha; omega
    exact_mod_cast l
  have gap := zpow_le_zpow_right₀ (by norm_num : (1:ℚ) ≤ 2)
    (show a.e+1 ≤ b.e from less)
  rw [zpow_add₀ (by norm_num : (2:ℚ) ≠ 0),zpow_one,mul_comm] at gap
  unfold val
  apply (mul_lt_mul_of_pos_right hi (by positivity : (0:ℚ) < 2^a.e)).trans_le
  rw [mul_assoc]
  exact mul_le_mul_of_nonneg_left gap (by positivity)

theorem compare (a b : U) (ha : valid a) (hb : valid b) :
    val a ≤ val b ↔ a.h = 0 ∨ b.h ≠ 0 ∧ (a.e < b.e ∨ a.e = b.e ∧ a.h ≤ b.h) := by
  by_cases x : a.h = 0
  · simp [val,x]; positivity
  by_cases y : b.h = 0
  · have h : 0 < val a := mul_pos (by exact_mod_cast Nat.pos_of_ne_zero x) (by positivity)
    simp [x,show val b = 0 by simp [val,y],y,h.not_ge]
  rcases lt_trichotomy a.e b.e with l|e|r
  · simp [x,y,l,(order ha hb y l).le]
  · simp [val,x,y,e,mul_le_mul_iff_left₀ (by positivity : (0:ℚ) < 2^b.e)]
  · simp [x,y,ne_of_gt r,r.not_gt,(order hb ha x r).not_ge]

/-- Norm keeps 28 leading magnitude bits per axis and adds one when
bits were removed. Account for this possible carry before squaring. -/
def leading (x k : ℕ) := x/2^k + if k = 0 then 0 else 1

theorem axis {x k : ℕ} (bound : x < 2^28*2^k) :
    x ≤ leading x k * 2^k ∧ leading x k ≤ 2^28 := by
  have pos : 0 < 2^k := by positivity
  have h := (Nat.div_lt_iff_lt_mul pos).mpr bound
  unfold leading
  split
  next zero => simp [zero] at *; omega
  next =>
    rw [add_mul,one_mul]
    have r := Nat.mod_lt x pos
    have a := Nat.div_add_mod x (2^k)
    rw [mul_comm] at a
    omega

theorem square {x y k : ℕ} (hx : x < 2^28*2^k) (hy : y < 2^28*2^k) :
    leading x k ^2+leading y k ^2 ≤ 2^57 := by
  have a := Nat.pow_le_pow_left (axis hx).2 2
  have b := Nat.pow_le_pow_left (axis hy).2 2
  omega

/-- The final integer comparison, not the accuracy of the sqrt guess,
licenses this bound. The candidate and the test must fit in 64 bits. -/
theorem norm {x y k r : ℕ} (hx : x < 2^28*2^k) (hy : y < 2^28*2^k)
    (test : leading x k ^2+leading y k ^2 ≤ r^2) (size : r ≤ 2^30) :
    x^2+y^2 ≤ (r*2^k)^2 ∧ r^2 < 2^64 := by
  have a := Nat.pow_le_pow_left (axis hx).1 2
  have b := Nat.pow_le_pow_left (axis hy).1 2
  have s := Nat.pow_le_pow_left size 2
  have u := Nat.mul_le_mul_right ((2^k)^2) test
  rw [add_mul] at u
  rw [mul_pow] at a b ⊢
  omega

/-- A strict test on squared values in any common positive unit.
Equality cannot certify escape. -/
theorem outside {m radius scale : ℝ} (hm : 0 ≤ m) (hr : 0 ≤ radius)
    (hs : 0 < scale) :
    ((16+radius)*scale)^2 < (m*scale)^2 ↔ 16+radius < m := by
  constructor
  · intro h
    by_contra! le
    exact (not_lt.mpr (pow_le_pow_left₀ (by positivity) (mul_le_mul_of_nonneg_right le hs.le) 2)) h
  · intro h
    exact pow_lt_pow_left₀ (mul_lt_mul_of_pos_right h hs) (by positivity) (by decide)

end FractalSharkProofs.ReferenceOrbit.GPU.Research.PixelUpper
