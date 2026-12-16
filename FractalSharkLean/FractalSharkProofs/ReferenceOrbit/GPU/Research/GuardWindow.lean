module

public import FractalSharkProofs.ReferenceOrbit.GPU.Research.NativeWord
import Mathlib.Tactic.Ring

/-! A single carry pass for a signed lower endpoint. The maximum
positive displacement is specified as a power of two. Only the leading
discarded bits decide acceptance. Uncertain cells always request repair. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.GPU.Research.GuardWindow
open NativeWord

-- A common positive quotient at the candidate exponent fixes both
-- the binade and the normalized significand. A power-of-two transition
-- changes the quotient, even if the next binade has the same leading bits.
theorem cell {n x bits d : ℕ} (nz : 0 < n) (width : 0 < bits)
    (drop : n.log2+1 = d+bits) (same : x/2^d = n/2^d) :
    0 < x ∧ x.log2 = n.log2 ∧ shift bits (x.log2+1) x = shift bits (n.log2+1) n := by
  have pos : 0 < 2^d := by positivity
  have lo : 2^n.log2 ≤ x := by
    have lower : 2^(bits-1) ≤ n / 2^d := by
      rw [Nat.le_div_iff_mul_le pos,← pow_add,show bits-1+d = n.log2 by omega]
      exact Nat.log2_self_le nz.ne'
    rw [← same,Nat.le_div_iff_mul_le pos,← pow_add,show bits-1+d = n.log2 by omega] at lower
    exact lower
  have hi : x < 2^(n.log2+1) := by
    rw [drop,add_comm d bits,pow_add,← Nat.div_lt_iff_lt_mul pos,same,Nat.div_lt_iff_lt_mul pos,
      ← pow_add,add_comm bits d,← drop]
    exact Nat.lt_log2_self
  have xp : 0 < x := lt_of_lt_of_le (by positivity) lo
  have eq : x.log2 = n.log2 := by
    have a := (Nat.le_log2 xp.ne').mpr lo
    have b : ¬ n.log2+1 ≤ x.log2 := fun h => (not_le.mpr hi) ((Nat.le_log2 xp.ne').mp h)
    omega
  refine ⟨xp,eq,?_⟩
  rw [eq,drop,shift_eq,shift_eq,pow_add,Nat.mul_div_mul_right _ _ (by positivity),
    Nat.mul_div_mul_right _ _ (by positivity),same]

-- The bucket has size 2^(d-q), at least the maximum uncertainty.
-- q never exceeds the number of bits made available by the implementation.
def digit (n d q : ℕ) := n % 2^d / 2^(d-q)

theorem extraction {d q : ℕ} (fit : q ≤ d) (n : ℕ) :
    digit n d q = (n >>> (d-q)) % 2^q := by
  rw [digit,Nat.shiftRight_eq_div_pow,← Nat.mod_mul_right_div_self,
    ← pow_add,Nat.sub_add_cancel fit]

def clear (limit bits z : ℕ) (x : ℤ) : Bool :=
  let n := x.natAbs
  let d := n.log2+1-bits
  let q := min limit (d-z)
  0 < bits && x != 0 && 0 < q &&
    (if x < 0 then 0 < digit n d q else digit n d q + 1 < 2^q)

theorem room {n d q : ℕ} (fit : q ≤ d) :
    (0 < digit n d q → 2^(d-q) ≤ n % 2^d) ∧
    (digit n d q + 1 < 2^q → n % 2^d + 2^(d-q) < 2^d) := by
  have pos : 0 < 2^(d-q) := by positivity
  constructor
  · intro h
    have t := (Nat.le_div_iff_mul_le pos).mp (show 1 ≤ n % 2^d / 2^(d-q) from h)
    simpa using t
  · intro h
    have bound := Nat.lt_mul_div_succ (n % 2^d) pos
    have endpt := Nat.mul_le_mul_left (2^(d-q)) h
    rw [← pow_add,Nat.sub_add_cancel fit] at endpt
    change 2^(d-q)*(digit n d q+1+1) ≤ 2^d at endpt
    rw [Nat.mul_add _ _ 1,Nat.mul_one] at endpt
    unfold digit at endpt
    omega

-- lo is already carried. A negative lower endpoint moves toward zero
-- as error is added. For a positive endpoint the dangerous edge is above.
theorem accepts {limit bits z : ℕ} {lo y : ℤ} (e : ℤ)
    (test : clear limit bits z lo = true) (a : lo ≤ y) (b : y ≤ lo+2^z) :
    pack bits e lo = pack bits e y := by
  let n := lo.natAbs
  let d := n.log2+1-bits
  let q := min limit (d-z)
  simp only [clear,Bool.and_eq_true,decide_eq_true_eq,bne_iff_ne] at test
  obtain ⟨⟨⟨hb,nz⟩,hq⟩,sides⟩ := test
  change 0 < q at hq
  have fq : q ≤ d-z := min_le_right _ _
  have de : n.log2+1 = d+bits := by unfold d at *; omega
  have width : 2^z ≤ (2^(d-q):ℕ) := Nat.pow_le_pow_right (by decide) (by omega)
  have limits := room (show q ≤ d by omega) (n := n)
  have nz' : 0 < n := Int.natAbs_pos.mpr nz
  have div := Nat.div_add_mod n (2^d)
  have mult : 2^d ≤ 2^d*(n/2^d) := by
    have le : 2^d ≤ n := (Nat.pow_le_pow_right (by decide) (show d ≤ n.log2 by omega)).trans
      (Nat.log2_self_le nz'.ne')
    simpa using Nat.mul_le_mul_left (2^d) (Nat.div_pos le (by positivity))
  have conv : (2:ℤ)^z = (↑((2:ℕ)^z) : ℤ) := by norm_cast
  rw [conv] at b
  have info : (lo < 0 ↔ y < 0) ∧ 2^d*(n/2^d) ≤ y.natAbs ∧
      y.natAbs < 2^d*(n/2^d)+2^d := by
    have bound := Nat.mod_lt n (show 0 < 2^d by positivity)
    have h : n = lo.natAbs := rfl
    have p : 0 < 2^d := by positivity
    by_cases neg : lo < 0
    · rw [ite_eq_left neg,decide_eq_true_eq] at sides
      have := limits.1 sides
      omega
    · rw [ite_eq_right neg,decide_eq_true_eq] at sides
      have := limits.2 sides
      omega
  have eq : y.natAbs / 2^d = n / 2^d := by
    apply Nat.div_eq_of_lt_le
    · rw [mul_comm]; exact info.2.1
    · rw [Nat.succ_mul,mul_comm]; exact info.2.2
  obtain ⟨hp,log,mag⟩ := cell nz' hb de eq
  have sg : decide (lo < 0) = decide (y < 0) := by simp [info.1]
  simp only [pack,ite_eq_right nz,ite_eq_right (show y ≠ 0 by omega),sg]
  rw [mag,log]

end FractalSharkProofs.ReferenceOrbit.GPU.Research.GuardWindow
