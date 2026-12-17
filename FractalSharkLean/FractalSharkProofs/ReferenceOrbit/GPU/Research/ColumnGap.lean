module

public import FractalSharkProofs.ReferenceOrbit.GPU.Research.ColumnScan
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith

/-! Separate exponents do not require retaining an unbounded string of
zero columns. A high group can be separated from a low group only if a
complete output and space for a possible borrow fit in the gap. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.GPU.Research.ColumnGap
open NativeWord

/-- The discarded suffix does not change a normalized prefix if the
quotient still contains a full output word. The lengths are in bits. -/
theorem leading {n q d width : ℕ} (eq : n / 2^d = q) (big : 2^width ≤ q) :
    n.log2 = d+q.log2 ∧
    shift width (n.log2+1) n = shift width (q.log2+1) q := by
  have p : 0 < 2^d := by positivity
  have pos : 0 < q := lt_of_lt_of_le (by positivity) big
  have wide := (Nat.le_log2 pos.ne').mpr big
  have lo : 2^(d+q.log2) ≤ n := by
    rw [Nat.add_comm,pow_add,← Nat.le_div_iff_mul_le p,eq]
    exact Nat.log2_self_le pos.ne'
  have hi : n < 2^(d+q.log2+1) := by
    rw [Nat.add_assoc,Nat.add_comm d,pow_add,← Nat.div_lt_iff_lt_mul p,eq]
    exact Nat.lt_log2_self
  have nz : n ≠ 0 := (lt_of_lt_of_le (by positivity) lo).ne'
  have l := (Nat.le_log2 nz).mpr lo
  have u : ¬ d+q.log2+1 ≤ n.log2 := fun h => (not_le.mpr hi) ((Nat.le_log2 nz).mp h)
  have log : n.log2 = d+q.log2 := by omega
  refine ⟨log,?_⟩
  rw [log,shift,ite_eq_right (by omega),shift,ite_eq_right (by omega),Nat.shiftRight_eq_div_pow,
    Nat.shiftRight_eq_div_pow,show d+q.log2+1-width = d+(q.log2+1-width) by omega,
    pow_add,← Nat.div_div_eq_div_mul,eq]

def join (h l : ℤ) (k d : ℕ) := h*2^k*2^d+l

theorem divide {h l : ℤ} {k d : ℕ} (pos : 0 < h) (gap : |l| < 2^d) :
    0 < join h l k d ∧
    join h l k d / 2^d = h*2^k - (if l < 0 then 1 else 0) := by
  have a : 1 ≤ h*2^k := mul_pos pos (by positivity)
  have b : 0 < (2:ℤ)^d := by positivity
  have c := mul_le_mul_of_nonneg_right a b.le
  have limits := abs_lt.mp gap
  unfold join
  refine ⟨by linarith,?_⟩
  rw [add_comm,Int.add_mul_ediv_right _ _ b.ne']
  by_cases neg : l < 0
  · have negOne : l / 2^d = -1 := by
      have z := Int.ediv_eq_zero_of_lt (show 0 ≤ l+2^d by linarith)
        (show l+2^d < 2^d by linarith)
      rw [Int.add_ediv_of_dvd_right (dvd_refl ((2:ℤ)^d)),Int.ediv_self b.ne'] at z
      omega
    rw [negOne,ite_eq_left neg]
    omega
  · rw [Int.ediv_eq_zero_of_lt (not_lt.mp neg) limits.2,ite_eq_right neg]
    omega

def quotient (h l : ℤ) (k : ℕ) :=
  |h| * 2^k - (if (if h < 0 then -l else l) < 0 then (1:ℤ) else 0)

theorem sign_and_prefix {h l : ℤ} {d : ℕ} (k : ℕ) (nz : h ≠ 0) (gap : |l| < 2^d) :
    join h l k d ≠ 0 ∧ (join h l k d < 0 ↔ h < 0) ∧
    |join h l k d|/2^d = quotient h l k := by
  by_cases neg : h < 0
  · have eq : join (-h) (-l) k d = -join h l k d := by unfold join; ring
    obtain ⟨p,q⟩ := divide (k := k) (neg_pos.mpr neg) (show |-l| < 2^d by rwa [abs_neg])
    rw [eq] at p q
    refine ⟨by omega,by omega,?_⟩
    rw [abs_of_neg (by omega : join h l k d < 0),q,quotient,abs_of_neg neg,ite_eq_left neg]
  · obtain ⟨p,q⟩ := divide (k := k) (show 0 < h by omega) gap
    refine ⟨p.ne',by omega,?_⟩
    rw [abs_of_pos p,q,quotient,abs_of_nonneg (not_lt.mp neg),ite_eq_right neg]

theorem enough {h : ℤ} (l : ℤ) {k width : ℕ} (nz : h ≠ 0) (room : width < k) :
    2^width ≤ quotient h l k := by
  have a := pow_le_pow_right₀ (by norm_num : (1:ℤ) ≤ 2) (show width+1 ≤ k by omega)
  rw [pow_succ] at a
  have b := mul_le_mul_of_nonneg_right (show 1 ≤ |h| from Int.one_le_abs nz) (by positivity : 0 ≤ (2:ℤ)^k)
  unfold quotient
  have c : (0:ℤ) < 2^width := by positivity
  split <;> omega

theorem layout {h l e : ℤ} {d k width : ℕ} (nz : h ≠ 0)
    (gap : |l| < 2^d) (room : width < k) :
    let q := (quotient h l k).toNat
    pack width e (join h l k d) =
      ⟨decide (h < 0),shift width (q.log2+1) q,e+(d:ℤ)+q.log2+1-width⟩ := by
  intro q
  obtain ⟨ne,neg,div⟩ := sign_and_prefix k nz gap
  have big := enough l nz room
  have pos : 0 ≤ quotient h l k := le_trans (by positivity) big
  have qeq : (q:ℤ) = quotient h l k := Int.toNat_of_nonneg pos
  have ndiv : (join h l k d).natAbs / 2^d = q := by
    apply Int.ofNat_inj.mp
    rw [Int.natCast_ediv,Int.natCast_natAbs,Int.natCast_pow,Nat.cast_ofNat,div,qeq]
  have qbig : 2^width ≤ q := by
    rw [← qeq] at big
    exact_mod_cast big
  obtain ⟨len,top⟩ := leading ndiv qbig
  simp only [pack,ite_eq_right ne]
  rw [top,len,show decide (join h l k d < 0) = decide (h < 0) by simp [neg]]
  push_cast
  congr 1
  omega

/-- Expanding by any number of omitted bits changes the exponent only.
The same statement can be applied again at the next disjoint boundary. -/
theorem contracted {h l : ℤ} {d k width : ℕ} (e : ℤ) (extra : ℕ) (nz : h ≠ 0)
    (gap : |l| < 2^d) (room : width < k) :
    pack width e (join h l k (d+extra)) =
      pack width (e+extra) (join h l k d) := by
  have more := gap.trans_le
    (pow_le_pow_right₀ (by norm_num : (1:ℤ) ≤ 2) (Nat.le_add_right d extra))
  rw [layout nz more room,layout nz gap room]
  push_cast
  congr 1
  omega

theorem cancelled (e l : ℤ) (d k extra width : ℕ) :
    pack width e (join 0 l k (d+extra)) = pack width e (join 0 l k d) := by simp [join]

/-- Width is exactly the starting bit of the high group here. A strict
comparison in WordLayout::Expand would fail to restore the gap. -/
theorem boundary (k : ℕ) (pos : 0 < k) : (2^k-1 : ℕ).log2+1 = k := by
  have b := pow_le_pow_right₀ (by decide : 1 ≤ (2:ℕ)) pos
  have nz : (2^k-1:ℕ) ≠ 0 := by norm_num at b; omega
  have power : (2:ℕ)^k = 2^(k-1)*2 := by
    conv => lhs; rw [← Nat.sub_add_cancel pos,pow_succ]
  have l := (Nat.le_log2 nz).mpr (show 2^(k-1) ≤ 2^k-1 by omega)
  have u : ¬ k ≤ (2^k-1:ℕ).log2 :=
    fun h => by have := (Nat.le_log2 nz).mp h; omega
  omega

end FractalSharkProofs.ReferenceOrbit.GPU.Research.ColumnGap
