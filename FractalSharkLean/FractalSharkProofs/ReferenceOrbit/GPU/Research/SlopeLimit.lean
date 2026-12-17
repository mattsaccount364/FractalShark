module

public import FractalSharkProofs.ReferenceOrbit.GPU.Research.StoredCorrection
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring

/-! A small slope error can leave a large accuracy deficit after a
bounded number of Newton updates. One exact correction is not a proof
of convergence. The example is a polynomial with a simple root at zero. -/
@[expose] public section
namespace FractalSharkProofs.ReferenceOrbit.GPU.Research.SlopeLimit

def f (x : ℚ) := x*(1+x)
def slope (x : ℚ) := 1+2*x
def short (q x : ℚ) := (1+x)/(1-q)
def update (x d : ℚ) := x-f x/d

theorem small_error {x q : ℚ} (lo : 0 ≤ x) (tiny : x ≤ q) (hi : q ≤ 1/4) :
    |short q x - slope x| ≤ 2*q := by
  have pos : 0 < 1-q := by linarith
  have prod := mul_nonneg (lo.trans tiny) lo
  have small := mul_le_mul_of_nonneg_right hi lo
  have square := mul_le_mul_of_nonneg_right hi (lo.trans tiny)
  unfold short slope
  rw [abs_le,le_sub_iff_add_le,sub_le_iff_le_add,le_div_iff₀ pos,div_le_iff₀ pos]
  constructor <;> nlinarith

theorem linear {x q : ℚ} (lo : 0 < x) (hi : q < 1) :
    update x (short q x) = x*q := by
  have a : 1+x ≠ 0 := by linarith
  have b : 1-q ≠ 0 := by linarith
  unfold update short f
  field_simp
  ring

def iterate (q x : ℚ) : ℕ → ℚ
  | 0 => x
  | n+1 => let t := iterate q x n; update t (short q t)

theorem run {x q : ℚ} (positive : 0 < x) (small : 0 < q) (hi : q < 1) (n : ℕ) :
    iterate q x n = x*q^n := by
  induction n with
  | zero => simp [iterate]
  | succ n ih =>
    rw [iterate,ih,linear (by positivity) hi,pow_succ,mul_assoc]

theorem correction {x : ℚ} (lo : 0 < x) (hi : x ≤ 1/2) :
    x^2/2 ≤ update x (slope x) := by
  have pos : 0 < slope x := by unfold slope; linarith
  have identity : update x (slope x) = x^2/slope x := by
    unfold update f
    field_simp
    unfold slope
    ring
  rw [identity]
  exact div_le_div_of_nonneg_left (sq_nonneg _) pos (by unfold slope; linarith)

/-- Count bits rather than constructing a huge decimal approximation. -/
def unit (b : ℕ) : ℚ := (1/2:ℚ)^b

theorem width (a b n : ℕ) (ha : 0 < a) (hb : 0 < b) :
    let x := iterate (unit b) (unit a) n
    x = unit (a+b*n) ∧ unit (2*(a+b*n)+1) ≤ update x (slope x) := by
  have up : unit b < 1 := pow_lt_one₀ (by norm_num) (by norm_num) hb.ne'
  have eq := run (show 0 < unit a by unfold unit; positivity)
    (show 0 < unit b by unfold unit; positivity) up n
  rw [eq]
  have step : unit a * unit b^n = unit (a+b*n) := by rw [unit,unit,unit,pow_add,pow_mul]
  rw [step]
  have tiny : unit (a+b*n) ≤ 1/2 := by
    simpa [unit] using pow_le_pow_of_le_one (by norm_num : (0:ℚ) ≤ 1/2)
      (by norm_num) (show 1 ≤ a+b*n by omega)
  refine ⟨rfl,?_⟩
  apply le_trans _ (correction (by unfold unit; positivity) tiny)
  rw [unit,pow_succ,Nat.mul_comm 2,pow_mul,unit]
  exact le_of_eq (by ring)

theorem exhausted :
    let x := iterate (unit 256) (unit 512) 32
    x = unit 8704 ∧ unit 49152 < update x (slope x) := by
  obtain ⟨eq,low⟩ := width 512 256 32 (by decide) (by decide)
  refine ⟨eq,lt_of_lt_of_le ?_ low⟩
  exact pow_lt_pow_right_of_lt_one₀ (by norm_num : (0:ℚ) < 1/2) (by norm_num)
    (show 2*(512+256*32)+1 < 49152 by decide)

end FractalSharkProofs.ReferenceOrbit.GPU.Research.SlopeLimit
